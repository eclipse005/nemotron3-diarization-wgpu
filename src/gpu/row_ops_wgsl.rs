//! The two row-wise reductions, generated per subgroup mode.
//!
//! `ln` (LayerNorm) and `attn_sm` (in-place scaled attention softmax) are the only
//! kernels that reduce across a workgroup, and they are the only ones whose best
//! shape depends on the adapter's subgroup width. Both used to be fixed `include_str!`
//! shaders with a 5-to-7-step shared-memory tree and 6..13 `workgroupBarrier()`s per
//! row; on an adapter that has subgroups that is pure loss, because a 32- or 64-lane
//! reduction is one instruction.
//!
//! **Never emit `enable subgroups;`.** wgpu 30's Naga accepts `subgroupAdd`,
//! `subgroupMax`, `@builtin(subgroup_size)` and
//! `@builtin(subgroup_invocation_id)` directly when `Features::SUBGROUP` is enabled,
//! and *rejects* the `enable subgroups;` directive from the WGSL subgroup proposal.
//! `Gpu::assemble_wgsl` also strips it, and [`tests::no_shader_emits_enable_subgroups`]
//! pins that for every mode.
//!
//! Shapes:
//!
//! | mode | `ln` | `attn_sm` |
//! |---|---|---|
//! | `Warp32` | 128 threads, `subgroupAdd`, 4 partials | 8 rows/wg, `subgroupMax`/`subgroupAdd`, **zero barriers** |
//! | `Warp64` | 128 threads, `subgroupAdd`, 2 partials | 4 rows/wg, **zero barriers** |
//! | `Generic` | 128 threads, `subgroupAdd` + `subgroup_size` partials | 1 row/wg, `subgroupMax`/`subgroupAdd` + shared combine |
//! | `None` | 128-thread tree over `red[128]` | 8 rows/wg, 32-lane tree over `red[256]` |

use super::device::SubgroupMode;

/// Rows one `attn_sm` workgroup covers. Every dispatch divides by this, so it is
/// exported rather than inlined into three grid expressions.
pub fn attn_sm_rows_per_wg(mode: SubgroupMode) -> u32 {
    match mode {
        SubgroupMode::Warp32 => 8,
        SubgroupMode::Warp64 => 4,
        SubgroupMode::Generic => 1,
        SubgroupMode::None => 8,
    }
}

/// The `vec4` fast path is only taken at exactly this many columns, which is the
/// model's `hidden_size`: 128 threads x 4 elements = 512, so every thread holds the
/// whole row slice it needs in one register and `X` is read once instead of three
/// times (sum, sum-of-squares, write).
pub const LN_FAST_COLS: u32 = 512;

/// LayerNorm over `[rows, cols]` rows, `Y = (X - mean) / sqrt(var + eps) * w + b`.
///
/// One workgroup (128 threads) per row. `cols == 512` takes the register-resident
/// path; anything else falls back to the strided loop with the *same* reduction, so
/// both paths share one entry point and the barriers stay in uniform control flow
/// (the `fast` predicate comes from a uniform buffer).
pub fn ln_wgsl(mode: SubgroupMode) -> String {
    let mut s = String::new();
    s.push_str("struct Cfg { cols: u32, eps: f32, _p0: u32, _p1: u32 }\n");
    s.push_str("@group(0) @binding(0) var<storage, read> X: array<f32>;\n");
    s.push_str("@group(0) @binding(1) var<storage, read> Wt: array<f32>;\n");
    s.push_str("@group(0) @binding(2) var<storage, read> Bs: array<f32>;\n");
    s.push_str("@group(0) @binding(3) var<storage, read_write> Y: array<f32>;\n");
    s.push_str("@group(0) @binding(4) var<uniform> cfg: Cfg;\n");
    let builtins = match mode {
        SubgroupMode::Warp32 => {
            s.push_str("const SG: u32 = 32u;\nconst NSG: u32 = 4u;\n");
            s.push_str("var<workgroup> red: array<f32, 4>;\n");
            s.push_str(&sum_subgroup(true));
            "@builtin(workgroup_id) wgid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>, @builtin(subgroup_invocation_id) sgl: u32"
        }
        SubgroupMode::Warp64 => {
            s.push_str("const SG: u32 = 64u;\nconst NSG: u32 = 2u;\n");
            s.push_str("var<workgroup> red: array<f32, 2>;\n");
            s.push_str(&sum_subgroup(true));
            "@builtin(workgroup_id) wgid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>, @builtin(subgroup_invocation_id) sgl: u32"
        }
        SubgroupMode::Generic => {
            // `128 / subgroup_min_size` = 16 is the worst case for the 8-lane
            // minimum, so the array is sized for it.
            s.push_str("var<workgroup> red: array<f32, 16>;\n");
            s.push_str(&sum_subgroup(false));
            "@builtin(workgroup_id) wgid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>, @builtin(subgroup_invocation_id) sgl: u32, @builtin(subgroup_size) sg_size: u32"
        }
        SubgroupMode::None => {
            s.push_str("var<workgroup> red: array<f32, 128>;\n");
            s.push_str(&sum_tree());
            "@builtin(workgroup_id) wgid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>"
        }
    };
    let call = match mode {
        SubgroupMode::Warp32 | SubgroupMode::Warp64 => "block_sum(s, lid.x, sgl)",
        SubgroupMode::Generic => "block_sum(s, lid.x, sgl, sg_size)",
        SubgroupMode::None => "block_sum(s, lid.x)",
    };
    let call_sq = call.replace("(s,", "(sq,");
    s.push_str(&format!(
        "@compute @workgroup_size(128)\n\
         fn ln({builtins}) {{\n"
    ));
    s.push_str("    let row = wgid.x;\n");
    s.push_str("    let cols = cfg.cols;\n");
    s.push_str("    let base = row * cols;\n");
    s.push_str("    let fast = cols == 512u;\n");
    s.push_str("    let li = lid.x * 4u;\n");
    s.push_str("    var v = vec4<f32>(0.0, 0.0, 0.0, 0.0);\n");
    s.push_str("    var s = 0.0;\n");
    s.push_str("    if (fast) {\n");
    s.push_str("        v = vec4<f32>(X[base + li], X[base + li + 1u], X[base + li + 2u], X[base + li + 3u]);\n");
    s.push_str("        s = v.x + v.y + v.z + v.w;\n");
    s.push_str("    } else {\n");
    s.push_str("        for (var i = lid.x; i < cols; i = i + 128u) { s = s + X[base + i]; }\n");
    s.push_str("    }\n");
    s.push_str(&format!("    let mean = {call} / f32(cols);\n"));
    s.push_str("    var sq = 0.0;\n");
    s.push_str("    if (fast) {\n");
    s.push_str("        let d = v - vec4<f32>(mean);\n");
    s.push_str("        sq = d.x * d.x + d.y * d.y + d.z * d.z + d.w * d.w;\n");
    s.push_str("    } else {\n");
    s.push_str("        for (var i = lid.x; i < cols; i = i + 128u) { let d = X[base + i] - mean; sq = sq + d * d; }\n");
    s.push_str("    }\n");
    // `max(.., 0.0)` is not cosmetic: a silent/constant frame has mean == value and
    // a reduction of exact zeros, but a rounding-negative variance turns
    // `inverseSqrt` into NaN for the whole row.
    s.push_str(&format!("    let var_ = max({call_sq} / f32(cols), 0.0);\n"));
    s.push_str("    let inv = inverseSqrt(var_ + cfg.eps);\n");
    s.push_str("    if (fast) {\n");
    s.push_str("        let d = (v - vec4<f32>(mean)) * inv;\n");
    for (c, comp) in ["x", "y", "z", "w"].iter().enumerate() {
        let off = if c == 0 { "li".to_string() } else { format!("li + {c}u") };
        s.push_str(&format!(
            "        Y[base + {off}] = d.{comp} * Wt[{off}] + Bs[{off}];\n"
        ));
    }
    s.push_str("    } else {\n");
    s.push_str("        for (var i = lid.x; i < cols; i = i + 128u) {\n");
    s.push_str("            Y[base + i] = (X[base + i] - mean) * inv * Wt[i] + Bs[i];\n");
    s.push_str("        }\n");
    s.push_str("    }\n");
    s.push_str("}\n");
    s
}

/// The reduction for the subgroup modes. `fixed` selects the compile-time `SG` /
/// `NSG` pair (`Warp32`/`Warp64`) over the `subgroup_size` builtin (`Generic`).
///
/// The barrier at entry is what makes two consecutive calls safe: the previous call
/// leaves the sum in `red[0]`, and every thread has to have read it before any
/// thread overwrites it with the next partial.
fn sum_subgroup(fixed: bool) -> String {
    let mut s = String::new();
    s.push_str("fn block_sum(v: f32, lid: u32, sgl: u32");
    if !fixed {
        s.push_str(", sg_size: u32");
    }
    s.push_str(") -> f32 {\n");
    s.push_str("    let p = subgroupAdd(v);\n");
    s.push_str("    if (sgl == 0u) {\n");
    s.push_str(if fixed { "        red[lid / SG] = p;\n" } else { "        red[lid / sg_size] = p;\n" });
    s.push_str("    }\n");
    s.push_str("    workgroupBarrier();\n");
    s.push_str("    if (lid == 0u) {\n");
    s.push_str("        var t = 0.0;\n");
    if fixed {
        s.push_str("        for (var i = 0u; i < NSG; i = i + 1u) { t = t + red[i]; }\n");
    } else {
        s.push_str("        let nsg = 128u / sg_size;\n");
        s.push_str("        for (var i = 0u; i < nsg; i = i + 1u) { t = t + red[i]; }\n");
    }
    s.push_str("        red[0] = t;\n");
    s.push_str("    }\n");
    s.push_str("    workgroupBarrier();\n");
    s.push_str("    let total = red[0];\n");
    s.push_str("    workgroupBarrier();\n");
    s.push_str("    return total;\n");
    s.push_str("}\n");
    s
}

/// The 128-lane shared-memory tree, for adapters without usable subgroups.
fn sum_tree() -> String {
    "\
fn block_sum(v: f32, lid: u32) -> f32 {
    red[lid] = v;
    workgroupBarrier();
    var step: u32 = 64u;
    loop {
        if (step == 0u) { break; }
        if (lid < step) { red[lid] = red[lid] + red[lid + step]; }
        workgroupBarrier();
        step = step / 2u;
    }
    let total = red[0];
    workgroupBarrier();
    return total;
}
"
    .to_string()
}

/// In-place scaled softmax over the `valid` leading columns of every `[rows, cols]`
/// row, zeroing the masked tail so it cannot contribute to `PV`.
///
/// `Warp32`/`Warp64` put one row per subgroup and use `subgroupMax`/`subgroupAdd`,
/// which is **zero `workgroupBarrier()` per row**: the reduction never leaves the
/// subgroup. `Generic` keeps one row per 256-thread workgroup and combines the
/// per-subgroup partials through `red[]`; `None` keeps the old 8-rows-per-workgroup
/// 32-lane tree.
///
/// `live` guards only the global accesses — never an early return, because the
/// subgroup operations and barriers below have to be reached by every invocation of
/// the (sub)group. `valid == 0` yields an all-zero row rather than `1.0 / 0.0`.
pub fn attn_sm_wgsl(mode: SubgroupMode) -> String {
    let mut s = String::new();
    s.push_str("struct Cfg { rows: u32, cols: u32, valid: u32, scale: f32 }\n");
    s.push_str("@group(0) @binding(0) var<storage, read_write> S: array<f32>;\n");
    s.push_str("@group(0) @binding(1) var<uniform> cfg: Cfg;\n");
    let rows = attn_sm_rows_per_wg(mode);
    let builtins = match mode {
        SubgroupMode::Warp32 => {
            s.push_str("const RX: u32 = 32u;\n");
            s.push_str(&format!("const RY: u32 = {rows}u;\n"));
            "@builtin(workgroup_id) wgid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>"
        }
        SubgroupMode::Warp64 => {
            s.push_str("const RX: u32 = 64u;\n");
            s.push_str(&format!("const RY: u32 = {rows}u;\n"));
            "@builtin(workgroup_id) wgid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>"
        }
        SubgroupMode::Generic => {
            s.push_str("const RX: u32 = 256u;\n");
            s.push_str(&format!("const RY: u32 = {rows}u;\n"));
            // 256 / subgroup_min_size = 32 partials at the 8-lane minimum.
            s.push_str("var<workgroup> red: array<f32, 32>;\n");
            "@builtin(workgroup_id) wgid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>, @builtin(subgroup_invocation_id) sgl: u32, @builtin(subgroup_size) sg_size: u32"
        }
        SubgroupMode::None => {
            s.push_str("const RX: u32 = 32u;\n");
            s.push_str(&format!("const RY: u32 = {rows}u;\n"));
            s.push_str("var<workgroup> red: array<f32, 256>;\n");
            "@builtin(workgroup_id) wgid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>"
        }
    };
    s.push_str(&format!(
        "@compute @workgroup_size(256)\n\
         fn softmax_rows({builtins}) {{\n"
    ));
    s.push_str("    let lane = lid.x % RX;\n");
    s.push_str("    let slot = lid.x / RX;\n");
    s.push_str("    let r = wgid.x * RY + slot;\n");
    s.push_str("    let live = r < cfg.rows;\n");
    s.push_str("    let row = select(0u, r, live);\n");
    s.push_str("    let valid = cfg.valid;\n");
    s.push_str("    let base = row * cfg.cols;\n");
    // ---- max
    s.push_str("    var mx = -1.0e30;\n");
    s.push_str("    for (var i = lane; i < valid; i = i + RX) {\n");
    s.push_str("        if (live) { mx = max(mx, S[base + i]); }\n");
    s.push_str("    }\n");
    match mode {
        SubgroupMode::Warp32 | SubgroupMode::Warp64 => {
            s.push_str("    let gmax = subgroupMax(mx);\n");
        }
        SubgroupMode::Generic => {
            s.push_str("    let pm = subgroupMax(mx);\n");
            s.push_str("    if (sgl == 0u) { red[lid.x / sg_size] = pm; }\n");
            s.push_str("    workgroupBarrier();\n");
            s.push_str("    let nsg = 256u / sg_size;\n");
            s.push_str("    if (lid.x == 0u) {\n");
            s.push_str("        var t = -1.0e30;\n");
            s.push_str("        for (var i = 0u; i < nsg; i = i + 1u) { t = max(t, red[i]); }\n");
            s.push_str("        red[0] = t;\n");
            s.push_str("    }\n");
            s.push_str("    workgroupBarrier();\n");
            s.push_str("    let gmax = red[0];\n");
            s.push_str("    workgroupBarrier();\n");
        }
        SubgroupMode::None => {
            s.push_str("    red[slot * RX + lane] = mx;\n");
            s.push_str("    workgroupBarrier();\n");
            s.push_str("    for (var k = RX / 2u; k > 0u; k = k / 2u) {\n");
            s.push_str("        if (lane < k) { red[slot * RX + lane] = max(red[slot * RX + lane], red[slot * RX + lane + k]); }\n");
            s.push_str("        workgroupBarrier();\n");
            s.push_str("    }\n");
            s.push_str("    let gmax = red[slot * RX];\n");
            s.push_str("    workgroupBarrier();\n");
        }
    }
    // ---- exp + masked tail
    s.push_str("    var sm = 0.0;\n");
    s.push_str("    for (var i = lane; i < valid; i = i + RX) {\n");
    s.push_str("        if (live) {\n");
    s.push_str("            let e = exp((S[base + i] - gmax) * cfg.scale);\n");
    s.push_str("            S[base + i] = e;\n");
    s.push_str("            sm = sm + e;\n");
    s.push_str("        }\n");
    s.push_str("    }\n");
    s.push_str("    for (var i = valid + lane; i < cfg.cols; i = i + RX) {\n");
    s.push_str("        if (live) { S[base + i] = 0.0; }\n");
    s.push_str("    }\n");
    // ---- sum
    match mode {
        SubgroupMode::Warp32 | SubgroupMode::Warp64 => {
            s.push_str("    let sum = subgroupAdd(sm);\n");
        }
        SubgroupMode::Generic => {
            s.push_str("    let ps = subgroupAdd(sm);\n");
            s.push_str("    if (sgl == 0u) { red[lid.x / sg_size] = ps; }\n");
            s.push_str("    workgroupBarrier();\n");
            s.push_str("    if (lid.x == 0u) {\n");
            s.push_str("        var t = 0.0;\n");
            s.push_str("        for (var i = 0u; i < nsg; i = i + 1u) { t = t + red[i]; }\n");
            s.push_str("        red[0] = t;\n");
            s.push_str("    }\n");
            s.push_str("    workgroupBarrier();\n");
            s.push_str("    let sum = red[0];\n");
            s.push_str("    workgroupBarrier();\n");
        }
        SubgroupMode::None => {
            s.push_str("    red[slot * RX + lane] = sm;\n");
            s.push_str("    workgroupBarrier();\n");
            s.push_str("    for (var k = RX / 2u; k > 0u; k = k / 2u) {\n");
            s.push_str("        if (lane < k) { red[slot * RX + lane] = red[slot * RX + lane] + red[slot * RX + lane + k]; }\n");
            s.push_str("        workgroupBarrier();\n");
            s.push_str("    }\n");
            s.push_str("    let sum = red[slot * RX];\n");
            s.push_str("    workgroupBarrier();\n");
        }
    }
    // `valid == 0` (a fully masked row) leaves `sum == 0`; without the guard the
    // scale would be `1.0 / 0.0 == inf` and `0 * inf == NaN`.
    s.push_str("    var inv = 0.0;\n");
    s.push_str("    if (sum > 0.0) { inv = 1.0 / sum; }\n");
    s.push_str("    for (var i = lane; i < valid; i = i + RX) {\n");
    s.push_str("        if (live) { S[base + i] = S[base + i] * inv; }\n");
    s.push_str("    }\n");
    s.push_str("}\n");
    s
}

#[cfg(test)]
mod tests {
    use super::{attn_sm_rows_per_wg, attn_sm_wgsl, ln_wgsl, LN_FAST_COLS};
    use crate::gpu::SubgroupMode;

    const MODES: [SubgroupMode; 4] = [
        SubgroupMode::Warp32,
        SubgroupMode::Warp64,
        SubgroupMode::Generic,
        SubgroupMode::None,
    ];

    /// Parse and validate one shader with the subgroup capability enabled — the
    /// same front end and validator wgpu runs, so a mode that passes here compiles
    /// on a device that advertises `Features::SUBGROUP`.
    fn validate(src: &str) -> Result<(), String> {
        let module = wgpu::naga::front::wgsl::parse_str(src).map_err(|e| format!("parse: {e}"))?;
        let mut v = wgpu::naga::valid::Validator::new(
            wgpu::naga::valid::ValidationFlags::all(),
            wgpu::naga::valid::Capabilities::SUBGROUP,
        );
        v.validate(&module).map_err(|e| format!("validate: {e:?}"))?;
        Ok(())
    }

    /// Every generated shader must be valid WGSL *and* must never carry the
    /// `enable subgroups;` directive: wgpu 30 rejects it outright.
    #[test]
    fn every_mode_is_valid_wgsl_without_the_enable_directive() {
        for mode in MODES {
            for (name, src) in [("ln", ln_wgsl(mode)), ("attn_sm", attn_sm_wgsl(mode))] {
                assert!(
                    !src.contains("enable subgroups"),
                    "{name} ({mode:?}) must not emit `enable subgroups;`"
                );
                assert!(!src.contains("enable "), "{name} ({mode:?}) emits no directives at all");
                validate(&src).unwrap_or_else(|e| panic!("{name} ({mode:?}): {e}\n{src}"));
            }
        }
    }

    /// The subgroup modes really do use the subgroup instructions, and the
    /// non-subgroup one really does not.
    #[test]
    fn modes_use_the_instructions_they_claim() {
        for mode in MODES {
            let ln = ln_wgsl(mode);
            let sm = attn_sm_wgsl(mode);
            let has_sg = mode != SubgroupMode::None;
            assert_eq!(ln.contains("subgroupAdd"), has_sg, "ln {mode:?}");
            assert_eq!(sm.contains("subgroupMax"), has_sg, "attn_sm {mode:?}");
            assert_eq!(sm.contains("subgroupAdd"), has_sg, "attn_sm {mode:?}");
            // The softmax is zero-barrier exactly where a row lives inside one
            // subgroup.
            let zero_barrier = matches!(mode, SubgroupMode::Warp32 | SubgroupMode::Warp64);
            assert_eq!(!sm.contains("workgroupBarrier"), zero_barrier, "attn_sm {mode:?}");
        }
        // Warp64 puts four rows in a workgroup, Warp32 eight, Generic one.
        assert_eq!(attn_sm_rows_per_wg(SubgroupMode::Warp32), 8);
        assert_eq!(attn_sm_rows_per_wg(SubgroupMode::Warp64), 4);
        assert_eq!(attn_sm_rows_per_wg(SubgroupMode::Generic), 1);
        assert_eq!(attn_sm_rows_per_wg(SubgroupMode::None), 8);
        assert!(attn_sm_wgsl(SubgroupMode::Warp64).contains("const RX: u32 = 64u;"));
        assert!(attn_sm_wgsl(SubgroupMode::Warp32).contains("const RX: u32 = 32u;"));
    }

    /// The two properties that were bugs in the old fixed shaders: the variance
    /// guard and the division guard.
    #[test]
    fn numeric_guards_are_present() {
        for mode in MODES {
            let ln = ln_wgsl(mode);
            assert!(ln.contains("max("), "ln {mode:?} must clamp the variance");
            assert!(ln.contains("), 0.0)"), "ln {mode:?} must clamp to 0.0");
            assert!(ln.contains("inverseSqrt(var_ + cfg.eps)"), "ln {mode:?}");
            let sm = attn_sm_wgsl(mode);
            assert!(sm.contains("if (sum > 0.0)"), "attn_sm {mode:?} must guard 1/sum");
            assert!(
                sm.contains("if (sum > 0.0) { inv = 1.0 / sum; }"),
                "attn_sm {mode:?} must guard the division"
            );
            assert!(!sm.contains("let inv = 1.0 / sum;"), "attn_sm {mode:?} divides unguarded");
        }
        assert_eq!(LN_FAST_COLS, 512);
    }

    /// The `cols == 512` path is register-resident: one load of each element from
    /// `X`, reused for the sum, the sum of squares and the write. Count the reads
    /// of `X` in the fast branch and the strided loads in the fallback.
    #[test]
    fn fast_path_reads_x_once() {
        let ln = ln_wgsl(SubgroupMode::Warp32);
        let fast = &ln[ln.find("if (fast) {").unwrap()..];
        let fast_block = &fast[..fast.find("} else {").unwrap()];
        assert_eq!(fast_block.matches("X[").count(), 4, "one vec4 load of X:\n{fast_block}");
        assert!(fast.contains("v - vec4<f32>(mean)"), "squares come from the register");
        // The fallback keeps three passes; that is the pre-existing behaviour and
        // only costs the shapes the model does not use.
        assert_eq!(ln.matches("for (var i = lid.x; i < cols; i = i + 128u)").count(), 3);
    }
}
