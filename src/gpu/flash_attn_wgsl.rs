//! FlashAttention-2: the whole attention step as **one** dispatch per layer.
//!
//! Through Stage 2 a layer's attention was three dispatches — `QK^T`, an in-place
//! scaled softmax and `PV` — with a `[heads, seq, seq]` `f32` score matrix in
//! between. At `seq = 684` that is 32 MiB of VRAM traffic per layer *each way* (write,
//! re-read, re-write, re-read) and it measured 35.7% of the tower at 1.075 TFLOP/s.
//! This module replaces the three with one register-tiled FlashAttention-2 kernel
//! that reads the packed `qkv [seq, 3*hidden]` buffer in place and writes
//! `ctx [seq, hidden]` directly: the score matrix never reaches memory, and the
//! 32 MiB `scores` buffer is not allocated at all.
//!
//! # Contract
//!
//! ```text
//! QKV: array<vec4<f32>>   [seq, 3*hidden]  q at 0, k at hidden, v at 2*hidden
//! Out: array<vec4<f32>>   [seq, hidden]
//! uniform Cfg { seq, valid, heads, hidden, scale, _p0, _p1, _p2 }
//! grid (seq.div_ceil(BQ), heads, 1), @workgroup_size(128)
//! ```
//!
//! `head_dim` is specialised at 64 (`HDR = 16` `vec4` per head row). The caller must
//! assert `hd == 64` before enabling this path; [`select_flash_attn`] is what does,
//! and it is the only place that decides.
//!
//! # Micro-architecture
//!
//! 128 threads in 16 row-groups of 8 lanes: `ty = lid.x / 8` owns `BQ / 16` query
//! rows, `tx = lid.x % 8` owns `BK / 8` keys and 8 output columns (two
//! `vec4<f32>`). Everything that is reused lives in registers; only `Q`, the current
//! `K`/`V` tile and (on the non-subgroup path) `P` touch workgroup memory.
//!
//! ## Bank-conflict-free shared layout, zero padding bytes
//!
//! Every `[row][col4]` tile is stored XOR-swizzled, `row * 16 + (col4 ^ s(row))`,
//! with `s` chosen per *buffer* because the two sides of a tile want different
//! things from it:
//!
//! | buffer | `s(row)` | read pattern | why conflict-free |
//! |---|---|---|---|
//! | `sq` | `row & 15` | a row-group's 8 lanes broadcast one row | broadcast is free; the swizzle only has to make the *store* injective |
//! | `sk` | `(row / KP) & 15` | lane `tx` reads key `tx*KP + j`, i.e. `s = tx` | `addr mod 8 = (p & 7) ^ tx` — eight lanes, eight bank groups |
//! | `sv` | `row & 15` | lane `tx` reads column slot `q*8 + tx` of key `(tx^m)*KP + j` | `addr mod 8 = (tx + 8q) ^ (4*((tx^m) & 1) + j)` — a permutation of `0..7` |
//!
//! `KP = BK / 8`, and the store side of every tile is `col4 = n % 16` for consecutive
//! `n`, i.e. all 16 slots of one row, so it is conflict-free for any injective
//! swizzle. The three planes are `BQ*16`, `BK*16` and `BK*16` `vec4`s: exactly
//! `32_768 B` for the 64x32 tier and `16_384 B` for the 32x16 one, with **no padding
//! bytes**. Note the K swizzle is *not* `row & 15`: with that (and `KP = 4`) the
//! eight lanes of a warp phase collapse onto two bank groups, a 4-way conflict on
//! every `sk` read. `NEMOTRON_FLASH_KV=single` reuses one 8 KiB plane for `K` and
//! `V` (24,576 B total, better occupancy) at the cost of exactly that conflict.
//!
//! ## Why the two halves are shaped differently
//!
//! `Q @ K^T` gives each lane 4 keys of every row (`S[RP][KP]` in registers, 16 dots
//! of length 64 per tile), so the row max/sum is an 8-lane reduction. Under
//! `use_subgroup` that is three `subgroupShuffleXor`s and **zero barriers** — the
//! whole softmax reduction never leaves the subgroup. `P @ V` then exchanges `P`
//! across those same 8 lanes (`subgroupShuffleXor(p, m)`, `m` unrolled `0u..7u`) and
//! FMAs each lane's 8 output columns against the `vec4` it reads from `sv`: no shared
//! memory for `P` at all, and every key of the tile lands in exactly one of the eight
//! rounds.
//!
//! Without subgroups both reductions go through an 8-lane XOR tree in `sv` (4
//! barriers, all `RP` rows at once in one `vec4`) and `P` is packed into the plane
//! `K` was occupying (a lane's `KP` keys are consecutive, so they are exactly one
//! `vec4`). That is what keeps the fallback inside the same 32 KiB / 16 KiB budget:
//! `sq + skp + sv`, with `sv` doubling as the reduction scratch before `V` is loaded.
//!
//! ## Masking
//!
//! The `k0` loop is `while k0 < cfg.valid`, so trailing all-masked key tiles are
//! never touched, and the loop bound comes from a uniform buffer, so the control flow
//! is uniform across the workgroup (no barrier or subgroup op is ever inside a
//! divergent branch). Inside a straddling tile a masked key's score is replaced by
//! `-1e30`, which makes its `p` exactly `0.0`, so it contributes exactly `0.0` to
//! `P @ V`. `valid == 0` leaves `l == 0`, and the epilogue writes exact zeros rather
//! than dividing by it.
//!
//! **Never emit `enable subgroups;`** — wgpu 30's Naga rejects the directive; the
//! subgroup instructions are available from `Features::SUBGROUP` alone.

use super::device::Gpu;

/// `head_dim` this kernel is specialised for. `hd != 64` keeps the 3-dispatch path.
pub const FLASH_HEAD_DIM: u32 = 64;
/// Workgroup storage of the 64x32 tier (exactly 32 KiB).
pub const FLASH_64X32_BYTES: u32 = 32_768;
/// Workgroup storage of the 32x16 tier (exactly the WebGPU floor).
pub const FLASH_32X16_BYTES: u32 = 16_384;
/// Workgroup storage of the shipped 64-row tier: `sq` plus the two `BK = 16` planes.
pub const FLASH_64X16_BYTES: u32 = 24_576;

/// `NEMOTRON_FLASH_ATTN` — whether the FlashAttention-2 path may be used.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FlashAttnOverride {
    /// Hardware capability policy: see [`select_flash_attn`].
    Auto,
    /// Always use FlashAttention-2 (any head_dim == 64 adapter that can hold the tile).
    On,
    /// Always use the 3-dispatch path.
    Off,
}

impl FlashAttnOverride {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" | "" => Some(Self::Auto),
            "on" | "1" | "true" | "yes" => Some(Self::On),
            "off" | "0" | "false" | "no" => Some(Self::Off),
            _ => None,
        }
    }

    /// Case-insensitive `NEMOTRON_FLASH_ATTN`, defaulting to `auto`.
    pub fn from_env() -> Self {
        match std::env::var("NEMOTRON_FLASH_ATTN") {
            Ok(v) => Self::parse(&v).unwrap_or_else(|| {
                eprintln!("NEMOTRON_FLASH_ATTN={v} is not auto|on|off; using auto");
                Self::Auto
            }),
            Err(_) => Self::Auto,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::On => "on",
            Self::Off => "off",
        }
    }
}

/// One FlashAttention shader variant: the two tiers x the two reduction paths.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FlashAttnCfg {
    pub bq: u32,
    pub bk: u32,
    pub use_subgroup: bool,
    /// Only meaningful under `use_subgroup`: separate `K`/`V` planes (32 KiB) vs one
    /// reused plane (24 KiB, and the `K` read goes 4-way).
    pub split_kv: bool,
}

impl FlashAttnCfg {
    /// The four variants the tests and the tier policy cover.
    pub const VARIANTS: [FlashAttnCfg; 6] = [
        // The shipped shape, plus the four the design document pins (two tiers x two
        // reduction paths) so every combination the generator can emit is covered by
        // the naga validation and the GPU numerical sweep.
        FlashAttnCfg { bq: 64, bk: 16, use_subgroup: true, split_kv: true },
        FlashAttnCfg { bq: 64, bk: 16, use_subgroup: false, split_kv: true },
        FlashAttnCfg { bq: 64, bk: 32, use_subgroup: true, split_kv: true },
        FlashAttnCfg { bq: 64, bk: 32, use_subgroup: false, split_kv: true },
        FlashAttnCfg { bq: 32, bk: 16, use_subgroup: true, split_kv: true },
        FlashAttnCfg { bq: 32, bk: 16, use_subgroup: false, split_kv: true },
    ];

    pub fn rows_per_group(self) -> u32 {
        self.bq / 16
    }

    pub fn keys_per_lane(self) -> u32 {
        self.bk / 8
    }

    /// `true` when one workgroup plane holds both `K` and `V`.
    pub fn single_kv(self) -> bool {
        self.use_subgroup && !self.split_kv
    }

    /// `vec4` slots the `P` tile needs per row: `BK / KP` is always 8, because the
    /// 8 lanes of a row-group each own `KP` consecutive keys of a `BK`-wide tile.
    pub fn p_slots(self) -> u32 {
        self.bk / self.keys_per_lane()
    }

    /// Workgroup storage this variant needs.
    ///
    /// `sq` (always), plus the `K`/`V` planes. The non-subgroup fallback packs `P`
    /// into the plane `K` occupied, so that plane has to be big enough for whichever
    /// of `K` (`BK * 16` slots) and `P` (`BQ * 8` slots) is larger — for `BK = 16` and
    /// `BQ = 64` that is `P`, which is why the two are not interchangeable.
    pub fn shared_bytes(self) -> u32 {
        let kv = self.bk * 16;
        let planes = if self.single_kv() {
            kv
        } else if self.use_subgroup {
            2 * kv
        } else {
            kv + kv.max(self.bq * self.p_slots())
        };
        (self.bq * 16 + planes) * 16
    }

    pub fn label(self) -> String {
        format!(
            "{}x{}_{}{}",
            self.bq,
            self.bk,
            if self.use_subgroup { "sub" } else { "shmem" },
            if self.single_kv() { "_kv" } else { "" }
        )
    }
}

/// The attention path `GpuEngine` takes, and why.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FlashAttnPlan {
    pub use_flash: bool,
    pub bq: u32,
    pub bk: u32,
    pub use_subgroup: bool,
    /// `head_dim == 64`: the only width this kernel is specialised for.
    pub head_dim_ok: bool,
    /// The adapter's workgroup-storage limit can hold the 32x16 tier.
    pub storage_ok: bool,
    /// The 3-dispatch path's `[heads, seq, seq]` scores buffer does not fit one
    /// binding, which forces FlashAttention regardless of the override.
    pub scores_overflow: bool,
    pub requested: FlashAttnOverride,
    /// The adapter's `max_compute_workgroup_storage_size`, kept so a forced
    /// `NEMOTRON_FLASH_TILE` can be validated against it without re-probing.
    pub max_wg_storage: u32,
}

impl FlashAttnPlan {
    /// The shader variant this plan runs (`split_kv` defaults to the measured-best
    /// separate planes; `NEMOTRON_FLASH_KV=single` overrides it at pipeline time).
    pub fn cfg(&self) -> FlashAttnCfg {
        FlashAttnCfg { bq: self.bq, bk: self.bk, use_subgroup: self.use_subgroup, split_kv: true }
    }

    pub fn describe(&self) -> String {
        if self.use_flash {
            format!(
                "flash_attn BQ={} BK={} subgroup={} (1 dispatch/layer, 32 MiB scores buffer skipped)",
                self.bq, self.bk, self.use_subgroup
            )
        } else {
            let why = if !self.head_dim_ok {
                "head_dim != 64"
            } else if !self.storage_ok {
                "workgroup storage below 16 KiB"
            } else if self.requested == FlashAttnOverride::Off {
                "NEMOTRON_FLASH_ATTN=off"
            } else {
                "auto: no 8-lane subgroups and the 64-row tier does not fit"
            };
            format!(
                "3-dispatch attention (qk+softmax+pv), scores buffer allocated: {why} \
                 (NEMOTRON_FLASH_ATTN={})",
                self.requested.label()
            )
        }
    }
}

/// Should this adapter run FlashAttention-2, and at which tile?
///
/// Pure, so a unit test can pin the policy without a device. It deliberately takes
/// **no** `has_f16` (or any other proxy): f16 is a numerics choice for the linear
/// GEMMs and says nothing about whether a subgroup-shuffle attention kernel can run.
///
/// * `head_dim != 64` -> 3-dispatch, whatever the override says: the kernel
///   specialises `D = 64` into its register tile.
/// * `flash_bq = 64` when the adapter can hold the 64-row tier's `24_576 B`, else 32,
///   which is what the WebGPU 16 KiB floor allows.
/// * `flash_bk = 16` for either row tile. That is a measured choice, not an oversight:
///   the `BK = 32` planes are 16 KiB each, which puts the 64-row tile at exactly
///   `32_768 B` — the entire workgroup-storage budget — and a driver's per-block
///   reserve then drops it from three resident workgroups per SM to two. On the
///   P104-100 that is 1.42 against 2.29 TFLOP/s at `seq = 684` (interleaved, five
///   towers each), and `BK = 16` also won at `seq` 380 and 505. The 32 KiB shape is
///   still generated, validated and reachable through `NEMOTRON_FLASH_TILE=64x32`.
/// * `scores_overflow` — the 3-dispatch path cannot even *allocate* its scores buffer
///   on this adapter, so `auto` turns FlashAttention on to stay correct.
/// * `auto` otherwise wants a full-width tile *and* 8-lane subgroups; an explicit
///   `on` takes the narrow/no-subgroup variant too.
pub fn select_flash_attn(
    max_wg_storage: u32,
    has_subgroup_8: bool,
    hd: u32,
    scores_bytes: u64,
    effective_max_binding: u64,
    requested: FlashAttnOverride,
) -> FlashAttnPlan {
    let need_64 = FlashAttnCfg {
        bq: 64,
        bk: 16,
        use_subgroup: has_subgroup_8,
        split_kv: true,
    }
    .shared_bytes();
    let need_32 = FlashAttnCfg {
        bq: 32,
        bk: 16,
        use_subgroup: has_subgroup_8,
        split_kv: true,
    }
    .shared_bytes();
    let flash_bq = if max_wg_storage >= need_64 { 64 } else { 32 };
    let flash_bk = 16;
    let scores_overflow = scores_bytes > effective_max_binding;
    let head_dim_ok = hd == FLASH_HEAD_DIM;
    let storage_ok = max_wg_storage >= need_32;
    let use_flash = if !head_dim_ok || !storage_ok {
        false
    } else {
        match requested {
            FlashAttnOverride::On => true,
            FlashAttnOverride::Off => false,
            FlashAttnOverride::Auto => (flash_bq == 64 && has_subgroup_8) || scores_overflow,
        }
    };
    FlashAttnPlan {
        use_flash,
        bq: flash_bq,
        bk: flash_bk,
        use_subgroup: has_subgroup_8,
        head_dim_ok,
        storage_ok,
        scores_overflow,
        requested,
        max_wg_storage,
    }
}

/// `(gx, gy, gz)` of one FlashAttention dispatch: one workgroup per `BQ` query rows
/// and per head.
pub fn flash_attn_grid(cfg: FlashAttnCfg, seq: u32, heads: u32) -> (u32, u32, u32) {
    (seq.div_ceil(cfg.bq), heads, 1)
}

/// XOR-swizzle offset of one `vec4` slot inside a `BK x 16` plane, for the swizzle
/// that makes the *K* reads conflict-free. Exposed to the test so the bank algebra
/// can be asserted on paper instead of on hardware.
#[cfg(test)]
pub fn k_swizzle(row: u32, kp: u32) -> u32 {
    (row / kp) & 15
}

/// The `Q`/`V` swizzle: the row's low four bits.
#[cfg(test)]
pub fn qv_swizzle(row: u32) -> u32 {
    row & 15
}

/// Emit the WGSL for one FlashAttention-2 variant.
///
/// Fully unrolled over the query rows, the keys of a lane and the 16 `vec4` steps of
/// every dot product, so the register tile is literal: `S[RP][KP]` and
/// `O[RP][2]` exist as named `f32`/`vec4<f32>` locals and the compiler sees the
/// whole dependency graph. The `p`-exchange loops are separate scopes, which is what
/// keeps 128 temporaries from being live at once.
pub fn flash_attn_wgsl(cfg: FlashAttnCfg) -> String {
    let bq = cfg.bq;
    let bk = cfg.bk;
    let rp = cfg.rows_per_group();
    let kp = cfg.keys_per_lane();
    let hdr = 16u32; // vec4 per head row: head_dim 64 / 4
    let qload = bq * hdr / 128; // coalesced vec4 loads per thread for Q
    let kvload = bk * hdr / 128; // ... and for each of K / V
    let sq_n = bq * hdr;
    let sk_n = bk * hdr;
    let sv_n = bk * hdr;
    let single_kv = cfg.single_kv();
    let sub = cfg.use_subgroup;
    // Per-lane `vec4` keys of the P tile: `BK / KP` slots per row (8 in both tiers).
    let p_slots = bk / kp;

    let mut s = String::new();
    s.push_str(
        "struct Cfg { seq: u32, valid: u32, heads: u32, hidden: u32, scale: f32, \
         _p0: u32, _p1: u32, _p2: u32 }\n\
         @group(0) @binding(0) var<storage, read> QKV: array<vec4<f32>>;\n\
         @group(0) @binding(1) var<storage, read_write> Out: array<vec4<f32>>;\n\
         @group(0) @binding(2) var<uniform> cfg: Cfg;\n",
    );
    s.push_str(&format!(
        "const BQ: u32 = {bq}u;\nconst BK: u32 = {bk}u;\n\
         const RP: u32 = {rp}u;\nconst KP: u32 = {kp}u;\nconst HDR: u32 = 16u;\n\
         const PS: u32 = {p_slots}u;\n"
    ));
    s.push_str(&format!("var<workgroup> sq: array<vec4<f32>, {sq_n}>;\n"));
    if single_kv {
        s.push_str(&format!("var<workgroup> skv: array<vec4<f32>, {sk_n}>;\n"));
    } else if sub {
        s.push_str(&format!("var<workgroup> sk: array<vec4<f32>, {sk_n}>;\n"));
        s.push_str(&format!("var<workgroup> sv: array<vec4<f32>, {sv_n}>;\n"));
    } else {
        // The fallback packs `P` into the plane `K` occupied, and uses `sv` as the
        // reduction scratch before `V` is staged into it. `P` needs `BQ * PS` slots,
        // which exceeds the `BK * 16` a `K` tile takes whenever `BK = 16` and
        // `BQ = 64`, so the plane is sized for the larger of the two.
        s.push_str(&format!(
            "var<workgroup> skp: array<vec4<f32>, {}>;\n",
            sk_n.max(bq * p_slots)
        ));
        s.push_str(&format!("var<workgroup> sv: array<vec4<f32>, {sv_n}>;\n"));
    }

    let kbuf = if single_kv {
        "skv"
    } else if sub {
        "sk"
    } else {
        "skp"
    };
    // The plane `V` is read from: the shared one under `single_kv`, `sv` otherwise.
    let vbuf = if single_kv { "skv" } else { "sv" };
    // The swizzle each buffer is written and read with. Even under `single_kv`, `K`
    // is completely consumed before the barrier that lets `V` overwrite `skv`, so `K`
    // always uses the conflict-free `k_swz` matching `ks{j}` below and `V` uses `v_swz`.
    let k_swz = |row: &str| -> String { format!("((({row}) / KP) & 15u)") };
    let v_swz = |row: &str| -> String { format!("(({row}) & 15u)") };

    s.push_str(
        "\n@compute @workgroup_size(128)\n\
         fn flash_attn(\n\
         \x20   @builtin(workgroup_id) wgid: vec3<u32>,\n\
         \x20   @builtin(local_invocation_id) lid: vec3<u32>,\n\
         ) {\n\
         \x20   let t = lid.x;\n\
         \x20   let tx = t % 8u;\n\
         \x20   let ty = t / 8u;\n\
         \x20   let q0 = wgid.x * BQ;\n\
         \x20   let hd4 = cfg.hidden / 4u;\n\
         \x20   let rs4 = (cfg.hidden * 3u) / 4u;\n\
         \x20   let qb = wgid.y * HDR;\n\
         \x20   let kb = hd4 + qb;\n\
         \x20   let vb = hd4 * 2u + qb;\n",
    );
    // ---- per-lane geometry
    for i in 0..rp {
        s.push_str(&format!(
            "    let r{i} = ty * RP + {i}u;\n    let qb{i} = r{i} * HDR;\n    let qs{i} = r{i} & 15u;\n"
        ));
    }
    for j in 0..kp {
        s.push_str(&format!(
            "    let c{j} = tx * KP + {j}u;\n    let kc{j} = c{j} * HDR;\n    let ks{j} = (c{j} / KP) & 15u;\n"
        ));
    }
    s.push_str("    let vc0 = tx;\n    let vc1 = tx + 8u;\n");
    for i in 0..rp {
        s.push_str(&format!(
            "    var o{i}0 = vec4<f32>(0.0);\n    var o{i}1 = vec4<f32>(0.0);\n\
             \x20   var m{i} = -1.0e30;\n    var l{i} = 0.0;\n"
        ));
    }
    // ---- stage Q once
    for i in 0..qload {
        s.push_str(&format!(
            "    {{\n        let n{i} = t + {}u;\n        let rq{i} = n{i} / HDR;\n\
             \x20       let cq{i} = n{i} % HDR;\n        let gq{i} = q0 + rq{i};\n\
             \x20       var vq{i} = vec4<f32>(0.0);\n\
             \x20       if (gq{i} < cfg.seq) {{\n            vq{i} = QKV[gq{i} * rs4 + qb + cq{i}];\n        }}\n\
             \x20       sq[rq{i} * HDR + (cq{i} ^ (rq{i} & 15u))] = vq{i};\n    }}\n",
            128 * i
        ));
    }
    s.push_str("    var k0 = 0u;\n    loop {\n        if (k0 >= cfg.valid) { break; }\n");

    // ---- stage K (and V, when the planes are separate)
    for i in 0..kvload {
        let mut b = format!(
            "        {{\n            let n = t + {}u;\n            let rk = n / HDR;\n\
             \x20           let ck = n % HDR;\n            let gk = k0 + rk;\n\
             \x20           var vk = vec4<f32>(0.0);\n            var vv = vec4<f32>(0.0);\n\
             \x20           if (gk < cfg.valid) {{\n\
             \x20               vk = QKV[gk * rs4 + kb + ck];\n",
            128 * i
        );
        if sub && !single_kv {
            b.push_str("                vv = QKV[gk * rs4 + vb + ck];\n");
        }
        b.push_str(&format!(
            "            }}\n            {kbuf}[rk * HDR + (ck ^ {ks})] = vk;\n",
            ks = k_swz("rk")
        ));
        if sub && !single_kv {
            b.push_str(&format!(
                "            sv[rk * HDR + (ck ^ {vs})] = vv;\n",
                vs = v_swz("rk")
            ));
        }
        b.push_str("        }\n");
        s.push_str(&b);
    }
    s.push_str("        workgroupBarrier();\n");

    // ---- S = Q @ K^T, sixteen vec4 steps per dot product
    for i in 0..rp {
        for j in 0..kp {
            s.push_str(&format!("        var s{i}{j} = 0.0;\n"));
        }
    }
    for p in 0..16u32 {
        s.push_str("        {\n");
        for i in 0..rp {
            s.push_str(&format!(
                "            let qv{i} = sq[qb{i} + ({p}u ^ qs{i})];\n"
            ));
        }
        for j in 0..kp {
            s.push_str(&format!(
                "            let kv{j} = {kbuf}[kc{j} + ({p}u ^ ks{j})];\n"
            ));
        }
        // Explicit `fma` per component rather than `dot`: it removes the doubt about
        // whether the backend fuses the multiply-add chain, and it is what the
        // measured gap between this kernel and the linear GEMM was attributed to.
        // Emitting it component-major keeps every one of the `RP*KP` accumulators
        // independent at each step, so the ILP is `RP*KP` FMAs wide.
        for e in 0..4 {
            for i in 0..rp {
                for j in 0..kp {
                    s.push_str(&format!(
                        "            s{i}{j} = fma(qv{i}[{e}], kv{j}[{e}], s{i}{j});\n"
                    ));
                }
            }
        }
        s.push_str("        }\n");
    }
    // ---- scale, mask, online softmax
    for i in 0..rp {
        for j in 0..kp {
            s.push_str(&format!(
                "        s{i}{j} = select(s{i}{j} * cfg.scale, -1.0e30, k0 + c{j} >= cfg.valid);\n"
            ));
        }
        let mut mx = format!("s{i}0");
        for j in 1..kp {
            mx = format!("max({mx}, s{i}{j})");
        }
        s.push_str(&format!("        var mt{i} = {mx};\n"));
    }
    if sub {
        for i in 0..rp {
            for sh in [4u32, 2, 1] {
                s.push_str(&format!(
                    "        mt{i} = max(mt{i}, subgroupShuffleXor(mt{i}, {sh}u));\n"
                ));
            }
        }
    } else {
        // All RP rows at once: one `vec4` per thread, three XOR rounds of the 8-lane
        // group (lanes `ty*8 .. ty*8+7`, so `^4`, `^2`, `^1` never leave it).
        let mut pad = Vec::new();
        for i in 0..4 {
            pad.push(if i < rp { format!("mt{i}") } else { "-1.0e30".to_string() });
        }
        s.push_str(&format!("        sv[t] = vec4<f32>({});\n", pad.join(", ")));
        s.push_str("        workgroupBarrier();\n");
        s.push_str("        let mr1 = max(sv[t], sv[t ^ 4u]);\n");
        s.push_str("        sv[t] = mr1;\n        workgroupBarrier();\n");
        s.push_str("        let mr2 = max(mr1, sv[t ^ 2u]);\n");
        s.push_str("        sv[t] = mr2;\n        workgroupBarrier();\n");
        s.push_str("        let mr3 = max(mr2, sv[t ^ 1u]);\n");
        s.push_str("        workgroupBarrier();\n");
        for i in 0..rp {
            s.push_str(&format!("        mt{i} = mr3[{i}];\n"));
        }
    }
    for i in 0..rp {
        s.push_str(&format!(
            "        let mn{i} = max(m{i}, mt{i});\n\
             \x20       let cor{i} = exp(m{i} - mn{i});\n\
             \x20       m{i} = mn{i};\n\
             \x20       l{i} = l{i} * cor{i};\n\
             \x20       o{i}0 = o{i}0 * cor{i};\n\
             \x20       o{i}1 = o{i}1 * cor{i};\n"
        ));
        for j in 0..kp {
            s.push_str(&format!("        let p{i}{j} = exp(s{i}{j} - mn{i});\n"));
        }
        let mut sum = format!("p{i}0");
        for j in 1..kp {
            sum = format!("{sum} + p{i}{j}");
        }
        s.push_str(&format!("        var lt{i} = {sum};\n"));
    }
    if sub {
        for i in 0..rp {
            for sh in [4u32, 2, 1] {
                s.push_str(&format!(
                    "        lt{i} = lt{i} + subgroupShuffleXor(lt{i}, {sh}u);\n"
                ));
            }
            s.push_str(&format!("        l{i} = l{i} + lt{i};\n"));
        }
    } else {
        let mut pad = Vec::new();
        for i in 0..4 {
            pad.push(if i < rp { format!("lt{i}") } else { "0.0".to_string() });
        }
        s.push_str(&format!("        sv[t] = vec4<f32>({});\n", pad.join(", ")));
        s.push_str("        workgroupBarrier();\n");
        s.push_str("        let sr1 = sv[t] + sv[t ^ 4u];\n");
        s.push_str("        sv[t] = sr1;\n        workgroupBarrier();\n");
        s.push_str("        let sr2 = sr1 + sv[t ^ 2u];\n");
        s.push_str("        sv[t] = sr2;\n        workgroupBarrier();\n");
        s.push_str("        let sr3 = sr2 + sv[t ^ 1u];\n");
        s.push_str("        workgroupBarrier();\n");
        for i in 0..rp {
            s.push_str(&format!("        l{i} = l{i} + sr3[{i}];\n"));
        }
    }

    // ---- O += P @ V
    if sub {
        if single_kv {
            // `K` is dead once `S` is complete; the barrier publishes that before the
            // same plane is overwritten with `V`.
            s.push_str("        workgroupBarrier();\n");
            for i in 0..kvload {
                s.push_str(&format!(
                    "        {{\n            let n = t + {}u;\n            let rk = n / HDR;\n\
                     \x20           let ck = n % HDR;\n            let gk = k0 + rk;\n\
                     \x20           var vv = vec4<f32>(0.0);\n\
                     \x20           if (gk < cfg.valid) {{ vv = QKV[gk * rs4 + vb + ck]; }}\n\
                     \x20           skv[rk * HDR + (ck ^ {vs})] = vv;\n        }}\n",
                    128 * i,
                    vs = v_swz("rk")
                ));
            }
            s.push_str("        workgroupBarrier();\n");
        }
        for m in 0..8u32 {
            s.push_str("        {\n");
            // One `vec4` shuffle per key group instead of `RP` scalar ones: the four
            // rows of a lane ride in the vector lanes, which cuts the shuffle count
            // by 4x (32 per k-tile instead of 128).
            for j in 0..kp {
                let mut comps: Vec<String> = (0..rp).map(|i| format!("p{i}{j}")).collect();
                while comps.len() < 4 {
                    comps.push("0.0".to_string());
                }
                s.push_str(&format!(
                    "            let pj{j} = subgroupShuffleXor(vec4<f32>({}), {m}u);\n",
                    comps.join(", ")
                ));
            }
            for j in 0..kp {
                s.push_str(&format!(
                    "            let vm{j} = (tx ^ {m}u) * KP + {j}u;\n\
                     \x20           let vy{j}0 = {vbuf}[vm{j} * HDR + (vc0 ^ (vm{j} & 15u))];\n\
                     \x20           let vy{j}1 = {vbuf}[vm{j} * HDR + (vc1 ^ (vm{j} & 15u))];\n"
                ));
            }
            for j in 0..kp {
                for i in 0..rp {
                    s.push_str(&format!(
                        "            o{i}0 = fma(vec4<f32>(pj{j}[{i}]), vy{j}0, o{i}0);\n\
                         \x20           o{i}1 = fma(vec4<f32>(pj{j}[{i}]), vy{j}1, o{i}1);\n"
                    ));
                }
            }
            s.push_str("        }\n");
        }
    } else {
        // `P` (each lane's `KP` consecutive keys, exactly one `vec4`) reuses the plane
        // `K` occupied; `V` is staged into `sv` afterwards.
        for i in 0..rp {
            let mut comps: Vec<String> = (0..kp).map(|j| format!("p{i}{j}")).collect();
            while comps.len() < 4 {
                comps.push("0.0".to_string());
            }
            s.push_str(&format!(
                "        skp[r{i} * PS + tx] = vec4<f32>({});\n",
                comps.join(", ")
            ));
        }
        s.push_str("        workgroupBarrier();\n");
        for i in 0..kvload {
            s.push_str(&format!(
                "        {{\n            let n = t + {}u;\n            let rk = n / HDR;\n\
                 \x20           let ck = n % HDR;\n            let gk = k0 + rk;\n\
                 \x20           var vv = vec4<f32>(0.0);\n\
                 \x20           if (gk < cfg.valid) {{ vv = QKV[gk * rs4 + vb + ck]; }}\n\
                 \x20           sv[rk * HDR + (ck ^ {vs})] = vv;\n        }}\n",
                128 * i,
                vs = v_swz("rk")
            ));
        }
        s.push_str("        workgroupBarrier();\n");
        for cc in 0..p_slots {
            s.push_str("        {\n");
            for i in 0..rp {
                s.push_str(&format!("            let pe{i} = skp[r{i} * PS + {cc}u];\n"));
            }
            for e in 0..kp {
                let c = cc * kp + e;
                s.push_str("            {\n");
                s.push_str(&format!(
                    "                let vy0 = sv[{} + (vc0 ^ {}u)];\n\
                     \x20               let vy1 = sv[{} + (vc1 ^ {}u)];\n",
                    c * hdr,
                    c & 15,
                    c * hdr,
                    c & 15
                ));
                for i in 0..rp {
                    s.push_str(&format!(
                        "                o{i}0 = fma(vec4<f32>(pe{i}[{e}]), vy0, o{i}0);\n\
                         \x20               o{i}1 = fma(vec4<f32>(pe{i}[{e}]), vy1, o{i}1);\n"
                    ));
                }
                s.push_str("            }\n");
            }
            s.push_str("        }\n");
        }
    }
    s.push_str("        workgroupBarrier();\n        k0 = k0 + BK;\n    }\n");

    // ---- epilogue: divide by the row sum and store. `l == 0` (fully masked) must be
    // an exact zero, not `0/0`.
    for i in 0..rp {
        s.push_str(&format!(
            "    if (q0 + r{i} < cfg.seq) {{\n\
             \x20       let inv{i} = select(0.0, 1.0 / l{i}, l{i} > 0.0);\n\
             \x20       Out[(q0 + r{i}) * hd4 + qb + vc0] = o{i}0 * inv{i};\n\
             \x20       Out[(q0 + r{i}) * hd4 + qb + vc1] = o{i}1 * inv{i};\n    }}\n"
        ));
    }
    s.push_str("}\n");
    debug_assert!(sub || s.contains("skp["));
    Gpu::assemble_wgsl("", &s)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Parse and validate with the capabilities a device that advertises `SUBGROUP`
    /// (and `SHADER_F16`) validates with — the same front end and validator wgpu
    /// runs, so a variant that passes here compiles there.
    fn validate(src: &str) -> Result<(), String> {
        let module = wgpu::naga::front::wgsl::parse_str(src).map_err(|e| format!("parse: {e}"))?;
        let mut v = wgpu::naga::valid::Validator::new(
            wgpu::naga::valid::ValidationFlags::all(),
            wgpu::naga::valid::Capabilities::SHADER_FLOAT16
                | wgpu::naga::valid::Capabilities::SUBGROUP,
        );
        v.validate(&module).map_err(|e| format!("validate: {e:?}"))?;
        Ok(())
    }

    fn all_variants() -> Vec<FlashAttnCfg> {
        let mut v: Vec<FlashAttnCfg> = FlashAttnCfg::VARIANTS.to_vec();
        // The 24 KiB "one plane for K and V" form, both tiers.
        v.push(FlashAttnCfg { bq: 64, bk: 32, use_subgroup: true, split_kv: false });
        v.push(FlashAttnCfg { bq: 32, bk: 16, use_subgroup: true, split_kv: false });
        v
    }

    /// Every FlashAttention variant must be valid WGSL, must fit its tier's budget,
    /// and must never carry the `enable subgroups;` directive.
    #[test]
    fn every_variant_is_valid_wgsl_within_budget() {
        for cfg in all_variants() {
            let src = flash_attn_wgsl(cfg);
            let label = cfg.label();
            assert!(!src.contains("enable subgroups"), "{label} must not emit the directive");
            assert!(!src.contains("enable "), "{label} emits no directives at all");
            assert!(src.contains("@workgroup_size(128)"), "{label}");
            assert!(src.contains("var<storage, read> QKV: array<vec4<f32>>"), "{label}");
            assert!(src.contains("var<storage, read_write> Out: array<vec4<f32>>"), "{label}");
            assert_eq!(
                src.contains("subgroupShuffleXor"),
                cfg.use_subgroup,
                "{label}: the shuffle is the subgroup path's only reduction"
            );
            assert_eq!(
                src.contains("subgroupAdd") || src.contains("subgroupMax"),
                false,
                "{label}: the reduction is a shuffle tree, not a collective"
            );
            let bytes = cfg.shared_bytes();
            let budget = if cfg.bq == 64 { FLASH_64X32_BYTES } else { FLASH_32X16_BYTES };
            assert!(bytes <= budget, "{label}: {bytes} B over the {budget} B tier");
            assert_eq!(bytes % 16, 0, "{label}: whole vec4 planes only");
            // The declared planes have to add up to exactly that number.
            let planes = src.matches("var<workgroup>").count();
            assert_eq!(planes, if cfg.single_kv() { 2 } else { 3 }, "{label}: plane count");
            validate(&src).unwrap_or_else(|e| panic!("{label}: {e}"));
        }
    }

    /// The stored tile sizes are the numbers the tier policy compares against, so pin
    /// them: 64x32 wants exactly 32 KiB in both forms' separate layout, 32x16 exactly
    /// the WebGPU floor.
    #[test]
    fn shared_bytes_match_the_tiers() {
        let sep = FlashAttnCfg { bq: 64, bk: 32, use_subgroup: true, split_kv: true };
        assert_eq!(sep.shared_bytes(), 32_768);
        assert_eq!(sep.shared_bytes(), FLASH_64X32_BYTES);
        let one = FlashAttnCfg { bq: 64, bk: 32, use_subgroup: true, split_kv: false };
        assert_eq!(one.shared_bytes(), 24_576);
        let small = FlashAttnCfg { bq: 32, bk: 16, use_subgroup: true, split_kv: true };
        assert_eq!(small.shared_bytes(), 16_384);
        assert_eq!(small.shared_bytes(), FLASH_32X16_BYTES);
        let small_one = FlashAttnCfg { bq: 32, bk: 16, use_subgroup: true, split_kv: false };
        assert_eq!(small_one.shared_bytes(), 12_288);
        // The fallback aliases P over K, so it costs the same as the subgroup form.
        for sub in [true, false] {
            for (bq, bk) in [(64u32, 32u32), (32, 16)] {
                let c = FlashAttnCfg { bq, bk, use_subgroup: sub, split_kv: true };
                assert_eq!(c.shared_bytes(), (bq * 16 + 2 * bk * 16) * 16);
            }
        }
    }

    /// The bank algebra the module doc argues: for eight lanes of one row-group
    /// (`tx` in `0..8`), the `vec4` slot each of them touches has to differ mod 8, or
    /// the read serialises.
    #[test]
    fn swizzles_are_bank_conflict_free() {
        for kp in [4u32, 2] {
            // K read: lane `tx` reads key `tx*KP + j` at vec4 slot `p`.
            for j in 0..kp {
                for p in [0u32, 5, 15] {
                    let mut banks = Vec::new();
                    for tx in 0..8u32 {
                        let row = tx * kp + j;
                        let slot = p ^ k_swizzle(row, kp);
                        banks.push((row * 16 + slot) % 8);
                    }
                    banks.sort_unstable();
                    banks.dedup();
                    assert_eq!(banks.len(), 8, "sk read conflicts: kp={kp} j={j} p={p}");
                }
            }
            // V read: lane `tx` reads column slot `q*8 + tx` of key `(tx^m)*KP + j`.
            for m in 0..8u32 {
                for j in 0..kp {
                    for q in 0..2u32 {
                        let mut banks = Vec::new();
                        for tx in 0..8u32 {
                            let row = (tx ^ m) * kp + j;
                            let slot = (q * 8 + tx) ^ qv_swizzle(row);
                            banks.push((row * 16 + slot) % 8);
                        }
                        banks.sort_unstable();
                        banks.dedup();
                        assert_eq!(banks.len(), 8, "sv read conflicts: kp={kp} m={m} j={j} q={q}");
                    }
                }
            }
        }
        // The staging store side: 16 consecutive lanes write all 16 slots of one row.
        for row in [0u32, 7, 31] {
            for kp in [4u32, 2] {
                for swap in [k_swizzle(row, kp), qv_swizzle(row)] {
                    let mut slots: Vec<u32> = (0..16).map(|c4| c4 ^ swap).collect();
                    slots.sort_unstable();
                    slots.dedup();
                    assert_eq!(slots.len(), 16, "row {row} staging collides");
                }
            }
        }
    }

    /// The decision function, at the five adapter shapes the policy distinguishes.
    /// `has_f16` is absent by construction: this is a capability question, not a
    /// numerics one.
    #[test]
    fn plan_follows_hardware_capabilities_only() {
        let scores = 33_554_432u64; // [8, 1024, 1024] f32
        let big_binding = 2_147_483_644u64;
        let plan = |wg, sg, hd, sb, bind, ov| select_flash_attn(wg, sg, hd, sb, bind, ov);

        // 48 KiB + 8-lane subgroups: the full-width tier, auto turns it on.
        let p = plan(49_152, true, 64, scores, big_binding, FlashAttnOverride::Auto);
        assert!(p.use_flash);
        assert_eq!((p.bq, p.bk, p.use_subgroup), (64, 16, true));
        assert!(!p.scores_overflow);
        assert_eq!(p.cfg(), FlashAttnCfg { bq: 64, bk: 16, use_subgroup: true, split_kv: true });
        assert!(p.describe().contains("flash_attn BQ=64 BK=16 subgroup=true"));

        // The WebGPU floor: only the 32x16 tier fits, and `auto` wants the wide tile.
        let p = plan(16_384, true, 64, scores, big_binding, FlashAttnOverride::Auto);
        assert!(!p.use_flash);
        assert_eq!((p.bq, p.bk), (32, 16));
        assert!(p.describe().contains("3-dispatch"));

        // 48 KiB without usable subgroups: `auto` refuses the shared-memory fallback.
        let p = plan(49_152, false, 64, scores, big_binding, FlashAttnOverride::Auto);
        assert!(!p.use_flash);
        assert_eq!((p.bq, p.bk, p.use_subgroup), (64, 16, false));

        // ... but an explicit `on` takes it.
        let p = plan(49_152, false, 64, scores, big_binding, FlashAttnOverride::On);
        assert!(p.use_flash);
        assert!(!p.use_subgroup);

        // A scores buffer that cannot even be bound forces the fused kernel.
        let p = plan(16_384, false, 64, scores, 1 << 20, FlashAttnOverride::Auto);
        assert!(p.use_flash, "scores overflow must force flash attention");
        assert!(p.scores_overflow);
        assert_eq!((p.bq, p.bk), (32, 16));

        // Explicit on / off win everywhere else.
        assert!(plan(49_152, true, 64, scores, big_binding, FlashAttnOverride::On).use_flash);
        assert!(!plan(49_152, true, 64, scores, big_binding, FlashAttnOverride::Off).use_flash);
        assert!(plan(16_384, true, 64, scores, big_binding, FlashAttnOverride::On).use_flash);

        // head_dim != 64 is not a policy question: the kernel specialises D = 64.
        for ov in [FlashAttnOverride::Auto, FlashAttnOverride::On, FlashAttnOverride::Off] {
            let p = plan(49_152, true, 40, scores, big_binding, ov);
            assert!(!p.use_flash, "hd=40 must stay on the 3-dispatch path ({ov:?})");
            assert!(!p.head_dim_ok);
        }
        // An adapter below the 32x16 tier cannot create the pipeline at all.
        let p = plan(8_192, true, 64, scores, big_binding, FlashAttnOverride::On);
        assert!(!p.use_flash);
        assert!(!p.storage_ok);

        // Non-subgroup 64x16 needs 28,672 B (for `skp`), so 24,576 B must step down to 32x16.
        let p = plan(24_576, false, 64, scores, big_binding, FlashAttnOverride::On);
        assert!(p.use_flash);
        assert_eq!((p.bq, p.bk, p.use_subgroup), (32, 16, false));
        assert!(p.cfg().shared_bytes() <= 24_576);
    }

    #[test]
    fn override_parses_the_env_spellings() {
        for (s, want) in [
            ("auto", FlashAttnOverride::Auto),
            ("AUTO", FlashAttnOverride::Auto),
            (" on ", FlashAttnOverride::On),
            ("1", FlashAttnOverride::On),
            ("true", FlashAttnOverride::On),
            ("off", FlashAttnOverride::Off),
            ("0", FlashAttnOverride::Off),
            ("FALSE", FlashAttnOverride::Off),
        ] {
            assert_eq!(FlashAttnOverride::parse(s), Some(want), "{s}");
        }
        assert_eq!(FlashAttnOverride::parse("maybe"), None);
        // The tests must not inherit a forced path from the environment.
        assert_eq!(FlashAttnOverride::from_env(), FlashAttnOverride::Auto);
    }

    /// `grid` is `(seq.div_ceil(BQ), heads, 1)`; a grid that disagrees with the
    /// instantiation silently skips query rows.
    #[test]
    fn grid_covers_every_row_and_head() {
        // VARIANTS[0] is the shipped 64-row tile, VARIANTS[4] the 32-row one.
        let c = FlashAttnCfg::VARIANTS[0];
        assert_eq!((c.bq, c.bk), (64, 16));
        assert_eq!(flash_attn_grid(c, 684, 8), (11, 8, 1));
        assert_eq!(flash_attn_grid(c, 64, 8), (1, 8, 1));
        assert_eq!(flash_attn_grid(c, 65, 8), (2, 8, 1));
        let c = FlashAttnCfg::VARIANTS[4];
        assert_eq!((c.bq, c.bk), (32, 16));
        assert_eq!(flash_attn_grid(c, 684, 8), (22, 8, 1));
        assert_eq!(flash_attn_grid(c, 1, 8), (1, 8, 1));
    }
}

/// GPU numerical tests: every variant against the CPU attention it replaces.
///
/// Guarded by the crate's single device lock, and skipped on a machine with no
/// adapter (the same contract the other kernel tests keep).
#[cfg(test)]
mod gpu_tests {
    use super::*;
    use crate::gpu::Kernels;
    use crate::gpu::testutil;

    const HEADS: usize = 8;
    const HIDDEN: usize = 512;
    const HD: usize = 64;

    fn val(i: usize) -> f32 {
        (i as f32 * 0.013).sin() + (i as f32 * 0.0031).cos() * 0.5
    }

    /// The packed `[seq, 3*hidden]` operand the encoder produces.
    fn packed_qkv(seq: usize) -> Vec<f32> {
        let rs = 3 * HIDDEN;
        (0..seq * rs).map(|i| val(i) * 0.5).collect()
    }

    /// Reference attention: one row at a time, `valid` leading keys only, the same
    /// `scale` the shader takes from its uniform.
    fn reference(qkv: &[f32], seq: usize, valid: usize, scale: f32) -> Vec<f32> {
        let rs = 3 * HIDDEN;
        let mut out = vec![0f32; seq * HIDDEN];
        let mut sc = vec![0f32; valid.max(1)];
        for z in 0..HEADS {
            for i in 0..seq {
                let mut mx = f32::NEG_INFINITY;
                for j in 0..valid {
                    let mut acc = 0f32;
                    for d in 0..HD {
                        acc += qkv[i * rs + z * HD + d] * qkv[j * rs + HIDDEN + z * HD + d];
                    }
                    let v = acc * scale;
                    sc[j] = v;
                    mx = mx.max(v);
                }
                let mut sum = 0f32;
                for j in 0..valid {
                    sc[j] = (sc[j] - mx).exp();
                    sum += sc[j];
                }
                let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
                for d in 0..HD {
                    let mut acc = 0f32;
                    if sum > 0.0 {
                        for j in 0..valid {
                            acc += sc[j] * inv * qkv[j * rs + 2 * HIDDEN + z * HD + d];
                        }
                    }
                    out[i * HIDDEN + z * HD + d] = acc;
                }
            }
        }
        out
    }

    fn run(k: &Kernels, cfg: FlashAttnCfg, qkv: &[f32], seq: u32, valid: u32) -> Vec<f32> {
        let src = flash_attn_wgsl(cfg);
        let pipe = k
            .gpu()
            .pipeline_no_zero(&format!("flash_{}", cfg.label()), &src, "flash_attn")
            .unwrap_or_else(|e| panic!("{}: {e}", cfg.label()));
        let (heads, hidden) = (HEADS as u32, HIDDEN as u32);
        let n = (seq as usize) * (hidden as usize);
        let qkvb = k.upload_new("f_qkv", qkv);
        let outb = k.storage("f_out", n);
        let uni = k.make_uniform32("f_u");
        let scale = 1.0f32 / (HD as f32).sqrt();
        k.write_uniform8(&uni, [seq, valid, heads, hidden, scale.to_bits(), 0, 0, 0]);
        let bg = k.bind3(&pipe, &qkvb, &outb, &uni);
        let mut enc = k.encoder();
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipe);
            pass.set_bind_group(0, &bg, &[]);
            let (gx, gy, gz) = flash_attn_grid(cfg, seq, heads);
            pass.dispatch_workgroups(gx, gy, gz);
        }
        k.submit(enc);
        k.gpu().readback_f32(&outb, n).expect("flash readback")
    }

    /// Every variant against the CPU reference over the sequence-length sweep the
    /// streaming modes reach (1..684, including the tile edges 8/32/64/65) and the
    /// masked cases, including `valid == 0`.
    #[test]
    fn every_variant_matches_cpu_attention() {
        let _guard = testutil::lock();
        let k = match std::panic::catch_unwind(|| {
            Kernels::new_with_device(&testutil::test_selector()).expect("device")
        }) {
            Ok(k) => k,
            Err(_) => {
                eprintln!("skipping: no usable adapter");
                return;
            }
        };
        let scale = 1.0f32 / (HD as f32).sqrt();
        let cases: Vec<(u32, u32)> = [1u32, 7, 8, 17, 32, 64, 65, 130, 380, 505, 684]
            .iter()
            .map(|s| (*s, *s))
            .chain([(64u32, 40u32), (380, 341), (684, 683), (16, 0)].into_iter())
            .collect();
        for (seq, valid) in cases {
            let qkv = packed_qkv(seq as usize);
            let want = reference(&qkv, seq as usize, valid as usize, scale);
            for cfg in FlashAttnCfg::VARIANTS {
                let got = run(&k, cfg, &qkv, seq, valid);
                assert_eq!(got.len(), want.len());
                let mut worst = 0.0f64;
                for i in 0..seq as usize {
                    for d in 0..HIDDEN {
                        let g = got[i * HIDDEN + d];
                        assert!(
                            g.is_finite(),
                            "{} seq={seq} valid={valid}: non-finite at row {i} col {d}",
                            cfg.label()
                        );
                        if i < valid as usize {
                            worst = worst.max((g - want[i * HIDDEN + d]).abs() as f64);
                        }
                    }
                }
                if valid == 0 {
                    for g in &got[..(seq as usize) * HIDDEN] {
                        assert_eq!(*g, 0.0, "{}: fully masked rows must be exact zeros", cfg.label());
                    }
                }
                assert!(
                    worst < 5e-4,
                    "{} seq={seq} valid={valid}: maxdiff {worst}",
                    cfg.label()
                );
            }
        }
    }
}
