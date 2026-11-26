//! The GEMM WGSL template and wave-tile selection.
//!
//! The tile shape is a parameter so the attention pipeline can ask for the same
//! kernel with differently-shaped tiles without a second, differently-shaped
//! shader; see the long doc on [`gemm_wgsl_t`] for the measured trade-offs.

/// GEMM output tile: 8×16 threads × 16×8 registers = 128×128.
pub const GEMM_BM: u32 = 128;
pub const GEMM_BN: u32 = 128;
/// Row tile of the *linear* GEMM dispatch, which `GEMM_BM=64` shrinks to 64 (a
/// 4×8 register tile) so the grid reaches 2·gx·gy128 tiles and the ragged last
/// wave is a smaller share of the work. The strided attention kernels keep
/// `GEMM_BM` — they are separate pipelines and their workgroups are sized by the
/// head layout, not by this choice.
///
/// Cached, and that is not a micro-optimisation: this sits on the per-dispatch
/// path (~190 calls per step), and a plain `std::env::var` there allocates a
/// `String` and walks the whole environment. Leaving it uncached cost ~10% of
/// end-to-end RTFx — more than the kernel change was worth.
pub fn gemm_bm() -> u32 {
    static BM: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *BM.get_or_init(|| match std::env::var("GEMM_BM").ok().as_deref() {
        Some("64") => 64,
        _ => GEMM_BM,
    })
}

/// fp32 port of the qwen3-asr prefill GEMM: 128×128 tile, 8×8 registers,
/// BK=16, shared tile stored as k-major `vec4` chunks (four rows at one k).
/// `C[m,n] = A[m,k] @ W[n,k]^T (+ bias)`.
///
/// The staging side loads *four rows at one k* with scalar loads and packs them
/// into one `vec4` store. That looks badly uncoalesced — a warp instruction
/// touches 16 distinct 32-byte sectors — and it was worth trying to fix: a
/// replacement that loads 4(row) × 4(k) blocks with coalesced `vec4` loads along
/// k and transposes them in registers measured **0.71 TFLOP/s against this
/// kernel's 0.85**, and 1.65 s against 1.06 s on the real offline tower. Widening
/// the register tile to 16×8 (0.75 B/FMA of shared traffic instead of 1.0, so
/// shared bandwidth is no longer the limit) was also slower, 0.67. Occupancy wins
/// here: 8×8 at 64 accumulators is the only shape measured that holds enough
/// warps per SM to cover the barrier and global-load latency. Do not re-try the
/// coalesced-staging rewrite without new evidence.
///
/// The one staging/read fix that did land: the B tile is consumed by `tx`, so
/// group `v` of thread `tx` takes shared slot `v * TX + tx` rather than
/// `tx * VGN + v`. The contiguous grouping put lanes 0 and 4 of every 8-lane phase
/// on the same four banks.
///
/// The tile shape is a parameter so the attention pipeline can ask for the same
/// kernel with a 128×**64** output tile (`PV` only ever has 64 columns per head)
/// without a second, differently-shaped shader. `strided` swaps the assumed
/// `row_stride == k` layout for explicit `a_rs` / `a_base` / `a_cs` / `w_rs` /
/// `w_base` / `w_cs` / `c_rs` / `c_base` so Q and K can be read straight out of
/// the `[seq, heads*hd]` activation layout instead of being repacked first.
///
/// The non-strided instantiation emits the exact index expressions the linear
/// layers were validated with; the shared-memory layout is the same k-major
/// `vec4` arrangement, so its results are bit-identical.
/// Tile shape and layout flags for one GEMM instantiation.
///
/// `bm`/`bn` are the *output* tile (`bm = 16 * tm`), `bk` the k-tile, and the three
/// flags are the layout choices [`gemm_wgsl_bk`] understands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LinearGemmConfig {
    pub tm: usize,
    pub tn: usize,
    pub bm: usize,
    pub bn: usize,
    pub bk: usize,
    pub padcoal: bool,
    pub dbuf: bool,
    pub half_split: bool,
}

impl LinearGemmConfig {
    fn new(tm: usize, tn: usize, bk: usize, padcoal: bool, dbuf: bool) -> Self {
        let bm = 16 * tm;
        let bn = 16 * tn;
        // Half-split needs `BN == 128` to have two 64-wide halves and `TN == 8` to
        // fill one; `TM` may be 8 (128x128) or 4 (64x128).
        let half_split = tn == 8 && bn == 128 && (tm == 8 || tm == 4);
        // `padcoal`'s lane map assigns four slots per warp, so it only expresses the
        // 32-slot planes a 128x128 tile has.
        let padcoal = padcoal && bm == 128 && bn == 128 && half_split;
        Self { tm, tn, bm, bn, bk, padcoal, dbuf, half_split }
    }

    pub fn shared_bytes(&self) -> usize {
        gemm_shared_bytes(self.bm, self.bn, self.bk, self.padcoal, self.dbuf)
    }
}

/// Workgroup storage a GEMM instantiation needs: `A4 + B4`, 16 B per `vec4`.
///
/// This is the number that has to fit `max_compute_workgroup_storage_size`. WebGPU
/// guarantees only 16 KiB, while the padded 128x128x16 tile all the measurements in
/// this file were taken on needs 16,896 B — 512 B over the floor, which is why the
/// tuned port cannot even create its pipeline on a conformant 16 KiB adapter.
pub fn gemm_shared_bytes(bm: usize, bn: usize, bk: usize, padcoal: bool, dbuf: bool) -> usize {
    let aq = bm / 4;
    let bq = bn / 4;
    let (ast, bst) = if padcoal { (aq + 1, bq + 1) } else { (aq, bq) };
    let nbuf = if dbuf { 2 } else { 1 };
    (bk * ast + bk * bst) * nbuf * 16
}

/// Workgroup storage of the tuned 128x128x16 padded tile.
pub const DEFAULT_WG_STORAGE: u32 = 16_896;

/// Ceiling for the compact fallback tile: comfortably under the 16 KiB floor, so a
/// driver that reports exactly 16,384 B still has room for its own book-keeping.
pub const COMPACT_WG_STORAGE: usize = 12_288;

/// Pick the linear-layer tile that fits `max_wg_storage`.
///
/// * `>= 16,896 B` (a desktop Vulkan adapter reports 32–64 KiB) keeps the tuned
///   128x128x16 tile with `padcoal` on, or 64x128x16 when `GEMM_BM=64` asks for it.
/// * `< 16,896 B` (the WebGPU 16 KiB floor) disables `padcoal` and `dbuf` and drops
///   to 64x128x16 = 12,288 B — under the floor *and* still satisfying the staging
///   lane-map assert (`aq = 16`, `tpi = 16`, `sga = 1`).
/// * a double-buffering request that does not fit falls back to `dbuf = false`
///   instead of failing pipeline creation.
pub fn select_linear_gemm_config(
    max_wg_storage: u32,
    want_bm64: bool,
    want_bk: usize,
    want_dbuf: bool,
    want_padcoal: bool,
) -> LinearGemmConfig {
    let (tm, tn) = if want_bm64 { (4, 8) } else { (8, 8) };
    let limit = max_wg_storage as usize;
    if limit < DEFAULT_WG_STORAGE as usize {
        let bk = want_bk.min(16);
        let mut cfg = LinearGemmConfig::new(4, 8, bk, false, false);
        if cfg.shared_bytes() > limit {
            cfg = LinearGemmConfig::new(4, 4, bk, false, false);
        }
        debug_assert!(cfg.shared_bytes() <= COMPACT_WG_STORAGE);
        return cfg;
    }
    let mut cfg = LinearGemmConfig::new(tm, tn, want_bk, want_padcoal, want_dbuf);
    if cfg.shared_bytes() > limit {
        cfg = LinearGemmConfig::new(cfg.tm, cfg.tn, cfg.bk, cfg.padcoal, false);
    }
    if cfg.shared_bytes() > limit {
        cfg = LinearGemmConfig::new(cfg.tm, cfg.tn, cfg.bk, false, false);
    }
    if cfg.shared_bytes() > limit {
        cfg = LinearGemmConfig::new(4, 8, cfg.bk.min(16), false, false);
    }
    if cfg.shared_bytes() > limit {
        cfg = LinearGemmConfig::new(4, 4, cfg.bk.min(16), false, false);
    }
    cfg
}

/// The same selection for the two strided attention GEMMs.
///
/// QK is 128x128x16 (16,384 B) and PV 128x64x16 (12,288 B) on a desktop adapter. On
/// a 16 KiB adapter QK drops to 64x64x16 (8,192 B), and PV drops to the same tile
/// when even its own does not fit. Double buffering is dropped before any tile is
/// shrunk.
pub fn select_strided_gemm_config(
    max_wg_storage: u32,
    want_tm: usize,
    want_tn: usize,
    want_bk: usize,
    want_dbuf: bool,
) -> LinearGemmConfig {
    let limit = max_wg_storage as usize;
    let mut cfg = LinearGemmConfig::new(want_tm, want_tn, want_bk, false, want_dbuf);
    if cfg.shared_bytes() > limit {
        cfg = LinearGemmConfig::new(cfg.tm, cfg.tn, cfg.bk, false, false);
    }
    if cfg.shared_bytes() > limit {
        cfg = LinearGemmConfig::new(cfg.tm, cfg.tn, cfg.bk.min(16), false, false);
    }
    if cfg.shared_bytes() > limit {
        cfg = LinearGemmConfig::new(4, 4, cfg.bk.min(16), false, false);
    }
    cfg
}

/// Emit the WGSL for one instantiation. `GEMM_ABLATE`, `GEMM_LDSPI` and `GEMM_PIPE`
/// are still read here: they are kernel ablations, not tile choices.
///
/// `BK` is only tunable for the linear instantiation *by default*: the strided ones
/// have `k == head_dim` (QK) or `k == seq` (PV), neither of which is a multiple of
/// `BK` in general, and the kernel carries no per-element k guard.
///
/// `GEMM_BK_STRIDED` opts in anyway, and it is safe for both after all: the staging
/// load is guarded (`if (... && ka < g.k) la = 0.0`) and the store copies those zeros
/// into the shared tile, so a k-tile that runs past the end of K multiplies by zero
/// and contributes nothing. What it costs is the wasted FFMA of the overhang. The
/// motivation is that QK's `k == head_dim == 64` gives only 4 k-tiles at BK = 16, so
/// the two `workgroupBarrier`s per k-tile are amortised over 8x less work than in the
/// linear GEMM (`k == 512`, 32 k-tiles) -- which is the whole of the measured
/// QK-vs-PV gap (0.449 vs 0.655 TFLOP/s, PV having 24 k-tiles to QK's 4).
pub(crate) fn gemm_wgsl_cfg(cfg: &LinearGemmConfig, strided: bool) -> String {
    let abl: u8 = std::env::var("GEMM_ABLATE").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    let lds_pipe = std::env::var_os("GEMM_LDSPI").is_some();
    let pipe = std::env::var_os("GEMM_PIPE").is_some();
    gemm_wgsl_bk(
        cfg.tm, cfg.tn, strided, abl, lds_pipe, cfg.bk, cfg.half_split, cfg.dbuf, pipe,
        cfg.padcoal,
    )
}

/// `half_split` moves a thread's 8x8 register tile to the two 4-wide halves of the
/// 128x128 output tile (rows `4ty..+3` and `64+4ty..+3`) instead of one 8-wide run.
/// Both the packed and the half-split form read one `vec4` per operand per k-step
/// and both satisfy the staging invariant "shared slot `c` holds rows `4c..4c+3`",
/// so **the staging path is identical** -- only the read-side slot and the epilogue
/// row/column change. The reason it pays: packed, a warp's first eight lanes read
/// slots `2tx`, i.e. float4 indices 0,2,4,...,14, which is bank groups
/// 0,8,16,24 twice over -> 4-way conflict. Half-split reads slots `tx` and
/// `tx+16`, so those same eight lanes cover float4 indices 0..7 = all 32 banks.
/// Measured on sm_61 (see HANDOFF.md): +11% alone, +26% together with BK=8 and a
/// second shared buffer. Requires `tm == tn == 8` (BM = BN = 128).
///
/// `padcoal` (`GEMM_NOPADCOAL` turns it off) is default **on**: the WGSL port of
/// `v25` in sgemm_hs.cu -- a padded plane stride plus the one staging lane map
/// that padding makes possible. See the long comment on it below for the bank
/// algebra and for the premise round 16's exclusion proof was missing. Bit-exact
/// with the old path on all eight `GEMM_CHECK` shapes, and **+6..8% TFLOP/s across
/// the whole seq sweep** (six interleaved rounds, order swapped, no overlap at any
/// seq): 0.565 / 1.058 / 1.087 / 1.080 / 1.105 / 1.002 -> 0.613 / 1.117 / 1.163 /
/// 1.160 / 1.175 / 1.073 TFLOP/s for seq 64 / 128 / 256 / 380 / 512 / 684.
pub(crate) fn gemm_wgsl_bk(tm: usize, tn: usize, strided: bool, abl: u8, lds_pipe: bool, bk: usize, half_split: bool, dbuf: bool, pipe: bool, padcoal: bool) -> String {
    const TX: usize = 16;
    // BK is pinned at 16: the staging lane map is `kid = (pos/128)*(BK/2) + (pos%128)/16`
    // with two float4 stores per thread, which tiles exactly 16 k-planes x 32 slots.
    // BK = 8 would make the second half address planes 8..11, i.e. past the tile.
    let vgm = tm / 4;
    let vgn = tn / 4;
    let bm = TX * tm;
    let bn = TX * tn;
    let aq = bm / 4;
    let bq = bn / 4;
    // Half-split needs `BN == 128` to have two 64-wide halves, and `TN == 8` to
    // fill one. `TM` may be 8 (128x128) or 4 (the `GEMM_BM=64` probe, where the
    // row side only ever emits the `i < 4` branch), and `VG_M` then collapses to a
    // single `vec4` read at slot `ty` -- which is exactly slot 0..15 of the 16-slot
    // A tile, so the "slot c holds rows 4c..4c+3" invariant still holds.
    let half = half_split && tn == 8 && bn == 128 && (tm == 8 || tm == 4);
    // `padcoal` (`GEMM_PADCOAL`) is the WGSL port of kernel `v25` in sgemm_hs.cu,
    // and it is the port of the *corrected* version of the write/read mutual
    // exclusion, not of the one recorded in round 16.
    //
    // Round 16 proved that for a tile whose plane stride is exactly 32 the two
    // sides of the shared tile cannot both be conflict-free: the *store* wants
    // `f mod 8` to follow the lane, the *read* wants it to follow the slot, and
    // with a stride of 32 (== 0 mod 8) the two are the same quantity. That proof
    // is correct **as stated** -- and that is exactly the hole: it assumed the
    // stride is 32. Pad the plane stride to 33 and the two separate again:
    //
    //   store  f = plane*33 + slot, lanes 0..7 of a warp have eight distinct
    //          planes at one slot, so f mod 8 = (plane + slot) = 0..7
    //   read   f = q*33 + slot,  half-split makes the A side a broadcast and
    //          gives the B side slot = tx = 0..7, so f mod 8 = (q + tx) = 0..7
    //
    // Both are then conflict-free at the same time, which is what unlocks the
    // coalesced staging map (`GEMM_COAL`, measured -10% in WGSL because its
    // stores went 8 ways). With the pad they do not. Measured on sm_61 as
    // `v25`: bit-identical to `v0` on all four shapes, 48.1% -> 58.6% of cuBLAS
    // (+21.7%), stable over three rounds, and nothing in it changes the
    // instruction count -- v23 had already attributed 10.5 of those points to
    // halving the sector count alone.
    //
    // Gated to the 128x128 non-strided shape, which is the only one whose tile
    // has 32 slots per plane: the map assigns 4 slots per warp, so it cannot
    // tile a 64-row or 64-column tile (`aq`/`bq` of 16).
    let padcoal = padcoal && !strided && bm == 128 && bn == 128 && half;
    let astride = if padcoal { aq + 1 } else { aq };
    let bstride = if padcoal { bq + 1 } else { bq };
    // `dbuf` gives the shared tile two buffers. Writing buffer `buf^1` while every
    // thread is still reading `buf` is safe because the single barrier at the end of
    // the previous iteration already separated the reads of `buf^1` from these
    // writes, so one barrier per k-tile suffices instead of two.
    let nak = bk * astride;
    let nbk = bk * bstride;
    let nbuf = if dbuf { 2usize } else { 1usize };
    let nak_n = nak * nbuf;
    let nbk_n = nbk * nbuf;
    // Staging lane map. 256 threads each stage `sgroups` 4-row groups, so a k-plane
    // is covered by `TPI = 256/BK` threads and each of them owns `Q/TPI` slots.
    //   BK = 16: TPI 16, 2 groups -> plane = pos/16, slot = (pos%16)*2 + v   (was
    //            `(pos>>7)*(BK/2) + (pos&127)/16` and `((pos&127)%16)*VGM`; the two
    //            forms are identical for BK = 16, so this is not a behaviour change)
    //   BK =  8: TPI 32, 1 group  -> plane = pos/32, slot = pos%32
    // The old hardcoded form only ever tiled 16 planes x 32 slots; at BK = 8 the
    // second half addressed planes 8..11, past the end of the tile.
    //
    // `padcoal` uses the third map, the one `v25` needs: the plane is the *lane*
    // (`pos % 8`) and the slot is the *warp* (`4*(pos/32) + (pos/8 % 4)`), with
    // each thread's `sga = BK/8` groups walking eight planes apart rather than
    // one slot apart. `pos/8 % 4 == (pos % 32) / 8`, so this is the same thing
    // `v25` writes as `s0 = 4*w + (p >> 3)` with `w = pos/32`. One warp covers
    // four slots x eight consecutive k, so a staging load touches four sectors
    // (4 rows x 32 B) instead of 32 and every byte fetched is used -- the
    // coalescing win that `GEMM_COAL` could not keep, because without the pad
    // these stores go 8 ways. Bijective on 16 planes x 32 slots: for a fixed
    // plane the 32 `pos` values with `pos % 8 == plane % 8` and `v == plane / 8`
    // sweep `j = pos / 8` over 0..31 and hit every slot exactly once.
    //
    // `coalesce` flips which axis the 32 lanes of a warp spread over. The original
    // map gives one warp 16 *rows* at 2 adjacent k, so every scalar load retires
    // 16 sectors carrying 8 B each -- a quarter of what the sector moved. But the
    // k-planes of a tile are 16 *consecutive* floats of one row in global memory, so
    // swapping the roles (plane = pos % TPI, slot = pos / TPI, v groups strided by
    // BK) puts 16 lanes on 16 consecutive k of two rows: two full sectors per load.
    //
    // It is correct, bit-exact on all eight GEMM_CHECK shapes, and **+6% on sm_61**,
    // but it is **-10% under WGSL/Vulkan** (three interleaved rounds, every seq in the
    // sweep), so it ships off. The reason is a structural conflict, not tuning: the
    // shared tile is a `plane x slot` matrix and a warp can only be contiguous along
    // one of those axes. The *store* side wants 16 planes x 2 slots contiguous, i.e.
    // slot-major `A4[slot*BK+plane]`; the *read* side wants 32 slots contiguous, i.e.
    // plane-major `A4[plane*AST+slot]`. The swapped map is slot-major, so its stores go
    // 8 ways (vec4 indices 0,32,64,...,224, 512 B apart) and the global win is smaller
    // than the store loss. Keeping the store bank-conflict-free by transposing the
    // tile instead (slot-major) was measured on sm_61 as the kernel `v15` in
    // sgemm_hs.cu: -60%, because the read side then walks 256 B per step. The two
    // requirements are mutually exclusive, so 8B/32B = 25% is the ceiling for this
    // layout and the existing map already sits on it. **This paragraph is what
    // `padcoal` overturns** -- not the mutual exclusion itself, which still holds
    // for an unpadded stride, but the conclusion that the layout has to stay
    // plane-major with a 32-stride. Re-deriving this costs a day; don't re-try
    // `GEMM_COAL` on its own, and don't re-derive the exclusion without checking
    // whether the stride is still 32.
    // `tpi` is the threads that cover one k-plane, and it must not exceed the
    // number of slots in that plane or the lane map cannot tile the tile. BK=8
    // makes `tpi = 32`, which is fine for the 128-wide instantiations
    // (`aq = bq = 32`) but **not** for `gemm_n64` (128x64, `bq = 16`): the
    // assert below fires at pipeline creation. So `GEMM_BK=8` does not currently
    // run at all -- whatever BK=8 numbers exist in the history predate that
    // conflict and cannot be reproduced from this tree.
    let tpi = 256 / bk;
    let coalesce = !padcoal
        && !strided
        && std::env::var_os("GEMM_COAL").is_some()
        && aq % bk == 0
        && bq % bk == 0;
    let (sga, sgb) = if padcoal {
        (bk / 8, bk / 8)
    } else if coalesce {
        (aq / bk, bq / bk)
    } else {
        (aq / tpi, bq / tpi)
    };
    assert!(
        if padcoal {
            bk % 8 == 0 && 256 * sga == bk * aq && 256 * sgb == bk * bq
        } else if coalesce {
            bk * sga == aq && bk * sgb == bq
        } else {
            tpi * sga == aq && tpi * sgb == bq
        },
        "staging lane map does not tile the shared tile"
    );
    // A element: row `r`, k `k`. Non-strided is `r * g.k + k`.
    let a_idx = |r: &str, k: &str| -> String {
        if strided {
            format!("({r}) * g.a_rs + abase + ({k}) * g.a_cs")
        } else {
            format!("({r}) * g.k + ({k})")
        }
    };
    let w_idx = |r: &str, k: &str| -> String {
        if strided {
            format!("({r}) * g.w_rs + wbase + ({k}) * g.w_cs")
        } else {
            format!("({r}) * g.k + ({k})")
        }
    };
    let c_idx = |r: &str, n: &str| -> String {
        if strided {
            format!("({r}) * g.c_rs + cbase + ({n})")
        } else {
            format!("({r}) * g.n + ({n})")
        }
    };

    let mut s = String::new();
    if strided {
        s.push_str(
            "struct G { m: u32, n: u32, k: u32, a_rs: u32, a_base: u32, a_cs: u32, a_zs: u32,\
             w_rs: u32, w_base: u32, w_cs: u32, w_zs: u32, c_rs: u32, c_base: u32, c_zs: u32,\
             flags: u32, _pad: u32 }\n",
        );
    } else {
        s.push_str("struct G { m: u32, n: u32, k: u32, has_bias: u32 }\n");
    }
    s.push_str(
        "@group(0) @binding(0) var<storage, read> A: array<f32>;\n\
         @group(0) @binding(1) var<storage, read> W: array<f32>;\n\
         @group(0) @binding(2) var<storage, read> Bias: array<f32>;\n\
         @group(0) @binding(3) var<storage, read_write> C: array<f32>;\n\
         @group(0) @binding(4) var<uniform> g: G;\n",
    );
    s.push_str(&format!(
        "const BM: u32 = {bm}u;\nconst BN: u32 = {bn}u;\nconst BK: u32 = {bk}u;\nconst TPI: u32 = {tpi}u;\n\
         const TM: u32 = {tm}u;\nconst TN: u32 = {tn}u;\n\
         const VGM: u32 = {vgm}u;\nconst VGN: u32 = {vgn}u;\n\
         const AST: u32 = {astride}u;\nconst BST: u32 = {bstride}u;\n\
         var<workgroup> A4: array<vec4<f32>, {nak_n}>;\n\
         var<workgroup> B4: array<vec4<f32>, {nbk_n}>;\n"
    ));
    let zbases = if strided {
        "let abase = g.a_base + wgid.z * g.a_zs;\nlet wbase = g.w_base + wgid.z * g.w_zs;\nlet cbase = g.c_base + wgid.z * g.c_zs;\n"
    } else {
        ""
    };
    s.push_str(&format!(
        "@compute @workgroup_size(16, 16)\n\
         fn gemm(@builtin(workgroup_id) wgid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {{\n\
         let tx = lid.x;\nlet ty = lid.y;\n\
         let m0 = wgid.y * BM;\nlet n0 = wgid.x * BN;\n{zbases}",
    ));
    for i in 0..tm {
        for j in 0..tn {
            s.push_str(&format!("var c{i}{j} = 0.0;\n"));
        }
    }

    // Shared-memory slot `kid * Q + g` always holds rows `4g .. 4g+3` of the tile at
    // k = `kid`, so the read side can address it directly. The *write* side, however,
    // has to give each of the 32 lanes of a warp 32 consecutive slots or the stores
    // collide across banks. Threads are therefore numbered `pos` and split as
    // `kid = (pos / 128) * (BK/2) + (pos % 128) / TX`, `g = (pos % 128) % TX * V`,
    // which needs `TX == TX` in both cases and `BK/2 * Q == TX * TY / 2 * V`.
    // B-side slot assignment. For the linear instantiation the B tile is consumed
    // by `tx`, so group `v` of thread `tx` takes slot `v * TX + tx` rather than
    // `tx * VGN + v`. A warp's first eight lanes then hold eight *distinct* slots
    // and the `vec4` read covers all 32 banks; the contiguous grouping put lanes
    // 0 and 4 on the same four banks. The strided variants keep the packed layout,
    // which their own `vgn` accounting depends on.
    // A-side slot assignment. The invariant tying the three expressions together
    // is only "slot `c` holds rows `4c .. 4c+3`"; staging and reading are free to
    // reach that slot by different routes, and they have to, because the staging
    // lane map pins the k-plane to `ty` (`akid == ty`) while the read is indexed by
    // `ty` and the staging sweep is indexed by `tx`.
    //
    //   staging slot  v*TX + tx  — for a fixed plane the 16 `tx` values must sweep
    //                               all 32 slots or most of the tile is never
    //                               written. Also bank-conflict-free: a warp's
    //                               first eight lanes hit eight consecutive slots.
    //   read slot     v*TY + ty  — a warp's first eight lanes share one `ty`, so
    //                               the read is a broadcast.
    // Packed, staging was `tx*VGM + v` (stride two: four banks hit twice, four
    // never touched, so every A store ran at half rate) and the read was
    // `ty*VGM + v`.
    // `padcoal` inverts what `v` means: the group index selects the k-*round*
    // (eight planes apart), not a neighbouring slot, so the slot is the same for
    // every round and the row it stages is fixed by `aslot` alone. That is also
    // what makes the A read a broadcast -- `aslot` is a function of the warp and
    // the lane's high three bits, and the read side addresses the slot by `ty`.
    let a_stage_slot = |v: usize| -> String {
        if padcoal {
            "aslot".to_string()
        } else if coalesce {
            format!("aslot + {}u", v * bk)
        } else {
            format!("aslot + {v}u")
        }
    };
    let a_read_slot = |v: usize| -> String {
        if half {
            if v == 0 { "ty".to_string() } else { format!("ty + {}u", bm / 8) }
        } else {
            format!("ty * VGM + {v}u")
        }
    };
    let a_row = |v: usize, e: usize| -> String {
        if padcoal {
            format!("aslot * 4u + {e}u")
        } else if coalesce {
            format!("(aslot + {}u) * 4u + {e}u", v * bk)
        } else {
            format!("(aslot + {v}u) * 4u + {e}u")
        }
    };
    // Output tile position of accumulator `i`/`j`. Must agree with the read-side
    // slot above: packed, `i` is at `ty*tm + i`; half-split, `i < 4` is at
    // `4*ty + i` and `i >= 4` at `64 + 4*ty + (i-4)`.
    let hs_row = |i: usize| -> String {
        if half {
            if i < 4 { format!("ty * 4u + {i}u") } else { format!("{}u + ty * 4u + {}u", bm / 2, i - 4) }
        } else {
            format!("ty * {tm}u + {i}u")
        }
    };
    let hs_col = |j: usize| -> String {
        if half {
            if j < 4 { format!("tx * 4u + {j}u") } else { format!("{}u + tx * 4u + {}u", bn / 2, j - 4) }
        } else {
            format!("tx * {tn}u + {j}u")
        }
    };
    // staging slot: unchanged by `half`, so the "slot c holds rows 4c..4c+3"
    // invariant the staging writes is preserved either way
    let b_stage_slot = |v: usize| -> String {
        if padcoal {
            "bslot".to_string()
        } else if coalesce {
            format!("bslot + {}u", v * bk)
        } else {
            format!("bslot + {v}u")
        }
    };
    let b_read_slot = |v: usize| -> String {
        if half {
            if v == 0 { "tx".to_string() } else { format!("tx + {}u", bn / 8) }
        } else {
            format!("tx * VGN + {v}u")
        }
    };
    let b_row = |v: usize, e: usize| -> String {
        if padcoal {
            format!("bslot * 4u + {e}u")
        } else if coalesce {
            format!("(bslot + {}u) * 4u + {e}u", v * bk)
        } else {
            format!("(bslot + {v}u) * 4u + {e}u")
        }
    };
    let load = |s: &mut String, kbase: &str, decl: bool| {
        if abl == 1 {
            // ablation: no global traffic at all, so the staging cost collapses
            for v in 0..vgm {
                s.push_str(&format!(" if (m0 + (agb + {v}u) * 4u < g.m) {{ la_{v}_0 = 1.0; }}\n"));
            }
            for v in 0..vgn {
                s.push_str(&format!(" if (n0 + (bgb + {v}u) * 4u < g.n) {{ lb_{v}_0 = 1.0; }}\n"));
            }
            return;
        }
        for v in 0..sga {
            for e in 0..4 {
                if decl {
                    s.push_str(&format!(" var la_{v}_{e} = 0.0;\n"));
                }
                // `padcoal` advances eight planes per round, not one slot.
                let ka = if padcoal { format!("({kbase} + akid + {}u)", v * 8) } else { format!("({kbase} + akid)") };
                let arow = a_row(v, e);
                s.push_str(&format!(
                    " if (m0 + {arow} < g.m && {ka} < g.k) {{ la_{v}_{e} = A[{}]; }}\n",
                    a_idx(&format!("(m0 + {arow})"), &ka)
                ));
            }
        }
        for v in 0..sgb {
            for e in 0..4 {
                if decl {
                    s.push_str(&format!(" var lb_{v}_{e} = 0.0;\n"));
                }
                let ka = if padcoal { format!("({kbase} + bkid + {}u)", v * 8) } else { format!("({kbase} + bkid)") };
                let brow = b_row(v, e);
                s.push_str(&format!(
                    " if (n0 + {brow} < g.n && {ka} < g.k) {{ lb_{v}_{e} = W[{}]; }}\n",
                    w_idx(&format!("(n0 + {brow})"), &ka)
                ));
            }
        }
    };
    let store = |s: &mut String, bufe: &str| {
        if abl == 3 { return; }
        // Under `padcoal` the group index is no longer in the slot (the slot is
        // `aslot` for every round) so it has to be in the plane, eight planes
        // apart -- otherwise both rounds of a thread write the same address and
        // the second silently wins. This is `f = (8*c_ + (p&7))*ST + s0` in v25.
        let apl = |v: usize| if padcoal { format!("(akid + {}u) * AST", v * 8) } else { "akid * AST".to_string() };
        let bpl = |v: usize| if padcoal { format!("(bkid + {}u) * BST", v * 8) } else { "bkid * BST".to_string() };
        for v in 0..sga {
            let ra = (0..4).map(|e| format!("la_{v}_{e}")).collect::<Vec<_>>().join(", ");
            s.push_str(&format!(" A4[{bufe} * {nak}u + {} + {slot}] = vec4<f32>({ra});\n", apl(v), slot = a_stage_slot(v)));
        }
        for v in 0..sgb {
            let rb = (0..4).map(|e| format!("lb_{v}_{e}")).collect::<Vec<_>>().join(", ");
            s.push_str(&format!(" B4[{bufe} * {nbk}u + {} + {slot}] = vec4<f32>({rb});\n", bpl(v), slot = b_stage_slot(v)));
        }
    };

    // `sga` already carries the per-thread group count, so the two maps differ only
    // in which of `pos / TPI` and `pos % TPI` selects the plane. Note the coalesced
    // form must *not* also scale by `sga`: its `v` groups are strided by `BK`
    // instead, and scaling both would leave half the slots unwritten.
    let posmap = if padcoal {
        // `v25`'s map: plane follows the lane, slot follows the warp. A and B
        // share the slot because `v25` uses one `s0` for `arow` and `brow`, and
        // the two tiles have the same shape here (both 128 rows wide).
        format!(
            " let pos = ty * 16u + tx;\n\
             let akid = pos % 8u;\nlet bkid = pos % 8u;\n\
             let aslot = 4u * (pos / 32u) + ((pos / 8u) % 4u);\nlet bslot = aslot;\n"
        )
    } else if coalesce {
        format!(
            " let pos = ty * 16u + tx;\n\
             let akid = pos % TPI;\nlet bkid = pos % TPI;\n\
             let aslot = pos / TPI;\nlet bslot = pos / TPI;\n"
        )
    } else {
        format!(
            " let pos = ty * 16u + tx;\n\
             let akid = pos / TPI;\nlet bkid = pos / TPI;\n\
             let aslot = (pos % TPI) * {sga}u;\nlet bslot = (pos % TPI) * {sgb}u;\n"
        )
    };
    s.push_str(&posmap);
    // For the linear instantiation the B tile is read by `tx`, so slot `v` of
    // thread `tx` is `v * TX + tx` rather than `tx * VGN + v`. A warp's first
    // eight lanes then hold eight *distinct* slots, and the `vec4` read covers
    // all 32 banks; the contiguous grouping hit four banks twice each. The
    // strided variants keep the packed layout because their `tx` range differs.
    // Software pipeline: the next tile's global loads are issued *before* the
    // current tile is consumed, so one global latency is hidden per iteration.
    // Costs 8 `vec4` = 32 registers held across the FMA block; dropping it was
    // measured and changed nothing, so the registers are not what limits this
    // kernel. See the note above on what does.
    s.push_str(" let k0b: u32 = 0u;\n");
    load(&mut s, "k0b", true);
    s.push_str(" var buf: u32 = 0u;\n");
    store(&mut s, "buf");
    s.push_str(" workgroupBarrier();\n");
    s.push_str(" var k0: u32 = 0u;\n loop {\n  if (k0 >= g.k) { break; }\n  let kn = k0 + BK;\n");
    if pipe {
        // MEASURED NEGATIVE, default off (`GEMM_PIPE`). This is the statement order
        // of `v22` in sgemm_hs.cu, which is +19% over `v8` *in CUDA*; here it is
        // **-6%**, three order-swapped rounds, no overlap in the distributions
        // (seq 380: 1.09/1.08/1.09 off vs 1.03/1.02/1.01 on).
        //
        // The two languages want the load in opposite places relative to the
        // barrier. `__syncthreads()` is cheap and an LDG stays in flight across
        // it, so CUDA wants the load immediately *after* the barrier where it is
        // issued as late as possible and still covered by the FMA block. WGSL's
        // `workgroupBarrier()` is a full acquire-release that drains, so the load
        // wants to be as far from it as possible -- which is what the default
        // order already does, at the top of the loop. **Do not port CUDA loop
        // orderings across without measuring; the barrier is not the same object
        // in the two toolchains.**
        store(&mut s, "buf");
        s.push_str("  workgroupBarrier();\n  if (kn < g.k) {\n");
        load(&mut s, "kn", false);
        s.push_str("  }\n");
    } else {
        load(&mut s, "kn", true);
    }
    s.push_str("  var q0: u32 = 0u;\n  loop {\n   if (q0 >= BK) { break; }\n");
    if abl == 2 {
        s.push_str(&format!("   let av_0_0 = A4[buf * {nak}u + q0 * AST + {}];\n", a_read_slot(0)));
    }
    // `lds_pipe` software-pipelines the shared reads one k-step ahead, so step
    // `u`'s FMAs cover step `u+1`'s LDS latency. The two barriers per k-tile put
    // all eight warps of a workgroup in lockstep, so without this they reach the
    // LDS together and stall together. Costs one extra k-step of fragments.
    let steps: Vec<usize> = if lds_pipe { (0..bk / 4).collect() } else { Vec::new() };
    if lds_pipe {
        for v in 0..vgm {
            s.push_str(&format!("   let av_0_{v} = A4[buf * {nak}u + (q0 + 0u) * AST + {slot}];\n", slot = a_read_slot(v)));
        }
        for v in 0..vgn {
            s.push_str(&format!("   let bv_0_{v} = B4[buf * {nbk}u + (q0 + 0u) * BST + {slot}];\n", slot = b_read_slot(v)));
        }
    }
    for u in steps.iter().copied() {
        if lds_pipe {
            let nu = u + 1;
            if nu < bk / 4 {
                for v in 0..vgm {
                    s.push_str(&format!("   let av_{nu}_{v} = A4[buf * {nak}u + (q0 + {nu}u) * AST + {slot}];\n", slot = a_read_slot(v)));
                }
                for v in 0..vgn {
                    s.push_str(&format!("   let bv_{nu}_{v} = B4[buf * {nbk}u + (q0 + {nu}u) * BST + {slot}];\n", slot = b_read_slot(v)));
                }
            }
        }
        for i in 0..tm {
            let a = format!("av_{u}_{}[{}]", i / 4, i % 4);
            for j in 0..tn {
                let b = format!("bv_{u}_{}[{}]", j / 4, j % 4);
                s.push_str(&format!("   c{i}{j} = c{i}{j} + {a} * {b};\n"));
            }
        }
    }
    for u in 0..bk / 4 {
        if lds_pipe || abl == 2 { break; }
        for v in 0..vgm {
            s.push_str(&format!("   let av_{u}_{v} = A4[buf * {nak}u + (q0 + {u}u) * AST + {slot}];\n", slot = a_read_slot(v)));
        }
        for v in 0..vgn {
            s.push_str(&format!("   let bv_{u}_{v} = B4[buf * {nbk}u + (q0 + {u}u) * BST + {slot}];\n", slot = b_read_slot(v)));
        }
        for i in 0..tm {
            let a = format!("av_{u}_{}[{}]", i / 4, i % 4);
            for j in 0..tn {
                let b = format!("bv_{u}_{}[{}]", j / 4, j % 4);
                s.push_str(&format!("   c{i}{j} = c{i}{j} + {a} * {b};\n"));
            }
        }
    }
    // step by BK/4, not 4: the inner loop covers `u` in 0..BK/4, so a hardcoded
    // step of 4 reads planes {0..3}, {4..7}.. and silently skips 2,3 and 6,7 when
    // BK is 8.
    s.push_str(&format!("   q0 = q0 + {}u;\n  }}\n", bk / 4));
    if pipe {
        s.push_str("  workgroupBarrier();\n  k0 = kn;\n }\n");
    } else if dbuf {
        // one barrier: the stores go to the buffer nobody is reading this iteration,
        // and the barrier publishes them for the next one
        s.push_str("  if (kn < g.k) {\n");
        store(&mut s, "(buf ^ 1u)");
        s.push_str("  }\n  workgroupBarrier();\n  buf = buf ^ 1u;\n  k0 = kn;\n }\n");
    } else {
        s.push_str("  workgroupBarrier();\n  if (kn < g.k) {\n");
        store(&mut s, "buf");
        s.push_str("  }\n  workgroupBarrier();\n  k0 = kn;\n }\n");
    }
    for i in 0..tm {
        // Mirrors `a_slot`: packed, thread `ty` owns rows `ty*tm .. +tm-1`;
        // interleaved, group `i/4` of `ty` owns rows `4*(i/4*TY + ty) .. + 3`.
        s.push_str(&format!("let row{i} = m0 + {};\n", hs_row(i)));
    }
    for j in 0..tn {
        if strided {
            // optional bias epilogue; keeps binding 2 live so the auto layout still
            // has all five bindings
            s.push_str(&format!(
                "let col{j} = n0 + {};\nvar bias{j} = 0.0;\nif (g.flags != 0u && col{j} < g.n) {{ bias{j} = Bias[col{j}]; }}\n",
                hs_col(j)
            ));
        } else {
            // `col` mirrors `b_slot`: group `j/4` of thread `tx` starts at column
            // `4 * (j/4 * TX + tx)`.
            s.push_str(&format!(
                "let col{j} = n0 + {};\nvar bias{j} = 0.0;\nif (g.has_bias != 0u && col{j} < g.n) {{ bias{j} = Bias[col{j}]; }}\n",
                hs_col(j)
            ));
        }
    }
    for i in 0..tm {
        s.push_str(&format!("if (row{i} < g.m) {{\n"));
        for j in 0..tn {
            // `col{j}` already carries `n0` (and, when `half`, the split mapping),
            // and it is the same expression the guard above uses. Building a second
            // index string here is how the `n0` prefix went missing once: the guard
            // passed for every n-tile while all of them stored to the same place.
            let cn = format!("col{j}");
            let add = format!(" + bias{j}");
            // Guard on `col{j}`, not on `n0 + tx*tn + j`: with the interleaved B
            // slot the two name different columns, and a partial tile (the head's
            // `out_proj` has n = 8) would then be written out of bounds or skipped.
            s.push_str(&format!(
                "  if (col{j} < g.n) {{ C[{}] = c{i}{j}{add}; }}\n",
                c_idx(&format!("row{i}"), &cn)
            ));
        }
        s.push_str("}\n");
    }
    s.push_str("}\n");
    s
}

/// Resident workgroup slots of the linear GEMM: `__launch_bounds__(256, 2)` on
/// sm_61 is 2 blocks/SM, and a 1050 Ti has 6 SMs. It is a property of the machine
/// and the register count, not of the kernel, so it is an override rather than a
/// constant.
fn gemm_slots() -> u32 {
    static S: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *S.get_or_init(|| {
        std::env::var("GEMM_SLOTS").ok().and_then(|v| v.parse().ok()).unwrap_or(12)
    })
}

/// Row tile for **one** linear dispatch, chosen by wave quantization rather than
/// globally.
///
/// **Measured: this buys nothing. Keep it off and do not re-run it.** The model
/// below predicted 1.13~1.33x on `o` and `fc2` at `gy == 4`, and the CUDA
/// testbed measured +26% for the same shape at `seq = 541` (`v8` 0.95 vs `v11`
/// 1.20 TFLOP/s). End to end it is a small consistent *loss*: interleaved,
/// order-swapped `low_latency` runs give 6.24/6.20, 6.18/6.15, 6.20/6.16 —
/// -0.6%, -0.5%, -0.6%, tight enough that it is not the run-to-run band. The
/// four-mode `frame_check` is 112.1 / 6.2 / 4.2 / 2.1 against
/// 110.7~115.2 / 6.2 / 4.2 / 2.1. The output is bit-identical (every `maxdiff`
/// and `flips` matches the default run exactly), so the 64x128 instantiation is
/// correct; it is just not faster.
///
/// The model is arithmetically right and *still* wrong as a performance
/// predictor, and the reason generalises past this kernel: a dispatch does not
/// run in lockstep waves. Blocks are scheduled dynamically, so the ragged last
/// wave is backfilled as soon as any block retires, and the
/// `ceil(tiles / slots)` penalty it assumes never fully materialises. Every
/// earlier use of that model in this file — including the "4*gy128 is a multiple
/// of the resident-slot count exactly when gy128 % 3 == 0" note on `GEMM_BM` —
/// has to be read with that in mind. It describes the slot arithmetic, not the
/// clock. It also means `cuBLAS` dropping to 1.24 TFLOP/s at `seq = 389` versus
/// 2.22 at `seq = 380` (10 tiles more, 2 tiles per wave) is probably *not*
/// wave quantization and still has no explanation.
///
/// What the model is left good for: picking a row tile that does not compute
/// rows nobody asked for. `m <= 64` at any `n`, and `m <= 128` at `n = 512`,
/// fit in one row block either way, and halving the row tile halves the work at
/// identical wave count. That is the `seq = 8 -> 36 ms` floor of the tower
/// curve. It measured as noise too, on the same runs.
///
/// `eff(64) / eff(128) = 0.855` is measured, not assumed: at `seq = 380`
/// (`gy = 3`, where both shapes are wave-balanced) `v8` runs 1.17 and `v11`
/// 1.00 TFLOP/s in `sgemm_hs.cu`.
pub fn gemm_wave_bm(m: u32, n: u32) -> u32 {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("GEMM_WAVETILE").is_some()) {
        return GEMM_BM;
    }
    let slots = gemm_slots();
    gemm_wave_pick(m, n, slots)
}

/// The wave cost of one linear dispatch at a given row tile, as `gemm_wave_bm`
/// uses it. Split out so the arithmetic can be tested without a GPU or an env
/// var — the whole decision is `cost(64) < cost(128)`, and a silent change of
/// `GEMM_BM` or `GEMM_BN` would move the crossover without moving a test.
pub fn gemm_wave_cost(m: u32, n: u32, bm: u32, slots: u32) -> f64 {
    let gx = n.div_ceil(GEMM_BN).max(1);
    let gy = m.div_ceil(bm).max(1);
    let waves = (gx * gy).div_ceil(slots).max(1);
    waves as f64 * bm as f64
}

/// 64x128 is a 4x8 register tile: 12 shared floats per 32 FMA instead of 16 per
/// 64, i.e. 0.855x the per-FMA throughput. Measured, not assumed: at `seq = 380`
/// (`gy = 3`, where both shapes hit 100% wave fill) `sgemm_hs.cu` runs v8 at
/// 1.17 and v11 at 1.00 TFLOP/s.
pub const GEMM_M64_EFF: f64 = 0.855;

pub fn gemm_wave_pick(m: u32, n: u32, slots: u32) -> u32 {
    if gemm_wave_cost(m, n, 64, slots) / GEMM_M64_EFF < gemm_wave_cost(m, n, GEMM_BM, slots) {
        64
    } else {
        GEMM_BM
    }
}

#[cfg(test)]
mod wave_tile_tests {
    use super::{
        gemm_shared_bytes, gemm_wave_cost, gemm_wave_pick, select_linear_gemm_config,
        select_strided_gemm_config, COMPACT_WG_STORAGE, DEFAULT_WG_STORAGE, GEMM_BM,
    };

    /// The exact shared-memory footprint of each instantiation, which is the number
    /// `max_compute_workgroup_storage_size` has to cover. The 16,896 B figure is why
    /// the tuned tile needs more than the 16 KiB WebGPU floor.
    #[test]
    fn shared_bytes_match_the_generated_tiles() {
        assert_eq!(gemm_shared_bytes(128, 128, 16, true, false), 16_896);
        assert_eq!(gemm_shared_bytes(128, 128, 16, true, false), DEFAULT_WG_STORAGE as usize);
        assert_eq!(gemm_shared_bytes(128, 128, 16, false, false), 16_384);
        assert_eq!(gemm_shared_bytes(128, 128, 16, true, true), 2 * 16_896);
        assert_eq!(gemm_shared_bytes(128, 128, 16, false, true), 2 * 16_384);
        // the compact fallback and the strided pair
        assert_eq!(gemm_shared_bytes(64, 128, 16, false, false), 12_288);
        assert_eq!(gemm_shared_bytes(64, 64, 16, false, false), 8_192);
        assert_eq!(gemm_shared_bytes(128, 64, 16, false, false), 12_288);
    }

    /// A desktop adapter keeps the tuned tile; the WebGPU floor gets a tile that
    /// fits with room to spare and never the padded one.
    #[test]
    fn tile_selection_follows_the_storage_limit() {
        // 49,152 B (the P104-100): 128x128x16 with padcoal, exactly as tuned.
        let c = select_linear_gemm_config(49_152, false, 16, false, true);
        assert_eq!((c.bm, c.bn, c.bk), (128, 128, 16));
        assert!(c.padcoal && !c.dbuf && c.half_split);
        assert_eq!(c.shared_bytes(), DEFAULT_WG_STORAGE as usize);

        // 64-row probe on the same adapter.
        let c = select_linear_gemm_config(49_152, true, 16, false, true);
        assert_eq!((c.bm, c.bn), (64, 128));
        assert!(!c.padcoal, "padcoal is a 128x128-only map");
        assert!(c.shared_bytes() <= COMPACT_WG_STORAGE);

        // 16 KiB floor: no padding, no double buffering, <= 12 KiB.
        let c = select_linear_gemm_config(16_384, false, 16, false, true);
        assert!(!c.padcoal && !c.dbuf);
        assert!(c.shared_bytes() <= COMPACT_WG_STORAGE, "{} B", c.shared_bytes());
        assert!(c.shared_bytes() <= 16_384);

        // ... and the lane map still tiles: `aq % (256/bk) == 0` for both operands.
        assert_eq!((c.bm / 4) % (256 / c.bk), 0);
        assert_eq!((c.bn / 4) % (256 / c.bk), 0);

        // 32 KiB: padding fits; double buffering does not.
        let c = select_linear_gemm_config(32_768, false, 16, true, true);
        assert!(c.padcoal);
        assert!(!c.dbuf, "2 x 16,896 B exceeds 32 KiB");
        assert!(c.shared_bytes() <= 32_768);

        // 16 KiB floor even with GEMM_BK=32 requested: must clamp BK to stay <= 12 KiB.
        let c = select_linear_gemm_config(16_384, false, 32, true, true);
        assert!(!c.padcoal && !c.dbuf);
        assert!(c.shared_bytes() <= COMPACT_WG_STORAGE, "{} B", c.shared_bytes());
    }

    /// `GEMM_DB` must never crash pipeline creation on a card that cannot hold two
    /// tiles.
    #[test]
    fn double_buffering_falls_back_instead_of_overflowing() {
        for limit in [16_384u32, 20_000, 32_768, 49_152, 65_536] {
            for bm64 in [false, true] {
                let c = select_linear_gemm_config(limit, bm64, 16, true, true);
                assert!(
                    c.shared_bytes() <= limit as usize,
                    "limit {limit}: {} B",
                    c.shared_bytes()
                );
            }
            for (tm, tn) in [(8usize, 8usize), (8, 4)] {
                let c = select_strided_gemm_config(limit, tm, tn, 16, true);
                assert!(c.shared_bytes() <= limit as usize, "strided {limit}: {}", c.shared_bytes());
            }
        }
        // Exactly the 16 KiB floor: QK's 128x128 tile is 16,384 B, which *fits*, so
        // nothing is shrunk; one byte under and QK drops to 64x64.
        let exact = select_strided_gemm_config(16_384, 8, 8, 16, false);
        assert_eq!((exact.bm, exact.bn), (128, 128));
        let tight = select_strided_gemm_config(16_383, 8, 8, 16, false);
        assert_eq!((tight.bm, tight.bn), (64, 64));
        assert_eq!(tight.shared_bytes(), 8_192);
        // PV's 128x64 fits 16 KiB; it is kept.
        let pv = select_strided_gemm_config(16_000, 8, 4, 16, false);
        assert_eq!((pv.bm, pv.bn), (128, 64));
    }

    /// 12 resident slots on a 6-SM sm_61 with `__launch_bounds__(256, 2)`.
    const SLOTS: u32 = 12;

    /// `n == 512` is the only shape whose tile count is `4 * gy`, and `4 * gy` is
    /// a multiple of 12 exactly when `gy % 3 == 0`. So the 64-row tile must win at
    /// `gy == 4` (seq 385..512) and must *not* win at `gy == 3` (seq 257..384),
    /// which is where `ultra_low_latency` sits once its cache prefix is full.
    #[test]
    fn n512_crossover_is_at_gy_four() {
        assert_eq!(gemm_wave_pick(343, 512, SLOTS), GEMM_BM, "gy=3 must stay 128-row");
        assert_eq!(gemm_wave_pick(380, 512, SLOTS), GEMM_BM, "gy=3 must stay 128-row");
        assert_eq!(gemm_wave_pick(505, 512, SLOTS), 64, "gy=4 must switch to 64-row");
        assert_eq!(gemm_wave_pick(541, 512, SLOTS), 64, "gy=5 rounds up, still 64");
    }

    /// At every `seq` the streaming modes actually run once the cache prefix is
    /// full, `n == 1536` (qkv) and `n == 2048` (fc1) come out ahead on 128-row
    /// tiles, so re-tiling them can only lose the 4x8 tile's shared-traffic ratio.
    /// This is the assertion that keeps the change off qkv and fc1 in production
    /// -- together the largest share of a tower.
    ///
    /// The boundary is not a clean cutoff and must not be asserted as one: at
    /// `seq = 257, n = 1536` the 64-row tile *does* win, because
    /// `ceil(257/64) = 5` row blocks (320 rows) beat `ceil(257/128) = 3`
    /// (384 rows) on both padding and waves. Only the shapes that production
    /// runs are pinned here.
    #[test]
    fn wide_n_never_re_tiles_at_production_seqs() {
        // The seq values the four modes actually run once the cache prefix is
        // full (offline 380/505/684, low 496..541, very 520..536, ultra 340..375).
        for seq in [340u32, 343, 380, 464, 496, 505, 524, 541, 684] {
            for n in [1536u32, 2048] {
                assert_eq!(
                    gemm_wave_pick(seq, n, SLOTS),
                    GEMM_BM,
                    "seq={seq} n={n} must stay 128-row"
                );
            }
        }
    }

    /// The other reason to prefer the 64-row tile is not about waves at all: when
    /// the whole `m` fits in one row block *and* the tile count stays within the
    /// resident slots, both instantiations run one wave but the 128-row one
    /// computes up to twice the rows it needs. This is the `seq = 8 -> 36 ms`
    /// floor of the tower curve, ~33 ms of it all wasted rows. The boundary is
    /// `m <= 64` at `n = 1536` (where halving BM doubles the tile count from 12
    /// to 24 and costs a second wave) and `m <= 128` at `n = 512` (where it goes
    /// 4 -> 8 and still fits).
    #[test]
    fn one_row_block_switches_only_while_it_still_fits() {
        for seq in [8u32, 24, 64] {
            for n in [512u32, 1536, 2048] {
                assert_eq!(gemm_wave_pick(seq, n, SLOTS), 64, "seq={seq} n={n}");
            }
        }
        // n=512 still fits at 128 rows; n=1536 does not.
        assert_eq!(gemm_wave_pick(128, 512, SLOTS), 64);
        assert_eq!(gemm_wave_pick(128, 1536, SLOTS), GEMM_BM);
    }

    /// The predicted ratio at the crossover is the thing CUDA measured
    /// independently: v8 0.95 vs v11 1.20 TFLOP/s at seq=541, i.e. 1.26x. If the
    /// model ever predicts something far from that, the model is what is wrong.
    #[test]
    fn predicted_gain_at_crossover_matches_cublas_side_measurement() {
        let wide = gemm_wave_cost(505, 512, GEMM_BM, SLOTS);
        let narrow = gemm_wave_cost(505, 512, 64, SLOTS) / 0.855;
        let predicted = wide / narrow;
        assert!(
            (1.05..=1.35).contains(&predicted),
            "predicted {predicted:.3}x at seq=505 n=512, CUDA measured 1.26x"
        );
    }

    /// A machine with more resident slots has fewer ragged waves to fix, so the
    /// switch should stop happening. This is the knob to turn on a card where
    /// `GEMM_SLOTS` is not 12 -- it must visibly change the answer, otherwise the
    /// override is not wired to anything.
    #[test]
    fn slot_count_actually_moves_the_decision() {
        // 12 slots: 16 tiles need 2 waves, so the switch is a pure wave win.
        assert_eq!(gemm_wave_pick(505, 512, SLOTS), 64);
        // 4 slots: 16 tiles need 4 waves and 32 tiles need 8 -- the 64-row tile
        // doubles the waves it saves rows in, and the 0.855 ratio decides.
        assert_eq!(gemm_wave_pick(505, 512, 4), GEMM_BM, "4 slots: waves dominate");
    }
}
