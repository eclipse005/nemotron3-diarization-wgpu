//! GEMM WGSL templates: the fused `vec4` linear family and the strided attention
//! pair.
//!
//! Two unrelated kernels live here and must not be confused with one another:
//!
//! * [`linear_gemm_wgsl`] — the **linear layers**. `C[M,N] = epilogue(A[M,K] @
//!   W_T[K,N_pad] + bias[N])` with `W_T` pre-transposed on the GPU at load, so
//!   both operands are read with coalesced 128-bit `vec4` loads and neither side
//!   of the shared tile has a bank conflict. Three physical tile tiers and four
//!   compile-time epilogues; see the long doc on the generator.
//! * [`gemm_wgsl_bk`] — the **strided** attention GEMMs (`QK^T` and `PV`), which
//!   read their operands straight out of the packed `[seq, 3*hidden]` activation
//!   layout with explicit row/column strides. They are untouched by the linear
//!   rewrite; Stage 3 replaces them with FlashAttention-2.

use super::device::Gpu;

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

// ===========================================================================
// The linear GEMM family
// ===========================================================================

/// Physical tile tier of the linear GEMM family.
///
/// All three are `BN = 64` (16 threads across, four output columns each) at
/// `@workgroup_size(16, 16)` = 256 threads; they differ in the row tile and the
/// k-tile, and therefore in how much shared memory they need. The tiers exist
/// because WebGPU only guarantees 16,384 B of `max_compute_workgroup_storage_size`
/// while the 128x64 tile needs 26,624 B.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GemmTile {
    /// `BM=128, BN=64, BK=32`: 26,624 B of shared memory, 8 `vec4` accumulators.
    Tile128x64K32,
    /// `BM=64, BN=64, BK=32`: 17,408 B, 4 `vec4` accumulators.
    Tile64x64K32,
    /// `BM=64, BN=64, BK=16`: 9,216 B — the only tier that is safe on the 16 KiB
    /// WebGPU floor.
    Tile64x64K16,
}

impl GemmTile {
    /// Every tier, widest first.
    pub const ALL: [GemmTile; 3] = [Self::Tile128x64K32, Self::Tile64x64K32, Self::Tile64x64K16];

    pub fn index(self) -> usize {
        match self {
            Self::Tile128x64K32 => 0,
            Self::Tile64x64K32 => 1,
            Self::Tile64x64K16 => 2,
        }
    }

    pub fn bm(self) -> u32 {
        match self {
            Self::Tile128x64K32 => 128,
            _ => 64,
        }
    }

    /// Always 64: the column side of every tier is 16 threads x one `vec4`.
    pub fn bn(self) -> u32 {
        64
    }

    pub fn bk(self) -> u32 {
        match self {
            Self::Tile64x64K16 => 16,
            _ => 32,
        }
    }

    /// Output rows one thread accumulates (`BM` rows over 16 `ty` threads).
    pub fn rows_per_thread(self) -> u32 {
        self.bm() / 16
    }

    /// Workgroup storage: `sa` is `BM * (BK/4 + 1)` `vec4`s (the `+ 1` is the pad
    /// that keeps the staging stores conflict-free), `sb` is `BK * (BN/4)`.
    pub fn shared_bytes(self) -> u32 {
        self.shared_bytes_for(false)
    }

    /// The same footprint for the `SHADER_F16` variant: a `vec4<f16>` is 8 bytes, so
    /// staging both tiles in half precision halves the shared storage — 13,312 /
    /// 8,704 / 4,608 B instead of 26,624 / 17,408 / 9,216 B.
    pub fn shared_bytes_for(self, use_f16: bool) -> u32 {
        let esz = if use_f16 { 8 } else { 16 };
        let nq = self.bk() / 4;
        self.bm() * (nq + 1) * esz + self.bk() * (self.bn() / 4) * esz
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Tile128x64K32 => "128x64",
            Self::Tile64x64K32 => "64x64",
            Self::Tile64x64K16 => "64x64k16",
        }
    }

    /// `NEMOTRON_GEMM_TILE` spelling. `auto` is handled by the caller.
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim() {
            "128x64" | "128x64x32" => Some(Self::Tile128x64K32),
            "64x64" | "64x64x32" => Some(Self::Tile64x64K32),
            "64x64k16" | "64x64x16" => Some(Self::Tile64x64K16),
            _ => None,
        }
    }
}

/// Workgroup storage of each tier: the numbers `max_compute_workgroup_storage_size`
/// has to cover, and the boundaries of the auto policy.
pub const GEMM_128X64_K32_BYTES: u32 = 26_624;
pub const GEMM_64X64_K32_BYTES: u32 = 17_408;
pub const GEMM_64X64_K16_BYTES: u32 = 9_216;
/// The same three tiers staged as `vec4<f16>`: half the shared storage, which is
/// what lets the wide tile fit a 16 KiB adapter (`NEMOTRON_F16_KERNEL=on`).
pub const GEMM_128X64_K32_F16_BYTES: u32 = 13_312;
pub const GEMM_64X64_K32_F16_BYTES: u32 = 8_704;
pub const GEMM_64X64_K16_F16_BYTES: u32 = 4_608;

/// The epilogue is a compile-time specialisation, not a runtime parameter.
///
/// That is what removes the elementwise dispatch that used to run after each GEMM
/// (31 `gelu`, 62 `add` and 2 `relu` dispatches per window, `gpu_check`'s old
/// `S_GELU`/`S_ADD`) and keeps the result in registers instead of round-tripping
/// the whole `[seq, n]` tile through global memory twice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GemmEpilogue {
    /// `C = A @ W_T + bias`.
    Plain,
    /// `C = gelu(A @ W_T + bias)`, the exact `erf` form `unary.wgsl` carried.
    Gelu,
    /// `C = C + A @ W_T + bias`: read-modify-write, so the accumulator tile is
    /// added onto the residual that `C` already holds. `A` must not alias `C`.
    ResidualAdd,
    /// `C = max(A @ W_T + bias, 0)`.
    Relu,
}

impl GemmEpilogue {
    pub const ALL: [GemmEpilogue; 4] = [Self::Plain, Self::Gelu, Self::ResidualAdd, Self::Relu];

    pub fn index(self) -> usize {
        match self {
            Self::Plain => 0,
            Self::Gelu => 1,
            Self::ResidualAdd => 2,
            Self::Relu => 3,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Plain => "plain",
            Self::Gelu => "gelu",
            Self::ResidualAdd => "residual_add",
            Self::Relu => "relu",
        }
    }
}

/// The GELU `erf` approximation, byte-identical to the one `unary.wgsl` carried, so
/// fusing it into the GEMM cannot change a single output bit.
pub(crate) const ERF_AS_WGSL: &str = "\
fn erf_as(z: f32) -> f32 {\n\
\x20   let ax = abs(z);\n\
\x20   let t = 1.0 / (1.0 + 0.3275911 * ax);\n\
\x20   let y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp(-ax * ax);\n\
\x20   return select(-y, y, z >= 0.0);\n\
}\n";

/// Emit the WGSL for one `(tile, epilogue)` pair of the linear GEMM family.
///
/// # Contract
///
/// ```text
/// C[M, N] = epilogue(A[M, K] @ W_T[K, N_pad] + bias[N])
/// ```
///
/// * `A` — `[M, K]` row-major, bound as `array<vec4<f32>>`, so `K` must be a
///   multiple of 4. Every linear layer in this model has `K` in
///   `{192, 512, 576, 1024, 2048}`. This is what makes the A side a real 128-bit
///   load instead of the sixteen scalar loads per thread the old kernel staged
///   with, which touched sixteen distinct 32 B sectors and used 8 B of each.
/// * `W_T` — `[K, N_pad]` row-major with `N_pad = (N + 3) & !3`, bound as
///   `array<vec4<f32>>`. It is produced on the GPU at load time by
///   [`transpose_2d`](super::kernels::Kernels::transpose_2d), with columns
///   `N..N_pad` zero-filled, so every `vec4` read is aligned and in bounds. The
///   weight row stride is `N_pad / 4` `vec4`s.
/// * `bias` — `[N]`, read only where `g.has_bias != 0`.
/// * `C` — `[M, N]` row-major `f32`. `ResidualAdd` reads *and* writes it.
///
/// # Why this shape
///
/// 256 threads; `tx` owns four output columns (`col = n0 + tx*4`, so a warp's
/// stores are contiguous) and `ty` owns `BM/16` rows. Shared memory is
/// `sa[BM][BK/4 + 1]` with the padded stride and `sb[BK][BN/4]`.
///
/// * `sa` reads are a **broadcast**: a thread reads `sa[(ty*RT + i)*AST + q]`,
///   which does not mention `tx`, so all sixteen threads of a `ty` group issue the
///   same address. An interleaved row map would not change that (the broadcast is
///   already free), which is why `ty * RT + i` is kept and the store side is left
///   alone.
/// * `sa` writes are conflict-free: the staging map is `kq = tid % NQ`,
///   `ml = tid / NQ`, so eight consecutive lanes write eight consecutive banks of
///   one row, and the `+ 1` `vec4` pad makes the four row groups disjoint mod 8.
/// * `sb` reads are `sb[(q*4 + e)*NB + tx]`: sixteen consecutive `vec4`s from
///   sixteen lanes, two full bank sweeps per instruction, with every address
///   multicast to the second `ty` half of the warp.
/// * One `vec4` B fragment feeds `RT` row FMAs and one `vec4` A fragment feeds four
///   column FMAs, so shared traffic is 0.375 words per FMA at `RT = 8`.
///
/// Arbitrary `K` and `N` are handled by guarding every load
/// (`k0 + … < g.k`, `n0 + … < g.n`) and every store lane (`col + c < g.n`); `K`
/// must still be a multiple of 4 because of the `vec4` `A` binding.
///
/// Stage 3's f16 variant slots in here: every fragment is already a `vec4` load
/// feeding `fma`, so an f16 build only has to stage `vec4<f16>` (or `vec2<f16>`)
/// and widen, plus the `enable f16;` prelude that
/// [`Gpu::assemble_wgsl`](super::device::Gpu::assemble_wgsl) assembles. That is
/// also why `use_f16` is a parameter of the *loads* and not of the contract.
///
/// # `use_f16`
///
/// `true` emits the `SHADER_F16` variant: the staging reads stay `vec4<f32>` (`A`
/// and `Wt` are f32 buffers, unchanged) but the shared tiles are `vec4<f16>`, and
/// every shared read widens back to `vec4<f32>` *before* the `fma`, so the
/// accumulation stays f32 and only the shared traffic is halved. That is the whole
/// point: the shared tile is the bandwidth bottleneck at 0.375 words per FMA, and
/// on a modern GPU a `vec4<f16>` load is the same instruction as a `vec4<f32>` one
/// but frees half the shared storage for occupancy. The output is still written as
/// f32, so nothing downstream changes.
///
/// `false` emits exactly the shader Stage 2 validated (byte-identical), which is
/// what `NEMOTRON_F16_KERNEL=auto|off` — the default — runs everywhere.
pub fn linear_gemm_wgsl(tile: GemmTile, ep: GemmEpilogue, use_f16: bool) -> String {
    let (bm, bn, bk) = (tile.bm() as usize, tile.bn() as usize, tile.bk() as usize);
    let nq = bk / 4; // `vec4` k-slots per k-tile
    let ast = nq + 1; // padded plane stride of `sa`, in `vec4`s
    let nb = bn / 4; // `vec4` columns per `sb` plane
    let sa_n = bm * ast;
    let sb_n = bk * nb;
    let rt = bm / 16; // output rows per thread
    let kg = 256 / nq; // threads covering one k-slot of the A tile
    let ra = bm / kg; // A staging rounds per thread
    let rb = (bk * nb) / 256; // B staging rounds per thread
    assert_eq!(ra * kg, bm, "A staging lane map does not tile the tile");
    assert_eq!(rb * 256, bk * nb, "B staging lane map does not tile the tile");
    assert_eq!(bn, 64);

    // Shared-tile element type. `vec4<f16>` halves the shared footprint; the stores
    // into it and the widening reads out of it are the only other differences.
    let tile_ty = if use_f16 { "vec4<f16>" } else { "vec4<f32>" };
    let widen = |expr: &str| -> String {
        if use_f16 {
            format!("vec4<f32>({expr})")
        } else {
            expr.to_string()
        }
    };
    let store_a = |r: usize| -> String {
        if use_f16 {
            format!("        sa[ml{r} * AST + akq] = vec4<f16>(va{r});\n")
        } else {
            format!("        sa[ml{r} * AST + akq] = va{r};\n")
        }
    };
    let store_b = |r: usize| -> String {
        if use_f16 {
            format!("        sb[bl{r} * NB + bn4] = vec4<f16>(vb{r});\n")
        } else {
            format!("        sb[bl{r} * NB + bn4] = vb{r};\n")
        }
    };

    let mut s = String::new();
    s.push_str("struct G { m: u32, n: u32, k: u32, has_bias: u32 }\n");
    s.push_str("@group(0) @binding(0) var<storage, read> A: array<vec4<f32>>;\n");
    s.push_str("@group(0) @binding(1) var<storage, read> Wt: array<vec4<f32>>;\n");
    s.push_str("@group(0) @binding(2) var<storage, read> Bias: array<f32>;\n");
    s.push_str("@group(0) @binding(3) var<storage, read_write> C: array<f32>;\n");
    s.push_str("@group(0) @binding(4) var<uniform> g: G;\n");
    if ep == GemmEpilogue::Gelu {
        s.push_str(ERF_AS_WGSL);
    }
    s.push_str(&format!(
        "const BM: u32 = {bm}u;\nconst BN: u32 = {bn}u;\nconst BK: u32 = {bk}u;\n\
         const NQ: u32 = {nq}u;\nconst NB: u32 = {nb}u;\nconst AST: u32 = {ast}u;\n\
         const RT: u32 = {rt}u;\n\
         var<workgroup> sa: array<{tile_ty}, {sa_n}>;\n\
         var<workgroup> sb: array<{tile_ty}, {sb_n}>;\n"
    ));
    s.push_str("@compute @workgroup_size(16, 16)\n");
    s.push_str("fn gemm(@builtin(workgroup_id) wgid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {\n");
    s.push_str("    let tx = lid.x;\n");
    s.push_str("    let ty = lid.y;\n");
    s.push_str("    let tid = ty * 16u + tx;\n");
    s.push_str("    let m0 = wgid.y * BM;\n");
    s.push_str("    let n0 = wgid.x * BN;\n");
    s.push_str("    let akq = tid % NQ;\n");
    s.push_str("    let amg = tid / NQ;\n");
    s.push_str("    let bn4 = tid % NB;\n");
    s.push_str("    let bkl = tid / NB;\n");
    s.push_str("    let w4 = (g.k + 3u) / 4u;\n");
    s.push_str("    let np4 = (g.n + 3u) / 4u;\n");
    s.push_str("    let n04 = n0 / 4u;\n");
    s.push_str("    let col = n0 + tx * 4u;\n");
    for i in 0..rt {
        s.push_str(&format!("    var acc{i} = vec4<f32>(0.0);\n"));
    }
    s.push_str("    var k0: u32 = 0u;\n");
    s.push_str("    loop {\n");
    s.push_str("        if (k0 >= g.k) { break; }\n");
    s.push_str("        let kq4 = k0 / 4u;\n");
    for r in 0..ra {
        let ml = if r == 0 { "amg".to_string() } else { format!("amg + {}u", r * kg) };
        s.push_str(&format!("        let ml{r} = {ml};\n"));
        s.push_str(&format!("        var va{r} = vec4<f32>(0.0);\n"));
        s.push_str(&format!(
            "        if (m0 + ml{r} < g.m && k0 + akq * 4u < g.k) {{ va{r} = A[(m0 + ml{r}) * w4 + kq4 + akq]; }}\n"
        ));
        s.push_str(&store_a(r));
    }
    for r in 0..rb {
        let kl = if r == 0 { "bkl".to_string() } else { format!("bkl + {}u", r * 16) };
        s.push_str(&format!("        let bl{r} = {kl};\n"));
        s.push_str(&format!("        var vb{r} = vec4<f32>(0.0);\n"));
        s.push_str(&format!(
            "        if (n0 + bn4 * 4u < g.n && k0 + bl{r} < g.k) {{ vb{r} = Wt[(k0 + bl{r}) * np4 + n04 + bn4]; }}\n"
        ));
        s.push_str(&store_b(r));
    }
    s.push_str("        workgroupBarrier();\n");
    for q in 0..nq {
        for e in 0..4 {
            s.push_str(&format!(
                "        let b{q}_{e} = {};\n",
                widen(&format!("sb[({q} * 4u + {e}u) * NB + tx]"))
            ));
        }
        for i in 0..rt {
            s.push_str(&format!(
                "        let a{q}_{i} = {};\n",
                widen(&format!("sa[(ty * RT + {i}u) * AST + {q}u]"))
            ));
        }
        for i in 0..rt {
            for e in 0..4 {
                s.push_str(&format!(
                    "        acc{i} = fma(vec4<f32>(a{q}_{i}[{e}]), b{q}_{e}, acc{i});\n"
                ));
            }
        }
    }
    s.push_str("        workgroupBarrier();\n");
    s.push_str("        k0 = k0 + BK;\n");
    s.push_str("    }\n");
    for i in 0..rt {
        s.push_str(&format!("    let row{i} = m0 + ty * RT + {i}u;\n"));
    }
    for i in 0..rt {
        s.push_str(&format!("    if (row{i} < g.m) {{\n"));
        for c in 0..4 {
            s.push_str(&format!("        if (col + {c}u < g.n) {{\n"));
            s.push_str(&format!("            var v{i}_{c} = acc{i}[{c}];\n"));
            s.push_str(&format!(
                "            if (g.has_bias != 0u) {{ v{i}_{c} = v{i}_{c} + Bias[col + {c}u]; }}\n"
            ));
            let idx = format!("row{i} * g.n + col + {c}u");
            match ep {
                GemmEpilogue::Plain => s.push_str(&format!("            C[{idx}] = v{i}_{c};\n")),
                GemmEpilogue::Relu => {
                    s.push_str(&format!("            C[{idx}] = max(v{i}_{c}, 0.0);\n"))
                }
                GemmEpilogue::Gelu => s.push_str(&format!(
                    "            C[{idx}] = 0.5 * v{i}_{c} * (1.0 + erf_as(v{i}_{c} * 0.7071067811865476));\n"
                )),
                GemmEpilogue::ResidualAdd => {
                    s.push_str(&format!("            C[{idx}] = C[{idx}] + v{i}_{c};\n"))
                }
            }
            s.push_str("        }\n");
        }
        s.push_str("    }\n");
    }
    s.push_str("}\n");
    if use_f16 {
        // `enable f16;` has to precede every declaration, which is exactly what
        // `assemble_wgsl` does (and it keeps the "never emit `enable subgroups;`"
        // invariant for this family too).
        Gpu::assemble_wgsl("enable f16;\n", &s)
    } else {
        s
    }
}

/// Tiles to compile for this adapter, plus the note to print when an explicit
/// `NEMOTRON_GEMM_TILE` did not fit.
///
/// The ladder follows the shared-storage boundaries: under 17,408 B only the
/// 9,216 B tier exists, under 26,624 B only the 17,408 B one, and above that the
/// wide tile is added and [`pick_linear_tile`] decides per dispatch. The 16 KiB
/// tier is compiled whenever the budget allows so the tier probe
/// (`GEMM_BENCH` with `NEMOTRON_GEMM_TILE=64x64k16`) and the unit tests can reach
/// it; the auto rule never picks it once a bigger tile exists.
pub fn select_linear_tiles(max_wg: u32, forced: Option<GemmTile>) -> (Vec<GemmTile>, Option<String>) {
    select_linear_tiles_for(max_wg, forced, false)
}

/// [`select_linear_tiles`] for the `SHADER_F16` staging variant, whose tiles need
/// half the workgroup storage. The ladder is the same; only the byte boundaries
/// move, which is what lets a 16 KiB adapter run the wide tile under
/// `NEMOTRON_F16_KERNEL=on`.
pub fn select_linear_tiles_for(
    max_wg: u32,
    forced: Option<GemmTile>,
    use_f16: bool,
) -> (Vec<GemmTile>, Option<String>) {
    let fits = |t: GemmTile| t.shared_bytes_for(use_f16) <= max_wg;
    if let Some(t) = forced {
        if fits(t) {
            return (vec![t], None);
        }
        // Fall back to the largest tier that fits instead of failing pipeline
        // creation on a card that cannot hold the requested one. `ALL` is widest
        // first, so `.next()` picks the largest fitting tier.
        let fallback = GemmTile::ALL
            .iter()
            .copied()
            .find(|c| fits(*c))
            .unwrap_or(GemmTile::Tile64x64K16);
        let note = format!(
            "NEMOTRON_GEMM_TILE={} needs {} B of workgroup storage, adapter reports {} B; \
             falling back to {}",
            t.label(),
            t.shared_bytes_for(use_f16),
            max_wg,
            fallback.label()
        );
        return (vec![fallback], Some(note));
    }
    let k128 = if use_f16 { GEMM_128X64_K32_F16_BYTES } else { GEMM_128X64_K32_BYTES };
    let k64 = if use_f16 { GEMM_64X64_K32_F16_BYTES } else { GEMM_64X64_K32_BYTES };
    if max_wg >= k128 {
        (GemmTile::ALL.to_vec(), None)
    } else if max_wg >= k64 {
        (vec![GemmTile::Tile64x64K32, GemmTile::Tile64x64K16], None)
    } else {
        (vec![GemmTile::Tile64x64K16], None)
    }
}

/// `NEMOTRON_GEMM_TILE` → the tile to force. `auto`, unset or unrecognised is
/// `None`, so a typo cannot silently retile the model.
pub fn gemm_tile_override() -> Option<GemmTile> {
    match std::env::var("NEMOTRON_GEMM_TILE").ok().as_deref() {
        Some("auto") | Some("") | None => None,
        Some(v) => {
            let t = GemmTile::parse(v);
            if t.is_none() {
                eprintln!("NEMOTRON_GEMM_TILE={v} is not a tile; using auto");
            }
            t
        }
    }
}

/// Per-dispatch tile choice, from geometry only.
///
/// A `[M, N]` GEMM launches `ceil(N/64) * ceil(M/BM)` workgroups. The wide tile
/// halves that count; the narrow one halves the rows computed past `M`. On a card
/// with few SMs the narrow tile wins whenever the grid is small enough that
/// occupancy — not per-workgroup efficiency — is what limits the dispatch, and
/// whenever the wide tile would spend a whole tile row past the end of `M`.
/// `linear_prefers_narrow` is the measured boundary (see the Stage 2 report).
/// `narrow_small_n` gates its `n <= 512` clause: that clause is the one part of
/// the boundary that is a property of the card — six SMs against an integrated
/// GPU's many resident workgroups — rather than of the geometry, so `Kernels`
/// enables it only on discrete adapters.
pub fn pick_linear_tile(m: u32, n: u32, avail: &[GemmTile], narrow_small_n: bool) -> GemmTile {
    if avail.contains(&GemmTile::Tile128x64K32) && !linear_prefers_narrow(m, n, narrow_small_n) {
        GemmTile::Tile128x64K32
    } else if avail.contains(&GemmTile::Tile64x64K32) {
        GemmTile::Tile64x64K32
    } else {
        *avail.last().unwrap_or(&GemmTile::Tile64x64K16)
    }
}

/// The geometry predicate behind [`pick_linear_tile`].
///
/// Measured with `GEMM_BENCH=1` on the 6-SM P104-100 at `seq` 64/128/256/380/505/684
/// for `n` 512/1536/2048, both tiers forced. The three clauses below are the
/// crossover:
///
/// * `n <= 512` — `o` and `fc2`. Eight column tiles is not enough workgroups to
///   cover six SMs at any `seq`, so the 64-row tile wins at every measured `seq`
///   (0.75 vs 0.52 TFLOP/s at `seq = 64`, 2.49 vs 2.24 at 684). This is the
///   "cure SM starvation on N = 512" case.
/// * `m <= 96` — the wide tile computes up to a whole 128-row tile the caller never
///   asked for, and at these sizes that padding dominates: `n = 2048` at
///   `seq = 64` is 2.7 ms narrow against 4.2 ms wide.
/// * `m <= 256 && n <= 1536` — still padding-bound at `n = 1536` (5.7 vs 6.4 ms at
///   `seq = 256`) but no longer at `n = 2048` (7.4 wide vs 8.0 narrow at 256, 4.3
///   vs 4.9 at 128), where the per-workgroup efficiency of the wide tile pays for
///   the padding.
/// * everything else — `n >= 1536` with `m >= 384` — the wide tile wins on measured
///   throughput: 7.3 vs 8.3 ms at `(380, 1536)` and 12.3 vs 14.3 ms at
///   `(505, 2048)`, and those are the shapes that dominate a streaming window.
///
/// The final clause keeps a nearly empty grid (fewer than six workgroups, i.e. a
/// single ragged wave) on the narrow tile whatever the widths are.
pub fn linear_prefers_narrow(m: u32, n: u32, narrow_small_n: bool) -> bool {
    if (narrow_small_n && n <= 512) || m <= 96 || (m <= 256 && n <= 1536) {
        return true;
    }
    let wide_grid = n.div_ceil(64).max(1) * m.div_ceil(128).max(1);
    wide_grid < 6
}

#[cfg(test)]
mod linear_family_tests {
    use super::{
        gemm_tile_override, linear_gemm_wgsl, linear_prefers_narrow, pick_linear_tile,
        select_linear_tiles, select_strided_gemm_config, GemmEpilogue, GemmTile,
        GEMM_128X64_K32_BYTES, GEMM_64X64_K16_BYTES, GEMM_64X64_K32_BYTES,
    };

    /// The shared-memory footprint of each tier is the number
    /// `max_compute_workgroup_storage_size` has to cover, so it is pinned here
    /// rather than derived twice.
    #[test]
    fn tile_shared_bytes_match_the_spec() {
        assert_eq!(GemmTile::Tile128x64K32.shared_bytes(), 26_624);
        assert_eq!(GemmTile::Tile128x64K32.shared_bytes(), GEMM_128X64_K32_BYTES);
        assert_eq!(GemmTile::Tile64x64K32.shared_bytes(), 17_408);
        assert_eq!(GemmTile::Tile64x64K32.shared_bytes(), GEMM_64X64_K32_BYTES);
        assert_eq!(GemmTile::Tile64x64K16.shared_bytes(), 9_216);
        assert_eq!(GemmTile::Tile64x64K16.shared_bytes(), GEMM_64X64_K16_BYTES);
        // `sa` + `sb`, written out: 128*9 + 32*16 vec4s, and 64*5 + 16*16.
        assert_eq!((128 * 9 + 32 * 16) * 16, 26_624);
        assert_eq!((64 * 9 + 32 * 16) * 16, 17_408);
        assert_eq!((64 * 5 + 16 * 16) * 16, 9_216);
        // The 16 KiB tier really is under the WebGPU floor, the other two are not.
        let floor = 16_384;
        assert!(GemmTile::Tile64x64K16.shared_bytes() < floor);
        assert!(GemmTile::Tile64x64K32.shared_bytes() > floor);
        assert!(GemmTile::Tile128x64K32.shared_bytes() > floor);
    }

    /// `tx` covers four columns of the 64-wide tile with one `vec4`; `ty` covers
    /// `BM/16` rows; the staging lane maps have to tile the shared tile exactly or
    /// slots are left holding whatever the previous dispatch left there.
    #[test]
    fn staging_lane_maps_tile_the_tiles() {
        for t in GemmTile::ALL {
            let (bm, bn, bk) = (t.bm(), t.bn(), t.bk());
            assert_eq!(bn, 64, "{} column tile", t.label());
            assert_eq!(bm % 16, 0);
            assert_eq!(bk % 4, 0);
            let nq = bk / 4;
            assert_eq!(256 % nq, 0, "{}: threads per k-slot", t.label());
            let kg = 256 / nq;
            assert_eq!(bm % kg, 0, "{}: A rounds divide the row tile", t.label());
            let nb = bn / 4;
            assert_eq!((bk * nb) % 256, 0, "{}: B rounds", t.label());
            assert!(bk * nb >= 256, "{}: every B thread stages something", t.label());
            // One `vec4` accumulator per output row per thread = 8 or 4 registers.
            assert!(matches!(t.rows_per_thread(), 4 | 8));
        }
    }

    /// The auto ladder: only the tiers that fit are compiled, and an explicit
    /// request that does not fit degrades to the largest one that does instead of
    /// failing pipeline creation.
    #[test]
    fn tile_ladder_follows_the_storage_limit() {
        // The 16 KiB WebGPU floor: only the 9,216 B tier.
        assert_eq!(select_linear_tiles(16_384, None).0, vec![GemmTile::Tile64x64K16]);
        // Just under the k32 tier: still only k16.
        assert_eq!(select_linear_tiles(17_407, None).0, vec![GemmTile::Tile64x64K16]);
        // Exactly the k32 tier: k32 + the k16 probe.
        assert_eq!(
            select_linear_tiles(17_408, None).0,
            vec![GemmTile::Tile64x64K32, GemmTile::Tile64x64K16]
        );
        assert_eq!(
            select_linear_tiles(26_623, None).0,
            vec![GemmTile::Tile64x64K32, GemmTile::Tile64x64K16]
        );
        // The wide tier: all three.
        assert_eq!(select_linear_tiles(26_624, None).0, GemmTile::ALL.to_vec());
        assert_eq!(select_linear_tiles(49_152, None).0, GemmTile::ALL.to_vec());

        // Forced tiles are honoured when they fit...
        assert_eq!(
            select_linear_tiles(49_152, Some(GemmTile::Tile64x64K16)).0,
            vec![GemmTile::Tile64x64K16]
        );
        assert!(select_linear_tiles(49_152, Some(GemmTile::Tile64x64K16)).1.is_none());
        // ... and degrade with a note when they do not.
        let (got, note) = select_linear_tiles(16_384, Some(GemmTile::Tile128x64K32));
        assert_eq!(got, vec![GemmTile::Tile64x64K16]);
        let note = note.expect("a fallback must be reported");
        assert!(note.contains("128x64"), "{note}");
        assert!(note.contains("64x64k16"), "{note}");

        // Mid-tier adapter (20 KiB): requesting 128x64 falls back to 64x64 (17,408 B),
        // not all the way down to 64x64k16.
        let (got, note) = select_linear_tiles(20_000, Some(GemmTile::Tile128x64K32));
        assert_eq!(got, vec![GemmTile::Tile64x64K32]);
        let note = note.expect("a fallback must be reported");
        assert!(note.contains("64x64"), "{note}");
    }

    /// Every tile the policy can hand out is one the generator can emit, and
    /// `GemmTile::parse` round-trips the env spellings the benches use.
    #[test]
    fn tile_names_round_trip() {
        for t in GemmTile::ALL {
            assert_eq!(GemmTile::parse(t.label()), Some(t));
        }
        assert_eq!(GemmTile::parse("128x64x32"), Some(GemmTile::Tile128x64K32));
        assert_eq!(GemmTile::parse("64x64x32"), Some(GemmTile::Tile64x64K32));
        assert_eq!(GemmTile::parse("64x64x16"), Some(GemmTile::Tile64x64K16));
        assert_eq!(GemmTile::parse("nonsense"), None);
    }

    /// The geometry rule, pinned at the shapes the four modes actually launch.
    /// `n = 512` is `o` and `fc2`; `n = 1536` is `qkv`; `n = 2048` is `fc1`.
    #[test]
    fn tile_choice_is_pinned_at_production_shapes() {
        let all = GemmTile::ALL;
        // n == 512 is starved at any seq: 8 column tiles is not a wave on 6 SMs
        // until the row tile adds some.
        for seq in [4u32, 64, 128, 341, 380, 505, 541] {
            assert_eq!(pick_linear_tile(seq, 512, &all, true), GemmTile::Tile64x64K32, "seq={seq} n=512");
        }
        // Wide projections keep the 128-row tile once the grid is big enough...
        for (seq, n) in [(505u32, 1536u32), (541, 1536), (505, 2048), (684, 2048), (464, 2048)] {
            assert_eq!(pick_linear_tile(seq, n, &all, true), GemmTile::Tile128x64K32, "seq={seq} n={n}");
        }
        // ... and switch to the narrow one where the wide tile's row padding is
        // what dominates: the rows the caller never asked for, or a grid too small
        // to fill the SMs.
        for (seq, n) in [(4u32, 1536u32), (64, 2048), (96, 2048), (256, 1536), (17, 2048)] {
            assert_eq!(pick_linear_tile(seq, n, &all, true), GemmTile::Tile64x64K32, "seq={seq} n={n}");
        }
        // The measured crossover for the wide projections: 128 rows is enough
        // padding to be worth it from `m = 384` up at `n >= 1536`, and from
        // `m = 272`-ish at `n = 2048`.
        for (seq, n) in [(380u32, 1536u32), (505, 1536), (341, 2048), (380, 2048)] {
            assert_eq!(pick_linear_tile(seq, n, &all, true), GemmTile::Tile128x64K32, "seq={seq} n={n}");
        }
        // A device that only has the 16 KiB tier gets it whatever the geometry.
        let k16 = [GemmTile::Tile64x64K16];
        assert_eq!(pick_linear_tile(512, 2048, &k16, true), GemmTile::Tile64x64K16);
        assert_eq!(pick_linear_tile(4, 8, &k16, true), GemmTile::Tile64x64K16);
        // The predicate itself, so a change to the rule fails here and not only in
        // a benchmark.
        assert!(linear_prefers_narrow(380, 512, true));
        assert!(linear_prefers_narrow(684, 512, true));
        assert!(linear_prefers_narrow(64, 2048, true));
        assert!(linear_prefers_narrow(256, 1536, true));
        assert!(!linear_prefers_narrow(256, 2048, true));
        assert!(!linear_prefers_narrow(380, 1536, true));
        assert!(!linear_prefers_narrow(684, 2048, true));
        assert!(linear_prefers_narrow(17, 24, true));
        // The integrated-GPU counterpart: the `n <= 512` clause is the device's,
        // the padding clauses stay geometry's.
        assert!(!linear_prefers_narrow(380, 512, false));
        assert!(!linear_prefers_narrow(684, 512, false));
        assert!(linear_prefers_narrow(64, 2048, false));
        assert!(linear_prefers_narrow(256, 1536, false));
        assert!(!linear_prefers_narrow(256, 2048, false));
        assert!(linear_prefers_narrow(17, 24, false));
        assert_eq!(gemm_tile_override(), None, "tests must not inherit a forced tile");
    }

    /// The emitted WGSL has to carry the layout the shared-byte numbers describe:
    /// `vec4` storage for both operands, a padded `sa` stride, no barrier before
    /// the staging writes, and no `enable subgroups;` anywhere in the crate.
    #[test]
    fn generated_wgsl_carries_the_layout() {
        for t in GemmTile::ALL {
            for ep in GemmEpilogue::ALL {
                let w = linear_gemm_wgsl(t, ep, false);
                assert!(w.contains("@workgroup_size(16, 16)"), "{}", t.label());
                assert!(w.contains("var<storage, read> A: array<vec4<f32>>"), "{}", t.label());
                assert!(w.contains("var<storage, read> Wt: array<vec4<f32>>"), "{}", t.label());
                assert!(
                    w.contains(&format!("const AST: u32 = {}u;", t.bk() / 4 + 1)),
                    "{}: padded A stride",
                    t.label()
                );
                assert!(
                    w.contains(&format!(
                        "var<workgroup> sa: array<vec4<f32>, {}>;",
                        t.bm() * (t.bk() / 4 + 1)
                    )),
                    "{}: sa size",
                    t.label()
                );
                assert!(
                    w.contains(&format!(
                        "var<workgroup> sb: array<vec4<f32>, {}>;",
                        t.bk() * (t.bn() / 4)
                    )),
                    "{}: sb size",
                    t.label()
                );
                assert!(!w.contains("enable subgroups"), "{}", t.label());
                // The epilogue is compile-time: only `Gelu` carries the erf helper,
                // only `ResidualAdd` reads `C` on the right-hand side.
                assert_eq!(w.contains("fn erf_as"), ep == GemmEpilogue::Gelu, "{}", ep.label());
                let reads_c = w.contains("= C[row0 * g.n + col + 0u] + v0_0;");
                assert_eq!(reads_c, ep == GemmEpilogue::ResidualAdd, "{}", ep.label());
                // Every store is lane-guarded so `N % 4 != 0` cannot write past the
                // end of a row.
                assert!(w.contains("if (col + 3u < g.n)"), "{}", t.label());
            }
        }
    }

    /// The strided attention GEMMs are untouched by the linear rewrite; their tile
    /// selection still has to fit whatever the adapter reports.
    #[test]
    fn strided_tiles_still_fit_their_limit() {
        for limit in [16_384u32, 32_768, 49_152] {
            for (tm, tn) in [(8usize, 8usize), (8, 4)] {
                let c = select_strided_gemm_config(limit, tm, tn, 16, false);
                assert!(c.shared_bytes() <= limit as usize);
            }
        }
    }

    /// Every `(tile, epilogue)` of both widths must be valid WGSL under the
    /// capabilities a `SHADER_F16` + `SUBGROUP` device validates with. This is the
    /// static half of the f16 work: a `vec4<f16>` staging tile that does not widen
    /// before the `fma`, or an `enable f16;` in the wrong place, fails here without
    /// needing a GPU that can run it.
    #[test]
    fn every_linear_shader_is_valid_wgsl_in_both_widths() {
        fn validate(src: &str) -> Result<(), String> {
            let module =
                wgpu::naga::front::wgsl::parse_str(src).map_err(|e| format!("parse: {e}"))?;
            let mut v = wgpu::naga::valid::Validator::new(
                wgpu::naga::valid::ValidationFlags::all(),
                wgpu::naga::valid::Capabilities::SHADER_FLOAT16
                    | wgpu::naga::valid::Capabilities::SUBGROUP,
            );
            v.validate(&module).map_err(|e| format!("validate: {e:?}"))?;
            Ok(())
        }
        let mut n_f16 = 0;
        let mut n_f32 = 0;
        for t in GemmTile::ALL {
            for ep in GemmEpilogue::ALL {
                // ---- f32: the Stage 2 shader, unchanged
                let w = linear_gemm_wgsl(t, ep, false);
                assert!(!w.contains("enable f16;"), "{} {}", t.label(), ep.label());
                assert!(!w.contains("f16"), "{} {}", t.label(), ep.label());
                assert!(!w.contains("enable subgroups"), "{} {}", t.label(), ep.label());
                assert!(
                    w.contains(&format!("var<workgroup> sa: array<vec4<f32>, {}>;", t.bm() * (t.bk() / 4 + 1))),
                    "{} {}",
                    t.label(),
                    ep.label()
                );
                validate(&w).unwrap_or_else(|e| panic!("{} {} f32: {e}", t.label(), ep.label()));
                n_f32 += 1;

                // ---- f16: half the shared storage, widen before the fma
                let w = linear_gemm_wgsl(t, ep, true);
                let what = format!("{} {} f16", t.label(), ep.label());
                assert!(w.starts_with("enable f16;\n"), "{what} must lead with the directive");
                assert!(!w.contains("enable subgroups"), "{what}");
                assert!(w.contains(&format!(
                    "var<workgroup> sa: array<vec4<f16>, {}>;",
                    t.bm() * (t.bk() / 4 + 1)
                )), "{what}: sa is an f16 tile");
                assert!(w.contains(&format!(
                    "var<workgroup> sb: array<vec4<f16>, {}>;",
                    t.bk() * (t.bn() / 4)
                )), "{what}: sb is an f16 tile");
                // The staging loads stay f32 and narrow on the store...
                assert!(w.contains("= vec4<f16>(va0);"), "{what}");
                assert!(w.contains("= vec4<f16>(vb0);"), "{what}");
                // ... and every shared read widens before the FMA.
                assert!(w.contains("vec4<f32>(sa["), "{what}");
                assert!(w.contains("vec4<f32>(sb["), "{what}");
                assert!(w.contains("acc0 = fma(vec4<f32>(a0_0[0]), b0_0, acc0);"), "{what}");
                validate(&w).unwrap_or_else(|e| panic!("{what}: {e}"));
                n_f16 += 1;
            }
        }
        assert_eq!((n_f16, n_f32), (12, 12));
    }

    /// `vec4<f16>` is 8 bytes, so the f16 tier footprint is exactly half and the
    /// ladder moves accordingly: a 16 KiB adapter that only holds `64x64k16` in f32
    /// holds all three tiers in f16.
    #[test]
    fn f16_tiers_halve_the_footprint() {
        use super::{
            select_linear_tiles_for, GEMM_128X64_K32_F16_BYTES, GEMM_64X64_K16_F16_BYTES,
            GEMM_64X64_K32_F16_BYTES,
        };
        assert_eq!(GemmTile::Tile128x64K32.shared_bytes_for(true), 13_312);
        assert_eq!(GemmTile::Tile128x64K32.shared_bytes_for(true), GEMM_128X64_K32_F16_BYTES);
        assert_eq!(GemmTile::Tile64x64K32.shared_bytes_for(true), 8_704);
        assert_eq!(GemmTile::Tile64x64K32.shared_bytes_for(true), GEMM_64X64_K32_F16_BYTES);
        assert_eq!(GemmTile::Tile64x64K16.shared_bytes_for(true), 4_608);
        assert_eq!(GemmTile::Tile64x64K16.shared_bytes_for(true), GEMM_64X64_K16_F16_BYTES);
        for t in GemmTile::ALL {
            assert_eq!(t.shared_bytes_for(true) * 2, t.shared_bytes_for(false), "{}", t.label());
            assert_eq!(t.shared_bytes_for(false), t.shared_bytes(), "{}", t.label());
        }
        // 16 KiB adapter: one tier in f32, all three in f16.
        assert_eq!(select_linear_tiles_for(16_384, None, false).0, vec![GemmTile::Tile64x64K16]);
        assert_eq!(select_linear_tiles_for(16_384, None, true).0, GemmTile::ALL.to_vec());
        // A forced tier that only fits in f16 is honoured there and degrades in f32.
        assert_eq!(
            select_linear_tiles_for(16_384, Some(GemmTile::Tile128x64K32), true).0,
            vec![GemmTile::Tile128x64K32]
        );
        assert_eq!(
            select_linear_tiles_for(16_384, Some(GemmTile::Tile128x64K32), false).0,
            vec![GemmTile::Tile64x64K16]
        );
    }
}
