struct Cfg { seq: u32, heads: u32, hd: u32, col: u32, row_stride: u32, _p0: u32, _p1: u32, _p2: u32 }
@group(0) @binding(0) var<storage, read_write> X: array<f32>;
@group(0) @binding(1) var<storage, read> Cos: array<f32>;
@group(0) @binding(2) var<storage, read> Sin: array<f32>;
@group(0) @binding(3) var<uniform> cfg: Cfg;

/// One thread per `(row, head, pair)`, so the `half` loop of the original
/// (one thread per `(row, head)`, striding by `hidden`) is gone: consecutive lanes
/// now read consecutive elements and every global access coalesces.
@compute @workgroup_size(64)
fn rope(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= cfg.seq * cfg.heads * (cfg.hd / 2u)) { return; }
    let hd = cfg.hd;
    let half = hd / 2u;
    let i = idx % half;
    let t = (idx / half) % cfg.seq;
    let head = idx / (half * cfg.seq);
    // `cfg.col` picks which column block of the packed buffer this pass rotates
    // (0 = Q, `hidden` = K) and `cfg.row_stride` is that buffer's row length,
    // `3*hidden`. Treating QKV as three separate `[seq, hidden]` matrices makes
    // both of these the wrong number by a factor of three.
    let base = cfg.col + t * cfg.row_stride + head * hd;
    let cbase = t * hd;
    let x1 = X[base + i];
    let x2 = X[base + half + i];
    X[base + i] = x1 * Cos[cbase + i] - x2 * Sin[cbase + i];
    X[base + half + i] = x2 * Cos[cbase + half + i] + x1 * Sin[cbase + half + i];
}
