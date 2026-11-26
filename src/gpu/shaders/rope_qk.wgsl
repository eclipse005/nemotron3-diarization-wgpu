// Rotary position embedding over **both** the Q and the K column blocks of the
// packed `[seq, 3*hidden]` QKV buffer, in one dispatch.
//
// The two blocks are rotated with the *same* `cos`/`sin` values for a given
// `(t, head, i)`, so splitting this into a `rope_q` and a `rope_k` pass loaded those
// tables twice and cost two dispatches per layer (62 per window instead of 31).
// The V block is never touched: `rope` is only applied to Q and K in the reference.
//
// One thread per `(t, head, i)` pair with `i < hd/2`, so consecutive lanes read
// consecutive elements and every global access coalesces.
struct Cfg { seq: u32, heads: u32, hd: u32, hidden: u32, row_stride: u32, _p0: u32, _p1: u32, _p2: u32 }
@group(0) @binding(0) var<storage, read_write> X: array<f32>;
@group(0) @binding(1) var<storage, read> Cos: array<f32>;
@group(0) @binding(2) var<storage, read> Sin: array<f32>;
@group(0) @binding(3) var<uniform> cfg: Cfg;

// `x1` is the first half of the pair, `x2` the second. The two halves use their own
// table entries (`c1`/`s1` and `c2`/`s2`) exactly as `rope.wgsl` did, even though
// `rope_tables` writes `cos[t*hd + half + i] == cos[t*hd + i]`: keeping the same
// indexing keeps the arithmetic bit-identical.
fn rot(base: u32, half: u32, c1: f32, s1: f32, c2: f32, s2: f32) {
    let x1 = X[base];
    let x2 = X[base + half];
    X[base] = x1 * c1 - x2 * s1;
    X[base + half] = x2 * c2 + x1 * s2;
}

@compute @workgroup_size(64)
fn rope_qk(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let half = cfg.hd / 2u;
    if (idx >= cfg.seq * cfg.heads * half) { return; }
    let i = idx % half;
    let t = (idx / half) % cfg.seq;
    let head = idx / (half * cfg.seq);
    let c = t * cfg.hd + i;
    let c1 = Cos[c];
    let s1 = Sin[c];
    let c2 = Cos[c + half];
    let s2 = Sin[c + half];
    // `row_stride` is the packed buffer's row length (3*hidden), `head * hd` the
    // head's offset inside its block and `hidden` the K block's column offset.
    let off = t * cfg.row_stride + head * cfg.hd + i;
    rot(off, half, c1, s1, c2, s2);
    rot(cfg.hidden + off, half, c1, s1, c2, s2);
}
