struct Cfg { frames: u32, hh: u32, _p0: u32, _p1: u32 }
@group(0) @binding(0) var<storage, read> X: array<f32>;
@group(0) @binding(1) var<storage, read_write> A: array<f32>;
@group(0) @binding(2) var<uniform> cfg: Cfg;

@compute @workgroup_size(256)
fn col3(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= cfg.frames * cfg.hh * 3u) { return; }
    let t = idx / (cfg.hh * 3u);
    let r = idx % (cfg.hh * 3u);
    let ic = r / 3u;
    let j = r % 3u;
    let src = i32(t) + i32(j) - 1;
    if (src < 0 || src >= i32(cfg.frames)) {
        A[idx] = 0.0;
    } else {
        A[idx] = X[u32(src) * cfg.hh + ic];
    }
}
