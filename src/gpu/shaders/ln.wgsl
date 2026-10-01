struct Cfg { cols: u32, eps: f32, _p0: u32, _p1: u32 }
@group(0) @binding(0) var<storage, read> X: array<f32>;
@group(0) @binding(1) var<storage, read> Wt: array<f32>;
@group(0) @binding(2) var<storage, read> Bs: array<f32>;
@group(0) @binding(3) var<storage, read_write> Y: array<f32>;
@group(0) @binding(4) var<uniform> cfg: Cfg;

const BS: u32 = 256u;
var<workgroup> red: array<f32, 256>;

@compute @workgroup_size(256)
fn ln(@builtin(workgroup_id) wgid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = wgid.x;
    let cols = cfg.cols;
    var s = 0.0;
    for (var i = lid.x; i < cols; i += BS) { s += X[row * cols + i]; }
    red[lid.x] = s;
    workgroupBarrier();
    for (var k = BS >> 1u; k > 0u; k >>= 1u) {
        if (lid.x < k) { red[lid.x] += red[lid.x + k]; }
        workgroupBarrier();
    }
    let mean = red[0] / f32(cols);
    workgroupBarrier();
    var v = 0.0;
    for (var i = lid.x; i < cols; i += BS) {
        let d = X[row * cols + i] - mean;
        v += d * d;
    }
    red[lid.x] = v;
    workgroupBarrier();
    for (var k = BS >> 1u; k > 0u; k >>= 1u) {
        if (lid.x < k) { red[lid.x] += red[lid.x + k]; }
        workgroupBarrier();
    }
    let inv = inverseSqrt(red[0] / f32(cols) + cfg.eps);
    for (var i = lid.x; i < cols; i += BS) {
        Y[row * cols + i] = (X[row * cols + i] - mean) * inv * Wt[i] + Bs[i];
    }
}
