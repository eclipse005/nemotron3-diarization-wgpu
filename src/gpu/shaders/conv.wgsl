struct Cfg { frames: u32, hh: u32, out_c: u32, _p: u32 }
@group(0) @binding(0) var<storage, read> X: array<f32>;
@group(0) @binding(1) var<storage, read> W: array<f32>;
@group(0) @binding(2) var<storage, read> Bias: array<f32>;
@group(0) @binding(3) var<storage, read_write> Y: array<f32>;
@group(0) @binding(4) var<uniform> cfg: Cfg;

@compute @workgroup_size(8, 8)
fn conv(@builtin(workgroup_id) wgid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let t = wgid.x * 8u + lid.x;
    let oc = wgid.y * 8u + lid.y;
    if (t >= cfg.frames || oc >= cfg.out_c) { return; }
    let hh = cfg.hh;
    var acc = Bias[oc];
    for (var ic = 0u; ic < hh; ic++) {
        let wbase = (oc * hh + ic) * 3u;
        let left = select(0.0, X[(t - 1u) * hh + ic], t > 0u);
        let mid = X[t * hh + ic];
        let right = select(0.0, X[(t + 1u) * hh + ic], t + 1u < cfg.frames);
        acc += W[wbase] * left + W[wbase + 1u] * mid + W[wbase + 2u] * right;
    }
    Y[t * cfg.out_c + oc] = acc;
}
