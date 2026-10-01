struct Cfg { n: u32, mode: u32, _p0: u32, _p1: u32 }
@group(0) @binding(0) var<storage, read_write> X: array<f32>;
@group(0) @binding(1) var<uniform> cfg: Cfg;

fn erf_as(z: f32) -> f32 {
    let ax = abs(z);
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp(-ax * ax);
    return select(-y, y, z >= 0.0);
}

@compute @workgroup_size(256)
fn unary(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= cfg.n) { return; }
    let x = X[i];
    if (cfg.mode == 0u) {
        // gelu erf: 0.5 * x * (1 + erf(x / sqrt(2)))
        X[i] = 0.5 * x * (1.0 + erf_as(x * 0.7071067811865476));
    } else {
        X[i] = max(x, 0.0);
    }
}
