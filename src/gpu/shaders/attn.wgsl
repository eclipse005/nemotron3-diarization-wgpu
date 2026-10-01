struct Cfg { seq: u32, heads: u32, hd: u32, valid: u32 }
@group(0) @binding(0) var<storage, read> Q: array<f32>;
@group(0) @binding(1) var<storage, read> K: array<f32>;
@group(0) @binding(2) var<storage, read> V: array<f32>;
@group(0) @binding(3) var<storage, read_write> Out: array<f32>;
@group(0) @binding(4) var<uniform> cfg: Cfg;

const WG: u32 = 64u;
var<workgroup> qsh: array<f32, 64>;
var<workgroup> red: array<f32, 64>;
var<workgroup> scores: array<f32, 1024>;

@compute @workgroup_size(64)
fn attn(@builtin(workgroup_id) wgid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let qi = wgid.x;
    let head = wgid.y;
    let t = lid.x;
    let hd = cfg.hd;
    let hidden = cfg.heads * hd;
    let valid = cfg.valid;
    qsh[t] = Q[qi * hidden + head * hd + t];
    workgroupBarrier();

    let scale = inverseSqrt(f32(hd));
    for (var j = t; j < valid; j += WG) {
        var acc = 0.0;
        let kb = j * hidden + head * hd;
        for (var d = 0u; d < hd; d += 4u) {
            acc += qsh[d] * K[kb + d] + qsh[d + 1u] * K[kb + d + 1u]
                + qsh[d + 2u] * K[kb + d + 2u] + qsh[d + 3u] * K[kb + d + 3u];
        }
        scores[j] = acc * scale;
    }
    workgroupBarrier();

    var mx = -1.0e30;
    for (var j = t; j < valid; j += WG) { mx = max(mx, scores[j]); }
    red[t] = mx;
    workgroupBarrier();
    for (var s = WG >> 1u; s > 0u; s >>= 1u) {
        if (t < s) { red[t] = max(red[t], red[t + s]); }
        workgroupBarrier();
    }
    let gmax = red[0];
    workgroupBarrier();

    var sm = 0.0;
    for (var j = t; j < valid; j += WG) {
        let e = exp(scores[j] - gmax);
        scores[j] = e;
        sm += e;
    }
    red[t] = sm;
    workgroupBarrier();
    for (var s = WG >> 1u; s > 0u; s >>= 1u) {
        if (t < s) { red[t] += red[t + s]; }
        workgroupBarrier();
    }
    let inv = 1.0 / red[0];
    workgroupBarrier();
    for (var j = t; j < valid; j += WG) { scores[j] *= inv; }
    workgroupBarrier();

    for (var d = t; d < hd; d += WG) {
        var acc = 0.0;
        for (var j = 0u; j < valid; j++) {
            acc += scores[j] * V[j * hidden + head * hd + d];
        }
        Out[qi * hidden + head * hd + d] = acc;
    }
}
