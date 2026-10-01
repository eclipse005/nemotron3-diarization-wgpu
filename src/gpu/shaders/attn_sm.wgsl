struct Cfg { rows: u32, cols: u32, valid: u32, scale: f32 }
@group(0) @binding(0) var<storage, read_write> S: array<f32>;
@group(0) @binding(1) var<uniform> cfg: Cfg;

// 8 rows per workgroup, 32 lanes per row. The reduction is 5 barrier steps and it
// is amortised over 8 independent rows, so the barrier cost per row drops ~13x
// versus one 256-lane workgroup per row.
const RX: u32 = 32u;
const RY: u32 = 8u;
var<workgroup> red: array<f32, 256>;

@compute @workgroup_size(32, 8)
fn softmax_rows(@builtin(workgroup_id) wgid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    // `live` guards only the global accesses — never an early return, because the
    // reductions below are workgroup barriers and those must be reached uniformly.
    let r = wgid.x * RY + lid.y;
    let live = r < cfg.rows;
    let row = select(0u, r, live);
    let lane = lid.x;
    let valid = cfg.valid;
    let base = row * cfg.cols;
    var mx = -1.0e30;
    for (var i = lane; i < valid; i += RX) {
        if (live) { mx = max(mx, S[base + i]); }
    }
    red[lid.y * RX + lane] = mx;
    workgroupBarrier();
    for (var k = RX >> 1u; k > 0u; k >>= 1u) {
        if (lane < k) { red[lid.y * RX + lane] = max(red[lid.y * RX + lane], red[lid.y * RX + lane + k]); }
        workgroupBarrier();
    }
    let gmax = red[lid.y * RX];
    workgroupBarrier();
    var sm = 0.0;
    for (var i = lane; i < valid; i += RX) {
        if (live) {
            let e = exp((S[base + i] - gmax) * cfg.scale);
            S[base + i] = e;
            sm += e;
        }
    }
    // masked keys contribute exactly zero to PV
    for (var i = valid + lane; i < cfg.cols; i += RX) {
        if (live) { S[base + i] = 0.0; }
    }
    red[lid.y * RX + lane] = sm;
    workgroupBarrier();
    for (var k = RX >> 1u; k > 0u; k >>= 1u) {
        if (lane < k) { red[lid.y * RX + lane] += red[lid.y * RX + lane + k]; }
        workgroupBarrier();
    }
    let inv = 1.0 / red[lid.y * RX];
    for (var i = lane; i < valid; i += RX) {
        if (live) { S[base + i] *= inv; }
    }
}
