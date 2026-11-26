// Transpose a row-major `Src[N, K]` into a row-major, zero-padded `Dst[K, N_pad]`
// with `N_pad = (N + 3) & !3`.
//
// This is the "online weight pre-transpose": the linear GEMM wants its weights as
// `[K, N_pad]` so that both of its operands are read as aligned `vec4`s along the
// contraction axis. Doing it here, once per weight at load time, is what removes the
// scalar-loading staging path from the GEMM entirely.
//
// 16x16 shared-memory tiles with a 17-float plane stride, the standard padding: the
// load side writes `tile[ly][lx]` (consecutive lanes -> consecutive columns, so it
// coalesces) and the store side reads `tile[lx][ly]`, which is a 17-stride walk and
// therefore conflict-free, then writes one contiguous run of `Dst` columns.
//
// The zero-fill of columns `N..N_pad` falls out of the guard, because the store side
// covers `N_pad` columns while the load side only reads `N` rows.
struct T { n: u32, k: u32, npad: u32, _p0: u32 }
@group(0) @binding(0) var<storage, read> Src: array<f32>;
@group(0) @binding(1) var<storage, read_write> Dst: array<f32>;
@group(0) @binding(2) var<uniform> t: T;

var<workgroup> tile: array<f32, 272>;

@compute @workgroup_size(16, 16)
fn transpose_2d(@builtin(workgroup_id) wgid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let lx = lid.x;
    let ly = lid.y;
    // Load: `Src[y0 + ly][x0 + lx]`, so a warp's lanes are contiguous in K.
    let sx = wgid.x * 16u + lx;
    let sy = wgid.y * 16u + ly;
    var v = 0.0;
    if (sx < t.k && sy < t.n) {
        v = Src[sy * t.k + sx];
    }
    tile[ly * 17u + lx] = v;
    workgroupBarrier();
    // Store: `Dst[x0 + ly][y0 + lx]`, so a warp's lanes are contiguous in N_pad.
    let dx = wgid.x * 16u + ly;
    let dy = wgid.y * 16u + lx;
    if (dx < t.k && dy < t.npad) {
        Dst[dx * t.npad + dy] = tile[lx * 17u + ly];
    }
}
