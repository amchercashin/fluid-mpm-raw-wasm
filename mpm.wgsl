// === MODULE: PHYSICS ===
// 2D MLS-MPM Fluid Physics Compute Shaders (WebGPU / WGSL)
// Полная физика mpm.wasm на GPU с кэш-оптимизированной памятью:
// - раздельный gridMass (помещается в L1/L2) + чередующийся gridMom [vx, vy] (вдвое меньше кэш-линий!)
// - 3x3 квадратичный B-сплайн (ноль сетки), точные зеркальные стенки,
//   строго положительный EOS, объёмное гашение дивергенции, вязкость Навье-Стокса,
//   вихри APIC и подсеточное турбулентное залечивание складок волн.

struct Params {
  nx: u32,
  ny: u32,
  rw: u32,
  rh: u32,

  n: u32,
  fillMode: u32,
  dotSize: u32,
  tActive: u32,

  gx: f32,
  gy: f32,
  dt: f32,
  stiff: f32,

  visc: f32,
  damp: f32,
  restDens: f32,
  invRest: f32,

  tx: f32,
  ty: f32,
  tvx: f32,
  tvy: f32,

  trad2: f32,
  jitterK: f32,
  frameSeed: u32,
  bgU32: u32,

  impCx: f32,
  impCy: f32,
  impStr: f32,
  impSlope: f32,
};

const FP_SCALE: f32 = 65536.0;
const INV_FP: f32   = 1.0 / 65536.0;

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read_write> posVel: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> cMat: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> gridMass: array<atomic<i32>>;
@group(0) @binding(4) var<storage, read_write> gridMom: array<atomic<i32>>;
@group(0) @binding(5) var<storage, read_write> gridD: array<f32>;
@group(0) @binding(6) var<storage, read_write> gridVel: array<vec2<f32>>;

fn pcg(v_in: u32) -> u32 {
  let state = v_in * 747796405u + 2891336453u;
  let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
  return (word >> 22u) ^ word;
}

@compute @workgroup_size(256)
fn cs_init(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= P.n) { return; }

  let h1 = pcg(idx * 2u + P.frameSeed);
  let h2 = pcg(idx * 2u + 1u + P.frameSeed * 3u);
  let r1 = f32(h1 & 0xFFFFFu) * (1.0 / 1048576.0);
  let r2 = f32(h2 & 0xFFFFFu) * (1.0 / 1048576.0);

  let iw = f32(P.nx) - 6.0;
  let ih = f32(P.ny) - 6.0;
  var x: f32;
  var y: f32;
  if (P.fillMode == 0u) {
    x = 2.5 + r1 * iw * 0.66;
    y = 2.5 + ih - r2 * ih * 0.65;
  } else if (P.fillMode == 1u) {
    x = 2.5 + r1 * iw;
    y = 2.5 + ih - r2 * ih * 0.43;
  } else {
    x = 2.5 + iw * (0.18 + r1 * 0.64);
    y = 2.5 + ih * (0.06 + r2 * 0.67);
  }
  posVel[idx] = vec4<f32>(x, y, 0.0, 0.0);
  cMat[idx] = vec4<f32>(0.0);
}

@compute @workgroup_size(256)
fn cs_impulse(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= P.n) { return; }
  var pv = posVel[idx];
  let dx = pv.x - P.impCx;
  let dy = pv.y - P.impCy;
  pv.z += P.impStr * 0.62 + dy * P.impSlope;
  pv.w += P.impStr * -0.52 - dx * P.impSlope;
  posVel[idx] = pv;
}

@compute @workgroup_size(256)
fn cs_clear_grid(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  let cells = P.nx * P.ny;
  if (idx >= cells) { return; }
  atomicStore(&gridMass[idx], 0);
  let mIdx = idx * 2u;
  atomicStore(&gridMom[mIdx], 0);
  atomicStore(&gridMom[mIdx + 1u], 0);
}

@compute @workgroup_size(256)
fn cs_p2g_mass(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= P.n) { return; }
  let pos = posVel[idx].xy;

  let bx = i32(pos.x - 0.5);
  let by = i32(pos.y - 0.5);
  let fx = pos.x - f32(bx);
  let fy = pos.y - f32(by);

  let t0x = 1.5 - fx; let t1x = fx - 1.0; let t2x = fx - 0.5;
  let wx0 = 0.5 * t0x * t0x; let wx1 = 0.75 - t1x * t1x; let wx2 = 0.5 * t2x * t2x;
  let t0y = 1.5 - fy; let t1y = fy - 1.0; let t2y = fy - 0.5;
  let wy0 = 0.5 * t0y * t0y * FP_SCALE;
  let wy1 = (0.75 - t1y * t1y) * FP_SCALE;
  let wy2 = 0.5 * t2y * t2y * FP_SCALE;

  let nx = i32(P.nx);
  let row0 = by * nx + bx;
  let row1 = row0 + nx;
  let row2 = row1 + nx;

  atomicAdd(&gridMass[row0],     i32(round(wx0 * wy0)));
  atomicAdd(&gridMass[row0 + 1], i32(round(wx1 * wy0)));
  atomicAdd(&gridMass[row0 + 2], i32(round(wx2 * wy0)));

  atomicAdd(&gridMass[row1],     i32(round(wx0 * wy1)));
  atomicAdd(&gridMass[row1 + 1], i32(round(wx1 * wy1)));
  atomicAdd(&gridMass[row1 + 2], i32(round(wx2 * wy1)));

  atomicAdd(&gridMass[row2],     i32(round(wx0 * wy2)));
  atomicAdd(&gridMass[row2 + 1], i32(round(wx1 * wy2)));
  atomicAdd(&gridMass[row2 + 2], i32(round(wx2 * wy2)));
}

@compute @workgroup_size(256)
fn cs_mirror_density(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  let cells = P.nx * P.ny;
  if (idx >= cells) { return; }

  let nx = P.nx;
  let ny = P.ny;
  let i = idx % nx;
  let j = idx / nx;

  var i0 = i; var i1 = i; var twoX = false;
  if (i == 2u || i == 3u) { i0 = 2u; i1 = 3u; twoX = true; }
  else if (i == nx - 4u || i == nx - 3u) { i0 = nx - 4u; i1 = nx - 3u; twoX = true; }

  var j0 = j; var j1 = j; var twoY = false;
  if (j == 2u || j == 3u) { j0 = 2u; j1 = 3u; twoY = true; }
  else if (j == ny - 4u || j == ny - 3u) { j0 = ny - 4u; j1 = ny - 3u; twoY = true; }

  var sum = f32(atomicLoad(&gridMass[j0 * nx + i0]));
  if (twoX) { sum += f32(atomicLoad(&gridMass[j0 * nx + i1])); }
  if (twoY) {
    sum += f32(atomicLoad(&gridMass[j1 * nx + i0]));
    if (twoX) { sum += f32(atomicLoad(&gridMass[j1 * nx + i1])); }
  }
  gridD[idx] = sum * INV_FP;
}

@compute @workgroup_size(256)
fn cs_p2g_momentum(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= P.n) { return; }

  let pv = posVel[idx];
  let cm = cMat[idx];

  let bx = i32(pv.x - 0.5);
  let by = i32(pv.y - 0.5);
  let fx = pv.x - f32(bx);
  let fy = pv.y - f32(by);

  let t0x = 1.5 - fx; let t1x = fx - 1.0; let t2x = fx - 0.5;
  let wx0 = 0.5 * t0x * t0x; let wx1 = 0.75 - t1x * t1x; let wx2 = 0.5 * t2x * t2x;
  let t0y = 1.5 - fy; let t1y = fy - 1.0; let t2y = fy - 0.5;
  let wy0 = 0.5 * t0y * t0y; let wy1 = 0.75 - t1y * t1y; let wy2 = 0.5 * t2y * t2y;

  let nx = i32(P.nx);
  let row0 = by * nx + bx;
  let row1 = row0 + nx;
  let row2 = row1 + nx;

  let dens =
    (gridD[row0] * wx0 + gridD[row0 + 1] * wx1 + gridD[row0 + 2] * wx2) * wy0 +
    (gridD[row1] * wx0 + gridD[row1 + 1] * wx1 + gridD[row1 + 2] * wx2) * wy1 +
    (gridD[row2] * wx0 + gridD[row2 + 1] * wx1 + gridD[row2 + 2] * wx2) * wy2;

  let dr = max(0.0, dens * P.invRest - 1.0);
  let press = min(80.0, P.stiff * dr * (1.0 + 0.5 * dr));
  let vol = P.restDens / max(dens, 0.40 * P.restDens);
  let pTerm = 4.0 * P.dt * vol * press;

  let bulk = -0.22 * (cm.x + cm.w);
  let vK = -4.0 * P.dt * P.visc;
  let a00 = cm.x + pTerm + bulk + vK * (2.0 * cm.x);
  let a11 = cm.w + pTerm + bulk + vK * (2.0 * cm.w);
  let sh  = vK * (cm.y + cm.z);
  let a01 = cm.y + sh;
  let a10 = cm.z + sh;

  let dx0 = -fx; let dx1 = 1.0 - fx; let dx2 = 2.0 - fx;
  let dy0 = -fy; let dy1 = 1.0 - fy; let dy2 = 2.0 - fy;

  // Чередующаяся запись [vx, vy]: 6 подряд идущих i32 на строку = 1 кэш-линия (24 байта)!
  {
    let bxr = pv.z + a01 * dy0; let byr = pv.w + a11 * dy0;
    let s = wy0 * FP_SCALE;
    let w0 = wx0 * s; let w1 = wx1 * s; let w2 = wx2 * s;
    let m0 = row0 * 2;
    atomicAdd(&gridMom[m0],     i32(round(w0 * (bxr + a00 * dx0))));
    atomicAdd(&gridMom[m0 + 1], i32(round(w0 * (byr + a10 * dx0))));
    atomicAdd(&gridMom[m0 + 2], i32(round(w1 * (bxr + a00 * dx1))));
    atomicAdd(&gridMom[m0 + 3], i32(round(w1 * (byr + a10 * dx1))));
    atomicAdd(&gridMom[m0 + 4], i32(round(w2 * (bxr + a00 * dx2))));
    atomicAdd(&gridMom[m0 + 5], i32(round(w2 * (byr + a10 * dx2))));
  }
  {
    let bxr = pv.z + a01 * dy1; let byr = pv.w + a11 * dy1;
    let s = wy1 * FP_SCALE;
    let w0 = wx0 * s; let w1 = wx1 * s; let w2 = wx2 * s;
    let m1 = row1 * 2;
    atomicAdd(&gridMom[m1],     i32(round(w0 * (bxr + a00 * dx0))));
    atomicAdd(&gridMom[m1 + 1], i32(round(w0 * (byr + a10 * dx0))));
    atomicAdd(&gridMom[m1 + 2], i32(round(w1 * (bxr + a00 * dx1))));
    atomicAdd(&gridMom[m1 + 3], i32(round(w1 * (byr + a10 * dx1))));
    atomicAdd(&gridMom[m1 + 4], i32(round(w2 * (bxr + a00 * dx2))));
    atomicAdd(&gridMom[m1 + 5], i32(round(w2 * (byr + a10 * dx2))));
  }
  {
    let bxr = pv.z + a01 * dy2; let byr = pv.w + a11 * dy2;
    let s = wy2 * FP_SCALE;
    let w0 = wx0 * s; let w1 = wx1 * s; let w2 = wx2 * s;
    let m2 = row2 * 2;
    atomicAdd(&gridMom[m2],     i32(round(w0 * (bxr + a00 * dx0))));
    atomicAdd(&gridMom[m2 + 1], i32(round(w0 * (byr + a10 * dx0))));
    atomicAdd(&gridMom[m2 + 2], i32(round(w1 * (bxr + a00 * dx1))));
    atomicAdd(&gridMom[m2 + 3], i32(round(w1 * (byr + a10 * dx1))));
    atomicAdd(&gridMom[m2 + 4], i32(round(w2 * (bxr + a00 * dx2))));
    atomicAdd(&gridMom[m2 + 5], i32(round(w2 * (byr + a10 * dx2))));
  }
}

@compute @workgroup_size(256)
fn cs_grid_update(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  let cells = P.nx * P.ny;
  if (idx >= cells) { return; }

  let m = f32(atomicLoad(&gridMass[idx])) * INV_FP;
  if (m <= 0.0001) {
    gridVel[idx] = vec2<f32>(0.0, 0.0);
    return;
  }

  let invM = INV_FP / m;
  let mIdx = idx * 2u;
  var vx = f32(atomicLoad(&gridMom[mIdx])) * invM + P.gx * P.dt;
  var vy = f32(atomicLoad(&gridMom[mIdx + 1u])) * invM + P.gy * P.dt;

  let i = idx % P.nx;
  let j = idx / P.nx;

  if (P.tActive != 0u) {
    let dx = f32(i) - P.tx;
    let dy = f32(j) - P.ty;
    let d2 = dx * dx + dy * dy;
    if (d2 < P.trad2) {
      let falloff = 1.0 - d2 / P.trad2;
      vx += falloff * ((P.tvx - vx) * 0.42 + dx * 0.22);
      vy += falloff * ((P.tvy - vy) * 0.42 + dy * 0.22);
    }
  }

  vx = clamp(vx, -3.4, 3.4);
  vy = clamp(vy, -3.4, 3.4);

  if ((i <= 2u && vx < 0.0) || (i >= P.nx - 3u && vx > 0.0)) {
    vx = 0.0;
    vy *= 0.88;
  }
  if ((j <= 2u && vy < 0.0) || (j >= P.ny - 3u && vy > 0.0)) {
    vy = 0.0;
    vx *= 0.88;
  }

  gridVel[idx] = vec2<f32>(vx, vy);
}

@compute @workgroup_size(256)
fn cs_g2p(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= P.n) { return; }

  let pos = posVel[idx].xy;
  let bx = i32(pos.x - 0.5);
  let by = i32(pos.y - 0.5);
  let fx = pos.x - f32(bx);
  let fy = pos.y - f32(by);

  let t0x = 1.5 - fx; let t1x = fx - 1.0; let t2x = fx - 0.5;
  let wx0 = 0.5 * t0x * t0x; let wx1 = 0.75 - t1x * t1x; let wx2 = 0.5 * t2x * t2x;
  let t0y = 1.5 - fy; let t1y = fy - 1.0; let t2y = fy - 0.5;
  let wy0 = 0.5 * t0y * t0y; let wy1 = 0.75 - t1y * t1y; let wy2 = 0.5 * t2y * t2y;

  let dx0 = -fx; let dx1 = 1.0 - fx; let dx2 = 2.0 - fx;
  let dy0 = -fy; let dy1 = 1.0 - fy; let dy2 = 2.0 - fy;

  let nx = i32(P.nx);
  let row0 = by * nx + bx;
  let row1 = row0 + nx;
  let row2 = row1 + nx;

  var nv = vec2<f32>(0.0);
  var b00: f32 = 0.0; var b01: f32 = 0.0;
  var b10: f32 = 0.0; var b11: f32 = 0.0;

  {
    let g0 = gridVel[row0]     * (wx0 * wy0);
    let g1 = gridVel[row0 + 1] * (wx1 * wy0);
    let g2 = gridVel[row0 + 2] * (wx2 * wy0);
    let rs = g0 + g1 + g2;
    nv += rs;
    b00 += g0.x * dx0 + g1.x * dx1 + g2.x * dx2;
    b01 += rs.x * dy0;
    b10 += g0.y * dx0 + g1.y * dx1 + g2.y * dx2;
    b11 += rs.y * dy0;
  }
  {
    let g0 = gridVel[row1]     * (wx0 * wy1);
    let g1 = gridVel[row1 + 1] * (wx1 * wy1);
    let g2 = gridVel[row1 + 2] * (wx2 * wy1);
    let rs = g0 + g1 + g2;
    nv += rs;
    b00 += g0.x * dx0 + g1.x * dx1 + g2.x * dx2;
    b01 += rs.x * dy1;
    b10 += g0.y * dx0 + g1.y * dx1 + g2.y * dx2;
    b11 += rs.y * dy1;
  }
  {
    let g0 = gridVel[row2]     * (wx0 * wy2);
    let g1 = gridVel[row2 + 1] * (wx1 * wy2);
    let g2 = gridVel[row2 + 2] * (wx2 * wy2);
    let rs = g0 + g1 + g2;
    nv += rs;
    b00 += g0.x * dx0 + g1.x * dx1 + g2.x * dx2;
    b01 += rs.x * dy2;
    b10 += g0.y * dx0 + g1.y * dx1 + g2.y * dx2;
    b11 += rs.y * dy2;
  }

  nv *= P.damp;

  let amp = min(0.065, (abs(nv.x) + abs(nv.y)) * P.jitterK);
  let h = pcg(idx ^ P.frameSeed ^ bitcast<u32>(pos.x));
  let jx = (f32((h >> 16u) & 255u) * (1.0 / 127.5) - 1.0) * amp;
  let jy = (f32((h >> 24u) & 255u) * (1.0 / 127.5) - 1.0) * amp;

  let nxPos = clamp(pos.x + nv.x * P.dt + jx, 2.5, f32(P.nx) - 3.5);
  let nyPos = clamp(pos.y + nv.y * P.dt + jy, 2.5, f32(P.ny) - 3.5);

  posVel[idx] = vec4<f32>(nxPos, nyPos, nv.x, nv.y);
  cMat[idx] = clamp(vec4<f32>(b00, b01, b10, b11) * 2.95, vec4<f32>(-2.2), vec4<f32>(2.2));
}

// === MODULE: RENDER ===
struct Params {
  nx: u32, ny: u32, rw: u32, rh: u32,
  n: u32, fillMode: u32, dotSize: u32, tActive: u32,
  gx: f32, gy: f32, dt: f32, stiff: f32,
  visc: f32, damp: f32, restDens: f32, invRest: f32,
  tx: f32, ty: f32, tvx: f32, tvy: f32,
  trad2: f32, jitterK: f32, frameSeed: u32, bgU32: u32,
  impCx: f32, impCy: f32, impStr: f32, impSlope: f32,
};

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> posVel: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> palette: array<u32>;
@group(0) @binding(3) var<storage, read_write> screenBuf: array<u32>;

@compute @workgroup_size(256)
fn cs_clear_screen(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= P.rw * P.rh) { return; }
  screenBuf[idx] = P.bgU32;
}

@compute @workgroup_size(256)
fn cs_render_particles(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= P.n) { return; }

  let pv = posVel[idx];
  let maxX = i32(P.rw) - select(1, 2, P.dotSize >= 2u);
  let maxY = i32(P.rh) - select(1, 2, P.dotSize >= 2u);

  let sx = f32(maxX) / (f32(P.nx) - 6.36);
  let sy = f32(maxY) / (f32(P.ny) - 6.36);

  let px = clamp(i32((pv.x - 2.68) * sx), 0, maxX);
  let py = clamp(i32((pv.y - 2.68) * sy), 0, maxY);

  let v2 = pv.z * pv.z + pv.w * pv.w;
  let pIdx = min(255u, u32(v2 * 42.0));
  let col = palette[pIdx];

  let off = u32(py) * P.rw + u32(px);
  screenBuf[off] = col;
  if (P.dotSize >= 2u) {
    screenBuf[off + 1u] = col;
    screenBuf[off + P.rw] = col;
    screenBuf[off + P.rw + 1u] = col;
  }
}

// === MODULE: PRESENT ===
struct Params {
  nx: u32, ny: u32, rw: u32, rh: u32,
  n: u32, fillMode: u32, dotSize: u32, tActive: u32,
  gx: f32, gy: f32, dt: f32, stiff: f32,
  visc: f32, damp: f32, restDens: f32, invRest: f32,
  tx: f32, ty: f32, tvx: f32, tvy: f32,
  trad2: f32, jitterK: f32, frameSeed: u32, bgU32: u32,
  impCx: f32, impCy: f32, impStr: f32, impSlope: f32,
};

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> screenBuf: array<u32>;

struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
};

@vertex
fn vs_present(@builtin(vertex_index) vi: u32) -> VsOut {
  var out: VsOut;
  let x = f32((vi << 1u) & 2u);
  let y = f32(vi & 2u);
  out.pos = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
  out.uv = vec2<f32>(x, y);
  return out;
}

@fragment
fn fs_present(in: VsOut) -> @location(0) vec4<f32> {
  let px = min(P.rw - 1u, u32(in.uv.x * f32(P.rw)));
  let py = min(P.rh - 1u, u32(in.uv.y * f32(P.rh)));
  let col = screenBuf[py * P.rw + px];
  return vec4<f32>(unpack4x8unorm(col).rgb, 1.0);
}
