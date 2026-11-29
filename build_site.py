#!/usr/bin/env python3
"""
Генерирует самодостаточный index.html для 2D MLS-MPM жидкости в сырых байтах WASM SIMD,
встраивая mpm.wasm (fallback для file://) и карту секций/функций для HEX-инспектора.
"""

import json
import os

HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, maximum-scale=1, user-scalable=no, viewport-fit=cover">
<meta name="apple-mobile-web-app-capable" content="yes">
<meta name="apple-mobile-web-app-status-bar-style" content="black-translucent">
<meta name="theme-color" content="#040810">
<link rel="manifest" href="./manifest.json">
<title>MLS-MPM Вода · __WASM_SIZE__ Б чистого WASM SIMD</title>
<style>
  :root {
    --bg: #040810;
    --glass: rgba(9, 15, 28, 0.72);
    --glass-strong: rgba(7, 12, 24, 0.92);
    --border: rgba(255, 255, 255, 0.14);
    --text: #eef6ff;
    --muted: rgba(210, 228, 255, 0.65);
    --accent: #38d9ff;
  }
  * { box-sizing: border-box; -webkit-tap-highlight-color: transparent; }
  html, body {
    margin: 0; padding: 0; width: 100%; height: 100%;
    overflow: hidden; background: var(--bg); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "Inter", system-ui, sans-serif;
    touch-action: none; user-select: none; -webkit-user-select: none;
  }

  #stage {
    position: fixed; top: 50%; left: 50%;
    width: 100vw; height: 100vh;
    transform: translate(-50%, -50%);
    overflow: hidden;
  }

  #sim {
    position: absolute; inset: 0; width: 100%; height: 100%;
    display: block; cursor: grab; touch-action: none;
  }
  #sim:active { cursor: grabbing; }

  .top-bar {
    position: absolute;
    top: max(12px, env(safe-area-inset-top));
    left: max(12px, env(safe-area-inset-left));
    right: max(12px, env(safe-area-inset-right));
    display: flex; align-items: flex-start; justify-content: space-between;
    gap: 8px; pointer-events: none; z-index: 10;
  }

  .pill {
    pointer-events: auto;
    display: inline-flex; align-items: center; gap: 8px;
    padding: 8px 12px; border-radius: 999px;
    background: var(--glass);
    backdrop-filter: blur(18px); -webkit-backdrop-filter: blur(18px);
    border: 1px solid var(--border);
    color: var(--text); font-size: 12px; line-height: 1.2;
    box-shadow: 0 8px 28px rgba(0, 0, 0, 0.38);
    transition: transform 0.14s ease, border-color 0.2s ease, background 0.2s ease;
  }
  button.pill { cursor: pointer; }
  button.pill:active { transform: scale(0.95); }
  button.pill:hover { border-color: rgba(255, 255, 255, 0.28); }

  .g-dial {
    width: 24px; height: 24px; border-radius: 50%;
    border: 1.5px solid rgba(255, 255, 255, 0.25);
    position: relative; flex-shrink: 0;
    background: rgba(255, 255, 255, 0.05);
  }
  .g-dot {
    width: 7px; height: 7px; border-radius: 50%;
    background: var(--accent); box-shadow: 0 0 9px var(--accent);
    position: absolute; left: 50%; top: 50%;
    transform: translate(-50%, -50%); will-change: transform;
  }

  .badge-main { display: flex; flex-direction: column; gap: 2px; text-align: left; }
  .badge-title { font-weight: 650; letter-spacing: 0.02em; font-size: 12px; }
  .badge-sub { font-size: 11px; color: var(--muted); font-variant-numeric: tabular-nums; }

  .top-actions { display: flex; gap: 6px; pointer-events: none; flex-wrap: wrap; justify-content: flex-end; }
  .hex-btn {
    font-family: ui-monospace, "SF Mono", Menlo, monospace;
    font-weight: 650; color: var(--accent);
    border-color: rgba(56, 217, 255, 0.36);
  }
  .tilt-cta {
    border-color: rgba(56, 217, 255, 0.55);
    background: rgba(12, 42, 68, 0.78);
    color: #fff; font-weight: 600;
  }
  .tilt-cta.active {
    border-color: #34d399; background: rgba(10, 52, 40, 0.78); color: #a7f3d0;
  }

  .dock-wrap {
    position: absolute;
    left: max(10px, env(safe-area-inset-left));
    right: max(10px, env(safe-area-inset-right));
    bottom: max(12px, env(safe-area-inset-bottom));
    display: flex; justify-content: center;
    pointer-events: none; z-index: 10;
    transition: transform 0.28s cubic-bezier(0.22, 1, 0.36, 1), opacity 0.22s ease;
  }
  .dock-wrap.hidden { transform: translateY(125%); opacity: 0; }

  .dock {
    pointer-events: auto; width: 100%; max-width: 560px;
    background: var(--glass);
    backdrop-filter: blur(22px); -webkit-backdrop-filter: blur(22px);
    border: 1px solid var(--border); border-radius: 22px;
    padding: 12px 14px; display: flex; flex-direction: column; gap: 10px;
    box-shadow: 0 14px 44px rgba(0, 0, 0, 0.48);
  }

  .row { display: flex; align-items: center; justify-content: space-between; gap: 8px; flex-wrap: wrap; }
  .seg {
    display: inline-flex; gap: 4px; background: rgba(255, 255, 255, 0.06);
    padding: 3px; border-radius: 12px; flex: 1; min-width: 0;
  }
  .seg button {
    flex: 1; border: 0; background: transparent; color: var(--muted);
    font-size: 12.5px; font-weight: 550; padding: 7px 6px;
    border-radius: 9px; cursor: pointer; white-space: nowrap;
    transition: background 0.18s, color 0.18s;
  }
  .seg button.active { background: rgba(255, 255, 255, 0.17); color: #fff; }

  .slider-row { display: flex; align-items: center; gap: 10px; }
  .slider-lbl { font-size: 11.5px; color: var(--muted); white-space: nowrap; min-width: 82px; }
  .slider-val {
    font-size: 11.5px; color: var(--accent); font-weight: 600;
    font-variant-numeric: tabular-nums; min-width: 82px; text-align: right; white-space: nowrap;
  }
  input[type="range"] {
    -webkit-appearance: none; appearance: none;
    flex: 1; height: 6px; border-radius: 999px;
    background: linear-gradient(90deg, #d97706 0%, #38bdf8 55%, #e0f2fe 100%);
    outline: none; touch-action: pan-x;
  }
  input[type="range"]::-webkit-slider-thumb {
    -webkit-appearance: none; appearance: none;
    width: 20px; height: 20px; border-radius: 50%;
    background: #fff; border: 2px solid var(--accent);
    box-shadow: 0 2px 10px rgba(0, 0, 0, 0.45); cursor: pointer;
  }
  input[type="range"]::-moz-range-thumb {
    width: 20px; height: 20px; border-radius: 50%;
    background: #fff; border: 2px solid var(--accent);
    box-shadow: 0 2px 10px rgba(0, 0, 0, 0.45); cursor: pointer;
  }

  .mini-btn {
    border: 1px solid var(--border); background: rgba(255, 255, 255, 0.08);
    color: var(--text); font-size: 12px; font-weight: 550;
    padding: 7px 10px; border-radius: 11px; cursor: pointer; white-space: nowrap;
    transition: transform 0.12s, border-color 0.18s;
  }
  .mini-btn:active { transform: scale(0.95); }
  .mini-btn.active { border-color: var(--accent); color: var(--accent); background: rgba(56, 217, 255, 0.14); }

  .hint-line {
    font-size: 11px; color: var(--muted);
    display: flex; justify-content: space-between; align-items: center; gap: 8px;
  }

  /* HEX-инспектор */
  .modal-backdrop {
    position: fixed; inset: 0; z-index: 30;
    background: rgba(3, 6, 14, 0.68);
    backdrop-filter: blur(8px); -webkit-backdrop-filter: blur(8px);
    display: flex; align-items: flex-end; justify-content: center;
    opacity: 0; pointer-events: none; transition: opacity 0.22s ease;
  }
  .modal-backdrop.open { opacity: 1; pointer-events: auto; }
  .sheet {
    width: 100%; max-width: 800px; max-height: min(86dvh, 780px);
    background: var(--glass-strong); border: 1px solid var(--border); border-bottom: 0;
    border-radius: 24px 24px 0 0; padding: 18px 18px max(18px, env(safe-area-inset-bottom));
    display: flex; flex-direction: column; gap: 12px;
    transform: translateY(28px); transition: transform 0.25s cubic-bezier(0.22, 1, 0.36, 1);
    box-shadow: 0 -20px 60px rgba(0, 0, 0, 0.68);
  }
  .modal-backdrop.open .sheet { transform: translateY(0); }
  @media (min-width: 700px) {
    .modal-backdrop { align-items: center; padding: 20px; }
    .sheet { border-bottom: 1px solid var(--border); border-radius: 22px; }
  }
  .sheet-head { display: flex; align-items: flex-start; justify-content: space-between; gap: 12px; }
  .sheet-title { font-size: 17px; font-weight: 700; margin: 0 0 4px; }
  .sheet-desc { font-size: 12.5px; color: var(--muted); margin: 0; line-height: 1.45; }
  .chips { display: flex; flex-wrap: wrap; gap: 6px; }
  .chip {
    border: 1px solid var(--border); background: rgba(255, 255, 255, 0.05);
    color: var(--text); font-size: 11.5px; padding: 5px 9px; border-radius: 999px; cursor: pointer;
    font-family: ui-monospace, "SF Mono", Menlo, monospace;
  }
  .chip.active { background: rgba(56, 217, 255, 0.18); border-color: var(--accent); color: #fff; }
  .fn-note {
    font-size: 12px; color: #bfefff; background: rgba(56, 217, 255, 0.09);
    border: 1px solid rgba(56, 217, 255, 0.24); border-radius: 10px; padding: 8px 11px;
    display: flex; justify-content: space-between; align-items: center; gap: 10px; flex-wrap: wrap;
  }
  .hex-view {
    flex: 1; min-height: 210px; overflow: auto; -webkit-overflow-scrolling: touch;
    background: rgba(2, 4, 10, 0.88); border: 1px solid rgba(255, 255, 255, 0.1);
    border-radius: 12px; padding: 12px;
    font-family: ui-monospace, "SF Mono", Menlo, Consolas, monospace;
    font-size: 11.5px; line-height: 1.65; user-select: text; -webkit-user-select: text; touch-action: pan-y;
  }
  .hex-row { display: flex; gap: 10px; white-space: nowrap; }
  .hex-off { color: rgba(160, 185, 230, 0.45); min-width: 36px; }
  .hex-bytes { display: flex; gap: 5px; flex-wrap: nowrap; }
  .hb { padding: 0 2px; border-radius: 3px; color: rgba(220, 234, 255, 0.78); }
  .hb.dim { opacity: 0.20; }
  .hb.hl { background: rgba(56, 217, 255, 0.28); color: #fff; font-weight: 600; }
  .hb.c-hdr { color: #ffcf6e; }
  .hb.c-meta { color: #b99cff; }
  .hb.c-code { color: #67e8ff; }
  .sheet-foot { display: flex; justify-content: space-between; align-items: center; gap: 10px; flex-wrap: wrap; }
  .proof-stats { font-size: 11.5px; color: var(--muted); font-family: ui-monospace, "SF Mono", Menlo, monospace; }
  .btn-primary {
    border: 1px solid rgba(56, 217, 255, 0.5); background: rgba(56, 217, 255, 0.18);
    color: #fff; font-size: 12.5px; font-weight: 600; padding: 8px 14px; border-radius: 12px; cursor: pointer;
  }
</style>
</head>
<body>
<div id="stage">
<canvas id="sim"></canvas>

<div class="top-bar">
  <button class="pill" id="btn-open-hex-top" title="Посмотреть чистый машинный код MLS-MPM">
    <span class="g-dial" title="Вектор гравитации"><span class="g-dot" id="g-dot"></span></span>
    <span class="badge-main">
      <span class="badge-title">MLS-MPM · __WASM_SIZE__ Б RAW WASM</span>
      <span class="badge-sub" id="stats-label">Запуск машинного кода…</span>
    </span>
  </button>

  <div class="top-actions">
    <button class="pill tilt-cta" id="btn-tilt">Наклон</button>
    <button class="pill hex-btn" id="btn-open-hex">{ 0xHEX }</button>
    <button class="pill" id="btn-toggle-ui">Скрыть</button>
  </div>
</div>

<div class="dock-wrap" id="dock-wrap">
  <div class="dock">
    <div class="row">
      <div class="seg" id="style-seg">
        <button data-style="0" class="active">Вода</button>
        <button data-style="1">Океан</button>
        <button data-style="2">Ртуть</button>
        <button data-style="3">Мёд</button>
      </div>
    </div>

    <div class="slider-row">
      <span class="slider-lbl">Текучесть</span>
      <input type="range" id="fluidity-slider" min="0" max="100" value="92" aria-label="Текучесть жидкости">
      <span class="slider-val" id="fluidity-val">Вода · 92%</span>
    </div>

    <div class="row">
      <div style="display:flex; gap:6px; flex-wrap:wrap;">
        <button class="mini-btn" id="btn-shake">Тряхнуть!</button>
        <button class="mini-btn" id="btn-grav-dir">Гравит: ↓</button>
        <button class="mini-btn" id="btn-invert-tilt" style="display:none;" title="Инвертировать оси наклона">Оси ±</button>
      </div>
      <div style="display:flex; gap:6px; flex-wrap:wrap;">
        <button class="mini-btn active" id="btn-particles" title="Число частиц MLS-MPM: 50k / 100k / 150k / 200k">100k</button>
        <button class="mini-btn" id="btn-respawn">Дамба ↻</button>
      </div>
    </div>

    <div class="hint-line">
      <span id="hint-text">Гладкий 3×3 MLS-MPM (Disney/Pixar): ноль сетки, живые вихри</span>
      <span id="grid-label" style="font-variant-numeric: tabular-nums;"></span>
    </div>
  </div>
</div>
</div>

<div class="modal-backdrop" id="hex-modal">
  <div class="sheet" role="dialog" aria-modal="true" aria-label="Машинный код MLS-MPM">
    <div class="sheet-head">
      <div>
        <h2 class="sheet-title">2D MLS-MPM · __WASM_SIZE__ байт чистого WASM SIMD</h2>
        <p class="sheet-desc">
          Ноль компиляторов, ноль C/Rust/Swift, ноль импортов. Внутри этих __WASM_SIZE__ байт:
          квадратичный B-сплайн <code>3×3</code> (убирает сетку математически), уравнение состояния воды
          <strong>Tait EOS</strong> (убирает чёрные дыры), тензор вязкости Навье–Стокса, аффинные вихри
          <strong>APIC</strong> и 128-бит SIMD-рендер честных HD-частиц (<code>0xFD</code>).
        </p>
      </div>
      <button class="pill" id="btn-close-hex">Закрыть</button>
    </div>

    <div class="chips" id="hex-chips"></div>

    <div class="fn-note">
      <span id="fn-note-text">Весь бинарник: 0x0000 .. 0x__WASM_HEX_END__</span>
      <span id="fn-note-range" style="font-family: ui-monospace, monospace; opacity: 0.85;"></span>
    </div>

    <div class="hex-view" id="hex-view"></div>

    <div class="sheet-foot">
      <div class="proof-stats">MLS-MPM · 3×3 B-spline · APIC · SIMD v128 · imports: 0 · 12 MB</div>
      <button class="btn-primary" id="btn-download-wasm">Скачать mpm.wasm</button>
    </div>
  </div>
</div>

<script>
const EMBEDDED_WASM_HEX = "__WASM_HEX__";
const WASM_META = __WASM_META_JSON__;
const RGBA_OFFSET = 0x010000;

const STYLES = [
  { name: "Вода",  fluidity: 92,  gravMul: 1.00, accent: "#38d9ff" },
  { name: "Океан", fluidity: 94,  gravMul: 1.04, accent: "#22d3ee" },
  { name: "Ртуть", fluidity: 100, gravMul: 1.28, accent: "#cbd5e1" },
  { name: "Мёд",   fluidity: 12,  gravMul: 0.82, accent: "#f59e0b" },
];

const PARTICLE_COUNTS = [50000, 100000, 150000, 200000];
const FILL_LABELS = ["Дамба ↻", "Бассейн ↻", "Всплеск ↻"];
const MANUAL_GRAV = [
  { label: "Гравит: ↓", gx: 0,     gy: 1    },
  { label: "Гравит: →", gx: 0.85,  gy: 0.45 },
  { label: "Гравит: ←", gx: -0.85, gy: 0.45 },
  { label: "Гравит: ↑", gx: 0,     gy: -1   },
  { label: "Невесом.",  gx: 0,     gy: 0    },
];

function hexToBytes(hex) {
  const out = new Uint8Array(hex.length >> 1);
  for (let i = 0; i < out.length; i++) out[i] = parseInt(hex.substr(i * 2, 2), 16);
  return out;
}

async function loadRawWasm() {
  if (location.protocol !== "file:") {
    try {
      const resp = await fetch("./mpm.wasm");
      if (resp.ok) {
        const buf = new Uint8Array(await resp.arrayBuffer());
        if (buf.length > 8 && buf[0] === 0x00 && buf[1] === 0x61) return buf;
      }
    } catch (_) {}
  }
  return hexToBytes(EMBEDDED_WASM_HEX);
}

// Перевод ползунка "Текучесть" (0..100) в физические параметры MLS-MPM (вязкость Навье-Стокса + жёсткость + демпфирование)
function fluidityToMPM(fVal) {
  const f = fVal / 100;
  // Вязкость тензора напряжений: 0.0 (сверхтекучая ртуть) -> 0.85 (густой мёд, строго CFL-устойчиво при dt=0.18!)
  const visc  = 0.86 * Math.pow(1.0 - f, 1.75);
  const damp  = 0.986 + 0.0138 * Math.pow(f, 0.55); // 0.986 (мёд) -> 0.9998 (ртуть)
  const stiff = 1.45 + 1.15 * f;                    // 1.45 -> 2.60 (упругая несжимаемость)
  let tag = "Мёд";
  if (f > 0.94) tag = "Сверхтекуч.";
  else if (f > 0.78) tag = "Вода";
  else if (f > 0.52) tag = "Масло";
  else if (f > 0.28) tag = "Сироп";
  return { visc, damp, stiff, tag };
}

(async () => {
  const wasmBytes = await loadRawWasm();
  let instance;
  try {
    ({ instance } = await WebAssembly.instantiate(wasmBytes));
  } catch (err) {
    document.getElementById("stats-label").textContent = "Нужен браузер с WASM SIMD (iOS 16.4+ / Chrome)";
    console.error(err);
    return;
  }
  const { memory, set_palette, init, impulse, step, render } = instance.exports;

  const stage = document.getElementById("stage");
  const canvas = document.getElementById("sim");
  const ctx = canvas.getContext("2d", { alpha: false });
  const isTouchDevice = "ontouchstart" in window || navigator.maxTouchPoints > 0;
  const isIOS = /iPad|iPhone|iPod/.test(navigator.userAgent) ||
                (navigator.platform === "MacIntel" && navigator.maxTouchPoints > 1);
  let counterDeg = 0;

  function getScreenAngle() {
    if (screen.orientation && typeof screen.orientation.angle === "number") return screen.orientation.angle;
    if (typeof window.orientation === "number") return window.orientation;
    return 0;
  }

  function applyStageOrientation() {
    const vw = window.innerWidth;
    const vh = window.innerHeight;
    if (!isTouchDevice) {
      counterDeg = 0;
      stage.style.width = vw + "px";
      stage.style.height = vh + "px";
      stage.style.transform = "translate(-50%, -50%)";
      return;
    }
    const ang = getScreenAngle();
    if (ang === 90) {
      counterDeg = -90;
      stage.style.width = vh + "px";
      stage.style.height = vw + "px";
      stage.style.transform = "translate(-50%, -50%) rotate(-90deg)";
    } else if (ang === -90 || ang === 270) {
      counterDeg = 90;
      stage.style.width = vh + "px";
      stage.style.height = vw + "px";
      stage.style.transform = "translate(-50%, -50%) rotate(90deg)";
    } else if (ang === 180) {
      counterDeg = 180;
      stage.style.width = vw + "px";
      stage.style.height = vh + "px";
      stage.style.transform = "translate(-50%, -50%) rotate(180deg)";
    } else {
      counterDeg = 0;
      stage.style.width = vw + "px";
      stage.style.height = vh + "px";
      stage.style.transform = "translate(-50%, -50%)";
    }
  }

  let nx = 84, ny = 148, rw = 540, rh = 960;
  let imgData = null;
  let styleIdx = 0;
  let fluidity = STYLES[0].fluidity;
  let particleIdx = isTouchDevice ? 1 : 2; // 100k на телефоне (идеальные 60+ FPS), 150k на ПК (до 200k!)
  let fillMode = 0;
  let manualGravIdx = 0;
  let uiHidden = false;

  let tiltEnabled = false;
  let tiltPromptedOnce = false;
  let tiltInvert = 1;
  let sensorGx = 0, sensorGy = 9.81;
  let shakeBoostX = 0, shakeBoostY = 0;
  let lastShakeBurst = 0;

  const statsLabel = document.getElementById("stats-label");
  const gridLabel = document.getElementById("grid-label");
  const gDot = document.getElementById("g-dot");
  const btnTilt = document.getElementById("btn-tilt");
  const btnInvertTilt = document.getElementById("btn-invert-tilt");
  const btnParticles = document.getElementById("btn-particles");
  const btnRespawn = document.getElementById("btn-respawn");
  const btnGravDir = document.getElementById("btn-grav-dir");
  const slider = document.getElementById("fluidity-slider");
  const sliderVal = document.getElementById("fluidity-val");
  const hintText = document.getElementById("hint-text");

  function updateFluidityLabel() {
    const ph = fluidityToMPM(fluidity);
    sliderVal.textContent = `${ph.tag} · ${fluidity}%`;
  }

  function applyAccent(idx) {
    document.documentElement.style.setProperty("--accent", STYLES[idx].accent);
  }

  function computeDims() {
    let vw = Math.max(320, window.innerWidth);
    let vh = Math.max(320, window.innerHeight);
    if (isTouchDevice && vw > vh) { const t = vw; vw = vh; vh = t; }
    const aspect = vw / vh;

    // Сетка MPM масштабируется с числом частиц (50k -> 9.2k, 100k -> 12.4k, 150k -> 14.8k, 200k -> 16.5k ячеек)
    const cellTargets = [9200, 12400, 14800, 16500];
    const targetCells = cellTargets[particleIdx] || 12400;
    let gy = Math.round(Math.sqrt(targetCells / aspect));
    let gx = Math.round(gy * aspect);
    gx = Math.max(56, Math.min(188, gx));
    gy = Math.max(56, Math.min(188, gy));
    while (gx * gy > 31000) { gx -= 4; gy -= 4; }

    // HD-экран до ~580k пикс (3 МБ буфер = до 786k пикс)
    const targetPx = isTouchDevice ? 510000 : 600000;
    let rH = Math.round(Math.sqrt(targetPx / aspect));
    let rW = Math.round(rH * aspect);
    rW = Math.max(320, Math.min(1024, (rW >> 2) << 2));
    rH = Math.max(320, Math.min(1152, (rH >> 2) << 2));
    while (rW * rH > 760000) { rW -= 4; rH -= 4; }
    return { gx, gy, rW, rH };
  }

  function restartSim(nextFill) {
    if (typeof nextFill === "number") fillMode = nextFill;
    const d = computeDims();
    nx = d.gx; ny = d.gy; rw = d.rW; rh = d.rH;
    canvas.width = rw;
    canvas.height = rh;
    const n = PARTICLE_COUNTS[particleIdx];
    init(nx, ny, rw, rh, n, fillMode, styleIdx);
    imgData = new ImageData(new Uint8ClampedArray(memory.buffer, RGBA_OFFSET, rw * rh * 4), rw, rh);
    btnParticles.textContent = `${Math.round(n / 1000)}k`;
    btnRespawn.textContent = FILL_LABELS[fillMode];
    gridLabel.textContent = `MPM ${nx}×${ny} · HD ${rw}×${rh}`;
    applyAccent(styleIdx);
  }

  // --- Интеракция пальцем / мышью ---
  const pointer = { active: false, id: -1, x: 0, y: 0, vx: 0, vy: 0, lastT: 0 };
  function clientToGrid(cx, cy) {
    const r = canvas.getBoundingClientRect();
    let u, v;
    if (counterDeg === -90) {
      u = (r.bottom - cy) / r.height;
      v = (cx - r.left) / r.width;
    } else if (counterDeg === 90) {
      u = (cy - r.top) / r.height;
      v = (r.right - cx) / r.width;
    } else if (counterDeg === 180) {
      u = (r.right - cx) / r.width;
      v = (r.bottom - cy) / r.height;
    } else {
      u = (cx - r.left) / r.width;
      v = (cy - r.top) / r.height;
    }
    return {
      x: 2.05 + u * (nx - 4.10),
      y: 2.05 + v * (ny - 4.10),
    };
  }

  canvas.addEventListener("pointerdown", (e) => {
    canvas.setPointerCapture(e.pointerId);
    const p = clientToGrid(e.clientX, e.clientY);
    pointer.active = true; pointer.id = e.pointerId;
    pointer.x = p.x; pointer.y = p.y;
    pointer.vx = 0; pointer.vy = 0;
    pointer.lastT = performance.now();
  });

  canvas.addEventListener("pointermove", (e) => {
    if (!pointer.active || e.pointerId !== pointer.id) return;
    const now = performance.now();
    const dtSec = Math.max(0.008, (now - pointer.lastT) / 1000);
    const p = clientToGrid(e.clientX, e.clientY);
    // Переводим скорость пальца в единицы сетки MLS-MPM (1 кадр ≈ 0.36 ед. времени)
    const vx = ((p.x - pointer.x) / dtSec) * 0.045;
    const vy = ((p.y - pointer.y) / dtSec) * 0.045;
    pointer.vx = Math.max(-3.6, Math.min(3.6, pointer.vx * 0.35 + vx * 0.65));
    pointer.vy = Math.max(-3.6, Math.min(3.6, pointer.vy * 0.35 + vy * 0.65));
    pointer.x = p.x; pointer.y = p.y;
    pointer.lastT = now;
  });

  function stopPointer(e) {
    if (e.pointerId === pointer.id) { pointer.active = false; pointer.vx = 0; pointer.vy = 0; }
  }
  canvas.addEventListener("pointerup", stopPointer);
  canvas.addEventListener("pointercancel", stopPointer);
  canvas.addEventListener("touchstart", (e) => e.preventDefault(), { passive: false });
  canvas.addEventListener("touchmove", (e) => e.preventDefault(), { passive: false });
  canvas.addEventListener("contextmenu", (e) => e.preventDefault());

  // --- Датчик наклона и тряски ---
  function onDeviceMotion(e) {
    const ag = e.accelerationIncludingGravity;
    if (!ag || (ag.x == null && ag.y == null)) return;
    const sign = (isIOS ? 1 : -1) * tiltInvert;
    const rawX = (ag.x || 0) * sign;
    const rawY = -(ag.y || 0) * sign;
    sensorGx = sensorGx * 0.38 + rawX * 0.62;
    sensorGy = sensorGy * 0.38 + rawY * 0.62;

    const al = e.acceleration;
    if (al && (al.x != null || al.y != null)) {
      const lx = (al.x || 0) * sign;
      const ly = -(al.y || 0) * sign;
      const mag = Math.hypot(lx, ly);
      if (mag > 2.2) {
        shakeBoostX = Math.max(-24, Math.min(24, shakeBoostX * 0.4 + lx * 1.8));
        shakeBoostY = Math.max(-24, Math.min(24, shakeBoostY * 0.4 + ly * 1.8));
      }
      const now = performance.now();
      if (mag > 14.5 && now - lastShakeBurst > 280) {
        lastShakeBurst = now;
        impulse(nx * 0.5, ny * 0.5, -1, 1.55);
        if (navigator.vibrate) navigator.vibrate(14);
      }
    }
  }

  async function enableTilt() {
    tiltPromptedOnce = true;
    if (tiltEnabled) {
      window.removeEventListener("devicemotion", onDeviceMotion);
      tiltEnabled = false;
      btnTilt.classList.remove("active");
      btnTilt.textContent = "Наклон";
      btnInvertTilt.style.display = "none";
      return;
    }
    if (typeof DeviceMotionEvent === "undefined") {
      hintText.textContent = "На ПК крути гравитацию стрелками ←↑→↓ или жми Пробел!";
      return;
    }
    try {
      if (typeof DeviceMotionEvent.requestPermission === "function") {
        const state = await DeviceMotionEvent.requestPermission();
        if (state !== "granted") {
          hintText.textContent = "Нет доступа к датчикам — разреши движение в настройках Safari";
          return;
        }
      }
      window.addEventListener("devicemotion", onDeviceMotion, { passive: true });
      tiltEnabled = true;
      btnTilt.classList.add("active");
      btnTilt.textContent = "Наклон: ВКЛ";
      btnInvertTilt.style.display = "inline-block";
      if (screen.orientation && typeof screen.orientation.lock === "function") {
        screen.orientation.lock("portrait").catch(() => {});
      }
      hintText.textContent = "Наклоняй и тряси телефон — MLS-MPM реагирует без сетки и рывков!";
    } catch (_) {
      hintText.textContent = "Датчик недоступен (нужен HTTPS и мобильный браузер)";
    }
  }

  btnTilt.addEventListener("click", enableTilt);
  btnInvertTilt.addEventListener("click", () => {
    tiltInvert *= -1;
    btnInvertTilt.classList.toggle("active", tiltInvert < 0);
  });

  if (isTouchDevice && typeof DeviceMotionEvent !== "undefined" && typeof DeviceMotionEvent.requestPermission === "function") {
    window.addEventListener("touchend", (e) => {
      if (tiltEnabled || tiltPromptedOnce) return;
      if (e.target && e.target.closest && e.target.closest("#btn-tilt")) return;
      tiltPromptedOnce = true;
      enableTilt();
    }, { once: true, passive: true });
  }

  if (isTouchDevice && !isIOS && typeof DeviceMotionEvent !== "undefined" && typeof DeviceMotionEvent.requestPermission !== "function") {
    const autoProbe = (e) => {
      if (e.accelerationIncludingGravity && (e.accelerationIncludingGravity.x !== null || e.accelerationIncludingGravity.y !== null)) {
        window.removeEventListener("devicemotion", autoProbe);
        if (!tiltEnabled) enableTilt();
      }
    };
    window.addEventListener("devicemotion", autoProbe, { passive: true });
  }

  if (!isTouchDevice) {
    btnTilt.textContent = "Волна!";
    btnTilt.removeEventListener("click", enableTilt);
    btnTilt.addEventListener("click", () => impulse(nx * 0.5, ny * 0.55, -1, 1.9));
  }

  // --- Кнопки ---
  const styleBtns = document.querySelectorAll("#style-seg button");
  styleBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      styleIdx = Number(btn.dataset.style);
      styleBtns.forEach((b, i) => b.classList.toggle("active", i === styleIdx));
      set_palette(styleIdx);
      fluidity = STYLES[styleIdx].fluidity;
      slider.value = String(fluidity);
      updateFluidityLabel();
      applyAccent(styleIdx);
    });
  });

  slider.addEventListener("input", () => {
    fluidity = Number(slider.value);
    updateFluidityLabel();
  });

  document.getElementById("btn-shake").addEventListener("click", () => {
    impulse(nx * 0.5, ny * 0.55, -1, 1.9);
    if (navigator.vibrate) navigator.vibrate(18);
  });

  btnGravDir.addEventListener("click", () => {
    if (tiltEnabled) enableTilt();
    manualGravIdx = (manualGravIdx + 1) % MANUAL_GRAV.length;
    btnGravDir.textContent = MANUAL_GRAV[manualGravIdx].label;
  });

  btnParticles.addEventListener("click", () => {
    particleIdx = (particleIdx + 1) % PARTICLE_COUNTS.length;
    restartSim(fillMode);
  });

  btnRespawn.addEventListener("click", () => restartSim((fillMode + 1) % 3));

  const dockWrap = document.getElementById("dock-wrap");
  const btnToggleUi = document.getElementById("btn-toggle-ui");
  btnToggleUi.addEventListener("click", () => {
    uiHidden = !uiHidden;
    dockWrap.classList.toggle("hidden", uiHidden);
    btnToggleUi.textContent = uiHidden ? "Панель" : "Скрыть";
  });

  window.addEventListener("keydown", (e) => {
    if (e.code === "Space") { e.preventDefault(); impulse(nx * 0.5, ny * 0.55, -1, 1.9); }
    else if (e.code === "ArrowDown")  { manualGravIdx = 0; btnGravDir.textContent = MANUAL_GRAV[0].label; }
    else if (e.code === "ArrowRight") { manualGravIdx = 1; btnGravDir.textContent = MANUAL_GRAV[1].label; }
    else if (e.code === "ArrowLeft")  { manualGravIdx = 2; btnGravDir.textContent = MANUAL_GRAV[2].label; }
    else if (e.code === "ArrowUp")    { manualGravIdx = 3; btnGravDir.textContent = MANUAL_GRAV[3].label; }
  });

  let resizeTimer = null;
  window.addEventListener("orientationchange", () => {
    applyStageOrientation();
    setTimeout(applyStageOrientation, 120);
  });
  if (screen.orientation && screen.orientation.addEventListener) {
    screen.orientation.addEventListener("change", applyStageOrientation);
  }
  window.addEventListener("resize", () => {
    applyStageOrientation();
    if (isTouchDevice) return;
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(() => restartSim(fillMode), 250);
  });

  // --- HEX-инспектор ---
  const hexModal = document.getElementById("hex-modal");
  const hexChips = document.getElementById("hex-chips");
  const hexView = document.getElementById("hex-view");
  const fnNoteText = document.getElementById("fn-note-text");
  const fnNoteRange = document.getElementById("fn-note-range");
  let hexBuilt = false;
  let byteSpans = [];

  function classifyByte(idx) {
    if (idx < 8) return "c-hdr";
    const codeSec = WASM_META.sections[WASM_META.sections.length - 1];
    return idx >= codeSec.start ? "c-code" : "c-meta";
  }

  function buildHexInspector() {
    if (hexBuilt) return;
    hexBuilt = true;
    const filterItems = [
      { label: `Весь файл (${wasmBytes.length} Б)`, start: 0, end: wasmBytes.length, desc: "Полный модуль 2D MLS-MPM (WASM 1.0 + SIMD v128, 0 импортов)" },
      ...WASM_META.sections.slice(0, -1).map((s) => ({ label: `${s.name} (${s.size} Б)`, start: s.start, end: s.end, desc: s.desc })),
      ...WASM_META.functions.map((f) => ({ label: `${f.name.split("(")[0]}() · ${f.size} Б`, start: f.start, end: f.end, desc: `${f.name} — ${f.desc}` })),
    ];
    const frag = document.createDocumentFragment();
    byteSpans = new Array(wasmBytes.length);
    for (let row = 0; row < wasmBytes.length; row += 16) {
      const line = document.createElement("div");
      line.className = "hex-row";
      const off = document.createElement("span");
      off.className = "hex-off";
      off.textContent = row.toString(16).padStart(4, "0");
      const wrap = document.createElement("span");
      wrap.className = "hex-bytes";
      for (let c = 0; c < 16 && row + c < wasmBytes.length; c++) {
        const idx = row + c;
        const sp = document.createElement("span");
        sp.className = "hb " + classifyByte(idx);
        sp.textContent = wasmBytes[idx].toString(16).padStart(2, "0");
        byteSpans[idx] = sp;
        wrap.appendChild(sp);
      }
      line.appendChild(off); line.appendChild(wrap); frag.appendChild(line);
    }
    hexView.appendChild(frag);

    function applyFilter(item, chipEl) {
      hexChips.querySelectorAll(".chip").forEach((c) => c.classList.remove("active"));
      chipEl.classList.add("active");
      const all = item.start === 0 && item.end === wasmBytes.length;
      for (let i = 0; i < byteSpans.length; i++) {
        const inside = i >= item.start && i < item.end;
        byteSpans[i].classList.toggle("hl", !all && inside);
        byteSpans[i].classList.toggle("dim", !all && !inside);
      }
      fnNoteText.textContent = item.desc;
      fnNoteRange.textContent = `0x${item.start.toString(16).padStart(4, "0")}..0x${(item.end - 1).toString(16).padStart(4, "0")} (${item.end - item.start} Б)`;
      if (!all && byteSpans[item.start]) byteSpans[item.start].scrollIntoView({ behavior: "smooth", block: "center" });
    }

    filterItems.forEach((item, i) => {
      const b = document.createElement("button");
      b.className = "chip" + (i === 0 ? " active" : "");
      b.textContent = item.label;
      b.addEventListener("click", () => applyFilter(item, b));
      hexChips.appendChild(b);
      if (i === 0) applyFilter(item, b);
    });
  }

  function openHex() { buildHexInspector(); hexModal.classList.add("open"); }
  function closeHex() { hexModal.classList.remove("open"); }
  document.getElementById("btn-open-hex").addEventListener("click", openHex);
  document.getElementById("btn-open-hex-top").addEventListener("click", openHex);
  document.getElementById("btn-close-hex").addEventListener("click", closeHex);
  hexModal.addEventListener("click", (e) => { if (e.target === hexModal) closeHex(); });

  document.getElementById("btn-download-wasm").addEventListener("click", () => {
    const blob = new Blob([wasmBytes], { type: "application/wasm" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "mpm.wasm";
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1500);
  });

  // --- Старт ---
  applyStageOrientation();
  updateFluidityLabel();
  restartSim(0);

  let frames = 0;
  let lastFpsTs = performance.now();
  let lastFrameTs = lastFpsTs;
  let wasmMsSum = 0;

  function loop(now) {
    const rawDt = (now - lastFrameTs) / 1000;
    lastFrameTs = now;
    // Частото-независимый шаг (работает одинаково плавно на 60 Гц и 120 Гц!)
    const frameScale = Math.min(1.15, Math.max(0.45, rawDt * 60));

    const st = STYLES[styleIdx];
    const ph = fluidityToMPM(fluidity);

    let gx, gy;
    if (tiltEnabled) {
      gx = ((sensorGx + shakeBoostX) / 9.81) * 0.34 * st.gravMul;
      gy = ((sensorGy + shakeBoostY) / 9.81) * 0.34 * st.gravMul;
      shakeBoostX *= 0.80;
      shakeBoostY *= 0.80;
    } else {
      const mg = MANUAL_GRAV[manualGravIdx];
      gx = mg.gx * 0.34 * st.gravMul;
      gy = mg.gy * 0.34 * st.gravMul;
    }
    gx = Math.max(-1.15, Math.min(1.15, gx));
    gy = Math.max(-1.15, Math.min(1.15, gy));

    const gm = Math.hypot(gx, gy);
    const dxDot = gm > 0.01 ? (gx / Math.max(0.34, gm)) * 7 : 0;
    const dyDot = gm > 0.01 ? (gy / Math.max(0.34, gm)) * 7 : 0;
    gDot.style.transform = `translate(calc(-50% + ${dxDot.toFixed(1)}px), calc(-50% + ${dyDot.toFixed(1)}px))`;

    if (pointer.active && now - pointer.lastT > 40) {
      pointer.vx *= 0.72;
      pointer.vy *= 0.72;
    }

    const touchRadius = Math.max(7.5, Math.min(nx, ny) * 0.13);
    // На 120 Гц достаточно 1 субшага за кадр (в сумме те же 120 субшагов/сек!), на 60 Гц — 2 субшага!
    const subSteps = rawDt < 0.011 ? 1 : 2;
    const subDt = Math.min(0.20, (0.36 * frameScale) / subSteps);
    const subDamp = Math.pow(ph.damp, frameScale / subSteps);

    const t0 = performance.now();
    for (let s = 0; s < subSteps; s++) {
      step(
        gx, gy, subDt, ph.stiff, ph.visc, subDamp,
        pointer.x, pointer.y, pointer.vx, pointer.vy, touchRadius,
        pointer.active ? 1 : 0
      );
    }
    render();
    wasmMsSum += performance.now() - t0;

    ctx.putImageData(imgData, 0, 0);

    frames++;
    if (now - lastFpsTs >= 500) {
      const fps = Math.round((frames * 1000) / (now - lastFpsTs));
      const avgMs = (wasmMsSum / frames).toFixed(1);
      const n = PARTICLE_COUNTS[particleIdx].toLocaleString("ru-RU");
      statsLabel.textContent = `${n} частиц · ${fps} FPS (${avgMs} мс)`;
      frames = 0;
      wasmMsSum = 0;
      lastFpsTs = now;
    }
    requestAnimationFrame(loop);
  }
  requestAnimationFrame(loop);
})();
</script>
</body>
</html>
"""


def main():
    root = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(root, "mpm.wasm"), "rb") as f:
        wasm_bytes = f.read()
    with open(os.path.join(root, "wasm_meta.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)

    size_str = f"{len(wasm_bytes):,}".replace(",", " ")
    html = (
        HTML_TEMPLATE
        .replace("__WASM_SIZE__", size_str)
        .replace("__WASM_HEX_END__", f"{len(wasm_bytes) - 1:04x}")
        .replace("__WASM_HEX__", wasm_bytes.hex())
        .replace("__WASM_META_JSON__", json.dumps(meta, ensure_ascii=False))
    )
    out_path = os.path.join(root, "index.html")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"Собран {out_path} ({len(html.encode('utf-8'))} байт), встроенный MLS-MPM WASM: {len(wasm_bytes)} байт")


if __name__ == "__main__":
    main()
