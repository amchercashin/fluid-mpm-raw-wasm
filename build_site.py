#!/usr/bin/env python3
"""
Генерирует самодостаточный index.html для 2D MLS-MPM жидкости с переключателем
CPU (5 789 Б сырых байтов WASM SIMD) <-> GPU (WebGPU compute + прямой рендер)
и удобным мобильным интерфейсом под управление одной рукой.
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
<title>Живая вода MLS-MPM · RAW WASM + WebGPU</title>
<style>
  :root {
    --bg: #040810;
    --glass: rgba(8, 14, 26, 0.76);
    --glass-strong: rgba(7, 12, 24, 0.94);
    --surface: rgba(255, 255, 255, 0.08);
    --surface-hi: rgba(255, 255, 255, 0.16);
    --border: rgba(255, 255, 255, 0.14);
    --text: #eef6ff;
    --muted: rgba(206, 224, 255, 0.66);
    --accent: #38d9ff;
    --gpu: #34d399;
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

  .sim-canvas {
    position: absolute; inset: 0; width: 100%; height: 100%;
    display: block; cursor: grab; touch-action: none;
  }
  .sim-canvas:active { cursor: grabbing; }

  /* --- Верхняя панель: всегда в 1 строку даже на узком iPhone --- */
  .top-bar {
    position: absolute;
    top: max(10px, env(safe-area-inset-top));
    left: max(10px, env(safe-area-inset-left));
    right: max(10px, env(safe-area-inset-right));
    display: flex; align-items: center; justify-content: space-between;
    gap: 8px; pointer-events: none; z-index: 12;
  }

  .pill {
    pointer-events: auto;
    display: inline-flex; align-items: center; gap: 8px;
    min-height: 40px; padding: 6px 12px; border-radius: 999px;
    background: var(--glass);
    backdrop-filter: blur(20px); -webkit-backdrop-filter: blur(20px);
    border: 1px solid var(--border);
    color: var(--text); font-size: 12px; line-height: 1.2;
    box-shadow: 0 8px 28px rgba(0, 0, 0, 0.40);
    transition: transform 0.12s ease, border-color 0.2s ease, background 0.2s ease;
  }
  button.pill { cursor: pointer; }
  button.pill:active { transform: scale(0.95); }

  .stat-pill { min-width: 0; padding: 5px 12px 5px 8px; }
  .g-dial {
    width: 24px; height: 24px; border-radius: 50%;
    border: 1.5px solid rgba(255, 255, 255, 0.24);
    position: relative; flex-shrink: 0;
    background: rgba(255, 255, 255, 0.05);
  }
  .g-dot {
    width: 7px; height: 7px; border-radius: 50%;
    background: var(--accent); box-shadow: 0 0 9px var(--accent);
    position: absolute; left: 50%; top: 50%;
    transform: translate(-50%, -50%); will-change: transform;
  }
  .badge-main { display: flex; flex-direction: column; gap: 1px; text-align: left; min-width: 0; }
  .badge-title {
    font-weight: 700; letter-spacing: 0.015em; font-size: 11.5px;
    white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
  }
  .badge-title.gpu-mode { color: #6ee7b7; }
  .badge-sub {
    font-size: 11px; color: var(--muted);
    font-variant-numeric: tabular-nums; white-space: nowrap;
  }

  .top-right { display: flex; align-items: center; gap: 6px; pointer-events: none; flex-shrink: 0; }

  /* Переключатель CPU / GPU */
  .engine-switch {
    pointer-events: auto;
    display: inline-flex; align-items: center; gap: 2px;
    padding: 3px; height: 40px; border-radius: 999px;
    background: var(--glass);
    backdrop-filter: blur(20px); -webkit-backdrop-filter: blur(20px);
    border: 1px solid var(--border);
    box-shadow: 0 8px 28px rgba(0, 0, 0, 0.40);
  }
  .engine-switch button {
    border: 0; background: transparent; color: var(--muted);
    font-size: 12px; font-weight: 700; letter-spacing: 0.02em;
    height: 32px; padding: 0 11px; border-radius: 999px; cursor: pointer;
    transition: background 0.18s, color 0.18s, box-shadow 0.18s;
  }
  .engine-switch button.active-cpu {
    background: rgba(56, 217, 255, 0.22); color: #fff;
    box-shadow: inset 0 0 0 1px rgba(56, 217, 255, 0.48);
  }
  .engine-switch button.active-gpu {
    background: rgba(52, 211, 153, 0.24); color: #d1fae5;
    box-shadow: inset 0 0 0 1px rgba(52, 211, 153, 0.58);
  }
  .engine-switch button.unavailable { opacity: 0.38; }

  .icon-pill {
    width: 40px; height: 40px; padding: 0;
    justify-content: center; flex-shrink: 0;
  }
  .icon-pill svg { width: 18px; height: 18px; stroke: currentColor; fill: none; stroke-width: 2; stroke-linecap: round; stroke-linejoin: round; }

  /* Всплывающее уведомление (не занимает постоянное место на экране!) */
  .toast {
    position: absolute; left: 50%;
    bottom: calc(max(12px, env(safe-area-inset-bottom)) + 168px);
    transform: translate(-50%, 10px);
    pointer-events: none; z-index: 15;
    padding: 7px 14px; border-radius: 999px;
    background: rgba(6, 12, 24, 0.88);
    border: 1px solid rgba(255, 255, 255, 0.16);
    color: #e6f4ff; font-size: 12px; font-weight: 500;
    white-space: nowrap; max-width: calc(100vw - 28px);
    overflow: hidden; text-overflow: ellipsis;
    opacity: 0; transition: opacity 0.22s ease, transform 0.22s ease;
    box-shadow: 0 10px 30px rgba(0, 0, 0, 0.48);
  }
  .toast.show { opacity: 1; transform: translate(-50%, 0); }

  /* --- Нижняя панель под один палец --- */
  .dock-wrap {
    position: absolute;
    left: max(10px, env(safe-area-inset-left));
    right: max(10px, env(safe-area-inset-right));
    bottom: max(10px, env(safe-area-inset-bottom));
    display: flex; justify-content: center;
    pointer-events: none; z-index: 12;
    transition: transform 0.28s cubic-bezier(0.22, 1, 0.36, 1), opacity 0.22s ease;
  }
  .dock-wrap.hidden { transform: translateY(130%); opacity: 0; }

  .dock {
    pointer-events: auto; width: 100%; max-width: 468px;
    background: var(--glass);
    backdrop-filter: blur(24px); -webkit-backdrop-filter: blur(24px);
    border: 1px solid var(--border); border-radius: 24px;
    padding: 10px 11px; display: flex; flex-direction: column; gap: 8px;
    box-shadow: 0 16px 48px rgba(0, 0, 0, 0.52);
  }

  /* Ряд 1: 4 крупных удобных кнопки в 1 ряд */
  .action-grid {
    display: grid;
    grid-template-columns: 1.15fr 1fr 0.9fr 1.05fr;
    gap: 6px;
  }
  .act-btn {
    height: 42px; padding: 0 6px; border-radius: 14px;
    border: 1px solid var(--border); background: var(--surface);
    color: var(--text); font-size: 12.5px; font-weight: 600;
    cursor: pointer; white-space: nowrap;
    display: inline-flex; align-items: center; justify-content: center; gap: 4px;
    transition: transform 0.11s ease, background 0.18s ease, border-color 0.18s ease, color 0.18s ease;
  }
  .act-btn:active { transform: scale(0.95); }
  .act-btn.primary {
    border-color: rgba(56, 217, 255, 0.45);
    background: rgba(18, 56, 86, 0.62);
    color: #fff;
  }
  .act-btn.tilt-on {
    border-color: rgba(52, 211, 153, 0.72);
    background: rgba(12, 62, 46, 0.74);
    color: #a7f3d0;
  }
  .act-btn.accent-pill {
    border-color: rgba(56, 217, 255, 0.42);
    background: rgba(56, 217, 255, 0.13);
    color: var(--accent);
    font-variant-numeric: tabular-nums;
  }
  .act-btn.accent-pill.gpu-tint {
    border-color: rgba(52, 211, 153, 0.52);
    background: rgba(52, 211, 153, 0.15);
    color: #6ee7b7;
  }

  /* Ряд 2: Материалы (iOS segmented control) */
  .seg {
    display: grid; grid-template-columns: repeat(4, 1fr); gap: 3px;
    background: rgba(255, 255, 255, 0.06);
    padding: 3px; border-radius: 14px;
  }
  .seg button {
    height: 34px; border: 0; background: transparent; color: var(--muted);
    font-size: 12.5px; font-weight: 600; border-radius: 11px;
    cursor: pointer; white-space: nowrap;
    transition: background 0.18s, color 0.18s;
  }
  .seg button.active { background: var(--surface-hi); color: #fff; }

  /* Ряд 3: Слайдер текучести + кнопка "Ещё" */
  .slider-row { display: flex; align-items: center; gap: 8px; min-height: 36px; }
  .slider-meta {
    display: flex; flex-direction: column; gap: 0; min-width: 72px;
  }
  .slider-lbl { font-size: 10.5px; color: var(--muted); line-height: 1.15; }
  .slider-val {
    font-size: 11.5px; color: var(--accent); font-weight: 650;
    font-variant-numeric: tabular-nums; white-space: nowrap;
  }
  input[type="range"] {
    -webkit-appearance: none; appearance: none;
    flex: 1; height: 8px; border-radius: 999px;
    background: linear-gradient(90deg, #d97706 0%, #38bdf8 55%, #e0f2fe 100%);
    outline: none; touch-action: pan-x;
  }
  input[type="range"]::-webkit-slider-thumb {
    -webkit-appearance: none; appearance: none;
    width: 26px; height: 26px; border-radius: 50%;
    background: #fff; border: 2.5px solid var(--accent);
    box-shadow: 0 2px 12px rgba(0, 0, 0, 0.5); cursor: pointer;
  }
  input[type="range"]::-moz-range-thumb {
    width: 26px; height: 26px; border-radius: 50%;
    background: #fff; border: 2.5px solid var(--accent);
    box-shadow: 0 2px 12px rgba(0, 0, 0, 0.5); cursor: pointer;
  }

  .more-btn {
    width: 38px; height: 36px; border-radius: 12px; flex-shrink: 0;
    border: 1px solid var(--border); background: var(--surface);
    color: var(--text); font-size: 16px; font-weight: 700; line-height: 1;
    cursor: pointer; display: inline-flex; align-items: center; justify-content: center;
    transition: background 0.16s, border-color 0.16s, color 0.16s;
  }
  .more-btn.open { border-color: var(--accent); color: var(--accent); background: rgba(56, 217, 255, 0.14); }

  /* Выдвижная полка дополнительных опций */
  .extras-tray {
    display: none; flex-direction: column; gap: 6px;
    padding-top: 6px; border-top: 1px solid rgba(255, 255, 255, 0.10);
  }
  .extras-tray.open { display: flex; }
  .extras-grid {
    display: grid; grid-template-columns: repeat(4, 1fr); gap: 6px;
  }
  .extra-btn {
    height: 36px; padding: 0 4px; border-radius: 11px;
    border: 1px solid var(--border); background: rgba(255, 255, 255, 0.06);
    color: var(--text); font-size: 11.5px; font-weight: 600;
    cursor: pointer; white-space: nowrap;
    transition: transform 0.11s, border-color 0.18s, color 0.18s;
  }
  .extra-btn:active { transform: scale(0.95); }
  .extra-btn.active { border-color: var(--accent); color: var(--accent); background: rgba(56, 217, 255, 0.13); }
  .extra-btn.hex-tint { font-family: ui-monospace, "SF Mono", Menlo, monospace; color: var(--accent); }
  .meta-line {
    font-size: 10.5px; color: var(--muted);
    display: flex; justify-content: space-between; align-items: center; gap: 8px;
    font-variant-numeric: tabular-nums;
  }

  /* Плавающая кнопка возврата панели в полноэкранном режиме */
  .restore-ui {
    position: absolute;
    right: max(12px, env(safe-area-inset-right));
    bottom: max(14px, env(safe-area-inset-bottom));
    z-index: 12;
    opacity: 0; pointer-events: none; transform: translateY(14px);
    transition: opacity 0.22s ease, transform 0.22s ease;
  }
  .restore-ui.show { opacity: 1; pointer-events: auto; transform: translateY(0); }

  /* --- Модалка инспектора кода (RAW WASM HEX + WebGPU WGSL) --- */
  .modal-backdrop {
    position: fixed; inset: 0; z-index: 30;
    background: rgba(3, 6, 14, 0.72);
    backdrop-filter: blur(10px); -webkit-backdrop-filter: blur(10px);
    display: flex; align-items: flex-end; justify-content: center;
    opacity: 0; pointer-events: none; transition: opacity 0.22s ease;
  }
  .modal-backdrop.open { opacity: 1; pointer-events: auto; }
  .sheet {
    width: 100%; max-width: 820px; max-height: min(88dvh, 800px);
    background: var(--glass-strong); border: 1px solid var(--border); border-bottom: 0;
    border-radius: 24px 24px 0 0; padding: 16px 16px max(16px, env(safe-area-inset-bottom));
    display: flex; flex-direction: column; gap: 10px;
    transform: translateY(28px); transition: transform 0.25s cubic-bezier(0.22, 1, 0.36, 1);
    box-shadow: 0 -20px 60px rgba(0, 0, 0, 0.70);
  }
  .modal-backdrop.open .sheet { transform: translateY(0); }
  @media (min-width: 700px) {
    .modal-backdrop { align-items: center; padding: 20px; }
    .sheet { border-bottom: 1px solid var(--border); border-radius: 22px; }
  }
  .sheet-head { display: flex; align-items: flex-start; justify-content: space-between; gap: 10px; }
  .sheet-title { font-size: 16px; font-weight: 700; margin: 0 0 3px; }
  .sheet-desc { font-size: 12px; color: var(--muted); margin: 0; line-height: 1.45; }
  .tab-bar {
    display: inline-flex; gap: 4px; background: rgba(255, 255, 255, 0.06);
    padding: 3px; border-radius: 12px; align-self: flex-start;
  }
  .tab-bar button {
    border: 0; background: transparent; color: var(--muted);
    font-size: 12px; font-weight: 650; padding: 6px 12px; border-radius: 9px; cursor: pointer;
  }
  .tab-bar button.active { background: rgba(56, 217, 255, 0.22); color: #fff; }

  .chips { display: flex; flex-wrap: wrap; gap: 5px; }
  .chip {
    border: 1px solid var(--border); background: rgba(255, 255, 255, 0.05);
    color: var(--text); font-size: 11px; padding: 4px 8px; border-radius: 999px; cursor: pointer;
    font-family: ui-monospace, "SF Mono", Menlo, monospace;
  }
  .chip.active { background: rgba(56, 217, 255, 0.18); border-color: var(--accent); color: #fff; }
  .fn-note {
    font-size: 11.5px; color: #bfefff; background: rgba(56, 217, 255, 0.09);
    border: 1px solid rgba(56, 217, 255, 0.24); border-radius: 10px; padding: 7px 10px;
    display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap;
  }
  .hex-view, .wgsl-view {
    flex: 1; min-height: 200px; overflow: auto; -webkit-overflow-scrolling: touch;
    background: rgba(2, 4, 10, 0.90); border: 1px solid rgba(255, 255, 255, 0.1);
    border-radius: 12px; padding: 11px;
    font-family: ui-monospace, "SF Mono", Menlo, Consolas, monospace;
    font-size: 11px; line-height: 1.6; user-select: text; -webkit-user-select: text; touch-action: pan-y;
  }
  .wgsl-view { display: none; white-space: pre; color: #cde7ff; }
  .hex-row { display: flex; gap: 10px; white-space: nowrap; }
  .hex-off { color: rgba(160, 185, 230, 0.45); min-width: 34px; }
  .hex-bytes { display: flex; gap: 4px; flex-wrap: nowrap; }
  .hb { padding: 0 2px; border-radius: 3px; color: rgba(220, 234, 255, 0.78); }
  .hb.dim { opacity: 0.20; }
  .hb.hl { background: rgba(56, 217, 255, 0.28); color: #fff; font-weight: 600; }
  .hb.c-hdr { color: #ffcf6e; }
  .hb.c-meta { color: #b99cff; }
  .hb.c-code { color: #67e8ff; }
  .sheet-foot { display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap; }
  .proof-stats { font-size: 11px; color: var(--muted); font-family: ui-monospace, "SF Mono", Menlo, monospace; }
  .btn-primary {
    border: 1px solid rgba(56, 217, 255, 0.5); background: rgba(56, 217, 255, 0.18);
    color: #fff; font-size: 12px; font-weight: 600; padding: 8px 13px; border-radius: 12px; cursor: pointer;
  }
</style>
</head>
<body>
<div id="stage">
  <canvas id="sim-cpu" class="sim-canvas"></canvas>
  <canvas id="sim-gpu" class="sim-canvas" style="display:none;"></canvas>

  <div class="top-bar">
    <button class="pill stat-pill" id="btn-open-hex-top" title="Код и телеметрия движка">
      <span class="g-dial"><span class="g-dot" id="g-dot"></span></span>
      <span class="badge-main">
        <span class="badge-title" id="engine-badge">CPU · __WASM_SIZE__ Б RAW</span>
        <span class="badge-sub" id="stats-label">Запуск…</span>
      </span>
    </button>

    <div class="top-right">
      <div class="engine-switch" role="group" aria-label="Выбор движка CPU или GPU">
        <button id="btn-eng-cpu" class="active-cpu">CPU</button>
        <button id="btn-eng-gpu">GPU</button>
      </div>
      <button class="pill icon-pill" id="btn-toggle-ui" aria-label="Скрыть панель" title="Скрыть панель">
        <svg viewBox="0 0 24 24"><polyline points="6 9 12 15 18 9"></polyline></svg>
      </button>
    </div>
  </div>

  <div class="toast" id="toast"></div>

  <button class="pill restore-ui" id="btn-restore-ui">Панель ▲</button>

  <div class="dock-wrap" id="dock-wrap">
    <div class="dock">
      <div class="action-grid">
        <button class="act-btn primary" id="btn-tilt">Наклон</button>
        <button class="act-btn" id="btn-shake">Тряхнуть</button>
        <button class="act-btn accent-pill" id="btn-particles" title="Число частиц">100k</button>
        <button class="act-btn" id="btn-respawn">Дамба ↻</button>
      </div>

      <div class="seg" id="style-seg">
        <button data-style="0" class="active">Вода</button>
        <button data-style="1">Океан</button>
        <button data-style="2">Ртуть</button>
        <button data-style="3">Мёд</button>
      </div>

      <div class="slider-row">
        <div class="slider-meta">
          <span class="slider-lbl">Текучесть</span>
          <span class="slider-val" id="fluidity-val">Вода · 92%</span>
        </div>
        <input type="range" id="fluidity-slider" min="0" max="100" value="92" aria-label="Текучесть жидкости">
        <button class="more-btn" id="btn-more" aria-label="Ещё настройки" title="Ещё настройки">⋯</button>
      </div>

      <div class="extras-tray" id="extras-tray">
        <div class="extras-grid">
          <button class="extra-btn" id="btn-grav-dir">Гравит ↓</button>
          <button class="extra-btn" id="btn-invert-tilt">Оси ±</button>
          <button class="extra-btn" id="btn-dot-mode">Точки Авто</button>
          <button class="extra-btn hex-tint" id="btn-open-hex">{ 0xHEX }</button>
        </div>
        <div class="meta-line">
          <span id="gpu-info-label">MLS-MPM 3×3 · ноль сетки и пустот</span>
          <span id="grid-label"></span>
        </div>
      </div>
    </div>
  </div>
</div>

<div class="modal-backdrop" id="hex-modal">
  <div class="sheet" role="dialog" aria-modal="true" aria-label="Инспектор кода MLS-MPM">
    <div class="sheet-head">
      <div>
        <h2 class="sheet-title" id="modal-title">2D MLS-MPM · __WASM_SIZE__ Б RAW WASM + WebGPU</h2>
        <p class="sheet-desc" id="modal-desc">
          Одинаковая полная физика 2D MLS-MPM (3×3 B-сплайн, зеркальные стенки, EOS, вязкость Навье–Стокса, вихри APIC)
          в двух движках: ручной бинарник <code>mpm.wasm</code> (0 компиляторов, 0 импортов) и параллельный GPU-режим WebGPU.
        </p>
      </div>
      <button class="pill" id="btn-close-hex">Закрыть</button>
    </div>

    <div class="tab-bar">
      <button id="tab-wasm" class="active">RAW WASM (__WASM_SIZE__ Б)</button>
      <button id="tab-wgsl">WebGPU (WGSL)</button>
    </div>

    <div class="chips" id="hex-chips"></div>

    <div class="fn-note" id="fn-note-box">
      <span id="fn-note-text">Весь бинарник: 0x0000 .. 0x__WASM_HEX_END__</span>
      <span id="fn-note-range" style="font-family: ui-monospace, monospace; opacity: 0.85;"></span>
    </div>

    <div class="hex-view" id="hex-view"></div>
    <pre class="wgsl-view" id="wgsl-view"></pre>

    <div class="sheet-foot">
      <div class="proof-stats" id="proof-stats">MLS-MPM · 3×3 B-spline · APIC · SIMD v128 · imports: 0</div>
      <button class="btn-primary" id="btn-download-wasm">Скачать mpm.wasm</button>
    </div>
  </div>
</div>

<script>
const EMBEDDED_WASM_HEX = "__WASM_HEX__";
const WASM_META = __WASM_META_JSON__;
const WGSL_SOURCES = __WGSL_JSON__;
const PAL_OFFSET  = 0x001000;
const RGBA_OFFSET = 0x010000;

const STYLES = [
  { name: "Вода",  fluidity: 92,  gravMul: 1.00, accent: "#38d9ff", bgU32: 0xFF100804 },
  { name: "Океан", fluidity: 94,  gravMul: 1.04, accent: "#22d3ee", bgU32: 0xFF100804 },
  { name: "Ртуть", fluidity: 100, gravMul: 1.28, accent: "#cbd5e1", bgU32: 0xFF0C0C0D },
  { name: "Мёд",   fluidity: 12,  gravMul: 0.82, accent: "#f59e0b", bgU32: 0xFF050912 },
];

const CPU_COUNTS = [50000, 100000, 150000, 200000];
const GPU_COUNTS_TOUCH   = [100000, 250000, 500000, 1000000, 1500000, 2000000];
const GPU_COUNTS_DESKTOP = [250000, 500000, 1000000, 1500000, 2000000];
const FILL_LABELS = ["Дамба ↻", "Бассейн ↻", "Всплеск ↻"];
const DOT_LABELS  = ["Точки Авто", "Точки 2×2", "Точки 1×1"];
const MANUAL_GRAV = [
  { label: "Гравит ↓", gx: 0,     gy: 1    },
  { label: "Гравит →", gx: 0.85,  gy: 0.45 },
  { label: "Гравит ←", gx: -0.85, gy: 0.45 },
  { label: "Гравит ↑", gx: 0,     gy: -1   },
  { label: "Невесом.", gx: 0,     gy: 0    },
];

function hexToBytes(hex) {
  const out = new Uint8Array(hex.length >> 1);
  for (let i = 0; i < out.length; i++) out[i] = parseInt(hex.substr(i * 2, 2), 16);
  return out;
}

function fmtCount(n) {
  if (n >= 1000000) {
    const m = n / 1000000;
    return (Number.isInteger(m) ? m.toFixed(0) : m.toFixed(1)) + "M";
  }
  return Math.round(n / 1000) + "k";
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

function fluidityToMPM(fVal) {
  const f = fVal / 100;
  const visc  = 0.68 * Math.pow(1.0 - f, 1.75);
  const damp  = 0.988 + 0.0110 * Math.pow(f, 0.55);
  const stiff = 16.0 + 10.0 * f;
  let tag = "Мёд";
  if (f > 0.94) tag = "Сверхтекуч.";
  else if (f > 0.78) tag = "Вода";
  else if (f > 0.52) tag = "Масло";
  else if (f > 0.28) tag = "Сироп";
  return { visc, damp, stiff, tag };
}

// =========================================================================
// WebGPU MLS-MPM Engine (полная физика на GPU, 0 копирований на CPU)
// =========================================================================
class WebGPUMPM {
  constructor(canvas) {
    this.canvas = canvas;
    this.ready = false;
    this.adapterName = "WebGPU";
    this.maxParticles = 2000000;
    this.buffers = [];
    this.paramsBuf = null;
    this.palBuf = null;
    this.pBuf = new ArrayBuffer(112);
    this.pU32 = new Uint32Array(this.pBuf);
    this.pF32 = new Float32Array(this.pBuf);
    this.frameSeed = 0x13579BDF;
    this.pendingImpulse = null;
    this.lastGpuMs = 0;
    this.measuringGpu = false;
  }

  async initDevice() {
    if (this.ready) return true;
    if (!navigator.gpu) return false;
    let adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
    if (!adapter) adapter = await navigator.gpu.requestAdapter();
    if (!adapter) return false;

    const maxBind = adapter.limits.maxStorageBufferBindingSize || 134217728;
    // Каждый буфер частиц = 16 байт/частицу -> безопасный лимит
    this.maxParticles = Math.min(2000000, Math.floor((maxBind * 0.85) / 16));

    const device = await adapter.requestDevice();
    this.device = device;
    this.queue = device.queue;
    if (adapter.info && (adapter.info.description || adapter.info.architecture || adapter.info.vendor)) {
      this.adapterName = [adapter.info.vendor, adapter.info.architecture, adapter.info.description].filter(Boolean).join(" · ").slice(0, 40);
    }

    const ctx = this.canvas.getContext("webgpu");
    if (!ctx) return false;
    this.ctx = ctx;
    this.format = navigator.gpu.getPreferredCanvasFormat();
    ctx.configure({ device, format: this.format, alphaMode: "opaque" });

    // Компиляция 3 чистых WGSL-модулей (без конфликтов binding)
    const physMod = device.createShaderModule({ code: WGSL_SOURCES.physics });
    const rendMod = device.createShaderModule({ code: WGSL_SOURCES.render });
    const presMod = device.createShaderModule({ code: WGSL_SOURCES.present });

    for (const [name, mod] of [["physics", physMod], ["render", rendMod], ["present", presMod]]) {
      if (mod.getCompilationInfo) {
        const info = await mod.getCompilationInfo();
        const errs = info.messages.filter((m) => m.type === "error");
        if (errs.length) {
          console.error(`WGSL ${name} error:`, errs);
          return false;
        }
      }
    }

    // Явные BindGroupLayouts (6 storage buffers <= WebGPU core minimum 8)
    const C = GPUShaderStage.COMPUTE;
    const F = GPUShaderStage.FRAGMENT;
    this.physBGL = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: C, buffer: { type: "uniform" } },
        { binding: 1, visibility: C, buffer: { type: "storage" } },
        { binding: 2, visibility: C, buffer: { type: "storage" } },
        { binding: 3, visibility: C, buffer: { type: "storage" } },
        { binding: 4, visibility: C, buffer: { type: "storage" } },
        { binding: 5, visibility: C, buffer: { type: "storage" } },
        { binding: 6, visibility: C, buffer: { type: "storage" } },
      ],
    });
    this.rendBGL = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: C, buffer: { type: "uniform" } },
        { binding: 1, visibility: C, buffer: { type: "read-only-storage" } },
        { binding: 2, visibility: C, buffer: { type: "read-only-storage" } },
        { binding: 3, visibility: C, buffer: { type: "storage" } },
      ],
    });
    this.presBGL = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: F, buffer: { type: "uniform" } },
        { binding: 1, visibility: F, buffer: { type: "read-only-storage" } },
      ],
    });

    const physPL = device.createPipelineLayout({ bindGroupLayouts: [this.physBGL] });
    const rendPL = device.createPipelineLayout({ bindGroupLayouts: [this.rendBGL] });
    const presPL = device.createPipelineLayout({ bindGroupLayouts: [this.presBGL] });

    const mkComp = (layout, module, entryPoint) =>
      device.createComputePipeline({ layout, compute: { module, entryPoint } });

    this.pInit     = mkComp(physPL, physMod, "cs_init");
    this.pImpulse  = mkComp(physPL, physMod, "cs_impulse");
    this.pClearG   = mkComp(physPL, physMod, "cs_clear_grid");
    this.pMass     = mkComp(physPL, physMod, "cs_p2g_mass");
    this.pMirror   = mkComp(physPL, physMod, "cs_mirror_density");
    this.pMom      = mkComp(physPL, physMod, "cs_p2g_momentum");
    this.pGridUpd  = mkComp(physPL, physMod, "cs_grid_update");
    this.pG2P      = mkComp(physPL, physMod, "cs_g2p");
    this.pClearScr = mkComp(rendPL, rendMod, "cs_clear_screen");
    this.pRender   = mkComp(rendPL, rendMod, "cs_render_particles");

    this.pPresent = device.createRenderPipeline({
      layout: presPL,
      vertex: { module: presMod, entryPoint: "vs_present" },
      fragment: { module: presMod, entryPoint: "fs_present", targets: [{ format: this.format }] },
      primitive: { topology: "triangle-list" },
    });

    this.paramsBuf = device.createBuffer({
      size: 112,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.palBuf = device.createBuffer({
      size: 256 * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });

    this.ready = true;
    return true;
  }

  uploadPalette(u32Pal) {
    if (!this.ready) return;
    this.queue.writeBuffer(this.palBuf, 0, u32Pal);
  }

  destroySimBuffers() {
    for (const b of this.buffers) { try { b.destroy(); } catch (_) {} }
    this.buffers = [];
  }

  initSim(nx, ny, rw, rh, n, fillMode, bgU32) {
    if (!this.ready) return;
    this.destroySimBuffers();
    this.nx = nx; this.ny = ny; this.rw = rw; this.rh = rh; this.n = n;
    this.cells = nx * ny;
    this.restDens = Math.max(1.5, n / (0.43 * (nx - 6) * (ny - 6)));
    this.canvas.width = rw;
    this.canvas.height = rh;

    const d = this.device;
    const S = GPUBufferUsage.STORAGE;
    this.posVelBuf   = d.createBuffer({ size: n * 16, usage: S });
    this.cMatBuf     = d.createBuffer({ size: n * 16, usage: S });
    this.gridMassBuf = d.createBuffer({ size: this.cells * 4, usage: S });
    this.gridMomBuf  = d.createBuffer({ size: this.cells * 8, usage: S });
    this.gridDBuf    = d.createBuffer({ size: this.cells * 4, usage: S });
    this.gridVBuf    = d.createBuffer({ size: this.cells * 8, usage: S });
    this.screenBuf   = d.createBuffer({ size: rw * rh * 4, usage: S });
    this.buffers = [this.posVelBuf, this.cMatBuf, this.gridMassBuf, this.gridMomBuf, this.gridDBuf, this.gridVBuf, this.screenBuf];

    this.physBG = d.createBindGroup({
      layout: this.physBGL,
      entries: [
        { binding: 0, resource: { buffer: this.paramsBuf } },
        { binding: 1, resource: { buffer: this.posVelBuf } },
        { binding: 2, resource: { buffer: this.cMatBuf } },
        { binding: 3, resource: { buffer: this.gridMassBuf } },
        { binding: 4, resource: { buffer: this.gridMomBuf } },
        { binding: 5, resource: { buffer: this.gridDBuf } },
        { binding: 6, resource: { buffer: this.gridVBuf } },
      ],
    });
    this.rendBG = d.createBindGroup({
      layout: this.rendBGL,
      entries: [
        { binding: 0, resource: { buffer: this.paramsBuf } },
        { binding: 1, resource: { buffer: this.posVelBuf } },
        { binding: 2, resource: { buffer: this.palBuf } },
        { binding: 3, resource: { buffer: this.screenBuf } },
      ],
    });
    this.presBG = d.createBindGroup({
      layout: this.presBGL,
      entries: [
        { binding: 0, resource: { buffer: this.paramsBuf } },
        { binding: 1, resource: { buffer: this.screenBuf } },
      ],
    });

    this.frameSeed = (this.frameSeed + 0x9E3779B9) >>> 0;
    this.writeParams({
      fillMode, dotSize: 1, tActive: 0,
      gx: 0, gy: 0, dt: 0.1, stiff: 24, visc: 0.01, damp: 0.998,
      tx: 0, ty: 0, tvx: 0, tvy: 0, trad2: 64, jitterK: 0, bgU32,
      impCx: 0, impCy: 0, impStr: 0, impSlope: 0,
    });

    const enc = d.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setBindGroup(0, this.physBG);
    pass.setPipeline(this.pInit);
    pass.dispatchWorkgroups(Math.ceil(n / 256));
    pass.end();
    this.queue.submit([enc.finish()]);
  }

  queueImpulse(cx, cy, str, gridScale) {
    this.pendingImpulse = { cx, cy, str, slope: str * (0.010 / Math.max(0.7, gridScale)) };
  }

  writeParams(o) {
    const u = this.pU32, f = this.pF32;
    u[0] = this.nx; u[1] = this.ny; u[2] = this.rw; u[3] = this.rh;
    u[4] = this.n; u[5] = o.fillMode >>> 0; u[6] = o.dotSize >>> 0; u[7] = o.tActive >>> 0;
    f[8] = o.gx; f[9] = o.gy; f[10] = o.dt; f[11] = o.stiff;
    f[12] = o.visc; f[13] = o.damp; f[14] = this.restDens; f[15] = 1.0 / this.restDens;
    f[16] = o.tx; f[17] = o.ty; f[18] = o.tvx; f[19] = o.tvy;
    f[20] = o.trad2; f[21] = o.jitterK; u[22] = this.frameSeed >>> 0; u[23] = o.bgU32 >>> 0;
    f[24] = o.impCx; f[25] = o.impCy; f[26] = o.impStr; f[27] = o.impSlope;
    this.queue.writeBuffer(this.paramsBuf, 0, this.pBuf);
  }

  stepAndRender(o, subSteps) {
    if (!this.ready) return;
    this.frameSeed = (this.frameSeed * 1664525 + 1013904223) >>> 0;
    const imp = this.pendingImpulse;
    this.pendingImpulse = null;
    this.writeParams({
      ...o,
      impCx: imp ? imp.cx : 0,
      impCy: imp ? imp.cy : 0,
      impStr: imp ? imp.str : 0,
      impSlope: imp ? imp.slope : 0,
    });

    const wgN     = Math.ceil(this.n / 256);
    const wgCells = Math.ceil(this.cells / 256);
    const wgPx    = Math.ceil((this.rw * this.rh) / 256);

    const enc = this.device.createCommandEncoder();
    const cp = enc.beginComputePass();
    cp.setBindGroup(0, this.physBG);

    if (imp) {
      cp.setPipeline(this.pImpulse);
      cp.dispatchWorkgroups(wgN);
    }
    for (let s = 0; s < subSteps; s++) {
      cp.setPipeline(this.pClearG);  cp.dispatchWorkgroups(wgCells);
      cp.setPipeline(this.pMass);    cp.dispatchWorkgroups(wgN);
      cp.setPipeline(this.pMirror);  cp.dispatchWorkgroups(wgCells);
      cp.setPipeline(this.pMom);     cp.dispatchWorkgroups(wgN);
      cp.setPipeline(this.pGridUpd); cp.dispatchWorkgroups(wgCells);
      cp.setPipeline(this.pG2P);     cp.dispatchWorkgroups(wgN);
    }

    cp.setBindGroup(0, this.rendBG);
    cp.setPipeline(this.pClearScr); cp.dispatchWorkgroups(wgPx);
    cp.setPipeline(this.pRender);   cp.dispatchWorkgroups(wgN);
    cp.end();

    const view = this.ctx.getCurrentTexture().createView();
    const rp = enc.beginRenderPass({
      colorAttachments: [{
        view,
        loadOp: "clear",
        storeOp: "store",
        clearValue: { r: 0.015, g: 0.03, b: 0.06, a: 1.0 },
      }],
    });
    rp.setPipeline(this.pPresent);
    rp.setBindGroup(0, this.presBG);
    rp.draw(3);
    rp.end();

    this.queue.submit([enc.finish()]);
  }
}

(async () => {
  const wasmBytes = await loadRawWasm();
  let instance;
  try {
    ({ instance } = await WebAssembly.instantiate(wasmBytes));
  } catch (err) {
    document.getElementById("stats-label").textContent = "Нужен браузер с WASM SIMD";
    console.error(err);
    return;
  }
  const { memory, set_palette, init, impulse, step, render } = instance.exports;

  const stage = document.getElementById("stage");
  const cpuCanvas = document.getElementById("sim-cpu");
  const gpuCanvas = document.getElementById("sim-gpu");
  const cpuCtx = cpuCanvas.getContext("2d", { alpha: false });
  const gpuEngine = new WebGPUMPM(gpuCanvas);

  const isTouchDevice = "ontouchstart" in window || navigator.maxTouchPoints > 0;
  const isIOS = /iPad|iPhone|iPod/.test(navigator.userAgent) ||
                (navigator.platform === "MacIntel" && navigator.maxTouchPoints > 1);
  const hasWebGPU = typeof navigator !== "undefined" && !!navigator.gpu;

  let engineMode = "cpu"; // "cpu" | "gpu"
  let gpuCounts = isTouchDevice ? GPU_COUNTS_TOUCH.slice() : GPU_COUNTS_DESKTOP.slice();
  let cpuParticleIdx = isTouchDevice ? 1 : 2; // 100k на телефоне, 150k на ПК
  let gpuParticleIdx = isTouchDevice ? 2 : 2; // 500k на телефоне, 1M на ПК!
  let dotMode = 0; // 0=Авто, 1=2x2, 2=1x1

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
      stage.style.width = vh + "px"; stage.style.height = vw + "px";
      stage.style.transform = "translate(-50%, -50%) rotate(-90deg)";
    } else if (ang === -90 || ang === 270) {
      counterDeg = 90;
      stage.style.width = vh + "px"; stage.style.height = vw + "px";
      stage.style.transform = "translate(-50%, -50%) rotate(90deg)";
    } else if (ang === 180) {
      counterDeg = 180;
      stage.style.width = vw + "px"; stage.style.height = vh + "px";
      stage.style.transform = "translate(-50%, -50%) rotate(180deg)";
    } else {
      counterDeg = 0;
      stage.style.width = vw + "px"; stage.style.height = vh + "px";
      stage.style.transform = "translate(-50%, -50%)";
    }
  }

  let nx = 62, ny = 110, rw = 540, rh = 960;
  let imgData = null;
  let styleIdx = 0;
  let fluidity = STYLES[0].fluidity;
  let fillMode = 0;
  let manualGravIdx = 0;
  let uiHidden = false;
  let extrasOpen = false;

  let tiltEnabled = false;
  let tiltPromptedOnce = false;
  let tiltInvert = 1;
  let sensorGx = 0, sensorGy = 9.81;
  let shakeBoostX = 0, shakeBoostY = 0;
  let lastShakeBurst = 0;

  const engineBadge = document.getElementById("engine-badge");
  const statsLabel  = document.getElementById("stats-label");
  const gridLabel   = document.getElementById("grid-label");
  const gpuInfoLbl  = document.getElementById("gpu-info-label");
  const gDot        = document.getElementById("g-dot");
  const btnCpu      = document.getElementById("btn-eng-cpu");
  const btnGpu      = document.getElementById("btn-eng-gpu");
  const btnTilt     = document.getElementById("btn-tilt");
  const btnInvert   = document.getElementById("btn-invert-tilt");
  const btnParticles = document.getElementById("btn-particles");
  const btnRespawn  = document.getElementById("btn-respawn");
  const btnGravDir  = document.getElementById("btn-grav-dir");
  const btnDotMode  = document.getElementById("btn-dot-mode");
  const btnMore     = document.getElementById("btn-more");
  const extrasTray  = document.getElementById("extras-tray");
  const slider      = document.getElementById("fluidity-slider");
  const sliderVal   = document.getElementById("fluidity-val");
  const toastEl     = document.getElementById("toast");
  const dockWrap    = document.getElementById("dock-wrap");
  const btnToggleUi = document.getElementById("btn-toggle-ui");
  const btnRestore  = document.getElementById("btn-restore-ui");

  if (!hasWebGPU) btnGpu.classList.add("unavailable");

  let toastTimer = null;
  function showToast(msg, ms = 2600) {
    toastEl.textContent = msg;
    toastEl.classList.add("show");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => toastEl.classList.remove("show"), ms);
  }

  function extractWasmPaletteU32() {
    // Извлекаем точную 256-цветную палитру прямо из mpm.wasm (100% совпадение цветов CPU и GPU!)
    const u32 = new Uint32Array(memory.buffer, PAL_OFFSET, 512);
    const out = new Uint32Array(256);
    for (let i = 0; i < 256; i++) out[i] = u32[i * 2];
    return out;
  }

  function syncPalette() {
    set_palette(styleIdx);
    if (gpuEngine.ready) gpuEngine.uploadPalette(extractWasmPaletteU32());
  }

  function currentN() {
    return engineMode === "gpu" ? gpuCounts[gpuParticleIdx] : CPU_COUNTS[cpuParticleIdx];
  }

  function effectiveDotSize() {
    if (dotMode === 1) return 2;
    if (dotMode === 2) return 1;
    // Авто: до 600k — чёткие 2x2 микроточки (0% пустых пикселей), от 600k — бритвенно-чёткие 1x1 Retina-точки!
    return currentN() < 600000 ? 2 : 1;
  }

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
    const n = currentN();

    let targetCells;
    if (engineMode === "gpu") {
      // Компактная L1/L2-сетка (ny <= 136 -> ровно 2 субшага вместо 4, прирост скорости 2x без потери физики!)
      if (n <= 150000) targetCells = 6800;
      else if (n <= 300000) targetCells = 8000;
      else if (n <= 600000) targetCells = 9200;
      else if (n <= 1100000) targetCells = 10400;
      else targetCells = 11400;
    } else {
      const cpuTargets = [5500, 6800, 8100, 9200];
      targetCells = cpuTargets[cpuParticleIdx] || 6800;
    }

    let gy = Math.round(Math.sqrt(targetCells / aspect));
    let gx = Math.round(gy * aspect);
    const maxDim = engineMode === "gpu" ? 136 : 168;
    if (gy > maxDim) { gy = maxDim; gx = Math.round(gy * aspect); }
    if (gx > maxDim) { gx = maxDim; gy = Math.round(gx / aspect); }
    gx = Math.max(48, Math.min(maxDim, gx));
    gy = Math.max(48, Math.min(maxDim, gy));

    let targetPx;
    if (engineMode === "gpu") {
      targetPx = isTouchDevice ? 820000 : 1200000;
    } else {
      targetPx = isTouchDevice ? 510000 : 600000;
    }
    let rH = Math.round(Math.sqrt(targetPx / aspect));
    let rW = Math.round(rH * aspect);
    const maxW = engineMode === "gpu" ? 1440 : 1024;
    const maxH = engineMode === "gpu" ? 1440 : 1152;
    rW = Math.max(320, Math.min(maxW, (rW >> 2) << 2));
    rH = Math.max(320, Math.min(maxH, (rH >> 2) << 2));
    if (engineMode === "cpu") {
      while (rW * rH > 760000) { rW -= 4; rH -= 4; }
    }
    return { gx, gy, rW, rH };
  }

  function updateEngineBadges() {
    const isGpu = engineMode === "gpu";
    btnCpu.classList.toggle("active-cpu", !isGpu);
    btnGpu.classList.toggle("active-gpu", isGpu);
    btnParticles.classList.toggle("gpu-tint", isGpu);
    engineBadge.classList.toggle("gpu-mode", isGpu);
    engineBadge.textContent = isGpu ? "GPU · WebGPU" : "CPU · __WASM_SIZE__ Б";
    cpuCanvas.style.display = isGpu ? "none" : "block";
    gpuCanvas.style.display = isGpu ? "block" : "none";
    gpuInfoLbl.textContent = isGpu
      ? `GPU: ${gpuEngine.adapterName}`
      : "CPU: __WASM_SIZE__ Б RAW WASM SIMD (0 импортов)";
  }

  function restartSim(nextFill) {
    if (typeof nextFill === "number") fillMode = nextFill;
    const d = computeDims();
    nx = d.gx; ny = d.gy; rw = d.rW; rh = d.rH;
    const n = currentN();

    syncPalette();
    if (engineMode === "gpu" && gpuEngine.ready) {
      gpuEngine.initSim(nx, ny, rw, rh, n, fillMode, STYLES[styleIdx].bgU32);
    } else {
      cpuCanvas.width = rw;
      cpuCanvas.height = rh;
      init(nx, ny, rw, rh, n, fillMode, styleIdx);
      imgData = new ImageData(new Uint8ClampedArray(memory.buffer, RGBA_OFFSET, rw * rh * 4), rw, rh);
    }

    btnParticles.textContent = fmtCount(n);
    btnRespawn.textContent = FILL_LABELS[fillMode];
    gridLabel.textContent = `MPM ${nx}×${ny} · ${rw}×${rh}`;
    applyAccent(styleIdx);
    updateEngineBadges();
  }

  function triggerImpulse(str) {
    const gridScale = ny / 110.0;
    if (engineMode === "gpu" && gpuEngine.ready) {
      gpuEngine.queueImpulse(nx * 0.5, ny * 0.55, str, gridScale);
    } else {
      impulse(nx * 0.5, ny * 0.55, -1, str);
    }
  }

  async function switchEngine(nextMode) {
    if (nextMode === engineMode) return;
    if (nextMode === "gpu") {
      if (!hasWebGPU) {
        showToast("WebGPU недоступен — нужен Safari iOS 26+ или свежий Chrome", 3200);
        return;
      }
      if (!gpuEngine.ready) {
        statsLabel.textContent = "Запуск WebGPU…";
        try {
          const ok = await gpuEngine.initDevice();
          if (!ok) {
            btnGpu.classList.add("unavailable");
            showToast("Не удалось инициализировать WebGPU на этом устройстве", 3200);
            statsLabel.textContent = `${fmtCount(currentN())} · CPU`;
            return;
          }
          gpuCounts = (isTouchDevice ? GPU_COUNTS_TOUCH : GPU_COUNTS_DESKTOP)
            .filter((c) => c <= gpuEngine.maxParticles);
          if (!gpuCounts.length) gpuCounts = [100000, 250000];
          gpuParticleIdx = Math.min(gpuParticleIdx, gpuCounts.length - 1);
        } catch (e) {
          console.error(e);
          btnGpu.classList.add("unavailable");
          showToast("WebGPU не запустился — остаёмся на RAW WASM", 3000);
          return;
        }
      }
      engineMode = "gpu";
      restartSim(fillMode);
      showToast(`GPU WebGPU · ${fmtCount(currentN())} частиц!`);
    } else {
      engineMode = "cpu";
      restartSim(fillMode);
      showToast(`CPU RAW WASM (__WASM_SIZE__ Б) · ${fmtCount(currentN())} частиц`);
    }
  }

  btnCpu.addEventListener("click", () => switchEngine("cpu"));
  btnGpu.addEventListener("click", () => switchEngine("gpu"));

  // --- Единая интеракция пальцем / мышью поверх обоих канвасов ---
  const pointer = { active: false, id: -1, x: 0, y: 0, vx: 0, vy: 0, lastT: 0 };
  function clientToGrid(cx, cy) {
    const r = stage.getBoundingClientRect();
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
      x: 2.68 + u * (nx - 6.36),
      y: 2.68 + v * (ny - 6.36),
    };
  }

  function isUiTarget(target) {
    return !!(target && target.closest && target.closest(".top-bar, .dock-wrap, .restore-ui, .modal-backdrop"));
  }

  stage.addEventListener("pointerdown", (e) => {
    if (isUiTarget(e.target)) return;
    try { stage.setPointerCapture(e.pointerId); } catch (_) {}
    const p = clientToGrid(e.clientX, e.clientY);
    pointer.active = true; pointer.id = e.pointerId;
    pointer.x = p.x; pointer.y = p.y;
    pointer.vx = 0; pointer.vy = 0;
    pointer.lastT = performance.now();
  });

  stage.addEventListener("pointermove", (e) => {
    if (!pointer.active || e.pointerId !== pointer.id) return;
    const now = performance.now();
    const dtSec = Math.max(0.008, (now - pointer.lastT) / 1000);
    const p = clientToGrid(e.clientX, e.clientY);
    const gridScale = Math.max(0.7, ny / 110.0);
    const vx = ((p.x - pointer.x) / (dtSec * gridScale)) * 0.045;
    const vy = ((p.y - pointer.y) / (dtSec * gridScale)) * 0.045;
    pointer.vx = Math.max(-3.2, Math.min(3.2, pointer.vx * 0.35 + vx * 0.65));
    pointer.vy = Math.max(-3.2, Math.min(3.2, pointer.vy * 0.35 + vy * 0.65));
    pointer.x = p.x; pointer.y = p.y;
    pointer.lastT = now;
  });

  function stopPointer(e) {
    if (e.pointerId === pointer.id) { pointer.active = false; pointer.vx = 0; pointer.vy = 0; }
  }
  stage.addEventListener("pointerup", stopPointer);
  stage.addEventListener("pointercancel", stopPointer);
  stage.addEventListener("touchstart", (e) => { if (!isUiTarget(e.target)) e.preventDefault(); }, { passive: false });
  stage.addEventListener("touchmove", (e) => { if (!isUiTarget(e.target)) e.preventDefault(); }, { passive: false });
  stage.addEventListener("contextmenu", (e) => e.preventDefault());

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
        triggerImpulse(1.25);
        if (navigator.vibrate) navigator.vibrate(14);
      }
    }
  }

  async function enableTilt() {
    tiltPromptedOnce = true;
    if (tiltEnabled) {
      window.removeEventListener("devicemotion", onDeviceMotion);
      tiltEnabled = false;
      btnTilt.classList.remove("tilt-on");
      btnTilt.classList.add("primary");
      btnTilt.textContent = "Наклон";
      showToast("Наклон выключен");
      return;
    }
    if (typeof DeviceMotionEvent === "undefined") {
      showToast("На ПК управляй стрелками ←↑→↓ или Пробелом");
      return;
    }
    try {
      if (typeof DeviceMotionEvent.requestPermission === "function") {
        const state = await DeviceMotionEvent.requestPermission();
        if (state !== "granted") {
          showToast("Разреши доступ к датчику движения в Safari", 3000);
          return;
        }
      }
      window.addEventListener("devicemotion", onDeviceMotion, { passive: true });
      tiltEnabled = true;
      btnTilt.classList.remove("primary");
      btnTilt.classList.add("tilt-on");
      btnTilt.textContent = "Наклон ✓";
      if (screen.orientation && typeof screen.orientation.lock === "function") {
        screen.orientation.lock("portrait").catch(() => {});
      }
      showToast("Наклон и тряска активны!");
    } catch (_) {
      showToast("Датчик недоступен (нужен HTTPS и мобильный браузер)", 2800);
    }
  }

  if (isTouchDevice) {
    btnTilt.addEventListener("click", enableTilt);
  } else {
    btnTilt.textContent = "Волна";
    btnTilt.addEventListener("click", () => triggerImpulse(1.45));
  }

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

  // --- Кнопки панели ---
  const styleBtns = document.querySelectorAll("#style-seg button");
  styleBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      styleIdx = Number(btn.dataset.style);
      styleBtns.forEach((b, i) => b.classList.toggle("active", i === styleIdx));
      syncPalette();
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
    triggerImpulse(1.45);
    if (navigator.vibrate) navigator.vibrate(16);
  });

  btnParticles.addEventListener("click", () => {
    if (engineMode === "gpu") {
      gpuParticleIdx = (gpuParticleIdx + 1) % gpuCounts.length;
    } else {
      cpuParticleIdx = (cpuParticleIdx + 1) % CPU_COUNTS.length;
    }
    restartSim(fillMode);
    showToast(`${engineMode.toUpperCase()} · ${currentN().toLocaleString("ru-RU")} частиц`);
  });

  btnRespawn.addEventListener("click", () => restartSim((fillMode + 1) % 3));

  btnMore.addEventListener("click", () => {
    extrasOpen = !extrasOpen;
    extrasTray.classList.toggle("open", extrasOpen);
    btnMore.classList.toggle("open", extrasOpen);
  });

  btnGravDir.addEventListener("click", () => {
    if (tiltEnabled) enableTilt();
    manualGravIdx = (manualGravIdx + 1) % MANUAL_GRAV.length;
    btnGravDir.textContent = MANUAL_GRAV[manualGravIdx].label;
  });

  btnInvert.addEventListener("click", () => {
    tiltInvert *= -1;
    btnInvert.classList.toggle("active", tiltInvert < 0);
    showToast(tiltInvert < 0 ? "Оси наклона инвертированы" : "Обычные оси наклона");
  });

  btnDotMode.addEventListener("click", () => {
    dotMode = (dotMode + 1) % 3;
    btnDotMode.textContent = DOT_LABELS[dotMode];
    btnDotMode.classList.toggle("active", dotMode !== 0);
  });

  function setUiHidden(hide) {
    uiHidden = hide;
    dockWrap.classList.toggle("hidden", uiHidden);
    btnRestore.classList.toggle("show", uiHidden);
    btnToggleUi.style.display = uiHidden ? "none" : "inline-flex";
  }
  btnToggleUi.addEventListener("click", () => setUiHidden(true));
  btnRestore.addEventListener("click", () => setUiHidden(false));

  window.addEventListener("keydown", (e) => {
    if (e.code === "Space") { e.preventDefault(); triggerImpulse(1.45); }
    else if (e.code === "ArrowDown")  { manualGravIdx = 0; btnGravDir.textContent = MANUAL_GRAV[0].label; }
    else if (e.code === "ArrowRight") { manualGravIdx = 1; btnGravDir.textContent = MANUAL_GRAV[1].label; }
    else if (e.code === "ArrowLeft")  { manualGravIdx = 2; btnGravDir.textContent = MANUAL_GRAV[2].label; }
    else if (e.code === "ArrowUp")    { manualGravIdx = 3; btnGravDir.textContent = MANUAL_GRAV[3].label; }
    else if (e.code === "KeyG")       { switchEngine(engineMode === "gpu" ? "cpu" : "gpu"); }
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

  // --- Инспектор кода (RAW WASM HEX + WebGPU WGSL) ---
  const hexModal   = document.getElementById("hex-modal");
  const hexChips   = document.getElementById("hex-chips");
  const hexView    = document.getElementById("hex-view");
  const wgslView   = document.getElementById("wgsl-view");
  const fnNoteBox  = document.getElementById("fn-note-box");
  const fnNoteText = document.getElementById("fn-note-text");
  const fnNoteRange = document.getElementById("fn-note-range");
  const proofStats = document.getElementById("proof-stats");
  const tabWasm    = document.getElementById("tab-wasm");
  const tabWgsl    = document.getElementById("tab-wgsl");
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
    wgslView.textContent = WGSL_SOURCES.full;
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

  function setModalTab(tab) {
    const isWgsl = tab === "wgsl";
    tabWasm.classList.toggle("active", !isWgsl);
    tabWgsl.classList.toggle("active", isWgsl);
    hexChips.style.display  = isWgsl ? "none" : "flex";
    fnNoteBox.style.display = isWgsl ? "none" : "flex";
    hexView.style.display   = isWgsl ? "none" : "block";
    wgslView.style.display  = isWgsl ? "block" : "none";
    proofStats.textContent  = isWgsl
      ? `WebGPU Compute + Direct Render · ${gpuEngine.ready ? gpuEngine.adapterName : (hasWebGPU ? "готов к запуску" : "недоступен")}`
      : "MLS-MPM · 3×3 B-spline · APIC · SIMD v128 · imports: 0 · 12 MB";
  }

  tabWasm.addEventListener("click", () => setModalTab("wasm"));
  tabWgsl.addEventListener("click", () => setModalTab("wgsl"));

  function openHex() {
    buildHexInspector();
    setModalTab(engineMode === "gpu" ? "wgsl" : "wasm");
    hexModal.classList.add("open");
  }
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
  if (new URLSearchParams(location.search).get("gpu") === "1" && hasWebGPU) {
    switchEngine("gpu");
  }

  let frames = 0;
  let lastFpsTs = performance.now();
  let lastFrameTs = lastFpsTs;
  let wasmMsSum = 0;

  function loop(now) {
    const rawDt = (now - lastFrameTs) / 1000;
    lastFrameTs = now;
    const frameScale = Math.min(1.15, Math.max(0.45, rawDt * 60));

    const st = STYLES[styleIdx];
    const ph = fluidityToMPM(fluidity);
    const gridScale = Math.max(0.75, ny / 110.0);

    let gxBase, gyBase;
    if (tiltEnabled) {
      gxBase = ((sensorGx + shakeBoostX) / 9.81) * 0.30 * st.gravMul;
      gyBase = ((sensorGy + shakeBoostY) / 9.81) * 0.30 * st.gravMul;
      shakeBoostX *= 0.80;
      shakeBoostY *= 0.80;
    } else {
      const mg = MANUAL_GRAV[manualGravIdx];
      gxBase = mg.gx * 0.30 * st.gravMul;
      gyBase = mg.gy * 0.30 * st.gravMul;
    }
    gxBase = Math.max(-1.05, Math.min(1.05, gxBase));
    gyBase = Math.max(-1.05, Math.min(1.05, gyBase));

    const gm = Math.hypot(gxBase, gyBase);
    const dxDot = gm > 0.01 ? (gxBase / Math.max(0.30, gm)) * 7 : 0;
    const dyDot = gm > 0.01 ? (gyBase / Math.max(0.30, gm)) * 7 : 0;
    gDot.style.transform = `translate(calc(-50% + ${dxDot.toFixed(1)}px), calc(-50% + ${dyDot.toFixed(1)}px))`;

    if (pointer.active && now - pointer.lastT > 40) {
      pointer.vx *= 0.72;
      pointer.vy *= 0.72;
    }

    const touchRadius = Math.max(6.5, Math.min(nx, ny) * 0.14);
    const dotSize = effectiveDotSize();

    if (engineMode === "gpu" && gpuEngine.ready) {
      // Инвариантное масштабирование физики под GPU-сетку (ny <= 136 -> всегда ровно 2 субшага на 60 Гц!)
      const gx = gxBase / gridScale;
      const gy = gyBase / gridScale;
      const subSteps = rawDt < 0.011 ? 1 : 2;
      const subDt = Math.min(0.115, (0.21 * gridScale * frameScale) / subSteps);
      const subDamp = Math.pow(ph.damp, frameScale / subSteps);
      const jitterK = subDt * 0.36 * Math.max(0.0, 1.0 - ph.visc * 2.5);

      gpuEngine.stepAndRender({
        fillMode,
        dotSize,
        tActive: pointer.active ? 1 : 0,
        gx, gy, dt: subDt,
        stiff: ph.stiff, visc: ph.visc, damp: subDamp,
        tx: pointer.x, ty: pointer.y, tvx: pointer.vx, tvy: pointer.vy,
        trad2: touchRadius * touchRadius,
        jitterK,
        bgU32: st.bgU32,
      }, subSteps);
    } else {
      const subSteps = rawDt < 0.011 ? 1 : 2;
      const subDt = Math.min(0.11, (0.21 * frameScale) / subSteps);
      const subDamp = Math.pow(ph.damp, frameScale / subSteps);

      const t0 = performance.now();
      for (let s = 0; s < subSteps; s++) {
        step(
          gxBase, gyBase, subDt, ph.stiff, ph.visc, subDamp,
          pointer.x, pointer.y, pointer.vx, pointer.vy, touchRadius,
          pointer.active ? 1 : 0
        );
      }
      render(dotSize >= 2 ? 1 : 0);
      wasmMsSum += performance.now() - t0;
      cpuCtx.putImageData(imgData, 0, 0);
    }

    frames++;
    if (now - lastFpsTs >= 500) {
      const fps = Math.round((frames * 1000) / (now - lastFpsTs));
      const nStr = fmtCount(currentN());
      if (engineMode === "gpu" && gpuEngine.ready) {
        statsLabel.textContent = `${nStr} · ${fps} FPS`;
      } else {
        const avgMs = (wasmMsSum / frames).toFixed(1);
        statsLabel.textContent = `${nStr} · ${fps} FPS · ${avgMs} мс`;
      }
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


def parse_wgsl_modules(wgsl_text: str) -> dict:
    parts = {}
    cur_name = None
    cur_lines = []
    for line in wgsl_text.splitlines():
        if line.startswith("// === MODULE: ") and line.endswith(" ==="):
            if cur_name:
                parts[cur_name] = "\n".join(cur_lines).strip() + "\n"
            cur_name = line[len("// === MODULE: "):-len(" ===")].strip().lower()
            cur_lines = []
        else:
            cur_lines.append(line)
    if cur_name:
        parts[cur_name] = "\n".join(cur_lines).strip() + "\n"
    parts["full"] = wgsl_text.strip() + "\n"
    return parts


def main():
    root = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(root, "mpm.wasm"), "rb") as f:
        wasm_bytes = f.read()
    with open(os.path.join(root, "wasm_meta.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)
    with open(os.path.join(root, "mpm.wgsl"), "r", encoding="utf-8") as f:
        wgsl_text = f.read()

    wgsl_mods = parse_wgsl_modules(wgsl_text)
    assert set(["physics", "render", "present"]).issubset(wgsl_mods.keys()), "Missing WGSL module sections!"

    size_str = f"{len(wasm_bytes):,}".replace(",", " ")
    html = (
        HTML_TEMPLATE
        .replace("__WASM_SIZE__", size_str)
        .replace("__WASM_HEX_END__", f"{len(wasm_bytes) - 1:04x}")
        .replace("__WASM_HEX__", wasm_bytes.hex())
        .replace("__WASM_META_JSON__", json.dumps(meta, ensure_ascii=False))
        .replace("__WGSL_JSON__", json.dumps(wgsl_mods, ensure_ascii=False))
    )
    out_path = os.path.join(root, "index.html")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)
    print(
        f"Собран {out_path} ({len(html.encode('utf-8'))} байт), "
        f"RAW WASM: {len(wasm_bytes)} Б, WGSL: {len(wgsl_text.encode('utf-8'))} Б"
    )


if __name__ == "__main__":
    main()
