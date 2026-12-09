/* DigitScope V2 — Unified Glass-Box CNN Studio
 * Multi-digit x-overlap preprocessing, Live Model Duel (Baseline vs Hardened),
 * Distortion Sliders, conv1/conv2 X-Ray, 28x28 Batched Occlusion, Live Parametric
 * UMAP Radar, and Clickable 10x10 Confusion Matrix.
 */

const PRE = window.DigitScopePreprocess;
const MNIST_MEAN = PRE ? PRE.MNIST_MEAN : 0.1307;
const MNIST_STD = PRE ? PRE.MNIST_STD : 0.3081;
const NORM_BLACK = (0.0 - MNIST_MEAN) / MNIST_STD; // -0.4242129 (true erased ink in normalized space)

const BASELINE_URL = "./models/baseline.onnx?v=unslop1";
const HARDENED_URL = "./models/hardened_glassbox.onnx?v=unslop1";
const ATLAS_URL = "./models/test_atlas.json?v=unslop1";

const PLAY_ICON_HTML =
  '<svg class="icon" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polygon points="6 4 20 12 6 20 6 4" /></svg><span>Play all</span>';
const PAUSE_ICON_HTML =
  '<svg class="icon" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="6" y="4" width="4" height="16" /><rect x="14" y="4" width="4" height="16" /></svg><span>Pause</span>';
const EXPAND_NN_ICON_HTML =
  '<svg class="icon" width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="15 3 21 3 21 9" /><polyline points="9 21 3 21 3 15" /><line x1="21" y1="3" x2="14" y2="10" /><line x1="3" y1="21" x2="10" y2="14" /></svg><span>Full screen</span>';
const COLLAPSE_NN_ICON_HTML =
  '<svg class="icon" width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="4 14 10 14 10 20" /><polyline points="20 10 14 10 14 4" /><line x1="14" y1="10" x2="21" y2="3" /><line x1="3" y1="21" x2="10" y2="14" /></svg><span>Exit</span><kbd class="kbd">Esc</kbd>';

const DIGIT_COLORS = [
  "#38bdf8", // 0 sky
  "#a78bfa", // 1 violet
  "#34d399", // 2 emerald
  "#fbbf24", // 3 amber
  "#f472b6", // 4 pink
  "#2dd4bf", // 5 teal
  "#60a5fa", // 6 blue
  "#facc15", // 7 yellow
  "#c084fc", // 8 purple
  "#fb923c", // 9 orange
];

// ---------------------------------------------------------------------------
// 1. Lenis Smooth Scroll + GSAP ScrollTrigger Choreography
// ---------------------------------------------------------------------------
let lenisInstance = null;

function initSmoothScrollAndAnimations() {
  if (typeof gsap === "undefined" || typeof ScrollTrigger === "undefined") {
    return;
  }
  gsap.registerPlugin(ScrollTrigger);

  if (typeof Lenis !== "undefined") {
    lenisInstance = new Lenis({
      duration: 1.15,
      easing: (t) => Math.min(1, 1.001 - Math.pow(2, -10 * t)),
      smoothWheel: true,
    });

    lenisInstance.on("scroll", ScrollTrigger.update);
    gsap.ticker.add((time) => lenisInstance.raf(time * 1000));
    gsap.ticker.lagSmoothing(0);
    lenisInstance.stop();
  }

  document.querySelectorAll("[data-scroll-to]").forEach((link) => {
    link.addEventListener("click", (e) => {
      const target = link.getAttribute("data-scroll-to");
      if (!target) return;
      e.preventDefault();
      if (lenisInstance) {
        lenisInstance.scrollTo(target, { offset: -20 });
      } else {
        document.querySelector(target)?.scrollIntoView({ behavior: "smooth" });
      }
    });
  });

  gsap.to("#scroll-progress-bar", {
    scaleX: 1,
    ease: "none",
    scrollTrigger: {
      trigger: document.body,
      start: "top top",
      end: "bottom bottom",
      scrub: true,
    },
  });

  gsap.set(".js-hero-reveal", { y: 10, opacity: 0 });

  gsap.utils.toArray(".js-reveal").forEach((el) => {
    gsap.from(el, {
      y: 12,
      opacity: 0,
      duration: 0.42,
      ease: "power2.out",
      clearProps: "transform",
      scrollTrigger: { trigger: el, start: "top 92%", once: true },
    });
  });
}

function playHeroReveal() {
  if (lenisInstance) lenisInstance.start();
  if (typeof gsap !== "undefined") {
    gsap.to(".js-hero-reveal", {
      y: 0,
      opacity: 1,
      duration: 0.44,
      stagger: 0.05,
      ease: "power2.out",
      overwrite: "auto",
    });
  }
  if (typeof ScrollTrigger !== "undefined") ScrollTrigger.refresh();
}

// ---------------------------------------------------------------------------
// 2. Build Static UI Grids (Probability Bars, X-Ray Canvases, UMAP Legend)
// ---------------------------------------------------------------------------
const probListEl = document.getElementById("prob-list");
const probRows = [];
for (let d = 0; d < 10; d++) {
  const row = document.createElement("div");
  row.className = "prob-row";
  row.innerHTML = `
    <span class="prob-row__digit mono">${d}</span>
    <div class="prob-bars">
      <div class="prob-track"><div class="prob-fill--base"></div></div>
      <div class="prob-track"><div class="prob-fill--hard"></div></div>
    </div>
    <span class="prob-row__pct mono">0% / 0%</span>
  `;
  probListEl.appendChild(row);
  probRows.push({
    row,
    baseFill: row.querySelector(".prob-fill--base"),
    hardFill: row.querySelector(".prob-fill--hard"),
    pct: row.querySelector(".prob-row__pct"),
  });
}

const XRAY = window.DigitScopeXRay || null;

function buildXrayCanvases(containerId, size) {
  const container = document.getElementById(containerId);
  const items = [];
  const palette = XRAY ? XRAY.FILTER_PALETTE : null;
  for (let i = 0; i < 8; i++) {
    const c = document.createElement("canvas");
    c.width = size;
    c.height = size;
    if (palette && XRAY) {
      c.style.borderTop = `2px solid ${XRAY.rgbCss(palette[i], 0.95)}`;
    }
    container.appendChild(c);
    items.push({ canvas: c, ctx: c.getContext("2d") });
  }
  return items;
}

const conv1Canvases = buildXrayCanvases("conv1-grid", 28);
const conv2Canvases = buildXrayCanvases("conv2-grid", 14);
const conv3Canvases = buildXrayCanvases("conv3-grid", 14);
const nnGraphWrap = document.getElementById("nn-graph-wrap");
const nnGraphCanvas = document.getElementById("nn-graph-canvas");
const nnFullscreenBtn = document.getElementById("nn-fullscreen-btn");
const nnGraph = XRAY && nnGraphCanvas ? new XRAY.NetworkGraphView(nnGraphCanvas) : null;

const umapLegendEl = document.getElementById("umap-legend");
DIGIT_COLORS.forEach((col, d) => {
  const chip = document.createElement("span");
  chip.className = "umap-chip";
  chip.innerHTML = `<i style="background:${col}"></i>${d}`;
  umapLegendEl.appendChild(chip);
});
const errChip = document.createElement("span");
errChip.className = "umap-chip";
errChip.innerHTML = `<i style="background:#e5484d"></i>Mistakes`;
umapLegendEl.appendChild(errChip);

// ---------------------------------------------------------------------------
// 3. ONNX Sessions & Test Atlas Loading
// ---------------------------------------------------------------------------
let baseSession = null;
let hardSession = null;
let atlasData = null;
let umapStaticCanvas = null;
let oodThreshold = 0.42;

let isInferring = false;
let pendingInference = false;
let pendingOcclusion = false;

const statusPillEl = document.getElementById("model-status");
const statusTextEl = document.getElementById("model-status-text");

async function loadModelsAndAtlas() {
  if (window.location.protocol === "file:") {
    statusPillEl.classList.add("is-error");
    statusTextEl.textContent = "Serve via http.server";
    return;
  }

  ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
  ort.env.wasm.numThreads = 1;

  try {
    baseSession = await ort.InferenceSession.create(BASELINE_URL, {
      executionProviders: ["wasm"],
    });
  } catch (err) {
    console.error("Failed to load baseline.onnx:", err);
  }

  try {
    const res = await fetch(HARDENED_URL, { method: "HEAD" });
    if (res.ok) {
      hardSession = await ort.InferenceSession.create(HARDENED_URL, {
        executionProviders: ["wasm"],
      });
    }
  } catch {
    // Hardened model optional until trained & exported
  }

  try {
    const atlasRes = await fetch(ATLAS_URL);
    if (atlasRes.ok) {
      atlasData = await atlasRes.json();
      if (typeof atlasData.ood_threshold === "number") {
        oodThreshold = atlasData.ood_threshold;
      }
      if (typeof atlasData.test_acc === "number") {
        const baseAcc =
          atlasData.baseline && typeof atlasData.baseline.test_acc === "number"
            ? atlasData.baseline.test_acc.toFixed(2)
            : "98.81";
        document.getElementById("hero-mnist-acc").textContent =
          `${baseAcc}% / ${atlasData.test_acc.toFixed(2)}%`;
      }
      prerenderUmapAtlas();
      renderUmapPoints([], 0);
      renderConfusionMatrixAndMistakes(null, null);
    }
  } catch {
    // Atlas optional until calibrate_and_umap.py runs
  }

  if (baseSession && hardSession) {
    statusPillEl.classList.add("is-ready");
    statusTextEl.textContent = "Models ready · WASM";
  } else if (baseSession) {
    statusPillEl.classList.add("is-ready");
    statusTextEl.textContent = "Baseline ready · hardened pending";
  } else {
    statusPillEl.classList.add("is-error");
    statusTextEl.textContent = "Model load failed";
  }
}

// ---------------------------------------------------------------------------
// 4. Math & Distortion Helpers
// ---------------------------------------------------------------------------
function softmax(logits, offset = 0, len = 10) {
  let maxVal = -Infinity;
  for (let i = 0; i < len; i++) {
    const v = logits[offset + i];
    if (v > maxVal) maxVal = v;
  }
  const exps = new Float32Array(len);
  let sum = 0;
  for (let i = 0; i < len; i++) {
    const e = Math.exp(logits[offset + i] - maxVal);
    exps[i] = e;
    sum += e;
  }
  for (let i = 0; i < len; i++) exps[i] /= sum;
  return exps;
}

function shannonEntropy(probs) {
  let h = 0;
  for (let i = 0; i < probs.length; i++) {
    if (probs[i] > 1e-12) h -= probs[i] * Math.log(probs[i]);
  }
  return h;
}

function argmax(arr) {
  let best = 0;
  for (let i = 1; i < arr.length; i++) {
    if (arr[i] > arr[best]) best = i;
  }
  return best;
}

function applyDistortions28x28(img01) {
  const deg = Number(document.getElementById("distort-rot").value);
  const sx = Number(document.getElementById("distort-sx").value);
  const sy = Number(document.getElementById("distort-sy").value);
  const morph = Number(document.getElementById("distort-morph").value);
  const noise = Number(document.getElementById("distort-noise").value);

  let cur = Float32Array.from(img01);

  // 1. Rotation around (13.5, 13.5)
  if (Math.abs(deg) > 0.1) {
    const rad = (-deg * Math.PI) / 180;
    const c = Math.cos(rad);
    const s = Math.sin(rad);
    const out = new Float32Array(28 * 28);
    for (let y = 0; y < 28; y++) {
      for (let x = 0; x < 28; x++) {
        const dx = x - 13.5;
        const dy = y - 13.5;
        const srcX = dx * c - dy * s + 13.5;
        const srcY = dx * s + dy * c + 13.5;
        const x0 = Math.floor(srcX);
        const y0 = Math.floor(srcY);
        const wx = srcX - x0;
        const wy = srcY - y0;
        const get = (yy, xx) => (yy >= 0 && yy < 28 && xx >= 0 && xx < 28 ? cur[yy * 28 + xx] : 0);
        const top = get(y0, x0) * (1 - wx) + get(y0, x0 + 1) * wx;
        const bot = get(y0 + 1, x0) * (1 - wx) + get(y0 + 1, x0 + 1) * wx;
        out[y * 28 + x] = top * (1 - wy) + bot * wy;
      }
    }
    cur = out;
  }

  // 2. Sub-pixel translation
  if (Math.abs(sx) > 0.01 || Math.abs(sy) > 0.01) {
    cur = PRE.bilinearShift(cur, 28, 28, sy, sx);
  }

  // 3. Morphological stroke thinning (-) or thickening (+)
  if (Math.abs(morph) > 0.01) {
    const out = new Float32Array(28 * 28);
    const dilate = morph > 0;
    const alpha = Math.abs(morph);
    for (let y = 0; y < 28; y++) {
      for (let x = 0; x < 28; x++) {
        let extreme = dilate ? 0 : 1;
        for (let ky = -1; ky <= 1; ky++) {
          for (let kx = -1; kx <= 1; kx++) {
            const yy = y + ky;
            const xx = x + kx;
            const v = yy >= 0 && yy < 28 && xx >= 0 && xx < 28 ? cur[yy * 28 + xx] : 0;
            extreme = dilate ? Math.max(extreme, v) : Math.min(extreme, v);
          }
        }
        out[y * 28 + x] = cur[y * 28 + x] * (1 - alpha) + extreme * alpha;
      }
    }
    cur = out;
  }

  // 4. Deterministic pseudo-Gaussian noise (smooth slider scrubbing without flicker)
  if (noise > 0.001) {
    let seed = 1337;
    const rand = () => {
      seed = (seed * 1664525 + 1013904223) >>> 0;
      return seed / 4294967296;
    };
    const out = new Float32Array(28 * 28);
    for (let i = 0; i < 28 * 28; i++) {
      const g = (rand() + rand() + rand() - 1.5) * 1.4;
      out[i] = Math.max(0, Math.min(1, cur[i] + g * noise));
    }
    cur = out;
  }

  const norm = new Float32Array(28 * 28);
  for (let i = 0; i < 28 * 28; i++) {
    norm[i] = (cur[i] - MNIST_MEAN) / MNIST_STD;
  }
  return { img01: cur, norm };
}

// ---------------------------------------------------------------------------
// 5. Canvas Drawing, Multi-Digit Segmentation & Inference Loop
// ---------------------------------------------------------------------------
const drawCanvas = document.getElementById("draw-canvas");
const drawCtx = drawCanvas.getContext("2d", { willReadFrequently: true });
const overlayCanvas = document.getElementById("box-overlay-canvas");
const overlayCtx = overlayCanvas.getContext("2d");
const canvasHintEl = document.getElementById("canvas-hint");
const brushSlider = document.getElementById("brush-size");
const brushValueEl = document.getElementById("brush-value");
const segStripEl = document.getElementById("seg-strip");
const segCountEl = document.getElementById("seg-count");

let isDrawing = false;
let isErasing = false;
let eraserPt = null;
let hasInk = false;
let lastPt = null;
let segmentedDigits = [];
let activeDigitIdx = 0;
let lastBatchResult = null;
let autoPlayTimer = null;

const xrayPillsEl = document.getElementById("xray-digit-pills");
const xrayFlowStripEl = document.getElementById("xray-all-digits-strip");
const xrayPlayBtn = document.getElementById("xray-play-btn");
const decompInputCanvas = document.getElementById("decomp-input");
const decompConv1Canvas = document.getElementById("decomp-conv1");
const decompConv2Canvas = document.getElementById("decomp-conv2");
const decompConv3Canvas = document.getElementById("decomp-conv3");

function stopAutoPlay() {
  if (autoPlayTimer) {
    clearInterval(autoPlayTimer);
    autoPlayTimer = null;
  }
  if (xrayPlayBtn) {
    xrayPlayBtn.innerHTML = PLAY_ICON_HTML;
    xrayPlayBtn.classList.remove("btn--primary");
  }
}

function clearAll() {
  stopAutoPlay();
  drawCtx.fillStyle = "#000000";
  drawCtx.fillRect(0, 0, drawCanvas.width, drawCanvas.height);
  overlayCtx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);
  hasInk = false;
  segmentedDigits = [];
  activeDigitIdx = 0;
  lastBatchResult = null;
  canvasHintEl.classList.remove("is-hidden");
  segCountEl.textContent = "0 digits";
  segStripEl.innerHTML = '<span class="empty-note mono">Draw above to segment</span>';
  resetReadouts();
}

function resetReadouts() {
  document.getElementById("decoded-base").textContent = "—";
  document.getElementById("decoded-hard").textContent = "—";
  document.getElementById("base-digit").textContent = "—";
  document.getElementById("base-conf").textContent = "Confidence: —";
  document.getElementById("base-entropy").textContent = "Entropy: —";
  document.getElementById("base-ms").textContent = "— ms";
  document.getElementById("hard-digit").textContent = "—";
  document.getElementById("hard-conf").textContent = hardSession
    ? "Confidence: —"
    : "Waiting for model";
  document.getElementById("hard-ms").textContent = "— ms";
  document.getElementById("hard-card").classList.remove("is-ood");
  const badge = document.getElementById("hard-ood-badge");
  badge.classList.remove("is-alert");
  badge.textContent = "OOD: —";
  document.getElementById("hard-ood-fill").style.transform = "scaleX(0)";
  document.getElementById("latency-readout").textContent = "— ms";
  document.getElementById("occlusion-ms").textContent = "49× map";
  document.getElementById("umap-coords").textContent = "—";
  document.getElementById("xray-status").textContent = "Active digit #1";

  probRows.forEach(({ row, baseFill, hardFill, pct }) => {
    row.classList.remove("is-top");
    baseFill.style.transform = "scaleX(0)";
    hardFill.style.transform = "scaleX(0)";
    pct.textContent = "0% / 0%";
  });

  conv1Canvases.forEach(({ ctx, canvas }) => ctx.clearRect(0, 0, canvas.width, canvas.height));
  conv2Canvases.forEach(({ ctx, canvas }) => ctx.clearRect(0, 0, canvas.width, canvas.height));
  conv3Canvases.forEach(({ ctx, canvas }) => ctx.clearRect(0, 0, canvas.width, canvas.height));
  [
    decompInputCanvas,
    decompConv1Canvas,
    decompConv2Canvas,
    decompConv3Canvas,
    document.getElementById("occlusion-canvas"),
  ].forEach((c) => {
    if (c) c.getContext("2d").clearRect(0, 0, c.width, c.height);
  });
  if (xrayPillsEl) xrayPillsEl.innerHTML = "";
  if (xrayFlowStripEl) {
    xrayFlowStripEl.innerHTML =
      '<span class="empty-note mono">Draw digits or choose <code>2026</code> to compare every digit pipeline</span>';
  }
  if (nnGraph) nnGraph.setState(null);
  renderUmapPoints([], 0);
}

function drawEraserRing() {
  if (!isErasing || !eraserPt) return;
  const r = (Number(brushSlider.value) * 1.35) / 2;
  overlayCtx.save();
  overlayCtx.beginPath();
  overlayCtx.arc(eraserPt.x, eraserPt.y, r, 0, Math.PI * 2);
  overlayCtx.strokeStyle = "rgba(237, 237, 237, 0.72)";
  overlayCtx.lineWidth = 1.25;
  overlayCtx.setLineDash([3, 3]);
  overlayCtx.stroke();
  overlayCtx.restore();
}

function drawBoundingBoxes(segments) {
  overlayCtx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);
  segments.forEach((seg, idx) => {
    const { x0, y0, x1, y1 } = seg.box;
    const isSel = idx === activeDigitIdx;
    overlayCtx.strokeStyle = isSel ? "#47a8ff" : "rgba(237, 237, 237, 0.45)";
    overlayCtx.lineWidth = isSel ? 1.75 : 1.1;
    overlayCtx.setLineDash(isSel ? [] : [4, 3]);
    overlayCtx.strokeRect(x0 - 2, y0 - 2, x1 - x0 + 4, y1 - y0 + 4);
    overlayCtx.setLineDash([]);
    overlayCtx.fillStyle = isSel ? "#47a8ff" : "#a1a1a6";
    overlayCtx.font = '500 11px "IBM Plex Mono", monospace';
    overlayCtx.fillText(`#${idx + 1}`, Math.max(2, x0), Math.max(12, y0 - 5));
  });
  drawEraserRing();
}

function renderSegmentedStrip(segments, activeDistortedImg01) {
  segCountEl.textContent = `${segments.length} ${segments.length === 1 ? "digit" : "digits"}`;
  segStripEl.innerHTML = "";
  if (segments.length === 0) {
    segStripEl.innerHTML = '<span class="empty-note mono">No strokes detected</span>';
    return;
  }

  segments.forEach((seg, idx) => {
    const tile = document.createElement("button");
    tile.type = "button";
    tile.className = `seg-tile${idx === activeDigitIdx ? " is-selected" : ""}`;
    const c = document.createElement("canvas");
    c.width = 28;
    c.height = 28;
    const cCtx = c.getContext("2d");
    const src = idx === activeDigitIdx && activeDistortedImg01 ? activeDistortedImg01 : seg.image28x28;
    const imgData = cCtx.createImageData(28, 28);
    for (let i = 0; i < 28 * 28; i++) {
      const v = Math.round(src[i] * 255);
      imgData.data[i * 4] = v;
      imgData.data[i * 4 + 1] = v;
      imgData.data[i * 4 + 2] = v;
      imgData.data[i * 4 + 3] = 255;
    }
    cCtx.putImageData(imgData, 0, 0);

    const lbl = document.createElement("span");
    lbl.className = "mono";
    lbl.textContent = `#${idx + 1}`;
    tile.appendChild(c);
    tile.appendChild(lbl);
    tile.addEventListener("click", () => {
      stopAutoPlay();
      selectActiveDigit(idx, true);
    });
    segStripEl.appendChild(tile);
  });
}

function renderFeatureMaps(canvases, flatData, spatialSize, batchIdx) {
  const plane = spatialSize * spatialSize;
  const baseOffset = batchIdx * 8 * plane;
  const palette = XRAY ? XRAY.FILTER_PALETTE : null;

  for (let ch = 0; ch < 8; ch++) {
    const start = baseOffset + ch * plane;
    let maxVal = 1e-5;
    for (let i = 0; i < plane; i++) {
      const v = flatData[start + i];
      if (v > maxVal) maxVal = v;
    }
    const { ctx } = canvases[ch];
    const img = ctx.createImageData(spatialSize, spatialSize);
    const col = palette ? palette[ch] : [56, 189, 248];
    for (let i = 0; i < plane; i++) {
      const t = Math.max(0, Math.min(1, flatData[start + i] / maxVal));
      // Deep graphite -> signature filter hue -> crisp peak
      const glow = t > 0.78 ? (t - 0.78) / 0.22 : 0;
      img.data[i * 4] = Math.round(15 + col[0] * t * 0.88 + (255 - col[0]) * glow * 0.5);
      img.data[i * 4 + 1] = Math.round(15 + col[1] * t * 0.88 + (255 - col[1]) * glow * 0.5);
      img.data[i * 4 + 2] = Math.round(16 + col[2] * t * 0.88 + (255 - col[2]) * glow * 0.5);
      img.data[i * 4 + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
  }
}

function renderAllDigitsFlowStrip(batch) {
  if (!xrayPillsEl || !xrayFlowStripEl) return;
  const N = batch.processed.length;

  xrayPillsEl.innerHTML = "";
  xrayFlowStripEl.innerHTML = "";

  for (let i = 0; i < N; i++) {
    const hardProbs = batch.hardProbsAll ? batch.hardProbsAll[i] : null;
    const baseProbs = batch.baseProbsAll ? batch.baseProbsAll[i] : null;
    const probs = hardProbs || baseProbs;
    const isOod = batch.oodScoresAll ? batch.oodScoresAll[i] >= oodThreshold : false;
    const pred = probs ? argmax(probs) : "?";
    const confPct = probs ? Math.round(probs[pred] * 100) : 0;
    const labelTxt = isOod ? "?" : String(pred);

    // 1. Pill button
    const pill = document.createElement("button");
    pill.type = "button";
    pill.className = `xray-digit-pill${i === activeDigitIdx ? " is-active" : ""}${isOod ? " is-ood" : ""}`;
    pill.textContent = isOod ? `#${i + 1} → ? (OOD)` : `#${i + 1} → ${labelTxt} (${confPct}%)`;
    pill.addEventListener("click", () => {
      stopAutoPlay();
      selectActiveDigit(i, true);
    });
    xrayPillsEl.appendChild(pill);

    // 2. Mini 3-stage pipeline card: Input -> Conv1 Edges -> Conv2 Parts
    const card = document.createElement("button");
    card.type = "button";
    card.className = `digit-flow-card${i === activeDigitIdx ? " is-active" : ""}`;

    const head = document.createElement("div");
    head.className = "digit-flow-card__head mono";
    head.innerHTML = `<span>Digit #${i + 1}</span><span class="digit-flow-card__pred${isOod ? " is-ood" : ""}">${isOod ? "OOD ?" : `${labelTxt} · ${confPct}%`}</span>`;

    const stages = document.createElement("div");
    stages.className = "digit-flow-card__stages";

    const cIn = document.createElement("canvas");
    cIn.width = 28;
    cIn.height = 28;
    const c1 = document.createElement("canvas");
    c1.width = 28;
    c1.height = 28;
    const c2 = document.createElement("canvas");
    c2.width = 28;
    c2.height = 28;

    if (XRAY) {
      XRAY.renderGrayDigit(cIn, batch.processed[i].img01);
      XRAY.renderColoredDecomposition(c1, batch.processed[i].img01, batch.conv1All, 28, i);
      XRAY.renderColoredDecomposition(c2, batch.processed[i].img01, batch.conv3All || batch.conv2All, 14, i);
    }

    const a1 = document.createElement("span");
    a1.className = "digit-flow-card__arrow mono";
    a1.textContent = "→";
    const a2 = document.createElement("span");
    a2.className = "digit-flow-card__arrow mono";
    a2.textContent = "→";

    stages.append(cIn, a1, c1, a2, c2);
    card.append(head, stages);
    card.addEventListener("click", () => {
      stopAutoPlay();
      selectActiveDigit(i, true);
    });
    xrayFlowStripEl.appendChild(card);
  }
}

function updateActiveDigitViews(batch, runOccNow = false) {
  const N = batch.processed.length;
  if (N === 0) return;
  if (activeDigitIdx >= N) activeDigitIdx = N - 1;

  drawBoundingBoxes(segmentedDigits);
  renderSegmentedStrip(segmentedDigits, batch.processed[activeDigitIdx].img01);
  renderAllDigitsFlowStrip(batch);

  const baseProbsActive = batch.baseProbsAll ? batch.baseProbsAll[activeDigitIdx] : new Float32Array(10);
  const hardProbsActive = batch.hardProbsAll ? batch.hardProbsAll[activeDigitIdx] : null;

  if (batch.baseProbsAll) {
    const bTop = argmax(baseProbsActive);
    document.getElementById("base-digit").textContent = String(bTop);
    document.getElementById("base-conf").textContent = `Confidence: ${(baseProbsActive[bTop] * 100).toFixed(1)}%`;
    document.getElementById("base-entropy").textContent = `Entropy: ${shannonEntropy(baseProbsActive).toFixed(2)}`;
  }

  let activeWinClass = argmax(baseProbsActive);
  let activeWinProb = baseProbsActive[activeWinClass];
  let isOod = false;

  if (hardProbsActive && batch.oodScoresAll) {
    const hTop = argmax(hardProbsActive);
    const oodVal = batch.oodScoresAll[activeDigitIdx];
    isOod = oodVal >= oodThreshold;
    activeWinClass = hTop;
    activeWinProb = hardProbsActive[hTop];

    document.getElementById("hard-card").classList.toggle("is-ood", isOod);
    document.getElementById("hard-digit").textContent = isOod ? "?" : String(hTop);
    document.getElementById("hard-conf").textContent = isOod
      ? `Rejected (top ${hTop}: ${(hardProbsActive[hTop] * 100).toFixed(1)}%)`
      : `Calibrated: ${(hardProbsActive[hTop] * 100).toFixed(1)}%`;

    const badge = document.getElementById("hard-ood-badge");
    badge.classList.toggle("is-alert", isOod);
    badge.textContent = isOod
      ? `Not a digit · OOD ${(oodVal * 100).toFixed(0)}%`
      : `In-distribution · OOD ${(oodVal * 100).toFixed(0)}%`;
    document.getElementById("hard-ood-fill").style.transform = `scaleX(${Math.min(1, Math.max(0, oodVal)).toFixed(4)})`;

    renderFeatureMaps(conv1Canvases, batch.conv1All, 28, activeDigitIdx);
    renderFeatureMaps(conv2Canvases, batch.conv2All, 14, activeDigitIdx);
    if (batch.conv3All) {
      renderFeatureMaps(conv3Canvases, batch.conv3All, 14, activeDigitIdx);
    }
  }

  // Dual 0-9 probability bars (GPU-composited scaleX)
  for (let d = 0; d < 10; d++) {
    const bp = baseProbsActive[d];
    const hp = hardProbsActive ? hardProbsActive[d] : 0;
    probRows[d].baseFill.style.transform = `scaleX(${Math.min(1, Math.max(0, bp)).toFixed(4)})`;
    probRows[d].hardFill.style.transform = `scaleX(${Math.min(1, Math.max(0, hp)).toFixed(4)})`;
    probRows[d].pct.textContent = hardProbsActive
      ? `${(bp * 100).toFixed(0)}% / ${(hp * 100).toFixed(0)}%`
      : `${(bp * 100).toFixed(1)}% / —`;
    probRows[d].row.classList.toggle("is-top", d === activeWinClass);
  }

  // 3Blue1Brown decomposition strip & 6-layer HardenedCNN neural network graph
  const activeImg = batch.processed[activeDigitIdx].img01;
  const activeProbs = hardProbsActive || baseProbsActive;
  const predLabel = isOod ? "?" : String(argmax(activeProbs));
  document.getElementById("xray-status").textContent = `Active digit #${activeDigitIdx + 1}/${N} → ${isOod ? "OOD (?)" : predLabel}`;

  if (XRAY) {
    if (decompInputCanvas) XRAY.renderGrayDigit(decompInputCanvas, activeImg);
    if (decompConv1Canvas) XRAY.renderColoredDecomposition(decompConv1Canvas, activeImg, batch.conv1All, 28, activeDigitIdx);
    if (decompConv2Canvas) XRAY.renderColoredDecomposition(decompConv2Canvas, activeImg, batch.conv2All, 14, activeDigitIdx);
    if (decompConv3Canvas) XRAY.renderColoredDecomposition(decompConv3Canvas, activeImg, batch.conv3All || batch.conv2All, 14, activeDigitIdx);

    if (nnGraph) {
      const conv1Energy = XRAY.normalizeVector(batch.conv1EnergyAll, activeDigitIdx * 24, 24);
      const conv2Energy = XRAY.normalizeVector(batch.conv2EnergyAll, activeDigitIdx * 24, 24);
      const conv3Energy = XRAY.normalizeVector(batch.conv3EnergyAll, activeDigitIdx * 48, 48);
      const embedding = XRAY.normalizeVector(batch.embeddingAll, activeDigitIdx * 64, 64);
      nnGraph.setState({
        img01: activeImg,
        conv1Energy,
        conv2Energy,
        conv3Energy,
        embedding,
        probs: activeProbs,
        isOod,
        digitIdx: activeDigitIdx,
        totalDigits: N,
        predLabel,
      });
    }
  }

  // Multi-digit UMAP radar pins + active halo
  if (batch.umapXYAll) {
    const points = [];
    for (let i = 0; i < N; i++) {
      const pArr = batch.hardProbsAll[i];
      const oodFlag = batch.oodScoresAll[i] >= oodThreshold;
      points.push({
        x: batch.umapXYAll[i * 2],
        y: batch.umapXYAll[i * 2 + 1],
        isOod: oodFlag,
        label: oodFlag ? "?" : String(argmax(pArr)),
        idx: i,
      });
    }
    const curPt = points[activeDigitIdx];
    document.getElementById("umap-coords").textContent = `#${activeDigitIdx + 1}: (${curPt.x.toFixed(2)}, ${curPt.y.toFixed(2)})`;
    renderUmapPoints(points, activeDigitIdx);
  }

  if (runOccNow) {
    runBatchedOcclusion(
      batch.processed[activeDigitIdx].img01,
      batch.processed[activeDigitIdx].norm,
      activeWinClass,
      activeWinProb
    );
  }
}

function selectActiveDigit(idx, withOcclusion = true) {
  if (!lastBatchResult || idx < 0 || idx >= lastBatchResult.processed.length) return;
  activeDigitIdx = idx;
  updateActiveDigitViews(lastBatchResult, withOcclusion);
}

async function runBatchedOcclusion(img01, normTensor, targetClass, baseWinProb) {
  const activeSession = hardSession || baseSession;
  if (!activeSession) return;

  const GRID = 7;
  const PATCH = 4;
  const N = GRID * GRID; // 49 patches
  const batch = new Float32Array(N * 784);

  for (let p = 0; p < N; p++) {
    const gy = Math.floor(p / GRID);
    const gx = p % GRID;
    const offset = p * 784;
    batch.set(normTensor, offset);
    for (let py = gy * PATCH; py < (gy + 1) * PATCH; py++) {
      for (let px = gx * PATCH; px < (gx + 1) * PATCH; px++) {
        // True background black in normalized space (-0.4242)
        batch[offset + py * 28 + px] = NORM_BLACK;
      }
    }
  }

  const t0 = performance.now();
  const input = new ort.Tensor("float32", batch, [N, 1, 28, 28]);
  const outputs = await activeSession.run({ [activeSession.inputNames[0]]: input });
  const ms = performance.now() - t0;
  document.getElementById("occlusion-ms").textContent = `${ms.toFixed(1)} ms (49×)`;

  const probsData = hardSession
    ? outputs.calibrated_probs.data
    : (() => {
        const logits = outputs[activeSession.outputNames[0]].data;
        const allP = new Float32Array(N * 10);
        for (let i = 0; i < N; i++) {
          allP.set(softmax(logits, i * 10, 10), i * 10);
        }
        return allP;
      })();

  // Importance = how much erasing patch drops winning class probability
  const grid7 = new Float32Array(N);
  let maxAbs = 1e-4;
  for (let i = 0; i < N; i++) {
    const drop = baseWinProb - probsData[i * 10 + targetClass];
    grid7[i] = drop;
    if (Math.abs(drop) > maxAbs) maxAbs = Math.abs(drop);
  }

  // Bilinearly upsample 7x7 -> 28x28 and mask onto the drawn digit
  const up28 = PRE.bilinearResize(grid7, 7, 7, 28, 28);
  const occCanvas = document.getElementById("occlusion-canvas");
  const occCtx = occCanvas.getContext("2d");
  const img = occCtx.createImageData(28, 28);

  for (let i = 0; i < 784; i++) {
    const ink = img01[i];
    const score = up28[i] / maxAbs; // [-1, +1]
    const mag = Math.min(1, Math.abs(score));
    const baseGray = ink * 210;
    let r = baseGray;
    let g = baseGray;
    let b = baseGray;
    const weight = 0.25 + 0.75 * ink; // Emphasize actual ink strokes
    if (score >= 0) {
      g = Math.min(255, baseGray + mag * 220 * weight);
      r = Math.max(0, baseGray * (1 - 0.55 * mag));
      b = Math.min(255, baseGray + mag * 70 * weight);
    } else {
      r = Math.min(255, baseGray + mag * 235 * weight);
      g = Math.max(0, baseGray * (1 - 0.65 * mag));
      b = Math.max(0, baseGray * (1 - 0.55 * mag));
    }
    img.data[i * 4] = Math.round(r);
    img.data[i * 4 + 1] = Math.round(g);
    img.data[i * 4 + 2] = Math.round(b);
    img.data[i * 4 + 3] = 255;
  }
  occCtx.putImageData(img, 0, 0);
}

async function scheduleInference(withOcclusion = false) {
  if (!hasInk || (!baseSession && !hardSession)) return;
  if (isInferring) {
    pendingInference = true;
    pendingOcclusion = pendingOcclusion || withOcclusion;
    return;
  }

  isInferring = true;
  pendingInference = false;
  const runOccNow = withOcclusion;
  pendingOcclusion = false;

  try {
    const raw = drawCtx.getImageData(0, 0, drawCanvas.width, drawCanvas.height).data;
    const gray = new Float32Array(drawCanvas.width * drawCanvas.height);
    for (let i = 0; i < gray.length; i++) gray[i] = raw[i * 4] / 255.0;

    segmentedDigits = PRE.segmentAndPreprocess(gray, drawCanvas.height, drawCanvas.width, {
      autoInvert: false,
    });

    if (segmentedDigits.length === 0) {
      lastBatchResult = null;
      hasInk = false;
      canvasHintEl.classList.remove("is-hidden");
      overlayCtx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);
      drawEraserRing();
      renderSegmentedStrip([], null);
      resetReadouts();
      return;
    }

    if (activeDigitIdx >= segmentedDigits.length) {
      activeDigitIdx = segmentedDigits.length - 1;
    }

    // Apply live distortion sliders to each segmented digit
    const processed = segmentedDigits.map((seg) => applyDistortions28x28(seg.image28x28));
    const N = processed.length;
    const batchData = new Float32Array(N * 784);
    for (let i = 0; i < N; i++) {
      batchData.set(processed[i].norm, i * 784);
    }

    const inputTensor = new ort.Tensor("float32", batchData, [N, 1, 28, 28]);

    let baseProbsAll = null;
    let hardProbsAll = null;
    let oodScoresAll = null;
    let umapXYAll = null;
    let conv1All = null;
    let conv2All = null;
    let conv3All = null;
    let conv1EnergyAll = null;
    let conv2EnergyAll = null;
    let conv3EnergyAll = null;
    let embeddingAll = null;
    let totalMs = 0;

    // 1. Run BaselineCNN across all N digits
    if (baseSession) {
      const t0 = performance.now();
      const baseOut = await baseSession.run({ [baseSession.inputNames[0]]: inputTensor });
      const bMs = performance.now() - t0;
      totalMs += bMs;

      const logits = baseOut[baseSession.outputNames[0]].data;
      baseProbsAll = [];
      let decoded = "";
      for (let i = 0; i < N; i++) {
        const p = softmax(logits, i * 10, 10);
        baseProbsAll.push(p);
        decoded += String(argmax(p));
      }
      document.getElementById("decoded-base").textContent = decoded;
      document.getElementById("base-ms").textContent = `${bMs.toFixed(1)} ms`;
    }

    // 2. Run Hardened GlassBox multi-output ONNX across all N digits
    if (hardSession) {
      const t0 = performance.now();
      const hOut = await hardSession.run({ [hardSession.inputNames[0]]: inputTensor });
      const hMs = performance.now() - t0;
      totalMs += hMs;

      const calProbs = hOut.calibrated_probs.data;
      oodScoresAll = hOut.ood_score.data;
      umapXYAll = hOut.umap_xy.data;
      conv1All = hOut.conv1_top8.data;
      conv2All = hOut.conv2_top8.data;
      conv3All = hOut.conv3_top8 ? hOut.conv3_top8.data : null;
      conv1EnergyAll = hOut.conv1_energy ? hOut.conv1_energy.data : null;
      conv2EnergyAll = hOut.conv2_energy ? hOut.conv2_energy.data : null;
      conv3EnergyAll = hOut.conv3_energy ? hOut.conv3_energy.data : null;
      embeddingAll = hOut.embedding ? hOut.embedding.data : null;

      hardProbsAll = [];
      let decoded = "";
      for (let i = 0; i < N; i++) {
        const slice = calProbs.subarray(i * 10, i * 10 + 10);
        hardProbsAll.push(slice);
        const isOod = oodScoresAll[i] >= oodThreshold;
        decoded += isOod ? "?" : String(argmax(slice));
      }

      document.getElementById("decoded-hard").textContent = decoded;
      document.getElementById("hard-ms").textContent = `${hMs.toFixed(1)} ms`;
    }

    document.getElementById("latency-readout").textContent = `${totalMs.toFixed(2)} ms`;
    document.getElementById("hero-latency").textContent = `${totalMs.toFixed(1)} ms`;

    lastBatchResult = {
      processed,
      baseProbsAll,
      hardProbsAll,
      oodScoresAll,
      umapXYAll,
      conv1All,
      conv2All,
      conv3All,
      conv1EnergyAll,
      conv2EnergyAll,
      conv3EnergyAll,
      embeddingAll,
    };

    updateActiveDigitViews(lastBatchResult, runOccNow);
  } catch (err) {
    console.error("Studio inference error:", err);
  } finally {
    isInferring = false;
    if (pendingInference) {
      scheduleInference(pendingOcclusion);
    }
  }
}

// ---------------------------------------------------------------------------
// 6. Live 10,000-Digit Parametric UMAP Radar Renderer
// ---------------------------------------------------------------------------
function mapUmapToCanvas(x, y, width, height) {
  const b = atlasData.bounds;
  const pad = 22;
  const nx = (x - b.xmin) / Math.max(1e-4, b.xmax - b.xmin);
  const ny = (y - b.ymin) / Math.max(1e-4, b.ymax - b.ymin);
  const clamped = nx < -0.05 || nx > 1.05 || ny < -0.05 || ny > 1.05;
  const cx = pad + Math.max(0, Math.min(1, nx)) * (width - pad * 2);
  const cy = height - pad - Math.max(0, Math.min(1, ny)) * (height - pad * 2);
  return { cx, cy, clamped };
}

function prerenderUmapAtlas() {
  if (!atlasData) return;
  const mainCanvas = document.getElementById("umap-canvas");
  umapStaticCanvas = document.createElement("canvas");
  umapStaticCanvas.width = mainCanvas.width;
  umapStaticCanvas.height = mainCanvas.height;
  const ctx = umapStaticCanvas.getContext("2d");

  ctx.fillStyle = "#0f0f10";
  ctx.fillRect(0, 0, umapStaticCanvas.width, umapStaticCanvas.height);

  // Subtle muted coordinate grid
  ctx.strokeStyle = "rgba(237, 237, 237, 0.04)";
  ctx.lineWidth = 1;
  for (let gx = 1; gx < 6; gx++) {
    const xPos = Math.round((umapStaticCanvas.width / 6) * gx) + 0.5;
    ctx.beginPath();
    ctx.moveTo(xPos, 0);
    ctx.lineTo(xPos, umapStaticCanvas.height);
    ctx.stroke();
  }
  for (let gy = 1; gy < 4; gy++) {
    const yPos = Math.round((umapStaticCanvas.height / 4) * gy) + 0.5;
    ctx.beginPath();
    ctx.moveTo(0, yPos);
    ctx.lineTo(umapStaticCanvas.width, yPos);
    ctx.stroke();
  }

  const sumsX = new Float64Array(10);
  const sumsY = new Float64Array(10);
  const counts = new Int32Array(10);

  // Draw correct digits first
  for (let i = 0; i < atlasData.count; i++) {
    const t = atlasData.true[i];
    const p = atlasData.pred[i];
    const { cx, cy } = mapUmapToCanvas(
      atlasData.x[i],
      atlasData.y[i],
      umapStaticCanvas.width,
      umapStaticCanvas.height
    );
    sumsX[t] += cx;
    sumsY[t] += cy;
    counts[t]++;
    if (t === p) {
      ctx.fillStyle = DIGIT_COLORS[t] + "55";
      ctx.fillRect(cx - 1, cy - 1, 2.2, 2.2);
    }
  }

  // Highlight MNIST test mistakes on top in toned semantic red
  ctx.fillStyle = "#e5484d";
  for (let i = 0; i < atlasData.count; i++) {
    if (atlasData.true[i] !== atlasData.pred[i]) {
      const { cx, cy } = mapUmapToCanvas(
        atlasData.x[i],
        atlasData.y[i],
        umapStaticCanvas.width,
        umapStaticCanvas.height
      );
      ctx.beginPath();
      ctx.arc(cx, cy, 2.4, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  // Crisp digit cluster labels at class centroids
  ctx.font = '500 12px "IBM Plex Mono", monospace';
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  for (let d = 0; d < 10; d++) {
    if (counts[d] === 0) continue;
    const mx = sumsX[d] / counts[d];
    const my = sumsY[d] / counts[d];
    ctx.fillStyle = "rgba(15, 15, 16, 0.84)";
    ctx.beginPath();
    ctx.arc(mx, my, 10, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = "#ededed";
    ctx.fillText(String(d), mx, my + 0.5);
  }
}

function renderUmapPoints(points, activeIdx) {
  const canvas = document.getElementById("umap-canvas");
  const ctx = canvas.getContext("2d");

  if (umapStaticCanvas) {
    ctx.drawImage(umapStaticCanvas, 0, 0);
  } else {
    ctx.fillStyle = "#0f0f10";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = "#85858b";
    ctx.font = '12px "IBM Plex Mono", monospace';
    ctx.textAlign = "center";
    ctx.fillText("Run calibrate_and_umap.py to load 10k UMAP", canvas.width / 2, canvas.height / 2);
    return;
  }

  if (!points || points.length === 0 || !atlasData) return;

  const mapped = points.map((pt) => ({
    ...pt,
    ...mapUmapToCanvas(pt.x, pt.y, canvas.width, canvas.height),
  }));

  ctx.save();

  // Connect multi-digit sequence (#1 -> #2 -> ...) with a subtle dashed trajectory
  if (mapped.length > 1) {
    ctx.beginPath();
    ctx.setLineDash([4, 4]);
    ctx.strokeStyle = "rgba(237, 237, 237, 0.36)";
    ctx.lineWidth = 1.25;
    mapped.forEach((m, i) => {
      if (i === 0) ctx.moveTo(m.cx, m.cy);
      else ctx.lineTo(m.cx, m.cy);
    });
    ctx.stroke();
    ctx.setLineDash([]);
  }

  // Draw inactive pins first, then active digit pin on top
  const drawOrder = mapped
    .map((m, i) => ({ m, i }))
    .sort((a, b) => (a.i === activeIdx ? 1 : b.i === activeIdx ? -1 : a.i - b.i));

  drawOrder.forEach(({ m, i }) => {
    const isAct = i === activeIdx;
    const r = isAct ? (m.isOod ? 13 : 11) : 6;

    ctx.beginPath();
    ctx.arc(m.cx, m.cy, r, 0, Math.PI * 2);
    ctx.fillStyle = m.isOod
      ? isAct
        ? "rgba(229, 169, 60, 0.28)"
        : "rgba(229, 169, 60, 0.18)"
      : isAct
        ? "rgba(71, 168, 255, 0.28)"
        : "rgba(71, 168, 255, 0.16)";
    ctx.fill();

    ctx.beginPath();
    ctx.arc(m.cx, m.cy, isAct ? 7 : 4.2, 0, Math.PI * 2);
    ctx.strokeStyle = m.isOod ? "#e5a93c" : isAct ? "#ededed" : "rgba(237, 237, 237, 0.7)";
    ctx.lineWidth = isAct ? 2 : 1.2;
    ctx.stroke();

    ctx.beginPath();
    ctx.arc(m.cx, m.cy, isAct ? 3 : 2, 0, Math.PI * 2);
    ctx.fillStyle = m.isOod ? "#e5484d" : "#47a8ff";
    ctx.fill();

    ctx.font = `${isAct ? "600" : "500"} ${isAct ? 10 : 9}px "IBM Plex Mono", monospace`;
    ctx.fillStyle = m.isOod ? "#e5a93c" : isAct ? "#ededed" : "#a1a1a6";
    ctx.textAlign = "center";
    const tag = isAct && m.isOod ? `#${i + 1} OOD` : `#${i + 1}:${m.label}`;
    ctx.fillText(tag, m.cx, Math.max(12, m.cy - (isAct ? 14 : 9)));
  });

  ctx.restore();
}

// ---------------------------------------------------------------------------
// 7. Synchronized Dual 10x10 Confusion Matrix & Side-by-Side Mistake Galleries
// ---------------------------------------------------------------------------
let activeCmFilter = { actual: null, pred: null };
let activeDiffMode = "all"; // "all" | "both" | "unique"

function buildConfusionTableHtml(cm, diagBg, diagColor, filterActual, filterPred) {
  let maxErr = 1;
  for (let r = 0; r < 10; r++) {
    for (let c = 0; c < 10; c++) {
      if (r !== c && cm[r][c] > maxErr) maxErr = cm[r][c];
    }
  }

  let html = '<table class="cm-table mono"><thead><tr><th>T\\P</th>';
  for (let c = 0; c < 10; c++) html += `<th>${c}</th>`;
  html += "</tr></thead><tbody>";

  for (let r = 0; r < 10; r++) {
    html += `<tr><th>${r}</th>`;
    for (let c = 0; c < 10; c++) {
      const val = cm[r][c];
      const isDiag = r === c;
      const isSelected = filterActual === r && filterPred === c;
      const bg = isDiag
        ? diagBg
        : val > 0
          ? `rgba(229, 72, 77, ${(0.16 + 0.62 * (val / maxErr)).toFixed(2)})`
          : "rgba(237, 237, 237, 0.03)";
      const color = isDiag ? diagColor : val > 0 ? "#ededed" : "#55555a";
      html += `<td class="cm-cell${isSelected ? " is-active" : ""}" data-r="${r}" data-c="${c}" style="background:${bg};color:${color}">${val}</td>`;
    }
    html += "</tr>";
  }
  html += "</tbody></table>";
  return html;
}

function renderMistakeCards(gridEl, mistakes, otherShortLabel) {
  gridEl.innerHTML = "";
  if (mistakes.length === 0) {
    gridEl.innerHTML =
      '<div class="empty-note mono" style="grid-column:1/-1;">No mistakes match this filter</div>';
    return;
  }

  mistakes.forEach((m) => {
    const card = document.createElement("div");
    card.className = "mistake-card";
    const hasOther = typeof m.other_pred === "number";
    const otherBadge = hasOther
      ? `<div class="mistake-card__other ${m.both_wrong ? "is-shared" : "is-fixed"} mono">${otherShortLabel} ${m.other_pred} · ${m.both_wrong ? "miss" : "ok"}</div>`
      : "";
    card.innerHTML = `
      <img src="data:image/png;base64,${m.png}" alt="MNIST #${m.index}" />
      <div class="mistake-card__meta mono">
        <div>#${m.index}</div>
        <div><strong>P:${m.pred}</strong> (${(m.conf * 100).toFixed(0)}%) · T:${m.true}</div>
        ${otherBadge}
      </div>
    `;
    gridEl.appendChild(card);
  });
}

function renderConfusionMatrixAndMistakes(filterActual, filterPred) {
  if (!atlasData) return;
  activeCmFilter = { actual: filterActual, pred: filterPred };

  const filterLabelEl = document.getElementById("cm-active-filter");
  filterLabelEl.textContent =
    filterActual !== null
      ? `Filter: actual ${filterActual} → pred ${filterPred}`
      : "Filter: all pairs";

  const baseData = atlasData.baseline || null;
  if (baseData && baseData.diff_summary) {
    const ds = baseData.diff_summary;
    document.getElementById("pill-both").textContent = `Both wrong (${ds.both_wrong})`;
    document.getElementById("pill-unique").textContent =
      `Model-specific (${ds.only_baseline_wrong} base / ${ds.only_hardened_wrong} hard)`;
  }

  const filterList = (list) =>
    list.filter((m) => {
      if (filterActual !== null && m.true !== filterActual) return false;
      if (filterPred !== null && m.pred !== filterPred) return false;
      if (activeDiffMode === "both" && !m.both_wrong) return false;
      if (activeDiffMode === "unique" && m.both_wrong) return false;
      return true;
    });

  // Render Hardened Column (Right)
  document.getElementById("hard-atlas-stats").textContent =
    `Accuracy ${atlasData.test_acc.toFixed(2)}% · ECE ${atlasData.test_ece.toFixed(4)} · ${atlasData.mistakes.length} mistakes`;
  const hardCmEl = document.getElementById("hard-cm-container");
  hardCmEl.innerHTML = buildConfusionTableHtml(
    atlasData.confusion_matrix,
    "rgba(71, 168, 255, 0.14)",
    "#47a8ff",
    filterActual,
    filterPred
  );
  const hardFiltered = filterList(atlasData.mistakes);
  document.getElementById("hard-mistake-count").textContent = `${hardFiltered.length} shown`;
  document.getElementById("hard-mistake-title").textContent =
    filterActual !== null
      ? `Hardened: actual ${filterActual} → pred ${filterPred}`
      : "Highest-confidence hardened mistakes";
  renderMistakeCards(document.getElementById("hard-mistake-grid"), hardFiltered, "Base");

  // Render Baseline Column (Left)
  const baseCmEl = document.getElementById("base-cm-container");
  if (baseData) {
    document.getElementById("base-atlas-stats").textContent =
      `Accuracy ${baseData.test_acc.toFixed(2)}% · ECE ${baseData.test_ece.toFixed(4)} · ${baseData.mistakes.length} mistakes`;
    baseCmEl.innerHTML = buildConfusionTableHtml(
      baseData.confusion_matrix,
      "rgba(217, 155, 38, 0.15)",
      "#d99b26",
      filterActual,
      filterPred
    );
    const baseFiltered = filterList(baseData.mistakes);
    document.getElementById("base-mistake-count").textContent = `${baseFiltered.length} shown`;
    document.getElementById("base-mistake-title").textContent =
      filterActual !== null
        ? `Baseline: actual ${filterActual} → pred ${filterPred}`
        : "Highest-confidence baseline mistakes";
    renderMistakeCards(document.getElementById("base-mistake-grid"), baseFiltered, "Hard");
  } else {
    document.getElementById("base-atlas-stats").textContent =
      "Re-run calibrate_and_umap.py to include baseline mistakes";
    baseCmEl.innerHTML = '<div class="empty-note mono">Baseline data not in test_atlas.json</div>';
  }

  // Bind synchronized cell click handlers across BOTH matrices
  [baseCmEl, hardCmEl].forEach((container) => {
    container.querySelectorAll(".cm-cell").forEach((cell) => {
      cell.addEventListener("click", () => {
        const r = Number(cell.dataset.r);
        const c = Number(cell.dataset.c);
        if (r === c || (activeCmFilter.actual === r && activeCmFilter.pred === c)) {
          renderConfusionMatrixAndMistakes(null, null);
        } else {
          renderConfusionMatrixAndMistakes(r, c);
        }
      });
    });
  });
}

document.getElementById("cm-reset-btn").addEventListener("click", () => {
  activeDiffMode = "all";
  document.querySelectorAll(".atlas-pill").forEach((p) => {
    p.classList.toggle("is-active", p.dataset.diff === "all");
  });
  renderConfusionMatrixAndMistakes(null, null);
});

document.querySelectorAll(".atlas-pill").forEach((pill) => {
  pill.addEventListener("click", () => {
    activeDiffMode = pill.dataset.diff || "all";
    document.querySelectorAll(".atlas-pill").forEach((p) => {
      p.classList.toggle("is-active", p === pill);
    });
    renderConfusionMatrixAndMistakes(activeCmFilter.actual, activeCmFilter.pred);
  });
});

// ---------------------------------------------------------------------------
// 8. Pointer Events, Distortion Controls & 1-Click Challenge Presets
// ---------------------------------------------------------------------------
function getCanvasPoint(e) {
  const rect = drawCanvas.getBoundingClientRect();
  return {
    x: ((e.clientX - rect.left) / rect.width) * drawCanvas.width,
    y: ((e.clientY - rect.top) / rect.height) * drawCanvas.height,
  };
}

function strokeLine(a, b, erase = false) {
  drawCtx.strokeStyle = erase ? "#000000" : "#ffffff";
  drawCtx.lineWidth = erase ? Number(brushSlider.value) * 1.35 : Number(brushSlider.value);
  drawCtx.lineCap = "round";
  drawCtx.lineJoin = "round";
  drawCtx.beginPath();
  drawCtx.moveTo(a.x, a.y);
  drawCtx.lineTo(b.x, b.y);
  drawCtx.stroke();
}

drawCanvas.addEventListener("contextmenu", (e) => {
  e.preventDefault();
});

drawCanvas.addEventListener("pointerdown", (e) => {
  if (e.button !== 0 && e.button !== 2) return;
  const eraseMode = e.button === 2;
  if (eraseMode) e.preventDefault();

  stopAutoPlay();
  drawCanvas.setPointerCapture(e.pointerId);
  isDrawing = true;
  isErasing = eraseMode;
  lastPt = getCanvasPoint(e);

  if (eraseMode) {
    eraserPt = lastPt;
    if (!hasInk) {
      drawBoundingBoxes(segmentedDigits);
      return;
    }
  } else {
    eraserPt = null;
    hasInk = true;
    canvasHintEl.classList.add("is-hidden");
  }

  strokeLine(lastPt, { x: lastPt.x + 0.01, y: lastPt.y + 0.01 }, eraseMode);
  if (eraseMode) drawBoundingBoxes(segmentedDigits);
  scheduleInference(false);
});

drawCanvas.addEventListener("pointermove", (e) => {
  if (!isDrawing) return;
  if (e.buttons === 0) {
    endStroke();
    return;
  }
  const pt = getCanvasPoint(e);
  if (isErasing) {
    eraserPt = pt;
    if (hasInk) {
      strokeLine(lastPt, pt, true);
      scheduleInference(false);
    }
    drawBoundingBoxes(segmentedDigits);
  } else {
    strokeLine(lastPt, pt, false);
    scheduleInference(false);
  }
  lastPt = pt;
});

function endStroke() {
  if (!isDrawing) return;
  const wasErasing = isErasing;
  isDrawing = false;
  isErasing = false;
  eraserPt = null;
  lastPt = null;
  if (wasErasing) {
    drawBoundingBoxes(segmentedDigits);
  }
  if (hasInk) {
    scheduleInference(true);
  }
}

drawCanvas.addEventListener("pointerup", endStroke);
drawCanvas.addEventListener("pointercancel", endStroke);

document.getElementById("clear-btn").addEventListener("click", clearAll);
brushSlider.addEventListener("input", () => {
  brushValueEl.textContent = `${brushSlider.value}px`;
});

const distortSliders = [
  ["distort-rot", "distort-rot-val", (v) => `${v}°`],
  ["distort-sx", "distort-sx-val", (v) => `${v}px`],
  ["distort-sy", "distort-sy-val", (v) => `${v}px`],
  ["distort-morph", "distort-morph-val", (v) => Number(v).toFixed(1)],
  ["distort-noise", "distort-noise-val", (v) => Number(v).toFixed(2)],
];

distortSliders.forEach(([id, valId, fmt]) => {
  const el = document.getElementById(id);
  const valEl = document.getElementById(valId);
  el.addEventListener("input", () => {
    valEl.textContent = fmt(el.value);
    scheduleInference(false);
  });
  el.addEventListener("change", () => scheduleInference(true));
});

document.getElementById("reset-distort-btn").addEventListener("click", () => {
  distortSliders.forEach(([id, valId, fmt]) => {
    const el = document.getElementById(id);
    el.value = "0";
    document.getElementById(valId).textContent = fmt("0");
  });
  scheduleInference(true);
});

function drawPreset(name) {
  clearAll();
  hasInk = true;
  canvasHintEl.classList.add("is-hidden");

  drawCtx.save();
  drawCtx.strokeStyle = "#ffffff";
  drawCtx.fillStyle = "#ffffff";
  drawCtx.lineCap = "round";
  drawCtx.lineJoin = "round";
  drawCtx.lineWidth = 15;

  if (name === "num2026") {
    drawCtx.lineWidth = 11;
    // '2'
    drawCtx.beginPath();
    drawCtx.moveTo(40, 102);
    drawCtx.quadraticCurveTo(64, 66, 90, 96);
    drawCtx.quadraticCurveTo(96, 122, 42, 182);
    drawCtx.lineTo(96, 182);
    drawCtx.stroke();
    // '0'
    drawCtx.beginPath();
    drawCtx.ellipse(162, 134, 28, 48, 0, 0, Math.PI * 2);
    drawCtx.stroke();
    // '2'
    drawCtx.beginPath();
    drawCtx.moveTo(232, 102);
    drawCtx.quadraticCurveTo(256, 66, 282, 96);
    drawCtx.quadraticCurveTo(288, 122, 234, 182);
    drawCtx.lineTo(288, 182);
    drawCtx.stroke();
    // '6'
    drawCtx.beginPath();
    drawCtx.moveTo(382, 84);
    drawCtx.quadraticCurveTo(334, 102, 336, 158);
    drawCtx.arc(362, 158, 26, Math.PI, Math.PI * 3);
    drawCtx.stroke();
  } else if (name === "tilted7") {
    drawCtx.translate(220, 138);
    drawCtx.rotate((-26 * Math.PI) / 180);
    drawCtx.translate(-220, -138);
    drawCtx.beginPath();
    drawCtx.moveTo(164, 72);
    drawCtx.lineTo(274, 72);
    drawCtx.lineTo(204, 212);
    drawCtx.stroke();
  } else if (name === "offcenter6") {
    drawCtx.lineWidth = 13;
    drawCtx.beginPath();
    drawCtx.moveTo(96, 36);
    drawCtx.quadraticCurveTo(46, 68, 52, 122);
    drawCtx.arc(76, 120, 24, Math.PI, Math.PI * 3);
    drawCtx.stroke();
  } else if (name === "twostroke5") {
    // Intentionally lifted pen between top cap and lower body (tests x-overlap merging!)
    drawCtx.lineWidth = 14;
    drawCtx.beginPath();
    drawCtx.moveTo(186, 66);
    drawCtx.lineTo(268, 66);
    drawCtx.stroke();
    drawCtx.beginPath();
    drawCtx.moveTo(186, 92);
    drawCtx.lineTo(182, 134);
    drawCtx.quadraticCurveTo(266, 126, 264, 174);
    drawCtx.quadraticCurveTo(258, 214, 184, 206);
    drawCtx.stroke();
  } else if (name === "smiley") {
    drawCtx.lineWidth = 12;
    drawCtx.beginPath();
    drawCtx.arc(186, 108, 7, 0, Math.PI * 2);
    drawCtx.fill();
    drawCtx.beginPath();
    drawCtx.arc(254, 108, 7, 0, Math.PI * 2);
    drawCtx.fill();
    drawCtx.beginPath();
    drawCtx.arc(220, 140, 48, 0.18 * Math.PI, 0.82 * Math.PI);
    drawCtx.stroke();
    drawCtx.beginPath();
    drawCtx.arc(220, 138, 86, 0, Math.PI * 2);
    drawCtx.stroke();
  } else if (name === "letterA") {
    drawCtx.lineWidth = 15;
    drawCtx.beginPath();
    drawCtx.moveTo(156, 214);
    drawCtx.lineTo(220, 62);
    drawCtx.lineTo(284, 214);
    drawCtx.moveTo(180, 160);
    drawCtx.lineTo(260, 160);
    drawCtx.stroke();
  }

  drawCtx.restore();
  activeDigitIdx = 0;
  scheduleInference(true);
}

document.querySelectorAll("[data-preset]").forEach((btn) => {
  btn.addEventListener("click", () => drawPreset(btn.getAttribute("data-preset")));
});

if (xrayPlayBtn) {
  xrayPlayBtn.addEventListener("click", () => {
    if (autoPlayTimer) {
      stopAutoPlay();
      return;
    }
    if (!lastBatchResult || lastBatchResult.processed.length <= 1) return;
    xrayPlayBtn.innerHTML = PAUSE_ICON_HTML;
    xrayPlayBtn.classList.add("btn--primary");
    autoPlayTimer = setInterval(() => {
      if (!lastBatchResult || lastBatchResult.processed.length <= 1) {
        stopAutoPlay();
        return;
      }
      const nextIdx = (activeDigitIdx + 1) % lastBatchResult.processed.length;
      selectActiveDigit(nextIdx, true);
    }, 1350);
  });
}

// Neural network simulator full screen toggle (native Fullscreen API + CSS viewport fallback)
if (nnGraphWrap && nnFullscreenBtn && nnGraph) {
  let cssFallbackFullscreen = false;

  const isNnFullscreen = () =>
    document.fullscreenElement === nnGraphWrap || cssFallbackFullscreen;

  const syncNnFullscreenState = () => {
    const active = isNnFullscreen();
    nnGraphWrap.classList.toggle("is-fullscreen", cssFallbackFullscreen);
    document.body.classList.toggle("nn-fullscreen-open", active);
    nnFullscreenBtn.innerHTML = active ? COLLAPSE_NN_ICON_HTML : EXPAND_NN_ICON_HTML;
    nnFullscreenBtn.setAttribute(
      "aria-label",
      active ? "Exit full screen neural network view" : "Open full screen neural network view"
    );
    nnGraph.setExpanded(active);

    if (lenisInstance) {
      if (active) {
        lenisInstance.stop();
      } else if (!document.body.classList.contains("intro-active")) {
        lenisInstance.start();
      }
    }
  };

  const enterNnFullscreen = async () => {
    if (typeof nnGraphWrap.requestFullscreen === "function") {
      try {
        await nnGraphWrap.requestFullscreen();
        cssFallbackFullscreen = false;
        syncNnFullscreenState();
        return;
      } catch {
        // Fallback to CSS fixed full-viewport mode when native fullscreen is blocked
      }
    }
    cssFallbackFullscreen = true;
    syncNnFullscreenState();
  };

  const exitNnFullscreen = async () => {
    if (document.fullscreenElement === nnGraphWrap && typeof document.exitFullscreen === "function") {
      try {
        await document.exitFullscreen();
      } catch {
        // Handled below
      }
    }
    cssFallbackFullscreen = false;
    syncNnFullscreenState();
  };

  nnFullscreenBtn.addEventListener("click", () => {
    if (isNnFullscreen()) {
      exitNnFullscreen();
    } else {
      enterNnFullscreen();
    }
  });

  document.addEventListener("fullscreenchange", () => {
    if (document.fullscreenElement !== nnGraphWrap && cssFallbackFullscreen) {
      return;
    }
    syncNnFullscreenState();
  });

  window.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && cssFallbackFullscreen) {
      exitNnFullscreen();
    }
  });
}

// ---------------------------------------------------------------------------
// 9. Boot
// ---------------------------------------------------------------------------
clearAll();
initSmoothScrollAndAnimations();
loadModelsAndAtlas();

if (window.DigitScopeIntro) {
  window.DigitScopeIntro.runIntro({ onReveal: playHeroReveal });
  document.getElementById("replay-intro-btn")?.addEventListener("click", () => {
    if (lenisInstance) lenisInstance.stop();
    window.DigitScopeIntro.runIntro({
      onReveal: () => {
        if (lenisInstance) lenisInstance.start();
        if (typeof ScrollTrigger !== "undefined") ScrollTrigger.refresh();
      },
    });
  });
} else {
  document.body.classList.remove("intro-active");
  playHeroReveal();
}
