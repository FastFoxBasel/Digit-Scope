/* FeatureScope — Unified Glass-Box CNN Studio (Digits · MNIST & Fashion · Apparel)
 * Multi-item x-overlap preprocessing, Live Model Duel (Baseline vs Hardened / Weighted Cascade),
 * Distortion Sliders, Layer X-Ray, 28x28 Batched Occlusion, Clickable Mechanistic Neuron Inspector,
 * Live 10,000-Sample Parametric UMAP Radar, and Synchronized Dual 10x10 Error Atlas.
 */

const PRE = window.DigitScopePreprocess;
const XRAY = window.DigitScopeXRay || null;
const MNIST_MEAN = PRE ? PRE.MNIST_MEAN : 0.1307;
const MNIST_STD = PRE ? PRE.MNIST_STD : 0.3081;
const NORM_BLACK = (0.0 - MNIST_MEAN) / MNIST_STD; // -0.4242129 (true erased ink in MNIST-normalized space)

const PLAY_ICON_HTML =
  '<svg class="icon" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polygon points="6 4 20 12 6 20 6 4" /></svg><span>Play all</span>';
const PAUSE_ICON_HTML =
  '<svg class="icon" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="6" y="4" width="4" height="16" /><rect x="14" y="4" width="4" height="16" /></svg><span>Pause</span>';
const EXPAND_NN_ICON_HTML =
  '<svg class="icon" width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="15 3 21 3 21 9" /><polyline points="9 21 3 21 3 15" /><line x1="21" y1="3" x2="14" y2="10" /><line x1="3" y1="21" x2="10" y2="14" /></svg><span>Full screen</span>';
const COLLAPSE_NN_ICON_HTML =
  '<svg class="icon" width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="4 14 10 14 10 20" /><polyline points="20 10 14 10 14 4" /><line x1="14" y1="10" x2="21" y2="3" /><line x1="3" y1="21" x2="10" y2="14" /></svg><span>Exit</span><kbd class="kbd">Esc</kbd>';

const CLASS_COLORS = [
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

const FASHION_CLASS_NAMES = [
  "T-shirt/top",
  "Trouser",
  "Pullover",
  "Dress",
  "Coat",
  "Sandal",
  "Shirt",
  "Sneaker",
  "Bag",
  "Ankle boot",
];
const FASHION_SHORT_NAMES = ["Tee", "Trs", "Pul", "Drs", "Cot", "Snd", "Shr", "Snk", "Bag", "Bot"];
const FASHION_FOCUS_IDS = [0, 4, 6];

const DIGITS_ARCH_CONFIG = XRAY ? XRAY.DEFAULT_DIGITS_ARCH : null;
if (DIGITS_ARCH_CONFIG && Array.isArray(DIGITS_ARCH_CONFIG.layers)) {
  for (let l = 1; l <= 4; l++) {
    if (DIGITS_ARCH_CONFIG.layers[l]) {
      DIGITS_ARCH_CONFIG.layers[l].fixedColor = [161, 161, 166];
    }
  }
}

const FASHION_BASE_ARCH_CONFIG = {
  mode: "fashion",
  stage: "base",
  modelName: "Fashion Base Large CNN",
  itemWord: "Garment",
  showUmapCallout: true,
  umapCalloutText: "↳ UMAP",
  hasTextOutputLabels: true,
  layers: [
    {
      key: "input",
      title: "Input",
      compactSub: "28×28",
      expandedSub: "28×28 · minimized",
      count: 784,
      isInput: true,
    },
    {
      key: "conv1",
      title: "Block1",
      compactSub: "32@28×28",
      expandedSub: "all 32 @ 28×28",
      count: 32,
      fixedColor: [161, 161, 166],
      labelPrefix: "Block1 ch",
      spatialText: "28×28",
    },
    {
      key: "conv2",
      title: "Block2",
      compactSub: "64@14×14",
      expandedSub: "all 64 @ 14×14",
      count: 64,
      fixedColor: [161, 161, 166],
      labelPrefix: "Block2 ch",
      spatialText: "14×14",
    },
    {
      key: "conv3",
      title: "Block3",
      compactSub: "128@7×7",
      expandedSub: "all 128 @ 7×7",
      count: 128,
      fixedColor: [161, 161, 166],
      labelPrefix: "Block3 ch",
      spatialText: "7×7",
    },
    {
      key: "fc1",
      title: "FC1 emb",
      compactSub: "256-dim",
      expandedSub: "all 256 dims",
      count: 256,
      fixedColor: [161, 161, 166],
      labelPrefix: "FC1 emb",
      spatialText: "256-dim",
    },
    {
      key: "output",
      title: "Output",
      compactSub: "10 garments",
      expandedSub: "10 garments",
      count: 10,
      outputLabels: FASHION_CLASS_NAMES,
      outputFullLabels: FASHION_CLASS_NAMES.map((n) => `Output ${n}`),
    },
  ],
};

const FASHION_SPEC_ARCH_CONFIG = {
  mode: "fashion",
  stage: "specialist",
  modelName: "Weighted Cascade Specialist",
  itemWord: "Garment",
  showUmapCallout: false,
  hasTextOutputLabels: true,
  layers: [
    {
      key: "input",
      title: "Input",
      compactSub: "28×28",
      expandedSub: "28×28 · minimized",
      count: 784,
      isInput: true,
    },
    {
      key: "conv1",
      title: "Spec B1",
      compactSub: "32@28×28",
      expandedSub: "all 32 @ 28×28",
      count: 32,
      fixedColor: [161, 161, 166],
      labelPrefix: "Spec B1 ch",
      spatialText: "28×28",
    },
    {
      key: "conv2",
      title: "Spec B2",
      compactSub: "64@14×14",
      expandedSub: "all 64 @ 14×14",
      count: 64,
      fixedColor: [161, 161, 166],
      labelPrefix: "Spec B2 ch",
      spatialText: "14×14",
    },
    {
      key: "conv3",
      title: "Spec B3",
      compactSub: "128@7×7",
      expandedSub: "all 128 @ 7×7",
      count: 128,
      fixedColor: [161, 161, 166],
      labelPrefix: "Spec B3 ch",
      spatialText: "7×7",
    },
    {
      key: "fc1",
      title: "Spec FC1",
      compactSub: "256-dim",
      expandedSub: "all 256 dims",
      count: 256,
      fixedColor: [161, 161, 166],
      labelPrefix: "Spec FC1",
      spatialText: "256-dim",
    },
    {
      key: "output",
      title: "Focus (3)",
      compactSub: "3 classes",
      expandedSub: "3 focus classes",
      count: 3,
      outputLabels: ["T-shirt/top", "Coat", "Shirt"],
      outputFullLabels: ["Specialist T-shirt/top", "Specialist Coat", "Specialist Shirt"],
    },
  ],
};

const MODE_CONFIGS = {
  digits: {
    id: "digits",
    datasetName: "MNIST",
    datasetShort: "MNIST",
    itemSingular: "digit",
    itemPlural: "digits",
    itemCap: "Digit",
    classNames: ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"],
    shortNames: ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"],
    urls: {
      baseline: "./models/baseline.onnx?v=fs1",
      hardened: "./models/hardened_glassbox.onnx?v=fs1",
      atlas: "./models/test_atlas.json?v=fs1",
      neuronAtlas: "./models/neuron_atlas.json?v=fs1",
      neuronSprites: "./models/neuron_sprites.png?v=fs1",
    },
    normalizeInput: true,
    eraseValue: NORM_BLACK,
    baseModelName: "BaselineCNN",
    hardModelName: "HardenedCNN",
    baseLegend: "Baseline",
    hardLegend: "Hardened",
    layerNames: ["Input", "Conv1", "Conv2+P", "Conv3+P", "FC1", "Output"],
    layerSizes: [14, 24, 24, 48, 64, 10],
    conv1Size: 28,
    conv2Size: 14,
    conv3Size: 14,
    fc1SpatialSize: 7,
    defaultAccText: "98.81% / 98.44%",
    hero: {
      title: "Inspect every layer of a CNN in the browser",
      subHtml:
        'Draw a single digit, a multi-digit number like <code>2026</code>, or switch to Fashion-MNIST to compare <code>BaselineCNN</code> and <code>HardenedCNN</code> live in WebAssembly with feature maps, <code>28×28</code> occlusion, and 10,000-sample UMAP maps.',
      accLabel: "MNIST test accuracy",
      accMeta: "Baseline vs. Hardened",
      extraLabel: "Freehand benchmark",
      extraVal: "41.2% → 85.2%",
      extraMeta: "300 real-world samples",
      atlasMeta: "Parametric UMAP",
    },
    lab: {
      descHtml:
        'Strokes pass through 1998 MNIST center-of-mass framing and horizontal overlap merging (keeping two-stroke <code>4</code>, <code>5</code>, and <code>7</code> intact) before scoring both ONNX models locally.',
      meta: "6 layers · 14 ONNX outputs",
      canvasTitle: "Multi-digit canvas",
      canvasHint: "Draw a digit or number · right-click to erase",
      presetsLabel: "Challenge presets",
      decodedBaseLbl: "Baseline sequence",
      decodedHardLbl: "Hardened sequence",
      probTitle: "Class probabilities (0–9)",
      xraySub:
        "Trace how each segmented digit decomposes into edge, curve, and loop activations across all six HardenedCNN layers. Focus the X-ray; arrows/WASD move up/down within a layer and left/right to the strongest activation.",
      emptyStripHtml:
        'Draw digits or choose <code>2026</code> to compare every digit pipeline',
      decomp: [
        ["Conv1 edges", "24 @ 28×28"],
        ["Conv2 + pool", "24 @ 14×14"],
        ["Conv3 + pool", "48 @ 7×7"],
      ],
      convGrids: [
        ["Conv1 top-8 edge maps", "24 ch · 28×28"],
        ["Conv2 top-8 pooled maps", "24 ch · 14×14"],
        ["Conv3 top-8 loop maps", "48 ch · 14×14"],
      ],
      umapTitle: "10,000-digit UMAP projection",
      atlasTitle: "10,000-digit error atlas",
      atlasDescHtml:
        'Compare every mistake made by <code>BaselineCNN</code> and <code>HardenedCNN</code> on the same MNIST test set. Click any off-diagonal cell on either matrix to filter both galleries together.',
      baseAtlasTitle: "BaselineCNN mistakes",
      hardAtlasTitle: "HardenedCNN mistakes",
    },
  },
  fashion: {
    id: "fashion",
    datasetName: "Fashion-MNIST",
    datasetShort: "FMNIST",
    itemSingular: "garment",
    itemPlural: "garments",
    itemCap: "Garment",
    classNames: FASHION_CLASS_NAMES,
    shortNames: FASHION_SHORT_NAMES,
    focusClassIds: FASHION_FOCUS_IDS,
    urls: {
      baseline: "./models/fashion_baseline.onnx?v=fs1",
      hardened: "./models/fashion_glassbox.onnx?v=fs1",
      atlas: "./models/fashion_test_atlas.json?v=fs4",
      neuronAtlas: "./models/fashion_neuron_atlas.json?v=fs1",
      neuronSprites: "./models/fashion_neuron_sprites.png?v=fs1",
    },
    normalizeInput: false, // RAW [0.0, 1.0] float32 — NO mean/std normalization!
    eraseValue: 0.0,
    baseModelName: "BaseLineFashionCNN",
    hardModelName: "Hardened Fashion Cascade",
    baseLegend: "BaseLineFashionCNN",
    hardLegend: "Fashion Cascade",
    layerNames: ["Input", "Block1", "Block2", "Block3", "FC1", "Output"],
    layerSizes: [14, 32, 64, 128, 256, 10],
    conv1Size: 28,
    conv2Size: 14,
    conv3Size: 7,
    fc1SpatialSize: 3,
    defaultAccText: "84.32% / 93.11%",
    hero: {
      title: "Inspect Fashion-MNIST CNNs & cascade routing live",
      subHtml:
        'Sample real Fashion-MNIST garments or sketch silhouettes to compare <code>BaseLineFashionCNN</code> (TinyVGG) against the <code>Hardened Fashion Cascade</code> (Large CNN + Weighted Specialist for T-shirt/top, Coat, and Shirt) locally in WASM.',
      accLabel: "Fashion-MNIST accuracy",
      accMeta: "TinyVGG vs. Weighted Cascade",
      extraLabel: "Cascade specialist gate",
      extraVal: "T-shirt · Coat · Shirt",
      extraMeta: "Weighted 3-class specialist",
      atlasMeta: "256-d Parametric UMAP",
    },
    lab: {
      descHtml:
        'Garments are framed to raw <code>[0, 1]</code> <code>28×28</code> grayscale (no MNIST mean/std scaling) and scored by both TinyVGG and the 2-stage Weighted Cascade in WebAssembly.',
      meta: "6 layers · 21 ONNX outputs",
      canvasTitle: "Multi-garment canvas",
      canvasHint: "Sketch a garment or sample real Fashion-MNIST · right-click to erase",
      presetsLabel: "Fashion samples & sketches",
      decodedBaseLbl: "TinyVGG prediction",
      decodedHardLbl: "Cascade prediction",
      probTitle: "Garment probabilities (10 classes)",
      xraySub:
        "Inspect all 490 neurons across Block1–FC1–Output of the Base Large CNN, or toggle to the Weighted Specialist triggered on T-shirt/top, Coat, and Shirt. Focus the X-ray; arrows/WASD move up/down within a layer and left/right to the strongest activation.",
      emptyStripHtml:
        'Sample a real Fashion-MNIST garment or choose <code>Outfit (3 items)</code> to trace every pipeline',
      decomp: [
        ["Block1 edges", "32 @ 28×28"],
        ["Block2 textures", "64 @ 14×14"],
        ["Block3 parts", "128 @ 7×7"],
      ],
      convGrids: [
        ["Block1 top-8 edge maps", "32 ch · 28×28"],
        ["Block2 top-8 texture maps", "64 ch · 14×14"],
        ["Block3 top-8 part maps", "128 ch · 7×7"],
      ],
      umapTitle: "10,000-garment UMAP projection",
      atlasTitle: "10,000-garment error atlas",
      atlasDescHtml:
        'Compare mistakes made by <code>BaseLineFashionCNN</code> and <code>Hardened Fashion Cascade</code> on the 10k Fashion-MNIST test set. Click any off-diagonal cell to inspect confusing garment pairs.',
      baseAtlasTitle: "BaseLineFashionCNN mistakes",
      hardAtlasTitle: "Hardened Fashion Cascade mistakes",
    },
  },
};

function createModeState() {
  return {
    loaded: false,
    loadingPromise: null,
    baseSession: null,
    hardSession: null,
    atlasData: null,
    neuronAtlas: null,
    neuronSpritesImg: null,
    umapStaticCanvas: null,
    umapStaticSize: null,
    sampleCursor: 0,
  };
}

const modeStore = {
  digits: createModeState(),
  fashion: createModeState(),
};

let activeMode = "digits";
let fashionStage = "base"; // "base" | "specialist"

function cfg() {
  return MODE_CONFIGS[activeMode];
}

function store() {
  return modeStore[activeMode];
}

function getActiveArchConfig() {
  if (activeMode === "digits") return DIGITS_ARCH_CONFIG;
  return fashionStage === "specialist" ? FASHION_SPEC_ARCH_CONFIG : FASHION_BASE_ARCH_CONFIG;
}

function getClassName(idx, mode = activeMode) {
  const c = MODE_CONFIGS[mode];
  const st = modeStore[mode];
  const names = (st.atlasData && st.atlasData.class_names) || c.classNames;
  return names[idx] !== undefined ? names[idx] : String(idx);
}

function getShortName(idx, mode = activeMode) {
  const c = MODE_CONFIGS[mode];
  const st = modeStore[mode];
  const names = (st.atlasData && st.atlasData.short_names) || c.shortNames;
  return names[idx] !== undefined ? names[idx] : String(idx);
}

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
    labelEl: row.querySelector(".prob-row__digit"),
    baseFill: row.querySelector(".prob-fill--base"),
    hardFill: row.querySelector(".prob-fill--hard"),
    pct: row.querySelector(".prob-row__pct"),
  });
}

function refreshProbRowLabels() {
  const isFashion = activeMode === "fashion";
  probListEl.classList.toggle("is-fashion", isFashion);
  for (let d = 0; d < 10; d++) {
    const name = getClassName(d);
    probRows[d].labelEl.textContent = name;
    probRows[d].labelEl.title = name;
  }
}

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
const nnInspectorEl = document.getElementById("nn-inspector");
const nnInsCloseBtn = document.getElementById("nn-ins-close");
let currentNeuronSelection = null;

const nnGraph =
  XRAY && nnGraphCanvas
    ? new XRAY.NetworkGraphView(nnGraphCanvas, {
        onSelect: (sel) => {
          currentNeuronSelection = sel;
          renderNeuronInspector(sel);
        },
      })
    : null;

const umapLegendEl = document.getElementById("umap-legend");
function buildUmapLegend() {
  if (!umapLegendEl) return;
  umapLegendEl.innerHTML = "";
  CLASS_COLORS.forEach((col, d) => {
    const chip = document.createElement("span");
    chip.className = "umap-chip";
    chip.title = getClassName(d);
    chip.innerHTML = `<i style="background:${col}"></i>${getClassName(d)}`;
    umapLegendEl.appendChild(chip);
  });
  const errChip = document.createElement("span");
  errChip.className = "umap-chip";
  errChip.innerHTML = `<i style="background:#e5484d"></i>Mistakes`;
  umapLegendEl.appendChild(errChip);
}
buildUmapLegend();

// ---------------------------------------------------------------------------
// 3. ONNX Sessions & Test Atlas Loading (Per-Mode, Fashion Lazy-Loaded)
// ---------------------------------------------------------------------------
let isInferring = false;
let pendingInference = false;
let pendingOcclusion = false;
let ortConfigured = false;

const statusPillEl = document.getElementById("model-status");
const statusTextEl = document.getElementById("model-status-text");

function updateStatusIndicator() {
  const st = store();
  const c = cfg();
  statusPillEl.classList.remove("is-ready", "is-error");

  if (window.location.protocol === "file:") {
    statusPillEl.classList.add("is-error");
    statusTextEl.textContent = "Serve via http.server";
    return;
  }

  if (st.loadingPromise && !st.loaded) {
    statusTextEl.textContent =
      activeMode === "fashion" ? "Loading Fashion models…" : "Loading models…";
    return;
  }

  if (st.baseSession && st.hardSession) {
    statusPillEl.classList.add("is-ready");
    statusTextEl.textContent = `${c.datasetShort} ready · WASM`;
  } else if (st.baseSession) {
    statusPillEl.classList.add("is-ready");
    statusTextEl.textContent = `${c.datasetShort} baseline ready`;
  } else {
    statusPillEl.classList.add("is-error");
    statusTextEl.textContent = `${c.datasetShort} load failed`;
  }
}

async function ensureModeLoaded(mode) {
  const st = modeStore[mode];
  if (st.loaded) return st;
  if (st.loadingPromise) return st.loadingPromise;

  if (window.location.protocol === "file:") {
    if (activeMode === mode) updateStatusIndicator();
    return st;
  }

  if (!ortConfigured && typeof ort !== "undefined") {
    ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
    ort.env.wasm.numThreads = 1;
    ortConfigured = true;
  }

  const c = MODE_CONFIGS[mode];

  st.loadingPromise = (async () => {
    if (activeMode === mode) updateStatusIndicator();

    try {
      st.baseSession = await ort.InferenceSession.create(c.urls.baseline, {
        executionProviders: ["wasm"],
      });
    } catch (err) {
      console.error(`Failed to load ${c.urls.baseline}:`, err);
    }

    try {
      const res = await fetch(c.urls.hardened, { method: "HEAD" });
      if (res.ok) {
        st.hardSession = await ort.InferenceSession.create(c.urls.hardened, {
          executionProviders: ["wasm"],
        });
      }
    } catch (err) {
      console.error(`Failed to load ${c.urls.hardened}:`, err);
    }

    try {
      const atlasRes = await fetch(c.urls.atlas);
      if (atlasRes.ok) {
        st.atlasData = await atlasRes.json();
        if (activeMode === mode) {
          syncHeroMetricsForMode();
          buildUmapLegend();
          refreshProbRowLabels();
          prerenderUmapAtlas(mode);
          renderUmapPoints([], 0);
          renderConfusionMatrixAndMistakes(null, null);
        }
      }
    } catch (err) {
      console.error(`Failed to load ${c.urls.atlas}:`, err);
    }

    // Load mechanistic neuron atlas + sprite sheet (non-blocking for inference)
    try {
      const nRes = await fetch(c.urls.neuronAtlas);
      if (nRes.ok) {
        st.neuronAtlas = await nRes.json();
        const spriteImg = new Image();
        spriteImg.onload = () => {
          st.neuronSpritesImg = spriteImg;
          if (activeMode === mode && currentNeuronSelection) {
            renderNeuronInspector(currentNeuronSelection);
          }
        };
        spriteImg.src = c.urls.neuronSprites;
        if (activeMode === mode && currentNeuronSelection) {
          renderNeuronInspector(currentNeuronSelection);
        }
      }
    } catch (err) {
      console.error(`Failed to load ${c.urls.neuronAtlas}:`, err);
    }

    st.loaded = true;
    st.loadingPromise = null;
    if (activeMode === mode) {
      updateStatusIndicator();
      if (hasInk) {
        scheduleInference(true);
      } else {
        document.getElementById("hard-conf").textContent = st.hardSession
          ? "Confidence: —"
          : "Waiting for model";
      }
    }
    return st;
  })();

  return st.loadingPromise;
}

// ---------------------------------------------------------------------------
// 4. Math & Distortion Helpers (Mode-Aware Normalization!)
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

function applyDistortions28x28(img01, normalizeInput = cfg().normalizeInput) {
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

  // CRITICAL: Digits uses MNIST (x - 0.1307)/0.3081; Fashion uses RAW [0.0, 1.0]!
  const norm = new Float32Array(28 * 28);
  if (normalizeInput) {
    for (let i = 0; i < 28 * 28; i++) {
      norm[i] = (cur[i] - MNIST_MEAN) / MNIST_STD;
    }
  } else {
    for (let i = 0; i < 28 * 28; i++) {
      norm[i] = cur[i];
    }
  }
  return { img01: cur, norm };
}

// ---------------------------------------------------------------------------
// 5. Canvas Drawing, Multi-Item Segmentation & Inference Loop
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
const sampleMetaEl = document.getElementById("sample-meta");

let isDrawing = false;
let isErasing = false;
let eraserPt = null;
let hasInk = false;
let lastPt = null;
let segmentedItems = [];
let activeItemIdx = 0;
let lastBatchResult = null;
let autoPlayTimer = null;

const xrayPillsEl = document.getElementById("xray-digit-pills");
const xrayFlowStripEl = document.getElementById("xray-all-digits-strip");
const xrayPlayBtn = document.getElementById("xray-play-btn");
const decompInputCanvas = document.getElementById("decomp-input");
const decompConv1Canvas = document.getElementById("decomp-conv1");
const decompConv2Canvas = document.getElementById("decomp-conv2");
const decompConv3Canvas = document.getElementById("decomp-conv3");
const fashionStageControlsEl = document.getElementById("fashion-stage-controls");
const xrayCascadeStatusEl = document.getElementById("xray-cascade-status");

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
  segmentedItems = [];
  activeItemIdx = 0;
  lastBatchResult = null;
  canvasHintEl.classList.remove("is-hidden");
  segCountEl.textContent = `0 ${cfg().itemPlural}`;
  segStripEl.innerHTML = '<span class="empty-note mono">Draw above to segment</span>';
  if (sampleMetaEl) sampleMetaEl.textContent = "";
  resetReadouts();
}

function resetReadouts() {
  const c = cfg();
  const st = store();
  const isFashion = activeMode === "fashion";

  const decBaseEl = document.getElementById("decoded-base");
  const decHardEl = document.getElementById("decoded-hard");
  decBaseEl.textContent = "—";
  decHardEl.textContent = "—";
  decBaseEl.classList.toggle("is-fashion-text", isFashion);
  decHardEl.classList.toggle("is-fashion-text", isFashion);

  const baseDigitEl = document.getElementById("base-digit");
  const hardDigitEl = document.getElementById("hard-digit");
  baseDigitEl.textContent = "—";
  hardDigitEl.textContent = "—";
  baseDigitEl.classList.toggle("is-word", isFashion);
  hardDigitEl.classList.toggle("is-word", isFashion);

  document.getElementById("base-conf").textContent = "Confidence: —";
  document.getElementById("base-entropy").textContent = "Entropy: —";
  document.getElementById("base-ms").textContent = "— ms";
  document.getElementById("hard-conf").textContent = st.hardSession
    ? "Confidence: —"
    : "Waiting for model";
  document.getElementById("hard-ms").textContent = "— ms";

  const cascadeRow = document.getElementById("hard-cascade-row");
  if (cascadeRow) cascadeRow.hidden = true;
  const cascadeDetail = document.getElementById("hard-cascade-detail");
  if (cascadeDetail) cascadeDetail.textContent = "";

  document.getElementById("latency-readout").textContent = "— ms";
  document.getElementById("occlusion-ms").textContent = "49× map";
  document.getElementById("umap-coords").textContent = "—";
  document.getElementById("xray-status").textContent = `Active ${c.itemSingular} #1`;

  if (xrayCascadeStatusEl) {
    xrayCascadeStatusEl.classList.remove("is-routed");
    xrayCascadeStatusEl.textContent = "Gate: idle";
  }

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
  ].forEach((cv) => {
    if (cv) cv.getContext("2d").clearRect(0, 0, cv.width, cv.height);
  });
  if (xrayPillsEl) xrayPillsEl.innerHTML = "";
  if (xrayFlowStripEl) {
    xrayFlowStripEl.innerHTML = `<span class="empty-note mono">${c.lab.emptyStripHtml}</span>`;
  }
  if (nnGraph) nnGraph.setState(null);
  if (currentNeuronSelection) renderNeuronInspector(currentNeuronSelection);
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
    const isSel = idx === activeItemIdx;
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
  const c = cfg();
  segCountEl.textContent = `${segments.length} ${segments.length === 1 ? c.itemSingular : c.itemPlural}`;
  segStripEl.innerHTML = "";
  if (segments.length === 0) {
    segStripEl.innerHTML = '<span class="empty-note mono">No strokes detected</span>';
    return;
  }

  segments.forEach((seg, idx) => {
    const tile = document.createElement("button");
    tile.type = "button";
    tile.className = `seg-tile${idx === activeItemIdx ? " is-selected" : ""}`;
    const cv = document.createElement("canvas");
    cv.width = 28;
    cv.height = 28;
    const cCtx = cv.getContext("2d");
    const src = idx === activeItemIdx && activeDistortedImg01 ? activeDistortedImg01 : seg.image28x28;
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
    tile.appendChild(cv);
    tile.appendChild(lbl);
    tile.addEventListener("click", () => {
      stopAutoPlay();
      selectActiveItem(idx, true);
    });
    segStripEl.appendChild(tile);
  });
}

function renderFeatureMaps(canvases, flatData, spatialSize, batchIdx) {
  if (!flatData) return;
  const plane = spatialSize * spatialSize;
  const baseOffset = batchIdx * 8 * plane;
  const palette = XRAY ? XRAY.FILTER_PALETTE : null;

  for (let ch = 0; ch < 8; ch++) {
    const { canvas, ctx } = canvases[ch];
    if (canvas.width !== spatialSize || canvas.height !== spatialSize) {
      canvas.width = spatialSize;
      canvas.height = spatialSize;
    }
    const start = baseOffset + ch * plane;
    let maxVal = 1e-5;
    for (let i = 0; i < plane; i++) {
      const v = flatData[start + i];
      if (v > maxVal) maxVal = v;
    }
    const img = ctx.createImageData(spatialSize, spatialSize);
    const col = palette ? palette[ch] : [56, 189, 248];
    for (let i = 0; i < plane; i++) {
      const t = Math.max(0, Math.min(1, flatData[start + i] / maxVal));
      const glow = t > 0.78 ? (t - 0.78) / 0.22 : 0;
      img.data[i * 4] = Math.round(15 + col[0] * t * 0.88 + (255 - col[0]) * glow * 0.5);
      img.data[i * 4 + 1] = Math.round(15 + col[1] * t * 0.88 + (255 - col[1]) * glow * 0.5);
      img.data[i * 4 + 2] = Math.round(16 + col[2] * t * 0.88 + (255 - col[2]) * glow * 0.5);
      img.data[i * 4 + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
  }
}

function renderAllItemsFlowStrip(batch) {
  if (!xrayPillsEl || !xrayFlowStripEl) return;
  const N = batch.processed.length;
  const c = cfg();
  const st = store();

  xrayPillsEl.innerHTML = "";
  xrayFlowStripEl.innerHTML = "";

  for (let i = 0; i < N; i++) {
    const hardProbs = batch.hardProbsAll ? batch.hardProbsAll[i] : null;
    const baseProbs = batch.baseProbsAll ? batch.baseProbsAll[i] : null;
    const probs = hardProbs || baseProbs;
    const predIdx = probs ? argmax(probs) : -1;
    const confPct = probs && predIdx >= 0 ? Math.round(probs[predIdx] * 100) : 0;
    const labelTxt = predIdx >= 0 ? getClassName(predIdx) : "?";
    const fullTxt = labelTxt;

    // 1. Pill button
    const pill = document.createElement("button");
    pill.type = "button";
    pill.className = `xray-digit-pill${i === activeItemIdx ? " is-active" : ""}`;
    pill.title = fullTxt;
    pill.textContent = `#${i + 1} → ${fullTxt} (${confPct}%)`;
    pill.addEventListener("click", () => {
      stopAutoPlay();
      selectActiveItem(i, true);
    });
    xrayPillsEl.appendChild(pill);

    // 2. Mini 3-stage pipeline card: Input -> Stage1 -> Stage3
    const card = document.createElement("button");
    card.type = "button";
    card.className = `digit-flow-card${i === activeItemIdx ? " is-active" : ""}`;

    const head = document.createElement("div");
    head.className = "digit-flow-card__head mono";
    head.innerHTML = `<span>${c.itemCap} #${i + 1}</span><span class="digit-flow-card__pred">${labelTxt} · ${confPct}%</span>`;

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
      XRAY.renderColoredDecomposition(c1, batch.processed[i].img01, batch.conv1All, c.conv1Size, i);
      XRAY.renderColoredDecomposition(
        c2,
        batch.processed[i].img01,
        batch.conv3All || batch.conv2All,
        batch.conv3All ? c.conv3Size : c.conv2Size,
        i
      );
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
      selectActiveItem(i, true);
    });
    xrayFlowStripEl.appendChild(card);
  }
}

function pushNetworkGraphState(batch) {
  if (!XRAY || !nnGraph || !batch || batch.processed.length === 0) return;

  const c = cfg();
  const st = store();
  const idx = activeItemIdx;
  const N = batch.processed.length;
  const activeImg = batch.processed[idx].img01;
  const hardProbsActive = batch.hardProbsAll ? batch.hardProbsAll[idx] : null;
  const baseProbsActive = batch.baseProbsAll ? batch.baseProbsAll[idx] : new Float32Array(10);

  const isFashionSpec = activeMode === "fashion" && fashionStage === "specialist";
  const c1Count = c.layerSizes[1];
  const c2Count = c.layerSizes[2];
  const c3Count = c.layerSizes[3];
  const fc1Count = c.layerSizes[4];

  if (isFashionSpec) {
    const specProbs = batch.specialistProbsAll
      ? batch.specialistProbsAll.subarray(idx * 3, idx * 3 + 3)
      : new Float32Array(3);
    const specWinLocal = argmax(specProbs);
    const specWinClass = FASHION_FOCUS_IDS[specWinLocal] ?? 0;
    const specPredLabel = getClassName(specWinClass);

    const conv1Energy = XRAY.normalizeVector(batch.specConv1EnergyAll, idx * c1Count, c1Count);
    const conv2Energy = XRAY.normalizeVector(batch.specConv2EnergyAll, idx * c2Count, c2Count);
    const conv3Energy = XRAY.normalizeVector(batch.specConv3EnergyAll, idx * c3Count, c3Count);
    const embedding = XRAY.normalizeVector(batch.specEmbeddingAll, idx * fc1Count, fc1Count);
    const rawEmbedding = batch.specEmbeddingAll
      ? batch.specEmbeddingAll.subarray(idx * fc1Count, (idx + 1) * fc1Count)
      : null;

    nnGraph.setState({
      img01: activeImg,
      conv1Energy,
      conv2Energy,
      conv3Energy,
      embedding,
      rawEmbedding,
      conv1Maps: null,
      conv2Maps: null,
      conv3Maps: null,
      fc1Spatial: null,
      probs: specProbs,
      isSpecialistView: true,
      cascadeRouted: batch.cascadeRoutedAll ? batch.cascadeRoutedAll[idx] >= 0.5 : false,
      digitIdx: idx,
      totalDigits: N,
      predLabel: specPredLabel,
    });
  } else {
    const activeProbs = hardProbsActive || baseProbsActive;
    const predLabel = getClassName(argmax(activeProbs));

    const conv1Energy = XRAY.normalizeVector(batch.conv1EnergyAll, idx * c1Count, c1Count);
    const conv2Energy = XRAY.normalizeVector(batch.conv2EnergyAll, idx * c2Count, c2Count);
    const conv3Energy = XRAY.normalizeVector(batch.conv3EnergyAll, idx * c3Count, c3Count);
    const embedding = XRAY.normalizeVector(batch.embeddingAll, idx * fc1Count, fc1Count);
    const rawEmbedding = batch.embeddingAll
      ? batch.embeddingAll.subarray(idx * fc1Count, (idx + 1) * fc1Count)
      : null;

    const c1Plane = c.conv1Size * c.conv1Size;
    const c2Plane = c.conv2Size * c.conv2Size;
    const c3Plane = c.conv3Size * c.conv3Size;
    const fc1Plane = c.fc1SpatialSize * c.fc1SpatialSize;

    const conv1Maps = batch.conv1MapsAll
      ? batch.conv1MapsAll.subarray(idx * c1Count * c1Plane, (idx + 1) * c1Count * c1Plane)
      : null;
    const conv2Maps = batch.conv2MapsAll
      ? batch.conv2MapsAll.subarray(idx * c2Count * c2Plane, (idx + 1) * c2Count * c2Plane)
      : null;
    const conv3Maps = batch.conv3MapsAll
      ? batch.conv3MapsAll.subarray(idx * c3Count * c3Plane, (idx + 1) * c3Count * c3Plane)
      : null;
    const fc1Spatial = batch.fc1SpatialAll
      ? batch.fc1SpatialAll.subarray(idx * fc1Count * fc1Plane, (idx + 1) * fc1Count * fc1Plane)
      : null;

    nnGraph.setState({
      img01: activeImg,
      conv1Energy,
      conv2Energy,
      conv3Energy,
      embedding,
      rawEmbedding,
      conv1Maps,
      conv2Maps,
      conv3Maps,
      fc1Spatial,
      probs: activeProbs,
      isSpecialistView: false,
      cascadeRouted: batch.cascadeRoutedAll ? batch.cascadeRoutedAll[idx] >= 0.5 : false,
      digitIdx: idx,
      totalDigits: N,
      predLabel,
    });
  }

  if (currentNeuronSelection) renderNeuronInspector(currentNeuronSelection);
}

function updateActiveItemViews(batch, runOccNow = false) {
  const N = batch.processed.length;
  if (N === 0) return;
  if (activeItemIdx >= N) activeItemIdx = N - 1;

  const c = cfg();
  const st = store();
  const isFashion = activeMode === "fashion";

  drawBoundingBoxes(segmentedItems);
  renderSegmentedStrip(segmentedItems, batch.processed[activeItemIdx].img01);
  renderAllItemsFlowStrip(batch);

  const baseProbsActive = batch.baseProbsAll ? batch.baseProbsAll[activeItemIdx] : new Float32Array(10);
  const hardProbsActive = batch.hardProbsAll ? batch.hardProbsAll[activeItemIdx] : null;

  if (batch.baseProbsAll) {
    const bTop = argmax(baseProbsActive);
    const baseDigitEl = document.getElementById("base-digit");
    baseDigitEl.classList.toggle("is-word", isFashion);
    baseDigitEl.textContent = getClassName(bTop);
    document.getElementById("base-conf").textContent = `Confidence: ${(baseProbsActive[bTop] * 100).toFixed(1)}%`;
    document.getElementById("base-entropy").textContent = `Entropy: ${shannonEntropy(baseProbsActive).toFixed(2)}`;
  }

  let activeWinClass = argmax(baseProbsActive);
  let activeWinProb = baseProbsActive[activeWinClass];

  const cascadeRow = document.getElementById("hard-cascade-row");
  const cascadeDetail = document.getElementById("hard-cascade-detail");

  if (hardProbsActive) {
    const hTop = argmax(hardProbsActive);
    activeWinClass = hTop;
    activeWinProb = hardProbsActive[hTop];

    const hardDigitEl = document.getElementById("hard-digit");
    hardDigitEl.classList.toggle("is-word", isFashion);
    hardDigitEl.textContent = getClassName(hTop);
    document.getElementById("hard-conf").textContent =
      `Calibrated: ${(hardProbsActive[hTop] * 100).toFixed(1)}%`;

    // Fashion Cascade Specialist Active badge & base vs specialist probability comparison
    const routed =
      isFashion &&
      batch.cascadeRoutedAll &&
      batch.cascadeRoutedAll[activeItemIdx] >= 0.5;
    if (cascadeRow && cascadeDetail) {
      if (routed && batch.fashionBaseProbsAll && batch.specialistProbsAll) {
        const bSlice = batch.fashionBaseProbsAll.subarray(activeItemIdx * 10, activeItemIdx * 10 + 10);
        const sSlice = batch.specialistProbsAll.subarray(activeItemIdx * 3, activeItemIdx * 3 + 3);
        const bLargeTop = argmax(bSlice);
        const sLocalTop = argmax(sSlice);
        const sClass = FASHION_FOCUS_IDS[sLocalTop] ?? 0;
        cascadeRow.hidden = false;
        cascadeDetail.textContent =
          `Base: ${getClassName(bLargeTop)} ${(bSlice[bLargeTop] * 100).toFixed(0)}% → Specialist: ${getClassName(sClass)} ${(sSlice[sLocalTop] * 100).toFixed(0)}%`;
      } else {
        cascadeRow.hidden = true;
        cascadeDetail.textContent = "";
      }
    }

    if (xrayCascadeStatusEl && isFashion) {
      xrayCascadeStatusEl.classList.toggle("is-routed", Boolean(routed));
      xrayCascadeStatusEl.textContent = routed
        ? "Specialist Active (T-shirt/top · Coat · Shirt)"
        : "Direct Base (non-focus)";
    }

    renderFeatureMaps(conv1Canvases, batch.conv1All, c.conv1Size, activeItemIdx);
    renderFeatureMaps(conv2Canvases, batch.conv2All, c.conv2Size, activeItemIdx);
    if (batch.conv3All) {
      renderFeatureMaps(conv3Canvases, batch.conv3All, c.conv3Size, activeItemIdx);
    }
  } else if (cascadeRow) {
    cascadeRow.hidden = true;
  }

  // Dual 10-class probability bars (GPU-composited scaleX)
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

  // Decomposition strip & 6-layer interactive neural network graph
  const activeImg = batch.processed[activeItemIdx].img01;
  const activeProbs = hardProbsActive || baseProbsActive;
  const predLabel = getClassName(argmax(activeProbs));
  document.getElementById("xray-status").textContent =
    `Active ${c.itemSingular} #${activeItemIdx + 1}/${N} → ${predLabel}`;

  if (XRAY) {
    if (decompInputCanvas) XRAY.renderGrayDigit(decompInputCanvas, activeImg);
    if (decompConv1Canvas) {
      XRAY.renderColoredDecomposition(decompConv1Canvas, activeImg, batch.conv1All, c.conv1Size, activeItemIdx);
    }
    if (decompConv2Canvas) {
      XRAY.renderColoredDecomposition(decompConv2Canvas, activeImg, batch.conv2All, c.conv2Size, activeItemIdx);
    }
    if (decompConv3Canvas) {
      XRAY.renderColoredDecomposition(
        decompConv3Canvas,
        activeImg,
        batch.conv3All || batch.conv2All,
        batch.conv3All ? c.conv3Size : c.conv2Size,
        activeItemIdx
      );
    }
    pushNetworkGraphState(batch);
  }

  // Multi-item UMAP radar pins + active halo
  if (batch.umapXYAll) {
    const points = [];
    for (let i = 0; i < N; i++) {
      const pArr = batch.hardProbsAll[i];
      points.push({
        x: batch.umapXYAll[i * 2],
        y: batch.umapXYAll[i * 2 + 1],
        label: getClassName(argmax(pArr)),
        idx: i,
      });
    }
    const curPt = points[activeItemIdx];
    document.getElementById("umap-coords").textContent = `#${activeItemIdx + 1}: (${curPt.x.toFixed(2)}, ${curPt.y.toFixed(2)})`;
    renderUmapPoints(points, activeItemIdx);
  }

  if (runOccNow) {
    runBatchedOcclusion(
      batch.processed[activeItemIdx].img01,
      batch.processed[activeItemIdx].norm,
      activeWinClass,
      activeWinProb,
      activeMode
    );
  }
}

function selectActiveItem(idx, withOcclusion = true) {
  if (!lastBatchResult || idx < 0 || idx >= lastBatchResult.processed.length) return;
  activeItemIdx = idx;
  updateActiveItemViews(lastBatchResult, withOcclusion);
}

async function runBatchedOcclusion(img01, normTensor, targetClass, baseWinProb, modeAtStart) {
  const st = modeStore[modeAtStart];
  const c = MODE_CONFIGS[modeAtStart];
  const activeSession = st.hardSession || st.baseSession;
  if (!activeSession) return;

  const GRID = 7;
  const PATCH = 4;
  const N = GRID * GRID; // 49 patches
  const batch = new Float32Array(N * 784);
  const eraseVal = c.eraseValue; // NORM_BLACK (-0.4242) in Digits, 0.0 in Fashion!

  for (let p = 0; p < N; p++) {
    const gy = Math.floor(p / GRID);
    const gx = p % GRID;
    const offset = p * 784;
    batch.set(normTensor, offset);
    for (let py = gy * PATCH; py < (gy + 1) * PATCH; py++) {
      for (let px = gx * PATCH; px < (gx + 1) * PATCH; px++) {
        batch[offset + py * 28 + px] = eraseVal;
      }
    }
  }

  const t0 = performance.now();
  const input = new ort.Tensor("float32", batch, [N, 1, 28, 28]);
  const outputs = st.hardSession
    ? await activeSession.run({ [activeSession.inputNames[0]]: input }, ["calibrated_probs"])
    : await activeSession.run({ [activeSession.inputNames[0]]: input });
  const ms = performance.now() - t0;

  // Discard stale occlusion result if the user switched modes mid-flight
  if (activeMode !== modeAtStart) return;

  document.getElementById("occlusion-ms").textContent = `${ms.toFixed(1)} ms (49×)`;

  const probsData = st.hardSession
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

  // Bilinearly upsample 7x7 -> 28x28 and mask onto the drawn item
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
    const weight = 0.25 + 0.75 * ink;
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
  const modeAtStart = activeMode;
  const st = modeStore[modeAtStart];
  const c = MODE_CONFIGS[modeAtStart];

  if (!hasInk || (!st.baseSession && !st.hardSession)) return;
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

    segmentedItems = PRE.segmentAndPreprocess(gray, drawCanvas.height, drawCanvas.width, {
      autoInvert: false,
    });

    if (segmentedItems.length === 0) {
      lastBatchResult = null;
      hasInk = false;
      canvasHintEl.classList.remove("is-hidden");
      overlayCtx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);
      drawEraserRing();
      renderSegmentedStrip([], null);
      resetReadouts();
      return;
    }

    if (activeItemIdx >= segmentedItems.length) {
      activeItemIdx = segmentedItems.length - 1;
    }

    // Apply live distortion sliders + mode-specific normalization (MNIST z-score vs Fashion raw [0,1])
    const processed = segmentedItems.map((seg) =>
      applyDistortions28x28(seg.image28x28, c.normalizeInput)
    );
    const N = processed.length;
    const batchData = new Float32Array(N * 784);
    for (let i = 0; i < N; i++) {
      batchData.set(processed[i].norm, i * 784);
    }

    const inputTensor = new ort.Tensor("float32", batchData, [N, 1, 28, 28]);

    let baseProbsAll = null;
    let hardProbsAll = null;
    let umapXYAll = null;
    let conv1All = null;
    let conv2All = null;
    let conv3All = null;
    let conv1EnergyAll = null;
    let conv2EnergyAll = null;
    let conv3EnergyAll = null;
    let embeddingAll = null;
    let conv1MapsAll = null;
    let conv2MapsAll = null;
    let conv3MapsAll = null;
    let fc1SpatialAll = null;
    // Fashion cascade extras (present on fashion_glassbox.onnx)
    let fashionBaseProbsAll = null;
    let specialistProbsAll = null;
    let cascadeRoutedAll = null;
    let specConv1EnergyAll = null;
    let specConv2EnergyAll = null;
    let specConv3EnergyAll = null;
    let specEmbeddingAll = null;
    let totalMs = 0;

    const isFashion = modeAtStart === "fashion";

    // 1. Run Baseline model across all N items
    if (st.baseSession) {
      const t0 = performance.now();
      const baseOut = await st.baseSession.run({ [st.baseSession.inputNames[0]]: inputTensor });
      const bMs = performance.now() - t0;
      totalMs += bMs;

      if (activeMode !== modeAtStart) return;

      const logits = baseOut[st.baseSession.outputNames[0]].data;
      baseProbsAll = [];
      const baseTokens = [];
      for (let i = 0; i < N; i++) {
        const p = softmax(logits, i * 10, 10);
        baseProbsAll.push(p);
        const top = argmax(p);
        baseTokens.push(isFashion ? getClassName(top, modeAtStart) : String(top));
      }
      const decBaseEl = document.getElementById("decoded-base");
      decBaseEl.classList.toggle("is-fashion-text", isFashion);
      decBaseEl.textContent = isFashion ? baseTokens.join(" · ") : baseTokens.join("");
      document.getElementById("base-ms").textContent = `${bMs.toFixed(1)} ms`;
    }

    // 2. Run Hardened / Fashion Cascade GlassBox ONNX across all N items
    if (st.hardSession) {
      const t0 = performance.now();
      const hOut = await st.hardSession.run({ [st.hardSession.inputNames[0]]: inputTensor });
      const hMs = performance.now() - t0;
      totalMs += hMs;

      if (activeMode !== modeAtStart) return;

      const calProbs = hOut.calibrated_probs.data;
      umapXYAll = hOut.umap_xy.data;
      conv1All = hOut.conv1_top8.data;
      conv2All = hOut.conv2_top8.data;
      conv3All = hOut.conv3_top8 ? hOut.conv3_top8.data : null;
      conv1EnergyAll = hOut.conv1_energy ? hOut.conv1_energy.data : null;
      conv2EnergyAll = hOut.conv2_energy ? hOut.conv2_energy.data : null;
      conv3EnergyAll = hOut.conv3_energy ? hOut.conv3_energy.data : null;
      embeddingAll = hOut.embedding ? hOut.embedding.data : null;
      conv1MapsAll = hOut.conv1_maps ? hOut.conv1_maps.data : null;
      conv2MapsAll = hOut.conv2_maps ? hOut.conv2_maps.data : null;
      conv3MapsAll = hOut.conv3_maps ? hOut.conv3_maps.data : null;
      fc1SpatialAll = hOut.fc1_spatial ? hOut.fc1_spatial.data : null;

      // Fashion-only cascade outputs
      fashionBaseProbsAll = hOut.base_probs ? hOut.base_probs.data : null;
      specialistProbsAll = hOut.specialist_probs ? hOut.specialist_probs.data : null;
      cascadeRoutedAll = hOut.cascade_routed ? hOut.cascade_routed.data : null;
      specConv1EnergyAll = hOut.spec_conv1_energy ? hOut.spec_conv1_energy.data : null;
      specConv2EnergyAll = hOut.spec_conv2_energy ? hOut.spec_conv2_energy.data : null;
      specConv3EnergyAll = hOut.spec_conv3_energy ? hOut.spec_conv3_energy.data : null;
      specEmbeddingAll = hOut.spec_embedding ? hOut.spec_embedding.data : null;

      hardProbsAll = [];
      const hardTokens = [];
      for (let i = 0; i < N; i++) {
        const slice = calProbs.subarray(i * 10, i * 10 + 10);
        hardProbsAll.push(slice);
        const top = argmax(slice);
        hardTokens.push(isFashion ? getClassName(top, modeAtStart) : String(top));
      }

      const decHardEl = document.getElementById("decoded-hard");
      decHardEl.classList.toggle("is-fashion-text", isFashion);
      decHardEl.textContent = isFashion ? hardTokens.join(" · ") : hardTokens.join("");
      document.getElementById("hard-ms").textContent = `${hMs.toFixed(1)} ms`;
    }

    document.getElementById("latency-readout").textContent = `${totalMs.toFixed(2)} ms`;
    document.getElementById("hero-latency").textContent = `${totalMs.toFixed(1)} ms`;

    lastBatchResult = {
      mode: modeAtStart,
      processed,
      baseProbsAll,
      hardProbsAll,
      umapXYAll,
      conv1All,
      conv2All,
      conv3All,
      conv1EnergyAll,
      conv2EnergyAll,
      conv3EnergyAll,
      embeddingAll,
      conv1MapsAll,
      conv2MapsAll,
      conv3MapsAll,
      fc1SpatialAll,
      fashionBaseProbsAll,
      specialistProbsAll,
      cascadeRoutedAll,
      specConv1EnergyAll,
      specConv2EnergyAll,
      specConv3EnergyAll,
      specEmbeddingAll,
    };

    updateActiveItemViews(lastBatchResult, runOccNow);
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
// 6. Live 10,000-Sample Parametric UMAP Radar Renderer
// ---------------------------------------------------------------------------
let lastUmapPoints = [];
let lastUmapActiveIdx = 0;
let umapResizeObserved = false;
let umapResizeTimer = null;

function getUmapMetrics(canvas) {
  const rect = canvas.getBoundingClientRect();
  const cssW = rect.width > 20 ? Math.round(rect.width) : 440;
  const cssH = rect.height > 20 ? Math.round(rect.height) : Math.round((cssW * 10) / 16);
  const dpr = Math.min(Math.max(window.devicePixelRatio || 1, 2), 3);
  return {
    cssW,
    cssH,
    dpr,
    pixelW: Math.round(cssW * dpr),
    pixelH: Math.round(cssH * dpr),
  };
}

function ensureUmapResizeObserver(canvas) {
  if (umapResizeObserved || typeof ResizeObserver === "undefined" || !canvas) return;
  umapResizeObserved = true;
  let prevW = Math.round(canvas.getBoundingClientRect().width);
  let prevH = Math.round(canvas.getBoundingClientRect().height);
  const ro = new ResizeObserver((entries) => {
    const cr = entries[0] && entries[0].contentRect;
    const nw = cr ? Math.round(cr.width) : Math.round(canvas.getBoundingClientRect().width);
    const nh = cr ? Math.round(cr.height) : Math.round(canvas.getBoundingClientRect().height);
    if (nw === prevW && nh === prevH) return;
    prevW = nw;
    prevH = nh;
    if (umapResizeTimer) clearTimeout(umapResizeTimer);
    umapResizeTimer = setTimeout(() => {
      renderUmapPoints(lastUmapPoints, lastUmapActiveIdx);
    }, 80);
  });
  ro.observe(canvas);
}

function mapUmapToCanvas(x, y, width, height, atlasData) {
  const b = atlasData.bounds;
  const pad = 22;
  const nx = (x - b.xmin) / Math.max(1e-4, b.xmax - b.xmin);
  const ny = (y - b.ymin) / Math.max(1e-4, b.ymax - b.ymin);
  const clamped = nx < -0.05 || nx > 1.05 || ny < -0.05 || ny > 1.05;
  const cx = pad + Math.max(0, Math.min(1, nx)) * (width - pad * 2);
  const cy = height - pad - Math.max(0, Math.min(1, ny)) * (height - pad * 2);
  return { cx, cy, clamped };
}

function prerenderUmapAtlas(mode = activeMode) {
  const st = modeStore[mode];
  const atlasData = st.atlasData;
  if (!atlasData) return;
  const mainCanvas = document.getElementById("umap-canvas");
  if (!mainCanvas) return;
  const { cssW, cssH, dpr, pixelW, pixelH } = getUmapMetrics(mainCanvas);
  const staticCanvas = document.createElement("canvas");
  staticCanvas.width = pixelW;
  staticCanvas.height = pixelH;
  const ctx = staticCanvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

  ctx.fillStyle = "#0f0f10";
  ctx.fillRect(0, 0, cssW, cssH);

  // Subtle muted coordinate grid
  ctx.strokeStyle = "rgba(237, 237, 237, 0.045)";
  ctx.lineWidth = 1;
  for (let gx = 1; gx < 6; gx++) {
    const xPos = Math.round((cssW / 6) * gx) + 0.5;
    ctx.beginPath();
    ctx.moveTo(xPos, 0);
    ctx.lineTo(xPos, cssH);
    ctx.stroke();
  }
  for (let gy = 1; gy < 4; gy++) {
    const yPos = Math.round((cssH / 4) * gy) + 0.5;
    ctx.beginPath();
    ctx.moveTo(0, yPos);
    ctx.lineTo(cssW, yPos);
    ctx.stroke();
  }

  const sumsX = new Float64Array(10);
  const sumsY = new Float64Array(10);
  const counts = new Int32Array(10);

  // Draw correct test points first
  for (let i = 0; i < atlasData.count; i++) {
    const t = atlasData.true[i];
    const p = atlasData.pred[i];
    const { cx, cy } = mapUmapToCanvas(
      atlasData.x[i],
      atlasData.y[i],
      cssW,
      cssH,
      atlasData
    );
    sumsX[t] += cx;
    sumsY[t] += cy;
    counts[t]++;
    if (t === p) {
      ctx.fillStyle = CLASS_COLORS[t] + "66";
      ctx.fillRect(cx - 0.9, cy - 0.9, 1.8, 1.8);
    }
  }

  // Highlight test mistakes on top in toned semantic red
  ctx.fillStyle = "#e5484d";
  for (let i = 0; i < atlasData.count; i++) {
    if (atlasData.true[i] !== atlasData.pred[i]) {
      const { cx, cy } = mapUmapToCanvas(
        atlasData.x[i],
        atlasData.y[i],
        cssW,
        cssH,
        atlasData
      );
      ctx.beginPath();
      ctx.arc(cx, cy, 1.9, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  // Crisp class centroid labels ("0..9" or full garment names)
  const isFashion = mode === "fashion";
  ctx.font = `${isFashion ? "500 10px" : "600 11.5px"} "IBM Plex Mono", monospace`;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  for (let d = 0; d < 10; d++) {
    if (counts[d] === 0) continue;
    const mx = sumsX[d] / counts[d];
    const my = sumsY[d] / counts[d];
    const label = getClassName(d, mode);
    ctx.fillStyle = "rgba(15, 15, 16, 0.88)";
    ctx.strokeStyle = CLASS_COLORS[d] + "88";
    ctx.lineWidth = 1;
    if (isFashion) {
      const bw = Math.max(28, Math.ceil(ctx.measureText(label).width) + 10);
      const bh = 16;
      ctx.fillRect(mx - bw / 2, my - bh / 2, bw, bh);
      ctx.strokeRect(mx - bw / 2 + 0.5, my - bh / 2 + 0.5, bw - 1, bh - 1);
    } else {
      ctx.beginPath();
      ctx.arc(mx, my, 10, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    }
    ctx.fillStyle = "#ededed";
    ctx.fillText(label, mx, my + 0.5);
  }

  st.umapStaticCanvas = staticCanvas;
  st.umapStaticSize = { pixelW, pixelH, cssW, cssH, dpr };
}

function renderUmapPoints(points, activeIdx) {
  lastUmapPoints = points || [];
  lastUmapActiveIdx = activeIdx || 0;

  const canvas = document.getElementById("umap-canvas");
  if (!canvas) return;
  ensureUmapResizeObserver(canvas);

  const ctx = canvas.getContext("2d");
  const st = store();
  const atlasData = st.atlasData;
  const { cssW, cssH, dpr, pixelW, pixelH } = getUmapMetrics(canvas);

  if (canvas.width !== pixelW || canvas.height !== pixelH) {
    canvas.width = pixelW;
    canvas.height = pixelH;
  }

  if (
    atlasData &&
    (!st.umapStaticCanvas ||
      !st.umapStaticSize ||
      st.umapStaticSize.pixelW !== pixelW ||
      st.umapStaticSize.pixelH !== pixelH)
  ) {
    prerenderUmapAtlas(activeMode);
  }

  if (st.umapStaticCanvas) {
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.drawImage(st.umapStaticCanvas, 0, 0, canvas.width, canvas.height);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  } else {
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = "#0f0f10";
    ctx.fillRect(0, 0, cssW, cssH);
    ctx.fillStyle = "#85858b";
    ctx.font = '12px "IBM Plex Mono", monospace';
    ctx.textAlign = "center";
    ctx.fillText(
      st.loadingPromise ? "Loading 10k UMAP atlas…" : "10k UMAP atlas unavailable",
      cssW / 2,
      cssH / 2
    );
    return;
  }

  if (!points || points.length === 0 || !atlasData) return;

  const mapped = points.map((pt) => ({
    ...pt,
    ...mapUmapToCanvas(pt.x, pt.y, cssW, cssH, atlasData),
  }));

  ctx.save();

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

  const drawOrder = mapped
    .map((m, i) => ({ m, i }))
    .sort((a, b) => (a.i === activeIdx ? 1 : b.i === activeIdx ? -1 : a.i - b.i));

  drawOrder.forEach(({ m, i }) => {
    const isAct = i === activeIdx;
    const r = isAct ? 11 : 6;

    ctx.beginPath();
    ctx.arc(m.cx, m.cy, r, 0, Math.PI * 2);
    ctx.fillStyle = isAct ? "rgba(71, 168, 255, 0.28)" : "rgba(71, 168, 255, 0.16)";
    ctx.fill();

    ctx.beginPath();
    ctx.arc(m.cx, m.cy, isAct ? 7 : 4.2, 0, Math.PI * 2);
    ctx.strokeStyle = isAct ? "#ededed" : "rgba(237, 237, 237, 0.7)";
    ctx.lineWidth = isAct ? 2 : 1.2;
    ctx.stroke();

    ctx.beginPath();
    ctx.arc(m.cx, m.cy, isAct ? 3 : 2, 0, Math.PI * 2);
    ctx.fillStyle = "#47a8ff";
    ctx.fill();

    ctx.font = `${isAct ? "600" : "500"} ${isAct ? 10 : 9}px "IBM Plex Mono", monospace`;
    ctx.fillStyle = isAct ? "#ededed" : "#a1a1a6";
    ctx.textAlign = "center";
    ctx.fillText(`#${i + 1}:${m.label}`, m.cx, Math.max(12, m.cy - (isAct ? 14 : 9)));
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

  const isFashion = activeMode === "fashion";
  let html = `<table class="cm-table${isFashion ? " is-fashion" : ""} mono"><thead><tr><th>T\\P</th>`;
  for (let c = 0; c < 10; c++) {
    html += `<th title="${getClassName(c)}">${getShortName(c)}</th>`;
  }
  html += "</tr></thead><tbody>";

  for (let r = 0; r < 10; r++) {
    html += `<tr><th title="${getClassName(r)}">${getShortName(r)}</th>`;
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
      const cellTitle = `Actual ${getClassName(r)} → Pred ${getClassName(c)}: ${val}`;
      html += `<td class="cm-cell${isSelected ? " is-active" : ""}" data-r="${r}" data-c="${c}" title="${cellTitle}" style="background:${bg};color:${color}">${val}</td>`;
    }
    html += "</tr>";
  }
  html += "</tbody></table>";
  return html;
}

function renderMistakeCards(gridEl, mistakes, otherShortLabel, pngMap = null) {
  const c = cfg();
  gridEl.innerHTML = "";
  if (mistakes.length === 0) {
    gridEl.innerHTML =
      '<div class="empty-note mono" style="grid-column:1/-1;">No mistakes match this filter</div>';
    return;
  }

  const frag = document.createDocumentFragment();
  const isFashion = activeMode === "fashion";
  mistakes.forEach((m) => {
    const card = document.createElement("div");
    card.className = "mistake-card";
    const predName = getClassName(m.pred);
    const trueName = getClassName(m.true);
    const hasOther = typeof m.other_pred === "number";
    const otherName = hasOther ? getClassName(m.other_pred) : "";
    const statusText = m.both_wrong ? "miss" : "ok";
    const otherBadge = hasOther
      ? isFashion
        ? `<div class="mistake-card__other ${m.both_wrong ? "is-shared" : "is-fixed"}">
             <div class="mistake-card__other-head mono">
               <span>${otherShortLabel}</span>
               <span>${statusText}</span>
             </div>
             <div class="mistake-card__other-val">${otherName}</div>
           </div>`
        : `<div class="mistake-card__other is-compact mono ${m.both_wrong ? "is-shared" : "is-fixed"}">
             <span>${otherShortLabel}: <strong>${otherName}</strong></span>
             <span>${statusText}</span>
           </div>`
      : "";
    const png = m.png || (pngMap && pngMap[String(m.index)]) || "";
    card.title = `${c.datasetName} #${m.index}: Pred ${predName} (${(m.conf * 100).toFixed(1)}%), Actual ${trueName}`;
    card.innerHTML = `
      <div class="mistake-card__top mono">
        <span class="mistake-card__idx">#${m.index}</span>
        <span class="mistake-card__conf">${(m.conf * 100).toFixed(0)}%</span>
      </div>
      <img loading="lazy" decoding="async" src="data:image/png;base64,${png}" alt="${c.datasetName} #${m.index}" />
      <div class="mistake-card__meta">
        <div class="mistake-card__row">
          <span class="mistake-card__k mono">Pred</span>
          <strong class="mistake-card__v">${predName}</strong>
        </div>
        <div class="mistake-card__row">
          <span class="mistake-card__k mono">True</span>
          <span class="mistake-card__v">${trueName}</span>
        </div>
      </div>
      ${otherBadge}
    `;
    frag.appendChild(card);
  });
  gridEl.appendChild(frag);
}

function renderConfusionMatrixAndMistakes(filterActual, filterPred) {
  const st = store();
  const c = cfg();
  const atlasData = st.atlasData;

  const baseCmEl = document.getElementById("base-cm-container");
  const hardCmEl = document.getElementById("hard-cm-container");

  if (!atlasData) {
    const msg = st.loadingPromise
      ? `Loading ${c.datasetName} error atlas…`
      : `${c.datasetName} atlas unavailable`;
    document.getElementById("base-atlas-stats").textContent = msg;
    document.getElementById("hard-atlas-stats").textContent = msg;
    baseCmEl.innerHTML = `<div class="empty-note mono">${msg}</div>`;
    hardCmEl.innerHTML = `<div class="empty-note mono">${msg}</div>`;
    document.getElementById("base-mistake-grid").innerHTML = "";
    document.getElementById("hard-mistake-grid").innerHTML = "";
    document.getElementById("base-mistake-count").textContent = "0 shown";
    document.getElementById("hard-mistake-count").textContent = "0 shown";
    return;
  }

  activeCmFilter = { actual: filterActual, pred: filterPred };

  const filterLabelEl = document.getElementById("cm-active-filter");
  filterLabelEl.textContent =
    filterActual !== null
      ? `Filter: actual ${getClassName(filterActual)} → pred ${getClassName(filterPred)}`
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

  // Compute total errors from confusion matrix (handles both full and capped mistake lists accurately)
  const countCmErrors = (cm) => {
    let errs = 0;
    for (let r = 0; r < 10; r++) {
      for (let col = 0; col < 10; col++) {
        if (r !== col) errs += cm[r][col];
      }
    }
    return errs;
  };

  // Render Hardened / Cascade Column (Right)
  const hardTotalErrs = countCmErrors(atlasData.confusion_matrix);
  document.getElementById("hard-atlas-stats").textContent =
    `Accuracy ${atlasData.test_acc.toFixed(2)}% · ECE ${atlasData.test_ece.toFixed(4)} · ${hardTotalErrs} mistakes`;
  hardCmEl.innerHTML = buildConfusionTableHtml(
    atlasData.confusion_matrix,
    "rgba(71, 168, 255, 0.14)",
    "#47a8ff",
    filterActual,
    filterPred
  );
  const mistakePngs = atlasData.mistake_pngs || null;
  const hardFiltered = filterList(atlasData.mistakes);
  document.getElementById("hard-mistake-count").textContent = `${hardFiltered.length} shown`;
  document.getElementById("hard-mistake-title").textContent =
    filterActual !== null
      ? `${c.hardLegend}: actual ${getClassName(filterActual)} → pred ${getClassName(filterPred)}`
      : `Highest-confidence ${c.hardLegend.toLowerCase()} mistakes`;
  renderMistakeCards(document.getElementById("hard-mistake-grid"), hardFiltered, "Base", mistakePngs);

  // Render Baseline Column (Left)
  if (baseData) {
    const baseTotalErrs = countCmErrors(baseData.confusion_matrix);
    document.getElementById("base-atlas-stats").textContent =
      `Accuracy ${baseData.test_acc.toFixed(2)}% · ECE ${baseData.test_ece.toFixed(4)} · ${baseTotalErrs} mistakes`;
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
        ? `Baseline: actual ${getClassName(filterActual)} → pred ${getClassName(filterPred)}`
        : "Highest-confidence baseline mistakes";
    renderMistakeCards(
      document.getElementById("base-mistake-grid"),
      baseFiltered,
      activeMode === "fashion" ? "Casc" : "Hard",
      mistakePngs
    );
  } else {
    document.getElementById("base-atlas-stats").textContent = "Baseline atlas data not found";
    baseCmEl.innerHTML = '<div class="empty-note mono">Baseline data unavailable</div>';
  }

  // Bind synchronized cell click handlers across BOTH matrices
  [baseCmEl, hardCmEl].forEach((container) => {
    container.querySelectorAll(".cm-cell").forEach((cell) => {
      cell.addEventListener("click", () => {
        const r = Number(cell.dataset.r);
        const col = Number(cell.dataset.c);
        if (r === col || (activeCmFilter.actual === r && activeCmFilter.pred === col)) {
          renderConfusionMatrixAndMistakes(null, null);
        } else {
          renderConfusionMatrixAndMistakes(r, col);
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
// 7b. Mode Switcher (Digits <-> Fashion) & Fashion Stage Toggle
// ---------------------------------------------------------------------------
function syncHeroMetricsForMode() {
  const c = cfg();
  const st = store();
  const atlas = st.atlasData;

  document.getElementById("hero-title").textContent = c.hero.title;
  document.getElementById("hero-sub").innerHTML = c.hero.subHtml;
  document.getElementById("hero-metric-acc-label").textContent = c.hero.accLabel;
  document.getElementById("hero-metric-acc-meta").textContent = c.hero.accMeta;
  document.getElementById("hero-metric-extra-label").textContent = c.hero.extraLabel;
  document.getElementById("hero-metric-extra-val").textContent = c.hero.extraVal;
  document.getElementById("hero-metric-extra-meta").textContent = c.hero.extraMeta;
  document.getElementById("hero-metric-atlas-meta").textContent = c.hero.atlasMeta;

  if (atlas && typeof atlas.test_acc === "number") {
    const baseAcc =
      atlas.baseline && typeof atlas.baseline.test_acc === "number"
        ? atlas.baseline.test_acc.toFixed(2)
        : activeMode === "fashion"
          ? "84.32"
          : "98.81";
    document.getElementById("hero-mnist-acc").textContent =
      `${baseAcc}% / ${atlas.test_acc.toFixed(2)}%`;
  } else {
    document.getElementById("hero-mnist-acc").textContent = c.defaultAccText;
  }
}

function syncStaticModeCopy() {
  const c = cfg();
  const isFashion = activeMode === "fashion";

  // Sync both topbar and studio mode switchers
  document.querySelectorAll(".mode-switch__btn").forEach((btn) => {
    const active = btn.dataset.mode === activeMode;
    btn.classList.toggle("is-active", active);
    btn.setAttribute("aria-pressed", String(active));
  });

  // Digits-only benchmark link: clearly labeled & hidden in Fashion mode
  const benchLink = document.getElementById("nav-benchmark-link");
  if (benchLink) {
    benchLink.hidden = isFashion;
  }

  syncHeroMetricsForMode();

  // Lab copy & presets
  document.getElementById("lab-section-desc").innerHTML = c.lab.descHtml;
  document.getElementById("lab-section-meta").textContent = c.lab.meta;
  document.getElementById("canvas-panel-title").textContent = c.lab.canvasTitle;
  document.getElementById("canvas-hint").textContent = c.lab.canvasHint;
  document.getElementById("presets-label").textContent = c.lab.presetsLabel;
  document.getElementById("presets-digits").hidden = isFashion;
  document.getElementById("presets-fashion").hidden = !isFashion;

  // Duel labels
  document.getElementById("decoded-base-lbl").textContent = c.lab.decodedBaseLbl;
  document.getElementById("decoded-hard-lbl").textContent = c.lab.decodedHardLbl;
  document.getElementById("base-model-name").textContent = c.baseModelName;
  document.getElementById("hard-model-name").textContent = c.hardModelName;
  document.getElementById("prob-title").textContent = c.lab.probTitle;
  document.getElementById("prob-legend-base").textContent = c.baseLegend;
  document.getElementById("prob-legend-hard").textContent = c.hardLegend;

  // X-ray panel labels & Fashion specialist toggle
  document.getElementById("xray-panel-sub").textContent = c.lab.xraySub;
  if (fashionStageControlsEl) fashionStageControlsEl.hidden = !isFashion;

  document.getElementById("decomp-c1-title").textContent = c.lab.decomp[0][0];
  document.getElementById("decomp-c1-sub").textContent = c.lab.decomp[0][1];
  document.getElementById("decomp-c2-title").textContent = c.lab.decomp[1][0];
  document.getElementById("decomp-c2-sub").textContent = c.lab.decomp[1][1];
  document.getElementById("decomp-c3-title").textContent = c.lab.decomp[2][0];
  document.getElementById("decomp-c3-sub").textContent = c.lab.decomp[2][1];

  document.getElementById("conv1-grid-title").textContent = c.lab.convGrids[0][0];
  document.getElementById("conv1-grid-meta").textContent = c.lab.convGrids[0][1];
  document.getElementById("conv2-grid-title").textContent = c.lab.convGrids[1][0];
  document.getElementById("conv2-grid-meta").textContent = c.lab.convGrids[1][1];
  document.getElementById("conv3-grid-title").textContent = c.lab.convGrids[2][0];
  document.getElementById("conv3-grid-meta").textContent = c.lab.convGrids[2][1];

  document.getElementById("umap-title").textContent = c.lab.umapTitle;
  document.getElementById("atlas-section-title").textContent = c.lab.atlasTitle;
  document.getElementById("atlas-section-desc").innerHTML = c.lab.atlasDescHtml;
  document.getElementById("base-atlas-title").textContent = c.lab.baseAtlasTitle;
  document.getElementById("hard-atlas-title").textContent = c.lab.hardAtlasTitle;

  refreshProbRowLabels();
  buildUmapLegend();
}

function setFashionStage(nextStage) {
  const valid = nextStage === "specialist" ? "specialist" : "base";
  if (fashionStage === valid) return;
  fashionStage = valid;

  document.querySelectorAll("#fashion-stage-toggle .seg-toggle__btn").forEach((btn) => {
    btn.classList.toggle("is-active", btn.dataset.stage === fashionStage);
  });

  if (activeMode === "fashion" && nnGraph) {
    nnGraph.setArchitecture(getActiveArchConfig());
    if (lastBatchResult && lastBatchResult.mode === "fashion") {
      pushNetworkGraphState(lastBatchResult);
    } else if (currentNeuronSelection) {
      renderNeuronInspector(currentNeuronSelection);
    }
  }
}

async function switchMode(nextMode) {
  if (!MODE_CONFIGS[nextMode] || nextMode === activeMode) return;
  activeMode = nextMode;
  fashionStage = "base";
  activeCmFilter = { actual: null, pred: null };
  activeDiffMode = "all";

  document.querySelectorAll(".atlas-pill").forEach((p) => {
    p.classList.toggle("is-active", p.dataset.diff === "all");
  });
  document.querySelectorAll("#fashion-stage-toggle .seg-toggle__btn").forEach((btn) => {
    btn.classList.toggle("is-active", btn.dataset.stage === "base");
  });

  if (nnGraph) {
    nnGraph.selectNeuron(null);
    nnGraph.setArchitecture(getActiveArchConfig());
  }

  syncStaticModeCopy();
  clearAll();
  updateStatusIndicator();

  // Lazy-load Fashion models/atlases on first switch (or render cached immediately)
  const st = store();
  if (!st.loaded) {
    await ensureModeLoaded(nextMode);
  } else {
    if (st.atlasData && !st.umapStaticCanvas) prerenderUmapAtlas(nextMode);
    renderUmapPoints([], 0);
    renderConfusionMatrixAndMistakes(null, null);
    updateStatusIndicator();
  }
}

document.querySelectorAll(".mode-switch__btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    const mode = btn.dataset.mode;
    if (mode) switchMode(mode);
  });
});

document.querySelectorAll("#fashion-stage-toggle .seg-toggle__btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    setFashionStage(btn.dataset.stage);
  });
});

// ---------------------------------------------------------------------------
// 8. Pointer Events, Distortion Controls, Real Fashion Sampler & Presets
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
      drawBoundingBoxes(segmentedItems);
      return;
    }
  } else {
    eraserPt = null;
    hasInk = true;
    canvasHintEl.classList.add("is-hidden");
    if (sampleMetaEl) sampleMetaEl.textContent = "";
  }

  strokeLine(lastPt, { x: lastPt.x + 0.01, y: lastPt.y + 0.01 }, eraseMode);
  if (eraseMode) drawBoundingBoxes(segmentedItems);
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
    drawBoundingBoxes(segmentedItems);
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
    drawBoundingBoxes(segmentedItems);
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

// Helper garment silhouette drawing primitives (filled grayscale shapes for Fashion-MNIST)
function drawGarmentTshirt(ctx, cx, cy, scale) {
  ctx.save();
  ctx.translate(cx, cy);
  ctx.scale(scale, scale);
  ctx.fillStyle = "#d8d8d8";
  ctx.beginPath();
  ctx.moveTo(-26, -68);
  ctx.lineTo(-74, -46);
  ctx.lineTo(-92, -6);
  ctx.lineTo(-58, 12);
  ctx.lineTo(-46, -16);
  ctx.lineTo(-46, 76);
  ctx.lineTo(46, 76);
  ctx.lineTo(46, -16);
  ctx.lineTo(58, 12);
  ctx.lineTo(92, -6);
  ctx.lineTo(74, -46);
  ctx.lineTo(26, -68);
  ctx.quadraticCurveTo(0, -48, -26, -68);
  ctx.closePath();
  ctx.fill();
  // Subtle interior torso highlight
  ctx.fillStyle = "#ececec";
  ctx.fillRect(-34, -36, 68, 96);
  ctx.restore();
}

function drawGarmentTrouser(ctx, cx, cy, scale) {
  ctx.save();
  ctx.translate(cx, cy);
  ctx.scale(scale, scale);
  ctx.fillStyle = "#dcdcdc";
  ctx.beginPath();
  ctx.moveTo(-40, -82);
  ctx.lineTo(40, -82);
  ctx.lineTo(44, 82);
  ctx.lineTo(10, 82);
  ctx.lineTo(2, -18);
  ctx.lineTo(-2, -18);
  ctx.lineTo(-10, 82);
  ctx.lineTo(-44, 82);
  ctx.closePath();
  ctx.fill();
  // Subtle leg highlight
  ctx.fillStyle = "#f0f0f0";
  ctx.fillRect(-32, -74, 24, 144);
  ctx.fillRect(8, -74, 24, 144);
  ctx.restore();
}

function drawGarmentSneaker(ctx, cx, cy, scale) {
  ctx.save();
  ctx.translate(cx, cy);
  ctx.scale(scale, scale);
  // Sole
  ctx.fillStyle = "#f2f2f2";
  ctx.beginPath();
  ctx.roundRect(-84, 18, 168, 22, 8);
  ctx.fill();
  // Upper shoe body
  ctx.fillStyle = "#cccccc";
  ctx.beginPath();
  ctx.moveTo(-78, 20);
  ctx.lineTo(-76, -24);
  ctx.quadraticCurveTo(-50, -34, -28, -14);
  ctx.lineTo(-8, -32);
  ctx.lineTo(36, -6);
  ctx.quadraticCurveTo(78, 0, 82, 20);
  ctx.closePath();
  ctx.fill();
  // Subtle lace/collar contrast
  ctx.fillStyle = "#eaeaea";
  ctx.beginPath();
  ctx.moveTo(-66, 16);
  ctx.lineTo(-64, -14);
  ctx.lineTo(-10, -18);
  ctx.lineTo(48, 14);
  ctx.closePath();
  ctx.fill();
  ctx.restore();
}

function drawGarmentBag(ctx, cx, cy, scale) {
  ctx.save();
  ctx.translate(cx, cy);
  ctx.scale(scale, scale);
  // Handle arch
  ctx.strokeStyle = "#d4d4d4";
  ctx.lineWidth = 12;
  ctx.beginPath();
  ctx.arc(0, -32, 34, Math.PI, 0);
  ctx.stroke();
  // Main bag body
  ctx.fillStyle = "#dfdfdf";
  ctx.beginPath();
  ctx.roundRect(-64, -32, 128, 100, 12);
  ctx.fill();
  // Front flap / pocket detail
  ctx.fillStyle = "#b8b8b8";
  ctx.fillRect(-52, -14, 104, 10);
  ctx.fillStyle = "#f2f2f2";
  ctx.fillRect(-48, 4, 96, 52);
  ctx.restore();
}

function drawGarmentCoat(ctx, cx, cy, scale) {
  ctx.save();
  ctx.translate(cx, cy);
  ctx.scale(scale, scale);
  ctx.fillStyle = "#d4d4d4";
  ctx.beginPath();
  ctx.moveTo(-22, -82);
  ctx.lineTo(-62, -62);
  ctx.lineTo(-78, 56);
  ctx.lineTo(-50, 62);
  ctx.lineTo(-42, -16);
  ctx.lineTo(-44, 84);
  ctx.lineTo(44, 84);
  ctx.lineTo(42, -16);
  ctx.lineTo(50, 62);
  ctx.lineTo(78, 56);
  ctx.lineTo(62, -62);
  ctx.lineTo(22, -82);
  ctx.lineTo(0, -54);
  ctx.closePath();
  ctx.fill();
  // Center lapel shadow + chest panels
  ctx.fillStyle = "#ececec";
  ctx.fillRect(-34, -46, 28, 118);
  ctx.fillRect(6, -46, 28, 118);
  ctx.fillStyle = "#9a9a9a";
  ctx.fillRect(-3, -52, 6, 134);
  ctx.restore();
}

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
  } else if (name === "fashion_tshirt") {
    drawGarmentTshirt(drawCtx, 220, 136, 1.05);
  } else if (name === "fashion_trouser") {
    drawGarmentTrouser(drawCtx, 220, 138, 1.08);
  } else if (name === "fashion_sneaker") {
    drawGarmentSneaker(drawCtx, 220, 142, 1.15);
  } else if (name === "fashion_bag") {
    drawGarmentBag(drawCtx, 220, 140, 1.05);
  } else if (name === "fashion_coat") {
    drawGarmentCoat(drawCtx, 220, 138, 1.05);
  } else if (name === "fashion_outfit") {
    // 3 horizontally separated garments so multi-item segmentation detects all 3
    drawGarmentTshirt(drawCtx, 74, 138, 0.54);
    drawGarmentTrouser(drawCtx, 212, 138, 0.62);
    drawGarmentSneaker(drawCtx, 356, 144, 0.64);
  }

  drawCtx.restore();
  activeItemIdx = 0;
  scheduleInference(true);
}

async function sampleRealFashionItem() {
  if (activeMode !== "fashion") {
    await switchMode("fashion");
  }
  const st = modeStore.fashion;
  if (!st.loaded) {
    await ensureModeLoaded("fashion");
  }
  const gallery = st.atlasData && Array.isArray(st.atlasData.sample_gallery)
    ? st.atlasData.sample_gallery
    : null;
  if (!gallery || gallery.length === 0) {
    drawPreset("fashion_tshirt");
    return;
  }

  // Interleave across the 10 classes (gallery has 3 per class -> step by 3 so every click cycles classes!)
  const numClasses = 10;
  const perClass = Math.max(1, Math.floor(gallery.length / numClasses));
  const step = st.sampleCursor % gallery.length;
  const clsIdx = step % numClasses;
  const variant = Math.floor(step / numClasses) % perClass;
  const pickIdx = (clsIdx * perClass + variant) % gallery.length;
  st.sampleCursor = (st.sampleCursor + 1) % gallery.length;

  const item = gallery[pickIdx];
  const img = new Image();
  img.onload = () => {
    clearAll();
    hasInk = true;
    canvasHintEl.classList.add("is-hidden");
    const size = 204;
    const ox = Math.round((drawCanvas.width - size) / 2);
    const oy = Math.round((drawCanvas.height - size) / 2);
    drawCtx.save();
    drawCtx.fillStyle = "#000000";
    drawCtx.fillRect(0, 0, drawCanvas.width, drawCanvas.height);
    drawCtx.imageSmoothingEnabled = true;
    drawCtx.imageSmoothingQuality = "high";
    drawCtx.drawImage(img, ox, oy, size, size);
    drawCtx.restore();

    if (sampleMetaEl) {
      sampleMetaEl.textContent = `Real #${item.index} · ${item.name}`;
    }
    activeItemIdx = 0;
    scheduleInference(true);
  };
  img.src = `data:image/png;base64,${item.png}`;
}

document.querySelectorAll("[data-preset]").forEach((btn) => {
  btn.addEventListener("click", () => drawPreset(btn.getAttribute("data-preset")));
});

const sampleFashionBtn = document.getElementById("sample-fashion-btn");
if (sampleFashionBtn) {
  sampleFashionBtn.addEventListener("click", () => {
    sampleRealFashionItem();
  });
}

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
      const nextIdx = (activeItemIdx + 1) % lastBatchResult.processed.length;
      selectActiveItem(nextIdx, true);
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
// 8b. Mechanistic Neuron Representation Inspector (Mode- & Architecture-Aware)
// ---------------------------------------------------------------------------
function getLayerNames() {
  if (activeMode === "fashion" && fashionStage === "specialist") {
    return ["Input", "Spec B1", "Spec B2", "Spec B3", "Spec FC1", "Focus"];
  }
  return cfg().layerNames;
}

function getNeuronSwatchColor(layerIdx, realIdx) {
  const pal = XRAY ? XRAY.FILTER_PALETTE : null;
  if (layerIdx === 0) return "#e2e8f0";
  if (layerIdx === 1 && pal) return XRAY.rgbCss(pal[realIdx % 8], 1);
  if (layerIdx === 2 && pal) return XRAY.rgbCss(pal[(realIdx + 2) % 8], 1);
  if (layerIdx === 3 && pal) return XRAY.rgbCss(pal[realIdx % 8], 1);
  if (layerIdx === 4) return "#a1a1a6";
  return "#47a8ff";
}

function getNeuronPaletteTuple(layerIdx, realIdx) {
  const pal = XRAY ? XRAY.FILTER_PALETTE : null;
  if (!pal) return [71, 168, 255];
  if (layerIdx === 1) return pal[realIdx % 8];
  if (layerIdx === 2) return pal[(realIdx + 2) % 8];
  if (layerIdx === 3) return pal[realIdx % 8];
  return [71, 168, 255];
}

function getLiveNeuronActivation(layerIdx, realIdx) {
  const st = nnGraph ? nnGraph.state : null;
  if (!st) return null;
  if (layerIdx === 0 && st.img01) {
    let sum = 0;
    const r0 = realIdx * 2;
    for (let r = r0; r < r0 + 2; r++) {
      for (let c = 0; c < 28; c++) sum += st.img01[r * 28 + c];
    }
    return Math.min(1, (sum / 56) * 2.5);
  }
  if (layerIdx === 1 && st.conv1Energy) return st.conv1Energy[realIdx] ?? null;
  if (layerIdx === 2 && st.conv2Energy) return st.conv2Energy[realIdx] ?? null;
  if (layerIdx === 3 && st.conv3Energy) return st.conv3Energy[realIdx] ?? null;
  if (layerIdx === 4 && st.embedding) return st.embedding[realIdx] ?? null;
  if (layerIdx === 5 && st.probs) return st.probs[realIdx] ?? null;
  return null;
}

function createInspectorTile(caption, drawFn, w = 28, h = 28) {
  const wrap = document.createElement("div");
  wrap.className = "nn-ins__tile";
  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d");
  drawFn(ctx, w, h);
  const label = document.createElement("span");
  label.className = "mono";
  label.textContent = caption;
  wrap.append(canvas, label);
  return wrap;
}

function drawConv1KernelCanvas(ctx, w, h, kernel9) {
  ctx.fillStyle = "#0f0f10";
  ctx.fillRect(0, 0, w, h);
  let maxAbs = 1e-5;
  for (let i = 0; i < 9; i++) {
    const a = Math.abs(kernel9[i]);
    if (a > maxAbs) maxAbs = a;
  }
  const cellW = w / 3;
  const cellH = h / 3;
  for (let r = 0; r < 3; r++) {
    for (let c = 0; c < 3; c++) {
      const v = kernel9[r * 3 + c] / maxAbs; // [-1, 1]
      const mag = Math.min(1, Math.abs(v));
      if (v >= 0) {
        ctx.fillStyle = `rgb(${Math.round(18 + mag * 53)}, ${Math.round(22 + mag * 146)}, ${Math.round(28 + mag * 227)})`;
      } else {
        ctx.fillStyle = `rgb(${Math.round(24 + mag * 220)}, ${Math.round(18 + mag * 72)}, ${Math.round(22 + mag * 96)})`;
      }
      ctx.fillRect(c * cellW, r * cellH, cellW, cellH);
    }
  }
  ctx.strokeStyle = "rgba(15, 15, 16, 0.72)";
  ctx.lineWidth = 1;
  for (let i = 1; i < 3; i++) {
    ctx.beginPath();
    ctx.moveTo(i * cellW, 0);
    ctx.lineTo(i * cellW, h);
    ctx.moveTo(0, i * cellH);
    ctx.lineTo(w, i * cellH);
    ctx.stroke();
  }
}

function drawLiveConv1ResponseCanvas(ctx, img01, kernel9, bias, color, normalizeInput = true) {
  // Exact BN-folded 3x3 convolution + ReLU on the 28x28 item (MNIST normalized vs Fashion raw [0,1]!)
  const out = new Float32Array(784);
  let maxOut = 1e-5;
  for (let y = 0; y < 28; y++) {
    for (let x = 0; x < 28; x++) {
      let acc = bias;
      for (let ky = -1; ky <= 1; ky++) {
        const sy = y + ky;
        for (let kx = -1; kx <= 1; kx++) {
          const sx = x + kx;
          let pix = 0.0;
          if (sy >= 0 && sy < 28 && sx >= 0 && sx < 28) {
            const rawV = img01[sy * 28 + sx];
            pix = normalizeInput ? (rawV - MNIST_MEAN) / MNIST_STD : rawV;
          }
          acc += pix * kernel9[(ky + 1) * 3 + (kx + 1)];
        }
      }
      const val = acc > 0 ? acc : 0;
      out[y * 28 + x] = val;
      if (val > maxOut) maxOut = val;
    }
  }

  const img = ctx.createImageData(28, 28);
  for (let i = 0; i < 784; i++) {
    const g = Math.max(0, Math.min(1, img01[i]));
    const h = Math.pow(out[i] / maxOut, 0.75);
    const a = h * 0.76;
    const base = 15 + g * 200;
    const glow = Math.max(0, h - 0.75) * 0.6;
    img.data[i * 4] = Math.min(255, Math.round(base * (1 - a) + color[0] * a + (255 - color[0]) * glow));
    img.data[i * 4 + 1] = Math.min(255, Math.round(base * (1 - a) + color[1] * a + (255 - color[1]) * glow));
    img.data[i * 4 + 2] = Math.min(255, Math.round(base * (1 - a) + color[2] * a + (255 - color[2]) * glow));
    img.data[i * 4 + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
}

function drawInputStripCanvas(ctx, img01, stripIdx) {
  const img = ctx.createImageData(28, 28);
  const r0 = stripIdx * 2;
  const r1 = r0 + 1;
  for (let y = 0; y < 28; y++) {
    const inStrip = y === r0 || y === r1;
    for (let x = 0; x < 28; x++) {
      const i = y * 28 + x;
      const g = img01 ? Math.max(0, Math.min(1, img01[i])) : 0;
      if (inStrip) {
        img.data[i * 4] = Math.round(26 + g * 210);
        img.data[i * 4 + 1] = Math.round(74 + g * 175);
        img.data[i * 4 + 2] = Math.round(135 + g * 120);
      } else {
        const v = Math.round(15 + g * 140);
        img.data[i * 4] = v;
        img.data[i * 4 + 1] = v;
        img.data[i * 4 + 2] = v + 1;
      }
      img.data[i * 4 + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
}

function createWiringChip({ layer, idx, sign, text, subText, title }) {
  const btn = document.createElement("button");
  btn.type = "button";
  btn.className = `nn-ins__chip ${sign === "+" ? "is-pos" : "is-neg"}`;
  if (title) btn.title = title;

  const signSpan = document.createElement("span");
  signSpan.className = "nn-ins__chip-sign";
  signSpan.textContent = sign;

  const mainSpan = document.createElement("span");
  mainSpan.textContent = text;
  btn.append(signSpan, mainSpan);

  if (subText) {
    const subSpan = document.createElement("span");
    subSpan.className = "nn-ins__chip-sub";
    subSpan.textContent = subText;
    btn.append(subSpan);
  }

  btn.addEventListener("click", (e) => {
    e.stopPropagation();
    if (nnGraph) nnGraph.selectNeuron(layer, idx);
  });
  return btn;
}

function computeGridFocus(grid, size, positiveOnly = true) {
  let sum = 0;
  let peak = 0;
  let cxNum = 0;
  let cyNum = 0;
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const raw = grid[y * size + x];
      const v = positiveOnly ? (raw > 0 ? raw : 0) : Math.abs(raw);
      if (v > peak) peak = v;
      sum += v;
      cxNum += v * ((x + 0.5) / size);
      cyNum += v * ((y + 0.5) / size);
    }
  }
  if (sum < 1e-6) return { label: "none", peak: 0, mean: 0, cx: 0.5, cy: 0.5 };
  const cx = cxNum / sum;
  const cy = cyNum / sum;
  let varSum = 0;
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const raw = grid[y * size + x];
      const v = positiveOnly ? (raw > 0 ? raw : 0) : Math.abs(raw);
      const dx = (x + 0.5) / size - cx;
      const dy = (y + 0.5) / size - cy;
      varSum += v * (dx * dx + dy * dy);
    }
  }
  const spread = Math.sqrt(Math.max(0, varSum / sum));
  let label = "full-frame";
  if (spread <= 0.30) {
    const vBand = cy < 0.42 ? "upper" : cy > 0.58 ? "lower" : "mid";
    const hBand = cx < 0.42 ? "left" : cx > 0.58 ? "right" : "center";
    if (vBand === "mid" && hBand === "center") label = "center";
    else if (hBand === "center") label = vBand;
    else if (vBand === "mid") label = hBand;
    else label = `${vBand}-${hBand}`;
  }
  return { label, peak, mean: sum / (size * size), cx, cy };
}

function computeLayerRank(vec, idx) {
  if (!vec || idx < 0 || idx >= vec.length) return null;
  const val = vec[idx];
  let rank = 1;
  for (let i = 0; i < vec.length; i++) {
    if (vec[i] > val + 1e-6) rank++;
  }
  return { rank, total: vec.length };
}

function drawLiveSpatialOverlayCanvas(ctx, img01, mapSlice, mapSize, color) {
  const up =
    mapSize === 28
      ? mapSlice
      : PRE
        ? PRE.bilinearResize(mapSlice, mapSize, mapSize, 28, 28)
        : mapSlice;
  let maxOut = 1e-5;
  for (let i = 0; i < 784; i++) {
    if (up[i] > maxOut) maxOut = up[i];
  }
  const img = ctx.createImageData(28, 28);
  for (let i = 0; i < 784; i++) {
    const g = Math.max(0, Math.min(1, img01[i]));
    const h = maxOut > 1e-4 ? Math.pow(Math.max(0, up[i]) / maxOut, 0.72) : 0;
    const a = h * 0.78;
    const base = 15 + g * 200;
    const glow = Math.max(0, h - 0.75) * 0.6;
    img.data[i * 4] = Math.min(255, Math.round(base * (1 - a) + color[0] * a + (255 - color[0]) * glow));
    img.data[i * 4 + 1] = Math.min(255, Math.round(base * (1 - a) + color[1] * a + (255 - color[1]) * glow));
    img.data[i * 4 + 2] = Math.min(255, Math.round(base * (1 - a) + color[2] * a + (255 - color[2]) * glow));
    img.data[i * 4 + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
}

function drawLiveSignedEvidenceCanvas(ctx, img01, gridFlat, gridSize) {
  const up = PRE ? PRE.bilinearResize(gridFlat, gridSize, gridSize, 28, 28) : new Float32Array(784);
  let maxAbs = 1e-5;
  for (let i = 0; i < 784; i++) {
    const a = Math.abs(up[i]);
    if (a > maxAbs) maxAbs = a;
  }
  const img = ctx.createImageData(28, 28);
  for (let i = 0; i < 784; i++) {
    const g = Math.max(0, Math.min(1, img01[i]));
    const v = maxAbs > 1e-4 ? up[i] / maxAbs : 0;
    const mag = Math.pow(Math.min(1, Math.abs(v)), 0.75);
    const a = mag * 0.74;
    const base = 15 + g * 205;
    const tr = v >= 0 ? 71 : 244;
    const tg = v >= 0 ? 168 : 114;
    const tb = v >= 0 ? 255 : 182;
    img.data[i * 4] = Math.min(255, Math.round(base * (1 - a) + tr * a));
    img.data[i * 4 + 1] = Math.min(255, Math.round(base * (1 - a) + tg * a));
    img.data[i * 4 + 2] = Math.min(255, Math.round(base * (1 - a) + tb * a));
    img.data[i * 4 + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
}

function appendLivePoint(container, heading, text) {
  const item = document.createElement("div");
  item.className = "nn-ins__live-item";
  const k = document.createElement("span");
  k.className = "nn-ins__live-k";
  k.textContent = heading;
  const v = document.createElement("span");
  v.className = "nn-ins__live-v";
  v.textContent = text;
  item.append(k, v);
  container.append(item);
}

function renderLiveDrawingSpotlight(liveBodyEl, liveMetaEl, layerIdx, realIdx, atlasClassIdx, entry, st) {
  liveBodyEl.innerHTML = "";
  const c = cfg();
  const modeSt = store();
  const neuronAtlas = modeSt.neuronAtlas;
  const layerNames = getLayerNames();
  const isSpecView = Boolean(st && st.isSpecialistView);
  const fc1Count = c.layerSizes[4];
  const fc1GridSize = c.fc1SpatialSize;
  const fc1Plane = fc1GridSize * fc1GridSize;

  if (!st || !st.img01) {
    liveMetaEl.textContent = "canvas empty";
    const empty = document.createElement("p");
    empty.className = "nn-ins__live-empty";
    empty.textContent =
      activeMode === "fashion"
        ? "Sample a real Fashion-MNIST garment or sketch on the canvas to see how your item drives this neuron."
        : "Draw a digit on the canvas (or click preset 2026) to see how your strokes influence this neuron and what it says about your drawing.";
    liveBodyEl.append(empty);
    return;
  }

  const itemTag = `Pred ${st.predLabel}`;
  liveMetaEl.textContent = `${c.itemCap} #${st.digitIdx + 1}/${st.totalDigits} → ${itemTag}`;

  const tileWrap = document.createElement("div");
  tileWrap.className = "nn-ins__live-tile";
  const canvas = document.createElement("canvas");
  canvas.width = 28;
  canvas.height = 28;
  const ctx = canvas.getContext("2d");
  const tileCaption = document.createElement("span");
  tileCaption.className = "mono";

  const pointsWrap = document.createElement("div");
  pointsWrap.className = "nn-ins__live-points";

  let howText = "";
  let saysText = "";

  if (layerIdx === 0) {
    const r0 = realIdx * 2;
    const r1 = r0 + 1;
    drawInputStripCanvas(ctx, st.img01, realIdx);
    tileCaption.textContent = `Rows ${r0}–${r1}`;

    let inkSum = 0;
    let litCount = 0;
    let xWeighted = 0;
    for (let r = r0; r <= r1; r++) {
      for (let x = 0; x < 28; x++) {
        const px = st.img01[r * 28 + x];
        inkSum += px;
        if (px > 0.15) litCount++;
        xWeighted += px * ((x + 0.5) / 28);
      }
    }
    const coveragePct = Math.round((litCount / 56) * 100);
    const vPos = realIdx < 5 ? "top third" : realIdx < 9 ? "middle third" : "bottom third";
    if (litCount === 0) {
      howText = `0 of 56 pixels lit in rows ${r0}–${r1} — your ${c.itemSingular} leaves this band completely dark.`;
      saysText = `Confirms there is no ink in the ${vPos} (rows ${r0}–${r1}) of your 28×28 box.`;
    } else {
      const cx = xWeighted / Math.max(inkSum, 1e-5);
      const hPos = cx < 0.42 ? "left side" : cx > 0.58 ? "right side" : "center";
      howText = `${litCount}/56 pixels lit (${coveragePct}% intensity coverage), concentrated on the ${hPos} of rows ${r0}–${r1}.`;
      saysText = `Feeds active pixels from the ${vPos} (${hPos}) of your ${c.itemSingular} into ${layerNames[1]}.`;
    }
  } else if (layerIdx === 1 || layerIdx === 2 || layerIdx === 3) {
    const col = getNeuronPaletteTuple(layerIdx, realIdx);
    const energyVec =
      layerIdx === 1 ? st.conv1Energy : layerIdx === 2 ? st.conv2Energy : st.conv3Energy;
    const act = energyVec ? energyVec[realIdx] : 0;
    const rankInfo = computeLayerRank(energyVec, realIdx);

    const mapSize = layerIdx === 1 ? c.conv1Size : layerIdx === 2 ? c.conv2Size : c.conv3Size;
    const mapPlane = mapSize * mapSize;
    let mapSlice = null;
    if (layerIdx === 1 && st.conv1Maps) {
      mapSlice = st.conv1Maps.subarray(realIdx * mapPlane, (realIdx + 1) * mapPlane);
    } else if (layerIdx === 2 && st.conv2Maps) {
      mapSlice = st.conv2Maps.subarray(realIdx * mapPlane, (realIdx + 1) * mapPlane);
    } else if (layerIdx === 3 && st.conv3Maps) {
      mapSlice = st.conv3Maps.subarray(realIdx * mapPlane, (realIdx + 1) * mapPlane);
    }

    if (mapSlice) {
      drawLiveSpatialOverlayCanvas(ctx, st.img01, mapSlice, mapSize, col);
      tileCaption.textContent = `Your ${c.itemSingular}`;
    } else if (layerIdx === 1 && !isSpecView && entry && entry.kernel) {
      drawLiveConv1ResponseCanvas(ctx, st.img01, entry.kernel, entry.bias, col, c.normalizeInput);
      tileCaption.textContent = `Your ${c.itemSingular}`;
    } else {
      XRAY.renderGrayDigit(canvas, st.img01);
      tileCaption.textContent = `Your ${c.itemSingular}`;
    }

    const focus = mapSlice ? computeGridFocus(mapSlice, mapSize, true) : { label: "full-frame", peak: act };
    const rankTxt = rankInfo ? ` (#${rankInfo.rank}/${rankInfo.total} in ${layerNames[layerIdx]})` : "";
    const zoneTxt =
      focus.label === "full-frame" || focus.label === "none"
        ? `across your ${c.itemSingular}`
        : `in the ${focus.label} of your ${c.itemSingular}`;

    let liveParentClause = "";
    if (layerIdx >= 2 && entry && entry.top_inputs && entry.top_inputs.length > 0) {
      const activeParents = entry.top_inputs
        .filter((lnk) => lnk.w > 0)
        .map((lnk) => ({ idx: lnk.idx, act: getLiveNeuronActivation(lnk.layer, lnk.idx) || 0 }))
        .filter((p) => p.act > 0.25)
        .sort((a, b) => b.act - a.act)
        .slice(0, 2);
      if (activeParents.length > 0) {
        const pName = layerNames[layerIdx - 1];
        liveParentClause = ` Driven by ${activeParents.map((p) => `${pName} #${p.idx} (${Math.round(p.act * 100)}%)`).join(" & ")}.`;
      }
    }

    if (act >= 0.65) {
      howText = `Fired strongly at ${Math.round(act * 100)}%${rankTxt} — triggered most ${zoneTxt}.${liveParentClause}`;
    } else if (act >= 0.28) {
      howText = `Moderately active at ${Math.round(act * 100)}%${rankTxt} — responded ${zoneTxt}.${liveParentClause}`;
    } else {
      howText = `Stayed quiet at ${Math.round(act * 100)}%${rankTxt} — your ${c.itemSingular} barely matched this filter's pattern.${liveParentClause}`;
    }

    const pref = entry && entry.preferred_digits ? entry.preferred_digits : [];
    const prefStr = pref.slice(0, 3).map((d) => getClassName(d)).join(", ");
    if (layerIdx === 1) {
      const kTitle = entry ? entry.title.toLowerCase() : "edge pattern";
      saysText =
        act >= 0.4
          ? `Confirms clear "${kTitle}" contrast ${zoneTxt}.`
          : `Finds little "${kTitle}" signal in your current input.`;
    } else if (act >= 0.42) {
      if (pref.length > 0 && pref.length <= 3) {
        saysText = `Detects a ${focus.label} part strongly linked to ${prefStr} — supporting those candidates on your ${c.itemSingular}.`;
      } else {
        const partName = entry ? entry.title.toLowerCase() : "structural part";
        const phrase = partName.includes("shared") ? partName : `shared ${partName}`;
        saysText = `Confirms a ${phrase} ${zoneTxt}, passing structural evidence forward.`;
      }
    } else if (pref.length > 0 && pref.length <= 3) {
      saysText = `Its low response is mild evidence AGAINST ${prefStr} (which usually trigger this part strongly).`;
    } else {
      saysText = `Does not see its learned ${entry && entry.spatial_focus ? entry.spatial_focus.label : ""} pattern in your ${c.itemSingular}, leaving downstream parts quiet.`;
    }
  } else if (layerIdx === 4) {
    const rawVal = st.rawEmbedding ? st.rawEmbedding[realIdx] : 0;
    const normVal = st.embedding ? st.embedding[realIdx] : 0;
    const rankInfo = computeLayerRank(st.embedding, realIdx);
    const grid = st.fc1Spatial
      ? st.fc1Spatial.subarray(realIdx * fc1Plane, (realIdx + 1) * fc1Plane)
      : null;

    if (grid) {
      drawLiveSignedEvidenceCanvas(ctx, st.img01, grid, fc1GridSize);
      tileCaption.textContent = "Blue + / Rose −";
    } else {
      XRAY.renderGrayDigit(canvas, st.img01);
      tileCaption.textContent = `Your ${c.itemSingular}`;
    }

    let posSum = 0;
    let negSum = 0;
    const posGrid = new Float32Array(fc1Plane);
    const negGrid = new Float32Array(fc1Plane);
    if (grid) {
      for (let i = 0; i < fc1Plane; i++) {
        if (grid[i] > 0) {
          posSum += grid[i];
          posGrid[i] = grid[i];
        } else {
          negSum += -grid[i];
          negGrid[i] = -grid[i];
        }
      }
    }
    const posFocus = computeGridFocus(posGrid, fc1GridSize, true);
    const negFocus = computeGridFocus(negGrid, fc1GridSize, true);

    if (entry && entry.dormant && rawVal <= 0.01) {
      howText = `Stayed at 0 — this is a dormant ReLU unit (0% active on ${c.datasetName} as well).`;
      saysText = `Contributes 0 vote to your ${c.itemSingular}.`;
    } else if (rawVal > 0.05) {
      const rankTxt = rankInfo ? ` (#${rankInfo.rank}/${fc1Count})` : "";
      const posZone = grid
        ? posFocus.label === "none"
          ? "overall features"
          : `${posFocus.label} region (+${posSum.toFixed(1)})`
        : "upstream block activations";
      const negClause =
        grid && negSum > 0.25 && negFocus.label !== "none"
          ? ` with pushback from ${negFocus.label} (−${negSum.toFixed(1)})`
          : "";
      howText = `Fired at ${Math.round(normVal * 100)}% (raw ${rawVal.toFixed(2)}${rankTxt}) — excited by ${posZone}${negClause}.`;

      if (!isSpecView && neuronAtlas && neuronAtlas.fc2_weights) {
        const votes = [];
        for (let d = 0; d < 10; d++) {
          votes.push({ d, v: neuronAtlas.fc2_weights[d][realIdx] * rawVal });
        }
        const forCls = votes.filter((x) => x.v > 0.15).sort((a, b) => b.v - a.v).slice(0, 2);
        const againstCls = votes.filter((x) => x.v < -0.15).sort((a, b) => a.v - b.v).slice(0, 2);
        const forTxt = forCls.map((x) => `${getClassName(x.d)} (+${x.v.toFixed(1)})`).join(", ");
        const agTxt = againstCls.map((x) => `${getClassName(x.d)} (${x.v.toFixed(1)})`).join(", ");
        saysText = `Actively pushes your ${c.itemSingular} TOWARD ${forTxt || "no single class"}${agTxt ? ` and AWAY from ${agTxt}` : ""}.`;
      } else {
        saysText = `Recognizes its learned concept in your ${c.itemSingular} and votes forward into Output.`;
      }
    } else {
      const negZone =
        grid && negFocus.label !== "none"
          ? `your ${negFocus.label} region pushed negative (−${negSum.toFixed(1)} vs +${posSum.toFixed(1)})`
          : "pre-activation stayed negative";
      howText = `Suppressed to 0 by ReLU — ${negZone}, shutting this unit off.`;
      const posTargets =
        entry && entry.top_outputs
          ? entry.top_outputs.filter((x) => x.w > 0).slice(0, 3).map((x) => getClassName(x.idx)).join(", ")
          : "";
      saysText = posTargets
        ? `Casts 0 vote — your ${c.itemSingular} lacked this concept, withholding support from ${posTargets}.`
        : `Casts 0 vote on your ${c.itemSingular}.`;
    }
  } else if (layerIdx === 5) {
    const prob = st.probs ? st.probs[realIdx] : 0;
    const rankInfo = computeLayerRank(st.probs, realIdx);
    const isTop = rankInfo && rankInfo.rank === 1;
    const clsName = getClassName(atlasClassIdx);
    const totalOut = st.probs ? st.probs.length : 10;

    const classGrid = new Float32Array(fc1Plane);
    const liveDrivers = [];
    if (!isSpecView && st.rawEmbedding && neuronAtlas && neuronAtlas.fc2_weights) {
      const wRow = neuronAtlas.fc2_weights[atlasClassIdx];
      if (wRow) {
        for (let k = 0; k < fc1Count; k++) {
          const eVal = st.rawEmbedding[k];
          if (eVal <= 1e-5) continue;
          const w = wRow[k];
          const contrib = w * eVal;
          liveDrivers.push({ k, contrib });
          if (st.fc1Spatial) {
            const baseOff = k * fc1Plane;
            for (let p = 0; p < fc1Plane; p++) {
              classGrid[p] += w * st.fc1Spatial[baseOff + p];
            }
          }
        }
      }
      if (st.fc1Spatial) {
        drawLiveSignedEvidenceCanvas(ctx, st.img01, classGrid, fc1GridSize);
        tileCaption.textContent = "For + / Against −";
      } else {
        XRAY.renderGrayDigit(canvas, st.img01);
        tileCaption.textContent = `Your ${c.itemSingular}`;
      }
    } else {
      XRAY.renderGrayDigit(canvas, st.img01);
      tileCaption.textContent = `Your ${c.itemSingular}`;
    }

    const posGrid = new Float32Array(fc1Plane);
    const negGrid = new Float32Array(fc1Plane);
    for (let p = 0; p < fc1Plane; p++) {
      if (classGrid[p] > 0) posGrid[p] = classGrid[p];
      else negGrid[p] = -classGrid[p];
    }
    const posFocus = computeGridFocus(posGrid, fc1GridSize, true);
    const negFocus = computeGridFocus(negGrid, fc1GridSize, true);

    const topPos = liveDrivers.filter((x) => x.contrib > 0.1).sort((a, b) => b.contrib - a.contrib).slice(0, 2);
    const topNeg = liveDrivers.filter((x) => x.contrib < -0.1).sort((a, b) => a.contrib - b.contrib).slice(0, 2);
    const posTxt = topPos.map((x) => `FC1 #${x.k} (+${x.contrib.toFixed(1)})`).join(", ");
    const negTxt = topNeg.map((x) => `FC1 #${x.k} (${x.contrib.toFixed(1)})`).join(", ");

    if (isSpecView) {
      howText = `Weighted Specialist scored ${clsName} at ${(prob * 100).toFixed(1)}% (#${rankInfo ? rankInfo.rank : "—"} of 3 focus classes).`;
    } else {
      howText = `Scored ${(prob * 100).toFixed(1)}% (#${rankInfo ? rankInfo.rank : "—"} of ${totalOut}). ${
        posTxt ? `Supported by ${posTxt}` : "Minimal FC1 support"
      }${negTxt ? `; opposed by ${negTxt}` : ""}.`;
    }

    if (isTop) {
      const z = !isSpecView && posFocus.label !== "none" ? ` (strongest match in the ${posFocus.label} zone)` : "";
      saysText = `Winning prediction (${(prob * 100).toFixed(1)}%) — your ${c.itemSingular}'s active features strongly align with ${clsName}${z}.`;
    } else if (prob >= 0.08) {
      saysText = `Close runner-up (${(prob * 100).toFixed(1)}%) — shares traits with ${clsName}, but other cues favored ${st.predLabel}.`;
    } else {
      const oppZone = !isSpecView && negFocus.label !== "none" ? `the ${negFocus.label} of your ${c.itemSingular}` : "your item's active concepts";
      saysText = `Ruled out (${(prob * 100).toFixed(1)}%) — ${oppZone} contradicts ${clsName} in favor of ${st.predLabel}.`;
    }
  }

  tileWrap.append(canvas, tileCaption);
  appendLivePoint(pointsWrap, "How your drawing influenced it", howText);
  appendLivePoint(pointsWrap, `What it says about your ${c.itemSingular}`, saysText);
  liveBodyEl.append(tileWrap, pointsWrap);
}

function renderNeuronInspector(selection) {
  if (!nnInspectorEl) return;
  if (!selection) {
    nnInspectorEl.hidden = true;
    return;
  }

  const c = cfg();
  const modeSt = store();
  const neuronAtlas = modeSt.neuronAtlas;
  const neuronSpritesImg = modeSt.neuronSpritesImg;
  const layerNames = getLayerNames();
  const isFashion = activeMode === "fashion";
  const isSpecView = isFashion && fashionStage === "specialist";

  const { layerIdx, realIdx } = selection;
  // In Specialist view, Output node 0..2 maps to Fashion class 0 (T-shirt/top), 4 (Coat), 6 (Shirt)
  const atlasClassIdx =
    layerIdx === 5 && isSpecView ? (FASHION_FOCUS_IDS[realIdx] ?? 0) : realIdx;

  nnInspectorEl.hidden = false;
  nnInspectorEl.classList.toggle("is-right", layerIdx <= 2);
  nnInspectorEl.classList.toggle("is-left", layerIdx >= 3);

  const swatchEl = document.getElementById("nn-ins-swatch");
  const idEl = document.getElementById("nn-ins-id");
  const actEl = document.getElementById("nn-ins-act");
  const specNoteEl = document.getElementById("nn-ins-specialist-note");
  const kindEl = document.getElementById("nn-ins-kind");
  const rfEl = document.getElementById("nn-ins-rf");
  const titleEl = document.getElementById("nn-ins-title");
  const summaryEl = document.getElementById("nn-ins-summary");

  const liveSec = document.getElementById("nn-ins-live-sec");
  const liveMeta = document.getElementById("nn-ins-live-meta");
  const liveBody = document.getElementById("nn-ins-live-body");

  const visualsSec = document.getElementById("nn-ins-visuals-sec");
  const visualsLabel = document.getElementById("nn-ins-visuals-label");
  const visualsMeta = document.getElementById("nn-ins-visuals-meta");
  const visualsEl = document.getElementById("nn-ins-visuals");

  const selSec = document.getElementById("nn-ins-selectivity-sec");
  const selLabel = document.getElementById("nn-ins-selectivity-label");
  const activeMeta = document.getElementById("nn-ins-active-meta");
  const barsEl = document.getElementById("nn-ins-bars");

  const inputsSec = document.getElementById("nn-ins-inputs-sec");
  const inputsLabel = document.getElementById("nn-ins-inputs-label");
  const inputsMeta = document.getElementById("nn-ins-inputs-meta");
  const inputsEl = document.getElementById("nn-ins-inputs");

  const outputsSec = document.getElementById("nn-ins-outputs-sec");
  const outputsLabel = document.getElementById("nn-ins-outputs-label");
  const outputsMeta = document.getElementById("nn-ins-outputs-meta");
  const outputsEl = document.getElementById("nn-ins-outputs");

  if (specNoteEl) {
    specNoteEl.hidden = !isSpecView || layerIdx === 0;
  }

  const liveAct = getLiveNeuronActivation(layerIdx, realIdx);
  const st = nnGraph ? nnGraph.state : null;
  swatchEl.style.backgroundColor = getNeuronSwatchColor(layerIdx, realIdx);
  actEl.textContent =
    liveAct !== null ? `${(liveAct * 100).toFixed(layerIdx === 5 ? 1 : 0)}%` : "idle";

  // Case 0: Minimized Input Strip (not a learned neuron)
  if (layerIdx === 0) {
    const r0 = realIdx * 2;
    const r1 = r0 + 1;
    const c1Count = c.layerSizes[1];
    idEl.textContent = `Input · strip #${realIdx + 1}/14`;
    kindEl.textContent = "Raw input pixels (not a learned feature)";
    kindEl.className = "nn-ins__kind is-input";
    rfEl.textContent = "56 / 784 px";
    titleEl.textContent = `Horizontal pixel band · rows ${r0}–${r1}`;
    summaryEl.textContent =
      `Represents rows ${r0} and ${r1} of the 28×28 ${isFashion ? "raw [0,1]" : "normalized"} canvas (grouped into 14 strips so the 784-pixel input stays compact). Feeds pixel intensity directly into all ${c1Count} ${layerNames[1]} 3×3 filters.`;

    liveSec.hidden = false;
    renderLiveDrawingSpotlight(liveBody, liveMeta, 0, realIdx, 0, null, st);

    visualsSec.hidden = true;
    selSec.hidden = true;
    inputsSec.hidden = true;

    outputsSec.hidden = false;
    outputsLabel.textContent = st ? `Top firing ${layerNames[1]} filters right now` : `Feeds into ${layerNames[1]} filters`;
    outputsMeta.textContent = "click to trace";
    outputsEl.innerHTML = "";
    const conv1Order = Array.from({ length: c1Count }, (_, idx) => ({
      idx,
      act: st && st.conv1Energy ? st.conv1Energy[idx] : 0,
    })).sort((a, b) => b.act - a.act);
    conv1Order.slice(0, 6).forEach(({ idx, act }) => {
      const c1Meta = neuronAtlas && neuronAtlas.layers["1"] ? neuronAtlas.layers["1"][idx] : null;
      outputsEl.append(
        createWiringChip({
          layer: 1,
          idx,
          sign: "+",
          text: `${layerNames[1]} #${idx}`,
          subText: st ? `${Math.round(act * 100)}%` : "",
          title: c1Meta ? c1Meta.title : `Inspect ${layerNames[1]} #${idx}`,
        })
      );
    });
    return;
  }

  // Case 1..5: Learned neurons from neuron_atlas.json / fashion_neuron_atlas.json
  const layerKey = String(layerIdx);
  const atlasIdx = layerIdx === 5 ? atlasClassIdx : realIdx;
  const entry =
    neuronAtlas && neuronAtlas.layers && neuronAtlas.layers[layerKey]
      ? neuronAtlas.layers[layerKey][atlasIdx]
      : null;

  const idPrefix =
    layerIdx === 5
      ? `${isSpecView ? "Specialist" : "Output"} · ${getClassName(atlasClassIdx)}`
      : layerIdx === 4
        ? `${layerNames[4]} · dim #${realIdx}`
        : `${layerNames[layerIdx]} · ch #${realIdx}`;
  idEl.textContent = idPrefix;

  if (!entry) {
    kindEl.textContent = layerIdx === 1 ? "Single primitive feature" : "Feature combination";
    kindEl.className = `nn-ins__kind ${layerIdx === 1 ? "is-primitive" : "is-combination"}`;
    rfEl.textContent = "Loading atlas…";
    titleEl.textContent = "Loading neuron representation";
    summaryEl.textContent = `Fetching learned kernels, wiring weights, and 10k ${c.datasetName} selectivity profiles…`;
    liveSec.hidden = true;
    visualsSec.hidden = true;
    selSec.hidden = true;
    inputsSec.hidden = true;
    outputsSec.hidden = true;
    return;
  }

  kindEl.textContent = entry.is_combination
    ? entry.role_badge
    : "Single primitive feature";
  kindEl.className = `nn-ins__kind ${entry.is_combination ? "is-combination" : "is-primitive"}`;
  rfEl.textContent = `RF ${entry.rf}`;
  titleEl.textContent = entry.title;
  summaryEl.textContent = entry.summary;

  // Live "On your drawing" breakdown
  liveSec.hidden = false;
  renderLiveDrawingSpotlight(liveBody, liveMeta, layerIdx, realIdx, atlasClassIdx, entry, st);

  // Learned Reference Visuals Strip (prototype + top-3 activating examples)
  visualsSec.hidden = false;
  visualsEl.innerHTML = "";
  const tileSize = neuronAtlas.tile_size || 28;
  const drawSprite = (ctx, slot) => {
    ctx.fillStyle = "#0f0f10";
    ctx.fillRect(0, 0, tileSize, tileSize);
    if (neuronSpritesImg) {
      ctx.drawImage(
        neuronSpritesImg,
        slot * tileSize,
        entry.sprite_row * tileSize,
        tileSize,
        tileSize,
        0,
        0,
        tileSize,
        tileSize
      );
    }
  };

  if (layerIdx === 1) {
    visualsLabel.textContent = `Learned reference (kernel & ${c.datasetName})`;
    visualsMeta.textContent = `bias ${entry.bias >= 0 ? "+" : ""}${entry.bias.toFixed(2)}`;
    visualsEl.append(
      createInspectorTile("3×3 kernel", (ctx, w, h) => drawConv1KernelCanvas(ctx, w, h, entry.kernel), 54, 54)
    );
    visualsEl.append(createInspectorTile("Prototype", (ctx) => drawSprite(ctx, 0), 28, 28));
    (entry.example_labels || []).slice(0, 3).forEach((lbl, k) => {
      visualsEl.append(
        createInspectorTile(`${c.datasetShort} ${getClassName(lbl)}`, (ctx) => drawSprite(ctx, k + 1), 28, 28)
      );
    });
  } else {
    const mapLabel = `${c.fc1SpatialSize}×${c.fc1SpatialSize}`;
    visualsLabel.textContent = entry.dormant
      ? `Learned reference (${mapLabel} weight map)`
      : `Learned reference (prototype & ${c.datasetName})`;
    visualsMeta.textContent = entry.spatial_focus ? `focus: ${entry.spatial_focus.label}` : "";
    visualsEl.append(
      createInspectorTile(entry.dormant ? "Weight map" : "Prototype", (ctx) => drawSprite(ctx, 0), 28, 28)
    );
    if (entry.example_labels && entry.example_labels.length > 0) {
      entry.example_labels.slice(0, 3).forEach((lbl, k) => {
        visualsEl.append(
          createInspectorTile(`${c.datasetShort} ${getClassName(lbl)}`, (ctx) => drawSprite(ctx, k + 1), 28, 28)
        );
      });
    } else if (entry.dormant) {
      const note = document.createElement("p");
      note.className = "nn-ins__note";
      note.textContent =
        `0% active across 10k ${c.datasetName} test items (dormant ReLU unit). Blue = excitatory weight zone, rose = inhibitory.`;
      visualsEl.append(note);
    }
  }

  // 10-Class Selectivity Bar Chart
  selSec.hidden = false;
  if (selLabel) {
    selLabel.textContent = isFashion
      ? "Garment selectivity (10k Fashion-MNIST)"
      : "Digit selectivity (10k MNIST)";
  }
  activeMeta.textContent =
    layerIdx === 5
      ? `target ${getClassName(atlasClassIdx)}`
      : `active on ${entry.active_pct.toFixed(0)}% of ${c.itemPlural}`;
  barsEl.innerHTML = "";
  barsEl.classList.toggle("is-fashion", isFashion);
  const prefSet = new Set(entry.preferred_digits || []);
  for (let d = 0; d < 10; d++) {
    const val = entry.class_profile ? entry.class_profile[d] || 0 : 0;
    const col = document.createElement("div");
    col.className = `nn-ins__bar-col${prefSet.has(d) ? " is-pref" : ""}`;
    col.title = `${getClassName(d)}: ${Math.round(val * 100)}% of peak class activation`;

    const track = document.createElement("div");
    track.className = "nn-ins__bar-track";
    const fill = document.createElement("div");
    fill.className = "nn-ins__bar-fill";
    fill.style.height = `${Math.round(val * 100)}%`;
    track.append(fill);

    const lbl = document.createElement("span");
    lbl.className = "nn-ins__bar-digit mono";
    lbl.textContent = getShortName(d);

    col.append(track, lbl);
    barsEl.append(col);
  }

  // Upstream wiring ("Combines features from ...")
  inputsSec.hidden = false;
  inputsEl.innerHTML = "";
  const fc1Count = c.layerSizes[4];
  if (layerIdx === 1) {
    inputsLabel.textContent = "Source";
    inputsMeta.textContent = "direct pixel filter";
    const note = document.createElement("div");
    note.className = "nn-ins__note";
    note.textContent =
      "Not a combination of prior features — this neuron convolves its 3×3 kernel directly over raw 28×28 input pixels.";
    inputsEl.append(note);
  } else if (layerIdx === 5 && !isSpecView && st && st.rawEmbedding && neuronAtlas.fc2_weights) {
    const weights = neuronAtlas.fc2_weights[atlasClassIdx];
    const contribs = [];
    for (let k = 0; k < fc1Count; k++) {
      const cv = weights[k] * st.rawEmbedding[k];
      if (Math.abs(cv) > 0.05) contribs.push({ idx: k, c: cv, w: weights[k] });
    }
    const posLive = contribs.filter((x) => x.c > 0).sort((a, b) => b.c - a.c).slice(0, 5);
    const negLive = contribs.filter((x) => x.c < 0).sort((a, b) => a.c - b.c).slice(0, 3);
    const liveChips = [...posLive, ...negLive];

    inputsLabel.textContent = "Live FC1 drivers on your drawing";
    inputsMeta.textContent = "w × emb · click to trace";
    if (liveChips.length > 0) {
      liveChips.forEach(({ idx, c: cv }) => {
        const fcMeta = neuronAtlas.layers["4"] ? neuronAtlas.layers["4"][idx] : null;
        inputsEl.append(
          createWiringChip({
            layer: 4,
            idx,
            sign: cv >= 0 ? "+" : "−",
            text: `FC1 #${idx}`,
            subText: `${cv >= 0 ? "+" : ""}${cv.toFixed(1)}`,
            title: fcMeta ? `${fcMeta.title} (live logit contribution ${cv.toFixed(2)})` : `FC1 #${idx}`,
          })
        );
      });
    } else {
      (entry.top_inputs || []).forEach((lnk) => {
        const fcMeta = neuronAtlas.layers["4"] ? neuronAtlas.layers["4"][lnk.idx] : null;
        inputsEl.append(
          createWiringChip({
            layer: lnk.layer,
            idx: lnk.idx,
            sign: lnk.w >= 0 ? "+" : "−",
            text: `FC1 #${lnk.idx}`,
            subText: `${lnk.w >= 0 ? "+" : ""}${lnk.w.toFixed(2)}`,
            title: fcMeta ? fcMeta.title : `FC1 #${lnk.idx}`,
          })
        );
      });
    }
  } else {
    const prevName = layerNames[layerIdx - 1];
    inputsLabel.textContent = `Combines ${prevName} features`;
    inputsMeta.textContent = "click to trace";
    (entry.top_inputs || []).forEach((lnk) => {
      const srcMeta =
        neuronAtlas.layers[String(lnk.layer)] ? neuronAtlas.layers[String(lnk.layer)][lnk.idx] : null;
      const liveSrc = getLiveNeuronActivation(lnk.layer, lnk.idx);
      const subParts = [];
      if (lnk.region && lnk.region !== "full-digit" && lnk.region !== "full-frame" && lnk.region !== "diffuse") {
        subParts.push(lnk.region);
      } else if (liveSrc !== null && liveSrc > 0.15) {
        subParts.push(`${Math.round(liveSrc * 100)}%`);
      }
      inputsEl.append(
        createWiringChip({
          layer: lnk.layer,
          idx: lnk.idx,
          sign: lnk.w >= 0 ? "+" : "−",
          text: `${prevName} #${lnk.idx}`,
          subText: subParts.join(" · "),
          title: srcMeta ? `${srcMeta.title} (net weight ${lnk.w >= 0 ? "+" : ""}${lnk.w.toFixed(2)})` : "",
        })
      );
    });
  }

  // Downstream wiring ("Feeds into ..." / "Votes on ...")
  if (layerIdx === 5 || !entry.top_outputs || entry.top_outputs.length === 0) {
    outputsSec.hidden = true;
  } else {
    outputsSec.hidden = false;
    outputsEl.innerHTML = "";
    const nextName = layerNames[layerIdx + 1];
    outputsLabel.textContent =
      layerIdx === 4 ? `Votes on Output ${c.itemPlural}` : `Feeds into ${nextName}`;
    outputsMeta.textContent = "click to trace";
    entry.top_outputs.forEach((lnk) => {
      // If in Specialist view and lnk.layer === 5, only focus classes {0,4,6} are clickable on graph
      let targetIdx = lnk.idx;
      let clickableLayer = lnk.layer;
      if (lnk.layer === 5 && isSpecView) {
        const focusPos = FASHION_FOCUS_IDS.indexOf(lnk.idx);
        if (focusPos >= 0) {
          targetIdx = focusPos;
        } else {
          clickableLayer = null;
        }
      }
      const dstMeta =
        neuronAtlas.layers[String(lnk.layer)] ? neuronAtlas.layers[String(lnk.layer)][lnk.idx] : null;
      const labelTxt =
        lnk.layer === 5
          ? isFashion
            ? getClassName(lnk.idx)
            : `Digit ${lnk.idx}`
          : `${nextName} #${lnk.idx}`;
      const subTxt = lnk.layer === 5 ? `${lnk.w >= 0 ? "+" : ""}${lnk.w.toFixed(2)}` : "";
      const chip = createWiringChip({
        layer: clickableLayer !== null ? clickableLayer : 4,
        idx: clickableLayer !== null ? targetIdx : realIdx,
        sign: lnk.w >= 0 ? "+" : "−",
        text: labelTxt,
        subText: subTxt,
        title: dstMeta ? `${dstMeta.title} (weight ${lnk.w >= 0 ? "+" : ""}${lnk.w.toFixed(2)})` : "",
      });
      if (clickableLayer === null) {
        chip.disabled = true;
        chip.style.opacity = "0.55";
        chip.style.cursor = "default";
      }
      outputsEl.append(chip);
    });
  }
}

if (nnInspectorEl) {
  nnInspectorEl.addEventListener("pointerdown", (e) => e.stopPropagation());
  nnInspectorEl.addEventListener("wheel", (e) => e.stopPropagation(), { passive: true });
}

if (nnInsCloseBtn && nnGraph) {
  nnInsCloseBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    nnGraph.selectNeuron(null);
  });
}

window.addEventListener("keydown", (e) => {
  if (
    e.key === "Escape" &&
    currentNeuronSelection &&
    nnGraph &&
    document.fullscreenElement !== nnGraphWrap &&
    !(nnGraphWrap && nnGraphWrap.classList.contains("is-fullscreen"))
  ) {
    nnGraph.selectNeuron(null);
  }
});

// ---------------------------------------------------------------------------
// 9. Boot
// ---------------------------------------------------------------------------
syncStaticModeCopy();
if (nnGraph) nnGraph.setArchitecture(getActiveArchConfig());
clearAll();
initSmoothScrollAndAnimations();
ensureModeLoaded("digits");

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
