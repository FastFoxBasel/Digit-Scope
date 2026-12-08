/* DigitScope v0.1 — Lenis + GSAP ScrollTrigger + Client-Side ONNX Inference */

const MNIST_MEAN = 0.1307;
const MNIST_STD = 0.3081;
const MODEL_URL = "./models/baseline.onnx";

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
    gsap.ticker.add((time) => {
      lenisInstance.raf(time * 1000);
    });
    gsap.ticker.lagSmoothing(0);
    lenisInstance.stop();
  }

  // Smooth anchor scrolling via Lenis (or native fallback)
  document.querySelectorAll("[data-scroll-to]").forEach((link) => {
    link.addEventListener("click", (e) => {
      const target = link.getAttribute("data-scroll-to");
      if (!target) return;
      e.preventDefault();
      if (lenisInstance) {
        lenisInstance.scrollTo(target, { offset: -24 });
      } else {
        document.querySelector(target)?.scrollIntoView({ behavior: "smooth" });
      }
    });
  });

  // Top scroll progress bar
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

  // Hold hero elements invisible until the 3s intro tunnel dissolves
  gsap.set(".js-hero-reveal", { y: 28, opacity: 0 });

  // Section reveals
  gsap.utils.toArray(".js-reveal").forEach((el) => {
    gsap.from(el, {
      y: 34,
      opacity: 0,
      duration: 0.75,
      ease: "power2.out",
      scrollTrigger: {
        trigger: el,
        start: "top 86%",
        once: true,
      },
    });
  });

  // Staggered roadmap cards
  gsap.from(".js-story-card", {
    y: 42,
    opacity: 0,
    duration: 0.75,
    stagger: 0.14,
    ease: "power3.out",
    scrollTrigger: {
      trigger: ".story-grid",
      start: "top 84%",
      once: true,
    },
  });
}

function playHeroReveal() {
  if (lenisInstance) {
    lenisInstance.start();
  }
  if (typeof gsap !== "undefined") {
    gsap.to(".js-hero-reveal", {
      y: 0,
      opacity: 1,
      duration: 0.85,
      stagger: 0.08,
      ease: "power3.out",
      overwrite: "auto",
    });
  }
  if (typeof ScrollTrigger !== "undefined") {
    ScrollTrigger.refresh();
  }
}

// ---------------------------------------------------------------------------
// 2. Probability Bar UI Setup
// ---------------------------------------------------------------------------
const probListEl = document.getElementById("prob-list");
const probRows = [];

for (let digit = 0; digit < 10; digit++) {
  const row = document.createElement("div");
  row.className = "prob-row";
  row.innerHTML = `
    <span class="prob-row__digit mono">${digit}</span>
    <div class="prob-row__track"><div class="prob-row__fill"></div></div>
    <span class="prob-row__pct mono">0.0%</span>
  `;
  probListEl.appendChild(row);
  probRows.push({
    row,
    fill: row.querySelector(".prob-row__fill"),
    pct: row.querySelector(".prob-row__pct"),
  });
}

// ---------------------------------------------------------------------------
// 3. ONNX Runtime Web Session
// ---------------------------------------------------------------------------
let session = null;
let isInferring = false;
let pendingInference = false;

const statusPillEl = document.getElementById("model-status");
const statusTextEl = document.getElementById("model-status-text");
const latencyEl = document.getElementById("latency-readout");
const heroLatencyEl = document.getElementById("hero-latency");
const predDigitEl = document.getElementById("pred-digit");
const predConfEl = document.getElementById("pred-conf");
const predEntropyEl = document.getElementById("pred-entropy");
const predLogitEl = document.getElementById("pred-logit");

async function loadModel() {
  if (window.location.protocol === "file:") {
    statusPillEl.classList.add("is-error");
    statusTextEl.textContent = "Serve via http.server";
    document.getElementById("lab-callout").innerHTML =
      'Browsers block loading ONNX over <code>file://</code>. Run <code>python -m http.server 8000 --directory web</code> and open <code>http://localhost:8000</code>.';
    return;
  }

  try {
    ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
    ort.env.wasm.numThreads = 1;

    session = await ort.InferenceSession.create(MODEL_URL, {
      executionProviders: ["wasm"],
    });

    statusPillEl.classList.add("is-ready");
    statusTextEl.textContent = "BaselineCNN Ready · WASM";
  } catch (err) {
    console.error("Failed to load ONNX model:", err);
    statusPillEl.classList.add("is-error");
    statusTextEl.textContent = "Model load failed";
  }
}

function softmax(logits) {
  let maxVal = -Infinity;
  for (let i = 0; i < logits.length; i++) {
    if (logits[i] > maxVal) maxVal = logits[i];
  }
  const exps = new Float32Array(logits.length);
  let sum = 0;
  for (let i = 0; i < logits.length; i++) {
    const e = Math.exp(logits[i] - maxVal);
    exps[i] = e;
    sum += e;
  }
  for (let i = 0; i < logits.length; i++) {
    exps[i] /= sum;
  }
  return exps;
}

function shannonEntropy(probs) {
  let h = 0;
  for (let i = 0; i < probs.length; i++) {
    const p = probs[i];
    if (p > 1e-12) h -= p * Math.log(p);
  }
  return h;
}

// ---------------------------------------------------------------------------
// 4. Canvas Drawing, 28x28 Tensor Extraction & Live Inference
// ---------------------------------------------------------------------------
const drawCanvas = document.getElementById("draw-canvas");
const drawCtx = drawCanvas.getContext("2d", { willReadFrequently: true });
const previewCanvas = document.getElementById("preview-canvas");
const previewCtx = previewCanvas.getContext("2d", { willReadFrequently: true });
const canvasHintEl = document.getElementById("canvas-hint");
const brushSlider = document.getElementById("brush-size");
const brushValueEl = document.getElementById("brush-value");

let isDrawing = false;
let hasInk = false;
let lastPt = null;

function resetCanvas() {
  drawCtx.fillStyle = "#000000";
  drawCtx.fillRect(0, 0, drawCanvas.width, drawCanvas.height);
  previewCtx.fillStyle = "#000000";
  previewCtx.fillRect(0, 0, 28, 28);
  hasInk = false;
  canvasHintEl.classList.remove("is-hidden");
  resetReadout();
}

function resetReadout() {
  predDigitEl.textContent = "—";
  predConfEl.textContent = "—";
  predEntropyEl.textContent = "—";
  predLogitEl.textContent = "—";
  latencyEl.textContent = "— ms";
  probRows.forEach(({ row, fill, pct }) => {
    row.classList.remove("is-top");
    fill.style.width = "0%";
    pct.textContent = "0.0%";
  });
}

function getCanvasPoint(e) {
  const rect = drawCanvas.getBoundingClientRect();
  return {
    x: ((e.clientX - rect.left) / rect.width) * drawCanvas.width,
    y: ((e.clientY - rect.top) / rect.height) * drawCanvas.height,
  };
}

function strokeLine(a, b) {
  drawCtx.strokeStyle = "#ffffff";
  drawCtx.lineWidth = Number(brushSlider.value);
  drawCtx.lineCap = "round";
  drawCtx.lineJoin = "round";
  drawCtx.beginPath();
  drawCtx.moveTo(a.x, a.y);
  drawCtx.lineTo(b.x, b.y);
  drawCtx.stroke();
}

function extractNormalizedTensor() {
  previewCtx.fillStyle = "#000000";
  previewCtx.fillRect(0, 0, 28, 28);
  previewCtx.imageSmoothingEnabled = true;
  previewCtx.imageSmoothingQuality = "high";
  previewCtx.drawImage(drawCanvas, 0, 0, 28, 28);

  const imgData = previewCtx.getImageData(0, 0, 28, 28).data;
  const tensorData = new Float32Array(28 * 28);

  for (let i = 0; i < 28 * 28; i++) {
    const gray = imgData[i * 4] / 255.0;
    tensorData[i] = (gray - MNIST_MEAN) / MNIST_STD;
  }
  return tensorData;
}

async function scheduleInference() {
  if (!session || !hasInk) return;
  if (isInferring) {
    pendingInference = true;
    return;
  }

  isInferring = true;
  pendingInference = false;

  try {
    const tensorData = extractNormalizedTensor();
    const inputTensor = new ort.Tensor("float32", tensorData, [1, 1, 28, 28]);

    const t0 = performance.now();
    const outputs = await session.run({ [session.inputNames[0]]: inputTensor });
    const elapsedMs = performance.now() - t0;

    const logits = outputs[session.outputNames[0]].data;
    const probs = softmax(logits);
    const entropy = shannonEntropy(probs);

    let bestDigit = 0;
    for (let i = 1; i < 10; i++) {
      if (probs[i] > probs[bestDigit]) bestDigit = i;
    }

    predDigitEl.textContent = String(bestDigit);
    predConfEl.textContent = `${(probs[bestDigit] * 100).toFixed(1)}%`;
    predEntropyEl.textContent = entropy.toFixed(2);
    predLogitEl.textContent = logits[bestDigit].toFixed(2);
    latencyEl.textContent = `${elapsedMs.toFixed(2)} ms`;
    heroLatencyEl.textContent = `${elapsedMs.toFixed(1)} ms`;

    for (let i = 0; i < 10; i++) {
      const pctVal = probs[i] * 100;
      probRows[i].fill.style.width = `${pctVal.toFixed(1)}%`;
      probRows[i].pct.textContent = `${pctVal.toFixed(1)}%`;
      probRows[i].row.classList.toggle("is-top", i === bestDigit);
    }
  } catch (err) {
    console.error("Inference error:", err);
  } finally {
    isInferring = false;
    if (pendingInference) {
      scheduleInference();
    }
  }
}

drawCanvas.addEventListener("pointerdown", (e) => {
  drawCanvas.setPointerCapture(e.pointerId);
  isDrawing = true;
  hasInk = true;
  canvasHintEl.classList.add("is-hidden");
  lastPt = getCanvasPoint(e);
  strokeLine(lastPt, { x: lastPt.x + 0.01, y: lastPt.y + 0.01 });
  scheduleInference();
});

drawCanvas.addEventListener("pointermove", (e) => {
  if (!isDrawing) return;
  const pt = getCanvasPoint(e);
  strokeLine(lastPt, pt);
  lastPt = pt;
  scheduleInference();
});

function endStroke() {
  if (!isDrawing) return;
  isDrawing = false;
  lastPt = null;
  scheduleInference();
}

drawCanvas.addEventListener("pointerup", endStroke);
drawCanvas.addEventListener("pointercancel", endStroke);

document.getElementById("clear-btn").addEventListener("click", resetCanvas);
brushSlider.addEventListener("input", () => {
  brushValueEl.textContent = `${brushSlider.value}px`;
});

// ---------------------------------------------------------------------------
// 5. 1-Click Challenge Presets
// ---------------------------------------------------------------------------
function drawPreset(name) {
  resetCanvas();
  hasInk = true;
  canvasHintEl.classList.add("is-hidden");

  drawCtx.save();
  drawCtx.strokeStyle = "#ffffff";
  drawCtx.lineCap = "round";
  drawCtx.lineJoin = "round";
  drawCtx.lineWidth = 20;

  if (name === "clean7") {
    drawCtx.beginPath();
    drawCtx.moveTo(78, 72);
    drawCtx.lineTo(205, 72);
    drawCtx.lineTo(126, 218);
    drawCtx.stroke();
  } else if (name === "tilted7") {
    drawCtx.translate(140, 140);
    drawCtx.rotate((32 * Math.PI) / 180);
    drawCtx.translate(-140, -140);
    drawCtx.beginPath();
    drawCtx.moveTo(82, 74);
    drawCtx.lineTo(202, 74);
    drawCtx.lineTo(128, 216);
    drawCtx.stroke();
  } else if (name === "offcenter6") {
    drawCtx.lineWidth = 17;
    drawCtx.beginPath();
    drawCtx.moveTo(94, 42);
    drawCtx.quadraticCurveTo(42, 78, 48, 134);
    drawCtx.arc(76, 132, 28, Math.PI, Math.PI * 3);
    drawCtx.stroke();
  } else if (name === "smiley") {
    drawCtx.lineWidth = 14;
    // Eyes
    drawCtx.beginPath();
    drawCtx.arc(102, 102, 8, 0, Math.PI * 2);
    drawCtx.fillStyle = "#ffffff";
    drawCtx.fill();
    drawCtx.beginPath();
    drawCtx.arc(178, 102, 8, 0, Math.PI * 2);
    drawCtx.fill();
    // Smile arc
    drawCtx.beginPath();
    drawCtx.arc(140, 144, 58, 0.18 * Math.PI, 0.82 * Math.PI);
    drawCtx.stroke();
    // Outer ring
    drawCtx.beginPath();
    drawCtx.arc(140, 140, 96, 0, Math.PI * 2);
    drawCtx.stroke();
  } else if (name === "letterA") {
    drawCtx.lineWidth = 18;
    drawCtx.beginPath();
    drawCtx.moveTo(72, 220);
    drawCtx.lineTo(140, 58);
    drawCtx.lineTo(208, 220);
    drawCtx.moveTo(96, 162);
    drawCtx.lineTo(184, 162);
    drawCtx.stroke();
  }

  drawCtx.restore();
  scheduleInference();
}

document.querySelectorAll("[data-preset]").forEach((btn) => {
  btn.addEventListener("click", () => drawPreset(btn.getAttribute("data-preset")));
});

// Boot: preload ONNX in background while the 3-second MNIST paper tunnel runs
resetCanvas();
initSmoothScrollAndAnimations();
loadModel();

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
