/* FeatureScope — Interactive Glass-Box 6-Layer CNN X-Ray Renderer
 * Visualizes REAL live activations from hardened_glassbox.onnx (Digits) or
 * fashion_glassbox.onnx (Fashion Base Large CNN & Weighted Specialist):
 *   Digits:  Input(784) -> Conv1(24) -> Conv2+P(24) -> Conv3+P(48) -> FC1(64) -> Output(10)
 *   Fashion: Input(784) -> Block1(32) -> Block2(64) -> Block3(128) -> FC1(256) -> Output(10 or 3)
 */

(function (root) {
  const FILTER_PALETTE = [
    [244, 114, 182], // 0: rose
    [52, 211, 153],  // 1: emerald
    [56, 189, 248],  // 2: sky cyan
    [250, 204, 21],  // 3: amber yellow
    [251, 146, 60],  // 4: coral orange
    [167, 139, 250], // 5: violet
    [45, 212, 191],  // 6: teal
    [248, 113, 113], // 7: warm red
  ];

  // Monochrome hidden-layer tone shared by Conv1/Conv2/Conv3 and FC1 emb in the X-Ray graph
  const NEUTRAL_HIDDEN_COLOR = [161, 161, 166];

  function rgbCss(rgb, alpha = 1) {
    return `rgba(${rgb[0]}, ${rgb[1]}, ${rgb[2]}, ${alpha})`;
  }

  function renderGrayDigit(canvas, img01) {
    const ctx = canvas.getContext("2d");
    const img = ctx.createImageData(28, 28);
    for (let i = 0; i < 784; i++) {
      const v = Math.round(Math.max(0, Math.min(1, img01[i])) * 255);
      img.data[i * 4] = v;
      img.data[i * 4 + 1] = v;
      img.data[i * 4 + 2] = v;
      img.data[i * 4 + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
  }

  function renderColoredDecomposition(canvas, img01, convFlat, spatialSize, batchIdx) {
    const ctx = canvas.getContext("2d");
    if (!convFlat) {
      renderGrayDigit(canvas, img01);
      return;
    }

    const plane = spatialSize * spatialSize;
    const baseOffset = batchIdx * 8 * plane;
    const pre = window.DigitScopePreprocess;

    const channels28 = [];
    for (let ch = 0; ch < 8; ch++) {
      const slice = convFlat.subarray(baseOffset + ch * plane, baseOffset + (ch + 1) * plane);
      const up =
        spatialSize === 28 || !pre
          ? slice
          : pre.bilinearResize(slice, spatialSize, spatialSize, 28, 28);

      let maxV = 1e-4;
      let sumV = 0;
      for (let i = 0; i < 784; i++) {
        const v = up[i];
        if (v > maxV) maxV = v;
        sumV += v;
      }
      const floor = (sumV / 784) * 0.45;
      const norm = new Float32Array(784);
      for (let i = 0; i < 784; i++) {
        norm[i] = Math.max(0, up[i] - floor) / maxV;
      }
      channels28.push(norm);
    }

    const out = ctx.createImageData(28, 28);
    for (let i = 0; i < 784; i++) {
      const ink = Math.max(0, Math.min(1, img01[i]));
      if (ink < 0.05) {
        out.data[i * 4] = 15;
        out.data[i * 4 + 1] = 15;
        out.data[i * 4 + 2] = 16;
        out.data[i * 4 + 3] = 255;
        continue;
      }

      let bestCh = 0;
      let bestVal = -1;
      let secondCh = 1;
      let secondVal = -1;
      for (let ch = 0; ch < 8; ch++) {
        const v = channels28[ch][i];
        if (v > bestVal) {
          secondCh = bestCh;
          secondVal = bestVal;
          bestCh = ch;
          bestVal = v;
        } else if (v > secondVal) {
          secondCh = ch;
          secondVal = v;
        }
      }

      const c1 = FILTER_PALETTE[bestCh];
      const c2 = FILTER_PALETTE[secondCh];
      const mixRatio =
        secondVal > 0 && bestVal > 0 ? Math.min(0.32, (secondVal / bestVal) * 0.28) : 0;
      const r = c1[0] * (1 - mixRatio) + c2[0] * mixRatio;
      const g = c1[1] * (1 - mixRatio) + c2[1] * mixRatio;
      const b = c1[2] * (1 - mixRatio) + c2[2] * mixRatio;

      const brightness = 0.35 + 0.65 * ink;
      const whiteLift = Math.max(0, (ink - 0.82) * 1.4);
      out.data[i * 4] = Math.round(Math.min(255, r * brightness + whiteLift * 70));
      out.data[i * 4 + 1] = Math.round(Math.min(255, g * brightness + whiteLift * 70));
      out.data[i * 4 + 2] = Math.round(Math.min(255, b * brightness + whiteLift * 70));
      out.data[i * 4 + 3] = 255;
    }
    ctx.putImageData(out, 0, 0);
  }

  function normalizeVector(flat, offset, length) {
    const out = new Float32Array(length);
    if (!flat) return out;
    let maxV = 1e-4;
    for (let i = 0; i < length; i++) {
      const v = Math.max(0, flat[offset + i]);
      out[i] = v;
      if (v > maxV) maxV = v;
    }
    for (let i = 0; i < length; i++) {
      out[i] = Math.min(1, out[i] / maxV);
    }
    return out;
  }

  function sampleInputNodes(img01) {
    const vals = new Float32Array(14);
    if (!img01) return vals;
    const rowRanges = [
      [3, 6], [6, 8], [8, 10], [10, 12], [12, 13], [13, 14], [14, 15],
      [15, 16], [16, 17], [17, 19], [19, 21], [21, 23], [23, 25], [25, 27],
    ];
    for (let n = 0; n < 14; n++) {
      const [r0, r1] = rowRanges[n];
      let peak = 0;
      let sum = 0;
      let cnt = 0;
      for (let r = r0; r < r1; r++) {
        for (let c = 4; c < 24; c++) {
          const v = img01[r * 28 + c];
          sum += v;
          if (v > peak) peak = v;
          cnt++;
        }
      }
      vals[n] = Math.min(1, 0.55 * peak + 0.45 * (sum / Math.max(1, cnt)) * 2.5);
    }
    return vals;
  }

  /**
   * Pick 16 representative indices (8 from first half + 8 from second half) for sampled columns (>24 nodes).
   */
  const splitIndexCache = new Map();
  function pickSplitIndices(total, halfCount = 8) {
    const key = `${total}:${halfCount}`;
    if (splitIndexCache.has(key)) return splitIndexCache.get(key);
    const indices = [];
    const half = Math.floor(total / 2);
    const stepA = Math.max(1, Math.floor(half / halfCount));
    for (let i = 0; i < halfCount; i++) {
      indices.push(Math.min(half - 1, i * stepA));
    }
    const rem = total - half;
    const stepB = Math.max(1, Math.floor(rem / halfCount));
    for (let i = 0; i < halfCount; i++) {
      indices.push(Math.min(total - 1, half + i * stepB));
    }
    splitIndexCache.set(key, indices);
    return indices;
  }

  const DEFAULT_DIGITS_ARCH = {
    mode: "digits",
    modelName: "HardenedCNN",
    itemWord: "Digit",
    showUmapCallout: true,
    umapCalloutText: "↳ UMAP",
    hasTextOutputLabels: false,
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
        title: "Conv1",
        compactSub: "24@28×28",
        expandedSub: "all 24 @ 28×28",
        count: 24,
        fixedColor: NEUTRAL_HIDDEN_COLOR,
        labelPrefix: "CONV1 ch",
        spatialText: "28×28",
      },
      {
        key: "conv2",
        title: "Conv2+P",
        compactSub: "24@14×14",
        expandedSub: "all 24 @ 14×14",
        count: 24,
        fixedColor: NEUTRAL_HIDDEN_COLOR,
        labelPrefix: "CONV2+Pool ch",
        spatialText: "14×14",
      },
      {
        key: "conv3",
        title: "Conv3+P",
        compactSub: "48@7×7",
        expandedSub: "all 48 @ 7×7",
        count: 48,
        fixedColor: NEUTRAL_HIDDEN_COLOR,
        labelPrefix: "CONV3+Pool ch",
        spatialText: "7×7",
      },
      {
        key: "fc1",
        title: "FC1 emb",
        compactSub: "64-dim",
        expandedSub: "all 64 dims",
        count: 64,
        fixedColor: NEUTRAL_HIDDEN_COLOR,
        labelPrefix: "FC1 emb",
        spatialText: "64-dim",
      },
      {
        key: "output",
        title: "Output",
        compactSub: "0–9",
        expandedSub: "0–9",
        count: 10,
        outputLabels: ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"],
        outputFullLabels: [
          "Output digit 0",
          "Output digit 1",
          "Output digit 2",
          "Output digit 3",
          "Output digit 4",
          "Output digit 5",
          "Output digit 6",
          "Output digit 7",
          "Output digit 8",
          "Output digit 9",
        ],
      },
    ],
  };

  function computeHiddenRadius(count, spanY, expanded, dpr) {
    if (!expanded) {
      if (count <= 16) return Math.max(4.0 * dpr, Math.min(6.4 * dpr, spanY / 42));
      return Math.max(3.2 * dpr, Math.min(5.2 * dpr, spanY / 56));
    }
    const denom = Math.max(1, count - 1);
    if (count <= 24) return Math.max(3.6 * dpr, Math.min(7.5 * dpr, (spanY / denom) * 0.34));
    if (count <= 32) return Math.max(2.6 * dpr, Math.min(6.2 * dpr, (spanY / denom) * 0.35));
    if (count <= 48) return Math.max(2.1 * dpr, Math.min(5.2 * dpr, (spanY / denom) * 0.36));
    if (count <= 64) return Math.max(1.8 * dpr, Math.min(4.1 * dpr, (spanY / denom) * 0.36));
    if (count <= 128) return Math.max(1.3 * dpr, Math.min(2.6 * dpr, (spanY / denom) * 0.38));
    // 256 nodes in fullscreen: tiny crisp radii >= 1.1*dpr
    return Math.max(1.1 * dpr, Math.min(1.85 * dpr, (spanY / denom) * 0.4));
  }

  // -------------------------------------------------------------------------
  // Interactive 6-Layer Config-Driven CNN Graph View
  // -------------------------------------------------------------------------
  class NetworkGraphView {
    constructor(canvas, options = {}) {
      this.canvas = canvas;
      this.ctx = canvas.getContext("2d");
      this.arch = DEFAULT_DIGITS_ARCH;
      this.state = null;
      this.isExpanded = false;
      this.hoverNode = null;
      this.selectedNode = null; // { layerIdx, realIdx }
      this.onSelect = typeof options.onSelect === "function" ? options.onSelect : null;
      this.nodesByLayer = [];
      this.ellipsisPoints = [];
      this.pulsePhase = 0;
      this.lastTime = performance.now();
      this.rafId = 0;

      this._bindInteractions();
      this._startLoop();
    }

    setArchitecture(config) {
      this.arch = config || DEFAULT_DIGITS_ARCH;
      this.hoverNode = null;
      this.canvas.style.cursor = "default";
      // Clear selection if selected index is out of bounds for the new architecture
      if (this.selectedNode) {
        const lSpec = this.arch.layers[this.selectedNode.layerIdx];
        const maxIdx = lSpec ? (lSpec.isInput ? 14 : lSpec.count) : 0;
        if (this.selectedNode.realIdx >= maxIdx) {
          this.selectedNode = null;
          if (this.onSelect) this.onSelect(null);
        }
      }
      this.draw();
    }

    setState(nextState) {
      // nextState: { img01, conv1Energy, conv2Energy, conv3Energy, embedding, rawEmbedding, probs, digitIdx, totalDigits, predLabel, ... }
      this.state = nextState;
    }

    setExpanded(expanded) {
      const next = Boolean(expanded);
      if (this.isExpanded === next) return;
      this.isExpanded = next;
      this.hoverNode = null;
      this.canvas.style.cursor = "default";
      this.draw();
    }

    selectNeuron(layerIdx, realIdx = null, { notify = true } = {}) {
      if (layerIdx === null || layerIdx === undefined || realIdx === null || realIdx === undefined) {
        this.selectedNode = null;
      } else {
        this.selectedNode = { layerIdx: Number(layerIdx), realIdx: Number(realIdx) };
      }
      this.draw();
      if (notify && this.onSelect) {
        this.onSelect(this.selectedNode ? { ...this.selectedNode } : null);
      }
    }

    _moveSelection(direction) {
      const layers = this.nodesByLayer;
      if (!layers.length) return;

      let layerIdx = this.selectedNode ? this.selectedNode.layerIdx : -1;
      let nodeIdx = -1;
      const selectedLayer = layers[layerIdx];
      if (selectedLayer && selectedLayer.length && this.selectedNode) {
        nodeIdx = selectedLayer.findIndex((node) => node.realIdx === this.selectedNode.realIdx);
        if (nodeIdx < 0) {
          nodeIdx = selectedLayer.reduce(
            (bestIdx, node, idx) =>
              Math.abs(node.realIdx - this.selectedNode.realIdx) <
              Math.abs(selectedLayer[bestIdx].realIdx - this.selectedNode.realIdx)
                ? idx
                : bestIdx,
            0
          );
        }
      }

      if (nodeIdx < 0) {
        layerIdx = layers[1] && layers[1].length ? 1 : layers.findIndex((layer) => layer.length > 0);
        if (layerIdx < 0) return;
        nodeIdx = Math.floor((layers[layerIdx].length - 1) / 2);
      }

      if (direction.layer !== 0) {
        const targetLayerIdx = layerIdx + direction.layer;
        const targetLayer = layers[targetLayerIdx];
        if (!targetLayer || !targetLayer.length) return;

        const current = layers[layerIdx][nodeIdx];
        let bestIdx = 0;
        let bestStrength = -1;
        // Match rendered link strength; ties use neuron index, not screen position.
        for (let idx = 0; idx < targetLayer.length; idx++) {
          const candidate = targetLayer[idx];
          const strength = Math.max(0, current.act) * Math.max(0, candidate.act);
          if (
            strength > bestStrength ||
            (strength === bestStrength && candidate.realIdx < targetLayer[bestIdx].realIdx)
          ) {
            bestIdx = idx;
            bestStrength = strength;
          }
        }
        layerIdx = targetLayerIdx;
        nodeIdx = bestIdx;
      } else {
        const targetNodeIdx = nodeIdx + direction.vertical;
        if (targetNodeIdx < 0 || targetNodeIdx >= layers[layerIdx].length) return;
        nodeIdx = targetNodeIdx;
      }

      this.selectNeuron(layerIdx, layers[layerIdx][nodeIdx].realIdx);
    }

    _hitTest(clientX, clientY) {
      const rect = this.canvas.getBoundingClientRect();
      if (!rect.width || !rect.height) return null;
      const mx = ((clientX - rect.left) / rect.width) * this.canvas.width;
      const my = ((clientY - rect.top) / rect.height) * this.canvas.height;
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      let found = null;
      let bestDistSq = Infinity;

      for (let l = 0; l < this.nodesByLayer.length; l++) {
        const layerLen = this.nodesByLayer[l].length;
        const minHit = layerLen >= 128 ? 4.5 * dpr : 8 * dpr;
        for (let n = 0; n < layerLen; n++) {
          const node = this.nodesByLayer[l][n];
          const dx = mx - node.x;
          const dy = my - node.y;
          const hitR = Math.max(node.r + (layerLen >= 128 ? 2.5 : 4.5) * dpr, minHit);
          const distSq = dx * dx + dy * dy;
          if (distSq <= hitR * hitR && distSq < bestDistSq) {
            bestDistSq = distSq;
            found = { layerIdx: l, nodeIdx: n, realIdx: node.realIdx };
          }
        }
      }
      return found;
    }

    _bindInteractions() {
      this.canvas.addEventListener("pointermove", (e) => {
        const found = this._hitTest(e.clientX, e.clientY);
        this.hoverNode = found;
        this.canvas.style.cursor = found ? "pointer" : "default";
      });

      this.canvas.addEventListener("pointerleave", () => {
        this.hoverNode = null;
        this.canvas.style.cursor = "default";
      });

      this.canvas.addEventListener("keydown", (e) => {
        const key = e.key.toLowerCase();
        const direction = {
          arrowup: { layer: 0, vertical: -1 },
          w: { layer: 0, vertical: -1 },
          arrowdown: { layer: 0, vertical: 1 },
          s: { layer: 0, vertical: 1 },
          arrowleft: { layer: -1, vertical: 0 },
          a: { layer: -1, vertical: 0 },
          arrowright: { layer: 1, vertical: 0 },
          d: { layer: 1, vertical: 0 },
        }[key];
        if (!direction || e.altKey || e.ctrlKey || e.metaKey) return;
        e.preventDefault();
        this.hoverNode = null;
        this.canvas.style.cursor = "default";
        this._moveSelection(direction);
      });

      // Left-click selects a neuron to inspect what it represents; clicking it again or empty canvas clears selection
      this.canvas.addEventListener("pointerdown", (e) => {
        if (e.button !== 0) return;
        this.canvas.focus({ preventScroll: true });
        const found = this._hitTest(e.clientX, e.clientY);
        if (found) {
          if (
            this.selectedNode &&
            this.selectedNode.layerIdx === found.layerIdx &&
            this.selectedNode.realIdx === found.realIdx
          ) {
            this.selectNeuron(null);
          } else {
            this.selectNeuron(found.layerIdx, found.realIdx);
          }
        } else if (this.selectedNode) {
          this.selectNeuron(null);
        }
      });
    }

    _startLoop() {
      const tick = (now) => {
        const dt = Math.min(0.05, (now - this.lastTime) / 1000);
        this.lastTime = now;
        this.pulsePhase = (this.pulsePhase + dt * 0.78) % 1;
        this.draw();
        this.rafId = requestAnimationFrame(tick);
      };
      this.rafId = requestAnimationFrame(tick);
    }

    draw() {
      const canvas = this.canvas;
      const ctx = this.ctx;
      const cssW = canvas.clientWidth;
      const cssH = canvas.clientHeight;
      if (!cssW || !cssH) return;

      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const targetW = Math.round(cssW * dpr);
      const targetH = Math.round(cssH * dpr);
      if (canvas.width !== targetW || canvas.height !== targetH) {
        canvas.width = targetW;
        canvas.height = targetH;
      }

      const W = canvas.width;
      const H = canvas.height;
      const expanded = this.isExpanded;
      const arch = this.arch || DEFAULT_DIGITS_ARCH;
      const specs = arch.layers;

      ctx.fillStyle = "#0f0f10";
      ctx.fillRect(0, 0, W, H);

      const st = this.state;
      const outCount = specs[5].count;
      const inputActs = st ? sampleInputNodes(st.img01) : new Float32Array(14);
      const layerActs = [
        inputActs,
        st && st.conv1Energy ? st.conv1Energy : new Float32Array(specs[1].count),
        st && st.conv2Energy ? st.conv2Energy : new Float32Array(specs[2].count),
        st && st.conv3Energy ? st.conv3Energy : new Float32Array(specs[3].count),
        st && st.embedding ? st.embedding : new Float32Array(specs[4].count),
        st && st.probs ? st.probs : new Float32Array(outCount),
      ];

      let winnerIdx = -1;
      if (st && layerActs[5]) {
        let best = -1;
        for (let i = 0; i < outCount; i++) {
          if (layerActs[5][i] > best) {
            best = layerActs[5][i];
            winnerIdx = i;
          }
        }
      }

      // 6 columns with dynamic right margin when multi-character output labels (e.g. "T-shirt/top 98%") are drawn
      const outSpec = specs[5];
      const outLabels = outSpec.outputLabels || [];
      const outFullLabels = outSpec.outputFullLabels || [];
      let maxOutLabelLen = 0;
      for (let i = 0; i < outLabels.length; i++) {
        const len = String(outLabels[i]).length;
        if (len > maxOutLabelLen) maxOutLabelLen = len;
      }
      const hasLongOut = maxOutLabelLen > 3;
      const hasTextOut = Boolean(arch.hasTextOutputLabels) || hasLongOut;
      const outFontSize = hasLongOut
        ? (expanded ? 11.5 : 9.5) * dpr
        : (expanded ? 12 : hasTextOut ? 10 : 11) * dpr;

      let xCols;
      if (hasLongOut) {
        let maxTextW = 0;
        ctx.save();
        ctx.font = `600 ${outFontSize}px "IBM Plex Mono", monospace`;
        for (let i = 0; i < outLabels.length; i++) {
          const w = ctx.measureText(`${outLabels[i]} 100%`).width;
          if (w > maxTextW) maxTextW = w;
        }
        ctx.restore();
        const leftX = Math.max(W * (expanded ? 0.075 : 0.09), 52 * dpr);
        const rightReserve = maxTextW + (expanded ? 36 : 26) * dpr;
        const rightX = Math.max(
          leftX + 180 * dpr,
          Math.min(W * (expanded ? 0.85 : 0.78), W - rightReserve)
        );
        const step = (rightX - leftX) / 5;
        xCols = [
          leftX,
          leftX + step,
          leftX + step * 2,
          leftX + step * 3,
          leftX + step * 4,
          rightX,
        ];
      } else {
        xCols = expanded
          ? hasTextOut
            ? [W * 0.08, W * 0.24, W * 0.40, W * 0.56, W * 0.72, W * 0.87]
            : [W * 0.085, W * 0.25, W * 0.42, W * 0.59, W * 0.76, W * 0.905]
          : hasTextOut
            ? [W * 0.095, W * 0.25, W * 0.405, W * 0.56, W * 0.71, W * 0.84]
            : [W * 0.10, W * 0.27, W * 0.44, W * 0.60, W * 0.76, W * 0.90];
      }
      const topPad = expanded ? Math.max(58 * dpr, H * 0.085) : H * 0.16;
      const botPad = expanded ? Math.max(48 * dpr, H * 0.07) : H * 0.12;
      const spanY = Math.max(80 * dpr, H - topPad - botPad);
      const midY = topPad + spanY * 0.5;

      const layers = [[], [], [], [], [], []];
      const ellipses = [];

      // Col 0: INPUT 784 (always kept minimized: 14 sampled pixel strips with ellipsis)
      const rIn = Math.max(
        3.8 * dpr,
        Math.min((expanded ? 7.0 : 6.0) * dpr, spanY / (expanded ? 34 : 42))
      );
      for (let i = 0; i < 14; i++) {
        const isBot = i >= 7;
        const frac = isBot ? 0.56 + ((i - 7) / 6) * 0.44 : (i / 6) * 0.44;
        layers[0].push({
          x: xCols[0],
          y: topPad + frac * spanY,
          r: rIn,
          realIdx: i,
          act: inputActs[i] || 0,
          color: [226, 232, 240],
          label: `Input strip #${i + 1}/14 (784 minimized)`,
        });
      }
      ellipses.push({ x: xCols[0], y: midY });

      // Cols 1..4: Hidden layers (compact samples any layer > 24 to 16 nodes; fullscreen shows ALL!)
      // All Conv layers use monochrome NEUTRAL_HIDDEN_COLOR + FC1-like sparse brightness distribution
      for (let l = 1; l <= 4; l++) {
        const spec = specs[l];
        const total = spec.count;
        const acts = layerActs[l];
        const shouldSample = !expanded && total > 24;
        const nodeColor = spec.fixedColor || NEUTRAL_HIDDEN_COLOR;

        if (shouldSample) {
          const sampleIndices = pickSplitIndices(total, 8);
          const rSample = computeHiddenRadius(sampleIndices.length, spanY, false, dpr);
          for (let idx = 0; idx < sampleIndices.length; idx++) {
            const realIdx = sampleIndices[idx];
            const isBot = idx >= 8;
            const frac = isBot ? 0.56 + ((idx - 8) / 7) * 0.44 : (idx / 7) * 0.44;
            const label =
              l === 4
                ? `${spec.labelPrefix}[${realIdx}] (${spec.spatialText})`
                : `${spec.labelPrefix} #${realIdx}/${total - 1} (${spec.spatialText})`;
            layers[l].push({
              x: xCols[l],
              y: topPad + frac * spanY,
              r: rSample,
              realIdx,
              act: acts[realIdx] || 0,
              color: nodeColor,
              label,
            });
          }
          ellipses.push({ x: xCols[l], y: midY });
        } else {
          const rFull = computeHiddenRadius(total, spanY, expanded, dpr);
          const denom = Math.max(1, total - 1);
          for (let i = 0; i < total; i++) {
            const label =
              l === 4
                ? `${spec.labelPrefix}[${i}]/${total - 1} (${spec.spatialText})`
                : `${spec.labelPrefix} #${i}/${total - 1} (${spec.spatialText})`;
            layers[l].push({
              x: xCols[l],
              y: topPad + (i / denom) * spanY,
              r: rFull,
              realIdx: i,
              act: acts[i] || 0,
              color: nodeColor,
              label,
            });
          }
        }
      }

      // Col 5: Output nodes (10 classes, or 3 focus classes in Fashion Specialist stage)
      const rOut =
        outCount <= 4
          ? expanded
            ? Math.max(9.0 * dpr, Math.min(14.5 * dpr, spanY / 20))
            : Math.max(7.5 * dpr, Math.min(11.5 * dpr, spanY / 19))
          : expanded
            ? Math.max(6.5 * dpr, Math.min(12.0 * dpr, spanY / 28))
            : Math.max(5.5 * dpr, Math.min(9.0 * dpr, spanY / 27));

      for (let i = 0; i < outCount; i++) {
        const frac =
          outCount <= 4
            ? outCount === 1
              ? 0.5
              : 0.24 + (i / (outCount - 1)) * 0.52
            : i / Math.max(1, outCount - 1);
        layers[5].push({
          x: xCols[5],
          y: topPad + frac * spanY,
          r: rOut,
          realIdx: i,
          act: layerActs[5][i] || 0,
          color: i === winnerIdx ? [71, 168, 255] : [237, 237, 237],
          label: outFullLabels[i] || `Output ${outLabels[i] ?? i}`,
          shortLabel: outLabels[i] !== undefined ? outLabels[i] : String(i),
        });
      }

      this.nodesByLayer = layers;
      this.ellipsisPoints = ellipses;

      // 1. Left curly brace "784"
      ctx.save();
      const bx = xCols[0] - rIn * 3.0;
      const by0 = topPad;
      const by1 = topPad + spanY;
      const bw = 8 * dpr;
      ctx.strokeStyle = "rgba(161, 161, 166, 0.4)";
      ctx.lineWidth = 1.25 * dpr;
      ctx.beginPath();
      ctx.moveTo(bx + bw, by0);
      ctx.quadraticCurveTo(bx, by0, bx, by0 + 16 * dpr);
      ctx.lineTo(bx, midY - 12 * dpr);
      ctx.quadraticCurveTo(bx, midY, bx - bw * 0.85, midY);
      ctx.quadraticCurveTo(bx, midY, bx, midY + 12 * dpr);
      ctx.lineTo(bx, by1 - 16 * dpr);
      ctx.quadraticCurveTo(bx, by1, bx + bw, by1);
      ctx.stroke();

      ctx.fillStyle = "rgba(237, 237, 237, 0.82)";
      ctx.font = `500 ${(expanded ? 12 : 11) * dpr}px "IBM Plex Mono", monospace`;
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      ctx.fillText("784", bx - bw * 1.15, midY);

      // Vertical '...' ellipses on sampled columns
      ctx.fillStyle = "rgba(133, 133, 139, 0.72)";
      for (const ep of ellipses) {
        for (let k = -1; k <= 1; k++) {
          ctx.beginPath();
          ctx.arc(ep.x, ep.y + k * 5.2 * dpr, 1.3 * dpr, 0, Math.PI * 2);
          ctx.fill();
        }
      }
      ctx.restore();

      // 2. Two-line column headers matching active architecture tensor dimensions
      ctx.save();
      ctx.textAlign = "center";
      const titleSize = (expanded ? 11.5 : 10) * dpr;
      const subSize = (expanded ? 9.5 : 8.6) * dpr;
      const titleY = expanded ? topPad * 0.36 : topPad * 0.34;
      const subY = expanded ? topPad * 0.66 : topPad * 0.62;
      specs.forEach((spec, i) => {
        ctx.font = `500 ${titleSize}px "IBM Plex Mono", monospace`;
        ctx.fillStyle = i === 5 ? "rgba(237, 237, 237, 0.92)" : "rgba(237, 237, 237, 0.78)";
        ctx.fillText(spec.title, xCols[i], titleY);
        ctx.font = `400 ${subSize}px "IBM Plex Mono", monospace`;
        ctx.fillStyle = "rgba(133, 133, 139, 0.85)";
        ctx.fillText(expanded ? spec.expandedSub : spec.compactSub, xCols[i], subY);
      });

      // Subtle UMAP branch callout from FC1 EMB (hidden in Specialist view)
      if (arch.showUmapCallout !== false) {
        ctx.fillStyle = "rgba(161, 161, 166, 0.72)";
        ctx.font = `400 ${(expanded ? 9.2 : 8.4) * dpr}px "IBM Plex Mono", monospace`;
        ctx.fillText(
          arch.umapCalloutText || "↳ UMAP",
          xCols[4],
          topPad + spanY + (expanded ? 18 : 15) * dpr
        );
      }
      ctx.restore();

      // 3. Synaptic mesh & forward signal pulses across all 5 transitions
      //    Two-pass batched renderer with adaptive stride for dense fullscreen layers (up to 128x256 = 32,768 pairs)
      let selVisual = null;
      if (this.selectedNode && layers[this.selectedNode.layerIdx]) {
        const selLayer = layers[this.selectedNode.layerIdx];
        for (let idx = 0; idx < selLayer.length; idx++) {
          if (selLayer[idx].realIdx === this.selectedNode.realIdx) {
            selVisual = { layerIdx: this.selectedNode.layerIdx, nodeIdx: idx };
            break;
          }
        }
      }

      const hov = this.hoverNode;
      const focusNode = hov || selVisual;
      for (let l = 0; l < 5; l++) {
        const srcLayer = layers[l];
        const dstLayer = layers[l + 1];
        const pairCount = srcLayer.length * dstLayer.length;

        const restingStride =
          pairCount > 20000 ? 31 : pairCount > 6000 ? 13 : pairCount > 2000 ? 5 : pairCount > 900 ? 3 : 2;
        const activeStride =
          pairCount > 20000 ? 9 : pairCount > 6000 ? 4 : 1;
        const sparkStride =
          pairCount > 20000 ? 23 : pairCount > 6000 ? 11 : pairCount > 2000 ? 4 : pairCount > 900 ? 3 : 2;
        const activeThreshold =
          pairCount > 20000 ? 0.08 : pairCount > 6000 ? 0.06 : pairCount > 1500 ? 0.04 : 0.02;

        // Pass A: batched resting background mesh (one stroke() call per layer pair)
        const restingAlpha = focusNode
          ? (pairCount > 6000 ? 0.006 : pairCount > 1500 ? 0.008 : 0.012)
          : st
            ? (pairCount > 6000 ? 0.018 : pairCount > 1500 ? 0.022 : 0.036)
            : (pairCount > 6000 ? 0.024 : pairCount > 1500 ? 0.028 : 0.048);
        ctx.beginPath();
        for (let i = 0; i < srcLayer.length; i++) {
          const a = srcLayer[i];
          const srcFocused = focusNode && focusNode.layerIdx === l && focusNode.nodeIdx === i;
          for (let j = 0; j < dstLayer.length; j++) {
            if (srcFocused || (focusNode && focusNode.layerIdx === l + 1 && focusNode.nodeIdx === j)) {
              continue;
            }
            if ((i + j) % restingStride !== 0) continue;
            const b = dstLayer[j];
            if (st && a.act * b.act > activeThreshold) continue;

            ctx.moveTo(a.x, a.y);
            ctx.lineTo(b.x, b.y);
          }
        }
        ctx.strokeStyle = `rgba(148, 163, 184, ${restingAlpha.toFixed(3)})`;
        ctx.lineWidth = (pairCount > 6000 ? 0.45 : 0.55) * dpr;
        ctx.stroke();

        // Pass B: active colored pathways, hovered/selected neuron fan-in/fan-out, and sparks
        const isDense = pairCount > 6000;
        const dstIncoming = st ? new Uint8Array(dstLayer.length) : null;
        for (let i = 0; i < srcLayer.length; i++) {
          const a = srcLayer[i];
          const srcFocused = focusNode && focusNode.layerIdx === l && focusNode.nodeIdx === i;
          // Fast skip for non-focused quiet source nodes in dense layers
          if (!srcFocused && !focusNode && st && a.act <= activeThreshold) continue;

          for (let j = 0; j < dstLayer.length; j++) {
            const dstFocused = focusNode && focusNode.layerIdx === l + 1 && focusNode.nodeIdx === j;
            const isHighlighted = srcFocused || dstFocused;
            const b = dstLayer[j];
            const strength = a.act * b.act;

            if (!isHighlighted) {
              if (!st || strength <= activeThreshold) continue;
              if (activeStride > 1 && (i + j) % activeStride !== 0) continue;
            } else if (isDense && !st && (i + j) % 2 !== 0) {
              // Keep hovered fan-out ultra responsive even on 256 idle targets
              continue;
            }

            if (dstIncoming) dstIncoming[j] = 1;

            const dimmed = focusNode && !isHighlighted;
            let alpha = st
              ? 0.04 + strength * (isDense ? 0.56 : 0.72)
              : 0.08;
            if (isHighlighted) {
              alpha = Math.min(0.95, st ? 0.2 + strength * 0.72 : 0.38);
            }
            if (dimmed) alpha *= 0.14;

            ctx.beginPath();
            ctx.moveTo(a.x, a.y);
            ctx.lineTo(b.x, b.y);
            ctx.strokeStyle = rgbCss(b.color, alpha);
            ctx.lineWidth =
              ((isDense ? 0.42 : pairCount > 1500 ? 0.48 : 0.6) +
                strength * (isDense ? 0.95 : pairCount > 1500 ? 1.15 : 1.45) +
                (isHighlighted ? 0.55 : 0)) *
              dpr;
            ctx.stroke();

            // Traveling signal spark along strong pathways
            if (st && strength > 0.36 && !dimmed && (i + j) % sparkStride === 0) {
              const t = (this.pulsePhase + l * 0.19 + (i * 0.09 + j * 0.13)) % 1;
              const px = a.x + (b.x - a.x) * t;
              const py = a.y + (b.y - a.y) * t;
              ctx.beginPath();
              ctx.arc(px, py, (1.05 + strength * 1.1) * dpr, 0, Math.PI * 2);
              ctx.fillStyle = rgbCss(b.color, 0.82);
              ctx.fill();
            }
          }
        }

        // Guarantee every lit-up neuron connects to top active source neurons in the previous layer
        if (st && dstIncoming) {
          const minSources = isDense ? 2 : 3;
          const activeSrcIndices = [];
          for (let i = 0; i < srcLayer.length; i++) {
            if (srcLayer[i].act > 0.05) activeSrcIndices.push(i);
          }
          activeSrcIndices.sort((ia, ib) => srcLayer[ib].act - srcLayer[ia].act);
          let topSrcIndices = activeSrcIndices.slice(0, minSources);
          if (topSrcIndices.length === 0 && srcLayer.length > 0) {
            let bestIdx = 0;
            for (let i = 1; i < srcLayer.length; i++) {
              if (srcLayer[i].act > srcLayer[bestIdx].act) bestIdx = i;
            }
            topSrcIndices = [bestIdx];
          }

          for (let j = 0; j < dstLayer.length; j++) {
            const b = dstLayer[j];
            if (b.act <= 0.10 || dstIncoming[j] !== 0) continue;
            const dstFocused = focusNode && focusNode.layerIdx === l + 1 && focusNode.nodeIdx === j;

            for (let s = 0; s < topSrcIndices.length; s++) {
              const srcIdx = topSrcIndices[s];
              const a = srcLayer[srcIdx];
              const srcFocused = focusNode && focusNode.layerIdx === l && focusNode.nodeIdx === srcIdx;
              const isHighlighted = srcFocused || dstFocused;
              const strength = a.act * b.act;
              const dimmed = focusNode && !isHighlighted;

              let alpha = 0.04 + strength * (isDense ? 0.56 : 0.72);
              if (isHighlighted) {
                alpha = Math.min(0.95, 0.2 + strength * 0.72);
              }
              if (dimmed) alpha *= 0.14;

              ctx.beginPath();
              ctx.moveTo(a.x, a.y);
              ctx.lineTo(b.x, b.y);
              ctx.strokeStyle = rgbCss(b.color, alpha);
              ctx.lineWidth =
                ((isDense ? 0.42 : pairCount > 1500 ? 0.48 : 0.6) +
                  strength * (isDense ? 0.95 : pairCount > 1500 ? 1.15 : 1.45) +
                  (isHighlighted ? 0.55 : 0)) *
                dpr;
              ctx.stroke();

              if (strength > 0.36 && !dimmed && (srcIdx + j) % sparkStride === 0) {
                const t = (this.pulsePhase + l * 0.19 + (srcIdx * 0.09 + j * 0.13)) % 1;
                const px = a.x + (b.x - a.x) * t;
                const py = a.y + (b.y - a.y) * t;
                ctx.beginPath();
                ctx.arc(px, py, (1.05 + strength * 1.1) * dpr, 0, Math.PI * 2);
                ctx.fillStyle = rgbCss(b.color, 0.82);
                ctx.fill();
              }
            }
          }
        }
      }

      // 4. Neuron nodes + subtle active halo + selection ring + output labels
      for (let l = 0; l < layers.length; l++) {
        const denseCol = expanded && layers[l].length >= 64;
        for (let n = 0; n < layers[l].length; n++) {
          const node = layers[l][n];
          const isHov = hov && hov.layerIdx === l && hov.nodeIdx === n;
          const isSel = selVisual && selVisual.layerIdx === l && selVisual.nodeIdx === n;
          const isWin = l === 5 && n === winnerIdx && Boolean(st);

          if (st && (isWin || isHov || isSel || (!denseCol && node.act > 0.38) || (denseCol && node.act > 0.62))) {
            ctx.beginPath();
            ctx.arc(node.x, node.y, node.r * (isWin || isSel ? 2.15 : 1.75), 0, Math.PI * 2);
            ctx.fillStyle = rgbCss(node.color, (isWin || isSel ? 0.3 : 0.16) * Math.max(0.4, node.act));
            ctx.fill();
          }

          ctx.beginPath();
          ctx.arc(node.x, node.y, node.r, 0, Math.PI * 2);
          const activation = Math.max(0, Math.min(1, node.act));
          const lum = st ? activation : 0.05;
          const gray = Math.round(lum * 255);
          ctx.fillStyle = `rgb(${gray}, ${gray}, ${gray})`;
          ctx.fill();

          ctx.strokeStyle =
            isHov || isSel
              ? "#ffffff"
              : l >= 1 && l <= 4
                ? rgbCss(node.color, 0.42 + 0.58 * lum)
                : isWin
                  ? "#47a8ff"
                  : "rgba(237, 237, 237, 0.45)";
          ctx.lineWidth =
            (isHov || isSel || isWin ? 1.8 : denseCol ? 0.65 : expanded && l >= 3 ? 0.85 : 1.0) * dpr;
          ctx.stroke();

          if (isSel) {
            ctx.beginPath();
            ctx.arc(node.x, node.y, node.r + 3.6 * dpr, 0, Math.PI * 2);
            ctx.strokeStyle = "#47a8ff";
            ctx.lineWidth = 1.5 * dpr;
            ctx.stroke();
          }

          if (l === 5) {
            ctx.font = `${isWin || isSel ? "600" : "400"} ${outFontSize}px "IBM Plex Mono", monospace`;
            ctx.textAlign = "left";
            ctx.textBaseline = "middle";
            ctx.fillStyle = isWin
              ? "#47a8ff"
              : isSel
                ? "#ededed"
                : "rgba(161, 161, 166, 0.85)";
            const pctTxt = st && (isWin || isHov || isSel || outCount <= 4) ? ` ${(node.act * 100).toFixed(0)}%` : "";
            ctx.fillText(
              `${node.shortLabel}${pctTxt}`,
              node.x + node.r + (expanded ? 8 : 6) * dpr,
              node.y + 0.5 * dpr
            );
          }
        }
      }

      // 5. Bottom live hover / selected / active item readout
      const totalNeurons = specs[1].count + specs[2].count + specs[3].count + specs[4].count + specs[5].count;
      const itemWord = arch.itemWord || "Digit";
      ctx.save();
      ctx.font = `500 ${(expanded ? 11.5 : 10) * dpr}px "IBM Plex Mono", monospace`;
      ctx.textAlign = "center";
      ctx.textBaseline = "bottom";
      const readoutX = expanded ? W * 0.5 : W * 0.43;
      const readoutY = H - (expanded ? 18 : 11) * dpr;
      if (hov && layers[hov.layerIdx] && layers[hov.layerIdx][hov.nodeIdx]) {
        const node = layers[hov.layerIdx][hov.nodeIdx];
        const pct = (node.act * 100).toFixed(1);
        ctx.fillStyle = "#ededed";
        ctx.fillText(
          `${node.label} · ${pct}% · click or use arrows/WASD to inspect`,
          readoutX,
          readoutY
        );
      } else if (selVisual && layers[selVisual.layerIdx] && layers[selVisual.layerIdx][selVisual.nodeIdx]) {
        const node = layers[selVisual.layerIdx][selVisual.nodeIdx];
        const pct = (node.act * 100).toFixed(1);
        ctx.fillStyle = "#47a8ff";
        ctx.fillText(
          `Inspecting ${node.label} · ${pct}% · click background to close`,
          readoutX,
          readoutY
        );
      } else if (st) {
        ctx.fillStyle = "rgba(161, 161, 166, 0.85)";
        const modeHint = expanded
          ? `all ${totalNeurons} hidden + output neurons · click or use arrows/WASD`
          : "click or use arrows/WASD to inspect";
        ctx.fillText(
          `${itemWord} #${st.digitIdx + 1}/${st.totalDigits} → Pred ${st.predLabel} · ${modeHint}`,
          readoutX,
          readoutY
        );
      } else {
        ctx.fillStyle = "rgba(133, 133, 139, 0.78)";
        ctx.fillText(
          expanded
            ? `Full ${arch.modelName} topology (Input 784 minimized) · click or use arrows/WASD`
            : "Click or use arrows/WASD to inspect a neuron",
          readoutX,
          readoutY
        );
      }
      ctx.restore();
    }
  }

  root.DigitScopeXRay = {
    FILTER_PALETTE,
    DEFAULT_DIGITS_ARCH,
    rgbCss,
    renderGrayDigit,
    renderColoredDecomposition,
    normalizeVector,
    NetworkGraphView,
  };
})(window);
