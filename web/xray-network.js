/* DigitScope — 3Blue1Brown-Style Interactive HardenedCNN X-Ray Renderer
 * Visualizes REAL live activations from hardened_glassbox.onnx across all 6 stages:
 *   1. INPUT (784)         -> 28x28 MNIST-framed pixels
 *   2. CONV1 (24 @ 28x28)  -> 24 crisp edge/stroke channels
 *   3. CONV2 (24 @ 14x14)  -> 24 pooled curve/junction channels
 *   4. CONV3 (48 @ 7x7)    -> 48 deeper part/loop channels
 *   5. FC1 EMB (64)        -> 64-dim latent representation (feeds UMAP & Mahalanobis OOD)
 *   6. FC2 OUT (10)        -> Calibrated 0-9 digit probabilities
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
   * Pick 16 representative indices (8 from first half + 8 from second half) for 48/64-node columns.
   */
  function pickSplitIndices(total, halfCount = 8) {
    const indices = [];
    const stepA = Math.floor((total / 2) / halfCount);
    for (let i = 0; i < halfCount; i++) {
      indices.push(i * stepA);
    }
    const halfStart = Math.floor(total / 2);
    const stepB = Math.floor((total - halfStart) / halfCount);
    for (let i = 0; i < halfCount; i++) {
      indices.push(Math.min(total - 1, halfStart + i * stepB));
    }
    return indices;
  }

  const CONV3_SAMPLE_INDICES = pickSplitIndices(48, 8);
  const FC1_SAMPLE_INDICES = pickSplitIndices(64, 8);

  // -------------------------------------------------------------------------
  // Interactive 6-Layer HardenedCNN Graph View
  // -------------------------------------------------------------------------
  class NetworkGraphView {
    constructor(canvas) {
      this.canvas = canvas;
      this.ctx = canvas.getContext("2d");
      this.state = null;
      this.hoverNode = null;
      this.nodesByLayer = [];
      this.ellipsisPoints = [];
      this.pulsePhase = 0;
      this.lastTime = performance.now();
      this.rafId = 0;

      this._bindHover();
      this._startLoop();
    }

    setState(nextState) {
      // nextState: { img01, conv1Energy[24], conv2Energy[24], conv3Energy[48], embedding[64], probs[10], isOod, digitIdx, totalDigits, predLabel }
      this.state = nextState;
    }

    _bindHover() {
      this.canvas.addEventListener("pointermove", (e) => {
        const rect = this.canvas.getBoundingClientRect();
        const mx = ((e.clientX - rect.left) / rect.width) * this.canvas.width;
        const my = ((e.clientY - rect.top) / rect.height) * this.canvas.height;
        let found = null;
        for (let l = 0; l < this.nodesByLayer.length; l++) {
          for (let n = 0; n < this.nodesByLayer[l].length; n++) {
            const node = this.nodesByLayer[l][n];
            const dx = mx - node.x;
            const dy = my - node.y;
            if (dx * dx + dy * dy <= (node.r + 5) * (node.r + 5)) {
              found = { layerIdx: l, nodeIdx: n };
              break;
            }
          }
          if (found) break;
        }
        this.hoverNode = found;
        this.canvas.style.cursor = found ? "pointer" : "default";
      });

      this.canvas.addEventListener("pointerleave", () => {
        this.hoverNode = null;
        this.canvas.style.cursor = "default";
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

      ctx.fillStyle = "#0f0f10";
      ctx.fillRect(0, 0, W, H);

      const st = this.state;
      const inputActs = st ? sampleInputNodes(st.img01) : new Float32Array(14);
      const c1Acts = st ? st.conv1Energy : new Float32Array(24);
      const c2Acts = st ? st.conv2Energy : new Float32Array(24);
      const c3Acts = st ? st.conv3Energy : new Float32Array(48);
      const embActs = st ? st.embedding : new Float32Array(64);
      const outActs = st ? st.probs : new Float32Array(10);
      const isOod = Boolean(st && st.isOod);

      let winnerIdx = -1;
      if (st) {
        let best = -1;
        for (let i = 0; i < 10; i++) {
          if (outActs[i] > best) {
            best = outActs[i];
            winnerIdx = i;
          }
        }
      }

      // 6 columns matching HardenedCNN exact architecture
      const xCols = [
        W * 0.10, // Input 784
        W * 0.27, // Conv1 (24)
        W * 0.44, // Conv2+Pool (24)
        W * 0.60, // Conv3+Pool (48)
        W * 0.76, // FC1 Emb (64)
        W * 0.90, // FC2 Out (10)
      ];
      const topPad = H * 0.16;
      const botPad = H * 0.12;
      const spanY = H - topPad - botPad;
      const midY = topPad + spanY * 0.5;

      const layers = [[], [], [], [], [], []];
      const ellipses = [];

      // Col 0: INPUT 784 (14 sampled pixel strips with ellipsis)
      const rIn = Math.max(3.8 * dpr, Math.min(6 * dpr, spanY / 42));
      for (let i = 0; i < 14; i++) {
        const isBot = i >= 7;
        const frac = isBot ? 0.56 + ((i - 7) / 6) * 0.44 : (i / 6) * 0.44;
        layers[0].push({
          x: xCols[0],
          y: topPad + frac * spanY,
          r: rIn,
          act: inputActs[i],
          color: [226, 232, 240],
          label: `Input strip #${i + 1}/14`,
        });
      }
      ellipses.push({ x: xCols[0], y: midY });

      // Col 1: CONV1 (all 24 channels)
      const r24 = Math.max(3.2 * dpr, Math.min(5.2 * dpr, spanY / 56));
      for (let i = 0; i < 24; i++) {
        const pal = FILTER_PALETTE[i % 8];
        layers[1].push({
          x: xCols[1],
          y: topPad + (i / 23) * spanY,
          r: r24,
          act: c1Acts[i],
          color: pal,
          label: `CONV1 ch #${i} (28×28)`,
        });
      }

      // Col 2: CONV2+POOL (all 24 channels)
      for (let i = 0; i < 24; i++) {
        const pal = FILTER_PALETTE[(i + 2) % 8];
        layers[2].push({
          x: xCols[2],
          y: topPad + (i / 23) * spanY,
          r: r24,
          act: c2Acts[i],
          color: pal,
          label: `CONV2+Pool ch #${i} (14×14)`,
        });
      }

      // Col 3: CONV3+POOL (16 sampled across 48 channels with ellipsis)
      const r16 = Math.max(4.0 * dpr, Math.min(6.4 * dpr, spanY / 42));
      for (let idx = 0; idx < CONV3_SAMPLE_INDICES.length; idx++) {
        const ch = CONV3_SAMPLE_INDICES[idx];
        const isBot = idx >= 8;
        const frac = isBot ? 0.56 + ((idx - 8) / 7) * 0.44 : (idx / 7) * 0.44;
        layers[3].push({
          x: xCols[3],
          y: topPad + frac * spanY,
          r: r16,
          act: c3Acts[ch],
          color: FILTER_PALETTE[ch % 8],
          label: `CONV3+Pool ch #${ch}/47 (7×7)`,
        });
      }
      ellipses.push({ x: xCols[3], y: midY });

      // Col 4: FC1 EMB (16 sampled across 64 dims with ellipsis)
      for (let idx = 0; idx < FC1_SAMPLE_INDICES.length; idx++) {
        const dimIdx = FC1_SAMPLE_INDICES[idx];
        const isBot = idx >= 8;
        const frac = isBot ? 0.56 + ((idx - 8) / 7) * 0.44 : (idx / 7) * 0.44;
        layers[4].push({
          x: xCols[4],
          y: topPad + frac * spanY,
          r: r16,
          act: embActs[dimIdx],
          color: [161, 161, 166],
          label: `FC1 emb[${dimIdx}] (64-dim)`,
        });
      }
      ellipses.push({ x: xCols[4], y: midY });

      // Col 5: FC2 OUT (10 digits)
      const rOut = Math.max(5.5 * dpr, Math.min(9.0 * dpr, spanY / 27));
      for (let i = 0; i < 10; i++) {
        layers[5].push({
          x: xCols[5],
          y: topPad + (i / 9) * spanY,
          r: rOut,
          act: outActs[i],
          color: i === winnerIdx ? (isOod ? [229, 169, 60] : [71, 168, 255]) : [237, 237, 237],
          label: `Output digit ${i}`,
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
      ctx.font = `500 ${11 * dpr}px "IBM Plex Mono", monospace`;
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

      // 2. Two-line column headers matching HardenedCNN tensor dimensions
      ctx.save();
      ctx.textAlign = "center";
      const colMeta = [
        ["Input", "28×28"],
        ["Conv1", "24@28×28"],
        ["Conv2+P", "24@14×14"],
        ["Conv3+P", "48@7×7"],
        ["FC1 emb", "64-dim"],
        ["Output", "0–9"],
      ];
      colMeta.forEach(([title, sub], i) => {
        ctx.font = `500 ${10 * dpr}px "IBM Plex Mono", monospace`;
        ctx.fillStyle = i === 5 ? "rgba(237, 237, 237, 0.92)" : "rgba(237, 237, 237, 0.78)";
        ctx.fillText(title, xCols[i], topPad * 0.34);
        ctx.font = `400 ${8.6 * dpr}px "IBM Plex Mono", monospace`;
        ctx.fillStyle = "rgba(133, 133, 139, 0.85)";
        ctx.fillText(sub, xCols[i], topPad * 0.62);
      });

      // Subtle UMAP + Mahalanobis OOD branch callout from FC1 EMB
      ctx.fillStyle = "rgba(161, 161, 166, 0.72)";
      ctx.font = `400 ${8.4 * dpr}px "IBM Plex Mono", monospace`;
      ctx.fillText("↳ UMAP + OOD", xCols[4], topPad + spanY + 15 * dpr);
      ctx.restore();

      // 3. Synaptic mesh & forward signal pulses across all 5 transitions
      const hov = this.hoverNode;
      for (let l = 0; l < 5; l++) {
        const srcLayer = layers[l];
        const dstLayer = layers[l + 1];

        for (let i = 0; i < srcLayer.length; i++) {
          const a = srcLayer[i];
          for (let j = 0; j < dstLayer.length; j++) {
            const b = dstLayer[j];
            const strength = a.act * b.act;

            const isHighlighted =
              hov &&
              ((hov.layerIdx === l && hov.nodeIdx === i) ||
                (hov.layerIdx === l + 1 && hov.nodeIdx === j));
            const dimmed = hov && !isHighlighted;

            // Keep 24x24 dense mesh ultra-clean: skip faintest resting lines unless active/hovered
            if (st && !isHighlighted && strength < 0.045 && (i + j) % 2 === 1) {
              continue;
            }

            let alpha = st ? 0.032 + Math.pow(strength, 0.85) * 0.62 : 0.05;
            if (isHighlighted) alpha = Math.min(0.95, alpha + 0.45);
            if (dimmed) alpha *= 0.18;

            ctx.beginPath();
            ctx.moveTo(a.x, a.y);
            ctx.lineTo(b.x, b.y);
            if (strength > 0.25 || isHighlighted) {
              ctx.strokeStyle = rgbCss(b.color, alpha);
              ctx.lineWidth = (0.6 + strength * 1.45 + (isHighlighted ? 0.65 : 0)) * dpr;
            } else {
              ctx.strokeStyle = `rgba(148, 163, 184, ${alpha.toFixed(3)})`;
              ctx.lineWidth = 0.55 * dpr;
            }
            ctx.stroke();

            // Traveling signal spark along strong pathways
            if (st && strength > 0.36 && !dimmed && (i + j) % 2 === 0) {
              const t = (this.pulsePhase + l * 0.19 + (i * 0.09 + j * 0.13)) % 1;
              const px = a.x + (b.x - a.x) * t;
              const py = a.y + (b.y - a.y) * t;
              ctx.beginPath();
              ctx.arc(px, py, (1.2 + strength * 1.2) * dpr, 0, Math.PI * 2);
              ctx.fillStyle = rgbCss(b.color, 0.82);
              ctx.fill();
            }
          }
        }
      }

      // 4. Neuron nodes + glow + output digit labels
      for (let l = 0; l < layers.length; l++) {
        for (let n = 0; n < layers[l].length; n++) {
          const node = layers[l][n];
          const isHov = hov && hov.layerIdx === l && hov.nodeIdx === n;
          const isWin = l === 5 && n === winnerIdx && Boolean(st);

          if (st && (node.act > 0.38 || isWin || isHov)) {
            ctx.beginPath();
            ctx.arc(node.x, node.y, node.r * (isWin ? 2.15 : 1.8), 0, Math.PI * 2);
            ctx.fillStyle = rgbCss(node.color, (isWin ? 0.3 : 0.16) * Math.max(0.4, node.act));
            ctx.fill();
          }

          ctx.beginPath();
          ctx.arc(node.x, node.y, node.r, 0, Math.PI * 2);
          const lum = st ? Math.min(1, Math.pow(node.act, 0.72)) : 0.05;
          if (l >= 1 && l <= 4) {
            ctx.fillStyle = `rgb(${Math.round(16 + node.color[0] * lum)}, ${Math.round(16 + node.color[1] * lum)}, ${Math.round(18 + node.color[2] * lum)})`;
          } else if (isWin) {
            ctx.fillStyle = isOod ? "#e5a93c" : "#ededed";
          } else {
            const v = Math.round(16 + lum * 221);
            ctx.fillStyle = `rgb(${v}, ${v}, ${v})`;
          }
          ctx.fill();

          ctx.strokeStyle = isHov
            ? "#ffffff"
            : l >= 1 && l <= 4
              ? rgbCss(node.color, 0.42 + 0.58 * lum)
              : isWin
                ? isOod
                  ? "#e5a93c"
                  : "#47a8ff"
                : "rgba(237, 237, 237, 0.45)";
          ctx.lineWidth = (isHov || isWin ? 1.8 : 1.0) * dpr;
          ctx.stroke();

          if (l === 5) {
            ctx.font = `${isWin ? "600" : "400"} ${11 * dpr}px "IBM Plex Mono", monospace`;
            ctx.textAlign = "left";
            ctx.textBaseline = "middle";
            ctx.fillStyle = isWin
              ? isOod
                ? "#e5a93c"
                : "#47a8ff"
              : "rgba(161, 161, 166, 0.85)";
            const pctTxt = st && (isWin || isHov) ? ` ${(node.act * 100).toFixed(0)}%` : "";
            ctx.fillText(`${n}${pctTxt}`, node.x + node.r + 6 * dpr, node.y + 0.5 * dpr);
          }
        }
      }

      // 5. Bottom live hover / active digit readout
      ctx.save();
      ctx.font = `500 ${10 * dpr}px "IBM Plex Mono", monospace`;
      ctx.textAlign = "center";
      ctx.textBaseline = "bottom";
      if (hov && layers[hov.layerIdx] && layers[hov.layerIdx][hov.nodeIdx]) {
        const node = layers[hov.layerIdx][hov.nodeIdx];
        ctx.fillStyle = "#ededed";
        ctx.fillText(
          `${node.label} · activation ${(node.act * 100).toFixed(1)}%`,
          W * 0.5,
          H - 6 * dpr
        );
      } else if (st) {
        ctx.fillStyle = "rgba(161, 161, 166, 0.85)";
        ctx.fillText(
          `Digit #${st.digitIdx + 1}/${st.totalDigits} → ${st.isOod ? "OOD (?)" : `Pred ${st.predLabel}`} · hover any neuron to inspect`,
          W * 0.5,
          H - 6 * dpr
        );
      } else {
        ctx.fillStyle = "rgba(133, 133, 139, 0.78)";
        ctx.fillText(
          "Draw digits or choose 2026 to inspect all 6 HardenedCNN layers",
          W * 0.5,
          H - 6 * dpr
        );
      }
      ctx.restore();
    }
  }

  root.DigitScopeXRay = {
    FILTER_PALETTE,
    rgbCss,
    renderGrayDigit,
    renderColoredDecomposition,
    normalizeVector,
    NetworkGraphView,
  };
})(window);
