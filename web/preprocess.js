/* DigitScope — Pure-JS MNIST-Faithful Preprocessor & Multi-Digit Segmenter
 * Exact 1:1 numerical mirror of src/digitscope/preprocess.py (max_diff < 1e-4).
 * Works both in the browser (window.DigitScopePreprocess) and in Node.js (module.exports).
 */

(function (root, factory) {
  if (typeof module === "object" && module.exports) {
    module.exports = factory();
  } else {
    root.DigitScopePreprocess = factory();
  }
})(typeof self !== "undefined" ? self : this, function () {
  const MNIST_MEAN = 0.1307;
  const MNIST_STD = 0.3081;

  function median(values) {
    const sorted = Float32Array.from(values).sort();
    const mid = sorted.length >> 1;
    if (sorted.length % 2 === 1) return sorted[mid];
    return 0.5 * (sorted[mid - 1] + sorted[mid]);
  }

  function toGrayscaleInk(grayFloat, height, width, autoInvert = true) {
    const n = height * width;
    const out = new Float32Array(n);
    let maxVal = 0;
    for (let i = 0; i < n; i++) {
      if (grayFloat[i] > maxVal) maxVal = grayFloat[i];
    }
    const scale = maxVal > 1.0 ? 1.0 / 255.0 : 1.0;
    for (let i = 0; i < n; i++) {
      let v = grayFloat[i] * scale;
      if (v < 0) v = 0;
      else if (v > 1) v = 1;
      out[i] = v;
    }

    if (autoInvert && n > 0) {
      const border = new Float32Array(2 * width + 2 * height);
      let idx = 0;
      for (let x = 0; x < width; x++) border[idx++] = out[x];
      for (let x = 0; x < width; x++) border[idx++] = out[(height - 1) * width + x];
      for (let y = 0; y < height; y++) border[idx++] = out[y * width];
      for (let y = 0; y < height; y++) border[idx++] = out[y * width + (width - 1)];
      if (median(border) > 0.5) {
        for (let i = 0; i < n; i++) out[i] = 1.0 - out[i];
      }
    }
    return out;
  }

  function findComponentBoxes(ink, height, width, inkThreshold = 0.08, minPixels = 4, minPeak = 0.15) {
    const visited = new Uint8Array(height * width);
    const boxes = [];
    const queueY = new Int32Array(height * width);
    const queueX = new Int32Array(height * width);

    for (let sy = 0; sy < height; sy++) {
      for (let sx = 0; sx < width; sx++) {
        const startIdx = sy * width + sx;
        if (ink[startIdx] < inkThreshold || visited[startIdx]) continue;

        let head = 0;
        let tail = 0;
        queueY[tail] = sy;
        queueX[tail] = sx;
        tail++;
        visited[startIdx] = 1;

        let minX = sx;
        let maxX = sx;
        let minY = sy;
        let maxY = sy;
        let pixelCount = 0;
        let peak = 0;

        while (head < tail) {
          const cy = queueY[head];
          const cx = queueX[head];
          head++;
          pixelCount++;

          const val = ink[cy * width + cx];
          if (val > peak) peak = val;
          if (cx < minX) minX = cx;
          if (cx > maxX) maxX = cx;
          if (cy < minY) minY = cy;
          if (cy > maxY) maxY = cy;

          const yLo = Math.max(0, cy - 1);
          const yHi = Math.min(height - 1, cy + 1);
          const xLo = Math.max(0, cx - 1);
          const xHi = Math.min(width - 1, cx + 1);
          for (let ny = yLo; ny <= yHi; ny++) {
            for (let nx = xLo; nx <= xHi; nx++) {
              const nIdx = ny * width + nx;
              if (ink[nIdx] >= inkThreshold && !visited[nIdx]) {
                visited[nIdx] = 1;
                queueY[tail] = ny;
                queueX[tail] = nx;
                tail++;
              }
            }
          }
        }

        if (pixelCount >= minPixels && peak >= minPeak) {
          boxes.push({ x0: minX, y0: minY, x1: maxX + 1, y1: maxY + 1 });
        }
      }
    }
    return boxes;
  }

  function xOverlapRatio(a, b) {
    const overlap = Math.min(a.x1, b.x1) - Math.max(a.x0, b.x0);
    if (overlap <= 0) return 0;
    const minW = Math.min(a.x1 - a.x0, b.x1 - b.x0);
    return minW > 0 ? overlap / minW : 0;
  }

  function mergeOverlappingXBoxes(boxes, overlapThreshold = 0.4) {
    const merged = boxes.map((b) => ({ ...b }));
    let changed = true;
    while (changed) {
      changed = false;
      for (let i = 0; i < merged.length; i++) {
        for (let j = i + 1; j < merged.length; j++) {
          if (xOverlapRatio(merged[i], merged[j]) > overlapThreshold) {
            const a = merged[i];
            const b = merged[j];
            merged[i] = {
              x0: Math.min(a.x0, b.x0),
              y0: Math.min(a.y0, b.y0),
              x1: Math.max(a.x1, b.x1),
              y1: Math.max(a.y1, b.y1),
            };
            merged.splice(j, 1);
            changed = true;
            break;
          }
        }
        if (changed) break;
      }
    }
    merged.sort((a, b) => (a.x0 !== b.x0 ? a.x0 - b.x0 : a.y0 - b.y0));
    return merged;
  }

  function bilinearResize(src, srcH, srcW, dstH, dstW) {
    const out = new Float32Array(dstH * dstW);
    const scaleY = srcH / dstH;
    const scaleX = srcW / dstW;

    for (let dy = 0; dy < dstH; dy++) {
      let sy = (dy + 0.5) * scaleY - 0.5;
      if (sy < 0) sy = 0;
      else if (sy > srcH - 1) sy = srcH - 1;
      const y0 = Math.floor(sy);
      const y1 = Math.min(y0 + 1, srcH - 1);
      const wy = sy - y0;

      for (let dx = 0; dx < dstW; dx++) {
        let sx = (dx + 0.5) * scaleX - 0.5;
        if (sx < 0) sx = 0;
        else if (sx > srcW - 1) sx = srcW - 1;
        const x0 = Math.floor(sx);
        const x1 = Math.min(x0 + 1, srcW - 1);
        const wx = sx - x0;

        const top = src[y0 * srcW + x0] * (1 - wx) + src[y0 * srcW + x1] * wx;
        const bot = src[y1 * srcW + x0] * (1 - wx) + src[y1 * srcW + x1] * wx;
        out[dy * dstW + dx] = top * (1 - wy) + bot * wy;
      }
    }
    return out;
  }

  function bilinearShift(img, h, w, shiftY, shiftX) {
    const out = new Float32Array(h * w);
    for (let dy = 0; dy < h; dy++) {
      const sy = dy - shiftY;
      const y0 = Math.floor(sy);
      const y1 = y0 + 1;
      const wy = sy - y0;

      for (let dx = 0; dx < w; dx++) {
        const sx = dx - shiftX;
        const x0 = Math.floor(sx);
        const x1 = x0 + 1;
        const wx = sx - x0;

        const v00 = y0 >= 0 && y0 < h && x0 >= 0 && x0 < w ? img[y0 * w + x0] : 0;
        const v01 = y0 >= 0 && y0 < h && x1 >= 0 && x1 < w ? img[y0 * w + x1] : 0;
        const v10 = y1 >= 0 && y1 < h && x0 >= 0 && x0 < w ? img[y1 * w + x0] : 0;
        const v11 = y1 >= 0 && y1 < h && x1 >= 0 && x1 < w ? img[y1 * w + x1] : 0;

        const top = v00 * (1 - wx) + v01 * wx;
        const bot = v10 * (1 - wx) + v11 * wx;
        out[dy * w + dx] = top * (1 - wy) + bot * wy;
      }
    }
    return out;
  }

  function centerOfMass(img, h, w) {
    let total = 0;
    let sumY = 0;
    let sumX = 0;
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const v = img[y * w + x];
        total += v;
        sumY += v * y;
        sumX += v * x;
      }
    }
    if (total <= 1e-8) return [(h - 1) / 2, (w - 1) / 2];
    return [sumY / total, sumX / total];
  }

  function roundHalfEven(val) {
    // Match Python's built-in round() (banker's rounding) for exact dimension parity
    const floor = Math.floor(val);
    const diff = val - floor;
    if (Math.abs(diff - 0.5) < 1e-12) {
      return floor % 2 === 0 ? floor : floor + 1;
    }
    return Math.round(val);
  }

  function frameDigitMnist(crop, h, w) {
    let maxVal = 0;
    for (let i = 0; i < crop.length; i++) {
      if (crop[i] > maxVal) maxVal = crop[i];
    }
    if (h === 0 || w === 0 || maxVal <= 1e-6) {
      const zeros = new Float32Array(28 * 28);
      const norm = new Float32Array(28 * 28);
      norm.fill(-MNIST_MEAN / MNIST_STD);
      return { image28x28: zeros, normalized28x28: norm };
    }

    let newH;
    let newW;
    if (h >= w) {
      newH = 20;
      newW = Math.max(1, roundHalfEven(w * (20.0 / h)));
    } else {
      newW = 20;
      newH = Math.max(1, roundHalfEven(h * (20.0 / w)));
    }

    const resized = bilinearResize(crop, h, w, newH, newW);
    const canvas = new Float32Array(28 * 28);
    const yOff = Math.floor((28 - newH) / 2);
    const xOff = Math.floor((28 - newW) / 2);

    for (let y = 0; y < newH; y++) {
      for (let x = 0; x < newW; x++) {
        canvas[(yOff + y) * 28 + (xOff + x)] = resized[y * newW + x];
      }
    }

    const [cy, cx] = centerOfMass(canvas, 28, 28);
    const shiftY = Math.max(-4.0, Math.min(4.0, 14.0 - cy));
    const shiftX = Math.max(-4.0, Math.min(4.0, 14.0 - cx));
    const shifted = bilinearShift(canvas, 28, 28, shiftY, shiftX);

    const framed = new Float32Array(28 * 28);
    const normalized = new Float32Array(28 * 28);
    for (let i = 0; i < 28 * 28; i++) {
      const v = Math.max(0.0, Math.min(1.0, shifted[i]));
      framed[i] = v;
      normalized[i] = (v - MNIST_MEAN) / MNIST_STD;
    }

    return { image28x28: framed, normalized28x28: normalized };
  }

  function segmentAndPreprocess(grayFloat, height, width, options = {}) {
    const {
      autoInvert = true,
      inkThreshold = 0.08,
      minPixels = 4,
      overlapThreshold = 0.4,
    } = options;

    const ink = toGrayscaleInk(grayFloat, height, width, autoInvert);
    const rawBoxes = findComponentBoxes(ink, height, width, inkThreshold, minPixels);
    if (rawBoxes.length === 0) return [];

    const mergedBoxes = mergeOverlappingXBoxes(rawBoxes, overlapThreshold);
    const results = [];

    for (const box of mergedBoxes) {
      const ch = box.y1 - box.y0;
      const cw = box.x1 - box.x0;
      const crop = new Float32Array(ch * cw);
      for (let y = 0; y < ch; y++) {
        for (let x = 0; x < cw; x++) {
          crop[y * cw + x] = ink[(box.y0 + y) * width + (box.x0 + x)];
        }
      }
      const { image28x28, normalized28x28 } = frameDigitMnist(crop, ch, cw);
      results.push({ box, image28x28, normalized28x28 });
    }
    return results;
  }

  return {
    MNIST_MEAN,
    MNIST_STD,
    toGrayscaleInk,
    mergeOverlappingXBoxes,
    bilinearResize,
    bilinearShift,
    centerOfMass,
    frameDigitMnist,
    segmentAndPreprocess,
  };
});
