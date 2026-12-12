# FeatureScope

## Check the web application out:
https://wandering-limit-d5db.basel189.workers.dev/

**FeatureScope** is a browser-native, glass-box CNN inspection studio running PyTorch-trained convolutional neural networks locally in WebAssembly via ONNX Runtime Web — with zero backend servers required.

Switch seamlessly between **Digits · MNIST** and **Fashion · Apparel (Fashion-MNIST)** directly from the topbar or studio bench.

## What You Can Inspect

- **Dual-Mode Interactive Canvas:** Draw single or multi-item sketches (such as `2026` or a 3-garment outfit), erase with right-click, apply real-time distortions (rotation, shift, stroke morphology, noise), or click **Sample real Fashion-MNIST** to load real 28×28 test garments across all 10 apparel classes.
- **Live Side-by-Side Model Duel:**
  - **Digits · MNIST:** `BaselineCNN` vs. `HardenedCNN` (temperature-calibrated with Mahalanobis OOD rejection and MNIST center-of-mass framing + x-overlap merging).
  - **Fashion · Apparel:** `BaseLineFashionCNN` (TinyVGG · 84.32%) vs. `Hardened Fashion Cascade` (Large CNN + 3-class Weighted Specialist · 93.11%). When the base model predicts `{T-shirt/top, Coat, Shirt}`, the **Cascade Specialist Active** badge highlights the live base vs. specialist probability shift.
- **6-Layer Interactive Neural Network X-Ray & Mechanistic Neuron Inspector:**
  - Trace live activations across every layer in compact or full-screen mode (all 170 hidden + output neurons for Digits; all 490 neurons for Fashion Base Large CNN, plus a **Base Large CNN | Weighted Specialist** stage toggle).
  - Click any neuron to inspect its live spatial activation on your drawing, learned 3×3 kernel / prototype / top-activating dataset examples, 10-class selectivity chart, and clickable upstream/downstream circuit wiring.
- **Feature Maps, 28×28 Batched Occlusion & 10,000-Sample UMAP Radar:** Watch top-8 channel maps, 49-patch occlusion sensitivity heatmaps, and live multi-item trajectories projected onto a 10,000-sample parametric UMAP map.
- **Synchronized Dual 10×10 Error Atlas:** Compare confusion matrices and highest-confidence mistakes for both models side-by-side, filter by shared vs. model-specific errors, and click any off-diagonal pair to inspect misclassified samples.

## Running Locally

Serve the `web/` directory with any static HTTP server (required for ONNX Runtime Web WASM and fetch):

```bash
python -m http.server 8000 --directory web
```

Then open `http://localhost:8000` in your browser.

> Note: The Python training, calibration, UMAP, and export utilities live in the `digitscope` package under `src/digitscope/`.
