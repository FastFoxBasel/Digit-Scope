# Graph Report - Digit-Scope  (2026-12-11)

## Corpus Check
- 36 files · ~71,341 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 15 file(s) not represented in the graph (top: .pt 4, .onnx 4, .ipynb 3)

## Summary
- 602 nodes · 1277 edges · 29 communities (25 shown, 4 thin omitted)
- Extraction: 92% EXTRACTED · 8% INFERRED · 0% AMBIGUOUS · INFERRED: 102 edges (avg confidence: 0.9)
- Token cost: 0 input · 0 output

## Community Hubs (Navigation)
- Fashion Models & Cascade
- Image Preprocessing & Segmentation
- Web Studio State & Setup
- FeatureScope UI & Architecture
- HardenedCNN & Training Core
- Mechanistic Neuron Atlas Builders
- Fashion Pipeline & Utilities
- Data Loaders & Augmentations
- Procedural Outlier Dataset
- Calibration & Parametric UMAP
- Interactive X-Ray Graph View
- Neuron Inspector & Live X-Ray
- ONNX Parity Test Suite
- Model Evaluation & OOD Metrics
- 3D Intro Spiral Tunnel
- Error Atlas & Feature Rendering
- Fashion Sample Sprite Atlas
- ONNX Model Export CLI
- Mode Switching & UMAP Canvas
- BaselineCNN & Evaluation Entry
- Digit Neuron Sprite Atlas
- Fashion Neuron Sprite Atlas
- Preset & Garment Canvas Drawing
- Canvas Inference & Occlusion
- Model & Temperature Scaling Tests
- MNIST Digit Sample Atlas
- Fashion Mistake Selection Helper
- Fashion Error Atlas Tests
- DigitScope Package Definition

## God Nodes (most connected - your core abstractions)
1. `TemperatureScaler` - 27 edges
2. `MahalanobisOOD` - 26 edges
3. `HardenedCNN` - 25 edges
4. `build_fashion_neuron_atlas()` - 22 edges
5. `run_fashion_pipeline()` - 20 edges
6. `build_glassbox_and_atlas()` - 19 edges
7. `build_neuron_atlas()` - 19 edges
8. `get_mnist_loaders()` - 18 edges
9. `train_hardened()` - 18 edges
10. `ParametricUMAPHead` - 17 edges

## Surprising Connections (you probably didn't know these)
- `test_baseline_and_hardened_output_shapes_and_raw_logits()` --uses--> `BaselineCNN`  [INFERRED]
  tests/test_models_and_ood.py → src/digitscope/models.py
- `test_baseline_onnx_parity()` --uses--> `BaselineCNN`  [INFERRED]
  tests/test_onnx_parity.py → src/digitscope/models.py
- `test_baseline_and_hardened_output_shapes_and_raw_logits()` --uses--> `HardenedCNN`  [INFERRED]
  tests/test_models_and_ood.py → src/digitscope/models.py
- `test_fold_conv_bn_matches_pytorch_conv_plus_bn()` --uses--> `HardenedCNN`  [INFERRED]
  tests/test_neuron_atlas.py → src/digitscope/models.py
- `test_glassbox_multi_output_onnx_parity()` --uses--> `HardenedCNN`  [INFERRED]
  tests/test_onnx_parity.py → src/digitscope/models.py

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **FeatureScope Studio UI Sections** — web_index_studio_app, web_index_interactive_canvas, web_index_model_duel, web_index_xray_panel, web_index_dual_error_atlas [EXTRACTED 1.00]
- **Freehand Benchmark Sample Capture & Framing Pipeline** — web_benchmark_save_current, web_benchmark_render_previews, web_benchmark_extract_canvas_gray, web_benchmark_preprocess_js, web_benchmark_persist [EXTRACTED 1.00]
- **Fashion-MNIST Model Duel & Cascade Architecture** — readme_fashion_mnist, readme_baseline_fashion_cnn, readme_hardened_fashion_cascade [EXTRACTED 1.00]
- **10 Fashion-MNIST Garment & Accessory Classes Depicted in Atlas** — web_assets_fashion_samples_fashion_mnist_dataset, web_assets_fashion_samples_class_tshirt_top, web_assets_fashion_samples_class_trouser, web_assets_fashion_samples_class_pullover, web_assets_fashion_samples_class_dress, web_assets_fashion_samples_class_coat, web_assets_fashion_samples_class_sandal, web_assets_fashion_samples_class_shirt, web_assets_fashion_samples_class_sneaker, web_assets_fashion_samples_class_bag, web_assets_fashion_samples_class_ankle_boot [INFERRED 0.95]
- **MNIST 8x8 Sample Sprite Sheet Structure** — web_assets_mnist_samples_sprite_sheet, web_assets_mnist_samples_grid_layout, web_assets_mnist_samples_grayscale_tiles, web_assets_mnist_samples_handwritten_digits [EXTRACTED 1.00]
- **Fashion-MNIST Neuron Sprite Atlas Composition** — web_models_fashion_neuron_sprites_sprite_sheet, web_models_fashion_neuron_sprites_row_layout, web_models_fashion_neuron_sprites_feature_tile, web_models_fashion_neuron_sprites_sample_tiles, web_models_fashion_neuron_sprites_multicolor_upper_rows, web_models_fashion_neuron_sprites_red_blue_lower_rows, web_models_fashion_neuron_sprites_grayscale_bottom_rows [EXTRACTED 1.00]
- **Vertical Layer-by-Layer Neuron Progression** — web_models_neuron_sprites_color_coded_early_band, web_models_neuron_sprites_middle_hidden_band, web_models_neuron_sprites_blue_active_penultimate_rows, web_models_neuron_sprites_output_class_band [INFERRED 0.85]

## Communities (29 total, 4 thin omitted)

### Community 0 - "Fashion Models & Cascade"
Cohesion: 0.05
Nodes (24): BaseLineFashionCNN, FashionGlassBoxWrapper, FashionMNISTLargeCNN, load_fashion_baseline(), load_fashion_cascade(), _collect_large_cnn(), _encode_png_b64(), export_fashion_baseline_onnx() (+16 more)

### Community 1 - "Image Preprocessing & Segmentation"
Cohesion: 0.08
Nodes (21): bilinear_resize(), bilinear_shift(), center_of_mass(), DigitBox, _find_component_boxes(), frame_digit_mnist(), merge_overlapping_x_boxes(), segment_and_preprocess() (+13 more)

### Community 2 - "Web Studio State & Setup"
Cohesion: 0.04
Nodes (44): activeCmFilter, brushSlider, brushValueEl, canvasHintEl, CLASS_COLORS, conv1Canvases, conv2Canvases, conv3Canvases (+36 more)

### Community 3 - "FeatureScope UI & Architecture"
Cohesion: 0.06
Nodes (40): BaselineCNN, BaseLineFashionCNN (TinyVGG), Digits · MNIST Mode, digitscope Python Package (src/digitscope/), Synchronized Dual 10×10 Error Atlas, Fashion · Apparel (Fashion-MNIST) Mode, FeatureScope, HardenedCNN (+32 more)

### Community 4 - "HardenedCNN & Training Core"
Cohesion: 0.07
Nodes (11): _collect_all(), HardenedCNN, closure(), collect_features(), evaluate_loader(), main(), _recalibrate_bn(), _set_bn_train() (+3 more)

### Community 5 - "Mechanistic Neuron Atlas Builders"
Cohesion: 0.07
Nodes (18): _adapt_conv1_desc_for_fashion(), _adapt_spatial_label(), build_fashion_neuron_atlas(), _format_garment_list(), build_neuron_atlas(), classify_conv1_kernel(), describe_spatial_focus(), fold_conv_bn() (+10 more)

### Community 7 - "Data Loaders & Augmentations"
Cohesion: 0.12
Nodes (6): default_num_workers(), get_eval_transform(), get_hardened_train_transform(), get_mnist_loaders(), set_seed(), stratified_split_indices()

### Community 8 - "Procedural Outlier Dataset"
Cohesion: 0.10
Nodes (5): get_outlier_dataset(), ProceduralOutlierDataset, RandomGaussianNoise, RandomStrokeMorphology, TransposeTensor

### Community 9 - "Calibration & Parametric UMAP"
Cohesion: 0.16
Nodes (8): build_glassbox_and_atlas(), _encode_png_b64(), fit_parametric_umap(), _fit_parametric_umap_pytorch(), main(), export_glassbox_onnx(), compute_ece(), GlassBoxWrapper

### Community 10 - "Interactive X-Ray Graph View"
Cohesion: 0.19
Nodes (8): computeHiddenRadius(), NetworkGraphView, pickSplitIndices(), renderColoredDecomposition(), renderGrayDigit(), rgbCss(), sampleInputNodes(), shapeConvToSparse()

### Community 11 - "Neuron Inspector & Live X-Ray"
Cohesion: 0.12
Nodes (18): appendLivePoint(), computeGridFocus(), computeLayerRank(), createInspectorTile(), createWiringChip(), drawConv1KernelCanvas(), drawInputStripCanvas(), drawLiveConv1ResponseCanvas() (+10 more)

### Community 12 - "ONNX Parity Test Suite"
Cohesion: 0.18
Nodes (6): _find_checkpoint(), _run_ort(), test_baseline_onnx_parity(), test_exported_web_baseline_onnx_parity(), test_exported_web_glassbox_onnx_parity(), test_glassbox_multi_output_onnx_parity()

### Community 13 - "Model Evaluation & OOD Metrics"
Cohesion: 0.16
Nodes (6): compute_auroc(), evaluate_model(), load_hardened_bundle(), normalized_entropy(), _score_batch(), _to_norm_tensor()

### Community 14 - "3D Intro Spiral Tunnel"
Cohesion: 0.20
Nodes (11): buildMixedDatasetAtlas(), compileShader(), createTubeGeometry(), finishIntro(), getMixedDatasetAtlas(), loadSprite(), runIntro(), startFallback2DTunnel() (+3 more)

### Community 15 - "Error Atlas & Feature Rendering"
Cohesion: 0.30
Nodes (15): argmax(), buildConfusionTableHtml(), cfg(), getClassName(), getShortName(), pushNetworkGraphState(), renderAllItemsFlowStrip(), renderConfusionMatrixAndMistakes() (+7 more)

### Community 16 - "Fashion Sample Sprite Atlas"
Cohesion: 0.14
Nodes (15): Footwear Class: Ankle Boot, Accessory Class: Bag / Handbag, Garment Class: Coat / Jacket, Garment Class: Dress, Garment Class: Pullover / Hoodie, Footwear Class: Sandal / Heeled Sandal, Garment Class: Shirt / Blouse, Footwear Class: Sneaker (+7 more)

### Community 17 - "ONNX Model Export CLI"
Cohesion: 0.24
Nodes (4): export_baseline_onnx(), main(), resolve_baseline_checkpoint(), _run_torch_onnx_export()

### Community 18 - "Mode Switching & UMAP Canvas"
Cohesion: 0.33
Nodes (12): buildUmapLegend(), ensureModeLoaded(), mapUmapToCanvas(), prerenderUmapAtlas(), refreshProbRowLabels(), renderUmapPoints(), resetReadouts(), store() (+4 more)

### Community 19 - "BaselineCNN & Evaluation Entry"
Cohesion: 0.22
Nodes (3): main(), BaselineCNN, load_baseline_model()

### Community 20 - "Digit Neuron Sprite Atlas"
Cohesion: 0.22
Nodes (11): Blue-Tinted Active Penultimate Neuron Rows, Color-Coded Early Layer Neuron Band, Column 1 Neuron Prototype Cell, Columns 2-4 Top-Activating Digit Samples, Four-Column Neuron Row Layout, Dark-Background Hidden Layer Neuron Band, MNIST Handwritten Digits Model Inspection, Ordered MNIST Output Class Band (Digits 0-9) (+3 more)

### Community 21 - "Fashion Neuron Sprite Atlas"
Cohesion: 0.24
Nodes (10): Fashion-MNIST Clothing and Footwear Categories, Column 0 Neuron Feature / Weight Visualization Tile, Bottom Section Monochrome Garment and Footwear Rows, Empty Black Sample Slots in Red-Tinted Rows, Upper Section Multi-Color Tinted Neuron Rows, Neural Network Neuron Feature and Example Inspection Texture Atlas, Lower Section Alternating Red and Blue Neuron Rows, Per-Neuron 6-Tile Horizontal Row Layout (+2 more)

### Community 22 - "Preset & Garment Canvas Drawing"
Cohesion: 0.29
Nodes (8): clearAll(), drawGarmentBag(), drawGarmentCoat(), drawGarmentSneaker(), drawGarmentTrouser(), drawGarmentTshirt(), drawPreset(), sampleRealFashionItem()

### Community 23 - "Canvas Inference & Occlusion"
Cohesion: 0.33
Nodes (7): applyDistortions28x28(), drawBoundingBoxes(), drawEraserRing(), endStroke(), runBatchedOcclusion(), scheduleInference(), softmax()

### Community 24 - "Model & Temperature Scaling Tests"
Cohesion: 0.33
Nodes (3): test_baseline_and_hardened_output_shapes_and_raw_logits(), test_temperature_scaler_never_sharpens_below_one(), test_temperature_scaling_reduces_nll_and_ece_on_overconfident_logits()

### Community 25 - "MNIST Digit Sample Atlas"
Cohesion: 0.40
Nodes (6): Ambiguous Handwritten Strokes (Row 5 Col 6 and Row 7 Col 6), Grayscale Digit Tiles (White Strokes on Black Background), 8x8 Tile Grid Layout (64 Digit Cells), MNIST Handwritten Digit Classes (0-9), MNIST Handwritten Digit Sprite Sheet, Web UI Sample Digit Gallery and Test Input Asset

## Ambiguous Edges - Review These
- `MNIST Handwritten Digit Sprite Sheet` → `Ambiguous Handwritten Strokes (Row 5 Col 6 and Row 7 Col 6)`  [AMBIGUOUS]
  web/assets/mnist_samples.png · relation: contains
- `Red Mottled Prototype / Blank Sample Rows` → `Blue-Tinted Active Penultimate Neuron Rows`  [AMBIGUOUS]
  web/models/neuron_sprites.png · relation: contrasts_inactive_or_unassigned_neurons_with

## Knowledge Gaps
- **34 isolated node(s):** `digitscope`, `PyTorch`, `BaselineCNN`, `BaseLineFashionCNN (TinyVGG)`, `Hardened Fashion Cascade (Large CNN + 3-Class Weighted Specialist)` (+29 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 251 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **4 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `FeatureScope Studio Page (index.html)` connect `FeatureScope UI & Architecture` to `Web Studio State & Setup`, `Interactive X-Ray Graph View`, `3D Intro Spiral Tunnel`?**
  _High betweenness centrality (0.065) - this node is a cross-community bridge._
- **Are the 8 inferred relationships involving `TemperatureScaler` (e.g. with `evaluate_model()` and `_score_batch()`) actually correct?**
  _`TemperatureScaler` has 8 INFERRED edges - model-reasoned connections that need verification._
- **What connects `digitscope`, `PyTorch`, `BaselineCNN` to the rest of the system?**
  _34 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `Fashion Models & Cascade` be split into smaller, more focused modules?**
  _Cohesion score 0.05267778753292362 - nodes in this community are weakly interconnected._
- **Why does `HardenedCNN` connect `HardenedCNN & Training Core` to `Fashion Models & Cascade`, `Mechanistic Neuron Atlas Builders`, `Fashion Pipeline & Utilities`, `Data Loaders & Augmentations`, `Calibration & Parametric UMAP`, `ONNX Parity Test Suite`, `Model Evaluation & OOD Metrics`, `BaselineCNN & Evaluation Entry`, `Model & Temperature Scaling Tests`?**
  _High betweenness centrality (0.028) - this node is a cross-community bridge._

### Low-confidence Hints
_AMBIGUOUS edges — the extractor was unsure. Verify before acting on these._

- **What is the exact relationship between `MNIST Handwritten Digit Sprite Sheet` and `Ambiguous Handwritten Strokes (Row 5 Col 6 and Row 7 Col 6)`?**
  _Edge tagged AMBIGUOUS (relation: contains) - confidence is low._
- **What is the exact relationship between `Red Mottled Prototype / Blank Sample Rows` and `Blue-Tinted Active Penultimate Neuron Rows`?**
  _Edge tagged AMBIGUOUS (relation: contrasts_inactive_or_unassigned_neurons_with) - confidence is low._