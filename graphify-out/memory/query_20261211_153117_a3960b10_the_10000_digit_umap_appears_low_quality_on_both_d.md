---
type: "query"
date: "2026-12-11T15:31:17.310991+00:00"
question: "the 10000 digit UMAP appears low quality on both digit classifier and the fashion classifier"
contributor: "graphify"
outcome: "useful"
source_nodes: ["prerenderUmapAtlas()", "renderUmapPoints()", "mapUmapToCanvas()", "Neural Network X-Ray & UMAP Atlas Panel"]
---

# Q: the 10000 digit UMAP appears low quality on both digit classifier and the fashion classifier

## Answer

Expanded from original query via vocab: ['umap', 'atlas', 'canvas', 'render', 'prerender', 'points', 'map', 'digit', 'fashion', 'legend']. Traversed prerenderUmapAtlas() (web/app.js:L1728), renderUmapPoints() (web/app.js:L1830), mapUmapToCanvas() (web/app.js:L1717), and Neural Network X-Ray & UMAP Atlas Panel (web/index.html:L544). Fixed fixed 440x275 1x canvas upscaling blur by adding HiDPI (2x-3x) DPR scaling and ResizeObserver-backed offscreen/main canvas sizing in web/app.js and bumping HTML canvas fallback/cache tag in web/index.html.

## Outcome

- Signal: useful

## Source Nodes

- prerenderUmapAtlas()
- renderUmapPoints()
- mapUmapToCanvas()
- Neural Network X-Ray & UMAP Atlas Panel