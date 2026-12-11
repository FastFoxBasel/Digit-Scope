/* FeatureScope — 3D Mixed MNIST + Fashion-MNIST Spiral Intro (Pure WebGL + 2D Fallback)
 * Phase 1: Infinitely spins horizontally with zero inward movement until "Enter studio" is clicked.
 * Phase 2: Button fades out, camera zooms inward for 2s, and scene dims cleanly to pure black
 *          so only "FeatureScope" remains visible at the end before revealing the studio.
 */

(function () {
  const INTRO_DURATION_MS = 2000;
  const END_HOLD_MS = 260;
  const MNIST_SPRITE_URL = "./assets/mnist_samples.png?v=fs3";
  const FASHION_SPRITE_URL = "./assets/fashion_samples.png?v=fs3";

  function loadSprite(url) {
    return new Promise((resolve, reject) => {
      const image = new Image();
      image.crossOrigin = "anonymous";
      image.onload = () => resolve(image);
      image.onerror = reject;
      image.src = url;
    });
  }

  // -------------------------------------------------------------------------
  // 1. Build High-Res 2048x2048 Mixed MNIST + Fashion-MNIST Atlas (8x8 = 64 tiles)
  // -------------------------------------------------------------------------
  function buildMixedDatasetAtlas(mnistImg, fashionImg) {
    const GRID = 8;
    const CELL = 256;
    const atlas = document.createElement("canvas");
    atlas.width = GRID * CELL;
    atlas.height = GRID * CELL;
    const ctx = atlas.getContext("2d");

    // Reusable 28x28 scratch canvas to isolate individual tiles cleanly
    const tileCanvas = document.createElement("canvas");
    tileCanvas.width = 28;
    tileCanvas.height = 28;
    const tileCtx = tileCanvas.getContext("2d", { willReadFrequently: true });

    const pad = Math.round(CELL * 0.06);
    const drawSize = CELL - pad * 2;

    for (let slot = 0; slot < GRID * GRID; slot++) {
      const row = Math.floor(slot / GRID);
      const col = slot % GRID;
      const ox = col * CELL;
      const oy = row * CELL;

      // Alternate 50/50 between MNIST (even slots) and Fashion-MNIST (odd slots)
      const useFashion = slot % 2 === 1;
      let srcImg = useFashion ? fashionImg : mnistImg;
      if (!srcImg) srcImg = mnistImg || fashionImg;

      const srcIndex = Math.floor(slot / 2) % 64;
      const srcRow = Math.floor(srcIndex / GRID);
      const srcCol = srcIndex % GRID;

      ctx.save();
      ctx.beginPath();
      ctx.rect(ox, oy, CELL, CELL);
      ctx.clip();

      // Pure black 28x28 background
      ctx.fillStyle = "#000000";
      ctx.fillRect(ox, oy, CELL, CELL);

      if (srcImg) {
        tileCtx.clearRect(0, 0, 28, 28);
        tileCtx.drawImage(srcImg, srcCol * 28, srcRow * 28, 28, 28, 0, 0, 28, 28);
        ctx.imageSmoothingEnabled = false;
        ctx.drawImage(tileCanvas, 0, 0, 28, 28, ox + pad, oy + pad, drawSize, drawSize);
      } else {
        // Offline fallback silhouette if sprite PNGs failed to load
        ctx.fillStyle = "#ededed";
        ctx.font = '600 120px "IBM Plex Mono", monospace';
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(String(slot % 10), ox + CELL / 2, oy + CELL / 2);
      }

      // Subtle hairline tile frame so adjacent black 28x28 tiles remain crisp on cylinder wall
      ctx.strokeStyle = "rgba(237, 237, 237, 0.14)";
      ctx.lineWidth = 2;
      ctx.strokeRect(ox + 1, oy + 1, CELL - 2, CELL - 2);

      ctx.restore();
    }

    return atlas;
  }

  // -------------------------------------------------------------------------
  // 2. WebGL 3D Cylindrical Spiral Geometry & Shaders
  // -------------------------------------------------------------------------
  const VERT_SRC = `
    precision mediump float;

    attribute vec3 aParams;   // x = angle theta, y = base z, z = random seed
    attribute vec2 aLocalUV;  // local card UV in [0, 1] x [0, 1]
    attribute vec2 aTileBase; // atlas tile origin (col/8, row/8)

    uniform float uTravel;
    uniform float uTime;
    uniform float uAspect;
    uniform float uRoll;
    uniform float uFovScale;
    uniform float uLoopLen;
    uniform float uRadius;
    uniform float uZoomActive;
    uniform vec2 uCardArcHeight; // x = angular half-span (rad), y = z height

    varying vec2 vAtlasUV;
    varying vec2 vLocalUV;
    varying float vDepth;
    varying float vAngle;

    void main() {
      float thetaCenter = aParams.x;
      float seed = aParams.z;

      // Wrap z seamlessly along the tube; stays fixed while uTravel == 0
      float zSpan = uLoopLen;
      float zMod = mod(aParams.y + uTravel, zSpan);
      float zCenter = zMod - (zSpan - 1.2); // range roughly [-(zSpan-1.2), +1.2]

      // Minimal radial variation; gentle air flutter activates during inward zoom
      float flutterWave = sin(uTime * 5.2 + seed * 24.0 + aLocalUV.x * 3.1) * 0.04 * uZoomActive;
      float radialOffset = flutterWave * (1.0 - aLocalUV.y) + (fract(seed * 7.13) - 0.5) * 0.08;

      // Local curved position on the inside wall of the cylinder
      float angle = thetaCenter + (aLocalUV.x - 0.5) * uCardArcHeight.x;
      float r = uRadius + radialOffset;
      float x = r * cos(angle);
      float y = r * sin(angle);
      float z = zCenter + (aLocalUV.y - 0.5) * uCardArcHeight.y;

      // Keep camera centered during horizontal spin; subtle sway during dive
      float camX = sin(uTime * 1.4) * 0.14 * uZoomActive;
      float camY = cos(uTime * 1.1) * 0.11 * uZoomActive;
      float rx = x - camX;
      float ry = y - camY;

      float cr = cos(uRoll);
      float sr = sin(uRoll);
      float xRot = rx * cr - ry * sr;
      float yRot = rx * sr + ry * cr;

      // Standard right-handed perspective projection looking down -Z
      float zNear = 0.25;
      float zFar = zSpan + 2.0;
      float f = uFovScale;

      vec4 clip;
      clip.x = xRot * (f / uAspect);
      clip.y = yRot * f;
      clip.z = -(z * (zFar + zNear) + 2.0 * zFar * zNear) / (zFar - zNear);
      clip.w = -z;

      gl_Position = clip;

      // Inset slightly inside atlas cell to prevent mipmap bleeding across neighboring tiles
      float inset = 0.004;
      vec2 paddedLocal = mix(vec2(inset), vec2(1.0 - inset), aLocalUV);
      vAtlasUV = aTileBase + paddedLocal / 8.0;
      vLocalUV = aLocalUV;
      vDepth = -z;
      vAngle = angle + uRoll;
    }
  `;

  const FRAG_SRC = `
    precision mediump float;

    uniform sampler2D uAtlas;
    uniform float uLoopLen;
    uniform float uFade;

    varying vec2 vAtlasUV;
    varying vec2 vLocalUV;
    varying float vDepth;
    varying float vAngle;

    void main() {
      vec3 texCol = texture2D(uAtlas, vAtlasUV).rgb;

      // Crisp border falloff at card edges
      vec2 edgeDist = min(vLocalUV, 1.0 - vLocalUV);
      float edgeAO = smoothstep(0.0, 0.035, min(edgeDist.x, edgeDist.y));

      // Balanced cylindrical rim lighting so white 28x28 glyphs & garments pop against pure black
      float dirLight = 0.86 + 0.14 * sin(vAngle + 0.9);
      float nearLight = 0.56 + 0.58 * exp(-max(vDepth, 0.0) * 0.055);
      vec3 lit = texCol * dirLight * nearLight * mix(0.82, 1.0, edgeAO);

      // Exponential depth fog into pure black void
      vec3 fogColor = vec3(0.0, 0.0, 0.0);
      vec3 coreTint = vec3(0.012, 0.014, 0.018);
      float normDepth = max(vDepth, 0.0) / (uLoopLen * 0.58);
      float fogFactor = 1.0 - exp(-(normDepth * normDepth));
      vec3 finalFog = mix(coreTint, fogColor, smoothstep(0.35, 1.0, fogFactor));

      float nearFade = smoothstep(0.35, 1.15, vDepth);
      vec3 col = mix(lit, finalFog, clamp(fogFactor, 0.0, 1.0));
      col *= nearFade * uFade;

      gl_FragColor = vec4(col, 1.0);
    }
  `;

  function compileShader(gl, type, src) {
    const sh = gl.createShader(type);
    gl.shaderSource(sh, src);
    gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
      console.error("Shader compile error:", gl.getShaderInfoLog(sh));
      return null;
    }
    return sh;
  }

  function createTubeGeometry(numRings, cardsPerRing, ringSpacing) {
    const SUB_X = 3; // horizontal curvature subdivisions per tile
    const SUB_Y = 2; // vertical subdivisions per tile

    const params = [];
    const localUVs = [];
    const tileBases = [];
    const indices = [];

    let vertCount = 0;

    for (let ring = 0; ring < numRings; ring++) {
      const zBase = ring * ringSpacing;
      const stagger = (ring % 2) * (Math.PI / cardsPerRing);

      for (let c = 0; c < cardsPerRing; c++) {
        const theta = (c / cardsPerRing) * Math.PI * 2 + stagger;
        const cardIdx = ring * cardsPerRing + c;
        // 13 is odd & coprime to 64, guaranteeing MNIST (even) / Fashion (odd) alternation around each ring
        const slot = (cardIdx * 13 + ring * 7) % 64;
        const tileCol = (slot % 8) / 8;
        const tileRow = Math.floor(slot / 8) / 8;
        const seed = ((cardIdx * 9301 + 49297) % 233280) / 233280;

        const baseVertex = vertCount;

        for (let iy = 0; iy <= SUB_Y; iy++) {
          const v = iy / SUB_Y;
          for (let ix = 0; ix <= SUB_X; ix++) {
            const u = ix / SUB_X;
            params.push(theta, zBase, seed);
            localUVs.push(u, v);
            tileBases.push(tileCol, tileRow);
            vertCount++;
          }
        }

        const stride = SUB_X + 1;
        for (let iy = 0; iy < SUB_Y; iy++) {
          for (let ix = 0; ix < SUB_X; ix++) {
            const a = baseVertex + iy * stride + ix;
            const b = a + 1;
            const d = a + stride;
            const e = d + 1;
            indices.push(a, b, d, b, e, d);
          }
        }
      }
    }

    return {
      params: new Float32Array(params),
      localUVs: new Float32Array(localUVs),
      tileBases: new Float32Array(tileBases),
      indices: new Uint16Array(indices),
    };
  }

  // -------------------------------------------------------------------------
  // 3. Fallback 2D Canvas Tunnel (if WebGL is unavailable)
  // -------------------------------------------------------------------------
  function startFallback2DTunnel(canvas, atlas, onComplete) {
    let targetCanvas = canvas;
    let ctx = targetCanvas.getContext("2d");
    if (!ctx && targetCanvas.parentNode) {
      const fresh = targetCanvas.cloneNode(false);
      targetCanvas.parentNode.replaceChild(fresh, targetCanvas);
      targetCanvas = fresh;
      ctx = targetCanvas.getContext("2d");
    }
    if (!ctx) {
      return {
        triggerZoom: () => onComplete(),
        stop: () => {},
      };
    }

    const startTime = performance.now();
    let zoomStartTime = null;
    let rafId = 0;
    let stopped = false;

    const cards = Array.from({ length: 72 }, (_, i) => ({
      baseAngle: ((i % 12) / 12) * Math.PI * 2 + (Math.floor(i / 12) % 2) * 0.26,
      z: 2.2 + Math.floor(i / 12) * 2.4 + (i % 3) * 0.25,
      slot: (i * 11) % 64,
    }));

    function triggerZoom() {
      if (stopped || zoomStartTime !== null) return;
      zoomStartTime = performance.now();
    }

    function frame(now) {
      if (stopped) return;
      try {
        const elapsed = now - startTime;
        const tSec = elapsed / 1000;

        const dpr = Math.min(window.devicePixelRatio || 1, 2);
        const w = Math.floor(window.innerWidth * dpr);
        const h = Math.floor(window.innerHeight * dpr);
        if (targetCanvas.width !== w || targetCanvas.height !== h) {
          targetCanvas.width = w;
          targetCanvas.height = h;
        }

        ctx.fillStyle = "#000000";
        ctx.fillRect(0, 0, w, h);

        let p = 0;
        let fade = Math.min(1, elapsed / 260);
        let spinOffset = tSec * 0.42;

        if (zoomStartTime !== null) {
          const zoomElapsed = now - zoomStartTime;
          const zoomSec = zoomElapsed / 1000;
          p = Math.min(1, zoomElapsed / INTRO_DURATION_MS);
          const speed = Math.pow(p, 2.1) * 0.55;
          cards.forEach((c) => {
            c.z -= speed;
            if (c.z < 0.35) c.z += 15;
          });
          // Dim linearly to pure black over the 2s zoom so only "FeatureScope" remains visible
          fade = Math.max(0, 1 - p);
        }

        const cx = w / 2;
        const cy = h / 2;
        const focal = Math.min(w, h) * 0.9;
        const sorted = [...cards].sort((a, b) => b.z - a.z);

        for (const c of sorted) {
          const scale = focal / c.z;
          const r = 1.9 * scale;
          const ang = c.baseAngle + spinOffset;
          const x = cx + Math.cos(ang) * r;
          const y = cy + Math.sin(ang) * r;
          const sz = 0.72 * scale;
          const depthAlpha = Math.min(1, Math.max(0, 1 - c.z / 15));
          ctx.save();
          ctx.globalAlpha = depthAlpha * fade;
          ctx.translate(x, y);
          ctx.rotate(ang + Math.PI / 2);
          const sx = (c.slot % 8) * 256;
          const sy = Math.floor(c.slot / 8) * 256;
          ctx.drawImage(atlas, sx, sy, 256, 256, -sz / 2, -sz / 2, sz, sz);
          ctx.restore();
        }

        if (zoomStartTime !== null && p >= 1) {
          ctx.fillStyle = "#000000";
          ctx.fillRect(0, 0, w, h);
          onComplete();
          return;
        }
        rafId = requestAnimationFrame(frame);
      } catch (err) {
        console.error("2D fallback tunnel error:", err);
        onComplete();
      }
    }

    rafId = requestAnimationFrame(frame);
    return {
      triggerZoom,
      stop: () => {
        stopped = true;
        cancelAnimationFrame(rafId);
      },
    };
  }

  // -------------------------------------------------------------------------
  // 4. WebGL Tunnel Controller
  // -------------------------------------------------------------------------
  function startWebGLTunnel(canvas, atlas, onComplete) {
    const gl = canvas.getContext("webgl", {
      antialias: true,
      alpha: false,
      powerPreference: "high-performance",
    });
    if (!gl) {
      return startFallback2DTunnel(canvas, atlas, onComplete);
    }

    const vs = compileShader(gl, gl.VERTEX_SHADER, VERT_SRC);
    const fs = compileShader(gl, gl.FRAGMENT_SHADER, FRAG_SRC);
    if (!vs || !fs) {
      return startFallback2DTunnel(canvas, atlas, onComplete);
    }

    const prog = gl.createProgram();
    gl.attachShader(prog, vs);
    gl.attachShader(prog, fs);
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
      console.error("WebGL link error:", gl.getProgramInfoLog(prog));
      return startFallback2DTunnel(canvas, atlas, onComplete);
    }
    gl.useProgram(prog);

    const NUM_RINGS = 26;
    const CARDS_PER_RING = 12;
    const RING_SPACING = 1.32;
    const LOOP_LEN = NUM_RINGS * RING_SPACING;
    const RADIUS = 3.15;
    const CARD_ARC = ((Math.PI * 2) / CARDS_PER_RING) * 0.84;
    const CARD_HEIGHT = RING_SPACING * 0.84;

    const geo = createTubeGeometry(NUM_RINGS, CARDS_PER_RING, RING_SPACING);

    function bindAttrib(data, name, size) {
      const buf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, buf);
      gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
      const loc = gl.getAttribLocation(prog, name);
      gl.enableVertexAttribArray(loc);
      gl.vertexAttribPointer(loc, size, gl.FLOAT, false, 0, 0);
      return buf;
    }

    const bParams = bindAttrib(geo.params, "aParams", 3);
    const bUVs = bindAttrib(geo.localUVs, "aLocalUV", 2);
    const bTiles = bindAttrib(geo.tileBases, "aTileBase", 2);

    const idxBuf = gl.createBuffer();
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, idxBuf);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, geo.indices, gl.STATIC_DRAW);

    // Upload 2048x2048 mixed dataset atlas texture with mipmaps + anisotropy
    const tex = gl.createTexture();
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, atlas);
    gl.generateMipmap(gl.TEXTURE_2D);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);

    const aniso =
      gl.getExtension("EXT_texture_filter_anisotropic") ||
      gl.getExtension("WEBKIT_EXT_texture_filter_anisotropic");
    if (aniso) {
      const maxAniso = gl.getParameter(aniso.MAX_TEXTURE_MAX_ANISOTROPY_EXT);
      gl.texParameterf(gl.TEXTURE_2D, aniso.TEXTURE_MAX_ANISOTROPY_EXT, Math.min(8, maxAniso));
    }

    // Uniform locations
    const uTravel = gl.getUniformLocation(prog, "uTravel");
    const uTime = gl.getUniformLocation(prog, "uTime");
    const uAspect = gl.getUniformLocation(prog, "uAspect");
    const uRoll = gl.getUniformLocation(prog, "uRoll");
    const uFovScale = gl.getUniformLocation(prog, "uFovScale");
    const uLoopLen = gl.getUniformLocation(prog, "uLoopLen");
    const uRadius = gl.getUniformLocation(prog, "uRadius");
    const uZoomActive = gl.getUniformLocation(prog, "uZoomActive");
    const uCardArcHeight = gl.getUniformLocation(prog, "uCardArcHeight");
    const uAtlas = gl.getUniformLocation(prog, "uAtlas");
    const uFade = gl.getUniformLocation(prog, "uFade");

    gl.uniform1i(uAtlas, 0);
    gl.uniform1f(uLoopLen, LOOP_LEN);
    gl.uniform1f(uRadius, RADIUS);
    gl.uniform2f(uCardArcHeight, CARD_ARC, CARD_HEIGHT);

    gl.disable(gl.CULL_FACE);
    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LEQUAL);
    gl.clearColor(0.0, 0.0, 0.0, 1.0);

    const startTime = performance.now();
    let zoomStartTime = null;
    let rollAtZoom = 0;
    let currentRoll = 0;
    let rafId = 0;
    let stopped = false;

    function triggerZoom() {
      if (stopped || zoomStartTime !== null) return;
      zoomStartTime = performance.now();
      rollAtZoom = currentRoll;
    }

    function resize() {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const w = Math.max(1, Math.floor(window.innerWidth * dpr));
      const h = Math.max(1, Math.floor(window.innerHeight * dpr));
      if (canvas.width !== w || canvas.height !== h) {
        canvas.width = w;
        canvas.height = h;
      }
      gl.viewport(0, 0, canvas.width, canvas.height);
    }

    function frame(now) {
      if (stopped) return;
      try {
        resize();

        const elapsed = now - startTime;
        const tSec = elapsed / 1000;

        let p = 0;
        let travel = 0;
        let roll = tSec * 0.42;
        let fovScale = 1.48;
        let fade = Math.min(1, elapsed / 260);
        let zoomActive = 0;

        if (zoomStartTime !== null) {
          const zoomElapsed = now - zoomStartTime;
          const zoomSec = zoomElapsed / 1000;
          p = Math.min(1, zoomElapsed / INTRO_DURATION_MS);

          // Inward dive starts at zero velocity on click and accelerates throughout
          travel = Math.pow(p, 2.75) * 58.0;
          roll = rollAtZoom + zoomSec * 0.42 + Math.pow(p, 2.4) * 0.75;
          fovScale = 1.48 - Math.pow(p, 3.0) * 0.52;

          // Screen dims linearly to pure black over the 2s zoom
          fade = Math.max(0, 1 - p);
          zoomActive = Math.min(1, zoomSec / 0.35);
        }

        currentRoll = roll;

        gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
        gl.uniform1f(uTravel, travel);
        gl.uniform1f(uTime, tSec);
        gl.uniform1f(uAspect, canvas.width / canvas.height);
        gl.uniform1f(uRoll, roll);
        gl.uniform1f(uFovScale, fovScale);
        gl.uniform1f(uZoomActive, zoomActive);
        gl.uniform1f(uFade, fade);

        gl.drawElements(gl.TRIANGLES, geo.indices.length, gl.UNSIGNED_SHORT, 0);

        if (zoomStartTime !== null && p >= 1) {
          gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
          onComplete();
          return;
        }
        rafId = requestAnimationFrame(frame);
      } catch (err) {
        console.error("WebGL tunnel render error:", err);
        onComplete();
      }
    }

    rafId = requestAnimationFrame(frame);

    return {
      triggerZoom,
      stop: () => {
        stopped = true;
        cancelAnimationFrame(rafId);
        gl.deleteTexture(tex);
        gl.deleteBuffer(bParams);
        gl.deleteBuffer(bUVs);
        gl.deleteBuffer(bTiles);
        gl.deleteBuffer(idxBuf);
        gl.deleteProgram(prog);
        gl.deleteShader(vs);
        gl.deleteShader(fs);
      },
    };
  }

  // -------------------------------------------------------------------------
  // 5. Asset Loader & Public Intro Orchestrator
  // -------------------------------------------------------------------------
  let cachedAtlas = null;
  let activeController = null;
  let activeCleanup = null;
  let isPlaying = false;

  async function getMixedDatasetAtlas() {
    if (cachedAtlas) return cachedAtlas;

    const [mnistRes, fashionRes] = await Promise.allSettled([
      loadSprite(MNIST_SPRITE_URL),
      loadSprite(FASHION_SPRITE_URL),
    ]);
    const mnistImg = mnistRes.status === "fulfilled" ? mnistRes.value : null;
    const fashionImg = fashionRes.status === "fulfilled" ? fashionRes.value : null;

    cachedAtlas = buildMixedDatasetAtlas(mnistImg, fashionImg);
    return cachedAtlas;
  }

  function finishIntro(overlayEl, onReveal) {
    if (!isPlaying) return;
    isPlaying = false;

    if (activeCleanup) {
      activeCleanup();
      activeCleanup = null;
    }

    if (activeController) {
      activeController.stop();
      activeController = null;
    }

    const cleanupDom = () => {
      overlayEl.classList.add("is-done");
      overlayEl.style.display = "none";
      document.body.classList.remove("intro-active");
      if (typeof onReveal === "function") onReveal();
    };

    if (typeof gsap !== "undefined") {
      gsap.to(overlayEl, {
        opacity: 0,
        scale: 1.06,
        duration: 0.45,
        ease: "power2.inOut",
        onComplete: cleanupDom,
      });
    } else {
      cleanupDom();
    }
  }

  async function runIntro({ onReveal } = {}) {
    const overlayEl = document.getElementById("intro-overlay");
    const canvas = document.getElementById("intro-canvas");
    const enterBtn = document.getElementById("intro-enter-btn");
    const skipBtn = document.getElementById("intro-skip-btn");

    if (!overlayEl || !canvas) {
      document.body.classList.remove("intro-active");
      if (typeof onReveal === "function") onReveal();
      return;
    }

    if (activeCleanup) {
      activeCleanup();
      activeCleanup = null;
    }
    if (activeController) {
      activeController.stop();
      activeController = null;
    }

    isPlaying = true;
    document.body.classList.add("intro-active");
    overlayEl.classList.remove("is-done");
    overlayEl.style.display = "block";
    overlayEl.style.opacity = "1";
    overlayEl.style.transform = "scale(1)";

    if (enterBtn) {
      enterBtn.disabled = false;
      enterBtn.classList.remove("is-fading");
    }
    if (skipBtn) {
      skipBtn.disabled = false;
      skipBtn.classList.remove("is-fading");
    }

    let watchdog = null;
    let holdTimer = null;
    let zoomTriggered = false;

    const fadeButtons = () => {
      if (enterBtn) {
        enterBtn.disabled = true;
        enterBtn.classList.add("is-fading");
      }
      if (skipBtn) {
        skipBtn.disabled = true;
        skipBtn.classList.add("is-fading");
      }
    };

    const startZoomPhase = () => {
      if (!isPlaying || zoomTriggered) return;
      zoomTriggered = true;
      fadeButtons();

      const prefersReduced = window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
      if (prefersReduced) {
        holdTimer = setTimeout(() => finishIntro(overlayEl, onReveal), 420);
        return;
      }

      // Safety watchdog starts only after the user clicks the button to begin zooming
      watchdog = setTimeout(() => {
        finishIntro(overlayEl, onReveal);
      }, INTRO_DURATION_MS + END_HOLD_MS + 1200);

      if (activeController) {
        activeController.triggerZoom();
      }
    };

    const onEnterClick = () => startZoomPhase();
    const onSkipClick = () => finishIntro(overlayEl, onReveal);
    const onKey = (e) => {
      if (e.key === "Escape") {
        e.preventDefault();
        finishIntro(overlayEl, onReveal);
      } else if (e.key === "Enter" || e.key === " ") {
        if (!zoomTriggered) {
          e.preventDefault();
          startZoomPhase();
        }
      }
    };

    enterBtn?.addEventListener("click", onEnterClick);
    skipBtn?.addEventListener("click", onSkipClick);
    window.addEventListener("keydown", onKey);

    activeCleanup = () => {
      clearTimeout(watchdog);
      clearTimeout(holdTimer);
      enterBtn?.removeEventListener("click", onEnterClick);
      skipBtn?.removeEventListener("click", onSkipClick);
      window.removeEventListener("keydown", onKey);
    };

    const atlas = await getMixedDatasetAtlas();
    if (!isPlaying) return;

    activeController = startWebGLTunnel(canvas, atlas, () => {
      clearTimeout(watchdog);
      holdTimer = setTimeout(() => {
        finishIntro(overlayEl, onReveal);
      }, END_HOLD_MS);
    });

    if (zoomTriggered && activeController) {
      activeController.triggerZoom();
    }
  }

  window.DigitScopeIntro = { runIntro };
})();
