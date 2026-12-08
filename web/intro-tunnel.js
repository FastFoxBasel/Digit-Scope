/* DigitScope — 3-Second 3D MNIST Paper-Tube Free-Fall Intro (Pure WebGL + 2D Fallback) */

(function () {
  const INTRO_DURATION_MS = 3000;
  const SPRITE_URL = "./assets/mnist_samples.png";
  const META_URL = "./assets/mnist_samples.json";

  // -------------------------------------------------------------------------
  // 1. Build High-Res 2048x2048 Archival Printed-Paper Atlas (8x8 = 64 sheets)
  // -------------------------------------------------------------------------
  function buildPaperAtlas(spriteImg, metaList) {
    const GRID = 8;
    const CELL = 256;
    const atlas = document.createElement("canvas");
    atlas.width = GRID * CELL;
    atlas.height = GRID * CELL;
    const ctx = atlas.getContext("2d");

    // Reusable 28x28 scratch canvas for crisp dark-ink digit rendering
    const digitSrc = document.createElement("canvas");
    digitSrc.width = 28;
    digitSrc.height = 28;
    const digitSrcCtx = digitSrc.getContext("2d", { willReadFrequently: true });

    const digitInk = document.createElement("canvas");
    digitInk.width = 28;
    digitInk.height = 28;
    const digitInkCtx = digitInk.getContext("2d");

    const paperTones = [
      [246, 241, 231],
      [240, 234, 222],
      [249, 246, 239],
      [235, 228, 215],
      [243, 238, 228],
    ];

    // Deterministic pseudo-random helper
    let rngState = 1337;
    function rand() {
      rngState = (rngState * 1664525 + 1013904223) >>> 0;
      return rngState / 4294967296;
    }

    // Subtle reusable fiber grain tile
    const grainCanvas = document.createElement("canvas");
    grainCanvas.width = 64;
    grainCanvas.height = 64;
    const grainCtx = grainCanvas.getContext("2d");
    const grainData = grainCtx.createImageData(64, 64);
    for (let i = 0; i < grainData.data.length; i += 4) {
      const v = rand() > 0.5 ? 255 : 40;
      grainData.data[i] = v;
      grainData.data[i + 1] = v - 4;
      grainData.data[i + 2] = v - 10;
      grainData.data[i + 3] = Math.floor(rand() * 14);
    }
    grainCtx.putImageData(grainData, 0, 0);
    const grainPattern = ctx.createPattern(grainCanvas, "repeat");

    for (let slot = 0; slot < GRID * GRID; slot++) {
      const row = Math.floor(slot / GRID);
      const col = slot % GRID;
      const ox = col * CELL;
      const oy = row * CELL;
      const meta = metaList && metaList[slot] ? metaList[slot] : { index: slot * 137, label: slot % 10 };

      // Paper base with slight warm archival tonal variation per sheet
      const tone = paperTones[slot % paperTones.length];
      const delta = Math.floor((rand() - 0.5) * 8);
      const r = Math.min(255, Math.max(210, tone[0] + delta));
      const g = Math.min(255, Math.max(205, tone[1] + delta));
      const b = Math.min(255, Math.max(195, tone[2] + delta));

      ctx.save();
      ctx.beginPath();
      ctx.rect(ox, oy, CELL, CELL);
      ctx.clip();

      // Base warm cotton paper fill
      ctx.fillStyle = `rgb(${r}, ${g}, ${b})`;
      ctx.fillRect(ox, oy, CELL, CELL);

      // Soft paper aging gradient across sheet
      const grad = ctx.createLinearGradient(ox, oy, ox + CELL, oy + CELL);
      grad.addColorStop(0, "rgba(255, 255, 255, 0.22)");
      grad.addColorStop(0.55, "rgba(0, 0, 0, 0)");
      grad.addColorStop(1, "rgba(65, 52, 34, 0.12)");
      ctx.fillStyle = grad;
      ctx.fillRect(ox, oy, CELL, CELL);

      // Subtle paper fiber grain
      ctx.fillStyle = grainPattern;
      ctx.fillRect(ox, oy, CELL, CELL);

      // Archival inner registration border & ruled lines
      ctx.strokeStyle = "rgba(30, 36, 48, 0.14)";
      ctx.lineWidth = 1.5;
      ctx.strokeRect(ox + 12, oy + 12, CELL - 24, CELL - 24);

      // Faint grid behind digit (like lab notebook / graph paper)
      ctx.strokeStyle = "rgba(30, 58, 92, 0.06)";
      ctx.lineWidth = 1;
      for (let gx = ox + 44; gx < ox + CELL - 24; gx += 28) {
        ctx.beginPath();
        ctx.moveTo(gx, oy + 40);
        ctx.lineTo(gx, oy + CELL - 38);
        ctx.stroke();
      }
      for (let gy = oy + 44; gy < oy + CELL - 38; gy += 28) {
        ctx.beginPath();
        ctx.moveTo(ox + 24, gy);
        ctx.lineTo(ox + CELL - 24, gy);
        ctx.stroke();
      }

      // Header print metadata
      ctx.fillStyle = "rgba(28, 34, 46, 0.56)";
      ctx.font = '600 12px "JetBrains Mono", monospace';
      ctx.textBaseline = "top";
      ctx.fillText(`MNIST #${String(meta.index).padStart(4, "0")}`, ox + 20, oy + 20);

      // Occasional subtle crimson archival dot (foreshadowing DigitScope error flags)
      if (slot % 11 === 3) {
        ctx.fillStyle = "rgba(220, 38, 68, 0.82)";
        ctx.beginPath();
        ctx.arc(ox + CELL - 24, oy + 26, 4.5, 0, Math.PI * 2);
        ctx.fill();
      } else {
        ctx.fillStyle = "rgba(28, 34, 46, 0.36)";
        ctx.fillText("28×28", ox + CELL - 58, oy + 20);
      }

      // Render real MNIST digit in rich dark charcoal ink onto paper
      if (spriteImg) {
        digitSrcCtx.clearRect(0, 0, 28, 28);
        digitSrcCtx.drawImage(spriteImg, col * 28, row * 28, 28, 28, 0, 0, 28, 28);
        const srcPixels = digitSrcCtx.getImageData(0, 0, 28, 28).data;
        const inkImg = digitInkCtx.createImageData(28, 28);
        for (let p = 0; p < 28 * 28; p++) {
          const v = srcPixels[p * 4]; // 0 = background, 255 = bright digit stroke
          // Boost contrast slightly so toner ink looks crisp on warm paper
          const alpha = Math.min(255, Math.floor(Math.pow(v / 255, 0.82) * 242));
          inkImg.data[p * 4] = 17;
          inkImg.data[p * 4 + 1] = 21;
          inkImg.data[p * 4 + 2] = 30;
          inkImg.data[p * 4 + 3] = alpha;
        }
        digitInkCtx.putImageData(inkImg, 0, 0);

        ctx.imageSmoothingEnabled = true;
        ctx.imageSmoothingQuality = "high";
        const pad = 42;
        const size = CELL - pad * 2;
        ctx.drawImage(digitInk, ox + pad, oy + pad + 2, size, size);
      } else {
        // Fallback crisp digit if sprite failed to load
        ctx.fillStyle = "#141822";
        ctx.font = '700 132px "Space Grotesk", sans-serif';
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(String(meta.label), ox + CELL / 2, oy + CELL / 2 + 4);
        ctx.textAlign = "left";
      }

      // Footer stamp
      ctx.fillStyle = "rgba(28, 34, 46, 0.48)";
      ctx.font = '600 11px "JetBrains Mono", monospace';
      ctx.textBaseline = "bottom";
      ctx.fillText(`LABEL: ${meta.label}`, ox + 20, oy + CELL - 18);
      ctx.fillText("TENSOR [1,28,28]", ox + CELL - 128, oy + CELL - 18);

      // Subtle dark edge bevel around each printed sheet
      ctx.strokeStyle = "rgba(18, 16, 12, 0.25)";
      ctx.lineWidth = 4;
      ctx.strokeRect(ox + 2, oy + 2, CELL - 4, CELL - 4);

      ctx.restore();
    }

    return atlas;
  }

  // -------------------------------------------------------------------------
  // 2. WebGL 3D Cylindrical Paper-Tube Geometry & Shaders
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
    uniform vec2 uCardArcHeight; // x = angular half-span (rad), y = z height

    varying vec2 vAtlasUV;
    varying vec2 vLocalUV;
    varying float vDepth;
    varying float vFlutter;
    varying float vAngle;

    void main() {
      float thetaCenter = aParams.x;
      float seed = aParams.z;

      // Wrap z seamlessly along the tube so camera falls endlessly forward (-Z -> 0)
      float zSpan = uLoopLen;
      float zMod = mod(aParams.y + uTravel, zSpan);
      float zCenter = zMod - (zSpan - 1.2); // range roughly [-(zSpan-1.2), +1.2]

      // Subtle paper flutter/curl as rushing air hits the sheet edge
      float flutterWave = sin(uTime * 6.5 + seed * 24.0 + aLocalUV.x * 3.1) * 0.055;
      float cornerCurl = (1.0 - aLocalUV.y) * (aLocalUV.x - 0.5) * 0.09 * sin(uTime * 4.2 + seed * 17.0);
      float radialOffset = flutterWave * (1.0 - aLocalUV.y) + cornerCurl + (fract(seed * 7.13) - 0.5) * 0.14;

      // Local curved position on the inside wall of the cylinder
      float angle = thetaCenter + (aLocalUV.x - 0.5) * uCardArcHeight.x;
      float r = uRadius + radialOffset;
      float x = r * cos(angle);
      float y = r * sin(angle);
      // v=0 (top of digit) sits deeper into tube (-Z), v=1 (bottom) closer to camera (+Z)
      float z = zCenter + (aLocalUV.y - 0.5) * uCardArcHeight.y;

      // Gentle camera sway & free-fall spiral roll
      float camX = sin(uTime * 1.4) * 0.18;
      float camY = cos(uTime * 1.1) * 0.14;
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

      // Inset slightly inside atlas cell to avoid mipmap bleeding across tiles
      float inset = 0.003;
      vec2 paddedLocal = mix(vec2(inset), vec2(1.0 - inset), aLocalUV);
      vAtlasUV = aTileBase + paddedLocal / 8.0;
      vLocalUV = aLocalUV;
      vDepth = -z;
      vFlutter = radialOffset;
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
    varying float vFlutter;
    varying float vAngle;

    void main() {
      vec3 paper = texture2D(uAtlas, vAtlasUV).rgb;

      // Subtle paper edge shading & flutter fold highlight
      vec2 edgeDist = min(vLocalUV, 1.0 - vLocalUV);
      float edgeAO = smoothstep(0.0, 0.045, min(edgeDist.x, edgeDist.y));
      float sheen = 1.0 + vFlutter * 1.45;

      // Directional rim lighting around cylinder + warm near-camera illumination
      float dirLight = 0.80 + 0.22 * sin(vAngle + 0.9);
      float nearLight = 0.42 + 0.72 * exp(-max(vDepth, 0.0) * 0.065);
      vec3 lit = paper * dirLight * nearLight * sheen * mix(0.76, 1.0, edgeAO);

      // Exponential atmospheric fog into DigitScope's dark cyan-obsidian void (NaN-safe without pow)
      vec3 fogColor = vec3(0.027, 0.035, 0.059); // #07090f
      vec3 coreTint = vec3(0.045, 0.095, 0.165);
      float normDepth = max(vDepth, 0.0) / (uLoopLen * 0.56);
      float fogFactor = 1.0 - exp(-(normDepth * normDepth));
      vec3 finalFog = mix(coreTint, fogColor, smoothstep(0.35, 1.0, fogFactor));

      // Fade out cleanly if a sheet passes right behind the lens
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
    const SUB_X = 3; // horizontal curvature subdivisions per paper sheet
    const SUB_Y = 2; // vertical flutter subdivisions per paper sheet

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
  function startFallback2DTunnel(canvas, atlas, onProgress, onComplete) {
    // Replace canvas if a WebGL context was already requested on it (HTML5 spec locks context type)
    let targetCanvas = canvas;
    let ctx = targetCanvas.getContext("2d");
    if (!ctx && targetCanvas.parentNode) {
      const fresh = targetCanvas.cloneNode(false);
      targetCanvas.parentNode.replaceChild(fresh, targetCanvas);
      targetCanvas = fresh;
      ctx = targetCanvas.getContext("2d");
    }
    if (!ctx) {
      onComplete();
      return () => {};
    }

    const startTime = performance.now();
    let rafId = 0;
    let stopped = false;

    const cards = Array.from({ length: 72 }, (_, i) => ({
      angle: ((i % 12) / 12) * Math.PI * 2 + (Math.floor(i / 12) % 2) * 0.26,
      z: 2 + Math.floor(i / 12) * 2.4 + (i % 3) * 0.25,
      slot: (i * 11) % 64,
    }));

    function frame(now) {
      if (stopped) return;
      try {
        const elapsed = now - startTime;
        const p = Math.min(1, elapsed / INTRO_DURATION_MS);
        onProgress(p);

        const dpr = Math.min(window.devicePixelRatio || 1, 2);
        const w = Math.floor(window.innerWidth * dpr);
        const h = Math.floor(window.innerHeight * dpr);
        if (targetCanvas.width !== w || targetCanvas.height !== h) {
          targetCanvas.width = w;
          targetCanvas.height = h;
        }

        ctx.fillStyle = "#07090f";
        ctx.fillRect(0, 0, w, h);

        const cx = w / 2;
        const cy = h / 2;
        const speed = 0.08 + p * 0.22;

        cards.forEach((c) => {
          c.z -= speed;
          if (c.z < 0.35) c.z += 15;
        });
        cards.sort((a, b) => b.z - a.z);

        const focal = Math.min(w, h) * 0.9;
        for (const c of cards) {
          const scale = focal / c.z;
          const r = 1.9 * scale;
          const x = cx + Math.cos(c.angle + p * 0.35) * r;
          const y = cy + Math.sin(c.angle + p * 0.35) * r;
          const sz = 0.72 * scale;
          const alpha = Math.min(1, Math.max(0, 1 - c.z / 15));
          ctx.save();
          ctx.globalAlpha = alpha;
          ctx.translate(x, y);
          ctx.rotate(c.angle + Math.PI / 2 + p * 0.35);
          const sx = (c.slot % 8) * 256;
          const sy = Math.floor(c.slot / 8) * 256;
          ctx.drawImage(atlas, sx, sy, 256, 256, -sz / 2, -sz / 2, sz, sz);
          ctx.restore();
        }

        if (p < 1) {
          rafId = requestAnimationFrame(frame);
        } else {
          onComplete();
        }
      } catch (err) {
        console.error("2D fallback tunnel error:", err);
        onComplete();
      }
    }

    rafId = requestAnimationFrame(frame);
    return () => {
      stopped = true;
      cancelAnimationFrame(rafId);
    };
  }

  // -------------------------------------------------------------------------
  // 4. WebGL Tunnel Controller
  // -------------------------------------------------------------------------
  function startWebGLTunnel(canvas, atlas, onProgress, onComplete) {
    const gl = canvas.getContext("webgl", {
      antialias: true,
      alpha: false,
      powerPreference: "high-performance",
    });
    if (!gl) {
      return startFallback2DTunnel(canvas, atlas, onProgress, onComplete);
    }

    const vs = compileShader(gl, gl.VERTEX_SHADER, VERT_SRC);
    const fs = compileShader(gl, gl.FRAGMENT_SHADER, FRAG_SRC);
    if (!vs || !fs) {
      return startFallback2DTunnel(canvas, atlas, onProgress, onComplete);
    }

    const prog = gl.createProgram();
    gl.attachShader(prog, vs);
    gl.attachShader(prog, fs);
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
      console.error("WebGL link error:", gl.getProgramInfoLog(prog));
      return startFallback2DTunnel(canvas, atlas, onProgress, onComplete);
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

    // Upload 2048x2048 paper atlas texture with mipmaps + anisotropy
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
    gl.clearColor(0.027, 0.035, 0.059, 1.0);

    const startTime = performance.now();
    let rafId = 0;
    let stopped = false;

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
        const p = Math.min(1, elapsed / INTRO_DURATION_MS);
        const tSec = elapsed / 1000;
        onProgress(p);

        // Smooth accelerating free-fall distance down the paper shaft (~30 sheets deep)
        const easeIn = p * p * (1.8 - 0.8 * p);
        const travel = tSec * 7.2 + easeIn * 18.0;

        // Gentle spiral roll + exhilarating end-dive FOV widening
        const roll = p * 0.42 + Math.sin(tSec * 1.3) * 0.05;
        const endSurge = Math.max(0, (p - 0.78) / 0.22);
        const fovScale = 1.48 - endSurge * endSurge * 0.48;
        const fadeIn = Math.min(1, elapsed / 260);

        gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
        gl.uniform1f(uTravel, travel);
        gl.uniform1f(uTime, tSec);
        gl.uniform1f(uAspect, canvas.width / canvas.height);
        gl.uniform1f(uRoll, roll);
        gl.uniform1f(uFovScale, fovScale);
        gl.uniform1f(uFade, fadeIn);

        gl.drawElements(gl.TRIANGLES, geo.indices.length, gl.UNSIGNED_SHORT, 0);

        if (p < 1) {
          rafId = requestAnimationFrame(frame);
        } else {
          onComplete();
        }
      } catch (err) {
        console.error("WebGL tunnel render error:", err);
        onComplete();
      }
    }

    rafId = requestAnimationFrame(frame);

    return () => {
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
    };
  }

  // -------------------------------------------------------------------------
  // 5. Asset Loader & Public Intro Orchestrator
  // -------------------------------------------------------------------------
  let cachedAtlas = null;
  let activeStop = null;
  let isPlaying = false;

  async function getPaperAtlas() {
    if (cachedAtlas) return cachedAtlas;

    let spriteImg = null;
    let metaList = null;

    try {
      const [img, metaRes] = await Promise.all([
        new Promise((resolve, reject) => {
          const image = new Image();
          image.crossOrigin = "anonymous";
          image.onload = () => resolve(image);
          image.onerror = reject;
          image.src = SPRITE_URL;
        }),
        fetch(META_URL).then((r) => (r.ok ? r.json() : null)),
      ]);
      spriteImg = img;
      metaList = metaRes;
    } catch {
      // Graceful fallback if opened offline/file://
    }

    cachedAtlas = buildPaperAtlas(spriteImg, metaList);
    return cachedAtlas;
  }

  function finishIntro(overlayEl, onReveal) {
    if (!isPlaying) return;
    isPlaying = false;

    if (activeStop) {
      activeStop();
      activeStop = null;
    }

    const cleanup = () => {
      overlayEl.classList.add("is-done");
      overlayEl.style.display = "none";
      document.body.classList.remove("intro-active");
      if (typeof onReveal === "function") onReveal();
    };

    if (typeof gsap !== "undefined") {
      gsap.to(overlayEl, {
        opacity: 0,
        scale: 1.12,
        duration: 0.45,
        ease: "power2.inOut",
        onComplete: cleanup,
      });
    } else {
      cleanup();
    }
  }

  async function runIntro({ onReveal } = {}) {
    const overlayEl = document.getElementById("intro-overlay");
    const canvas = document.getElementById("intro-canvas");
    const progressFill = document.getElementById("intro-progress-fill");
    const sampleCounter = document.getElementById("intro-sample-counter");
    const skipBtn = document.getElementById("intro-skip-btn");

    if (!overlayEl || !canvas) {
      document.body.classList.remove("intro-active");
      if (typeof onReveal === "function") onReveal();
      return;
    }

    if (activeStop) {
      activeStop();
      activeStop = null;
    }

    isPlaying = true;
    document.body.classList.add("intro-active");
    overlayEl.classList.remove("is-done");
    overlayEl.style.display = "block";
    overlayEl.style.opacity = "1";
    overlayEl.style.transform = "scale(1)";

    if (progressFill) progressFill.style.transform = "scaleX(0)";

    // Honor reduced-motion accessibility preference with a gentle 0.55s reveal
    const prefersReduced = window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
    if (prefersReduced) {
      setTimeout(() => finishIntro(overlayEl, onReveal), 550);
      return;
    }

    const onSkip = () => finishIntro(overlayEl, onReveal);
    const onKey = (e) => {
      if (e.key === "Escape" || e.key === " ") {
        e.preventDefault();
        window.removeEventListener("keydown", onKey);
        finishIntro(overlayEl, onReveal);
      }
    };
    skipBtn?.addEventListener("click", onSkip, { once: true });
    window.addEventListener("keydown", onKey);

    const atlas = await getPaperAtlas();
    if (!isPlaying) return;

    // Hard watchdog timer so a throttled tab or GPU hiccup can never trap the overlay
    const watchdog = setTimeout(() => {
      window.removeEventListener("keydown", onKey);
      finishIntro(overlayEl, onReveal);
    }, INTRO_DURATION_MS + 1200);

    activeStop = startWebGLTunnel(
      canvas,
      atlas,
      (p) => {
        if (progressFill) {
          progressFill.style.transform = `scaleX(${p.toFixed(4)})`;
        }
        if (sampleCounter) {
          const sampleNum = Math.min(60000, Math.floor(p * p * 60000));
          sampleCounter.textContent = `${sampleNum.toLocaleString()} / 60,000 MNIST SHEETS`;
        }
      },
      () => {
        clearTimeout(watchdog);
        window.removeEventListener("keydown", onKey);
        finishIntro(overlayEl, onReveal);
      }
    );
  }

  window.DigitScopeIntro = { runIntro };
})();
