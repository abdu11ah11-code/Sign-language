// The studio: renderer, lights, reflections and a screen-space occlusion pass.
import * as THREE from "three";
import { shared } from "./shading.js";

const QUAD = "varying vec2 vUv; void main() { vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }";

// Ground-truth ambient occlusion (Jimenez et al. 2016), from depth alone, at half size.
const GTAO = /* glsl */`
  precision highp float;
  uniform highp sampler2D tDepth; uniform mat4 uInv; uniform vec2 uRes; uniform float uRadius, uScale; varying vec2 vUv;
  #define PI 3.14159265
  vec3 at(vec2 uv) { vec4 c = uInv * vec4(uv * 2.0 - 1.0, texture2D(tDepth, uv).r * 2.0 - 1.0, 1.0); return c.xyz / c.w; }
  void main() {
    float d = texture2D(tDepth, vUv).r;
    if (d >= 1.0) { gl_FragColor = vec4(1.0); return; }
    vec2 e = 1.0 / uRes; vec3 p = at(vUv);
    vec3 r = at(vUv + vec2(e.x, 0.0)) - p, l = p - at(vUv - vec2(e.x, 0.0)), u = at(vUv + vec2(0.0, e.y)) - p, b = p - at(vUv - vec2(0.0, e.y));
    vec3 n = normalize(cross(abs(r.z) < abs(l.z) ? r : l, abs(u.z) < abs(b.z) ? u : b)), v = normalize(-p);
    ivec2 c = ivec2(gl_FragCoord.xy) & 3;
    float turn = float((c.x + c.y * 2) & 3) * 0.25 + float(c.y) * 0.0625, start = float((c.y * 4 + c.x * 7) & 15) / 16.0;
    float reach = min(uRadius * uScale / -p.z, 0.25), sum = 0.0;
    for (int s = 0; s < SLICES; s++) {
      float phi = (float(s) + turn) * PI / float(SLICES);
      vec3 dir = vec3(cos(phi), sin(phi), 0.0), ortho = dir - v * dot(dir, v), axis = normalize(cross(dir, v));
      vec3 pn = n - axis * dot(n, axis); float len = length(pn);
      float g = sign(dot(ortho, pn)) * acos(clamp(dot(pn, v) / max(len, 1e-5), -1.0, 1.0));
      vec2 h = vec2(-1.0);
      for (int k = 0; k < STEPS; k++) {
        float t = (float(k) + start + 0.3) / float(STEPS); t *= t;
        vec2 o = dir.xy * reach * t * vec2(uRes.y / uRes.x, 1.0) + sign(dir.xy) * e * 0.5;
        vec3 a = at(vUv + o) - p, z = at(vUv - o) - p; vec2 m = vec2(length(a), length(z));
        vec2 fade = clamp(1.0 - m / uRadius, 0.0, 1.0);
        h = max(h, mix(vec2(-1.0), vec2(dot(a, v), dot(z, v)) / max(m, 1e-5), sqrt(fade)));
      }
      float h1 = acos(clamp(h.x, -1.0, 1.0)), h2 = -acos(clamp(h.y, -1.0, 1.0));
      h1 = g + min(h1 - g, PI * 0.5); h2 = g + max(h2 - g, -PI * 0.5);
      sum += len * 0.25 * ((cos(g) + 2.0 * h1 * sin(g) - cos(2.0 * h1 - g)) + (cos(g) + 2.0 * h2 * sin(g) - cos(2.0 * h2 - g)));
    }
    gl_FragColor = vec4(clamp(sum / float(SLICES), 0.0, 1.0), 0.0, 0.0, 1.0);
  }`;
const BLUR = /* glsl */`
  precision highp float;
  uniform highp sampler2D tDepth, tAO; uniform vec2 uRes; uniform vec2 uNF; varying vec2 vUv;
  float z(vec2 uv) { float d = texture2D(tDepth, uv).r; return uNF.x * uNF.y / (uNF.y - d * (uNF.y - uNF.x)); }
  void main() {
    float c = z(vUv), s = 0.0, w = 0.0;
    for (int y = -2; y < 2; y++) for (int x = -2; x < 2; x++) {
      vec2 uv = vUv + (vec2(x, y) + 0.5) / uRes;
      float k = exp(-abs(z(uv) - c) * 60.0) + 1e-4;
      s += texture2D(tAO, uv).r * k; w += k;
    }
    gl_FragColor = vec4(pow(s / w, 1.25), 0.0, 0.0, 1.0);
  }`;

export class Stage {
  constructor(canvas, { quality = "high", check = false } = {}) {
    this.quality = quality;
    const r = this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: "high-performance" });
    r.debug.checkShaderErrors = check;   // asking for errors makes the page wait for each shader in turn
    r.toneMapping = THREE.AgXToneMapping;
    r.toneMappingExposure = 1.25;
    r.shadowMap.enabled = true;
    r.shadowMap.type = THREE.PCFShadowMap;
    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(24, 1, 0.05, 12);
    this.#backdrop();
    this.#lights(quality);
    this.#occlusion(quality);
  }

  // A plain, bright wall: nothing behind the hands competes with them.
  #backdrop() {
    this.wall = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), new THREE.ShaderMaterial({
      uniforms: { uIn: { value: new THREE.Color(0xf6f3ec) }, uOut: { value: new THREE.Color(0xd9d3c6) }, uAspect: { value: 1 } },
      vertexShader: QUAD.replace("0.0, 1.0);", "0.99999, 1.0);"), depthWrite: false, depthTest: false,
      fragmentShader: `uniform vec3 uIn, uOut; uniform float uAspect; varying vec2 vUv;
        void main() { vec2 p = (vUv - vec2(0.5, 0.6)) * vec2(min(uAspect, 1.4), 1.0);
          vec3 c = mix(uIn, uOut, smoothstep(0.1, 0.95, length(p)));
          gl_FragColor = vec4(c, 1.0);
          #include <colorspace_fragment>
          gl_FragColor.rgb += (fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715)))) - 0.5) / 255.0; }`,
    }));
    this.wall.frustumCulled = false; this.wall.renderOrder = -10;
    this.scene.add(this.wall);
    this.hidden = [this.wall];
  }

  #lights(quality) {
    const s = this.scene, size = quality === "low" ? 1024 : 2048;
    const spot = (color, i, pos, to, angle, shadow, radius) => {
      const l = new THREE.SpotLight(color, i, 0, angle, 0.6, 2);
      l.position.set(...pos); l.target.position.set(...to);
      if (shadow) {
        l.castShadow = true; l.shadow.mapSize.set(shadow, shadow); l.shadow.radius = radius;
        l.shadow.bias = -0.0006; l.shadow.normalBias = 0.0025;
        l.shadow.camera.near = 0.8; l.shadow.camera.far = 6;
      }
      s.add(l, l.target);
      return l;
    };
    this.key = spot(0xfff1e2, 27, [1.35, 2.55, 2.35], [0, 1.28, 0.05], 0.36, size, quality === "low" ? 4 : 8);
    this.rim = spot(0xe6efff, 17, [-1.5, 2.35, -1.9], [0, 1.35, 0], 0.38, size / 2, 4);
    // Reflections: a small room with one large window, a softer panel and a bright floor.
    const room = new THREE.Scene();
    const panel = (w, h, pos, color, power) => {
      const m = new THREE.Mesh(new THREE.PlaneGeometry(w, h), new THREE.MeshBasicMaterial({ color: new THREE.Color(color).multiplyScalar(power), side: THREE.DoubleSide }));
      m.position.set(...pos); m.lookAt(0, 0, 0); room.add(m);
    };
    room.add(new THREE.Mesh(new THREE.SphereGeometry(8, 24, 16), new THREE.MeshBasicMaterial({ color: new THREE.Color(0.30, 0.29, 0.28), side: THREE.BackSide })));
    panel(4, 5, [4.2, 3.2, 4.2], 0xfff4e6, 5.5);
    panel(3, 4, [-5, 1.5, 3], 0xeaf1ff, 1.9);
    panel(5, 2, [0, 6, -2], 0xffffff, 2.2);
    panel(2, 4, [-4, 2, -5], 0xeaf1ff, 2.6);
    panel(9, 9, [0, -4.5, 0], 0xf4e9da, 0.55);
    const pm = new THREE.PMREMGenerator(this.renderer);
    s.environment = pm.fromScene(room, 0.02).texture;
    s.environmentIntensity = 0.85;
    pm.dispose();
  }

  #occlusion(quality) {
    const target = (depth) => new THREE.WebGLRenderTarget(4, 4, {
      depthBuffer: depth, type: THREE.UnsignedByteType, format: depth ? THREE.RGBAFormat : THREE.RedFormat,
      minFilter: THREE.LinearFilter, magFilter: THREE.LinearFilter, depthTexture: depth ? new THREE.DepthTexture(4, 4, THREE.UnsignedIntType) : null,
    });
    this.rt = { depth: target(true), ao: target(false), blur: target(false) };
    this.plain = new THREE.MeshBasicMaterial({ colorWrite: false, side: THREE.DoubleSide });
    this.cast = new THREE.MeshDepthMaterial();
    const tri = new THREE.PlaneGeometry(2, 2), pass = (frag, uniforms, defines) => {
      const m = new THREE.Mesh(tri, new THREE.ShaderMaterial({ vertexShader: QUAD, fragmentShader: frag, uniforms, defines, depthTest: false, depthWrite: false }));
      m.frustumCulled = false; return m;
    };
    const depth = { value: this.rt.depth.depthTexture };
    this.gtao = pass(GTAO, { tDepth: depth, uInv: { value: new THREE.Matrix4() }, uRes: { value: new THREE.Vector2() }, uRadius: { value: 0.11 }, uScale: { value: 1 } },
      { SLICES: quality === "low" ? 1 : 3, STEPS: quality === "low" ? 4 : 6 });
    this.blur = pass(BLUR, { tDepth: depth, tAO: { value: this.rt.ao.texture }, uRes: { value: new THREE.Vector2() }, uNF: { value: new THREE.Vector2() } });
    this.flat = new THREE.Camera();
    shared.tAO.value = this.rt.blur.texture;
  }

  // Builds all shaders at the same time, on as many threads as the driver has. Built one by one
  // at the first picture they take seconds. `meshes`: the figure without its hair.
  async prepare(meshes) {
    const { renderer: r, scene, camera } = this, used = new Set();
    r.compile(scene, camera).forEach((m) => used.add(m));
    // the shaders for shadows and occlusion draw into a texture, not on the screen
    r.setRenderTarget(this.rt.depth);
    for (const o of meshes) {
      const own = o.material;
      o.customDepthMaterial = this.cast;
      // as three.js will set them for this part when it draws the shadow
      this.cast.map = own.map || null; this.cast.side = own.side === THREE.DoubleSide ? THREE.DoubleSide : THREE.BackSide;
      for (const m of [this.plain, ...(o.castShadow ? [this.cast] : [])]) { o.material = m; r.compile(o, camera, scene); used.add(m); }
      o.material = own;
    }
    scene.traverse((o) => {
      const own = o.material, m = o.customDepthMaterial;
      if (m && m !== this.cast) { o.material = m; r.compile(o, camera, scene); used.add(m); o.material = own; }
    });
    for (const o of [this.gtao, this.blur]) r.compile(o, this.flat).forEach((m) => used.add(m));
    r.setRenderTarget(null);
    const programs = [...used].flatMap((m) => [...(r.properties.get(m).programs?.values() ?? [])]);
    while (!programs.every((p) => p.isReady())) await new Promise((go) => setTimeout(go, 8));
  }

  resize(w, h, ratio) {
    this.renderer.setPixelRatio(ratio);
    this.renderer.setSize(w, h, false);
    this.camera.aspect = this.wall.material.uniforms.uAspect.value = w / h;
    this.camera.updateProjectionMatrix();
    const W = Math.floor(w * ratio), H = Math.floor(h * ratio), k = this.quality === "low" ? 0.35 : 0.5;
    const a = Math.max(2, Math.round(W * k)), b = Math.max(2, Math.round(H * k));
    for (const t of Object.values(this.rt)) t.setSize(a, b);
    this.gtao.material.uniforms.uRes.value.set(a, b);
    this.blur.material.uniforms.uRes.value.set(a, b);
    shared.uScreen.value.set(W, H);
  }

  // what is in front, for the occlusion; `shadows`: draw the shadow maps as well
  #depth(shadows = false) {
    const { renderer: r, scene, camera } = this;
    camera.updateMatrixWorld();
    const shown = this.hidden.map((o) => o.visible);
    this.hidden.forEach((o) => { o.visible = false; });
    scene.overrideMaterial = this.plain;
    const auto = r.shadowMap.autoUpdate; r.shadowMap.autoUpdate = shadows;
    r.setRenderTarget(this.rt.depth); r.render(scene, camera);
    r.shadowMap.autoUpdate = auto;
    scene.overrideMaterial = null;
    this.hidden.forEach((o, i) => { o.visible = shown[i]; });
  }

  render() {
    const { renderer: r, scene, camera } = this, u = this.gtao.material.uniforms;
    this.#depth();
    u.uInv.value.copy(camera.projectionMatrixInverse);
    u.uScale.value = camera.projectionMatrix.elements[5] * 0.5;
    this.blur.material.uniforms.uNF.value.set(camera.near, camera.far);
    r.setRenderTarget(this.rt.ao); r.render(this.gtao, this.flat);
    r.setRenderTarget(this.rt.blur); r.render(this.blur, this.flat);
    r.setRenderTarget(null); r.render(scene, camera);
  }
}
