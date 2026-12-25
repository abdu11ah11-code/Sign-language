// A crowd of raised hands: one light hand and one light sleeve, drawn many times.
import * as THREE from "three";
import { Act, PX } from "./stage.js";
import { film, tint } from "./hand.js";

const HEAD = 0.05;                                                     // metres kept free above the crowd, so a bounce or a lift never covers the words

// Every hand sways about its elbow, may twist (the Deaf way to applaud) and rises when it is called.
const MOVE = `
  attribute vec4 aWho;                                                 // seed, order, twist, size
  uniform float uNow, uRise, uTwist, uCalm, uLift; uniform vec3 uTouch;
  vec3 spinY(vec3 p, float a) { float c = cos(a), s = sin(a); return vec3(c * p.x + s * p.z, p.y, -s * p.x + c * p.z); }
  vec3 spinZ(vec3 p, float a) { float c = cos(a), s = sin(a); return vec3(c * p.x - s * p.y, s * p.x + c * p.y, p.z); }
  float twist() { return uCalm * uTwist * sin(uNow * 13.0 + aWho.x * 6.3) * 0.62 + (aWho.z + 0.18 * sin(aWho.x * 9.0)); }
  float sway() { return uCalm * (sin(uNow * 0.9 + aWho.x * 6.3) * 0.035 + sin(uNow * 0.53 + aWho.x * 17.0) * 0.025) + 0.035 * sin(aWho.x * 31.0); }
  float lift() {
    vec3 at = instanceMatrix[3].xyz; float d = distance(at.xy, uTouch.xy), near = uTouch.z * exp(-d * d * 32.0);
    float t = clamp(uRise * 1.9 - aWho.y * 0.9, 0.0, 1.0), up = 1.0 - pow(1.0 - t, 3.0) * cos(t * 5.0);   // a small bounce, never above HEAD
    return (up - 1.0) * 0.36 + near * 0.045 + uLift * 0.05;
  }
  vec3 moved(vec3 p, float turns) { p = spinY(p, twist() * turns); p.y += 0.3; p = spinZ(p, sway()); p.y += lift() - 0.3; return p; }
  vec3 faced(vec3 n, float turns) { return spinZ(spinY(n, twist() * turns), sway()); }`;

function lively(m, own, turns, inside = "") {
  const verts = (s) => {
    Object.assign(s.uniforms, own);
    s.vertexShader = s.vertexShader.replace("#include <common>", `#include <common>${MOVE}${inside}`)
      .replace("#include <beginnormal_vertex>", `vec3 objectNormal = faced(normal, ${turns});`)
      .replace("#include <begin_vertex>", `vec3 transformed = moved(position, ${turns});${inside && "vTone = aTone; vLit = aLit;"}`);
  };
  m.onBeforeCompile = verts;
  const d = new THREE.MeshDepthMaterial({ depthPacking: THREE.RGBADepthPacking });
  d.onBeforeCompile = (s) => { Object.assign(s.uniforms, own); s.vertexShader = s.vertexShader.replace("#include <common>", `#include <common>${MOVE}`).replace("#include <begin_vertex>", `vec3 transformed = moved(position, ${turns});`); };
  d.customProgramCacheKey = () => `crowd-depth-${turns}`;
  return { m, d, verts };
}

function lightSleeve() {
  const down = [[0.010, 0.001], [0.001, 0.004], [0, 0.008], [0.004, 0.0105], [0.05, 0.0105], [0.058, 0.014], [0.075, 0.021], [0.14, 0.024], [0.34, 0.030]];
  const around = 20, n = around + 1, pos = [], way = [], index = [];
  for (const [s, out] of down) for (let a = 0; a < n; a++) { way.push(a / around * 40, s / 0.0056); const t = a / around * Math.PI * 2, r = s < 0.05 ? [0.0282, 0.0208] : [0.030, 0.028]; pos.push(Math.sin(t) * (r[0] + out), -0.016 - s, Math.cos(t) * (r[1] + out) - 0.004); }
  for (let r = 0; r + 1 < down.length; r++) for (let a = 0; a < around; a++) { const i = r * n + a; index.push(i, i + n, i + 1, i + 1, i + n, i + n + 1); }
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3)); g.setAttribute("uv", new THREE.Float32BufferAttribute(way, 2)); g.setIndex(index); g.computeVertexNormals();
  return g;
}

export class Crowd extends Act {
  // groups: [{ pose, count, wool, turn }] drawn in order, back row first, left to right.
  constructor(stage, kit, el, area, groups, { cols = (w, h) => (w > h * 1.3 ? 20 : 10), twist = 0, step = 1.32, deep = 0.085, ...rest } = {}) {
    super(stage, el, rest);
    Object.assign(this, { area, groups, cols, step, deep, rise: 0 });
    this.own = { uNow: { value: 0 }, uRise: { value: 0 }, uTwist: { value: twist }, uCalm: { value: stage.still ? 0 : 1 }, uTouch: { value: new THREE.Vector3() } };
    const total = groups.reduce((s, g) => s + g.count, 0), sleeve = lightSleeve();
    this.sets = groups.map((g, k) => {
      const own = g.own = { ...this.own, uLift: { value: 0 } };
      const hand = kit.light[g.pose].clone(), who = new THREE.InstancedBufferAttribute(new Float32Array(g.count * 4), 4); hand.setAttribute("aWho", who);
      const cloth = sleeve.clone(); cloth.setAttribute("aWho", who);
      const skinM = lively(new THREE.MeshStandardMaterial({ roughness: 0.5 }), own, "1.0", "attribute vec4 aTone, aLit; varying vec4 vTone, vLit;"), verts = skinM.verts;
      skinM.m.onBeforeCompile = (s) => {
        verts(s);
        s.fragmentShader = film(kit) + s.fragmentShader.replace("#include <common>", "#include <common>\nvarying vec4 vTone, vLit;")
          .replace("#include <color_fragment>", "vec3 tone = vTone.rgb * vTone.rgb * 0.6;\n#ifdef USE_COLOR\n tone *= vColor.rgb;\n#endif\n diffuseColor.rgb = tone;")
          .replace("#include <aomap_fragment>", "reflectedLight.directDiffuse = vec3(0.0); reflectedLight.indirectDiffuse = vLit.rgb * vLit.rgb * 7.0 * diffuseColor.rgb; reflectedLight.directSpecular *= 0.3; reflectedLight.indirectSpecular = vec3(vLit.a * vLit.a * 0.8);");
      };
      skinM.m.customProgramCacheKey = () => "crowd-skin";
      const woolM = lively(new THREE.MeshStandardMaterial({ roughness: 0.95, side: THREE.DoubleSide }), own, "0.0"); const woolV = woolM.verts;
      woolM.m.onBeforeCompile = (s) => {
        woolV(s);
        s.vertexShader = s.vertexShader.replace("void main() {", "varying vec2 vWay; void main() { vWay = uv;");
        s.fragmentShader = s.fragmentShader.replace("#include <common>", "#include <common>\nvarying vec2 vWay;").replace("#include <color_fragment>", `#include <color_fragment>
          { float cuff = 1.0 - smoothstep(8.6, 9.0, vWay.y), x = fract(vWay.x) - 0.5, seen = 1.0 - smoothstep(0.35, 0.9, fwidth(vWay.x));
            float rib = 0.5 + 0.5 * cos(vWay.x * 3.14159), v = abs(fract(vWay.y + abs(x) * 1.6) - 0.5) * 2.0;
            float ink = mix(smoothstep(0.0, 0.75, v) * smoothstep(0.0, 0.16, abs(x)), smoothstep(0.1, 0.7, rib), cuff);
            diffuseColor.rgb *= mix(mix(0.84, 0.80, cuff), mix(0.66, 1.0, ink), seen); }`);
      };
      woolM.m.customProgramCacheKey = () => "crowd-wool";
      const a = new THREE.InstancedMesh(hand, skinM.m, g.count), b = new THREE.InstancedMesh(cloth, woolM.m, g.count);
      a.customDepthMaterial = skinM.d; b.customDepthMaterial = woolM.d;
      b.receiveShadow = true;
      for (const m of [a, b]) { m.castShadow = true; m.frustumCulled = false; this.scene.add(m); }
      const c = new THREE.Color(), wools = [g.wool].flat().map((x) => new THREE.Color(x));
      for (let i = 0; i < g.count; i++) {
        const mel = [0, 1.4, 0.6, 2.0, -0.2, 1.0, 0.3, 1.7][(i * 5 + k * 3) % 8], shade = 0.93 + 0.14 * ((i * 0.618) % 1);
        a.setColorAt(i, c.setRGB(...tint(mel * 0.42 - 0.12)));
        b.setColorAt(i, c.copy(wools[(i * 3 + Math.floor(i / 7)) % wools.length]).multiplyScalar(shade));
      }
      return { a, b, who, g };
    });
    this.total = total;
  }
  place() {
    const r = this.area.getBoundingClientRect(), foot = r.bottom + scrollY, cols = Math.max(6, this.cols(r.width, r.height)), rows = Math.ceil(this.total / cols);
    const cell = r.width / (cols + 0.5), shown = this.deep + 0.182, tall = shown + HEAD, least = 0.128 * (rows - 1);      // metres: the front row, and each row behind it
    const size = Math.min(cell / 0.146, r.height / (tall + least)) / PX, high = tall * size * PX, step = Math.min(cell * this.step, (r.height - high) / Math.max(1, rows - 1));
    const m = new THREE.Matrix4(); let n = 0;
    this.spots = [];
    for (const { a, b, who, g } of this.sets) {
      for (let i = 0; i < g.count; i++, n++) {
        const row = Math.floor(n / cols), col = n - row * cols, inRow = Math.min(cols, this.total - row * cols), back = rows - 1 - row;
        const x = r.left + r.width / 2 + (col - (inRow - 1) / 2 + (row % 2 ? 0.25 : -0.25)) * cell - 0.012 * size * PX, y = foot - back * step - this.deep * size * PX;
        const seed = Math.abs(Math.sin(n * 12.9898) * 43758.5453) % 1;
        m.makeScale(size, size, size); m.setPosition(this.x(x), this.y(y), (-back * 0.072 + (col % 2) * 0.030) * size);
        a.setMatrixAt(i, m); b.setMatrixAt(i, m);
        who.setXYZW(i, seed, col / cols * 0.75 + seed * 0.25, (g.turn ?? 0) + (seed - 0.5) * 0.35, 1);
        this.spots.push([x, y - shown * size * PX * 0.5, g, row]);
      }
      a.instanceMatrix.needsUpdate = b.instanceMatrix.needsUpdate = who.needsUpdate = true;
    }
    this.size = size;
  }
  update(now, dt, top) {
    const { pointer: p, still, H } = this.stage, o = this.own, r = this.area.getBoundingClientRect();
    o.uNow.value = now % 1000;
    if (r.top < H * 0.72 || r.bottom < H * 1.04 || still) this.rise = Math.min(1, this.rise + (still ? 1 : dt / 1.7));
    o.uRise.value = this.rise;
    for (const g of this.groups) g.own.uLift.value += ((g === this.called ? 1 : 0) - g.own.uLift.value) * Math.min(1, dt * 8);
    const t = o.uTouch.value; t.x = this.x(p.x); t.y = this.y(p.y + top) - 0.08 * this.size; t.z += ((p.on && !still ? 1 : 0) - t.z) * Math.min(1, dt * 6);
  }
}
