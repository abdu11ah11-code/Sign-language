// A knitted sleeve. The wool is worked out stitch by stitch in the shader, so it needs no
// pictures, and the letter the hand is making is knitted into it.
import * as THREE from "three";
import { GLYPH, glyph, glyphs } from "./glyphs.js";
import { GONE, ghostDepth } from "./hand.js";

const AROUND = 40, ROW = 0.0056, CUFF = 0.05, TOP = 0.016;             // stitches, metres

// The sleeve as a grid of (angle, way down the arm, how far out from the wrist).
export function sleeveShape(long = 0.34, around = 160, widens = 0.4) {
  const down = [[0.012, 0.0015], [0.006, 0.002], [0.0015, 0.003], [0, 0.0052], [0.002, 0.0074], [0.006, 0.0082]];
  for (let s = 0.012; s < CUFF; s += 0.0063) down.push([s, 0.0084]);
  const body = (s) => { const k = Math.min(1, (s - CUFF) / 0.026), e = k * k * (3 - 2 * k); return 0.0084 + e * 0.0095 + (Math.min(s, widens) - CUFF) * 0.035; };
  for (let s = CUFF; s < CUFF + 0.03; s += 0.004) down.push([s, body(s)]);
  for (let s = CUFF + 0.03; s < long; s += 0.02) down.push([s, body(s)]);
  const rows = down.length, n = around + 1, pos = new Float32Array(rows * n * 3), index = [];
  for (let r = 0; r < rows; r++) for (let a = 0; a < n; a++) pos.set([(a / around - 0.5) * 2 * Math.PI, down[r][0], down[r][1]], (r * n + a) * 3);
  for (let r = 0; r + 1 < rows; r++) for (let a = 0; a < around; a++) { const i = r * n + a; index.push(i, i + n, i + 1, i + 1, i + n, i + n + 1); }
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  g.setAttribute("normal", new THREE.BufferAttribute(new Float32Array(pos.length), 3));
  g.setIndex(index);
  g.boundingSphere = new THREE.Sphere(new THREE.Vector3(0, -long / 2, 0), long);
  g.userData.inner = 3;
  return g;
}

const SHAPE = `
  uniform float uYaw, uChunk;
  vec3 sleeveAt(vec3 g) {
    float a = g.x, s = g.y, out_ = g.z, cuff = smoothstep(${(CUFF + 0.004).toFixed(4)}, ${(CUFF - 0.006).toFixed(4)}, s) * smoothstep(0.0, 0.004, s);
    float gather = smoothstep(${CUFF.toFixed(4)}, ${(CUFF + 0.012).toFixed(4)}, s) * (1.0 - smoothstep(${(CUFF + 0.02).toFixed(4)}, ${(CUFF + 0.075).toFixed(4)}, s));
    out_ += cuff * 0.00125 * cos(a * ${(AROUND / 2).toFixed(1)} * uChunk) + gather * 0.0016 * (cos(a * 9.0 + 1.3 * sin(a * 2.0)) - 0.2);
    float t = a - uYaw;                                       // the wrist is wider than it is deep
    vec2 e = vec2(0.0282, 0.0208);
    float r = e.x * e.y / sqrt(pow(e.y * sin(t), 2.0) + pow(e.x * cos(t), 2.0));
    r = mix(r, 0.030, smoothstep(${(CUFF - 0.02).toFixed(4)}, ${(CUFF + 0.05).toFixed(4)}, s)) + out_;
    vec2 mid = mix(vec2(0.0023, -0.005), vec2(0.0, -0.002), smoothstep(0.02, 0.12, s));
    float c = cos(uYaw), d = sin(uYaw);
    mid = vec2(c * mid.x + d * mid.y, -d * mid.x + c * mid.y);
    return vec3(sin(a) * r + mid.x, -${TOP.toFixed(4)} - s, cos(a) * r + mid.y);
  }`;

const WOOL = `
  uniform vec3 uBase, uTrim, uInk; uniform float uFrom, uTo, uKnit, uStripe, uChunk; uniform sampler2D tGlyphs;
  varying vec3 vWool;
  float hash(vec2 p) { return fract(sin(dot(p, vec2(41.3, 289.1))) * 43758.5453); }
  vec2 stitchAt(vec3 g) { return vec2(g.x * ${(AROUND / 2 / Math.PI).toFixed(5)} * uChunk + 0.5, -g.y / ${ROW.toFixed(5)} * uChunk); }
  // Stockinette: every stitch is a small V of two fat strands.
  float knit(vec2 p, float s, out vec2 cell) {
    float x = fract(p.x) - 0.5, side = abs(x) * 2.0, y = p.y - side * 0.78;
    cell = vec2(floor(p.x), floor(y));
    float across = 1.0 - pow(abs(side * 2.0 - 1.0), 2.4), along = 1.0 - pow(abs(fract(y) * 2.0 - 1.0), 3.2);
    float ply = 0.5 + 0.5 * sin((fract(y) * 1.1 + side * 1.7 * sign(x)) * 14.0);
    float h = sqrt(max(across, 0.0)) * (0.55 + 0.45 * sqrt(max(along, 0.0))) - 0.07 * ply;
    float cuff = 1.0 - smoothstep(${(CUFF - 0.002).toFixed(4)}, ${(CUFF + 0.002).toFixed(4)}, s);
    return h - cuff * mod(cell.x, 2.0) * 0.45;
  }`;

const bytes = { value: null };

export function wool({ base, trim, ink, stripe = 0, chunk = 1 }) {
  bytes.value ??= glyphs();
  const m = new THREE.MeshStandardMaterial({ roughness: 0.94, side: THREE.DoubleSide }), c = (x) => ({ value: new THREE.Color(x) });
  m.userData.own = { uYaw: { value: 0 }, uBase: c(base), uTrim: c(trim ?? base), uInk: c(ink), uFrom: { value: 0 }, uTo: { value: 0 }, uKnit: { value: 1 }, uStripe: { value: stripe }, uGone: { value: 0 }, uChunk: { value: chunk }, tGlyphs: bytes };
  m.onBeforeCompile = (s) => {
    Object.assign(s.uniforms, m.userData.own);
    s.vertexShader = s.vertexShader
      .replace("#include <common>", `#include <common>\nvarying vec3 vWool; varying vec3 vRest;${SHAPE}`)
      .replace("#include <beginnormal_vertex>", `
        vec3 g0 = sleeveAt(position), gu = sleeveAt(position + vec3(0.02, 0.0, 0.0)) - sleeveAt(position - vec3(0.02, 0.0, 0.0));
        vec3 gv = sleeveAt(position + vec3(0.0, 0.002, 0.0)) - sleeveAt(position - vec3(0.0, 0.002, 0.0));
        vec3 objectNormal = normalize(cross(gv, gu));
        if (position.y < 0.004) objectNormal = normalize(objectNormal + vec3(0.0, (0.004 - position.y) * 500.0, 0.0));
        vWool = position;`)
      .replace("#include <begin_vertex>", "vec3 transformed = g0; vRest = g0;");
    s.fragmentShader = s.fragmentShader
      .replace("#include <common>", `#include <common>\n${WOOL}${GONE}`)
      .replace("void main() {", "void main() { float gone = uGone > 0.0 ? goneAt() : -1.0; if (gone > 0.0) discard;")
      .replace("#include <color_fragment>", `
        vec2 sp = stitchAt(vWool), cell; float inCuff = step(vWool.y, ${CUFF.toFixed(4)});
        float height = knit(sp, vWool.y, cell), blur = smoothstep(0.35, 1.1, max(fwidth(sp.x), fwidth(sp.y)));
        float row = -cell.y - 1.0 - floor(${Math.round(CUFF / ROW).toFixed(1)} * uChunk + 0.5);        // rows below the cuff
        vec3 yarn = mix(uBase, uTrim, inCuff);
        if (uStripe > 0.5 && inCuff < 0.5 && (row < 5.0 ? (row > 0.5 && row < 2.5) : row > ${(GLYPH[1] + 6.5).toFixed(1)} && mod(row, 4.0) < 2.0)) yarn = uTrim;
        vec2 at = vec2(cell.x + 3.0, row - 4.0);
        if (at.x > -0.5 && at.x < 6.5 && at.y > -0.5 && at.y < 8.5) {
          float turn = step(0.02 + 0.96 * (at.y * 0.085 + 0.22 * hash(cell)), uKnit), which = mix(uFrom, uTo, turn);
          float on = texture2D(tGlyphs, vec2((at.x + 0.5) / 8.0, (which * 9.0 + at.y + 0.5) / 252.0)).r;
          yarn = mix(yarn, uInk, step(0.5, on));
        }
        height = mix(height, 0.62, blur);
        float deep = 1.0 - smoothstep(0.05, 0.85, height);
        yarn *= 0.95 + 0.1 * hash(cell + 7.0);
        diffuseColor.rgb = pow(yarn, vec3(1.0 + 0.55 * deep)) * mix(1.0, 0.42, deep);`)
      .replace("#include <normal_fragment_maps>", `
        { vec2 dx = dFdx(sp), dy = dFdy(sp), c2; float w = 1.0 - blur;
          float hx = knit(sp + dx, vWool.y, c2) - knit(sp, vWool.y, c2), hy = knit(sp + dy, vWool.y, c2) - knit(sp, vWool.y, c2);
          vec3 px = dFdx(-vViewPosition), py = dFdy(-vViewPosition), r1 = cross(py, normal), r2 = cross(normal, px);
          float det = dot(px, r1) * faceDirection, tall = 0.0017 * w * uTall / uChunk;
          normal = normalize(abs(det) * normal - sign(det) * (hx * tall * r1 + hy * tall * r2)); }`)
      .replace("#include <opaque_fragment>", `
        float edge = pow(1.0 - saturate(dot(normal, normalize(vViewPosition))), 2.6);
        outgoingLight += diffuseColor.rgb * edge * 0.55;
        outgoingLight = mix(outgoingLight, vec3(0.02, 0.05, 0.75), smoothstep(-0.007, -0.001, gone));
        #include <opaque_fragment>`);
    s.fragmentShader = s.fragmentShader.replace("uniform vec3 uBase", "uniform float uTall; uniform vec3 uBase");
    s.uniforms.uTall = m.userData.tall ??= { value: 1 };
  };
  m.customProgramCacheKey = () => "wool";
  return m;
}

const depth = (own) => {
  const m = ghostDepth(own, (s) => {
    s.vertexShader = s.vertexShader.replace("#include <common>", `#include <common>\nvarying vec3 vRest;${SHAPE}`)
      .replace("#include <begin_vertex>", "vec3 transformed = sleeveAt(position); vRest = transformed;");
  });
  m.customProgramCacheKey = () => "wool-depth";
  return m;
};

export class Sleeve {
  constructor(shape, look) {
    this.material = wool(look);
    this.own = this.material.userData.own;
    this.mesh = new THREE.Mesh(shape, this.material);
    this.mesh.customDepthMaterial = depth(this.own);
    this.mesh.castShadow = this.mesh.receiveShadow = true;
    this.mesh.frustumCulled = false;
  }
  letter(c) { this.own.uFrom.value = this.own.uTo.value; this.own.uTo.value = glyph(c); this.own.uKnit.value = 0; }
}
