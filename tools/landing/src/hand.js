// One hand: its shape, its skin and the handshapes it can take. Every handshape brings its own
// flesh (where the skin ends up when fingers bend and press on each other) and its own light.
import * as THREE from "three";

const D = Math.PI / 180, v = (a) => new THREE.Vector3(...a);
const ONE = new THREE.Quaternion(), START = ["FIST", "OPEN", "REST"];

export class HandKit {
  async load(url, { first = [], anisotropy = 8 } = {}) {
    this.url = url; this.anisotropy = anisotropy; this.ready = {}; this.shapes = {}; this.wear = {};
    const json = fetch(url("hand.json")).then((r) => r.json()), bin = fetch(url("hand.bin")).then((r) => r.arrayBuffer());
    const maps = Promise.all([this.#picture("colour", true), this.#picture("tone"), this.#picture("relief"), this.#picture("folds"), this.#picture("rough")]);
    this.info = await json;
    this.rest = this.info.rest.map(v);
    this.#shape(await bin);
    for (const [name, p] of Object.entries(this.info.letters)) this.shapes[name] = { q: p.q.map((a, i) => new THREE.Quaternion(...a).premultiply(i === 1 && p.wrist ? new THREE.Quaternion(...p.wrist) : ONE)), straight: p.q.map((a) => new THREE.Quaternion(...a)), light: p.light ?? p.file, yaw: p.arm[0] * D, pitch: p.arm[1] * D, lean: p.arm[2] * D, box: p.box, file: p.file };
    await this.need([...START, ...first]);
    [this.map, this.tone, this.relief, this.folds, this.rough] = await maps;
    return this;
  }
  async #picture(name, srgb) {
    const t = new THREE.Texture(), blob = await fetch(this.url(`${name}.webp`)).then((r) => r.blob());
    t.image = await createImageBitmap(blob, { premultiplyAlpha: "none", colorSpaceConversion: "none" });
    t.flipY = false; t.anisotropy = this.anisotropy; t.needsUpdate = true;
    if (srgb) t.colorSpace = THREE.SRGBColorSpace;
    return t;
  }
  // The flesh and the light of these handshapes, fetched once each.
  need(names) {
    return Promise.all([...new Set(names)].map((name) => {
      const { file, light } = this.shapes[name];
      this.ready[file + ".bin"] ??= fetch(this.url(`${file}.bin`)).then((r) => r.arrayBuffer()); this.ready[light + ".webp"] ??= this.#picture(light, true);
      return this.ready[name] ??= Promise.all([this.ready[file + ".bin"], this.ready[light + ".webp"]]).then(([flesh, light]) => { this.wear[name] = this.#flesh(this.shapes[name], flesh); this.wear[name].light = light; this.onlight?.(light); });
    }));
  }

  // The rough shape, and how each of its squares is cut into four rounder ones.
  #shape(buf) {
    const p = this.info.parts, at = (T, k) => new T(buf, p[k][0], p[k][1]), unit = this.info.unit / 32767;
    const vert = at(Uint16Array, "vert"), uv = at(Uint16Array, "uv"), quads = at(Uint16Array, "quads"), n = this.info.points, nq = quads.length / 4;
    const edges = new Map(), mids = new Map(), a = [], from = [...vert], way = Array.from(uv, (x) => x / 65535), index = [];
    const edge = (i, j) => { const k = i < j ? i * 65536 + j : j * 65536 + i; let e = edges.get(k); if (!e) edges.set(k, e = { i, j, f: [], id: edges.size }); return e; };
    for (let q = 0; q < nq; q++) for (let k = 0; k < 4; k++) edge(vert[quads[q * 4 + k]], vert[quads[q * 4 + (k + 1) % 4]]).f.push(q);
    const E = [...edges.values()], ne = E.length, total = n + ne + nq;
    // corners: a point and a place in the pictures
    const corner = (point, u, w) => { from.push(point); way.push(u, w); return from.length - 1; };
    const mid = (i, j) => { const k = i < j ? i * 65536 + j : j * 65536 + i; let m = mids.get(k); if (m === undefined) mids.set(k, m = corner(n + edge(vert[i], vert[j]).id, (way[i * 2] + way[j * 2]) / 2, (way[i * 2 + 1] + way[j * 2 + 1]) / 2)); return m; };
    for (let q = 0; q < nq; q++) {
      const c = quads.subarray(q * 4, q * 4 + 4), u = [0, 1].map((k) => (way[c[0] * 2 + k] + way[c[1] * 2 + k] + way[c[2] * 2 + k] + way[c[3] * 2 + k]) / 4), m = corner(n + ne + q, ...u), e = [0, 1, 2, 3].map((k) => mid(c[k], c[(k + 1) % 4]));
      for (let k = 0; k < 4; k++) { const x = c[k], y = e[k], z = e[(k + 3) % 4]; index.push(x, y, m, x, m, z); }
    }
    // Catmull and Clark's rule, as a list of shares
    const vf = Array.from({ length: n }, () => []), ve = Array.from({ length: n }, () => []);
    for (let q = 0; q < nq; q++) for (let k = 0; k < 4; k++) vf[vert[quads[q * 4 + k]]].push(q);
    for (const e of E) { ve[e.i].push(e); ve[e.j].push(e); }
    this.round = (P, w) => {
      const out = new Float32Array(total * w);
      for (let q = 0; q < nq; q++) for (let c = 0; c < w; c++) { let s = 0; for (let k = 0; k < 4; k++) s += P[vert[quads[q * 4 + k]] * w + c]; out[(n + ne + q) * w + c] = s / 4; }
      for (const e of E) for (let c = 0; c < w; c++) { const s = P[e.i * w + c] + P[e.j * w + c]; out[(n + e.id) * w + c] = e.f.length === 2 ? (s + out[(n + ne + e.f[0]) * w + c] + out[(n + ne + e.f[1]) * w + c]) / 4 : s / 2; }
      for (let i = 0; i < n; i++) {
        const rim = ve[i].filter((e) => e.f.length < 2), k = ve[i].length;
        for (let c = 0; c < w; c++) {
          const me = P[i * w + c]; let s = 0;
          if (rim.length) { for (const e of rim) s += P[(e.i === i ? e.j : e.i) * w + c]; out[i * w + c] = me * 0.75 + s * 0.25 / rim.length; continue; }
          for (const f of vf[i]) s += out[(n + ne + f) * w + c]; for (const e of ve[i]) s += P[e.i * w + c] + P[e.j * w + c];
          out[i * w + c] = (s / k + (k - 3) * me) / k;
        }
      }
      return out;
    };
    this.total = total; this.from = Uint32Array.from(from); this.index = Uint32Array.from(index);
    const rest = this.round(Float32Array.from(at(Int16Array, "rest"), (x) => x * unit), 3), nb = this.info.bones.length, all = new Float32Array(n * nb), joints = at(Uint8Array, "joints"), weights = at(Uint8Array, "weights");
    for (let i = 0; i < n; i++) for (let k = 0; k < 4; k++) all[i * nb + joints[i * 4 + k]] += weights[i * 4 + k] / 255;
    const fine = this.round(all, nb), J = this.joints = new Uint8Array(total * 4), S = this.share = new Float32Array(total * 4), order = [...Array(nb).keys()];
    for (let i = 0; i < total; i++) { const r = fine.subarray(i * nb, i * nb + nb), t = order.filter((b) => r[b] > 0).sort((x, y) => r[y] - r[x]).slice(0, 4), s = t.reduce((x, b) => x + r[b], 0); t.forEach((b, k) => { J[i * 4 + k] = b; S[i * 4 + k] = r[b] / s; }); }
    this.base = rest;
    const g = this.geometry = new THREE.BufferGeometry(), nc = from.length, each = (T, src, w) => { const o = new T(nc * w); for (let c = 0; c < nc; c++) for (let k = 0; k < w; k++) o[c * w + k] = src[from[c] * w + k]; return o; };
    this.each = each;
    g.setAttribute("position", new THREE.BufferAttribute(each(Float32Array, rest, 3), 3));
    g.setAttribute("uv", new THREE.BufferAttribute(Float32Array.from(way), 2));
    g.setAttribute("skinIndex", new THREE.BufferAttribute(each(Uint8Array, J, 4), 4));
    g.setAttribute("skinWeight", new THREE.BufferAttribute(each(Float32Array, S, 4), 4));
    g.setAttribute("normal", new THREE.BufferAttribute(new Int8Array(nc * 4), 4, true));
    g.setIndex(new THREE.BufferAttribute(nc < 65536 ? Uint16Array.from(index) : this.index, 1));
    g.boundingSphere = new THREE.Sphere(new THREE.Vector3(0, 0.07, 0), 0.2);
    // The light hand, one geometry per pose, for crowds.
    const cp = at(Int16Array, "cpos"), cn = at(Int8Array, "cnor"), cc = at(Uint8Array, "ccol"), cl = at(Uint8Array, "clit"), tri = new THREE.BufferAttribute(at(Uint16Array, "ctri"), 1), k = cn.length / 4 / this.info.crowd.length;
    this.light = Object.fromEntries(this.info.crowd.map((name, i) => {
      const h = new THREE.BufferGeometry();
      h.setAttribute("position", new THREE.BufferAttribute(Float32Array.from(cp.subarray(i * k * 3, (i + 1) * k * 3), (x) => x * unit), 3));
      h.setAttribute("normal", new THREE.BufferAttribute(cn.subarray(i * k * 4, (i + 1) * k * 4), 4, true));
      h.setAttribute("aTone", new THREE.BufferAttribute(cc.subarray(i * k * 4, (i + 1) * k * 4), 4, true));
      h.setAttribute("aLit", new THREE.BufferAttribute(cl.subarray(i * k * 4, (i + 1) * k * 4), 4, true));
      h.setIndex(tri);
      return [name, h];
    }));
  }

  // What the bones alone get wrong: how far each point has to move, before the bones turn it, to end
  // up where the flesh is. With it the normals of the finished shape, and how loose the skin is.
  #flesh(shape, buf) {
    const { parent, points: n, unit } = this.info, P = this.round(Float32Array.from(new Int16Array(buf, 0, n * 3), (x) => x * unit / 32767), 3), loose = this.round(Float32Array.from(new Uint8Array(buf, n * 6, n)), 1);
    const total = this.total, N = new Float32Array(total * 3), ix = this.index, from = this.from, bones = this.rest.map(() => new THREE.Matrix4());
    this.rest.forEach((r, i) => { const at = parent[i] < 0 ? r : r.clone().sub(this.rest[parent[i]]); bones[i].compose(at, shape.straight[i], new THREE.Vector3(1, 1, 1)); if (parent[i] >= 0) bones[i].premultiply(bones[parent[i]]); });
    const M = bones.map((b, i) => b.clone().multiply(new THREE.Matrix4().makeTranslation(-this.rest[i].x, -this.rest[i].y, -this.rest[i].z)).elements);
    for (let t = 0; t < ix.length; t += 3) {
      const a = from[ix[t]] * 3, b = from[ix[t + 1]] * 3, c = from[ix[t + 2]] * 3, ux = P[b] - P[a], uy = P[b + 1] - P[a + 1], uz = P[b + 2] - P[a + 2], wx = P[c] - P[a], wy = P[c + 1] - P[a + 1], wz = P[c + 2] - P[a + 2], x = uy * wz - uz * wy, y = uz * wx - ux * wz, z = ux * wy - uy * wx;
      for (const k of [a, b, c]) { N[k] += x; N[k + 1] += y; N[k + 2] += z; }
    }
    const off = new Float32Array(total * 3), nor = new Int8Array(total * 4), m = new THREE.Matrix4(), e = m.elements, p = new THREE.Vector3(), q = new THREE.Vector3(), m3 = new THREE.Matrix3();
    for (let i = 0; i < total; i++) {
      e.fill(0); for (let k = 0; k < 4; k++) { const s = this.share[i * 4 + k]; if (s) { const b = M[this.joints[i * 4 + k]]; for (let j = 0; j < 16; j++) e[j] += b[j] * s; } }
      m.invert(); p.set(P[i * 3], P[i * 3 + 1], P[i * 3 + 2]).applyMatrix4(m); q.set(N[i * 3], N[i * 3 + 1], N[i * 3 + 2]).applyMatrix3(m3.setFromMatrix4(m)).normalize();
      off[i * 3] = p.x - this.base[i * 3]; off[i * 3 + 1] = p.y - this.base[i * 3 + 1]; off[i * 3 + 2] = p.z - this.base[i * 3 + 2];
      nor[i * 4] = q.x * 127; nor[i * 4 + 1] = q.y * 127; nor[i * 4 + 2] = q.z * 127; nor[i * 4 + 3] = loose[i];
    }
    return { off: new THREE.BufferAttribute(this.each(Float32Array, off, 3), 3), nor: new THREE.BufferAttribute(this.each(Int8Array, nor, 4), 4, true) };
  }

  make(material) {
    const { parent } = this.info, bones = this.rest.map((r, i) => {
      const b = new THREE.Bone();
      b.position.copy(r); if (parent[i] >= 0) b.position.sub(this.rest[parent[i]]);
      return b;
    });
    bones.forEach((b, i) => parent[i] >= 0 && bones[parent[i]].add(b));
    const g = new THREE.BufferGeometry(), base = this.geometry;
    for (const k in base.attributes) g.setAttribute(k, base.attributes[k]);
    g.setIndex(base.index); g.boundingSphere = base.boundingSphere;
    const mesh = new THREE.SkinnedMesh(g, material);
    mesh.add(bones[0]);
    const inverse = this.rest.map((r) => new THREE.Matrix4().makeTranslation(-r.x, -r.y, -r.z));
    mesh.bind(new THREE.Skeleton(bones, inverse), new THREE.Matrix4());
    mesh.frustumCulled = false; mesh.castShadow = true; mesh.receiveShadow = false;
    mesh.customDepthMaterial = ghostDepth(material.userData.own, (s) => {
      s.vertexShader = s.vertexShader.replace("#include <common>", "#include <common>\nattribute vec3 aOffFrom, aOffTo; uniform float uMix; varying vec3 vRest;").replace("#include <begin_vertex>", "vec3 transformed = position + mix(aOffFrom, aOffTo, uMix); vRest = position;");
    });
    mesh.customDepthMaterial.customProgramCacheKey = () => "skin-depth";
    return { mesh, bones };
  }
}

export const GONE = `
  uniform float uGone; varying vec3 vRest;
  float grain(vec3 p) { vec3 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
    #define G(o) fract(sin(dot(i + o, vec3(127.1, 311.7, 74.7))) * 43758.5453)
    return mix(mix(mix(G(vec3(0,0,0)), G(vec3(1,0,0)), f.x), mix(G(vec3(0,1,0)), G(vec3(1,1,0)), f.x), f.y),
               mix(mix(G(vec3(0,0,1)), G(vec3(1,0,1)), f.x), mix(G(vec3(0,1,1)), G(vec3(1,1,1)), f.x), f.y), f.z); }
  // How far above the vanishing line this point is; below zero it is still there.
  float goneAt() { return vRest.y + (grain(vRest * 210.0) * 0.6 + grain(vRest * 520.0) * 0.4 - 0.5) * 0.05 - mix(0.215, -0.40, uGone); }`;

// Shadows of something that is vanishing.
export function ghostDepth(own, vertex) {
  const m = new THREE.MeshDepthMaterial({ depthPacking: THREE.RGBADepthPacking });
  m.onBeforeCompile = (s) => {
    Object.assign(s.uniforms, own); vertex(s);
    s.fragmentShader = s.fragmentShader.replace("#include <common>", `#include <common>${GONE}`)
      .replace("void main() {", "void main() { if (uGone > 0.0 && goneAt() > 0.0) discard;");
  };
  return m;
}

// The film the skin was approved on, for the shader.
export const film = (kit) => "#define SKINFILM\n" + ["GAIN", "CONTRAST", "PIVOT", "SAT"].map((k, i) => `#define FILM_${k} ${kit.info.film[i].toFixed(5)}\n`).join("");
// How much light every colour loses as the same skin gets darker, or gains as it gets lighter.
export const tint = (u) => (u > 0 ? [1.246, 1.251, 0.96] : [0.76, 1.03, 1.31]).map((k) => Math.exp(-u * k));

// Skin. The soft light in it, under it and between the fingers was worked out beforehand for every
// handshape; the lamps of the page add the shine. `melanin` moves the same skin lighter or darker.
export function skin(kit, { melanin = 0, warmth = 0 } = {}) {
  const m = new THREE.MeshPhysicalMaterial({ map: kit.map, normalMap: kit.relief, roughness: 1, ior: 1.4 }), size = kit.relief.image.width, f = (x) => x.toFixed(5);
  m.userData.own = { tTone: { value: kit.tone }, tFolds: { value: kit.folds }, tRough: { value: kit.rough }, tLightFrom: { value: null }, tLightTo: { value: null }, uMelanin: { value: melanin * 0.42 - 0.12 }, uWarmth: { value: warmth }, uMix: { value: 0 }, uGone: { value: 0 } };
  m.onBeforeCompile = (s) => {
    Object.assign(s.uniforms, m.userData.own);
    s.vertexShader = s.vertexShader
      .replace("#include <common>", "#include <common>\nattribute vec3 aOffFrom, aOffTo; attribute vec4 aNorFrom, aNorTo; uniform float uMix; varying float vLoose; varying vec3 vRest;")
      .replace("#include <beginnormal_vertex>", "vec4 nor = mix(aNorFrom, aNorTo, clamp(uMix, 0.0, 1.0)); vec3 objectNormal = normalize(nor.xyz); vLoose = nor.w;")
      .replace("#include <begin_vertex>", "vec3 transformed = position + mix(aOffFrom, aOffTo, uMix); vRest = position;");
    s.fragmentShader = film(kit) + s.fragmentShader
      .replace("#include <common>", `#include <common>
        uniform sampler2D tTone, tFolds, tRough, tLightFrom, tLightTo; uniform float uMelanin, uWarmth, uMix; varying float vLoose;${GONE}`)
      .replace("void main() {", "void main() { float gone = uGone > 0.0 ? goneAt() : -1.0; if (gone > 0.0) discard;")
      .replace("#include <opaque_fragment>", "outgoingLight = mix(outgoingLight, vec3(0.05, 0.10, 0.85), smoothstep(-0.007, -0.001, gone));\n#include <opaque_fragment>")
      .replace("#include <color_fragment>", "diffuseColor.rgb *= exp(-uMelanin * (uMelanin > 0.0 ? 2.5 * texture2D(tTone, vMapUv).rgb : vec3(0.76, 1.03, 1.31))) * mix(vec3(1.0), vec3(1.03, 1.0, 0.95), uWarmth);")
      .replace("#include <roughnessmap_fragment>", "float roughnessFactor = clamp(texture2D(tRough, vMapUv).r, 0.2, 1.0);")
      .replace("#include <normal_fragment_maps>", `{
        const float px = ${f(1 / size)}; const float mm = ${f(277.33 * 2 / size)};      // two pixels, in millimetres
        #define HIGH(o) (texture2D(normalMap, vNormalMapUv + o).r * 0.16 + texture2D(tFolds, vNormalMapUv + o).r * 0.30 * vLoose)
        vec2 slope = vec2(HIGH(vec2(px, 0.0)) - HIGH(vec2(-px, 0.0)), HIGH(vec2(0.0, px)) - HIGH(vec2(0.0, -px))) / mm;
        normal = normalize(tbn * vec3(-slope, 1.0)); }`)
      .replace("#include <lights_fragment_end>", `#include <lights_fragment_end>
        vec4 seen = mix(texture2D(tLightFrom, vMapUv), texture2D(tLightTo, vMapUv), clamp(uMix, 0.0, 1.0)); vec3 lit = seen.rgb * ${f(kit.info.most)}; float shine = seen.a * seen.a * 0.9;
        vec3 bump = normal - nonPerturbedNormal, lamp = directionalLights[0].direction;      // creases and pores catch the same light
        lit *= clamp(1.0 + 1.5 * dot(bump, lamp), 0.55, 1.5); shine *= clamp(1.0 + 4.0 * dot(bump, normalize(lamp + geometryViewDir)), 0.3, 2.2);
        float open = smoothstep(0.05, 2.4, dot(lit, vec3(0.3, 0.5, 0.2)));
        reflectedLight.directDiffuse = vec3(0.0); reflectedLight.indirectDiffuse = lit * diffuseColor.rgb;
        reflectedLight.directSpecular *= open * SHINE; reflectedLight.indirectSpecular *= mix(0.15, 1.0, open) * GLOSS;
        reflectedLight.indirectSpecular += shine * SHEEN * vec3(1.0, 0.95, 0.90);`)
      .replace("#include <aomap_fragment>", "");
    s.fragmentShader = "#define SHINE 0.9\n#define GLOSS 0.25\n#define SHEEN 0.9\n" + s.fragmentShader;
  };
  m.customProgramCacheKey = () => "skin";
  return m;
}
