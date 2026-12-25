// One hand: its shape, its skin and the handshapes it can take.
import * as THREE from "three";

const D = Math.PI / 180, FINGERS = ["thumb", "index", "middle", "ring", "pinky"];
const v = (a) => new THREE.Vector3(...a), qa = new THREE.Quaternion(), qb = new THREE.Quaternion();
const about = (axis, degrees, q = new THREE.Quaternion()) => q.setFromAxisAngle(axis, degrees * D);

export class HandKit {
  async load(url, { size = 0, anisotropy = 8 } = {}) {
    const json = fetch(url("hand.json")).then((r) => r.json()), bin = fetch(url("hand.bin")).then((r) => r.arrayBuffer());
    const picture = async (name, srgb) => {
      const t = new THREE.Texture(), blob = await fetch(url(`${name}.webp`)).then((r) => r.blob());
      const as = { premultiplyAlpha: "none", colorSpaceConversion: "none" };
      let image = await createImageBitmap(blob, as);
      if (size && image.width > size) image = await createImageBitmap(image, { ...as, resizeWidth: size, resizeHeight: Math.round(image.height * size / image.width), resizeQuality: "high" });
      t.image = image; t.flipY = false; t.anisotropy = anisotropy; t.needsUpdate = true;
      if (srgb) t.colorSpace = THREE.SRGBColorSpace;
      return t;
    };
    const maps = Promise.all([picture("colour", true), picture("normal"), picture("surface")]);
    this.info = await json;
    this.#shape(await bin);
    this.#shapes();
    [this.map, this.normalMap, this.surface] = await maps;
    return this;
  }

  #shape(buf) {
    const p = this.info.parts, at = (T, k) => new T(buf, p[k][0], p[k][1]);
    const g = this.geometry = new THREE.BufferGeometry(), n = this.info.count;
    const pos = Float32Array.from(at(Int16Array, "pos"), (x) => x / 32767 * this.info.reach);
    g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
    g.setAttribute("normal", new THREE.BufferAttribute(at(Int8Array, "nor"), 4, true));
    g.setAttribute("uv", new THREE.BufferAttribute(at(Uint16Array, "uv"), 2, true));
    g.setAttribute("skinIndex", new THREE.BufferAttribute(at(Uint8Array, "joints"), 4));
    g.setAttribute("skinWeight", new THREE.BufferAttribute(at(Uint8Array, "weights"), 4, true));
    g.setAttribute("aSkin", new THREE.BufferAttribute(at(Uint8Array, "skin"), 4, true));
    g.setIndex(new THREE.BufferAttribute(at(Uint16Array, "tri"), 1));
    const ao = at(Uint8Array, "ao");
    this.shade = Object.fromEntries(Object.keys(this.info.letters).map((k, i) => [k, new THREE.BufferAttribute(ao.subarray(i * n, i * n + n), 1, true)]));
    g.boundingSphere = new THREE.Sphere(new THREE.Vector3(0, 0.07, 0), 0.2);
    // The light hand, one geometry per pose, for crowds.
    const cp = at(Int16Array, "cpos"), cn = at(Int8Array, "cnor"), cc = at(Uint8Array, "ccol"), tri = new THREE.BufferAttribute(at(Uint16Array, "ctri"), 1), k = cn.length / 4 / this.info.crowd.length;
    this.light = Object.fromEntries(this.info.crowd.map((name, i) => {
      const h = new THREE.BufferGeometry();
      h.setAttribute("position", new THREE.BufferAttribute(Float32Array.from(cp.subarray(i * k * 3, (i + 1) * k * 3), (x) => x / 32767 * this.info.reach), 3));
      h.setAttribute("normal", new THREE.BufferAttribute(cn.subarray(i * k * 4, (i + 1) * k * 4), 4, true));
      h.setAttribute("aTone", new THREE.BufferAttribute(cc.subarray(i * k * 4, (i + 1) * k * 4), 4, true));
      h.setIndex(tri);
      return [name, h];
    }));
  }

  // Every handshape as one rotation per bone, worked out once.
  #shapes() {
    const { bones, rest, axes, bent, letters } = this.info, at = (n) => bones.indexOf(n);
    const t = v(rest[at("thumb_02")]).sub(v(rest[at("thumb_01")])).normalize(), palm = new THREE.Vector3(0, 0, 1);
    const thumb = [palm, new THREE.Vector3().crossVectors(t, palm).normalize(), t];
    const axis = Object.fromEntries(Object.entries(axes).map(([k, a]) => [k, a.map((x) => v(x).normalize())]));
    this.rest = rest.map(v);
    this.shapes = {};
    for (const [name, p] of Object.entries(letters)) {
      const q = bones.map(() => new THREE.Quaternion());
      for (const f of FINGERS.slice(1)) {
        const [mcp, side, pip, dip] = p[f], b = bent[f], h = axis[f];
        q[at(`${f}_01`)].copy(about(h[0], mcp - b[0], qa)).multiply(about(axis[`${f}_side`][0], side, qb));
        about(h[1], pip - b[1], q[at(`${f}_02`)]); about(h[2], dip - b[2], q[at(`${f}_03`)]);
      }
      const [sweep, lift, roll, mcp, ip] = p.thumb;
      q[at("thumb_01")].copy(about(thumb[0], sweep, qa)).multiply(about(thumb[1], lift, qb)).multiply(about(thumb[2], roll, qb));
      about(axis.thumb[1], mcp, q[at("thumb_02")]); about(axis.thumb[2], ip, q[at("thumb_03")]);
      const [yaw, lean, bend = 0, tilt = 0] = p.arm;
      q[1].copy(about(axis.wrist[0], bend, qa)).multiply(about(axis.wrist[1], tilt, qb));
      this.shapes[name] = { q, yaw: yaw * D, lean: lean * D, box: p.box };
    }
  }

  make(material) {
    const { parent } = this.info, bones = this.rest.map((r, i) => {
      const b = new THREE.Bone();
      b.position.copy(r); if (parent[i] >= 0) b.position.sub(this.rest[parent[i]]);
      return b;
    });
    bones.forEach((b, i) => parent[i] >= 0 && bones[parent[i]].add(b));
    const g = this.geometry.clone(); g.boundingSphere = this.geometry.boundingSphere;
    const mesh = new THREE.SkinnedMesh(g, material);
    mesh.add(bones[0]);
    const inverse = this.rest.map((r) => new THREE.Matrix4().makeTranslation(-r.x, -r.y, -r.z));
    mesh.bind(new THREE.Skeleton(bones, inverse), new THREE.Matrix4());
    mesh.frustumCulled = false; mesh.castShadow = mesh.receiveShadow = true;
    if (material.userData.own) {
      mesh.customDepthMaterial = ghostDepth(material.userData.own, (s) => {
        s.vertexShader = s.vertexShader.replace("#include <common>", "#include <common>\nvarying vec3 vRest;").replace("#include <begin_vertex>", "#include <begin_vertex>\nvRest = position;");
      });
      mesh.customDepthMaterial.customProgramCacheKey = () => "skin-depth";
    }
    return { mesh, bones };
  }
}

// Skin: light bleeds a little past the shadow line (more in red), two layers of highlight, and
// thin edges glow when lit from behind. `melanin` moves the same skin lighter or darker; palms
// and nails keep less of it, as they do on people.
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

export function skin(kit, { melanin = 0, warmth = 0 } = {}) {
  const m = new THREE.MeshPhysicalMaterial({ map: kit.map, normalMap: kit.normalMap, roughness: 1, ior: 1.42 });
  m.normalScale.set(1.15, 1.15);
  m.userData.own = { tSurface: { value: kit.surface }, uMelanin: { value: melanin }, uWarmth: { value: warmth }, uMix: { value: 0 }, uGone: { value: 0 } };
  m.onBeforeCompile = (s) => {
    Object.assign(s.uniforms, m.userData.own);
    s.vertexShader = s.vertexShader
      .replace("#include <common>", "#include <common>\nattribute vec4 aSkin; attribute float aoFrom, aoTo; uniform float uMix; varying vec4 vSkin; varying vec3 vRest;")
      .replace("#include <uv_vertex>", "#include <uv_vertex>\nvSkin = vec4(aSkin.rgb, mix(aoFrom, aoTo, uMix)); vRest = position;");
    s.fragmentShader = "#define FILM 1.7\n" + s.fragmentShader
      .replace("#include <common>", `#include <common>
        uniform sampler2D tSurface; uniform float uMelanin, uWarmth; varying vec4 vSkin; float skinThick, skinOpen;
        vec3 skinShade(float v) { return pow(vec3(v), vec3(0.62, 0.9, 1.0)); }${GONE}`)
      .replace("void main() {", "void main() { float gone = uGone > 0.0 ? goneAt() : -1.0; if (gone > 0.0) discard;")
      .replace("#include <opaque_fragment>", "outgoingLight = mix(outgoingLight, vec3(0.05, 0.10, 0.85), smoothstep(-0.007, -0.001, gone));\n#include <opaque_fragment>")
      .replace("#include <lights_physical_pars_fragment>", `#include <lights_physical_pars_fragment>
        void RE_Direct_Skin(const in IncidentLight l, const in vec3 p, const in vec3 n, const in vec3 v, const in vec3 cn, const in PhysicalMaterial m, inout ReflectedLight r) {
          float nl = dot(n, l.direction);
          vec3 wrap = vec3(0.30, 0.13, 0.07);
          vec3 soft = saturate((nl + wrap) / ((1.0 + wrap) * (1.0 + wrap)));
          r.directDiffuse += soft * l.color * BRDF_Lambert(m.diffuseContribution);
          PhysicalMaterial a = m, b = m;
          a.roughness = clamp(m.roughness * 0.78, 0.05, 1.0); b.roughness = clamp(m.roughness * 1.35, 0.05, 1.0);
          vec3 spec = 0.45 * BRDF_GGX(l.direction, v, n, a) + 0.55 * BRDF_GGX(l.direction, v, n, b);
          r.directSpecular += saturate(nl) * l.color * spec;
          float thin = exp(-skinThick * 9.0) * skinOpen;
          float back = saturate(0.35 - nl) * thin + 0.5 * thin * pow(saturate(dot(v, -normalize(l.direction + n * 0.35))), 3.0);
          r.directDiffuse += back * l.color * m.diffuseContribution * vec3(0.75, 0.18, 0.08) * RECIPROCAL_PI * 1.6;
        }
        #undef RE_Direct
        #define RE_Direct RE_Direct_Skin`)
      .replace("#include <lights_fragment_begin>", () => THREE.ShaderChunk.lights_fragment_begin
        .replace(/directLight\.color \*= \( directLight\.visible && receiveShadow \) \? (getShadow\([^;]*?\)) : 1\.0;/g,
          "directLight.color *= (directLight.visible && receiveShadow) ? skinShade($1) : vec3(1.0);"))
      .replace("#include <color_fragment>", `
        skinThick = vSkin.g; skinOpen = smoothstep(0.35, 0.8, vSkin.r);
        float dark = uMelanin * mix(1.0, uMelanin > 0.0 ? 0.42 : 0.8, vSkin.b);
        diffuseColor.rgb *= exp(-dark * vec3(0.52, 0.80, 0.98)) * mix(vec3(1.0), vec3(1.05, 1.0, 0.90), uWarmth);`)
      .replace("#include <roughnessmap_fragment>", `
        float roughnessFactor = clamp(texture2D(tSurface, vMapUv).r * 0.86, 0.2, 1.0);`)
      .replace("#include <aomap_fragment>", `
        float ambientOcclusion = vSkin.a;
        reflectedLight.indirectDiffuse *= computeMultiBounceOcclusion(ambientOcclusion, material.diffuseContribution);
        reflectedLight.indirectSpecular *= computeSpecularOcclusion(saturate(dot(geometryNormal, geometryViewDir)), ambientOcclusion, material.roughness);
        reflectedLight.directDiffuse *= mix(1.0, ambientOcclusion, 0.35);`);
  };
  m.customProgramCacheKey = () => "skin";
  return m;
}
