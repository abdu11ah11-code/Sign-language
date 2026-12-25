// The still picture of the 3D instructor for the landing page: posed here, by hand and by geometry,
// making the sign for "I love you" with one hand. No recorded sign movement is used, because the
// recordings may not be passed on. pictures.mjs takes the picture; every number below can be
// changed in the address (?face=12) while trying things out.
import * as THREE from "three";
import { Avatar } from "../instructor/viewer/src/avatar.js";
import { Stage } from "../instructor/viewer/src/stage.js";
import { HandKit } from "./src/hand.js";
import "./src/studio.js";

const V = (x, y, z) => new THREE.Vector3(x, y, z), Q = () => new THREE.Quaternion(), D = Math.PI / 180;
const P = Object.fromEntries(new URLSearchParams(location.search)), num = (k, d) => (P[k] === undefined ? d : +P[k]);

function pose(avatar, kit) {
  const r = avatar.skeleton.rest, at = (n) => V(...r[n]), B = avatar.bones, dir = (a, b) => at(b).sub(at(a)).normalize();
  for (const b of Object.values(B)) b.quaternion.identity();
  const turn = (n, x, y, z) => B[n].quaternion.setFromEuler(new THREE.Euler(x * D, y * D, z * D));
  turn("spine_02", 0, num("body", -8), 0.6); turn("spine_03", 1, num("body", -8), 0.8); turn("neck_01", 2, 2, num("tilt", 3) / 2); turn("head", num("nod", 1), num("face", 9), num("tilt", 3) / 2);
  turn("clavicle_r", 0, 3, -4); turn("clavicle_l", 0, 0, 1);
  avatar.group.updateMatrixWorld(true);
  // An arm: which way the upper arm and the forearm point, and how the hand is held.
  const arm = (s, up, fore, hand) => {
    const base = Q(); B[`clavicle_${s}`].getWorldQuaternion(base);
    const a = Q().setFromUnitVectors(dir(`upperarm_${s}`, `lowerarm_${s}`), up.normalize());
    // the elbow is a hinge: turn the upper arm until the forearm bends about it
    const f0 = dir(`lowerarm_${s}`, `hand_${s}`).applyQuaternion(a), flat = (v) => v.clone().addScaledVector(up, -v.dot(up)).normalize();
    const p = flat(f0), q = flat(fore.normalize()), roll = Math.atan2(V(0, 0, 0).crossVectors(p, q).dot(up), p.dot(q));
    a.premultiply(Q().setFromAxisAngle(up, roll));
    const b = Q().setFromUnitVectors(dir(`lowerarm_${s}`, `hand_${s}`).applyQuaternion(a), fore).multiply(a);
    const h = hand ?? b;
    B[`upperarm_${s}`].quaternion.copy(base.clone().invert().multiply(a));
    B[`lowerarm_${s}`].quaternion.copy(a.clone().invert().multiply(b));
    B[`hand_${s}`].quaternion.copy(b.clone().invert().multiply(h));
  };
  // Hand space (forearm up, palm to the viewer) as a turn from the model's own rest position.
  const ahead = dir("hand_r", "middle_01_r"), across = at("index_01_r").sub(at("pinky_01_r")).normalize(), palm = V().crossVectors(ahead, across).normalize().negate();
  const up = dir("lowerarm_r", "hand_r"), face = palm.clone().addScaledVector(up, -palm.dot(up)).normalize(), right = V().crossVectors(up, face);
  const M = Q().setFromRotationMatrix(new THREE.Matrix4().set(right.x, right.y, right.z, 0, up.x, up.y, up.z, 0, face.x, face.y, face.z, 0, 0, 0, 0, 1));
  const held = Q().setFromEuler(new THREE.Euler(num("hx", -4) * D, num("hy", 6) * D, num("hz", 12) * D, "ZYX")).multiply(M);
  arm("r", V(num("ux", -0.5), num("uy", -0.86), num("uz", 0.4)), V(num("fx", -0.32), num("fy", 0.93), num("fz", 0.32)), held);
  arm("l", V(0.2, -0.97, -0.05), V(0.03, -0.97, 0.24));
  const inv = M.clone().invert(), hands = kit.shapes[P.hand ?? "ILY"].q, rest = kit.shapes.REST.q;
  kit.info.bones.forEach((n, i) => {
    if (i < 2) return;
    B[`${n}_r`].quaternion.copy(inv).multiply(hands[i]).multiply(M);
    const l = inv.clone().multiply(rest[i]).multiply(M); B[`${n}_l`].quaternion.set(l.x, -l.y, -l.z, l.w);
  });
  // the forearm skin turns gradually from elbow to wrist
  for (const [from, axis, to] of avatar.twists) {
    const q = B[from].quaternion; let a = 2 * Math.atan2(axis.x * q.x + axis.y * q.y + axis.z * q.z, q.w);
    if (a > Math.PI) a -= 2 * Math.PI; else if (a < -Math.PI) a += 2 * Math.PI;
    for (const [n, share] of to) B[n].quaternion.setFromAxisAngle(axis, a * share);
  }
  const s = num("smile", 1.35);
  avatar.face({ mouthSmileLeft: s, mouthSmileRight: s, cheekSquintLeft: s * 0.55, cheekSquintRight: s * 0.55, eyeSquintLeft: s * 0.35, eyeSquintRight: s * 0.35, browInnerUp: 0.12, browOuterUpLeft: 0.1, browOuterUpRight: 0.1,
    mouthDimpleLeft: s * 0.3, mouthDimpleRight: s * 0.3, jawOpen: num("jaw", 0), mouthUpperUpLeft: num("teeth", 0), mouthUpperUpRight: num("teeth", 0), mouthLowerDownLeft: num("lower", 0), mouthLowerDownRight: num("lower", 0), mouthStretchLeft: num("wide", 0), mouthStretchRight: num("wide", 0),
    eyeLookInLeft: num("ex", 0.12), eyeLookOutRight: num("ex", 0.12), eyeLookUpLeft: num("ey", 0.0), eyeLookUpRight: num("ey", 0.0), eyeWideLeft: num("wake", 0), eyeWideRight: num("wake", 0) });
}

// The jumper: his shirt, knitted stitch by stitch like the sleeves of the page. The pieces of the
// shirt lie side by side in its picture, so the way the wool runs is read from where a point lies.
function jumper(m, { base, trim, ink, gauge = 0.0062, row = 0.0058 }) {
  const own = { uBase: { value: new THREE.Color(base) }, uTrim: { value: new THREE.Color(trim) }, uInk: { value: new THREE.Color(ink) } }, before = m.onBeforeCompile;
  m.normalMap = null; m.color.set(0xffffff); m.sheen = 0; m.roughness = 0.94;
  m.onBeforeCompile = (s, r) => {
    before(s, r); Object.assign(s.uniforms, own);
    s.vertexShader = s.vertexShader.replace("void main() {", "varying vec2 vWay; varying vec3 vRest; void main() { vWay = uv; vRest = position;");
    s.fragmentShader = s.fragmentShader.replace("#include <common>", `#include <common>
      uniform vec3 uBase, uTrim, uInk; varying vec2 vWay; varying vec3 vRest;
      float hash(vec2 p) { return fract(sin(dot(p, vec2(41.3, 289.1))) * 43758.5453); }
      bool body() { return vWay.y < 0.415 && (vWay.x < 0.1631 || (vWay.x > 0.4238 && vWay.x < 0.5824) || vWay.x > 0.6456); }
      bool arm() { return (vWay.x > 0.2245 && vWay.x < 0.3792 && vWay.y > 0.15) || (vWay.x > 0.84 && vWay.y > 0.751); }
      vec2 stitch(vec2 w) { return body() ? vec2(w.x * 1.41 / GAUGE, -w.y * 1.35 / ROW) : arm() ? vec2(w.y * 1.45 / GAUGE, -w.x * 1.36 / ROW) : vec2(w.y * 1.45 / GAUGE, -w.x * 1.4 / ROW); }
      float knit(vec2 p, bool rib, out vec2 cell) {
        float x = fract(p.x) - 0.5, side = abs(x) * 2.0, y = p.y - side * 0.78;
        cell = vec2(floor(p.x), floor(y));
        float across = 1.0 - pow(abs(side * 2.0 - 1.0), 2.4), along = 1.0 - pow(abs(fract(y) * 2.0 - 1.0), 3.2);
        float ply = 0.5 + 0.5 * sin((fract(y) * 1.1 + side * 1.7 * sign(x)) * 14.0);
        float h = sqrt(max(across, 0.0)) * (0.55 + 0.45 * sqrt(max(along, 0.0))) - 0.07 * ply;
        return h - (rib ? mod(cell.x, 2.0) * 0.5 : 0.0);
      }`.replaceAll("GAUGE", gauge.toFixed(5)).replaceAll("ROW", row.toFixed(5)))
      .replace("#include <color_fragment>", `
        bool rib = !body() && !arm(); vec2 sp = stitch(vWay), cell; float height = knit(sp, rib, cell);
        float blur = smoothstep(0.35, 1.1, max(fwidth(sp.x), fwidth(sp.y)));
        vec3 yarn = rib ? uTrim : uBase;
        if (body() && vRest.z > -0.03) {                                        // the heart, counted in stitches from the middle
          float side = vRest.x < 0.0 ? -1.0 : 1.0, col = floor(abs(vRest.x) / GAUGE) + 0.5; vec2 h = vec2(col, (vRest.y - 1.262) / ROW);
          h.y = floor(h.y + abs(fract(vRest.x / GAUGE) - 0.5) * 1.3) + 0.5;
          vec2 e = h / vec2(9.6, 9.4), c = vec2(e.x - 0.52, e.y - 0.40);
          if (dot(c, c) < 0.325 || (e.y < 0.62 && e.y > -1.02 && e.x < (e.y + 1.05) * 0.80 && (e.y < 0.34 || e.x < 0.4))) yarn = uInk;
        }
        if (arm()) { float r = sp.y - floor(-(vWay.x > 0.8 ? 1.0 : 0.3795) * 1.36 / ROW); if (r > 3.0 && r < 5.0) yarn = uTrim; }
        height = mix(height, 0.62, blur);
        float deep = 1.0 - smoothstep(0.05, 0.85, height);
        yarn *= 0.95 + 0.1 * hash(cell + 7.0);
        diffuseColor.rgb = pow(yarn, vec3(1.0 + 0.55 * deep)) * mix(1.0, 0.42, deep);`.replaceAll("GAUGE", gauge.toFixed(5)).replaceAll("ROW", row.toFixed(5)))
      .replace("#include <normal_fragment_maps>", `
        { vec2 dx = dFdx(sp), dy = dFdy(sp), c2; float w = 1.0 - blur;
          float hx = knit(sp + dx, rib, c2) - knit(sp, rib, c2), hy = knit(sp + dy, rib, c2) - knit(sp, rib, c2);
          vec3 px = dFdx(-vViewPosition), py = dFdy(-vViewPosition), r1 = cross(py, normal), r2 = cross(normal, px);
          float det = dot(px, r1) * faceDirection, tall = 0.0017 * w;
          normal = normalize(abs(det) * normal - sign(det) * (hx * tall * r1 + hy * tall * r2)); }`)
      .replace("#include <opaque_fragment>", `
        float edge = pow(1.0 - saturate(dot(normal, normalize(vViewPosition))), 2.6);
        outgoingLight += diffuseColor.rgb * edge * 0.55;
        #include <opaque_fragment>`);
  };
  m.customProgramCacheKey = () => "jumper"; m.needsUpdate = true;
}

async function main() {
  const canvas = document.querySelector("canvas"), w = num("w", 1700), h = num("h", 900), ratio = num("ratio", 2);
  canvas.style.cssText = `width:${w}px;height:${h}px;display:block`;
  document.body.style.background = P.bg ? `#${P.bg}` : "#ff9fc3";
  const stage = new Stage(canvas, { quality: "high", check: true }), avatar = new Avatar();
  const kit = await new HandKit().load((n) => `/app/static/landing/${n}`);
  await avatar.load((n) => `/app/static/${n}`, { taps: 24, anisotropy: 16 });
  await avatar.dressed;
  stage.scene.add(avatar.group); stage.scene.remove(stage.wall); stage.hidden = [];
  stage.renderer.setClearColor(0, 0); stage.renderer.toneMapping = THREE.CustomToneMapping; stage.renderer.toneMappingExposure = num("exposure", 1);
  pose(avatar, kit);
  for (const m of [...avatar.meshes, avatar.hair]) if (!["shirt", "pants"].includes(m.name)) (m.material.defines ??= {}).FILM = num("film", 1.7).toFixed(2);
  const mel = num("mel", 0.35), warm = num("warm", 1);
  for (const m of avatar.meshes) if (m.name.startsWith("skin")) {
    const before = m.material.onBeforeCompile, key = m.material.customProgramCacheKey();
    m.material.onBeforeCompile = (s, r) => { before(s, r); s.fragmentShader = s.fragmentShader.replace("diffuseColor.rgb *= uTint;", `diffuseColor.rgb *= exp(-${mel.toFixed(3)} * vec3(0.52, 0.80, 0.98)) * mix(vec3(1.0), vec3(1.10, 1.0, 0.82), ${warm.toFixed(3)});`); };
    m.material.customProgramCacheKey = () => key + "warm";
  }
  jumper(avatar.meshes.find((m) => m.name === "shirt").material, { base: `#${P.wool ?? "ffc21a"}`, trim: `#${P.trim ?? "ff5436"}`, ink: `#${P.ink ?? "ff5436"}` });
  avatar.meshes.find((m) => m.name === "pants").material.color.set(`#${P.pants ?? "111b86"}`);
  const fill = new THREE.DirectionalLight(0xffe6d2, num("fill", 0.95)); fill.position.set(1.1, 1.0, 2.2); fill.target.position.set(0, 1.3, 0); stage.scene.add(fill, fill.target);
  stage.scene.environmentIntensity = num("env", 0.8);
  const wall = new THREE.Mesh(new THREE.PlaneGeometry(6, 6), new THREE.ShadowMaterial({ color: `#${P.shade ?? "8c1150"}`, opacity: num("dark", 0.42) }));
  wall.position.set(0, 1.3, num("wall", -0.3)); wall.receiveShadow = true; stage.scene.add(wall); stage.hidden.push(wall);
  stage.key.position.set(num("kx", -1.95), num("ky", 3.03), num("kz", 2.9)); stage.key.angle = 0.42; stage.key.intensity = num("key", 56);
  stage.key.shadow.mapSize.set(4096, 4096); stage.key.shadow.radius = num("soft", 9);
  stage.rim.position.set(1.6, 2.2, -1.7); stage.rim.intensity = num("rim", 30);
  const c = stage.camera; c.fov = num("fov", 15.5); c.position.set(num("cx", 0), num("cy", 1.42), num("cz", 3.3)); c.lookAt(num("tx", 0), num("ty", 1.42), 0);
  stage.resize(w, h, ratio); stage.render(); stage.render();
  document.documentElement.dataset.ready = "yes";
  window.portrait = { stage, avatar, kit, THREE };
}
main().catch((e) => { console.error(e); document.documentElement.dataset.ready = "no"; });
