// The instructor: loads the character and turns a pose (one quaternion per bone, one weight
// per facial expression) into the skinned figure. Twist bones are worked out here, so the
// forearm skin turns gradually from elbow to wrist and the shoulder does not wring.
import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import * as shade from "./shading.js";
import { Idle } from "./idle.js";

const q0 = new THREE.Quaternion(), q1 = new THREE.Quaternion(), v0 = new THREE.Vector3();
const GAZE = ["eyeLookUp", "eyeLookDown", "eyeLookIn", "eyeLookOut"];

export class Avatar {
  constructor() { this.group = new THREE.Group(); this.bones = {}; this.meshes = []; this.idle = new Idle(); }

  // Everything is asked for at once. The figure is ready to have its shaders built as soon as its
  // shape is here (`load`); its skin pictures may still be on their way (`dressed`).
  async load(url, { maxTexture = 4096, hair = 1, taps = 14, anisotropy = 8, send = () => {} } = {}) {
    // createImageBitmap unpacks a picture on another thread, so the page never stands still for it.
    const fill = async (t, name) => {
      const file = await fetch(url(`instructor/${name}.webp`)).then((r) => { if (!r.ok) throw new Error(`${name}: ${r.status}`); return r.blob(); });
      const as = { premultiplyAlpha: "none", colorSpaceConversion: "none" };
      let image = await createImageBitmap(file, as);
      if (image.width > maxTexture) image = await createImageBitmap(image, { ...as, resizeWidth: maxTexture, resizeHeight: maxTexture, resizeQuality: "high" });
      t.image = image; t.needsUpdate = true;
      send(t);
    };
    const coming = [], tex = (name, srgb) => {
      const t = new THREE.Texture();
      t.flipY = false; t.anisotropy = anisotropy;
      t.wrapS = t.wrapT = name === "knit_normal" ? THREE.RepeatWrapping : THREE.ClampToEdgeWrapping;
      if (srgb) t.colorSpace = THREE.SRGBColorSpace;
      coming.push(fill(t, name));
      return t;
    };
    const names = ["head_colour", "head_normal", "head_surface", "arms_colour", "arms_normal", "arms_surface",
      "chest_colour", "chest_normal", "chest_surface", "sclera", "iris", "mouth", "knit_normal"];
    const T = Object.fromEntries(names.map((n) => [n, tex(n, /colour|sclera|iris|mouth/.test(n))]));
    this.dressed = Promise.all(coming);
    this.dressed.catch(() => {});                        // reported where it is waited for
    const [gltf, skel, strands] = await Promise.all([
      new GLTFLoader().loadAsync(url("instructor.glb")),
      fetch(url("skeleton.json")).then((r) => r.json()),
      fetch(url("instructor_hair.bin")).then((r) => r.arrayBuffer()),
    ]);
    this.skeleton = skel;
    const skin = (n, beard) => shade.skin({ map: T[`${n}_colour`], normalMap: T[`${n}_normal`], surface: T[`${n}_surface`], beard, taps });
    const mats = {
      skin_head: skin("head", 0.6), skin_chest: skin("chest", 0), skin_arms: skin("arms", 0),
      mouth: shade.mouth({ map: T.mouth, taps }), sclera: shade.eye({ map: T.sclera, taps }),
      iris: shade.iris({ map: T.iris, taps }), pupil: shade.iris({ taps }),
      shirt: shade.cloth({ color: 0x23443a, normalMap: T.knit_normal, repeat: 34, taps }),
      pants: shade.cloth({ color: 0x1d1f24, normalMap: null, sheen: 0.15, taps }),
      brows: shade.brow({ color: 0x0b0806, taps }), lashes: shade.brow({ color: 0x050403, taps }),
    };
    gltf.scene.traverse((o) => {
      if (o.isBone) this.bones[o.name] = o;
      if (!o.isMesh) return;
      o.material = mats[o.name] || o.material;
      o.frustumCulled = false;
      o.castShadow = !["sclera", "iris", "pupil", "brows", "lashes"].includes(o.name);
      o.receiveShadow = true;
      if (o.name === "sclera") o.renderOrder = 2;
      this.meshes.push(o);
    });
    this.group.add(gltf.scene);
    this.#hair(strands, hair);
    this.#axes();
    this.byIndex = [];
    this.weights = {};
    return this;
  }

  #hair(buf, keep) {
    const head = new DataView(buf), n = head.getUint32(4, true), k = head.getUint32(8, true);
    // Eight strands share a row, because a texture may be at most 16384 rows tall.
    const src = new Int16Array(buf, 12), a = new Float32Array(n * k * 4);
    for (let i = 0; i < n * k; i++) for (let c = 0; c < 3; c++) a[i * 4 + c] = src[i * 3 + c] / 32767;
    const t = new THREE.DataTexture(a, k * 8, n / 8, THREE.RGBAFormat, THREE.FloatType);
    t.needsUpdate = true;
    this.hair = shade.hair({ strands: n, points: k, tex: t, color: 0x0d0907, keep });
    this.hair.frustumCulled = false;
    this.bones.head.add(this.hair);
  }

  #axes() {
    const r = this.skeleton.rest, at = (n) => new THREE.Vector3(...r[n]);
    this.twists = [];
    for (const s of ["l", "r"]) {
      const arm = at(`lowerarm_${s}`).sub(at(`upperarm_${s}`)).normalize();
      const fore = at(`hand_${s}`).sub(at(`lowerarm_${s}`)).normalize();
      // The hand carries the turning of the forearm; the skin follows it more and more
      // towards the wrist. The upper arm does the opposite: it is held back at the shoulder.
      this.twists.push([`hand_${s}`, fore, [[`lowerarm_twist_01_${s}`, 0.22], [`lowerarm_twist_02_${s}`, 0.74]]]);
      this.twists.push([`upperarm_${s}`, arm, [[`upperarm_twist_01_${s}`, -0.72], [`upperarm_twist_02_${s}`, -0.28]]]);
    }
  }

  // pose = {q, w}; clip names which bones and faces the numbers belong to
  apply(clip, pose, t = 0, alive = 1) {
    if (this.clip !== clip) {
      this.clip = clip;
      this.byIndex = clip.bones.map((b) => this.bones[b]);
    }
    this.byIndex.forEach((b, i) => b && b.quaternion.fromArray(pose.q, i * 4));
    for (const [from, axis, to] of this.twists) {
      const q = this.bones[from].quaternion, d = axis.x * q.x + axis.y * q.y + axis.z * q.z;
      let a = 2 * Math.atan2(d, q.w);
      if (a > Math.PI) a -= 2 * Math.PI; else if (a < -Math.PI) a += 2 * Math.PI;
      for (const [name, share] of to) this.bones[name].quaternion.setFromAxisAngle(axis, a * share);
    }
    const w = this.weights;
    for (const k in w) w[k] = 0;
    clip.faces.forEach((n, i) => { w[n] = pose.w[i]; });
    if (alive) {
      const breath = this.idle.breath(t) * alive;
      this.bones.spine_03.quaternion.multiply(q0.setFromAxisAngle(v0.set(1, 0, 0), -0.010 * breath));
      this.bones.neck_01.quaternion.multiply(q1.setFromAxisAngle(v0, 0.010 * breath));
      const b = this.idle.blink(t) * alive;
      w.eyeBlinkLeft = Math.max(w.eyeBlinkLeft || 0, b); w.eyeBlinkRight = Math.max(w.eyeBlinkRight || 0, b);
      const [x, y] = this.idle.gaze(t).map((g) => g * 6 * alive);
      for (const s of ["Left", "Right"]) {
        const out = s === "Left" ? x : -x;
        w[`eyeLookOut${s}`] = (w[`eyeLookOut${s}`] || 0) + Math.max(0, out);
        w[`eyeLookIn${s}`] = (w[`eyeLookIn${s}`] || 0) + Math.max(0, -out);
        w[`eyeLookUp${s}`] = (w[`eyeLookUp${s}`] || 0) + Math.max(0, y);
      }
    }
    this.face(w);
  }

  face(w) {
    for (const m of this.meshes) {
      if (!m.morphTargetDictionary) continue;
      for (const k in m.morphTargetDictionary) m.morphTargetInfluences[m.morphTargetDictionary[k]] = w[k] || 0;
    }
  }

  joint(name, out = new THREE.Vector3()) { return this.bones[name].getWorldPosition(out); }
}
export { GAZE };
