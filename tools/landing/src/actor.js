// A hand with a sleeve that can take any handshape and moves between them the way a hand does:
// it loosens, the fingers follow one another, and it settles.
import * as THREE from "three";
import { skin } from "./hand.js";
import { Sleeve } from "./sleeve.js";

const ELBOW = 0.3, qa = new THREE.Quaternion(), qb = new THREE.Quaternion();
const ease = (t) => (t < 0.5 ? 4 * t * t * t : 1 - (-2 * t + 2) ** 3 / 2), clamp = (t) => Math.min(1, Math.max(0, t));
const settle = (t) => { const e = ease(t); return e + Math.sin(Math.PI * clamp((t - 0.55) / 0.45)) * 0.035; };
// J and Z are drawn in the air: [seconds, right, up, turn] seen from the front, as the signer draws them.
const PATHS = {
  J: [[0, 0, 0, 0], [0.12, 0, 0.012, 0], [0.42, 0.004, -0.03, 20], [0.66, 0.018, -0.045, 85], [0.9, 0.036, -0.022, 140], [1.35, 0.036, -0.022, 140], [1.95, 0, 0, 0]],
  Z: [[0, 0, 0, 0], [0.16, 0.03, 0.022, 0], [0.42, -0.03, 0.022, 0], [0.74, 0.028, -0.022, 0], [1.0, -0.03, -0.022, 0], [1.3, -0.03, -0.022, 0], [1.8, 0, 0, 0]],
};
function along(path, t, out) {
  let i = 1; while (i < path.length - 1 && t > path[i][0]) i++;
  const a = path[i - 1], b = path[i], u = clamp((t - a[0]) / (b[0] - a[0])), e = u * u * (3 - 2 * u);
  for (let k = 0; k < 3; k++) out[k] = a[k + 1] + (b[k + 1] - a[k + 1]) * e;
  return out;
}

export class Actor {
  constructor(kit, shape, { melanin = 0, warmth = 0, look, seed = 0 }) {
    this.kit = kit; this.seed = seed;
    const { mesh, bones } = kit.make(this.skin = skin(kit, { melanin, warmth }));
    this.bones = bones; this.mesh = mesh;
    this.fingers = kit.info.bones.map((n) => ["thumb", "index", "middle", "ring", "pinky"].indexOf(n.split("_")[0]));
    this.sleeve = new Sleeve(shape, look);
    this.root = new THREE.Group(); this.lean = new THREE.Group(); this.sway = new THREE.Group(); this.turn = new THREE.Group();
    const arm = new THREE.Group(); arm.position.y = ELBOW; this.sway.position.y = -ELBOW;
    this.turn.add(mesh); arm.add(this.turn, this.sleeve.mesh); this.sway.add(arm); this.lean.add(this.sway); this.root.add(this.lean);
    this.from = bones.map(() => new THREE.Quaternion()); this.now = this.from.map((q) => q.clone());
    this.name = "FIST"; this.at = 0; this.time = 0.001; this.moves = [0, 0, 0];
    this.look = { x: 0, y: 0 };                                        // turned towards the pointer
    this.#wear("FIST", "FIST");
    this.pose = { yaw: 0, pitch: 0, lean: 0 }; this.start = { ...this.pose };
    this.jump("FIST");
  }
  #wear(a, b) {
    const g = this.mesh.geometry, s = this.kit.wear, own = this.skin.userData.own;
    g.setAttribute("aOffFrom", s[a].off); g.setAttribute("aNorFrom", s[a].nor); g.setAttribute("aOffTo", s[b].off); g.setAttribute("aNorTo", s[b].nor);
    own.tLightFrom.value = s[a].light; own.tLightTo.value = s[b].light;
  }
  jump(name) {
    this.name = name; const s = this.kit.shapes[name];
    s.q.forEach((q, i) => { this.now[i].copy(q); this.from[i].copy(q); });
    Object.assign(this.pose, { yaw: s.yaw, pitch: s.pitch, lean: s.lean }); Object.assign(this.start, this.pose);
    this.#wear(name, name); this.at = -10; this.time = 0.001;
  }
  // Without motion: the handshape and its letter at once.
  hold(name, letter) {
    this.jump(name); this.letter = letter; this.knitAt = undefined;
    this.sleeve.letter(letter); this.sleeve.own.uKnit.value = 1;
  }
  to(name, when, time = 0.62, letter) {
    this.#wear(this.name, name);
    this.now.forEach((q, i) => this.from[i].copy(q)); Object.assign(this.start, this.pose);
    this.name = name; this.at = when; this.time = time; this.drawn = -1;
    if (letter !== undefined && letter !== this.letter) { this.letter = letter; this.sleeve.letter(letter); this.knitAt = when; }
  }
  update(now, dt, calm = 1) {
    const s = this.kit.shapes[this.name], rest = this.kit.shapes.REST.q, t = clamp((now - this.at) / this.time), loose = Math.sin(Math.PI * t) * 0.38;
    const w = now * 0.9 + this.seed * 5.1;
    for (let i = 0; i < this.bones.length; i++) {
      const f = this.fingers[i], q = this.now[i], late = f < 0 ? 0 : [0.1, 0, 0.04, 0.08, 0.12][f];
      q.copy(this.from[i]).slerp(s.q[i], settle(clamp((t - late) / 0.86)));
      if (loose > 0.001 && f >= 0) q.slerp(rest[i], loose);
      const b = this.bones[i].quaternion.copy(q);
      if (f > 0 && calm) { qa.setFromAxisAngle(X, Math.sin(w * 1.3 + f * 0.9) * 0.012 * calm); b.multiply(qa); }
    }
    const e = settle(t);
    this.pose.yaw = this.start.yaw + (s.yaw - this.start.yaw) * e; this.pose.lean = this.start.lean + (s.lean - this.start.lean) * e; this.pose.pitch = this.start.pitch + (s.pitch - this.start.pitch) * e;
    let m = this.moves; m[0] = m[1] = m[2] = 0;
    const path = PATHS[this.name], since = now - this.at - this.time - 0.15;
    if (path && calm && since > 0) along(path, since % 6.5, m);
    const yaw = this.pose.yaw + this.look.x + m[2] * Math.PI / 180;
    this.turn.rotation.y = yaw; this.turn.position.set(0, 0, 0);
    this.lean.rotation.set(this.pose.pitch + this.look.y, 0, -this.pose.lean);
    this.sway.rotation.set(Math.sin(w * 0.7) * 0.012 * calm, 0, (Math.sin(w) * 0.016 + Math.sin(w * 0.43 + 1) * 0.012) * calm);
    this.lean.position.set(m[0], m[1], 0);
    this.sleeve.own.uYaw.value = yaw;
    this.skin.userData.own.uMix.value = e;
    if (this.knitAt !== undefined) this.sleeve.own.uKnit.value = clamp((now - this.knitAt) / 0.7);
  }
}
const X = new THREE.Vector3(1, 0, 0);
