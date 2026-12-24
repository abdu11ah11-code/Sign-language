// Small signs of life: breathing, blinking and tiny eye movements. They are layered on the
// torso, lids and eyes only. Arms and hands are left exactly as recorded, so nothing added
// here can be mistaken for part of a sign. The generator is seeded: the same second of the
// same sign always looks the same, which keeps screenshots and comparisons repeatable.
import { Quaternion, Vector3 } from "three";

const X = new Vector3(1, 0, 0);
const rnd = (n) => { const s = Math.sin(n * 127.1 + 311.7) * 43758.5453; return s - Math.floor(s); };

export class Idle {
  constructor() { this.q = new Quaternion(); }

  // breath in radians of chest lift: about 14 breaths a minute, out slower than in
  breath(t) {
    const p = (t / 4.2) % 1;
    return p < 0.4 ? 0.5 - 0.5 * Math.cos((p / 0.4) * Math.PI) : 0.5 + 0.5 * Math.cos(((p - 0.4) / 0.6) * Math.PI);
  }

  // blink weight 0..1; roughly every 2.5 to 6 seconds, closing in 70 ms and opening in 140 ms
  blink(t) {
    const slot = Math.floor(t / 4), start = slot * 4 + 0.6 + rnd(slot) * 2.6, d = t - start;
    if (d < 0 || d > 0.26) return 0;
    return d < 0.08 ? d / 0.08 : d < 0.12 ? 1 : Math.max(0, 1 - (d - 0.12) / 0.14);
  }

  // where the eyes look: steady, with small jumps of under a degree
  gaze(t) {
    const n = Math.floor(t / 1.3);
    return [(rnd(n) - 0.5) * 0.02, (rnd(n + 50) - 0.5) * 0.014];
  }

  chest(bone, t, amount) {
    if (bone) bone.quaternion.multiply(this.q.setFromAxisAngle(X, -0.012 * amount * this.breath(t)));
  }
}
