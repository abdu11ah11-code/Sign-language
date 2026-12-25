// "How it works": one hand that signs, lets its picture go, is read by three models, and answers.
import * as THREE from "three";
import { Act } from "./stage.js";
import { Actor } from "./actor.js";
import { PointHand } from "./points.js";
import { sleeveShape } from "./sleeve.js";
import { WOOL } from "./row.js";

const clamp = THREE.MathUtils.clamp, smooth = THREE.MathUtils.smoothstep, q = new THREE.Quaternion();
const SIGNS = ["OPEN", "L", "V", "Y", "B", "ILY"];

export class Method extends Act {
  constructor(stage, kit, el, hold, steps) {
    super(stage, el, { shade: 0x2438d6, dark: 0.2, wall: -0.16, light: [-1.5, 1.35, 2.2], map: 2048 });
    Object.assign(this, { kit, hold, steps: [...steps] });
    this.hand = new Actor(kit, sleeveShape(0.42), { look: { base: WOOL.yellow, trim: WOOL.coral, ink: WOOL.coral, stripe: 1 }, melanin: 0.75, warmth: 0.4, seed: 2 });
    this.hand.sleeve.letter("*"); this.hand.sleeve.own.uKnit.value = 1;
    this.root = new THREE.Group(); this.root.add(this.hand.root); this.scene.add(this.root);
    this.dots = ["#2438d6", "#ff5436", "#08ab9b"].map((c) => { const d = new PointHand(kit, c); d.group = new THREE.Group(); d.group.add(d.root); this.root.add(d.group); return d; });
    this.hand.jump("OPEN"); this.next = 0; this.k = 0; this.p = 0;
  }
  place() { this.marks = this.steps.map((s) => { const r = s.getBoundingClientRect(); return r.top + scrollY + r.height / 2; }); }
  update(now, dt, top) {
    const { W, H, still, pointer } = this.stage, r = this.hold.getBoundingClientRect(), m = this.marks, mid = top + H / 2;
    let want = 0; for (let i = 0; i + 1 < m.length; i++) want += clamp((mid - m[i]) / (m[i + 1] - m[i]), 0, 1);
    this.p += (want - this.p) * (still ? 1 : Math.min(1, dt * 9));
    const p = this.p, small = W < 900, scale = (small ? Math.min(r.height * 0.46 / 0.25, r.width * 0.9 / 0.19) : Math.min(r.height / 0.37, r.width / 0.30)) / 1000, spread = small ? 0.066 : 0.106;
    this.root.scale.setScalar(scale);
    // what the hand does: signs away, then holds still while it is read, then thanks
    const reading = p > 0.45 && p < 2.62;
    if (reading !== this.reading) { this.reading = reading; this.next = Math.min(this.next, now); }
    if (now > this.next && !still) {
      const name = p >= 2.62 ? "ILY" : reading ? "OPEN" : SIGNS[++this.k % SIGNS.length];
      if (name !== this.hand.name) this.hand.to(name, now, 0.7);
      this.next = now + (reading || p >= 2.62 ? 0.15 : 1.5);
    }
    if (still) { const name = p >= 2.62 ? "ILY" : "OPEN"; if (this.hand.name !== name) this.hand.jump(name); }
    const gone = p < 1.6 ? smooth(p, 0.5, 1.02) : 1 - smooth(p, 2.58, 3), line = THREE.MathUtils.lerp(0.215, -0.4, gone);
    this.root.position.set(this.x(r.left + r.width / 2), this.y(r.bottom + top) + ((small ? 0.066 : 0.165) - (small ? 0 : 0.062) * smooth(gone, 0.3, 1)) * scale, 0);
    const spin = Math.sin(now * 0.55) * 0.5 * smooth(p, 0.8, 1.2) * (1 - smooth(p, 2.4, 2.7)) * (still ? 0 : 1);
    this.hand.look.x += ((pointer.on ? clamp((pointer.x - (r.left + r.width / 2)) / W, -1, 1) * 0.5 : 0) - this.hand.look.x) * Math.min(1, dt * 5);
    this.hand.update(now, dt, still ? 0 : 1);
    this.hand.skin.userData.own.uGone.value = this.hand.sleeve.own.uGone.value = gone;
    this.hand.root.visible = gone < 0.999;
    this.hand.turn.rotation.y += spin; this.hand.sleeve.own.uYaw.value += spin;
    const apart = smooth(p, 1.5, 1.95) * (1 - smooth(p, 2.12, 2.5));
    this.dots.forEach((d, i) => {
      d.group.visible = i ? apart > 0.004 : gone > 0.01; if (!d.group.visible) return;
      d.show(line, i ? Math.min(1, apart * 3) : 1);
      d.bones.forEach((b, k) => {
        b.quaternion.copy(this.hand.bones[k].quaternion);
        if (i && k > 1 && apart > 0.01) { q.setFromAxisAngle(AX, Math.sin(now * 0.8 + k * 1.3 + i * 2.1) * 0.13 * apart); b.quaternion.multiply(q); }
      });
      const side = [0, -1, 1][i];
      d.group.position.set((side * spread - spread * (small ? 0.22 : 0.34)) * apart, (i ? -0.018 : 0.012) * apart, (i ? -0.05 : 0.02) * apart);
      d.group.rotation.set(0, this.hand.turn.rotation.y + side * 0.35 * apart, -side * 0.16 * apart);
      d.group.scale.setScalar(1 - (small ? 0.46 : 0.24) * apart);
    });
  }
}
const AX = new THREE.Vector3(1, 0, 0);
