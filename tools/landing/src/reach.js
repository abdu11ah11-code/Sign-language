// A bar chart made of arms: each one stretches out of the left-hand column until its fingertip
// touches its value. Length from the column to the fingertip is the number, starting at zero.
import * as THREE from "three";
import { Act, PX } from "./stage.js";
import { Actor } from "./actor.js";
import { sleeveShape } from "./sleeve.js";
import { WOOL } from "./row.js";

const TONES = [[1.3, 0.3], [0.1, 0.5], [1.9, 0.1], [0.6, 0.5], [-0.2, 0.3], [0.95, 0.4]];

export class Reach extends Act {
  constructor(stage, kit, el, rows) {
    super(stage, el, { shade: 0x050a3c, dark: 0.55, wall: -0.05, light: [-0.9, 1.7, 2.3] });
    kit.shapes.POINT = { ...kit.shapes.Z, yaw: Math.PI }; kit.shade.POINT = kit.shade.Z;
    this.tip = kit.shapes.Z.box[3]; 
    this.rows = rows.map((li, i) => {
      const best = i === rows.length - 1, look = best ? { base: WOOL.yellow, trim: WOOL.coral, ink: WOOL.yellow, chunk: 0.5 } : { base: "#8c9af2", trim: "#8c9af2", ink: "#8c9af2", chunk: 0.5 };
      const a = new Actor(kit, sleeveShape(3.4, 72, 0.12), { look, melanin: TONES[i % 6][0], warmth: TONES[i % 6][1], seed: i * 2.3 });
      a.jump("POINT"); a.root.rotation.z = -Math.PI / 2; this.scene.add(a.root);
      return { a, li, value: +li.style.getPropertyValue("--v"), out: 0, speed: 0, best };
    });
  }
  place() {
    for (const r of this.rows) {
      const b = r.li.querySelector(".arm").getBoundingClientRect();
      r.size = b.height / 0.105 / PX; r.zero = this.x(b.left); r.wide = b.width / PX; r.y = this.y(b.top + scrollY + b.height / 2);
    }
  }
  update(now, dt, top) {
    const { still, H } = this.stage, first = this.rows[0].li.getBoundingClientRect(), last = this.rows.at(-1).li.getBoundingClientRect();
    if (!this.at && (first.top + last.bottom) / 2 < H * 1.02) this.at = now;
    this.rows.forEach((r, i) => {
      const want = this.at !== undefined && now > this.at + i * 0.13 ? 1 : 0, n = Math.max(1, Math.ceil(dt / 0.008)), h = dt / n;
      if (still) r.out = 1; else for (let k = 0; k < n; k++) { r.speed += ((want - r.out) * 46 - r.speed * 9.5) * h; r.out += r.speed * h; }
      const reach = r.value / 100 * r.wide * r.out;   // baseline to fingertip
      r.a.root.scale.setScalar(r.size);
      r.a.root.position.set(r.zero + reach - this.tip * r.size, r.y - 0.004 * r.size, 0);
      r.a.update(now, dt, still ? 0 : 0.35);
    });
  }
}
