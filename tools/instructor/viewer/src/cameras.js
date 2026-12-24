// The viewer's cameras. Each one is an orbit (turn, tilt, distance, centre, lens), so the learner
// can go on turning from wherever a preset put them, all the way round.
import { MathUtils, Vector3 } from "three";

const TAU = Math.PI * 2;

export class Cameras {
  constructor(camera) {
    this.camera = camera;
    this.now = { yaw: 0, pitch: 0, dist: 3, x: 0, y: 1.4, z: 0, fov: 22 };
    this.goal = { ...this.now };
    this.name = "front"; this.zoom = 1; this.free = false;
  }

  // everything the clips' hands reach, with the head and chest, must fit in the picture
  frame(clips) {
    const lo = new Vector3(-0.27, 1.16, -0.1), hi = new Vector3(0.27, 1.79, 0.25), sum = new Vector3(), p = new Vector3();
    let n = 0;
    for (const c of clips) for (const s of ["l", "r"]) {
      const use = c.used[s];
      if (!use) continue;
      for (let i = Math.max(c.on, use[0]); i <= Math.min(c.off, use[1]); i++) {
        p.fromArray(c.track[s], i * 3); sum.add(p); n++;
        lo.min(p.clone().subScalar(0.12)); hi.max(p.clone().addScalar(0.12));
      }
    }
    this.lo = lo; this.hi = hi;
    this.centre = n ? sum.divideScalar(n) : new Vector3(0, 1.35, 0.25);
  }

  preset(name, aspect, side = "r") {
    const { lo, hi } = this, fov = 22, t = Math.tan(MathUtils.degToRad(fov / 2));
    const y = (lo.y + hi.y) / 2, z = Math.max(0.06, (hi.z - 0.2) / 2), tall = (hi.y - lo.y) / 2;
    const wide = Math.max(-lo.x, hi.x), deep = Math.max(hi.z - z, z + 0.2), away = side === "r" ? -1 : 1;
    const dist = (half, near) => Math.max(tall / t, half / (t * aspect)) + near + 0.05;
    return {
      front: () => ({ yaw: 0, pitch: 0.02, dist: dist(wide, hi.z - z), x: 0, y, z, fov }),
      side: () => ({ yaw: away * Math.PI / 2, pitch: 0.02, dist: dist(deep + 0.04, wide), x: 0, y, z, fov }),
      // just behind the signer's own eyes, with the head left out of the picture
      eyes: () => {
        const at = new Vector3(0, 1.72, -0.16), to = this.centre, d = at.clone().sub(to);
        const dist = d.length();
        return { yaw: Math.atan2(d.x, d.z), pitch: Math.asin(d.y / dist), dist, x: to.x, y: to.y, z: to.z, fov: aspect < 1 ? 60 : 47 };
      },
      hands: () => ({ yaw: away * 0.22, pitch: 0.05, dist: 1.05, x: this.centre.x, y: this.centre.y, z: this.centre.z, fov: 22 }),
      face: () => ({ yaw: 0.12, pitch: 0, dist: 1.25, x: 0, y: 1.635, z: 0.03, fov: 17 }),
    }[name]();
  }

  go(name, aspect, side, jump = false) {
    const g = this.preset(name, aspect, side);
    // turn the short way round
    g.yaw += Math.round((this.now.yaw - g.yaw) / TAU) * TAU;
    this.goal = g; this.name = name; this.zoom = 1; this.free = false;
    if (jump) Object.assign(this.now, g);
  }

  turn(dx, dy) { this.free = true; this.goal.yaw -= dx; this.goal.pitch = MathUtils.clamp(this.goal.pitch + dy, -0.9, 1.35); }
  scale(k) { this.zoom = MathUtils.clamp(this.zoom * k, 0.35, 1.8); }

  // `follow` = where to look, for the hand camera
  update(dt, follow) {
    const k = 1 - Math.exp(-dt * 9), n = this.now, g = this.goal;
    if (this.name === "hands" && follow) { const f = 1 - Math.exp(-dt * 5); g.x += (follow.x - g.x) * f; g.y += (follow.y - g.y) * f; g.z += (follow.z - g.z) * f; g.dist = follow.size; }
    for (const c of ["yaw", "pitch", "x", "y", "z", "fov"]) n[c] += (g[c] - n[c]) * k;
    n.dist += (g.dist * this.zoom - n.dist) * k;
    const c = this.camera, cp = Math.cos(n.pitch);
    c.position.set(n.x + Math.sin(n.yaw) * cp * n.dist, n.y + Math.sin(n.pitch) * n.dist, n.z + Math.cos(n.yaw) * cp * n.dist);
    c.lookAt(n.x, n.y, n.z);
    if (Math.abs(c.fov - n.fov) > 1e-3) { c.fov = n.fov; c.updateProjectionMatrix(); }
    c.updateMatrixWorld();
  }

  // -1..1: does the camera see the signer from the front (1) or from behind (-1)?
  get facing() { return Math.cos(this.now.yaw); }
}
