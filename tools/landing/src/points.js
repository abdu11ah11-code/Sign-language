// What the app keeps of a hand: 21 points and the lines between them.
import * as THREE from "three";

const cast = new THREE.MeshDepthMaterial();
const bead = new THREE.SphereGeometry(1, 20, 14), stick = new THREE.CylinderGeometry(1, 1, 1, 10, 1, true).translate(0, 0.5, 0), UP = new THREE.Vector3(0, 1, 0);

export class PointHand {
  constructor(kit, color, line = color) {
    const { bones: names, parent, tips } = kit.info, at = (n) => names.indexOf(n), V = (a) => new THREE.Vector3(...a);
    this.root = new THREE.Group();
    this.bead = new THREE.MeshStandardMaterial({ color, roughness: 0.32 }); this.line = new THREE.MeshStandardMaterial({ color: line, roughness: 0.5 });
    this.bones = kit.rest.map((r, i) => { const b = new THREE.Object3D(); b.position.copy(r); if (parent[i] >= 0) b.position.sub(kit.rest[parent[i]]); return b; });
    this.bones.forEach((b, i) => (parent[i] >= 0 ? this.bones[parent[i]] : this.root).add(b));
    this.parts = [];
    const dot = (bone, p, size) => { const m = new THREE.Mesh(bead, this.bead); m.position.copy(p); m.castShadow = true; m.customDepthMaterial = cast; this.bones[bone].add(m); this.parts.push({ m, size, high: kit.rest[bone].y + p.y }); };
    const link = (bone, a, b) => {
      const m = new THREE.Mesh(stick, this.line), d = b.clone().sub(a); m.position.copy(a); m.quaternion.setFromUnitVectors(UP, d.clone().normalize());
      m.castShadow = true; m.customDepthMaterial = cast; this.bones[bone].add(m); this.parts.push({ m, size: 0.00115, long: d.length(), high: kit.rest[bone].y + (a.y + b.y) / 2 });
    };
    const zero = new THREE.Vector3(), hand = at("hand");
    dot(hand, zero, 0.0056);
    let last;
    for (const f of ["thumb", "index", "middle", "ring", "pinky"]) {
      const j = [1, 2, 3].map((k) => at(`${f}_0${k}`)), root = kit.rest[j[0]].clone().sub(kit.rest[hand]);
      if (f === "thumb" || f === "index" || f === "pinky") link(hand, zero, root);
      if (last && f !== "index") link(hand, last, root);
      if (f !== "thumb") last = root;
      j.forEach((b, k) => { dot(b, zero, 0.0042); link(b, zero, (k < 2 ? kit.rest[j[k + 1]] : V(tips[f])).clone().sub(kit.rest[b])); });
      dot(j[2], V(tips[f]).sub(kit.rest[j[2]]).multiplyScalar(0.93), 0.0042);
    }
  }
  // Shown from the fingertips down to `line` (height in the hand's own space).
  show(line, scale = 1) {
    for (const p of this.parts) {
      const k = THREE.MathUtils.smoothstep(p.high, line - 0.012, line + 0.02) * scale;
      p.m.visible = k > 0.002; const s = p.size * k; p.m.scale.set(s, p.long ?? s, s);
    }
  }
}
