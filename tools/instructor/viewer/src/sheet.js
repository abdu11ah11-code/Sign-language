// Contact sheet: a clip at several moments, with the signer's independently tracked points
// drawn as a stick figure above each picture. sheet.html#clip=BOOK&cols=8&view=front
import { Avatar } from "./avatar.js";
import { Clip } from "./motion.js";
import { Stage } from "./stage.js";
import { Vector3 } from "three";
const o = Object.fromEntries(new URLSearchParams(location.hash.slice(1)));
const CAM = { front: [0, 1.42, 2.6, 0, 1.36, 0, 20], side: [-2.4, 1.45, 0.9, 0, 1.36, 0.05, 20], left: [2.4, 1.45, 0.9, 0, 1.36, 0.05, 20], close: [0, 1.45, 1.7, 0, 1.42, 0, 20], own: [0, 1.95, -0.75, 0, 1.3, 0.35, 52] };
const HAND = [[0, 1, 2, 3, 4], [0, 5, 6, 7, 8], [5, 9, 10, 11, 12], [9, 13, 14, 15, 16], [13, 17, 18, 19, 20], [0, 17]];
(async () => {
  const cols = +(o.cols || 8), S = +(o.size || 230), views = (o.view || "front").split(",");
  const names = o.clip.split(","), out = document.getElementById("o"), g = out.getContext("2d");
  const st = new Stage(document.getElementById("c"), { quality: o.q || "low" }), a = new Avatar();
  await a.load((f) => "/app/static/" + f, { maxTexture: 1024, hair: 0.6 });
  st.scene.add(a.group);
  st.hidden.push(a.hair, ...a.meshes.filter((m) => ["brows", "lashes"].includes(m.name)));
  st.resize(S, S, 1);
  const rows = 1 + views.length;
  out.width = cols * S; out.height = names.length * rows * S;
  g.fillStyle = "#fff"; g.fillRect(0, 0, out.width, out.height);
  for (let k = 0; k < names.length; k++) {
    const d = await (await fetch(`/clips/${names[k]}.json`)).json(), c = new Clip(d), pose = { q: new Float32Array(c.B * 4), w: new Float32Array(c.faces.length) };
    const from = +(o.a ?? d.on ?? 0), to = +(o.b ?? d.off ?? c.n - 1);
    for (let i = 0; i < cols; i++) {
      const f = Math.round(from + (to - from) * (cols > 1 ? i / (cols - 1) : 0));
      a.apply(c, c.sample(f, pose), 0, 0);
      const y0 = k * rows * S;
      stick(d.ref && d.ref[f], i * S, y0, S);
      g.fillStyle = "#a33"; g.font = "13px sans-serif"; g.fillText(`${names[k]} ${f}`, i * S + 5, y0 + 15);
      views.forEach((v, r) => {
        const [x, y, z, tx, ty, tz, fov] = CAM[v];
        st.camera.position.set(x, y, z); st.camera.fov = fov; st.camera.lookAt(new Vector3(tx, ty, tz)); st.camera.updateProjectionMatrix();
        for (let n = 0; n < 2; n++) st.render();
        g.drawImage(st.renderer.domElement, i * S, y0 + (r + 1) * S, S, S);
      });
    }
  }
  console.log("LOG sheet ready");
  function stick(p, x, y, s) {
    if (!p) return;
    const at = (q) => [x + s / 2 + (q[0] - p.mid[0]) * p.k * s, y + s * 0.42 + (q[1] - p.mid[1]) * p.k * s];
    const line = (pts, col, w = 1.6) => { g.strokeStyle = col; g.lineWidth = w; g.beginPath(); let on = false; pts.forEach((q) => { if (!q) { on = false; return; } const [u, v] = at(q); on ? g.lineTo(u, v) : g.moveTo(u, v); on = true; }); g.stroke(); };
    g.save(); g.beginPath(); g.rect(x, y, s, s); g.clip();
    line(p.face, "#888", 1); line(p.arms, "#bbb", 2);
    for (const [h, col] of [[p.l, "#1a6"], [p.r, "#25c"]]) if (h) HAND.forEach((c, i) => line(c.map((j) => h[j]), i === 0 ? "#d50" : col));
    g.restore();
  }
})();
