// A bench for judging the character: look.html#view=face&face=mouthSmileLeft:1&pose=...
import * as THREE from "three";
import { Avatar } from "./avatar.js";
import { Stage } from "./stage.js";
const o = Object.fromEntries(new URLSearchParams(location.hash.slice(1)));
const VIEW = { body: [0, 1.28, 3.0, 0, 1.24, 24], face: [0.12, 1.64, 0.95, 0, 1.63, 20], side: [2.6, 1.4, 1.0, 0, 1.3, 20], back: [0.6, 1.6, -2.6, 0, 1.4, 20], hand: [0.75, 1.1, 0.75, 0.53, 1.0, 20], front: [0, 1.63, 1.2, 0, 1.63, 18], eyes: [0.05, 1.66, 0.5, 0, 1.655, 15] };
(async () => {
  const c = document.getElementById("c"), st = new Stage(c, { quality: o.q || "high" }), a = new Avatar();
  await a.load((f) => "/app/static/" + f, { maxTexture: +(o.tex || 4096), hair: +(o.hair || 1) });
  st.scene.add(a.group);
  st.hidden.push(a.hair, ...a.meshes.filter((m) => ["brows", "lashes"].includes(m.name)));
  const v = VIEW[o.view || "body"];
  st.camera.position.set(v[0], v[1], v[2]); st.camera.fov = v[5];
  st.camera.lookAt(v[0] > 0.7 && o.view === "hand" ? 0.53 : 0, v[4], 0);
  st.resize(innerWidth, innerHeight, 1);
  const w = {}; (o.face || "").split(",").filter(Boolean).forEach((s) => { const [k, x] = s.split(":"); w[k] = +x; });
  a.face(w);
  if (o.pose) for (const s of o.pose.split(";")) { const [b, x, y, z, d] = s.split(","); a.bones[b].quaternion.setFromAxisAngle(new THREE.Vector3(+x, +y, +z).normalize(), +d * Math.PI / 180); }
  if (o.exp) st.renderer.toneMappingExposure = +o.exp;
  const n = 30; let t0 = 0;
  for (let i = 0; i < n + 3; i++) { if (i === 3) t0 = performance.now(); st.render(); await new Promise(requestAnimationFrame); }
  console.log("LOG ready", ((performance.now() - t0) / n).toFixed(1), "ms a frame", st.renderer.info.render.triangles, "triangles");
})();
