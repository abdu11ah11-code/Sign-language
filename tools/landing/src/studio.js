// Light for the hands: one large warm window at the upper right, a cool edge from behind on the
// left, and a small room to reflect. The page behind the canvas is the wall.
import * as THREE from "three";

// Wool keeps its colour the way a poster does; skin gets the gentler curve of film.
THREE.ShaderChunk.tonemapping_pars_fragment = THREE.ShaderChunk.tonemapping_pars_fragment.replace(
  "vec3 CustomToneMapping( vec3 color ) { return color; }", `
  vec3 CustomToneMapping(vec3 color) {
    #ifdef FILM
      vec3 c = AgXToneMapping(color * FILM);
      float y = dot(c, vec3(0.2126, 0.7152, 0.0722));
      return pow(max(mix(vec3(y), c, 1.16), 0.0), vec3(1.06)) * 1.05;
    #else
      return NeutralToneMapping(color);
    #endif
  }`);

export function renderer(canvas, { alpha = true } = {}) {
  const r = new THREE.WebGLRenderer({ canvas, antialias: true, alpha, powerPreference: "high-performance" });
  r.debug.checkShaderErrors = false;
  r.toneMapping = THREE.CustomToneMapping;
  r.toneMappingExposure = 1;
  r.shadowMap.enabled = true;
  r.shadowMap.type = THREE.PCFShadowMap;
  if (alpha) r.setClearColor(0, 0);
  return r;
}

export function room(r, { wall = 0x4b4a47, floor = 0xf4e9da } = {}) {
  const s = new THREE.Scene();
  const panel = (w, h, pos, color, power) => {
    const m = new THREE.Mesh(new THREE.PlaneGeometry(w, h), new THREE.MeshBasicMaterial({ color: new THREE.Color(color).multiplyScalar(power), side: THREE.DoubleSide }));
    m.position.set(...pos); m.lookAt(0, 0, 0); s.add(m);
  };
  s.add(new THREE.Mesh(new THREE.SphereGeometry(8, 24, 16), new THREE.MeshBasicMaterial({ color: wall, side: THREE.BackSide })));
  panel(4, 5, [4.2, 3.2, 4.2], 0xfff4e6, 5.5);
  panel(3, 4, [-5, 1.5, 3], 0xeaf1ff, 1.9);
  panel(5, 2, [0, 6, -2], 0xffffff, 2.2);
  panel(2, 4, [-4, 2, -5], 0xeaf1ff, 2.6);
  panel(9, 9, [0, -4.5, 0], floor, 0.55);
  const pm = new THREE.PMREMGenerator(r), t = pm.fromScene(s, 0.02).texture;
  pm.dispose();
  return t;
}
