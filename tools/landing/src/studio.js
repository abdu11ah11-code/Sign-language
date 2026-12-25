// Light for the hands: one large warm window at the upper right, a cool edge from behind on the
// left, and a small room to reflect. The page behind the canvas is the wall.
import * as THREE from "three";

// Wool keeps its colour the way a poster does; skin gets the gentler curve of film.
THREE.ShaderChunk.tonemapping_pars_fragment = THREE.ShaderChunk.tonemapping_pars_fragment.replace(
  "vec3 CustomToneMapping( vec3 color ) { return color; }", `
  vec3 CustomToneMapping(vec3 color) {
    #ifdef SKINFILM                                                    // film, measured from the pictures the skin was approved in
      const mat3 inset = mat3(vec3(0.856627153315983, 0.137318972929847, 0.11189821299995), vec3(0.0951212405381588, 0.761241990602591, 0.0767994186031903), vec3(0.0482516061458583, 0.101439036467562, 0.811302368396859));
      const mat3 outset = mat3(vec3(1.1271005818144368, -0.1413297634984383, -0.14132976349843826), vec3(-0.11060664309660323, 1.157823702216272, -0.11060664309660294), vec3(-0.016493938717834573, -0.016493938717834257, 1.2519364065950405));
      vec3 f = clamp((log2(max(inset * (LINEAR_SRGB_TO_LINEAR_REC2020 * (color * FILM_GAIN)), 1e-10)) + 12.47393) / 16.5, 0.0, 1.0);
      f = agxDefaultContrastApprox(clamp((f - FILM_PIVOT) * FILM_CONTRAST + FILM_PIVOT, 0.0, 1.0));
      f = clamp(LINEAR_REC2020_TO_LINEAR_SRGB * pow(max(outset * f, 0.0), vec3(2.2)), 0.0, 1.0);
      return clamp(mix(vec3(dot(f, vec3(0.2126, 0.7152, 0.0722))), f, FILM_SAT), 0.0, 1.0);
    #elif defined(FILM)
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
