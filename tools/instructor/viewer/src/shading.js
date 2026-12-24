// Materials for the instructor: skin, eyes, cloth and hair.
// Skin follows the usual real-time recipe: light bleeds a little past the shadow line (more
// in red), two layers of highlight, and thin parts such as ears and finger edges glow softly
// when lit from behind. Occlusion comes from a screen-space pass and only dims ambient light.
import * as THREE from "three";

export const shared = {
  tAO: { value: null }, uScreen: { value: new THREE.Vector2(1, 1) }, uAO: { value: 1 },
};

const PARS = /* glsl */`
  uniform sampler2D tAO; uniform vec2 uScreen; uniform float uAO;
  float screenAO() { return mix(1.0, texture2D(tAO, gl_FragCoord.xy / uScreen).r, uAO); }
`;

// More taps than the stock filter, so the soft edge has no visible grain.
const SOFT = (n) => /* glsl */`
  shadow = 0.0;
  for (int i = 0; i < ${n}; i++) shadow += texture(shadowMap, vec3(shadowCoord.xy + vogelDiskSample(i, ${n}, phi) * radius, shadowCoord.z));
  shadow /= ${n}.0;
`;
const shadowPars = (taps) => THREE.ShaderChunk.shadowmap_pars_fragment.replace(
  /shadow = \(\s*texture\( shadowMap[\s\S]*?\) \* 0\.2;/, SOFT(taps));

const OCCLUDE = (ao) => /* glsl */`
  float ambientOcclusion = screenAO() * ${ao};
  reflectedLight.indirectDiffuse *= computeMultiBounceOcclusion(ambientOcclusion, material.diffuseContribution);
  reflectedLight.indirectSpecular *= computeSpecularOcclusion(saturate(dot(geometryNormal, geometryViewDir)), ambientOcclusion, material.roughness);
`;

function patch(mat, key, edit, uniforms = {}, taps = 14) {
  mat.onBeforeCompile = (s) => {
    Object.assign(s.uniforms, shared, uniforms);
    s.fragmentShader = s.fragmentShader
      .replace("#include <shadowmap_pars_fragment>", () => shadowPars(taps))
      .replace("#include <common>", "#include <common>\n" + PARS);
    edit(s);
  };
  mat.customProgramCacheKey = () => key + taps;
  return mat;
}

export function skin({ map, normalMap, surface, tint = 1, beard = 0, taps }) {
  const m = new THREE.MeshPhysicalMaterial({ map, normalMap, roughness: 1, specularIntensity: 1, ior: 1.42, vertexColors: true });
  m.normalScale.set(1.15, 1.15);
  return patch(m, "skin", (s) => {
    s.fragmentShader = s.fragmentShader
      .replace("#include <common>", `#include <common>
        uniform sampler2D tSurface; uniform float uTint, uBeard;
        float skinThick, skinOpen; vec3 skinShade(float v) { return pow(vec3(v), vec3(0.62, 0.9, 1.0)); }`)
      .replace("#include <lights_physical_pars_fragment>", `#include <lights_physical_pars_fragment>
        void RE_Direct_Skin(const in IncidentLight l, const in vec3 p, const in vec3 n, const in vec3 v, const in vec3 cn, const in PhysicalMaterial m, inout ReflectedLight r) {
          float nl = dot(n, l.direction);
          vec3 wrap = vec3(0.30, 0.13, 0.07);
          vec3 soft = saturate((nl + wrap) / ((1.0 + wrap) * (1.0 + wrap)));
          r.directDiffuse += soft * l.color * BRDF_Lambert(m.diffuseContribution);
          PhysicalMaterial a = m, b = m;
          a.roughness = clamp(m.roughness * 0.78, 0.05, 1.0); b.roughness = clamp(m.roughness * 1.35, 0.05, 1.0);
          vec3 spec = 0.45 * BRDF_GGX(l.direction, v, n, a) + 0.55 * BRDF_GGX(l.direction, v, n, b);
          r.directSpecular += saturate(nl) * l.color * spec;
          float thin = exp(-skinThick * 9.0) * skinOpen;
          float back = saturate(0.35 - nl) * thin + 0.5 * thin * pow(saturate(dot(v, -normalize(l.direction + n * 0.35))), 3.0);
          r.directDiffuse += back * l.color * m.diffuseContribution * vec3(0.75, 0.18, 0.08) * RECIPROCAL_PI * 1.6;
        }
        #undef RE_Direct
        #define RE_Direct RE_Direct_Skin`)
      .replace("#include <lights_fragment_begin>", () => THREE.ShaderChunk.lights_fragment_begin
        .replace(/directLight\.color \*= \( directLight\.visible && receiveShadow \) \? (getShadow\([^;]*?\)) : 1\.0;/g,
          "directLight.color *= (directLight.visible && receiveShadow) ? skinShade($1) : vec3(1.0);"))
      .replace("#include <color_fragment>", `
        skinThick = vColor.g; skinOpen = smoothstep(0.35, 0.8, vColor.r);
        diffuseColor.rgb *= uTint;
        diffuseColor.rgb = mix(diffuseColor.rgb, diffuseColor.rgb * vec3(0.52, 0.56, 0.62), vColor.b * uBeard);
        diffuseColor.rgb = mix(diffuseColor.rgb, vec3(0.016, 0.012, 0.010), smoothstep(0.35, 0.95, vColor.a) * 0.96);`)
      .replace("#include <roughnessmap_fragment>", `
        vec3 surf = texture2D(tSurface, vMapUv).rgb;
        float roughnessFactor = clamp(surf.r * 0.86, 0.2, 1.0);
        roughnessFactor = mix(roughnessFactor, 0.85, vColor.a);`)
      .replace("#include <aomap_fragment>", OCCLUDE("mix(1.0, vColor.r, 0.85)") + `
        float bare = 1.0 - smoothstep(0.35, 0.95, vColor.a);
        reflectedLight.directSpecular *= bare; reflectedLight.indirectSpecular *= bare;`);
  }, { tSurface: { value: surface }, uTint: { value: tint }, uBeard: { value: beard } }, taps);
}

export function cloth({ color, normalMap, repeat, sheen = 0.35, taps }) {
  const m = new THREE.MeshPhysicalMaterial({
    color, normalMap, roughness: 0.92, specularIntensity: 0.5, side: THREE.DoubleSide,
    sheen, sheenRoughness: 0.55, sheenColor: new THREE.Color(color).lerp(new THREE.Color(1, 1, 1), 0.35),
  });
  if (normalMap) { normalMap.repeat.set(repeat, repeat); m.normalScale.set(0.5, 0.5); }
  return patch(m, "cloth", (s) => {
    s.fragmentShader = s.fragmentShader.replace("#include <aomap_fragment>", OCCLUDE("1.0") + "sheenSpecularIndirect *= ambientOcclusion;");
  }, {}, taps);
}

export function mouth({ map, taps }) {
  return patch(new THREE.MeshPhysicalMaterial({ map, roughness: 0.28, vertexColors: true }), "mouth", (s) => {
    s.fragmentShader = s.fragmentShader.replace("#include <color_fragment>", "diffuseColor.rgb *= mix(0.25, 1.0, vColor.r);")
      .replace("#include <aomap_fragment>", OCCLUDE("vColor.r") + "reflectedLight.directDiffuse *= mix(0.35, 1.0, vColor.r); reflectedLight.directSpecular *= vColor.r;");
  }, {}, taps);
}

// The white of the eye and the clear cornea are one surface: where the map is transparent
// only the reflection is kept, so the iris stays sharp under a bright catchlight.
export function eye({ map, taps }) {
  const m = new THREE.MeshPhysicalMaterial({ map, roughness: 0.06, ior: 1.38, vertexColors: true, transparent: true, premultipliedAlpha: true });
  return patch(m, "eye", (s) => {
    s.fragmentShader = s.fragmentShader
      .replace("#include <color_fragment>", "diffuseColor.rgb *= vec3(0.74, 0.78, 0.80) * mix(vec3(0.4, 0.26, 0.23), vec3(1.0), smoothstep(0.15, 0.85, vColor.r));")
      .replace("#include <aomap_fragment>", OCCLUDE("vColor.r") + "reflectedLight.directDiffuse *= mix(0.4, 1.0, vColor.r); float lid = smoothstep(0.1, 0.6, vColor.r); reflectedLight.directSpecular *= lid;")
      .replace("vec3 outgoingLight = totalDiffuse + totalSpecular + totalEmissiveRadiance;", "vec3 outgoingLight = totalDiffuse * diffuseColor.a + totalSpecular; diffuseColor.a = saturate(diffuseColor.a + dot(totalSpecular, vec3(0.33)));")
      .replace("#include <premultiplied_alpha_fragment>", "");
  }, {}, taps);
}

export function iris({ map, taps }) {
  return patch(new THREE.MeshPhysicalMaterial({ map, color: map ? 0xc39a78 : 0x000000, roughness: 0.6, specularIntensity: 0.2, vertexColors: true }), "iris" + !!map, (s) => {
    s.fragmentShader = s.fragmentShader.replace("#include <color_fragment>", "diffuseColor.rgb *= vec3(0.17, 0.125, 0.11) * mix(0.3, 1.0, vColor.r);")
      .replace("#include <aomap_fragment>", OCCLUDE("vColor.r"));
  }, {}, taps);
}

export function brow({ color, taps }) {
  return patch(new THREE.MeshPhysicalMaterial({ color, roughness: 0.7, specularIntensity: 0.25, side: THREE.DoubleSide, envMapIntensity: 0.4 }), "brow", (s) => {
    s.fragmentShader = s.fragmentShader.replace("#include <aomap_fragment>", OCCLUDE("1.0"));
  }, {}, taps);
}

// Head hair: every strand is a thin ribbon that turns to the camera. Two highlights run
// across the strands (Kajiya and Kay, Marschner), and light fades towards the roots.
export function hair({ strands, points, tex, color, keep }) {
  const g = new THREE.InstancedBufferGeometry(), idx = [], pos = [];
  for (let k = 0; k < points; k++) pos.push(-1, k, 0, 1, k, 0);
  for (let k = 0; k < points - 1; k++) idx.push(2 * k, 2 * k + 1, 2 * k + 3, 2 * k, 2 * k + 3, 2 * k + 2);
  g.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
  g.setIndex(idx);
  g.instanceCount = Math.round(strands * keep);
  g.boundingSphere = new THREE.Sphere(new THREE.Vector3(0, 0.08, 0), 0.25);
  const vert = (depth) => /* glsl */`
    uniform sampler2D tStrand; uniform float uWidth; uniform vec2 uScreen;
    varying vec3 vT, vN, vV; varying float vA, vS, vR;
    #include <common>
    #include <shadowmap_pars_vertex>
    vec3 at(int k) { return texelFetch(tStrand, ivec2(clamp(k, 0, ${points - 1}) + ${points} * (gl_InstanceID % 8), gl_InstanceID / 8), 0).xyz * 0.25; }
    void main() {
      int k = int(position.y);
      vec3 p = at(k), t = normalize(at(k + 1) - at(k - 1));
      vec3 transformedNormal = normalMatrix * normalize(p - vec3(0.0, 0.06, 0.0));
      vec4 worldPosition = modelMatrix * vec4(p, 1.0);
      vec4 mv = viewMatrix * worldPosition;
      vec3 vt = normalize((modelViewMatrix * vec4(t, 0.0)).xyz), v = normalize(-mv.xyz);
      vec3 side = normalize(cross(vt, ${depth ? "vec3(0.0, 0.0, 1.0)" : "v"}));
      float s = position.y / ${(points - 1).toFixed(1)};
      float w = uWidth * (1.0 - 0.75 * s * s);
      float px = ${depth ? "0.0004" : "-mv.z / (projectionMatrix[1][1] * uScreen.y * 0.5) * 1.15"};
      vA = clamp(w / px, 0.0, 1.0);
      mv.xyz += side * position.x * max(w, px) * 0.5;
      gl_Position = projectionMatrix * mv;
      vT = vt; vN = normalize(transformedNormal); vV = -mv.xyz; vS = s; vR = fract(sin(float(gl_InstanceID) * 12.9898) * 43758.5453);
      ${depth ? "" : "#include <shadowmap_vertex>"}
    }`;
  const uniforms = THREE.UniformsUtils.merge([THREE.UniformsLib.lights, {
    tStrand: { value: null }, uWidth: { value: 0.00021 / Math.sqrt(keep) }, uColor: { value: new THREE.Color(color) },
    uSky: { value: new THREE.Color(0.5, 0.5, 0.5) },
  }]);
  uniforms.tStrand.value = tex;
  Object.assign(uniforms, shared);
  const mat = new THREE.ShaderMaterial({
    uniforms, lights: true, alphaToCoverage: true, side: THREE.DoubleSide,
    vertexShader: vert(false),
    fragmentShader: /* glsl */`
      uniform vec3 uColor, uSky; varying vec3 vT, vN, vV; varying float vA, vS, vR;
      #include <common>
      ${PARS}
      #include <packing>
      #include <lights_pars_begin>
      ${shadowPars(8)}
      float lobe(float th, float shift, float w) { float x = (th - shift) / w; return exp(-x * x); }
      void main() {
        vec3 base = uColor * mix(0.75, 1.3, vR), sum = vec3(0.0);
        vec3 t = normalize(vT), n = normalize(vN), v = normalize(vV);
        float tv = dot(t, v), sv = sqrt(max(0.0, 1.0 - tv * tv)), root = mix(0.35, 1.0, smoothstep(0.0, 0.5, vS));
        #if NUM_SPOT_LIGHTS > 0
        IncidentLight L; SpotLight sp; float sh;
        #pragma unroll_loop_start
        for (int i = 0; i < NUM_SPOT_LIGHTS; i++) {
          sp = spotLights[i]; getSpotLightInfo(sp, -vV, L); sh = 1.0;
          #if defined(USE_SHADOWMAP) && (UNROLLED_LOOP_INDEX < NUM_SPOT_LIGHT_SHADOWS)
          sh = getShadow(spotShadowMap[i], spotLightShadows[i].shadowMapSize, 1.0, spotLightShadows[i].shadowBias - 0.0015, spotLightShadows[i].shadowRadius, vSpotLightCoord[i]);
          #endif
          {
            float tl = dot(t, L.direction), sl = sqrt(max(0.0, 1.0 - tl * tl));
            float th = asin(clamp(tl, -1.0, 1.0)) + asin(clamp(tv, -1.0, 1.0));
            float wrap = saturate((dot(n, L.direction) + 0.35) / 1.35);
            vec3 d = base * sl * wrap * 0.55;
            vec3 r = vec3(0.030) * lobe(th, -0.13 + 0.08 * (vR - 0.5), 0.16) + base * 1.4 * lobe(th, 0.2 + 0.1 * (vR - 0.5), 0.3);
            sum += L.color * sh * root * (d + r * wrap) * 0.42;
          }
        }
        #pragma unroll_loop_end
        #endif
        sum += uSky * base * root * screenAO() * (0.55 + 0.45 * n.y);
        // Far away a hair is thinner than a pixel: fewer hairs are drawn, never fainter ones,
        // which keeps the edge of the head steady while the camera moves.
        if (fract(vR * 7.31) > vA * 2.2 || vS > 0.8 + 0.2 * vR) discard;
        gl_FragColor = vec4(sum, 1.0);
        #include <tonemapping_fragment>
        #include <colorspace_fragment>
      }`,
  });
  const mesh = new THREE.Mesh(g, mat);
  mesh.customDepthMaterial = new THREE.ShaderMaterial({
    uniforms: { tStrand: { value: tex }, uWidth: { value: 0.0004 }, uScreen: { value: new THREE.Vector2(1, 1) } },
    vertexShader: vert(true).replace("#include <shadowmap_pars_vertex>", ""), side: THREE.DoubleSide,
    fragmentShader: "void main() { gl_FragColor = vec4(1.0); }",
  });
  mesh.castShadow = mesh.receiveShadow = true;
  return mesh;
}
