"""3D visualization components and procedural shader scenes using vendored Three.js.

Includes:
1. Procedural GLSL Hero Planet (illustration) with cloud clearing raycast, Fresnel glow,
   3D starfield parallax, and orbiting satellite.
2. Real-data 3D relief visualizer for SAR backscatter and optical overlay.
3. 3D bars comparison chart for model vs baselines using results/metrics.json.

All script-bearing scenes MUST be mounted via st.components.v1.html (never st.markdown).
"""

import base64
import json
from pathlib import Path
from typing import Optional
import numpy as np

from cthru.paths import resolve_path


def get_three_js_bundle() -> str:
    """Read locally vendored Three.js library code."""
    p = resolve_path("src/cthru/web/three.min.js")
    if p.exists():
        return p.read_text(encoding="utf-8")
    return ""


def encode_array_b64(arr: np.ndarray) -> str:
    """Encode a 2D or 3D float32 numpy array to a raw base64 byte string."""
    return base64.b64encode(arr.astype(np.float32).tobytes()).decode("ascii")


def _safe_effects_js() -> str:
    return """
function getEffectsLevel() {
    let lvl = null;
    try { lvl = window.parent && window.parent.localStorage ? window.parent.localStorage.getItem('cthru_effects_level') : null; } catch (e) {}
    if (!lvl) {
        try { lvl = window.localStorage.getItem('cthru_effects_level'); } catch (e) {}
    }
    if (!lvl) {
        lvl = (window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches) ? 'off' : 'full';
    }
    return lvl;
}
"""


def render_planet_hero_3d(height_px: int = 440) -> str:
    """Render procedural 3D planet hero illustration with cloud clearing shader.

    Intended to be mounted exclusively via st.components.v1.html.
    """
    three_src = get_three_js_bundle()
    effects_helper = _safe_effects_js()
    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<style>
html, body {{
    margin: 0;
    padding: 0;
    width: 100%;
    height: {height_px}px;
    overflow: hidden;
    background: #05060F;
    font-family: Inter, -apple-system, BlinkMacSystemFont, sans-serif;
}}
#hero-planet-wrap {{
    position: relative;
    width: 100%;
    height: {height_px}px;
    border-radius: 14px;
    overflow: hidden;
    border: 1px solid rgba(124, 92, 255, 0.35);
    background: radial-gradient(circle at 50% 45%, #11183A 0%, #05060F 72%);
    box-sizing: border-box;
}}
#hero-planet-canvas {{
    width: 100%;
    height: 100%;
    display: block;
    cursor: grab;
}}
#hero-planet-canvas:active {{
    cursor: grabbing;
}}
#hero-planet-caption {{
    position: absolute;
    bottom: 12px;
    left: 16px;
    font-size: 0.78rem;
    color: #CBD5E1;
    pointer-events: none;
    background: rgba(5, 6, 15, 0.72);
    padding: 5px 12px;
    border-radius: 6px;
    border: 1px solid rgba(124, 92, 255, 0.3);
}}
#hero-planet-fallback {{
    display: none;
    position: absolute;
    inset: 0;
    align-items: center;
    justify-content: center;
    flex-direction: column;
    gap: 12px;
    background: radial-gradient(circle at center, #1B2144 0%, #05060F 70%);
    color: #CBD5E1;
    font-size: 0.85rem;
}}
</style>
</head>
<body>
<div id="hero-planet-wrap">
    <canvas id="hero-planet-canvas"></canvas>
    <div id="hero-planet-caption">
        Illustration, not satellite data. Drag to rotate &bull; Move your cursor to see through the clouds
    </div>
    <div id="hero-planet-fallback">
        <div style="width: 150px; height: 150px; border-radius: 50%; background: radial-gradient(circle at 35% 35%, #22D3EE 0%, #3B82F6 45%, #1E1B4B 100%); box-shadow: 0 0 36px rgba(34,211,238,0.45);"></div>
        <div>Illustration, not satellite data. (Static fallback)</div>
    </div>
</div>
<script>{three_src}</script>
<script>
(function() {{
    {effects_helper}
    const canvas = document.getElementById('hero-planet-canvas');
    const fallback = document.getElementById('hero-planet-fallback');
    const wrap = document.getElementById('hero-planet-wrap');

    function showFallback() {{
        if (fallback) fallback.style.display = 'flex';
        if (canvas) canvas.style.display = 'none';
    }}

    try {{
        if (!canvas || typeof THREE === 'undefined') {{
            showFallback();
            return;
        }}

        const effectsLevel = getEffectsLevel();
        if (effectsLevel === 'off') {{
            showFallback();
            return;
        }}

        const w = Math.max(wrap.clientWidth || window.innerWidth || 800, 200);
        const h = Math.max(wrap.clientHeight || {height_px}, 200);
        let currentDpr = effectsLevel === 'lite' ? 1.0 : Math.min(window.devicePixelRatio || 1, 2);

        const renderer = new THREE.WebGLRenderer({{
            canvas: canvas,
            alpha: true,
            antialias: (effectsLevel === 'full'),
            powerPreference: 'low-power',
            preserveDrawingBuffer: true
        }});
        renderer.setPixelRatio(currentDpr);
        renderer.setSize(w, h, false);

        const scene = new THREE.Scene();
        const camera = new THREE.PerspectiveCamera(42, w / h, 0.1, 1000);
        camera.position.z = 3.5;

        // 3D Starfield
        const starCount = effectsLevel === 'lite' ? 250 : 700;
        const starPos = new Float32Array(starCount * 3);
        for (let i = 0; i < starCount; i++) {{
            starPos[i * 3] = (Math.random() - 0.5) * 28;
            starPos[i * 3 + 1] = (Math.random() - 0.5) * 18;
            starPos[i * 3 + 2] = -4 - Math.random() * 14;
        }}
        const starGeom = new THREE.BufferGeometry();
        starGeom.setAttribute('position', new THREE.BufferAttribute(starPos, 3));
        const starMat = new THREE.PointsMaterial({{ color: 0xCBD5FF, size: 0.045, transparent: true, opacity: 0.8 }});
        const stars = new THREE.Points(starGeom, starMat);
        scene.add(stars);

        // Procedural GLSL Planet (ocean, land, ice)
        const segs = effectsLevel === 'lite' ? 28 : 56;
        const planetGeom = new THREE.SphereGeometry(1.0, segs, segs);
        const planetMat = new THREE.ShaderMaterial({{
            uniforms: {{
                uLightDir: {{ value: new THREE.Vector3(0.7, 0.45, 0.85).normalize() }}
            }},
            vertexShader: `
                varying vec3 vNormal;
                varying vec3 vPos;
                varying vec3 vWorldNormal;
                void main() {{
                    vNormal = normalize(normalMatrix * normal);
                    vWorldNormal = normalize((modelMatrix * vec4(normal, 0.0)).xyz);
                    vPos = position;
                    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
                }}
            `,
            fragmentShader: `
                uniform vec3 uLightDir;
                varying vec3 vNormal;
                varying vec3 vPos;
                varying vec3 vWorldNormal;
                float hash(vec3 p) {{
                    p = fract(p * 0.3183099 + 0.1);
                    p *= 17.0;
                    return fract(p.x * p.y * p.z * (p.x + p.y + p.z));
                }}
                float noise(vec3 x) {{
                    vec3 i = floor(x);
                    vec3 f = fract(x);
                    f = f * f * (3.0 - 2.0 * f);
                    return mix(
                        mix(mix(hash(i + vec3(0,0,0)), hash(i + vec3(1,0,0)), f.x),
                            mix(hash(i + vec3(0,1,0)), hash(i + vec3(1,1,0)), f.x), f.y),
                        mix(mix(hash(i + vec3(0,0,1)), hash(i + vec3(1,0,1)), f.x),
                            mix(hash(i + vec3(0,1,1)), hash(i + vec3(1,1,1)), f.x), f.y), f.z);
                }}
                float fbm(vec3 p) {{
                    float v = 0.0;
                    float a = 0.5;
                    for (int i = 0; i < 4; i++) {{
                        v += a * noise(p);
                        p *= 2.05;
                        a *= 0.5;
                    }}
                    return v;
                }}
                void main() {{
                    float n = fbm(vPos * 3.2);
                    float lat = abs(vPos.y);
                    vec3 deepOcean = vec3(0.05, 0.16, 0.38);
                    vec3 shallowOcean = vec3(0.08, 0.42, 0.62);
                    vec3 land = vec3(0.14, 0.48, 0.30);
                    vec3 highland = vec3(0.45, 0.42, 0.34);
                    vec3 ice = vec3(0.86, 0.92, 0.98);
                    vec3 col = mix(deepOcean, shallowOcean, smoothstep(0.32, 0.50, n));
                    col = mix(col, land, smoothstep(0.49, 0.54, n));
                    col = mix(col, highland, smoothstep(0.65, 0.78, n));
                    col = mix(col, ice, smoothstep(0.74, 0.88, lat + (n - 0.5) * 0.25));
                    float diff = max(dot(normalize(vNormal), uLightDir), 0.0);
                    float rim = pow(1.0 - max(dot(normalize(vNormal), vec3(0.0, 0.0, 1.0)), 0.0), 3.0);
                    vec3 lit = col * (0.25 + 0.95 * diff) + vec3(0.18, 0.65, 0.98) * rim * 0.55;
                    gl_FragColor = vec4(lit, 1.0);
                }}
            `
        }});
        const planet = new THREE.Mesh(planetGeom, planetMat);
        scene.add(planet);

        // Cloud sphere with cursor raycast clearing
        const cloudGeom = new THREE.SphereGeometry(1.035, segs, segs);
        const cloudUniforms = {{
            uClearPoint: {{ value: new THREE.Vector3(0.0, 0.0, 2.0) }},
            uClearActive: {{ value: 0.0 }},
            uTime: {{ value: 0.0 }}
        }};
        const cloudMat = new THREE.ShaderMaterial({{
            transparent: true,
            depthWrite: false,
            uniforms: cloudUniforms,
            vertexShader: `
                varying vec3 vPos;
                varying vec3 vWorldPos;
                varying vec3 vNormal;
                void main() {{
                    vPos = position;
                    vNormal = normalize(normalMatrix * normal);
                    vec4 wp = modelMatrix * vec4(position, 1.0);
                    vWorldPos = wp.xyz;
                    gl_Position = projectionMatrix * viewMatrix * wp;
                }}
            `,
            fragmentShader: `
                uniform vec3 uClearPoint;
                uniform float uClearActive;
                uniform float uTime;
                varying vec3 vPos;
                varying vec3 vWorldPos;
                varying vec3 vNormal;
                float hash(vec3 p) {{
                    p = fract(p * 0.3183099 + 0.1);
                    p *= 17.0;
                    return fract(p.x * p.y * p.z * (p.x + p.y + p.z));
                }}
                float noise(vec3 x) {{
                    vec3 i = floor(x);
                    vec3 f = fract(x);
                    f = f * f * (3.0 - 2.0 * f);
                    return mix(
                        mix(mix(hash(i + vec3(0,0,0)), hash(i + vec3(1,0,0)), f.x),
                            mix(hash(i + vec3(0,1,0)), hash(i + vec3(1,1,0)), f.x), f.y),
                        mix(mix(hash(i + vec3(0,0,1)), hash(i + vec3(1,0,1)), f.x),
                            mix(hash(i + vec3(0,1,1)), hash(i + vec3(1,1,1)), f.x), f.y), f.z);
                }}
                void main() {{
                    float c = noise(vPos * 4.5 + vec3(uTime * 0.04, 0.0, 0.0)) * 0.65
                            + noise(vPos * 9.0) * 0.35;
                    float alpha = smoothstep(0.46, 0.72, c) * 0.78;
                    float dist = distance(vWorldPos, uClearPoint);
                    float hole = mix(1.0, smoothstep(0.22, 0.55, dist), uClearActive);
                    alpha *= hole;
                    float diff = max(dot(normalize(vNormal), normalize(vec3(0.7, 0.45, 0.85))), 0.25);
                    gl_FragColor = vec4(vec3(0.95, 0.97, 1.0) * diff, alpha);
                }}
            `
        }});
        const clouds = new THREE.Mesh(cloudGeom, cloudMat);
        scene.add(clouds);

        // Fresnel Atmosphere Glow
        const atmoGeom = new THREE.SphereGeometry(1.12, segs, segs);
        const atmoMat = new THREE.ShaderMaterial({{
            transparent: true,
            side: THREE.BackSide,
            blending: THREE.AdditiveBlending,
            vertexShader: `
                varying vec3 vNormal;
                void main() {{
                    vNormal = normalize(normalMatrix * normal);
                    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
                }}
            `,
            fragmentShader: `
                varying vec3 vNormal;
                void main() {{
                    float intensity = pow(0.62 - dot(vNormal, vec3(0.0, 0.0, 1.0)), 3.0);
                    gl_FragColor = vec4(0.32, 0.76, 1.0, 1.0) * intensity * 0.85;
                }}
            `
        }});
        scene.add(new THREE.Mesh(atmoGeom, atmoMat));

        // Orbiting Satellite
        const satGroup = new THREE.Group();
        const satBody = new THREE.Mesh(new THREE.BoxGeometry(0.09, 0.045, 0.045), new THREE.MeshStandardMaterial({{ color: 0xFBBF24, emissive: 0x553300 }}));
        const satWing1 = new THREE.Mesh(new THREE.BoxGeometry(0.14, 0.008, 0.055), new THREE.MeshStandardMaterial({{ color: 0x22D3EE, emissive: 0x083344 }}));
        satWing1.position.x = 0.11;
        const satWing2 = satWing1.clone();
        satWing2.position.x = -0.11;
        satGroup.add(satBody, satWing1, satWing2);
        satGroup.position.set(1.42, 0, 0);
        const orbitRing = new THREE.Group();
        orbitRing.add(satGroup);
        orbitRing.rotation.x = 0.42;
        orbitRing.rotation.z = 0.24;
        scene.add(orbitRing);

        const dirLight = new THREE.DirectionalLight(0xFFFFFF, 2.0);
        dirLight.position.set(4, 3, 5);
        scene.add(dirLight);
        scene.add(new THREE.AmbientLight(0x6366F1, 1.1));

        const raycaster = new THREE.Raycaster();
        const pointer = new THREE.Vector2();
        let isDragging = false, prevX = 0, prevY = 0;

        canvas.addEventListener('mousedown', (e) => {{ isDragging = true; prevX = e.clientX; prevY = e.clientY; }});
        window.addEventListener('mouseup', () => {{ isDragging = false; }});
        canvas.addEventListener('mouseleave', () => {{ cloudUniforms.uClearActive.value = 0.0; }});
        canvas.addEventListener('mousemove', (e) => {{
            const rect = canvas.getBoundingClientRect();
            pointer.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
            pointer.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
            stars.rotation.y = pointer.x * 0.04;
            stars.rotation.x = pointer.y * 0.03;

            raycaster.setFromCamera(pointer, camera);
            const hits = raycaster.intersectObject(clouds);
            if (hits.length > 0) {{
                cloudUniforms.uClearPoint.value.copy(hits[0].point);
                cloudUniforms.uClearActive.value = 1.0;
            }} else {{
                cloudUniforms.uClearActive.value = 0.0;
            }}

            if (isDragging) {{
                const dx = e.clientX - prevX;
                const dy = e.clientY - prevY;
                planet.rotation.y += dx * 0.006;
                planet.rotation.x += dy * 0.006;
                clouds.rotation.y += dx * 0.0065;
                clouds.rotation.x += dy * 0.006;
                prevX = e.clientX;
                prevY = e.clientY;
            }}
        }});

        window.addEventListener('resize', () => {{
            const nw = Math.max(wrap.clientWidth || window.innerWidth || 800, 200);
            const nh = Math.max(wrap.clientHeight || {height_px}, 200);
            camera.aspect = nw / nh;
            camera.updateProjectionMatrix();
            renderer.setSize(nw, nh, false);
        }});

        let animId = null;
        let frameCount = 0;
        const perfStart = performance.now();
        let adaptiveChecked = false;

        function animate() {{
            animId = requestAnimationFrame(animate);
            frameCount++;
            cloudUniforms.uTime.value = (performance.now() - perfStart) * 0.001;

            if (!adaptiveChecked && performance.now() - perfStart > 2000) {{
                adaptiveChecked = true;
                const elapsedSec = (performance.now() - perfStart) / 1000.0;
                const currentFps = frameCount / elapsedSec;
                if (currentFps < 30 && currentDpr > 1.0) {{
                    currentDpr = 1.0;
                    renderer.setPixelRatio(1.0);
                    renderer.setSize(wrap.clientWidth || w, wrap.clientHeight || h, false);
                }}
            }}

            if (!isDragging) {{
                planet.rotation.y += 0.002;
                clouds.rotation.y += 0.0028;
            }}
            orbitRing.rotation.y += 0.01;
            renderer.render(scene, camera);
            if (frameCount === 1) {{
                canvas.setAttribute('data-rendered', 'true');
            }}
        }}
        renderer.render(scene, camera);
        canvas.setAttribute('data-rendered', 'true');
        animate();

        document.addEventListener('visibilitychange', () => {{
            if (document.hidden && animId) {{ cancelAnimationFrame(animId); animId = null; }}
            else if (!document.hidden && !animId) animate();
        }});

        window.addEventListener('beforeunload', () => {{
            if (animId) cancelAnimationFrame(animId);
            renderer.dispose();
        }});
    }} catch (err) {{
        console.error('Planet 3D error:', err);
        showFallback();
    }}
}})();
</script>
</body>
</html>"""


def render_relief_3d_component(
    sar_vv_norm: np.ndarray,
    optical_rgb: np.ndarray,
    cloudy_rgb: Optional[np.ndarray] = None,
    target_rgb: Optional[np.ndarray] = None,
    downsample_factor: int = 2,
    scene_id: str = "108",
    patch_id: str = "p13",
    checkpoint_name: str = "gen_only.pth",
    epochs: int = 3,
    height_px: int = 480,
) -> str:
    """Render real validation tile in 3D: height from SAR VV, color from optical textures.

    Intended to be mounted exclusively via st.components.v1.html.
    """
    three_src = get_three_js_bundle()
    effects_helper = _safe_effects_js()

    s_vv = sar_vv_norm[::downsample_factor, ::downsample_factor]
    s_opt = optical_rgb[::downsample_factor, ::downsample_factor, :]

    h, w = s_vv.shape
    h_b64 = encode_array_b64(s_vv)

    rgb_u8 = (np.clip(s_opt, 0.0, 1.0) * 255.0).astype(np.uint8)
    rgb_b64 = base64.b64encode(rgb_u8.tobytes()).decode("ascii")

    cloudy_b64 = ""
    if cloudy_rgb is not None:
        c_opt = cloudy_rgb[::downsample_factor, ::downsample_factor, :]
        c_u8 = (np.clip(c_opt, 0.0, 1.0) * 255.0).astype(np.uint8)
        cloudy_b64 = base64.b64encode(c_u8.tobytes()).decode("ascii")

    target_b64 = ""
    if target_rgb is not None:
        t_opt = target_rgb[::downsample_factor, ::downsample_factor, :]
        t_u8 = (np.clip(t_opt, 0.0, 1.0) * 255.0).astype(np.uint8)
        target_b64 = base64.b64encode(t_u8.tobytes()).decode("ascii")

    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<style>
html, body {{
    margin: 0;
    padding: 0;
    width: 100%;
    height: {height_px}px;
    overflow: hidden;
    background: #05060F;
    font-family: Inter, -apple-system, BlinkMacSystemFont, sans-serif;
}}
#relief-wrap {{
    position: relative;
    width: 100%;
    height: {height_px}px;
    border-radius: 12px;
    overflow: hidden;
    border: 1px solid rgba(124, 92, 255, 0.35);
    background: #05060F;
    box-sizing: border-box;
}}
#relief-3d-canvas {{
    width: 100%;
    height: 100%;
    display: block;
    cursor: grab;
}}
#relief-3d-canvas:active {{
    cursor: grabbing;
}}
</style>
</head>
<body>
<div id="relief-wrap">
    <canvas id="relief-3d-canvas"></canvas>
    <div style="position: absolute; top: 12px; left: 16px; background: rgba(5, 6, 15, 0.78); backdrop-filter: blur(8px); padding: 8px 14px; border-radius: 8px; border: 1px solid rgba(124, 92, 255, 0.35); font-size: 0.8rem; color: #E8ECF8;">
        <div style="font-weight: 700; color: #22D3EE;">Real SAR-Displaced 3D Surface</div>
        <div style="color: #9AA4C7; font-size: 0.74rem;">Scene: {scene_id} | Patch: {patch_id} | Checkpoint: {checkpoint_name} ({epochs} epochs)</div>
        <div style="color: #FBBF24; font-size: 0.72rem; margin-top: 4px;">SAR backscatter is used as relief for visualization only; it is not elevation. (Downsampled {downsample_factor}x)</div>
    </div>
    <div style="position: absolute; bottom: 12px; left: 16px; display: flex; align-items: center; gap: 8px; background: rgba(5, 6, 15, 0.78); padding: 6px 10px; border-radius: 8px; border: 1px solid rgba(124, 92, 255, 0.3); color: #CBD5E1; font-size: 0.74rem;">
        <label for="relief-exag">Exaggeration:</label>
        <input id="relief-exag" type="range" min="0.05" max="0.90" step="0.05" value="0.35" style="width: 90px;" />
    </div>
    <div style="position: absolute; bottom: 12px; right: 16px; display: flex; gap: 8px; background: rgba(5, 6, 15, 0.78); padding: 6px 10px; border-radius: 8px; border: 1px solid rgba(124, 92, 255, 0.35);">
        <button id="btn-tex-opt" style="background: rgba(124, 92, 255, 0.35); border: 1px solid #7C5CFF; color: #FFF; padding: 4px 10px; border-radius: 4px; font-size: 0.75rem; cursor: pointer;">Model Output</button>
        <button id="btn-tex-cloud" style="background: transparent; border: 1px solid rgba(255,255,255,0.25); color: #CBD5E1; padding: 4px 10px; border-radius: 4px; font-size: 0.75rem; cursor: pointer;">Cloudy Input</button>
        <button id="btn-tex-target" style="background: transparent; border: 1px solid rgba(255,255,255,0.25); color: #CBD5E1; padding: 4px 10px; border-radius: 4px; font-size: 0.75rem; cursor: pointer;">Ground Truth</button>
    </div>
    <div id="relief-fallback" style="display: none; position: absolute; inset: 0; align-items: center; justify-content: center; color: #9AA4C7; font-size: 0.85rem;">
        3D relief paused (Effects: Off or WebGL unavailable).
    </div>
</div>
<script>{three_src}</script>
<script>
(function() {{
    {effects_helper}
    const canvas = document.getElementById('relief-3d-canvas');
    const wrap = document.getElementById('relief-wrap');
    const fallback = document.getElementById('relief-fallback');
    try {{
        if (!canvas || typeof THREE === 'undefined') {{
            if (fallback) fallback.style.display = 'flex';
            return;
        }}

        const effectsLevel = getEffectsLevel();
        if (effectsLevel === 'off') {{
            canvas.style.display = 'none';
            if (fallback) fallback.style.display = 'flex';
            return;
        }}

        const gridW = {w};
        const gridH = {h};
        const hBytes = Uint8Array.from(atob("{h_b64}"), c => c.charCodeAt(0));
        const heights = new Float32Array(hBytes.buffer);

        function makeTexture(b64Str) {{
            if (!b64Str) return null;
            const raw = Uint8Array.from(atob(b64Str), c => c.charCodeAt(0));
            const texData = new Uint8Array(gridW * gridH * 4);
            for (let i = 0; i < gridW * gridH; i++) {{
                texData[i * 4] = raw[i * 3];
                texData[i * 4 + 1] = raw[i * 3 + 1];
                texData[i * 4 + 2] = raw[i * 3 + 2];
                texData[i * 4 + 3] = 255;
            }}
            const tex = new THREE.DataTexture(texData, gridW, gridH, THREE.RGBAFormat);
            tex.needsUpdate = true;
            return tex;
        }}

        const texModel = makeTexture("{rgb_b64}");
        const texCloudy = makeTexture("{cloudy_b64}") || texModel;
        const texTarget = makeTexture("{target_b64}") || texModel;

        const cw = Math.max(wrap.clientWidth || window.innerWidth || 800, 200);
        const ch = Math.max(wrap.clientHeight || {height_px}, 200);
        let currentDpr = effectsLevel === 'lite' ? 1.0 : Math.min(window.devicePixelRatio || 1, 2);

        const renderer = new THREE.WebGLRenderer({{
            canvas: canvas,
            antialias: (effectsLevel === 'full'),
            alpha: true,
            preserveDrawingBuffer: true
        }});
        renderer.setPixelRatio(currentDpr);
        renderer.setSize(cw, ch, false);

        const scene = new THREE.Scene();
        const camera = new THREE.PerspectiveCamera(45, cw / ch, 0.1, 100);
        camera.position.set(0, -2.35, 2.05);
        camera.lookAt(0, 0, 0);

        const step = effectsLevel === 'lite' ? 2 : 1;
        const segW = Math.max(1, Math.floor((gridW - 1) / step));
        const segH = Math.max(1, Math.floor((gridH - 1) / step));
        const geom = new THREE.PlaneGeometry(2.2, 2.2, segW, segH);

        function applyDisplacement(exag) {{
            const pos = geom.attributes.position;
            for (let r = 0; r <= segH; r++) {{
                const sr = Math.min(gridH - 1, r * step);
                for (let c = 0; c <= segW; c++) {{
                    const sc = Math.min(gridW - 1, c * step);
                    const vIdx = r * (segW + 1) + c;
                    pos.setZ(vIdx, (heights[sr * gridW + sc] || 0) * exag);
                }}
            }}
            pos.needsUpdate = true;
            geom.computeVertexNormals();
        }}
        applyDisplacement(0.35);

        const mat = new THREE.MeshStandardMaterial({{
            map: texModel,
            roughness: 0.78,
            metalness: 0.08,
            side: THREE.DoubleSide
        }});
        const mesh = new THREE.Mesh(geom, mat);
        scene.add(mesh);

        const dirLight = new THREE.DirectionalLight(0xFFFFFF, 1.85);
        dirLight.position.set(3, -4, 5);
        scene.add(dirLight);
        scene.add(new THREE.AmbientLight(0xFFFFFF, 0.7));

        let isDragging = false, prevX = 0, prevY = 0;
        canvas.addEventListener('mousedown', (e) => {{ isDragging = true; prevX = e.clientX; prevY = e.clientY; }});
        window.addEventListener('mouseup', () => {{ isDragging = false; }});
        window.addEventListener('mousemove', (e) => {{
            if (isDragging) {{
                mesh.rotation.z += (e.clientX - prevX) * 0.008;
                mesh.rotation.x += (e.clientY - prevY) * 0.008;
                prevX = e.clientX;
                prevY = e.clientY;
            }}
        }});

        const exagSlider = document.getElementById('relief-exag');
        if (exagSlider) {{
            exagSlider.addEventListener('input', (e) => {{
                applyDisplacement(parseFloat(e.target.value) || 0.35);
            }});
        }}

        document.getElementById('btn-tex-opt').onclick = () => {{ mat.map = texModel; mat.needsUpdate = true; }};
        document.getElementById('btn-tex-cloud').onclick = () => {{ mat.map = texCloudy; mat.needsUpdate = true; }};
        document.getElementById('btn-tex-target').onclick = () => {{ mat.map = texTarget; mat.needsUpdate = true; }};

        window.addEventListener('resize', () => {{
            const nw = Math.max(wrap.clientWidth || window.innerWidth || 800, 200);
            const nh = Math.max(wrap.clientHeight || {height_px}, 200);
            camera.aspect = nw / nh;
            camera.updateProjectionMatrix();
            renderer.setSize(nw, nh, false);
        }});

        let animId = null;
        let rFrameCount = 0;
        const rPerfStart = performance.now();
        let rAdaptiveChecked = false;

        function animate() {{
            animId = requestAnimationFrame(animate);
            rFrameCount++;
            if (!rAdaptiveChecked && performance.now() - rPerfStart > 2000) {{
                rAdaptiveChecked = true;
                const elapsedSec = (performance.now() - rPerfStart) / 1000.0;
                const curFps = rFrameCount / elapsedSec;
                if (curFps < 30 && currentDpr > 1.0) {{
                    currentDpr = 1.0;
                    renderer.setPixelRatio(1.0);
                    renderer.setSize(wrap.clientWidth || cw, wrap.clientHeight || ch, false);
                }}
            }}
            if (!isDragging) mesh.rotation.z += 0.0012;
            renderer.render(scene, camera);
            if (rFrameCount === 1) {{
                canvas.setAttribute('data-rendered', 'true');
            }}
        }}
        renderer.render(scene, camera);
        canvas.setAttribute('data-rendered', 'true');
        animate();

        document.addEventListener('visibilitychange', () => {{
            if (document.hidden && animId) {{ cancelAnimationFrame(animId); animId = null; }}
            else if (!document.hidden && !animId) animate();
        }});

        window.addEventListener('beforeunload', () => {{
            if (animId) cancelAnimationFrame(animId);
            renderer.dispose();
        }});
    }} catch (e) {{
        console.error('Relief 3D error:', e);
        if (fallback) fallback.style.display = 'flex';
    }}
}})();
</script>
</body>
</html>"""


def render_3d_bars_component(metrics_json_path: Path | str = "results/metrics.json", height_px: int = 280) -> str:
    """Render Three.js 3D comparison bar chart using strictly verified values from metrics.json."""
    p = resolve_path(metrics_json_path)
    if not p.exists():
        return '<div style="text-align: center; color: #9AA4C7; padding: 16px; border: 1px solid rgba(124,92,255,0.25); border-radius: 10px; background: rgba(11,16,38,0.6);">Pending: not yet evaluated (results/metrics.json missing)</div>'

    with open(p, "r", encoding="utf-8") as f:
        data = json.load(f)

    epochs = int(data.get("epochs", 1))
    if epochs < 10:
        return f'<div style="text-align: center; color: #FBBF24; padding: 16px; border: 1px solid rgba(251,191,36,0.3); border-radius: 10px; background: rgba(11,16,38,0.6);">Pending: full training not finished (Smoke test: {epochs} epochs)</div>'

    m_model = data["model"]
    m_cloudy = data["baseline_cloudy"]
    m_mean = data["baseline_mean"]

    three_src = get_three_js_bundle()
    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<style>
html, body {{
    margin: 0;
    padding: 0;
    width: 100%;
    height: {height_px}px;
    overflow: hidden;
    background: #05060F;
    font-family: Inter, -apple-system, BlinkMacSystemFont, sans-serif;
}}
</style>
</head>
<body>
<div id="bars-wrap" style="position: relative; width: 100%; height: {height_px}px; border-radius: 10px; overflow: hidden; border: 1px solid rgba(124, 92, 255, 0.3); background: #05060F; box-sizing: border-box;">
    <canvas id="bars-3d-canvas" style="width: 100%; height: 100%; display: block;"></canvas>
    <div style="position: absolute; top: 10px; left: 14px; font-size: 0.78rem; color: #E8ECF8;">
        3D Benchmark Comparison (Cloud PSNR dB)
    </div>
</div>
<script>{three_src}</script>
<script>
(function() {{
    try {{
        const canvas = document.getElementById('bars-3d-canvas');
        const wrap = document.getElementById('bars-wrap');
        if (!canvas || typeof THREE === 'undefined') return;

        const w = Math.max(wrap.clientWidth || window.innerWidth || 600, 200);
        const h = Math.max(wrap.clientHeight || {height_px}, 180);
        const renderer = new THREE.WebGLRenderer({{ canvas: canvas, alpha: true, antialias: true, preserveDrawingBuffer: true }});
        renderer.setSize(w, h, false);

        const scene = new THREE.Scene();
        const camera = new THREE.PerspectiveCamera(45, w / h, 0.1, 100);
        camera.position.set(0, 1.5, 4);
        camera.lookAt(0, 0.6, 0);

        const vModel = {m_model['psnr_cloud']:.2f};
        const vCloudy = {m_cloudy['psnr_cloud']:.2f};
        const vMean = {m_mean['psnr_cloud']:.2f};

        const geom = new THREE.BoxGeometry(0.45, 1, 0.45);
        function addBar(val, x, col) {{
            const bh = Math.max(0.1, val * 0.08);
            const mat = new THREE.MeshStandardMaterial({{ color: col, metalness: 0.2, roughness: 0.4 }});
            const bar = new THREE.Mesh(geom, mat);
            bar.scale.set(1, bh, 1);
            bar.position.set(x, bh / 2, 0);
            scene.add(bar);
        }}

        addBar(vModel, -0.7, 0x22D3EE);
        addBar(vCloudy, 0.0, 0x7C5CFF);
        addBar(vMean, 0.7, 0x9AA4C7);

        scene.add(new THREE.DirectionalLight(0xFFFFFF, 1.5));
        scene.add(new THREE.AmbientLight(0x4338CA, 1.0));

        renderer.render(scene, camera);
        canvas.setAttribute('data-rendered', 'true');
    }} catch (e) {{
        console.error('3D bars error:', e);
    }}
}})();
</script>
</body>
</html>"""
