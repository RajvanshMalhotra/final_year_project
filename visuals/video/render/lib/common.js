// Shared pieces for every shot: renderer, scene, floor + timeline ruler, lights,
// materials, label system, word timing, reveal columns. Everything is driven by t
// (seconds); nothing reads the real clock, so every render of a frame is identical.
import * as THREE from "../node_modules/three/build/three.module.js";

export { THREE };
export const clamp = (x, a = 0, b = 1) => Math.max(a, Math.min(b, x));
export const smooth = (x) => { x = clamp(x); return x * x * (3 - 2 * x); };
export const ramp = (t, t0, dur) => smooth((t - t0) / dur);

// Era colours along the timeline floor (one per era, as the style guide asks).
export const ERA = {
  crystal: { x: 0, color: 0xffb347 },
  watch: { x: 8, color: 0x5fd3c6 },
  transistor: { x: 24, color: 0xb48cff },
  chip: { x: 36, color: 0x7ddc6a },
  pll: { x: 50, color: 0x4fc3ff },
  gpu: { x: 66, color: 0x5b8cff },
  bench: { x: 82, color: 0xff9a3c },
};

export function makeWorld(canvas, w, h) {
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true, preserveDrawingBuffer: true });
  renderer.setPixelRatio(1);
  renderer.setSize(w, h, false);
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(40, w / h, 0.05, 400);

  // Lights: large soft key, broad fill, low ambient (product-photography look).
  scene.add(new THREE.HemisphereLight(0xe6f1ff, 0x3a3f46, 2.4));
  const key = new THREE.DirectionalLight(0xffffff, 3.4);
  key.position.set(20, 30, 18);
  key.castShadow = true;
  key.shadow.mapSize.set(2048, 2048);
  Object.assign(key.shadow.camera, { left: -60, right: 60, top: 30, bottom: -30, near: 1, far: 120 });
  scene.add(key, key.target);
  const fill = new THREE.DirectionalLight(0xbfd8ff, 1.6);
  fill.position.set(-25, 12, 20);
  scene.add(fill);

  // Floor: dark charcoal, slightly glossy, with a quiet tile grid.
  const floor = new THREE.Mesh(
    new THREE.PlaneGeometry(400, 80),
    new THREE.MeshStandardMaterial({ color: 0x2a2e33, roughness: 0.32, metalness: 0.35 })
  );
  floor.rotation.x = -Math.PI / 2;
  floor.position.x = 40;
  floor.receiveShadow = true;
  scene.add(floor);
  const grid = new THREE.GridHelper(400, 200, 0x3a4048, 0x343940);
  grid.position.set(40, 0.002, 0);
  scene.add(grid);

  // Timeline ruler: one glowing line per era, running toward the vanishing point.
  const eras = Object.values(ERA);
  eras.forEach((e, i) => {
    const x0 = i === 0 ? -20 : (eras[i - 1].x + e.x) / 2;
    const x1 = i === eras.length - 1 ? e.x + 30 : (e.x + eras[i + 1].x) / 2;
    const line = new THREE.Mesh(
      new THREE.BoxGeometry(x1 - x0, 0.02, 0.06),
      new THREE.MeshBasicMaterial({ color: e.color })
    );
    line.position.set((x0 + x1) / 2, 0.011, 2.2);
    scene.add(line);
    const tick = new THREE.Mesh(new THREE.BoxGeometry(0.06, 0.02, 0.5), new THREE.MeshBasicMaterial({ color: e.color }));
    tick.position.set(e.x, 0.011, 2.2);
    scene.add(tick);
  });

  return { renderer, scene, camera };
}

// Emissive LED strip under an object group (keeps the scene alive).
export function ledStrip(THREEns, length, color) {
  const m = new THREEns.Mesh(new THREEns.BoxGeometry(length, 0.03, 0.05), new THREEns.MeshBasicMaterial({ color }));
  return m;
}

// Reveal: an object rises in a glowing column with upward streaks.
export function revealColumn(scene, x, z, color, radius = 1) {
  const g = new THREE.Group();
  const col = new THREE.Mesh(
    new THREE.CylinderGeometry(radius, radius, 4, 32, 1, true),
    new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0, side: THREE.DoubleSide, depthWrite: false, blending: THREE.AdditiveBlending })
  );
  col.position.y = 2;
  g.add(col);
  const streaks = [];
  for (let i = 0; i < 14; i++) {
    const s = new THREE.Mesh(
      new THREE.BoxGeometry(0.02, 0.5, 0.02),
      new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0, depthWrite: false, blending: THREE.AdditiveBlending })
    );
    const a = (i / 14) * Math.PI * 2;
    s.userData = { a, r: radius * (0.6 + 0.4 * ((i * 37) % 10) / 10), phase: ((i * 53) % 100) / 100 };
    g.add(s);
    streaks.push(s);
  }
  g.position.set(x, 0, z);
  scene.add(g);
  // p: 0 → nothing, 0..1 → rising, then fades out
  return (p) => {
    const glow = p <= 0 || p >= 1.6 ? 0 : p < 1 ? 0.35 * Math.sin(p * Math.PI * 0.5) + 0.1 : 0.45 * (1 - (p - 1) / 0.6);
    col.material.opacity = Math.max(0, glow * 0.5);
    streaks.forEach((s) => {
      const u = (p * 1.4 + s.userData.phase) % 1;
      s.position.set(Math.cos(s.userData.a) * s.userData.r, 0.2 + u * 3.4, Math.sin(s.userData.a) * s.userData.r);
      s.material.opacity = glow > 0 ? (1 - u) * glow * 1.6 : 0;
    });
  };
}

// ---------------------------------------------------------------- word timing
// The scratch track has no word timestamps yet, so a word's time is estimated from its
// position inside its beat. After the real voiceover, these come from the transcript.
export function makeWordTimer(timeline) {
  const tok = (s) => s.toLowerCase().replace(/[^a-z0-9\- ]/g, " ").split(/\s+/).filter(Boolean);
  const beats = timeline.beats.map((b) => ({ ...b, words: tok(b.text) }));
  return {
    beats,
    wt(beat, word, occurrence = 1) {
      const b = beats[beat - 1];
      let n = 0;
      for (let i = 0; i < b.words.length; i++) {
        if (b.words[i] === word && ++n === occurrence) return b.start + (i / b.words.length) * (b.end - b.start);
      }
      throw new Error(`word "${word}" #${occurrence} not in beat ${beat}`);
    },
    sentenceAt(t) {
      for (const b of beats) {
        if (t < b.start - 0.2 || t > b.end + 0.3) continue;
        const sents = b.text.match(/[^.!?]+[.!?]+/g) || [b.text];
        let w0 = 0;
        const total = b.words.length;
        for (const s of sents) {
          const n = tok(s).length;
          const s0 = b.start + (w0 / total) * (b.end - b.start), s1 = b.start + ((w0 + n) / total) * (b.end - b.start);
          if (t >= s0 - 0.2 && t < s1 + 0.2) return s.trim();
          w0 += n;
        }
      }
      return "";
    },
  };
}

// ---------------------------------------------------------------- labels
// White text on a dark rounded plate, with a thin leader line to the part, fading in
// on its word. Anchored labels follow a 3D point; cards sit at a fixed screen place.
export function makeLabels(layer, camera, w, h) {
  const items = [];
  const v = new THREE.Vector3();
  return {
    add(text, anchor, t0, t1, opts = {}) {
      const el = document.createElement("div");
      el.className = "label" + (opts.cls ? " " + opts.cls : "") + (opts.right ? " right" : "");
      el.innerHTML = `<span class="plate">${text}</span><i class="leader"></i>`;
      layer.appendChild(el);
      items.push({ el, anchor, t0, t1, lift: opts.lift ?? 48, side: opts.side ?? 0 });
    },
    card(html, t0, t1, css) {
      const el = document.createElement("div");
      el.className = "card";
      el.innerHTML = html;
      Object.assign(el.style, css);
      layer.appendChild(el);
      items.push({ el, t0, t1, card: true });
    },
    update(t) {
      for (const it of items) {
        const a = clamp((t - it.t0) / 0.35) * (1 - clamp((t - it.t1) / 0.35));
        it.el.style.opacity = a;
        it.el.style.display = a <= 0.001 ? "none" : "";
        if (it.card || a <= 0.001) continue;
        v.set(...(typeof it.anchor === "function" ? it.anchor(t) : it.anchor)).project(camera);
        const x = (v.x * 0.5 + 0.5) * w, y = (-v.y * 0.5 + 0.5) * h;
        it.el.style.left = `${x + it.side}px`;
        it.el.style.top = `${y - it.lift}px`;
        it.el.querySelector(".leader").style.height = `${Math.max(0, it.lift - 22)}px`;
        it.el.style.display = v.z > 1 ? "none" : "";
      }
    },
  };
}
