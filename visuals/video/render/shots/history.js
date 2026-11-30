// The walk through history (beats 2–6, 13): quartz crystal (1880), quartz watch,
// transistor (1947), first microprocessor (1971), phase-locked loop.
// Sources: Wikipedia "Piezoelectricity"; Seiko Museum (32,768 Hz); Computer History
// Museum (Dec 1947); Guinness (Intel 4004: 2,300 transistors, 740 kHz).
export function build({ THREE, scene, labels, wt, beats, ERA, revealColumn, ramp, smooth, clamp }) {
  const b = (n) => beats[n - 1];
  const metal = new THREE.MeshStandardMaterial({ color: 0xb9c0c8, roughness: 0.25, metalness: 0.9 });
  const shadowed = (g) => { g.traverse((o) => { if (o.isMesh) o.castShadow = true; }); return g; };

  // ---------- quartz crystal between two metal plates (x = 0)
  const CX = ERA.crystal.x;
  const crystal = new THREE.Mesh(
    new THREE.BoxGeometry(0.8, 1.3, 0.5),
    new THREE.MeshStandardMaterial({ color: 0xf6e9ff, roughness: 0.08, metalness: 0.0, transparent: true, opacity: 0.62, emissive: 0x3a2a55, emissiveIntensity: 0.35 })
  );
  const base0 = crystal.geometry.attributes.position.array.slice();
  crystal.position.set(CX, 0.85, 0);
  const plateTop = new THREE.Mesh(new THREE.BoxGeometry(1.3, 0.1, 0.8), metal);
  const plateBot = new THREE.Mesh(new THREE.BoxGeometry(1.3, 0.1, 0.8), metal);
  plateBot.position.set(CX, 0.15, 0);
  scene.add(shadowed(new THREE.Group().add(crystal, plateTop, plateBot)));
  const colC = revealColumn(scene, CX, 0, ERA.crystal.color, 1.1);
  const shear = (s) => {                                   // bend: top slides one way, bottom the other
    const a = crystal.geometry.attributes.position;
    for (let i = 0; i < a.count; i++) {
      const y = base0[i * 3 + 1];
      a.array[i * 3] = base0[i * 3] + s * y;
    }
    a.needsUpdate = true;
  };

  // ---------- the wave the crystal makes (beat 4), drawn between crystal and watch
  const N = 400, wavePts = new Float32Array(N * 3);
  const waveGeo = new THREE.BufferGeometry();
  waveGeo.setAttribute("position", new THREE.BufferAttribute(wavePts, 3));
  const wave = new THREE.Line(waveGeo, new THREE.LineBasicMaterial({ color: ERA.crystal.color }));
  scene.add(wave);

  // ---------- quartz watch (x = 8)
  const WX = ERA.watch.x;
  const watch = new THREE.Group();
  const caseM = new THREE.Mesh(new THREE.CylinderGeometry(0.75, 0.75, 0.22, 48), metal);
  caseM.rotation.x = Math.PI / 2;
  const face = new THREE.Mesh(new THREE.CylinderGeometry(0.66, 0.66, 0.02, 48), new THREE.MeshStandardMaterial({ color: 0xf4f2ec, roughness: 0.6 }));
  face.rotation.x = Math.PI / 2;
  face.position.z = 0.12;
  const hand = new THREE.Mesh(new THREE.BoxGeometry(0.03, 0.5, 0.01), new THREE.MeshStandardMaterial({ color: 0x222222 }));
  hand.geometry.translate(0, 0.25, 0);
  hand.position.z = 0.14;
  const band = new THREE.Mesh(new THREE.BoxGeometry(0.6, 2.6, 0.06), new THREE.MeshStandardMaterial({ color: 0x3a3127, roughness: 0.8 }));
  band.position.z = -0.12;
  watch.add(band, caseM, face, hand);
  const fork = new THREE.Group();                         // the tiny tuning-fork crystal, exploded out of the watch
  [-0.06, 0.06].forEach((fx) => { const prong = new THREE.Mesh(new THREE.BoxGeometry(0.05, 0.36, 0.03), crystal.material); prong.position.set(fx, 0.18, 0); fork.add(prong); });
  const forkBase = new THREE.Mesh(new THREE.BoxGeometry(0.17, 0.08, 0.03), crystal.material);
  fork.add(forkBase);
  scene.add(shadowed(watch), fork);
  const colW = revealColumn(scene, WX, 0, ERA.watch.color, 1.1);

  // ---------- transistor, 1947 (x = 24)
  const TX = ERA.transistor.x;
  const tr = new THREE.Group();
  const trBody = new THREE.Mesh(new THREE.CylinderGeometry(0.28, 0.28, 0.5, 32), new THREE.MeshStandardMaterial({ color: 0x272a30, roughness: 0.4, metalness: 0.3 }));
  trBody.position.y = 0.75;
  tr.add(trBody);
  [-0.12, 0, 0.12].forEach((lx) => { const leg = new THREE.Mesh(new THREE.CylinderGeometry(0.015, 0.015, 0.5, 8), metal); leg.position.set(lx, 0.25, 0); tr.add(leg); });
  tr.position.x = TX;
  scene.add(shadowed(tr));
  const colT = revealColumn(scene, TX, 0, ERA.transistor.color, 0.8);

  // ---------- first microprocessor, 1971 (x = 36)
  const MX = ERA.chip.x;
  const chip = new THREE.Group();
  const pkg = new THREE.Mesh(new THREE.BoxGeometry(1.3, 0.16, 0.55), new THREE.MeshStandardMaterial({ color: 0x1b1c20, roughness: 0.5 }));
  pkg.position.y = 0.25;
  chip.add(pkg);
  for (let i = 0; i < 8; i++) for (const s of [-1, 1]) {
    const pin = new THREE.Mesh(new THREE.BoxGeometry(0.05, 0.22, 0.03), metal);
    pin.position.set(-0.56 + i * 0.16, 0.12, s * 0.29);
    chip.add(pin);
  }
  chip.position.x = MX;
  scene.add(shadowed(chip));
  const colM = revealColumn(scene, MX, 0, ERA.chip.color, 1);

  // ---------- phase-locked loop (x = 50): slow crystal wave in, fast clock out
  const PX = ERA.pll.x;
  const pllBox = new THREE.Mesh(new THREE.BoxGeometry(0.9, 0.6, 0.5), new THREE.MeshStandardMaterial({ color: 0x2f3440, roughness: 0.4, metalness: 0.4 }));
  pllBox.position.set(PX, 0.3, 0);
  scene.add(shadowed(new THREE.Group().add(pllBox)));
  const mkLine = (color) => { const g = new THREE.BufferGeometry(); g.setAttribute("position", new THREE.BufferAttribute(new Float32Array(1200 * 3), 3)); const l = new THREE.Line(g, new THREE.LineBasicMaterial({ color })); scene.add(l); return g; };
  const slowG = mkLine(ERA.crystal.color), fastG = mkLine(ERA.pll.color);
  const colP = revealColumn(scene, PX, 0, ERA.pll.color, 1);

  // ---------- year markers on the timeline (beats 2 and 13)
  const marks = [["1880", ERA.crystal.x], ["quartz watch", ERA.watch.x], ["1947", ERA.transistor.x], ["1971", ERA.chip.x], ["the clock", ERA.pll.x], ["today", ERA.gpu.x]];
  for (const [s, x] of marks) {
    labels.add(s, [x, 0.05, 2.2], b(2).start + 0.4, b(2).end + 0.6, { lift: 34, cls: "year" });
    labels.add(s, [x, 0.05, 2.2], b(13).start + 0.3, b(13).end + 2, { lift: 34, cls: "year" });
  }

  // ---------- labels on their words
  labels.add("1880 · Jacques &amp; Pierre Curie", [CX, 1.6, 0], wt(3, "1880"), b(3).end + 0.2, { lift: 60 });
  labels.add("squeeze → electricity", [CX + 0.5, 1.1, 0.25], wt(3, "squeezed"), wt(3, "give"), { lift: 40, side: 80 });
  labels.add("electricity → it bends", [CX + 0.5, 1.1, 0.25], wt(3, "give"), wt(3, "piezoelectric"), { lift: 40, side: 80 });
  labels.add("the piezoelectric effect", [CX + 0.5, 1.1, 0.25], wt(3, "piezoelectric") - 0.2, b(3).end + 0.4, { lift: 40, side: 80 });
  labels.add("rings like a tuning fork", [WX - 4, 1.4, 0], wt(4, "ring"), wt(4, "thirty-two") - 0.2, { lift: 50 });
  labels.add("32,768 rings per second", [WX, 1.9, 0], wt(4, "thirty-two"), b(4).end + 0.3, { lift: 40 });
  labels.add("count the rings → a clock", [WX - 3.2, 1.75, 0], wt(4, "count"), b(4).end + 0.3, { lift: 40 });
  labels.add("transistor · 1947", [TX, 1.15, 0], wt(5, "1947"), wt(5, "1971") + 0.6, { lift: 50 });
  labels.add("a switch flipped by electricity", [TX, 1.15, 0], wt(5, "switch"), wt(5, "1971") + 0.6, { lift: 88 });
  labels.add("first microprocessor · 1971", [MX, 0.45, 0], wt(5, "1971"), b(5).end + 0.3, { lift: 60 });
  labels.add("~2,300 switches · 740,000 beats/s", [MX, 0.45, 0], wt(5, "two"), b(5).end + 0.3, { lift: 110 });
  labels.add("crystal: steady, slow", [PX - 2.2, 1.9, 0], wt(6, "crystal"), b(6).end + 0.3, { lift: 34 });
  labels.add("phase-locked loop ×", [PX, 0.6, 0], wt(6, "phase-locked"), b(6).end + 0.3, { lift: 52 });
  labels.add("the clock: billions of beats a second", [PX + 2.1, 1.05, 0], wt(6, "clock"), b(6).end + 0.3, { lift: 40 });

  const tSq = wt(3, "squeezed"), tBend = wt(3, "bends"), tWave = b(4).start, tFork = wt(4, "watch");
  const tTr = wt(5, "transistor"), tChip = wt(5, "1971"), tPll = b(6).start, tFast = wt(6, "multiplies");
  return (t) => {
    // crystal reveal + squeeze + bend + ring
    colC(t < b(3).start ? 0 : (t - b(3).start) / 1.6);
    crystal.visible = plateTop.visible = plateBot.visible = t > b(2).start;
    const press = Math.max(0, Math.sin(clamp((t - tSq) / 0.9) * Math.PI)) * 0.12;
    plateTop.position.set(CX, 1.55 - press, 0);
    let s = 0.18 * ramp(t, tBend - 0.3, 0.6) * (1 - ramp(t, b(3).end, 0.8));
    if (t > tWave) s = 0.14 * Math.sin((t - tWave) * Math.PI * 3);           // beat 4: steady ringing
    shear(s);
    // the wave trace (beat 4 onwards)
    const span = clamp((t - tWave) / 6);
    let n = 0;
    for (let i = 0; i < N; i++) {
      const u = i / (N - 1);
      if (u > span) break;
      wavePts[n * 3] = CX + 0.8 + u * (WX - CX - 2.0);
      wavePts[n * 3 + 1] = 1.35 + 0.28 * Math.sin(u * 22);
      wavePts[n * 3 + 2] = 0;
      n++;
    }
    waveGeo.attributes.position.needsUpdate = true;
    waveGeo.setDrawRange(0, t > tWave && t < b(6).start ? n : 0);
    // watch + exploded tuning-fork crystal
    colW(t < tWave ? 0 : (t - tWave) / 1.6);
    watch.position.set(WX, 1.4 - 0.8 * (1 - ramp(t, tWave, 1.6)), 0);
    watch.visible = t > b(2).start;
    hand.rotation.z = -t * 0.8;
    const ex = ramp(t, tFork, 1.2);
    fork.visible = t > tFork - 0.1;
    fork.position.set(WX + 1.3 * ex, 1.4 + 0.35 * ex, 0.3);
    fork.rotation.z = 0.05 * Math.sin(t * 40);
    // transistor and microprocessor
    colT(t < tTr ? 0 : (t - tTr) / 1.6);
    tr.position.y = -0.8 * (1 - ramp(t, tTr, 1.4));
    tr.visible = t > b(2).start;
    colM(t < tChip ? 0 : (t - tChip) / 1.6);
    chip.position.y = -0.6 * (1 - ramp(t, tChip, 1.4));
    chip.visible = t > b(2).start;
    // PLL: slow wave in, fast square wave out
    colP(t < tPll ? 0 : (t - tPll) / 1.6);
    const sp = slowG.attributes.position.array, fp = fastG.attributes.position.array;
    const showP = t > tPll && t < b(7).start + 1;
    const pa = clamp((t - tPll - 0.5) / 3), pb = clamp((t - tFast) / 3);
    let ns = 0, nf = 0;
    for (let i = 0; i < 400; i++) {
      const u = i / 399;
      if (u <= pa) { sp[ns * 3] = PX - 3.4 + u * 2.7; sp[ns * 3 + 1] = 1.35 + 0.3 * Math.sin(u * Math.PI * 2); sp[ns * 3 + 2] = 0; ns++; }
    }
    for (let i = 0; i < 1199; i++) {
      const u = i / 1198;
      if (u > pb) break;
      const ph = (u * 12) % 1;
      fp[nf * 3] = PX + 0.6 + u * 2.9; fp[nf * 3 + 1] = ph < 0.5 ? 0.95 : 0.45; fp[nf * 3 + 2] = 0; nf++;
    }
    slowG.attributes.position.needsUpdate = fastG.attributes.position.needsUpdate = true;
    slowG.setDrawRange(0, showP ? ns : 0);
    fastG.setDrawRange(0, showP ? nf : 0);
  };
}
