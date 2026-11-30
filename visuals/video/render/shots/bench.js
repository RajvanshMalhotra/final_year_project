// The teardown bench (beats 8–11): one clock beat adding 5 + 3.
// The 6 → 4 → 0 → 8 settling is a simplified ripple-carry illustration, labelled as such.
export function build({ THREE, scene, labels, wt, beats, ERA, revealColumn, ramp, clamp, onBeat }) {
  const X = ERA.bench.x, b = (n) => beats[n - 1];
  const BX = [-1.5, -0.5, 0.5, 1.5];                 // bit 3 .. bit 0, left to right
  const rows = { A: 2.75, B: 2.1, add: 1.35, out: 0.55 };
  const board = new THREE.Mesh(new THREE.BoxGeometry(5.4, 3.3, 0.12), new THREE.MeshStandardMaterial({ color: 0x23272e, roughness: 0.55, metalness: 0.3 }));
  board.position.set(X, 1.65, -0.3);
  board.castShadow = true;
  scene.add(board);
  const frameMat = (c) => new THREE.MeshBasicMaterial({ color: c, transparent: true, opacity: 0 });
  const frame = (y, h, c) => { const m = new THREE.Mesh(new THREE.BoxGeometry(4.3, h, 0.04), frameMat(c)); m.position.set(X, y, -0.22); scene.add(m); return m; };
  const regFrame = frame((rows.A + rows.B) / 2, 1.35, 0x5b8cff), outFrame = frame(rows.out, 0.72, 0x5b8cff);

  const lamp = (x, y, w = 0.5, h = 0.5) => {
    const m = new THREE.Mesh(new THREE.BoxGeometry(w, h, 0.18), new THREE.MeshStandardMaterial({ color: 0x3a4050, roughness: 0.4, emissive: 0x000000, transparent: true }));
    m.position.set(X + x, y, -0.15);
    m.castShadow = true;
    scene.add(m);
    return m;
  };
  const A = BX.map((x) => lamp(x, rows.A)), B = BX.map((x) => lamp(x, rows.B)), O = BX.map((x) => lamp(x, rows.out));
  const ADD = BX.map((x) => lamp(x, rows.add, 0.7, 0.45));
  const setLamp = (m, v, solid) => {                  // v: 1 on, 0 off, null unknown
    m.material.opacity = v == null ? 0.25 : solid ? 1 : 0.45;
    m.material.color.setHex(v ? 0xffa53a : 0x3a4050);
    m.material.emissive.setHex(v ? 0xff8a1a : 0x000000);
    m.material.emissiveIntensity = v ? (solid ? 1.1 : 0.4) : 0;
  };
  const carry = new THREE.Mesh(new THREE.SphereGeometry(0.11, 20, 20), new THREE.MeshBasicMaterial({ color: 0xff5fa2 }));
  scene.add(carry);
  const col = revealColumn(scene, X, 0, ERA.bench.color, 2.6);

  // labels
  ["8", "4", "2", "1"].forEach((s, i) => labels.add(s, [X + BX[i], 3.15, -0.15], wt(8, "inside"), b(11).start, { lift: 18, cls: "small" }));
  labels.add("wires: 5", [X - 2.75, rows.A, -0.15], wt(8, "five", 2), wt(9, "grab"), { lift: 0, side: -8, cls: "row", right: true });
  labels.add("wires: 3", [X - 2.75, rows.B, -0.15], wt(8, "three", 2), wt(9, "grab"), { lift: 0, side: -8, cls: "row", right: true });
  labels.add("on = 1 · off = 0", [X, 3.25, -0.15], wt(8, "inside"), wt(9, "grab"), { lift: 46 });
  labels.add("register A: 5", [X - 2.75, rows.A, -0.15], wt(9, "grab"), b(11).start, { lift: 0, side: -8, cls: "row", right: true });
  labels.add("register B: 3", [X - 2.75, rows.B, -0.15], wt(9, "grab"), b(11).start, { lift: 0, side: -8, cls: "row", right: true });
  labels.add("registers grab on the beat and hold still", [X, 3.25, -0.15], wt(9, "grab"), wt(9, "adder"), { lift: 46 });
  labels.add("adder", [X - 2.75, rows.add, -0.15], wt(9, "adder"), b(11).start, { lift: 0, side: -8, cls: "row", right: true });
  labels.add("column by column, carrying the 1", [X, 3.25, -0.15], wt(9, "adder"), wt(10, "carries"), { lift: 46 });
  labels.add("answer wires", [X - 2.75, rows.out, -0.15], wt(10, "carries"), b(11).start, { lift: 0, side: -8, cls: "row", right: true });
  const readings = [["six", "reads 6 ✗", "bad"], ["four", "reads 4 ✗", "bad"], ["zero", "reads 0 ✗", "bad"], ["eight", "reads 8 ✓ settled", "good"]];
  readings.forEach(([w, s, c], i) => {
    const t0 = wt(10, w), t1 = i < 3 ? wt(10, readings[i + 1][0]) : wt(10, "grabs");
    labels.add(s, [X + 2.25, rows.out, -0.15], t0, t1, { lift: 0, side: 70, cls: "row " + c });
  });
  labels.add("simple version · real adders carry faster", [X, 3.25, -0.15], wt(10, "faster"), wt(10, "waits"), { lift: 46, cls: "note" });
  labels.add("answer register: 8 ✓", [X + 2.25, rows.out, -0.15], wt(10, "grabs"), b(11).start, { lift: 0, side: 70, cls: "row good" });

  const t5 = wt(8, "five", 2), t3 = wt(8, "three", 2), tGrab = wt(9, "grab"), tAdd = wt(9, "adder");
  const tSix = wt(10, "six"), tFour = wt(10, "four"), tZero = wt(10, "zero"), tEight = wt(10, "eight"), tOut = wt(10, "grabs");
  onBeat(tGrab); onBeat(tOut);
  const fiveBits = [0, 1, 0, 1], threeBits = [0, 0, 1, 1];
  return (t) => {
    col(t < b(8).start - 0.6 ? 0 : (t - b(8).start + 0.6) / 1.6);
    const held = t >= tGrab;
    A.forEach((m, i) => setLamp(m, t >= t5 + i * 0.35 ? fiveBits[i] : null, held));
    B.forEach((m, i) => setLamp(m, t >= t3 + i * 0.35 ? threeBits[i] : null, held));
    regFrame.material.opacity = held ? 0.25 + 0.75 * Math.max(0, 1 - (t - tGrab) / 0.6) : 0;
    // adder columns light up right to left after "adder" (one column every 1.1 s)
    ADD.forEach((m, i) => {
      const k = 3 - i, on = t >= tAdd + k * 1.1 && t < b(11).start;
      m.material.opacity = 1;
      m.material.color.setHex(on ? 0x8a6cff : 0x434956);
      m.material.emissive.setHex(on ? 0x4a2cc0 : 0x000000);
      m.material.emissiveIntensity = on ? 0.6 : 0;
    });
    // answer wires: unknown → 6 → 4 → 0 → 8
    let out = null;
    if (t >= tSix) out = [0, 1, 1, 0];
    if (t >= tFour) out = [0, 1, 0, 0];
    if (t >= tZero) out = [0, 0, 0, 0];
    if (t >= tEight) out = [1, 0, 0, 0];
    O.forEach((m, i) => setLamp(m, out ? out[i] : null, t >= tOut));
    outFrame.material.opacity = t >= tOut ? 0.25 + 0.75 * Math.max(0, 1 - (t - tOut) / 0.6) : 0;
    // the carry: hops left along the adder row while the answer settles
    const cp = clamp((t - tSix) / (tEight - tSix));
    carry.visible = t > tSix - 0.2 && t < tEight + 0.3;
    carry.position.set(X + 1.5 - cp * 3.0, rows.add + 0.38 + 0.12 * Math.abs(Math.sin(cp * Math.PI * 3)), -0.02);
  };
}
