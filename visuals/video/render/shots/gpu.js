// The modern graphics card (beats 1, 7, 12). Generic, unbranded, built from boxes.
// Figures (28.3 billion transistors, 1,695 MHz, 350 W): NVIDIA GA102 whitepaper, Table 9.
export function build({ THREE, scene, labels, wt, beats, ERA, revealColumn, ramp, clamp }) {
  const X = ERA.gpu.x, b = (n) => beats[n - 1];
  const card = new THREE.Group();
  const pcb = new THREE.Mesh(new THREE.BoxGeometry(4.2, 0.1, 1.9), new THREE.MeshStandardMaterial({ color: 0x1d3326, roughness: 0.6 }));
  const shroud = new THREE.Mesh(new THREE.BoxGeometry(4.0, 0.36, 1.8), new THREE.MeshStandardMaterial({ color: 0x8a929e, roughness: 0.35, metalness: 0.55 }));
  shroud.position.y = 0.23;
  card.add(pcb, shroud);
  const fans = [-1.05, 1.05].map((fx) => {
    const fan = new THREE.Group();
    const ring = new THREE.Mesh(new THREE.CylinderGeometry(0.72, 0.72, 0.04, 40), new THREE.MeshStandardMaterial({ color: 0x2a2d33, roughness: 0.5 }));
    fan.add(ring);
    for (let i = 0; i < 7; i++) {
      const blade = new THREE.Mesh(new THREE.BoxGeometry(0.62, 0.02, 0.16), new THREE.MeshStandardMaterial({ color: 0x4a4f58, roughness: 0.4 }));
      blade.position.x = 0.31;
      const arm = new THREE.Group();
      arm.rotation.y = (i / 7) * Math.PI * 2;
      blade.rotation.x = 0.35;
      arm.add(blade);
      fan.add(arm);
    }
    fan.position.set(fx, 0.43, 0);
    card.add(fan);
    return fan;
  });
  const led = new THREE.Mesh(new THREE.BoxGeometry(4.0, 0.03, 0.05), new THREE.MeshBasicMaterial({ color: ERA.gpu.color }));
  led.position.set(0, 0.06, 0.98);
  card.add(led);
  card.traverse((o) => { if (o.isMesh) o.castShadow = true; });
  card.position.set(X, 0, 0);
  scene.add(card);
  const heat = new THREE.PointLight(0xff3b1f, 0, 6);
  heat.position.set(X, 1.2, 1.2);
  scene.add(heat);
  const col = revealColumn(scene, X, 0, ERA.gpu.color, 2.4);

  // Scale props (beat 7): a pencil and a pulse of light travelling its length.
  const pencil = new THREE.Group();
  const body = new THREE.Mesh(new THREE.CylinderGeometry(0.07, 0.07, 1.8, 6), new THREE.MeshStandardMaterial({ color: 0xf2c94c, roughness: 0.5 }));
  const tip = new THREE.Mesh(new THREE.ConeGeometry(0.07, 0.25, 6), new THREE.MeshStandardMaterial({ color: 0xe8d2b0 }));
  tip.position.y = 1.02;
  pencil.add(body, tip);
  pencil.rotation.z = -Math.PI / 2;
  pencil.position.set(X + 0.3, 0.07, 1.8);
  pencil.visible = false;
  scene.add(pencil);
  const pulse = new THREE.Mesh(new THREE.SphereGeometry(0.1, 16, 16), new THREE.MeshBasicMaterial({ color: 0xfff6c8 }));
  pulse.visible = false;
  scene.add(pulse);

  labels.add("28.3 billion tiny switches (transistors)", [X - 1.2, 0.7, 0], wt(1, "twenty-eight"), b(1).end + 0.2);
  labels.add("1.7 billion beats every second", [X + 1.2, 0.7, 0], wt(1, "seven"), b(2).start + 1.5, { lift: 92 });
  labels.add("up to 350 W of power → heat", [X, 0.6, 0.5], wt(12, "hot"), b(12).end + 0.3, { lift: 80 });

  const tHot = wt(12, "hot");
  return (t) => {
    const p = (t - 0.4) / 1.8;
    col(p);
    card.position.y = -0.6 * (1 - ramp(t, 0.4, 1.8));
    fans.forEach((f, i) => { f.rotation.y = t * (i ? 9 : -9); });
    // the LED strip pulses with the clock; it turns red as the card heats in beat 12
    const hot = ramp(t, tHot - 0.6, 1.2) * (t < b(12).end + 1 ? 1 : 0);
    const beat = 0.55 + 0.45 * Math.max(0, Math.cos(t * Math.PI * 4));
    led.material.color.setHex(ERA.gpu.color).lerp(new THREE.Color(0xff3b1f), hot).multiplyScalar(beat);
    heat.intensity = hot * (6 + 2 * Math.sin(t * 9));
    pencil.visible = pulse.visible = false;   // the light-in-one-beat line was cut from the 2-minute script
  };
}
