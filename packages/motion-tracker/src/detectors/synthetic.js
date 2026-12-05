const POINTS = 33;

/**
 * A deterministic fake person whose right arm swings and bends. World coordinates are in
 * metres, y points down (like MediaPipe). Used by tests and by the demo's "simulated" mode,
 * so the pipeline can be tried with no camera and no model download.
 *
 * `widen` makes the shoulders, hips and legs wider (1 = default), which changes the body
 * proportions so two simulated people can be told apart.
 */
export function syntheticPose(t, { widen = 1 } = {}) {
  const world = new Array(POINTS);
  const set = (i, x, y, z = 0) => {
    world[i] = { x, y, z, v: 0.99 };
  };
  const out = 0.18 * (widen - 1); // how far each arm sits further out
  set(0, 0, -0.25);
  for (let i = 1; i <= 10; i += 1) set(i, ((i % 2) * 2 - 1) * 0.03, -0.27 + i * 0.004);
  set(11, 0.18 * widen, 0);
  set(12, -0.18 * widen, 0);
  set(13, 0.2 + out, 0.28);
  set(15, 0.2 + out, 0.54);
  // Right arm: the whole arm swings (phi), the elbow bends (beta).
  const phi = 0.35 * Math.sin(t * 1.5);
  const beta = (Math.PI / 180) * (90 + 45 * Math.sin(t * 2));
  const upper = 0.3;
  const fore = 0.26;
  const ex = -0.18 * widen - upper * Math.sin(phi);
  const ey = upper * Math.cos(phi);
  set(14, ex, ey);
  set(16, ex - fore * Math.sin(phi + beta), ey + fore * Math.cos(phi + beta));
  for (const [i, w] of [[17, 15], [19, 15], [21, 15], [18, 16], [20, 16], [22, 16]]) {
    set(i, world[w].x + 0.02, world[w].y + 0.03);
  }
  set(23, 0.1 * widen, 0.5);
  set(24, -0.1 * widen, 0.5);
  set(25, 0.1 * widen, 0.9);
  set(26, -0.1 * widen, 0.9);
  set(27, 0.1 * widen, 1.3);
  set(28, -0.1 * widen, 1.3);
  set(29, 0.1 * widen, 1.36, 0.06); // heels behind the ankle, toes in front (forward is -z)
  set(30, -0.1 * widen, 1.36, 0.06);
  set(31, 0.14 * widen, 1.38, -0.12);
  set(32, -0.14 * widen, 1.38, -0.12);
  const image = world.map((p) => ({ x: 0.5 + p.x * 0.8, y: 0.2 + p.y * 0.5, z: 0, v: p.v }));
  return { image, world };
}

/**
 * Several simulated people who walk back and forth and cross paths, so id tracking can be
 * watched. Person k is wider by 30% per step. Detections are returned in a different order
 * every frame, the way a real detector would.
 */
export function syntheticPeople(t, people) {
  const out = [];
  for (let k = 0; k < people; k += 1) {
    const base = syntheticPose(t + k * 0.9, { widen: 1 + 0.3 * k });
    const cx = 0.5 + (people === 1 ? 0 : (k / (people - 1) - 0.5) * 0.6) + 0.22 * Math.sin(0.6 * t + k * Math.PI);
    const image = base.world.map((p) => ({ x: cx + p.x * 0.44, y: 0.3 + p.y * 0.275, z: 0, v: p.v }));
    out.push({ image, world: base.world });
  }
  return out;
}

export function createSyntheticDetector({ people = 1 } = {}) {
  let frame = 0;
  return {
    name: 'synthetic',
    models: ['pose'],
    detect(_input, tsMs) {
      const t = tsMs / 1000;
      if (people === 1) return [syntheticPose(t)];
      const list = syntheticPeople(t, people);
      frame += 1;
      const shift = frame % list.length; // rotate the order, so ids must not depend on it
      return [...list.slice(shift), ...list.slice(0, shift)];
    },
  };
}
