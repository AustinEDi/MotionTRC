import { syntheticPeople, syntheticPose } from './synthetic.js';

const rad = (d) => (d * Math.PI) / 180;

/**
 * A fake hand in metres with the wrist at the origin, fingers pointing up (-y), curling
 * towards +z. curl[0..4] are 0 (straight) to 1 (closed) for thumb..pinky.
 */
export function syntheticHand(curl, side = 'right') {
  const sign = side === 'left' ? 1 : -1;
  const world = new Array(21);
  world[0] = { x: 0, y: 0, z: 0, v: 1 };
  const chain = (start, base, firstAngle, lens, bends, c) => {
    const { x } = base;
    let { y, z } = base;
    let a = rad(firstAngle);
    lens.forEach((len, n) => {
      a += rad(bends[n] * c);
      y -= len * Math.cos(a);
      z += len * Math.sin(a);
      world[start + n] = { x, y, z, v: 1 };
    });
  };
  // Thumb leans out to the side and has its own shorter chain: landmarks 1 to 4.
  const tx = sign * 0.03;
  world[1] = { x: tx * 0.6, y: -0.025, z: 0, v: 1 };
  {
    let { x, y, z } = world[1];
    let a = rad(35);
    [0.04, 0.032, 0.028].forEach((len, n) => {
      a += rad([20, 35, 40][n] * curl[0]);
      x += sign * len * Math.sin(rad(35));
      y -= len * Math.cos(a) * 0.9;
      z += len * Math.sin(a) * 0.5;
      world[2 + n] = { x, y, z, v: 1 };
    });
  }
  const bases = [0.03, 0.01, -0.01, -0.028];
  const lens = [
    [0.042, 0.024, 0.02],
    [0.046, 0.028, 0.022],
    [0.043, 0.026, 0.021],
    [0.035, 0.019, 0.018],
  ];
  const first = [5, 9, 13, 17];
  for (let f = 0; f < 4; f += 1) {
    const baseX = sign * bases[f];
    // Landmark 5, 9, 13, 17 are the knuckles (MCP). Then PIP, DIP, tip.
    const knuckle = { x: baseX, y: -0.09, z: 0 };
    world[first[f]] = { ...knuckle, v: 1 };
    chain(first[f] + 1, knuckle, 0, lens[f], [70, 80, 50], curl[f + 1]);
  }
  return world;
}

/**
 * Hands that follow the simulated people's wrists, so the hand tracker and hand-to-person
 * matching can be tried without a camera. Mirrors createSyntheticDetector's person set.
 * Hands are returned in a different order every frame. The hands are drawn larger than
 * life so they are visible.
 */
export function createSyntheticHandDetector({ people = 1, drawScale = 1.6 } = {}) {
  let frame = 0;
  return {
    name: 'synthetic-hands',
    models: ['hands'],
    detect(_input, tsMs) {
      const t = tsMs / 1000;
      const list = people === 1 ? [syntheticPose(t)] : syntheticPeople(t, people);
      const out = [];
      list.forEach((p, k) => {
        for (const [side, idx] of [['left', 15], ['right', 16]]) {
          const curl = [0, 1, 2, 3, 4].map((f) => 0.5 + 0.5 * Math.sin(1.7 * t + f * 0.8 + k + (side === 'left' ? 1.3 : 0)));
          const world = syntheticHand(curl, side);
          const w = p.image[idx];
          const image = world.map((q) => ({ x: w.x + q.x * 0.44 * drawScale, y: w.y + q.y * 0.275 * drawScale, z: q.z, v: 1 }));
          out.push({ image, world });
        }
      });
      frame += 1;
      const shift = frame % out.length;
      return [...out.slice(shift), ...out.slice(0, shift)];
    },
  };
}
