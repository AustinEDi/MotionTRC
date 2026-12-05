import { angleBetween } from './angles.js';

/** MediaPipe hand landmarks: 0 wrist, 1-4 thumb, 5-8 index, 9-12 middle, 13-16 ring, 17-20 pinky. */
export const HAND_LANDMARK_COUNT = 21;

export const FINGERS = Object.freeze(['thumb', 'index', 'middle', 'ring', 'pinky']);

export const HAND_BONES = Object.freeze([
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20], [0, 17],
]);

/**
 * Finger joint name -> [first, vertex, last] hand landmark indices.
 * 180 = straight finger, smaller = more bent (same convention as the body joints).
 */
export const HAND_JOINTS = Object.freeze({
  thumbCmc: [0, 1, 2],
  thumbMcp: [1, 2, 3],
  thumbIp: [2, 3, 4],
  ...Object.fromEntries(
    ['index', 'middle', 'ring', 'pinky'].flatMap((f, k) => {
      const b = 5 + 4 * k;
      return [
        [`${f}Mcp`, [0, b, b + 1]],
        [`${f}Pip`, [b, b + 1, b + 2]],
        [`${f}Dip`, [b + 1, b + 2, b + 3]],
      ];
    }),
  ),
});

/** Finger joint angles in degrees from hand world landmarks. */
export function handAngles(world) {
  const out = {};
  for (const [name, [i, j, k]] of Object.entries(HAND_JOINTS)) {
    const pts = [world[i], world[j], world[k]];
    out[name] = pts.every(Boolean) ? angleBetween(...pts) : null;
  }
  return out;
}

const dist2 = (a, b) => (a.x - b.x) ** 2 + (a.y - b.y) ** 2;

/**
 * Gives each detected hand to the person whose pose wrist is closest, and decides left or
 * right from that wrist (pose 15 is the person's left wrist, 16 the right). Using the body
 * instead of the model's handedness label avoids the mirrored-camera mix-up.
 *
 * people: [{ image }] (raw pose detections). hands: [{ image, world }].
 * Returns an array parallel to people: { left, right } holding hand indices or null.
 */
export function assignHands(people, hands, maxDist = 0.2) {
  const pairs = [];
  people.forEach((p, pi) => {
    for (const [side, idx] of [['left', 15], ['right', 16]]) {
      const w = p.image?.[idx];
      if (!w) continue;
      hands.forEach((h, hi) => {
        const d = Math.sqrt(dist2(w, h.image[0]));
        if (d <= maxDist) pairs.push({ d, pi, side, hi });
      });
    }
  });
  pairs.sort((a, b) => a.d - b.d);
  const result = people.map(() => ({ left: null, right: null }));
  const usedHands = new Set();
  for (const { pi, side, hi } of pairs) {
    if (result[pi][side] !== null || usedHands.has(hi)) continue;
    result[pi][side] = hi;
    usedHands.add(hi);
  }
  return result;
}
