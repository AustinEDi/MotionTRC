/** Angle at point b between a-b and c-b, in degrees (0 to 180). Null if undefined. */
export function angleBetween(a, b, c) {
  const v1 = [a.x - b.x, a.y - b.y, a.z - b.z];
  const v2 = [c.x - b.x, c.y - b.y, c.z - b.z];
  const n1 = Math.hypot(...v1);
  const n2 = Math.hypot(...v2);
  if (n1 === 0 || n2 === 0) return null;
  const dot = v1[0] * v2[0] + v1[1] * v2[1] + v1[2] * v2[2];
  const cos = Math.max(-1, Math.min(1, dot / (n1 * n2)));
  return (Math.acos(cos) * 180) / Math.PI;
}

/** Joint name -> [first, vertex, last] pose landmark indices. */
export const JOINTS = Object.freeze({
  leftElbow: [11, 13, 15],
  rightElbow: [12, 14, 16],
  leftShoulder: [23, 11, 13],
  rightShoulder: [24, 12, 14],
  leftHip: [11, 23, 25],
  rightHip: [12, 24, 26],
  leftKnee: [23, 25, 27],
  rightKnee: [24, 26, 28],
});

/**
 * Joint angles in degrees from world landmarks. A joint is null when any of its
 * three landmarks is missing (masked out) or has low visibility.
 */
export function jointAngles(world, minVisibility = 0.5) {
  const out = {};
  for (const [name, [i, j, k]] of Object.entries(JOINTS)) {
    const pts = [world[i], world[j], world[k]];
    const ok = pts.every((p) => p && (p.v ?? 1) >= minVisibility);
    out[name] = ok ? angleBetween(...pts) : null;
  }
  return out;
}
