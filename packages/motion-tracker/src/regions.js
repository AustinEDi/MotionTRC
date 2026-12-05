/**
 * Body regions. Each region lists the MediaPipe pose landmark indices it covers
 * and the models it needs. Only the models for selected regions should run.
 *
 * Pose landmark indices: 0 nose, 1-10 eyes/ears/mouth, 11-12 shoulders, 13-14 elbows,
 * 15-16 wrists, 17-22 hand points, 23-24 hips, 25-26 knees, 27-28 ankles, 29-32 feet.
 */
const range = (a, b) => Array.from({ length: b - a + 1 }, (_, i) => a + i);

export const POSE_LANDMARK_COUNT = 33;

export const REGIONS = Object.freeze({
  face: Object.freeze({ pose: range(0, 10), models: ['pose', 'face'] }),
  head: Object.freeze({ pose: range(0, 10), models: ['pose'] }),
  torso: Object.freeze({ pose: [11, 12, 23, 24], models: ['pose'] }),
  arms: Object.freeze({ pose: range(11, 16), models: ['pose'] }),
  hands: Object.freeze({ pose: range(15, 22), models: ['pose', 'hands'] }),
  legs: Object.freeze({ pose: range(23, 32), models: ['pose'] }),
});

export const ALL_REGIONS = Object.freeze(Object.keys(REGIONS));

/** Accepts undefined, 'full', 'all', a region name or a list. Returns a canonical list. */
export function normalizeRegions(input) {
  if (input === undefined || input === null) return [...ALL_REGIONS];
  const list = typeof input === 'string' ? [input] : [...input];
  if (list.length === 0) throw new RangeError('At least one region is required');
  if (list.includes('full') || list.includes('all')) return [...ALL_REGIONS];
  const unknown = list.filter((r) => !Object.hasOwn(REGIONS, r));
  if (unknown.length > 0) throw new RangeError(`Unknown region: ${unknown.join(', ')}`);
  return ALL_REGIONS.filter((r) => list.includes(r));
}

export function regionIndices(regions) {
  const keep = new Set();
  for (const r of normalizeRegions(regions)) for (const i of REGIONS[r].pose) keep.add(i);
  return keep;
}

export function modelsNeeded(regions) {
  const models = new Set();
  for (const r of normalizeRegions(regions)) for (const m of REGIONS[r].models) models.add(m);
  return models;
}

/** Returns an array of the same length with null where a landmark is outside the regions. */
export function applyMask(landmarks, regions) {
  const keep = regionIndices(regions);
  return landmarks.map((p, i) => (keep.has(i) ? p : null));
}
