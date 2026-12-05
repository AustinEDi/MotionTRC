import { applyMask, jointAngles, normalizeRegions } from '../../motion-tracker/src/index.js';

const round4 = (v) => Math.round(v * 1e4) / 1e4;

/** Linear blend of two values of the same shape. Null on either side snaps to the nearer one. */
export function lerpValue(a, b, u) {
  if (a === null || b === null || a === undefined || b === undefined) return u < 0.5 ? a : b;
  if (typeof a === 'number') return round4(a + (b - a) * u);
  if (Array.isArray(a)) return a.map((x, i) => lerpValue(x, b[i], u));
  if (typeof a === 'object') return Object.fromEntries(Object.keys(a).map((k) => [k, lerpValue(a[k], b[k], u)]));
  return a;
}

const summaryOf = (frames, file) => {
  const dur = frames.length > 1 ? frames[frames.length - 1].t - frames[0].t : 0;
  return {
    durationS: Math.round(dur * 1000) / 1000,
    fps: frames.length > 1 && dur > 0 ? Math.round(((frames.length - 1) / dur) * 100) / 100 : null,
    frames,
    createdWith: file.createdWith,
  };
};

/**
 * A new file that keeps only some body regions. Landmarks outside them become null, angles that
 * need them become null, and hands or face data is dropped when that region is left out.
 * The input is not changed. Regions the file never recorded cannot be added back.
 */
export function selectRegions(file, regions) {
  const keep = normalizeRegions(regions);
  const missing = keep.filter((r) => !file.regions.includes(r));
  if (missing.length) throw new RangeError(`This file has no data for: ${missing.join(', ')} (it holds ${file.regions.join(', ')})`);
  const frames = file.frames.map((f) => {
    const world = f.world ? applyMask(f.world, keep) : null;
    const out = { t: f.t, image: applyMask(f.image, keep), world, angles: world ? jointAngles(world) : {} };
    if (f.hands !== undefined && keep.includes('hands')) out.hands = f.hands;
    if (f.face !== undefined && keep.includes('face')) out.face = f.face;
    return out;
  });
  return { ...file, ...summaryOf(frames, file), regions: keep };
}

/** Keeps frames with fromS <= t <= toS, and moves time so the clip starts at 0. */
export function trim(file, { fromS = -Infinity, toS = Infinity } = {}) {
  const kept = file.frames.filter((f) => f.t >= fromS && f.t <= toS);
  if (kept.length === 0) throw new RangeError('That time range holds no frames');
  const t0 = kept[0].t;
  const frames = kept.map((f) => ({ ...f, t: Math.round((f.t - t0) * 1e4) / 1e4 }));
  return { ...file, ...summaryOf(frames, file) };
}

/**
 * Resamples to a steady frame rate by linear blending, which is what robot playback needs.
 * Where the person was out of view for longer than maxGapS no frames are invented.
 */
export function resample(file, fps, { maxGapS = 0.25 } = {}) {
  if (!(fps > 0)) throw new RangeError('fps must be positive');
  const src = file.frames;
  const t0 = src[0].t;
  const end = src[src.length - 1].t;
  const step = 1 / fps;
  const frames = [];
  let j = 0;
  for (let n = 0; t0 + n * step <= end + 1e-9; n += 1) {
    const t = t0 + n * step;
    while (j < src.length - 2 && src[j + 1].t < t) j += 1;
    const a = src[j];
    const b = src[Math.min(j + 1, src.length - 1)];
    if (b.t - a.t > maxGapS) continue;
    const u = b.t === a.t ? 0 : Math.max(0, Math.min(1, (t - a.t) / (b.t - a.t)));
    const f = lerpValue(
      { image: a.image, world: a.world, angles: a.angles, ...(a.hands !== undefined && { hands: a.hands }), ...(a.face !== undefined && { face: a.face }) },
      { image: b.image, world: b.world, angles: b.angles, ...(b.hands !== undefined && { hands: b.hands }), ...(b.face !== undefined && { face: b.face }) },
      u,
    );
    const near = u < 0.5 ? a : b; // objects cannot be blended, so they snap to the nearer frame
    frames.push({ t: Math.round((t - t0) * 1e4) / 1e4, ...f, ...(near.objects !== undefined && { objects: near.objects }) });
  }
  return { ...file, ...summaryOf(frames, file), fps };
}

/** Short facts about a file, for display and the command line. */
export function summary(file) {
  const f = file.frames;
  return {
    schema: file.schema,
    subject: file.subject,
    regions: file.regions,
    frames: f.length,
    durationS: file.durationS,
    fps: file.fps,
    hasHands: f.some((x) => x.hands),
    hasFace: f.some((x) => x.face),
    calibration: file.calibration,
    createdWith: file.createdWith,
  };
}
