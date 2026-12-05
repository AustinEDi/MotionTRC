/**
 * Balance from pose world landmarks (cm; x left, y down, z toward the camera, so forward is -z).
 *
 * The centre of mass (COM) is a weighted mean of body segments using standard mass fractions
 * (Dempster/Winter). The base of support is the area spanned by the feet that are on the ground.
 * A person is statically balanced while the COM, dropped straight down, lands inside that area.
 * Everything is an estimate from a single camera: use it to compare movements, not as a measurement.
 */

const I = { nose: 0, earL: 7, earR: 8, shL: 11, shR: 12, elL: 13, elR: 14, wrL: 15, wrR: 16, pinL: 17, pinR: 18, idxL: 19, idxR: 20, hipL: 23, hipR: 24, kneeL: 25, kneeR: 26, ankL: 27, ankR: 28, heelL: 29, heelR: 30, toeL: 31, toeR: 32 };

/** Mass fractions of the whole body. They add up to 1. */
export const SEGMENT_MASS = Object.freeze({ head: 0.081, trunk: 0.497, upperArm: 0.028, forearm: 0.016, hand: 0.006, thigh: 0.1, shank: 0.0465, foot: 0.0145 });

const ok = (p) => Boolean(p) && (p.v ?? 1) >= 0.5;
const mean = (pts) => ({ x: pts.reduce((a, p) => a + p.x, 0) / pts.length, y: pts.reduce((a, p) => a + p.y, 0) / pts.length, z: pts.reduce((a, p) => a + p.z, 0) / pts.length });

/** Segments as { mass, point } for every segment whose landmarks are all in view. */
function segments(w) {
  const g = (k) => (ok(w[I[k]]) ? w[I[k]] : null);
  const out = [];
  const add = (mass, ...keys) => {
    const pts = keys.map(g);
    if (pts.every(Boolean)) out.push({ mass, point: mean(pts) });
  };
  if (g('earL') && g('earR')) add(SEGMENT_MASS.head, 'earL', 'earR');
  else add(SEGMENT_MASS.head, 'nose');
  add(SEGMENT_MASS.trunk, 'shL', 'shR', 'hipL', 'hipR');
  for (const s of ['L', 'R']) {
    add(SEGMENT_MASS.upperArm, `sh${s}`, `el${s}`);
    add(SEGMENT_MASS.forearm, `el${s}`, `wr${s}`);
    add(SEGMENT_MASS.hand, `wr${s}`, `pin${s}`, `idx${s}`);
    add(SEGMENT_MASS.thigh, `hip${s}`, `knee${s}`);
    add(SEGMENT_MASS.shank, `knee${s}`, `ank${s}`);
    add(SEGMENT_MASS.foot, `heel${s}`, `toe${s}`);
  }
  return out;
}

/**
 * Centre of mass in cm from the segments that are in view. `coverage` is the share of body mass
 * that was seen (1 = all of it). Below 0.6 the result is not trusted and `com` is null.
 */
export function centreOfMass(world) {
  const segs = segments(world);
  const mass = segs.reduce((a, s) => a + s.mass, 0);
  if (mass < 0.6) return { com: null, coverage: Math.round(mass * 100) / 100 };
  const com = { x: 0, y: 0, z: 0 };
  for (const s of segs) {
    com.x += (s.point.x * s.mass) / mass;
    com.y += (s.point.y * s.mass) / mass;
    com.z += (s.point.z * s.mass) / mass;
  }
  return { com, coverage: Math.round(mass * 100) / 100 };
}

/** Convex hull of 2D points (monotone chain), counter-clockwise, without repeated points. */
export function convexHull(points) {
  const p = [...points].sort((a, b) => a[0] - b[0] || a[1] - b[1]).filter((q, i, a) => i === 0 || q[0] !== a[i - 1][0] || q[1] !== a[i - 1][1]);
  if (p.length <= 2) return p;
  const cross = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  const lower = [];
  for (const q of p) {
    while (lower.length >= 2 && cross(lower.at(-2), lower.at(-1), q) <= 0) lower.pop();
    lower.push(q);
  }
  const upper = [];
  for (const q of [...p].reverse()) {
    while (upper.length >= 2 && cross(upper.at(-2), upper.at(-1), q) <= 0) upper.pop();
    upper.push(q);
  }
  return [...lower.slice(0, -1), ...upper.slice(0, -1)];
}

function distToSegment(p, a, b) {
  const dx = b[0] - a[0];
  const dy = b[1] - a[1];
  const l2 = dx * dx + dy * dy;
  const t = l2 === 0 ? 0 : Math.max(0, Math.min(1, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / l2));
  return Math.hypot(p[0] - (a[0] + t * dx), p[1] - (a[1] + t * dy));
}

/**
 * Signed distance from a point to a convex polygon (counter-clockwise): positive inside (the
 * distance to the nearest edge), negative outside. A point or a line has no inside, so it is
 * never positive.
 */
export function signedMargin(p, hull) {
  if (hull.length === 0) return null;
  if (hull.length === 1) return -Math.hypot(p[0] - hull[0][0], p[1] - hull[0][1]);
  if (hull.length === 2) return -distToSegment(p, hull[0], hull[1]);
  let inside = true;
  let d = Infinity;
  for (let i = 0; i < hull.length; i += 1) {
    const a = hull[i];
    const b = hull[(i + 1) % hull.length];
    if ((b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) < 0) inside = false;
    d = Math.min(d, distToSegment(p, a, b));
  }
  return inside ? d : -d;
}

/**
 * Which feet carry weight: the lowest foot point sets the ground (y is down), and a foot is on it
 * when its lowest point is within `liftCm` of that. Returns { left, right, points } where points
 * are the ground contact points of those feet on the floor plane as [x, z].
 */
export function supportOf(world, liftCm = 6) {
  const foot = (s) => {
    const pts = [`heel${s}`, `toe${s}`, `ank${s}`].map((k) => world[I[k]]).filter(ok);
    if (pts.length === 0) return null;
    return { pts, low: Math.max(...pts.map((p) => p.y)) };
  };
  const L = foot('L');
  const R = foot('R');
  const ground = Math.max(L?.low ?? -Infinity, R?.low ?? -Infinity);
  const onL = Boolean(L) && ground - L.low <= liftCm;
  const onR = Boolean(R) && ground - R.low <= liftCm;
  const points = [];
  if (onL) for (const p of L.pts) points.push([p.x, p.z]);
  if (onR) for (const p of R.pts) points.push([p.x, p.z]);
  return { left: onL, right: onR, points };
}

const deg = (r) => (r * 180) / Math.PI;

/** Trunk lean from vertical in degrees: forward (positive = leaning forward) and side (positive = toward the person's left). */
export function trunkLean(world) {
  const [a, b, c, d] = [I.shL, I.shR, I.hipL, I.hipR].map((k) => world[k]);
  if (![a, b, c, d].every(ok)) return null;
  const sh = mean([a, b]);
  const hip = mean([c, d]);
  const up = -(sh.y - hip.y);
  if (up <= 1) return null;
  return { forward: deg(Math.atan2(-(sh.z - hip.z), up)), side: deg(Math.atan2(sh.x - hip.x, up)) };
}

/**
 * Balance for one frame of world landmarks. Returns
 * { assessed, reason, com, coverage, support: 'double'|'left'|'right'|'none', inside, marginCm, lean }.
 * `assessed` is false when the COM or both feet are not in view (for example legs out of frame).
 */
export function balanceFrame(world) {
  if (!world) return { assessed: false, reason: 'no world landmarks', com: null, coverage: 0, support: 'none', inside: null, marginCm: null, lean: null };
  const { com, coverage } = centreOfMass(world);
  const lean = trunkLean(world);
  if (!com) return { assessed: false, reason: 'not enough of the body is in view', com: null, coverage, support: 'none', inside: null, marginCm: null, lean };
  const s = supportOf(world);
  if (s.points.length === 0) return { assessed: false, reason: 'feet are not in view', com, coverage, support: 'none', inside: null, marginCm: null, lean };
  const margin = signedMargin([com.x, com.z], convexHull(s.points));
  return {
    assessed: true,
    reason: null,
    com: { x: Math.round(com.x * 10) / 10, y: Math.round(com.y * 10) / 10, z: Math.round(com.z * 10) / 10 },
    coverage,
    support: s.left && s.right ? 'double' : s.left ? 'left' : 'right',
    inside: margin > 0,
    marginCm: Math.round(margin * 10) / 10,
    lean: lean && { forward: Math.round(lean.forward * 10) / 10, side: Math.round(lean.side * 10) / 10 },
    hull: convexHull(s.points).map(([x, z]) => [Math.round(x * 10) / 10, Math.round(z * 10) / 10]),
  };
}

/**
 * Counts steps from the height difference of the two ankles: each time the lead changes by more than
 * `thresholdCm` it is one step. Returns { steps, cadenceSpm } (steps per minute).
 */
export function countSteps(frames, thresholdCm = 4) {
  let lead = 0;
  let steps = 0;
  let t0 = null;
  let t1 = null;
  for (const f of frames) {
    const a = f.world?.[I.ankL];
    const b = f.world?.[I.ankR];
    if (!ok(a) || !ok(b)) continue;
    const d = a.y - b.y; // positive: left ankle lower, so the left foot is down
    const now = d > thresholdCm ? 1 : d < -thresholdCm ? -1 : 0;
    if (now !== 0 && now !== lead) {
      if (lead !== 0) {
        steps += 1;
        t0 ??= f.t;
        t1 = f.t;
      }
      lead = now;
    }
  }
  const dur = t0 !== null && t1 > t0 ? t1 - t0 : 0;
  return { steps, cadenceSpm: dur > 0 && steps > 1 ? Math.round(((steps - 1) / dur) * 600) / 10 : null };
}

/**
 * Balance over a whole motion file (motion-file/1) or a list of frames with `world`.
 * Returns { frames: [{ t, ...balanceFrame }], summary }.
 */
export function analyzeBalance(fileOrFrames) {
  const src = Array.isArray(fileOrFrames) ? fileOrFrames : fileOrFrames.frames;
  const frames = src.map((f) => ({ t: f.t, ...balanceFrame(f.world) }));
  const done = frames.filter((f) => f.assessed);
  const margins = done.map((f) => f.marginCm);
  const count = (s) => done.filter((f) => f.support === s).length;
  const leans = frames.filter((f) => f.lean);
  const gait = countSteps(src);
  return {
    frames,
    summary: {
      frames: frames.length,
      assessed: done.length,
      assessedPct: Math.round((done.length / Math.max(1, frames.length)) * 100),
      balancedPct: done.length ? Math.round((done.filter((f) => f.inside).length / done.length) * 100) : null,
      minMarginCm: margins.length ? Math.min(...margins) : null,
      support: { double: count('double'), left: count('left'), right: count('right') },
      maxLeanForward: leans.length ? Math.max(...leans.map((f) => f.lean.forward)) : null,
      maxLeanSide: leans.length ? Math.max(...leans.map((f) => Math.abs(f.lean.side))) : null,
      steps: gait.steps,
      cadenceSpm: gait.cadenceSpm,
      notAssessedReason: frames.find((f) => !f.assessed)?.reason ?? null,
    },
  };
}
