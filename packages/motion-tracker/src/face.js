import { OneEuroFilter } from './filters.js';

const deg = (r) => (r * 180) / Math.PI;
const rad = (d) => (d * Math.PI) / 180;

/**
 * Head pose in degrees from a 4x4 column-major transform (MediaPipe's facial transformation
 * matrix). Order is yaw (about y), then pitch (about x), then roll (about z). The signs follow
 * the model's matrix. Returns null for a missing or degenerate matrix.
 */
export function headPoseFromMatrix(m) {
  if (!m || m.length < 16 || m.some((v) => !Number.isFinite(v))) return null;
  const r02 = m[8];
  const r22 = m[10];
  const r12 = m[9];
  const r10 = m[1];
  const r11 = m[5];
  return {
    yaw: deg(Math.atan2(r02, r22)),
    pitch: deg(Math.asin(Math.max(-1, Math.min(1, -r12)))),
    roll: deg(Math.atan2(r10, r11)),
  };
}

/** Inverse of headPoseFromMatrix, used by the simulated face detector and tests. */
export function matrixFromHeadPose({ yaw = 0, pitch = 0, roll = 0 }) {
  const [cy, sy] = [Math.cos(rad(yaw)), Math.sin(rad(yaw))];
  const [cp, sp] = [Math.cos(rad(pitch)), Math.sin(rad(pitch))];
  const [cr, sr] = [Math.cos(rad(roll)), Math.sin(rad(roll))];
  const R = [
    [cy * cr + sy * sp * sr, -cy * sr + sy * sp * cr, sy * cp],
    [cp * sr, cp * cr, -sp],
    [-sy * cr + cy * sp * sr, sy * sr + cy * sp * cr, cy * cp],
  ];
  const m = new Array(16).fill(0);
  for (let r = 0; r < 3; r += 1) for (let c = 0; c < 3; c += 1) m[c * 4 + r] = R[r][c];
  m[15] = 1;
  return m;
}

/** The point used to match a face to a person: the nose tip (face mesh 1), else the first point. */
const anchorOf = (face) => face.image?.[1] ?? face.image?.[0] ?? null;

/**
 * Gives each detected face to the person whose pose nose (landmark 0) is closest.
 * Returns an array parallel to people holding a face index or null.
 */
export function assignFaces(people, faces, maxDist = 0.15) {
  const pairs = [];
  people.forEach((p, pi) => {
    const nose = p.image?.[0];
    if (!nose) return;
    faces.forEach((f, fi) => {
      const a = anchorOf(f);
      if (!a) return;
      const d = Math.hypot(nose.x - a.x, nose.y - a.y);
      if (d <= maxDist) pairs.push({ d, pi, fi });
    });
  });
  pairs.sort((a, b) => a.d - b.d);
  const result = people.map(() => null);
  const used = new Set();
  for (const { pi, fi } of pairs) {
    if (result[pi] !== null || used.has(fi)) continue;
    result[pi] = fi;
    used.add(fi);
  }
  return result;
}

/** One-Euro smoothing for a face: every blendshape weight and the three head angles. */
export class FaceSmoother {
  #filters = new Map();
  #options;
  #enabled;

  constructor(options = {}, enabled = true) {
    this.#options = { minCutoff: 2, beta: 0.5, ...options };
    this.#enabled = enabled;
  }

  #f(key, value, t) {
    let f = this.#filters.get(key);
    if (!f) {
      f = new OneEuroFilter(this.#options);
      this.#filters.set(key, f);
    }
    return f.filter(value, t);
  }

  smooth({ blendshapes, head }, t) {
    if (!this.#enabled) return { blendshapes, head };
    const out = {};
    for (const [k, v] of Object.entries(blendshapes)) out[k] = Math.max(0, Math.min(1, this.#f(k, v, t)));
    const h = head ? { yaw: this.#f('yaw', head.yaw, t), pitch: this.#f('pitch', head.pitch, t), roll: this.#f('roll', head.roll, t) } : null;
    return { blendshapes: out, head: h };
  }
}

const clamp01 = (v) => Math.max(0, Math.min(1, v));
const avg = (...v) => v.reduce((a, b) => a + b, 0) / v.length;

/** The 52 blendshape names grouped by the part of the face they move. */
export function groupBlendshapes(bs) {
  const groups = { eyes: {}, brows: {}, jaw: {}, mouth: {}, cheeks: {}, nose: {} };
  for (const [k, v] of Object.entries(bs ?? {})) {
    const g = k.startsWith('eye') ? 'eyes' : k.startsWith('brow') ? 'brows' : k.startsWith('jaw') ? 'jaw' : k.startsWith('mouth') ? 'mouth' : k.startsWith('cheek') ? 'cheeks' : k.startsWith('nose') ? 'nose' : null;
    if (g) groups[g][k] = v;
  }
  return groups;
}

/**
 * Plain measures from the blendshapes, each 0 to 1 unless noted: eye openness, blink, mouth open,
 * smile, frown, pucker, brow raise and lower, cheek puff, and gaze (-1 to 1; x is positive when the
 * person looks to their own left, y positive when they look up). `expression` is a rough label for
 * display, not an emotion reading.
 */
export function faceSummary(bs) {
  const g = (k) => bs?.[k] ?? 0;
  const out = {
    eyeOpen: { left: clamp01(1 - g('eyeBlinkLeft')), right: clamp01(1 - g('eyeBlinkRight')) },
    blink: Math.max(g('eyeBlinkLeft'), g('eyeBlinkRight')),
    mouthOpen: g('jawOpen'),
    smile: avg(g('mouthSmileLeft'), g('mouthSmileRight')),
    frown: avg(g('mouthFrownLeft'), g('mouthFrownRight')),
    pucker: Math.max(g('mouthPucker'), g('mouthFunnel')),
    browRaise: avg(g('browInnerUp'), g('browOuterUpLeft'), g('browOuterUpRight')),
    browDown: avg(g('browDownLeft'), g('browDownRight')),
    cheekPuff: g('cheekPuff'),
    gaze: {
      x: Math.max(-1, Math.min(1, (g('eyeLookOutLeft') + g('eyeLookInRight') - g('eyeLookInLeft') - g('eyeLookOutRight')) / 2)),
      y: Math.max(-1, Math.min(1, (g('eyeLookUpLeft') + g('eyeLookUpRight') - g('eyeLookDownLeft') - g('eyeLookDownRight')) / 2)),
    },
  };
  out.expression =
    out.blink > 0.6 ? 'blinking'
      : out.mouthOpen > 0.4 && out.browRaise > 0.4 ? 'surprised'
        : out.smile > 0.45 ? 'smiling'
          : out.mouthOpen > 0.3 ? 'mouth open'
            : out.frown > 0.4 ? 'frowning'
              : out.browDown > 0.5 ? 'brows down'
                : 'neutral';
  return out;
}
