/**
 * Persistent anonymous ids for people across frames.
 *
 * Detectors return people in arbitrary order each frame. This matches them to existing
 * tracks (constant-velocity prediction, box overlap, centre distance, and a body-proportion
 * cue), solved optimally with the Hungarian algorithm. A person who drops out for a short time
 * gets the same id back. Ids are anonymous ("person_1") and are never reused.
 */

const DEFAULTS = Object.freeze({
  minHits: 1, // frames before a new person gets an id (raise it to ignore one-frame ghosts)
  maxAgeS: 1.0, // seconds a person can be missing and still keep their id
  maxCost: 0.85, // matches costing more than this are rejected
  sigWeight: 0.25, // weight of the body-proportion cue
});

// ---- geometry ---------------------------------------------------------------------------

/** Box around the visible landmarks, or null when fewer than 4 are visible. */
export function bboxOf(landmarks, minVisibility = 0.3) {
  let x0 = Infinity;
  let y0 = Infinity;
  let x1 = -Infinity;
  let y1 = -Infinity;
  let n = 0;
  for (const p of landmarks) {
    if (!p || (p.v ?? 1) < minVisibility) continue;
    n += 1;
    if (p.x < x0) x0 = p.x;
    if (p.x > x1) x1 = p.x;
    if (p.y < y0) y0 = p.y;
    if (p.y > y1) y1 = p.y;
  }
  if (n < 4) return null;
  return { cx: (x0 + x1) / 2, cy: (y0 + y1) / 2, w: Math.max(x1 - x0, 1e-4), h: Math.max(y1 - y0, 1e-4) };
}

export function iou(a, b) {
  const ax0 = a.cx - a.w / 2;
  const ax1 = a.cx + a.w / 2;
  const ay0 = a.cy - a.h / 2;
  const ay1 = a.cy + a.h / 2;
  const bx0 = b.cx - b.w / 2;
  const bx1 = b.cx + b.w / 2;
  const by0 = b.cy - b.h / 2;
  const by1 = b.cy + b.h / 2;
  const iw = Math.min(ax1, bx1) - Math.max(ax0, bx0);
  const ih = Math.min(ay1, by1) - Math.max(ay0, by0);
  if (iw <= 0 || ih <= 0) return 0;
  const inter = iw * ih;
  return inter / (a.w * a.h + b.w * b.h - inter);
}

const dist = (a, b) => Math.hypot(a.x - b.x, a.y - b.y, a.z - b.z);
const mid = (a, b) => ({ x: (a.x + b.x) / 2, y: (a.y + b.y) / 2, z: (a.z + b.z) / 2 });

/**
 * Scale-free body proportions from world landmarks: shoulder width, hip width and thigh
 * length, each divided by torso length. Null when a landmark is missing or dim.
 */
export function signature(world, minVisibility = 0.5) {
  if (!world) return null;
  const need = [11, 12, 23, 24, 25, 26];
  if (!need.every((i) => world[i] && (world[i].v ?? 1) >= minVisibility)) return null;
  const torso = dist(mid(world[11], world[12]), mid(world[23], world[24]));
  if (torso < 1e-6) return null;
  return [
    dist(world[11], world[12]) / torso,
    dist(world[23], world[24]) / torso,
    (dist(world[23], world[25]) + dist(world[24], world[26])) / 2 / torso,
  ];
}

/** 0 for identical proportions, rising to 1 for clearly different bodies. */
export function signatureDistance(a, b) {
  if (!a || !b) return 0; // no evidence either way
  let sum = 0;
  for (let i = 0; i < a.length; i += 1) sum += Math.abs(a[i] - b[i]) / ((a[i] + b[i]) / 2 || 1);
  return Math.min(1, (sum / a.length) * 4);
}

// ---- assignment (Hungarian algorithm, rectangular) ---------------------------------------

/** Minimum-cost assignment. Returns [{ row, col }]. Costs must be finite. */
export function assign(cost) {
  const n = cost.length;
  if (n === 0 || cost[0].length === 0) return [];
  const transposed = n > cost[0].length;
  const a = transposed ? cost[0].map((_, c) => cost.map((row) => row[c])) : cost;
  const R = a.length;
  const C = a[0].length; // R <= C
  const u = new Array(R + 1).fill(0);
  const v = new Array(C + 1).fill(0);
  const p = new Array(C + 1).fill(0);
  const way = new Array(C + 1).fill(0);
  for (let i = 1; i <= R; i += 1) {
    p[0] = i;
    let j0 = 0;
    const minv = new Array(C + 1).fill(Infinity);
    const used = new Array(C + 1).fill(false);
    do {
      used[j0] = true;
      const i0 = p[j0];
      let delta = Infinity;
      let j1 = 0;
      for (let j = 1; j <= C; j += 1) {
        if (used[j]) continue;
        const cur = a[i0 - 1][j - 1] - u[i0] - v[j];
        if (cur < minv[j]) {
          minv[j] = cur;
          way[j] = j0;
        }
        if (minv[j] < delta) {
          delta = minv[j];
          j1 = j;
        }
      }
      for (let j = 0; j <= C; j += 1) {
        if (used[j]) {
          u[p[j]] += delta;
          v[j] -= delta;
        } else {
          minv[j] -= delta;
        }
      }
      j0 = j1;
    } while (p[j0] !== 0);
    do {
      const j1 = way[j0];
      p[j0] = p[j1];
      j0 = j1;
    } while (j0 !== 0);
  }
  const out = [];
  for (let j = 1; j <= C; j += 1) {
    if (p[j] === 0) continue;
    out.push(transposed ? { row: j - 1, col: p[j] - 1 } : { row: p[j] - 1, col: j - 1 });
  }
  return out;
}

// ---- tracker ----------------------------------------------------------------------------

const ALPHA = 0.6; // position gain
const BETA = 0.25; // velocity gain

export class SubjectTracker {
  #opts;
  #tracks = [];
  #lastT = null;
  #nextId = 1;

  constructor(options = {}) {
    this.#opts = { ...DEFAULTS, ...options };
  }

  reset() {
    this.#tracks = [];
    this.#lastT = null;
  }

  /** Ids of people currently being followed (including briefly missing ones). */
  get ids() {
    return this.#tracks.filter((t) => t.id).map((t) => t.id);
  }

  /**
   * detections: [{ image, world }] from the detector. t: seconds, increasing.
   * Returns { assignments: [{ index, id }], entered: [ids], exited: [ids] }. `id` is null for
   * detections that are not yet confirmed or have too few visible landmarks.
   */
  update(detections, t) {
    const o = this.#opts;
    const dt = this.#lastT === null ? 0 : Math.max(t - this.#lastT, 1e-3);
    this.#lastT = t;

    for (const tr of this.#tracks) {
      tr.pred = { cx: tr.cx + tr.vx * dt, cy: tr.cy + tr.vy * dt, w: tr.w, h: tr.h };
    }

    const dets = [];
    detections.forEach((d, index) => {
      const box = bboxOf(d.image);
      if (box) dets.push({ index, box, sig: signature(d.world) });
    });

    // match
    const matched = new Map(); // track -> det
    const usedDets = new Set();
    if (this.#tracks.length > 0 && dets.length > 0) {
      const BIG = 1e6;
      const cost = this.#tracks.map((tr) =>
        dets.map((d) => {
          const c = this.#cost(tr, d, o);
          return c > o.maxCost ? BIG : c;
        }),
      );
      for (const { row, col } of assign(cost)) {
        if (cost[row][col] >= 1e6) continue;
        matched.set(this.#tracks[row], dets[col]);
        usedDets.add(col);
      }
    }

    const entered = [];
    const exited = [];
    const idOf = new Map(); // detection index -> id

    for (const [tr, d] of matched) {
      this.#correct(tr, d, dt);
      tr.hits += 1;
      tr.lastSeenT = t;
      tr.sig = tr.sig && d.sig ? tr.sig.map((v, i) => 0.9 * v + 0.1 * d.sig[i]) : d.sig ?? tr.sig;
      if (!tr.id && tr.hits >= o.minHits) {
        tr.id = `person_${this.#nextId++}`;
        entered.push(tr.id);
      }
      if (tr.id) idOf.set(d.index, tr.id);
    }

    // unmatched tracks: coast, then drop
    const keep = [];
    for (const tr of this.#tracks) {
      if (matched.has(tr)) {
        keep.push(tr);
        continue;
      }
      tr.cx = tr.pred.cx;
      tr.cy = tr.pred.cy;
      tr.vx *= 0.85;
      tr.vy *= 0.85;
      if (!tr.id) continue; // a tentative track that was missed is a ghost
      if (t - tr.lastSeenT > o.maxAgeS) {
        exited.push(tr.id);
        continue;
      }
      keep.push(tr);
    }
    this.#tracks = keep;

    // new tracks
    dets.forEach((d, col) => {
      if (usedDets.has(col)) return;
      const tr = {
        id: null,
        cx: d.box.cx, cy: d.box.cy, w: d.box.w, h: d.box.h,
        vx: 0, vy: 0, hits: 1, lastSeenT: t, sig: d.sig, pred: null,
      };
      if (o.minHits <= 1) {
        tr.id = `person_${this.#nextId++}`;
        entered.push(tr.id);
        idOf.set(d.index, tr.id);
      }
      this.#tracks.push(tr);
    });

    const assignments = detections.map((_, index) => ({ index, id: idOf.get(index) ?? null }));
    return { assignments, entered, exited };
  }

  #cost(tr, d, o) {
    const overlap = iou(tr.pred, d.box);
    const diag = Math.hypot(tr.pred.w, tr.pred.h) || 1;
    const dn = Math.min(1, Math.hypot(tr.pred.cx - d.box.cx, tr.pred.cy - d.box.cy) / diag);
    return 0.6 * (1 - overlap) + 0.4 * dn + o.sigWeight * signatureDistance(tr.sig, d.sig);
  }

  #correct(tr, d, dt) {
    const p = tr.pred;
    const rx = d.box.cx - p.cx;
    const ry = d.box.cy - p.cy;
    tr.cx = p.cx + ALPHA * rx;
    tr.cy = p.cy + ALPHA * ry;
    if (dt > 0) {
      tr.vx += (BETA / dt) * rx;
      tr.vy += (BETA / dt) * ry;
    }
    tr.w += 0.5 * (d.box.w - tr.w);
    tr.h += 0.5 * (d.box.h - tr.h);
  }
}
