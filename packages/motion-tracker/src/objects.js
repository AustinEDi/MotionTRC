import { assign } from './subject-tracker.js';

/** The 80 COCO classes in the order MediaPipe's EfficientDet model names them. */
export const COCO_LABELS = Object.freeze([
  'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat', 'traffic light',
  'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse', 'sheep', 'cow',
  'elephant', 'bear', 'zebra', 'giraffe', 'backpack', 'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee',
  'skis', 'snowboard', 'sports ball', 'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket', 'bottle',
  'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple', 'sandwich', 'orange',
  'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch', 'potted plant', 'bed',
  'dining table', 'toilet', 'tv', 'laptop', 'mouse', 'remote', 'keyboard', 'cell phone', 'microwave', 'oven',
  'toaster', 'sink', 'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush',
]);

const DEFAULTS = Object.freeze({
  every: 3, // run the object model on every Nth frame (it is the heaviest model)
  minScore: 0.4,
  ignore: ['person'], // people are tracked by the pose model
  minHits: 2, // frames before a new object gets an id
  maxAgeS: 1.5, // seconds an object can be hidden and keep its id
  maxCost: 0.9,
  smoothing: 0.6, // weight of the new box (1 = no smoothing)
});

export function resolveObjectOptions(o = {}) {
  const opts = { ...DEFAULTS, ...o };
  if (!(opts.every >= 1)) throw new RangeError('objects.every must be at least 1');
  return opts;
}

const centre = (b) => ({ x: b.x + b.w / 2, y: b.y + b.h / 2 });

/** Overlap of two { x, y, w, h } boxes (top-left origin), 0 to 1. */
export function boxIou(a, b) {
  const iw = Math.min(a.x + a.w, b.x + b.w) - Math.max(a.x, b.x);
  const ih = Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y);
  if (iw <= 0 || ih <= 0) return 0;
  const inter = iw * ih;
  return inter / (a.w * a.h + b.w * b.h - inter);
}

/**
 * Persistent anonymous ids for objects ("object_1"), never reused. A detection joins the track
 * with the same label that fits best (overlap and distance to the predicted box). Small and
 * thin things get a little extra slack because their boxes jitter more.
 *
 * detections: [{ label, score, box: { x, y, w, h } }] in 0..1 image space.
 */
export class ObjectTracker {
  #opts;
  #tracks = [];
  #next = 1;
  #lastT = null;

  constructor(options) {
    this.#opts = resolveObjectOptions(options);
  }

  get options() {
    return this.#opts;
  }

  update(detections, t) {
    const o = this.#opts;
    const dt = this.#lastT === null ? 0 : Math.max(0, t - this.#lastT);
    this.#lastT = t;
    const dets = detections.filter((d) => d.score >= o.minScore && !o.ignore.includes(d.label));
    for (const tr of this.#tracks) tr.pred = { ...tr.box, x: tr.box.x + tr.vx * dt, y: tr.box.y + tr.vy * dt };

    const matched = new Set();
    const used = new Set();
    if (this.#tracks.length && dets.length) {
      const cost = this.#tracks.map((tr) =>
        dets.map((d) => {
          if (d.label !== tr.label) return 1;
          const iou = boxIou(tr.pred, d.box);
          const a = centre(tr.pred);
          const b = centre(d.box);
          const reach = Math.max(tr.pred.w, tr.pred.h, d.box.w, d.box.h);
          const near = Math.max(0, 1 - Math.hypot(a.x - b.x, a.y - b.y) / (reach * 1.5));
          return 1 - (0.6 * iou + 0.4 * near);
        }),
      );
      for (const { row, col } of assign(cost)) {
        if (cost[row][col] > o.maxCost) continue;
        const tr = this.#tracks[row];
        const d = dets[col];
        const k = o.smoothing;
        const nb = { x: tr.box.x + (d.box.x - tr.box.x) * k, y: tr.box.y + (d.box.y - tr.box.y) * k, w: tr.box.w + (d.box.w - tr.box.w) * k, h: tr.box.h + (d.box.h - tr.box.h) * k };
        if (dt > 0) {
          tr.vx = 0.5 * tr.vx + 0.5 * ((nb.x - tr.box.x) / dt);
          tr.vy = 0.5 * tr.vy + 0.5 * ((nb.y - tr.box.y) / dt);
        }
        tr.box = nb;
        tr.score = d.score;
        tr.hits += 1;
        tr.seen = t;
        tr.visible = true;
        matched.add(row);
        used.add(col);
      }
    }
    dets.forEach((d, i) => {
      if (used.has(i)) return;
      this.#tracks.push({ id: null, label: d.label, box: { ...d.box }, pred: { ...d.box }, vx: 0, vy: 0, score: d.score, hits: 1, seen: t, visible: true, born: t });
    });
    this.#tracks.forEach((tr, i) => {
      if (!matched.has(i) && tr.seen !== t) tr.visible = false;
    });

    const entered = [];
    const exited = [];
    for (const tr of this.#tracks) {
      if (tr.id === null && tr.hits >= o.minHits) {
        tr.id = `object_${this.#next}`;
        this.#next += 1;
        entered.push(tr.id);
      }
    }
    this.#tracks = this.#tracks.filter((tr) => {
      const alive = t - tr.seen <= o.maxAgeS;
      if (!alive && tr.id) exited.push(tr.id);
      return alive;
    });
    const objects = this.#tracks
      .filter((tr) => tr.id && tr.visible)
      .map((tr) => ({ id: tr.id, label: tr.label, score: tr.score, box: { ...tr.box }, heldBy: null }))
      .sort((a, b) => Number(a.id.slice(7)) - Number(b.id.slice(7)));
    return { objects, entered, exited };
  }
}

const inside = (p, b, margin) => p.x >= b.x - margin && p.x <= b.x + b.w + margin && p.y >= b.y - margin && p.y <= b.y + b.h + margin;

/**
 * Marks which person is holding each object: a hand (or the pose wrist) inside the object's box,
 * widened by 20 percent. When several are close the nearest to the box centre wins.
 * Changes `objects` in place and returns it.
 */
export function assignHolders(objects, subjects) {
  for (const o of objects) {
    const margin = Math.max(o.box.w, o.box.h) * 0.2;
    const c = centre(o.box);
    let best = null;
    for (const s of subjects) {
      for (const [side, wristIndex] of [['left', 15], ['right', 16]]) {
        const hand = s.hands?.[side];
        const pts = [];
        if (hand) {
          pts.push(hand.image[0]);
          pts.push({ x: hand.image.reduce((a, p) => a + p.x, 0) / hand.image.length, y: hand.image.reduce((a, p) => a + p.y, 0) / hand.image.length });
        } else if (s.visible?.[wristIndex] ?? Boolean(s.image[wristIndex])) pts.push(s.image[wristIndex]);
        for (const p of pts) {
          if (!p || !inside(p, o.box, margin)) continue;
          const d = Math.hypot(p.x - c.x, p.y - c.y);
          if (!best || d < best.d) best = { d, subject: s.id, hand: side };
        }
      }
    }
    o.heldBy = best ? { subject: best.subject, hand: best.hand } : null;
  }
  return objects;
}
