export const LIBRARY_SCHEMA = 'reference-library/1';

const round = (v, d = 4) => Math.round(v * 10 ** d) / 10 ** d;

/**
 * An anonymous reference library of things seen by the object tracker. It keeps numbers only:
 * for each class (label) how often it was seen, its typical size in the picture, and how often
 * a hand held it. It also keeps a capped list of samples (frame time, box, score) that the
 * COCO and YOLO exports use. No pictures are kept unless you add them yourself.
 *
 * Add frames with `observe(frame)`. Only each object's first sighting, then at most one sample
 * every `sampleEveryS` seconds per object, becomes a sample, so a still cup does not fill it.
 */
export class ReferenceLibrary {
  #classes = new Map();
  #samples = [];
  #lastSample = new Map();
  #seenIds = new Set();
  #opts;

  constructor({ maxSamples = 2000, sampleEveryS = 1 } = {}) {
    if (!(maxSamples > 0) || !(sampleEveryS >= 0)) throw new RangeError('maxSamples must be positive and sampleEveryS not negative');
    this.#opts = { maxSamples, sampleEveryS };
  }

  /** Records one tracker frame. Returns the samples it added (for capturing pictures, say). */
  observe(frame) {
    const added = [];
    for (const o of frame.objects ?? []) {
      let c = this.#classes.get(o.label);
      if (!c) {
        c = { label: o.label, sightings: 0, objects: new Set(), held: 0, sumW: 0, sumH: 0, sumScore: 0, firstT: frame.t, lastT: frame.t };
        this.#classes.set(o.label, c);
      }
      c.sightings += 1;
      c.objects.add(o.id);
      if (o.heldBy) c.held += 1;
      c.sumW += o.box.w;
      c.sumH += o.box.h;
      c.sumScore += o.score;
      c.lastT = frame.t;
      this.#seenIds.add(o.id);
      const last = this.#lastSample.get(o.id);
      if (last === undefined || frame.t - last >= this.#opts.sampleEveryS) {
        this.#lastSample.set(o.id, frame.t);
        const sample = { index: this.#samples.length, frameIndex: frame.index ?? null, t: frame.t, label: o.label, score: o.score, box: { ...o.box }, objectId: o.id, heldBy: Boolean(o.heldBy) };
        if (this.#samples.length < this.#opts.maxSamples) {
          this.#samples.push(sample);
          added.push(sample);
        }
      }
    }
    return added;
  }

  get sampleCount() {
    return this.#samples.length;
  }

  /** The newest sample, without copying the whole list. */
  get lastSample() {
    return this.#samples.at(-1) ?? null;
  }

  get samples() {
    return this.#samples.map((s) => ({ ...s, box: { ...s.box } }));
  }

  /** One row per class, most seen first. Sizes are fractions of the picture. */
  classes() {
    return [...this.#classes.values()]
      .map((c) => ({
        label: c.label,
        sightings: c.sightings,
        objects: c.objects.size,
        heldShare: round(c.held / c.sightings, 3),
        meanWidth: round(c.sumW / c.sightings),
        meanHeight: round(c.sumH / c.sightings),
        meanScore: round(c.sumScore / c.sightings, 3),
      }))
      .sort((a, b) => b.sightings - a.sightings || a.label.localeCompare(b.label));
  }

  toJSON() {
    return { schema: LIBRARY_SCHEMA, classes: this.classes(), samples: this.#samples };
  }

  clear() {
    this.#classes.clear();
    this.#samples = [];
    this.#lastSample.clear();
    this.#seenIds.clear();
  }
}

/** Reads a reference-library/1 file and returns the class table, or throws a readable error. */
export function readLibrary(text) {
  let data;
  try {
    data = typeof text === 'string' ? JSON.parse(text) : text;
  } catch {
    throw new RangeError('That file is not valid JSON');
  }
  if (data?.schema !== LIBRARY_SCHEMA) throw new RangeError(`Not a ${LIBRARY_SCHEMA} file (found "${data?.schema}")`);
  if (!Array.isArray(data.classes) || !data.classes.every((c) => typeof c.label === 'string' && Number.isFinite(c.sightings))) throw new RangeError('The class list is damaged');
  return data;
}
