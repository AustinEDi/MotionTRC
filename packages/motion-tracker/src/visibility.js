import { REGIONS } from './regions.js';

/**
 * Decides, landmark by landmark, whether a body part is really in view. Pose models invent
 * positions for legs or arms that are off screen or hidden, with a low visibility score. This gate
 * hides those, with hysteresis so a landmark near the threshold does not flicker.
 *
 * on: score needed to appear. off: score below which it disappears. margin: how far outside the
 * image (as a fraction) still counts as in frame. smoothing: weight of the previous score (0 to 1).
 */
export class VisibilityGate {
  #score = [];
  #on = [];
  #opts;

  constructor({ on = 0.6, off = 0.4, margin = 0.05, smoothing = 0.5 } = {}) {
    if (!(off <= on)) throw new RangeError('off must not be above on');
    this.#opts = { on, off, margin, smoothing };
  }

  /** image: normalised landmarks. Returns an array of booleans, one per landmark. */
  update(image) {
    const { on, off, margin, smoothing } = this.#opts;
    return image.map((p, i) => {
      if (!p) {
        this.#score[i] = 0;
        this.#on[i] = false;
        return false;
      }
      const inFrame = p.x >= -margin && p.x <= 1 + margin && p.y >= -margin && p.y <= 1 + margin;
      const raw = inFrame ? p.v ?? 1 : 0;
      const prev = this.#score[i];
      const s = prev === undefined || !inFrame ? raw : smoothing * prev + (1 - smoothing) * raw;
      this.#score[i] = s;
      const was = this.#on[i] ?? false;
      const now = !inFrame ? false : was ? s >= off : s >= on;
      this.#on[i] = now;
      return now;
    });
  }
}

/** Regions with at least `share` of their pose landmarks in view, among the selected regions. */
export function visibleRegions(visible, regions, share = 0.6) {
  return regions.filter((r) => {
    const idx = REGIONS[r].pose;
    return idx.filter((i) => visible[i]).length / idx.length >= share;
  });
}
