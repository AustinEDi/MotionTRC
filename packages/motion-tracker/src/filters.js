const alpha = (cutoff, dt) => {
  const tau = 1 / (2 * Math.PI * cutoff);
  return 1 / (1 + tau / dt);
};

/**
 * One-Euro filter (Casiez et al.): low lag on fast moves, strong smoothing when still.
 * `t` is in seconds.
 */
export class OneEuroFilter {
  constructor({ minCutoff = 1.0, beta = 0.05, dCutoff = 1.0 } = {}) {
    this.minCutoff = minCutoff;
    this.beta = beta;
    this.dCutoff = dCutoff;
    this.reset();
  }

  reset() {
    this.t = null;
    this.x = 0;
    this.dx = 0;
  }

  filter(x, t) {
    if (this.t === null) {
      this.t = t;
      this.x = x;
      this.dx = 0;
      return x;
    }
    const dt = t - this.t;
    if (dt <= 0) return this.x;
    const dxRaw = (x - this.x) / dt;
    this.dx += alpha(this.dCutoff, dt) * (dxRaw - this.dx);
    const cutoff = this.minCutoff + this.beta * Math.abs(this.dx);
    this.x += alpha(cutoff, dt) * (x - this.x);
    this.t = t;
    return this.x;
  }
}

/** Smooths a list of landmarks ({x,y,z,v} or null) with one filter per axis per landmark. */
export class LandmarkSmoother {
  #filters = new Map();
  #options;
  #enabled;

  constructor(options = {}, enabled = true) {
    this.#options = options;
    this.#enabled = enabled;
  }

  smooth(landmarks, t) {
    if (!this.#enabled) return landmarks;
    return landmarks.map((p, i) => {
      if (!p) {
        this.#filters.delete(i); // restart cleanly when the landmark comes back
        return null;
      }
      let f = this.#filters.get(i);
      if (!f) {
        f = [new OneEuroFilter(this.#options), new OneEuroFilter(this.#options), new OneEuroFilter(this.#options)];
        this.#filters.set(i, f);
      }
      return { x: f[0].filter(p.x, t), y: f[1].filter(p.y, t), z: f[2].filter(p.z, t), v: p.v };
    });
  }
}
