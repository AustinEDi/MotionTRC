/** Tiny event emitter. `on` returns an unsubscribe function. */
export class Emitter {
  #handlers = new Map();

  on(name, fn) {
    if (typeof fn !== 'function') throw new TypeError('Handler must be a function');
    if (!this.#handlers.has(name)) this.#handlers.set(name, new Set());
    this.#handlers.get(name).add(fn);
    return () => this.off(name, fn);
  }

  off(name, fn) {
    this.#handlers.get(name)?.delete(fn);
  }

  emit(name, payload) {
    for (const fn of [...(this.#handlers.get(name) ?? [])]) {
      try {
        fn(payload);
      } catch (err) {
        // A broken listener must never stop the tracker.
        if (name === 'error') console.error(err);
        else this.emit('error', err);
      }
    }
  }
}
