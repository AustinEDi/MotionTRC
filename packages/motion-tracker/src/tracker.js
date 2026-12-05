import { ObjectTracker, assignHolders } from './objects.js';
import { VisibilityGate, visibleRegions } from './visibility.js';
import { Emitter } from './emitter.js';
import { ALL_REGIONS, applyMask, modelsNeeded, normalizeRegions } from './regions.js';
import { LandmarkSmoother } from './filters.js';
import { jointAngles } from './angles.js';
import { Calibration } from './calibration.js';
import { SubjectTracker } from './subject-tracker.js';
import { assignHands, handAngles } from './hands.js';
import { FaceSmoother, assignFaces, headPoseFromMatrix } from './face.js';
import { FRAME_SCHEMA, UNITS, buildFrame, buildSubject } from './frame.js';

export const TRACKER_VERSION = '0.4.0';

const defaultSchedule = (cb) =>
  typeof requestAnimationFrame === 'function' ? requestAnimationFrame(cb) : setTimeout(cb, 33);
const defaultCancel = (h) =>
  typeof cancelAnimationFrame === 'function' ? cancelAnimationFrame(h) : clearTimeout(h);

/**
 * Creates a motion tracker.
 *
 * detector: { detect(input, tsMs) -> [{ image, world }], init?(), close?() }
 * source:   optional { video?, start?(), stop?() }. Without a video the loop runs on a timer.
 *
 * handDetector: optional { detect(input, tsMs) -> [{ image, world }] with 21 landmarks per hand }.
 *   It runs only while the 'hands' region is selected, and each hand is given to the person
 *   whose pose wrist is nearest. Subjects then carry `hands: { left, right }`.
 * faceDetector: optional { detect(input, tsMs) -> [{ image, blendshapes, matrix }] }. It runs only
 *   while the 'face' region is selected. Each face goes to the person whose pose nose is nearest, and
 *   subjects then carry `face: null | { blendshapes, head: {yaw,pitch,roll}, anchor }`.
 *   faceLandmarks: true also keeps the full face mesh (478 points) in live frames. Recordings never keep it.
 * visibility: { on, off, margin, smoothing } for the gate that hides landmarks that are off screen or
 *   hidden (see VisibilityGate), or false to turn it off. Subjects carry `visible` (a boolean per pose
 *   landmark) and `parts` (the regions in view); hidden points are null in `world` and in the angles.
 * objectDetector: optional { detect(input, tsMs) -> [{ label, score, box: {x,y,w,h} }] } (0..1, top-left
 *   origin). It runs on every `objects.every`th frame and frames then carry `objects`: [{ id, label,
 *   score, box, heldBy: null | { subject, hand } }] with persistent anonymous ids ("object_1").
 *   objects: { every, minScore, ignore, minHits, maxAgeS } (see ObjectTracker).
 * subjects: options for the person tracker { minHits, maxAgeS, maxCost, sigWeight }.
 *
 * Events: 'frame' (motion-frame/1), 'status', 'regions', 'calibration', 'selected',
 * 'subject-enter' and 'subject-exit' ({ id, t }), 'object-enter' ({ id, label, t }) and 'object-exit', 'ended', 'error'.
 */
export function createTracker({
  detector,
  handDetector = null,
  faceDetector = null,
  objectDetector = null,
  objects = {},
  faceLandmarks = false,
  visibility = {},
  source = null,
  regions,
  smoothing = {},
  subjects = {},
  calibration = new Calibration(),
  schedule = defaultSchedule,
  cancel = defaultCancel,
} = {}) {
  if (!detector || typeof detector.detect !== 'function') {
    throw new TypeError('createTracker needs a detector with a detect() method');
  }
  return new MotionTracker({ detector, handDetector, faceDetector, objectDetector, objects, faceLandmarks, visibility, source, regions, smoothing, subjects, calibration, schedule, cancel });
}

class MotionTracker {
  #detector;
  #handDetector;
  #faceDetector;
  #objectDetector;
  #objectTracker;
  #objectEvery = 1;
  #objectTick = 0;
  #lastObjects = [];
  #faceLandmarks;
  #visibility;
  #gates = new Map();
  #source;
  #regions;
  #smoothing;
  #calibration;
  #schedule;
  #cancel;
  #emitter = new Emitter();
  #smoothers = new Map();
  #faceSmoothers = new Map();
  #status = 'idle';
  #handle = null;
  #busy = false;
  #lastVideoTime = -1;
  #t0 = null;
  #index = 0;
  #latest = null;
  #lastRawWorld = null;
  #recorded = null;
  #subjects;
  #selected = null;

  constructor({ detector, handDetector, faceDetector, objectDetector, objects, faceLandmarks, visibility, source, regions, smoothing, subjects, calibration, schedule, cancel }) {
    this.#subjects = new SubjectTracker(subjects);
    this.#detector = detector;
    this.#handDetector = handDetector;
    this.#faceDetector = faceDetector;
    this.#faceLandmarks = faceLandmarks;
    this.#objectDetector = objectDetector;
    if (objectDetector) {
      this.#objectTracker = new ObjectTracker(objects);
      this.#objectEvery = this.#objectTracker.options.every;
    }
    this.#visibility = visibility;
    this.#source = source;
    this.#regions = normalizeRegions(regions);
    this.#smoothing = smoothing;
    this.#calibration = calibration;
    this.#schedule = schedule;
    this.#cancel = cancel;
  }

  // ---- events ---------------------------------------------------------------
  on(name, fn) {
    return this.#emitter.on(name, fn);
  }

  off(name, fn) {
    this.#emitter.off(name, fn);
  }

  // ---- state ----------------------------------------------------------------
  get status() {
    return this.#status;
  }

  get regions() {
    return [...this.#regions];
  }

  get modelsNeeded() {
    return [...modelsNeeded(this.#regions)];
  }

  get latest() {
    return this.#latest;
  }

  get scale() {
    return this.#calibration.scale;
  }

  #setStatus(status) {
    this.#status = status;
    this.#emitter.emit('status', status);
  }

  // ---- configuration --------------------------------------------------------
  setRegions(regions) {
    this.#regions = normalizeRegions(regions);
    this.#emitter.emit('regions', this.regions);
    return this.regions;
  }

  /** The person to retarget (an id such as "person_1"), or null to follow nobody in particular. */
  get selected() {
    return this.#selected;
  }

  selectSubject(id) {
    if (id !== null && !/^person_\d+$/.test(String(id))) {
      throw new RangeError(`Subject ids look like "person_1", got "${id}"`);
    }
    this.#selected = id;
    this.#emitter.emit('selected', id);
    return id;
  }

  /** Ids of the people currently followed, including anyone briefly out of view. */
  get subjectIds() {
    return this.#subjects.ids;
  }

  /** Corrects the cm scale from the person's real arm lengths. Needs a person in view. */
  calibrate({ upperArmCm, forearmCm, side = 'right' } = {}) {
    if (!this.#lastRawWorld) throw new Error('No person has been seen yet, so there is nothing to calibrate against');
    const scale = this.#calibration.fromArm(this.#lastRawWorld, upperArmCm, forearmCm, side);
    this.#emitter.emit('calibration', { scale, source: this.#calibration.source });
    return scale;
  }

  // ---- processing -----------------------------------------------------------
  /** Processes one frame. Called by the loop, and directly in tests. */
  async tick(tsMs = performance.now(), input = this.#source?.video) {
    const detections = await this.#detector.detect(input, tsMs);
    this.#t0 ??= tsMs;
    const t = (tsMs - this.#t0) / 1000;
    // Persistent ids are matched on the unmasked detections, so a region choice never changes who is who.
    const { assignments, entered, exited } = this.#subjects.update(detections, t);
    const people = assignments
      .filter((a) => a.id)
      .map((a) => ({ id: a.id, d: detections[a.index] }))
      .sort((a, b) => Number(a.id.slice(7)) - Number(b.id.slice(7)));
    const handsByPerson = await this.#detectHands(people, input, tsMs);
    const facesByPerson = await this.#detectFaces(people, input, tsMs);
    const subjects = people.map(({ id, d }, i) => this.#buildSubject(d, id, t, handsByPerson?.[i], facesByPerson?.[i]));
    const chosen = people.find((p) => p.id === this.#selected) ?? people[0];
    if (chosen) this.#lastRawWorld = chosen.d.world ?? null;
    for (const id of exited) {
      for (const key of [id, `${id}:left`, `${id}:right`]) this.#smoothers.delete(key);
      this.#faceSmoothers.delete(`${id}:face`);
      this.#gates.delete(id);
    }
    for (const id of entered) this.#emitter.emit('subject-enter', { id, t });
    for (const id of exited) this.#emitter.emit('subject-exit', { id, t });
    let objects;
    if (this.#objectDetector) {
      objects = await this.#trackObjects(input, tsMs, t);
      assignHolders(objects, subjects);
    }
    const frame = buildFrame({ index: this.#index, t, regions: this.#regions, subjects, selected: this.#selected, objects });
    this.#index += 1;
    this.#latest = frame;
    this.#recorded?.push(withoutMesh(frame));
    this.#emitter.emit('frame', frame);
    return frame;
  }

  async #trackObjects(input, tsMs, t) {
    // The object model is the heaviest, so it runs on some frames only; the others reuse its result.
    if (this.#objectTick % this.#objectEvery === 0) {
      const { objects, entered, exited } = this.#objectTracker.update(await this.#objectDetector.detect(input, tsMs), t);
      this.#lastObjects = objects;
      for (const id of entered) this.#emitter.emit('object-enter', { id, label: objects.find((o) => o.id === id)?.label ?? null, t });
      for (const id of exited) this.#emitter.emit('object-exit', { id, t });
    }
    this.#objectTick += 1;
    return this.#lastObjects.map((o) => ({ ...o, box: { ...o.box }, heldBy: null }));
  }

  async #detectHands(people, input, tsMs) {
    if (!this.#handDetector || !this.#regions.includes('hands')) return null;
    const hands = await this.#handDetector.detect(input, tsMs);
    const owner = assignHands(people.map((p) => p.d), hands);
    return owner.map((o) => ({ left: hands[o.left] ?? null, right: hands[o.right] ?? null }));
  }

  async #detectFaces(people, input, tsMs) {
    if (!this.#faceDetector || !this.#regions.includes('face')) return null;
    const faces = await this.#faceDetector.detect(input, tsMs);
    return assignFaces(people.map((p) => p.d), faces).map((fi) => (fi === null ? null : faces[fi]));
  }

  #buildFace(id, raw, t) {
    const key = `${id}:face`;
    if (!raw) {
      this.#faceSmoothers.delete(key); // restart cleanly when the face comes back
      return null;
    }
    if (!this.#faceSmoothers.has(key)) this.#faceSmoothers.set(key, new FaceSmoother(this.#smoothing || {}, this.#smoothing !== false));
    const { blendshapes, head } = this.#faceSmoothers.get(key).smooth({ blendshapes: raw.blendshapes, head: headPoseFromMatrix(raw.matrix) }, t);
    const a = raw.image[1] ?? raw.image[0];
    const face = { blendshapes, head, anchor: { x: a.x, y: a.y } };
    if (this.#faceLandmarks) face.landmarks = raw.image;
    return face;
  }

  #buildHand(id, side, hand, t) {
    const key = `${id}:${side}`;
    if (!hand) {
      this.#smoothers.delete(key); // restart cleanly when the hand comes back
      return null;
    }
    const sm = this.#smoothersFor(key);
    const image = sm.image.smooth(hand.image, t);
    const world = sm.world.smooth(this.#calibration.apply(hand.world), t);
    return { image, world, angles: handAngles(world) };
  }

  #smoothersFor(id) {
    if (!this.#smoothers.has(id)) {
      const enabled = this.#smoothing !== false;
      const opts = enabled ? this.#smoothing : {};
      this.#smoothers.set(id, { image: new LandmarkSmoother(opts, enabled), world: new LandmarkSmoother(opts, enabled) });
    }
    return this.#smoothers.get(id);
  }

  #visibleFor(id, image) {
    if (this.#visibility === false) return image.map(Boolean);
    if (!this.#gates.has(id)) this.#gates.set(id, new VisibilityGate(this.#visibility));
    return this.#gates.get(id).update(image);
  }

  #buildSubject(d, id, t, rawHands, rawFace) {
    const sm = this.#smoothersFor(id);
    const image = sm.image.smooth(applyMask(d.image, this.#regions), t);
    const seen = this.#visibleFor(id, d.image);
    const visible = image.map((p, i) => Boolean(p) && seen[i]);
    const worldAll = d.world ? sm.world.smooth(applyMask(this.#calibration.apply(d.world), this.#regions), t) : null;
    const world = worldAll ? worldAll.map((p, i) => (visible[i] ? p : null)) : null;
    const hands = rawHands
      ? { left: this.#buildHand(id, 'left', rawHands.left, t), right: this.#buildHand(id, 'right', rawHands.right, t) }
      : undefined;
    return buildSubject({
      id,
      image,
      world,
      angles: world ? jointAngles(world) : {},
      hands,
      face: rawFace === undefined ? undefined : this.#buildFace(id, rawFace, t),
      visible,
      parts: visibleRegions(visible, ALL_REGIONS),
    });
  }

  // ---- lifecycle ------------------------------------------------------------
  async start() {
    if (this.#status === 'running' || this.#status === 'loading') return;
    this.#setStatus('loading');
    try {
      await this.#detector.init?.();
      await this.#handDetector?.init?.();
      await this.#faceDetector?.init?.();
      await this.#objectDetector?.init?.();
      await this.#source?.start?.();
    } catch (err) {
      this.#fail(err);
      throw err;
    }
    this.#t0 = null;
    this.#lastVideoTime = -1;
    this.#setStatus('running');
    await this.#loop();
  }

  stop() {
    if (this.#handle !== null) this.#cancel(this.#handle);
    this.#handle = null;
    if (this.#status === 'idle' || this.#status === 'stopped') return;
    this.#source?.stop?.();
    this.#setStatus('stopped');
  }

  /** Stops and releases the model. The tracker cannot be restarted afterwards. */
  dispose() {
    this.stop();
    this.#detector.close?.();
    this.#handDetector?.close?.();
    this.#objectDetector?.close?.();
    this.#faceDetector?.close?.();
  }

  #fail(err) {
    if (this.#handle !== null) this.#cancel(this.#handle);
    this.#handle = null;
    this.#source?.stop?.();
    this.#setStatus('error');
    this.#emitter.emit('error', err);
  }

  async #loop() {
    if (this.#status !== 'running') return;
    const video = this.#source?.video;
    const fresh = !video || (video.readyState >= 2 && video.currentTime !== this.#lastVideoTime);
    if (fresh && !this.#busy) {
      this.#busy = true;
      if (video) this.#lastVideoTime = video.currentTime;
      try {
        await this.tick(performance.now(), video);
      } catch (err) {
        this.#fail(err);
        return;
      } finally {
        this.#busy = false;
      }
    }
    if (this.#status !== 'running') return;
    if (video?.ended) {
      this.#emitter.emit('ended');
      this.stop();
      return;
    }
    this.#handle = this.#schedule(() => this.#loop());
  }

  // ---- recording and export -------------------------------------------------
  record() {
    this.#recorded = [];
  }

  get recording() {
    return this.#recorded !== null;
  }

  /** Stops recording and returns the recorded frames. */
  stopRecording() {
    const frames = this.#recorded ?? [];
    this.#recorded = null;
    return frames;
  }

  /**
   * Legacy draft (motion-file/0). Use fromFrames() from the motion-format package for motion-file/1.
   * Pass frames from stopRecording(), or omit to export the frames recorded so far.
   * `subject` keeps only one person's data (default: the selected person, or everyone).
   */
  exportMotion(frames = this.#recorded ?? [], { subject = this.#selected } = {}) {
    const kept = subject ? frames.map((f) => ({ ...f, subjects: f.subjects.filter((s) => s.id === subject) })) : frames;
    const duration = kept.length ? kept[kept.length - 1].t - kept[0].t : 0;
    return {
      schema: 'motion-file/0',
      createdWith: `motion-tracker/${TRACKER_VERSION}`,
      frameSchema: FRAME_SCHEMA,
      units: UNITS,
      regions: this.regions,
      subject: subject ?? null,
      calibration: { scale: this.#calibration.scale, source: this.#calibration.source },
      durationS: Math.round(duration * 1000) / 1000,
      frames: kept,
    };
  }
}

/** The frame as recorded: the 478-point face mesh is for live drawing only and is dropped. */
function withoutMesh(frame) {
  if (!frame.subjects.some((s) => s.face?.landmarks)) return frame;
  const subjects = frame.subjects.map((s) => {
    if (!s.face?.landmarks) return s;
    const { landmarks, ...face } = s.face; // eslint-disable-line no-unused-vars
    return { ...s, face };
  });
  return { ...frame, subjects };
}
