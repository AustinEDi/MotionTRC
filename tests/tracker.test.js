import test from 'node:test';
import assert from 'node:assert/strict';
import { createTracker, createSyntheticDetector, FRAME_SCHEMA } from '../packages/motion-tracker/src/index.js';

const manual = () => ({ schedule: () => 1, cancel: () => {} });

test('createTracker requires a detector', () => {
  assert.throws(() => createTracker({}), /detector/);
});

test('tick emits a versioned frame with cm, angles and one subject', async () => {
  const tracker = createTracker({ detector: createSyntheticDetector(), smoothing: false, ...manual() });
  const frames = [];
  tracker.on('frame', (f) => frames.push(f));
  const frame = await tracker.tick(0);
  assert.equal(frames.length, 1);
  assert.equal(frame.schema, FRAME_SCHEMA);
  assert.equal(frame.index, 0);
  assert.equal(frame.t, 0);
  assert.deepEqual(frame.units, { length: 'cm', angle: 'deg', time: 's' });
  assert.equal(frame.subjects.length, 1);
  const [s] = frame.subjects;
  assert.equal(s.id, 'person_1');
  assert.equal(s.image.length, 33);
  assert.equal(s.world.length, 33);
  // 30 cm upper arm at t = 0 (default scale is m to cm)
  const upper = Math.hypot(s.world[12].x - s.world[14].x, s.world[12].y - s.world[14].y);
  assert.ok(Math.abs(upper - 30) < 0.1, `upper arm was ${upper} cm`);
  assert.ok(Math.abs(s.angles.rightElbow - 90) < 0.1);
  const next = await tracker.tick(100);
  assert.equal(next.index, 1);
  assert.equal(next.t, 0.1);
});

test('regions mask landmarks and angles, and can change while running', async () => {
  const tracker = createTracker({ detector: createSyntheticDetector(), smoothing: false, regions: ['arms'], ...manual() });
  const a = await tracker.tick(0);
  assert.equal(a.subjects[0].image[27], null);
  assert.equal(a.subjects[0].world[0], null);
  assert.notEqual(a.subjects[0].world[14], null);
  assert.equal(a.subjects[0].angles.rightKnee, null);
  assert.notEqual(a.subjects[0].angles.rightElbow, null);

  const seen = [];
  tracker.on('regions', (r) => seen.push(r));
  tracker.setRegions(['legs']);
  const b = await tracker.tick(33);
  assert.deepEqual(seen, [['legs']]);
  assert.equal(b.subjects[0].angles.rightElbow, null);
  assert.notEqual(b.subjects[0].angles.rightKnee, null);
  assert.deepEqual(b.regions, ['legs']);
  assert.throws(() => tracker.setRegions(['wings']), /Unknown region/);
  assert.deepEqual(tracker.regions, ['legs']);
});

test('modelsNeeded follows the selected regions', () => {
  const tracker = createTracker({ detector: createSyntheticDetector(), regions: ['arms'], ...manual() });
  assert.deepEqual(tracker.modelsNeeded, ['pose']);
  tracker.setRegions(['hands', 'face']);
  assert.deepEqual([...tracker.modelsNeeded].sort(), ['face', 'hands', 'pose']);
});

test('calibrate fixes the scale from arm lengths and needs a person first', async () => {
  const tracker = createTracker({ detector: createSyntheticDetector(), smoothing: false, ...manual() });
  assert.throws(() => tracker.calibrate({ upperArmCm: 28, forearmCm: 24 }), /nothing to calibrate/);
  await tracker.tick(0);
  const events = [];
  tracker.on('calibration', (c) => events.push(c));
  const scale = tracker.calibrate({ upperArmCm: 28, forearmCm: 24 });
  assert.ok(Math.abs(scale - 52 / 0.56) < 1e-9);
  assert.equal(events.length, 1);
  const f = await tracker.tick(33);
  const s = f.subjects[0];
  const upper = Math.hypot(s.world[12].x - s.world[14].x, s.world[12].y - s.world[14].y);
  assert.ok(Math.abs(upper - 28) < 0.5, `upper arm was ${upper} cm`);
});

test('smoothing reduces jitter in the output', async () => {
  let n = 0;
  const jittery = {
    detect(_i, ts) {
      const base = createSyntheticDetector().detect(null, 0)[0];
      const noise = (n % 2 === 0 ? 1 : -1) * 0.02;
      n += 1;
      void ts;
      const shift = (p) => ({ ...p, x: p.x + noise });
      return [{ image: base.image.map(shift), world: base.world.map(shift) }];
    },
  };
  const raw = createTracker({ detector: jittery, smoothing: false, ...manual() });
  const smooth = createTracker({ detector: jittery, smoothing: { minCutoff: 0.5, beta: 0 }, ...manual() });
  const swing = async (tracker) => {
    const xs = [];
    for (let i = 0; i < 40; i += 1) xs.push((await tracker.tick(i * 33)).subjects[0].world[0].x);
    return Math.max(...xs.slice(10)) - Math.min(...xs.slice(10));
  };
  assert.ok((await swing(smooth)) < (await swing(raw)) * 0.5);
});

test('recording collects frames and exports a draft motion file', async () => {
  const tracker = createTracker({ detector: createSyntheticDetector(), ...manual() });
  assert.equal(tracker.recording, false);
  await tracker.tick(0); // before recording: not captured
  tracker.record();
  assert.equal(tracker.recording, true);
  for (let i = 1; i <= 5; i += 1) await tracker.tick(i * 100);
  const frames = tracker.stopRecording();
  assert.equal(tracker.recording, false);
  assert.equal(frames.length, 5);
  const file = tracker.exportMotion(frames);
  assert.equal(file.schema, 'motion-file/0');
  assert.equal(file.frames.length, 5);
  assert.equal(file.durationS, 0.4);
  assert.deepEqual(file.units, { length: 'cm', angle: 'deg', time: 's' });
  assert.deepEqual(JSON.parse(JSON.stringify(file)), file); // plain JSON only
});

test('start runs the loop, stop ends it, and status events fire in order', async () => {
  const queue = [];
  const tracker = createTracker({
    detector: createSyntheticDetector(),
    schedule: (cb) => queue.push(cb),
    cancel: () => {},
  });
  const statuses = [];
  tracker.on('status', (s) => statuses.push(s));
  let frames = 0;
  tracker.on('frame', () => {
    frames += 1;
  });
  await tracker.start();
  assert.equal(tracker.status, 'running');
  for (let i = 0; i < 3; i += 1) {
    const cb = queue.shift();
    await cb();
  }
  assert.ok(frames >= 3, `got ${frames} frames`);
  tracker.stop();
  assert.equal(tracker.status, 'stopped');
  assert.deepEqual(statuses, ['loading', 'running', 'stopped']);
});

test('a failing detector stops the tracker and reports an error', async () => {
  const bad = {
    detect() {
      throw new Error('model crashed');
    },
  };
  const tracker = createTracker({ detector: bad, schedule: (cb) => cb, cancel: () => {} });
  const errors = [];
  tracker.on('error', (e) => errors.push(e.message));
  await tracker.start();
  await new Promise((r) => setTimeout(r, 10));
  assert.equal(tracker.status, 'error');
  assert.deepEqual(errors, ['model crashed']);
});

test('a failing init rejects start and reports an error', async () => {
  const bad = {
    init() {
      return Promise.reject(new Error('no network'));
    },
    detect: () => [],
  };
  const tracker = createTracker({ detector: bad, ...manual() });
  const errors = [];
  tracker.on('error', (e) => errors.push(e.message));
  await assert.rejects(() => tracker.start(), /no network/);
  assert.equal(tracker.status, 'error');
  assert.deepEqual(errors, ['no network']);
});

test('video source: skips repeated frames and stops when the video ends', async () => {
  const video = { readyState: 4, currentTime: 0, ended: false };
  const source = { video, start() {}, stop() { this.stopped = true; } };
  const queue = [];
  const tracker = createTracker({ detector: createSyntheticDetector(), source, schedule: (cb) => queue.push(cb), cancel: () => {} });
  let frames = 0;
  let ended = false;
  tracker.on('frame', () => {
    frames += 1;
  });
  tracker.on('ended', () => {
    ended = true;
  });
  await tracker.start(); // first tick runs at once (currentTime 0 is new)
  assert.equal(frames, 1);
  await queue.shift()(); // same currentTime: skipped
  assert.equal(frames, 1);
  video.currentTime = 0.04;
  await queue.shift()();
  assert.equal(frames, 2);
  video.ended = true;
  await queue.shift()();
  assert.equal(ended, true);
  assert.equal(tracker.status, 'stopped');
  assert.equal(source.stopped, true);
});
