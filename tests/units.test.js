import test from 'node:test';
import assert from 'node:assert/strict';
import { Emitter } from '../packages/motion-tracker/src/emitter.js';
import { ALL_REGIONS, applyMask, modelsNeeded, normalizeRegions, regionIndices } from '../packages/motion-tracker/src/regions.js';
import { LandmarkSmoother, OneEuroFilter } from '../packages/motion-tracker/src/filters.js';
import { angleBetween, jointAngles } from '../packages/motion-tracker/src/angles.js';
import { Calibration } from '../packages/motion-tracker/src/calibration.js';
import { syntheticPose } from '../packages/motion-tracker/src/detectors/synthetic.js';

const P = (x, y, z = 0) => ({ x, y, z, v: 1 });
const close = (a, b, eps = 1e-6) => assert.ok(Math.abs(a - b) < eps, `${a} is not within ${eps} of ${b}`);

test('emitter: on, off and unsubscribe', () => {
  const e = new Emitter();
  const seen = [];
  const off = e.on('x', (v) => seen.push(v));
  e.emit('x', 1);
  off();
  e.emit('x', 2);
  assert.deepEqual(seen, [1]);
});

test('emitter: a throwing listener is reported on error and does not stop others', () => {
  const e = new Emitter();
  const errors = [];
  const seen = [];
  e.on('error', (err) => errors.push(err.message));
  e.on('x', () => {
    throw new Error('boom');
  });
  e.on('x', (v) => seen.push(v));
  e.emit('x', 7);
  assert.deepEqual(errors, ['boom']);
  assert.deepEqual(seen, [7]);
});

test('regions: normalize accepts full, names and rejects unknown', () => {
  assert.deepEqual(normalizeRegions(), [...ALL_REGIONS]);
  assert.deepEqual(normalizeRegions('full'), [...ALL_REGIONS]);
  assert.deepEqual(normalizeRegions(['legs', 'arms', 'arms']), ['arms', 'legs']);
  assert.throws(() => normalizeRegions(['tail']), /Unknown region: tail/);
  assert.throws(() => normalizeRegions([]), /At least one region/);
  assert.throws(() => normalizeRegions(['toString']), /Unknown region/);
});

test('regions: indices, models and mask', () => {
  assert.deepEqual([...regionIndices(['torso'])].sort((a, b) => a - b), [11, 12, 23, 24]);
  assert.deepEqual([...modelsNeeded(['arms'])], ['pose']);
  assert.deepEqual([...modelsNeeded(['hands', 'face'])].sort(), ['face', 'hands', 'pose']);
  const lm = Array.from({ length: 33 }, (_, i) => P(i, 0));
  const masked = applyMask(lm, ['arms']);
  assert.equal(masked.length, 33);
  assert.equal(masked[13].x, 13);
  assert.equal(masked[0], null);
  assert.equal(masked[27], null);
});

test('one-euro: constant input passes through, noise is reduced', () => {
  const f = new OneEuroFilter();
  for (let i = 0; i < 20; i += 1) close(f.filter(5, i / 30), 5);
  const g = new OneEuroFilter({ minCutoff: 1, beta: 0 });
  let seed = 1;
  const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647 - 0.5) * 2;
  const raw = [];
  const out = [];
  for (let i = 0; i < 300; i += 1) {
    const x = rnd();
    raw.push(x);
    out.push(g.filter(x, i / 30));
  }
  const variance = (a) => a.reduce((s, v) => s + v * v, 0) / a.length;
  assert.ok(variance(out) < variance(raw) * 0.5);
});

test('one-euro: follows a fast ramp with a high beta', () => {
  const f = new OneEuroFilter({ minCutoff: 1, beta: 5 });
  let last = 0;
  for (let i = 0; i < 60; i += 1) last = f.filter(i, i / 30); // 30 units per second
  assert.ok(last > 55, `lag too large: ${last}`);
});

test('landmark smoother: keeps null, restarts after a gap', () => {
  const s = new LandmarkSmoother();
  const a = s.smooth([P(0, 0), null], 0);
  assert.equal(a[1], null);
  s.smooth([P(1, 0), null], 0.1);
  s.smooth([null, null], 0.2);
  const back = s.smooth([P(10, 0), null], 0.3);
  close(back[0].x, 10); // filter restarted, so no lag from the old value
});

test('angles: right angle, straight line, degenerate', () => {
  close(angleBetween(P(1, 0), P(0, 0), P(0, 1)), 90);
  close(angleBetween(P(-1, 0), P(0, 0), P(1, 0)), 180);
  close(angleBetween(P(1, 0, 0), P(0, 0, 0), P(0, 0, 1)), 90);
  assert.equal(angleBetween(P(0, 0), P(0, 0), P(1, 0)), null);
});

test('jointAngles: null for masked or low-visibility joints', () => {
  const { world } = syntheticPose(0);
  const full = jointAngles(world);
  assert.ok(full.rightElbow > 0 && full.rightElbow < 180);
  const noArm = jointAngles(applyMask(world, ['legs']));
  assert.equal(noArm.rightElbow, null);
  assert.ok(noArm.rightKnee !== null);
  const dim = world.map((p, i) => (i === 14 ? { ...p, v: 0.1 } : p));
  assert.equal(jointAngles(dim).rightElbow, null);
});

test('synthetic pose: elbow angle matches the bend that drives it', () => {
  // beta = 90 + 45 sin(2t); the elbow angle is 180 - beta.
  for (const t of [0, 0.4, 1.1, 2.7]) {
    const { world } = syntheticPose(t);
    const expected = 180 - (90 + 45 * Math.sin(t * 2));
    close(jointAngles(world).rightElbow, expected, 1e-6);
  }
});

test('calibration: default is m to cm, fromArm corrects the scale', () => {
  const c = new Calibration();
  assert.equal(c.scale, 100);
  const world = syntheticPose(0).world; // arm is 0.30 + 0.26 m at t = 0
  const real = c.fromArm(world, 28, 24, 'right'); // person's arm is really 52 cm
  close(real, 52 / (0.3 + 0.26), 1e-6);
  const cm = c.apply(world);
  const arm = Math.hypot(cm[12].x - cm[14].x, cm[12].y - cm[14].y) + Math.hypot(cm[14].x - cm[16].x, cm[14].y - cm[16].y);
  close(arm, 52, 1e-6); // whole arm matches the real length
});

test('calibration: rejects bad input', () => {
  const c = new Calibration();
  const world = syntheticPose(0).world;
  assert.throws(() => c.fromArm(world, 28, 24, 'middle'), /left" or "right/);
  assert.throws(() => c.fromArm(world, 0, 24), /positive/);
  assert.throws(() => c.fromArm(applyMask(world, ['legs']), 28, 24), /not visible/);
});
