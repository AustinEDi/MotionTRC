import test from 'node:test';
import assert from 'node:assert/strict';
import { VisibilityGate, visibleRegions, createTracker, createSyntheticDetector } from '../packages/motion-tracker/src/index.js';

const full = (over = {}) => Array.from({ length: 33 }, (_, i) => ({ x: 0.5, y: 0.1 + i * 0.02, z: 0, v: 0.95, ...(over[i] ?? {}) }));
const manual = () => ({ schedule: () => 1, cancel: () => {} });

test('gate: low visibility and out-of-frame points are hidden', () => {
  const g = new VisibilityGate();
  const pts = full({ 27: { v: 0.1 }, 28: { y: 1.4 } });
  pts[5] = null;
  const vis = g.update(pts);
  assert.equal(vis[11], true);
  assert.equal(vis[27], false);
  assert.equal(vis[28], false);
  assert.equal(vis[5], false);
});

test('gate: hysteresis stops flicker near the threshold', () => {
  const g = new VisibilityGate({ smoothing: 0 });
  assert.equal(g.update(full({ 25: { v: 0.65 } }))[25], true);
  assert.equal(g.update(full({ 25: { v: 0.5 } }))[25], true); // between off and on: stays on
  assert.equal(g.update(full({ 25: { v: 0.3 } }))[25], false);
  assert.equal(g.update(full({ 25: { v: 0.5 } }))[25], false); // between: stays off
  assert.equal(g.update(full({ 25: { v: 0.7 } }))[25], true);
  assert.throws(() => new VisibilityGate({ on: 0.3, off: 0.5 }), RangeError);
});

test('visibleRegions: legs drop out when the lower body is hidden', () => {
  const g = new VisibilityGate();
  const hidden = {};
  for (let i = 23; i <= 32; i += 1) hidden[i] = { v: 0.05 };
  const vis = g.update(full(hidden));
  const parts = visibleRegions(vis, ['face', 'torso', 'arms', 'legs']);
  assert.ok(parts.includes('arms') && parts.includes('face'));
  assert.equal(parts.includes('legs'), false);
});

test('tracker: hidden legs are flagged, null in world and in the angles', async () => {
  const base = createSyntheticDetector();
  const detector = {
    ...base,
    detect: async (...a) => (await base.detect(...a)).map((d) => ({
      image: d.image.map((p, i) => (i >= 25 ? { ...p, v: 0.02 } : p)),
      world: d.world.map((p, i) => (i >= 25 ? { ...p, v: 0.02 } : p)),
    })),
  };
  const t = createTracker({ detector, smoothing: false, ...manual() });
  let f;
  for (let i = 0; i < 4; i += 1) f = await t.tick(i * 33);
  const s = f.subjects[0];
  assert.equal(s.visible[27], false);
  assert.equal(s.world[27], null);
  assert.equal(s.angles.leftKnee, null);
  assert.equal(s.parts.includes('legs'), false);
  assert.ok(s.visible[13] && s.angles.leftElbow !== null);
});

test('recordings never keep the face mesh', async () => {
  const { createSyntheticFaceDetector } = await import('../packages/motion-tracker/src/index.js');
  const t = createTracker({ detector: createSyntheticDetector(), faceDetector: createSyntheticFaceDetector(), faceLandmarks: true, smoothing: false, ...manual() });
  t.record();
  const live = await t.tick(0);
  assert.equal(live.subjects[0].face.landmarks.length, 478);
  const rec = t.stopRecording();
  assert.equal(rec[0].subjects[0].face.landmarks, undefined);
});
