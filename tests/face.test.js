import test from 'node:test';
import assert from 'node:assert/strict';
import {
  FACE_MESH_POINTS,
  FACE_PARTS,
  assignFaces,
  faceSummary,
  groupBlendshapes,
  createSyntheticDetector,
  createSyntheticFaceDetector,
  createSyntheticHandDetector,
  createTracker,
  headPoseFromMatrix,
  matrixFromHeadPose,
  syntheticFaceState,
} from '../packages/motion-tracker/src/index.js';

const manual = () => ({ schedule: () => 1, cancel: () => {} });
const make = (people, extra = {}) =>
  createTracker({
    detector: createSyntheticDetector({ people }),
    faceDetector: createSyntheticFaceDetector({ people }),
    smoothing: false,
    ...manual(),
    ...extra,
  });

test('head pose: matrix round trip over a grid of angles', () => {
  for (const yaw of [-60, -20, 0, 35, 70]) {
    for (const pitch of [-40, 0, 25]) {
      for (const roll of [-30, 0, 45]) {
        const back = headPoseFromMatrix(matrixFromHeadPose({ yaw, pitch, roll }));
        assert.ok(Math.abs(back.yaw - yaw) < 1e-6 && Math.abs(back.pitch - pitch) < 1e-6 && Math.abs(back.roll - roll) < 1e-6, `${yaw},${pitch},${roll} -> ${JSON.stringify(back)}`);
      }
    }
  }
});

test('head pose: identity is zero, bad input is null', () => {
  assert.deepEqual(headPoseFromMatrix(matrixFromHeadPose({})), { yaw: 0, pitch: 0, roll: 0 });
  assert.equal(headPoseFromMatrix(null), null);
  assert.equal(headPoseFromMatrix([1, 2, 3]), null);
  assert.equal(headPoseFromMatrix(new Array(16).fill(NaN)), null);
});

test('head pose: a pure turn only changes yaw', () => {
  const p = headPoseFromMatrix(matrixFromHeadPose({ yaw: 40 }));
  assert.ok(Math.abs(p.yaw - 40) < 1e-9 && Math.abs(p.pitch) < 1e-9 && Math.abs(p.roll) < 1e-9);
});

test('assignFaces: nearest nose wins, no sharing, far faces ignored', () => {
  const person = (x, y) => ({ image: [{ x, y }] });
  const face = (x, y) => ({ image: [{ x: 0, y: 0 }, { x, y }] });
  const r = assignFaces([person(0.3, 0.2), person(0.7, 0.2)], [face(0.69, 0.21), face(0.31, 0.19), face(0.95, 0.9)]);
  assert.deepEqual(r, [1, 0]);
  assert.deepEqual(assignFaces([person(0.5, 0.5)], [face(0.9, 0.1)]), [null]);
  assert.deepEqual(assignFaces([person(0.5, 0.5), person(0.52, 0.5)], [face(0.5, 0.5)]), [0, null]);
});

test('tracker: subject carries blendshapes, head pose and an anchor on the nose', async () => {
  const tracker = make(1);
  const frame = await tracker.tick(2000);
  const { face, image } = frame.subjects[0];
  const truth = syntheticFaceState(2, 0);
  assert.ok(Math.abs(face.head.yaw - truth.head.yaw) < 0.1);
  assert.ok(Math.abs(face.head.pitch - truth.head.pitch) < 0.1);
  assert.ok(Math.abs(face.head.roll - truth.head.roll) < 0.1);
  assert.ok(Math.abs(face.blendshapes.jawOpen - truth.blendshapes.jawOpen) < 0.001);
  for (const v of Object.values(face.blendshapes)) assert.ok(v >= 0 && v <= 1);
  assert.ok(Math.hypot(face.anchor.x - image[0].x, face.anchor.y - image[0].y) < 1e-3);
  assert.equal('landmarks' in face, false, 'mesh only on request');
});

test('tracker: faceLandmarks keeps the mesh', async () => {
  const f = (await make(1, { faceLandmarks: true }).tick(0)).subjects[0].face;
  assert.equal(f.landmarks.length, 478);
});

test('tracker: face model runs only with the face region and a face detector', async () => {
  const none = await make(1, { regions: ['arms'] }).tick(0);
  assert.equal('face' in none.subjects[0], false);
  const plain = createTracker({ detector: createSyntheticDetector(), smoothing: false, ...manual() });
  assert.equal('face' in (await plain.tick(0)).subjects[0], false);
  let calls = 0;
  const counting = { detect: () => { calls += 1; return []; } };
  const t = createTracker({ detector: createSyntheticDetector(), faceDetector: counting, smoothing: false, regions: ['head'], ...manual() });
  await t.tick(0);
  assert.equal(calls, 0, 'head region alone must not start the face model');
  t.setRegions(['head', 'face']);
  assert.equal((await t.tick(50)).subjects[0].face, null);
  assert.equal(calls, 1);
});

test('tracker: 3 people each keep their own face while crossing', async () => {
  const tracker = make(3);
  for (let ms = 0; ms <= 12000; ms += 100) {
    const frame = await tracker.tick(ms);
    for (const s of frame.subjects) {
      assert.ok(s.face, `no face for ${s.id} at ${ms}`);
      assert.ok(Math.hypot(s.face.anchor.x - s.image[0].x, s.face.anchor.y - s.image[0].y) < 1e-3, `face of ${s.id} drifted at ${ms}`);
    }
  }
});

test('tracker: each person gets their own expression, not a neighbour\'s', async () => {
  const tracker = make(2);
  const frame = await tracker.tick(3000);
  const byId = Object.fromEntries(frame.subjects.map((s) => [s.id, s.face.head.yaw]));
  const expected = [0, 1].map((k) => syntheticFaceState(3 + k * 0.9, k).head.yaw);
  const got = [byId.person_1, byId.person_2];
  const ok = Math.abs(got[0] - expected[0]) < 0.2 && Math.abs(got[1] - expected[1]) < 0.2;
  const swapped = Math.abs(got[0] - expected[1]) < 0.2 && Math.abs(got[1] - expected[0]) < 0.2;
  assert.ok(ok || swapped, JSON.stringify({ got, expected }));
  assert.ok(Math.abs(expected[0] - expected[1]) > 1, 'the two simulated people must differ for this test to mean anything');
});

test('tracker: smoothing damps a blink but keeps weights in 0..1', async () => {
  const raw = make(1);
  const smooth = make(1, { smoothing: {} });
  const a = [];
  const b = [];
  for (let ms = 0; ms < 6000; ms += 33) {
    a.push((await raw.tick(ms)).subjects[0].face.blendshapes.eyeBlinkLeft);
    b.push((await smooth.tick(ms)).subjects[0].face.blendshapes.eyeBlinkLeft);
  }
  assert.ok(Math.max(...b) <= 1 && Math.min(...b) >= 0);
  const total = (x) => x.reduce((s, v, i) => (i ? s + Math.abs(v - x[i - 1]) : s), 0);
  assert.ok(total(b) < total(a), 'smoothed blink should move less than the raw one');
});

test('tracker: a lost face is null and comes back cleanly', async () => {
  let hide = false;
  const inner = createSyntheticFaceDetector({ people: 1 });
  const flaky = { detect: (i, ts) => (hide ? [] : inner.detect(i, ts)) };
  const tracker = createTracker({ detector: createSyntheticDetector(), faceDetector: flaky, smoothing: {}, ...manual() });
  await tracker.tick(0);
  hide = true;
  assert.equal((await tracker.tick(33)).subjects[0].face, null);
  hide = false;
  const back = (await tracker.tick(66)).subjects[0].face;
  assert.ok(back && Number.isFinite(back.head.yaw));
});

test('tracker: face, hands and body work together and export for one person', async () => {
  const tracker = make(2, { handDetector: createSyntheticHandDetector({ people: 2 }) });
  tracker.record();
  for (let ms = 0; ms < 500; ms += 100) await tracker.tick(ms);
  const file = tracker.exportMotion(tracker.stopRecording(), { subject: 'person_1' });
  for (const f of file.frames) {
    const [s] = f.subjects;
    assert.equal(f.subjects.length, 1);
    assert.ok(s.face && s.hands.left && s.hands.right && s.angles.rightElbow !== undefined);
  }
});

test('tracker: dispose and start reach the face detector', async () => {
  const log = [];
  const fd = { init: async () => log.push('init'), detect: () => [], close: () => log.push('close') };
  const t = createTracker({ detector: createSyntheticDetector(), faceDetector: fd, ...manual() });
  await t.start();
  t.dispose();
  assert.deepEqual(log, ['init', 'close']);
});

test('faceSummary: plain measures from blendshapes', () => {
  const s = faceSummary({ jawOpen: 0.8, browInnerUp: 0.7, browOuterUpLeft: 0.7, browOuterUpRight: 0.7, eyeBlinkLeft: 0.1, eyeLookUpLeft: 0.6, eyeLookUpRight: 0.6 });
  assert.equal(s.expression, 'surprised');
  assert.ok(s.mouthOpen === 0.8 && s.gaze.y > 0.5 && s.eyeOpen.left > 0.85);
  assert.equal(faceSummary({}).expression, 'neutral');
  assert.equal(faceSummary({ mouthSmileLeft: 0.8, mouthSmileRight: 0.8 }).expression, 'smiling');
  assert.deepEqual(Object.keys(groupBlendshapes({ jawOpen: 1, eyeBlinkLeft: 0, mouthSmileLeft: 0.2, foo: 1 }).eyes), ['eyeBlinkLeft']);
});

test('face mesh: the synthetic mesh has 478 points and every outline index exists', async () => {
  const f = (await make(1, { faceLandmarks: true }).tick(0)).subjects[0].face;
  for (const idx of Object.values(FACE_PARTS)) for (const k of idx) assert.ok(f.landmarks[k] && k < FACE_MESH_POINTS);
});
