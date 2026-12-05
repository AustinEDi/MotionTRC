import test from 'node:test';
import assert from 'node:assert/strict';
import {
  HAND_JOINTS,
  assignHands,
  createSyntheticDetector,
  createSyntheticHandDetector,
  createTracker,
  handAngles,
  syntheticHand,
  syntheticPeople,
} from '../packages/motion-tracker/src/index.js';

const manual = () => ({ schedule: () => 1, cancel: () => {} });
const make = (people, extra = {}) =>
  createTracker({
    detector: createSyntheticDetector({ people }),
    handDetector: createSyntheticHandDetector({ people }),
    smoothing: false,
    ...manual(),
    ...extra,
  });

test('hand joints: 15 named angles over valid landmark indices', () => {
  assert.equal(Object.keys(HAND_JOINTS).length, 15);
  for (const idx of Object.values(HAND_JOINTS).flat()) assert.ok(idx >= 0 && idx < 21);
});

test('handAngles: open hand is straight, a closed fist is bent', () => {
  const open = handAngles(syntheticHand([0, 0, 0, 0, 0]));
  for (const f of ['indexPip', 'middlePip', 'ringDip', 'pinkyPip']) assert.ok(open[f] > 175, `${f} ${open[f]}`);
  const fist = handAngles(syntheticHand([1, 1, 1, 1, 1]));
  assert.ok(fist.indexPip < 110, `indexPip ${fist.indexPip}`);
  assert.ok(fist.indexMcp < 130, `indexMcp ${fist.indexMcp}`);
  assert.ok(fist.thumbIp < open.thumbIp - 20);
});

test('handAngles: each finger responds to its own curl only', () => {
  const a = handAngles(syntheticHand([0, 0, 0, 0, 0]));
  const b = handAngles(syntheticHand([0, 0, 1, 0, 0]));
  assert.ok(b.middlePip < a.middlePip - 50);
  assert.ok(Math.abs(b.indexPip - a.indexPip) < 1);
  assert.ok(Math.abs(b.ringPip - a.ringPip) < 1);
});

test('handAngles: missing landmarks give null', () => {
  const w = syntheticHand([0, 0, 0, 0, 0]);
  w[7] = null;
  const a = handAngles(w);
  assert.equal(a.indexPip, null);
  assert.equal(a.indexDip, null);
  assert.notEqual(a.middlePip, null);
});

test('assignHands: nearest wrist wins, side comes from the body, far hands are ignored', () => {
  const person = (lx, rx) => {
    const image = new Array(33).fill(null);
    image[15] = { x: lx, y: 0.5 };
    image[16] = { x: rx, y: 0.5 };
    return { image };
  };
  const hand = (x, y = 0.5) => ({ image: [{ x, y }] });
  const people = [person(0.7, 0.55), person(0.3, 0.15)];
  const hands = [hand(0.15), hand(0.69), hand(0.31), hand(0.56), hand(0.95, 0.05)];
  const r = assignHands(people, hands);
  assert.deepEqual(r[0], { left: 1, right: 3 });
  assert.deepEqual(r[1], { left: 2, right: 0 });
  assert.deepEqual(assignHands([person(0.7, 0.55)], [hand(0.95, 0.05)])[0], { left: null, right: null });
  // one hand is never given to two wrists
  assert.deepEqual(assignHands([person(0.5, 0.52)], [hand(0.5)])[0], { left: 0, right: null });
});

test('tracker: subjects carry two 21-point hands with 15 angles and cm world units', async () => {
  const tracker = make(1);
  const frame = await tracker.tick(0);
  const { hands } = frame.subjects[0];
  for (const side of ['left', 'right']) {
    assert.equal(hands[side].image.length, 21);
    assert.equal(hands[side].world.length, 21);
    assert.equal(Object.keys(hands[side].angles).length, 15);
  }
  // index finger is about 11 cm long wrist to knuckle, in cm
  const k = hands.right.world[5];
  assert.ok(Math.hypot(k.x, k.y, k.z) > 8 && Math.hypot(k.x, k.y, k.z) < 12);
});

test('tracker: hands only run with the hands region and a hand detector', async () => {
  const noHands = await make(1, { regions: ['arms'] }).tick(0);
  assert.equal('hands' in noHands.subjects[0], false);
  const plain = createTracker({ detector: createSyntheticDetector(), smoothing: false, ...manual() });
  assert.equal('hands' in (await plain.tick(0)).subjects[0], false);

  let calls = 0;
  const counting = { detect: () => { calls += 1; return []; } };
  const t = createTracker({ detector: createSyntheticDetector(), handDetector: counting, smoothing: false, regions: ['arms'], ...manual() });
  await t.tick(0);
  assert.equal(calls, 0, 'hand model must not run without the hands region');
  t.setRegions(['arms', 'hands']);
  const f = await t.tick(100);
  assert.equal(calls, 1);
  assert.deepEqual(f.subjects[0].hands, { left: null, right: null });
});

test('tracker: with 3 people each keeps its own hands as they cross', async () => {
  const tracker = make(3);
  for (let ms = 0; ms <= 12000; ms += 100) {
    const frame = await tracker.tick(ms);
    const truth = syntheticPeople(ms / 1000, 3);
    assert.equal(frame.subjects.length, 3);
    for (const s of frame.subjects) {
      // identify the true person by body width (sigWeight keeps ids stable), then compare wrist to hand wrist
      assert.ok(s.hands.left && s.hands.right, `missing hand at ${ms}`);
      const wrist = s.image[16];
      const hw = s.hands.right.image[0];
      assert.ok(Math.hypot(wrist.x - hw.x, wrist.y - hw.y) < 0.01, `right hand drifted from its wrist at ${ms}`);
    }
    void truth;
  }
});

test('tracker: a lost hand becomes null and returns cleanly', async () => {
  let hide = false;
  const inner = createSyntheticHandDetector({ people: 1 });
  const flaky = { detect: (i, ts) => (hide ? inner.detect(i, ts).filter((_, n) => n % 2 === 0) : inner.detect(i, ts)) };
  const tracker = createTracker({ detector: createSyntheticDetector(), handDetector: flaky, smoothing: {}, ...manual() });
  await tracker.tick(0);
  hide = true;
  const gone = await tracker.tick(33);
  const nulls = ['left', 'right'].filter((s) => gone.subjects[0].hands[s] === null);
  assert.equal(nulls.length, 1);
  hide = false;
  const back = await tracker.tick(66);
  assert.ok(back.subjects[0].hands.left && back.subjects[0].hands.right);
  assert.ok(back.subjects[0].hands.left.image.every((p) => Number.isFinite(p.x)));
});

test('tracker: calibration scales hand world coordinates too', async () => {
  const tracker = make(1);
  const before = (await tracker.tick(0)).subjects[0].hands.right.world[8];
  const t2 = make(1, { calibration: { scale: 200, apply: (w) => w.map((p) => ({ x: p.x * 200, y: p.y * 200, z: p.z * 200, v: p.v })), source: 'test' } });
  const after = (await t2.tick(0)).subjects[0].hands.right.world[8];
  assert.ok(Math.abs(after.y / before.y - 2) < 0.02);
});

test('tracker: hand export keeps hands for the chosen person only', async () => {
  const tracker = make(2);
  tracker.record();
  for (let ms = 0; ms < 500; ms += 100) await tracker.tick(ms);
  const file = tracker.exportMotion(tracker.stopRecording(), { subject: 'person_2' });
  assert.ok(file.frames.every((f) => f.subjects.length === 1 && f.subjects[0].id === 'person_2' && f.subjects[0].hands.left));
});

test('tracker: dispose and start also reach the hand detector', async () => {
  const log = [];
  const hd = { init: async () => log.push('init'), detect: () => [], close: () => log.push('close') };
  const t = createTracker({ detector: createSyntheticDetector(), handDetector: hd, ...manual() });
  await t.start();
  t.dispose();
  assert.deepEqual(log, ['init', 'close']);
});
