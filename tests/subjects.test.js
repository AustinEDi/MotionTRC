import test from 'node:test';
import assert from 'node:assert/strict';
import {
  SubjectTracker, assign, bboxOf, iou, signature, syntheticPeople, syntheticPose, createSyntheticDetector, createTracker,
} from '../packages/motion-tracker/src/index.js';
import { signatureDistance } from '../packages/motion-tracker/src/subject-tracker.js';

const P = (x, y, v = 1) => ({ x, y, z: 0, v });
const manual = () => ({ schedule: () => 1, cancel: () => {} });

// A deterministic generator, so the tests never flake.
function rng(seed) {
  let s = seed;
  return () => (s = (s * 16807) % 2147483647) / 2147483647;
}

function permutations(n) {
  if (n === 0) return [[]];
  const out = [];
  for (const rest of permutations(n - 1)) {
    for (let i = 0; i <= rest.length; i += 1) out.push([...rest.slice(0, i), n - 1, ...rest.slice(i)]);
  }
  return out;
}

/** Brute force: best total cost choosing min(rows, cols) pairs. */
function bestCost(cost) {
  const rows = cost.length;
  const cols = cost[0].length;
  let best = Infinity;
  const k = Math.min(rows, cols);
  if (rows <= cols) {
    for (const perm of permutations(cols)) best = Math.min(best, perm.slice(0, k).reduce((s, c, r) => s + cost[r][c], 0));
  } else {
    for (const perm of permutations(rows)) best = Math.min(best, perm.slice(0, k).reduce((s, r, c) => s + cost[r][c], 0));
  }
  return best;
}

test('assign: matches brute force on random square and rectangular matrices', () => {
  const rnd = rng(42);
  for (let trial = 0; trial < 60; trial += 1) {
    const rows = 1 + Math.floor(rnd() * 4);
    const cols = 1 + Math.floor(rnd() * 4);
    const cost = Array.from({ length: rows }, () => Array.from({ length: cols }, () => Math.round(rnd() * 100)));
    const pairs = assign(cost);
    assert.equal(pairs.length, Math.min(rows, cols));
    assert.equal(new Set(pairs.map((p) => p.row)).size, pairs.length);
    assert.equal(new Set(pairs.map((p) => p.col)).size, pairs.length);
    const total = pairs.reduce((s, p) => s + cost[p.row][p.col], 0);
    assert.equal(total, bestCost(cost), `trial ${trial}: ${JSON.stringify(cost)}`);
  }
});

test('assign: empty inputs', () => {
  assert.deepEqual(assign([]), []);
  assert.deepEqual(assign([[]]), []);
});

test('bboxOf and iou', () => {
  const box = bboxOf([P(0.2, 0.1), P(0.6, 0.1), P(0.2, 0.9), P(0.6, 0.9), null]);
  assert.ok(Math.abs(box.cx - 0.4) < 1e-9 && Math.abs(box.w - 0.4) < 1e-9 && Math.abs(box.h - 0.8) < 1e-9);
  assert.equal(bboxOf([P(0, 0), P(1, 1), P(2, 2)]), null); // fewer than 4 visible
  assert.equal(bboxOf([P(0, 0, 0.1), P(1, 1, 0.1), P(2, 2, 0.1), P(3, 3, 0.1)]), null); // all dim
  const a = { cx: 0.5, cy: 0.5, w: 0.2, h: 0.2 };
  assert.ok(Math.abs(iou(a, a) - 1) < 1e-9);
  assert.equal(iou(a, { cx: 0.9, cy: 0.5, w: 0.2, h: 0.2 }), 0);
  assert.ok(Math.abs(iou(a, { cx: 0.6, cy: 0.5, w: 0.2, h: 0.2 }) - 1 / 3) < 1e-9);
});

test('signature: scale free, and different bodies differ', () => {
  const a = syntheticPose(0).world;
  const big = a.map((p) => ({ ...p, x: p.x * 3, y: p.y * 3, z: p.z * 3 }));
  const sa = signature(a);
  const sb = signature(big);
  sa.forEach((v, i) => assert.ok(Math.abs(v - sb[i]) < 1e-9));
  assert.ok(signatureDistance(sa, sb) < 1e-9);
  const wide = signature(syntheticPose(0, { widen: 1.6 }).world);
  assert.ok(signatureDistance(sa, wide) > 0.5);
  assert.equal(signature(null), null);
  assert.equal(signatureDistance(null, sa), 0);
});

test('one person keeps one id across frames', () => {
  const st = new SubjectTracker();
  const ids = new Set();
  for (let i = 0; i < 60; i += 1) {
    const { assignments } = st.update([syntheticPose(i / 30)], i / 30);
    ids.add(assignments[0].id);
  }
  assert.deepEqual([...ids], ['person_1']);
});

test('detection order never changes who is who, even while people cross', () => {
  const st = new SubjectTracker();
  const rnd = rng(7);
  let mapping = null;
  for (let i = 0; i < 600; i += 1) {
    const t = i / 30; // 20 seconds, several crossings
    const people = syntheticPeople(t, 3).map((d, truth) => ({ ...d, truth }));
    const shuffled = people.map((d) => [rnd(), d]).sort((a, b) => a[0] - b[0]).map((x) => x[1]);
    const { assignments } = st.update(shuffled, t);
    const seen = new Map(assignments.map((a) => [shuffled[a.index].truth, a.id]));
    assert.equal(new Set(seen.values()).size, 3, `frame ${i}: ids ${[...seen.values()]}`);
    mapping ??= seen;
    for (const [truth, id] of seen) assert.equal(id, mapping.get(truth), `frame ${i}: person ${truth} changed id`);
  }
  assert.equal(st.ids.length, 3);
});

test('body proportions keep ids apart when two people overlap completely', () => {
  // Identical boxes on screen, different bodies in the world: only the proportion cue can tell them apart.
  const at = (t, widen) => {
    const d = syntheticPose(t, { widen });
    const shape = syntheticPose(t, { widen: 1 });
    const image = shape.world.map((p) => ({ x: 0.5 + p.x * 0.4, y: 0.2 + p.y * 0.3, z: 0, v: p.v }));
    return { image, world: d.world, widen };
  };
  const run = (options) => {
    const st = new SubjectTracker(options);
    const swaps = [];
    let first = null;
    for (let i = 0; i < 40; i += 1) {
      const t = i / 30;
      const pair = i % 2 === 0 ? [at(t, 1), at(t, 1.6)] : [at(t, 1.6), at(t, 1)];
      const { assignments } = st.update(pair, t);
      const byWidth = Object.fromEntries(assignments.map((a) => [pair[a.index].widen, a.id]));
      first ??= byWidth;
      if (byWidth[1] !== first[1]) swaps.push(i);
    }
    return swaps;
  };
  assert.deepEqual(run({}), []);
  assert.ok(run({ sigWeight: 0 }).length > 0, 'without the cue the ids should swap, or this test proves nothing');
});

test('a short dropout keeps the id, a long one gets a new id and reports the exit', () => {
  const st = new SubjectTracker({ maxAgeS: 1 });
  const frame = (i) => [syntheticPose(i / 30)];
  let r;
  for (let i = 0; i < 10; i += 1) r = st.update(frame(i), i / 30);
  assert.deepEqual(r.assignments.map((a) => a.id), ['person_1']);
  // gone for 0.5 s
  for (let i = 10; i < 25; i += 1) r = st.update([], i / 30);
  assert.deepEqual(r.exited, []);
  r = st.update(frame(25), 25 / 30);
  assert.deepEqual(r.assignments.map((a) => a.id), ['person_1']);
  assert.deepEqual(r.entered, []);
  // gone for 2 s
  let exited = [];
  for (let i = 26; i < 90; i += 1) exited = exited.concat(st.update([], i / 30).exited);
  assert.deepEqual(exited, ['person_1']);
  assert.deepEqual(st.ids, []);
  r = st.update(frame(90), 3);
  assert.deepEqual(r.assignments.map((a) => a.id), ['person_2']); // ids are never reused
  assert.deepEqual(r.entered, ['person_2']);
});

test('minHits: a one-frame ghost never gets an id and does not use up a number', () => {
  const st = new SubjectTracker({ minHits: 3 });
  const ghost = syntheticPose(0);
  const real = (i) => syntheticPose(i / 30);
  // frame 0: real + ghost far away, then only the real person
  let r = st.update([real(0), { image: ghost.image.map((p) => ({ ...p, x: p.x * 0.2 })), world: ghost.world }], 0);
  assert.deepEqual(r.assignments.map((a) => a.id), [null, null]);
  r = st.update([real(1)], 1 / 30);
  assert.deepEqual(r.assignments.map((a) => a.id), [null]);
  r = st.update([real(2)], 2 / 30);
  assert.deepEqual(r.assignments.map((a) => a.id), ['person_1']);
  assert.deepEqual(r.entered, ['person_1']);
});

test('detections with too few visible landmarks are ignored', () => {
  const st = new SubjectTracker();
  const r = st.update([{ image: [P(0.5, 0.5), P(0.6, 0.6)], world: null }], 0);
  assert.deepEqual(r.assignments, [{ index: 0, id: null }]);
});

// ---- inside the tracker ---------------------------------------------------------------

test('tracker: frames carry persistent ids sorted by number, plus enter events', async () => {
  const tracker = createTracker({ detector: createSyntheticDetector({ people: 3 }), smoothing: false, visibility: false, ...manual() });
  const entered = [];
  tracker.on('subject-enter', (e) => entered.push(e.id));
  let ids = null;
  for (let i = 0; i < 200; i += 1) {
    const f = await tracker.tick(i * 33);
    assert.deepEqual(f.subjects.map((s) => s.id), ['person_1', 'person_2', 'person_3']);
    // the same id always belongs to the same body width
    const widths = f.subjects.map((s) => Math.abs(s.world[11].x - s.world[12].x));
    ids ??= widths;
    widths.forEach((w, k) => assert.ok(Math.abs(w - ids[k]) < 0.5, `frame ${i}: person_${k + 1} changed body`));
  }
  assert.deepEqual(entered, ['person_1', 'person_2', 'person_3']);
  assert.deepEqual(tracker.subjectIds, ['person_1', 'person_2', 'person_3']);
});

test('tracker: exit event and a fresh id when someone leaves and a new person arrives', async () => {
  let people = 2;
  const detector = {
    detect(_i, ts) {
      return syntheticPeople(ts / 1000, 2).slice(0, people);
    },
  };
  const tracker = createTracker({ detector, smoothing: false, subjects: { maxAgeS: 0.3 }, ...manual() });
  const events = [];
  tracker.on('subject-enter', (e) => events.push(`enter ${e.id}`));
  tracker.on('subject-exit', (e) => events.push(`exit ${e.id}`));
  for (let i = 0; i < 10; i += 1) await tracker.tick(i * 33);
  people = 1;
  for (let i = 10; i < 40; i += 1) await tracker.tick(i * 33);
  assert.deepEqual(events, ['enter person_1', 'enter person_2', 'exit person_2']);
  assert.deepEqual(tracker.subjectIds, ['person_1']);
});

test('tracker: selectSubject validates, sets frame.selected, and filters exports', async () => {
  const tracker = createTracker({ detector: createSyntheticDetector({ people: 2 }), smoothing: false, ...manual() });
  assert.equal(tracker.selected, null);
  assert.throws(() => tracker.selectSubject('bob'), /person_1/);
  const seen = [];
  tracker.on('selected', (id) => seen.push(id));
  tracker.record();
  for (let i = 0; i < 5; i += 1) await tracker.tick(i * 33);
  tracker.selectSubject('person_2');
  for (let i = 5; i < 10; i += 1) await tracker.tick(i * 33);
  assert.deepEqual(seen, ['person_2']);
  assert.equal(tracker.latest.selected, 'person_2');
  const frames = tracker.stopRecording();
  const all = tracker.exportMotion(frames, { subject: null });
  assert.equal(all.subject, null);
  assert.ok(all.frames.every((f) => f.subjects.length === 2));
  const one = tracker.exportMotion(frames); // defaults to the selected person
  assert.equal(one.subject, 'person_2');
  assert.ok(one.frames.every((f) => f.subjects.length === 1 && f.subjects[0].id === 'person_2'));
  assert.equal(frames[0].subjects.length, 2); // the original recording is untouched
});

test('tracker: calibrate uses the selected person', async () => {
  // person_2 is a taller person: the same pose, but 1.5 times bigger in the world.
  const detector = {
    detect(_i, ts) {
      const [a, b] = syntheticPeople(ts / 1000, 2);
      const big = b.world.map((p) => ({ ...p, x: p.x * 1.5, y: p.y * 1.5, z: p.z * 1.5 }));
      return [a, { image: b.image, world: big }];
    },
  };
  const tracker = createTracker({ detector, smoothing: false, ...manual() });
  await tracker.tick(0);
  tracker.selectSubject('person_1');
  const small = tracker.calibrate({ upperArmCm: 28, forearmCm: 24 });
  tracker.selectSubject('person_2');
  await tracker.tick(33);
  const tall = tracker.calibrate({ upperArmCm: 28, forearmCm: 24 });
  assert.ok(Math.abs(small / tall - 1.5) < 0.05, `scales were ${small} and ${tall}`);
});

test('regions do not change who is who', async () => {
  const run = async (regions) => {
    const tracker = createTracker({ detector: createSyntheticDetector({ people: 3 }), smoothing: false, regions, ...manual() });
    const out = [];
    for (let i = 0; i < 150; i += 1) out.push((await tracker.tick(i * 33)).subjects.map((s) => s.id).join());
    return out;
  };
  assert.deepEqual(await run(['arms']), await run('full'));
});
