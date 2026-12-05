import test from 'node:test';
import assert from 'node:assert/strict';
import { execFileSync, spawnSync } from 'node:child_process';
import { mkdtempSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import {
  createSyntheticDetector,
  createSyntheticFaceDetector,
  createSyntheticHandDetector,
  createTracker,
} from '../packages/motion-tracker/src/index.js';
import {
  fromFrames,
  lerpValue,
  migrate,
  parse,
  resample,
  selectRegions,
  serialize,
  subjectIdsIn,
  summary,
  trim,
  validateMotionFile,
} from '../packages/motion-format/src/index.js';

const manual = () => ({ schedule: () => 1, cancel: () => {} });

async function record(people = 1, { ms = 2000, step = 50, hands = true, face = true, regions } = {}) {
  const tracker = createTracker({
    detector: createSyntheticDetector({ people }),
    handDetector: hands ? createSyntheticHandDetector({ people }) : null,
    faceDetector: face ? createSyntheticFaceDetector({ people }) : null,
    regions,
    ...manual(),
  });
  tracker.record();
  for (let t = 0; t < ms; t += step) await tracker.tick(t);
  return { frames: tracker.stopRecording(), tracker };
}

test('fromFrames: one person is flattened, with hands and face kept', async () => {
  const { frames } = await record(1);
  const file = fromFrames(frames);
  assert.equal(file.schema, 'motion-file/1');
  assert.equal(file.subject, 'person_1');
  assert.equal(file.frames.length, frames.length);
  assert.equal(file.fps, 20);
  assert.equal(file.durationS, 1.95);
  const f = file.frames[3];
  assert.equal(f.image.length, 33);
  assert.ok(f.hands.left && f.face.head);
  assert.equal('subjects' in f, false);
  assert.deepEqual(validateMotionFile(file), { ok: true, errors: [] });
});

test('fromFrames: time starts at 0 even when recording began mid-session, without touching the input', async () => {
  const { frames } = await record(1, { ms: 500, hands: false, face: false });
  const late = frames.map((f) => ({ ...f, t: f.t + 12.5 }));
  const file = fromFrames(late);
  assert.equal(file.frames[0].t, 0);
  assert.equal(file.durationS, 0.45);
  assert.equal(late[0].t, 12.5);
  assert.deepEqual(validateMotionFile(file), { ok: true, errors: [] });
});

test('fromFrames: several people need a named subject, and only that person is kept', async () => {
  const { frames } = await record(3, { hands: false, face: false });
  assert.deepEqual(subjectIdsIn(frames), ['person_1', 'person_2', 'person_3']);
  assert.throws(() => fromFrames(frames), /several people.*name the subject/);
  assert.throws(() => fromFrames(frames, { subject: 'person_9' }), /does not appear/);
  const file = fromFrames(frames, { subject: 'person_2' });
  assert.equal(file.subject, 'person_2');
  assert.equal('hands' in file.frames[0], false);
  assert.deepEqual(validateMotionFile(file), { ok: true, errors: [] });
  assert.throws(() => fromFrames([]), /at least one frame/);
});

test('fromFrames: frames without the person are skipped, not faked', async () => {
  const { frames } = await record(2, { hands: false, face: false, ms: 1000 });
  const cut = frames.map((f, i) => (i >= 5 && i < 8 ? { ...f, subjects: f.subjects.filter((s) => s.id !== 'person_1') } : f));
  const file = fromFrames(cut, { subject: 'person_1' });
  assert.equal(file.frames.length, frames.length - 3);
});

test('validate: catches the mistakes that would break a replay', async () => {
  const { frames } = await record(1, { ms: 500 });
  const good = fromFrames(frames);
  const bad = (mutate) => {
    const c = structuredClone(good);
    mutate(c);
    return validateMotionFile(c);
  };
  assert.match(bad((c) => { c.schema = 'motion-file/9'; }).errors[0], /schema/);
  assert.match(bad((c) => { c.subject = 'bob'; }).errors[0], /subject/);
  assert.match(bad((c) => { c.frames[2].t = c.frames[1].t; }).errors[0], /frame 2.*greater than/);
  assert.match(bad((c) => { c.frames[1].image.pop(); }).errors[0], /frame 1.*33/);
  assert.match(bad((c) => { c.frames[0].world[3].x = NaN; }).errors[0], /frame 0.*world/);
  assert.match(bad((c) => { c.frames[0].face.blendshapes.jawOpen = 1.2; }).errors[0], /blendshapes/);
  assert.match(bad((c) => { c.frames[0].hands.left.image.pop(); }).errors[0], /hands\.left\.image/);
  assert.match(bad((c) => { c.regions = ['arms']; }).errors[0], /regions do not include/);
  assert.match(bad((c) => { c.calibration.scale = 0; }).errors[0], /calibration/);
  assert.match(bad((c) => { c.frames = []; }).errors[0], /frames/);
  assert.equal(validateMotionFile(null).ok, false);
  const many = bad((c) => { for (const f of c.frames) f.image.pop(); });
  assert.ok(many.errors.length <= 20);
});

test('serialize and parse: lossless round trip; bad input gets one readable error', async () => {
  const { frames } = await record(1, { ms: 400 });
  const file = fromFrames(frames);
  assert.deepEqual(parse(serialize(file)), file);
  assert.ok(serialize(file, { pretty: true }).includes('\n'));
  assert.throws(() => parse('{nope'), /Not valid JSON/);
  assert.throws(() => parse('{"schema":"something-else"}'), /Unknown file type/);
  const broken = { ...file, subject: 'x' };
  assert.throws(() => serialize(broken), /Not a valid motion file/);
  assert.throws(() => parse(JSON.stringify(broken)), /Not a valid motion file/);
});

test('selectRegions: masks landmarks and angles, drops hands and face, leaves the input alone', async () => {
  const { frames } = await record(1, { ms: 400 });
  const file = fromFrames(frames);
  const before = JSON.stringify(file);
  const arms = selectRegions(file, ['arms']);
  assert.equal(JSON.stringify(file), before, 'input must not change');
  assert.deepEqual(arms.regions, ['arms']);
  const f = arms.frames[2];
  assert.equal(f.image[27], null);
  assert.equal(f.world[0], null);
  assert.notEqual(f.world[14], null);
  assert.equal(f.angles.rightKnee, null);
  assert.notEqual(f.angles.rightElbow, null);
  assert.equal('hands' in f, false);
  assert.equal('face' in f, false);
  assert.deepEqual(validateMotionFile(arms), { ok: true, errors: [] });
  const keepHands = selectRegions(file, ['arms', 'hands']);
  assert.ok(keepHands.frames[0].hands.left);
  assert.throws(() => selectRegions(arms, ['legs']), /no data for: legs/);
  assert.throws(() => selectRegions(file, ['tail']), /Unknown region/);
  assert.deepEqual(selectRegions(file, 'full').regions, file.regions);
});

test('selectRegions: the elbow angle matches the tracker\'s own angle when the arms are kept', async () => {
  const { frames } = await record(1, { ms: 400, hands: false, face: false });
  const file = fromFrames(frames);
  const arms = selectRegions(file, ['arms']);
  for (let i = 0; i < file.frames.length; i += 1) {
    assert.ok(Math.abs(arms.frames[i].angles.rightElbow - file.frames[i].angles.rightElbow) < 0.2);
  }
});

test('trim: keeps the range and restarts time at zero', async () => {
  const { frames } = await record(1, { ms: 2000, hands: false, face: false });
  const file = fromFrames(frames);
  const part = trim(file, { fromS: 0.5, toS: 1.0 });
  assert.equal(part.frames[0].t, 0);
  assert.equal(part.frames.length, 11);
  assert.equal(part.durationS, 0.5);
  assert.deepEqual(validateMotionFile(part), { ok: true, errors: [] });
  assert.throws(() => trim(file, { fromS: 50 }), /no frames/);
});

test('lerpValue: numbers, arrays, objects, and nulls snap to the nearer side', () => {
  assert.equal(lerpValue(0, 10, 0.25), 2.5);
  assert.deepEqual(lerpValue([0, null], [10, 4], 0.25), [2.5, null]);
  assert.deepEqual(lerpValue([0, null], [10, 4], 0.75), [7.5, 4]);
  assert.deepEqual(lerpValue({ a: 1, b: { c: 3 } }, { a: 3, b: { c: 5 } }, 0.5), { a: 2, b: { c: 4 } });
});

test('resample: steady rate, exact for linear motion, gaps are not filled', async () => {
  const { frames } = await record(1, { ms: 1000, step: 40, hands: false, face: false });
  const file = fromFrames(frames);
  const out = resample(file, 50);
  assert.equal(out.fps, 50);
  assert.equal(out.frames.length, 49);
  for (let i = 1; i < out.frames.length; i += 1) assert.ok(Math.abs(out.frames[i].t - out.frames[i - 1].t - 0.02) < 1e-3);
  assert.deepEqual(validateMotionFile(out), { ok: true, errors: [] });

  // linear ramp in a single coordinate must be reproduced exactly
  const ramp = structuredClone(file);
  ramp.frames.forEach((f, i) => { f.world[16].x = i * 2; f.image[16].x = 0.3; });
  const r = resample(ramp, 100);
  r.frames.forEach((f) => assert.ok(Math.abs(f.world[16].x - (f.t / 0.04) * 2) < 1e-3, `t=${f.t}`));

  // a 1 s hole keeps its hole
  const holed = structuredClone(file);
  holed.frames = holed.frames.filter((f) => f.t < 0.3 || f.t > 0.9);
  const h = resample(holed, 50);
  assert.ok(h.frames.every((f) => f.t < 0.3 + 1e-3 || f.t > 0.9 - 1e-3));
  assert.ok(h.frames.length < out.frames.length - 20);
  assert.throws(() => resample(file, 0), /fps/);
});

test('resample: hands, face and head angles blend too', async () => {
  const { frames } = await record(1, { ms: 500, step: 100 });
  const out = resample(fromFrames(frames), 40);
  assert.ok(out.frames.every((f) => f.hands.left.image.length === 21 && f.face.head));
  assert.deepEqual(validateMotionFile(out), { ok: true, errors: [] });
});

test('migrate: a motion-file/0 from tracker.exportMotion becomes motion-file/1', async () => {
  const { frames, tracker } = await record(1, { ms: 600 });
  const legacy = tracker.exportMotion(frames);
  assert.equal(legacy.schema, 'motion-file/0');
  const up = migrate(legacy);
  assert.equal(up.schema, 'motion-file/1');
  assert.match(up.createdWith, /migrated by motion-format/);
  assert.equal(up.frames.length, frames.length);
  assert.deepEqual(parse(JSON.stringify(legacy)).schema, 'motion-file/1');
  assert.throws(() => migrate({ schema: 'nope' }), /Cannot migrate/);
  assert.equal(migrate(up), up);
});

test('summary: reports what a file holds', async () => {
  const { frames } = await record(1, { ms: 400 });
  const s = summary(fromFrames(frames));
  assert.equal(s.hasHands, true);
  assert.equal(s.hasFace, true);
  assert.equal(s.frames, frames.length);
  const arms = summary(selectRegions(fromFrames(frames), ['arms']));
  assert.equal(arms.hasHands, false);
});

test('motion-info command line: summary for a good file, readable failure for a bad one', async () => {
  const { frames } = await record(1, { ms: 400 });
  const dir = mkdtempSync(join(tmpdir(), 'mf-'));
  const good = join(dir, 'a.motion.json');
  writeFileSync(good, serialize(fromFrames(frames)));
  const out = JSON.parse(execFileSync('node', ['packages/motion-format/bin/motion-info.mjs', good], { encoding: 'utf8' }));
  assert.equal(out.schema, 'motion-file/1');
  const bad = join(dir, 'b.motion.json');
  writeFileSync(bad, '{"schema":"motion-file/1"}');
  const r = spawnSync('node', ['packages/motion-format/bin/motion-info.mjs', bad], { encoding: 'utf8' });
  assert.equal(r.status, 1);
  assert.match(r.stderr, /Not a valid motion file/);
  assert.equal(spawnSync('node', ['packages/motion-format/bin/motion-info.mjs'], { encoding: 'utf8' }).status, 2);
});
