import test from 'node:test';
import assert from 'node:assert/strict';
import { writeFileSync, mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { execFileSync } from 'node:child_process';
import {
  COCO_LABELS, ObjectTracker, assignHolders, boxIou, createSyntheticDetector, createSyntheticHandDetector,
  createSyntheticObjectDetector, createTracker,
} from '../packages/motion-tracker/src/index.js';
import { ReferenceLibrary, makeZip, crc32, readLibrary, toCoco, toYolo, toDatasetZip } from '../packages/reference-library/src/index.js';
import { fromFrames, parse, serialize } from '../packages/motion-format/src/index.js';

const manual = () => ({ schedule: () => 1, cancel: () => {} });
const det = (label, x, y, w = 0.1, h = 0.1, score = 0.9) => ({ label, score, box: { x, y, w, h } });

test('coco labels: 80 classes', () => {
  assert.equal(COCO_LABELS.length, 80);
  assert.equal(new Set(COCO_LABELS).size, 80);
});

test('boxIou: identical, disjoint, half', () => {
  const a = { x: 0, y: 0, w: 1, h: 1 };
  assert.equal(boxIou(a, a), 1);
  assert.equal(boxIou(a, { x: 2, y: 2, w: 1, h: 1 }), 0);
  assert.ok(Math.abs(boxIou(a, { x: 0.5, y: 0, w: 1, h: 1 }) - 1 / 3) < 1e-9);
});

test('objects: an id appears after minHits, stays, and ids are never reused', () => {
  const tr = new ObjectTracker({ minHits: 2, maxAgeS: 0.5 });
  assert.equal(tr.update([det('cup', 0.3, 0.3)], 0).objects.length, 0); // one hit is not enough
  const r = tr.update([det('cup', 0.31, 0.3)], 0.1);
  assert.deepEqual(r.objects.map((o) => o.id), ['object_1']);
  assert.deepEqual(r.entered, ['object_1']);
  for (let i = 2; i < 8; i += 1) assert.equal(tr.update([det('cup', 0.3 + i * 0.005, 0.3)], i * 0.1).objects[0].id, 'object_1');
  const gone = tr.update([], 2);
  assert.deepEqual(gone.exited, ['object_1']);
  tr.update([det('cup', 0.3, 0.3)], 2.1);
  assert.equal(tr.update([det('cup', 0.3, 0.3)], 2.2).objects[0].id, 'object_2');
});

test('objects: two of the same class keep their own ids while crossing, order does not matter', () => {
  const tr = new ObjectTracker({ minHits: 1, smoothing: 1 });
  let ids = null;
  for (let i = 0; i < 40; i += 1) {
    const t = i * 0.05;
    const a = det('cup', 0.1 + i * 0.02, 0.3);
    const b = det('cup', 0.9 - i * 0.02, 0.5);
    const out = tr.update(i % 2 ? [a, b] : [b, a], t).objects;
    const ya = out.find((o) => Math.abs(o.box.y - 0.3) < 0.01).id;
    const yb = out.find((o) => Math.abs(o.box.y - 0.5) < 0.01).id;
    ids ??= [ya, yb];
    assert.deepEqual([ya, yb], ids, `swap at ${i}`);
  }
});

test('objects: different classes never merge; low scores and people are ignored', () => {
  const tr = new ObjectTracker({ minHits: 1 });
  const r = tr.update([det('cup', 0.3, 0.3), det('bottle', 0.3, 0.3), det('person', 0.5, 0.5), det('book', 0.6, 0.6, 0.1, 0.1, 0.1)], 0);
  assert.deepEqual(r.objects.map((o) => o.label).sort(), ['bottle', 'cup']);
  assert.throws(() => new ObjectTracker({ every: 0 }), RangeError);
});

test('assignHolders: the hand inside the box holds it, a far hand does not', () => {
  const hand = (x, y) => ({ image: Array.from({ length: 21 }, () => ({ x, y })) });
  const objs = [{ id: 'object_1', label: 'cup', score: 1, box: { x: 0.4, y: 0.4, w: 0.1, h: 0.1 }, heldBy: null }, { id: 'object_2', label: 'book', score: 1, box: { x: 0.8, y: 0.8, w: 0.1, h: 0.1 }, heldBy: null }];
  const subjects = [{ id: 'person_1', image: [], hands: { left: null, right: hand(0.45, 0.45) } }, { id: 'person_2', image: [], hands: { left: hand(0.1, 0.1), right: null } }];
  assignHolders(objs, subjects);
  assert.deepEqual(objs[0].heldBy, { subject: 'person_1', hand: 'right' });
  assert.equal(objs[1].heldBy, null);
});

test('tracker: no object detector means no objects key; with one, frames carry tracked objects', async () => {
  const plain = createTracker({ detector: createSyntheticDetector(), smoothing: false, ...manual() });
  assert.equal('objects' in (await plain.tick(0)), false);
  const t = createTracker({ detector: createSyntheticDetector(), handDetector: createSyntheticHandDetector(), objectDetector: createSyntheticObjectDetector(), smoothing: false, ...manual() });
  const entered = [];
  t.on('object-enter', (e) => entered.push(e.label));
  let f;
  for (let i = 0; i < 12; i += 1) f = await t.tick(i * 100);
  const labels = f.objects.map((o) => o.label);
  for (const l of ['bottle', 'laptop', 'cup', 'sports ball']) assert.ok(labels.includes(l), `${l} missing`);
  assert.ok(entered.includes('bottle'));
  assert.ok(f.objects.every((o) => /^object_\d+$/.test(o.id) && o.box.w > 0));
});

test('tracker: the cup follows the right hand and is held by person_1', async () => {
  const t = createTracker({ detector: createSyntheticDetector(), handDetector: createSyntheticHandDetector(), objectDetector: createSyntheticObjectDetector(), smoothing: false, objects: { every: 1 }, ...manual() });
  let held = 0;
  let seen = 0;
  for (let i = 0; i < 60; i += 1) {
    const f = await t.tick(i * 50);
    const cup = f.objects.find((o) => o.label === 'cup');
    if (cup) {
      seen += 1;
      if (cup.heldBy?.subject === 'person_1' && cup.heldBy.hand === 'right') held += 1;
    }
  }
  assert.ok(seen > 40 && held / seen > 0.8, `held ${held} of ${seen}`);
});

test('tracker: the object model runs only every Nth frame', async () => {
  let calls = 0;
  const inner = createSyntheticObjectDetector();
  const t = createTracker({ detector: createSyntheticDetector(), objectDetector: { ...inner, detect: (...a) => { calls += 1; return inner.detect(...a); } }, objects: { every: 3 }, smoothing: false, ...manual() });
  for (let i = 0; i < 9; i += 1) await t.tick(i * 33);
  assert.equal(calls, 3);
});

test('recording keeps objects, validates, and round-trips', async () => {
  const t = createTracker({ detector: createSyntheticDetector(), objectDetector: createSyntheticObjectDetector(), objects: { every: 1 }, smoothing: false, ...manual() });
  t.record();
  for (let i = 0; i < 10; i += 1) await t.tick(i * 33);
  const file = fromFrames(t.stopRecording());
  assert.ok(file.frames.some((f) => f.objects?.length));
  assert.ok(parse(serialize(file)).frames.some((f) => f.objects?.length));
  file.frames[0].objects = [{ id: 'x' }];
  assert.throws(() => serialize(file), /objects/);
});

// ---- reference library --------------------------------------------------------------------
const frame = (t, objects, index = Math.round(t * 30)) => ({ t, index, objects });
const obj = (id, label, x = 0.3, held = false) => ({ id, label, score: 0.8, box: { x, y: 0.4, w: 0.1, h: 0.2 }, heldBy: held ? { subject: 'person_1', hand: 'right' } : null });

test('library: class table, held share, sample thinning and cap', () => {
  const lib = new ReferenceLibrary({ sampleEveryS: 1, maxSamples: 5 });
  for (let i = 0; i < 30; i += 1) lib.observe(frame(i / 10, [obj('object_1', 'cup', 0.3, i >= 15)]));
  lib.observe(frame(3.1, [obj('object_2', 'bottle')]));
  const rows = lib.classes();
  assert.equal(rows[0].label, 'cup');
  assert.equal(rows[0].sightings, 30);
  assert.equal(rows[0].heldShare, 0.5);
  assert.equal(rows[0].meanWidth, 0.1);
  assert.equal(lib.sampleCount, 4); // t = 0, 1, 2 for the cup (+ the bottle's first sighting)
  for (let i = 0; i < 10; i += 1) lib.observe(frame(10 + i * 2, [obj(`object_${i + 5}`, 'book')]));
  assert.equal(lib.sampleCount, 5);
  lib.clear();
  assert.equal(lib.classes().length, 0);
  assert.throws(() => new ReferenceLibrary({ maxSamples: 0 }), RangeError);
});

test('library file: round trip and readable errors', () => {
  const lib = new ReferenceLibrary();
  lib.observe(frame(0, [obj('object_1', 'cup')]));
  assert.equal(readLibrary(JSON.stringify(lib.toJSON())).classes[0].label, 'cup');
  assert.throws(() => readLibrary('nope'), /not valid JSON/);
  assert.throws(() => readLibrary('{"schema":"x"}'), /reference-library\/1/);
});

const samples = () => {
  const lib = new ReferenceLibrary({ sampleEveryS: 0 });
  lib.observe(frame(0, [obj('object_1', 'cup', 0.1), obj('object_2', 'bottle', 0.6)], 0));
  lib.observe(frame(1, [obj('object_1', 'cup', 0.2)], 30));
  return lib.samples;
};

test('coco export: ids, pixel boxes, one image per frame', () => {
  const c = toCoco(samples(), { width: 1000, height: 500 });
  assert.deepEqual(c.categories.map((x) => x.name), ['bottle', 'cup']);
  assert.equal(c.images.length, 2);
  assert.equal(c.annotations.length, 3);
  const cup = c.annotations.find((a) => a.category_id === 2 && a.image_id === 1);
  assert.deepEqual(cup.bbox, [100, 200, 100, 100]);
  assert.equal(cup.area, 10000);
  assert.ok(c.annotations.every((a) => a.id > 0 && a.iscrowd === 0));
});

test('yolo export: normalised centre boxes per frame and a class list', () => {
  const y = toYolo(samples());
  assert.deepEqual(y.classes, ['bottle', 'cup']);
  const first = y.labels['frame_000000.txt'].trim().split('\n');
  assert.equal(first.length, 2);
  assert.ok(first.includes('1 0.150000 0.500000 0.100000 0.200000'));
  assert.ok(Object.keys(y.labels).length === 2);
});

test('zip: valid for an independent reader, crc correct, bad names refused', () => {
  assert.equal(crc32(new TextEncoder().encode('123456789')), 0xcbf43926);
  const bytes = toDatasetZip(samples(), { images: { 0: new Uint8Array([1, 2, 3]) } });
  const dir = mkdtempSync(join(tmpdir(), 'zip-'));
  const path = join(dir, 'd.zip');
  writeFileSync(path, bytes);
  const out = execFileSync('python3', ['-I', '-c', `import zipfile,sys\nz=zipfile.ZipFile(sys.argv[1])\nassert z.testzip() is None\nprint(sorted(z.namelist()))\nprint(z.read('classes.txt').decode().split())`, path]).toString();
  assert.match(out, /annotations\.coco\.json/);
  assert.match(out, /images\/frame_000000\.jpg/);
  assert.match(out, /labels\/frame_000001\.txt/);
  assert.match(out, /\['bottle', 'cup'\]/);
  assert.throws(() => makeZip({ '../evil': 'x' }), RangeError);
});
