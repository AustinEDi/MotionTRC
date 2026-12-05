import { makeZip } from './zip.js';

const pad = (n, w = 6) => String(n).padStart(w, '0');
const imageName = (i) => `frame_${pad(i)}.jpg`;

/** Classes in a stable order: the labels that actually appear, alphabetically. */
function classList(samples) {
  return [...new Set(samples.map((s) => s.label))].sort();
}

/**
 * COCO detection JSON from library samples. Each sample is its own "image" (a frame), with the
 * box in pixels of the given picture size. Category ids start at 1 as COCO tools expect.
 */
export function toCoco(samples, { width = 640, height = 480, description = 'MotionTRC reference library' } = {}) {
  const labels = classList(samples);
  const catId = new Map(labels.map((l, i) => [l, i + 1]));
  const images = [];
  const annotations = [];
  const byFrame = new Map();
  for (const s of samples) {
    const key = s.frameIndex ?? `s${s.index}`;
    if (!byFrame.has(key)) {
      byFrame.set(key, images.length + 1);
      images.push({ id: images.length + 1, file_name: imageName(byFrame.size - 1), width, height, time_s: s.t });
    }
    const w = s.box.w * width;
    const h = s.box.h * height;
    annotations.push({
      id: annotations.length + 1,
      image_id: byFrame.get(key),
      category_id: catId.get(s.label),
      bbox: [Math.round(s.box.x * width * 10) / 10, Math.round(s.box.y * height * 10) / 10, Math.round(w * 10) / 10, Math.round(h * 10) / 10],
      area: Math.round(w * h * 10) / 10,
      iscrowd: 0,
      score: s.score,
    });
  }
  return { info: { description, version: '1', year: new Date().getFullYear() }, images, annotations, categories: labels.map((name, i) => ({ id: i + 1, name })) };
}

/**
 * YOLO labels from library samples: one text file per frame, a line per object
 * "class cx cy w h" with everything 0..1, plus classes.txt. Returns { labels, classes }.
 */
export function toYolo(samples) {
  const classes = classList(samples);
  const idx = new Map(classes.map((l, i) => [l, i]));
  const frames = new Map();
  for (const s of samples) {
    const key = s.frameIndex ?? `s${s.index}`;
    if (!frames.has(key)) frames.set(key, []);
    const cx = Math.min(1, Math.max(0, s.box.x + s.box.w / 2));
    const cy = Math.min(1, Math.max(0, s.box.y + s.box.h / 2));
    const w = Math.min(1, s.box.w);
    const h = Math.min(1, s.box.h);
    frames.get(key).push(`${idx.get(s.label)} ${cx.toFixed(6)} ${cy.toFixed(6)} ${w.toFixed(6)} ${h.toFixed(6)}`);
  }
  const labels = {};
  [...frames.values()].forEach((lines, i) => {
    labels[`frame_${pad(i)}.txt`] = `${lines.join('\n')}\n`;
  });
  return { labels, classes };
}

/**
 * One zip with COCO json, YOLO labels, classes.txt, data.yaml and a README. `images` (optional) is
 * { frameKey: Uint8Array jpeg } keyed by the sample's frameIndex; they go in images/ with the same
 * names the labels use. Without images the labels still work once you add pictures yourself.
 */
export function toDatasetZip(samples, { width = 640, height = 480, images = {} } = {}) {
  const coco = toCoco(samples, { width, height });
  const yolo = toYolo(samples);
  const files = {
    'annotations.coco.json': JSON.stringify(coco, null, 1),
    'classes.txt': `${yolo.classes.join('\n')}\n`,
    'data.yaml': `path: .\ntrain: images\nval: images\nnames:\n${yolo.classes.map((c, i) => `  ${i}: ${c}`).join('\n')}\n`,
    'README.txt': `MotionTRC dataset export.\nFrames: ${coco.images.length}, boxes: ${coco.annotations.length}, classes: ${yolo.classes.length}.\n` +
      (Object.keys(images).length ? 'Pictures are in images/. They show whatever the camera saw, including people: keep them private.\n' : 'No pictures were included. Add images named like frame_000000.jpg to use these labels.\n'),
  };
  for (const [name, text] of Object.entries(yolo.labels)) files[`labels/${name}`] = text;
  // pictures are matched to frames in the order frames first appear
  const order = [];
  for (const s of samples) {
    const key = s.frameIndex ?? `s${s.index}`;
    if (!order.includes(key)) order.push(key);
  }
  order.forEach((key, i) => {
    if (images[key]) files[`images/${imageName(i)}`] = images[key];
  });
  return makeZip(files);
}
