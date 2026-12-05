import {
  ALL_REGIONS,
  FINGERS,
  HAND_BONES,
  createMediaPipeFaceDetector,
  createMediaPipeHandDetector,
  createMediaPipeObjectDetector,
  createSyntheticObjectDetector,
  createMediaPipePoseDetector,
  createSyntheticDetector,
  createSyntheticFaceDetector,
  createSyntheticHandDetector,
  FACE_LINES,
  FACE_PARTS,
  IRIS_CENTRES,
  analyzeBalance,
  balanceFrame,
  createTracker,
  faceSummary,
  fileSource,
  groupBlendshapes,
  webcamSource,
} from '../packages/motion-tracker/src/index.js';

import {
  PRESETS, adviseOne, bipedNames, checkLegs, getBiped, retargetLegs, summarise, buildProgram, checkScript, clampSpeed, concatScripts, fk, getPreset, loopScript, mirrorScript, normalizeRobot,
  presetNames, retarget, reverseScript, slowDown, smoothScript, toArduino, toCsv, toJointTrajectory, toRos2Node,
  toServoStream, toUrdf, trimScript,
} from '../packages/robot-sim/src/index.js';
import { fromFrames, parse, serialize, summary } from '../packages/motion-format/src/index.js';
import { ReferenceLibrary, toCoco, toDatasetZip } from '../packages/reference-library/src/index.js';

const $ = (id) => document.getElementById(id);
const video = $('video');
const canvas = $('overlay');
const ctx = canvas.getContext('2d');
const statusEl = $('status');
const stage = $('stage');

const BONES = [
  [11, 12], [11, 13], [13, 15], [12, 14], [14, 16], [11, 23], [12, 24], [23, 24],
  [23, 25], [25, 27], [24, 26], [26, 28], [15, 17], [15, 19], [15, 21], [16, 18],
  [16, 20], [16, 22], [27, 29], [27, 31], [28, 30], [28, 32],
];

const HAND_POSE_POINTS = new Set([17, 18, 19, 20, 21, 22]); // coarse pose hand points, replaced by the hand model
const PALETTE = ['#f4a63a', '#4cc9f0', '#7ddc8a', '#d98cf0', '#ff7b72', '#e3c75a'];
const colorFor = (id) => PALETTE[(Number(id.slice(7)) - 1) % PALETTE.length];

let tracker = null;
let mirrored = false;

function setStatus(text, isError = false) {
  statusEl.textContent = text;
  statusEl.className = isError ? 'err' : '';
}

const JOINT_TAGS = {
  leftElbow: [13, 'L ELB'], rightElbow: [14, 'R ELB'], leftShoulder: [11, 'L SHO'], rightShoulder: [12, 'R SHO'],
  leftHip: [23, 'L HIP'], rightHip: [24, 'R HIP'], leftKnee: [25, 'L KNEE'], rightKnee: [26, 'R KNEE'],
};
const opt = (id) => Boolean($(id)?.checked);
const fontSize = () => Math.round(Math.max(canvas.width, canvas.height) / 30);

/** Which pose landmarks are really in view. Uses the tracker's flags, or the score for replayed files. */
function visibleOf(s) {
  if (s.visible) return s.visible;
  return s.image.map((p) => Boolean(p) && (p.v ?? 1) >= 0.5 && p.x > -0.05 && p.x < 1.05 && p.y > -0.05 && p.y < 1.05);
}

function label(text, x, y, color, size = fontSize()) {
  ctx.save();
  ctx.translate(x, y);
  if (mirrored) ctx.scale(-1, 1); // keep the text readable on the mirrored webcam view
  ctx.font = `${size}px system-ui, sans-serif`;
  ctx.textAlign = 'center';
  ctx.lineWidth = 4;
  ctx.strokeStyle = 'rgba(0,0,0,0.75)';
  ctx.strokeText(text, 0, 0);
  ctx.fillStyle = color;
  ctx.fillText(text, 0, 0);
  ctx.restore();
}

function seg(x1, y1, x2, y2, color, width = 1) {
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  ctx.beginPath();
  ctx.moveTo(x1, y1);
  ctx.lineTo(x2, y2);
  ctx.stroke();
}

function drawHand(hand, color, w, h) {
  if (!hand) return;
  ctx.strokeStyle = color;
  ctx.lineWidth = 2;
  for (const [a, b] of HAND_BONES) {
    ctx.beginPath();
    ctx.moveTo(hand.image[a].x * w, hand.image[a].y * h);
    ctx.lineTo(hand.image[b].x * w, hand.image[b].y * h);
    ctx.stroke();
  }
  ctx.fillStyle = '#ffffff';
  for (const p of hand.image) {
    ctx.beginPath();
    ctx.arc(p.x * w, p.y * h, 2.5, 0, Math.PI * 2);
    ctx.fill();
  }
}

function loop(lm, idx, w, h, close = true) {
  ctx.beginPath();
  idx.forEach((k, i) => {
    const p = lm[k];
    if (i === 0) ctx.moveTo(p.x * w, p.y * h);
    else ctx.lineTo(p.x * w, p.y * h);
  });
  if (close) ctx.closePath();
  ctx.stroke();
}

/** Face outline, eyes, brows, lips and irises from the 478-point mesh. Cheap: a few short paths. */
function drawFaceMesh(f, color, w, h, dots) {
  const lm = f.landmarks;
  if (dots) {
    ctx.fillStyle = 'rgba(255,255,255,0.55)';
    for (let i = 0; i < lm.length; i += 1) ctx.fillRect(lm[i].x * w - 0.75, lm[i].y * h - 0.75, 1.5, 1.5);
  }
  ctx.lineJoin = 'round';
  ctx.strokeStyle = 'rgba(255,255,255,0.7)';
  ctx.lineWidth = 1.5;
  loop(lm, FACE_PARTS.oval, w, h);
  ctx.strokeStyle = color;
  ctx.lineWidth = 2;
  for (const name of ['rightEye', 'leftEye', 'lipsOuter', 'lipsInner']) loop(lm, FACE_PARTS[name], w, h);
  for (const name of FACE_LINES) loop(lm, FACE_PARTS[name], w, h, false);
  ctx.strokeStyle = '#ffffff';
  for (const name of ['rightIris', 'leftIris']) loop(lm, FACE_PARTS[name], w, h);
  ctx.fillStyle = '#ffffff';
  for (const k of [IRIS_CENTRES.right, IRIS_CENTRES.left]) {
    ctx.beginPath();
    ctx.arc(lm[k].x * w, lm[k].y * h, 2, 0, Math.PI * 2);
    ctx.fill();
  }
}

// ---- texture: a coarse dot "scan" of the person, sampled from a tiny copy of the video ----
let sampler = null;
const LEVELS = [0.28, 0.5, 0.72, 0.95];

function distToSegment(px, py, ax, ay, bx, by) {
  const dx = bx - ax;
  const dy = by - ay;
  const len2 = dx * dx + dy * dy;
  const t = len2 === 0 ? 0 : Math.max(0, Math.min(1, ((px - ax) * dx + (py - ay) * dy) / len2));
  return Math.hypot(px - (ax + t * dx), py - (ay + t * dy));
}

function drawTexture(frame) {
  if (!video.videoWidth || video.readyState < 2) return; // simulated people have no picture
  const cols = Number($('tex-detail').value) || 64;
  const rows = Math.max(8, Math.round((cols * canvas.height) / canvas.width));
  if (!sampler || sampler.cols !== cols || sampler.rows !== rows) {
    const c = document.createElement('canvas');
    c.width = cols;
    c.height = rows;
    sampler = { c, cols, rows, x: c.getContext('2d', { willReadFrequently: true }) };
  }
  sampler.x.drawImage(video, 0, 0, cols, rows);
  const data = sampler.x.getImageData(0, 0, cols, rows).data;
  const cw = canvas.width / cols;
  const ch = canvas.height / rows;
  const buckets = LEVELS.map(() => []);
  for (const s of frame.subjects) {
    const vis = visibleOf(s);
    const segs = [];
    for (const [a, b] of BONES) if (vis[a] && vis[b]) segs.push([s.image[a].x, s.image[a].y, s.image[b].x, s.image[b].y]);
    const nose = vis[0] ? s.image[0] : null;
    const sh = vis[11] && vis[12] ? Math.hypot(s.image[11].x - s.image[12].x, s.image[11].y - s.image[12].y) : 0.2;
    const r = Math.max(0.05, sh * 0.4);
    if (nose) segs.push([nose.x, nose.y - r * 0.2, nose.x, nose.y + r * 0.6]);
    if (segs.length === 0) continue;
    const xs = segs.flatMap((g) => [g[0], g[2]]);
    const ys = segs.flatMap((g) => [g[1], g[3]]);
    const x0 = Math.max(0, Math.floor((Math.min(...xs) - r) * cols));
    const x1 = Math.min(cols - 1, Math.ceil((Math.max(...xs) + r) * cols));
    const y0 = Math.max(0, Math.floor((Math.min(...ys) - r) * rows));
    const y1 = Math.min(rows - 1, Math.ceil((Math.max(...ys) + r) * rows));
    for (let j = y0; j <= y1; j += 1) {
      for (let i = x0; i <= x1; i += 1) {
        const px = (i + 0.5) / cols;
        const py = (j + 0.5) / rows;
        if (!segs.some((g) => distToSegment(px, py, g[0], g[1], g[2], g[3]) < r)) continue;
        const o = (j * cols + i) * 4;
        const lum = (0.299 * data[o] + 0.587 * data[o + 1] + 0.114 * data[o + 2]) / 255;
        if (lum < 0.12) continue;
        buckets[Math.min(3, Math.floor(lum * 4))].push(i * cw, j * ch);
      }
    }
  }
  buckets.forEach((pts, level) => {
    ctx.fillStyle = `rgba(255,255,255,${LEVELS[level]})`;
    const size = Math.max(cw, ch) * (0.3 + level * 0.15);
    ctx.beginPath();
    for (let k = 0; k < pts.length; k += 2) ctx.rect(pts[k] + (cw - size) / 2, pts[k + 1] + (ch - size) / 2, size, size);
    ctx.fill();
  });
}

function drawTags(s, vis, color, w, h) {
  const fs = Math.round(fontSize() * 0.8);
  for (const [name, [vertex, text]] of Object.entries(JOINT_TAGS)) {
    const v = s.angles[name];
    if (v === null || v === undefined || !vis[vertex]) continue;
    const p = s.image[vertex];
    const out = p.x < 0.5 ? -1 : 1;
    const tx = Math.max(fs * 3, Math.min(w - fs * 3, p.x * w + out * w * 0.09));
    const ty = p.y * h - fs * 0.6;
    seg(p.x * w, p.y * h, tx - out * fs * 1.6, ty + fs * 0.3, color, 1);
    label(`${text} ${Math.round(v)}°`, tx, ty, color, fs);
  }
  if (s.face) {
    const a = s.face.anchor;
    const sm = faceSummary(s.face.blendshapes);
    const out = a.x < 0.5 ? 1 : -1;
    const tx = Math.max(fs * 4, Math.min(w - fs * 4, a.x * w + out * w * 0.16));
    seg(a.x * w, a.y * h, tx - out * fs * 2.4, a.y * h - fs * 0.3, color, 1);
    if (s.face.head) label(`YAW ${Math.round(s.face.head.yaw)} PIT ${Math.round(s.face.head.pitch)} ROL ${Math.round(s.face.head.roll)}`, tx, a.y * h - fs * 1.2, '#ffffff', fs);
    label(sm.expression.toUpperCase(), tx, a.y * h, color, fs);
  }
}

function drawObjects(frame, w, h) {
  const fs = Math.round(fontSize() * 0.75);
  for (const o of frame.objects ?? []) {
    const color = o.heldBy ? colorFor(o.heldBy.subject) : '#e8edf4';
    ctx.strokeStyle = color;
    ctx.lineWidth = o.heldBy ? 3 : 2;
    ctx.setLineDash(o.heldBy ? [] : [6, 4]);
    ctx.strokeRect(o.box.x * w, o.box.y * h, o.box.w * w, o.box.h * h);
    ctx.setLineDash([]);
    const tag = `${o.id.replace('object_', '#')} ${o.label} ${Math.round(o.score * 100)}%${o.heldBy ? ` · ${o.heldBy.hand[0].toUpperCase()} hand` : ''}`;
    label(tag, Math.min(w - fs * 6, Math.max(fs * 6, (o.box.x + o.box.w / 2) * w)), Math.max(fs, o.box.y * h - 5), color, fs);
  }
}

function draw(frame) {
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);
  if (opt('opt-tex')) {
    try {
      drawTexture(frame);
    } catch {
      $('opt-tex').checked = false;
      $('low-power').textContent = 'Texture stopped: this browser would not let me read the video. Everything else still works.';
    }
  }
  if (opt('opt-boxes')) drawObjects(frame, w, h);
  for (const s of frame.subjects) {
    const color = colorFor(s.id);
    const vis = visibleOf(s);
    ctx.strokeStyle = color;
    ctx.lineWidth = s.id === frame.selected ? 5 : 3;
    const hasHands = Boolean(s.hands && (s.hands.left || s.hands.right));
    for (const [a, b] of BONES) {
      if (hasHands && (HAND_POSE_POINTS.has(a) || HAND_POSE_POINTS.has(b))) continue;
      if (!vis[a] || !vis[b]) continue; // never draw a bone that is not really in view
      ctx.beginPath();
      ctx.moveTo(s.image[a].x * w, s.image[a].y * h);
      ctx.lineTo(s.image[b].x * w, s.image[b].y * h);
      ctx.stroke();
    }
    ctx.fillStyle = color;
    s.image.forEach((p, i) => {
      if (!vis[i] || (hasHands && HAND_POSE_POINTS.has(i))) return;
      if (i >= 1 && i <= 10 && s.face?.landmarks) return; // the face mesh replaces the coarse face points
      ctx.beginPath();
      ctx.arc(p.x * w, p.y * h, 4, 0, Math.PI * 2);
      ctx.fill();
    });
    if (s.face) {
      if (s.face.landmarks && opt('opt-mesh')) drawFaceMesh(s.face, color, w, h, opt('opt-tex'));
      else {
        ctx.strokeStyle = color;
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.arc(s.face.anchor.x * w, s.face.anchor.y * h, 14, 0, Math.PI * 2);
        ctx.stroke();
      }
    }
    for (const hand of [s.hands?.left, s.hands?.right]) drawHand(hand, color, w, h);
    if (opt('opt-hud')) {
      const top = s.image.filter((p, i) => p && vis[i]).reduce((m, p) => (p.y < m.y ? p : m), { y: Infinity, x: 0 });
      if (top.y !== Infinity) label(s.id, top.x * w, Math.max(top.y * h - 12, fontSize()), color);
      drawTags(s, vis, color, w, h);
    }
  }
}

// ---- speed watch: if the device struggles, the optional extras switch themselves off ----
const perf = { last: 0, ms: 0, fps: 0, slowSince: 0, lowPower: false };

function watchSpeed(frame) {
  const now = performance.now();
  if (perf.last) {
    const dt = now - perf.last;
    perf.ms = perf.ms ? perf.ms * 0.9 + dt * 0.1 : dt;
    perf.fps = 1000 / perf.ms;
  }
  perf.last = now;
  const heavy = opt('opt-tex');
  if (heavy && perf.fps > 0 && perf.fps < 8) {
    perf.slowSince ||= now;
    if (now - perf.slowSince > 3000) {
      $('opt-tex').checked = false;
      perf.lowPower = true;
      perf.slowSince = 0;
      $('low-power').textContent = 'Low power: the texture was switched off because the frame rate fell below 8. Turn it on again, or pick Low detail.';
    }
  } else perf.slowSince = 0;
  return frame;
}

// ---- objects and the reference library ----
const lib = new ReferenceLibrary();
const pictures = {}; // frameIndex -> jpeg bytes, only when the person asked for pictures
let pictureCount = 0;
let pictureSize = { width: 640, height: 480 };
const MAX_PICTURES = 150;

function captureFor(frame) {
  if (!opt('opt-images') || pictureCount >= MAX_PICTURES || !video.videoWidth || video.readyState < 2 || frame.index === undefined) return;
  const need = lib.lastSample;
  if (!need || need.frameIndex !== frame.index || pictures[frame.index]) return;
  const c = document.createElement('canvas');
  c.width = canvas.width;
  c.height = canvas.height;
  try {
    c.getContext('2d').drawImage(video, 0, 0, c.width, c.height);
    pictureSize = { width: c.width, height: c.height };
    pictures[frame.index] = null; // reserve the slot so it is taken once
    pictureCount += 1;
    c.toBlob(async (b) => {
      if (b) pictures[frame.index] = new Uint8Array(await b.arrayBuffer());
    }, 'image/jpeg', 0.7);
  } catch {
    $('opt-images').checked = false;
  }
}

function showObjects(frame) {
  const list = $('objects-list');
  if (!frame.objects) return;
  list.innerHTML = frame.objects.length === 0
    ? '<span class="dim">No objects in view.</span>'
    : `<table><tbody>${frame.objects.map((o) => `<tr><td>${o.id.replace('object_', '#')} ${o.label}</td><td>${Math.round(o.score * 100)}%${o.heldBy ? ` · held by ${o.heldBy.subject} (${o.heldBy.hand})` : ''}</td></tr>`).join('')}</tbody></table>`;
  const rows = lib.classes();
  $('library-table').innerHTML = rows.length === 0
    ? '<span class="dim">Nothing seen yet.</span>'
    : `<table><tbody><tr><td class="dim">Class</td><td class="dim">seen · objects · held · size</td></tr>${rows.slice(0, 12).map((r) => `<tr><td>${r.label}</td><td>${r.sightings} · ${r.objects} · ${Math.round(r.heldShare * 100)}% · ${Math.round(r.meanWidth * 100)}×${Math.round(r.meanHeight * 100)}%</td></tr>`).join('')}</tbody></table>`;
  $('lib-note').textContent = `${lib.sampleCount} samples${pictureCount ? `, ${pictureCount} pictures` : ''} ready to export.`;
}

function downloadBytes(name, bytes, type) {
  const url = URL.createObjectURL(new Blob([bytes], { type }));
  const a = document.createElement('a');
  a.href = url;
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

$('lib-zip').addEventListener('click', () => {
  if (lib.sampleCount === 0) return setStatus('The library is empty. Run with "Track objects" ticked first.', true);
  const images = Object.fromEntries(Object.entries(pictures).filter(([, v]) => v));
  downloadBytes('motiontrc-dataset.zip', toDatasetZip(lib.samples, { ...pictureSize, images }), 'application/zip');
  setStatus(`Saved ${lib.sampleCount} samples (COCO + YOLO).${Object.keys(images).length ? ' The pictures show people: keep the zip private.' : ''}`);
});
$('lib-coco').addEventListener('click', () => {
  if (lib.sampleCount === 0) return setStatus('The library is empty. Run with "Track objects" ticked first.', true);
  download('motiontrc.coco.json', JSON.stringify(toCoco(lib.samples, pictureSize)));
});
$('lib-json').addEventListener('click', () => {
  if (lib.sampleCount === 0) return setStatus('The library is empty. Run with "Track objects" ticked first.', true);
  download('motiontrc-library.json', JSON.stringify(lib.toJSON()));
});
$('lib-clear').addEventListener('click', () => {
  lib.clear();
  for (const k of Object.keys(pictures)) delete pictures[k];
  pictureCount = 0;
  $('library-table').innerHTML = '<span class="dim">Nothing seen yet.</span>';
  $('lib-note').textContent = '';
});

const pct = (v) => `${Math.round(v * 100)}%`;
const deg = (v) => (v === null || v === undefined ? '–' : `${Math.round(v)}°`);
const kv = (rows) => rows.map(([a, b]) => `<span class="dim">${a}</span><span>${b}</span>`).join('');
const REGION_NAMES = ['face', 'head', 'torso', 'arms', 'hands', 'legs'];

function pickSubject(frame) {
  return frame.subjects.find((x) => x.id === frame.selected) ?? frame.subjects[0];
}

function showSummary(frame) {
  const box = $('summary');
  const hud = $('hud');
  const fps = perf.fps ? `${perf.fps.toFixed(0)} fps` : '';
  hud.textContent = [`TRC ${fps}`, `${frame.subjects.length} ${frame.subjects.length === 1 ? 'person' : 'people'}`, ...frame.subjects.map((s) => `${s.id}  ${(s.parts ?? []).join(' ') || '–'}`)].join('\n');
  if (frame.subjects.length === 0) {
    box.innerHTML = '<h2>Summary</h2><span class="dim">Nobody in view.</span>';
    return;
  }
  box.innerHTML = '<h2>Summary</h2>' + frame.subjects.map((s) => {
    const parts = s.parts ?? REGION_NAMES;
    const chips = REGION_NAMES.map((r) => `<span class="chip ${parts.includes(r) ? '' : 'off'}">${r}</span>`).join('');
    const vis = visibleOf(s);
    const rows = [['Landmarks in view', `${vis.filter(Boolean).length} / ${vis.length}`]];
    for (const [name, [vertex]] of Object.entries(JOINT_TAGS)) if (vis[vertex] && s.angles[name] !== null && s.angles[name] !== undefined) rows.push([name.replace(/([A-Z])/g, ' $1').toLowerCase(), deg(s.angles[name])]);
    if (s.face) {
      const sm = faceSummary(s.face.blendshapes);
      if (s.face.head) rows.push(['head yaw / pitch / roll', `${deg(s.face.head.yaw)} ${deg(s.face.head.pitch)} ${deg(s.face.head.roll)}`]);
      rows.push(['expression', sm.expression], ['eyes open', `${pct(sm.eyeOpen.left)} / ${pct(sm.eyeOpen.right)}`], ['mouth open', pct(sm.mouthOpen)]);
    }
    const bal = s.world ? balanceFrame(s.world) : null;
    if (bal?.assessed) rows.push(['balance', bal.inside ? `steady, ${bal.marginCm} cm to the edge` : `TIPPING, ${Math.abs(bal.marginCm)} cm outside`]);
    else if (bal) rows.push(['balance', `not checked (${bal.reason})`]);
    const held = (frame.objects ?? []).filter((o) => o.heldBy?.subject === s.id).map((o) => o.label);
    if (held.length) rows.push(['holding', held.join(', ')]);
    if (s.hands) rows.push(['hands', ['left', 'right'].filter((k) => s.hands[k]).join(' + ') || 'none']);
    return `<div style="margin-bottom:10px"><span class="swatch" style="background:${colorFor(s.id)}"></span> <b>${s.id}</b>${s.id === frame.selected ? ' (following)' : ''}<div class="chips">${chips}</div><div class="kv">${kv(rows)}</div></div>`;
  }).join('');
}

function showDetails(frame) {
  showObjects(frame);
  showBalance(pickSubject(frame));
  const s = pickSubject(frame);
  const quality = $('pose-quality').value;
  $('perf').innerHTML = kv([
    ['Frame rate', perf.fps ? `${perf.fps.toFixed(1)} fps` : '–'],
    ['Frame time', perf.ms ? `${perf.ms.toFixed(0)} ms` : '–'],
    ['Body model', quality],
    ['Texture', opt('opt-tex') ? `on, ${$('tex-detail').value} columns` : 'off'],
    ['Face mesh', opt('opt-mesh') ? 'on (478 points)' : 'off'],
    ['Low power switch', perf.lowPower ? 'texture was switched off' : 'not needed'],
    ['Processor threads', String(navigator.hardwareConcurrency ?? '–')],
  ]);
  $('body-title').textContent = s ? `Body · ${s.id}` : 'Body';
  if (!s) {
    $('body-parts').innerHTML = '<span class="dim">Nobody in view.</span>';
    $('body-kv').innerHTML = '';
  } else {
    const vis = visibleOf(s);
    const parts = s.parts ?? REGION_NAMES;
    $('body-parts').innerHTML = `<div class="chips">${REGION_NAMES.map((r) => `<span class="chip ${parts.includes(r) ? '' : 'off'}">${r}</span>`).join('')}</div>`;
    const NAMES = ['nose', 'l eye in', 'l eye', 'l eye out', 'r eye in', 'r eye', 'r eye out', 'l ear', 'r ear', 'mouth l', 'mouth r', 'l shoulder', 'r shoulder', 'l elbow', 'r elbow', 'l wrist', 'r wrist', 'l pinky', 'r pinky', 'l index', 'r index', 'l thumb', 'r thumb', 'l hip', 'r hip', 'l knee', 'r knee', 'l ankle', 'r ankle', 'l heel', 'r heel', 'l toe', 'r toe'];
    const hidden = NAMES.filter((_, i) => !vis[i]);
    $('body-kv').innerHTML = kv([
      ['In view', `${vis.filter(Boolean).length} of ${vis.length}`],
      ['Hidden', hidden.length ? hidden.join(', ') : 'none'],
      ['Scale', 'cm (world)'],
    ]);
  }
  $('angles-title').textContent = s ? `Joint angles (deg) · ${s.id}` : 'Joint angles (deg)';
  const rows = s ? Object.entries(s.angles) : [];
  $('angles').innerHTML = rows
    .map(([name, v]) => `<tr><td>${name}</td><td>${v === null ? 'not in view' : v.toFixed(1)}</td></tr>`)
    .join('');
  showHandAngles(s);
  showFace(s);
}

function showAngles(frame) {
  watchSpeed(frame);
  if (frame.objects) {
    lib.observe(frame);
    captureFor(frame);
  }
  showSummary(frame);
  if (!$('page-details').hidden) showDetails(frame);
}

function showFace(s) {
  const box = $('face-panel');
  if (!s || s.face === undefined) {
    box.hidden = true;
    return;
  }
  box.hidden = false;
  const f = s.face;
  if (!f) {
    $('face-head').textContent = 'No face found for this person.';
    $('face-kv').innerHTML = '';
    $('face-bars').innerHTML = '';
    return;
  }
  $('face-head').textContent = f.head
    ? `Head  yaw ${f.head.yaw.toFixed(0)}°  pitch ${f.head.pitch.toFixed(0)}°  roll ${f.head.roll.toFixed(0)}°`
    : 'Head pose unavailable.';
  const sm = faceSummary(f.blendshapes);
  $('face-kv').innerHTML = kv([
    ['Expression', sm.expression],
    ['Eyes open L / R', `${pct(sm.eyeOpen.left)} / ${pct(sm.eyeOpen.right)}`],
    ['Blink', pct(sm.blink)],
    ['Mouth open', pct(sm.mouthOpen)],
    ['Smile', pct(sm.smile)],
    ['Frown', pct(sm.frown)],
    ['Brow raise / lower', `${pct(sm.browRaise)} / ${pct(sm.browDown)}`],
    ['Gaze (x, y)', `${sm.gaze.x.toFixed(2)}, ${sm.gaze.y.toFixed(2)}`],
    ['Mesh points', f.landmarks ? String(f.landmarks.length) : 'off'],
  ]);
  const groups = groupBlendshapes(f.blendshapes);
  $('face-bars').innerHTML = Object.entries(groups)
    .map(([g, items]) => {
      const top = Object.entries(items).filter(([, v]) => v >= 0.03).sort((a, b) => b[1] - a[1]).slice(0, 5);
      if (top.length === 0) return '';
      return `<h2 style="margin-top:10px">${g}</h2>` + top
        .map(([name, v]) => `<div class="bar"><span>${name}</span><span class="track"><span class="fill" style="width:${Math.round(v * 100)}%"></span></span><span class="val">${v.toFixed(2)}</span></div>`)
        .join('');
    })
    .join('');
}

const cap = (t) => t[0].toUpperCase() + t.slice(1);

function showHandAngles(s) {
  const box = $('hand-panel');
  const left = s?.hands?.left;
  const right = s?.hands?.right;
  if (!s?.hands) {
    box.hidden = true;
    return;
  }
  box.hidden = false;
  const fmt = (hand, finger) => {
    if (!hand) return '–';
    const joints = finger === 'thumb' ? ['Cmc', 'Mcp', 'Ip'] : ['Mcp', 'Pip', 'Dip'];
    return joints.map((j) => { const v = hand.angles[finger + j]; return v === null ? '–' : Math.round(v); }).join(' / ');
  };
  $('hand-angles').innerHTML =
    '<tr><td class="dim">Finger (3 joints)</td><td class="dim">Left</td><td class="dim">Right</td></tr>' +
    FINGERS.map((f) => `<tr><td>${cap(f)}</td><td>${fmt(left, f)}</td><td>${fmt(right, f)}</td></tr>`).join('');
}

function renderPeople() {
  const ids = tracker?.subjectIds ?? [];
  const box = $('people-list');
  if (ids.length === 0) {
    box.innerHTML = '<span class="dim">Nobody yet.</span>';
    return;
  }
  box.innerHTML = ids
    .map(
      (id) => `<div class="person"><span class="name"><span class="swatch" style="background:${colorFor(id)}"></span>${id}</span>` +
        `<button data-id="${id}" aria-pressed="${tracker.selected === id}">${tracker.selected === id ? 'Following' : 'Follow'}</button></div>`,
    )
    .join('');
}

function selectedRegions() {
  return ALL_REGIONS.filter((r) => $(`region-${r}`).checked);
}

function buildRegionBoxes() {
  $('regions').innerHTML = ALL_REGIONS.map(
    (r) => `<label><input type="checkbox" id="region-${r}" checked> ${r}</label>`,
  ).join('');
  for (const r of ALL_REGIONS) {
    $(`region-${r}`).addEventListener('change', () => {
      const chosen = selectedRegions();
      if (chosen.length === 0) {
        $(`region-${r}`).checked = true; // at least one region must stay selected
        return;
      }
      tracker?.setRegions(chosen);
    });
  }
}

function setRunning(running) {
  $('btn-stop').disabled = !running;
  $('btn-rec').disabled = !running;
  for (const id of ['btn-webcam', 'btn-sim', 'file', 'people', 'opt-objects']) $(id).disabled = running;
}

async function begin(kind, file) {
  stopReplayLoop();
  replay = null;
  $('replay').hidden = true;
  $('robot').hidden = true;
  robotState = null;
  tracker?.dispose();
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  let source = null;
  let detector;
  let handDetector = null;
  let faceDetector = null;
  let objectDetector = null;
  const wantObjects = opt('opt-objects');
  const people = Number($('people').value) || 1;
  mirrored = kind === 'webcam';
  if (kind === 'sim') {
    const base = createSyntheticDetector({ people });
    detector = {
      ...base,
      detect: async (...a) => {
        const out = await base.detect(...a);
        if (!$('sim-nolegs').checked) return out;
        const hide = (pts) => pts.map((p, i) => (i >= 25 ? { ...p, v: 0.02 } : p));
        return out.map((d) => ({ image: hide(d.image), world: hide(d.world) }));
      },
    };
    handDetector = createSyntheticHandDetector({ people });
    faceDetector = createSyntheticFaceDetector({ people });
    if (wantObjects) objectDetector = createSyntheticObjectDetector({ people });
    stage.classList.remove('mirror');
    canvas.width = 640;
    canvas.height = 480;
  } else {
    detector = createMediaPipePoseDetector({ numPoses: people, quality: $('pose-quality').value });
    handDetector = createMediaPipeHandDetector({ numHands: people * 2 });
    faceDetector = createMediaPipeFaceDetector({ numFaces: people });
    if (wantObjects) objectDetector = createMediaPipeObjectDetector();
    source = kind === 'webcam' ? webcamSource({ video }) : fileSource(file, { video });
    stage.classList.toggle('mirror', kind === 'webcam');
    video.addEventListener(
      'loadedmetadata',
      () => {
        const k = Math.min(1, 640 / Math.max(video.videoWidth || 640, video.videoHeight || 480)); // draw small: cheaper and sharper text
        canvas.width = Math.round((video.videoWidth || 640) * k);
        canvas.height = Math.round((video.videoHeight || 480) * k);
      },
      { once: true },
    );
  }
  tracker = createTracker({ detector, handDetector, faceDetector, objectDetector, faceLandmarks: true, source, regions: selectedRegions() });
  tracker.on('frame', (frame) => {
    draw(frame);
    showAngles(frame);
  });
  for (const name of ['subject-enter', 'subject-exit', 'selected']) tracker.on(name, renderPeople);
  tracker.on('status', (s) => {
    if (s === 'loading') setStatus(kind === 'sim' ? 'Starting…' : 'Loading the model and camera. The first run downloads about 17 MB (body, hand and face models).');
    if (s === 'running') setStatus(kind === 'sim' ? 'Running the simulation.' : 'Tracking. Move into view.');
    if (s === 'stopped') {
      setStatus('Stopped.');
      setRunning(false);
    }
  });
  tracker.on('error', (err) => {
    setStatus(`Could not run: ${err.message}`, true);
    setRunning(false);
  });
  renderPeople();
  setRunning(true);
  try {
    await tracker.start();
  } catch {
    // The error event already told the user.
  }
}

function download(name, text) {
  const url = URL.createObjectURL(new Blob([text], { type: 'application/json' }));
  const a = document.createElement('a');
  a.href = url;
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

$('people-list').addEventListener('click', (e) => {
  const id = e.target?.dataset?.id;
  if (!id || !tracker) return;
  tracker.selectSubject(tracker.selected === id ? null : id);
});

function setPage(name) {
  const live = name !== 'details';
  $('page-live').hidden = !live;
  $('page-details').hidden = live;
  $('tab-live').setAttribute('aria-pressed', String(live));
  $('tab-details').setAttribute('aria-pressed', String(!live));
  try {
    history.replaceState(null, '', live ? '#live' : '#details');
  } catch {
    // some browsers refuse; the tabs still work
  }
}
$('tab-live').addEventListener('click', () => setPage('live'));
$('tab-details').addEventListener('click', () => setPage('details'));
setPage(location.hash === '#details' ? 'details' : 'live');
$('opt-scan').addEventListener('change', (e) => stage.classList.toggle('scan', e.target.checked));
$('opt-tex').addEventListener('change', () => {
  perf.lowPower = false;
  $('low-power').textContent = '';
});

$('btn-webcam').addEventListener('click', () => begin('webcam'));
$('btn-sim').addEventListener('click', () => begin('sim'));
$('file').addEventListener('change', (e) => {
  const file = e.target.files?.[0];
  if (file) begin('file', file);
  e.target.value = '';
});
$('btn-stop').addEventListener('click', () => {
  if (tracker?.recording) tracker.stopRecording();
  tracker?.stop();
});
$('btn-rec').addEventListener('click', () => {
  if (!tracker) return;
  if (!tracker.recording) {
    tracker.record();
    $('btn-rec').textContent = 'Save recording';
    setStatus('Recording. Press Save recording to download the motion file.');
    return;
  }
  const frames = tracker.stopRecording();
  $('btn-rec').textContent = 'Record';
  if (frames.length === 0) {
    setStatus('Nothing was recorded.', true);
    return;
  }
  const seen = [...new Set(frames.flatMap((f) => f.subjects.map((s) => s.id)))];
  const subject = tracker.selected && seen.includes(tracker.selected) ? tracker.selected : seen[0];
  if (!subject) {
    setStatus('Nobody was in view while recording.', true);
    return;
  }
  const file = fromFrames(frames, { subject, calibration: { scale: tracker.scale, source: null } });
  download('recording.motion.json', serialize(file));
  const note = seen.length > 1 && !tracker.selected ? ` Several people were in view, so I saved ${subject}. Press Follow on someone first to choose.` : '';
  setStatus(`Saved ${file.frames.length} frames of ${subject} (motion-file/1).${note} Keep recordings private: they contain people's movements.`);
});

// ---- replay of a saved motion file ------------------------------------------------------
let replay = null;

function showReplayFrame(file, i) {
  const f = file.frames[i];
  const subject = { id: file.subject, image: f.image, world: f.world, angles: f.angles };
  if (f.hands !== undefined) subject.hands = f.hands;
  if (f.face !== undefined) subject.face = f.face;
  const frame = { subjects: [subject], selected: file.subject };
  draw(frame);
  showAngles(frame);
  showRobotFrame(i);
  $('replay-slider').value = String(i);
  $('replay-time').textContent = `${f.t.toFixed(2)} s / ${file.durationS.toFixed(2)} s`;
}

function stopReplayLoop() {
  if (replay?.raf) cancelAnimationFrame(replay.raf);
  if (replay) replay.raf = 0;
  $('replay-play').textContent = 'Play';
}

function playReplay() {
  if (!replay) return;
  const { file } = replay;
  const startI = replay.i >= file.frames.length - 1 ? 0 : replay.i;
  const base = performance.now() - file.frames[startI].t * 1000;
  const step = () => {
    const t = (performance.now() - base) / 1000;
    let i = replay.i;
    while (i < file.frames.length - 1 && file.frames[i + 1].t <= t) i += 1;
    if (t < file.frames[replay.i].t) i = 0;
    replay.i = i;
    showReplayFrame(file, i);
    if (i >= file.frames.length - 1) {
      stopReplayLoop();
      return;
    }
    replay.raf = requestAnimationFrame(step);
  };
  replay.i = startI;
  $('replay-play').textContent = 'Pause';
  replay.raf = requestAnimationFrame(step);
}

async function openMotionFile(fileObj) {
  let file;
  try {
    file = parse(await fileObj.text());
  } catch (err) {
    setStatus(err.message.split('\n').slice(0, 3).join(' '), true);
    return;
  }
  tracker?.dispose();
  tracker = null;
  setRunning(false);
  $('btn-stop').disabled = true;
  mirrored = false;
  stage.classList.remove('mirror');
  canvas.width = 640;
  canvas.height = 480;
  stopReplayLoop();
  replay = { file, i: 0, raf: 0 };
  setPage('details');
  robotState = null;
  $('robot').hidden = false;
  $('robot-report').innerHTML = '';
  $('robot-actions').hidden = true;
  const s = summary(file);
  $('replay').hidden = false;
  $('replay-slider').max = String(file.frames.length - 1);
  $('replay-info').textContent = `${s.subject} · ${s.frames} frames · ${s.durationS} s · ${s.fps ?? '–'} fps · regions: ${s.regions.join(', ')}${s.hasHands ? ' · hands' : ''}${s.hasFace ? ' · face' : ''}`;
  setStatus(`Opened ${fileObj.name}. Replay only: nothing is tracked.`);
  showReplayFrame(file, 0);
}

$('motion-file').addEventListener('change', (e) => {
  const f = e.target.files?.[0];
  if (f) openMotionFile(f);
  e.target.value = '';
});
$('replay-play').addEventListener('click', () => {
  if (!replay) return;
  if (replay.raf) stopReplayLoop();
  else playReplay();
});
$('replay-slider').addEventListener('input', (e) => {
  if (!replay) return;
  stopReplayLoop();
  replay.i = Number(e.target.value);
  showReplayFrame(replay.file, replay.i);
});

// ---- robot test: retarget, check, 3D view --------------------------------------------------
let robotState = null;
const view = { yaw: -35, pitch: 28 };
const rc = $('robot-view');
const rctx = rc.getContext('2d');

for (const name of presetNames()) $('robot-preset').add(new Option(`${name} (${PRESETS[name].joints.length} axes)`, name));

function project([x, y, z]) {
  const a = (view.yaw * Math.PI) / 180;
  const p = (view.pitch * Math.PI) / 180;
  const xr = x * Math.cos(a) - y * Math.sin(a);
  const yr = x * Math.sin(a) + y * Math.cos(a);
  const S = 560;
  return [rc.width / 2 - yr * S, rc.height * 0.8 - (z * Math.cos(p) + xr * Math.sin(p)) * S];
}

function line(a, b, color, width) {
  const [x1, y1] = project(a);
  const [x2, y2] = project(b);
  rctx.strokeStyle = color;
  rctx.lineWidth = width;
  rctx.lineCap = 'round';
  rctx.beginPath();
  rctx.moveTo(x1, y1);
  rctx.lineTo(x2, y2);
  rctx.stroke();
}

function dot(p, color, r) {
  const [x, y] = project(p);
  rctx.fillStyle = color;
  rctx.beginPath();
  rctx.arc(x, y, r, 0, Math.PI * 2);
  rctx.fill();
}

function drawRobot(i) {
  rctx.clearRect(0, 0, rc.width, rc.height);
  const css = getComputedStyle(document.documentElement);
  const accent = css.getPropertyValue('--accent').trim() || '#4cc9f0';
  const bone = css.getPropertyValue('--bone').trim() || '#f4a63a';
  for (let g = -0.3; g <= 0.401; g += 0.1) {
    line([g, -0.3, 0], [g, 0.3, 0], 'rgba(160,170,185,0.25)', 1);
    if (Math.abs(g) <= 0.301) line([-0.3, g, 0], [0.4, g, 0], 'rgba(160,170,185,0.25)', 1);
  }
  line([0, 0, 0], [0.12, 0, 0], '#d1242f', 2); // forward
  line([0, 0, 0], [0, 0.12, 0], '#2da44e', 2); // left
  if (!robotState) return;
  const { robot, script, trace } = robotState;
  const own = !trace;
  const k = Math.max(0, Math.min(script.frames.length - 1, own ? i : robotState.map(i)));
  const q = script.frames[k].q;
  const t = own ? null : trace[k];
  if (t) {
    line(t.ghost[0], t.ghost[1], 'rgba(200,200,210,0.55)', 7);
    line(t.ghost[1], t.ghost[2], 'rgba(200,200,210,0.55)', 7);
  }
  const pts = fk(robot, q).points;
  for (let s = 0; s < pts.length - 1; s += 1) line(pts[s], pts[s + 1], accent, 8);
  pts.forEach((p, s) => dot(p, s === pts.length - 1 ? bone : '#ffffff', s === pts.length - 1 ? 6 : 4));
  if (t) {
    const [tx, ty] = project(t.target);
    rctx.strokeStyle = '#d1242f';
    rctx.lineWidth = 2;
    rctx.strokeRect(tx - 5, ty - 5, 10, 10);
  }
  const f = script.frames[k];
  rctx.fillStyle = '#d8dee9'; // the stage is dark in both themes
  rctx.font = '12px system-ui, sans-serif';
  rctx.fillText(`t ${f.t.toFixed(2)} s${own ? '' : `   error ${(f.err * 100).toFixed(1)} cm`}${f.gripper === null ? '' : `   gripper ${Math.round(f.gripper)}%`}`, 8, 16);
  rctx.fillText(robot.joints.map((j, n) => `${j.name.replace(/_/g, ' ')} ${Math.round(q[n])}`).join('  ·  '), 8, rc.height - 8);
}

function showRobotFrame(i) {
  if (robotState && robotState.trace) drawRobot(i);
}

function renderReport() {
  const { report, script } = robotState;
  const items = report.issues.map((x) => `<li><b>${x.severity === 'fail' ? 'Fails' : 'Warning'}:</b> ${x.message} <span class="dim">(${x.percent}% of frames, first at ${x.firstT.toFixed(1)} s)</span></li>`);
  const label = { pass: 'Pass: this arm can do the motion.', warn: 'Works, with warnings.', fail: 'Fails: this arm cannot do the motion as it is.' }[report.verdict];
  $('robot-report').innerHTML = `<p class="verdict ${report.verdict}">${label}</p>${items.length ? `<ul>${items.join('')}</ul>` : ''}` +
    `<p class="note">${script.frames.length} frames · ${script.durationS} s · scale ${script.mapping.scale} · shift ${script.mapping.offsetM.map((v) => (v * 100).toFixed(0)).join(', ')} cm · human arm ${(script.mapping.humanArmM * 100).toFixed(0)} cm</p>`;
  $('robot-actions').hidden = false;
  $('robot-slow').hidden = !(report.stats.slowdownNeeded > 1);
  $('robot-slow').textContent = `Slow down ×${report.stats.slowdownNeeded} to fit speed`;
}

function runRobot() {
  if (!replay) return;
  let robot;
  try {
    robot = normalizeRobot(getPreset($('robot-preset').value));
    const { script, trace } = retarget(replay.file, robot, {
      side: $('robot-side').value,
      centre: $('robot-centre').checked ? 'auto' : null,
      scaleFactor: Number($('robot-scale').value) / 100,
    });
    const frames = script.frames.length;
    const sources = trace.map((t) => t.sourceIndex);
    const map = (i) => {
      let k = 0;
      while (k + 1 < frames && sources[k + 1] <= i) k += 1;
      return k;
    };
    robotState = { robot, script, trace, map, payload: Number($('robot-payload').value) };
    robotState.report = checkScript(script, robot, { payloadKg: robotState.payload });
    robotState.history = [];
    $('own-player').hidden = true;
  } catch (err) {
    robotState = null;
    $('robot-report').innerHTML = `<p class="verdict fail">${err.message}</p>`;
    $('robot-actions').hidden = true;
    drawRobot(0);
    return;
  }
  renderReport();
  $('refine').hidden = false;
  $('refine-undo').disabled = true;
  drawRobot(replay.i);
}

$('robot-run').addEventListener('click', runRobot);
$('robot-scale').addEventListener('input', () => { $('robot-scale-val').textContent = `${$('robot-scale').value}%`; });
$('robot-slow').addEventListener('click', () => {
  if (!robotState) return;
  applyScript(slowDown(robotState.script, robotState.report.stats.slowdownNeeded), 'slow down');
});

// ---- refine, add movements, export --------------------------------------------------------
let ownRaf = 0;

function stopOwn() {
  if (ownRaf) cancelAnimationFrame(ownRaf);
  ownRaf = 0;
  $('own-play').textContent = 'Play';
}

function showOwn(i) {
  const s = robotState.script;
  $('own-slider').value = String(i);
  $('own-time').textContent = `${s.frames[i].t.toFixed(2)} s / ${s.durationS.toFixed(2)} s`;
  drawRobot(i);
}

/** Make a new script current: re-check it, switch the robot view to its own player. */
function applyScript(script, label) {
  const st = robotState;
  st.history.push({ script: st.script, trace: st.trace, label });
  st.script = script;
  st.trace = null; // the human ghost no longer lines up once the script is edited
  st.report = checkScript(script, st.robot, { payloadKg: st.payload });
  stopOwn();
  renderReport();
  $('own-player').hidden = false;
  $('own-slider').max = String(script.frames.length - 1);
  $('refine-undo').disabled = false;
  showOwn(0);
}

function note(text) {
  $('robot-report').insertAdjacentHTML('afterbegin', `<p class="note">${text}</p>`);
}

function playOwn() {
  const s = robotState.script;
  const start = Number($('own-slider').value) >= s.frames.length - 1 ? 0 : Number($('own-slider').value);
  const base = performance.now() - s.frames[start].t * 1000;
  $('own-play').textContent = 'Pause';
  const step = () => {
    const t = (performance.now() - base) / 1000;
    let i = Number($('own-slider').value);
    while (i < s.frames.length - 1 && s.frames[i + 1].t <= t) i += 1;
    showOwn(i);
    if (i >= s.frames.length - 1) {
      stopOwn();
      return;
    }
    ownRaf = requestAnimationFrame(step);
  };
  ownRaf = requestAnimationFrame(step);
}

$('own-play').addEventListener('click', () => {
  if (!robotState || robotState.trace) return;
  if (ownRaf) stopOwn();
  else playOwn();
});
$('own-slider').addEventListener('input', (e) => {
  if (!robotState) return;
  stopOwn();
  showOwn(Number(e.target.value));
});

document.querySelector('#refine').addEventListener('click', (e) => {
  const kind = e.target?.dataset?.refine;
  if (!kind || !robotState) return;
  const { script, robot } = robotState;
  const here = robotState.trace ? robotState.map(replay.i) : Number($('own-slider').value);
  try {
    if (kind === 'smooth') applyScript(smoothScript(script, robot), 'smooth');
    else if (kind === 'clamp') applyScript(clampSpeed(script, robot), 'limit speed');
    else if (kind === 'mirror') applyScript(mirrorScript(script, robot), 'mirror');
    else if (kind === 'reverse') applyScript(reverseScript(script), 'reverse');
    else if (kind === 'loop') applyScript(loopScript(script, robot, 2), 'loop');
    else if (kind === 'trim') applyScript(trimScript(script, { fromS: script.frames[here].t }), 'trim');
  } catch (err) {
    note(err.message);
  }
});

$('refine-undo').addEventListener('click', () => {
  const st = robotState;
  const prev = st?.history.pop();
  if (!prev) return;
  stopOwn();
  st.script = prev.script;
  st.trace = prev.trace;
  st.report = checkScript(st.script, st.robot, { payloadKg: st.payload });
  renderReport();
  $('refine-undo').disabled = st.history.length === 0;
  if (st.trace) {
    $('own-player').hidden = true;
    drawRobot(replay.i);
  } else {
    $('own-slider').max = String(st.script.frames.length - 1);
    showOwn(0);
  }
});

$('add-kind').addEventListener('change', () => { $('add-point').hidden = $('add-kind').value !== 'moveTo'; });
$('add-append').addEventListener('click', () => {
  if (!robotState) return;
  const { script, robot } = robotState;
  const kind = $('add-kind').value;
  const seconds = Number($('add-seconds').value) || 2;
  const steps = {
    home: [{ do: 'home', seconds }],
    wave: [{ do: 'wave', cycles: Math.max(1, Math.round(seconds)) }],
    'gripper-open': [{ do: 'gripper', to: 100, seconds }],
    'gripper-close': [{ do: 'gripper', to: 0, seconds }],
    wait: [{ do: 'wait', seconds: 1 }],
    moveTo: [{ do: 'moveTo', target: [Number($('add-x').value), Number($('add-y').value), Number($('add-z').value)], seconds }],
  }[kind];
  try {
    const last = script.frames[script.frames.length - 1];
    const extra = buildProgram(robot, steps, { start: { q: last.q, gripper: last.gripper } });
    applyScript(concatScripts([script, extra], robot), `add ${kind}`);
  } catch (err) {
    note(err.message);
  }
});

document.querySelector('#refine').addEventListener('click', (e) => {
  const kind = e.target?.dataset?.export;
  if (!kind || !robotState) return;
  const { script, robot } = robotState;
  const n = robot.name;
  if (kind === 'csv') download(`${n}.csv`, toCsv(script, robot));
  else if (kind === 'ros2') {
    download(`${n}.trajectory.json`, JSON.stringify(toJointTrajectory(script, robot)));
    setTimeout(() => download('play_trajectory.py', toRos2Node({ file: `${n}.trajectory.json` })), 400);
  } else if (kind === 'servo') download(`${n}.servo.jsonl`, toServoStream(script, robot));
  else if (kind === 'arduino') {
    const { code, warnings } = toArduino(script, robot);
    download(`${n}.ino`, code);
    note(warnings.length ? `Arduino sketch saved. ${warnings.join(' ')}` : 'Arduino sketch saved. Angles are whole degrees, 90 is joint zero.');
  }
});
$('robot-dl-script').addEventListener('click', () => robotState && download(`${robotState.robot.name}.script.json`, JSON.stringify(robotState.script)));
$('robot-dl-urdf').addEventListener('click', () => robotState && download(`${robotState.robot.name}.urdf`, toUrdf(robotState.robot)));
let drag = null;
rc.addEventListener('pointerdown', (e) => { drag = { x: e.clientX, y: e.clientY }; rc.setPointerCapture(e.pointerId); });
rc.addEventListener('pointerup', () => { drag = null; });
rc.addEventListener('pointermove', (e) => {
  if (!drag) return;
  view.yaw += (e.clientX - drag.x) * 0.5;
  view.pitch = Math.max(5, Math.min(80, view.pitch + (e.clientY - drag.y) * 0.4));
  drag = { x: e.clientX, y: e.clientY };
  drawRobot(replay?.i ?? 0);
});
drawRobot(0);

buildRegionBoxes();
window.__demo = { get tracker() { return tracker; }, get replay() { return replay; }, get robot() { return robotState; } }; // for the browser smoke test

// ---- design advisor ----------------------------------------------------------------------
const pause = () => new Promise((r) => setTimeout(r, 0));
const esc = (t) => String(t).replace(/[&<>]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;' })[c]);

$('adv-run').addEventListener('click', async () => {
  if (!replay) return;
  const out = $('adv-out');
  const btn = $('adv-run');
  btn.disabled = true;
  const side = $('robot-side').value;
  const payloadKg = Number($('adv-payload').value) || 0;
  const tries = presetNames().flatMap((r) => [1, 0.75, 0.5].map((k) => [r, k]));
  const done = [];
  try {
    for (const [r, k] of tries) {
      out.textContent = `Trying ${r} at ${Math.round(k * 100)}% (${done.length + 1} of ${tries.length})…`;
      await pause();
      done.push(adviseOne(replay.file, r, { scaleFactor: k, side, payloadKg }));
    }
  } catch (err) {
    out.innerHTML = `<p class="verdict fail">${esc(err.message)}</p>`;
    btn.disabled = false;
    return;
  }
  const rep = summarise(done, { payloadKg });
  const best = rep.options[0];
  const rows = rep.options.map((o) => `<tr><td>${esc(o.robot)} · ${Math.round(o.scaleFactor * 100)}%</td><td>${o.score}</td><td class="verdict ${o.verdict}" style="margin:0">${o.verdict}</td></tr>`).join('');
  const joints = best.joints.map((j) => `<tr><td>${esc(j.name)}</td><td>${j.needNm} Nm</td><td>${esc(j.needClass ?? '–')}</td><td>${j.peakSpeedDegS}/${j.speedLimitDegS}</td></tr>`).join('');
  out.innerHTML = `<p class="verdict ${best.verdict}">Best fit: ${esc(best.robot)} with the motion at ${Math.round(best.scaleFactor * 100)}% (score ${best.score}/100)</p>
    <ul>${best.notes.map((n) => `<li>${esc(n)}</li>`).join('')}</ul>
    <table><tbody><tr><td class="dim">Joint</td><td class="dim">needs</td><td class="dim">servo class</td><td class="dim">deg/s now/limit</td></tr>${joints}</tbody></table>
    <h2 style="margin-top:12px">All tries, best first</h2><table><tbody>${rows}</tbody></table>
    <p class="note">Servo classes are rough hobby ranges with a 30% safety margin. Check the real part's torque at your supply voltage before buying.</p>`;
  btn.disabled = false;
});

// ---- balance ------------------------------------------------------------------------------
function showBalance(s) {
  const kvBox = $('balance-kv');
  const view = $('balance-view');
  const c = view.getContext('2d');
  c.clearRect(0, 0, view.width, view.height);
  const bal = s?.world ? balanceFrame(s.world) : null;
  if (!bal) {
    kvBox.innerHTML = '<span class="dim">Waiting for a person.</span>';
    return;
  }
  if (!bal.assessed) {
    kvBox.innerHTML = kv([['Status', 'not checked'], ['Why', bal.reason], ['Body seen', pct(bal.coverage)]]);
    return;
  }
  kvBox.innerHTML = kv([
    ['Status', bal.inside ? 'steady' : 'TIPPING'],
    ['Margin to the edge', `${bal.marginCm} cm`],
    ['Support', bal.support],
    ['Lean forward / side', bal.lean ? `${Math.round(bal.lean.forward)}° / ${Math.round(bal.lean.side)}°` : '–'],
    ['Body seen', pct(bal.coverage)],
  ]);
  // top view: screen x = -world x (the person's left is on the left), screen y = world z (forward is up)
  const hx = bal.hull.reduce((a, p) => a + p[0], 0) / bal.hull.length;
  const hz = bal.hull.reduce((a, p) => a + p[1], 0) / bal.hull.length;
  const k = 3.2;
  const X = (x) => view.width / 2 - (x - hx) * k;
  const Y = (z) => view.height / 2 + (z - hz) * k;
  c.fillStyle = bal.inside ? 'rgba(80,200,120,0.35)' : 'rgba(220,70,70,0.35)';
  c.strokeStyle = bal.inside ? '#50c878' : '#dc4646';
  c.lineWidth = 2;
  if (bal.hull.length >= 3) {
    c.beginPath();
    bal.hull.forEach(([x, z], i) => (i ? c.lineTo(X(x), Y(z)) : c.moveTo(X(x), Y(z))));
    c.closePath();
    c.fill();
    c.stroke();
  } else {
    c.beginPath();
    bal.hull.forEach(([x, z], i) => (i ? c.lineTo(X(x), Y(z)) : c.moveTo(X(x), Y(z))));
    c.stroke();
  }
  c.fillStyle = '#ffffff';
  c.beginPath();
  c.arc(X(bal.com.x), Y(bal.com.z), 6, 0, Math.PI * 2);
  c.fill();
}

$('biped-preset').innerHTML = bipedNames().map((n) => `<option value="${n}">${n}</option>`).join('');

$('legs-run').addEventListener('click', () => {
  const out = $('legs-out');
  if (!replay) {
    out.innerHTML = '<p class="verdict warn">Open a motion file first (Live page). Record one with your whole body in view.</p>';
    return;
  }
  const rep = analyzeBalance(replay.file);
  const sm = rep.summary;
  const parts = [`<h2>Human balance</h2><div class="kv">${kv([
    ['Frames checked', `${sm.assessed} of ${sm.frames} (${sm.assessedPct}%)`],
    ['Steady frames', sm.balancedPct === null ? '–' : `${sm.balancedPct}%`],
    ['Smallest margin', sm.minMarginCm === null ? '–' : `${sm.minMarginCm} cm`],
    ['Both feet / left / right', `${sm.support.double} / ${sm.support.left} / ${sm.support.right}`],
    ['Steps, cadence', sm.steps ? `${sm.steps}${sm.cadenceSpm ? `, ${sm.cadenceSpm} per min` : ''}` : 'no steps'],
    ['Biggest lean forward / side', sm.maxLeanForward === null ? '–' : `${Math.round(sm.maxLeanForward)}° / ${Math.round(sm.maxLeanSide)}°`],
  ])}</div>`];
  if (sm.assessed === 0) parts.push(`<p class="note">Not checked: ${esc(sm.notAssessedReason ?? 'no data')}. The legs and feet need to be in view.</p>`);
  const plot = $('legs-plot');
  const g = plot.getContext('2d');
  g.clearRect(0, 0, plot.width, plot.height);
  const ms = rep.frames.filter((f) => f.assessed);
  plot.hidden = ms.length < 2;
  if (ms.length >= 2) {
    const lo = Math.min(-5, ...ms.map((f) => f.marginCm));
    const hi = Math.max(5, ...ms.map((f) => f.marginCm));
    const t1 = rep.frames.at(-1).t || 1;
    const Yp = (v) => plot.height - 10 - ((v - lo) / (hi - lo)) * (plot.height - 20);
    g.strokeStyle = 'rgba(200,200,210,0.5)';
    g.beginPath();
    g.moveTo(0, Yp(0));
    g.lineTo(plot.width, Yp(0));
    g.stroke();
    g.strokeStyle = '#50c878';
    g.lineWidth = 2;
    g.beginPath();
    ms.forEach((f, i) => (i ? g.lineTo((f.t / t1) * plot.width, Yp(f.marginCm)) : g.moveTo((f.t / t1) * plot.width, Yp(f.marginCm))));
    g.stroke();
  }
  try {
    const biped = getBiped($('biped-preset').value);
    const script = retargetLegs(replay.file, biped);
    const check = checkLegs(script, biped, { payloadKg: Number($('biped-payload').value) || 0 });
    parts.push(`<h2 style="margin-top:12px">${esc(biped.name)} copying the legs</h2><p class="verdict ${check.verdict}">${check.verdict === 'pass' ? 'The robot can stand through the whole motion.' : check.verdict === 'warn' ? 'Possible with warnings.' : 'Not feasible as it is.'}</p>`);
    if (check.issues.length) parts.push(`<ul>${check.issues.map((i) => `<li>${esc(i.message)}</li>`).join('')}</ul>`);
    parts.push(`<p class="note">${script.frames.length} frames used (${script.mapping.skippedFrames} skipped), smallest balance margin ${(check.stats.worstMarginM * 100).toFixed(1)} cm. This checks standing balance only, not walking.</p>`);
  } catch (err) {
    parts.push(`<p class="verdict warn">${esc(err.message)}</p>`);
  }
  out.innerHTML = parts.join('');
});
