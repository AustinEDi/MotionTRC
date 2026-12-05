import {
  ALL_REGIONS,
  FINGERS,
  HAND_BONES,
  createMediaPipeFaceDetector,
  createMediaPipeHandDetector,
  createMediaPipePoseDetector,
  createSyntheticDetector,
  createSyntheticFaceDetector,
  createSyntheticHandDetector,
  createTracker,
  fileSource,
  webcamSource,
} from '../packages/motion-tracker/src/index.js';

import {
  PRESETS, buildProgram, checkScript, clampSpeed, concatScripts, fk, getPreset, loopScript, mirrorScript, normalizeRobot,
  presetNames, retarget, reverseScript, slowDown, smoothScript, toArduino, toCsv, toJointTrajectory, toRos2Node,
  toServoStream, toUrdf, trimScript,
} from '../packages/robot-sim/src/index.js';
import { fromFrames, parse, serialize, summary } from '../packages/motion-format/src/index.js';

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

function label(text, x, y, color) {
  ctx.save();
  ctx.translate(x, y);
  if (mirrored) ctx.scale(-1, 1); // keep the text readable on the mirrored webcam view
  ctx.font = `${Math.round(canvas.height / 28)}px system-ui, sans-serif`;
  ctx.textAlign = 'center';
  ctx.lineWidth = 4;
  ctx.strokeStyle = 'rgba(0,0,0,0.7)';
  ctx.strokeText(text, 0, 0);
  ctx.fillStyle = color;
  ctx.fillText(text, 0, 0);
  ctx.restore();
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

function draw(frame) {
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);
  for (const s of frame.subjects) {
    const color = colorFor(s.id);
    ctx.strokeStyle = color;
    ctx.lineWidth = s.id === frame.selected ? 5 : 3;
    const hasHands = Boolean(s.hands && (s.hands.left || s.hands.right));
    for (const [a, b] of BONES) {
      if (hasHands && (HAND_POSE_POINTS.has(a) || HAND_POSE_POINTS.has(b))) continue;
      const p = s.image[a];
      const q = s.image[b];
      if (!p || !q) continue;
      ctx.beginPath();
      ctx.moveTo(p.x * w, p.y * h);
      ctx.lineTo(q.x * w, q.y * h);
      ctx.stroke();
    }
    ctx.fillStyle = color;
    s.image.forEach((p, i) => {
      if (!p || (hasHands && HAND_POSE_POINTS.has(i))) return;
      ctx.beginPath();
      ctx.arc(p.x * w, p.y * h, 4, 0, Math.PI * 2);
      ctx.fill();
    });
    if (s.face) {
      ctx.strokeStyle = color;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(s.face.anchor.x * w, s.face.anchor.y * h, 14, 0, Math.PI * 2);
      ctx.stroke();
    }
    for (const hand of [s.hands?.left, s.hands?.right]) drawHand(hand, color, w, h);
    const top = s.image.filter(Boolean).reduce((m, p) => (p.y < m.y ? p : m), { y: Infinity, x: 0 });
    if (top.y !== Infinity) label(s.id, top.x * w, Math.max(top.y * h - 12, 18), color);
  }
}

function showAngles(frame) {
  const s = frame.subjects.find((x) => x.id === frame.selected) ?? frame.subjects[0];
  $('angles-title').textContent = s ? `Joint angles (deg) · ${s.id}` : 'Joint angles (deg)';
  const rows = s ? Object.entries(s.angles) : [];
  $('angles').innerHTML = rows
    .map(([name, v]) => `<tr><td>${name}</td><td>${v === null ? '–' : v.toFixed(1)}</td></tr>`)
    .join('');
  showHandAngles(s);
  showFace(s);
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
    $('face-bars').innerHTML = '';
    return;
  }
  $('face-head').textContent = f.head
    ? `Head  yaw ${f.head.yaw.toFixed(0)}°  pitch ${f.head.pitch.toFixed(0)}°  roll ${f.head.roll.toFixed(0)}°`
    : 'Head pose unavailable.';
  const top = Object.entries(f.blendshapes).sort((a, b) => b[1] - a[1]).slice(0, 6);
  $('face-bars').innerHTML = top
    .map(([name, v]) => `<div class="bar"><span>${name}</span><span class="track"><span class="fill" style="width:${Math.round(v * 100)}%"></span></span><span class="val">${v.toFixed(2)}</span></div>`)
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
  for (const id of ['btn-webcam', 'btn-sim', 'file', 'people']) $(id).disabled = running;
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
  const people = Number($('people').value) || 1;
  mirrored = kind === 'webcam';
  if (kind === 'sim') {
    detector = createSyntheticDetector({ people });
    handDetector = createSyntheticHandDetector({ people });
    faceDetector = createSyntheticFaceDetector({ people });
    stage.classList.remove('mirror');
    canvas.width = 640;
    canvas.height = 480;
  } else {
    detector = createMediaPipePoseDetector({ numPoses: people });
    handDetector = createMediaPipeHandDetector({ numHands: people * 2 });
    faceDetector = createMediaPipeFaceDetector({ numFaces: people });
    source = kind === 'webcam' ? webcamSource({ video }) : fileSource(file, { video });
    stage.classList.toggle('mirror', kind === 'webcam');
    video.addEventListener(
      'loadedmetadata',
      () => {
        canvas.width = video.videoWidth || 640;
        canvas.height = video.videoHeight || 480;
      },
      { once: true },
    );
  }
  tracker = createTracker({ detector, handDetector, faceDetector, source, regions: selectedRegions() });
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
