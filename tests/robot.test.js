import test from 'node:test';
import assert from 'node:assert/strict';
import {
  createSyntheticDetector,
  createSyntheticHandDetector,
  createTracker,
} from '../packages/motion-tracker/src/index.js';
import { fromFrames } from '../packages/motion-format/src/index.js';
import {
  checkScript,
  fk,
  getPreset,
  gravityTorques,
  homePose,
  humanToRobot,
  normalizeRobot,
  openness,
  presetNames,
  reachOf,
  retarget,
  selfCollision,
  slowDown,
  solveIK,
  solveIKMulti,
  toUrdf,
  validateRobot,
  wristPoint,
} from '../packages/robot-sim/src/index.js';
import { rotAxis, segmentDistance, solve3, matVec } from '../packages/robot-sim/src/math.js';

const robot = () => normalizeRobot(getPreset('so-arm-like'));
const near = (a, b, tol = 1e-6) => assert.ok(Math.abs(a - b) <= tol, `${a} vs ${b}`);
const manual = () => ({ schedule: () => 1, cancel: () => {} });

async function motionFile({ hands = true, ms = 3000, step = 33 } = {}) {
  const tracker = createTracker({
    detector: createSyntheticDetector(),
    handDetector: hands ? createSyntheticHandDetector() : null,
    smoothing: false,
    ...manual(),
  });
  tracker.record();
  for (let t = 0; t < ms; t += step) await tracker.tick(t);
  return fromFrames(tracker.stopRecording());
}

// ---- math ---------------------------------------------------------------------------------
test('math: rotations are orthonormal and turn the right way', () => {
  const R = rotAxis([0, 0, 1], 90);
  const v = matVec(R, [1, 0, 0]);
  near(v[0], 0); near(v[1], 1); near(v[2], 0);
  const Y = matVec(rotAxis([0, 1, 0], 90), [0, 0, 1]); // about +y, z turns towards +x
  near(Y[0], 1); near(Y[2], 0);
});

test('math: solve3 and segmentDistance', () => {
  const x = solve3([[2, 0, 0], [0, 3, 0], [0, 0, 4]], [2, 6, 8]);
  assert.deepEqual(x.map((n) => Math.round(n * 1e6) / 1e6), [1, 2, 2]);
  assert.equal(solve3([[1, 2, 3], [2, 4, 6], [1, 1, 1]], [1, 2, 3]), null);
  near(segmentDistance([0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]), 1);
  near(segmentDistance([0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]), 1);
  near(segmentDistance([0, 0, 0], [2, 0, 0], [1, -1, 1], [1, 1, 1]), 1);
});

// ---- spec ---------------------------------------------------------------------------------
test('presets validate, and bad specs say what is wrong', () => {
  for (const name of presetNames()) assert.deepEqual(validateRobot(getPreset(name)), { ok: true, errors: [] }, name);
  assert.throws(() => getPreset('nope'), /Unknown robot/);
  const bad = getPreset('so-arm-like');
  bad.joints[1].limits = [10, -10];
  bad.joints[2].axis = [0, 0, 0];
  bad.joints[3].name = 'wrist_flex';
  bad.joints[4].name = 'wrist_flex';
  const { errors } = validateRobot(bad);
  assert.ok(errors.some((e) => /limits/.test(e)) && errors.some((e) => /axis/.test(e)) && errors.some((e) => /repeated/.test(e)));
  assert.throws(() => normalizeRobot(bad), /Not a valid robot-spec/);
  const order = getPreset('so-arm-like');
  order.joints[0].role = 'wrist_roll';
  assert.ok(validateRobot(order).errors.some((e) => /before wrist/.test(e) || /at least 2/.test(e)));
});

// ---- kinematics ---------------------------------------------------------------------------
test('fk: straight up at zero, leaning forward with shoulder lift, swinging left with pan', () => {
  const r = robot();
  const up = fk(r, [0, 0, 0, 0, 0]).tip;
  near(up[0], 0); near(up[1], 0); near(up[2], 0.05 + 0.045 + 0.116 + 0.135 + 0.06 + 0.09);
  const lean = fk(r, [0, 90, 0, 0, 0]).tip;
  assert.ok(lean[0] > 0.3 && Math.abs(lean[1]) < 1e-9);
  const pan = fk(r, [90, 90, 0, 0, 0]).tip;
  assert.ok(pan[1] > 0.3 && Math.abs(pan[0]) < 1e-9, `pan tip ${pan}`);
  near(reachOf(r), 0.116 + 0.135);
});

test('ik: recovers reachable targets from a random start, always inside the limits', () => {
  const r = robot();
  let seed = 7;
  const rnd = () => { seed = (seed * 16807) % 2147483647; return seed / 2147483647; };
  let ok = 0;
  const N = 60;
  for (let n = 0; n < N; n += 1) {
    const q = r.joints.map((j) => j.limits[0] + 0.1 * (j.limits[1] - j.limits[0]) + 0.8 * rnd() * (j.limits[1] - j.limits[0]));
    const target = wristPoint(r, q);
    const sol = solveIKMulti(r, target, homePose(r));
    if (sol.err < 1e-3) ok += 1;
    r.joints.forEach((j, i) => assert.ok(sol.q[i] >= j.limits[0] - 1e-9 && sol.q[i] <= j.limits[1] + 1e-9));
  }
  assert.ok(ok >= N * 0.9, `solved ${ok}/${N}`);
});

test('ik: unreachable targets get close but report the error; wrist joints are untouched', () => {
  const r = robot();
  const q0 = [0, 0, 0, 33, 44];
  const sol = solveIK(r, [2, 0, 0.1], q0);
  assert.ok(sol.err > 1.5);
  assert.equal(sol.q[3], 33);
  assert.equal(sol.q[4], 44);
  const near2 = solveIK(r, [0.2, 0.05, 0.15], homePose(r));
  assert.ok(near2.err < 1e-3);
});

// ---- retargeting --------------------------------------------------------------------------
test('humanToRobot: forward is -z, left is +x, up is -y', () => {
  assert.deepEqual(humanToRobot([0, 0, -1]), [1, 0, 0]);
  assert.deepEqual(humanToRobot([1, 0, 0]), [0, 1, 0]);
  assert.deepEqual(humanToRobot([0, -1, 0]), [0, 0, 1]);
});

test('retarget: a synthetic arm becomes a smooth, in-limit script that reaches its targets', async () => {
  const file = await motionFile();
  const r = robot();
  const { script, trace } = retarget(file, r, { side: 'right' });
  assert.equal(script.schema, 'motion-script/1');
  assert.deepEqual(script.joints, r.joints.map((j) => j.name));
  assert.equal(script.frames.length, file.frames.length);
  assert.equal(trace.length, script.frames.length);
  const maxErr = Math.max(...script.frames.map((f) => f.err));
  assert.ok(maxErr < 0.02, `max error ${maxErr}`);
  script.frames.forEach((f) => r.joints.forEach((j, i) => assert.ok(f.q[i] >= j.limits[0] && f.q[i] <= j.limits[1])));
  let jump = 0;
  for (let i = 1; i < script.frames.length; i += 1) for (let j = 0; j < 3; j += 1) jump = Math.max(jump, Math.abs(script.frames[i].q[j] - script.frames[i - 1].q[j]));
  assert.ok(jump < 25, `largest one-frame jump ${jump} deg`);
  near(script.mapping.humanArmM, 0.56, 0.01);
  assert.ok(script.mapping.scale > 0.3 && script.mapping.scale < 0.6);
});

test('retarget: the ghost shoulder and wrist follow the human, scaled and centred', async () => {
  const file = await motionFile({ hands: false });
  const r = robot();
  const { trace, script } = retarget(file, r, { side: 'right', centre: null });
  const f = file.frames[10];
  const dx = (f.world[16].x - f.world[12].x) / 100 * script.mapping.scale;
  near(trace[10].ghost[2][1], r.anchor[1] + dx, 1e-3); // person's side (x) becomes robot y
  const dy = -(f.world[16].y - f.world[12].y) / 100 * script.mapping.scale;
  near(trace[10].ghost[2][2], r.anchor[2] + dy, 1e-3); // person's up becomes robot z
  const centred = retarget(file, r, { side: 'right', centre: 'auto' }).script;
  assert.ok(centred.mapping.offsetM.some((v) => Math.abs(v) > 0.01));
  const fixed = retarget(file, r, { side: 'right', centre: [0.1, 0, 0] }).script;
  assert.deepEqual(fixed.mapping.offsetM, [0.1, 0, 0]);
});

test('retarget: forward motion in the file becomes forward motion for the robot', async () => {
  const file = await motionFile({ hands: false, ms: 300 });
  file.frames.forEach((f, i) => { f.world[16].z = -i * 2; }); // wrist moves 2 cm towards the camera per frame
  const r = robot();
  const { trace } = retarget(file, r, { side: 'right', centre: null });
  assert.ok(trace[8].ghost[2][0] > trace[0].ghost[2][0] + 0.01);
});

test('retarget: left and right pick different arms; gripper follows the hand; errors are readable', async () => {
  const file = await motionFile();
  const r = robot();
  const right = retarget(file, r, { side: 'right' }).script;
  const left = retarget(file, r, { side: 'left' }).script;
  assert.notDeepEqual(right.frames[20].q, left.frames[20].q);
  const grips = right.frames.map((f) => f.gripper);
  assert.ok(grips.every((g) => g >= 0 && g <= 100));
  assert.ok(Math.max(...grips) - Math.min(...grips) > 20, 'gripper should open and close with the fingers');
  const noHands = retarget(await motionFile({ hands: false }), r, { side: 'right' }).script;
  assert.ok(noHands.frames.every((f) => f.gripper === null));
  const threeDof = retarget(file, normalizeRobot(getPreset('arm-3dof')), { side: 'right' }).script;
  assert.equal(threeDof.gripper, null);
  assert.equal(threeDof.frames[0].q.length, 3);
  const blind = structuredClone(file);
  blind.frames.forEach((f) => { f.world = null; });
  assert.throws(() => retarget(blind, r), /No frame shows the right shoulder/);
  assert.throws(() => retarget(file, r, { side: 'up' }), /side must be/);
  assert.throws(() => retarget(file, r, { scale: -1 }), /scale/);
});

test('retarget: scaleFactor shrinks the motion, and trace keeps the source frame index', async () => {
  const file = await motionFile({ hands: false, ms: 300 });
  file.frames[3].world = null;
  const r = robot();
  const a = retarget(file, r, { centre: null });
  const b = retarget(file, r, { centre: null, scaleFactor: 0.5 });
  near(b.script.mapping.scale, a.script.mapping.scale * 0.5, 1e-3);
  assert.equal(a.script.mapping.skippedFrames, 1);
  assert.equal(a.trace[3].sourceIndex, 4);
  assert.equal(a.script.frames.length, file.frames.length - 1);
});

test('openness: closed fist 0, open hand 1, no data null', () => {
  const hand = (v) => ({ angles: { indexPip: v, middlePip: v, ringPip: v, pinkyPip: v } });
  assert.equal(openness(hand(100)), 0);
  assert.equal(openness(hand(180)), 1);
  near(openness(hand(135)), 0.5);
  assert.equal(openness(null), null);
  assert.equal(openness({ angles: {} }), null);
});

// ---- checks -------------------------------------------------------------------------------
const holdScript = (r, q, n = 20, dt = 0.05, err = 0) => ({
  schema: 'motion-script/1', durationS: (n - 1) * dt,
  frames: Array.from({ length: n }, (_, i) => ({ t: i * dt, q, gripper: null, err })),
});

test('check: a gentle pose passes', () => {
  const r = robot();
  const rep = checkScript(holdScript(r, [0, 30, 30, 0, 0]), r);
  assert.equal(rep.verdict, 'pass', JSON.stringify(rep.issues));
});

test('check: reach errors are reported with how far short and when', () => {
  const r = robot();
  const s = holdScript(r, [0, 30, 30, 0, 0]);
  s.frames.forEach((f, i) => { if (i >= 5) f.err = 0.08; });
  const rep = checkScript(s, r);
  const issue = rep.issues.find((i) => i.code === 'reach');
  assert.equal(issue.severity, 'fail');
  assert.equal(issue.frames, 15);
  near(issue.firstT, 0.25);
  assert.match(issue.message, /8\.0 cm short/);
});

test('check: time spent at a joint limit is flagged', () => {
  const r = robot();
  const rep = checkScript(holdScript(r, [110, 30, 30, 0, 0]), r);
  const issue = rep.issues.find((i) => i.code === 'limit');
  assert.ok(issue && issue.message.includes('shoulder_pan'));
});

test('check: speed violation names the joint and the slowdown that fixes it', () => {
  const r = robot();
  const s = holdScript(r, [0, 0, 0, 0, 0], 10, 0.05);
  s.frames.forEach((f, i) => { f.q = [i % 2 ? 30 : 0, 0, 0, 0, 0]; }); // 600 deg/s on the pan
  const rep = checkScript(s, r);
  const issue = rep.issues.find((i) => i.code === 'speed');
  assert.ok(issue.message.includes('shoulder_pan'));
  assert.ok(rep.stats.slowdownNeeded >= 3.3 && rep.stats.slowdownNeeded <= 3.4, String(rep.stats.slowdownNeeded));
  const fixed = checkScript(slowDown(s, rep.stats.slowdownNeeded), r);
  assert.equal(fixed.issues.find((i) => i.code === 'speed'), undefined);
  assert.throws(() => slowDown(s, 0.5), /factor/);
});

test('check: gravity torque grows with reach and payload, and can exceed the servo', () => {
  const r = robot();
  const folded = gravityTorques(r, [0, 0, 0, 0, 0])[1];
  const outstretched = gravityTorques(r, [0, 90, 0, 0, 0])[1];
  near(folded, 0, 1e-9);
  assert.ok(outstretched > 0.5 && outstretched < 2.9, String(outstretched));
  const heavy = gravityTorques(r, [0, 90, 0, 0, 0], 0.5)[1];
  assert.ok(heavy > outstretched + 0.5);
  const rep = checkScript(holdScript(r, [0, 90, 0, 0, 0]), r, { payloadKg: 0.8 });
  const issue = rep.issues.find((i) => i.code === 'torque');
  assert.ok(issue && issue.severity === 'fail' && issue.message.includes('shoulder_lift'));
  assert.equal(checkScript(holdScript(r, [0, 90, 0, 0, 0]), r).issues.find((i) => i.code === 'torque'), undefined);
});

test('check: the table is a hard limit', () => {
  const r = robot();
  const rep = checkScript(holdScript(r, [0, 100, 110, 0, 0]), r);
  assert.ok(rep.issues.find((i) => i.code === 'floor'), JSON.stringify(rep.issues));
  assert.equal(checkScript(holdScript(r, [0, 100, 110, 0, 0]), r, { floorZ: -1 }).issues.find((i) => i.code === 'floor'), undefined);
});

test('check: self collision when the forearm folds back onto the base column', () => {
  const r = robot();
  r.joints[1].limits = [-180, 180];
  r.joints[2].limits = [-180, 180];
  assert.ok(selfCollision(r, [0, 0, 170, 0, 0]), 'folded forearm should hit the arm');
  assert.equal(selfCollision(r, [0, 30, 30, 0, 0]), null);
  assert.equal(checkScript(holdScript(r, [0, 0, 0, 0, 0]), r).issues.find((i) => i.code === 'self'), undefined);
});

test('check: full pipeline on a synthetic recording gives a readable report', async () => {
  const file = await motionFile();
  const r = robot();
  const { script } = retarget(file, r, { side: 'right' });
  const rep = checkScript(script, r);
  assert.ok(['pass', 'warn', 'fail'].includes(rep.verdict));
  for (const i of rep.issues) assert.ok(i.message.length > 10 && i.frames > 0);
  assert.equal(rep.stats.frames, script.frames.length);
  const tiny = retarget(file, r, { side: 'right', scale: 3 }).script; // far too big for the arm
  const rep2 = checkScript(tiny, r);
  assert.equal(rep2.verdict, 'fail');
  assert.ok(rep2.issues.some((i) => i.code === 'reach'));
});

// ---- urdf ---------------------------------------------------------------------------------
test('urdf: every joint appears once with radians, balanced tags, one fixed tool joint', () => {
  const r = robot();
  const xml = toUrdf(r);
  assert.match(xml, /^<\?xml version="1.0"\?>\n<robot name="so-arm-like">/);
  for (const j of r.joints) assert.equal(xml.split(`<joint name="${j.name}" type="revolute">`).length, 2);
  assert.ok(xml.includes('lower="-1.919862" upper="1.919862"'));
  assert.equal((xml.match(/<link /g) ?? []).length, r.joints.length + 2);
  assert.equal((xml.match(/<joint /g) ?? []).length, r.joints.length + 1);
  assert.equal((xml.match(/<\/joint>/g) ?? []).length, r.joints.length + 1);
  assert.ok(xml.trim().endsWith('</robot>'));
  assert.equal(xml.includes('NaN'), false);
  const odd = getPreset('so-arm-like');
  odd.name = 'a<b>';
  assert.ok(toUrdf(normalizeRobot(odd)).includes('a&lt;b&gt;'));
});
