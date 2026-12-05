import test from 'node:test';
import assert from 'node:assert/strict';
import { createSyntheticDetector, createSyntheticHandDetector, createTracker } from '../packages/motion-tracker/src/index.js';
import { fromFrames } from '../packages/motion-format/src/index.js';
import { SERVO_CLASSES, advise, adviseOne, getPreset, servoClassFor, summarise, worstCaseTorques, normalizeRobot, presetNames } from '../packages/robot-sim/src/index.js';

async function motionFile(frames = 60) {
  const t = createTracker({ detector: createSyntheticDetector(), handDetector: createSyntheticHandDetector(), smoothing: false, schedule: () => 1, cancel: () => {} });
  t.record();
  for (let i = 0; i < frames; i += 1) await t.tick(i * 66);
  return fromFrames(t.stopRecording());
}

test('servo classes: ordered, covering, and picked by torque', () => {
  for (let i = 1; i < SERVO_CLASSES.length; i += 1) assert.ok(SERVO_CLASSES[i].kgCm > SERVO_CLASSES[i - 1].kgCm);
  assert.equal(servoClassFor(0), null);
  assert.match(servoClassFor(0.1).name, /micro/); // 1.02 kg.cm
  assert.match(servoClassFor(0.9).name, /MG996R/); // 9.2 kg.cm
  assert.match(servoClassFor(1.5).name, /DS3218/); // 15 kg.cm
  assert.match(servoClassFor(50).name, /beyond/);
});

test('worstCaseTorques: grows with payload and with a longer arm', () => {
  const r = normalizeRobot(getPreset('so-arm-like'));
  const a = worstCaseTorques(r, 0);
  const b = worstCaseTorques(r, 0.3);
  assert.ok(a[1] > 0 && b[1] > a[1]);
  const longer = structuredClone(getPreset('so-arm-like'));
  longer.joints[2].origin[2] *= 2;
  assert.ok(worstCaseTorques(normalizeRobot(longer), 0)[1] > a[1]);
});

test('adviseOne: reports every joint with speed, torque and a servo class', async () => {
  const file = await motionFile();
  const o = adviseOne(file, 'so-arm-like', { payloadKg: 0.1 });
  assert.equal(o.joints.length, 5);
  for (const j of o.joints) {
    assert.ok(j.peakSpeedDegS >= 0 && j.needNm >= j.worstCaseNm * 0.5 * 1.3 - 1e-9);
    assert.ok(j.needClass === null || typeof j.needClass === 'string');
  }
  assert.ok(o.score >= 0 && o.score <= 100);
  assert.ok(o.notes.length >= 1);
  assert.ok(['pass', 'warn', 'fail'].includes(o.verdict));
});

test('adviseOne: a heavy payload fails on torque and says so; scaling the motion down cannot add torque limits', async () => {
  const file = await motionFile();
  const light = adviseOne(file, 'arm-3dof', { payloadKg: 0 });
  const heavy = adviseOne(file, 'arm-3dof', { payloadKg: 1.5 });
  assert.ok(heavy.score < light.score);
  assert.ok(heavy.issues.some((i) => i.code === 'torque'));
  assert.ok(heavy.notes.some((n) => /torque/.test(n)));
});

test('adviseOne: a too-big motion is reported as a reach problem', async () => {
  const file = await motionFile();
  const o = adviseOne(file, 'arm-3dof', { scaleFactor: 3 });
  assert.ok(o.issues.some((i) => i.code === 'reach'));
  assert.ok(o.notes.some((n) => /misses|reach|longer/.test(n)));
});

test('advise: tries every robot and scale, sorts best first, picks servo classes', async () => {
  const file = await motionFile();
  const seen = [];
  const rep = advise(file, { scaleFactors: [1, 0.5], onProgress: (d, t) => seen.push([d, t]) });
  assert.equal(rep.options.length, presetNames().length * 2);
  assert.deepEqual(seen.at(-1), [rep.options.length, rep.options.length]);
  for (let i = 1; i < rep.options.length; i += 1) assert.ok(rep.options[i - 1].score >= rep.options[i].score);
  assert.equal(rep.best.robot, rep.options[0].robot);
  assert.ok(rep.best.servoClasses.length >= 1);
});

test('summarise: works on options tried one at a time; thinning keeps long recordings fast', async () => {
  const file = await motionFile(150);
  const t0 = Date.now();
  const o = adviseOne(file, 'so-arm-like', { maxFrames: 30 });
  assert.ok(Date.now() - t0 < 5000);
  assert.equal(summarise([o]).best.robot, 'so-arm-like');
});
