import test from 'node:test';
import assert from 'node:assert/strict';
import {
  buildProgram, checkScript, clampSpeed, concatScripts, defaultServoMap, fk, getPreset, glide, loopScript,
  mirrorScript, normalizeRobot, resampleScript, reverseScript, smoothScript, toArduino, toCsv,
  toJointTrajectory, toRos2Node, toServoStream, trimScript, wristPoint, homePose,
} from '../packages/robot-sim/src/index.js';

const robot = () => normalizeRobot(getPreset('so-arm-like'));
const near = (a, b, tol = 1e-6) => assert.ok(Math.abs(a - b) <= tol, `${a} vs ${b}`);

// a noisy, 2 s, 30 fps script: pan follows a sine, with random noise on top
function noisy(r, noise = 4) {
  let seed = 3;
  const rnd = () => { seed = (seed * 16807) % 2147483647; return seed / 2147483647 - 0.5; };
  const frames = Array.from({ length: 61 }, (_, i) => {
    const t = i / 30;
    return { t, q: [20 * Math.sin(2 * t) + noise * rnd() * 2, 30, 30, 0, 0], gripper: 50, err: 0 };
  });
  return { schema: 'motion-script/1', robot: r.name, source: { side: 'right' }, joints: r.joints.map((j) => j.name), gripper: 'gripper', durationS: 2, frames };
}
const clean = (r) => ({ ...noisy(r, 0) });

// ---- refine -------------------------------------------------------------------------------
test('smooth: removes jitter, keeps the shape and the timing, respects limits, does not mutate', () => {
  const r = robot();
  const s = noisy(r);
  const before = JSON.stringify(s);
  const out = smoothScript(s, r, { windowS: 0.2 });
  assert.equal(JSON.stringify(s), before);
  const jitter = (x) => x.frames.reduce((a, f, i) => (i ? a + Math.abs(f.q[0] - x.frames[i - 1].q[0]) : a), 0);
  assert.ok(jitter(out) < jitter(s) * 0.6, `${jitter(out)} vs ${jitter(s)}`);
  const truth = clean(r);
  const err = (x) => Math.max(...x.frames.slice(10, 50).map((f, i) => Math.abs(f.q[0] - truth.frames[i + 10].q[0])));
  assert.ok(err(out) < err(s));
  assert.ok(err(out) < 3, `max deviation ${err(out)}`);
  assert.equal(out.frames.length, s.frames.length);
  assert.deepEqual(out.frames.map((f) => f.t), s.frames.map((f) => f.t));
  assert.deepEqual(out.history, ['smooth 0.2s']);
  const edge = clean(r);
  edge.frames.forEach((f) => { f.q[0] = 109 + (f.t > 1 ? 40 : 0); });
  smoothScript(edge, r).frames.forEach((f) => assert.ok(f.q[0] <= 110));
  assert.throws(() => smoothScript(s, r, { windowS: 0 }), /windowS/);
});

test('smooth: a null gripper stays null; a constant signal is unchanged', () => {
  const r = robot();
  const s = clean(r);
  s.frames.forEach((f) => { f.q = [10, 20, 30, 0, 0]; f.gripper = null; });
  const out = smoothScript(s, r);
  assert.ok(out.frames.every((f) => f.gripper === null && f.q[0] === 10 && f.q[2] === 30));
});

test('clampSpeed: output obeys every speed limit', () => {
  const r = robot();
  const s = clean(r);
  s.frames.forEach((f, i) => { f.q[0] = i % 2 ? 40 : -40; });
  assert.ok(checkScript(s, r).issues.some((i) => i.code === 'speed'));
  const out = clampSpeed(s, r);
  assert.equal(checkScript(out, r).issues.find((i) => i.code === 'speed'), undefined);
  assert.equal(out.frames.length, s.frames.length);
  assert.deepEqual(out.history, ['clamp speed']);
});

test('trim: restarts time at zero; empty range is an error', () => {
  const r = robot();
  const out = trimScript(clean(r), { fromS: 0.5, toS: 1 });
  assert.equal(out.frames[0].t, 0);
  assert.equal(out.frames.length, 16);
  near(out.durationS, 0.5);
  assert.throws(() => trimScript(clean(r), { fromS: 9 }), /no frames/);
});

test('resample: steady rate, exact for a ramp', () => {
  const r = robot();
  const s = clean(r);
  s.frames = s.frames.filter((_, i) => i % 3 === 0).map((f, i) => ({ ...f, t: i * 0.1, q: [i * 10, 0, 0, 0, 0] }));
  const out = resampleScript(s, 100);
  out.frames.forEach((f) => near(f.q[0], f.t * 100, 0.02));
  assert.equal(out.fps, 100);
  assert.throws(() => resampleScript(s, 0), /fps/);
});

test('glide: both ends exact, smooth start and stop', () => {
  const g = glide({ q: [0, 0], gripper: null }, { q: [90, 10], gripper: null }, 1, 30);
  assert.deepEqual(g[0].q, [0, 0]);
  assert.deepEqual(g[g.length - 1].q, [90, 10]);
  assert.ok(g[1].q[0] < 90 / 30, 'starts slowly');
});

test('concat: jumps get a transition slow enough for the servos; different robots are refused', () => {
  const r = robot();
  const a = clean(r);
  const b = clean(r);
  b.frames.forEach((f) => { f.q = [-60, 30, 30, 0, 0]; });
  const joined = concatScripts([a, b], r);
  assert.equal(checkScript(joined, r).issues.find((i) => i.code === 'speed'), undefined);
  assert.ok(joined.frames.length > a.frames.length + b.frames.length);
  joined.frames.forEach((f, i) => i && assert.ok(f.t > joined.frames[i - 1].t));
  assert.match(joined.history.at(-1), /^join /);
  const other = { ...b, joints: ['x', 'y', 'z', 'w', 'v'] };
  assert.throws(() => concatScripts([a, other], r), /different robots/);
  assert.throws(() => concatScripts([], r), /Nothing/);
});

test('loop: repeats with a smooth seam and validates the count', () => {
  const r = robot();
  const s = clean(r);
  const out = loopScript(s, r, 3);
  assert.equal(checkScript(out, r).issues.find((i) => i.code === 'speed'), undefined);
  assert.ok(out.durationS > s.durationS * 3);
  assert.throws(() => loopScript(s, r, 1), /whole number/);
});

test('reverse: last frame becomes first, time still runs forward', () => {
  const r = robot();
  const s = clean(r);
  const out = reverseScript(s);
  assert.deepEqual(out.frames[0].q, s.frames.at(-1).q);
  assert.equal(out.frames[0].t, 0);
  out.frames.forEach((f, i) => i && assert.ok(f.t > out.frames[i - 1].t));
});

test('mirror: the tip reflects across the middle plane, for every pose', () => {
  const r = robot();
  const s = clean(r);
  s.frames.forEach((f, i) => { f.q = [10 + i, 20 + i, 30 - i / 2, 15, 25]; });
  const m = mirrorScript(s, r);
  assert.equal(m.source.side, 'left');
  for (const i of [0, 20, 40, 60]) {
    const a = fk(r, s.frames[i].q).tip;
    const b = fk(r, m.frames[i].q).tip;
    near(b[0], a[0], 1e-6); near(b[1], -a[1], 1e-6); near(b[2], a[2], 1e-6);
  }
  assert.equal(mirrorScript(m, r).source.side, 'right');
  assert.deepEqual(mirrorScript(m, r).frames[5].q, s.frames[5].q);
});

// ---- moves --------------------------------------------------------------------------------
test('program: moveTo ends on the target in a straight, gentle line', () => {
  const r = robot();
  const target = [0.2, 0.05, 0.2];
  const s = buildProgram(r, [{ do: 'moveTo', target, seconds: 3 }]);
  const end = wristPoint(r, s.frames.at(-1).q);
  assert.ok(Math.hypot(...end.map((v, i) => v - target[i])) < 2e-3);
  const start = wristPoint(r, s.frames[0].q);
  const mid = wristPoint(r, s.frames[Math.floor(s.frames.length / 2)].q);
  const expect = start.map((v, i) => (v + target[i]) / 2);
  assert.ok(Math.hypot(...mid.map((v, i) => v - expect[i])) < 5e-3, 'midpoint should lie on the straight line');
  assert.equal(checkScript(s, r).issues.find((i) => i.code === 'speed'), undefined);
  assert.equal(s.schema, 'motion-script/1');
});

test('program: all step kinds, with sensible results', () => {
  const r = robot();
  const s = buildProgram(r, [
    { do: 'home', seconds: 1 },
    { do: 'set', joint: 'elbow_flex', to: 60, seconds: 1.5 },
    { do: 'gripper', to: 0, seconds: 1 },
    { do: 'wait', seconds: 0.5 },
    { do: 'wave', cycles: 2 },
  ]);
  near(s.frames.at(-1).q[2], 60, 0.01);
  assert.equal(s.frames.at(-1).gripper, 0);
  assert.equal(s.frames[0].gripper, 100);
  assert.deepEqual(s.source.program, ['home', 'set', 'gripper', 'wait', 'wave']);
  const waved = s.frames.filter((f) => f.t > 3.5);
  assert.ok(Math.max(...waved.map((f) => f.q[4])) - Math.min(...waved.map((f) => f.q[4])) > 20, 'wrist_roll should swing');
  assert.equal(checkScript(s, r).issues.find((i) => i.code === 'speed'), undefined);
  s.frames.forEach((f, i) => i && assert.ok(f.t > s.frames[i - 1].t));
});

test('program: clamps to limits, starts from a given pose, and says what is wrong', () => {
  const r = robot();
  const s = buildProgram(r, [{ do: 'set', joint: 'shoulder_pan', to: 500, seconds: 1 }]);
  assert.equal(s.frames.at(-1).q[0], 110);
  const from = buildProgram(r, [{ do: 'wait', seconds: 0.2 }], { start: { q: [10, 20, 30, 0, 0], gripper: 20 } });
  assert.deepEqual(from.frames[0].q, [10, 20, 30, 0, 0]);
  assert.equal(from.frames[0].gripper, 20);
  assert.throws(() => buildProgram(r, []), /at least one step/);
  assert.throws(() => buildProgram(r, [{ do: 'dance' }]), /Step 1: unknown "do"/);
  assert.throws(() => buildProgram(r, [{ do: 'set', joint: 'nope', to: 1 }]), /no joint named "nope"/);
  assert.throws(() => buildProgram(r, [{ do: 'moveTo', target: [1, 2] }]), /target/);
  assert.throws(() => buildProgram(r, [{ do: 'gripper', to: 300 }]), /0 \(closed\) to 100/);
  assert.throws(() => buildProgram(r, [{ do: 'wait', seconds: 0 }]), /seconds/);
  assert.throws(() => buildProgram(normalizeRobot(getPreset('arm-3dof')), [{ do: 'gripper', to: 0 }]), /no gripper/);
  const threeDof = buildProgram(normalizeRobot(getPreset('arm-3dof')), [{ do: 'wave', cycles: 1 }]);
  assert.equal(threeDof.frames[0].q.length, 3);
  assert.equal(threeDof.gripper, null);
});

test('program: the default wave is feasible on every preset', () => {
  for (const name of ['so-arm-like', 'arm-3dof']) {
    const r = normalizeRobot(getPreset(name));
    const s = buildProgram(r, [{ do: 'wave', cycles: 3 }]);
    assert.equal(checkScript(s, r).issues.find((i) => i.code === 'speed'), undefined, name);
  }
});

test('program joined to a recorded script gives one feasible script', () => {
  const r = robot();
  const rec = clean(r);
  const extra = buildProgram(r, [{ do: 'home', seconds: 1.5 }, { do: 'gripper', to: 0, seconds: 0.5 }], { start: { q: rec.frames.at(-1).q, gripper: 50 } });
  const all = concatScripts([rec, extra], r);
  assert.equal(checkScript(all, r).issues.find((i) => i.code === 'speed'), undefined);
  assert.ok(all.durationS > rec.durationS + 1.5);
});

// ---- export -------------------------------------------------------------------------------
test('csv: header, one row per frame, gripper column', () => {
  const r = robot();
  const csv = toCsv(clean(r), r);
  const lines = csv.trim().split('\n');
  assert.equal(lines[0], 't_s,shoulder_pan_deg,shoulder_lift_deg,elbow_flex_deg,wrist_flex_deg,wrist_roll_deg,gripper_pct');
  assert.equal(lines.length, 62);
  assert.equal(lines[1].split(',').length, 7);
});

test('ros2: joint trajectory in radians with timing and velocities; node script mentions the topic', () => {
  const r = robot();
  const s = clean(r);
  const jt = toJointTrajectory(s, r);
  assert.deepEqual(jt.joint_names, r.joints.map((j) => j.name));
  assert.equal(jt.points.length, 61);
  near(jt.points[15].positions[1], (30 * Math.PI) / 180, 1e-5);
  assert.deepEqual(jt.points[30].time_from_start, { sec: 1, nanosec: 0 });
  assert.equal(jt.points[0].time_from_start.nanosec, 0);
  const p = jt.points[10];
  const h = s.frames[11].t - s.frames[9].t;
  near(p.velocities[0], (((s.frames[11].q[0] - s.frames[9].q[0]) * Math.PI) / 180) / h, 1e-5);
  const py = toRos2Node({ topic: '/arm/traj' });
  assert.ok(py.includes('TOPIC = "/arm/traj"') && py.includes('JointTrajectory') && py.includes('rclpy.init()'));
});

test('servo stream: one JSON line per frame at the chosen rate, ticks centred and clamped', () => {
  const r = robot();
  const s = clean(r);
  s.frames.forEach((f) => { f.q = [0, 0, 0, 0, 0]; });
  s.frames[30].q = [90, 0, 0, 0, 0];
  const out = toServoStream(s, r, undefined, { fps: 30 });
  const lines = out.trim().split('\n').map((l) => JSON.parse(l));
  assert.equal(lines.length, 61);
  assert.deepEqual(lines[0].id, [1, 2, 3, 4, 5]);
  assert.equal(lines[0].pos[0], 2048);
  assert.equal(lines[30].pos[0], 3072);
  assert.equal(lines[30].t, 1000);
  const map = defaultServoMap(r);
  map[0].invert = true;
  assert.equal(JSON.parse(toServoStream(s, r, map, { fps: 30 }).split('\n')[30]).pos[0], 1024);
  map[0].zeroTicks = 4000;
  map[0].invert = false;
  assert.equal(JSON.parse(toServoStream(s, r, map, { fps: 30 }).split('\n')[30]).pos[0], 4095);
  assert.throws(() => toServoStream(s, r, map.slice(1)), /One servo entry per joint/);
});

test('arduino: valid-looking sketch, correct angles, flash and range warnings', () => {
  const r = robot();
  const s = clean(r);
  const { code, warnings } = toArduino(s, r, { fps: 10 });
  assert.ok(code.includes('#include <Servo.h>') && code.includes('PROGMEM') && code.includes('const uint16_t FRAMES = 21;'));
  assert.ok(code.includes('const uint8_t COLS = 6;'));
  const first = code.split('\n').find((l) => /^\s+\{\d+/.test(l));
  assert.deepEqual(first.match(/\d+/g).map(Number), [90, 120, 120, 90, 90, 60]);
  assert.equal((code.match(/\{/g) ?? []).length, (code.match(/\}/g) ?? []).length);
  assert.deepEqual(warnings, []);
  const wide = clean(r);
  wide.frames.forEach((f) => { f.q = [110, 30, 30, 0, 0]; });
  assert.ok(toArduino(wide, r, { fps: 10 }).warnings[0].includes('shoulder_pan goes beyond a 180 degree'));
  const long = { ...clean(r), frames: Array.from({ length: 6000 }, (_, i) => ({ t: i / 25, q: [0, 0, 0, 0, 0], gripper: 50, err: 0 })) };
  assert.ok(toArduino(long, r, { fps: 25 }).warnings.some((w) => /flash/.test(w)));
  assert.throws(() => toArduino(s, r, { pins: [1, 2] }), /Need 6 pins/);
  const inv = toArduino(s, r, { fps: 10, invert: [true] }).code.split('\n').find((l) => /^\s+\{\d+/.test(l));
  assert.equal(Number(inv.match(/\d+/g)[0]), 90);
  const home = homePose(r);
  assert.deepEqual(home, [0, 40, 60, 0, 0]);
});
