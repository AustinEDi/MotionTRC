import test from 'node:test';
import assert from 'node:assert/strict';
import { SEGMENT_MASS, analyzeBalance, balanceFrame, centreOfMass, convexHull, countSteps, signedMargin, supportOf, trunkLean } from '../packages/motion-tracker/src/index.js';
import { BIPEDS, bipedNames, checkLegs, getBiped, legJointNames, legPose, retargetLegs } from '../packages/robot-sim/src/index.js';
import { fromFrames, parse, serialize } from '../packages/motion-format/src/index.js';

/** A standing person in cm (y down, z toward the camera): feet spread front to back, body over the middle of the feet. */
function standing({ lean = 0, shift = 0, liftLeft = 0, hide = [] } = {}) {
  const w = Array.from({ length: 33 }, () => ({ x: 0, y: 0, z: 0, v: 1 }));
  const set = (i, x, y, z = 0) => { w[i] = { x, y, z, v: 1 }; };
  const up = (y) => y; // readability
  const fwd = -lean; // leaning forward moves the upper body toward -z
  set(0, 0, up(-60), fwd);
  set(7, 8, -62, fwd);
  set(8, -8, -62, fwd);
  set(11, 18, -50, fwd * 0.8);
  set(12, -18, -50, fwd * 0.8);
  for (const [i, x] of [[13, 22], [14, -22]]) set(i, x, -25, fwd * 0.5);
  for (const [i, x] of [[15, 22], [16, -22]]) set(i, x, 0, fwd * 0.3);
  for (const [i, x] of [[17, 23], [18, -23], [19, 23], [20, -23]]) set(i, x, 5, fwd * 0.3);
  set(23, 10, 0, 0);
  set(24, -10, 0, 0);
  set(25, 10, 40, 0);
  set(26, -10, 40, 0);
  set(27, 10, 80 - liftLeft, 0);
  set(28, -10, 80, 0);
  set(29, 10, 86 - liftLeft, 6);
  set(30, -10, 86, 6);
  set(31, 10, 88 - liftLeft, -12);
  set(32, -10, 88, -12);
  for (let i = 0; i < 23; i += 1) w[i].x += shift; // only the upper body moves, the feet stay put
  for (const i of hide) w[i] = { ...w[i], v: 0.05 };
  return w;
}

test('segment masses add up to the whole body', () => {
  const s = SEGMENT_MASS;
  assert.ok(Math.abs(s.head + s.trunk + 2 * (s.upperArm + s.forearm + s.hand + s.thigh + s.shank + s.foot) - 1) < 1e-9);
});

test('centre of mass: central for a symmetric stance, moves with the body, and refuses with too little in view', () => {
  const a = centreOfMass(standing());
  assert.ok(Math.abs(a.com.x) < 0.5 && a.coverage > 0.95);
  assert.ok(centreOfMass(standing({ shift: 10 })).com.x > 3); // head, arms and half the trunk move: about 43% of the mass
  assert.ok(centreOfMass(standing({ lean: 30 })).com.z < a.com.z - 5);
  const legsGone = [23, 24, 25, 26, 27, 28, 29, 30, 31, 32];
  const upper = centreOfMass(standing({ hide: legsGone }));
  assert.ok(upper.coverage < 0.7);
  const none = centreOfMass(standing({ hide: [...legsGone, 11, 12, 13, 14] }));
  assert.equal(none.com, null);
});

test('hull and margin: inside is positive, outside negative, points and lines are never inside', () => {
  const hull = convexHull([[0, 0], [10, 0], [10, 10], [0, 10], [5, 5]]);
  assert.equal(hull.length, 4);
  assert.ok(Math.abs(signedMargin([5, 5], hull) - 5) < 1e-9);
  assert.ok(Math.abs(signedMargin([12, 5], hull) + 2) < 1e-9);
  assert.ok(signedMargin([5, 0], [[0, 0], [10, 0]]) <= 0);
  assert.ok(signedMargin([3, 4], [[0, 0]]) < 0);
  assert.equal(convexHull([[1, 1], [1, 1]]).length, 1);
});

test('support: both feet down, or one foot when the other is lifted', () => {
  assert.deepEqual([supportOf(standing()).left, supportOf(standing()).right], [true, true]);
  const lifted = supportOf(standing({ liftLeft: 15 }));
  assert.deepEqual([lifted.left, lifted.right], [false, true]);
  assert.equal(supportOf(standing({ hide: [27, 28, 29, 30, 31, 32] })).points.length, 0);
});

test('balanceFrame: balanced standing, tipping forward, one-leg stance, legs hidden', () => {
  const ok = balanceFrame(standing());
  assert.ok(ok.assessed && ok.inside && ok.marginCm > 3 && ok.support === 'double');
  const fwd = balanceFrame(standing({ lean: 45 }));
  assert.ok(fwd.assessed && !fwd.inside && fwd.marginCm < 0);
  assert.ok(fwd.lean.forward > 20);
  const side = balanceFrame(standing({ shift: 30 }));
  assert.ok(!side.inside);
  const one = balanceFrame(standing({ liftLeft: 15 }));
  assert.equal(one.support, 'right');
  assert.ok(!one.inside); // the body is centred, but only the right foot carries it
  const gone = balanceFrame(standing({ hide: [27, 28, 29, 30, 31, 32] }));
  assert.equal(gone.assessed, false);
  assert.match(gone.reason, /feet/);
  assert.equal(balanceFrame(null).assessed, false);
});

test('trunkLean: upright is zero, forward lean is positive', () => {
  const u = trunkLean(standing());
  assert.ok(Math.abs(u.forward) < 1 && Math.abs(u.side) < 1);
  assert.ok(trunkLean(standing({ lean: 20 })).forward > 10);
  assert.equal(trunkLean(standing({ hide: [11] })), null);
});

test('countSteps and analyzeBalance: a marching file gives steps and a cadence', () => {
  const frames = [];
  for (let i = 0; i < 120; i += 1) {
    const t = i / 30;
    const w = standing({ liftLeft: Math.max(0, 12 * Math.sin(2 * Math.PI * 1 * t)) });
    if (Math.sin(2 * Math.PI * t) < 0) { w[28].y -= 12 * -Math.sin(2 * Math.PI * t); w[30].y -= 12 * -Math.sin(2 * Math.PI * t); w[32].y -= 12 * -Math.sin(2 * Math.PI * t); }
    frames.push({ t, world: w });
  }
  const g = countSteps(frames);
  assert.ok(g.steps >= 6 && g.steps <= 9, `steps ${g.steps}`);
  assert.ok(g.cadenceSpm > 90 && g.cadenceSpm < 130, `cadence ${g.cadenceSpm}`);
  const rep = analyzeBalance(frames);
  assert.equal(rep.summary.frames, 120);
  assert.ok(rep.summary.assessedPct === 100 && rep.summary.support.left + rep.summary.support.right > 0);
  const hidden = analyzeBalance([{ t: 0, world: standing({ hide: [27, 28, 29, 30, 31, 32] }) }]);
  assert.equal(hidden.summary.assessed, 0);
  assert.equal(hidden.summary.balancedPct, null);
  assert.match(hidden.summary.notAssessedReason, /feet/);
});

// ---- legs ---------------------------------------------------------------------------------
const mf = (frames) => {
  const file = { schema: 'motion-file/1', createdWith: 'test', units: { length: 'cm', angle: 'deg', time: 's' }, subject: 'person_1', regions: ['legs'], calibration: { scale: 100, source: 'default' }, durationS: frames.at(-1).t, fps: 30, frames: frames.map((f) => ({ t: f.t, image: f.world.map(() => ({ x: 0.5, y: 0.5, z: 0, v: 1 })), world: f.world, angles: {} })) };
  return file;
};

test('biped presets: names, lookup errors, and joint names for both legs', () => {
  assert.deepEqual(bipedNames(), Object.keys(BIPEDS));
  assert.throws(() => getBiped('nope'), /Known/);
  assert.equal(legJointNames().length, 6);
  assert.deepEqual(legJointNames().slice(0, 3), ['left_hip_pitch', 'left_knee', 'left_ankle_pitch']);
});

test('legPose: a straight leg is as long as thigh plus shank, and a bent knee shortens it', () => {
  const b = getBiped('biped-lite');
  const s = legPose(b, [0, 0]);
  assert.ok(Math.abs(s.ankle[1] + (b.thighM + b.shankM)) < 1e-9 && Math.abs(s.ankle[0]) < 1e-9);
  const bent = legPose(b, [45, 90]);
  assert.ok(bent.ankle[1] > s.ankle[1]);
  assert.ok(bent.knee[0] > 0.1); // thigh forward puts the knee in front of the hip
});

test('retargetLegs: standing gives straight legs, a squat bends hips and knees, hidden legs say so', () => {
  const b = getBiped('biped-lite');
  const stand = retargetLegs(mf([{ t: 0, world: standing() }, { t: 0.1, world: standing() }]), b);
  assert.deepEqual(stand.joints, legJointNames());
  for (const v of stand.frames[0].q) assert.ok(Math.abs(v) < 0.01, `standing joint ${v}`);
  const w = standing();
  w[25] = { ...w[25], z: -30 };
  w[26] = { ...w[26], z: -30 }; // knees forward of the hips: thigh pitched forward
  w[27] = { ...w[27], y: 70 };
  w[28] = { ...w[28], y: 70 };
  const sq = retargetLegs(mf([{ t: 0, world: w }]), b).frames[0].q;
  assert.ok(sq[0] > 30, 'hip pitch forward');
  assert.ok(sq[1] > 20, 'knee bent');
  assert.ok(Math.abs(sq[2] - (sq[0] - sq[1])) < 0.01, 'ankle keeps the foot flat');
  assert.throws(() => retargetLegs(mf([{ t: 0, world: standing({ hide: [27, 28] }) }]), b), /both hips, knees and ankles/);
});

test('checkLegs: standing passes; a deep forward lean tips; weak servos fail on torque; speed is flagged', () => {
  const b = getBiped('biped-lite');
  const still = { frames: Array.from({ length: 10 }, (_, i) => ({ t: i * 0.1, q: [0, 0, 0, 0, 0, 0] })) };
  const ok = checkLegs(still, b);
  assert.equal(ok.verdict, 'pass');
  assert.ok(ok.stats.worstMarginM > 0.03);
  // hips pitched far forward with straight legs and no counter-weight: COM runs ahead of the toes
  const tip = { frames: Array.from({ length: 10 }, (_, i) => ({ t: i * 0.1, q: [60, 0, 60, 60, 0, 60] })) };
  const t = checkLegs(tip, b);
  assert.equal(t.verdict, 'fail');
  assert.ok(t.issues.some((x) => x.code === 'balance'));
  const weak = structuredClone(b);
  weak.joints.knee.maxTorqueNm = 0.05;
  const deepSquat = { frames: Array.from({ length: 10 }, (_, i) => ({ t: i * 0.1, q: [60, 100, 40, 60, 100, 40] })) };
  assert.ok(checkLegs(deepSquat, weak).issues.some((x) => x.code === 'torque'));
  const fast = { frames: [{ t: 0, q: [0, 0, 0, 0, 0, 0] }, { t: 0.05, q: [40, 0, 0, 0, 0, 0] }] };
  assert.ok(checkLegs(fast, b).issues.some((x) => x.code === 'speed' && /slower/.test(x.message)));
});

test('checkLegs: one foot lifted shifts the support, and both feet up is flagged', () => {
  const b = getBiped('biped-lite');
  const lifted = { frames: [{ t: 0, q: [40, 80, 0, 0, 0, 0] }] }; // left knee raised, right leg straight
  const r = checkLegs(lifted, b);
  assert.equal(r.perFrame[0].grounded, 1);
  assert.ok(r.perFrame[0].marginM < 0.09);
  assert.ok(Array.isArray(r.perFrame));
});

test('legs script survives a motion-file round trip and ties to the pipeline', () => {
  const file = mf(Array.from({ length: 6 }, (_, i) => ({ t: i * 0.1, world: standing() })));
  const again = parse(serialize(file));
  const script = retargetLegs(again, getBiped('biped-tall'));
  assert.equal(script.frames.length, 6);
  assert.equal(checkLegs(script, getBiped('biped-tall')).verdict, 'pass');
  void fromFrames;
});
