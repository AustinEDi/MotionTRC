import { SCRIPT_SCHEMA } from './retarget.js';

export const LEGS_SCHEMA = 'legs-spec/1';
const G = 9.81;
const rad = (d) => (d * Math.PI) / 180;
const deg = (r) => (r * 180) / Math.PI;
const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));

/**
 * A small biped described in the side view: two identical legs of thigh and shank, a flat foot, and
 * the rest of the body as one mass at the hips. Angles are in degrees. hip_pitch is the thigh from
 * straight down (forward positive), knee is how far the shank folds back (0 = straight), and
 * ankle_pitch keeps the foot flat. Lengths in metres, masses in kg, torques in Nm.
 */
export const BIPEDS = Object.freeze({
  'biped-lite': {
    schema: LEGS_SCHEMA,
    name: 'biped-lite',
    description: 'Small hobby biped, about 0.55 m tall at the hip, 6 serial-bus servos in the legs, 1.3 kg body.',
    thighM: 0.2,
    shankM: 0.2,
    heelM: 0.04, // ankle to the back of the foot
    toeM: 0.09, // ankle to the front of the foot
    footKg: 0.1,
    thighKg: 0.2,
    shankKg: 0.15,
    bodyKg: 1.3,
    bodyOffsetM: 0.0, // body centre of mass in front of the hip (negative = behind)
    joints: {
      hip_pitch: { limits: [-90, 90], maxSpeedDegS: 180, maxTorqueNm: 3 },
      knee: { limits: [0, 140], maxSpeedDegS: 180, maxTorqueNm: 3 },
      ankle_pitch: { limits: [-50, 50], maxSpeedDegS: 180, maxTorqueNm: 3 },
    },
  },
  'biped-tall': {
    schema: LEGS_SCHEMA,
    name: 'biped-tall',
    description: 'Larger biped, about 0.9 m at the hip, 3.5 kg body: needs high-torque actuators.',
    thighM: 0.32,
    shankM: 0.32,
    heelM: 0.05,
    toeM: 0.14,
    footKg: 0.25,
    thighKg: 0.5,
    shankKg: 0.4,
    bodyKg: 3.5,
    bodyOffsetM: 0.0,
    joints: {
      hip_pitch: { limits: [-90, 90], maxSpeedDegS: 150, maxTorqueNm: 8 },
      knee: { limits: [0, 140], maxSpeedDegS: 150, maxTorqueNm: 8 },
      ankle_pitch: { limits: [-50, 50], maxSpeedDegS: 150, maxTorqueNm: 6 },
    },
  },
});

export const bipedNames = () => Object.keys(BIPEDS);

export function getBiped(name) {
  if (!Object.hasOwn(BIPEDS, name)) throw new RangeError(`Unknown biped "${name}". Known: ${bipedNames().join(', ')}`);
  return structuredClone(BIPEDS[name]);
}

export const LEG_JOINTS = Object.freeze(['hip_pitch', 'knee', 'ankle_pitch']);
export const legJointNames = () => ['left', 'right'].flatMap((s) => LEG_JOINTS.map((j) => `${s}_${j}`));

const vis = (p) => Boolean(p) && (p.v ?? 1) >= 0.5;
const IDX = { left: { hip: 23, knee: 25, ankle: 27 }, right: { hip: 24, knee: 26, ankle: 28 } };

/** Angle of a segment from straight down in the side view (forward = -z positive), degrees. */
const fromDown = (a, b) => deg(Math.atan2(-(b.z - a.z), b.y - a.y));

/**
 * Turns the leg motion in a motion file into a leg script (motion-script/1) for a biped. Each
 * frame needs both hips, knees and ankles in view. It copies the thigh and shank directions in the
 * side view and keeps the feet flat, so it needs no inverse kinematics and the angles do not depend
 * on body size. The robot's own lengths decide whether it can stand in that pose.
 */
export function retargetLegs(file, biped) {
  const frames = [];
  const sourceIndex = [];
  let clamped = 0;
  file.frames.forEach((f, i) => {
    const w = f.world;
    if (!w) return;
    const q = [];
    for (const side of ['left', 'right']) {
      const { hip, knee, ankle } = IDX[side];
      if (![w[hip], w[knee], w[ankle]].every(vis)) return;
      const phi1 = fromDown(w[hip], w[knee]);
      const phi2 = fromDown(w[knee], w[ankle]);
      const raw = { hip_pitch: phi1, knee: phi1 - phi2, ankle_pitch: phi2 };
      for (const j of LEG_JOINTS) {
        const [lo, hi] = biped.joints[j].limits;
        const v = clamp(raw[j], lo, hi);
        if (v !== raw[j]) clamped += 1;
        q.push(Math.round(v * 100) / 100);
      }
    }
    if (q.length === 6) {
      frames.push({ t: f.t, q, gripper: null, err: 0 });
      sourceIndex.push(i);
    }
  });
  if (frames.length === 0) throw new RangeError('No frame shows both hips, knees and ankles clearly. Were the legs in view, and the legs region selected?');
  const t0 = frames[0].t;
  return {
    schema: SCRIPT_SCHEMA,
    robot: biped.name,
    source: { subject: file.subject, side: 'both', createdWith: file.createdWith },
    joints: legJointNames(),
    gripper: null,
    units: { angle: 'deg', time: 's', gripper: null },
    mapping: { skippedFrames: file.frames.length - frames.length, clampedValues: clamped, kind: 'legs' },
    durationS: Math.round((frames.at(-1).t - t0) * 1000) / 1000,
    frames: frames.map((f) => ({ ...f, t: Math.round((f.t - t0) * 1e4) / 1e4 })),
  };
}

/**
 * Side-view pose of one leg with the hip at x = 0 and z = 0 (x forward, z up).
 * Takes [hip_pitch, knee] (the ankle only keeps the foot flat). Returns the knee, ankle and the centres of mass of thigh, shank and foot.
 */
export function legPose(biped, [hipDeg, kneeDeg]) {
  const p1 = rad(hipDeg);
  const p2 = rad(hipDeg - kneeDeg);
  const knee = [biped.thighM * Math.sin(p1), -biped.thighM * Math.cos(p1)];
  const ankle = [knee[0] + biped.shankM * Math.sin(p2), knee[1] - biped.shankM * Math.cos(p2)];
  const foot = (biped.toeM - biped.heelM) / 2; // the foot is flat when the ankle joint equals the shank angle
  return {
    knee,
    ankle,
    thigh: [knee[0] / 2, knee[1] / 2],
    shank: [(knee[0] + ankle[0]) / 2, (knee[1] + ankle[1]) / 2],
    foot: [ankle[0] + foot, ankle[1]],
  };
}

const pct = (n, total) => Math.round((100 * n) / total);

/**
 * Checks a leg script for a biped in the side view, standing still at every frame (static
 * balance): is the centre of mass over the feet that are on the ground, are the joints inside
 * their limits and speeds, and how much torque does holding the pose take.
 * A foot counts as lifted when its ankle is more than 1.5 cm above the lowest ankle.
 * Returns { verdict, issues, stats, perFrame }.
 */
export function checkLegs(script, biped, { payloadKg = 0, liftM = 0.015, marginM = 0.01 } = {}) {
  const fr = script.frames;
  const n = fr.length;
  const issues = [];
  const add = (code, severity, message, count, firstT, worst) => issues.push({ code, severity, message, frames: count, percent: pct(count, n), firstT, worst });
  const names = legJointNames();
  const perFrame = [];
  const peak = names.map(() => 0);
  const over = names.map(() => ({ count: 0, first: null }));
  let unbalanced = 0;
  let firstUnb = null;
  let worstMargin = Infinity;
  let floating = 0;
  let tooLow = 0;

  for (const f of fr) {
    const L = legPose(biped, f.q.slice(0, 3));
    const R = legPose(biped, f.q.slice(3, 6));
    const legs = [L, R];
    const lowest = Math.min(L.ankle[1], R.ankle[1]);
    const grounded = legs.map((l) => l.ankle[1] - lowest <= liftM);
    const nG = grounded.filter(Boolean).length;
    if (L.ankle[1] > -0.02 && R.ankle[1] > -0.02) tooLow += 1; // hips would be on the floor
    const masses = [{ m: biped.bodyKg + payloadKg, x: biped.bodyOffsetM }];
    for (const l of legs) {
      masses.push({ m: biped.thighKg, x: l.thigh[0] }, { m: biped.shankKg, x: l.shank[0] }, { m: biped.footKg, x: l.foot[0] });
    }
    const M = masses.reduce((a, b) => a + b.m, 0);
    const comX = masses.reduce((a, b) => a + b.m * b.x, 0) / M;
    // support runs from the back of the rearmost grounded heel to the front of the foremost grounded toe
    const lo = Math.min(...legs.filter((_, i) => grounded[i]).map((l) => l.ankle[0] - biped.heelM));
    const hi = Math.max(...legs.filter((_, i) => grounded[i]).map((l) => l.ankle[0] + biped.toeM));
    const margin = Math.min(comX - lo, hi - comX);
    worstMargin = Math.min(worstMargin, margin);
    if (margin < marginM) {
      unbalanced += 1;
      firstUnb ??= f.t;
    }
    if (nG === 0) floating += 1;

    // static torque on the stance legs: moments of everything above each joint about that joint, shared between the stance legs
    legs.forEach((l, i) => {
      if (!grounded[i]) return;
      const other = legs[1 - i];
      const otherMass = [{ m: biped.thighKg, x: other.thigh[0] }, { m: biped.shankKg, x: other.shank[0] }, { m: biped.footKg, x: other.foot[0] }];
      const moment = (list, jx) => list.reduce((a, b) => a + b.m * (b.x - jx), 0) * G;
      const above = {
        hip_pitch: [masses[0], ...otherMass],
        knee: [masses[0], ...otherMass, { m: biped.thighKg, x: l.thigh[0] }],
        ankle_pitch: [masses[0], ...otherMass, { m: biped.thighKg, x: l.thigh[0] }, { m: biped.shankKg, x: l.shank[0] }],
      };
      const jx = { hip_pitch: 0, knee: l.knee[0], ankle_pitch: l.ankle[0] };
      LEG_JOINTS.forEach((j, k) => {
        const idx = i * 3 + k;
        const tau = Math.abs(moment(above[j], jx[j])) / nG;
        peak[idx] = Math.max(peak[idx], tau);
        if (tau > biped.joints[j].maxTorqueNm) {
          over[idx].count += 1;
          over[idx].first ??= f.t;
        }
      });
    });
    perFrame.push({ t: f.t, comX: Math.round(comX * 1000) / 1000, marginM: Math.round(margin * 1000) / 1000, grounded: nG });
  }

  if (unbalanced) add('balance', unbalanced / n > 0.05 ? 'fail' : 'warn', `The robot would tip over in ${pct(unbalanced, n)}% of frames: its centre of mass leaves the feet (worst ${(worstMargin * 100).toFixed(1)} cm past the edge). Keep the body over the feet, lengthen the feet or lower the pose.`, unbalanced, firstUnb, worstMargin);
  if (floating) add('floating', 'fail', 'Both feet are off the ground in some frames (a jump). A static check cannot hold that.', floating, fr.find((_, i) => perFrame[i].grounded === 0)?.t ?? 0, 0);
  if (tooLow) add('floor', 'fail', 'The hips would touch the floor (legs folded too far).', tooLow, 0, 0);

  names.forEach((nm, i) => {
    const j = biped.joints[LEG_JOINTS[i % 3]];
    const [lo, hi] = j.limits;
    const kneeStraight = LEG_JOINTS[i % 3] === 'knee'; // a straight leg rests at the knee's lower limit, which is normal
    const pinned = fr.filter((f) => (!kneeStraight && f.q[i] <= lo + 0.5) || f.q[i] >= hi - 0.5).length;
    if (pinned / n > 0.02) add('limit', pinned / n > 0.2 ? 'fail' : 'warn', `${nm} sits at its limit (${lo} to ${hi} deg) in ${pct(pinned, n)}% of frames.`, pinned, 0, i);
  });

  let slow = 1;
  names.forEach((nm, i) => {
    const lim = biped.joints[LEG_JOINTS[i % 3]].maxSpeedDegS;
    let count = 0;
    let worst = 0;
    for (let s = 1; s < n; s += 1) {
      const dt = fr[s].t - fr[s - 1].t;
      if (dt <= 0) continue;
      const v = Math.abs(fr[s].q[i] - fr[s - 1].q[i]) / dt;
      if (v > lim) {
        count += 1;
        worst = Math.max(worst, v);
        slow = Math.max(slow, v / lim);
      }
    }
    if (count) add('speed', count / n > 0.05 ? 'fail' : 'warn', `${nm} would have to move up to ${Math.round(worst)} deg/s but the servo manages ${lim}.`, count, 0, worst);
  });
  if (slow > 1) {
    const hint = issues.find((x) => x.code === 'speed');
    if (hint) hint.message += ` Playing it ${Math.ceil(slow * 100) / 100} times slower fixes it.`;
  }
  names.forEach((nm, i) => {
    if (over[i].count) add('torque', 'fail', `${nm} needs up to ${peak[i].toFixed(2)} Nm just to stand in this pose, but the servo gives ${biped.joints[LEG_JOINTS[i % 3]].maxTorqueNm} Nm.`, over[i].count, over[i].first, peak[i]);
  });

  const verdict = issues.some((x) => x.severity === 'fail') ? 'fail' : issues.length ? 'warn' : 'pass';
  return {
    verdict,
    issues,
    stats: {
      frames: n,
      worstMarginM: Math.round(worstMargin * 1000) / 1000,
      peakTorqueNm: Object.fromEntries(names.map((nm, i) => [nm, Math.round(peak[i] * 100) / 100])),
    },
    perFrame,
  };
}
