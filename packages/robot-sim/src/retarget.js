import { add, clamp, deg, mul, norm, sub } from './math.js';
import { homePose, positionJointIndices, reachOf, solveIK, solveIKMulti, wristIndex } from './kinematics.js';

export const SCRIPT_SCHEMA = 'motion-script/1';

/**
 * Human motion-frame coordinates (MediaPipe world, cm: x towards the person's left, y down,
 * z towards the camera) to robot base frame (metres: x forward, y left, z up).
 * A person facing the camera reaches forward by moving the hand to smaller z.
 */
export const humanToRobot = (v) => [0 - v[2], v[0], 0 - v[1]];

const SIDES = {
  left: { shoulder: 11, elbow: 13, wrist: 15, index: 19 },
  right: { shoulder: 12, elbow: 14, wrist: 16, index: 20 },
};

const median = (a) => {
  const s = [...a].sort((x, y) => x - y);
  return s.length ? (s.length % 2 ? s[(s.length - 1) / 2] : (s[s.length / 2 - 1] + s[s.length / 2]) / 2) : 0;
};
const vis = (p) => p && (p.v ?? 1) >= 0.5;
const pitchOf = (v) => deg(Math.atan2(v[2], Math.hypot(v[0], v[1])));

/** 0 (closed fist) to 1 (open hand) from the four finger knuckle angles, or null without hand data. */
export function openness(hand) {
  if (!hand?.angles) return null;
  const v = ['indexPip', 'middlePip', 'ringPip', 'pinkyPip'].map((k) => hand.angles[k]).filter((x) => Number.isFinite(x));
  if (v.length < 3) return null;
  const mean = v.reduce((a, b) => a + b, 0) / v.length;
  return clamp((mean - 100) / 70, 0, 1);
}

/**
 * Turns one arm of a motion file into joint angles for a robot arm.
 *
 * The human wrist (relative to the shoulder, scaled by arm length) is the target for the robot's
 * wrist joint, solved with inverse kinematics from the previous frame so motion stays smooth.
 * The wrist flex follows the hand direction. Wrist roll is left at 0. The gripper follows how open
 * the hand is when hand data exists.
 *
 * options: side ('right'|'left'), scale (number or 'arm' = robot arm length / human arm length),
 * scaleFactor (multiplies the scale, e.g. 0.8 to shrink the motion 20%),
 * centre ('auto' | [x,y,z] | null: shifts the motion so its median wrist sits on robot.comfort),
 * minVisibility.
 *
 * Returns { script, trace }. The script is robot-agnostic data you can save (motion-script/1).
 * The trace (human ghost and targets per frame, in the robot frame) is for drawing only.
 */
export function retarget(file, robot, { side = 'right', scale = 'arm', scaleFactor = 1, centre = 'auto' } = {}) {
  const L = SIDES[side];
  if (!L) throw new RangeError('side must be "left" or "right"');
  const sourceIndex = [];
  const valid = file.frames.filter((f, i) => {
    const ok = f.world && vis(f.world[L.shoulder]) && vis(f.world[L.elbow]) && vis(f.world[L.wrist]);
    if (ok) sourceIndex.push(i);
    return ok;
  });
  if (valid.length === 0) throw new RangeError(`No frame shows the ${side} shoulder, elbow and wrist clearly. Was the ${side} arm in view and the body region selected?`);

  const cm = (p) => [p.x, p.y, p.z];
  const humanArm = median(valid.map((f) => (norm(sub(cm(f.world[L.elbow]), cm(f.world[L.shoulder]))) + norm(sub(cm(f.world[L.wrist]), cm(f.world[L.elbow])))) / 100));
  if (!(humanArm > 0.1)) throw new RangeError('The measured human arm length is implausible. Check the calibration.');
  const k = (scale === 'arm' ? reachOf(robot) / humanArm : scale) * scaleFactor;
  if (!(k > 0)) throw new RangeError('scale must be positive');

  const rel = (f, part) => mul(humanToRobot(sub(cm(f.world[L[part]]), cm(f.world[L.shoulder]))), k / 100);
  const wristRel = valid.map((f) => rel(f, 'wrist'));
  let offset = [0, 0, 0];
  if (centre === 'auto') {
    const med = [0, 1, 2].map((a) => median(wristRel.map((v) => robot.anchor[a] + v[a])));
    offset = sub(robot.comfort, med);
  } else if (Array.isArray(centre)) offset = centre;

  const idx = positionJointIndices(robot);
  const wi = wristIndex(robot);
  const flexAt = robot.joints.findIndex((j) => j.role === 'wrist_flex');
  const rollAt = robot.joints.findIndex((j) => j.role === 'wrist_roll');
  let q = homePose(robot);
  const frames = [];
  const trace = [];
  valid.forEach((f, n) => {
    const target = add(add(robot.anchor, wristRel[n]), offset);
    const sol = n === 0 ? solveIKMulti(robot, target, q) : solveIK(robot, target, q);
    q = sol.q;
    if (flexAt >= 0) {
      const fa = sub(cm(f.world[L.wrist]), cm(f.world[L.elbow]));
      const hand = vis(f.world[L.index]) ? sub(cm(f.world[L.index]), cm(f.world[L.wrist])) : null;
      // Rotating about +y pitches the arm down, so flex-down is positive for the robot.
      const upFlex = hand ? pitchOf(humanToRobot(hand)) - pitchOf(humanToRobot(fa)) : 0;
      q[flexAt] = clamp(-upFlex, robot.joints[flexAt].limits[0], robot.joints[flexAt].limits[1]);
    }
    if (rollAt >= 0) q[rollAt] = clamp(0, robot.joints[rollAt].limits[0], robot.joints[rollAt].limits[1]);
    const open = robot.gripper ? openness(f.hands?.[side]) : null;
    frames.push({
      t: f.t,
      q: q.map((v) => Math.round(v * 100) / 100),
      gripper: open === null ? null : Math.round(open * 1000) / 10,
      err: Math.round(sol.err * 1e5) / 1e5,
    });
    trace.push({
      sourceIndex: sourceIndex[n],
      target,
      ghost: [add(robot.anchor, offset), add(add(robot.anchor, rel(f, 'elbow')), offset), target],
    });
  });
  const t0 = frames[0].t;
  const dur = frames[frames.length - 1].t - t0;
  const script = {
    schema: SCRIPT_SCHEMA,
    robot: robot.name,
    source: { subject: file.subject, side, createdWith: file.createdWith },
    joints: robot.joints.map((j) => j.name),
    gripper: robot.gripper ? robot.gripper.name : null,
    units: { angle: 'deg', time: 's', gripper: robot.gripper?.unit ?? null },
    mapping: { scale: Math.round(k * 1e4) / 1e4, offsetM: offset.map((v) => Math.round(v * 1e4) / 1e4), humanArmM: Math.round(humanArm * 1e4) / 1e4, skippedFrames: file.frames.length - valid.length, wristJoint: wi >= 0 ? robot.joints[wi].name : null, positionJoints: idx.map((i) => robot.joints[i].name) },
    durationS: Math.round(dur * 1000) / 1000,
    frames: frames.map((f) => ({ ...f, t: Math.round((f.t - t0) * 1e4) / 1e4 })),
  };
  return { script, trace };
}

/** Stretches time by factor (2 = twice as slow). The joint angles are unchanged. */
export function slowDown(script, factor) {
  if (!(factor >= 1)) throw new RangeError('factor must be 1 or more');
  return { ...script, durationS: Math.round(script.durationS * factor * 1000) / 1000, frames: script.frames.map((f) => ({ ...f, t: Math.round(f.t * factor * 1e4) / 1e4 })) };
}
