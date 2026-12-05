import { presetNames, getPreset, normalizeRobot } from './spec.js';
import { retarget } from './retarget.js';
import { checkScript, gravityTorques } from './checks.js';
import { reachOf } from './kinematics.js';

const KGCM_PER_NM = 10.197;

/**
 * Typical hobby servo classes by stall torque. These are rough, round numbers to pick a class from,
 * not data sheets: check the real part's torque at your supply voltage, and keep it to 50 percent
 * of stall in use.
 */
export const SERVO_CLASSES = Object.freeze([
  { name: 'micro (SG90 class)', kgCm: 1.8 },
  { name: 'mini metal gear (MG90S class)', kgCm: 2.5 },
  { name: 'standard (MG996R class)', kgCm: 10 },
  { name: 'high torque (DS3218 class)', kgCm: 20 },
  { name: 'serial bus (STS3215 class)', kgCm: 30 },
  { name: 'heavy bus or small BLDC drive', kgCm: 60 },
  { name: 'actuator with gearbox (beyond hobby servos)', kgCm: Infinity },
]);

/** The smallest class whose torque covers `nm`, or null when nm is 0. */
export function servoClassFor(nm) {
  if (!(nm > 0)) return null;
  const kgCm = nm * KGCM_PER_NM;
  return SERVO_CLASSES.find((c) => c.kgCm >= kgCm) ?? SERVO_CLASSES.at(-1);
}

/**
 * The torque each joint needs just to hold the arm straight out sideways (the worst resting pose),
 * with a payload at the tool. Independent of any motion, so it sizes the servos for the build.
 */
export function worstCaseTorques(robot, payloadKg = 0) {
  const q = robot.joints.map(() => 0);
  const lift = robot.joints.findIndex((j) => j.axis[1] !== 0 && j.role === 'position');
  if (lift >= 0) q[lift] = Math.min(90, robot.joints[lift].limits[1]);
  return gravityTorques(robot, q, payloadKg);
}

/** Evenly thins a motion file so the IK finishes quickly on a phone. Keeps first and last frame. */
function thin(file, maxFrames) {
  const n = file.frames.length;
  if (n <= maxFrames) return file;
  const frames = Array.from({ length: maxFrames }, (_, k) => file.frames[Math.round((k * (n - 1)) / (maxFrames - 1))]);
  return { ...file, frames };
}

const unique = (a) => [...new Set(a)];

/**
 * Tries one robot at one motion scale and reports what a build would need.
 * Returns { robot, scaleFactor, verdict, score, issues, joints: [{ name, peakSpeedDegS, speedLimitDegS,
 * peakTorqueNm, worstCaseNm, torqueLimitNm, needClass }], slowFactor, reachM, notes }.
 */
export function adviseOne(file, robotOrName, { scaleFactor = 1, side = 'right', payloadKg = 0, margin = 1.3, maxFrames = 60 } = {}) {
  const robot = normalizeRobot(typeof robotOrName === 'string' ? getPreset(robotOrName) : robotOrName);
  const { script } = retarget(thin(file, maxFrames), robot, { side, scaleFactor });
  const check = checkScript(script, robot, { payloadKg });
  const fr = script.frames;
  const worst = worstCaseTorques(robot, payloadKg);
  const joints = robot.joints.map((j, i) => {
    let peakSpeed = 0;
    for (let s = 1; s < fr.length; s += 1) {
      const dt = fr[s].t - fr[s - 1].t;
      if (dt > 0) peakSpeed = Math.max(peakSpeed, Math.abs(fr[s].q[i] - fr[s - 1].q[i]) / dt);
    }
    const peakTorque = Math.max(...fr.map((f) => gravityTorques(robot, f.q, payloadKg)[i]));
    const need = Math.max(peakTorque, worst[i] * 0.5) * margin; // the motion's own need, but never below half the worst resting pose
    return {
      name: j.name,
      peakSpeedDegS: Math.round(peakSpeed),
      speedLimitDegS: j.maxSpeedDegS,
      peakTorqueNm: Math.round(peakTorque * 100) / 100,
      worstCaseNm: Math.round(worst[i] * 100) / 100,
      torqueLimitNm: j.maxTorqueNm,
      needNm: Math.round(need * 100) / 100,
      needClass: servoClassFor(need)?.name ?? null,
    };
  });
  const reachBad = fr.filter((f) => f.err > 0.015).length / fr.length;
  const tFail = joints.filter((j) => j.needNm > j.torqueLimitNm).length;
  const speedOver = Math.max(1, ...joints.map((j) => j.peakSpeedDegS / j.speedLimitDegS));
  const limitHits = check.issues.filter((x) => x.code === 'limit').length;
  const bad = check.issues.some((x) => x.code === 'self' || x.code === 'floor');
  // 100 means everything fits. Each problem takes points off in proportion to how big it is.
  const score = Math.max(0, Math.round(100 * (1 - reachBad) * (1 - 0.2 * tFail) * (1 / speedOver) * (1 - 0.1 * limitHits) * (bad ? 0.5 : 1)));
  const notes = [];
  if (reachBad > 0.02) notes.push(`The tip misses its target in ${Math.round(reachBad * 100)}% of frames: use a longer arm or play the motion smaller.`);
  if (tFail) notes.push(`${joints.filter((j) => j.needNm > j.torqueLimitNm).map((j) => j.name).join(', ')} need more torque than this design gives. Shorten the arm, lighten the links or use stronger servos.`);
  if (speedOver > 1) notes.push(`Too fast by ${Math.round((speedOver - 1) * 100)}%: play it ${Math.ceil(speedOver * 100) / 100} times slower.`);
  const top = joints.reduce((a, b) => (b.needNm / b.torqueLimitNm > a.needNm / a.torqueLimitNm ? b : a));
  if (!tFail && top.needNm / top.torqueLimitNm > 0.7) notes.push(`${top.name} is the busiest joint (${Math.round((top.needNm / top.torqueLimitNm) * 100)}% of its torque). Keep weight away from the end of the arm.`);
  if (notes.length === 0) notes.push('Everything fits with room to spare.');
  return {
    robot: robot.name,
    scaleFactor,
    verdict: check.verdict,
    score,
    issues: check.issues.map((x) => ({ code: x.code, severity: x.severity, message: x.message })),
    joints,
    slowFactor: Math.max(1, Math.ceil(speedOver * 100) / 100),
    reachM: Math.round(reachOf(robot) * 1000) / 1000,
    notes,
  };
}

/**
 * Compares robots and motion scales for one motion file. options sorted best first.
 * `onProgress(done, total)` is called after each try so a page can stay responsive.
 */
export function advise(file, { robots = presetNames(), scaleFactors = [1, 0.75, 0.5], side = 'right', payloadKg = 0, margin = 1.3, maxFrames = 60, onProgress } = {}) {
  const options = [];
  const total = robots.length * scaleFactors.length;
  for (const r of robots) {
    for (const k of scaleFactors) {
      options.push(adviseOne(file, r, { scaleFactor: k, side, payloadKg, margin, maxFrames }));
      onProgress?.(options.length, total);
    }
  }
  return summarise(options, { payloadKg });
}

/** Sorts tried options and picks the best one. Exposed so a page can run options one at a time. */
export function summarise(options, { payloadKg = 0 } = {}) {
  const sorted = [...options].sort((a, b) => b.score - a.score || b.scaleFactor - a.scaleFactor);
  const best = sorted[0];
  const classes = unique(best.joints.map((j) => j.needClass).filter(Boolean));
  return {
    payloadKg,
    options: sorted,
    best: { robot: best.robot, scaleFactor: best.scaleFactor, score: best.score, verdict: best.verdict, servoClasses: classes },
  };
}
