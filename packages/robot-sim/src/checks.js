import { fk } from './kinematics.js';
import { cross, dot, norm, segmentDistance, sub } from './math.js';

const G = 9.81;

/** Static gravity torque (Nm) at every joint for a pose, with an optional payload at the tip (kg). */
export function gravityTorques(robot, q, payloadKg = 0) {
  const f = fk(robot, q);
  return robot.joints.map((_, i) => {
    let tau = 0;
    const origin = f.joints[i].pos;
    const axis = f.joints[i].axis;
    for (let k = i; k < robot.links.length; k += 1) tau += dot(cross(sub(f.coms[k], origin), [0, 0, -robot.links[k].massKg * G]), axis);
    if (payloadKg > 0) tau += dot(cross(sub(f.tip, origin), [0, 0, -payloadKg * G]), axis);
    return Math.abs(tau);
  });
}

/** True with the pair of colliding segments if the arm hits itself in this pose. */
export function selfCollision(robot, q) {
  const { points } = fk(robot, q);
  const radius = [0, ...robot.links.map((l) => l.radius)]; // segment s runs points[s] to points[s+1]
  for (let a = 0; a < points.length - 1; a += 1) {
    for (let b = a + 2; b < points.length - 1; b += 1) {
      const d = segmentDistance(points[a], points[a + 1], points[b], points[b + 1]);
      if (d < (radius[a] ?? 0) + (radius[b] ?? 0) && d < 0.5 * Math.min(norm(sub(points[a + 1], points[a])) || 1, norm(sub(points[b + 1], points[b])) || 1)) return [a, b];
    }
  }
  return null;
}

const pct = (n, total) => Math.round((n / total) * 1000) / 10;

/**
 * Checks whether a robot can actually perform a motion script: reach, joint limits, speed,
 * gravity torque, the table and self collision. Each problem says how many frames are affected,
 * when it first happens and how bad it is, so it can be fixed.
 *
 * options: payloadKg, reachTolM (default 0.015), floorZ (default 0, the table top).
 * Returns { verdict: 'pass'|'warn'|'fail', issues, stats }.
 */
export function checkScript(script, robot, { payloadKg = 0, reachTolM = 0.015, floorZ = 0 } = {}) {
  const frames = script.frames;
  const n = frames.length;
  const issues = [];
  const add = (code, severity, message, count, firstT, worst) => issues.push({ code, severity, message, frames: count, percent: pct(count, n), firstT, worst });

  const reachBad = frames.filter((f) => f.err > reachTolM);
  if (reachBad.length) {
    const worst = Math.max(...reachBad.map((f) => f.err));
    add('reach', reachBad.length / n > 0.05 ? 'fail' : 'warn', `The wrist cannot get to the target in ${pct(reachBad.length, n)}% of frames, up to ${(worst * 100).toFixed(1)} cm short. Try a smaller scale, centring the motion, or a longer arm.`, reachBad.length, reachBad[0].t, worst);
  }

  robot.joints.forEach((j, i) => {
    const [lo, hi] = j.limits;
    const pinned = frames.filter((f) => f.q[i] <= lo + 0.5 || f.q[i] >= hi - 0.5);
    if (pinned.length / n > 0.02) {
      add('limit', pinned.length / n > 0.2 && j.role === 'position' ? 'fail' : 'warn', `${j.name} sits at its limit (${lo} to ${hi} deg) in ${pct(pinned.length, n)}% of frames.`, pinned.length, pinned[0].t, i);
    }
  });

  let slow = 1;
  robot.joints.forEach((j, i) => {
    let count = 0;
    let first = null;
    let worst = 0;
    for (let s = 1; s < n; s += 1) {
      const dt = frames[s].t - frames[s - 1].t;
      if (dt <= 0) continue;
      const v = Math.abs(frames[s].q[i] - frames[s - 1].q[i]) / dt;
      const ratio = v / j.maxSpeedDegS;
      if (ratio > 1) {
        count += 1;
        first ??= frames[s].t;
        worst = Math.max(worst, v);
        slow = Math.max(slow, ratio);
      }
    }
    if (count) add('speed', count / n > 0.05 ? 'fail' : 'warn', `${j.name} would have to move up to ${Math.round(worst)} deg/s but the servo manages ${j.maxSpeedDegS}.`, count, first, worst);
  });
  if (slow > 1) {
    const hint = issues.find((x) => x.code === 'speed');
    if (hint) hint.message += ` Playing the script ${Math.ceil(slow * 100) / 100} times slower fixes it.`;
  }

  const peak = robot.joints.map(() => 0);
  const over = robot.joints.map(() => ({ count: 0, first: null }));
  const floorHits = { count: 0, first: null, worst: 0 };
  const selfHits = { count: 0, first: null };
  for (const f of frames) {
    const tau = gravityTorques(robot, f.q, payloadKg);
    tau.forEach((v, i) => {
      peak[i] = Math.max(peak[i], v);
      if (v > robot.joints[i].maxTorqueNm) {
        over[i].count += 1;
        over[i].first ??= f.t;
      }
    });
    const pts = fk(robot, f.q).points;
    const low = Math.min(...pts.map((p) => p[2]));
    if (low < floorZ - 0.002) {
      floorHits.count += 1;
      floorHits.first ??= f.t;
      floorHits.worst = Math.max(floorHits.worst, floorZ - low);
    }
    if (selfCollision(robot, f.q)) {
      selfHits.count += 1;
      selfHits.first ??= f.t;
    }
  }
  robot.joints.forEach((j, i) => {
    if (over[i].count) add('torque', 'fail', `${j.name} needs up to ${peak[i].toFixed(2)} Nm just to hold the pose${payloadKg ? ` with ${payloadKg} kg` : ''}, but the servo gives ${j.maxTorqueNm} Nm.`, over[i].count, over[i].first, peak[i]);
  });
  if (floorHits.count) add('floor', 'fail', `The arm goes ${(floorHits.worst * 100).toFixed(1)} cm below the table.`, floorHits.count, floorHits.first, floorHits.worst);
  if (selfHits.count) add('self', 'fail', 'The arm hits itself.', selfHits.count, selfHits.first, 0);

  const verdict = issues.some((x) => x.severity === 'fail') ? 'fail' : issues.length ? 'warn' : 'pass';
  return {
    verdict,
    issues,
    stats: {
      frames: n,
      durationS: script.durationS,
      maxReachErrM: Math.max(...frames.map((f) => f.err)),
      peakTorqueNm: Object.fromEntries(robot.joints.map((j, i) => [j.name, Math.round(peak[i] * 1000) / 1000])),
      slowdownNeeded: Math.ceil(slow * 100) / 100,
    },
  };
}
