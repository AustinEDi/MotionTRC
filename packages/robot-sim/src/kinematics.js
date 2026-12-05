import { IDENTITY, add, clamp, cross, deg, dot, matMul, matVec, mul, norm, rad, rotAxis, solve3, sub } from './math.js';

/**
 * Forward kinematics. q is in degrees, one per joint. Returns joint positions and world axes,
 * the tip, link centres of mass and segment end points, all in the base frame (metres, z up).
 */
export function fk(robot, q) {
  let R = IDENTITY;
  let p = [0, 0, 0];
  const joints = [];
  robot.joints.forEach((j, i) => {
    p = add(p, matVec(R, j.origin));
    const axis = matVec(R, j.axis);
    joints.push({ pos: p, axis });
    R = matMul(R, rotAxis(j.axis, q[i] ?? 0));
  });
  const tip = add(p, matVec(R, robot.tool));
  const points = [[0, 0, 0], ...joints.map((j) => j.pos), tip];
  const coms = robot.links.map((l, i) => add(points[i + 1], mul(sub(points[i + 2], points[i + 1]), l.com)));
  return { joints, tip, coms, points, R };
}

export const positionJointIndices = (robot) => robot.joints.map((j, i) => (j.role === 'position' ? i : -1)).filter((i) => i >= 0);
export const wristIndex = (robot) => robot.joints.findIndex((j) => j.role !== 'position');

/** The point that follows the human wrist: the first wrist joint, or the tip if there is none. */
export function wristPoint(robot, q) {
  const f = fk(robot, q);
  const w = wristIndex(robot);
  return w >= 0 ? f.joints[w].pos : f.tip;
}

export const homePose = (robot) => robot.home ? [...robot.home] : robot.joints.map((j) => clamp((j.limits[0] + j.limits[1]) / 2, j.limits[0], j.limits[1]));

/** Shoulder to wrist length with the arm straight (all angles zero). */
export const reachOf = (robot) => norm(sub(wristPoint(robot, robot.joints.map(() => 0)), robot.anchor));

/**
 * Damped least squares inverse kinematics for the wrist point using the "position" joints.
 * Other joints keep their values in q0. Joint limits are always respected.
 * Returns { q, err, iters } with err in metres.
 */
export function solveIK(robot, target, q0, { iterations = 80, tolerance = 5e-4, damping = 0.03, maxStepRad = 0.35 } = {}) {
  const idx = positionJointIndices(robot);
  const q = [...q0];
  let err = Infinity;
  let it = 0;
  for (; it < iterations; it += 1) {
    const f = fk(robot, q);
    const ref = wristIndex(robot) >= 0 ? f.joints[wristIndex(robot)].pos : f.tip;
    const e = sub(target, ref);
    err = norm(e);
    if (err < tolerance) break;
    // Jacobian columns: axis x (ref - joint position). JJt = sum of outer products.
    const cols = idx.map((k) => cross(f.joints[k].axis, sub(ref, f.joints[k].pos)));
    const A = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
    for (const c of cols) for (let r = 0; r < 3; r += 1) for (let s = 0; s < 3; s += 1) A[r][s] += c[r] * c[s];
    for (let r = 0; r < 3; r += 1) A[r][r] += damping * damping;
    const y = solve3(A, e);
    if (!y) break;
    let moved = 0;
    idx.forEach((k, n) => {
      const step = clamp(dot(cols[n], y), -maxStepRad, maxStepRad);
      const next = clamp(q[k] + deg(step), robot.joints[k].limits[0], robot.joints[k].limits[1]);
      moved += Math.abs(next - q[k]);
      q[k] = next;
    });
    if (moved < 1e-7) break;
  }
  const f = fk(robot, q);
  const ref = wristIndex(robot) >= 0 ? f.joints[wristIndex(robot)].pos : f.tip;
  return { q, err: norm(sub(target, ref)), iters: it };
}

/** Several starting poses, returns the best solution. Used for the first frame of a motion. */
export function solveIKMulti(robot, target, q0, options) {
  const idx = positionJointIndices(robot);
  const seeds = [q0];
  const pan = Math.atan2(target[1] - robot.anchor[1], target[0] - robot.anchor[0]);
  for (const lift of [-60, -20, 20, 60]) {
    for (const elbow of [-90, 90]) {
      const s = [...q0];
      s[idx[0]] = clamp(deg(pan), ...robot.joints[idx[0]].limits);
      if (idx[1] !== undefined) s[idx[1]] = clamp(lift, ...robot.joints[idx[1]].limits);
      if (idx[2] !== undefined) s[idx[2]] = clamp(elbow, ...robot.joints[idx[2]].limits);
      seeds.push(s);
    }
  }
  let best = null;
  for (const s of seeds) {
    const r = solveIK(robot, target, s, options);
    if (!best || r.err < best.err) best = r;
    if (best.err < (options?.tolerance ?? 5e-4)) break;
  }
  return best;
}

export { rad };
