import { SCRIPT_SCHEMA } from './retarget.js';
import { fk, homePose, positionJointIndices, solveIK, solveIKMulti, wristIndex } from './kinematics.js';
import { add, clamp, mul, sub } from './math.js';
import { glide } from './refine.js';

const r2 = (v) => Math.round(v * 100) / 100;
const r4 = (v) => Math.round(v * 1e4) / 1e4;
const smooth = (u) => u * u * (3 - 2 * u);

function need(step, key, ok, what) {
  if (!ok(step[key])) throw new RangeError(`Step "${step.do}": ${key} ${what}`);
}

export const STEP_KINDS = Object.freeze(['home', 'wait', 'set', 'gripper', 'moveTo', 'wave']);

/**
 * Builds a motion script from a short list of steps, so movements can be added without a camera:
 *   { do: 'home', seconds }                      go to the mid-range pose
 *   { do: 'wait', seconds }
 *   { do: 'set', joint: 'elbow_flex', to: 40, seconds }
 *   { do: 'gripper', to: 0..100, seconds }
 *   { do: 'moveTo', target: [x, y, z], seconds } wrist moves in a straight line (metres, base frame)
 *   { do: 'wave', cycles, amplitude, joint? }    swings one joint back and forth
 * Starts at `start` ({ q, gripper }) or the home pose. Joint limits are always kept.
 */
export function buildProgram(robot, steps, { fps = 30, start } = {}) {
  if (!Array.isArray(steps) || steps.length === 0) throw new RangeError('A program needs at least one step');
  let cur = start ? { q: [...start.q], gripper: start.gripper ?? null } : { q: homePose(robot), gripper: robot.gripper ? 100 : null };
  const frames = [{ t: 0, q: cur.q.map(r2), gripper: cur.gripper, err: 0 }];
  let t = 0;
  const push = (list) => {
    list.slice(1).forEach((f) => frames.push({ ...f, t: r4(t + f.t) }));
    t = frames[frames.length - 1].t;
    cur = { q: [...frames[frames.length - 1].q], gripper: frames[frames.length - 1].gripper };
  };
  const hold = (seconds) => push(glide(cur, cur, seconds, fps));

  steps.forEach((step, n) => {
    if (!step || !STEP_KINDS.includes(step.do)) throw new RangeError(`Step ${n + 1}: unknown "do" (use ${STEP_KINDS.join(', ')})`);
    const sec = step.seconds ?? (step.do === 'wave' ? undefined : 1);
    if (step.do !== 'wave') need({ ...step, seconds: sec }, 'seconds', (v) => v > 0 && v <= 60, 'must be between 0 and 60');
    if (step.do === 'home') push(glide(cur, { q: homePose(robot), gripper: cur.gripper }, sec, fps));
    else if (step.do === 'wait') hold(sec);
    else if (step.do === 'set') {
      const i = robot.joints.findIndex((j) => j.name === step.joint);
      if (i < 0) throw new RangeError(`Step ${n + 1}: no joint named "${step.joint}" (have ${robot.joints.map((j) => j.name).join(', ')})`);
      need(step, 'to', Number.isFinite, 'must be a number of degrees');
      const q = [...cur.q];
      q[i] = clamp(step.to, robot.joints[i].limits[0], robot.joints[i].limits[1]);
      push(glide(cur, { q, gripper: cur.gripper }, sec, fps));
    } else if (step.do === 'gripper') {
      if (!robot.gripper) throw new RangeError(`Step ${n + 1}: ${robot.name} has no gripper`);
      need(step, 'to', (v) => v >= 0 && v <= 100, 'must be 0 (closed) to 100 (open)');
      push(glide(cur, { q: cur.q, gripper: step.to }, sec, fps));
    } else if (step.do === 'moveTo') {
      need(step, 'target', (v) => Array.isArray(v) && v.length === 3 && v.every(Number.isFinite), 'must be [x, y, z] in metres');
      const wi = wristIndex(robot);
      const f0 = fk(robot, cur.q);
      const p0 = wi >= 0 ? f0.joints[wi].pos : f0.tip;
      const count = Math.max(1, Math.round(sec * fps));
      let q = cur.q;
      const list = [{ t: 0, q: cur.q.map(r2), gripper: cur.gripper, err: 0 }];
      for (let k = 1; k <= count; k += 1) {
        const p = add(p0, mul(sub(step.target, p0), smooth(k / count)));
        let sol = solveIK(robot, p, q);
        if (sol.err > 0.002) {
          const alt = solveIKMulti(robot, p, q); // only when the smooth path fails
          if (alt.err < sol.err) sol = alt;
        }
        q = sol.q;
        list.push({ t: r4(k / fps), q: q.map(r2), gripper: cur.gripper, err: r4(sol.err) });
      }
      push(list);
    } else if (step.do === 'wave') {
      const cycles = step.cycles ?? 3;
      const per = step.secondsPerCycle ?? 1;
      need({ ...step, cycles }, 'cycles', (v) => Number.isInteger(v) && v >= 1 && v <= 20, 'must be a whole number from 1 to 20');
      const pos = positionJointIndices(robot);
      const i = step.joint ? robot.joints.findIndex((j) => j.name === step.joint) : robot.joints.length > pos.length ? robot.joints.length - 1 : pos[0];
      if (i < 0) throw new RangeError(`Step ${n + 1}: no joint named "${step.joint}"`);
      // Default swing is as wide as the servo can do comfortably (80% of its top speed), at most 25 degrees.
      const amp = step.amplitude ?? Math.min(25, (0.8 * robot.joints[i].maxSpeedDegS * per) / (2 * Math.PI));
      const centre = cur.q[i];
      const total = cycles * per;
      const count = Math.max(2, Math.round(total * fps));
      const list = Array.from({ length: count + 1 }, (_, k) => {
        const q = [...cur.q];
        const env = Math.min(1, (k / count) * 6, ((count - k) / count) * 6);
        q[i] = clamp(centre + amp * env * Math.sin((2 * Math.PI * k) / fps / per), robot.joints[i].limits[0], robot.joints[i].limits[1]);
        return { t: r4(k / fps), q: q.map(r2), gripper: cur.gripper, err: 0 };
      });
      push(list);
    }
  });
  return {
    schema: SCRIPT_SCHEMA,
    robot: robot.name,
    source: { program: steps.map((s) => s.do) },
    joints: robot.joints.map((j) => j.name),
    gripper: robot.gripper ? robot.gripper.name : null,
    units: { angle: 'deg', time: 's', gripper: robot.gripper?.unit ?? null },
    durationS: r4(frames[frames.length - 1].t),
    frames,
  };
}
