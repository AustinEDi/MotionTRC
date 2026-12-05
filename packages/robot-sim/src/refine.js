import { SCRIPT_SCHEMA } from './retarget.js';
import { clamp, dot } from './math.js';

const r2 = (v) => Math.round(v * 100) / 100;
const r4 = (v) => Math.round(v * 1e4) / 1e4;
const note = (script, text) => ({ ...script, history: [...(script.history ?? []), text] });
const withTiming = (script, frames) => ({ ...script, frames, durationS: frames.length ? r4(frames[frames.length - 1].t - frames[0].t) : 0 });
const medianDt = (frames) => {
  const d = frames.slice(1).map((f, i) => f.t - frames[i].t).filter((x) => x > 0).sort((a, b) => a - b);
  return d.length ? d[Math.floor(d.length / 2)] : 1 / 30;
};
const lim = (robot, i, v) => clamp(v, robot.joints[i].limits[0], robot.joints[i].limits[1]);

/**
 * Zero-lag Gaussian smoothing of every joint (and the gripper) over about windowS seconds.
 * Removes tracking jitter without delaying the motion. Limits are kept.
 */
export function smoothScript(script, robot, { windowS = 0.2 } = {}) {
  if (!(windowS > 0)) throw new RangeError('windowS must be positive');
  const sigma = windowS / 2.5;
  const F = script.frames;
  const out = F.map((f, k) => {
    const q = f.q.map(() => 0);
    let g = 0;
    let gw = 0;
    let gripNull = false;
    let wsum = 0;
    for (let s = k; s >= 0 && f.t - F[s].t <= 3 * sigma; s -= 1) acc(s);
    for (let s = k + 1; s < F.length && F[s].t - f.t <= 3 * sigma; s += 1) acc(s);
    function acc(s) {
      const w = Math.exp(-0.5 * ((F[s].t - f.t) / sigma) ** 2);
      wsum += w;
      F[s].q.forEach((v, i) => { q[i] += w * v; });
      if (F[s].gripper === null || F[s].gripper === undefined) gripNull = true;
      else { g += w * F[s].gripper; gw += w; }
    }
    return { ...f, q: q.map((v, i) => r2(lim(robot, i, v / wsum))), gripper: gripNull || gw === 0 ? null : r2(g / gw) };
  });
  return note(withTiming(script, out), `smooth ${windowS}s`);
}

/**
 * Makes every joint obey its speed limit by limiting each step, forwards then backwards, so the
 * motion keeps its length but cuts corners where it was too fast. Use slowDown to keep accuracy.
 */
export function clampSpeed(script, robot, { margin = 0.95 } = {}) {
  const F = script.frames.map((f) => ({ ...f, q: [...f.q] }));
  const pass = (order) => {
    for (let n = 1; n < order.length; n += 1) {
      const a = F[order[n - 1]];
      const b = F[order[n]];
      const dt = Math.abs(b.t - a.t);
      b.q = b.q.map((v, i) => {
        const maxStep = robot.joints[i].maxSpeedDegS * margin * dt;
        return clamp(v, a.q[i] - maxStep, a.q[i] + maxStep);
      });
    }
  };
  pass(F.map((_, i) => i));
  pass(F.map((_, i) => F.length - 1 - i));
  F.forEach((f) => { f.q = f.q.map((v, i) => r2(lim(robot, i, v))); });
  return note({ ...script, frames: F }, 'clamp speed');
}

/** Keeps fromS <= t <= toS and restarts time at 0. */
export function trimScript(script, { fromS = -Infinity, toS = Infinity } = {}) {
  const kept = script.frames.filter((f) => f.t >= fromS && f.t <= toS);
  if (kept.length === 0) throw new RangeError('That time range holds no frames');
  const t0 = kept[0].t;
  return note(withTiming(script, kept.map((f) => ({ ...f, t: r4(f.t - t0) }))), `trim ${r2(fromS === -Infinity ? 0 : fromS)}-${toS === Infinity ? 'end' : r2(toS)}s`);
}

/** Linear resample to a steady frame rate. */
export function resampleScript(script, fps) {
  if (!(fps > 0)) throw new RangeError('fps must be positive');
  const F = script.frames;
  const t0 = F[0].t;
  const end = F[F.length - 1].t;
  const out = [];
  let j = 0;
  for (let n = 0; t0 + n / fps <= end + 1e-9; n += 1) {
    const t = t0 + n / fps;
    while (j < F.length - 2 && F[j + 1].t < t) j += 1;
    const a = F[j];
    const b = F[Math.min(j + 1, F.length - 1)];
    const u = b.t === a.t ? 0 : clamp((t - a.t) / (b.t - a.t), 0, 1);
    out.push({
      t: r4(t - t0),
      q: a.q.map((v, i) => r2(v + (b.q[i] - v) * u)),
      gripper: a.gripper === null || b.gripper === null ? (u < 0.5 ? a.gripper : b.gripper) : r2(a.gripper + (b.gripper - a.gripper) * u),
      err: r4(Math.max(a.err ?? 0, b.err ?? 0)),
    });
  }
  return { ...withTiming(script, out), fps };
}

const smoothstep = (u) => u * u * (3 - 2 * u);

/** Frames that glide from one pose to another over `seconds` (starts at t = 0, includes both ends). */
export function glide(from, to, seconds, fps = 30) {
  const n = Math.max(1, Math.round(seconds * fps));
  return Array.from({ length: n + 1 }, (_, k) => {
    const u = smoothstep(k / n);
    return {
      t: r4(k / fps),
      q: from.q.map((v, i) => r2(v + (to.q[i] - v) * u)),
      gripper: from.gripper === null || to.gripper === null ? (u < 0.5 ? from.gripper : to.gripper) : r2(from.gripper + (to.gripper - from.gripper) * u),
      err: 0,
    };
  });
}

/**
 * Joins scripts one after another. If the end of one is far from the start of the next, a smooth
 * transition is inserted that is slow enough for the servos. Returns one script.
 */
export function concatScripts(scripts, robot) {
  if (scripts.length === 0) throw new RangeError('Nothing to join');
  const fps = Math.round(1 / medianDt(scripts[0].frames));
  let frames = scripts[0].frames.map((f) => ({ ...f }));
  const names = [`${scripts[0].durationS}s`];
  for (const s of scripts.slice(1)) {
    if (s.joints.join() !== scripts[0].joints.join()) throw new RangeError('Scripts are for different robots');
    const last = frames[frames.length - 1];
    const first = s.frames[0];
    const need = Math.max(...robot.joints.map((j, i) => Math.abs(first.q[i] - last.q[i]) / (j.maxSpeedDegS * 0.5)));
    let t = last.t;
    if (need > 0.02) {
      const g = glide(last, first, Math.max(0.2, need), fps).slice(1);
      g.forEach((f) => frames.push({ ...f, t: r4(last.t + f.t) }));
      t = frames[frames.length - 1].t;
    }
    const base = t + 1 / fps;
    s.frames.forEach((f) => frames.push({ ...f, t: r4(base + f.t - first.t) }));
    names.push(`${s.durationS}s`);
  }
  frames = frames.map((f, i, a) => (i && f.t <= a[i - 1].t ? { ...f, t: r4(a[i - 1].t + 1e-4) } : f));
  return note(withTiming({ ...scripts[0], source: { ...scripts[0].source, joined: scripts.length } }, frames), `join ${names.join(' + ')}`);
}

export const loopScript = (script, robot, times) => {
  if (!Number.isInteger(times) || times < 2 || times > 50) throw new RangeError('times must be a whole number from 2 to 50');
  return concatScripts(Array.from({ length: times }, () => script), robot);
};

export const reverseScript = (script) => {
  const T = script.frames[script.frames.length - 1].t;
  const frames = [...script.frames].reverse().map((f) => ({ ...f, t: r4(T - f.t) }));
  return note(withTiming(script, frames), 'reverse');
};

/**
 * Left-right mirror: the same motion for a mirrored arm. Joints that turn about an axis lying in
 * the mirror plane (pan, roll) change sign, joints about the side axis (lift, elbow, flex) keep it.
 */
export function mirrorScript(script, robot) {
  const sign = robot.joints.map((j) => (dot([-j.axis[0], j.axis[1], -j.axis[2]], j.axis) >= 0 ? 1 : -1));
  const frames = script.frames.map((f) => ({ ...f, q: f.q.map((v, i) => r2(lim(robot, i, sign[i] * v))) }));
  return note({ ...script, frames, source: { ...script.source, side: script.source?.side === 'left' ? 'right' : script.source?.side === 'right' ? 'left' : script.source?.side } }, 'mirror');
}

export { SCRIPT_SCHEMA };
