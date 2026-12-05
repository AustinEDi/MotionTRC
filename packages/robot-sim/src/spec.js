import { normalize, norm } from './math.js';

export const ROBOT_SCHEMA = 'robot-spec/1';
export const ROLES = Object.freeze(['position', 'wrist_flex', 'wrist_roll']);

/**
 * A serial arm. Each joint rotates about `axis` (in its parent's frame) after moving by `origin`
 * (metres) from the previous joint. At all joint angles = 0 the arm stands straight up.
 *
 * links[i] is the link that follows joints[i] (mass kg, centre of mass as a fraction of the way
 * to the next joint, radius m for collision). `tool` is the tip offset in the last joint's frame.
 * `anchor` is the shoulder point (base frame) that the human shoulder is mapped onto.
 * `comfort` is a base-frame point that is easy to reach, used to centre a motion.
 * `home` (optional, degrees per joint) is the ready pose, away from the straight-up singularity.
 */
export const PRESETS = Object.freeze({
  'so-arm-like': {
    schema: ROBOT_SCHEMA,
    name: 'so-arm-like',
    description: '5-axis hobby arm with a gripper, SO-ARM101 class: about 0.35 m reach, serial-bus servos.',
    joints: [
      { name: 'shoulder_pan', origin: [0, 0, 0.05], axis: [0, 0, 1], limits: [-110, 110], maxSpeedDegS: 180, maxTorqueNm: 2.9, role: 'position' },
      { name: 'shoulder_lift', origin: [0, 0, 0.045], axis: [0, 1, 0], limits: [-100, 100], maxSpeedDegS: 180, maxTorqueNm: 2.9, role: 'position' },
      { name: 'elbow_flex', origin: [0, 0, 0.116], axis: [0, 1, 0], limits: [-120, 120], maxSpeedDegS: 180, maxTorqueNm: 2.9, role: 'position' },
      { name: 'wrist_flex', origin: [0, 0, 0.135], axis: [0, 1, 0], limits: [-100, 100], maxSpeedDegS: 200, maxTorqueNm: 1.5, role: 'wrist_flex' },
      { name: 'wrist_roll', origin: [0, 0, 0.06], axis: [0, 0, 1], limits: [-160, 160], maxSpeedDegS: 200, maxTorqueNm: 1.0, role: 'wrist_roll' },
    ],
    links: [
      { massKg: 0.15, com: 0.5, radius: 0.03 },
      { massKg: 0.04, com: 0.5, radius: 0.025 },
      { massKg: 0.18, com: 0.5, radius: 0.02 },
      { massKg: 0.15, com: 0.5, radius: 0.02 },
      { massKg: 0.08, com: 0.5, radius: 0.02 },
    ],
    tool: [0, 0, 0.09],
    gripper: { name: 'gripper', limits: [0, 100], unit: 'percent open' },
    anchor: [0, 0, 0.095],
    comfort: [0.17, 0, 0.17],
    home: [0, 40, 60, 0, 0],
  },
  'arm-3dof': {
    schema: ROBOT_SCHEMA,
    name: 'arm-3dof',
    description: 'Simple 3-axis arm: pan, shoulder, elbow. About 0.3 m reach. Good for a first build.',
    joints: [
      { name: 'base_pan', origin: [0, 0, 0.05], axis: [0, 0, 1], limits: [-120, 120], maxSpeedDegS: 150, maxTorqueNm: 1.5, role: 'position' },
      { name: 'shoulder', origin: [0, 0, 0.04], axis: [0, 1, 0], limits: [-100, 100], maxSpeedDegS: 150, maxTorqueNm: 1.5, role: 'position' },
      { name: 'elbow', origin: [0, 0, 0.15], axis: [0, 1, 0], limits: [-120, 120], maxSpeedDegS: 150, maxTorqueNm: 1.0, role: 'position' },
    ],
    links: [
      { massKg: 0.12, com: 0.5, radius: 0.03 },
      { massKg: 0.04, com: 0.5, radius: 0.025 },
      { massKg: 0.1, com: 0.5, radius: 0.02 },
    ],
    tool: [0, 0, 0.15],
    gripper: null,
    anchor: [0, 0, 0.09],
    comfort: [0.15, 0, 0.12],
    home: [0, 40, 60],
  },
});

export const presetNames = () => Object.keys(PRESETS);

export function getPreset(name) {
  if (!Object.hasOwn(PRESETS, name)) throw new RangeError(`Unknown robot "${name}". Known: ${presetNames().join(', ')}`);
  return structuredClone(PRESETS[name]);
}

const vec3 = (v) => Array.isArray(v) && v.length === 3 && v.every(Number.isFinite);

/** Checks a robot spec. Returns { ok, errors }. Axes are normalised by `normalizeRobot`. */
export function validateRobot(r) {
  const errors = [];
  if (!r || r.schema !== ROBOT_SCHEMA) return { ok: false, errors: [`schema must be "${ROBOT_SCHEMA}"`] };
  if (!Array.isArray(r.joints) || r.joints.length === 0) return { ok: false, errors: ['joints must be a non-empty list'] };
  if (!Array.isArray(r.links) || r.links.length !== r.joints.length) errors.push('links must have one entry per joint');
  const names = new Set();
  let sawWrist = false;
  let positions = 0;
  r.joints.forEach((j, i) => {
    const at = `joint ${i} (${j?.name})`;
    if (!j?.name || names.has(j.name)) errors.push(`${at}: name missing or repeated`);
    names.add(j?.name);
    if (!vec3(j?.origin)) errors.push(`${at}: origin must be 3 numbers`);
    if (!vec3(j?.axis) || norm(j.axis) === 0) errors.push(`${at}: axis must be a non-zero vector`);
    if (!Array.isArray(j?.limits) || j.limits.length !== 2 || !(j.limits[0] < j.limits[1])) errors.push(`${at}: limits must be [min, max] in degrees with min < max`);
    if (!(j?.maxSpeedDegS > 0)) errors.push(`${at}: maxSpeedDegS must be positive`);
    if (!(j?.maxTorqueNm > 0)) errors.push(`${at}: maxTorqueNm must be positive`);
    if (!ROLES.includes(j?.role)) errors.push(`${at}: role must be one of ${ROLES.join(', ')}`);
    if (j?.role === 'position') {
      positions += 1;
      if (sawWrist) errors.push(`${at}: position joints must come before wrist joints`);
    } else sawWrist = true;
  });
  if (positions < 2) errors.push('at least 2 joints must have role "position"');
  r.links?.forEach((l, i) => {
    if (!(l?.massKg >= 0) || !(l?.com >= 0 && l.com <= 1) || !(l?.radius >= 0)) errors.push(`link ${i}: massKg >= 0, com 0..1 and radius >= 0 are required`);
  });
  if (!vec3(r.tool)) errors.push('tool must be 3 numbers');
  if (!vec3(r.anchor)) errors.push('anchor must be 3 numbers');
  if (!vec3(r.comfort)) errors.push('comfort must be 3 numbers');
  if (r.home !== undefined && (!Array.isArray(r.home) || r.home.length !== r.joints.length || r.home.some((v, i) => !(v >= r.joints[i].limits[0] && v <= r.joints[i].limits[1])))) errors.push('home must give one angle per joint, inside the limits');
  return { ok: errors.length === 0, errors };
}

/** A validated copy with unit axes. Throws a readable error if the spec is bad. */
export function normalizeRobot(r) {
  const { ok, errors } = validateRobot(r);
  if (!ok) throw new RangeError(`Not a valid robot-spec/1:\n${errors.join('\n')}`);
  const c = structuredClone(r);
  for (const j of c.joints) j.axis = normalize(j.axis);
  return c;
}
