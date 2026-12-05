import { HAND_POINTS, MOTION_FILE_SCHEMA, POSE_POINTS } from './schema.js';

const isNum = (v) => typeof v === 'number' && Number.isFinite(v);
const isPoint = (p) => p === null || (p && isNum(p.x) && isNum(p.y) && isNum(p.z) && isNum(p.v));

/**
 * Checks a motion file. Returns { ok, errors } with readable messages that name the frame.
 * Stops after 20 errors so a broken file does not flood the screen.
 */
export function validateMotionFile(file) {
  const errors = [];
  const err = (m) => {
    if (errors.length < 20) errors.push(m);
  };
  if (!file || typeof file !== 'object') return { ok: false, errors: ['The file is not an object'] };
  if (file.schema !== MOTION_FILE_SCHEMA) err(`schema must be "${MOTION_FILE_SCHEMA}", got "${file.schema}"`);
  if (typeof file.subject !== 'string' || !/^person_\d+$/.test(file.subject)) err('subject must look like "person_1"');
  if (!Array.isArray(file.regions) || file.regions.length === 0) err('regions must be a non-empty list');
  if (!file.units || file.units.length !== 'cm' || file.units.angle !== 'deg' || file.units.time !== 's') err('units must be cm, deg and s');
  if (!isNum(file.calibration?.scale) || file.calibration.scale <= 0) err('calibration.scale must be a positive number');
  if (!Array.isArray(file.frames) || file.frames.length === 0) {
    err('frames must be a non-empty list');
    return { ok: false, errors };
  }
  const hasRegion = (r) => file.regions?.includes?.(r);
  let prev = -Infinity;
  file.frames.forEach((f, n) => {
    const at = `frame ${n}`;
    if (!isNum(f.t)) return err(`${at}: t must be a number`);
    if (f.t <= prev) err(`${at}: t (${f.t}) must be greater than the previous frame (${prev})`);
    prev = f.t;
    if (!Array.isArray(f.image) || f.image.length !== POSE_POINTS) err(`${at}: image needs ${POSE_POINTS} points`);
    else if (!f.image.every(isPoint)) err(`${at}: image has a bad point`);
    if (f.world !== null && (!Array.isArray(f.world) || f.world.length !== POSE_POINTS || !f.world.every(isPoint))) err(`${at}: world must be null or ${POSE_POINTS} good points`);
    if (!f.angles || typeof f.angles !== 'object' || !Object.values(f.angles).every((v) => v === null || isNum(v))) err(`${at}: angles must map names to numbers or null`);
    if (f.hands !== undefined) {
      if (!hasRegion('hands')) err(`${at}: has hands but the file's regions do not include "hands"`);
      for (const side of ['left', 'right']) {
        const h = f.hands?.[side];
        if (h === undefined) err(`${at}: hands.${side} is missing`);
        else if (h !== null) {
          if (!Array.isArray(h.image) || h.image.length !== HAND_POINTS || !h.image.every(isPoint)) err(`${at}: hands.${side}.image needs ${HAND_POINTS} good points`);
          if (!Array.isArray(h.world) || h.world.length !== HAND_POINTS || !h.world.every(isPoint)) err(`${at}: hands.${side}.world needs ${HAND_POINTS} good points`);
          if (!h.angles || !Object.values(h.angles).every((v) => v === null || isNum(v))) err(`${at}: hands.${side}.angles is bad`);
        }
      }
    }
    if (f.face !== undefined && f.face !== null) {
      if (!hasRegion('face')) err(`${at}: has a face but the file's regions do not include "face"`);
      const bs = f.face.blendshapes;
      if (!bs || !Object.values(bs).every((v) => isNum(v) && v >= 0 && v <= 1)) err(`${at}: face.blendshapes must be numbers from 0 to 1`);
      if (f.face.head !== null && !(isNum(f.face.head?.yaw) && isNum(f.face.head?.pitch) && isNum(f.face.head?.roll))) err(`${at}: face.head needs yaw, pitch and roll`);
      if (!isNum(f.face.anchor?.x) || !isNum(f.face.anchor?.y)) err(`${at}: face.anchor needs x and y`);
    }
    if (f.objects !== undefined) {
      const okBox = (b) => b && isNum(b.x) && isNum(b.y) && isNum(b.w) && isNum(b.h);
      if (!Array.isArray(f.objects) || !f.objects.every((o) => typeof o.id === 'string' && typeof o.label === 'string' && okBox(o.box))) err(`${at}: objects need an id, a label and a box`);
    }
  });
  return { ok: errors.length === 0, errors };
}
