import { LEGACY_SCHEMAS, MOTION_FILE_SCHEMA } from './schema.js';
import { migrate } from './create.js';
import { validateMotionFile } from './validate.js';

/** JSON text for a motion file. Throws if the file is not valid, so bad files are never written. */
export function serialize(file, { pretty = false } = {}) {
  const { ok, errors } = validateMotionFile(file);
  if (!ok) throw new Error(`Not a valid motion file:\n${errors.join('\n')}`);
  return JSON.stringify(file, null, pretty ? 2 : 0);
}

/** Reads JSON text, upgrades older drafts and validates. Throws one readable error on failure. */
export function parse(text) {
  let data;
  try {
    data = JSON.parse(text);
  } catch (e) {
    throw new Error(`Not valid JSON: ${e.message}`);
  }
  if (LEGACY_SCHEMAS.includes(data?.schema)) data = migrate(data);
  if (data?.schema !== MOTION_FILE_SCHEMA) throw new Error(`Unknown file type "${data?.schema}". Expected ${MOTION_FILE_SCHEMA}.`);
  const { ok, errors } = validateMotionFile(data);
  if (!ok) throw new Error(`Not a valid motion file:\n${errors.join('\n')}`);
  return data;
}
