import { FORMAT_VERSION, DEFAULT_UNITS, MOTION_FILE_SCHEMA } from './schema.js';

const round = (v, d) => {
  const k = 10 ** d;
  return Math.round(v * k) / k;
};

/** Ids of every person who appears in the frames, in numeric order. */
export function subjectIdsIn(frames) {
  const ids = new Set();
  for (const f of frames) for (const s of f.subjects ?? []) ids.add(s.id);
  return [...ids].sort((a, b) => Number(a.slice(7)) - Number(b.slice(7)));
}

/**
 * Builds a motion file for ONE person from motion-frame/1 frames (tracker.stopRecording()).
 * Frames where that person is out of view are skipped. Time is shifted so the file starts at 0. If the frames hold several people the
 * subject must be named, so a file never mixes people by accident.
 *
 * Options: subject, regions (default: the frames' own), calibration { scale, source },
 * createdWith, meta (free-form object kept as given, no personal data please).
 */
export function fromFrames(frames, { subject, regions, calibration, createdWith, meta } = {}) {
  if (!Array.isArray(frames) || frames.length === 0) throw new RangeError('fromFrames needs at least one frame');
  const ids = subjectIdsIn(frames);
  const id = subject ?? (ids.length === 1 ? ids[0] : null);
  if (!id) throw new RangeError(`Frames hold ${ids.length === 0 ? 'nobody' : `several people (${ids.join(', ')})`}: name the subject`);
  if (!ids.includes(id)) throw new RangeError(`${id} does not appear in these frames (found: ${ids.join(', ') || 'nobody'})`);
  const out = [];
  for (const f of frames) {
    const s = (f.subjects ?? []).find((x) => x.id === id);
    if (!s) continue;
    const frame = { t: f.t, image: s.image, world: s.world, angles: s.angles };
    if (s.hands !== undefined) frame.hands = s.hands;
    if (s.face !== undefined) frame.face = s.face && s.face.landmarks ? Object.fromEntries(Object.entries(s.face).filter(([k]) => k !== 'landmarks')) : s.face;
    if (f.objects !== undefined) frame.objects = f.objects; // anonymous things seen in the frame
    out.push(frame);
  }
  const t0 = out[0].t;
  for (const f of out) f.t = round(f.t - t0, 4); // every file starts at t = 0
  const dur = out[out.length - 1].t;
  const file = {
    schema: MOTION_FILE_SCHEMA,
    createdWith: createdWith ?? `motion-format/${FORMAT_VERSION}`,
    units: { ...(frames[0].units ?? DEFAULT_UNITS) },
    subject: id,
    regions: [...(regions ?? frames[0].regions)],
    calibration: calibration ? { scale: calibration.scale, source: calibration.source ?? null } : { scale: 100, source: 'default' },
    durationS: round(dur, 3),
    fps: out.length > 1 && dur > 0 ? round((out.length - 1) / dur, 2) : null,
    frames: out,
  };
  if (meta !== undefined) file.meta = meta;
  return file;
}

/** Makes a motion-file/1 from the draft motion-file/0 that older versions exported. */
export function migrate(file) {
  if (file?.schema === MOTION_FILE_SCHEMA) return file;
  if (file?.schema !== 'motion-file/0') throw new RangeError(`Cannot migrate schema "${file?.schema}"`);
  const out = fromFrames(file.frames, {
    subject: file.subject ?? undefined,
    regions: file.regions,
    calibration: file.calibration,
    createdWith: `${file.createdWith ?? 'unknown'} (migrated by motion-format/${FORMAT_VERSION})`,
  });
  return out;
}
