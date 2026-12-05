export const FRAME_SCHEMA = 'motion-frame/1';
export const UNITS = Object.freeze({ length: 'cm', angle: 'deg', time: 's' });

const round = (v, d) => {
  const k = 10 ** d;
  return Math.round(v * k) / k;
};

const roundPoint = (p, d) => (p ? { x: round(p.x, d), y: round(p.y, d), z: round(p.z, d), v: round(p.v ?? 1, 2) } : null);

/**
 * One tracked person in a frame.
 * image: normalised 0..1 landmarks. world: landmarks in cm. angles: degrees or null.
 * face (optional): null or a face from the face detector.
 * visible (optional): a boolean per pose landmark, true when it is really in view. parts: regions in view.
 * hands (optional): { left, right } from the hand detector, each a hand or null.
 */
export function buildSubject({ id, image, world, angles, hands, face, visible, parts }) {
  const subject = {
    id,
    image: image.map((p) => roundPoint(p, 4)),
    world: world ? world.map((p) => roundPoint(p, 2)) : null,
    angles: Object.fromEntries(Object.entries(angles).map(([k, v]) => [k, v === null ? null : round(v, 1)])),
  };
  if (visible) subject.visible = visible.map(Boolean);
  if (parts) subject.parts = [...parts];
  if (face !== undefined) subject.face = buildFace(face);
  if (hands) subject.hands = { left: buildHand(hands.left), right: buildHand(hands.right) };
  return subject;
}

/**
 * One face: blendshapes (0..1, 3 dp), head pose in degrees, the nose anchor in image space, and
 * the full mesh only when the tracker was asked for it.
 */
function buildFace(f) {
  if (!f) return null;
  const out = {
    blendshapes: Object.fromEntries(Object.entries(f.blendshapes).map(([k, v]) => [k, round(v, 3)])),
    head: f.head ? { yaw: round(f.head.yaw, 1), pitch: round(f.head.pitch, 1), roll: round(f.head.roll, 1) } : null,
    anchor: { x: round(f.anchor.x, 4), y: round(f.anchor.y, 4) },
  };
  if (f.landmarks) out.landmarks = f.landmarks.map((p) => roundPoint(p, 4));
  return out;
}

/** One hand: 21 landmarks in image (0..1) and world (cm) space plus finger angles. */
function buildHand(h) {
  if (!h) return null;
  return {
    image: h.image.map((p) => roundPoint(p, 4)),
    world: h.world.map((p) => roundPoint(p, 2)),
    angles: Object.fromEntries(Object.entries(h.angles).map(([k, v]) => [k, v === null ? null : round(v, 1)])),
  };
}

/** The versioned frame every consumer of the tracker API receives. */
export function buildFrame({ index, t, regions, subjects, selected = null, objects }) {
  const frame = { schema: FRAME_SCHEMA, index, t: round(t, 4), units: UNITS, regions: [...regions], selected, subjects };
  if (objects) frame.objects = objects.map(buildObject);
  return frame;
}

/** One tracked object: anonymous id, class label, score and a 0..1 box with a top-left origin. */
function buildObject(o) {
  return {
    id: o.id,
    label: o.label,
    score: round(o.score, 3),
    box: { x: round(o.box.x, 4), y: round(o.box.y, 4), w: round(o.box.w, 4), h: round(o.box.h, 4) },
    heldBy: o.heldBy ? { subject: o.heldBy.subject, hand: o.heldBy.hand } : null,
  };
}
