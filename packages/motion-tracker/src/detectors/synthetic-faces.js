import { syntheticPeople, syntheticPose } from './synthetic.js';
import { matrixFromHeadPose } from '../face.js';
import { FACE_MESH_POINTS, FACE_PARTS } from '../face-mesh.js';

/** The simulated expression and head pose at time t (seconds) for person k. */
export function syntheticFaceState(t, k = 0) {
  const s = (f, p = 0) => 0.5 + 0.5 * Math.sin(f * t + p + k);
  const blink = Math.max(0, Math.sin(2.2 * t + k * 1.1) ** 12);
  return {
    blendshapes: {
      jawOpen: s(1.6),
      eyeBlinkLeft: blink,
      eyeBlinkRight: blink,
      mouthSmileLeft: s(0.9, 1),
      mouthSmileRight: s(0.9, 1),
      browInnerUp: s(1.2, 2),
    },
    head: { yaw: 30 * Math.sin(0.8 * t + k), pitch: 12 * Math.sin(1.1 * t + k), roll: 8 * Math.sin(0.6 * t + 2 * k) },
  };
}

/**
 * A simple 478-point face drawn from a few numbers, so the face overlay can be tried with no camera.
 * cx, cy: face centre. w: face width (image fraction). Uses the same indices as the real mesh for the
 * outline, eyes, brows, lips and irises; the other points are scattered inside the face.
 */
export function syntheticFaceMesh(cx, cy, w, state) {
  const rx = w / 2;
  const ry = w * 0.62;
  const yaw = (state.head.yaw * Math.PI) / 180;
  const pitch = (state.head.pitch * Math.PI) / 180;
  const sx = Math.cos(yaw);
  const pt = (u, v) => ({ x: cx + (u * sx + Math.sin(yaw) * 0.35) * rx, y: cy + (v + Math.sin(pitch) * 0.25) * ry, z: 0, v: 1 });
  const mesh = Array.from({ length: FACE_MESH_POINTS }, (_, i) => {
    const a = i * 2.39996;
    const r = Math.sqrt((i + 0.5) / FACE_MESH_POINTS) * 0.9;
    return pt(r * Math.cos(a), r * Math.sin(a));
  });
  const ring = (idx, f) => idx.forEach((k, i) => { const a = (i / idx.length) * Math.PI * 2; const [u, v] = f(a); mesh[k] = pt(u, v); });
  const b = state.blendshapes;
  const open = 1 - Math.max(b.eyeBlinkLeft, b.eyeBlinkRight);
  ring(FACE_PARTS.oval, (a) => [Math.cos(a - Math.PI / 2), Math.sin(a - Math.PI / 2)]);
  const eye = (idx, ex) => ring(idx, (a) => [ex + 0.2 * Math.cos(a), -0.2 + 0.07 * open * Math.sin(a)]);
  eye(FACE_PARTS.leftEye, 0.4);
  eye(FACE_PARTS.rightEye, -0.4);
  const iris = (idx, ex) => ring(idx, (a) => [ex + 0.05 * Math.cos(a), -0.2 + 0.05 * open * Math.sin(a)]);
  iris(FACE_PARTS.leftIris, 0.4);
  iris(FACE_PARTS.rightIris, -0.4);
  mesh[468] = pt(-0.4, -0.2);
  mesh[473] = pt(0.4, -0.2);
  const brow = (idx, ex, dy) => idx.forEach((k, i) => { const u = ex + (i / (idx.length - 1) - 0.5) * 0.4; mesh[k] = pt(u, -0.42 - b.browInnerUp * 0.08 + dy - 0.05 * Math.sin((i / (idx.length - 1)) * Math.PI)); });
  brow(FACE_PARTS.leftBrowUpper, 0.4, -0.03);
  brow(FACE_PARTS.leftBrowLower, 0.4, 0.03);
  brow(FACE_PARTS.rightBrowUpper, -0.4, -0.03);
  brow(FACE_PARTS.rightBrowLower, -0.4, 0.03);
  FACE_PARTS.noseBridge.forEach((k, i) => { mesh[k] = pt(0, -0.25 + i * 0.1); });
  const smile = (b.mouthSmileLeft + b.mouthSmileRight) / 2;
  ring(FACE_PARTS.lipsOuter, (a) => [(0.28 + 0.08 * smile) * Math.cos(a), 0.5 + (0.05 + 0.2 * b.jawOpen) * Math.sin(a) - 0.04 * smile * Math.cos(a) ** 2]);
  ring(FACE_PARTS.lipsInner, (a) => [0.2 * Math.cos(a), 0.5 + 0.2 * b.jawOpen * Math.sin(a)]);
  mesh[1] = pt(0, 0.12);
  return mesh;
}

/**
 * Faces that follow the simulated people's noses, so the face layer and face-to-person
 * matching can be tried with no camera. Faces come back in a different order every frame.
 */
export function createSyntheticFaceDetector({ people = 1 } = {}) {
  let frame = 0;
  return {
    name: 'synthetic-faces',
    models: ['face'],
    detect(_input, tsMs) {
      const t = tsMs / 1000;
      const list = people === 1 ? [syntheticPose(t)] : syntheticPeople(t, people);
      const out = list.map((p, k) => {
        const n = p.image[0];
        const state = syntheticFaceState(t + (people === 1 ? 0 : k * 0.9), k);
        const ears = p.image[7] && p.image[8] ? Math.hypot(p.image[7].x - p.image[8].x, p.image[7].y - p.image[8].y) : 0;
        const image = syntheticFaceMesh(n.x, n.y - 0.01, Math.max(0.1, ears * 1.6), state);
        image[1] = { x: n.x, y: n.y, z: 0, v: 1 }; // index 1 is the nose tip, as in the real face mesh
        return { image, blendshapes: state.blendshapes, matrix: matrixFromHeadPose(state.head) };
      });
      frame += 1;
      const shift = frame % out.length;
      return [...out.slice(shift), ...out.slice(0, shift)];
    },
  };
}
