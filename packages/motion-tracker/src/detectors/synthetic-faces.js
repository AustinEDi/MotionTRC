import { syntheticPeople, syntheticPose } from './synthetic.js';
import { matrixFromHeadPose } from '../face.js';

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
        // A few mesh points around the nose; index 1 is the nose tip, as in the real face mesh.
        const image = [
          { x: n.x, y: n.y - 0.03, z: 0, v: 1 },
          { x: n.x, y: n.y, z: 0, v: 1 },
          { x: n.x - 0.02, y: n.y + 0.02, z: 0, v: 1 },
          { x: n.x + 0.02, y: n.y + 0.02, z: 0, v: 1 },
        ];
        return { image, blendshapes: state.blendshapes, matrix: matrixFromHeadPose(state.head) };
      });
      frame += 1;
      const shift = frame % out.length;
      return [...out.slice(shift), ...out.slice(0, shift)];
    },
  };
}
