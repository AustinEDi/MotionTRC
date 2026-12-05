import { syntheticPeople, syntheticPose } from './synthetic.js';

/**
 * A few objects to try the object layer with no camera: a bottle and a laptop that stay put, a
 * cup that is held in the first person's right hand, a ball that rolls along the floor, and a
 * chair that flickers in and out of view. Order changes every frame, as a real detector's does.
 */
export function createSyntheticObjectDetector({ people = 1 } = {}) {
  let frame = 0;
  return {
    name: 'synthetic-objects',
    models: ['objects'],
    detect(_input, tsMs) {
      const t = tsMs / 1000;
      const first = people === 1 ? syntheticPose(t) : syntheticPeople(t, people)[0];
      const wrist = first.image[16];
      const jitter = (k) => 0.004 * Math.sin(7 * t + k);
      const out = [
        { label: 'bottle', score: 0.82, box: { x: 0.08 + jitter(1), y: 0.55, w: 0.06, h: 0.16 } },
        { label: 'laptop', score: 0.9, box: { x: 0.74 + jitter(2), y: 0.62, w: 0.2, h: 0.14 } },
        { label: 'cup', score: 0.77, box: { x: wrist.x - 0.03 + jitter(3), y: wrist.y - 0.04, w: 0.06, h: 0.08 } },
        { label: 'sports ball', score: 0.7, box: { x: 0.2 + 0.5 * (0.5 + 0.5 * Math.sin(0.7 * t)), y: 0.84, w: 0.05, h: 0.06 } },
      ];
      if (Math.sin(0.9 * t) > 0) out.push({ label: 'chair', score: 0.66, box: { x: 0.42 + jitter(4), y: 0.5, w: 0.14, h: 0.3 } });
      frame += 1;
      const shift = frame % out.length;
      return [...out.slice(shift), ...out.slice(0, shift)];
    },
  };
}
