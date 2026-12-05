const SIDES = Object.freeze({ right: [12, 14, 16], left: [11, 13, 15] });

/**
 * Scales detector world landmarks (metres, hip-centred) to centimetres.
 * The default is a plain metres-to-cm conversion. `fromArm` corrects the scale from
 * the person's real arm lengths, which fixes the scale error of single-camera video.
 */
export class Calibration {
  constructor() {
    this.scale = 100;
    this.source = 'default';
  }

  fromArm(world, upperArmCm, forearmCm, side = 'right') {
    const idx = SIDES[side];
    if (!idx) throw new RangeError(`side must be "left" or "right", got "${side}"`);
    if (!(upperArmCm > 0) || !(forearmCm > 0)) throw new RangeError('Arm lengths must be positive');
    const [s, e, w] = idx.map((i) => world?.[i]);
    if (!s || !e || !w) throw new Error('Arm is not visible, so the scale cannot be measured');
    const measured = Math.hypot(s.x - e.x, s.y - e.y, s.z - e.z) + Math.hypot(e.x - w.x, e.y - w.y, e.z - w.z);
    if (measured === 0) throw new Error('Arm landmarks coincide, so the scale cannot be measured');
    this.scale = (upperArmCm + forearmCm) / measured;
    this.source = `${side} arm ${upperArmCm}+${forearmCm} cm`;
    return this.scale;
  }

  apply(world) {
    const k = this.scale;
    return world.map((p) => (p ? { x: p.x * k, y: p.y * k, z: p.z * k, v: p.v } : null));
  }
}
