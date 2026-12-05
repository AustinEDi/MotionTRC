export const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
export const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
export const mul = (a, k) => [a[0] * k, a[1] * k, a[2] * k];
export const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
export const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
export const norm = (a) => Math.hypot(a[0], a[1], a[2]);
export const normalize = (a) => {
  const n = norm(a);
  return n === 0 ? [0, 0, 0] : mul(a, 1 / n);
};
export const rad = (d) => (d * Math.PI) / 180;
export const deg = (r) => (r * 180) / Math.PI;
export const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));

export const IDENTITY = Object.freeze([[1, 0, 0], [0, 1, 0], [0, 0, 1]]);

/** Rotation matrix (row major) about a unit axis by an angle in degrees (Rodrigues). */
export function rotAxis(axis, degrees) {
  const [x, y, z] = axis;
  const a = rad(degrees);
  const c = Math.cos(a);
  const s = Math.sin(a);
  const t = 1 - c;
  return [
    [t * x * x + c, t * x * y - s * z, t * x * z + s * y],
    [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
    [t * x * z - s * y, t * y * z + s * x, t * z * z + c],
  ];
}

export const matVec = (R, v) => [dot(R[0], v), dot(R[1], v), dot(R[2], v)];
export const matMul = (A, B) => A.map((row) => [0, 1, 2].map((j) => row[0] * B[0][j] + row[1] * B[1][j] + row[2] * B[2][j]));

/** Solves the 3x3 system A x = b. Returns null if singular. */
export function solve3(A, b) {
  const [a, bb, c] = A;
  const det = a[0] * (bb[1] * c[2] - bb[2] * c[1]) - a[1] * (bb[0] * c[2] - bb[2] * c[0]) + a[2] * (bb[0] * c[1] - bb[1] * c[0]);
  if (Math.abs(det) < 1e-14) return null;
  const inv = [
    [(bb[1] * c[2] - bb[2] * c[1]) / det, (a[2] * c[1] - a[1] * c[2]) / det, (a[1] * bb[2] - a[2] * bb[1]) / det],
    [(bb[2] * c[0] - bb[0] * c[2]) / det, (a[0] * c[2] - a[2] * c[0]) / det, (a[2] * bb[0] - a[0] * bb[2]) / det],
    [(bb[0] * c[1] - bb[1] * c[0]) / det, (a[1] * c[0] - a[0] * c[1]) / det, (a[0] * bb[1] - a[1] * bb[0]) / det],
  ];
  return matVec(inv, b);
}

/** Shortest distance between segments p1-q1 and p2-q2. */
export function segmentDistance(p1, q1, p2, q2) {
  const d1 = sub(q1, p1);
  const d2 = sub(q2, p2);
  const r = sub(p1, p2);
  const a = dot(d1, d1);
  const e = dot(d2, d2);
  const f = dot(d2, r);
  let s;
  let t;
  if (a <= 1e-12 && e <= 1e-12) return norm(r);
  if (a <= 1e-12) {
    s = 0;
    t = clamp(f / e, 0, 1);
  } else {
    const c = dot(d1, r);
    if (e <= 1e-12) {
      t = 0;
      s = clamp(-c / a, 0, 1);
    } else {
      const b = dot(d1, d2);
      const denom = a * e - b * b;
      s = denom > 1e-12 ? clamp((b * f - c * e) / denom, 0, 1) : 0;
      t = (b * s + f) / e;
      if (t < 0) {
        t = 0;
        s = clamp(-c / a, 0, 1);
      } else if (t > 1) {
        t = 1;
        s = clamp((b - c) / a, 0, 1);
      }
    }
  }
  return norm(sub(add(p1, mul(d1, s)), add(p2, mul(d2, t))));
}
