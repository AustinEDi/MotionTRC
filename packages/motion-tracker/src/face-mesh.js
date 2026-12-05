/**
 * Face mesh outlines for the 478-point MediaPipe face mesh, as closed loops of landmark indices,
 * so overlays can draw eyes, brows, lips, the face oval and irises instead of 478 dots.
 */
export const FACE_PARTS = Object.freeze({
  oval: [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109],
  lipsOuter: [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185],
  lipsInner: [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191],
  // "right" and "left" are the person's own sides, as in MediaPipe.
  rightEye: [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246],
  leftEye: [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466],
  rightBrowUpper: [46, 53, 52, 65, 55],
  rightBrowLower: [70, 63, 105, 66, 107],
  leftBrowUpper: [276, 283, 282, 295, 285],
  leftBrowLower: [300, 293, 334, 296, 336],
  rightIris: [469, 470, 471, 472],
  leftIris: [474, 475, 476, 477],
  noseBridge: [168, 6, 197, 195, 5, 4],
});

export const FACE_LOOPS = Object.freeze(['oval', 'lipsOuter', 'lipsInner', 'rightEye', 'leftEye', 'rightIris', 'leftIris']);
export const FACE_LINES = Object.freeze(['rightBrowUpper', 'rightBrowLower', 'leftBrowUpper', 'leftBrowLower', 'noseBridge']);
export const IRIS_CENTRES = Object.freeze({ right: 468, left: 473 });
export const FACE_MESH_POINTS = 478;
