const TASKS_VERSION = '0.10.14';
const BASE = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${TASKS_VERSION}`;
const MODEL =
  'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task';

/**
 * MediaPipe Face Landmarker: 52 expression weights (blendshapes), head pose matrix and the
 * face mesh. Used for expression and head pose only. It does not identify anyone.
 * Returns [{ image, blendshapes: {name: 0..1}, matrix }].
 */
export function createMediaPipeFaceDetector({ numFaces = 1, modelUrl = MODEL } = {}) {
  let landmarker = null;
  return {
    name: 'mediapipe-face',
    models: ['face'],

    async init() {
      const vision = await import(`${BASE}/+esm`);
      const fileset = await vision.FilesetResolver.forVisionTasks(`${BASE}/wasm`);
      const make = (delegate) =>
        vision.FaceLandmarker.createFromOptions(fileset, {
          baseOptions: { modelAssetPath: modelUrl, delegate },
          runningMode: 'VIDEO',
          numFaces,
          outputFaceBlendshapes: true,
          outputFacialTransformationMatrixes: true,
        });
      try {
        landmarker = await make('GPU');
      } catch {
        landmarker = await make('CPU');
      }
    },

    detect(video, tsMs) {
      if (!landmarker) throw new Error('Face detector not initialised. Call init() first.');
      const res = landmarker.detectForVideo(video, tsMs);
      return res.faceLandmarks.map((lm, i) => ({
        image: lm.map((p) => ({ x: p.x, y: p.y, z: p.z, v: 1 })),
        blendshapes: Object.fromEntries(
          (res.faceBlendshapes?.[i]?.categories ?? [])
            .filter((c) => c.categoryName !== '_neutral')
            .map((c) => [c.categoryName, c.score]),
        ),
        matrix: res.facialTransformationMatrixes?.[i]?.data ? Array.from(res.facialTransformationMatrixes[i].data) : null,
      }));
    },

    close() {
      landmarker?.close();
      landmarker = null;
    },
  };
}
