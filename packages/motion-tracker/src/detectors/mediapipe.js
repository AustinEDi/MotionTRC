const TASKS_VERSION = '0.10.14';
const BASE = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${TASKS_VERSION}`;
const LITE_MODEL =
  'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task';

const toPoint = (p) => ({ x: p.x, y: p.y, z: p.z, v: p.visibility ?? 1 });

/**
 * MediaPipe Pose Landmarker running in the browser (lite model, low memory).
 * Loaded on first `init()`, so importing this file costs nothing. Tries the GPU first and
 * falls back to the CPU, which some phones need.
 */
export function createMediaPipePoseDetector({ numPoses = 1, modelUrl = LITE_MODEL } = {}) {
  let landmarker = null;

  return {
    name: 'mediapipe-pose-lite',
    models: ['pose'],

    async init() {
      const vision = await import(`${BASE}/+esm`);
      const fileset = await vision.FilesetResolver.forVisionTasks(`${BASE}/wasm`);
      const make = (delegate) =>
        vision.PoseLandmarker.createFromOptions(fileset, {
          baseOptions: { modelAssetPath: modelUrl, delegate },
          runningMode: 'VIDEO',
          numPoses,
        });
      try {
        landmarker = await make('GPU');
      } catch {
        landmarker = await make('CPU');
      }
    },

    detect(video, tsMs) {
      if (!landmarker) throw new Error('Detector not initialised. Call init() first.');
      const res = landmarker.detectForVideo(video, tsMs);
      return res.landmarks.map((lm, i) => ({
        image: lm.map(toPoint),
        world: res.worldLandmarks[i].map(toPoint),
      }));
    },

    close() {
      landmarker?.close();
      landmarker = null;
    },
  };
}
