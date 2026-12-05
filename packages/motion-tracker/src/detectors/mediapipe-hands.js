const TASKS_VERSION = '0.10.14';
const BASE = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${TASKS_VERSION}`;
const MODEL =
  'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task';

const toPoint = (p) => ({ x: p.x, y: p.y, z: p.z, v: 1 });

/**
 * MediaPipe Hand Landmarker: 21 landmarks per hand, image and world (metres).
 * Pass numHands = 2 x the number of people. GPU first, CPU fallback.
 */
export function createMediaPipeHandDetector({ numHands = 2, modelUrl = MODEL } = {}) {
  let landmarker = null;
  return {
    name: 'mediapipe-hands',
    models: ['hands'],

    async init() {
      const vision = await import(`${BASE}/+esm`);
      const fileset = await vision.FilesetResolver.forVisionTasks(`${BASE}/wasm`);
      const make = (delegate) =>
        vision.HandLandmarker.createFromOptions(fileset, {
          baseOptions: { modelAssetPath: modelUrl, delegate },
          runningMode: 'VIDEO',
          numHands,
        });
      try {
        landmarker = await make('GPU');
      } catch {
        landmarker = await make('CPU');
      }
    },

    detect(video, tsMs) {
      if (!landmarker) throw new Error('Hand detector not initialised. Call init() first.');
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
