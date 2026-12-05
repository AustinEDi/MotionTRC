const TASKS_VERSION = '0.10.14';
const BASE = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${TASKS_VERSION}`;
const MODEL =
  'https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite0/float16/1/efficientdet_lite0.tflite';

/**
 * MediaPipe Object Detector (EfficientDet-Lite0, 80 COCO classes, about 4.5 MB). GPU first, CPU
 * fallback. Returns boxes in 0..1 image space: [{ label, score, box: { x, y, w, h } }].
 */
export function createMediaPipeObjectDetector({ maxResults = 12, scoreThreshold = 0.35, modelUrl = MODEL } = {}) {
  let detector = null;
  return {
    name: 'mediapipe-objects',
    models: ['objects'],

    async init() {
      const vision = await import(`${BASE}/+esm`);
      const fileset = await vision.FilesetResolver.forVisionTasks(`${BASE}/wasm`);
      const make = (delegate) =>
        vision.ObjectDetector.createFromOptions(fileset, {
          baseOptions: { modelAssetPath: modelUrl, delegate },
          runningMode: 'VIDEO',
          maxResults,
          scoreThreshold,
        });
      try {
        detector = await make('GPU');
      } catch {
        detector = await make('CPU');
      }
    },

    detect(video, tsMs) {
      if (!detector) throw new Error('Object detector not initialised. Call init() first.');
      const W = video.videoWidth || 1;
      const H = video.videoHeight || 1;
      return detector.detectForVideo(video, tsMs).detections.map((d) => {
        const b = d.boundingBox;
        const c = d.categories[0];
        return { label: c.categoryName, score: c.score, box: { x: b.originX / W, y: b.originY / H, w: b.width / W, h: b.height / H } };
      });
    },

    close() {
      detector?.close();
      detector = null;
    },
  };
}
