# MotionTRC

TRC is "track" without the a and k.

Browser app that turns human motion into robot motion scripts, tests them on a virtual robot, then exports them for a real build.

**Status: step 9 of 9 (first complete version).** `motion-tracker` (anonymous subject ids, hands, face layer), `motion-format` (versioned motion files), `robot-sim` (robot arm model, retargeting, checks, refine tools, movement builder, exporters, URDF) and a demo page that records, replays, tests and exports a motion. Everything runs in the browser. Nothing is uploaded.

## Run it

```bash
node --test                 # tests, no install needed
npx eslint .                # lint
python3 serve.py            # then open http://localhost:8080/demo/ in Chrome (no caching)
```

If buttons stop working after an update, the browser is mixing old cached files with new ones: use `serve.py` (it disables caching) and reload.

Webcam access needs `localhost` or HTTPS. In the demo, **Simulated people** (1 to 3) needs no camera and no model download. **Start webcam** and **Open video file** download the MediaPipe lite model (about 5 MB) from a CDN on first use.

## motion-tracker API

```js
import { createTracker, createMediaPipePoseDetector, webcamSource } from './packages/motion-tracker/src/index.js';

const tracker = createTracker({
  detector: createMediaPipePoseDetector(),
  source: webcamSource(),
  regions: ['arms', 'hands'],      // or 'full'. Only the needed models run.
  smoothing: { minCutoff: 1, beta: 0.05 }, // false to turn off
});

tracker.on('frame', (frame) => { /* motion-frame/1 */ });
tracker.on('error', (err) => {});
await tracker.start();

tracker.setRegions(['legs']);
tracker.calibrate({ upperArmCm: 30, forearmCm: 26, side: 'right' }); // fixes the cm scale
tracker.record();
const frames = tracker.stopRecording();
const motionFile = tracker.exportMotion(frames); // plain JSON
tracker.stop();
```

Events: `frame`, `status` (`loading`, `running`, `stopped`, `error`), `regions`, `calibration`, `selected`, `subject-enter`, `subject-exit` (`{ id, t }`), `ended`, `error`.

### Face (step 3)

```js
createTracker({
  detector: createMediaPipePoseDetector({ numPoses: 2 }),
  faceDetector: createMediaPipeFaceDetector({ numFaces: 2 }),
  regions: ['face', 'arms'],   // the face model runs only while 'face' is selected
  // faceLandmarks: true,      // also keep the full face mesh in each frame (large)
});
// frame.subjects[i].face = null | {
//   blendshapes: { jawOpen: 0.12, eyeBlinkLeft: 0.9, ... }, // 52 weights, 0 to 1
//   head: { yaw, pitch, roll },                              // degrees, from the model's transform
//   anchor: { x, y }                                         // nose tip, image space 0..1
// }
```

Blendshape weights and head angles are smoothed with a faster One-Euro filter than the body. Each face is given to the person whose pose nose is nearest. The `head` region (pose points only) never starts the face model. Head angle signs follow the model's matrix, so check the direction on your own camera before relying on it. This layer measures expression and head pose only. It does not recognise or identify anyone.

### Hands (step 2, extra)

```js
createTracker({
  detector: createMediaPipePoseDetector({ numPoses: 2 }),
  handDetector: createMediaPipeHandDetector({ numHands: 4 }), // 2 per person
  regions: ['arms', 'hands'],
});
// frame.subjects[i].hands = { left, right }, each null or
// { image: 21 points (0..1), world: 21 points (cm), angles: 15 finger joints in degrees }
```

The hand model runs only while the `hands` region is ticked, so it costs nothing otherwise. Each hand is given to the person whose pose wrist is nearest, and left or right comes from that wrist rather than the model's label, which avoids the mirrored-camera mix-up. Finger angles: 180 is straight, smaller is more bent (`indexPip`, `pinkyDip`, `thumbIp`, and so on). First run downloads about 17 MB with the face model too.

### People and ids (step 2)

```js
createTracker({ detector: createMediaPipePoseDetector({ numPoses: 3 }), subjects: { minHits: 1, maxAgeS: 1, maxCost: 0.85, sigWeight: 0.25 } });
tracker.subjectIds;                 // ["person_1", "person_2"], includes anyone briefly out of view
tracker.selectSubject('person_2');  // person to retarget; null for nobody in particular
tracker.exportMotion(frames, { subject: 'person_2' }); // default: the selected person
```

Ids are matched by motion prediction, box overlap and body proportions (Hungarian assignment), survive crossings and a short loss of view, and are never reused in a session. Raise `minHits` to ignore one-frame false detections. Ids are not tied to a face or identity, and reset when the tracker restarts.

### Frame format (`motion-frame/1`)

Units are fixed: cm, degrees, seconds.

```json
{
  "schema": "motion-frame/1", "index": 0, "t": 0, "regions": ["arms"], "selected": null,
  "units": { "length": "cm", "angle": "deg", "time": "s" },
  "subjects": [{
    "id": "person_1",
    "image": [{ "x": 0.5, "y": 0.2, "z": 0, "v": 0.99 }],
    "world": [{ "x": 0, "y": -25, "z": 0, "v": 0.99 }],
    "angles": { "rightElbow": 90.0, "rightKnee": null }
  }]
}
```

`image` is normalised 0 to 1. `world` is hip-centred centimetres. Landmarks outside the selected regions are `null`, and so is any angle that needs them. Subject ids are anonymous (`person_1`). Persistent ids across frames come from the subject tracker.

### Your own detector

Any object with `detect(input, tsMs)` returning `[{ image, world }]` works, optionally with `init()` and `close()`.

## motion-format API (step 4)

```js
import { fromFrames, serialize, parse, validateMotionFile, selectRegions, trim, resample, summary }
  from './packages/motion-format/src/index.js';

const frames = tracker.stopRecording();
const file = fromFrames(frames, { subject: 'person_2' });   // one person per file; name them if several were in view
const text = serialize(file);                               // validates first, never writes a bad file
const back = parse(text);                                   // upgrades motion-file/0, validates, one readable error

const armsOnly = selectRegions(file, ['arms', 'hands']);    // masks landmarks and angles, drops face
const clip = trim(file, { fromS: 1, toS: 3 });              // restarts time at 0
const steady = resample(file, 30);                          // fixed fps by linear blending, gaps are not filled
validateMotionFile(file);                                   // { ok, errors }
```

```bash
node packages/motion-format/bin/motion-info.mjs recording.motion.json   # validate and summarise
```

### File format (`motion-file/1`)

```json
{
  "schema": "motion-file/1", "createdWith": "motion-format/0.1.0",
  "units": { "length": "cm", "angle": "deg", "time": "s" },
  "subject": "person_2", "regions": ["arms", "hands"],
  "calibration": { "scale": 100, "source": "default" },
  "durationS": 1.55, "fps": 59.96,
  "frames": [
    { "t": 0, "image": [ /* 33 points */ ], "world": [ /* 33 points, cm */ ], "angles": { "rightElbow": 90.0 },
      "hands": { "left": null, "right": { "image": [], "world": [], "angles": {} } },
      "face": { "blendshapes": { "jawOpen": 0.1 }, "head": { "yaw": 0, "pitch": 0, "roll": 0 }, "anchor": { "x": 0.5, "y": 0.2 } } }
  ]
}
```

One person per file and time always starts at 0. `hands` and `face` appear only when those regions were recorded. Points outside the chosen regions are `null`. `tracker.exportMotion` still gives the old `motion-file/0` draft, which `parse` and `migrate` upgrade.

## robot-sim API (step 5)

```js
import { getPreset, normalizeRobot, retarget, checkScript, slowDown, toUrdf }
  from './packages/robot-sim/src/index.js';

const robot = normalizeRobot(getPreset('so-arm-like'));       // or 'arm-3dof', or your own robot-spec/1
const { script, trace } = retarget(file, robot, { side: 'right', centre: 'auto', scaleFactor: 1 });
const report = checkScript(script, robot, { payloadKg: 0.1 });
// report.verdict: 'pass' | 'warn' | 'fail'; report.issues: reach, limit, speed, torque, floor, self
const slower = slowDown(script, report.stats.slowdownNeeded);  // the first refine tool
const urdf = toUrdf(robot);                                     // ROS 2, RViz, Gazebo, PyBullet
```

`retarget` maps the human shoulder onto the robot's shoulder, scales by arm length, and solves inverse kinematics for the wrist joint frame by frame. Wrist flex follows the hand direction, wrist roll stays at 0, and the gripper follows how open the hand is. Coordinates: human world (x towards the person's left, y down, z towards the camera) become robot base frame (x forward, y left, z up). Check the direction on your own recordings.

Robots are plain data (`robot-spec/1`): each joint has an origin, axis, limits, speed, torque and role, each link a mass and radius. The arm stands straight up at all angles 0. The checks are static estimates (gravity torque, speed from frame differences, capsule collision), good for ruling a design in or out, not a replacement for testing the real servos.

`motion-script/1` is the robot-agnostic output: joint names, then frames of `{ t, q (deg), gripper (0 to 100 or null), err (m) }`.

### Refine, add movements, export (step 6)

```js
import { smoothScript, clampSpeed, trimScript, mirrorScript, reverseScript, loopScript, concatScripts,
         buildProgram, toCsv, toJointTrajectory, toRos2Node, toServoStream, toArduino } from './packages/robot-sim/src/index.js';

const clean = smoothScript(script, robot, { windowS: 0.2 });   // zero-lag smoothing, limits kept
const legal = clampSpeed(clean, robot);                        // every joint obeys its speed limit
const other = mirrorScript(legal, robot);                      // the same motion for a mirrored arm

const extra = buildProgram(robot, [
  { do: 'moveTo', target: [0.2, 0.05, 0.2], seconds: 3 },      // wrist in a straight line (m, base frame)
  { do: 'gripper', to: 0, seconds: 0.5 },
  { do: 'wave', cycles: 3 },
  { do: 'home', seconds: 1.5 },
], { start: { q: last.q, gripper: last.gripper } });
const whole = concatScripts([legal, extra], robot);            // adds a slow-enough transition at the seam

toCsv(whole, robot);                       // spreadsheet
toJointTrajectory(whole, robot);           // ROS 2 JointTrajectory as JSON, with toRos2Node() for a player script
toServoStream(whole, robot);               // JSON lines of servo ticks for a serial bus (Feetech/STS style, editable map)
toArduino(whole, robot, { fps: 25 });      // { code, warnings }: Servo.h sketch, angles in whole degrees, 90 = zero
```

Step kinds for `buildProgram`: `home`, `wait`, `set` (joint, to), `gripper` (to 0 to 100), `moveTo` (target), `wave` (cycles, amplitude, joint). Mistakes throw readable errors. The default wave is sized to the servo's speed. Edited scripts keep a `history` list. Exporters never send anything to hardware: check the report first and test with the arm unloaded.

## Accurate overlay, face detail and texture (step 6b)

- **Visibility gate.** Pose models invent positions for legs or arms that are off screen. Each subject now has `visible` (a boolean per pose landmark) and `parts` (regions really in view). A landmark must score 0.6 to appear and falls below 0.4 to vanish (no flicker) and must be inside the image. Hidden points are `null` in `world` and in `angles`. Tune with `createTracker({ visibility: { on, off, margin, smoothing } })` or turn off with `visibility: false`.
- **Face mesh.** `createTracker({ faceLandmarks: true })` keeps the 478-point mesh in live frames (never in recordings). `FACE_PARTS` names the outline, eyes, brows, lips, irises and nose bridge as landmark index lists. `faceSummary(blendshapes)` gives eye openness, blink, mouth open, smile, frown, brow raise and lower, gaze and a plain expression label; `groupBlendshapes` groups the 52 weights.
- **Body model.** `createMediaPipePoseDetector({ quality: 'lite' | 'full' | 'heavy' })`.
- **Texture** (demo, off by default). A 40 to 96 column dot "scan" sampled from a tiny copy of the video, drawn only near the visible body parts. It costs a few thousand pixel reads per frame. If the frame rate stays under 8 for 3 seconds it switches itself off.
- **Demo.** Large camera view, only the data column scrolls, labels and angle tags on the video, and a Details page (performance, hidden landmarks, every angle, face measures, finger table, robot test).

## Objects and the reference library (step 7)

- **Object tracking.** `createTracker({ objectDetector: createMediaPipeObjectDetector() })` (EfficientDet-Lite0, about 4.5 MB, 80 COCO classes) adds `objects` to every frame: `{ id, label, score, box: {x,y,w,h}, heldBy }`. Ids are anonymous and never reused (`object_1`). Same-class objects keep their own ids while crossing. The model runs on every 3rd frame by default (`objects: { every, minScore, ignore, minHits, maxAgeS }`); people are ignored because the pose model tracks them. `heldBy` is `{ subject, hand }` when a hand (or the pose wrist) is inside the object's box. Events: `object-enter`, `object-exit`. Without an object detector frames have no `objects` key. `createSyntheticObjectDetector()` needs no camera.
- **Motion files** keep each frame's `objects` (validated, and snapped to the nearer frame when resampled).
- **reference-library package.** `new ReferenceLibrary().observe(frame)` keeps numbers only: per class how often it was seen, how many objects, how often held, typical size. It also keeps a capped list of thinned samples. `toCoco(samples, {width, height})`, `toYolo(samples)` and `toDatasetZip(samples, {images})` export COCO json, YOLO label files, `classes.txt`, `data.yaml` and a README in one zip written by a small built-in zip writer. Pictures are included only if you pass them in; the demo does that only when you tick the option, because they show people.
- **Demo.** Tick "Track objects" before Start. Object boxes appear on the video (dashed when nobody holds them, in the person's colour when held), the Details page lists them and the library table, with export buttons.

## Design advisor (step 8)

`advise(file, { robots, scaleFactors, side, payloadKg, margin })` in `robot-sim` retargets one motion file onto each robot preset at several motion sizes and reports, best first: a 0 to 100 score, the checker's verdict, plain-language notes, and per joint the peak speed, the torque the motion needs (with a 30% margin, never below half the worst resting pose), and the servo class that covers it. `adviseOne` runs a single try, `summarise` sorts tries made one at a time (the demo does this so the page stays responsive), `worstCaseTorques` sizes servos for the arm held straight out, and `servoClassFor(nm)` maps torque to a rough hobby class. Long recordings are thinned to 60 frames for speed. Servo classes are round numbers to choose from, not data sheets.

In the demo, open a motion file on the Live page, then use "Compare designs" in the Robot test on the Details page.

## Legs and balance (step 9)

- **Human balance** (`motion-tracker`): `centreOfMass(world)` weights body segments with standard mass fractions and says how much of the body it saw (`coverage`). `supportOf(world)` finds the feet on the ground, `signedMargin` measures how far the centre of mass, dropped straight down, is inside the supporting area (negative = tipping). `balanceFrame(world)` returns `{ assessed, com, support, inside, marginCm, lean, hull }` and says plainly when the legs are out of view; `analyzeBalance(file)` summarises a recording (steady share, smallest margin, support, lean, steps and cadence from the ankles). Single camera estimates: use them to compare movements, not as measurements.
- **Legged robot** (`robot-sim`): `BIPEDS` presets (`biped-lite`, `biped-tall`), `retargetLegs(file, biped)` copies thigh and shank directions in the side view with flat feet (no IK, scale free), and `checkLegs(script, biped)` tests static standing balance, joint limits, speed and holding torque for every frame. It does not check walking or dynamic balance (no ZMP yet).
- **Demo.** Live balance card with a top view of the feet area and the centre of mass, a balance line in the summary, and a "Legs and balance report" for an opened motion file.
- The synthetic person now has feet with depth, so balance can be tried with no camera.

## Privacy

IDs are anonymous. Recordings stay on the device unless you export them. `.gitignore` excludes `*.motion.json` and `recordings/`, so people's movements are not committed to this public repo.

## Layout

```
packages/motion-tracker/   engine + API
packages/motion-format/    motion-file/1: create, validate, select, resample, io
packages/robot-sim/        robot-spec/1, kinematics, retarget, checks, URDF
packages/reference-library/ object library, COCO and YOLO export, zip writer
demo/                      demo page
tests/                     node --test
```

## Roadmap

1. motion-tracker and API (done)
2. Subject tracker with persistent anonymous ids and hands (done)
3. Face layer (done)
4. Motion file format and body-region selection (done)
5. Robot arm model, retargeting, feasibility checks, 3D view (done)
6. Refine scripts, add movements, export to a real build (servo stream, ROS 2, Arduino) (done)
7. Object tracking and reference library (done)
8. Design advisor (done)
9. Legs and balance (done)
10. Next ideas: walking (gait phases and ZMP), a Python or ROS bridge, a real-hardware test log

## Licence

MIT
