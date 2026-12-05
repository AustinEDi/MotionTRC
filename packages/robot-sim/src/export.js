import { clamp } from './math.js';
import { resampleScript } from './refine.js';

const rad = (d) => (d * Math.PI) / 180;
const f6 = (v) => Math.round(v * 1e6) / 1e6;

/** One row per frame: t, each joint in degrees, gripper. Opens in any spreadsheet. */
export function toCsv(script, robot) {
  const head = ['t_s', ...robot.joints.map((j) => `${j.name}_deg`), ...(script.gripper ? [`${script.gripper}_pct`] : [])];
  const rows = script.frames.map((f) => [f.t, ...f.q, ...(script.gripper ? [f.gripper ?? ''] : [])].join(','));
  return [head.join(','), ...rows].join('\n') + '\n';
}

/**
 * A ROS 2 trajectory_msgs/JointTrajectory as plain JSON: positions in radians, velocities by
 * finite difference, time_from_start in seconds and nanoseconds. Gripper is not included because
 * grippers use a separate controller.
 */
export function toJointTrajectory(script, robot) {
  const F = script.frames;
  const points = F.map((f, k) => {
    const prev = F[Math.max(0, k - 1)];
    const next = F[Math.min(F.length - 1, k + 1)];
    const dt = next.t - prev.t;
    const sec = Math.floor(f.t);
    return {
      positions: f.q.map((v) => f6(rad(v))),
      velocities: f.q.map((_, i) => (dt > 0 ? f6(rad(next.q[i] - prev.q[i]) / dt) : 0)),
      time_from_start: { sec, nanosec: Math.round((f.t - sec) * 1e9) },
    };
  });
  return { joint_names: robot.joints.map((j) => j.name), points };
}

/** A small rclpy node that publishes the trajectory JSON once. Run: python3 play_trajectory.py */
export function toRos2Node({ topic = '/joint_trajectory_controller/joint_trajectory', file = 'trajectory.json' } = {}) {
  return `#!/usr/bin/env python3
"""Publishes ${file} (made by MotionTRC) as a JointTrajectory. Needs ROS 2 with rclpy."""
import json
import sys
import time

import rclpy
from builtin_interfaces.msg import Duration
from rclpy.node import Node
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

TOPIC = "${topic}"
FILE = sys.argv[1] if len(sys.argv) > 1 else "${file}"


def main():
    with open(FILE) as f:
        data = json.load(f)
    rclpy.init()
    node = Node("motiontrc_player")
    pub = node.create_publisher(JointTrajectory, TOPIC, 10)
    msg = JointTrajectory()
    msg.joint_names = data["joint_names"]
    for p in data["points"]:
        pt = JointTrajectoryPoint()
        pt.positions = p["positions"]
        pt.velocities = p["velocities"]
        pt.time_from_start = Duration(sec=p["time_from_start"]["sec"], nanosec=p["time_from_start"]["nanosec"])
        msg.points.append(pt)
    time.sleep(1.0)  # let the controller connect
    pub.publish(msg)
    node.get_logger().info(f"Published {len(msg.points)} points to {TOPIC}")
    time.sleep(0.5)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
`;
}

/** Default Feetech/STS-style servo map: ids 1..N, 4096 ticks per turn, 2048 at zero degrees. */
export const defaultServoMap = (robot) => robot.joints.map((j, i) => ({ joint: j.name, id: i + 1, zeroTicks: 2048, ticksPerDeg: 4096 / 360, invert: false }));

/**
 * Lines of JSON for a serial servo bus: {"t": ms, "id": [..], "pos": [..ticks..]} at a fixed rate.
 * Send one line at a time on its timestamp. Positions are clamped to 0..4095.
 */
export function toServoStream(script, robot, servos = defaultServoMap(robot), { fps = 50 } = {}) {
  if (servos.length !== robot.joints.length) throw new RangeError('One servo entry per joint is required');
  const s = resampleScript(script, fps);
  const lines = s.frames.map((f) =>
    JSON.stringify({
      t: Math.round(f.t * 1000),
      id: servos.map((m) => m.id),
      pos: f.q.map((v, i) => clamp(Math.round(servos[i].zeroTicks + (servos[i].invert ? -1 : 1) * v * servos[i].ticksPerDeg), 0, 4095)),
    }),
  );
  return lines.join('\n') + '\n';
}

/**
 * An Arduino sketch for hobby servos (Servo.h) that plays the motion on a loop. Angles are whole
 * degrees, 90 is the joint's zero, stored in flash. Returns { code, warnings }.
 */
export function toArduino(script, robot, { fps = 25, pins, invert = [], gripperDeg = [20, 100], flashBytes = 28000 } = {}) {
  const s = resampleScript(script, fps);
  const n = robot.joints.length;
  const useGrip = Boolean(script.gripper);
  const cols = n + (useGrip ? 1 : 0);
  const pinList = pins ?? [3, 5, 6, 9, 10, 11, 12].slice(0, cols);
  if (pinList.length !== cols) throw new RangeError(`Need ${cols} pins, got ${pinList.length}`);
  const warnings = [];
  const clipped = robot.joints.map(() => 0);
  const rows = s.frames.map((f) => {
    const row = f.q.map((v, i) => {
      const a = Math.round(90 + (invert[i] ? -1 : 1) * v);
      const c = clamp(a, 0, 180);
      if (c !== a) clipped[i] += 1;
      return c;
    });
    if (useGrip) row.push(Math.round(gripperDeg[0] + ((f.gripper ?? 100) / 100) * (gripperDeg[1] - gripperDeg[0])));
    return row;
  });
  robot.joints.forEach((j, i) => {
    if (clipped[i]) warnings.push(`${j.name} goes beyond a 180 degree hobby servo in ${clipped[i]} frames and is clipped. Use a servo with more range or a gear ratio.`);
  });
  const bytes = rows.length * cols;
  if (bytes > flashBytes) warnings.push(`The motion needs ${bytes} bytes of flash, more than the ${flashBytes} available. Lower fps or trim the script.`);
  const code = `// MotionTRC: ${robot.name}, ${rows.length} frames at ${fps} fps (${s.durationS} s), generated.
// Angle 90 = joint zero. Wire the servos to the pins below and power them from a separate supply.
#include <Servo.h>
#include <avr/pgmspace.h>

const uint8_t COLS = ${cols};
const uint16_t FRAMES = ${rows.length};
const uint16_t FPS = ${fps};
const uint8_t PINS[COLS] = {${pinList.join(', ')}};
// ${[...robot.joints.map((j) => j.name), ...(useGrip ? ['gripper'] : [])].join(', ')}
const uint8_t DATA[FRAMES][COLS] PROGMEM = {
${rows.map((r) => `  {${r.join(', ')}}`).join(',\n')}
};

Servo servos[COLS];

void writeFrame(uint16_t f) {
  for (uint8_t j = 0; j < COLS; j++) servos[j].write(pgm_read_byte(&DATA[f][j]));
}

void setup() {
  for (uint8_t j = 0; j < COLS; j++) servos[j].attach(PINS[j]);
  writeFrame(0);
  delay(1500);
}

void loop() {
  for (uint16_t f = 0; f < FRAMES; f++) {
    unsigned long start = millis();
    writeFrame(f);
    while (millis() - start < 1000UL / FPS) {}
  }
  delay(1000);
}
`;
  return { code, warnings };
}
