import { rad } from './math.js';

const f = (n) => Number(n.toFixed(6));
const v3 = (a) => a.map(f).join(' ');
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]);

/**
 * URDF text for a robot spec, loadable in ROS 2, RViz, Gazebo and PyBullet. Links carry mass and a
 * simple cylinder along each link; inertia is a small isotropic estimate, so tune it for dynamics.
 */
export function toUrdf(robot) {
  const out = [`<?xml version="1.0"?>`, `<robot name="${esc(robot.name)}">`, '  <link name="base_link"/>'];
  robot.joints.forEach((j, i) => {
    const link = robot.links[i];
    const next = robot.joints[i + 1]?.origin ?? robot.tool;
    const len = Math.hypot(...next);
    const along = Math.abs(next[0]) < 1e-9 && Math.abs(next[1]) < 1e-9 && next[2] > 0;
    const inertia = Math.max(1e-6, (link.massKg * (len * len + 3 * link.radius * link.radius)) / 12);
    out.push(
      `  <link name="link_${i + 1}">`,
      `    <inertial><origin xyz="${v3([0, 0, len * link.com])}"/><mass value="${f(link.massKg)}"/><inertia ixx="${f(inertia)}" iyy="${f(inertia)}" izz="${f(inertia)}" ixy="0" ixz="0" iyz="0"/></inertial>`,
    );
    if (along && len > 0) out.push(`    <visual><origin xyz="${v3([0, 0, len / 2])}"/><geometry><cylinder radius="${f(link.radius)}" length="${f(len)}"/></geometry></visual>`);
    out.push('  </link>');
    out.push(
      `  <joint name="${esc(j.name)}" type="revolute">`,
      `    <parent link="${i === 0 ? 'base_link' : `link_${i}`}"/><child link="link_${i + 1}"/>`,
      `    <origin xyz="${v3(j.origin)}" rpy="0 0 0"/><axis xyz="${v3(j.axis)}"/>`,
      `    <limit lower="${f(rad(j.limits[0]))}" upper="${f(rad(j.limits[1]))}" effort="${f(j.maxTorqueNm)}" velocity="${f(rad(j.maxSpeedDegS))}"/>`,
      '  </joint>',
    );
  });
  out.push('  <link name="tool_link"/>', `  <joint name="tool_fixed" type="fixed"><parent link="link_${robot.joints.length}"/><child link="tool_link"/><origin xyz="${v3(robot.tool)}" rpy="0 0 0"/></joint>`, '</robot>');
  return out.join('\n');
}
