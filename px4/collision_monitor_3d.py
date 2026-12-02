#!/usr/bin/env python3
"""3D collision monitor: detects drone/obstacle contact and destroys the drone.

Per the evaluation protocol a drone that collides is destroyed rather than
counted and allowed to continue, so on contact this node disarms the vehicle
through MAVROS. The drone drops where it was hit and stays there, which also
leaves it as an obstacle for the other drones in the multi-drone phase.

Obstacles in scenario.yaml are in Gazebo world coordinates, while MAVROS
reports the drone in PX4's local frame, whose origin is the drone's spawn
point. This node converts local to world by adding the drone's start position
from the scenario:

    world = local + start

The drone is modelled as a sphere of radius `drone_radius`; obstacles are
axis-aligned boxes standing on the ground.

Outcome is written continuously to <out>/outcome.yaml so a batch runner can
read it even if the node is killed.

Usage:
  ./collision_monitor_3d.py --scenario scenarios3d/s1_n8_k1
  ./collision_monitor_3d.py --scenario <dir> --drone-id 0 --out runs/xyz
"""

import argparse
import math
import re
import sys
from pathlib import Path

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy

from geometry_msgs.msg import PointStamped, PoseStamped, TwistStamped
from std_msgs.msg import Bool
from mavros_msgs.srv import CommandBool, CommandLong

from mavros_ns import resolve as resolve_mavros

# PX4 refuses a normal disarm while the vehicle is airborne ("Disarming
# denied: not landed"). MAV_CMD_COMPONENT_ARM_DISARM with this magic value in
# param2 forces it, which is what destroying the drone means here.
MAV_CMD_COMPONENT_ARM_DISARM = 400
FORCE_DISARM_MAGIC = 21196.0

DRONE_RADIUS = 0.35        # x500 is roughly 0.5 m across; be slightly generous
CHECK_RATE_HZ = 20.0
# Below this height a drone is on the ground (before takeoff, after landing at
# its target, or a wreck), and is left out of the distance between drones.
AIRBORNE_Z = 1.0


def parse_scenario(path):
    """Read obstacles and the drone's start/target from scenario.yaml."""
    text = path.read_text()

    obstacles = []
    ob_pattern = (r"x_min:\s*([-\d.]+),\s*x_max:\s*([-\d.]+),\s*"
                  r"y_min:\s*([-\d.]+),\s*y_max:\s*([-\d.]+),\s*"
                  r"z_min:\s*([-\d.]+),\s*z_max:\s*([-\d.]+)")
    for m in re.finditer(ob_pattern, text):
        obstacles.append(tuple(float(v) for v in m.groups()))

    drones = []
    dr_pattern = (r"start:\s*\{x:\s*([-\d.]+),\s*y:\s*([-\d.]+),\s*z:\s*([-\d.]+)\}\s*"
                  r"target:\s*\{x:\s*([-\d.]+),\s*y:\s*([-\d.]+),\s*z:\s*([-\d.]+)\}")
    for m in re.finditer(dr_pattern, text):
        v = [float(x) for x in m.groups()]
        drones.append({"start": tuple(v[0:3]), "target": tuple(v[3:6])})

    return obstacles, drones


def distance_to_box(px, py, pz, box):
    """Distance from a point to an axis-aligned box (0 if inside)."""
    x0, x1, y0, y1, z0, z1 = box
    dx = max(x0 - px, 0.0, px - x1)
    dy = max(y0 - py, 0.0, py - y1)
    dz = max(z0 - pz, 0.0, pz - z1)
    return math.sqrt(dx * dx + dy * dy + dz * dz)


class CollisionMonitor3D(Node):
    def __init__(self, obstacles, drones, radius, out_dir, mavros_ns, drone_id):
        super().__init__("collision_monitor_3d")

        self.obstacles = obstacles
        self.drone_id = drone_id
        self.start = drones[drone_id]["start"]
        self.radius = radius
        # Live world positions of the other drones, so a collision between two
        # drones is detected as well as one with an obstacle.
        self.other_positions = {}
        self.out_file = out_dir / "outcome.yaml"
        self.out_file.parent.mkdir(parents=True, exist_ok=True)

        sensor_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )

        # Where MAVROS's topics live inside the drone's namespace depends on
        # the MAVROS version (/uav0/... in 2.14, /uav0/mavros/... in 2.16),
        # so it is looked up rather than assumed. See mavros_ns.py.
        ns = resolve_mavros(self, mavros_ns)
        self.create_subscription(
            PoseStamped, f"{ns}/local_position/pose",
            self.pose_cb, sensor_qos)
        self.arming_client = self.create_client(CommandBool, f"{ns}/cmd/arming")
        self.command_client = self.create_client(CommandLong, f"{ns}/cmd/command")
        # Announce destruction so the mission runner can stop immediately
        # rather than inferring it from the armed flag.
        self.destroyed_pub = self.create_publisher(
            Bool, f"/collision_monitor/drone{drone_id}/destroyed", 10)
        # Once the mission ends, stop judging collisions: PX4 leaves offboard
        # and flies home on its own (it climbs, returns and lands), and
        # anything it touches then is not a navigation failure.
        self.create_subscription(
            Bool, f"/mission/drone{drone_id}/done", self.mission_done_cb, 10)

        # Every drone's world position is published on a common topic so the
        # monitors can see each other. A monitor keeps watching a destroyed
        # drone's last position: a wreck stays where it fell and remains a
        # hazard for the others.
        self.world_pos_pub = self.create_publisher(
            PointStamped, f"/drone_world_position/drone{drone_id}", 10)
        # The drone's velocity goes out next to its position, for the
        # avoidance policy of the other drones (it predicts where a neighbour
        # is heading). The local frame's axes are the world's, so the velocity
        # MAVROS reports needs no conversion.
        self.world_vel_pub = self.create_publisher(
            TwistStamped, f"/drone_world_velocity/drone{drone_id}", 10)
        self.create_subscription(
            TwistStamped, f"{ns}/local_position/velocity_local",
            self.velocity_cb, sensor_qos)
        for other in range(len(drones)):
            if other == drone_id:
                continue
            self.create_subscription(
                PointStamped, f"/drone_world_position/drone{other}",
                self.make_other_cb(other), 10)

        self.world_pos = None
        self.min_clearance = math.inf
        # Closest distance between this drone's centre and another drone's,
        # both in the air. The monitors see each other's live positions, so
        # this is measured at the same moment for both drones, which the
        # mission nodes' tracks are not: each counts its time from its own
        # start.
        self.min_drone_distance = math.inf
        self.destroyed = False
        self.destroyed_at = None
        self.collided_with = None
        self.samples = 0
        self.mission_done = False

        self.timer = self.create_timer(1.0 / CHECK_RATE_HZ, self.write_outcome)

        s = self.start
        self.get_logger().info(
            f"Collision monitor active for drone {drone_id}: "
            f"{len(obstacles)} obstacle(s), {len(drones) - 1} other drone(s), "
            f"drone radius {radius:.2f} m, "
            f"world offset ({s[0]:.2f}, {s[1]:.2f}, {s[2]:.2f})."
        )

    def make_other_cb(self, other_id):
        def cb(msg):
            self.other_positions[other_id] = (msg.point.x, msg.point.y,
                                              msg.point.z)
        return cb

    def velocity_cb(self, msg):
        out = TwistStamped()
        out.header.stamp = self.get_clock().now().to_msg()
        out.header.frame_id = "world"
        out.twist.linear = msg.twist.linear
        self.world_vel_pub.publish(out)

    def mission_done_cb(self, msg):
        if msg.data and not self.mission_done:
            self.mission_done = True
            self.get_logger().info(
                "Mission finished; no longer checking for collisions.")

    def pose_cb(self, msg):
        p = msg.pose.position
        # MAVROS local frame has its origin at the drone's spawn point.
        wx = p.x + self.start[0]
        wy = p.y + self.start[1]
        wz = p.z + self.start[2]

        # Keep publishing even once destroyed or finished: a wreck stays where
        # it fell and the other drones still have to avoid it.
        self.world_pos = (wx, wy, wz)
        point = PointStamped()
        point.header.stamp = self.get_clock().now().to_msg()
        point.header.frame_id = "world"
        point.point.x, point.point.y, point.point.z = wx, wy, wz
        self.world_pos_pub.publish(point)

        if self.destroyed or self.mission_done:
            return

        self.samples += 1

        obstacle_clearance = min(
            (distance_to_box(wx, wy, wz, b) for b in self.obstacles),
            default=math.inf,
        ) - self.radius

        # Two drones collide when their spheres touch, so the gap closes at
        # twice the radius.
        drone_clearance = min(
            (math.dist((wx, wy, wz), q) for q in self.other_positions.values()),
            default=math.inf,
        ) - 2 * self.radius

        clearance = min(obstacle_clearance, drone_clearance)
        self.min_clearance = min(self.min_clearance, clearance)

        if wz > AIRBORNE_Z:
            self.min_drone_distance = min(
                [self.min_drone_distance]
                + [math.dist((wx, wy, wz), q) for q in self.other_positions.values()
                   if q[2] > AIRBORNE_Z])

        if clearance <= 0.0:
            kind = ("another drone" if drone_clearance <= obstacle_clearance
                    else "an obstacle")
            self.destroy_drone(wx, wy, wz, kind)

    def destroy_drone(self, wx, wy, wz, kind="an obstacle"):
        self.destroyed = True
        self.destroyed_at = (wx, wy, wz)
        self.collided_with = kind
        self.get_logger().error(
            f"COLLISION with {kind} at world ({wx:.2f}, {wy:.2f}, {wz:.2f}). "
            f"Destroying the drone."
        )

        if self.command_client.service_is_ready():
            req = CommandLong.Request()
            req.broadcast = False
            req.command = MAV_CMD_COMPONENT_ARM_DISARM
            req.confirmation = 0
            req.param1 = 0.0                  # 0 = disarm
            req.param2 = FORCE_DISARM_MAGIC   # force, even while airborne
            self.command_client.call_async(req)
            self.get_logger().info("Sent force-disarm command.")
        else:
            self.get_logger().warn(
                "Command service not available; falling back to plain disarm "
                "(PX4 will refuse this while airborne).")
            if self.arming_client.service_is_ready():
                req = CommandBool.Request()
                req.value = False
                self.arming_client.call_async(req)

        self.write_outcome()

    def write_outcome(self, publish=True):
        # Keep announcing the destroyed state: the mission runner may start or
        # reconnect after the collision happened.
        #
        # On shutdown the ROS context is already being torn down and the
        # publish raises. Since the publish comes first, that used to abort the
        # method before it wrote the file, so the final outcome.yaml was never
        # saved and every run ended with a traceback.
        if publish:
            try:
                self.destroyed_pub.publish(Bool(data=self.destroyed))
            except Exception:
                pass

        if self.samples == 0:
            return
        clearance = ("null" if math.isinf(self.min_clearance)
                     else f"{self.min_clearance:.3f}")
        drone_distance = ("null" if math.isinf(self.min_drone_distance)
                          else f"{self.min_drone_distance:.3f}")
        lines = [
            f"destroyed: {str(self.destroyed).lower()}",
            f"min_clearance: {clearance}",
            f"min_drone_distance: {drone_distance}",
            f"samples: {self.samples}",
        ]
        if self.world_pos:
            wx, wy, wz = self.world_pos
            lines.append(f"last_world_position: {{x: {wx:.3f}, y: {wy:.3f}, "
                         f"z: {wz:.3f}}}")
        if self.destroyed_at:
            dx, dy, dz = self.destroyed_at
            lines.append(f"collision_position: {{x: {dx:.3f}, y: {dy:.3f}, "
                         f"z: {dz:.3f}}}")
            lines.append(f"collided_with: {self.collided_with}")
        self.out_file.write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scenario", type=Path, required=True)
    ap.add_argument("--drone-id", type=int, default=0)
    ap.add_argument("--drone-radius", type=float, default=DRONE_RADIUS)
    ap.add_argument("--mavros-ns", default="/mavros",
                    help="MAVROS namespace: /mavros for a single drone, "
                         "/uav0, /uav1, ... for multi-drone runs")
    ap.add_argument("--out", type=Path, default=None,
                    help="output directory (default: the scenario directory)")
    args = ap.parse_args()

    scenario_file = args.scenario / "scenario.yaml"
    if not scenario_file.exists():
        sys.exit(f"not found: {scenario_file}")

    obstacles, drones = parse_scenario(scenario_file)
    if args.drone_id >= len(drones):
        sys.exit(f"drone {args.drone_id} not in scenario ({len(drones)} drones)")

    out_dir = args.out or args.scenario

    rclpy.init()
    node = CollisionMonitor3D(
        obstacles, drones, args.drone_radius,
        out_dir, args.mavros_ns, args.drone_id)

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.write_outcome(publish=False)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
