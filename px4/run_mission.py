#!/usr/bin/env python3
"""Fly a drone to its scenario target and record the result.

Two ways to fly. Apart from the steering they run through the same code, so
the two can be compared directly:

  default     the baseline: straight at the target with offboard position
              setpoints, no avoidance. Expected to collide in a dense maze.
  --policy    the trained avoidance policy (rl/policy.py). After the same
              climb to take-off altitude, about ten times a second it builds
              the policy's observation from the scenario's boxes, the other
              drones' positions and velocities and its own state, and flies the chosen
              direction as an offboard velocity setpoint at the speeds the
              policy trained under. Needs the RL venv: source rl/env.sh.
  --shield    with --policy: every command of the policy is first checked by
              the safety layer (rl/shield.py), which replaces it when the
              drone could not stop in time before a box, the ground, the edge
              of the area or another drone. A JSON settings file, or
              "default".
  --recovery  with --shield: a drone that has not come closer to its target
              for 8 s climbs over the boxes, flies level to the point above
              its target and descends (rl/recovery.py). Its commands go
              through the safety layer too.

The run ends when the drone reaches its target, is destroyed by
collision_monitor_3d.py (which disarms it), or the timeout expires.

Frames: scenario coordinates are Gazebo world coordinates, while MAVROS works
in PX4's local frame whose origin is the drone's spawn point, so the target is
converted with

    local = world - start

Time is measured on Gazebo's clock. On a machine that cannot run the
simulation at full speed this differs from the wall clock: if the simulator
only manages a third of real time, a flight of 40 simulated seconds takes two
minutes. The flight itself is the same, so `--timeout` counts simulated
seconds. `--wall-timeout` is only a safety net for a simulation that has
stopped.

If nothing publishes /clock the node counts wall-clock time instead, which is
correct as long as the simulation runs at full speed.

Results are written to <out>/mission.yaml, and the flown path to
<out>/trajectory.csv, giving the travelled distance and the ratio against the
Euclidean distance.

Usage:
  ./run_mission.py --scenario scenarios3d/s1_n8_k1
  ./run_mission.py --scenario <dir> --out runs/r1 --timeout 180
  python run_mission.py --scenario <dir> --policy ../rl/runs/mujoco_1
  python run_mission.py --scenario <dir> --policy ../rl/runs/swarm_4/final.zip --shield default
"""

import argparse
import math
import re
import sys
import time
from pathlib import Path

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy

from geometry_msgs.msg import PointStamped, PoseStamped, TwistStamped
from rosgraph_msgs.msg import Clock
from std_msgs.msg import Bool
from mavros_msgs.msg import State
from mavros_msgs.srv import CommandBool, SetMode

from mavros_ns import resolve as resolve_mavros

SETPOINT_RATE_HZ = 20.0
# How often the node checks whether the policy is due for a decision. The
# policy was trained to decide every 0.104 s. Checking only on the 20 Hz
# setpoint tick made every decision wait for the third tick, so until
# 2026-11-19 the policy decided every 0.15 s in Gazebo.
POLICY_CHECK_HZ = 100.0
PRESTREAM_SETPOINTS = 40      # ~2 s of setpoints before requesting OFFBOARD
TAKEOFF_ALTITUDE = 3.0        # climb here first, then head for the target
TAKEOFF_TOLERANCE = 0.8

# The travelled distance is measured on a smoothed position.
# Pose arrives tens of times per second and each sample carries a little
# estimator jitter; summing raw steps turns that jitter into tens of metres of
# phantom travel (a hovering drone measured 16 m in one test). Low-pass
# filtering first, then ignoring sub-5 cm steps, brings a hover down to a few
# centimetres while leaving a real 20 m flight measured at 20 m.
POSITION_SMOOTHING = 0.3   # exponential moving average factor
MIN_STEP_M = 0.05

# When the drone disarms unexpectedly (a PX4 failsafe landing it, say), wait
# this long before declaring the run over. A collision also disarms the drone,
# via the monitor's force-disarm, and its "destroyed" message may arrive a
# moment later; without the grace period the run would be mislabelled.
DISARM_GRACE_S = 2.0

# How much wall-clock time a run is allowed per second of its simulated
# timeout, when no explicit wall-clock limit is given. Five allows a simulation
# running at a fifth of real time. Slower than that the run is stuck.
DEFAULT_WALL_TIMEOUT_FACTOR = 5.0

# How often to re-ask for offboard mode and for arming, in wall-clock seconds.
# These are asked for repeatedly rather than once: an attempt made before the
# MAVROS services have been discovered is lost, and PX4 may
# refuse the first request anyway.
REQUEST_INTERVAL_S = 1.0

# Give up if the drone has not armed after this many simulated seconds. This is
# reported as a separate outcome from a timeout, because the two are different
# failures: this one never left the ground, a timeout means it flew but did not
# arrive.
ARM_DEADLINE_S = 60.0

# A mission only starts from a drone that is disarmed and on the ground at its
# start point. When a mission ends, PX4 returns home on its own: it climbs to
# about 30 m and lands, which takes a minute or so. A second mission started on
# the same stack in that time took off from up to 28 m in the air, counted the
# whole descent as travelled distance (ratio 1.89 instead of about 1.05), and
# handed the policy an unusual starting state, without any error. Restarting
# the stack (start_px4_multi.sh) puts every drone back on the ground at its
# start. The batch sweep does this for every run.
#
# The height limit is large because just after boot PX4's altitude estimate
# can be several tens of centimetres off while the drone is on the ground
# (0.6 m once, which a 0.5 m limit refused). A drone still coming back from an
# earlier flight is metres up and armed.
START_MAX_HEIGHT = 2.0
START_MAX_OFFSET = 1.0

RL_DIR =Path(__file__).resolve().parent.parent / "rl"


def load_policy(path):
    """The trained policy and the obstacle boxes, only when --policy is used.

    Imported here rather than at the top so the baseline still runs from the
    plain system Python, without the RL venv.
    """
    sys.path.insert(0, str(RL_DIR))
    try:
        from policy import AvoidancePolicy
    except ImportError as exc:
        sys.exit(f"--policy needs the RL venv ({exc}). Run  source rl/env.sh  first.")
    return AvoidancePolicy(path)


def parse_scenario(path):
    text = path.read_text()
    drones = []
    pattern = (r"start:\s*\{x:\s*([-\d.]+),\s*y:\s*([-\d.]+),\s*z:\s*([-\d.]+)\}\s*"
               r"target:\s*\{x:\s*([-\d.]+),\s*y:\s*([-\d.]+),\s*z:\s*([-\d.]+)\}")
    for m in re.finditer(pattern, text):
        v = [float(x) for x in m.groups()]
        drones.append({"start": tuple(v[0:3]), "target": tuple(v[3:6])})
    return drones


class MissionRunner(Node):
    def __init__(self, start, target, tolerance, timeout, wall_timeout,
                 out_dir, mavros_ns, drone_id, n_drones=1, policy=None,
                 boxes=None, shield=None, recovery=None):
        super().__init__("run_mission")

        self.start = start
        self.target_world = target
        self.policy = policy
        self.boxes = boxes
        self.shield = shield
        self.recovery = recovery
        self.recovery_decisions = 0
        # PX4's local frame originates at the spawn point.
        self.target_local = tuple(t - s for t, s in zip(target, start))
        self.tolerance = tolerance
        self.timeout = timeout
        self.wall_timeout = wall_timeout
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)

        sensor_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )

        # Where MAVROS's topics live inside the drone's namespace depends on
        # the MAVROS version (/uav0/state in 2.14, /uav0/mavros/state in
        # 2.16), so it is looked up rather than assumed. See mavros_ns.py.
        ns = resolve_mavros(self, mavros_ns)
        self.state = State()
        self.local_pos = None

        self.create_subscription(State, f"{ns}/state",
                                 self.state_cb, sensor_qos)
        self.create_subscription(PoseStamped,
                                 f"{ns}/local_position/pose",
                                 self.pose_cb, sensor_qos)
        # The collision monitor announces destruction here. Do not infer it
        # from the armed flag: a force-disarmed drone can still report armed
        # briefly, and PX4 may refuse an ordinary disarm outright.
        self.create_subscription(Bool,
                                 f"/collision_monitor/drone{drone_id}/destroyed",
                                 self.destroyed_cb, 10)
        # Gazebo's clock, bridged into ROS by start_px4_multi.sh. Subscribed to
        # as plain data rather than by setting use_sim_time: the setpoint
        # stream has to keep running at a real 20 Hz whatever the simulator is
        # doing, so the node's timer must stay on the wall clock.
        self.create_subscription(Clock, "/clock", self.clock_cb, sensor_qos)
        self.setpoint_pub = self.create_publisher(
            PoseStamped, f"{ns}/setpoint_position/local", 10)
        self.mission_done_pub = self.create_publisher(
            Bool, f"/mission/drone{drone_id}/done", 10)
        self.arming_client = self.create_client(CommandBool, f"{ns}/cmd/arming")
        self.mode_client = self.create_client(SetMode, f"{ns}/set_mode")

        # Only the policy needs these: its own velocity, which is part of the
        # observation, the other drones' positions, which go into its lidar,
        # their velocities and whether they are still flying, for a policy
        # that is told about its neighbours, and a velocity setpoint to fly
        # what it chooses.
        self.vel = (0.0, 0.0, 0.0)
        self.others = {}
        self.others_vel = {}
        self.others_destroyed = {}
        self.decisions = 0
        self.last_decision = None
        self.first_decision = None
        self.next_decision = None
        # One row per decision: time, world position, measured velocity and
        # the velocity commanded, to compare how well each simulator follows
        # the commands (rl/compare_simulators.py).
        self.decision_log = []
        self.velocity_cmd = (0.0, 0.0, 0.0)
        if self.policy is not None:
            # MAVROS reports this in the local frame, whose axes are the
            # world's, so it is already the world-frame velocity.
            self.create_subscription(TwistStamped, f"{ns}/local_position/velocity_local",
                                     self.velocity_cb, sensor_qos)
            for other in range(n_drones):
                if other != drone_id:
                    self.create_subscription(
                        PointStamped, f"/drone_world_position/drone{other}",
                        self.make_other_cb(other), 10)
                    self.create_subscription(
                        TwistStamped, f"/drone_world_velocity/drone{other}",
                        self.make_other_velocity_cb(other), 10)
                    self.create_subscription(
                        Bool, f"/collision_monitor/drone{other}/destroyed",
                        self.make_other_destroyed_cb(other), 10)
            self.velocity_pub = self.create_publisher(
                TwistStamped, f"{ns}/setpoint_velocity/cmd_vel", 10)
            self.get_logger().info(f"Flying with policy {self.policy.describe()}")
            if self.shield is not None:
                self.get_logger().info(f"Safety layer on: {self.shield.describe()}")
            if self.recovery is not None:
                self.get_logger().info("Recovery on: a stuck drone climbs over the boxes")

        self.sent = 0
        self.elapsed = 0.0        # simulated seconds since the run started
        self.sim_now = None       # latest /clock reading, seconds
        self.sim_start = None     # /clock at the first tick
        self.wall_start = time.monotonic()
        self.wall_elapsed = 0.0
        self.last_request = -REQUEST_INTERVAL_S
        self.start_checked = False
        self.climbed = False
        self.outcome = None
        self.was_armed = False
        self.destroyed = False
        self.disarmed_since = None

        self.trajectory = []       # (t, world x, y, z)
        self.travelled = 0.0
        self.last_world = None    # anchor for distance accumulation (smoothed)
        self.smoothed = None      # low-pass filtered position
        self.raw_world = None     # latest raw position, used for reporting

        self.euclidean = math.dist(start, target)
        # This node's own processor time for the flight, loading excluded. The
        # sweep's cpu_time is sampled from the simulator processes after the
        # flight, when this node has already exited, so without this the
        # network's cost would not be measured anywhere.
        self.cpu_start = time.process_time()
        self.timer = self.create_timer(1.0 / SETPOINT_RATE_HZ, self.tick)
        if self.policy is not None:
            self.policy_timer = self.create_timer(1.0 / POLICY_CHECK_HZ, self.policy_tick)

        self.get_logger().info(
            f"Mission: world target ({target[0]:.2f}, {target[1]:.2f}, "
            f"{target[2]:.2f}), local ({self.target_local[0]:.2f}, "
            f"{self.target_local[1]:.2f}, {self.target_local[2]:.2f}), "
            f"Euclidean {self.euclidean:.2f} m"
        )

    def state_cb(self, msg):
        self.state = msg
        if msg.armed:
            self.was_armed = True

    def destroyed_cb(self, msg):
        if msg.data:
            self.destroyed = True

    def clock_cb(self, msg):
        self.sim_now = msg.clock.sec + msg.clock.nanosec * 1e-9

    def velocity_cb(self, msg):
        v = msg.twist.linear
        self.vel = (v.x, v.y, v.z)

    def make_other_cb(self, other_id):
        # The monitors keep publishing a destroyed drone's last position, so a
        # wreck stays in the lidar as an obstacle.
        def cb(msg):
            self.others[other_id] = (msg.point.x, msg.point.y, msg.point.z)
        return cb

    def make_other_velocity_cb(self, other_id):
        def cb(msg):
            v = msg.twist.linear
            self.others_vel[other_id] = (v.x, v.y, v.z)
        return cb

    def make_other_destroyed_cb(self, other_id):
        def cb(msg):
            self.others_destroyed[other_id] = bool(msg.data)
        return cb

    def make_velocity(self, xyz):
        cmd = TwistStamped()
        cmd.header.stamp = self.get_clock().now().to_msg()
        cmd.header.frame_id = "map"
        cmd.twist.linear.x, cmd.twist.linear.y, cmd.twist.linear.z = xyz
        return cmd

    def steer(self):
        """Ask the policy where to go, at the rate it was trained to decide.

        Decisions are due on a fixed grid of simulated time, one every
        decision_dt from the first one, so their average period is the
        trained one even though they can only happen on a timer tick.
        Returns True when a new decision was made.
        """
        if self.next_decision is not None and self.elapsed < self.next_decision:
            return False
        if self.next_decision is None:
            self.first_decision = self.elapsed
            self.next_decision = self.elapsed
        self.next_decision += self.policy.decision_dt
        if self.next_decision <= self.elapsed:
            # More than a whole period was missed (the node was held up), so
            # start the grid again instead of deciding several times at once.
            self.next_decision = self.elapsed + self.policy.decision_dt
        self.last_decision = self.elapsed
        world = tuple(p + s for p, s in zip(self.local_pos, self.start))
        # Every other drone is in the lidar, wrecks included. Only the ones
        # still flying count as neighbours: in training a destroyed drone is
        # gone, and a wreck on the ground must not take a neighbour's place.
        flying = [j for j in self.others if not self.others_destroyed.get(j, False)]
        obs = self.policy.observe(
            world, self.vel, self.target_world, self.boxes,
            list(self.others.values()),
            neighbours=[self.others[j] for j in flying],
            neighbour_velocities=[self.others_vel.get(j, (0.0, 0.0, 0.0)) for j in flying])
        action = self.policy.action(obs)
        what, mode = "-", "policy"
        if self.recovery is not None:
            action, mode = self.recovery.action(self.elapsed, world, action)
            self.recovery_decisions += mode == "recovery"
        if self.shield is not None:
            wrecks = [p for j, p in self.others.items() if self.others_destroyed.get(j, False)]
            action, what = self.shield.filter(
                action, world, self.vel, self.boxes,
                others_pos=[self.others[j] for j in flying],
                others_vel=[self.others_vel.get(j, (0.0, 0.0, 0.0)) for j in flying],
                wrecks=wrecks)
        self.velocity_cmd = tuple(float(c) for c in self.policy.velocity(action))
        self.decisions += 1
        self.decision_log.append((self.elapsed, *world, *self.vel, *self.velocity_cmd, what, mode))
        return True

    def policy_tick(self):
        """Check often whether a decision is due, and send it at once.

        Only used with the simulator's clock. Without it the elapsed time
        moves only on the 20 Hz tick, and so do the decisions.
        """
        if (self.outcome is not None or self.destroyed or not self.climbed
                or self.local_pos is None or self.sim_now is None
                or self.sim_start is None):
            return
        self.elapsed = self.sim_now - self.sim_start
        if self.steer():
            self.velocity_pub.publish(self.make_velocity(self.velocity_cmd))

    @property
    def decision_period(self):
        """Average simulated time between two decisions, or None."""
        if self.decisions < 2:
            return None
        return (self.last_decision - self.first_decision) / (self.decisions - 1)

    def advance_time(self):
        """Update elapsed simulated time and elapsed wall-clock time."""
        self.wall_elapsed = time.monotonic() - self.wall_start

        if self.sim_now is None:
            # Nothing is publishing /clock, so simulated and wall-clock time
            # are assumed to be the same. True whenever the simulator keeps up.
            self.elapsed += 1.0 / SETPOINT_RATE_HZ
            return

        if self.sim_start is None:
            self.sim_start = self.sim_now
        self.elapsed = self.sim_now - self.sim_start

    @property
    def real_time_factor(self):
        if self.wall_elapsed <= 0.0:
            return 0.0
        return self.elapsed / self.wall_elapsed

    def pose_cb(self, msg):
        p = msg.pose.position
        self.local_pos = (p.x, p.y, p.z)
        world = (p.x + self.start[0], p.y + self.start[1], p.z + self.start[2])

        if self.smoothed is None:
            self.smoothed = list(world)
            self.last_world = tuple(world)
        else:
            a = POSITION_SMOOTHING
            self.smoothed = [s + a * (w - s)
                             for s, w in zip(self.smoothed, world)]
            step = math.dist(self.last_world, self.smoothed)
            if step >= MIN_STEP_M:
                self.travelled += step
                self.last_world = tuple(self.smoothed)

        # The reported position stays the raw one; only the distance
        # accumulator uses the smoothed track.
        self.raw_world = world
        self.trajectory.append((self.elapsed, *world))

    def make_setpoint(self, xyz):
        sp = PoseStamped()
        sp.header.stamp = self.get_clock().now().to_msg()
        sp.header.frame_id = "map"
        sp.pose.position.x, sp.pose.position.y, sp.pose.position.z = xyz
        sp.pose.orientation.w = 1.0
        return sp

    def tick(self):
        self.advance_time()

        # Climb straight up first, then fly to the target. Heading for the
        # target from the ground would drag the drone through obstacles at
        # ground level before it has any altitude.
        if not self.climbed:
            setpoint = (0.0, 0.0, TAKEOFF_ALTITUDE)
        else:
            setpoint = self.target_local

        # A destroyed drone is not flown any further, so stop the setpoint
        # stream before publishing anything else this tick.
        if self.destroyed and self.outcome is None:
            self.finish("destroyed")
            return

        # Once the policy has taken over it sends velocities only. Sending a
        # position setpoint as well would have PX4 alternate between the two.
        if self.policy is not None and self.climbed and self.local_pos is not None:
            self.steer()
            self.velocity_pub.publish(self.make_velocity(self.velocity_cmd))
        else:
            self.setpoint_pub.publish(self.make_setpoint(setpoint))
        self.sent += 1

        if not self.start_checked and self.local_pos is not None:
            self.start_checked = True
            x, y, z = self.local_pos
            if (z > START_MAX_HEIGHT or math.hypot(x, y) > START_MAX_OFFSET
                    or self.state.armed):
                self.get_logger().error(
                    f"The drone is not resting at its start point "
                    f"(local position ({x:.1f}, {y:.1f}, {z:.1f}), "
                    f"armed={self.state.armed}). A previous flight's return "
                    f"to home is probably still running. Restart the stack "
                    f"with start_px4_multi.sh before flying again.")
                self.finish("not_at_start")

        if self.sent < PRESTREAM_SETPOINTS:
            return

        # Deadlines are checked before anything that can return early. A
        # mission whose autopilot never answers still has to end by itself.
        # The position check below used to come first, so a drone that never
        # armed never reached the timeout and had to be killed from outside.
        self.check_deadlines()

        if self.state.mode != "OFFBOARD" or not self.state.armed:
            if self.wall_elapsed - self.last_request >= REQUEST_INTERVAL_S:
                self.last_request = self.wall_elapsed
                if self.state.mode != "OFFBOARD":
                    self.request_mode("OFFBOARD")
                else:
                    self.request_arm()

        if self.local_pos is None:
            return

        # An unexpected disarm means PX4 gave up on the flight, typically a
        # failsafe landing it. Waiting for the timeout in that state only costs
        # minutes in a batch sweep, so the run ends here. The grace
        # period lets a collision's "destroyed" message win the race, since a
        # collision disarms the drone too.
        if self.was_armed and not self.state.armed:
            if self.disarmed_since is None:
                self.disarmed_since = self.elapsed
            elif self.elapsed - self.disarmed_since >= DISARM_GRACE_S:
                self.finish("disarmed")
                return
        else:
            self.disarmed_since = None

        if not self.climbed:
            if abs(self.local_pos[2] - TAKEOFF_ALTITUDE) <= TAKEOFF_TOLERANCE:
                self.climbed = True
                self.get_logger().info(
                    f"Reached {TAKEOFF_ALTITUDE:.1f} m, heading for the target.")
            return

        dist = math.dist(self.local_pos, self.target_local)
        if self.sent % 40 == 0:
            w = self.raw_world or (0, 0, 0)
            steering = ""
            if self.policy is not None:
                c, v = self.velocity_cmd, self.vel
                steering = (f" cmd=({c[0]:.2f}, {c[1]:.2f}, {c[2]:.2f}) "
                            f"speed={math.hypot(*v):.2f} m/s decisions={self.decisions}")
                if self.shield is not None:
                    n = self.shield.counts
                    steering += (f" shield changed={n['changed']} hover={n['hover']} "
                                 f"no_safe={n['no_safe']}")
                if self.recovery is not None and self.recovery.cruise is not None:
                    steering += f" recovery cruise={self.recovery.cruise:.1f} m"

            self.get_logger().info(
                f"mode={self.state.mode} armed={self.state.armed} "
                f"world=({w[0]:.1f}, {w[1]:.1f}, {w[2]:.1f}) "
                f"dist={dist:.2f} m travelled={self.travelled:.1f} m "
                f"sim={self.elapsed:.0f} s rtf={self.real_time_factor:.2f}{steering}"
            )

        if dist <= self.tolerance:
            self.finish("reached")

    def check_deadlines(self):
        """End the run if any deadline has passed. finish() does not return."""
        if self.elapsed > self.timeout:
            self.finish("timeout")

        if not self.was_armed and self.elapsed > ARM_DEADLINE_S:
            self.get_logger().error(
                f"Never armed after {self.elapsed:.0f} simulated seconds "
                f"(connected={self.state.connected}, mode='{self.state.mode}'). "
                f"The autopilot is not answering this drone."
            )
            self.finish("not_armed")

        # A simulation that has stopped advancing would never reach the
        # simulated timeout above, so the run would hang forever. This is the
        # only deadline the wall clock decides.
        if self.wall_elapsed > self.wall_timeout:
            self.get_logger().error(
                f"Wall-clock limit reached after {self.wall_elapsed:.0f} s "
                f"with only {self.elapsed:.0f} s simulated "
                f"(real time factor {self.real_time_factor:.2f}). "
                f"The simulator is not keeping up."
            )
            self.finish("stalled")

    def request_mode(self, mode):
        if self.mode_client.service_is_ready():
            req = SetMode.Request()
            req.base_mode = 0
            req.custom_mode = mode
            self.mode_client.call_async(req)
            self.get_logger().info(f"Requested mode {mode}")

    def request_arm(self):
        if self.arming_client.service_is_ready():
            req = CommandBool.Request()
            req.value = True
            self.arming_client.call_async(req)
            self.get_logger().info("Requested arm")

    def finish(self, outcome):
        self.outcome = outcome
        # Tell the monitor the flight is over. Without this it keeps watching
        # while PX4, no longer receiving setpoints, drops out of offboard and
        # flies home, and it then reports a collision that has nothing to do
        # with the mission.
        self.mission_done_pub.publish(Bool(data=True))
        self.write_results()
        self.get_logger().info(
            f"Mission {outcome}: travelled {self.travelled:.2f} m, "
            f"Euclidean {self.euclidean:.2f} m, "
            f"ratio {self.travelled / self.euclidean:.3f}, "
            f"simulated time {self.elapsed:.1f} s in {self.wall_elapsed:.1f} s "
            f"of wall clock (real time factor {self.real_time_factor:.2f})"
        )
        raise SystemExit(0 if outcome == "reached" else 1)

    def write_results(self):
        ratio = self.travelled / self.euclidean if self.euclidean > 0 else 0.0
        w = self.raw_world or (0.0, 0.0, 0.0)
        controller = "straight" if self.policy is None else "policy"
        policy_file = "-" if self.policy is None else str(self.policy.model_file)
        if self.shield is not None:
            s, n = self.shield.settings, self.shield.counts
            shield_lines = (
                f"shield: on\n"
                f"shield_margin: {s.margin:.3f}\n"
                f"shield_drone_margin: {s.drone_margin:.3f}\n"
                f"shield_lookahead: {s.lookahead:.3f}\n"
                f"shield_lag: {s.lag:.3f}\n"
                f"shield_changed: {n['changed']}\n"
                f"shield_hover: {n['hover']}\n"
                f"shield_no_safe: {n['no_safe']}\n")
        else:
            shield_lines = "shield: off\n"
        if self.recovery is not None:
            shield_lines += (f"recovery: on\n"
                             f"recovery_started: {self.recovery.started}\n"
                             f"recovery_decisions: {self.recovery_decisions}\n")
        else:
            shield_lines += "recovery: off\n"
        (self.out_dir / "mission.yaml").write_text(
            f"outcome: {self.outcome}\n"
            f"controller: {controller}\n"
            f"policy: {policy_file}\n"
            f"{shield_lines}"
            f"policy_decisions: {self.decisions}\n"
            f"decision_period: "
            f"{'-' if self.decision_period is None else f'{self.decision_period:.4f}'}\n"
            f"cpu_time: {time.process_time() - self.cpu_start:.2f}\n"
            f"euclidean_distance: {self.euclidean:.3f}\n"
            f"travelled_distance: {self.travelled:.3f}\n"
            f"ratio: {ratio:.3f}\n"
            f"simulation_time: {self.elapsed:.2f}\n"
            f"wall_time: {self.wall_elapsed:.2f}\n"
            f"real_time_factor: {self.real_time_factor:.3f}\n"
            f"clock_source: {'gazebo' if self.sim_now is not None else 'wall'}\n"
            # The times in trajectory.csv count from this /clock reading. Every
            # node starts its count when it starts, so the drones of one run
            # can only be compared at the same moment after adding it.
            f"sim_start: {self.sim_start if self.sim_start is not None else '-'}\n"
            f"final_world_position: {{x: {w[0]:.3f}, y: {w[1]:.3f}, z: {w[2]:.3f}}}\n"
            f"target_world_position: {{x: {self.target_world[0]:.3f}, "
            f"y: {self.target_world[1]:.3f}, z: {self.target_world[2]:.3f}}}\n"
        )
        if self.decision_log:
            # shield: what the safety layer did with the command (unchanged,
            # changed, hover, no_safe), "-" without it. mode: who chose the
            # command, the policy or the recovery.
            with open(self.out_dir / "decisions.csv", "w") as f:
                f.write("t,x,y,z,vx,vy,vz,cmd_x,cmd_y,cmd_z,shield,mode\n")
                for row in self.decision_log:
                    f.write(f"{row[0]:.3f}," + ",".join(f"{v:.3f}" for v in row[1:10])
                            + f",{row[10]},{row[11]}\n")
        with open(self.out_dir / "trajectory.csv", "w") as f:
            f.write("t,x,y,z\n")
            for t, x, y, z in self.trajectory:
                f.write(f"{t:.2f},{x:.3f},{y:.3f},{z:.3f}\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scenario", type=Path, required=True)
    ap.add_argument("--drone-id", type=int, default=0)
    ap.add_argument("--tolerance", type=float, default=0.6)
    ap.add_argument("--timeout", type=float, default=180.0,
                    help="mission timeout in SIMULATED seconds")
    ap.add_argument("--wall-timeout", type=float, default=0.0,
                    help="wall-clock safety limit in seconds "
                         f"(default: {DEFAULT_WALL_TIMEOUT_FACTOR:.0f} x "
                         "--timeout, which allows the simulation to run at a "
                         "fifth of real time)")
    ap.add_argument("--mavros-ns", default="/mavros",
                    help="MAVROS namespace: /mavros for a single drone, "
                         "/uav0, /uav1, ... for multi-drone runs")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--policy", type=Path, default=None,
                    help="fly with a trained policy: an rl/runs/<name> directory "
                         "(uses its best.zip) or a model .zip inside one")
    ap.add_argument("--shield", default=None,
                    help="with --policy: check every command with the safety layer "
                         "(rl/shield.py), a JSON settings file or 'default'")
    ap.add_argument("--recovery", action="store_true",
                    help="with --shield: a stuck drone climbs over the boxes (rl/recovery.py)")
    args = ap.parse_args()
    if args.shield is not None and args.policy is None:
        sys.exit("--shield needs --policy")
    if args.recovery and args.shield is None:
        sys.exit("--recovery needs --shield")

    scenario_file = args.scenario / "scenario.yaml"
    if not scenario_file.exists():
        sys.exit(f"not found: {scenario_file}")

    drones = parse_scenario(scenario_file)
    if args.drone_id >= len(drones):
        sys.exit(f"drone {args.drone_id} not in scenario ({len(drones)} drones)")

    d = drones[args.drone_id]
    out_dir = args.out or args.scenario
    wall_timeout = (args.wall_timeout
                    or args.timeout * DEFAULT_WALL_TIMEOUT_FACTOR)

    policy = boxes = shield = recovery = None
    if args.policy is not None:
        policy = load_policy(args.policy)
        from lidar import boxes_from_scenario
        boxes = boxes_from_scenario(scenario_file)
    if args.shield is not None:
        from shield import Shield, ShieldSettings
        shield = Shield(ShieldSettings.load(args.shield), decision_dt=policy.decision_dt,
                        speed_xy=policy.speed_xy, speed_z=policy.speed_z,
                        radius=policy.radius)
    if args.recovery:
        from recovery import Recovery
        recovery = Recovery(d["target"], boxes, shield.settings.margin, radius=policy.radius)

    rclpy.init()
    node = MissionRunner(d["start"], d["target"], args.tolerance,
                         args.timeout, wall_timeout, out_dir,
                         args.mavros_ns, args.drone_id, n_drones=len(drones),
                         policy=policy, boxes=boxes, shield=shield, recovery=recovery)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        if node.outcome is None:
            node.outcome = "interrupted"
            node.write_results()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
