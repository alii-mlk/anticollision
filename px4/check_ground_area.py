#!/usr/bin/env python3
"""Check recorded Gazebo flights for touching the ground or leaving the area.

The collision monitor (collision_monitor_3d.py) only looks at the boxes and at
the other drones. In MuJoCo a flight also counts as a crash when the drone
touches the ground or leaves the area (rl/env.py), so for Gazebo this is
checked afterwards, from the recorded path of every drone, with the same rule:

  ground   the drone's sphere (radius 0.35 m) reaches z = 0 after the climb
  area     the centre is more than 15 m from the middle along x or y, or
           higher than 12 m

Every drone starts on the ground, so the ground is only checked once it has
climbed above 2.2 m. The path ends when the mission ends, so the fall of a
destroyed drone is not in it.

Plain Python without packages. Batches are the folders of run_batch_3d.py.

Usage:
  python3 check_ground_area.py runs3d/batch_A runs3d/batch_B ...
  python3 check_ground_area.py runs3d/batch_A --out report.txt
"""

import argparse
import csv
import re
from pathlib import Path

RADIUS = 0.35       # m, the drone's sphere, as in collision_monitor_3d.py
AREA = 15.0         # m, |x| and |y|: BOUNDS + OUT_MARGIN in rl/env.py
CEILING = 12.0      # m
CLIMBED = 2.2       # m, the climb goes to about 3 m


def path_of(drone_dir):
    """(t, x, y, z) rows. When a node first gets the simulator's clock its
    count starts again from zero; only the rows after that are kept."""
    with open(drone_dir / "trajectory.csv") as f:
        rows = [tuple(map(float, r)) for r in list(csv.reader(f))[1:]]
    restart = max((j for j in range(1, len(rows)) if rows[j][0] < rows[j - 1][0]),
                  default=0)
    return rows[restart:]


def outcome_of(drone_dir):
    mission = drone_dir / "mission.yaml"
    if not mission.exists():
        return "unknown"
    m = re.search(r"^outcome: (\S+)", mission.read_text(), re.M)
    return m.group(1) if m else "unknown"


def check(rows):
    """(lowest gap to the ground after the climb, its time, problems)."""
    climbed = next((j for j, r in enumerate(rows) if r[3] > CLIMBED), None)
    problems = []
    lowest, when = None, None
    if climbed is not None:
        t, _, _, z = min(rows[climbed:], key=lambda r: r[3])
        lowest, when = z - RADIUS, t
        touch = next((r for r in rows[climbed:] if r[3] <= RADIUS), None)
        if touch:
            problems.append(f"touched the ground at {touch[0]:.1f} s")
    out = next((r for r in rows
                if abs(r[1]) > AREA or abs(r[2]) > AREA or r[3] > CEILING), None)
    if out:
        problems.append(f"left the area at {out[0]:.1f} s "
                        f"({out[1]:.1f}, {out[2]:.1f}, {out[3]:.1f})")
    return lowest, when, problems


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("batches", type=Path, nargs="+")
    ap.add_argument("--out", type=Path, default=None,
                    help="also write the report to this file")
    args = ap.parse_args()

    lines, total, found = [], 0, 0
    for batch in args.batches:
        drones = sorted(batch.glob("n*/run/drone*/trajectory.csv"))
        if not drones:
            raise SystemExit(f"no recorded paths in {batch}")
        lowest, not_climbed, notes = None, 0, []
        for file in drones:
            d = file.parent
            name = f"{d.parent.parent.name} {d.name}"
            gap, when, problems = check(path_of(d))
            if gap is None:
                not_climbed += 1
            elif lowest is None or gap < lowest[0]:
                lowest = (gap, when, name)
            notes += [f"    {name}: {p} (outcome: {outcome_of(d)})" for p in problems]
        total += len(drones)
        found += len(notes)
        lines.append(f"{batch.name}: {len(drones)} drones, {len(notes)} problems, "
                     f"lowest after the climb {lowest[0]:.2f} m above the ground "
                     f"({lowest[2]}, {lowest[1]:.1f} s)")
        if not_climbed:
            lines.append(f"    {not_climbed} drones never climbed above {CLIMBED} m")
        lines += notes
    lines.append(f"\n{total} drones checked, {found} problems")
    text = "\n".join(lines) + "\n"
    print(text, end="")
    if args.out:
        args.out.write_text(text)
        print(f"-> {args.out}")


if __name__ == "__main__":
    main()
