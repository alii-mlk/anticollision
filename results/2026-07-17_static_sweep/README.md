# Static-obstacle sweep (2026-07-17)

Stage 1, Nav2 in 2D. 48 runs: N obstacles in {1, 2, 4, 6, 8, 10}, 8 seeds
each, random start and goal (gen_scenario.py defaults), Nav2 configured so the
final heading does not matter (see nav2/nav2_params.yaml).

Source batch: nav2/runs/batch_20260717_184042 (gitignored, the scenarios can be
made again from the seeds). 7 of the 48 runs failed the first time with
timeout errors inside Nav2. The cause was the small amount of RAM in the
virtual machine: when it ran out of memory, the simulation froze for a moment
and Nav2's internal service calls timed out. I raised a Nav2 timeout parameter
(default_server_timeout) and ran those runs again with the same seeds and
settings (batches batch_20260717_193201, _193419, _193653 and _194335; n4_s6
timed out once more and reached the goal on the next try). No run failed
because of navigation.

Result: 48 of 48 reached the goal, with 0 collisions. Navigation time and the
path/Euclidean ratio grow with N, and the minimum clearance to an obstacle
(from the edge of the drone, a disc of radius 0.3 m) falls to about 0.37 m
(the costmap inflation radius of 0.8 m is what keeps this margin). With few
obstacles the mean ratio is slightly below 1 (0.98 with N = 1): a run ends
when the drone is within 0.3 m of the goal (xy_goal_tolerance), and on 31 of
the 48 runs the flown path is 0.13 to 0.30 m shorter than the straight line. The numbers are in summary.txt and metrics.csv, the plots in
plots/.
