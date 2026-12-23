# The single-drone policy flown again in Gazebo (2026-12-10)

The October policy (trained with one drone, stage 3) was flown in Gazebo
before the decision timing was fixed, and never with 4 drones. All the other
controllers of the final comparison have the fixed timing and were flown with
1 to 4 drones. So the October policy was flown again on the same 100 scenarios,
deciding every 0.104 s, to compare the five controllers of the thesis under
the same conditions.

The policy is `results/2026-10-19_rl_sweep/model/best.zip`, the checkpoint
after 1,000,000 decisions of a training run of 2 million. It was not trained
again. It flies alone, without the safety layer and the recovery.

```
./run_batch_3d.py --n 4 8 12 16 20 --k 1 2 3 --seeds 1 2 3 4 5 --timeout 180 \
    --policy ../results/2026-10-19_rl_sweep/model
./run_batch_3d.py --n 4 8 12 16 20 --k 4 --seeds 1 2 3 4 5 --timeout 180 \
    --policy ../results/2026-10-19_rl_sweep/model
python3 compute_metrics_3d.py runs3d/<batch>
python3 check_ground_area.py runs3d/<batch>
```

Source batches (gitignored): `px4/runs3d/batch_20261210_040551_single` (75
runs) and `px4/runs3d/batch_20261210_030239_k4_single` (25 runs, one of them
flown a second time because the boxes were not created on the first try).

## Result

| controller | 1 to 3 drones | 4 drones |
|---|--:|--:|
| flying straight | 74 of 150 (49.3%) | 49 of 100 |
| **single-drone policy** | **133 of 150 (88.7%) [82.6, 92.8]** | **88 of 100 [80.2, 93.0]** |
| final policy | 147 of 150 (98.0%) | 92 of 100 |
| with the safety layer | 149 of 150 (99.3%) | 97 of 100 |
| with the layer and the recovery | 150 of 150 | 100 of 100 |

In brackets the 95% Wilson interval. The 29 drones that did not arrive all hit
a box (17 and 12). No two drones touched; the closest two drones were 1.60 m
apart, centre to centre, with 4 drones, and 2.52 m with 2 and 3.

The same drone in the same scenario: against flying straight the policy saved
100 drones and lost 2. Against this policy, the final policy saved 24 and lost
6 (McNemar p = 0.001). With 4 drones alone it is 9 and 5, which is not enough
to tell the two apart (p = 0.42). All the comparisons are in
`results/tables/24_five_controllers_drone_by_drone.csv`.

Every drone decided every 0.1042 to 0.1044 s. The real time factor was 0.99 on
average with 1 to 3 drones and 0.89 with 4, and the lowest of one run was 0.60.

## Against the October sweep

The October sweep had 135 of 150 with a decision every 0.15 s. Drone by drone,
146 of the 150 have the same outcome: 3 arrived only in October and 1 only
now. One of those 3 should not have counted as an arrival: in run n20_k3_s1
the third drone (`drone2`) touched the ground after 18.1 s, bounced back and
still reached its target. The collision monitor only checks the boxes and the
other drones, so it did not see this (next section). Counted as a crash, as in
MuJoCo, October is 134 of 150.

## The ground and the edges of the area

In MuJoCo a flight also ends as a crash when the drone touches the ground or
leaves the area. The collision monitor in Gazebo does not check these two, so
`px4/check_ground_area.py` checks them afterwards from the recorded path of
every drone, with the same rule. `ground_check.txt` is its report for the ten
batches of the table above (1,250 drones): nobody touched the ground after the
climb and nobody left the area. `ground_check_october.txt` is the October
sweep with the one drone described above.

## Files

| | |
|:--|:--|
| `policy/` | 75 runs with 1 to 3 drones: `metrics.csv`, `drones.csv`, `summary.txt` |
| `k4_policy/` | 25 runs with 4 drones, the same three files |
| `separation.csv`, `separation_k4.csv` | the closest distance between two drones per run, next to the straight batches (`compare_sweeps_3d.py --separation`) |
| `ground_check.txt`, `ground_check_october.txt` | the reports of `check_ground_area.py` |
