# APEX

**An autonomous RC car simulator you can pause at any steering decision.** Every 80 ms, a Python controller reads 31 noisy LiDAR beams, scores 63 possible trajectories, and executes the first step of the lowest-cost path.

[Download the interactive replay](https://raw.githubusercontent.com/Rithvik21/apex/main/index.html) · [Controller](apex.py) · [Validation data](validation.json) · [Tests](test_apex.py)

![APEX at the turn on course 13. Blue rays measure the lane, violet curves show possible paths, and mint marks the selected path.](preview.svg)

## Inspect a decision

Download [index.html](https://github.com/Rithvik21/apex/raw/refs/heads/main/index.html) and open it in a current browser. The file includes eight courses in both speed modes and works offline. If the browser shows the source, save it as HTML first.

Start on **course 013, step 52**. The car has just cleared one drum and needs to pass below the next. Hover over the control cost grid to see where each alternative would take it. The white cell is the controller’s choice. The orange rings around the obstacles show the extra room the car needs.

- Switch between **Fixed speed** and **Adaptive** at the same distance along the course.
- Click the course overview or speed graph to jump to a location. Use the arrow buttons to step by 80 ms.
- Toggle the LiDAR rays and candidate paths independently. The bright dots mark noisy returns.
- Read **Step gap** as the smallest footprint clearance during the next executed step. **Min gap** covers the entire run.

The replay draws trajectories exported by the Python simulator, rounded to the nearest centimeter. It never recomputes the driving policy in JavaScript.

## What changes when the car can brake?

On 100 held-out courses, adaptive control reduced median completion time by **1.20 seconds (8.8%)**. The median minimum clearance decreased by **1.4 cm**. Both modes finished every course in this experiment.

| Courses | Policy | Finished | Median time | Median minimum clearance |
|:--|:--|--:|--:|--:|
| [Development, seeds 0–99](benchmark.json) | Fixed | 100/100 | 13.60 s | 36.5 cm |
| | Adaptive | 100/100 | 12.32 s | 34.8 cm |
| [Validation, seeds 200–299](validation.json) | Fixed | 100/100 | 13.60 s | 36.2 cm |
| | Adaptive | 100/100 | 12.40 s | 34.8 cm |

Each pair shares a course and a seeded noise sequence. Each 40 m lane is 4.8 m wide and contains eight circular obstacles. Their radii range from 0.36 to 0.68 m. Centers have up to 0.55 m of longitudinal jitter and 1.25 m of lateral offset from the centerline. A run ends at the first step with a collision, a finish, or 240 steps (19.2 s). Collision takes precedence. Times are simulated, quantized in 80 ms increments.

## Run it locally

Python 3.10+ and NumPy. The recorded experiment used Python 3.12 and NumPy 2.3.5.

```bash
git clone https://github.com/Rithvik21/apex.git
cd apex
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python apex.py --seed 13 --mode adaptive
```

Generate a new replay with custom courses and 5 cm range noise. Open the resulting HTML directly.

```bash
python replay.py 4 19 72 --noise 0.05 --output experiment.html
```

Reproduce the two experiments, export frame-level data, or rebuild the graphics.

```bash
python apex.py --benchmark 100 --seed 0 --output dev-rerun.json
python apex.py --benchmark 100 --seed 200 --output validation-rerun.json
python apex.py --mode fixed --seed 13 --output trace.json
python replay.py
python figure.py
```

## How it works

1. **Sense.** Ray–circle and ray–wall intersections return the closest hit in a 180° field of view. The sensor clips at 7 m and adds independent Gaussian noise (σ = 2.5 cm) to hits. The planner projects five scans into world coordinates using the vehicle pose. It knows the lane boundaries but receives no obstacle positions.
2. **Predict.** A kinematic bicycle with a 0.32 m wheelbase rolls each command forward for 12 steps (0.96 s). Each rollout holds steering for four steps, then steers back toward the lane heading. This gives the controller a way to anticipate the exit from a turn. Only the first step is executed before the next scan.
3. **Choose.** Fixed mode samples 63 steering angles at 3 m/s. Adaptive mode samples 21 angles at each of three reachable speeds between 1.8 and 4.8 m/s. Both cover ±0.31 rad. The score rewards forward progress and penalizes low clearance, centerline deviation, heading error, and steering changes. Adaptive mode also tracks a braking-distance speed target and penalizes high lateral acceleration.
4. **Audit.** The simulator checks a 0.25 m radius disk centered at the rear axle against the true course at 16 substeps per command. This independent check catches collisions between planner samples. See [the implementation](apex.py) for all weights and assumptions.

### Limits

This is a 2D simulation with static obstacles, perfect localization, and idealized steering. The circular footprint approximates the car. It has no tire slip, sensor latency, moving objects, or hardware tests. Substep sampling is approximate. The two modes use different steering resolutions, so the comparison measures the policies as a whole. The results apply to this course distribution and do not establish real-world safety.
