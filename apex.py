"""APEX: a deterministic, planar RC car simulator. SI units, angles in radians."""
import argparse
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np

DT = 0.08
LENGTH = 40.0
HALF_WIDTH = 2.4
WHEELBASE = 0.32
RADIUS = 0.25   # circular footprint about the rear axle
RANGE = 7.0
BEAMS = np.deg2rad(np.linspace(-90, 90, 31))
NOISE = 0.025
LIMIT = 240
MODES = ("fixed", "adaptive")


def course(seed):
    """Eight drums, jittered longitudinally and laterally, with room to pass."""
    rng = np.random.default_rng(seed)
    return np.column_stack((np.linspace(4, 37, 8) + rng.uniform(-0.55, 0.55, 8),
                            rng.uniform(-1.25, 1.25, 8), rng.uniform(0.36, 0.68, 8)))


def lidar(state, drums, rng, noise=NOISE):
    """Raycast against walls and circles. Report range and a hit mask."""
    x, y, yaw, _ = state
    ray = yaw + BEAMS
    dx, dy = np.cos(ray), np.sin(ray)
    walls = (HALF_WIDTH - np.sign(dy)*y) / np.maximum(abs(dy), 1e-12)
    ox, oy, radius = drums.T[:, :, None]
    along = (ox-x)*dx + (oy-y)*dy
    disc = radius**2 - ((ox-x)*dy - (oy-y)*dx)**2
    near = along - np.sqrt(np.maximum(0, disc))
    depths = np.where((disc >= 0) & (near >= 0), near, np.inf)
    ranges = np.minimum(walls, depths.min(axis=0, initial=np.inf))
    hit = ranges < RANGE
    measured = np.clip(ranges + rng.normal(0, noise, len(ray)), 0, RANGE)
    return np.where(hit, measured, RANGE), hit


def bicycle(state, speed, steer, times):
    """Closed form bicycle arcs for constant commands, including zero curvature."""
    x, y, yaw, _ = state
    distance = np.asarray(speed)[..., None] * times
    angle = distance * np.tan(np.asarray(steer)[..., None]) / WHEELBASE
    chord = distance * np.sinc(angle / (2*np.pi))
    return (x + chord*np.cos(yaw + angle/2), y + chord*np.sin(yaw + angle/2),
            yaw + angle)


def commands(mode, speed):
    if mode == "fixed":
        return np.full(63, 3.), np.linspace(-0.31, 0.31, 63)
    if mode != "adaptive":
        raise ValueError("Expected fixed or adaptive")
    speeds = np.linspace(max(1.8, speed-5*DT), min(4.8, speed+3*DT), 3)
    return np.repeat(speeds, 21), np.tile(np.linspace(-0.31, 0.31, 21), 3)


def predict(state, speeds, steering):
    """Hold the command for 0.32 s, then unwind toward the lane heading."""
    x, y, yaw, _ = state
    ds = speeds * DT
    xs, ys, angles = [], [], []
    for tick in range(12):
        delta = steering if tick < 4 else np.clip(-0.48*yaw, -0.31, 0.31)
        turn = ds * np.tan(delta) / WHEELBASE
        chord = ds * np.sinc(turn/(2*np.pi))
        x = x + chord*np.cos(yaw + turn/2)
        y = y + chord*np.sin(yaw + turn/2)
        yaw = yaw + turn
        xs.append(x)
        ys.append(y)
        angles.append(yaw)
    return np.array(xs).T, np.array(ys).T, np.array(angles).T


class Planner:
    """Finite-control-set MPC with perfect localization and short scan memory."""

    def __init__(self, mode):
        self.mode = mode
        self.previous = 0.
        self.memory = []

    def choose(self, state, ranges, hit):
        x, y, yaw, speed = state
        ray = yaw + BEAMS[hit]
        points = np.column_stack((x + ranges[hit]*np.cos(ray), y + ranges[hit]*np.sin(ray)))
        self.memory = self.memory[-4:] + [points]
        cloud = np.vstack(self.memory)
        # Lane geometry is known. Only LiDAR supplies obstacle information.
        cloud = cloud[(cloud[:, 0] > x-0.4) & (cloud[:, 0] < x+4.7)
                      & (abs(cloud[:, 1]) < HALF_WIDTH-0.10)]
        speeds, steering = commands(self.mode, speed)
        tx, ty, heading = predict(state, speeds, steering)
        gap = HALF_WIDTH - abs(ty)
        if len(cloud):
            d2 = (tx[..., None]-cloud[:, 0])**2 + (ty[..., None]-cloud[:, 1])**2
            gap = np.minimum(gap, np.sqrt(d2.min(axis=2)))
        clearance = gap.min(axis=1) - RADIUS
        # A larger buffer at speed accounts for sampling gaps and sparse beams.
        cost = (100*np.maximum(0, 0.18-clearance)**2
                + 12*np.maximum(0, 0.42-clearance)**2
                + 0.15*ty[:, -1]**2 + 0.9*heading[:, -1]**2
                + 1.4*(steering-self.previous)**2 - 1.3*(tx[:, -1]-x))
        if self.mode == "adaptive":
            # Slow down when the scan shows a short clear corridor ahead.
            # The target grows with available braking distance, v² = 2 a d.
            forward = ranges*np.cos(BEAMS)
            in_lane = hit & (abs(ranges*np.sin(BEAMS)) < 0.82)
            free = max(0., forward[in_lane].min(initial=RANGE) - RADIUS)
            target = np.clip(np.sqrt(2*3.8*free), 2.2, 4.8)
            lateral = speeds**2 * abs(np.tan(steering)) / WHEELBASE
            cost += 1.6*(speeds-target)**2 + 0.025*np.maximum(0, lateral-6)**2
        best = int(cost.argmin())
        self.previous = steering[best]
        return speeds[best], steering[best], best, cost


def truth_gap(xs, ys, drums):
    """Independent collision audit against the actual course, never used by MPC."""
    ox, oy, radius = drums.T[:, :, None]
    gap = np.hypot(xs-ox, ys-oy) - radius
    return float(min(gap.min(initial=np.inf), HALF_WIDTH-abs(ys).max())-RADIUS)


def simulate(seed=0, mode="adaptive", record=False, noise=NOISE):
    drums = course(seed)
    rng = np.random.default_rng([seed, 314159])
    state = (0., 0., 0., 3.)
    planner = Planner(mode)
    frames = []
    status = "timeout"
    minimum = math.inf
    times = np.linspace(DT/16, DT, 16)
    for step in range(LIMIT):
        ranges, hit = lidar(state, drums, rng, noise)
        speed, steer, best, cost = planner.choose(state, ranges, hit)
        xs, ys, angles = bicycle(state, speed, steer, times)
        gap = truth_gap(xs, ys, drums)
        minimum = min(minimum, gap)
        if record:
            frames.append(dict(state=state, ranges=ranges.tolist(), hit=hit.tolist(),
                               best=best, costs=cost.tolist(), speed=speed, steer=steer, gap=gap))
        state = (xs[-1], ys[-1], angles[-1], speed)
        if gap <= 0:
            status = "collision"
            break
        if state[0] >= LENGTH:
            status = "finished"
            break
    result = dict(seed=seed, mode=mode, status=status, seconds=round((step+1)*DT, 3),
                  min_gap=round(minimum, 5), steps=step+1, distance=round(float(state[0]), 3))
    if record:
        result.update(frames=frames, end=state, drums=drums.tolist(), noise=noise)
    return result


def benchmark(count, start=0):
    rows = []
    for mode in MODES:
        before = perf_counter()
        runs = [simulate(seed, mode) for seed in range(start, start+count)]
        rows.extend(runs)
        ok = [r for r in runs if r["status"] == "finished"]
        median = np.median([r["seconds"] for r in ok]) if ok else math.nan
        print(f"{mode}: {len(ok)}/{count} finished, median {median:.2f} s, "
              f"{perf_counter()-before:.2f} s wall time", flush=True)
        print("Failures:", [(r["seed"],r["status"],r["distance"]) for r in runs if r not in ok][:12])
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--mode", choices=MODES, default="adaptive")
    parser.add_argument("--benchmark", type=int, metavar="N")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.seed < 0 or (args.benchmark is not None and args.benchmark <= 0):
        parser.error("Seed must be nonnegative and count must be positive")
    if args.benchmark:
        data = benchmark(args.benchmark, args.seed)
    else:
        data = simulate(args.seed, args.mode, bool(args.output))
        print({k: v for k, v in data.items() if k not in ("frames", "drums", "end")})
    if args.output:
        args.output.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n", encoding="utf-8")
