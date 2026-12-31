"""Export paired, self-contained replays from the same controller used by the CLI."""
import argparse
import gzip
import base64
import json
from pathlib import Path
import numpy as np
from apex import MODES, simulate, commands, predict, DT, BEAMS, WHEELBASE, RADIUS, HALF_WIDTH, LENGTH

ROOT = Path(__file__).resolve().parent
SEEDS = [13, 7, 10, 36, 42, 88, 138, 194]


def compact(value):
    if isinstance(value, (float, np.floating)):
        return round(float(value), 5)
    if isinstance(value, (tuple, list)):
        return [compact(v) for v in value]
    if isinstance(value, dict):
        return {k: compact(v) for k, v in value.items()}
    return value


def replay(seed, mode, noise):
    run = simulate(seed, mode, True, noise)
    for frame in run["frames"]:
        speed, steer = commands(mode, frame["state"][3])
        # Export the exact rollouts, delta-encoded relative to the rear axle in cm.
        # The browser only draws, it never runs a second implementation of MPC.
        x, y, _ = predict(frame["state"], speed, steer)
        rel = np.stack([x-frame["state"][0], y-frame["state"][1]], axis=-1)
        frame["paths"] = np.rint(rel*100).astype(int).reshape(63, -1).tolist()
        frame["hit"] = [i for i, h in enumerate(frame["hit"]) if h]
        frame["choices"] = np.unique(speed).tolist()
    return compact(run)


def export(seeds, noise, output):
    data = dict(dt=DT, beams=BEAMS.tolist(), radius=RADIUS, width=2*HALF_WIDTH,
                length=LENGTH, wheelbase=WHEELBASE, seeds=seeds,
                runs=[{m: replay(seed, m, noise) for m in MODES} for seed in seeds])
    payload = json.dumps(data, allow_nan=False, separators=(',', ':'))
    packed = base64.b64encode(gzip.compress(payload.encode(), compresslevel=6, mtime=0)).decode()
    html = (ROOT/'dashboard.html').read_text(encoding='utf-8')
    output.write_text(html.replace('/*REPLAY_DATA*/null', json.dumps(packed)), encoding='utf-8')


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('seeds', nargs='*', type=int, default=SEEDS)
    p.add_argument('--noise', type=float, default=0.025, help="Range noise standard deviation (m)")
    p.add_argument('--output', type=Path, default=Path('index.html'))
    args = p.parse_args()
    if min(args.seeds) < 0 or args.noise < 0:
        p.error("Seeds and noise must be nonnegative")
    export(args.seeds, args.noise, args.output)
    print(f"Open {args.output} in your browser")
