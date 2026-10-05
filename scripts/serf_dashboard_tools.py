"""Adapters for Dipraj's SERF demo; no ROS imports or flight commands."""
from pathlib import Path
import argparse
import csv
import pickle
import numpy as np


def preview_routes(data):
    paths = [np.asarray(p, dtype=float) for p in data['quicknav_paths']]
    offset = np.asarray(data.get('offset_used', [0, 0, 0]), dtype=float)
    if offset.shape != (3,) or not np.isfinite(offset).all():
        raise ValueError('Invalid offset_used')
    if not paths or any(p.ndim != 2 or p.shape[1] != 3 or not len(p) or not np.isfinite(p).all() for p in paths):
        raise ValueError('Expected nonempty finite Nx3 QuickNav routes')
    shifted = np.linalg.norm(offset[:2]) > 1e-9 and min(np.min(p[:, :2]) for p in paths) >= -1e-6
    out = []
    for p in paths:
        q = p.copy() - offset if shifted else p.copy()
        q[:, :2] = np.clip(q[:, :2], -60, 60)
        q[:, 2] = np.clip(q[:, 2], 0, 300)
        out.append(q)
    return out


def rows(path):
    return [line.split() for line in path.read_text().splitlines() if line.strip() and not line.lstrip().startswith('#')]


def prepare(root):
    points = np.array([[float(x) for x in row[-3:]] for row in rows(root/'data/points/waypoints_serf_demo.txt')])
    obstacle_rows = rows(root/'data/obstacles/obstacles_serf_demo.txt')
    centers, sizes, footprints = [], [], []
    for r in obstacle_rows:
        x, y, ground = map(float, r[1:4])
        height, footprint = map(float, r[5:7])
        centers.append([x, y, ground + height/2]); sizes.append(height/2); footprints.append(footprint)
    if points.shape != (50, 3) or len(centers) != 13 or not np.isfinite(points).all():
        raise ValueError('Unexpected demo input layout; inspect source text before generating')
    obstacles = dict(obstacle_xyz=np.array(centers), obs_size=np.array(sizes),
                     obs_ground_anchored=np.ones(len(centers), dtype=bool), obs_footprint_size=np.array(footprints))
    for relative, data in [('data/points/points_serf_demo.pkl', points), ('data/obstacles/obstacles_serf_demo.pkl', obstacles)]:
        path = root/relative
        # Preserve existing inputs: only reconstruct files omitted from the ZIP.
        if path.exists():
            print('Kept existing:', path)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open('wb') as f: pickle.dump(data, f, protocol=4)
            print('Created:', path)
    print('Demo: 50 screenshot-derived points, 13 obstacle boxes. Not surveyed KML or OctoMap.')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('action', choices=['prepare','logs'])
    ap.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1]); args=ap.parse_args()
    if args.action == 'prepare': prepare(args.root)
    else:
        files = sorted((args.root/'results_csv_serf_demo').glob('*_summary.csv'), key=lambda p:p.stat().st_mtime)
        if not files: raise SystemExit('No completed executor summary CSV found yet.')
        print(files[-1])
        with files[-1].open(newline='') as f:
            for row in csv.DictReader(f):
                for k,v in row.items(): print(f'{k}: {v}')
        print('Executor summaries are not independent proof of collision-free flight or complete pose logs.')

if __name__ == '__main__': main()
