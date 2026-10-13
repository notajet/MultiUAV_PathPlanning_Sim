#!/usr/bin/env python3
"""
DECKGA_QuickNav.py

Takes an already-computed DECK-GA output pickle (deckga_ros2/data/deckga_output.pkl,
produced separately by DECK_GA.py / generate_deckga_output.py) plus a synthetic
obstacle pickle (data/obstacles/generate_obstacles_xyz.py), runs QuickNav 3D's
apply_quicknav() per UAV path, and writes a merged output pickle.

Does NOT re-run DCKmeans/GA - this is a downstream step consuming DECK-GA's
existing output, so nothing about the DECK-GA pipeline itself needs to change.

Schema written (additive - every key already in deckga_output.pkl is carried
through unchanged except final_lengths, which is recomputed post-QuickNav):
  - deckga_paths, centroids, offset_used, num_uavs, num_points, points_file
    (DECK-GA's own fields, copied through as-is; points_file only if present)
  - raw_lengths, dega_lengths (copied through unchanged - QuickNav runs after
    DEGA and does not affect these two pipeline stages)
  - quicknav_paths      : list of Nx3 arrays, per-UAV path after obstacle avoidance
  - obstacle_xyz, obs_size : the obstacle data used
  - obs_ground_anchored, obs_footprint_size : optional (present only if the
                           obstacles pkl had them - see generate_obstacles_on_path.py's
                           --ground_anchored_fraction). Absent/all-False = identical
                           to pre-ground-anchoring behavior.
  - detected_indices    : list of lists (per UAV) - indices into obstacle_xyz whose
                           cube intersects the ORIGINAL (pre-QuickNav) DECK-GA path.
                           Note: this is a single upfront obstacle_detection() pass
                           against the original path, not a re-implementation of
                           apply_quicknav's internal iterative re-detection (which
                           can expose additional obstacles after a reroute) - kept
                           this way so apply_quicknav is used as a ported black box,
                           no logic duplicated/changed. Report if you need the
                           iteration-aware count instead.
  - final_lengths       : path length of quicknav_paths per UAV (NEW value -
                           overwrites deckga_output.pkl's copy, which was just a
                           duplicate of dega_lengths since DECK-GA alone has no
                           further optimization step)

Run example:
  python3 DECKGA_QuickNav.py \\
    --deckga_pkl deckga_ros2/data/deckga_output.pkl \\
    --obstacles_pkl data/obstacles/obstacles_seed7_n8.pkl \\
    --out_pkl deckga_quicknav_ros2/data/deckga_quicknav_output.pkl
"""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path
from typing import List

import numpy as np

from QuickNav import apply_quicknav
from QuickNav_detection_3D import obstacle_detection

REPO_ROOT = Path(__file__).resolve().parents[1]


def calculate_path_distance(path: np.ndarray) -> float:
    path = np.asarray(path, dtype=float)
    if len(path) < 2:
        return 0.0
    return float(np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1)))


def main() -> None:
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--deckga_pkl", default=str(REPO_ROOT / "deckga_ros2" / "data" / "deckga_output.pkl"))
    ap.add_argument("--obstacles_pkl", required=True)
    ap.add_argument("--out_pkl", default=str(REPO_ROOT / "deckga_quicknav_ros2" / "data" / "deckga_quicknav_output.pkl"))
    ap.add_argument("--max_iterations", type=int, default=10, help="Passed through to apply_quicknav()")
    args = ap.parse_args()

    deckga_path = Path(args.deckga_pkl)
    obstacles_path = Path(args.obstacles_pkl)
    out_path = Path(args.out_pkl)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with deckga_path.open("rb") as f:
        deckga = pickle.load(f)

    with obstacles_path.open("rb") as f:
        obs = pickle.load(f)

    deckga_paths: List[np.ndarray] = [np.asarray(p, dtype=float) for p in deckga["deckga_paths"]]
    obstacle_xyz = np.asarray(obs["obstacle_xyz"], dtype=float)
    obs_size = np.asarray(obs["obs_size"], dtype=float)

    obs_ground_anchored = np.asarray(
        obs.get("obs_ground_anchored", np.zeros(len(obstacle_xyz), dtype=bool)), dtype=bool
    )
    obs_footprint_size = obs.get("obs_footprint_size")
    if obs_footprint_size is not None:
        obs_footprint_size = np.asarray(obs_footprint_size, dtype=float)

    print("\n--- INPUT ---")
    print("DECK-GA pkl :", deckga_path)
    print("Obstacles pkl:", obstacles_path)
    print("Num UAVs    :", len(deckga_paths))
    print("Num obstacles:", len(obstacle_xyz))

    quicknav_paths: List[np.ndarray] = []
    detected_indices: List[List[int]] = []
    final_lengths: List[float] = []

    for i, path in enumerate(deckga_paths):
        # Detected against the ORIGINAL DECK-GA path only (see module docstring).
        _, new_ob, _ = obstacle_detection(path, obstacle_xyz, obs_size, visualize=False)
        idxs = sorted({
            int(idx)
            for ob in new_ob
            for idx in np.where(np.all(np.isclose(obstacle_xyz, ob, atol=1e-6), axis=1))[0]
        })
        detected_indices.append(idxs)

        safe_path = apply_quicknav(
            path, obstacle_xyz, obs_size,
            obs_ground_anchored=obs_ground_anchored,
            obs_footprint_size=obs_footprint_size,
            max_iterations=args.max_iterations,
        )

        # The closed-loop-restoration workaround that used to live here (re-appending
        # path[-1] after apply_quicknav() returned, since its internal dedup drops a closed
        # tour's closing point as a "duplicate" of path[0]) has MOVED inside
        # apply_quicknav() itself, in QuickNav.py - not removed, relocated. Doing it there,
        # before that function's own final cross-obstacle verification pass runs, means the
        # closing leg now actually gets checked/resolved against obstacles using the same
        # proven logic as every other segment - it never was here, which let a closing leg
        # clip clean through an already-resolved obstacle with zero warning (confirmed on
        # real data, SERF demo, 2026-10-01). See QuickNav.py's apply_quicknav() for the fix.

        quicknav_paths.append(safe_path)
        final_len = calculate_path_distance(safe_path)
        final_lengths.append(final_len)

        print(f"\n--- UAV {i} ---")
        print(f"  Obstacles detected (original path): {len(idxs)} -> {idxs}")
        print(f"  DEGA length : {deckga['dega_lengths'][i]:.3f}")
        print(f"  Final length (post-QuickNav): {final_len:.3f}")

    out = {
        # DECK-GA's own fields, carried through unchanged
        "deckga_paths": deckga_paths,
        "centroids": deckga.get("centroids"),
        "offset_used": deckga.get("offset_used"),
        "num_uavs": deckga.get("num_uavs", len(deckga_paths)),
        "num_points": deckga.get("num_points"),
        "raw_lengths": deckga["raw_lengths"],
        "dega_lengths": deckga["dega_lengths"],
        # QuickNav's fields
        "quicknav_paths": quicknav_paths,
        "obstacle_xyz": obstacle_xyz,
        "obs_size": obs_size,
        "detected_indices": detected_indices,
        "final_lengths": final_lengths,
    }
    if "points_file" in deckga:
        out["points_file"] = deckga["points_file"]
    if "obs_ground_anchored" in obs:
        out["obs_ground_anchored"] = obs_ground_anchored
    if "obs_footprint_size" in obs:
        out["obs_footprint_size"] = obs_footprint_size

    with out_path.open("wb") as f:
        pickle.dump(out, f)

    print("\n--- Saved Output ---")
    print("Output pkl:", out_path)
    print("Keys:", sorted(out.keys()))
    print("\n--- Summary ---")
    print(f"Total raw     : {float(np.sum(out['raw_lengths'])):.3f}")
    print(f"Total DEGA    : {float(np.sum(out['dega_lengths'])):.3f}")
    print(f"Total QuickNav: {float(np.sum(final_lengths)):.3f}")


if __name__ == "__main__":
    main()
