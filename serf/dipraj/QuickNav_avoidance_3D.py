# Modified test_quicknav_avoidance_3D.py
import numpy as np

# Small real-world-plausible clearance pushing every candidate detour corner
# strictly outside the obstacle's boundary, along the outward normal of whichever
# face it came from. Without this, a candidate corner sits EXACTLY on the box
# surface, so the segment approaching or leaving it can register as "intersecting
# the very obstacle it was just computed to avoid" under the boundary-inclusive
# intersection test (line_intersects_cube) - not just for ground-anchored/
# top-face-only obstacles (where every candidate is coplanar with the roof, so
# ANY inter-corner segment self-triggers), but for the general 6-face case too:
# confirmed on real data (seed 33, UAV2, a non-anchored obstacle straddling two
# consecutive waypoints) where the first resolved detour's own approach leg
# re-triggered detection against the same obstacle, cascading a genuine
# n_to_resolve=2 case into 7 total insertions before it happened to terminate.
AVOIDANCE_CLEARANCE = 0.1

# Outward unit normal per face, used to push that face's candidate corners
# clear of the box before the shortest-path comparison (applied uniformly to
# all 48 candidates, so it doesn't bias which one wins - it's a robustness
# fix, not a policy change).
FACE_NORMALS = {
    "bottom": np.array([0.0, 0.0, -1.0]),
    "top":    np.array([0.0, 0.0, 1.0]),
    "front":  np.array([0.0, -1.0, 0.0]),
    "back":   np.array([0.0, 1.0, 0.0]),
    "left":   np.array([-1.0, 0.0, 0.0]),
    "right":  np.array([1.0, 0.0, 0.0]),
}

def obstacle_avoid(Obstacle_route, new_ob, obstacle_xyz, obs_size, obs_ground_anchored=None, obs_footprint_size=None):
    num_obs = len(new_ob)
    Obstacle_avoid_route = np.zeros((4, 3, num_obs))

    if obs_ground_anchored is None:
        obs_ground_anchored = np.zeros(num_obs, dtype=bool)

    for i in range(num_obs):
        x0, y0, z0 = Obstacle_route[i, 0:3]
        x1, y1, z1 = Obstacle_route[i, 3:6]
        cx, cy, cz = new_ob[i]
        s = obs_size[i]
        anchored = bool(obs_ground_anchored[i])

        if anchored:
            # Ground-anchored: obs_size is the HEIGHT half-extent, obs_footprint_size
            # is the horizontal half-extent (independent - a building's footprint and
            # height are unrelated). See generate_obstacles_on_path.py's
            # --ground_anchored_fraction/--height_min/--height_max.
            if obs_footprint_size is None:
                raise ValueError("obs_footprint_size is required when obs_ground_anchored is set")
            sz = s
            sx = sy = obs_footprint_size[i]
        elif np.isscalar(s):
            sx = sy = sz = s
        elif isinstance(s, (np.ndarray, list, tuple)) and len(s) == 3:
            sx, sy, sz = s
        else:
            sx = sy = sz = s

        # 8 cube corners
        corners = np.array([
            [cx - sx, cy - sy, cz - sz],  # 0
            [cx + sx, cy - sy, cz - sz],  # 1
            [cx + sx, cy + sy, cz - sz],  # 2
            [cx - sx, cy + sy, cz - sz],  # 3
            [cx - sx, cy - sy, cz + sz],  # 4
            [cx + sx, cy - sy, cz + sz],  # 5
            [cx + sx, cy + sy, cz + sz],  # 6
            [cx - sx, cy + sy, cz + sz],  # 7
        ])

        # Faces defined by corner indices (each face: 4 corners)
        faces = {
            "bottom": [0, 1, 2, 3],
            "top":    [4, 5, 6, 7],
            "front":  [0, 1, 5, 4],
            "back":   [2, 3, 7, 6],
            "left":   [0, 3, 7, 4],
            "right":  [1, 2, 6, 5]
        }

        # Ground-anchored obstacles must never route under/through the structure.
        # "bottom"'s 4 corners sit at the structure's base (z = ground level) - always
        # unsafe. Each of "front"/"back"/"left"/"right" mixes 2 bottom + 2 top corners;
        # their only bottom-corner-free combination is a duplicate of one "top" already
        # generates on its own (verified exhaustively - not an approximation). So
        # restricting to "top" alone is the complete, exact set of candidates that can
        # never touch the base, for this corner-based candidate scheme.
        faces_to_use = {"top": faces["top"]} if anchored else faces

        all_paths = []
        for face_name, face_indices in faces_to_use.items():
            # Local per-face copies, pushed outward along THIS face's normal - a
            # given corner index is shared by 3 different faces, so the push must
            # be computed fresh per face here rather than mutating the shared
            # `corners` array once (that only worked for the anchored case since
            # it exclusively ever uses "top").
            normal = FACE_NORMALS[face_name]
            c = [corners[idx] + AVOIDANCE_CLEARANCE * normal for idx in face_indices]
            # Use the same 8 path combinations as 2D QuickNav:
            all_paths.extend([
                [[x0,y0,z0], c[0], c[1], [x1,y1,z1]],
                [[x0,y0,z0], c[1], c[0], [x1,y1,z1]],
                [[x0,y0,z0], c[2], c[3], [x1,y1,z1]],
                [[x0,y0,z0], c[3], c[2], [x1,y1,z1]],
                [[x0,y0,z0], c[0], c[3], [x1,y1,z1]],
                [[x0,y0,z0], c[3], c[0], [x1,y1,z1]],
                [[x0,y0,z0], c[1], c[2], [x1,y1,z1]],
                [[x0,y0,z0], c[2], c[1], [x1,y1,z1]],
            ])

        # Find the shortest path
        best_path = None
        best_dist = np.inf
        for path in all_paths:
            dist = sum(np.linalg.norm(np.array(path[j+1]) - np.array(path[j])) for j in range(3))
            if dist < best_dist:
                best_dist = dist
                best_path = path

        Obstacle_avoid_route[:, :, i] = best_path

    return Obstacle_avoid_route
