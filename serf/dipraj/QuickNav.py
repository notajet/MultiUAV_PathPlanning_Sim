# QuickNav_utils.py

import numpy as np
from QuickNav_detection_3D import obstacle_detection, line_intersects_cube
from QuickNav_avoidance_3D import obstacle_avoid

# Sanity ceiling on how many segments a single obstacle can plausibly intersect
# at once - a defensive backstop, not a normal-operation limit (the largest
# legitimate case seen so far is ~12). If this is ever hit, something is
# geometrically wrong and the function should fail fast and loudly rather than
# churn indefinitely.
MAX_SEGMENTS_PER_OBSTACLE = 50

# Bound on the final cross-obstacle verification pass (see
# _final_cross_obstacle_verification below) - resolving one obstacle there
# could in principle reveal contamination of another, so it's bounded the
# same way the main outer loop is, rather than looping until clean.
MAX_FINAL_VERIFICATION_ROUNDS = 10


def _resolve_obstacle_intersections(route, obstacle_center, obstacle_idx, obs_size,
                                     obs_ground_anchored, obs_footprint_size, unresolved_reports):
    """
    Resolve every CURRENT intersection between `route` and a single obstacle,
    one segment at a time, re-detecting fresh after each insertion. Shared by
    the main per-obstacle loop and the final cross-obstacle verification pass
    below, so both use identical resolution logic.

    NOTE (known, deliberately untouched limitation): obstacle_detection() only
    ever takes a scalar half-extent and builds an ISOTROPIC box (center +/-
    size). For a ground-anchored obstacle, `size` here is the HEIGHT
    half-extent, so this detection box is inflated in X/Y beyond the
    obstacle's real (usually much smaller) footprint. This likely
    over-detects rather than under-detects for anchored obstacles, and
    changing it would shift already-documented detected_indices counts for
    seed-12/21/33/50/99 - out of scope for this fix, left exactly as-is.
    obstacle_avoid() itself is NOT affected: it already uses the correct
    anisotropic footprint/height split for the actual detour geometry.

    :param obstacle_idx: index into obs_size/obs_ground_anchored/
        obs_footprint_size for this obstacle, or None if it couldn't be
        matched (defensive fallback, preserves prior behavior - defaults to a
        generic isotropic size=1.0, non-anchored obstacle in that case).
    :return: (route, new_corners) - new_corners is a flat list of every corner
        point inserted for this obstacle during this call (2 per resolved
        intersection - see obstacle_avoid()'s [x0,y0,z0], corner_A, corner_B,
        [x1,y1,z1] return shape).
    """
    if obstacle_idx is not None:
        obstacle_size_k = obs_size[obstacle_idx]
        anchored_k = bool(obs_ground_anchored[obstacle_idx])
        footprint_k = obs_footprint_size[obstacle_idx] if obs_footprint_size is not None else None
    else:
        obstacle_size_k = 1.0
        anchored_k = False
        footprint_k = None

    # A single obstacle can intersect MULTIPLE segments of the current route in
    # one obstacle_detection() call - its inner loop appends one row per
    # intersecting segment, not one row per obstacle (see
    # QuickNav_detection_3D.py). This is common for large/tall obstacles (e.g.
    # ground-anchored buildings spanning much of the flight altitude band)
    # crossing the route's zigzag at several points. Resolve ALL of them for
    # this obstacle, one at a time in path order, re-detecting against the route
    # as just updated by the previous one. Bounded by the count detected UP
    # FRONT (n_to_resolve), not "re-detect until zero": a just-inserted
    # avoid_path's points sit exactly ON the obstacle's boundary by
    # construction, so a fresh re-detection can spuriously re-match them
    # (boundary-inclusive intersection test) and loop forever without this
    # bound.
    _, single_ob0, _ = obstacle_detection(
        route, obstacle_center.reshape(1, 3), np.array([obstacle_size_k]), visualize=False
    )
    n_to_resolve = len(single_ob0)
    if n_to_resolve > MAX_SEGMENTS_PER_OBSTACLE:
        msg = (f"Obstacle at {obstacle_center.tolist()} (anchored={anchored_k}) intersects an "
               f"implausible {n_to_resolve} segments simultaneously (> {MAX_SEGMENTS_PER_OBSTACLE}) "
               f"- likely a geometry/detection issue rather than a legitimate obstacle. "
               f"Capping resolution attempts at {MAX_SEGMENTS_PER_OBSTACLE}.")
        print(f"[QuickNav WARNING] {msg}")
        unresolved_reports.append(msg)
        n_to_resolve = MAX_SEGMENTS_PER_OBSTACLE
    resolved_count = 0
    new_corners = []

    for _inner in range(n_to_resolve):
        single_route, single_ob, single_obs_route = obstacle_detection(
            route, obstacle_center.reshape(1, 3), np.array([obstacle_size_k]), visualize=False
        )
        if len(single_ob) == 0:
            break  # already circumvented as a side effect of this obstacle's own earlier resolution

        first = np.argsort(single_obs_route[:, 0])[0]

        try:
            avoid_path = obstacle_avoid(
                single_route[first:first + 1], single_ob[first:first + 1], single_ob[first:first + 1],
                np.array([obstacle_size_k]),
                obs_ground_anchored=np.array([anchored_k]),
                obs_footprint_size=(np.array([footprint_k]) if footprint_k is not None else None),
            )[:, :, 0]
        except Exception as exc:
            msg = (f"Obstacle at {obstacle_center.tolist()} (anchored={anchored_k}) "
                   f"could not be avoided: {exc!r}. Route may still intersect it.")
            print(f"[QuickNav WARNING] {msg}")
            unresolved_reports.append(msg)
            break

        start_idx = single_obs_route[first, 0] - 1
        end_idx = single_obs_route[first, 1] - 1
        route = np.vstack([route[:start_idx], avoid_path, route[end_idx + 1:]])
        new_corners.append(avoid_path[1])
        new_corners.append(avoid_path[2])
        resolved_count += 1

    if resolved_count < n_to_resolve:
        msg = (f"Obstacle at {obstacle_center.tolist()} (anchored={anchored_k}) only "
               f"resolved {resolved_count}/{n_to_resolve} detected intersections - "
               f"route may still intersect it.")
        print(f"[QuickNav WARNING] {msg}")
        unresolved_reports.append(msg)

    return route, new_corners


def _obstacle_bounds(center, size, anchored, footprint):
    """True (anisotropic, if anchored) box bounds for an obstacle - matches the
    geometry obstacle_avoid() already uses, NOT obstacle_detection()'s
    isotropic-only box (see the note in _resolve_obstacle_intersections)."""
    if anchored:
        half = np.array([footprint, footprint, size])
    else:
        half = np.array([size, size, size])
    return center - half, center + half


def _find_genuine_cross_obstacle_violation(route, obstacle_xyz, obs_size, obs_ground_anchored,
                                            obs_footprint_size, resolved_corners):
    """
    Scan every final-route segment against every obstacle's TRUE box. A
    segment is exempt from being flagged against obstacle i ONLY if one of its
    own endpoints is an EXACT coordinate match (np.allclose, not a distance/
    clearance threshold) for one of the corner points obstacle i's own
    resolution inserted (tracked in resolved_corners[i]). Returns
    (obstacle_idx, seg_idx) for the first genuine violation found, or None if
    the route is clean. seg_idx is returned (not just the obstacle) so the
    caller can resolve this EXACT segment directly - see
    _resolve_single_segment()'s docstring for why that matters.
    """
    for i in range(len(obstacle_xyz)):
        anchored_i = bool(obs_ground_anchored[i])
        footprint_i = obs_footprint_size[i] if (anchored_i and obs_footprint_size is not None) else None
        if anchored_i and footprint_i is None:
            continue  # can't happen in practice - obstacle_avoid() already requires footprint for anchored obstacles
        cmin, cmax = _obstacle_bounds(obstacle_xyz[i], obs_size[i], anchored_i, footprint_i)
        exempt_points = resolved_corners.get(i, [])
        for seg_idx in range(len(route) - 1):
            P, Q = route[seg_idx], route[seg_idx + 1]
            if not line_intersects_cube(P, Q, cmin, cmax):
                continue
            if any(np.allclose(P, c, atol=1e-6) or np.allclose(Q, c, atol=1e-6) for c in exempt_points):
                continue
            return i, seg_idx
    return None


def _resolve_single_segment(route, seg_idx, obstacle_idx, obstacle_xyz, obs_size,
                             obs_ground_anchored, obs_footprint_size):
    """
    Insert a corner-hop detour for exactly ONE identified segment against
    exactly ONE identified obstacle, using obstacle_avoid() directly - no
    re-detection, no reliance on obstacle_detection()'s isotropic-box
    counting.

    This is deliberately NOT built on top of _resolve_obstacle_intersections():
    that helper's own "how many segments to resolve" count comes from
    obstacle_detection()'s isotropic box (the known, untouched limitation -
    see _resolve_obstacle_intersections()'s docstring). By the time the final
    cross-obstacle pass runs, several OTHER obstacles' own resolved corner
    points already litter the route; an obstacle whose isotropic box is
    inflated well beyond its true footprint (any ground-anchored obstacle,
    since that box uses the HEIGHT half-extent for X/Y too) can end up
    "detecting" those nearby, unrelated corners as spurious intersections
    with itself. Confirmed on real data (seed-50, UAV0, obstacle 0): its
    isotropic box caught 2 of obstacle 1's own nearby corners as phantom
    intersections alongside the 1 real violating segment; the bounded,
    count-up-front inner loop spent its resolution budget on the 2 phantoms
    and never reached the real one, round after round, without ever
    reporting a shortfall (resolved_count == n_to_resolve every time - the
    budget just went to the wrong segments). Since
    _find_genuine_cross_obstacle_violation() already identifies the exact
    (obstacle, segment) pair precisely using the TRUE anisotropic box, this
    helper resolves exactly that pair directly and is immune to that
    contamination.
    """
    obstacle_center = obstacle_xyz[obstacle_idx]
    obstacle_size_k = obs_size[obstacle_idx]
    anchored_k = bool(obs_ground_anchored[obstacle_idx])
    footprint_k = obs_footprint_size[obstacle_idx] if obs_footprint_size is not None else None

    P, Q = route[seg_idx], route[seg_idx + 1]
    Obstacle_route = np.concatenate([P, Q]).reshape(1, 6)
    center_row = obstacle_center.reshape(1, 3)
    avoid_path = obstacle_avoid(
        Obstacle_route, center_row, center_row, np.array([obstacle_size_k]),
        obs_ground_anchored=np.array([anchored_k]),
        obs_footprint_size=(np.array([footprint_k]) if footprint_k is not None else None),
    )[:, :, 0]

    new_route = np.vstack([route[:seg_idx], avoid_path, route[seg_idx + 2:]])
    new_corners = [avoid_path[1], avoid_path[2]]
    return new_route, new_corners


def _final_cross_obstacle_verification(route, obstacle_xyz, obs_size, obs_ground_anchored,
                                        obs_footprint_size, resolved_corners, unresolved_reports):
    """
    Safety net the main per-obstacle loop above cannot provide: that loop marks
    each obstacle "processed" once touched and never re-scans it again (see
    the `processed_obstacles` mask in apply_quicknav), so if resolving a LATER
    obstacle's own detour happens to carve a brand-new segment back through an
    EARLIER, already-processed obstacle, nothing in the main loop notices.

    Confirmed on real data (seed-50's low-altitude demo, 2026-09-17): the
    merge printed zero [QuickNav WARNING] lines while a direct segment-vs-
    obstacle check (the same line_intersects_cube test used here) found 13
    genuine post-resolution intersections across all 3 UAVs.

    Distinction from tonight's earlier self-re-trigger fix (AVOIDANCE_CLEARANCE/
    FACE_NORMALS in QuickNav_avoidance_3D.py): that bug was a boundary-
    inclusive test spuriously re-flagging a detour's OWN corner against the
    SAME obstacle it was built for. The exemption here is an exact per-
    obstacle, per-point identity match (not a distance/clearance threshold),
    so it exempts obstacle i's own corners against obstacle i specifically,
    forever - but grants NO exemption for that same segment against any OTHER
    obstacle. It cannot reintroduce the self-re-trigger bug, and it correctly
    catches genuine cross-obstacle contamination the main loop structurally
    cannot see.
    """
    # Single loop: fix up to MAX_FINAL_VERIFICATION_ROUNDS genuine violations, one at a
    # time, re-checking fresh after each fix (resolving one could in principle reveal
    # contamination of another). Then ALWAYS do one authoritative final check after the
    # loop, regardless of whether it broke early or ran out of rounds, and report
    # accordingly - this is deliberately NOT folded into the loop's own break condition,
    # because a run that needs EXACTLY MAX_FINAL_VERIFICATION_ROUNDS fixes would otherwise
    # exhaust the loop without ever re-checking, silently returning a route that's
    # actually clean but was never confirmed as such (confirmed happening on seed-50/UAV0
    # during development: it needed exactly 5 fixes against a bound of 5).
    fixed_obstacles = []
    for _round in range(MAX_FINAL_VERIFICATION_ROUNDS):
        violation = _find_genuine_cross_obstacle_violation(
            route, obstacle_xyz, obs_size, obs_ground_anchored, obs_footprint_size, resolved_corners
        )
        if violation is None:
            break
        obstacle_idx, seg_idx = violation
        route, new_corners = _resolve_single_segment(
            route, seg_idx, obstacle_idx, obstacle_xyz, obs_size, obs_ground_anchored, obs_footprint_size
        )
        resolved_corners.setdefault(obstacle_idx, []).extend(new_corners)
        fixed_obstacles.append(obstacle_idx)

    remaining = _find_genuine_cross_obstacle_violation(
        route, obstacle_xyz, obs_size, obs_ground_anchored, obs_footprint_size, resolved_corners
    )
    if remaining is not None:
        msg = (f"Final cross-obstacle verification exhausted {MAX_FINAL_VERIFICATION_ROUNDS} round(s) "
               f"with obstacle {remaining[0]} (and possibly others) still genuinely intersected by the "
               f"route - route may still intersect it.")
        print(f"[QuickNav WARNING] {msg}")
        unresolved_reports.append(msg)
    elif fixed_obstacles:
        print(f"[QuickNav INFO] Final cross-obstacle verification: fixed obstacle(s) "
              f"{sorted(set(fixed_obstacles))} (missed by the main resolution loop) in "
              f"{len(fixed_obstacles)} round(s).")
    return route


def apply_quicknav(route, obstacle_xyz, obs_size, obs_ground_anchored=None, obs_footprint_size=None, max_iterations=10):
    """
    Applies QuickNav obstacle detection and avoidance to a 3D path.

    :param route: np.ndarray, shape (N, 3) - original route
    :param obstacle_xyz: np.ndarray, shape (M, 3) - obstacle centers
    :param obs_size: np.ndarray, shape (M,) - obstacle sizes (height half-extent
        when the corresponding obstacle is ground-anchored, else the usual cube
        half-extent)
    :param obs_ground_anchored: optional np.ndarray, shape (M,) bool - defaults to
        all-False (identical to today's behavior) when omitted
    :param obs_footprint_size: optional np.ndarray, shape (M,) - horizontal
        half-extent, required only for obstacles where obs_ground_anchored is True
    :param max_iterations: int - max iterations for multi-obstacle rerouting
    :return: np.ndarray - final obstacle-avoiding route
    """
    def deduplicate_preserve_order(arr, eps=1e-6):
        result = []
        for p in arr:
            if not any(np.allclose(p, r, atol=eps) for r in result):
                result.append(p)
        return np.array(result)

    if obs_ground_anchored is None:
        obs_ground_anchored = np.zeros(len(obstacle_xyz), dtype=bool)

    # Captured before any processing below - used to restore a closed-loop route's closing
    # point if deduplicate_preserve_order() drops it later (see the restoration right after
    # that call for the full reasoning).
    original_closing_point = np.array(route[-1], dtype=float).copy() if len(route) > 0 else None

    iteration = 0
    processed_obstacles = []
    unresolved_reports = []  # explicit record of every genuine failure, for the summary below
    resolved_corners = {}    # obstacle_idx -> list of its own inserted corner points (see below)

    outer_exhausted = True
    while iteration < max_iterations:
        iteration += 1
        Obstacle_route, new_ob, obs_route = obstacle_detection(route, obstacle_xyz, obs_size, visualize=False)

        if processed_obstacles:
            mask = np.array([
                not any(np.allclose(ob, po, atol=1e-6) for po in processed_obstacles) for ob in new_ob
            ], dtype=bool)
            new_ob = new_ob[mask]
            Obstacle_route = Obstacle_route[mask]
            obs_route = obs_route[mask]

        if len(new_ob) == 0:
            outer_exhausted = False
            break

        # Fix: resolve detected obstacles ONE AT A TIME, in path-position order, each
        # re-detected against `route` as just updated by the previous one - instead of
        # rebuilding `route` for all of them in one pass with a running index offset.
        # That offset assumed obs_route was already sorted by path position (it wasn't -
        # obstacle_detection emits rows in obstacle_xyz order), so >1 simultaneous, out-
        # of-order detections went stale mid-loop and silently deleted stretches of
        # `route`. Re-detecting per obstacle also fixes a second bug: the old "remove
        # overlapping" step dropped any obstacle sharing a segment with another one,
        # never avoiding it at all - now each gets its own fresh check.
        #
        # NOTE: once an obstacle is appended to processed_obstacles below, it is never
        # re-scanned by THIS loop again (see the mask above) - even if a later
        # obstacle's own resolution carves a brand-new segment back through it. That
        # gap is real and is NOT patched here; see _final_cross_obstacle_verification()
        # below, which runs once after this loop and is specifically designed to catch
        # exactly that case.
        order = np.argsort(obs_route[:, 0])
        for k in order:
            obstacle_center = new_ob[k]
            idx = np.where((obstacle_xyz == obstacle_center).all(axis=1))[0]
            obstacle_idx = int(idx[0]) if len(idx) > 0 else None

            route, new_corners = _resolve_obstacle_intersections(
                route, obstacle_center, obstacle_idx, obs_size, obs_ground_anchored,
                obs_footprint_size, unresolved_reports
            )
            if obstacle_idx is not None:
                resolved_corners.setdefault(obstacle_idx, []).extend(new_corners)

            processed_obstacles.append(obstacle_center)

    route = deduplicate_preserve_order(route)

    # Restore a closed-loop route's closing point if the dedup above dropped it as a
    # "duplicate" of route[0] (true for any closed tour, path[-1] == path[0] by
    # construction) - BEFORE the final verification pass below, so that pass's existing
    # detection/resolution machinery automatically covers the closing leg too, using the
    # exact same per-obstacle corner-identity exemption already proven for every other
    # segment. No separate mechanism for this one segment type.
    #
    # This restoration used to happen OUTSIDE this function entirely, in
    # DECKGA_QuickNav.py, AFTER apply_quicknav() had already returned - which meant the
    # closing leg was silently never checked against obstacles at all, for any seed, ever.
    # Confirmed on real data (SERF demo, 2026-10-01): a closing leg genuinely clipped
    # through an already-resolved obstacle with zero warning, reproducibly, across several
    # different nearby start-point choices - moved here, now, rather than deferred further.
    if (
        original_closing_point is not None
        and len(route) > 0
        and not np.allclose(route[-1], original_closing_point, atol=1e-6)
    ):
        route = np.vstack([route, original_closing_point])

    # Final cross-obstacle verification pass - see _final_cross_obstacle_verification()'s
    # own docstring for why this is necessary and why it can't reintroduce the earlier
    # self-re-trigger bug. A no-op (no output) when the route is already genuinely clean.
    # Now also covers the closing leg restored immediately above, for the same reason.
    #
    # Deliberately NO deduplicate_preserve_order() call after this: confirmed on real data
    # (seed-50/UAV1) that a second dedup pass here can drop a point that is merely
    # NUMERICALLY CLOSE (np.allclose, atol=1e-6) to an earlier one but serves a different
    # obstacle's avoidance - the verification pass had reached a genuinely clean route
    # (re-confirmed twice), and the second dedup silently broke it again by removing one
    # of those "close enough to look redundant" points. A rare leftover exact-duplicate
    # point from this pass's own insertions is a harmless cosmetic issue; undoing a
    # verified-clean route is not an acceptable trade for tidiness.
    route = _final_cross_obstacle_verification(
        route, obstacle_xyz, obs_size, obs_ground_anchored, obs_footprint_size,
        resolved_corners, unresolved_reports
    )

    # Explicit, not geometric: a re-detection pass against the FINAL route would
    # spuriously "re-detect" every successfully-resolved obstacle too, since
    # avoid_path's points sit exactly ON the obstacle's boundary by construction
    # (that's what a corner-hugging detour is) - a boundary-inclusive intersection
    # test can't distinguish "successfully routed around" from "never resolved".
    # (The final cross-obstacle pass above solves this properly, with an exact
    # per-obstacle corner-identity exemption instead of a blanket boundary check -
    # but it's a separate, additional pass, not a replacement for this bookkeeping.)
    # So report genuine failures from this run's own bookkeeping instead: any
    # per-obstacle shortfall/exception recorded above, plus whether the outer loop
    # ran out of max_iterations while obstacles might still have been cascading.
    if outer_exhausted:
        msg = (f"Outer loop hit max_iterations={max_iterations} while obstacles may still "
               f"have been cascading (new intersections still appearing) - consider raising "
               f"max_iterations if this matters for your obstacle density.")
        print(f"[QuickNav WARNING] {msg}")
        unresolved_reports.append(msg)

    if unresolved_reports:
        print(f"[QuickNav WARNING] {len(unresolved_reports)} issue(s) during this apply_quicknav() call - see above.")

    return route
