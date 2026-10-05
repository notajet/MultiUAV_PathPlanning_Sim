#!/usr/bin/env python3
"""Checked simulation executor. Coordinates are explicit metres, never silently scaled."""
import argparse
import csv
import json
import math
import sys
import time
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def load_mission(path, namespaces, scale=1.0):
    # Reuse the dashboard's restricted NumPy-only unpickler for legacy mission files.
    if path.suffix.lower() == '.json':
        data = json.loads(path.read_text())
    else:
        from multi_uav_control_dashboard_tk import RouteUnpickler
        with path.open('rb') as f:
            data = RouteUnpickler(f).load()
    raw = data.get('routes', data.get('paths', data.get('quicknav_paths')))
    if raw is None:
        raise ValueError('Mission needs routes, paths or quicknav_paths with Nx3 coordinates')
    if not isinstance(raw, dict):
        if len(raw) != len(namespaces):
            raise ValueError('Route count differs from namespace count')
        raw = dict(zip(namespaces, raw))
    if set(raw) != set(namespaces):
        raise ValueError('Mission namespaces differ from requested fleet')
    routes = {}
    for ns, points in raw.items():
        route = [tuple(float(v) * scale for v in p) for p in points]
        if not route or any(len(p) != 3 or not all(map(math.isfinite, p)) for p in route):
            raise ValueError(f'{ns}: empty or invalid Nx3 route')
        routes[ns] = route
    frame = data.get('frame_id', 'earth')
    if not isinstance(frame, str) or not frame:
        raise ValueError('Invalid frame_id')
    return routes, frame


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--deckga_pkl', '--mission', type=Path, default=ROOT/'deckga_quicknav_output.pkl')
    p.add_argument('--namespaces', nargs='+', default=['drone0', 'drone1', 'drone2'])
    p.add_argument('--first_wp_wait', type=float, default=4.0)
    p.add_argument('--ensure_reach', action='store_true', help='Compatibility option; arrival is always checked')
    p.add_argument('--verbose', action='store_true')
    p.add_argument('--scale', type=float, default=1.0, help='Explicit legacy conversion only; SERF uses 1')
    p.add_argument('--speed', type=float, default=1.2)
    p.add_argument('--takeoff-height', type=float, default=3.5)
    p.add_argument('--tolerance', type=float, default=0.5)
    p.add_argument('--timeout', type=float, default=180.0)
    p.add_argument('--stale-after', type=float, default=2.0)
    p.add_argument('--output-dir', type=Path)
    p.add_argument('--dry-run', action='store_true')
    a = p.parse_args()
    for k in ['scale','speed','takeoff_height','tolerance','timeout','stale_after']:
        if not math.isfinite(getattr(a,k)) or getattr(a,k) <= 0: p.error(k+' must be positive and finite')
    if not math.isfinite(a.first_wp_wait) or a.first_wp_wait < 0: p.error('Invalid first_wp_wait')
    routes, frame = load_mission(a.deckga_pkl, a.namespaces, a.scale)
    print(json.dumps({'mission':str(a.deckga_pkl.resolve()),'frame':frame,'scale':a.scale,
                      'route_points':{n:len(v) for n,v in routes.items()} }), flush=True)
    if a.dry_run: return 0
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from geometry_msgs.msg import PoseStamped
    from as2_python_api.drone_interface import DroneInterface
    out = a.output_dir or ROOT/'runs'/time.strftime('mission_%Y%m%d_%H%M%S')
    out.mkdir(parents=True, exist_ok=True)
    (ROOT/'runs').mkdir(exist_ok=True)
    (ROOT/'runs/latest_mission.txt').write_text(str(out.resolve()))
    (out/'mission.json').write_text(json.dumps({'frame_id':frame,'routes':routes,'arguments':vars(a)},default=str,indent=2))
    events = (out/'events.jsonl').open('w', buffering=1)
    poses_file = (out/'poses.csv').open('w', newline='', buffering=1)
    writer = csv.writer(poses_file); writer.writerow(['wall_s','ros_s','namespace','frame','x','y','z'])
    start = time.monotonic()
    def event(kind, **details):
        record = dict(wall_s=time.monotonic()-start, event=kind, **details)
        events.write(json.dumps(record)+'\n'); print(json.dumps(record),flush=True)
    rclpy.init(); node = Node('checked_mission_observer')
    latest = {}; drones = {}; subs = []
    def callback(ns, msg):
        q = msg.pose.position; xyz = (q.x,q.y,q.z)
        if not all(map(math.isfinite, xyz)): return
        now = time.monotonic()
        latest[ns] = (now, msg.header.frame_id, xyz)
        writer.writerow([now-start,msg.header.stamp.sec+msg.header.stamp.nanosec*1e-9,ns,msg.header.frame_id,*xyz])
    for ns in a.namespaces:
        subs.append(node.create_subscription(PoseStamped, f'/{ns}/self_localization/pose',
                    lambda msg, ns=ns: callback(ns,msg), qos_profile_sensor_data))
    from rclpy.executors import SingleThreadedExecutor
    observer = SingleThreadedExecutor()
    observer.add_node(node)
    observer_thread = threading.Thread(target=observer.spin, daemon=True)
    observer_thread.start()
    def spin(): time.sleep(0.05)
    def fresh(ns):
        return ns in latest and time.monotonic()-latest[ns][0] <= a.stale_after and latest[ns][1] == frame
    def wait_targets(targets, phase):
        deadline = time.monotonic()+a.timeout; reached_since = {}
        while rclpy.ok():
            spin(); now = time.monotonic()
            for ns,target in targets.items():
                if not fresh(ns): raise RuntimeError(f'{phase}: {ns} stale pose or frame mismatch (expected {frame})')
                if math.dist(latest[ns][2],target) <= a.tolerance: reached_since.setdefault(ns,now)
                else: reached_since.pop(ns,None)
            if len(reached_since)==len(targets) and all(now-t >= 0.5 for t in reached_since.values()): return
            if now>deadline: raise TimeoutError(f'{phase}: arrival timeout')
        raise RuntimeError('ROS shutdown while awaiting arrival')
    def command(ns, action, *args, **kwargs):
        event('command',namespace=ns,action=action)
        result = getattr(drones[ns], action)(*args,**kwargs)
        if result is not True:
            raise RuntimeError(f'{ns}: {action} returned {result!r}; no subsequent mission command issued')
        event('accepted',namespace=ns,action=action)
    try:
        for ns in a.namespaces:
            drones[ns] = DroneInterface(drone_id=ns, verbose=a.verbose, use_sim_time=True)
        deadline=time.monotonic()+a.timeout
        while not all(fresh(ns) for ns in a.namespaces):
            spin()
            if time.monotonic()>deadline:
                raise TimeoutError(f'Pose readiness failed; expected frame {frame}; received '+str(latest))
        homes={ns:latest[ns][2] for ns in a.namespaces}
        for ns in a.namespaces:
            command(ns,'arm'); command(ns,'offboard')
        for ns in a.namespaces:
            # Positional call follows the supplied Aerostack2 mission_swarm.py example.
            command(ns,'takeoff',a.takeoff_height,0.7,False)
        wait_targets({ns:(v[0],v[1],v[2]+a.takeoff_height) for ns,v in homes.items()},'takeoff')
        event('takeoff_reached')
        until=time.monotonic()+a.first_wp_wait
        while time.monotonic()<until: spin()
        event('route_started')
        for k in range(max(map(len,routes.values()))):
            targets={ns:route[k] for ns,route in routes.items() if k<len(route)}
            for ns,(x,y,z) in targets.items():
                if not fresh(ns): raise RuntimeError(ns+': pose unavailable before navigation')
                command(ns,'go_to',x=x,y=y,z=z,speed=a.speed,frame_id=frame,wait=False)
            wait_targets(targets,f'waypoint {k}')
            for ns in targets: event('waypoint_reached',namespace=ns,index=k)
        event('route_finished')
        # Landing reports behaviour success; do not issue unconditional disarm.
        for ns in a.namespaces: command(ns,'land',0.4,True)
        event('mission_completed'); return 0
    except (Exception,KeyboardInterrupt) as exc:
        event('mission_failed',reason=str(exc))
        # Explicitly stop mission progression. No blind landing through unvalidated terrain.
        for ns,d in drones.items():
            try:
                hold=getattr(d,'hover',None)
                if callable(hold): event('recovery_hover',namespace=ns,result=str(hold()))
                else: event('recovery_unavailable',namespace=ns,action='hover')
            except Exception as recovery: event('recovery_failed',namespace=ns,reason=str(recovery))
        print('Mission failed. Inspect Gazebo and use the ground station; hover is not verified recovery.',flush=True)
        return 1
    finally:
        for d in drones.values():
            try: d.shutdown()
            except Exception: pass
        observer.shutdown()
        observer_thread.join(timeout=3)
        node.destroy_node()
        if rclpy.ok(): rclpy.shutdown()
        events.close(); poses_file.close()

if __name__ == '__main__':
    try: sys.exit(main())
    except Exception as exc:
        print(f'Mission setup failed: {exc}',file=sys.stderr,flush=True);sys.exit(1)
