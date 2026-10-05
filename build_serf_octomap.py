#!/usr/bin/env python3
"""Build a static, occupied-only tree/bush OctoMap from SERF SDF assets.

Dependencies: numpy, pycollada, g++, liboctomap-dev.
Uses conservative solid bounding boxes, not sensor reconstruction. Coordinates
remain in the SDF world frame; no terrain elevation offset is added. Unlisted
space stays UNKNOWN. This does not connect OctoMap to a flight planner.
"""
import argparse
import itertools
import math
from pathlib import Path
import subprocess
import tempfile
import xml.etree.ElementTree as ET
import numpy as np
import collada


def vector(element, tag, default):
    result = np.array(list(map(float, element.findtext(tag, default).split())))
    if not np.isfinite(result).all():
        raise ValueError(f'Invalid {tag}')
    return result


def pose(element):
    node = element.find('pose')
    if node is not None and (node.get('relative_to') or node.get('degrees') == 'true'
                             or node.get('rotation_format', 'euler_rpy') != 'euler_rpy'):
        raise ValueError('Only parent-relative SDF poses in radians are supported')
    x, y, z, roll, pitch, yaw = vector(element, 'pose', '0 0 0 0 0 0')
    cr, sr, cp, sp, cy, sy = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch), math.cos(yaw), math.sin(yaw)
    matrix = np.eye(4)
    matrix[:3, :3] = [[cy*cp, cy*sp*sr-sy*cr, cy*sp*cr+sy*sr],
                      [sy*cp, sy*sp*sr+cy*cr, sy*sp*cr-cy*sr],
                      [-sp, cp*sr, cp*cr]]
    matrix[:3, 3] = [x, y, z]
    return matrix


def scale(element):
    values = vector(element, 'scale', '1 1 1')
    if len(values) != 3 or (values <= 0).any():
        raise ValueError('Scale must contain three positive numbers')
    return np.diag([*values, 1.])


def corners(low, high):
    return np.array(list(itertools.product(*zip(low, high))))


def geometry_points(geometry, model_dir, models):
    mesh = geometry.find('mesh')
    if mesh is not None:
        uri = mesh.findtext('uri', '')
        path = models / uri[8:] if uri.startswith('model://') else model_dir / uri
        if path.suffix.lower() != '.dae' or mesh.find('submesh') is not None:
            raise ValueError(f'Expected a complete COLLADA collision mesh: {path}')
        document = collada.Collada(str(path))
        if document.assetInfo.upaxis != 'Z_UP':
            raise ValueError(f'Expected Z_UP mesh: {path}')
        arrays = [primitive.vertex for bound in document.scene.objects('geometry')
                  for primitive in bound.primitives()]
        points = np.vstack(arrays) * float(document.assetInfo.unitmeter or 1)
        points *= vector(mesh, 'scale', '1 1 1')
        return corners(points.min(axis=0), points.max(axis=0))
    if geometry.find('sphere') is not None:
        half = np.repeat(float(geometry.findtext('sphere/radius')), 3)
    elif geometry.find('cylinder') is not None:
        r = float(geometry.findtext('cylinder/radius'))
        half = np.array([r, r, float(geometry.findtext('cylinder/length')) / 2])
    elif geometry.find('box') is not None:
        half = vector(geometry.find('box'), 'size', '') / 2
    else:
        raise ValueError('Unsupported collision geometry')
    return corners(-half, half)


CPP = r'''
#include <octomap/OcTree.h>
#include <cmath>
#include <iostream>
int main(int argc, char** argv) {
  if (argc != 3) return 2;
  const double r = std::stod(argv[1]);
  octomap::OcTree tree(r);
  double a,b,c,d,e,f;
  while (std::cin >> a >> b >> c >> d >> e >> f) {
    for (int x=std::floor(a/r); x<=std::floor(d/r); ++x)
      for (int y=std::floor(b/r); y<=std::floor(e/r); ++y)
        for (int z=std::floor(c/r); z<=std::floor(f/r); ++z)
          tree.updateNode(octomap::point3d((x+.5)*r,(y+.5)*r,(z+.5)*r), true, true);
  }
  tree.updateInnerOccupancy();
  tree.prune();
  return tree.writeBinary(argv[2]) ? 0 : 1;
}
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--world', type=Path, default=Path('worlds/serf_trees.sdf'))
    parser.add_argument('--models', type=Path, default=Path('models'))
    parser.add_argument('--output', type=Path, default=Path('maps/serf_vegetation.bt'))
    parser.add_argument('--resolution', type=float, default=0.25)
    parser.add_argument('--padding', type=float, default=0.5, help='Metres around each obstacle; choose for your UAV')
    parser.add_argument('--boxes-only', action='store_true')
    args = parser.parse_args()
    if not math.isfinite(args.resolution) or args.resolution < 0.05 or not math.isfinite(args.padding) or args.padding < 0:
        parser.error('Use resolution >= 0.05 and padding >= 0')
    boxes = []
    for include in ET.parse(args.world).findall('./world/include'):
        uri = include.findtext('uri', '')
        if uri not in ('model://tree_oak_fuel', 'model://shrub_primitive'):
            continue
        if include.find('placement_frame') is not None:
            raise ValueError('placement_frame is not supported')
        model_dir = args.models / uri[8:]
        model = ET.parse(model_dir / 'model.sdf').find('model')
        base = pose(include) @ scale(include) @ pose(model)
        parts = []
        for link in model.findall('link'):
            for collision in link.findall('collision'):
                points = geometry_points(collision.find('geometry'), model_dir, args.models)
                matrix = base @ pose(link) @ pose(collision)
                parts.append((matrix @ np.c_[points, np.ones(len(points))].T).T[:, :3])
        points = np.vstack(parts)
        low, high = points.min(axis=0)-args.padding, points.max(axis=0)+args.padding
        if not np.isfinite(points).all() or np.max(np.abs(points)) > 1000:
            raise ValueError('Invalid or unexpected world bounds')
        boxes.append(np.r_[low, high])
        print(include.findtext('name', uri), 'bounds:', low.round(2), high.round(2))
    if not boxes:
        raise ValueError('No supported trees or shrubs found')
    work = sum(np.prod(np.floor(b[3:]/args.resolution)-np.floor(b[:3]/args.resolution)+1) for b in boxes)
    if work > 5_000_000:
        raise ValueError('Over 5 million voxel updates: increase resolution')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rows = '\n'.join(' '.join(map(str, b)) for b in boxes) + '\n'
    args.output.with_suffix('.txt').write_text(str(len(boxes))+'\n'+rows)
    if not args.boxes_only:
        with tempfile.TemporaryDirectory(prefix='serf-octomap-') as temporary:
            source = Path(temporary)/'build.cpp'
            executable = Path(temporary)/'build'
            source.write_text(CPP)
            subprocess.run(['g++', '-O2', str(source), '-loctomap', '-loctomath', '-o', str(executable)], check=True)
            subprocess.run([str(executable), str(args.resolution), str(args.output.resolve())], input=rows, text=True, check=True)
        print(f'Saved {args.output}: {len(boxes)} vegetation obstacles, world coordinates.')


if __name__ == '__main__':
    main()

