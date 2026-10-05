#!/usr/bin/env python3
"""Prepare SERF waypoint preview and mission using documented terrain coordinates.
No tree collision avoidance is claimed. Review the preview before any flight.
"""
import argparse, csv, json, pickle, sys
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
from PIL import Image
from pyproj import Transformer
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from DCKmeans import manual_kmeans_clustering
from GA_path_planning import ga_3d_pathplanning


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--terrain-repo',type=Path,required=True)
    p.add_argument('--kml',type=Path,default=ROOT/'serf/targets.kml')
    p.add_argument('--count',type=int,default=15)
    p.add_argument('--agl',type=float,default=5.0)
    p.add_argument('--iterations',type=int,default=3000)
    p.add_argument('--output',type=Path,default=ROOT/'serf/generated')
    a=p.parse_args()
    if a.count<3 or a.agl<=0 or not np.isfinite(a.agl) or a.iterations<1: p.error('Invalid count/agl/iterations')
    terrain=a.terrain_repo.resolve(); model=terrain/'models/serf_gazebo_v3'
    dtm=np.asarray(Image.open(model/'maps/serf_gazebo_dtm_v4_10m_4097_3cm.png'),dtype=float)/255*10
    # These values are the supplied model's documented UTM centre and SDF size.
    centre=(487626.868,6970116.743); sx,sy=102.667,89.309
    project=Transformer.from_crs(4326,32756,always_xy=True)
    def ground(x,y):
        if abs(x)>sx/2 or abs(y)>sy/2: raise ValueError(f'Target outside terrain: {x:.2f}, {y:.2f}')
        col=(x/sx+0.5)*(dtm.shape[1]-1);row=(0.5-y/sy)*(dtm.shape[0]-1)
        return float(dtm[int(round(row)),int(round(col))])
    n={'k':'http://www.opengis.net/kml/2.2'}; targets=[]
    for mark in ET.parse(a.kml).findall('.//k:Placemark',n):
        description=mark.findtext('k:description','',n)
        if description.strip().lower()=='test': continue
        coords=mark.findtext('k:Point/k:coordinates',None,n)
        if coords is None: continue
        lon,lat,*height=map(float,coords.strip().split(','));e,north=project.transform(lon,lat)
        x,y=e-centre[0],north-centre[1]
        targets.append(dict(id=mark.findtext('k:name','',n),description=description,longitude=lon,latitude=lat,
                            x=x,y=y,ground_z=ground(x,y) if abs(x)<=sx/2 and abs(y)<=sy/2 else None,survey_height=height[0] if height else None))
    outside=[t for t in targets if t['ground_z'] is None]
    all_targets=targets.copy()
    targets=[t for t in targets if t['ground_z'] is not None]
    print(f'{len(outside)} targets outside terrain bounds: '+','.join(t['id'] for t in outside))
    if a.count>len(targets): p.error(f'Only {len(targets)} targets available')
    # Spatially distributed, reproducible subset; preserve original target IDs.
    targets=sorted(targets,key=lambda t:(t['y'],t['x']))
    chosen=[targets[i] for i in np.linspace(0,len(targets)-1,a.count,dtype=int)]
    # Baseline is constant local altitude above the highest COLLISION terrain pixel.
    # It is not a canopy clearance guarantee and not terrain-following flight.
    cruise=float(dtm.max())+a.agl
    points=np.array([[t['x'],t['y'],cruise] for t in chosen])
    clusters,_=manual_kmeans_clustering(points,3)
    if any(len(c)==0 for c in clusters): raise ValueError('Empty allocation; choose a different subset')
    # Spawn within each assigned cluster; requires visual ground/obstacle review.
    homes=[c[0].copy() for c in clusters]
    routes={}
    for i,c in enumerate(clusters):
        routes[f'drone{i}']=ga_3d_pathplanning(c,num_iterations=a.iterations).tolist()
    a.output.mkdir(parents=True,exist_ok=True)
    data={'frame_id':'earth','routes':routes,'units':'metres','selected_targets':chosen,
          'terrain_reference':{'epsg':32756,'centre':centre,'z_anchor_m':114,'size_xy':[sx,sy]},
          'validation':'PREVIEW ONLY: spawn clearance, orientation, pose frame alignment and tree clearance not verified',
          'cruise_z':cruise,'ga_iterations':a.iterations,'excluded_outside_terrain':outside}
    (a.output/'mission.json').write_text(json.dumps(data,indent=2))
    with (a.output/'mission.pkl').open('wb') as f: pickle.dump(data,f)
    with (a.output/'targets.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(targets[0]));w.writeheader();w.writerows(all_targets)
    import yaml
    inverse=Transformer.from_crs(32756,4326,always_xy=True);lon,lat=inverse.transform(*centre)
    config={'world_name':'serf_trees','origin':{'latitude':lat,'longitude':lon,'altitude':114.0},'drones':[]}
    for i,h in enumerate(homes):
        config['drones'].append({'model_type':'quadrotor_base','model_name':f'drone{i}','flight_time':60,
            'xyz':[float(h[0]),float(h[1]),ground(*h[:2])+0.3],
            'payload':[{'model_type':'gps','model_name':'gps'}]})
    (a.output/'world_serf.yaml').write_text(yaml.safe_dump(config,sort_keys=False))
    # Make a local Fortress copy; preserve the supplied world untouched.
    world=(terrain/'worlds/serf_trees.sdf').read_text().replace('sdf version="1.9"','sdf version="1.8"')
    world=world.replace('gz-sim-','ignition-gazebo-').replace('gz::sim::','ignition::gazebo::')
    world=world.replace('</world>','''<plugin filename="ignition-gazebo-imu-system" name="ignition::gazebo::systems::Imu"/>
    <plugin filename="ignition-gazebo-navsat-system" name="ignition::gazebo::systems::NavSat"/>
    </world>''')
    (a.output/'serf_trees.sdf').write_text(world)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(10,9))
    texture=Image.open(model/'materials/textures/serf_gazebo_diffuse_v4_4014.png')
    ax.imshow(texture,extent=(-sx/2,sx/2,-sy/2,sy/2),origin='upper')
    for ns,route in routes.items():
        q=np.asarray(route);ax.plot(q[:,0],q[:,1],'.-',label=ns);ax.scatter(*q[0,:2],marker='*',s=180)
    for t in chosen: ax.annotate(t['id'],(t['x'],t['y']),fontsize=7)
    ax.set(xlabel='Local X / East (m)',ylabel='Local Y / North (m)',title='SERF route preview — alignment and obstacle clearance require review')
    ax.legend();fig.tight_layout();fig.savefig(a.output/'preview.png',dpi=150);plt.close(fig)
    print(f'Prepared {len(chosen)} of {len(targets)} targets at local Z={cruise:.2f} m in {a.output}')
    print(data['validation'])

if __name__=='__main__': main()
