#!/usr/bin/env python3
"""Analyse the checked executor's timestamped pose and event logs."""
import argparse,csv,json,itertools
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path);a=p.parse_args()
 run=a.run or Path((ROOT/'runs/latest_mission.txt').read_text().strip())
 records=list(csv.DictReader((run/'poses.csv').open()))
 if not records:raise ValueError('No recorded poses')
 events=[json.loads(l) for l in (run/'events.jsonl').read_text().splitlines() if l.strip()]
 mission=json.loads((run/'mission.json').read_text());frame=mission['frame_id']
 fleet={};summary={'run':str(run),'completed':any(e['event']=='mission_completed' for e in events),'vehicles':{},'pairs':{}}
 fig,(ax,sep)=plt.subplots(1,2,figsize=(13,5))
 for ns in sorted({r['namespace'] for r in records}):
  rows=[r for r in records if r['namespace']==ns and r['frame']==frame]
  q=np.array([[float(r[k]) for k in ['wall_s','x','y','z']] for r in rows])
  if not len(q):continue
  q=q[np.argsort(q[:,0])];q=q[np.r_[True,np.diff(q[:,0])>0]];fleet[ns]=q
  dt=np.diff(q[:,0]);segments=np.linalg.norm(np.diff(q[:,1:],axis=0),axis=1)
  summary['vehicles'][ns]={'observed_distance_m':float(segments[dt<=0.5].sum()),'gaps_over_0_5s':int((dt>0.5).sum()),
   'confirmed_route_points':len({e['index'] for e in events if e['event']=='waypoint_reached' and e['namespace']==ns}),
   'planned_route_points':len(mission['routes'][ns])}
  ax.plot(q[:,1],q[:,2],label=ns)
  planned=np.array(mission['routes'][ns]);ax.plot(planned[:,0],planned[:,1],'--',alpha=0.4)
 for left,right in itertools.combinations(fleet,2):
  q,r=fleet[left],fleet[right];lo=max(q[0,0],r[0,0]);hi=min(q[-1,0],r[-1,0])
  if hi<=lo:continue
  t=np.arange(lo,hi,0.1);good=np.ones(len(t),dtype=bool);poses=[]
  for v in [q,r]:
   upper=np.searchsorted(v[:,0],t,side='right');upper=np.clip(upper,1,len(v)-1)
   good&=(v[upper,0]-v[upper-1,0]<=0.5)
   poses.append(np.column_stack([np.interp(t,v[:,0],v[:,i]) for i in [1,2,3]]))
  d=np.linalg.norm(poses[0]-poses[1],axis=1);d[~good]=np.nan
  key=left+'-'+right
  summary['pairs'][key]={'sampled_minimum_m':float(np.nanmin(d)) if np.any(good) else None,'valid_samples':int(good.sum())}
  sep.plot(t,d,label=key)
 end=next((e['wall_s'] for e in events if e['event']=='mission_completed'),None)
 summary['completion_wall_s']=end
 summary['notes']='Distances omit gaps >0.5 s. Separation interpolated at 10 Hz with gap rejection; includes takeoff/landing. No obstacle clearance or collision certification.'
 ax.set(xlabel='X (m)',ylabel='Y (m)',title='Measured paths (solid); planned paths (dashed)');ax.axis('equal');ax.legend()
 sep.set(xlabel='Wall time (s)',ylabel='Separation (m)',title='Pairwise measured separation');sep.legend()
 fig.tight_layout();fig.savefig(run/'analysis.png',dpi=160)
 (run/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False));print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
