import importlib.util
import json
import pickle
import tempfile
import unittest
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
spec=importlib.util.spec_from_file_location('executor',ROOT/'deckga_quicknav_ros2/deckga_as2_execute.py')
executor=importlib.util.module_from_spec(spec);spec.loader.exec_module(executor)
class Validation(unittest.TestCase):
 def load(self,data,names=['drone0']):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'mission.json';p.write_text(json.dumps(data));return executor.load_mission(p,names)
 def test_coordinates_preserved(self):
  routes,frame=self.load({'routes':{'drone0':[[120,5,15]]},'frame_id':'earth'})
  self.assertEqual(routes['drone0'],[(120,5,15)])
 def test_reject_nonfinite(self):
  with self.assertRaises(ValueError): self.load({'routes':{'drone0':[[float('nan'),1,2]]}})
 def test_reject_wrong_fleet(self):
  with self.assertRaises(ValueError): self.load({'routes':{'drone1':[[1,2,3]]}})
 def test_reject_empty(self):
  with self.assertRaises(ValueError): self.load({'routes':{'drone0':[]}})
 def test_legacy_key(self):
  routes,_=self.load({'quicknav_paths':[[[1,2,3]]]})
  self.assertEqual(routes['drone0'],[(1,2,3)])
 def test_generated_targets_preserved(self):
  m=json.loads((ROOT/'serf/generated/mission.json').read_text())
  expected={(t['x'],t['y']) for t in m['selected_targets']}
  actual={(q[0],q[1]) for r in m['routes'].values() for q in r}
  self.assertEqual(expected,actual);self.assertEqual(len(expected),15)
  for r in m['routes'].values():self.assertEqual(r[0],r[-1])
if __name__=='__main__':unittest.main()
