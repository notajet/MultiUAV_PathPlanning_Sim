#!/usr/bin/env python3
"""Read-only diagnostic to capture the installed API before live simulation."""
import importlib,inspect,platform,sys
print(platform.platform(), sys.version)
for name in ['rclpy','as2_python_api.drone_interface','as2_python_api.modules.takeoff_module',
             'as2_python_api.modules.go_to_module','as2_python_api.modules.land_module','as2_gazebo_assets.world']:
 try:
  m=importlib.import_module(name);print('\nMODULE',name,inspect.getfile(m))
  for n,obj in vars(m).items():
   if inspect.isclass(obj) and obj.__module__==name:
    print(n)
    for method in ['__init__','__call__','arm','offboard','hover','get_world_file']:
     if hasattr(obj,method):
      try:print(method,inspect.signature(getattr(obj,method)))
      except (ValueError,TypeError):pass
 except Exception as e:print(type(e).__name__,e)
