# -*- coding: utf-8 -*-
'''
Add the missing z_lidar attribute to existing LiSBOA files, without rerunning LiSBOA

Inputs (both hard-coded and available as command line inputs in this order):
    path_config: path to general config file
'''
import os
cd=os.path.dirname(os.path.abspath(__file__))
import sys
import glob
import yaml
from netCDF4 import Dataset

#%% Inputs
if len(sys.argv)==1:
    path_config=os.path.join(cd,'configs/config_corsair.yaml') #config path
else:
    path_config=sys.argv[1]

#%% Initialization
with open(path_config, 'r') as fid:
    config = yaml.safe_load(fid)

#%% Main
for channel in config['channels_dual-doppler']:
    path_b0=os.path.join(config['path_data'],channel)
    path_c0=os.path.join(config['path_data'],'.'.join(channel.split('.')[:-1])+'.c0')
    files=sorted(glob.glob(os.path.join(path_c0,'*nc')))

    added,present,failed={},0,0
    for f in files:
        try:
            with Dataset(f) as c0:
                if 'z_lidar' in c0.ncattrs():
                    present+=1
                    continue
                source=os.path.join(path_b0,c0.input_source)
                origin_alt=c0.config_origin_alt

            #same definition as in utils.lisboa_file
            with Dataset(source) as b0:
                z_lidar=float(b0.altitude-origin_alt)

            with Dataset(f,'a') as c0:
                c0.z_lidar=z_lidar
            added[z_lidar]=added.get(z_lidar,0)+1
        except Exception as e:
            failed+=1
            print(f'{os.path.basename(f)}: not updated, {type(e).__name__}: {e}',flush=True)

    print(f'{path_c0}: {len(files)} files, {sum(added.values())} updated, {present} already had z_lidar, {failed} failed',flush=True)
    for z_lidar,n in added.items():
        print(f'    z_lidar = {z_lidar:g} m: {n} files',flush=True)
