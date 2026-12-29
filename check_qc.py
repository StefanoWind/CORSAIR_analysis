# -*- coding: utf-8 -*-
'''
Plot time-range maps of raw and quality-checked radial wind speed, with all scans of a file concatenated in time

Inputs (both hard-coded and available as command line inputs in this order):
    source: path of the standardized (b0) files, wildcards allowed
'''
import os
cd=os.path.dirname(os.path.abspath(__file__))
import sys
import glob
import numpy as np
import xarray as xr
from matplotlib import pyplot as plt
import matplotlib.dates as mdates
import matplotlib
matplotlib.rcParams['font.family'] = 'serif'
matplotlib.rcParams['mathtext.fontset'] = 'cm'
matplotlib.rcParams['font.size'] = 12
plt.close('all')

#%% Inputs
if len(sys.argv)==1:
    source=os.path.join(cd,'data/corsair/s42.lidar.z01.b0/s42.lidar.z01.b0.20260410.010009.user5.dual.doppler.stats.nc')
else:
    source=sys.argv[1]

max_ws=5 #[m/s] limit of the color scale
points=[(315,346)] #[m, deg] range and azimuth of the points flagged with a circle
max_azi_diff=2 #[deg] maximum azimuth difference between beam and flagged point
save_dir=os.path.join(cd,'figures/check_qc')

#%% Initialization
files=sorted(glob.glob(source))
assert len(files)>0, f'No files found in {source}'
os.makedirs(save_dir,exist_ok=True)

#%% Main
for f in files:
    with xr.open_dataset(f) as ds:
        Data=ds[['wind_speed','qc_wind_speed','azimuth','time']].load()
        site=ds.attrs['location_id']

    scan_start=np.nanmin(Data.time.transpose('scanID','beamID').values,axis=1)

    #beams are ordered by angle and beams missing in a scan have no time
    Data=Data.stack(beam=('scanID','beamID'))
    Data=Data.isel(beam=Data.time.notnull().values).sortby('time')

    ws=Data.wind_speed.transpose('range','beam')
    ws_qc=ws.where(Data.qc_wind_speed==0)

    #beam closest in azimuth to each point, once per sweep
    flags=[]
    for r_point,azi_point in points:
        diff=np.abs((Data.azimuth.values-azi_point+180)%360-180)
        diff_pad=np.pad(diff,1,constant_values=np.inf)
        closest=(diff<=max_azi_diff) & (diff<=diff_pad[:-2]) & (diff<diff_pad[2:])
        flags.append((Data.time.values[closest],r_point))
        print(f'{r_point} m, {azi_point} deg: {closest.sum()} beams flagged',flush=True)

    fig,axes=plt.subplots(2,1,figsize=(18,10),sharex=True,sharey=True,layout='constrained')
    for ax,w,title in zip(axes,[ws,ws_qc],['Raw','Quality-controlled']):
        ax.set_facecolor((0,0,0,0.5))
        pc=ax.pcolormesh(Data.time.values,Data.range.values,w.values,cmap='coolwarm',vmin=-max_ws,vmax=max_ws,
                         shading='nearest',rasterized=True)
        ax.set_ylim([0,500])
        for t in scan_start:
            ax.axvline(t,color='k',ls='--',lw=1.5)
        for t_point,r_point in flags:
            ax.plot(t_point,np.full(len(t_point),r_point),'o',ms=10,mfc='none',mec='k',mew=1.5)
        ax.set_title(title)
        ax.set_ylabel('Range [m]')
    axes[1].set_xlabel('Time (UTC)')
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter('%H:%M'))
    fig.colorbar(pc,ax=axes,extend='both',pad=0.01,label=r'Radial wind speed [m s$^{-1}$]')
    fig.suptitle(f'Radial wind speed QC at {site} on {str(scan_start[0])[:10]} \n File: {os.path.basename(f)}')
    # fig.savefig(os.path.join(save_dir,os.path.basename(f).replace('.nc','.check_qc.png')),dpi=150)
    # plt.close(fig)
    print(f'{os.path.basename(f)}: {len(scan_start)} scans, {100*float(ws_qc.notnull().sum()/ws.notnull().sum()):.1f}% of data retained',flush=True)
