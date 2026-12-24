# -*- coding: utf-8 -*-
'''
QC of M2 tower data
'''
import os
cd=os.path.dirname(__file__)
import re
import xarray as xr
from utils import _git_hash
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib
matplotlib.rcParams['font.family'] = 'serif'
matplotlib.rcParams['mathtext.fontset'] = 'cm'
matplotlib.rcParams['font.size'] = 12
plt.close('all')

#%% Inputs
source_m2=os.path.join(cd,'data/m2.20260120.20261220.csv')
min_std_ws=0.1 #[m/s] minimum hourly st.dev. of wind speed
min_std_wd=1 #[deg] minimum hourly st.dev. of wind direction
min_std_ri=0.01 #minimum daily and hourly st.dev. of Richardson number
max_ri=10 #saturation value of Richardson number
save_path=os.path.join(cd,'data/m2.20260120.20261220.qc.nc')
fig_path=os.path.join(cd,'figures/qc_M2')

#%% Functions
def flag_low_std(std,min_std,index):
    low=std<min_std
    low=low|low.shift(1,fill_value=False)|low.shift(-1,fill_value=False)
    return low.reindex(index.floor(std.index.freq)).set_axis(index)

#%% Initialization
M2=pd.read_csv(source_m2)
M2['time']=pd.to_datetime(M2['DATE (MM/DD/YYYY)']+' '+M2['MST'],format='%m/%d/%Y %H:%M')
M2=M2.drop(columns=['DATE (MM/DD/YYYY)','MST']).set_index('time').sort_index()

#%% Main
cols_ws=[c for c in M2.columns if 'Wind Speed' in c]
cols_wd=[c for c in M2.columns if 'Wind Direction' in c]
cols_ri=[c for c in M2.columns if 'Richardson' in c]
M2[cols_ws+cols_wd]=M2[cols_ws+cols_wd].where(M2[cols_ws+cols_wd]!=-99999)
M2[cols_ri]=M2[cols_ri].where(M2[cols_ri]!=-99)

#wind: hourly st.dev. (circular for direction [Mardia, 1972])
wd_rad=np.radians(M2[cols_wd])
R=np.sqrt(np.sin(wd_rad).resample('1h').mean()**2+np.cos(wd_rad).resample('1h').mean()**2)
std_wd=np.degrees(np.sqrt(-2*np.log(R.clip(upper=1))))
excl_ws=flag_low_std(M2[cols_ws].resample('1h').std(),min_std_ws,M2.index)
excl_wd=flag_low_std(std_wd,min_std_wd,M2.index)

#Richardson: daily screening, then hourly screening that ignores saturated values
excl_ri_d=flag_low_std(M2[cols_ri].resample('1D').std(),min_std_ri,M2.index)
ri_unsat=M2[cols_ri].where(M2[cols_ri].abs()!=max_ri)
excl_ri_h=flag_low_std(ri_unsat.where(~excl_ri_d).resample('1h').std(),min_std_ri,M2.index)
excl_ri=excl_ri_d|excl_ri_h

excl=pd.concat([excl_ws,excl_wd,excl_ri],axis=1)[M2.columns]
print(excl.sum())
M2_qc=M2.where(~excl)

#%% Output
height=[float(re.search(r'@ (\d+)m',c).group(1)) for c in cols_ws]
layer=[re.search(r'\((.*)\)',c).group(1) for c in cols_ri]
Output=xr.Dataset(
    {'WS':(('time','height'),M2_qc[cols_ws].values,{'units':'m/s','description':'average horizontal wind speed'}),
     'WD':(('time','height'),M2_qc[cols_wd].values,{'units':'degrees','description':'average horizontal wind direction (0=N, 90=E)'}),
     'Ri':(('time','layer'),M2_qc[cols_ri].values,{'units':'','description':'bulk Richardson number'})},
    coords={'time':M2_qc.index.values,'height':('height',height,{'units':'m'}),'layer':layer})
Output['time'].attrs={'description':'local standard time (MST=UTC-7)'}
Output.attrs={'source':os.path.basename(source_m2),
              'min_std_ws':min_std_ws,'min_std_wd':min_std_wd,'min_std_ri':min_std_ri,'max_ri':max_ri,
              'code_version':_git_hash()}
Output.to_netcdf(save_path)

#%% Plots
os.makedirs(fig_path,exist_ok=True)
for cols,name in zip([cols_ws,cols_wd,cols_ri],['WS','WD','Ri']):
    fig,axs=plt.subplots(len(cols),1,figsize=(18,2.2*len(cols)),sharex=True)
    for ax,col in zip(axs,cols):
        ax.plot(M2.index[excl[col]],M2[col][excl[col]],'.r',markersize=1)
        ax.plot(M2_qc.index,M2_qc[col],'.k',markersize=1)
        ax.set_ylabel(col.split('@')[-1].strip() if '@' in col else col.split('(')[-1].strip(')'))
        ax.grid()
    axs[0].set_title(cols[0].split('@')[0].split('(')[0].strip())
    axs[-1].set_xlabel('Time (MST)')
    axs[-1].xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
    plt.tight_layout()
    fig.savefig(os.path.join(fig_path,f'{name}.png'),dpi=150)

plt.show()
