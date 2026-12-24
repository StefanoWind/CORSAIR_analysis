# -*- coding: utf-8 -*-
"""
Plot data availability for AWAKEN
"""

import os
cd=os.getcwd()
import numpy as np
from matplotlib import pyplot as plt
from doe_dap_dl import DAP
import warnings
import matplotlib.dates as mdates
from matplotlib.lines import Line2D
from datetime import datetime,timedelta
import matplotlib
matplotlib.rcParams['font.family'] = 'serif'
matplotlib.rcParams['mathtext.fontset'] = 'cm' 
matplotlib.rcParams['font.size'] = 18
matplotlib.rcParams['savefig.dpi'] = 500

plt.close('all')
warnings.filterwarnings('ignore')

#%% Inputs
username='sletizia'
password='pass_DAP1506@'
channels=['corsair/s40.lidar.z01.c1','corsair/s40.lidar.z02.c0','corsair/s40.assist.tropoe.z01.c0','corsair/fc.ddoppler.z01.c1']

ext={'corsair/s40.lidar.z01.c1':'',
     'corsair/s40.lidar.z02.c0':'',
     'corsair/s40.assist.tropoe.z01.c0':'',
     'corsair/fc.ddoppler.z01.c1':''}

dtype={'corsair/s40.lidar.z01.c1':'nc',
     'corsair/s40.lidar.z02.c0':'nc',
     'corsair/s40.assist.tropoe.z01.c0':'nc',
     'corsair/fc.ddoppler.z01.c1':'nc'}


sdate='20260120000000'#start date for data search
edate='20270301000000'#end date for data search

#grpahics
colors={'corsair/s40.lidar.z01.c1':(0,0.5,0),
     'corsair/s40.lidar.z02.c0':(.1,1,.1),
     'corsair/s40.assist.tropoe.z01.c0':'r',
     'corsair/fc.ddoppler.z01.c1':'b'}


labels={'corsair/s40.lidar.z01.c1':'Wind profiles (100-3000 m)',
     'corsair/s40.lidar.z02.c0':'Wind profiles (40-300 m)',
     'corsair/s40.assist.tropoe.z01.c0':'Thermodynamic profiles',
     'corsair/fc.ddoppler.z01.c1':'Dual-Doppler maps'}

install_date={'corsair/s40.lidar.z01.c1':'2026-02-23',
     'corsair/s40.lidar.z02.c0':'2026-01-27',
     'corsair/s40.assist.tropoe.z01.c0':'2026-02-24',
     'corsair/fc.ddoppler.z01.c1':'2026-03-31'}

remove_date={'corsair/s40.lidar.z01.c1':'2027-02-01',
     'corsair/s40.lidar.z02.c0':'2027-02-01',
     'corsair/s40.assist.tropoe.z01.c0':'2027-02-01',
     'corsair/fc.ddoppler.z01.c1':'2027-02-01'}

#%% Functions
def dap_search(channel,sdate,edate,file_type,ext1,time_search=30):
    '''
    Wrapper for a2e.search to avoid timeout:
        Inputs: channel name, start date, end date, file format, extention in WDH name, number of days scanned at each loop
        Outputs: list of files mathing the criteria
    '''
    dates_num=np.arange(datenum(sdate,'%Y%m%d%H%M%S'),datenum(edate,'%Y%m%d%H%M%S'),time_search*24*3600)
    dates=[datestr(d,'%Y%m%d%H%M%S') for d in dates_num]+[edate]
    search_all=[]
    for d1,d2 in zip(dates[:-1],dates[1:]):
        
        if ext1!='':
            _filter = {
                'Dataset': channel,
                'date_time': {
                    'between': [d1,d2]
                },
                'file_type': file_type,
                'ext1':ext1, 
            }
        else:
            _filter = {
                'Dataset': channel,
                'date_time': {
                    'between': [d1,d2]
                },
                'file_type': file_type,
            }
        
        search=a2e.search(_filter)
        
        if search is None:
            print('Invalid authentication')
            return None
        else:
            search_all+=search
    
    return search_all

def datenum(string,format="%Y-%m-%d %H:%M:%S.%f"):
    '''
    Turns string date into unix timestamp
    '''
    from datetime import datetime
    num=(datetime.strptime(string, format)-datetime(1970, 1, 1)).total_seconds()
    return num

def datestr(num,format="%Y-%m-%d %H:%M:%S.%f"):
    '''
    Turns Unix timestamp into string
    '''
    from datetime import datetime
    string=datetime.utcfromtimestamp(num).strftime(format)
    return string

#%% Initalization
a2e = DAP('a2e.energy.gov',confirm_downloads=False)
a2e.setup_cert_auth(username=username, password=password)

files={}
time_file={}
    
#%% Main
for c in channels:
    try:
        files[c]=dap_search(c, sdate,edate, dtype[c], ext[c])
    
        time_file[c]=np.array([datetime.strptime(f["date_time"],"%Y%m%d%H%M%S") for f in files[c]])
    except:
        print(f"{c} is not a channel on WDH")


#%% Plots
plt.figure(figsize=(18,3))
ctr=0
yticks=[]
ylabels=[]
for c in channels:
    for t in time_file[c]:
        plt.plot([t,t],[-ctr, -ctr+0.2],color=colors[c],linewidth=3)
    plt.plot(datetime.strptime(install_date[c],'%Y-%m-%d'),-ctr+0.1,'*',color=colors[c],markersize=15,markeredgecolor='k')
    plt.plot(datetime.strptime(remove_date[c],'%Y-%m-%d'),-ctr+0.1,'D',color=colors[c],markersize=10,markeredgecolor='k')
    yticks.append(-ctr)
    ylabels.append(labels[c])
    ctr+=1
date_fmt = mdates.DateFormatter('%b %Y')
ax=plt.gca()
ax.xaxis.set_major_locator(mdates.MonthLocator(bymonthday=1))  # First day of each month
ax.xaxis.set_major_formatter(date_fmt) 
ax.set_yticks(yticks,ylabels)
# ax.set_facecolor((0,1,0,0.25))
plt.xticks(rotation=20)
plt.grid()
ax.legend(handles=[Line2D([],[],marker='*',color='0.6',markeredgecolor='k',markersize=15,linestyle='none',label='Installation'),
                   Line2D([],[],marker='D',color='0.6',markeredgecolor='k',markersize=10,linestyle='none',label='Removal')],
          loc='lower left',draggable=True)

plt.xlim([datetime.strptime(sdate,"%Y%m%d%H%M%S")-timedelta(days=2),datetime.strptime(edate,"%Y%m%d%H%M%S")+timedelta(days=1)])
plt.tight_layout()