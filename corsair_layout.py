# -*- coding: utf-8 -*-
"""
Map of the CORSAIR layout over USGS 3DEP topography
"""
import os
cd=os.path.dirname(__file__)
import numpy as np
import pandas as pd
import rasterio
import requests
import json
import truststore
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.path import Path
from matplotlib.markers import MarkerStyle
from mpl_toolkits.axes_grid1.anchored_artists import AnchoredSizeBar
mpl.rcParams['font.family'] = 'serif'
mpl.rcParams['mathtext.fontset'] = 'cm'
mpl.rcParams['font.size'] = 10
mpl.rcParams['savefig.dpi']=300
plt.close('all')

# the NREL network re-signs TLS traffic, so certificates must be checked against the Windows store
truststore.inject_into_ssl()

#%% Inputs
source_layout=os.path.join(cd,'data/CORSAIR_layout.xlsx')
dem_file=os.path.join(cd,'data/dem_corsair.tif')
dem_url='https://elevation.nationalmap.gov/arcgis/rest/services/3DEPElevation/ImageServer/exportImage'
roads_file=os.path.join(cd,'data/roads_corsair.json')
roads_url='https://overpass-api.de/api/interpreter'
dem_size=(600,600)#[pixels] DEM resolution (x,y)
margin=0.002#[deg] DEM/map margin around the sites
scale_bar=200#[m] scale bar length
colocation_dist=20#[m] instruments closer than this share one label
exclude=['Wind sensing','Building']#asset descriptions not plotted

#%% Functions
def three_point_star():
    angles=np.linspace(0,2*np.pi,7)[:-1]
    r=np.where(np.arange(6)%2==0,1,0.1)
    coords=np.column_stack([r*np.cos(angles),r*np.sin(angles)])
    return Path(np.vstack([coords,coords[:1]]))

#%% Initialization
instruments=pd.read_excel(source_layout,sheet_name='Instruments').set_index('Name')
assets=pd.read_excel(source_layout,sheet_name='Assets').set_index('Name')
assets=assets[~assets.Description.isin(exclude)]

#%% Main
lon_all=pd.concat([instruments.Longitude,assets.Longitude])
lat_all=pd.concat([instruments.Latitude,assets.Latitude])
lon_min,lon_max=lon_all.min()-margin,lon_all.max()+margin
lat_min,lat_max=lat_all.min()-margin,lat_all.max()+margin

# DEM over the site (USGS 3DEP), cached locally
if not os.path.isfile(dem_file):
    r=requests.get(dem_url,params=dict(bbox=f'{lon_min},{lat_min},{lon_max},{lat_max}',bboxSR=4326,imageSR=4326,
                                       size=f'{dem_size[0]},{dem_size[1]}',format='tiff',pixelType='F32',f='image'),timeout=120)
    r.raise_for_status()
    with open(dem_file,'wb') as f:
        f.write(r.content)
with rasterio.open(dem_file) as src:
    dem=src.read(1)
    b=src.bounds
dem_lon=np.linspace(b.left,b.right,dem.shape[1])
dem_lat=np.linspace(b.top,b.bottom,dem.shape[0])

# roads (OpenStreetMap via Overpass), cached locally
if not os.path.isfile(roads_file):
    query=f'[out:json];way["highway"]({lat_min},{lon_min},{lat_max},{lon_max});out geom;'
    r=requests.post(roads_url,data={'data':query},headers={'User-Agent':'corsair-layout-map'},timeout=120)
    r.raise_for_status()
    with open(roads_file,'w') as f:
        f.write(r.text)
with open(roads_file) as f:
    roads=[np.array([[p['lon'],p['lat']] for p in w['geometry']]) for w in json.load(f)['elements']]

#%% Plots
star_marker=MarkerStyle(three_point_star())
styles={'Wind turbine':dict(marker=star_marker,color='k',markersize=18,markeredgewidth=2,markeredgecolor='k'),
        'Met tower':dict(marker='^',color='b',markersize=9,markeredgecolor='k')}

fig=plt.figure(figsize=(11,7))
ax=plt.gca()
cf=ax.contourf(dem_lon,dem_lat,dem,levels=np.arange(np.floor(dem.min()-10),dem.max()+10,1),cmap='terrain',vmin=dem.min()-30)
cs=ax.contour(dem_lon,dem_lat,dem,levels=np.arange(np.ceil(dem.min()/10)*10,dem.max(),5),colors='k',linewidths=0.4,alpha=0.5)
ax.clabel(cs,fmt='%d',fontsize=8,inline=True)
for i,rd in enumerate(roads):
    ax.plot(rd[:,0],rd[:,1],'-',color='0.3',linewidth=1.5,label='Roads' if i==0 else None)

for desc,st in styles.items():
    sel=assets[assets.Description==desc]
    ax.plot(sel.Longitude,sel.Latitude,linestyle='none',label=desc+'s',**st)
    for name,row in sel.iterrows():
        ax.annotate(name,(row.Longitude,row.Latitude),xytext=(5,4),textcoords='offset points',fontsize=7,
                    bbox=dict(facecolor='w',alpha=0.6,edgecolor='none',pad=0.5))

ax.plot(instruments.Longitude,instruments.Latitude,'*',color='r',markersize=14,markeredgecolor='k',label='Instruments',linestyle='none')
# instruments within colocation_dist of each other share one label
x=(instruments.Longitude-lon_all.mean())*111320*np.cos(np.radians(lat_all.mean()))
y=(instruments.Latitude-lat_all.mean())*111320
group=[np.argmax(np.hypot(x.iloc[:i+1]-x.iloc[i],y.iloc[:i+1]-y.iloc[i])<colocation_dist) for i in range(len(instruments))]
for _,grp in instruments.groupby(group):
    ax.annotate('\n'.join(grp.index),(grp.Longitude.mean(),grp.Latitude.mean()),xytext=(-6,-4),textcoords='offset points',
                fontsize=8,ha='right',va='top',color='r',fontweight='bold',
                bbox=dict(facecolor='w',alpha=0.7,edgecolor='none',pad=1))

ax.add_artist(AnchoredSizeBar(ax.transData,scale_bar/(111320*np.cos(np.radians(lat_all.mean()))),f'{scale_bar} m',
                              'lower left',pad=0.6,sep=4,frameon=True,size_vertical=0.00002,fontproperties={'size':9}))
ax.set_xlim(lon_min,lon_max)
ax.set_ylim(lat_min,lat_max)
ax.set_aspect(1/np.cos(np.radians(lat_all.mean())))
plt.colorbar(cf,ax=ax,fraction=0.03,pad=0.02,label='Elevation a.s.l. [m]')
ax.ticklabel_format(useOffset=False)
ax.set_xlabel(r'Longitude [$^\circ$]')
ax.set_ylabel(r'Latitude [$^\circ$]')
ax.legend(loc='lower right',fontsize=9)
ax.set_title('CORSAIR layout')
# plt.savefig(os.path.join(cd,'figures/corsair_layout.png'))
