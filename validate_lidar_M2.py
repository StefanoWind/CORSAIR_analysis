# -*- coding: utf-8 -*-
"""
Compare dual-Doppler lidar wind speed and direction to M2 tower observations.
Scan-averaged comparison at all M2 heights and vertical profile analysis.
"""

import os
cd = os.getcwd()
import sys
import glob
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib import pyplot as plt
import matplotlib
import matplotlib.dates as mdates
from mpl_toolkits.axes_grid1.anchored_artists import AnchoredSizeBar
import utm
from scipy.stats import linregress
import warnings
import utils as utl

warnings.filterwarnings('ignore')
plt.close('all')

matplotlib.rcParams['font.family'] = 'serif'
matplotlib.rcParams['mathtext.fontset'] = 'cm'
matplotlib.rcParams['font.size'] = 12

#%% Inputs
if len(sys.argv)==1:
    source_dd  = os.path.join(cd, 'data/corsair/fc.ddoppler.z01.c1/*.nc')
    
else:
    source_dd  = sys.argv[1]
    
source_m2     = os.path.join(cd, 'data/m2.20260120.20261220.qc.nc')
source_layout = os.path.join(cd, 'data/CORSAIR_layout.xlsx')
source_topo   = os.path.join(cd, 'data/FC_topo_v2.nc')

utc_offset = 7    # M2 timestamps are MST = UTC-7
avg_hours  = 2   # [h] bin width for the vertical profile plot
max_ci     = 1    # [m s$^{-1}$] maximum bootstrap CI width; wider bins set to NaN
min_ws     = 2    # [m s$^{-1}$] minimum M2 wind speed for wind direction comparison
min_samples = 10  # minimum number of valid samples for any average
heights_plot=[50,80]
month_ts   = '2026-04'   # month shown in the time series plot
ri_layer   = '2-50m'   # M2 layer of the bulk Richardson number

#%% Initialization

FC        = pd.read_excel(source_layout, sheet_name='Assets').set_index('Name')
lat_tower = float(FC.loc['M2', 'Latitude'])
lon_tower = float(FC.loc['M2', 'Longitude'])

TOPO = xr.open_dataset(source_topo)

M2 = xr.open_dataset(source_m2).load()
M2['time'] = M2.time + np.timedelta64(utc_offset, 'h')
heights_m2_all = M2.height.values

# Cartesian components for vector-averaging WD over scan windows
M2['U'] = -M2.WS * np.sin(np.radians(M2.WD))
M2['V'] = -M2.WS * np.cos(np.radians(M2.WD))

files = sorted(glob.glob(source_dd))
assert len(files)>0, "No files found in {source_dd}"

# Lidar origin → tower Cartesian offset; also read native z grid
ds0        = xr.open_dataset(files[0])
origin_lat = float(ds0.attrs['origin_lat'])
origin_lon = float(ds0.attrs['origin_lon'])
x0, y0, *_ = utm.from_latlon(origin_lat, origin_lon)
z0          = TOPO.z.interp(x=x0, y=y0).values
x_t, y_t, *_ = utm.from_latlon(lat_tower, lon_tower)
z_t         = TOPO.z.interp(x=x_t, y=y_t).values
x_tower     = x_t - x0
y_tower     = y_t - y0
z_tower     = z_t - z0
print(f"{'M2'} local coords: x={x_tower:.1f} m, y={y_tower:.1f} m, z={z_tower:.1f} m")

#DD height
z_dd     = ds0.z.values
ds0.close()
z_agl_dd = z_dd - z_tower

#%% Main — single pass through lidar files

n_files, n_dd, n_m2 = len(files), len(z_dd), len(heights_m2_all)
print(f"{n_files} lidar files found")

t_dd          = []
t_starts, t_ends = [], []
ws_dd_arr        = np.full((n_files, n_dd),  np.nan)
wd_dd_arr        = np.full((n_files, n_dd),  np.nan)
ws_dd_interp_arr = np.full((n_files, n_m2), np.nan)
wd_dd_interp_arr = np.full((n_files, n_m2), np.nan)
ws_m2_arr        = np.full((n_files, n_m2), np.nan)
wd_m2_arr        = np.full((n_files, n_m2), np.nan)
ri_arr           = np.full(n_files, np.nan)

for i, f in enumerate(files):
    ds      = xr.open_dataset(f)
    t_start = pd.Timestamp(ds.attrs['start_time'])
    t_end   = pd.Timestamp(ds.attrs['end_time'])
    t_dd.append(t_start + (t_end - t_start) / 2)
    t_starts.append(t_start)
    t_ends.append(t_end)

    U_xy = ds['U'].interp(x=float(x_tower), y=float(y_tower), method='linear')
    V_xy = ds['V'].interp(x=float(x_tower), y=float(y_tower), method='linear')
    ds.close()

    # Native lidar z levels
    ws_dd_arr[i] = np.sqrt(U_xy.values**2 + V_xy.values**2)
    wd_dd_arr[i] = (270 - np.degrees(np.arctan2(V_xy.values, U_xy.values))) % 360

    # Interpolated at all M2 heights
    U_m2 = U_xy.interp(z=heights_m2_all + z_tower, method='linear').values
    V_m2 = V_xy.interp(z=heights_m2_all + z_tower, method='linear').values
    ws_dd_interp_arr[i] = np.sqrt(U_m2**2 + V_m2**2)
    wd_dd_interp_arr[i] = (270 - np.degrees(np.arctan2(V_m2, U_m2))) % 360

    # M2 averaged over scan window (vector average for WD)
    M2_win = M2.sel(time=slice(t_start, t_end))
    if M2_win.time.size > 0:
        enough = lambda da: da.count('time') >= min_samples
        ws_m2_arr[i] = M2_win.WS.mean('time').where(enough(M2_win.WS)).values
        wd_m2_arr[i] = ((270 - np.degrees(np.arctan2(M2_win.V.mean('time'), M2_win.U.mean('time')))) % 360).where(enough(M2_win.U)).values

        # median, since M2 clips Ri at +-10
        ri_win = M2_win.Ri.sel(layer=ri_layer)
        ri_arr[i] = ri_win.median().where(enough(ri_win)).values
        
    print(f"{f} loaded")

t_dd = np.array(t_dd)
Ri = xr.DataArray(ri_arr, dims=['time'], coords={'time': t_dd})

# Build xarrays — two coordinate systems
coords_dd = {'time': t_dd, 'height': z_agl_dd}
coords_m2 = {'time': t_dd, 'height': heights_m2_all}

WS_dd        = xr.DataArray(ws_dd_arr,        dims=['time', 'height'], coords=coords_dd)
WD_dd        = xr.DataArray(wd_dd_arr,        dims=['time', 'height'], coords=coords_dd)
WS_dd_interp = xr.DataArray(ws_dd_interp_arr, dims=['time', 'height'], coords=coords_m2)
WD_dd_interp = xr.DataArray(wd_dd_interp_arr, dims=['time', 'height'], coords=coords_m2)
WS_m2        = xr.DataArray(ws_m2_arr,        dims=['time', 'height'], coords=coords_m2)
WD_m2        = xr.DataArray(wd_m2_arr,        dims=['time', 'height'], coords=coords_m2)

hours_of_day = np.array([(pd.Timestamp(t).hour - utc_offset) % 24 for t in t_dd])
both_valid   = (WS_dd_interp.notnull().any('height').values &
                WS_m2.notnull().any('height').values)

#%% Plot 1 — Scan-averaged time series at each M2 height

os.makedirs(os.path.join(cd, 'figures', 'validate_DD_M2'), exist_ok=True)

plot_cfg = [
    ('WS', WS_dd_interp, WS_m2, r'$U$ [m s$^{-1}$]',     [0, 25]),
    ('WD', WD_dd_interp, WD_m2, r'$\gamma$ [$^\circ$]', [0, 360]),
]

t_ts = pd.Period(month_ts, 'M')
sel_ts = slice(t_ts.start_time, t_ts.end_time)
M2_ts = M2.sel(time=sel_ts)

for varname, dd_vals, m2_vals, ylabel, ylim in plot_cfg:
    fig, axes = plt.subplots(len(heights_plot), 1, figsize=(18, 8), sharex=True, squeeze=False)
    for j, h in enumerate(heights_plot):
        ax = axes[j, 0]
        ax.plot(M2_ts.time, M2_ts[varname].sel(height=h).values, '-', color='k', lw=0.5,
                alpha=0.3, zorder=1, label='M2 (1 min)')
        ax.scatter(m2_vals.time.sel(time=sel_ts), m2_vals.sel(height=h, time=sel_ts).values, color='k', s=10, zorder=2,alpha=0.5, label='M2 (30 min)')
        ax.scatter(dd_vals.time.sel(time=sel_ts), dd_vals.sel(height=h, time=sel_ts).values, color='b', s=10, zorder=3, label='Lidar (30 min)')
        ax.set_title(f'z = {h} m')
        ax.set_xlim([t_ts.start_time, t_ts.end_time])
        ax.set_ylabel(ylabel)
        ax.set_ylim(ylim)
        ax.grid(alpha=0.4)
        if j == 0:
            ax.legend(fontsize=11,loc='upper right')
    axes[-1, 0].xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
    fig.tight_layout()
    fig.savefig(os.path.join(cd, 'figures', 'validate_DD_M2', f'{varname}_timeseries.png'),
                dpi=300, bbox_inches='tight')

#%% Plot 2 — Error histograms at each M2 height

dWS = (WS_dd_interp - WS_m2)
dWD = (((WD_dd_interp - WD_m2) + 180) % 360 - 180).where(WS_m2 >= min_ws)

# M2 heights with lidar–M2 pairs, shared by histograms and regressions
heights_cmp = [h for h in heights_m2_all if (np.isfinite(WS_dd_interp.sel(height=h)) & np.isfinite(WS_m2.sel(height=h))).sum() > 1]

fig_h, axes_h = plt.subplots(2, len(heights_cmp), figsize=(5 * len(heights_cmp), 9), squeeze=False)

for j, h in enumerate(heights_cmp):
    for row, (d, xlabel, color, unit, fmt,xlim) in enumerate([
        (dWS.sel(height=h).values, r'$\Delta U$ [m s$^{-1}$]', 'steelblue', ' m s$^{-1}$', '.2f',[-10,10]),
        (dWD.sel(height=h).values, r'$\Delta\gamma$ [$^\circ$]', 'coral',     '°',    '.1f',[-180,180]),
    ]):
        ok  = np.isfinite(d)
        ax  = axes_h[row, j]
        ax.axvline(0, color='k', lw=1, ls='--')
        ax.set_title(f'z = {h:.0f} m')
        ax.set_xlabel(xlabel)
        ax.set_ylabel('Count')
        ax.grid(alpha=0.3)
        ax.set_xlim(xlim)
        if ok.sum() == 0:
            ax.text(0.5, 0.5, 'No valid data', transform=ax.transAxes,
                    ha='center', va='center', fontsize=12, color='red')
        else:
            bias = np.mean(d[ok])
            rms  = np.sqrt(np.mean(d[ok]**2))
            ax.hist(d[ok], bins=30, color=color, edgecolor='k', linewidth=0.5)
            ax.text(0.97, 0.95,
                    fr'Bias = {bias:+{fmt}}{unit}'+'\n'+fr'RMS  = {rms:{fmt}}{unit}',
                    transform=ax.transAxes, ha='right', va='top', fontsize=11,
                    bbox=dict(boxstyle='round', fc='white', alpha=0.7))

fig_h.tight_layout()
fig_h.savefig(os.path.join(cd, 'figures', 'validate_DD_M2', 'error_histograms.png'),
              dpi=300, bbox_inches='tight')

#%% Plot 2b — Linear regression lidar DD vs M2 at each M2 height

# lidar direction moved to the branch closest to M2, so that wd_dd = wd_m2 + delta_wd
WD_dd_shift = WD_m2 + dWD

reg_cfg = [(WS_dd_interp, WS_m2, r'$U$', r'm s$^{-1}$',[0,5,10,15,20,25]),
           (WD_dd_shift,  WD_m2, r'$\gamma$', r'$^\circ$',[0,90,180,270,360])]

fig_r, axes_r = plt.subplots(2, len(heights_cmp), figsize=(4 * len(heights_cmp), 8), squeeze=False)
for j, h in enumerate(heights_cmp):
    for row, (dd_vals, m2_vals, sym, unit,ticks) in enumerate(reg_cfg):
        ax = axes_r[row, j]
        x = m2_vals.sel(height=h).values
        y = dd_vals.sel(height=h).values
        ok = np.isfinite(x) & np.isfinite(y)
        ax.set_title(f'z = {h:.0f} m')
        if ok.sum() < 2:
            ax.text(0.5, 0.5, 'No valid data', transform=ax.transAxes,
                    ha='center', va='center', fontsize=12, color='red')
            continue
        lims = [np.min([x[ok], y[ok]]), np.max([x[ok], y[ok]])]
        ax.scatter(x[ok], y[ok], s=5, color='k', alpha=0.3)
        ax.plot(lims, lims, '--', color='gray', lw=1)
        lr = linregress(x[ok], y[ok])
        ax.plot(lims, lr.intercept + lr.slope * np.array(lims), color='r', lw=1.5)
        ax.text(0.03, 0.97, f'$y$ = {lr.slope:.2f}$x$ {lr.intercept:+.2f}\n$R^2$ = {lr.rvalue**2:.2f}\nN = {ok.sum()}',
                transform=ax.transAxes, ha='left', va='top', fontsize=10,
                bbox=dict(boxstyle='round', fc='white', alpha=0.7))
        ax.set_xlim(lims)
        ax.set_ylim(lims)
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_aspect('equal')
        ax.set_xlabel(f'{sym} (M2) [{unit}]')
        ax.set_ylabel(f'{sym} (lidar) [{unit}]')
        ax.grid(alpha=0.3)
fig_r.tight_layout()
fig_r.savefig(os.path.join(cd, 'figures', 'validate_DD_M2', 'linear_regression.png'),
              dpi=300, bbox_inches='tight')

#%% Plot 3 — avg_hours-averaged vertical U profiles side by side (time history)

WS_dd_mat = WS_dd.values.copy()
WS_m2_mat = WS_m2.values.copy()
WS_dd_mat[~both_valid] = np.nan
WS_m2_mat[~both_valid] = np.nan
valid_z = np.isfinite(z_agl_dd) & (z_agl_dd >= 0)

def mean_ci_min(f):
    if np.isfinite(f).sum() < min_samples:
        return np.nan, np.nan, np.nan
    return utl.mean_ci(f, max_ci)

def binned_profiles(mask):
    dd = np.array([mean_ci_min(WS_dd_mat[mask, k]) for k in range(n_dd)]).T
    m2 = np.array([mean_ci_min(WS_m2_mat[mask, k]) for k in range(n_m2)]).T
    return dd, m2

def plot_profile(ax, dd, m2, dx=0, color_dd='b', color_m2='k', label=None):
    valid = valid_z & np.isfinite(dd[0])
    ax.fill_betweenx(z_agl_dd[valid], dd[1][valid] + dx, dd[2][valid] + dx,
                     color=color_dd, alpha=0.2, zorder=1)
    ax.plot(dd[0][valid] + dx, z_agl_dd[valid], color=color_dd, lw=1.5, zorder=2, label=label)
    ok = np.isfinite(m2[0])
    ax.errorbar(m2[0][ok] + dx, heights_m2_all[ok],
                xerr=[m2[0][ok] - m2[1][ok], m2[2][ok] - m2[0][ok]],
                fmt='o', color=color_m2, ms=5, mec='k', mew=0.5,
                elinewidth=1, capsize=2, zorder=3)

bin_hour    = hours_of_day // avg_hours
unique_bins = np.unique(bin_hour[both_valid])
prof_hour   = {b: binned_profiles(bin_hour == b) for b in unique_bins}

# gap so that no two profiles (with CI) overlap
lo_all = np.nanmin([np.nanmin(np.where(np.isfinite(p[0]), p[1], np.nan)) for dd, m2 in prof_hour.values() for p in (dd, m2)])
hi_all = np.nanmax([np.nanmax(np.where(np.isfinite(p[0]), p[2], np.nan)) for dd, m2 in prof_hour.values() for p in (dd, m2)])
gap = 1.2 * (hi_all - lo_all)

fig_p, ax_p = plt.subplots(figsize=(18, 6))
for k, b in enumerate(unique_bins):
    dd, m2 = prof_hour[b]
    plot_profile(ax_p, dd, m2, dx=k * gap - lo_all,
                 label=('Lidar', None)[k > 0])

ax_p.set_xticks(np.arange(len(unique_bins)) * gap + (hi_all - lo_all) / 2,
                [f'{b * avg_hours:02d}' for b in unique_bins])
ax_p.add_artist(AnchoredSizeBar(ax_p.transData, 5, r'5 m s$^{-1}$', 'upper left',
                                pad=0.5, frameon=True, size_vertical=2))
ax_p.plot([], [], 'o', color='k', mec='k', label='M2')
ax_p.set_xlim(-0.1 * gap, len(unique_bins) * gap)
ax_p.set_xlabel('Hour of day (MST)')
ax_p.set_ylabel('Height AGL [m]')
ax_p.grid(alpha=0.3, axis='y')
ax_p.legend(fontsize=10, loc='upper right')
fig_p.tight_layout()
fig_p.savefig(os.path.join(cd, 'figures', 'validate_DD_M2', 'WS_profiles_avgourly.png'),
              dpi=300, bbox_inches='tight')

#%% Plot 4 — monthly U profiles by stability (bulk Richardson number 2–50 m)

month    = pd.DatetimeIndex(t_dd).to_period('M')
months   = month[both_valid].unique().sort_values()
classes  = {'Unstable ($Ri_b<0$)': (Ri.values < 0, 'r'),
            'Stable ($Ri_b>0$)':   (Ri.values > 0, 'b')}

fig_s, axes_s = plt.subplots(1, len(months), figsize=(4 * len(months), 6), sharex=True, sharey=True, squeeze=False)
for ax, m in zip(axes_s[0], months):
    for name, (cls, c) in classes.items():
        mask = (month == m) & cls & both_valid
        if mask.sum() == 0:
            continue
        dd, m2 = binned_profiles(mask)
        plot_profile(ax, dd, m2, color_dd=c, color_m2=c, label=f'{name}, N={mask.sum()}')
    ax.set_title(m.strftime('%b %Y'))
    ax.set_xlabel(r'$U$ [m s$^{-1}$]')
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9, loc='upper left')
axes_s[0, 0].set_ylabel('Height AGL [m]')
fig_s.tight_layout()
fig_s.savefig(os.path.join(cd, 'figures', 'validate_DD_M2', 'WS_profiles_monthly_stability.png'),
              dpi=300, bbox_inches='tight')
