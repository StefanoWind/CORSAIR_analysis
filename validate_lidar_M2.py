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
    load_data     = True   # True: load path_data and skip the lidar files; False: process and save to path_data
else:
    source_dd  = sys.argv[1]
    load_data     = False  
    
source_m2     = os.path.join(cd, 'data/m2.20260120.20261220.qc.nc')
source_layout = os.path.join(cd, 'data/CORSAIR_layout.xlsx')
source_topo   = os.path.join(cd, 'data/FC_topo_v2.nc')
path_data     = os.path.join(cd, 'data/validate_lidar_M2.nc')   # processed data needed for the plots


utc_offset = 7    # M2 timestamps are MST = UTC-7
max_ci     = 2    # [m s$^{-1}$] maximum bootstrap CI width; wider bins set to NaN
max_ci_wd  = 20   # [deg] same as max_ci, for wind direction
min_ws     = 2    # [m s$^{-1}$] minimum M2 wind speed for wind direction comparison
min_samples = 10  # minimum number of valid samples for any average
heights_plot=[20,50,80]   # [m] heights of the time series, one figure each
n_bins     = 40   # number of histogram bins, same edges at all heights
heights_bias = [20, 50, 80]   # [m] heights of the bias bar plot
h_pair     = [50, 80]   # [m] profiles use only scans with valid lidar and M2 at all these heights
h_sector   = 80   # [m] M2 height of the wind direction used for the sectors
ri_layer   = '2-50m'   # M2 layer of the bulk Richardson number

#%% Processing
if not load_data:
    FC        = pd.read_excel(source_layout, sheet_name='Assets').set_index('Name')
    lat_tower = float(FC.loc['M2', 'Latitude'])
    lon_tower = float(FC.loc['M2', 'Longitude'])

    TOPO = xr.open_dataset(source_topo)

    M2 = xr.open_dataset(source_m2).load()
    M2['time'] = M2.time + np.timedelta64(utc_offset, 'h')
    heights_m2_all = M2.height.values

    # Cartesian components for vector-averaging over scan windows
    M2['U'] = -M2.WS * np.sin(np.radians(M2.WD))
    M2['V'] = -M2.WS * np.cos(np.radians(M2.WD))

    files = sorted(glob.glob(source_dd))
    assert len(files)>0, f"No files found in {source_dd}"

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

    # Single pass through lidar files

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

        # M2 vector average over scan window, since the lidar speed is the magnitude of the mean U and V
        M2_win = M2.sel(time=slice(t_start, t_end))
        if M2_win.time.size > 0:
            enough = lambda da: da.count('time') >= min_samples
            U_win = M2_win.U.mean('time').where(enough(M2_win.U))
            V_win = M2_win.V.mean('time').where(enough(M2_win.V))
            ws_m2_arr[i] = np.sqrt(U_win**2 + V_win**2).values
            wd_m2_arr[i] = ((270 - np.degrees(np.arctan2(V_win, U_win))) % 360).values

            # median, since M2 clips Ri at +-10
            ri_win = M2_win.Ri.sel(layer=ri_layer)
            ri_arr[i] = ri_win.median().where(enough(ri_win)).values
        
        print(f"{f} loaded")

    DATA = xr.Dataset(coords={'time': np.array(t_dd), 'height_dd': z_agl_dd, 'height': heights_m2_all})
    DATA['WS_dd']        = (['time', 'height_dd'], ws_dd_arr)
    DATA['WD_dd']        = (['time', 'height_dd'], wd_dd_arr)
    DATA['WS_dd_interp'] = (['time', 'height'], ws_dd_interp_arr)
    DATA['WD_dd_interp'] = (['time', 'height'], wd_dd_interp_arr)
    DATA['WS_m2']        = (['time', 'height'], ws_m2_arr)
    DATA['WD_m2']        = (['time', 'height'], wd_m2_arr)
    DATA['Ri']           = (['time'], ri_arr)
    DATA['WS_m2_1min']   = M2.WS.rename({'time': 'time_1min'})
    DATA['WD_m2_1min']   = M2.WD.rename({'time': 'time_1min'})
    DATA.attrs = {'source_dd': source_dd, 'source_m2': source_m2, 'n_files': n_files,
                  'min_samples': min_samples, 'ri_layer': ri_layer, 'm2_average': 'vector'}
    DATA.drop_encoding().to_netcdf(path_data)
    print(f"Data saved to {path_data}")
else:
    DATA = xr.open_dataset(path_data).load()
    DATA.close()
    assert DATA.attrs.get('m2_average') == 'vector', f"{path_data} has scalar-averaged M2 wind speed, reprocess with load_data = False"
    print(f"Data loaded from {path_data}")

#%% Data for plots
WS_dd        = DATA.WS_dd
WD_dd        = DATA.WD_dd
WS_dd_interp = DATA.WS_dd_interp
WD_dd_interp = DATA.WD_dd_interp
WS_m2        = DATA.WS_m2
WD_m2        = DATA.WD_m2
Ri           = DATA.Ri
M2           = xr.Dataset({'WS': DATA.WS_m2_1min, 'WD': DATA.WD_m2_1min}).rename({'time_1min': 'time'})

z_agl_dd       = DATA.height_dd.values
heights_m2_all = DATA.height.values

#%% Plot 1 — Full time series, one figure per variable and height, one subplot per month

os.makedirs(os.path.join(cd, 'figures', 'validate_DD_M2'), exist_ok=True)

plot_cfg = [
    ('WS', WS_dd_interp, WS_m2, r'$U$ [m s$^{-1}$]',     [0, 25]),
    ('WD', WD_dd_interp, WD_m2, r'$\gamma$ [$^\circ$]', [0, 360]),
]

months = pd.period_range(DATA.time.values.min(), DATA.time.values.max(), freq='M')

for varname, dd_vals, m2_vals, ylabel, ylim in plot_cfg:
    for h in heights_plot:
        fig, axes = plt.subplots(len(months), 1, figsize=(18, 1.6 * len(months)), squeeze=False)
        fig.subplots_adjust(left=0.06, right=0.995, bottom=0.04, top=0.975, hspace=0.06)
        for ax, m in zip(axes[:, 0], months):
            sel = slice(m.start_time, m.end_time)
            m2_1min = M2[varname].sel(height=h, time=sel)
            m2_scan = m2_vals.sel(height=h).sel(time=sel)
            dd_scan = dd_vals.sel(height=h).sel(time=sel)
            # break the line where direction crosses north
            wrap = np.abs(np.diff(m2_1min.values, prepend=np.nan)) > 180
            ax.plot(m2_1min.time, np.where((varname == 'WD') & wrap, np.nan, m2_1min.values), '-', color='k', lw=0.5,
                    alpha=0.3, zorder=1, label='M2 (1 min)')
            ax.scatter(m2_scan.time, m2_scan.values, color='k', s=10, zorder=2, alpha=0.5, label='M2 (30 min)')
            ax.scatter(dd_scan.time, dd_scan.values, color='b', s=10, zorder=3, label='Lidar (30 min)')
            ax.set_ylabel(m.strftime('%b %Y'))
            ax.set_xlim([m.start_time, m.start_time + pd.Timedelta(days=m.days_in_month)])
            ax.set_xticks(pd.date_range(m.start_time, periods=m.days_in_month), np.arange(1, m.days_in_month + 1))
            ax.tick_params(labelbottom=ax is axes[-1, 0])
            # panel width proportional to month length, so that days align with the shared labels
            pos = ax.get_position()
            ax.set_position([pos.x0, pos.y0, pos.width * m.days_in_month / 31, pos.height])
            ax.set_ylim(ylim)
            ax.set_yticks(np.arange(0, 360, 90) if varname == 'WD' else np.arange(0, ylim[1], 5))
            ax.grid(alpha=0.4)
        axes[0, 0].legend(fontsize=11, loc='lower right', bbox_to_anchor=(1, 1), ncol=3, frameon=False, borderaxespad=0)
        axes[-1, 0].set_xlabel('Day of month (UTC)')
        fig.supylabel(f'{ylabel}, z = {h} m', x=0.005)
        fig.savefig(os.path.join(cd, 'figures', 'validate_DD_M2', f'{varname}_timeseries_{h}m.png'),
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
        ax.grid(alpha=1)
        ax.set_xlim(xlim)
        if ok.sum() == 0:
            ax.text(0.5, 0.5, 'No valid data', transform=ax.transAxes,
                    ha='center', va='center', fontsize=12, color='red')
        else:
            bias = np.mean(d[ok])
            rms  = np.sqrt(np.mean(d[ok]**2))
            ax.hist(d[ok], bins=np.linspace(*xlim, n_bins + 1), color=color, edgecolor='k', linewidth=0.5)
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
        ax.grid(alpha=1)
fig_r.tight_layout()
fig_r.savefig(os.path.join(cd, 'figures', 'validate_DD_M2', 'linear_regression.png'),
              dpi=300, bbox_inches='tight')

#%% Plot 3 — wind speed and direction profiles by season, wind sector and stability (bulk Richardson number 2–50 m)

# same scans for lidar and M2 at all heights
paired  = (WS_dd_interp.notnull() & WS_m2.notnull()).sel(height=h_pair).all('height').values
paired_wd = paired & dWD.notnull().sel(height=h_pair).all('height').values   # includes min_ws
valid_z = z_agl_dd >= 0

def mean_ci_min(f, max_ci):
    if np.isfinite(f).sum() < min_samples:
        return np.nan, np.nan, np.nan
    return utl.mean_ci(f, max_ci)

def binned_profiles(das, mask, max_ci, center=None):
    profiles = []
    for da in das:
        vals = da.values[mask]
        if center is not None:
            # unwrap direction around the sector center, so that N winds do not average to 180 deg
            vals = center + (vals - center + 180) % 360 - 180
        profiles.append(np.array([mean_ci_min(v, max_ci) for v in vals.T]).T)
    return profiles

def plot_profile(ax, dd, m2, color):
    ok = valid_z & np.isfinite(dd[0])
    ax.fill_betweenx(z_agl_dd[ok], dd[1][ok], dd[2][ok], color=color, alpha=0.2, zorder=1)
    ax.plot(dd[0][ok], z_agl_dd[ok], color=color, lw=1.5, zorder=2)
    ok = np.isfinite(m2[0])
    ax.errorbar(m2[0][ok], heights_m2_all[ok],
                xerr=[m2[0][ok] - m2[1][ok], m2[2][ok] - m2[0][ok]],
                fmt='o', color=color, ms=5, mec='k', mew=0.5,
                elinewidth=1, capsize=2, zorder=3)

seasons = ['DJF', 'MAM', 'JJA', 'SON']
sectors = ['N', 'E', 'S', 'W']
classes = {'Unstable ($Ri_b\leq0$)': (Ri.values <= 0, 'r'),
           'Stable ($Ri_b>0$)':   (Ri.values > 0, 'b')}

season = DATA.time.dt.season.values
wd_ref = WD_m2.sel(height=h_sector).values
in_sector = {s: np.abs((wd_ref - 90 * j + 180) % 360 - 180) <= 45 for j, s in enumerate(sectors)}

prof_cfg = [('WS', (WS_dd, WS_m2), paired,    max_ci,    r'$U$ [m s$^{-1}$]'),
            ('WD', (WD_dd, WD_m2), paired_wd, max_ci_wd, r'$\gamma$ [$^\circ$]')]

for varname, das, pair, ci, xlabel in prof_cfg:
    fig_s, axes_s = plt.subplots(len(seasons), len(sectors), figsize=(16, 18), sharex=True, sharey=True)
    for i, s in enumerate(seasons):
        for j, sector in enumerate(sectors):
            ax = axes_s[i, j]
            for k, (cls, c) in enumerate(classes.values()):
                mask = (season == s) & in_sector[sector] & cls & pair
                if mask.sum() == 0:
                    continue
                dd, m2 = binned_profiles(das, mask, ci, 90 * j if varname == 'WD' else None)
                # direction repeated every 360 deg, so that N profiles show at both ends of the axis
                for shift in ([-360, 0, 360] if varname == 'WD' else [0]):
                    plot_profile(ax, dd + shift, m2 + shift, c)
                ax.text(0.54 if varname == 'WD' else 0.03, 0.97 - 0.07 * k, f'N = {mask.sum()}', color=c, transform=ax.transAxes,
                        ha='left', va='top', fontsize=12)
            ax.set_title(f'{s}, {sector}')
            ax.grid(alpha=1)
            if not ax.texts:
                ax.text(0.5, 0.5, 'No valid data', transform=ax.transAxes,
                        ha='center', va='center', fontsize=12, color='red')
    for name, (_, c) in classes.items():
        axes_s[0, 0].plot([], [], color=c, lw=1.5, label=name)
    axes_s[0, 0].legend(fontsize=11, loc='lower center' if varname == 'WD' else 'lower right')
    for ax in axes_s[-1]:
        ax.set_xlabel(xlabel)
        if varname == 'WD':
            ax.set_xlim([0, 360])
            ax.set_xticks(np.arange(0, 361, 90))
    for ax in axes_s[:, 0]:
        ax.set_ylabel('Height AGL [m]')
    fig_s.tight_layout()
    fig_s.savefig(os.path.join(cd, 'figures', 'validate_DD_M2', f'{varname}_profiles_season_sector_stability.png'),
                  dpi=300, bbox_inches='tight')

#%% Plot 4 — wind speed and direction bias by season, wind sector and height

width  = 0.8 / len(heights_bias)
colors = plt.cm.jet(np.linspace(0.1, 0.85, len(heights_bias)))

bias_cfg = [('WS', dWS, max_ci,    r'Bias of $U$ (lidar - M2) [m s$^{-1}$]'),
            ('WD', dWD, max_ci_wd, r'Bias of $\gamma$ (lidar - M2) [$^\circ$]')]

for varname, err_da, ci, ylabel in bias_cfg:
    fig_b, axes_b = plt.subplots(2, 2, figsize=(12, 8), sharex=True, sharey=True)
    for ax, s in zip(axes_b.flat, seasons):
        for k, h in enumerate(heights_bias):
            d = err_da.sel(height=h).values
            bias, low, top = np.array([mean_ci_min(d[(season == s) & in_sector[sector]], ci) for sector in sectors]).T
            ax.bar(np.arange(len(sectors)) + (k - (len(heights_bias) - 1) / 2) * width, bias, width,
                   yerr=[bias - low, top - bias], capsize=3, error_kw={'elinewidth': 1},
                   color=colors[k], edgecolor='k', linewidth=0.5, label=f'z = {h} m')
        if not (season == s).any():
            ax.text(0.5, 0.5, 'No valid data', transform=ax.transAxes,
                    ha='center', va='center', fontsize=12, color='red')
        ax.axhline(0, color='k', lw=1)
        ax.set_title(s)
        ax.set_xticks(np.arange(len(sectors)), sectors)
        ax.set_xlim(-0.5, len(sectors) - 0.5)
        ax.grid(alpha=0.3, axis='y')
        ax.set_axisbelow(True)
    axes_b[0, 0].legend(fontsize=11, loc='lower right')
    for ax in axes_b[-1]:
        ax.set_xlabel('Wind sector')
    for ax in axes_b[:, 0]:
        ax.set_ylabel(ylabel)
    fig_b.tight_layout()
    fig_b.savefig(os.path.join(cd, 'figures', 'validate_DD_M2', f'{varname}_bias_season_sector.png'),
                  dpi=300, bbox_inches='tight')
