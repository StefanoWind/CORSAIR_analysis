# -*- coding: utf-8 -*-
"""
Composite normalized wind speed maps from dual-Doppler scans at one height, with
one subplot per wind direction sector. One figure per stability class, one per season,
and one per M2 wind speed percentile class. Scans are selected by volume-average WS range,
WD, and spatial uniformity criteria. WS (and U, V) are normalized by each scan's
volume average before compositing.
"""

import os
cd = os.getcwd()
import glob
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib import pyplot as plt
import matplotlib
import warnings
import utm
import utils as utl

warnings.filterwarnings('ignore')
plt.close('all')

matplotlib.rcParams['font.family'] = 'serif'
matplotlib.rcParams['mathtext.fontset'] = 'cm'
matplotlib.rcParams['font.size'] = 12

#%% Inputs
source_dd     = os.path.join(cd, 'data/corsair/fc.ddoppler.z01.c1/*.nc')
source_m2     = os.path.join(cd, 'data/m2.20260120.20261220.qc.nc')
source_layout = os.path.join(cd, 'data/CORSAIR_layout.xlsx')
source_topo   = os.path.join(cd, 'data/FC_topo_v2.nc')

ws_range     = [2, 20]   # [m/s] volume-avg WS selection range
wd_width     = 30        # [deg] width of each wind direction sector
max_sigma_ws = 1         # [m/s] max error in wind speed
max_sigma_wd = 10        # [deg] max error in wind direction
max_ws       = 2         # [normalized] max normalized WS (outlier filter)
max_ws_std   = 3.0       # [m/s] max spatial std of WS (uniformity criterion)
max_wd_std   = 30.0      # [deg] max circular std of WD (uniformity criterion)
max_ci       = 0.2         # [normalized] max bootstrap CI width; wider grid cells set to NaN
height_plot  = 50        # [m] height of the maps above the origin (closest grid level is used)
stride       = 4
levels       = np.arange(0.4, 1.21, 0.05)  # contour levels of normalized WS
topo_levels  = 100
ncols        = 4         # number of subplot columns
markers      = {'Wind turbine': utl.three_point_star(), 'Met tower': '^'}
utc_offset   = 7         # M2 timestamps are MST = UTC-7
ri_layer     = '2-50m'   # M2 layer of the bulk Richardson number
height_ws_m2 = 50        # [m] M2 height of the wind speed used for the classes
ws_pct_m2    = [0, 33.3, 66.6, 100]  # [%] percentile edges of the M2 wind speed classes
min_samples  = 10        # minimum number of valid M2 samples per scan

#%% Load scans: volume statistics and normalized velocity at the selected height

files   = sorted(glob.glob(source_dd))
n_files = len(files)
assert n_files > 0, f"No files found in {source_dd}"

ds0 = xr.open_dataset(files[0])
x, y, z = ds0.x.values, ds0.y.values, ds0.z.values
attrs0   = ds0.attrs
ds0.close()
iz = np.abs(z - height_plot).argmin()

M2 = xr.open_dataset(source_m2)
M2['time'] = M2.time + np.timedelta64(utc_offset, 'h')
Ri_1min = M2.Ri.sel(layer=ri_layer).load()
WS_1min = M2.WS.sel(height=height_ws_m2).load()
WD_1min = M2.WD.sel(height=height_ws_m2).load()
UV_1min = xr.concat([-WS_1min * np.sin(np.radians(WD_1min)), -WS_1min * np.cos(np.radians(WD_1min))], dim='comp')
M2.close()

ws_avgs  = np.full(n_files, np.nan)
wd_avgs  = np.full(n_files, np.nan)
ws_stds  = np.full(n_files, np.nan)
wd_stds  = np.full(n_files, np.nan)
ri       = np.full(n_files, np.nan)
ws_m2    = np.full(n_files, np.nan)
t_mid    = []
U_stack  = np.full((n_files, len(x), len(y)), np.nan)
V_stack  = np.full((n_files, len(x), len(y)), np.nan)
WS_stack = np.full((n_files, len(x), len(y)), np.nan)

for i, f in enumerate(files):
    with xr.open_dataset(f) as ds:
        ds.load()
    t_start = pd.Timestamp(ds.attrs['start_time'])
    t_end   = pd.Timestamp(ds.attrs['end_time'])
    t_mid.append(t_start + (t_end - t_start) / 2)

    # median, since M2 clips Ri at +-10
    ri_win = Ri_1min.sel(time=slice(t_start, t_end))
    if ri_win.count() >= min_samples:
        ri[i] = ri_win.median()

    # vector average, as in validate_lidar_M2
    uv_win = UV_1min.sel(time=slice(t_start, t_end))
    if uv_win.isel(comp=0).count() >= min_samples:
        ws_m2[i] = np.sqrt((uv_win.mean('time')**2).sum('comp'))

    qc = ds.where(ds.sigma_WS < max_sigma_ws).where(ds.sigma_WD < max_sigma_wd)
    ws = qc['WS'].values.ravel()
    u  = qc['U'].values.ravel()
    v  = qc['V'].values.ravel()

    ok = np.isfinite(ws) & np.isfinite(u) & np.isfinite(v) & (ws > 0)
    if ok.sum() < 10:
        continue

    ws_avgs[i] = np.mean(ws[ok])
    ws_stds[i] = np.std(ws[ok])

    # Circular mean and std via unit wind vectors [Mardia & Jupp, 2000]
    u_mn = np.mean(u[ok] / ws[ok])
    v_mn = np.mean(v[ok] / ws[ok])
    wd_avgs[i] = (270 - np.degrees(np.arctan2(v_mn, u_mn))) % 360
    R = np.sqrt(u_mn**2 + v_mn**2)
    wd_stds[i] = np.degrees(np.sqrt(-2 * np.log(np.clip(R, 1e-10, 1))))

    lev     = ds.isel(z=iz)
    ws_norm = lev['WS'].values / ws_avgs[i]
    good    = ws_norm <= max_ws
    U_stack[i]  = np.where(good, lev['U'].values / ws_avgs[i], np.nan)
    V_stack[i]  = np.where(good, lev['V'].values / ws_avgs[i], np.nan)
    WS_stack[i] = np.where(good, ws_norm, np.nan)

print(f"{n_files} lidar files loaded, {np.isfinite(ri).sum()} with valid Ri, {np.isfinite(ws_m2).sum()} with valid M2 wind speed")

#%% Selections

uniform = (
    (ws_avgs >= ws_range[0]) & (ws_avgs <= ws_range[1]) &
    (ws_stds <= max_ws_std) &
    (wd_stds <= max_wd_std)
)

season = pd.DatetimeIndex(t_mid).to_series().to_xarray().dt.season.values

cases = {'unstable': (r'Unstable ($Ri_b\leq0$)', ri <= 0),
         'stable':   (r'Stable ($Ri_b>0$)',      ri > 0)}
cases.update({s: (s, season == s) for s in ['DJF', 'MAM', 'JJA', 'SON']})

# percentiles over the selected scans, so that the classes have similar size
ws_edges_m2 = np.nanpercentile(ws_m2[uniform], ws_pct_m2)
for i in range(len(ws_pct_m2) - 1):
    p_lo, p_hi = ws_pct_m2[i], ws_pct_m2[i + 1]
    lo, hi     = ws_edges_m2[i], ws_edges_m2[i + 1]
    below_hi   = ws_m2 <= hi if p_hi == 100 else ws_m2 < hi
    cases[f'M2_ws_p{p_lo:g}-{p_hi:g}'] = (fr'$U$ from M2 at {height_ws_m2} m {lo:.1f}-{hi:.1f} m s$^{{-1}}$ ({p_lo:g}-{p_hi:g} percentile)',
                                         (ws_m2 >= lo) & below_hi)

#%% Layout and topography in local (lidar-origin) coordinates

x0_utm, y0_utm, *_ = utm.from_latlon(attrs0['origin_lat'], attrs0['origin_lon'])
TOPO       = xr.open_dataset(source_topo)
TOPO_local = TOPO.assign_coords(x=TOPO.x - x0_utm, y=TOPO.y - y0_utm)

Layout = pd.read_excel(source_layout, sheet_name='Assets')
x_utm, y_utm, *_ = utm.from_latlon(Layout['Latitude'].values, Layout['Longitude'].values)
Layout['x'], Layout['y'] = x_utm - x0_utm, y_utm - y0_utm

#%% Plots: one figure per case, one subplot per wind direction sector

save_dir = os.path.join(cd, 'figures', 'wind_map_stats')
os.makedirs(save_dir, exist_ok=True)

def composite(stack):
    flat = stack.reshape(len(stack), -1)
    return np.array([utl.mean_ci(f, max_ci)[0] for f in flat.T]).reshape(len(x), len(y))

wd_centers = np.arange(0, 360, wd_width)
nrows      = int(np.ceil(len(wd_centers) / ncols))

for case, (title, in_case) in cases.items():
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols + 1, 3 * nrows + 0.7),
                             sharex=True, sharey=True, squeeze=False, layout='constrained')
    for ax in axes.flat[len(wd_centers):]:
        ax.set_visible(False)

    for ax, wd_center in zip(axes.flat, wd_centers):
        in_sector = np.abs((wd_avgs - wd_center + 180) % 360 - 180) <= wd_width / 2
        sel = uniform & in_case & in_sector

        ax.set_facecolor((0, 0, 0, 0.2))
        ax.contour(TOPO_local.x.values, TOPO_local.y.values, TOPO_local.z.values.T,
                   colors='k', linewidths=0.5, alpha=0.4, levels=topo_levels)

        WS_comp = composite(WS_stack[sel]) if sel.any() else np.full((len(x), len(y)), np.nan)
        if np.isfinite(WS_comp).any():
            U_comp = composite(U_stack[sel])
            V_comp = composite(V_stack[sel])
            ax.contourf(x, y, WS_comp.T, levels, cmap='coolwarm', extend='both', zorder=0)
            ax.contour(x, y, WS_comp.T, levels, colors='k', alpha=0.25, linewidths=1)
            ax.quiver(x[::stride], y[::stride], U_comp[::stride, ::stride].T, V_comp[::stride, ::stride].T,
                      angles='xy', pivot='middle', scale=levels[-1] / 100, scale_units='xy',
                      width=0.003, color='k', alpha=0.8)
        else:
            ax.text(0.5, 0.5, 'No valid data', transform=ax.transAxes,
                    ha='center', va='center', fontsize=12, color='red')

        for name, marker in markers.items():
            asset = Layout[Layout['Description'] == name]
            ax.plot(asset['x'], asset['y'], ls='none', marker=marker, markersize=10, color='g', label=name)

        ax.set_title(fr'${(wd_center - wd_width / 2) % 360:.0f}-{wd_center + wd_width / 2:.0f}^\circ$, N = {sel.sum()}')
        ax.set_xlim(x.min(), x.max())
        ax.set_ylim(y.min(), y.max())
        ax.set_xticks(np.arange(np.ceil(x.min() / 250) * 250, x.max() + 1, 250))
        ax.set_yticks(np.arange(np.ceil(y.min() / 250) * 250, y.max() + 1, 250))
        ax.tick_params(axis='x', rotation=45)
        ax.set_aspect('equal')
        ax.grid(alpha=0.5)

    for ax in axes[-1]:
        ax.set_xlabel(r'$x$ [m]')
    for ax in axes[:, 0]:
        ax.set_ylabel(r'$y$ [m]')
    axes[0, 0].legend(fontsize=10, loc='lower left')

    cmap = matplotlib.colormaps['coolwarm']
    norm = matplotlib.colors.BoundaryNorm(levels, cmap.N, extend='both')
    fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap), ax=axes, pad=0.01,
                 label=r'$U_{norm}$')
    fig.suptitle(f'{title}, $z$ = {z[iz]:g} m')
    fig.savefig(os.path.join(save_dir, f'WS_map_{z[iz]:.0f}m_{case}.png'), dpi=200)
    plt.close(fig)
    print(f'{title}: {(uniform & in_case).sum()} scans selected')
