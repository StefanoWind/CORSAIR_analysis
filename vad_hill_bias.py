# -*- coding: utf-8 -*-
'''
Bias of a VAD-scanning lidar placed on top of a 2D Gaussian hill, flow from Jackson and Hunt linear theory
'''
import os
cd=os.path.dirname(__file__)
import numpy as np
import xarray as xr
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import brentq
from scipy.special import kv
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.family'] = 'serif'
matplotlib.rcParams['mathtext.fontset'] = 'cm'
matplotlib.rcParams['font.size'] = 12
plt.close('all')

#%% Inputs
H=100#[m] hill height
FWHM=2000#[m] hill full width at half maximum
z0=0.03#[m] roughness length
U_ref=10#[m/s] upstream wind speed at z_ref
z_ref=100#[m] reference height
kappa=0.4#von Karman constant
phis=[15,30]#[deg] half opening angle (from zenith)
heights=np.arange(10,301,10)#[m] measurement heights above lidar
azi=np.arange(0,360,1)#[deg] VAD azimuths (0 = along wind)

x=np.arange(-20000,20000,5)#[m] periodic FFT domain, wide to avoid image hills
zeta=z0+np.arange(0,801,1)#[m] height above ground

colors={15:'#257de0',30:'#f47230'}

#%% Functions
def hill(x):
    sigma=FWHM/(2*np.sqrt(2*np.log(2)))
    return H*np.exp(-x**2/(2*sigma**2))

def U0(z):
    return u_star/kappa*np.log(z/z0)

def flow_field():
    L=FWHM/2

    #inner layer depth: l/L*ln(l/z0) = 2*kappa^2 [Jackson and Hunt, 1975]
    l=brentq(lambda l: l*np.log(l/z0)-2*kappa**2*L,z0*1.01,L)
    U_L=U0(L)
    U_l=U0(l)

    k=2*np.pi*np.fft.rfftfreq(len(x),x[1]-x[0])
    h_hat=np.fft.rfft(hill(x))
    K,Z=np.meshgrid(k,zeta,indexing='ij')

    #surface speed-up of outer potential flow, decaying as exp(-|k|z) [Jackson and Hunt, 1975]
    sigma0_hat=np.abs(k)*h_hat

    #inner-layer shear-stress correction with linearized mixing-length closure, no slip at z0 [Jackson and Hunt, 1975; Mason and Sykes, 1979]
    beta=1j*K*U_l/(2*kappa*u_star)
    with np.errstate(all='ignore'):
        inner=1-kv(0,2*np.sqrt(beta*Z))/kv(0,2*np.sqrt(beta*z0))
    inner=np.nan_to_num(inner,nan=1.0)
    inner[0,:]=0

    #composite: inner (z<l) advected by U(l), middle/outer layer inviscid shear-flow distortion U_L^2/U0(z) [Jackson and Hunt, 1975]
    du_hat=U_L**2/U0(np.maximum(Z,l))*sigma0_hat[:,None]*np.exp(-K*Z)*inner
    du=np.fft.irfft(du_hat,n=len(x),axis=0)

    X=xr.DataArray(x,coords={'x':x})
    Zt=xr.DataArray(zeta,coords={'zeta':zeta})
    h=hill(X)
    u=U0(Zt)+xr.DataArray(du,coords={'x':x,'zeta':zeta})

    #continuity in terrain-following coordinates (z=zeta+h): du/dx|_zeta + dOmega/dzeta = 0,
    #with Omega = w - u*dh/dx the contravariant vertical velocity, Omega=0 at ground [Gal-Chen and Somerville, 1975]
    Omega=-xr.apply_ufunc(cumulative_trapezoid,u.differentiate('x'),
                          input_core_dims=[['zeta']],output_core_dims=[['zeta']],
                          kwargs={'x':zeta,'initial':0})
    w=u*h.differentiate('x')+Omega
    field=xr.Dataset({'u':u.transpose('x','zeta'),'w':w.transpose('x','zeta')}).sel(x=slice(-3000,3000))
    field.attrs={'l':l,'U_L':U_L}
    return field

def vad(field,phi):
    ph=np.radians(phi)
    th=xr.DataArray(np.radians(azi),coords={'azimuth':azi})
    r=xr.DataArray(heights,coords={'height':heights})/np.cos(ph)

    xb=r*np.sin(ph)*np.cos(th)
    zeta_b=H+r*np.cos(ph)-hill(xb)
    pts=field.interp(x=xb,zeta=zeta_b)
    rws=pts.u*np.sin(ph)*np.cos(th)+pts.w*np.cos(ph)

    #first-harmonic fit rws = a0 + a1*cos(th) + b1*sin(th) [Browning and Wexler, 1968]
    A=np.column_stack([np.ones(len(azi)),np.cos(th.values),np.sin(th.values)])
    a0,a1,b1=np.linalg.lstsq(A,rws.transpose('azimuth','height').values,rcond=None)[0]
    ws=xr.DataArray(np.hypot(a1,b1)/np.sin(ph),coords={'height':heights})
    w=xr.DataArray(a0/np.cos(ph),coords={'height':heights})
    return ws,w

#%% Main
u_star=kappa*U_ref/np.log(z_ref/z0)
field=flow_field()
true=field.interp(x=0,zeta=heights).rename({'zeta':'height'}).drop_vars('x')
speedup=true.u/U0(xr.DataArray(heights,coords={'height':heights}))

#first-order bias from horizontal gradient of w at hilltop: WS_vad - u = z*dw/dx [Bingol et al., 2008]
dwdx=field.w.differentiate('x').interp(x=0,zeta=heights).rename({'zeta':'height'}).drop_vars('x')

out=[]
for phi in phis:
    ws,w=vad(field,phi)
    out.append(xr.Dataset({'ws_vad':ws,'w_vad':w,'u_true':true.u,
                           'bias_ws':(ws/true.u-1)*100,
                           'bias_ws_1st':heights*dwdx/true.u*100}).expand_dims(phi=[phi]))
res=xr.concat(out,dim='phi')
res['speedup']=speedup

print(f"u*={u_star:.3f} m/s, inner layer l={field.attrs['l']:.1f} m, U(L)={field.attrs['U_L']:.2f} m/s")
print(res[['speedup','bias_ws','bias_ws_1st']].sel(height=[10,50,100,200,300]).to_dataframe().round(3))

#%% Plots
fig,axs=plt.subplots(1,2,figsize=(10,5),sharey=True)
axs[0].plot(res.speedup,res.height,color='k')
axs[0].set_xlabel(r'Speed-up $u(0,\zeta)/U_0(\zeta)$')
axs[0].set_ylabel('Height above hilltop [m]')
for phi in phis:
    axs[1].plot(res.bias_ws.sel(phi=phi),res.height,color=colors[phi],label=rf'$\phi={phi}^\circ$')
axs[1].axvline(0,color='k',linewidth=0.5)
axs[1].set_xlabel('VAD WS bias [%]')
axs[1].legend(frameon=False)
for ax in axs:
    ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(cd,'figures','vad_hill_bias.png'),dpi=200)

f=field.sel(x=slice(-3000,3000),zeta=slice(0,500))
X,Zt=np.meshgrid(f.x,f.zeta,indexing='ij')
Zabs=Zt+hill(X)
fig,axs=plt.subplots(2,1,figsize=(10,7),sharex=True)
cf0=axs[0].pcolormesh(X,Zabs,f.u/U0(Zt),cmap='Blues',shading='gouraud')
plt.colorbar(cf0,ax=axs[0],label=r'$u/U_0(\zeta)$')
wmax=float(np.abs(f.w).max())
cf1=axs[1].pcolormesh(X,Zabs,f.w,cmap='RdBu_r',vmin=-wmax,vmax=wmax,shading='gouraud')
plt.colorbar(cf1,ax=axs[1],label=r'$w$ [m s$^{-1}$]')
for ax in axs:
    ax.fill_between(f.x,0,hill(f.x),color='#9c9c9c')
    for phi in phis:
        rmax=heights[-1]/np.cos(np.radians(phi))
        for s in [-1,1]:
            ax.plot([0,s*rmax*np.sin(np.radians(phi))],[H,H+heights[-1]],color=colors[phi],linewidth=2,
                    label=rf'$\phi={phi}^\circ$' if s==1 else None)
    ax.set_ylabel(r'$z$ [m]')
    ax.set_ylim(0,H+500)
axs[0].legend(frameon=False,loc='upper right')
axs[0].set_title(rf'Jackson-Hunt, $H={H}$ m, FWHM$={FWHM}$ m, $z_0={z0}$ m')
axs[1].set_xlabel(r'$x$ [m]')
plt.tight_layout()
plt.savefig(os.path.join(cd,'figures','vad_hill_flow.png'),dpi=200)
