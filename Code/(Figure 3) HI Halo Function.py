import numpy as np
import matplotlib.pyplot as plt
import astropy.units as u
import astropy.constants as c
from UsefulFunctions import pltStandardSetup_paper, getUnitString
from colossus.cosmology import cosmology
from colossus.lss.mass_function import massFunction
from ModelClass import HaloModel
from matplotlib.colors import ListedColormap
pltStandardSetup_paper()

params = {'flat': True, 
          'H0': 70.4, 
          'Om0': 0.308, 'Ob0': 0.0455, 'Ode0' : 0.692,
          'sigma8': 0.81, 'ns': 0.95}
cosmology.setCosmology('myCosmo', **params)

scatParams = np.concatenate(([0], 10**np.arange(-1, 4+0.5, 0.5)))
M200s = 10**np.arange(9.5, 10+0.01, 0.01) * u.M_sun

model = HaloModel({'method': 'Ludlow2016'}, M200s[0], scatParams[0], directory='Fig_Mass_Func')

colors = plt.get_cmap('coolwarm', len(scatParams)-1)(range(len(scatParams)-1))
colors = np.vstack(([0, 0, 0, 1], colors))
colors = ListedColormap(colors)

dn_dlnM  = massFunction(M200s/u.M_sun, 0, mdef = '200c', model = 'tinker08', q_out = 'dndlnM')
dn_dlogM = np.log(10) * dn_dlnM

fig, ax = plt.subplots(1,1, figsize=(91.5*0.0393700787, 0.25*248*0.0393700787))
fig.subplots_adjust(bottom=0.17, right=0.88, left=0.175, top=0.95)

MHIs_arr = np.zeros((len(scatParams), len(M200s))) * u.M_sun

for i,scatParam in enumerate(scatParams):
    model.scatteringParam = scatParam
    MHIs = model.HProfile.HIMassCalculator()
    MHIs_arr[i] = MHIs
    ax.plot(np.log10(MHIs/u.M_sun), np.log10(dn_dlogM), marker='',
            c=colors(i), 
            zorder = 4    if i == 0 else 3,
            ls     = '--' if i == 0 else '-'
            )

sm = plt.cm.ScalarMappable(cmap=colors, norm=plt.Normalize(0, 1))
ax.tick_params(axis = 'y', which='both', right=False)
cbar = fig.colorbar(sm, ax=ax, pad=0, location='right', label= "$\\sigma/m\\;\\left[\\mathrm{cm^{2}\\;g^{-1}} \\right]$")
cbar.ax.tick_params(which='both', direction='out')
cbar.ax.minorticks_off()
ticks_shifted = np.linspace(0+0.5/len(scatParams), 1-0.5/len(scatParams), len(scatParams))
cbar.set_ticks(ticks_shifted)

cbar.ax.grid(False)

cbar.set_ticklabels([f"$10^{{{int(np.log10(param)) if int(np.log10(param)) == np.log10(param) else np.round(np.log10(param),1)}}}$" if param not in [0, 1, 10] else str(int(param)) for param in scatParams ])


ax.set_xlabel(f'$\\log_{{10}} M_\\mathrm{{HI}}\\;\\left[{getUnitString(M200s)}\\right]$')
ax.set_ylabel('$\\log_{10}\\left(\\mathrm{d} n /\\mathrm{d}\\log_{10} M_\\mathrm{HI}\\right)\\;\\left[\\mathrm{Mpc^{-3}}\\right]$')
# ax.set_ylabel('$\\log\\left(\\frac{\\mathrm{d} n }{\\mathrm{d}\\ln M_\\mathrm{HI}}\\right)\\;\\left[\\mathrm{Mpc^{-3}}\\right]$')
ax.set_xlim(1, 10)
ax.set_ylim(-0.25, 0.2)

ax.set_yticks(np.arange(-0.25, 0.2+0.05, 0.05))
ax.set_xticks(np.arange(ax.get_xlim()[0],ax.get_xlim()[1]+1))

model.scatteringParam = 0
name = "HI_Halo_Function_paper" \
""
model.plot.savefig(fig, name + ".pdf")
model.plot.savefig(fig, name + ".png")
plt.close()
#plt.show()