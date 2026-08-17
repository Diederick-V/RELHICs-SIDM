import numpy as np
import matplotlib.pyplot as plt
import astropy.units as u
import astropy.constants as c
from ModelClass import HaloModel
from UsefulFunctions import getUnitString, pltStandardSetup_paper
from matplotlib.colors import ListedColormap
pltStandardSetup_paper()

M200s         = 10**np.arange(9.5, 10+0.01, 0.01) * u.M_sun
scatParams    = np.concatenate(([0], 10**np.arange(-1, 4+0.5, 0.5)))
rnorms        = np.logspace(-3, 1.1, 300)

model = HaloModel({'method': 'Ludlow2016'}, M200s[0], scatParams[0], 'Fig_Mass_Func')
model.EoS.EoS_data_directory = "Data//Benitez 2024//Benitez 2024_Eos.txt"
model.NFW.mu = 1.2

if True:
    model.densProfile.F_GridCreator()
    for scatParam in scatParams:
        model.scatteringParam = scatParam
        model.densProfile.generateAllGrids(Fparams=False, Gparams=[M200s, rnorms])
        model.HProfile.nHI_GridCreator()

fig, ax = plt.subplots(1,1, figsize=(91.5*0.0393700787, 0.25*248*0.0393700787))
fig.subplots_adjust(bottom=0.16, right=0.88, top=0.95)

colors = plt.get_cmap('coolwarm', len(scatParams)-1)(range(len(scatParams)-1))
colors = np.vstack(([0, 0, 0, 1], colors))
colors = ListedColormap(colors)

for i, scatParam in enumerate(scatParams):
    model.scatteringParam = scatParam
    HIMasses = model.HProfile.HIMassCalculator()

    plt.plot(np.log10(M200s/u.M_sun), np.log10(HIMasses/u.M_sun), marker='',
            c=colors(i), 
            zorder = 4    if i == 0 else 3,
            ls     = '--' if i == 0 else '-'
            )

f_bar = 0.0455/0.308

x_line = np.linspace(np.log10(M200s/u.M_sun)[0], np.log10(M200s/u.M_sun)[-1], 1000)

ax.set_xlim(*np.log10(M200s[::len(M200s)-1].value))
ax.set_ylim(np.floor(ax.get_ylim()[0]), np.ceil(np.ceil(np.max(x_line + np.log10(f_bar)))))

ax.set_yticks(np.arange(1,10+1,1))

t = plt.text(ax.transLimits.inverted().transform([1/3, 0.5])[0], np.log10(M200s.value).mean()+np.log10(f_bar)-0.1, 
        '$M_\\mathrm{bar} = f_\\mathrm{bar}M_{200}$', ha='center', va='center',
        rotation=np.degrees(np.arctan(1)), 
        rotation_mode='anchor', transform_rotates_text=True)

bb = t.get_window_extent().transformed(ax.transData.inverted())
x_left, x_right = bb.x0-0.02, bb.x1+0.02

ax.plot(x_line[x_line  < x_left], 
        x_line[x_line  < x_left]+np.log10(f_bar), 'k:', zorder=4)
ax.plot(x_line[x_right < x_line], 
        x_line[x_right < x_line]+np.log10(f_bar), 'k:', zorder=4)

sm = plt.cm.ScalarMappable(cmap=colors, norm=plt.Normalize(0, 1))
ax.tick_params(axis = 'y', which='both', right=False)

cbar = fig.colorbar(sm, ax=ax, pad=0, location='right', label= "$\\sigma/m\\;\\left[\\mathrm{cm^{2}\\;g^{-1}} \\right]$")
cbar.ax.tick_params(which='both', direction='out')
cbar.ax.minorticks_off()
ticks_shifted = np.linspace(0+0.5/len(scatParams), 1-0.5/len(scatParams), len(scatParams))
cbar.set_ticks(ticks_shifted)

cbar.ax.grid(False)

cbar.set_ticklabels([f"$10^{{{int(np.log10(param)) if int(np.log10(param)) == np.log10(param) else np.round(np.log10(param),1)}}}$" if param not in [0, 1, 10] else str(int(param)) for param in scatParams ])

ax.set_xlabel(f"$\\log_{{10}} M_{{200}}\\;\\left[{getUnitString(M200s)} \\right]$")
ax.set_ylabel(f"$\\log_{{10}} M_\\mathrm{{HI}}\\;\\left[{getUnitString(M200s)} \\right]$")

if not isinstance(model.concentrationInput, dict):
    t = plt.text(9.95, 2, #transform=ax.transAxes,
    s= f"$c={model.concentration}$", 
    ha='center', va='center')
    t.set_bbox(dict(facecolor='w', alpha=1, edgecolor='k'))

fit_model = HaloModel({'method': 'Ludlow2016'}, 10**(9.90), 10**(3.0), "Cons_c_fit")
fit_model.EoS.EoS_data_directory = "Data//Benitez 2024//Benitez 2024_Eos.txt"
fit_model.NFW.mu = 1.2
fit_model.densProfile.generateAllGrids(Gparams=[[fit_model.M200], rnorms])
fit_model.HProfile.nHI_GridCreator()
MHIs = fit_model.HProfile.HIMassCalculator()[0]
ax.scatter(np.log10(fit_model.M200/u.M_sun), np.log10(MHIs/u.M_sun), s=50, lw=1, marker="X", fc="#b300b2", ec="k", zorder=5)

masses = [5.5e5, 1e6]

ax.hlines(y = np.log10(masses), xmin = ax.get_xlim()[0], xmax = ax.get_xlim()[1], lw=2, color='0.75', zorder=2)

model.scatteringParam = 0
name = "HI_Mass_Function"
model.plot.savefig(fig, name + ".pdf")
model.plot.savefig(fig, name + ".png")
plt.close()
#print(np.log10(crosses))
#plt.show()