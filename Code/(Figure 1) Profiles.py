import numpy as np
import matplotlib.pyplot as plt
import astropy.units as u
import astropy.constants as c
from ModelClass import HaloModel
from UsefulFunctions import pltStandardSetup_paper, getUnitString
from matplotlib.colors import ListedColormap
pltStandardSetup_paper()

all_sigmas = np.concatenate(([0], 10**np.arange(-1, 4+0.5, 0.5)))
all_colors = plt.get_cmap('coolwarm', len(all_sigmas)-1)(range(len(all_sigmas)-1))
all_colors = np.vstack(([0, 0, 0, 1], all_colors))
all_colors = {sigma: color for sigma,color in zip(all_sigmas, all_colors)}

model = HaloModel({'method': 'Ludlow2016'}, 5e9, 0, "Fig_Profiles")
model.EoS.EoS_data_directory = "Data//Benitez 2024//Benitez 2024_Eos.txt"
model.NFW.mu = 1.2

radii = np.logspace(-1.5, 1.5, 300) * u.kpc
angles = np.arctan(radii / model.obs.distance).to(u.arcmin)

scatParams = np.concatenate(([0], 10**np.arange(-1, 4 + 1, 1.)))

if True:
    model.densProfile.F_GridCreator()
    for scatParam in scatParams:
        model.scatteringParam = scatParam
        model.densProfile.generateAllGrids(Fparams=False, Gparams=[[model.M200], (radii / model.R200).decompose()])
        model.HProfile.generateAllGrids()
        model.obs.NHI_conv_GridCreator(angles, map_width=5000)

profiles = ["DM", "Density Profiles", "T Profiles", "HI-Density Profiles", "HI-Column Density Profiles", "HI-Column Density Profiles (Convolved)"]
ylabels  = ["$\\log_{10} n_\\mathrm{DM}\\;\\left[\\mathrm{cm^{-3}}\\right]$",
            "$\\log_{10} n_\\mathrm{H}\\;\\left[\\mathrm{cm^{-3}}\\right]$",
            "$\\log_{10} T\\;\\left[\\mathrm{K}\\right]$",
            "$\\log_{10} n_\\mathrm{HI}\\;\\left[\\mathrm{cm^{-3}}\\right]$",
            "$\\log_{10} N_\\mathrm{HI}\\;\\left[\\mathrm{cm^{-2}}\\right]$",
            "$\\log_{10} N_\\mathrm{HI,conv}\\;\\left[\\mathrm{cm^{-2}}\\right]$"]

fig, axs = plt.subplots(3,2, sharex=True, figsize=(91.5*0.0393700787, 0.5*248*0.0393700787))#(10, 10 * (1+np.sqrt(5))/2)) 
fig.subplots_adjust(left=0.183, top=0.85, hspace=0.29, right=0.76, wspace=0.3)


colors = ListedColormap([all_colors[sigma] for sigma in scatParams])

for i, ax in enumerate(axs.flatten()):
    if i%2 == 1: 
        ax.yaxis.tick_right()
        ax.yaxis.set_ticks_position('both')
        ax.yaxis.set_label_position("right")
    profile = profiles[i]

    for j, scatParam in enumerate(scatParams):
        model.scatteringParam = scatParam
        if profile == "DM":
            data = (model.SIDM.SIDMprofile(radii)/c.m_p).to(1/u.cm**3)
        else:
            data = np.loadtxt(model.gridPath(profile), delimiter=",", usecols=1)
            if profile == "Density Profiles":
                data = (data * (u.M_sun/u.Mpc**3)/c.m_p).to(1/u.cm**3)
            elif profile == "T Profiles":
                data *= u.K
            elif profile == "HI-Density Profiles":
                data /= u.cm**3
            elif "Column" in profile:
                data /= u.cm**2
    
        ax.plot(np.log10(radii.value[data > 0]), np.log10(data.value[data > 0]), 
                color = colors(j), zorder=len(scatParams) - j + 1, ls = "--" if scatParam == 0 else "-")
        
    if i == 3:
        data2 = np.loadtxt(model.fullPath + "/Density Profiles.csv", delimiter=",", usecols=1)
        data2 = (data2 * (u.M_sun/u.Mpc**3)/c.m_p).to(1/u.cm**3)
        ax.plot(np.log10(radii.value[data > 0]), np.log10(data2.value[data > 0]), 
                color = "k", zorder=len(scatParams) + 1, ls = ":", lw=1)

    ax.set_ylabel(ylabels[i])#, labelpad=10)

    if i >= axs.size-2:
        ax.set_xlabel(f"$\\log_{{10}} r\\;\\left[\\mathrm{{{getUnitString(radii)}}}\\right]$", labelpad=5)
        ax.set_xlim(*np.log10(radii.value)[::len(radii)-1])
        ax.set_xticks(np.arange(0.5*np.floor(ax.get_xlim()[0]/0.5), 0.5*np.ceil(ax.get_xlim()[1]/0.5)+1,1))

    if i == axs.size-1:
        beam_mean   = np.sqrt(model.obs.std_minor * model.obs.std_major).to(u.arcmin)
        beam_radius = np.tan(beam_mean) * model.obs.distance.to(radii.unit)

        beam_axcoord = ax.transLimits.transform([np.log10(beam_radius.value), 69])

        ax.arrow( x = beam_axcoord[0], y = 0.95-0.075, dx = 0, dy = 0.075,
                 width = 0.02/4, head_length = 0.02, head_width=0.02, length_includes_head = True,
                 transform = ax.transAxes, zorder = len(scatParams)+1, ec = None, fc = 'k')

        twin = ax.twiny()
        twin.grid(False)

        if logAxis := True:
            twin.set_xlim(*angles[::len(angles)-1]/u.arcmin)
            twin.set_xscale('log')

            twin.set_xticklabels([f"${tick:.1f}'$".replace(".0",'') for tick in twin.get_xticks()])
            twin.tick_params(axis='x', which='major', pad=0)
            twin.get_xaxis().get_major_formatter().labelOnlyBase = False
        else:
            twin.set_xlim(*np.log10(angles[::len(angles)-1]/u.arcmin))
            #twin.set_xlabel('$\\log r\\;\\left[\\mathrm{arcmin}\\right]$', labelpad=10)

            twin.set_xticklabels([f"${10**tick}'$".replace(".0",'') for tick in twin.get_xticks()])

        ax.set_ylim(*axs[-1,0].get_ylim())

    ax.set_ylim(0.5*np.floor(ax.get_ylim()[0]/0.5), 0.5*np.ceil(ax.get_ylim()[1]/0.5))
    if i == 3: ax.set_ylim(top = axs[0,1].get_ylim()[1])
    if i == 1:
        ax.set_yticks(np.arange(ax.get_ylim()[0], ax.get_ylim()[1]+1, 1))
    elif i == 2:
        ax.set_yticks(np.arange(ax.get_ylim()[0], ax.get_ylim()[1]+0.5, 0.5))
    else:
        ax.set_yticks(np.arange(ax.get_ylim()[0], ax.get_ylim()[1]+2, 2))

fig.align_ylabels(axs)

beam     = model.obs.std_minor * model.obs.std_major
nu       = (c.c/(21*u.cm)).to(u.GHz)
t_obs    = 3.2 * u.hr
n_pol    = 2
eta_c    = 0.93
N_ant    = 27
delta_nu = 8   * u.MHz
SEFD     = 420 * u.Jy
delta_v  = 12  * 1.7 * u.km/u.s

I_nu    = (SEFD / (eta_c * np.sqrt(n_pol * N_ant * (N_ant - 1) * t_obs * delta_nu))).to(u.Jy)
T_B     = ((1.68e2*u.mK) * (I_nu / u.Jy) * (nu/(1.42*u.GHz))**(-2) * (beam/u.arcmin**2)**(-1)).to(u.K)
NHI     = ((1.823e18 /u.cm**2) * (T_B /u.K) * (delta_v / (u.km/u.s))).to(1/u.cm**2)
sigma_3 = 3 * NHI

beam_axcoord = axs[-1,-1].transLimits.transform([69, np.log10(sigma_3.value)])

# axs[-1,-1].arrow( x = 0.025+0.075, y = beam_axcoord[1], dx = -0.075, dy = 0,
#          width = 0.02/4, head_length = 0.02, head_width=0.02, length_includes_head = True,
#          transform = axs[-1,-1].transAxes, zorder = len(scatParams)+1, ec = None, fc = 'k')

axs[-1,-1].fill_between(x = axs[-1,-1].get_xlim(), y1=axs[-1,-1].get_ylim()[0]*np.ones(2), y2=np.log10(sigma_3.value)*np.ones(2),
                        color='0.85', zorder=0)

#axs[-1,-1].hlines(np.log10(np.arange(1,5+1)*NHI_min.value), *axs[-1,-1].get_xlim(), colors='0.75', zorder=0.1, linestyle='--', linewidths=1)


cbar_ax = fig.add_axes([axs[0,0].get_position().xmin, 
                        axs[0,0].get_position().ymax + 0.2/10, 
                        axs[0,1].get_position().xmax - axs[0,0].get_position().xmin, 
                        0.2/10])

sm = plt.cm.ScalarMappable(cmap=colors, norm=plt.Normalize(0, 1))

cbar = fig.colorbar(sm, cax=cbar_ax, pad=0, location='top')
cbar.set_label('$\\sigma/m\\;\\left[\\mathrm{cm^2\\;g^{-1}}\\right]$', labelpad=7.5)
cbar.ax.tick_params(which='both', direction='out')
cbar.ax.minorticks_off()
ticks_shifted = np.linspace(0+0.5/len(scatParams), 1-0.5/len(scatParams), len(scatParams))
cbar.set_ticks(ticks_shifted)

cbar_ax.grid(False)

if i == 1:
    cbar.set_ticklabels([int(tick) if (int(tick) == tick) else tick for tick in np.round(scatParams,2)])
else:
    cbar.set_ticklabels([f"$10^{{{int(np.log10(param)) if int(np.log10(param)) == np.log10(param) else np.round(np.log10(param),1)}}}$" if param not in [0, 1, 10] else str(int(param)) for param in scatParams ])

model.scatteringParam = 0
model.plot.savefig(fig, "All_Profiles_paper.pdf")
plt.close()
#plt.show()