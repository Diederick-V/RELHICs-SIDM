import numpy as np
import matplotlib.pyplot as plt
import astropy.units as u
import astropy.constants as c
from ModelClass import HaloModel
from UsefulFunctions import pltStandardSetup_paper, getUnitString
from scipy.optimize import curve_fit
import time 
from ast import literal_eval
pltStandardSetup_paper()

def yerr_calc(data):
    return np.array([point[1]-point[2] if np.isnan(point[3]) else (point[1] - point[3])/2 for point in data])

BL24_NHI_data = 10**np.loadtxt("Data//Benitez 2024//CL9_NHI_profile_Ebars.csv", delimiter=",")
yerrs = yerr_calc(BL24_NHI_data)
angles, NHIs = BL24_NHI_data[:,0], BL24_NHI_data[:,2]

model = HaloModel(6.3, 10**(9.95), 0, "SIDM_Fitting")
model.EoS.EoS_data_directory = "Data//Benitez 2024//Benitez 2024_Eos.txt"
model.NFW.mu = 1.2

if False:
    F_values = []
    for i,logrho in enumerate(model.EoS.logrho_Data):
        print(f"{i+1}/{len(model.EoS.logrho_Data)}", end="\r")
        F_values.append(model.densProfile.F(logrho).value)
    F_values = np.array(F_values)
    np.savetxt(model.gridPath('F_values'), F_values, delimiter=",")
else:
    F_values = np.loadtxt(model.gridPath('F_values'), delimiter=",")

def fitting_func(angles, logM200, concentration, logScatParam, F_values=F_values, rnorms = np.logspace(-3, 3, 300)):
    #print(logM200, concentration, logScatParam)
    temp_model = HaloModel(concentration, 10**logM200, 10**logScatParam, False)
    temp_model.EoS.EoS_data_directory = "Data//Benitez 2024//Benitez 2024_Eos.txt"
    temp_model.NFW.mu = 1.2

    G_values      = temp_model.densProfile.G(rnorms).value
    dens_profile  = 10**np.interp(G_values, F_values, temp_model.EoS.logrho_Data, right=0)
    nH_profile    = (dens_profile * u.M_sun / u.Mpc**3 / c.m_p).to(1/u.cm**3)
    T_profile     = 10**temp_model.EoS.logT(np.log10(dens_profile))
    nHI_profile   = temp_model.HProfile.HIDensity(nH_profile, T_profile * u.K)

    zs            = np.linspace(-1, 1, 1000).reshape((1,1000))
    reduced_radii = np.sqrt(rnorms.reshape((len(rnorms), 1))**2 + zs**2)
    nHI_values    = np.interp(reduced_radii.flatten(), rnorms, nHI_profile, right=0).reshape(reduced_radii.shape)
    NHI_profile   = (np.trapz(x = zs, y = nHI_values)* temp_model.R200).to(1/u.cm**2)

    temp_model.obs.createBeam()
    NHI_conv_profile = temp_model.obs.NHI_conv_profile(rnorms * temp_model.R200, NHI_profile, angles * u.arcmin)
    return np.log10(NHI_conv_profile)

p0 = (9.95, 6.3, np.log10(90))
bounds = ([8,0,-2], [10,30,4])

popts = {"Free c": [],
         "c-rel": []}
pstds = {"Free c": [],
         "c-rel": []}
# First try by eye: p0 =(9.8, 13, np.log10(46))
# Best by eye: p0 =(9.95, 6.3, np.log10(90))
if fit := False:
    for key in popts.keys():
        start_time = time.time()
        
        if key == "Free c":
            popt, pcov = curve_fit(fitting_func, angles, np.log10(NHIs), p0, 
                                bounds = bounds, sigma = yerrs / (NHIs * np.log(10)) )
        else:
            popt, pcov = curve_fit(lambda angles, logM200, logScatParam: fitting_func(angles, logM200, {"method": "ludlow"}, logScatParam), 
                                    angles, np.log10(NHIs), p0[::2], bounds = (bounds[0][::2], bounds[1][::2]), sigma = yerrs / (NHIs * np.log(10)))

        duration = time.time() - start_time
        hours = duration // 3600
        mins  = (duration - hours * 3600) // 60
        secs  = (duration - hours * 3600 - 60 * mins)
        print(f"# -------------\n# ({key}) Fitting time: {hours:.0f}:{mins:.0f}:{secs:.1f} \n# -------------\n" )
        popts[key].append(popt)
        pstds[key].append(np.sqrt(np.diag(pcov)))

    with open(model.fullPath + "Fits.txt", "w") as file:
        file.write(f"popts = {popts}\n")
        file.write(f"pstds = {pstds}")
else:
    with open(model.fullPath + "Fits.txt", "r") as file:
        lines = file.readlines()
    for line, dic in zip(lines, [popts, pstds]):
        dic_line = line[line.find("{")+1:line.rfind("}")].replace("array(","").replace("])","]")
        for elem in dic_line.split(", '"):
            dic[elem.replace("'","").split(":")[0]] = literal_eval(elem.split(":")[1])

fig, ax = plt.subplots(1,1, figsize = (91.5*0.0393700787, 0.25*248*0.0393700787))
fig.subplots_adjust(left=0.15, right=0.95, top=0.95, bottom=0.176)

ax.errorbar(angles, NHIs, yerr = yerrs, marker="o", ls = "", c="darkorange", ms=6, capthick=1.5, capsize=5, zorder=2.6, lw=2.5, label="Cloud-9")

for key in list(popts.keys())[::-1]:
    logM200  ,  logSigma  = popts[key][0][0], popts[key][0][-1]
    sLogM200 , sLogSigma  = pstds[key][0][0], pstds[key][0][-1]
    roundM200, roundSigma = np.floor(np.log10(sLogM200)), np.floor(np.log10(sLogSigma))
    if roundM200  > 0: roundM200  = 0
    if roundSigma > 0: roundSigma = 0
    roundM200, roundSigma = int(-roundM200), int(-roundSigma)

    if key == 'Free c':
        conc = popts[key][0][1]
        sConc = pstds[key][0][1]
        fit = fitting_func(angles, logM200, conc, logSigma)
        marker, ls = None, "--"
    else:
        conc = model.Mc_Ludlow2016(10**logM200*u.M_sun)
        M200_samples = 10**np.random.normal(loc=logM200, scale=sLogM200, size=int(1e5))
        c_samples = model.Mc_Ludlow2016(M200_samples*u.M_sun)
        conc, sConc = np.mean(c_samples), np.std(c_samples)

        fit = fitting_func(angles, logM200, conc, logSigma)
        marker, ls = None, "-"

    roundConc = np.floor(np.log10(sConc))
    if roundConc > 0: roundConc = 0
    roundConc = int(-roundConc)
    
    # label = f"{'Free $c$' if key == 'Free c' else 'Ludlow2016'}: $M_{{200}} = 10^{{{logM200:.3g}}}\\;\\mathrm{{M_\\odot}},\\;c={conc:.3g},\\;\\sigma/m=10^{{{logSigma:.3g}}}\\;\\mathrm{{cm^{{2}}\\;g^{{-1}}}}$"
    label = f"(SIDM) {'Free $c$' if key == 'Free c' else 'Constrained $c$'}"
    ax.plot(angles, 10**fit, ls = ls, marker=marker,
            ms=7.5, zorder=3, label=label, 
            lw    = 2 if key == "Free c" else 4,
            color = "#b300b2" if key == "c-rel" else "#E272B0")
            #color = "#6E1B63" if key == "Free c" else "#EE3D81")
    
    print(f"{label}: log(M200) = {logM200:.{roundM200}f} ± {pstds[key][0][0]:.{roundM200}f}, c = {conc:.{roundConc}f} ± {sConc:.{roundConc}f}, log(sigma) = {logSigma:.{roundSigma}f} ± {sLogSigma:.{roundSigma}f}")

# "#6E1B63" "#EE3D81"
ax.plot(angles, 10**fitting_func(angles, np.log10(5e9), 13, -np.inf), c="#3F973A", label="(CDM) BL24", zorder=2.9, lw=2)
#ax.legend(bbox_to_anchor=(0.5,0.97), loc='upper center',  bbox_transform=fig.transFigure, fontsize = 14)
ax.legend(loc='best', fontsize=8, edgecolor='0.8')

linearAngles = False

if not linearAngles: ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel(f"$r$ [arcmin]"), ax.set_ylabel("$N_\\mathrm{HI,conv}\\;\\left[\\mathrm{cm^{-2}}\\right]$")

ax.set_xlim(1e-1, 2.1 if linearAngles else 3)
ax.set_ylim(6e17, 2e19)

beam_mean = np.sqrt(model.obs.std_minor * model.obs.std_major).to(u.arcmin)
beam_axcoord = ax.transLimits.transform([beam_mean.value if linearAngles else np.log10(beam_mean.value), 69])

plt.arrow( x = beam_axcoord[0], y = 0.05+0.075, dx = 0, dy = -0.075,
            width = 0.02/4, head_length = 0.02, head_width=0.02, length_includes_head = True,
            transform = ax.transAxes, zorder = 3+1, ec = None, fc = 'k')

ax.set_xticklabels([f"$10^{{{int(np.log10(param)) if int(np.log10(param)) == np.log10(param) else np.round(np.log10(param),1)}}}$" if param not in [0, 1, 10] else str(int(param)) for param in ax.get_xticks() ])

for k, spine in ax.spines.items():  #ax.spines is a dictionary
    spine.set_zorder(10)

ax.tick_params(axis='both', which='both', zorder=9)

model.scatteringParam = 0
name = "Fitted_Profiles_paper"
model.plot.savefig(fig, name + ".png")
model.plot.savefig(fig, name + ".pdf")
plt.close()