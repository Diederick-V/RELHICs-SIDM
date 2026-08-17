import numpy as np
import matplotlib.pyplot as plt
import astropy.units as u
import astropy.constants as c
from UsefulFunctions import pltStandardSetup_paper
from ast import literal_eval

pltStandardSetup_paper()

H0 = 70.4*u.km/u.s/u.Mpc
rho200 = (200*3*H0**2/(8*np.pi*c.G)).to(u.M_sun/u.Mpc**3)

def zeroToNone(x):
    if x == 0:
        return None
    else:
        return x

def V200_to_M200(V200):
    return ((4/3*np.pi*rho200*c.G**3)**(-1/2) * V200**(3)).to(u.M_sun)

def M200_to_V200(M200):
    return ((4/3*np.pi*rho200*c.G**3)**(1/6)*(M200)**(1/3)).to(u.km/u.s)

RELHICs_lower, RELHICs_upper = 8, 10

V200_lower= M200_to_V200(10**RELHICs_lower*u.M_sun)
V200_upper= M200_to_V200(10**RELHICs_upper*u.M_sun)

data = np.loadtxt("./Data/Correa 2023/Correa-data.csv", delimiter=',', skiprows=1)

correa  = data[-15:-6]
lensing = data[:8]
therest = data[8:-15]

fig = plt.figure(figsize=(91.5*0.0393700787, 0.25*248*0.0393700787))
fig.subplots_adjust(bottom=0.175, left=0.16, right=0.95, top=0.94)
ax = plt.gca()  

# 0,1 :              Sagunski+ (2021) https://arxiv.org/pdf/2006.12515
#   2U:               Randall+ (2008) https://iopscience.iop.org/article/10.1086/587859/pdf
#   3U:                 Peter+ (2013) https://doi.org/10.1093/mnras/sts535
# 4-12:                 Correa (2021) https://doi.org/10.1093/mnras/stab506
#  13U:               Hayashi+ (2021) https://doi.org/10.1103/PhysRevD.103.023017
#  14U: Read & Walker & Steger (2018) https://doi.org/10.1093/mnras/sty2286
#  15L:                Zavala+ (2013) https://doi.org/10.1093/mnrasl/sls053
#  16U:                Nadler+ (2020) https://doi.org/10.3847/1538-4357/ab94b0
#17-27:         Gopika & Desai (2023) https://doi.org/10.1016/j.dark.2023.101291 
vels       = np.array([1150, 1900, 4700, 1446.7, 32, 56, 48, 32, 38, 62, 56.5,  21, 57,  45, 19.89, 100, 400, 436, 523, 504, 463, 267, 329, 295, 694, 358, 259, 216])
vels_err   =          [0   , 0   , 630 , 0     ,  0,  0,  0,  0,  0,  0,    0,   0,  0,   0,  2.23, [[85], [25]], [[200],[400]], 32, 26, 45, 54, 11, 23, 8, 53, 15, 42, 24]
sigmas     = np.array([0.5 , 0.19, 0.7 , 1     , 45, 25, 45, 95, 65, 35,   40, 120, 60, 0.1,  0.57, 1, 10, 0.25, 0.47, 0.67, 0.39, 0.11, 1.63, 0.165, 0.46, 0.16, 2.61, 6.61])
sigmas_err = np.array([0.2 , 0.09,   0 , 0     ,  5,  5,  5, 25, 15,  5,   10,  30, 10,   0,     0, 0,  0, 0.21, 0.35, 0.63, 0, 0.038, 0.87, 0.025, 0.31, 0, 0, 0])
uplims     = np.array([  0,     0,    1,      1,  0,  0,  0,  0,  0,  0,    0,   0,  0,   1,     1, 0,  1, 0, 0, 0, 1, 0, 0, 0, 0, 1, 1, 1])
lolims     = np.array([  0,     0,    0,      0,  0,  0,  0,  0,  0,  0,    0,   0,  0,   0,     0, 1,  0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])

#ax.axhline(0.39)
# ax.axvline(178.12)
# ax.axvline(12.5)
# ax.axvline(200)

uplims = (uplims == 1)
lolims = (lolims == 1)

sigmas_err[uplims] = (1-0.5)*sigmas[uplims]
sigmas_err[lolims] = (1+0.5)*sigmas[lolims]

for i in range(len(vels)):
    color = "0.33"
    # if i >= 17:
    #     color = "#466543"
    # if 4 <= i <= 12:
    #     color = "#434665"
    ax.errorbar(x      = vels[i], 
                y      = sigmas[i], 
                xerr   = zeroToNone(vels_err[i]),
                yerr   = zeroToNone(sigmas_err[i]),
                uplims = uplims[i], lolims = lolims[i],
                ls="", marker = 'o' if vels_err[i] == 0 else '',
                ms=2.5, capthick=1.5, capsize=2,
                c = color,
                zorder=3, lw =1.5,
                label = "Previous Work" if i==2 else "")

#  28+: Kaplinghat (2016) https://doi.org/10.1103/PhysRevLett.116.041302 
kap_data   = np.loadtxt("Data/Kaplinghat 2016/Kaplinghat2016_Red.csv", delimiter=',')
datapoints = np.split(kap_data, 5)
for i, point in enumerate(datapoints):
    vel, sigma_v = point[0]
    ax.errorbar(x      = vel, 
                y      = sigma_v/vel, 
                xerr   = np.abs(point[[1,2],0].reshape((2,1))-vel),
                yerr   = np.abs(point[[3,4],1].reshape((2,1))/vel-sigma_v/vel),
                ls="", marker = '',
                ms=2.5, capthick=1.5, capsize=2,
                c = "0.33", #"#654343",
                zorder=3, lw =1.5)

# for i,point in enumerate(data[:-6]):
#     ax.text(point[0], point[1], s=str(i))

path = "Simulations/SIDM_Fitting"

popts = {"Free c": [],
         "c-rel": []}
pstds = {"Free c": [],
         "c-rel": []}
with open(path + "/" + "Fits.txt", "r") as file: lines = file.readlines()
for line, dic in zip(lines, [popts, pstds]):
    dic_line = line[line.find("{")+1:line.rfind("}")].replace("array(","").replace("])","]")
    for elem in dic_line.split(", '"):
        dic[elem.replace("'","").split(":")[0]] = literal_eval(elem.split(":")[1])

for i, key in enumerate(popts.keys()):
    M200 , sigma  = 10**popts[key][0][0] * u.M_sun, 10**popts[key][0][-1] * u.cm**2 / u.g
    sM200, sSigma = M200 * np.log(10) * pstds[key][0][0],  sigma * np.log(10) * pstds[key][0][-1]

    V200 = M200_to_V200(M200)
    sV200 = (1/3) * V200 * (sM200/ M200).decompose()
    plt.errorbar(x=V200, y=sigma, xerr=sV200, 
                 yerr=sSigma if i == 1 else 0.5*sigma,
                 uplims = (i == 0),
                 ms=0, capthick=1.5, c="#b300b2" if key == "c-rel" else "#E272B0", zorder=4,
                 ls= "", capsize=3, 
                 marker='o', lw =2,
                 label = f"{'Free $c$' if key == 'Free c' else 'Constrained $c$'}")
    if i == 0:
        plt.errorbar(x=V200.value, y=sigma.value, xerr=sV200.value, 
                 yerr=[[0],[sSigma.value]],
                 ms=0, capthick=1.5, c="#b300b2" if key == "c-rel" else "#E272B0", zorder=3.5,
                 marker='o', lw =2, capsize=3)

ax.legend(loc='upper right', bbox_to_anchor = (0.99, 0.95), fontsize=8, edgecolor='0.8', reverse=True)

ax.set_xlim(np.floor(V200_lower.value), 1e4)
ax.set_ylim(1e-2, 10**np.ceil(np.log10(ax.get_ylim()[1])))

arrows  = np.log10(data[-6:])

arrow_labels = ["Dwarf", "Galaxy", "Cluster"][::-1]
for i in range(0, len(arrows)-1,2):
    mean = 10**(arrows[i:i+2,0]).mean()
    ax.text(mean, 1.75*ax.get_ylim()[-1], s=arrow_labels[i//2], ha='center', va='center', fontsize=7)
    ax.annotate(text='', 
                xytext = [10**arrows[i,0]-0.04  , 0.7*ax.get_ylim()[-1]], 
                xy     = [10**arrows[i+1,0]+0.04, 0.7*ax.get_ylim()[-1]], 
                arrowprops={'arrowstyle':'<->', 'lw':1})

ax.annotate(text='', xytext=[V200_lower.value, 0.45*ax.get_ylim()[-1]], xy=[V200_upper.value, 0.45*ax.get_ylim()[-1]], 
            arrowprops={'arrowstyle':'<->', 'lw':1})

ax.text(x=np.sqrt(V200_lower*V200_upper).value, y=1.75*ax.get_ylim()[-1], 
        s='RELHIC', ha='center', va='center', fontsize=7)

ax.set_xlabel('$ V_{200}\\;\\left[\\mathrm{km\\;s^{-1}}\\right]$')
ax.set_ylabel('$\\sigma/m\\;\\left[\\mathrm{cm^{2}\\;g^{-1}}\\right]$')

ax.set_xscale('log')
ax.set_yscale('log')

ax.set_xticklabels([f"$10^{{{int(np.log10(param)) if int(np.log10(param)) == np.log10(param) else np.round(np.log10(param),1)}}}$" if param not in [0, 1, 10] else str(int(param)) for param in ax.get_xticks() ])
ax.set_yticklabels([f"$10^{{{int(np.log10(param)) if int(np.log10(param)) == np.log10(param) else np.round(np.log10(param),1)}}}$" if param not in [0, 1, 10] else str(int(param)) for param in ax.get_yticks() ])

name = "Correa_paper"
fig.savefig(path + "/Figures/" + name + ".png")
fig.savefig(path + "/Figures/" + name + ".pdf")
plt.close()
# plt.show()