from astropy import units
from matplotlib.pyplot import rcParams
from matplotlib import cycler

def pltStandardSetup_paper():
    """
    Enables my standard setup for matplotlib plots layouts.
    Changes the following properties: \n
    Font: Changes font for text (labels, ticks, etc.) in the plots to Times New Roman. \n
    Font size: Changes fontsize to 18. \n
    Enables the usage of LaTeX rendering. \n
    Automatically enables showing the grid, minor ticks (x and y), showing the ticks in the 'in-out' style,
    shows the x-ticks in the top axis as well, and the same y-ticks in the right axis. \n
    Automatically saves plots in the .pdf format. \n
    Default linewidth for curves equals 3.
    """
    custom_setup = {"font.family":          "Times New Roman",
                     "font.serif":          "Times New Roman",
                     "font.size":           9,
                     "text.usetex":         True, 
                     "axes.grid":           True,
                     "xtick.minor.visible": True,
                     "ytick.minor.visible": True,
                     "xtick.direction":     "inout",
                     "ytick.direction":     "inout",
                     "xtick.top":           True,
                     "ytick.right":         True,
                     "savefig.format":      "pdf",
                     "lines.linewidth":     1.5,
                     "axes.facecolor":      "white",
                     "xtick.major.size":    6.0,
                     "ytick.major.size":    6.0,
                     "xtick.minor.size":    3.0,
                     "ytick.minor.size":    3.0,
                     "xtick.major.width":   0.5,
                     "ytick.major.width":   0.5,
                     "xtick.minor.width":   0.5,
                     "ytick.minor.width":   0.5,
                     "axes.prop_cycle":     cycler(color=["#045275", "#089099", "#7CCBA2", "#FFCF66", "#F0746E", "#DC3977", "#7C1D6F"]),
                     "figure.figsize":      [6*1.618033988749895,6],
                     "figure.dpi":          100,
                     "errorbar.capsize":    4,
                     "image.cmap":          "coolwarm",
                     "legend.loc":          (1.01,1),
                     "legend.edgecolor":    "k",
                     "axes.axisbelow":      True,
                     }
    rcParams.update(custom_setup)

def getUnitString(x :units.quantity.Quantity) -> str:
    """
    Gives the unit of an astropy quantity using LaTeX notation.
    Uses exponential notation.

    Parameters
    ----------
    `x`: Astropy quantity

    Returns
    -------
    unit: str
        LaTeX representation of the units of `x`, using exponential notation.\n
        Does not include the nessecary dollar signs for LaTeX math-mode.

    Examples
    --------
    >>> v = 42*u.km/u.s
    >>> getUnitString(v)
    '\\mathrm{km\\,s^{-1}}'
    """
    return units.format.LatexInline.to_string(x.unit)[1:-1]