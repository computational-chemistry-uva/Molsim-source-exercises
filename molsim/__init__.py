try:
    from ._molsim import HardDisks, MonteCarlo, MolecularDynamics, runGibbsEnsemble
except ModuleNotFoundError as error:
    if error.name != f"{__name__}._molsim":
        raise
    import os as _os

    raise ImportError(
        f"The compiled C++ part of molsim (molsim._molsim) is not in {_os.path.dirname(__file__)}.\n"
        "Either the molsim package has not been installed yet: run 'pip install --no-build-isolation .' in the root "
        "directory of the repository (the directory with pyproject.toml and env.yml).\n"
        "Or Python (or the notebook) was started in the root directory of the repository: Python then imports the "
        "source directory ./molsim instead of the installed package. Start Python, or put your notebook, in another "
        "directory, for example one of the day directories."
    ) from None
from .mullerBrown import (
    mullerBrownPotential,
    mullerBrownGradient_dx,
    mullerBrownGradient_dy,
    mullerBrownHeatmap,
    mullerBrownPotentialAndGradient,
    plot_muller_brown_heatmap,
)
from .utils import blockAverage
from . import tps

import matplotlib as mpl

mpl.rcParams["font.size"] = 16
mpl.rcParams["figure.figsize"] = (8, 6)
mpl.rcParams["figure.autolayout"] = True
mpl.rcParams["axes.formatter.use_mathtext"] = True
mpl.rcParams["axes.grid"] = True
mpl.rcParams["axes.labelpad"] = 8
mpl.rcParams["axes.labelsize"] = 18
mpl.rcParams["axes.titleweight"] = "bold"
