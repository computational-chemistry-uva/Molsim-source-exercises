# molsim: molecular simulation exercises

The exercises of the molecular simulation course: the `molsim` Python package (C++ extensions with pybind11, and
Python/numba modules) and the Jupyter notebooks of every day. The manual of the course explains the exercises and
contains the installation guide.

## Layout

| Directory | Contents |
| --- | --- |
| `molsim/` | the package: hard disks, Monte Carlo (NVT, NPT, muVT, Gibbs ensemble) and molecular dynamics of Lennard-Jones particles (C++), CFCMC adsorption (`molsim.cfcmc`), transition path sampling (`molsim.tps`, uses OpenMM), the Müller-Brown potential, and utilities |
| `day0_system_test/` | a test of the installation |
| `day1_StatMech/` ... `day9_path_meta_dynamics/` | the notebooks of the days: statistical mechanics, basic MC, basic MD, advanced MD, advanced MC, TPS/TIS, machine-learned potentials, expanded ensembles, and path metadynamics, with helper modules such as `umbrella.py`, `mlpotential.py` and `pmd.py` |
| `day6_TPS/data/` | precomputed TPS and TIS data |
| `figures/` | figures used in the notebooks |

## Installation

Create the conda environment (with micromamba or conda), and build and install the package in it:

```
micromamba env create -f env.yml
micromamba activate molsim
pip install --no-build-isolation .
```

`env.yml` contains all dependencies, including the build tools. The C++ compiler is that of the operating system:
the Xcode Command Line Tools on macOS (`xcode-select --install`), `build-essential` on Linux and WSL. After a change
of the C++ code the package has to be built and installed again, and the kernel of the notebook restarted:

```
rm -rf build
pip install --no-build-isolation .
```
