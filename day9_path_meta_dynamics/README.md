# Rare events: metadynamics and path-metadynamics

This directory contains the exercise of day 9 on enhanced sampling of rare events: metadynamics and
path-metadynamics (PMD) on the two-dimensional Müller-Brown potential. The theory, the questions and the
references are in the chapter "Rare events: Path-metadynamics" of the manual.

## Contents

- Four notebooks, one for each exercise, implemented in Python/numba in the same style as the notebooks of
  the other days. No additional software is needed.
  1. **`1_molecular_dynamics.ipynb`**: molecular dynamics on the Müller-Brown potential, the rare-event problem.
  2. **`2_metadynamics.ipynb`**: metadynamics with the two collective variables `x` and `y`.
  3. **`3_fixed_path.ipynb`**: metadynamics along a fixed path, the path collective variable.
  4. **`4_path_metadynamics.ipynb`**: path-metadynamics, metadynamics along a path that adapts itself to the
     transition.

  The free energy estimates are compared with exact results (the potential itself, and numerical
  integration along a given path).

- **`pmd.py`**: the functions that are used by more than one notebook (the plot of the potential, the
  counting of transitions, the harmonic walls, the path collective variable, the function `pathMetadynamics`
  and the free energy along the path). The function `pathMetadynamics` is completed in exercises 3 and 4;
  after changing this file the kernel of the notebook has to be restarted.

## Model and units

A particle of unit mass moves in two dimensions on the Müller-Brown potential. Reduced units are used with
`k_B = 1`, so that energies and temperatures have the same unit (they are not in Kelvin or kJ/mol).

| quantity | value |
|---|---|
| temperature | 0.5 |
| time step | 0.001 |
| friction coefficient (Langevin dynamics) | 1.0 |
| harmonic walls | at x = ±1.5, y = -0.5 and y = 2.5 |
| starting point | (0.6, 0.0), in state A |

The potential has two deep minima, state A at (0.62, 0.03) with U = -108.2 and state B at (-0.56, 1.44) with
U = -146.7, and a shallow intermediate minimum at (-0.05, 0.47) with U = -80.8. The highest saddle point of
the minimum energy path, at (-0.82, 0.62) with U = -40.7, is 67.5 above state A and 106.0 above state B.

## The path collective variable

The path is a set of ordered, equidistant nodes in the (x, y) plane between the two stable states. A point
is projected on the path using its two closest nodes (a geometric projection, not a weighted average over
all nodes), which gives two variables:

- `s`: the progress along the path (0 at the node in state A, 1 at the node in state B),
- `z`: the distance to the path.

Metadynamics is performed on `s`. A harmonic "tube" potential on `z` can keep the system close to the path.
In path-metadynamics the nodes are moved, every `pathPace` steps, towards the average position of the
configurations that were sampled close to them, after which they are redistributed to be equidistant.

## Running

Activate the `molsim` environment, install the `molsim` package (`pip install --no-build-isolation .` in the main directory) and
open the notebooks in order. The longest cells (the parameter scans) take a few minutes.
