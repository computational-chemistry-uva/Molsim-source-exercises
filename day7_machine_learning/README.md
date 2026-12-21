# Machine-learned potentials and active learning

This directory contains the exercise of day 7 on (supervised) machine learning: a
machine-learned potential for the two-dimensional Müller-Brown potential of days 3 and 4, which is
improved by active learning. The Müller-Brown potential plays the role of the expensive reference
calculation, and the number of evaluations of it is the measure of the cost. Because the system is
two-dimensional, the model, its error and its uncertainty can all be plotted next to the reference.

## Contents

- Four notebooks and an optional fifth one, one for each exercise, implemented in Python/numba in the same style as the notebooks of
  the other days. No additional software is needed (only numpy, numba and matplotlib).
  1. **`1_regression.ipynb`**: kernel ridge regression of the energies of configurations from a simulation
     in state A. Training, validation and test sets, hyperparameters, regularization and noise, the learning
     curve, interpolation versus extrapolation.
  2. **`2_neural_network.ipynb`**: a neural network with one hidden layer, written in numpy. The loss
     function, gradient descent and Adam, early stopping, and training on energies and forces. The network
     compared with the kernel model, a committee of networks as an estimate of the uncertainty, and a
     simulation on the network.
  3. **`3_md_on_learned_potential.ipynb`**: molecular dynamics on the kernel model. A model with a tiny
     test error leaves the region of its training data and samples unphysical configurations.
  4. **`4_active_learning.ipynb`**: the uncertainty of the kernel model (Gaussian process regression) and
     active learning: the simulation runs on the model, and a reference calculation is done only when the
     uncertainty exceeds a threshold. Comparison with other ways to choose the training configurations.
  5. **`5_saddle_point_search.ipynb`** (optional): the saddle points of the Müller-Brown potential with
     a method that needs only forces (minimum-mode following), on the reference potential and on a kernel
     model with active learning. The model learns only the path of the search. Training the kernel model on energies and forces.

- **`mlpotential.py`**: the functions that are used by more than one notebook (the reference potential, the
  plots, the Langevin integrator for an arbitrary potential, the kernel model, the exploration with an
  uncertainty threshold, the gradient of the loss function of the network and the Adam optimizer, the
  comparison of a model with the reference, and the direction of the lowest curvature and the kernel model with forces
  of notebook 5). It contains code that answers tasks of the notebooks: the kernel model (notebook 1), the
  forward pass of the network and its forces inside `lossAndGradient`, `adam` and `networkEnergyAndGradient`
  (notebook 2), the forces of the kernel model (notebook 3) and the uncertainty of the kernel model
  (notebook 4). Do the tasks first, and do the notebooks in order.

## Model and units

A particle of unit mass moves in two dimensions on the Müller-Brown potential. Reduced units are used with
`k_B = 1`, so that energies and temperatures have the same unit.

| quantity | value |
|---|---|
| temperature of interest | 5 |
| time step | 0.0005 |
| friction coefficient (Langevin dynamics) | 1.0 |
| harmonic walls | at x = ±1.5, y = -0.5 and y = 2.5 |
| starting point | (0.62, 0.03), in state A |
| kernel model | Gaussian kernel, length scale 0.3, regularization 1e-8, prior standard deviation 50 |

At `T = 5` the barrier from state A to state B (67.5) is 13.5 `k_B T`: a simulation on the reference
potential that starts in state A stays there (with occasional visits to the intermediate minimum).

## Running

Activate the `molsim` environment, install the `molsim` package (`pip install --no-build-isolation .` in the main directory) and
open the notebooks in order. Every notebook runs in about a minute or less.
