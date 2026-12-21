"""
Functions that are used by more than one notebook of the umbrella sampling exercise of day 4
(1_harmonic_bias.ipynb, 2_umbrella_sampling.ipynb and 3_nudged_elastic_band.ipynb):

- langevin: Langevin dynamics on the Müller-Brown potential with a harmonic bias. The bias is the task of
  notebook 1 (Question 1): copy your implementation of the bias from the function langevin of that notebook to
  the marked lines of the function _langevin_kernel below (the compiled function that langevin calls) before you
  start the second notebook (and restart the kernel of a notebook that has already imported this file).
- run_umbrella_sampling: one biased simulation for every umbrella center.
- plot_umbrella_sampling: positions, time traces and histograms of all windows.
- compute_block_analysis, compute_block_errors, compute_free_energy, compute_free_energy_error,
  compute_arc_lengths, umbrella_integration, plot_free_energy_profiles: the free energy profile from the
  mean forces of the bias, with the statistical error from the block averages. The mean force of every window
  is integrated over the centers of the bias (thermodynamic integration over the restraint centers). This is
  the stiff-spring limit of the umbrella integration method of Kästner and Thiel, which in addition uses the
  mean and the variance of the sampled positions of every window.
- exactFreeEnergyAlongY: the exact free energy along y by numerical integration.
"""

import numpy as np
import matplotlib.pyplot as plt
import numba
from scipy import integrate
from molsim import mullerBrownPotential, mullerBrownPotentialAndGradient, plot_muller_brown_heatmap


def langevin(
    numberOfCycles: int,
    temperature: float = 1.0,
    center: np.ndarray = None,
    k_spring_x: float = 1000.0,
    k_spring_y: float = 1000.0,
    bias_x: bool = False,
    bias_y: bool = False,
):
    """
    Langevin dynamics with conditional biasing potential for a single center (see `_langevin_kernel`).

    This function checks the arguments and calls the compiled (numba) function `_langevin_kernel`, which contains
    the integrator and the bias. Numba compiles every branch, also the branch of a direction that is not biased, so
    that a spring constant None (for example the placeholder of a direction that is not used) would not compile:
    the spring constant of a direction that is not biased is therefore replaced by 0.0.
    """
    if bias_x is None or bias_y is None:
        raise ValueError("set bias_x and bias_y to True or False")
    for name, k, biased in (("k_spring_x", k_spring_x, bias_x), ("k_spring_y", k_spring_y, bias_y)):
        if biased and k is None:
            raise ValueError(f"{name} is None, but this direction is biased: set the spring constant")
    if numberOfCycles is None or temperature is None:
        raise ValueError("set numberOfCycles and temperature")
    # the kernel is compiled without bounds checking: writing the first frame of an empty trajectory would corrupt
    # the memory, and a negative temperature would give a trajectory of not-a-numbers
    if int(numberOfCycles) < 1:
        raise ValueError("numberOfCycles must be at least 1")
    if not float(temperature) >= 0.0:
        raise ValueError("temperature can not be negative")
    positions, bias_energies = _langevin_kernel(
        int(numberOfCycles),
        float(temperature),
        None if center is None else np.asarray(center, dtype=np.float64),
        float(k_spring_x) if bias_x else 0.0,
        float(k_spring_y) if bias_y else 0.0,
        bool(bias_x),
        bool(bias_y),
    )
    # With a bias, the bias energy is only zero at all steps if the bias has not been implemented: the simulation
    # would then be unbiased, and the free energy profiles computed from it meaningless (without any error message).
    biased = (bias_x and k_spring_x > 0.0) or (bias_y and k_spring_y > 0.0)
    if biased and numberOfCycles > 1 and temperature > 0.0 and np.all(bias_energies == 0.0):
        raise NotImplementedError(
            "The bias energy is zero at every step: the harmonic bias is not implemented in _langevin_kernel of "
            "umbrella.py. Copy your implementation of the bias (Question 1 of 1_harmonic_bias.ipynb) to the marked "
            "lines of _langevin_kernel in umbrella.py, and restart the kernel of this notebook."
        )
    return positions, bias_energies


@numba.njit
def _langevin_kernel(
    numberOfCycles: int,
    temperature: float = 1.0,
    center: np.ndarray = None,
    k_spring_x: float = 1000.0,
    k_spring_y: float = 1000.0,
    bias_x: bool = False,
    bias_y: bool = False,
):
    """
    Langevin dynamics with conditional biasing potential for a single center (compiled with numba; call it through
    `langevin`). The bias (Question 1 of the first notebook) is computed at the marked lines in this function.

    Parameters:
    - numberOfCycles (int): Number of steps.
    - temperature (float): Temperature.
    - center (numpy.ndarray): Biasing center with shape (2,). The simulation also starts at this position.
    - k_spring_x (float): Spring constant for the bias along the x-axis.
    - k_spring_y (float): Spring constant for the bias along the y-axis.
    - bias_x (bool): Whether to apply bias along the x-axis.
    - bias_y (bool): Whether to apply bias along the y-axis.

    Returns:
    - positions (numpy.ndarray): Array of shape (n, 2) with positions.
    - bias_energies (numpy.ndarray): Array of shape (n, num_biased_dims) with biasing energies.

    The time step is 5e-4 and the friction coefficient is 1 (as in the Langevin exercise of day 3), and the
    same symmetric BAOAB scheme is used: velocity half step (B), position half step (A), friction and noise (O),
    position half step (A), new forces, velocity half step (B).
    """
    if center is None:
        center_pos = np.zeros(2)  # Default center if none provided
    else:
        center_pos = center
    if center_pos.shape != (2,):
        raise ValueError("Center must have shape (2,) to represent a 2D system.")

    # Determine the number of biased dimensions
    num_biased_dims = int(bias_x) + int(bias_y)

    # Initialize arrays
    positions = np.zeros((numberOfCycles, 2))  # Always 2D
    bias_energies = np.zeros((numberOfCycles, num_biased_dims))  # Dimension matches number of biases
    bias_dx, bias_dy = 0.0, 0.0  # exact at step 0: the simulation starts at the center, where the bias vanishes

    dt = 5e-4
    gamma = 1.0
    theta = np.exp(-gamma * dt)
    sigma = np.sqrt((1 - theta**2) * temperature)

    # Initialize position and velocity
    positions[0] = center_pos
    vel = np.random.randn(2) * np.sqrt(temperature)
    potentialEnergy, dudx, dudy = mullerBrownPotentialAndGradient(positions[0])

    for cycle in range(1, numberOfCycles):

        # B: update velocities (half-step)
        force = -np.array([dudx, dudy]) - np.array([bias_dx if bias_x else 0.0, bias_dy if bias_y else 0.0])
        vel += 0.5 * force * dt

        # A: update positions (half-step)
        positions[cycle] = positions[cycle - 1] + 0.5 * vel * dt

        # O: friction and noise
        vel = theta * vel + sigma * np.random.randn(2)

        # A: update positions (half-step)
        positions[cycle] += 0.5 * vel * dt

        # Update gradients
        potentialEnergy, dudx, dudy = mullerBrownPotentialAndGradient(positions[cycle])

        # Compute the bias potential energies and the derivatives of the bias potential (bias_dx, bias_dy: these are
        # subtracted in the lines that compute `force`, so they are the derivatives of the bias potential, not the forces)
        # (this is Question 1 of the first notebook: copy your implementation of the bias here)
        energy_idx = 0
        if bias_x:
            # start refactor
            bias_dx = 0.0
            bias_energies[cycle, energy_idx] = 0.0
            # end refactor
            energy_idx += 1
        if bias_y:
            # start refactor
            bias_dy = 0.0
            bias_energies[cycle, energy_idx] = 0.0
            # end refactor

        # B: update velocities (half-step)
        force = -np.array([dudx, dudy]) - np.array([bias_dx if bias_x else 0.0, bias_dy if bias_y else 0.0])
        vel += 0.5 * force * dt

    return positions, bias_energies


def run_umbrella_sampling(
    centers: np.ndarray,
    numberOfCycles: int,
    temperature: float = 1.0,
    k_spring_x: float = 1000.0,
    k_spring_y: float = 1000.0,
    bias_x: bool = False,
    bias_y: bool = False,
    verbose: bool = True,
):
    """
    Run one biased simulation for every umbrella center.

    Args:
        centers: Array of shape (n_windows, 2) with the umbrella centers.
        numberOfCycles: Number of steps of every window.
        temperature, k_spring_x, k_spring_y, bias_x, bias_y: see `langevin`.

    Returns:
        trajectories: Array of shape (n_windows, numberOfCycles, 2).
        bias_energies: Array of shape (n_windows, numberOfCycles, num_biased_dims).
    """
    trajectories = []
    bias_energies = []
    for center in centers:
        if verbose:
            print(f"Running simulation for center: {center}")
        traj, bias_energy = langevin(
            numberOfCycles=numberOfCycles,
            temperature=temperature,
            center=center,
            k_spring_x=k_spring_x,
            k_spring_y=k_spring_y,
            bias_x=bias_x,
            bias_y=bias_y,
        )
        trajectories.append(traj)
        bias_energies.append(bias_energy)
    return np.array(trajectories), np.array(bias_energies)


def plot_umbrella_sampling(trajectories: np.ndarray):
    """
    Plot the sampling of all umbrella windows: the positions on top of the Müller-Brown potential, the time
    traces of x and y, and the histograms of x and y.

    Args:
        trajectories: Array of shape (n_windows, n_samples, 2).
    """
    n_windows = len(trajectories)
    cmap = plt.cm.viridis
    colors = cmap(np.linspace(0, 1, n_windows))

    # Plot all trajectories in the same heatmap
    fig, ax = plt.subplots()
    plot_muller_brown_heatmap(ax)
    for w in range(n_windows):
        positions = trajectories[w]
        # Skip the first 10,000 steps to avoid initial relaxation
        # (only every 10th point is plotted to limit the memory use)
        skip = min(10000, len(positions) // 2)
        stride = 10 if (len(positions) - skip) >= 1000 else 1
        ax.scatter(positions[skip::stride, 0], positions[skip::stride, 1], s=0.1, color=colors[w], label=f"Window {w+1}")
    ax.set_title("Umbrella Sampling Trajectories")
    ax.set_xlabel("X Position")
    ax.set_ylabel("Y Position")

    # Plot time traces for each window
    fig, ax = plt.subplots(1, 2, figsize=(10, 3), sharex=True)
    for w in range(n_windows):
        positions = trajectories[w]
        cycles = np.arange(0, len(positions), 10)  # only every 10th point is plotted to limit the memory use
        ax[0].plot(cycles, positions[::10, 0], alpha=0.95, label=f"Window {w+1}", color=colors[w])
        ax[1].plot(cycles, positions[::10, 1], alpha=0.95, label=f"Window {w+1}", color=colors[w])
    ax[0].set_xlabel("Cycle")
    ax[1].set_xlabel("Cycle")
    ax[1].set_ylabel("Y Position", fontsize=20)
    ax[0].set_ylabel("X Position", fontsize=20)
    ax[1].yaxis.set_label_position("right")
    ax[1].yaxis.tick_right()

    # Plot histograms for each window
    fig, ax = plt.subplots(1, 2, figsize=(10, 3), sharey=True)
    for w in range(n_windows):
        positions = trajectories[w]
        skip = min(10000, len(positions) // 2)
        ax[0].hist(positions[skip:, 0], bins=100, alpha=0.95, label=f"Window {w+1}", color=colors[w])
        ax[1].hist(positions[skip:, 1], bins=100, alpha=0.95, label=f"Window {w+1}", color=colors[w])
    ax[0].set_xlabel("X Position")
    ax[1].set_xlabel("Y Position")
    ax[0].set_ylabel("Frequency")


def compute_block_analysis(
    trajectories: np.ndarray,
    centers: np.ndarray,
    blocksize: int,
    k_spring: float,
    dimension: int,
    numberOfEquilibrationCycles: int = 10000,
):
    """
    Perform block analysis for a given dimension (x or y).

    Args:
        trajectories: Array of shape (n_windows, n_samples, 2).
        centers: Array of shape (n_windows, 2).
        blocksize: Block size for averaging.
        k_spring: Spring constant for the given dimension.
        dimension: Index of the dimension (0 for x, 1 for y).
        numberOfEquilibrationCycles: Number of cycles at the start of each trajectory that are discarded
            (the initial relaxation), at most half of the trajectory.

    Returns:
        forces: Array of mean forces per block.
        samples: Array of mean positions per block.
    """
    n_windows = len(centers)

    # Discard the initial relaxation (for very short runs: at most half of the trajectory)
    skip = min(numberOfEquilibrationCycles, trajectories.shape[1] // 2)
    n_samples = trajectories.shape[1] - skip

    # At least one block, also for runs that are shorter than the block size
    blocksize = min(blocksize, n_samples)
    n_blocks = n_samples // blocksize

    forces = np.zeros((n_blocks, n_windows))
    samples = np.zeros((n_blocks, n_windows))

    for c in range(n_windows):
        positions = trajectories[c, skip:, dimension]
        for b in range(n_blocks):
            block_data = positions[b * blocksize : (b + 1) * blocksize]
            forces[b, c] = np.mean(k_spring * (block_data - centers[c, dimension]))
            samples[b, c] = np.mean(block_data)

    return forces, samples


def compute_block_errors(block_averages: np.ndarray):
    """
    The statistical error of the mean from block averages: the standard deviation of the block averages
    divided by the square root of the number of blocks (the standard error of the mean). This is only a
    good estimate if the blocks are longer than the correlation time, so that the block averages are
    independent; for shorter blocks the error is underestimated.

    Args:
        block_averages: Array of shape (n_blocks, n_windows), as returned by `compute_block_analysis`.

    Returns:
        errors: Array of shape (n_windows,) with the standard error of the mean of every window
            (not-a-number with fewer than two blocks: no error can be estimated from a single block).
    """
    n_blocks = block_averages.shape[0]
    if n_blocks < 2:
        return np.full(block_averages.shape[1], np.nan)
    return np.std(block_averages, axis=0, ddof=1) / np.sqrt(n_blocks)


def compute_free_energy(mean_forces, centers, dimension):
    """
    Compute the free energy profile for a given dimension.
    Handles the case where centers are constant.

    Args:
        mean_forces: Array of mean forces.
        centers: Array of center positions.
        dimension: Index of the dimension (0 for x, 1 for y).

    Returns:
        fes: Free energy profile.
    """
    # Check for constant centers
    if np.all(np.isclose(centers[:, dimension], centers[0, dimension])):
        # Constant centers case: no displacement along this dimension, so no contribution to the line integral
        fes = np.zeros(len(mean_forces))
    else:
        # Standard integration
        fes = -1 * integrate.cumulative_trapezoid(mean_forces, centers[:, dimension], initial=0)

    # Normalize FES to start at zero
    fes -= fes[0]
    return fes


def compute_free_energy_error(force_errors, centers, dimension):
    """
    The statistical error of the free energy profile of `compute_free_energy`, from the statistical errors
    of the mean forces. The profile is a weighted sum of the mean forces of the windows (the trapezoidal
    rule), and the windows are independent simulations: the variances add, each with its weight squared.
    The error is with respect to the first window (where the profile is zero by definition), and therefore
    grows along the path.

    Args:
        force_errors: Array of shape (n_windows,) with the standard errors of the mean forces.
        centers: Array of center positions.
        dimension: Index of the dimension (0 for x, 1 for y).

    Returns:
        fes_error: Standard error of the free energy profile, array of shape (n_windows,).
    """
    n_windows = len(force_errors)
    spacings = np.diff(centers[:, dimension])
    fes_error = np.zeros(n_windows)
    for k in range(1, n_windows):
        # weights of the mean forces of the windows 0, ..., k in the trapezoidal rule up to window k
        weights = np.zeros(k + 1)
        weights[:-1] += 0.5 * spacings[:k]
        weights[1:] += 0.5 * spacings[:k]
        fes_error[k] = np.sqrt(np.sum((weights * force_errors[: k + 1]) ** 2))
    return fes_error


def compute_arc_lengths(centers: np.ndarray):
    """
    Compute normalized arc lengths along the path of the centers.

    Args:
        centers: Array of shape (n_windows, 2).

    Returns:
        arc_lengths: Normalized arc lengths (all zero if all centers coincide).
    """
    n_windows = len(centers)
    arc_lengths = np.zeros(n_windows)
    for i in range(1, n_windows):
        dx = centers[i, 0] - centers[i - 1, 0]
        dy = centers[i, 1] - centers[i - 1, 1]
        arc_lengths[i] = arc_lengths[i - 1] + np.sqrt(dx**2 + dy**2)
    # Normalize to [0, 1] (not possible if all centers coincide: the path has no length)
    if arc_lengths[-1] > 0.0:
        arc_lengths /= arc_lengths[-1]
    return arc_lengths


def umbrella_integration(
    trajectories: np.ndarray,
    centers: np.ndarray,
    k_spring_x: float,
    k_spring_y: float,
    bias_x: bool,
    bias_y: bool,
    blocksize: int = 2000,
    numberOfEquilibrationCycles: int = 10000,
    return_errors: bool = False,
):
    """
    The free energy profiles along x and y from the mean forces of the bias (steps 4 and 5 of notebook 2).

    The mean derivative of the bias, <kappa (s - center)>, of every window is integrated over the centers of the
    bias with the trapezoidal rule. Strictly, this gives the free energy as a function of the center of the bias
    (the free energy smoothed by the harmonic bias, over a width sqrt(kT / kappa)), which becomes the free energy
    itself for a stiff spring. The umbrella integration method of Kästner and Thiel (J. Chem. Phys. 123, 144104, 2005)
    is more general: it also uses the mean and the variance of the sampled positions of every window (not used here).

    With a bias along both x and y, fes_x and fes_y are the two terms of the line integral of the mean force along
    the path of the centers. Only their sum is a free energy profile: the separate terms depend on the path.

    Returns:
        fes_x: Free energy profile along x (None without a bias along x).
        fes_y: Free energy profile along y (None without a bias along y).
        arc_lengths: Normalized arc lengths along the path of the centers.
        fes_error_x, fes_error_y: Only with `return_errors=True`: the statistical errors of the two profiles
            from the block averages of the forces (None without a bias along that direction).
    """
    forces_x, _ = compute_block_analysis(trajectories, centers, blocksize, k_spring_x, 0, numberOfEquilibrationCycles) if bias_x else (None, None)
    forces_y, _ = compute_block_analysis(trajectories, centers, blocksize, k_spring_y, 1, numberOfEquilibrationCycles) if bias_y else (None, None)

    # Compute mean forces (the mean of the block averages) and their statistical errors (from the spread of the block averages)
    mean_forces_x = np.mean(forces_x, axis=0) if bias_x else None
    mean_forces_y = np.mean(forces_y, axis=0) if bias_y else None

    # Compute free energy profiles
    fes_x = compute_free_energy(mean_forces_x, centers, 0) if bias_x else None
    fes_y = compute_free_energy(mean_forces_y, centers, 1) if bias_y else None
    if not return_errors:
        return fes_x, fes_y, compute_arc_lengths(centers)

    fes_error_x = compute_free_energy_error(compute_block_errors(forces_x), centers, 0) if bias_x else None
    fes_error_y = compute_free_energy_error(compute_block_errors(forces_y), centers, 1) if bias_y else None
    return fes_x, fes_y, compute_arc_lengths(centers), fes_error_x, fes_error_y


def plot_free_energy_profiles(
    fes_x: np.ndarray,
    fes_y: np.ndarray,
    centers: np.ndarray,
    arc_lengths: np.ndarray,
    bias_x: bool,
    bias_y: bool,
    fes_error_x: np.ndarray = None,
    fes_error_y: np.ndarray = None,
):
    """
    Plot the free energy profiles.

    Args:
        fes_x: Free energy profile along x.
        fes_y: Free energy profile along y.
        centers: Array of shape (n_windows, 2).
        arc_lengths: Normalized arc lengths.
        bias_x: Boolean flag for bias in x.
        bias_y: Boolean flag for bias in y.
        fes_error_x: Statistical error of the free energy profile along x (optional, shown as a band).
        fes_error_y: Statistical error of the free energy profile along y (optional, shown as a band).

    Returns:
        fes_sum: Sum of the free energy profiles along x and or y.
    """

    def plot_error_band(ax, positions, fes, fes_error):
        if fes_error is not None and np.all(np.isfinite(fes_error)):
            ax.fill_between(positions, fes - fes_error, fes + fes_error, alpha=0.3, label="statistical error")

    if bias_x and bias_y:
        fes_sum = fes_x + fes_y
    elif bias_x:
        fes_sum = fes_x
    elif bias_y:
        fes_sum = fes_y
    else:
        raise ValueError("No free energy profile can be computed without a bias: set bias_x and/or bias_y to True.")

    n_plots = sum([bool(bias_x), bool(bias_y), fes_sum is not None])
    _, axes = plt.subplots(1, n_plots, figsize=(9, 3), constrained_layout=True, sharey=True)
    axes = [axes] if n_plots == 1 else axes
    plot_idx = 0

    # With a bias along both x and y the contributions of x and y are shown as a function of the arc length along the
    # path of the centers: x (or y) itself does not have to increase or decrease monotonically along a curved path,
    # and a contribution to the line integral is not a function of x (or y) alone.
    along_path = bias_x and bias_y
    positions_x = arc_lengths if along_path else centers[:, 0]
    positions_y = arc_lengths if along_path else centers[:, 1]

    if bias_x:
        axes[plot_idx].plot(positions_x, fes_x, label="FES_x")
        plot_error_band(axes[plot_idx], positions_x, fes_x, fes_error_x)
        axes[plot_idx].set_xlabel("Arc Length" if along_path else "x")
        axes[plot_idx].set_ylabel("Free Energy")
        # with a bias along both x and y this is only the contribution of x to the line integral along the path
        axes[plot_idx].set_title("Contribution of x" if bias_y else "FES along x")
        plot_idx += 1

    if bias_y:
        axes[plot_idx].plot(positions_y, fes_y, label="FES_y")
        plot_error_band(axes[plot_idx], positions_y, fes_y, fes_error_y)
        axes[plot_idx].set_xlabel("Arc Length" if along_path else "y")
        axes[plot_idx].set_ylabel("Free Energy")
        axes[plot_idx].set_title("Contribution of y" if bias_x else "FES along y")
        plot_idx += 1

    if fes_sum is not None:
        axes[plot_idx].plot(arc_lengths, fes_sum, label="FES_xy" if (bias_x and bias_y) else "FES")
        # the error of the sum: the errors along x and y are added in quadrature (their correlation is neglected)
        errors = [e for e, bias in ((fes_error_x, bias_x), (fes_error_y, bias_y)) if bias and e is not None]
        if errors:
            plot_error_band(axes[plot_idx], arc_lengths, fes_sum, np.sqrt(sum(e**2 for e in errors)))
        axes[plot_idx].set_xlabel("Arc Length")
        axes[plot_idx].set_ylabel("Free Energy")
        title_xy = "FES along xy" if (bias_x and bias_y) else ("FES along path (x)" if bias_x else "FES along path (y)")
        axes[plot_idx].set_title(title_xy)
    for ax in axes:
        ax.legend(fontsize=8)
    return fes_sum


def exactFreeEnergyAlongY(y: np.ndarray, temperature: float):
    """
    The exact free energy along y, F(y) = -kT ln( integral dx exp(-U(x, y) / kT) ), computed by numerical
    integration over x. This is only possible because the Muller-Brown system has just two dimensions.
    """
    x = np.linspace(-2.0, 1.8, 4001)
    X, Y = np.meshgrid(x, y)
    U = mullerBrownPotential(X, Y)
    U_min = U.min(axis=1)
    integral = np.sum(np.exp(-(U - U_min[:, None]) / temperature), axis=1) * (x[1] - x[0])
    return U_min - temperature * np.log(integral)
