"""
Functions that are shared by the notebooks on machine-learned potentials for the Müller-Brown potential:
the reference potential and the plots, Langevin dynamics on an arbitrary potential, the kernel model
(the compiled version of the model of notebook 1), exploration with an uncertainty threshold, a small
neural network, the comparison of a model with the reference, and for the optional notebook 5 the search
for the direction of the lowest curvature and a kernel model that is trained on energies and forces.

This file contains code that answers tasks of the notebooks, because later steps need it: the kernel model
(notebook 1), the forward pass of the network and its forces in `lossAndGradient`, `adam` and
`networkEnergyAndGradient` (notebook 2), the forces of the kernel model (notebook 3) and the uncertainty of the
kernel model (notebook 4). Do the tasks first, and do the notebooks in order.
"""

import numpy as np
import matplotlib.pyplot as plt
import numba
from molsim import (
    mullerBrownPotential,
    mullerBrownGradient_dx,
    mullerBrownGradient_dy,
    mullerBrownPotentialAndGradient,
)

# the two stable states, and the walls that keep the particle in the box
stateA = np.array([0.62, 0.03])
stateB = np.array([-0.56, 1.44])
lowerWall = np.array([-1.5, -0.5])
upperWall = np.array([1.5, 2.5])
wallForceConstant = 1000.0

# the minima and the saddle points of the Müller-Brown potential
stationaryPoints = {
    "state A": np.array([0.6235, 0.0280]),
    "intermediate": np.array([-0.0500, 0.4667]),
    "state B": np.array([-0.5582, 1.4417]),
    "saddle A-intermediate": np.array([0.2125, 0.2930]),
    "saddle intermediate-B": np.array([-0.8220, 0.6243]),
}


# ---------------------------------------------------------------- the reference potential
def referenceEnergy(points):
    """The reference energy of an array of points of shape (N, 2). This plays the role of the expensive calculation."""
    points = np.atleast_2d(points)
    return mullerBrownPotential(points[:, 0], points[:, 1])


def referenceForce(points):
    """The reference force (minus the gradient of the energy) of an array of points of shape (N, 2)."""
    points = np.atleast_2d(points)
    return -np.column_stack(
        [mullerBrownGradient_dx(points[:, 0], points[:, 1]), mullerBrownGradient_dy(points[:, 0], points[:, 1])]
    )


@numba.njit
def referenceEnergyAndGradient(pos):
    """The reference energy and its gradient at a single point, for use in `langevin`."""
    energy, dudx, dudy = mullerBrownPotentialAndGradient(pos)
    return energy, np.array([dudx, dudy])


# ---------------------------------------------------------------- grids and plots
def makeGrid(numberOfPoints: int = 121):
    """A square grid on the box. Returns X, Y (for contour plots) and the grid points as an array of shape (N, 2)."""
    X, Y = np.meshgrid(
        np.linspace(lowerWall[0], upperWall[0], numberOfPoints), np.linspace(lowerWall[1], upperWall[1], numberOfPoints)
    )
    return X, Y, np.column_stack([X.ravel(), Y.ravel()])


def plotSurface(ax, values=None, title=None):
    """
    Draws an energy surface as filled contours: the reference potential, or `values` (the energies at the
    points of `makeGrid`, as returned by a model).
    """
    numberOfPoints = 121 if values is None else int(round(np.sqrt(np.size(values))))
    X, Y, points = makeGrid(numberOfPoints)
    if values is None:
        values = referenceEnergy(points)
    im = ax.contourf(X, Y, np.reshape(values, X.shape), levels=np.linspace(-150, 100, 26), cmap="cividis", extend="both")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_xlim(lowerWall[0], upperWall[0])
    ax.set_ylim(lowerWall[1], upperWall[1])
    ax.grid(False)
    if title is not None:
        ax.set_title(title)
    return im


def plotError(ax, values, maximum=20.0, title=None):
    """Draws the absolute error |model - reference| of the energies `values` at the points of `makeGrid`."""
    X, Y, points = makeGrid(int(round(np.sqrt(np.size(values)))))
    error = np.abs(np.ravel(values) - referenceEnergy(points))
    im = ax.contourf(X, Y, error.reshape(X.shape), levels=np.linspace(0, maximum, 21), cmap="Reds", extend="max")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_xlim(lowerWall[0], upperWall[0])
    ax.set_ylim(lowerWall[1], upperWall[1])
    ax.grid(False)
    if title is not None:
        ax.set_title(title)
    return im


# ---------------------------------------------------------------- the kernel model
def gaussianKernel(points1, points2, lengthScale):
    """The Gaussian kernel k(x, x') = exp(-|x - x'|^2 / (2 l^2)) for all pairs: shape (len(points1), len(points2))."""
    difference = points1[:, None, :] - points2[None, :, :]
    return np.exp(-0.5 * np.sum(difference**2, axis=2) / lengthScale**2)


def fitModel(trainingPoints, trainingEnergies, lengthScale, regularization):
    """Kernel ridge regression: returns the weights of the training points and the mean of the training energies."""
    mean = np.mean(trainingEnergies)
    kernel = gaussianKernel(trainingPoints, trainingPoints, lengthScale)
    weights = np.linalg.solve(kernel + regularization * np.eye(len(trainingPoints)), trainingEnergies - mean)
    return weights, mean


def predict(points, trainingPoints, weights, mean, lengthScale):
    """The energies that the model predicts for an array of points of shape (N, 2)."""
    return mean + gaussianKernel(points, trainingPoints, lengthScale) @ weights


def inverseKernelMatrix(trainingPoints, lengthScale, regularization):
    """The inverse of the regularized kernel matrix of the training points, which is needed for the uncertainty."""
    kernel = gaussianKernel(trainingPoints, trainingPoints, lengthScale)
    return np.linalg.inv(kernel + regularization * np.eye(len(trainingPoints)))


@numba.njit
def modelEnergyAndGradient(pos, trainingPoints, weights, mean, lengthScale):
    """The energy of the kernel model and its gradient at a single point, for use in `langevin`."""
    energy = mean
    gradient = np.zeros(2)
    for i in range(len(trainingPoints)):
        dx = pos[0] - trainingPoints[i, 0]
        dy = pos[1] - trainingPoints[i, 1]
        term = weights[i] * np.exp(-0.5 * (dx * dx + dy * dy) / lengthScale**2)
        energy += term
        gradient[0] -= term * dx / lengthScale**2
        gradient[1] -= term * dy / lengthScale**2
    return energy, gradient


@numba.njit
def modelUncertainty(pos, trainingPoints, inverseKernel, lengthScale, priorSigma):
    """The uncertainty (standard deviation) of the energy of the kernel model at a single point."""
    k = np.zeros(len(trainingPoints))
    for i in range(len(trainingPoints)):
        dx = pos[0] - trainingPoints[i, 0]
        dy = pos[1] - trainingPoints[i, 1]
        k[i] = np.exp(-0.5 * (dx * dx + dy * dy) / lengthScale**2)
    return priorSigma * np.sqrt(max(1.0 - k @ (inverseKernel @ k), 0.0))


# ---------------------------------------------------------------- molecular dynamics
@numba.njit
def wallGradient(pos):
    """The gradient of the harmonic walls that keep the particle in the box."""
    gradient = np.zeros(2)
    for k in range(2):
        if pos[k] < lowerWall[k]:
            gradient[k] = wallForceConstant * (pos[k] - lowerWall[k])
        elif pos[k] > upperWall[k]:
            gradient[k] = wallForceConstant * (pos[k] - upperWall[k])
    return gradient


@numba.njit
def langevin(
    numberOfSteps: int,
    temperature: float,
    energyAndGradient,
    arguments,
    start: np.ndarray = np.array([0.62, 0.03]),
    timeStep: float = 5e-4,
    friction: float = 1.0,
    sampleFrequency: int = 100,
    seed: int = 1,
):
    """
    Langevin dynamics of a particle of unit mass on an arbitrary potential energy surface (the same
    scheme as on days 3 and 4), with harmonic walls around the box.

    Parameters:
    - energyAndGradient: a numba-compiled function `energyAndGradient(pos, *arguments)` that returns the
      energy and its gradient at the point `pos`.
    - arguments (tuple): the other arguments of this function (an empty tuple if there are none).

    Returns:
    - positions (numpy.ndarray): array of shape (numberOfSteps // sampleFrequency, 2).
    """
    np.random.seed(seed)
    c1 = np.exp(-friction * timeStep)
    c2 = np.sqrt((1.0 - c1 * c1) * temperature)

    pos = start.copy()
    vel = np.sqrt(temperature) * np.random.randn(2)
    positions = np.zeros((numberOfSteps // sampleFrequency, 2))

    energy, gradient = energyAndGradient(pos, *arguments)
    force = -gradient - wallGradient(pos)
    for step in range(numberOfSteps):
        vel += 0.5 * timeStep * force
        pos += 0.5 * timeStep * vel
        vel = c1 * vel + c2 * np.random.randn(2)
        pos += 0.5 * timeStep * vel
        energy, gradient = energyAndGradient(pos, *arguments)
        force = -gradient - wallGradient(pos)
        vel += 0.5 * timeStep * force

        if (step + 1) % sampleFrequency == 0:
            positions[(step + 1) // sampleFrequency - 1] = pos

    return positions


@numba.njit
def explore(
    numberOfSteps: int,
    temperature: float,
    start: np.ndarray,
    trainingPoints: np.ndarray,
    weights: np.ndarray,
    mean: float,
    inverseKernel: np.ndarray,
    lengthScale: float,
    priorSigma: float,
    threshold: float,
    timeStep: float = 5e-4,
    friction: float = 1.0,
    sampleFrequency: int = 100,
    checkFrequency: int = 10,
    seed: int = 1,
    stepOffset: int = 0,
):
    """
    Langevin dynamics on the kernel model, which stops as soon as the uncertainty of the model at the
    position of the particle is larger than `threshold`. The uncertainty is computed every `checkFrequency` steps.

    A simulation with active learning is a sequence of calls of this function. `stepOffset` is the number of
    steps that were made in the previous calls: the positions are sampled when the total number of steps is a
    multiple of `sampleFrequency`, so that the sampling is not restarted after every reference calculation.
    The velocity is not passed on: every call starts with a new velocity from the Maxwell-Boltzmann
    distribution, which leaves the sampled (canonical) distribution of the positions unchanged.

    Returns:
    - positions (numpy.ndarray): the sampled positions (every `sampleFrequency` steps) until the simulation stopped.
    - pos (numpy.ndarray): the last position (if the simulation stopped: the configuration with a too large uncertainty).
    - numberOfStepsDone (int): the number of steps that were made.
    - stopped (bool): True if the simulation stopped because of the uncertainty.
    """
    np.random.seed(seed)
    c1 = np.exp(-friction * timeStep)
    c2 = np.sqrt((1.0 - c1 * c1) * temperature)

    pos = start.copy()
    vel = np.sqrt(temperature) * np.random.randn(2)
    positions = np.zeros(((stepOffset % sampleFrequency + numberOfSteps) // sampleFrequency, 2))
    numberOfSamples = 0
    numberOfStepsDone = 0
    stopped = False

    energy, gradient = modelEnergyAndGradient(pos, trainingPoints, weights, mean, lengthScale)
    force = -gradient - wallGradient(pos)
    for step in range(numberOfSteps):
        vel += 0.5 * timeStep * force
        pos += 0.5 * timeStep * vel
        vel = c1 * vel + c2 * np.random.randn(2)
        pos += 0.5 * timeStep * vel
        energy, gradient = modelEnergyAndGradient(pos, trainingPoints, weights, mean, lengthScale)
        force = -gradient - wallGradient(pos)
        vel += 0.5 * timeStep * force
        numberOfStepsDone += 1

        if (stepOffset + step + 1) % sampleFrequency == 0:
            positions[numberOfSamples] = pos
            numberOfSamples += 1

        if (step + 1) % checkFrequency == 0:
            if modelUncertainty(pos, trainingPoints, inverseKernel, lengthScale, priorSigma) > threshold:
                stopped = True
                break

    return positions[:numberOfSamples], pos, numberOfStepsDone, stopped


# ---------------------------------------------------------------- comparison of a model with the reference
def freeEnergyDifference(values, temperature):
    """
    The free energy difference F(B) - F(A) of an energy surface, by numerical integration of the Boltzmann
    factor over the two states. `values` are the energies at the points of `makeGrid`. The states are the
    regions x > 0.2, y < 0.35 (A) and x < -0.1, y > 0.9 (B).

    The Boltzmann factors of every state are taken relative to the lowest energy in that state (log-sum-exp), so
    that they cannot underflow: with the lowest energy of the whole grid as the reference, a model that
    extrapolates to very low energies outside A and B (more than about 745 kT below the states) would give 0 / 0.
    """
    values = np.ravel(values)
    X, Y, points = makeGrid(int(round(np.sqrt(len(values)))))
    inA = (points[:, 0] > 0.2) & (points[:, 1] < 0.35)
    inB = (points[:, 0] < -0.1) & (points[:, 1] > 0.9)
    minA = values[inA].min()
    minB = values[inB].min()
    sumA = np.sum(np.exp(-(values[inA] - minA) / temperature))
    sumB = np.sum(np.exp(-(values[inB] - minB) / temperature))
    return (minB - minA) - temperature * np.log(sumB / sumA)


def compareWithReference(predictEnergies, temperature=5.0, verbose=True):
    """
    Compares a model with the reference potential and prints the results (if `verbose` is True).
    `predictEnergies(points)` is a function that returns the energies of the model for an array of points of shape (N, 2).

    Returns the root-mean-square error in the relevant region (reference energy less than 120 above the
    global minimum, which includes the highest saddle point) and the free energy difference F(B) - F(A).
    """
    X, Y, points = makeGrid()
    reference = referenceEnergy(points)
    values = predictEnergies(points)
    relevant = reference - reference.min() < 120.0
    rms = np.sqrt(np.mean((values - reference)[relevant] ** 2))
    difference = freeEnergyDifference(values, temperature)
    if not verbose:
        return rms, difference
    print(f"Root-mean-square error in the relevant region (reference energy < minimum + 120): {rms:8.2f}")
    print(f"Largest error in the relevant region:                                            {np.abs(values - reference)[relevant].max():8.2f}")
    print("Energy with respect to state A:        model   reference")
    names = list(stationaryPoints)
    pointsOfInterest = np.array([stationaryPoints[name] for name in names])
    modelEnergies = predictEnergies(pointsOfInterest)
    referenceEnergies = referenceEnergy(pointsOfInterest)
    for name, e, r in zip(names[1:], modelEnergies[1:] - modelEnergies[0], referenceEnergies[1:] - referenceEnergies[0]):
        print(f"  {name:24s} {e:15.1f} {r:11.1f}")
    print(
        f"Free energy difference F(B) - F(A) at T = {temperature}: model {difference:.1f}, "
        f"reference {freeEnergyDifference(reference, temperature):.1f}"
    )
    return rms, difference


# ---------------------------------------------------------------- a small neural network
def initializeNetwork(numberOfHiddenUnits: int, seed: int = 0):
    """
    Random initial parameters of a network with two inputs, one hidden layer and one output:
    E(x) = sum_j v_j tanh(sum_k W_jk x_k + b_j) + c.
    """
    rng = np.random.default_rng(seed)
    return {
        "W": rng.normal(0.0, 1.0, (numberOfHiddenUnits, 2)),
        "b": rng.normal(0.0, 1.0, numberOfHiddenUnits),
        "v": rng.normal(0.0, 1.0 / np.sqrt(numberOfHiddenUnits), numberOfHiddenUnits),
        "c": np.zeros(1),
    }


def lossAndGradient(parameters, points, energies, forces=None, forceWeight=0.0):
    """
    The loss function of the network and its gradient with respect to all parameters (backpropagation).

    loss = mean (E - E_ref)^2 + forceWeight * mean |F - F_ref|^2

    The force term is the mean over the points of the squared norm of the force error (the sum over the two
    components), i.e. twice the mean squared error of a force component (the root of which is printed as the
    force error). In the scaled units the energies have a variance of one, but the forces a mean squared norm
    of about 16: with forceWeight = 1 the force term dominates the loss.

    Returns the loss and a dictionary with the gradients (with the same keys as `parameters`).
    """
    W, b, v, c = parameters["W"], parameters["b"], parameters["v"], parameters["c"]
    numberOfPoints = len(points)

    # forward pass: the hidden layer and the energy
    hidden = np.tanh(points @ W.T + b)
    derivative = 1.0 - hidden * hidden
    predicted = hidden @ v + c[0]

    # backward pass for the energy term: the chain rule, from the output back to the parameters
    residual = 2.0 * (predicted - energies) / numberOfPoints
    loss = np.mean((predicted - energies) ** 2)
    backHidden = (residual[:, None] * v) * derivative
    gradient = {"W": backHidden.T @ points, "b": backHidden.sum(axis=0), "v": hidden.T @ residual, "c": np.array([residual.sum()])}

    if forces is not None and forceWeight > 0.0:
        # forward pass for the force: F = -dE/dx = -sum_j v_j (1 - tanh^2) W_j
        slope = derivative * v
        predictedForces = -slope @ W
        loss += forceWeight * np.mean(np.sum((predictedForces - forces) ** 2, axis=1))

        # backward pass for the force term
        residual = -2.0 * forceWeight * (predictedForces - forces) / numberOfPoints
        backSlope = residual @ W.T
        backHidden = backSlope * v * (-2.0 * hidden) * derivative
        gradient["W"] += slope.T @ residual + backHidden.T @ points
        gradient["b"] += backHidden.sum(axis=0)
        gradient["v"] += (backSlope * derivative).sum(axis=0)

    return loss, gradient


def adam(
    parameters, points, energies, forces=None, forceWeight=0.0, numberOfSteps=20000, learningRate=0.01, validation=None, every=200
):
    """
    Minimizes the loss function with the Adam optimizer, with a learning rate that decreases linearly to zero.

    Parameters:
    - validation: a tuple (points, energies, forces) of a validation set (optional).
    - every (int): the errors are stored every `every` steps.

    Returns:
    - parameters: the optimized parameters (the input is not modified).
    - history (numpy.ndarray): the step, the root-mean-square error of the energy of the training set, and
      (with a validation set) the root-mean-square errors of the energy and of the force components of the validation set.
    """
    if forces is not None and forceWeight is None:
        raise ValueError("forceWeight is None: set the weight of the forces in the loss function.")
    parameters = {key: value.copy() for key, value in parameters.items()}
    first = {key: np.zeros_like(value) for key, value in parameters.items()}
    second = {key: np.zeros_like(value) for key, value in parameters.items()}
    history = []
    for step in range(1, numberOfSteps + 1):
        loss, gradient = lossAndGradient(parameters, points, energies, forces, forceWeight)
        rate = learningRate * (1.0 - (step - 1) / numberOfSteps)
        for key in parameters:
            first[key] = 0.9 * first[key] + 0.1 * gradient[key]
            second[key] = 0.999 * second[key] + 0.001 * gradient[key] ** 2
            parameters[key] -= rate * (first[key] / (1.0 - 0.9**step)) / (np.sqrt(second[key] / (1.0 - 0.999**step)) + 1e-8)

        if step % every == 0:
            hidden = np.tanh(points @ parameters["W"].T + parameters["b"])
            row = [step, np.sqrt(np.mean((hidden @ parameters["v"] + parameters["c"][0] - energies) ** 2))]
            if validation is not None:
                hidden = np.tanh(validation[0] @ parameters["W"].T + parameters["b"])
                predicted = hidden @ parameters["v"] + parameters["c"][0]
                predictedForces = -((1.0 - hidden * hidden) * parameters["v"]) @ parameters["W"]
                row += [np.sqrt(np.mean((predicted - validation[1]) ** 2)), np.sqrt(np.mean((predictedForces - validation[2]) ** 2))]
            history.append(row)
    return parameters, np.array(history)


@numba.njit
def networkEnergyAndGradient(pos, W, b, v, c, center, lengthUnit, energyShift, energyUnit):
    """
    The energy of the network and its gradient at a single point, for use in `langevin`. The position, the
    energy and the gradient are in the original units: `center`, `lengthUnit`, `energyShift` and `energyUnit`
    are the parameters of the scaling of the data that the network was trained on.
    """
    x = (pos[0] - center[0]) / lengthUnit
    y = (pos[1] - center[1]) / lengthUnit
    # (the bias c is a number, network["c"][0]; c + 0.0 is a copy, so that an array c is never changed in place)
    energy = c + 0.0
    gradient = np.zeros(2)
    for j in range(len(b)):
        hidden = np.tanh(W[j, 0] * x + W[j, 1] * y + b[j])
        energy += v[j] * hidden
        slope = v[j] * (1.0 - hidden * hidden)
        gradient[0] += slope * W[j, 0]
        gradient[1] += slope * W[j, 1]
    return energyShift + energyUnit * energy, gradient * energyUnit / lengthUnit


# ---------------------------------------------------------------- saddle points: lowest curvature, and a kernel model with forces
def lowestCurvatureDirection(gradient, pos, gradientAtPos, direction, displacement=1e-3, relativeTolerance=7e-4):
    """
    Rotates `direction` to the direction of the lowest curvature at `pos`. The curvature along a direction N is
    a finite difference of two gradients: C = (g(pos + displacement N) - g(pos)) . N / displacement. In two
    dimensions the curvature as a function of the angle of rotation is C(phi) = c + a cos(2 phi) + b sin(2 phi),
    which is determined by the curvature and its derivative for the current direction and the curvature for a
    direction that is rotated by 45 degrees: C(0) = c + a, dC/dphi(0) = 2 b and C(45 degrees) = c + b. The finite
    difference of the gradients gives b = N_perp . H N directly (with N_perp the perpendicular direction and H the
    matrix of second derivatives), which is half the derivative of the curvature with respect to the angle.

    (In the literature the pair of points pos and pos + displacement N is called a "dimer", and the algorithm
    the dimer method. It is not a dimer in the chemical sense: the second point is a copy of the same
    configuration, which is only used to evaluate a second gradient.)

    `gradient(pos)` is a function that returns the gradient of the energy at a single point; `direction` has to be
    a unit vector.
    Returns the new direction, the curvature along it and the number of gradients that were computed.

    The second gradient is skipped if b (half the derivative of the curvature with respect to the angle) is negligible
    compared with the curvature itself (a relative tolerance) and the curvature is negative. The derivative is
    also zero for the direction of the highest curvature: with a positive curvature the rotation is therefore
    always done, so that a first guess along the stiff direction is rotated to the soft one.
    """
    perpendicular = np.array([-direction[1], direction[0]])
    change = (gradient(pos + displacement * direction) - gradientAtPos) / displacement
    curvature = direction @ change
    b = perpendicular @ change
    if curvature < 0.0 and abs(b) < relativeTolerance * abs(curvature):
        return direction, curvature, 1
    rotated = (direction + perpendicular) / np.sqrt(2.0)
    curvatureRotated = rotated @ (gradient(pos + displacement * rotated) - gradientAtPos) / displacement
    c = curvatureRotated - b
    a = curvature - c
    angle = 0.5 * np.arctan2(b, a) + 0.5 * np.pi
    direction = np.cos(angle) * direction + np.sin(angle) * perpendicular
    return direction / np.linalg.norm(direction), c + a * np.cos(2.0 * angle) + b * np.sin(2.0 * angle), 2


def kernelModel(trainingPoints, trainingEnergies, trainingGradients=None, lengthScale=0.3, regularization=1e-8, priorSigma=50.0):
    """
    Fits the kernel model (Gaussian process) to the energies of the training configurations and, if
    `trainingGradients` is given, also to the gradients of their energies (minus the forces).

    Returns three functions: `energy(points)` for an array of points of shape (N, 2), and `gradient(pos)` and
    `uncertainty(pos)` (the standard deviation of the energy) for a single point.
    """
    trainingPoints = np.array(trainingPoints, dtype=np.float64)
    trainingEnergies = np.array(trainingEnergies, dtype=np.float64)

    if trainingGradients is None:
        weights, mean = fitModel(trainingPoints, trainingEnergies, lengthScale, regularization)
        inverseKernel = inverseKernelMatrix(trainingPoints, lengthScale, regularization)

        def energy(points):
            return predict(np.atleast_2d(points), trainingPoints, weights, mean, lengthScale)

        def gradient(pos):
            return modelEnergyAndGradient(pos, trainingPoints, weights, mean, lengthScale)[1]

        def uncertainty(pos):
            return modelUncertainty(pos, trainingPoints, inverseKernel, lengthScale, priorSigma)

        return energy, gradient, uncertainty

    # The data are the M energies followed by the 2M components of the gradients. The covariance of the energy at x
    # with the energy at x' is k(x, x'), with the gradient at x' it is the derivative of k with respect to x', and
    # the covariance of two gradients is the second derivative of k.
    # All covariances are in units of priorSigma**2: this common factor cancels in the prediction and only scales the uncertainty.
    l2 = lengthScale**2
    M = len(trainingPoints)
    identity = np.eye(2)

    def covariance(points):
        # the covariance of the energy at the points with the data, of shape (N, 3M), and the difference vectors
        d = points[:, None, :] - trainingPoints[None, :, :]
        k = np.exp(-0.5 * np.sum(d**2, axis=2) / l2)
        return np.hstack([k, (k[:, :, None] * d / l2).reshape(len(points), 2 * M)]), k, d

    energyWithData, k, d = covariance(trainingPoints)
    gradientWithGradient = k[:, :, None, None] * (identity / l2 - d[:, :, :, None] * d[:, :, None, :] / l2**2)
    gradientWithGradient = gradientWithGradient.transpose(0, 2, 1, 3).reshape(2 * M, 2 * M)
    kernel = np.block([[k, energyWithData[:, M:]], [energyWithData[:, M:].T, gradientWithGradient]])
    inverseKernel = np.linalg.inv(kernel + regularization * np.eye(3 * M))
    mean = np.mean(trainingEnergies)
    weights = inverseKernel @ np.concatenate([trainingEnergies - mean, np.ravel(trainingGradients)])

    def energy(points):
        return mean + covariance(np.atleast_2d(points))[0] @ weights

    def gradient(pos):
        _, k, d = covariance(pos[None, :])
        k, d = k[0], d[0]
        derivativeOfEnergyPart = -k[:, None] * d / l2
        derivativeOfGradientPart = k[:, None, None] * (identity / l2 - d[:, :, None] * d[:, None, :] / l2**2)
        return weights[:M] @ derivativeOfEnergyPart + weights[M:] @ derivativeOfGradientPart.reshape(2 * M, 2)

    def uncertainty(pos):
        c = covariance(pos[None, :])[0][0]
        return priorSigma * np.sqrt(max(1.0 - c @ inverseKernel @ c, 0.0))

    return energy, gradient, uncertainty
