"""
Functions that are shared by the notebooks on metadynamics and path-metadynamics (PMD) on the Müller-Brown potential:
the stable states and the plot of the potential, the counting of transitions, the harmonic walls,
the path collective variable, metadynamics along a (fixed or adaptive) path, and the free energy along the path.
"""

import numpy as np
import matplotlib.pyplot as plt
import numba
from molsim import mullerBrownPotential, mullerBrownPotentialAndGradient


stateA = np.array([0.6, 0.0])
stateB = np.array([-0.5, 1.5])


def plotPotential(ax):
    """Draws the Müller-Brown potential as filled contours."""
    X, Y = np.meshgrid(np.linspace(-1.5, 1.5, 200), np.linspace(-0.5, 2.5, 200))
    im = ax.contourf(X, Y, mullerBrownPotential(X, Y), levels=np.linspace(-150, 100, 26), cmap="cividis", extend="both")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_xlim(-1.5, 1.5)
    ax.set_ylim(-0.5, 2.5)
    return im


def countStateChanges(inA, inB):
    """Number of times a trajectory goes from state A to state B or back."""
    numberOfTransitions = 0
    last = 0
    for a, b in zip(inA, inB):
        state = 1 if a else (2 if b else 0)
        if state != 0 and state != last:
            if last != 0:
                numberOfTransitions += 1
            last = state
    return numberOfTransitions


def countTransitions(positions):
    """Number of transitions between the states A and B, defined as regions in the (x, y) plane."""
    inA = (positions[:, 0] > 0.3) & (positions[:, 1] < 0.3)
    inB = (positions[:, 0] < 0.0) & (positions[:, 1] > 1.0)
    return countStateChanges(inA, inB)


@numba.njit
def wallEnergyAndGradient(pos, lower, upper, kappa):
    """Harmonic walls that keep the particle inside the box lower < (x, y) < upper."""
    energy = 0.0
    gradient = np.zeros(2)
    for k in range(2):
        if pos[k] < lower[k]:
            energy += 0.5 * kappa * (pos[k] - lower[k]) ** 2
            gradient[k] = kappa * (pos[k] - lower[k])
        elif pos[k] > upper[k]:
            energy += 0.5 * kappa * (pos[k] - upper[k]) ** 2
            gradient[k] = kappa * (pos[k] - upper[k])
    return energy, gradient


def generatePath(numberOfHeadNodes, numberOfMiddleNodes, numberOfTailNodes, stateA, stateB):
    """
    Straight path of equidistant nodes. The middle nodes run from stateA to stateB;
    the head and tail nodes extend the path beyond the two states.

    Returns the path (array of shape (numberOfNodes, 2)) and the indices of the two fixed nodes
    (the nodes at stateA and stateB).
    """
    numberOfNodes = numberOfHeadNodes + numberOfMiddleNodes + numberOfTailNodes
    step = (np.asarray(stateB) - np.asarray(stateA)) / (numberOfMiddleNodes - 1)
    path = np.array([stateA + (i - numberOfHeadNodes) * step for i in range(numberOfNodes)])
    return path, (numberOfHeadNodes, numberOfHeadNodes + numberOfMiddleNodes - 1)


@numba.njit
def pathCV(pos, path, fixedNodes):
    """
    Path collective variables of the point `pos` with respect to the path.

    Returns:
    - s: progress along the path (0 at the first fixed node, 1 at the second fixed node)
    - z: distance to the path
    - gradS, gradZ: the gradients of s and z with respect to the position. gradZ is the unit vector from the
      projection on the path to the point, as in the PLUMED implementation. This is exact for a straight path;
      for a curved path of discrete nodes it neglects that the projection itself moves along the path when
      the point moves (see the comment in the code).
    - i1, i2: the indices of the closest node and of its neighbour on the side of `pos`
    - w1, w2: the weights with which the point contributes to these two nodes
    - toPath: the vector from the projection on the path to `pos`
    """
    numberOfNodes = len(path)

    # closest and second-closest node
    i1, i2 = 0, 1
    d1, d2 = 1e30, 1e30
    for i in range(numberOfNodes):
        d = (pos[0] - path[i, 0]) ** 2 + (pos[1] - path[i, 1]) ** 2
        if d < d1:
            d2, i2 = d1, i1
            d1, i1 = d, i
        elif d < d2:
            d2, i2 = d, i

    # the point is projected on the segment between the closest node and its neighbour
    sign = 1 if i1 > i2 else -1
    i2 = i1 - sign
    i3 = i1 + sign

    v1 = path[i1] - pos
    v3 = pos - path[i2]
    if i3 < 0 or i3 >= numberOfNodes:
        v2 = path[i1] - path[i2]
    else:
        v2 = path[i3] - path[i1]

    v1v1 = np.dot(v1, v1)
    v1v2 = np.dot(v1, v2)
    v2v2 = np.dot(v2, v2)
    v3v3 = np.dot(v3, v3)

    numberOfSegments = fixedNodes[1] - fixedNodes[0]
    root = np.sqrt(max(v1v2 * v1v2 - v2v2 * (v1v1 - v3v3), 1e-12))
    dx = 0.5 * ((root - v1v2) / v2v2 - 1.0)
    s = (i1 + sign * dx - fixedNodes[0]) / numberOfSegments
    gradS = sign * 0.5 / (v2v2 * numberOfSegments) * (v2 + (v2v2 * (v1 + v3) - v1v2 * v2) / root)

    # weights of the two nodes (a point close to a node has a large weight for that node)
    w1 = 1.0 + dx
    w2 = -dx
    if w1 > 1.0:
        w1, w2 = 1.0, 0.0
    elif w2 > 1.0:
        w1, w2 = 0.0, 1.0

    toPath = pos - path[i1] - dx * (path[i1] - path[i2])
    z = np.sqrt(np.dot(toPath, toPath))
    # Approximation (as in PLUMED): the term -(toPath . (path[i1] - path[i2])) * grad(dx) / z of the chain rule
    # is left out. It vanishes when toPath is perpendicular to the segment (a straight path); close to the
    # nodes of a curved path it does not, so that the tube force is there not exactly the gradient of the
    # tube potential. For the paths and tube potentials of this exercise the effect is small.
    gradZ = toPath / max(z, 1e-12)

    return s, z, gradS, gradZ, i1, i2, w1, w2, toPath


@numba.njit
def resample(points, spacing, numberOfPoints):
    """Places points at equal arc-length distances along the line through `points`, starting at points[0]."""
    newPoints = np.zeros((numberOfPoints, 2))
    newPoints[0] = points[0]
    k = 0
    start = 0.0
    length = np.sqrt(np.sum((points[1] - points[0]) ** 2))
    for i in range(1, numberOfPoints):
        target = i * spacing
        while target > start + length and k < len(points) - 2:
            start += length
            k += 1
            length = np.sqrt(np.sum((points[k + 1] - points[k]) ** 2))
        # (two coinciding points have a segment of length zero: the guard avoids a division by zero)
        newPoints[i] = points[k] + (target - start) / max(length, 1e-12) * (points[k + 1] - points[k])
    return newPoints


@numba.njit
def reparametrizePath(path, fixedNodes):
    """Redistributes the nodes such that they are equidistant along the path. The fixed nodes do not move."""
    first, last = fixedNodes
    numberOfMiddleNodes = last - first + 1

    # nodes between the two fixed nodes
    spacing = 0.0
    for iteration in range(100):
        middle = path[first : last + 1].copy()
        length = np.sum(np.sqrt(np.sum((middle[1:] - middle[:-1]) ** 2, axis=1)))
        if abs(length / (numberOfMiddleNodes - 1) - spacing) < 1e-8:
            break
        spacing = length / (numberOfMiddleNodes - 1)
        path[first:last] = resample(middle, spacing, numberOfMiddleNodes)[:-1]

    # trailing nodes after the last fixed node and before the first fixed node, with the same spacing
    if last < len(path) - 1:
        for _ in range(20):
            tail = path[last:].copy()
            path[last:] = resample(tail, spacing, len(tail))
    if first > 0:
        for _ in range(20):
            head = path[: first + 1][::-1].copy()
            path[: first + 1] = resample(head, spacing, len(head))[::-1]


@numba.njit
def pathMetadynamics(
    numberOfSteps: int,
    initialPath: np.ndarray,
    fixedNodes,
    sigma: float,
    height: float,
    pace: int,
    pathPace: int = 0,
    halfLife: float = -1.0,
    kappaTube: float = 0.0,
    sWalls=(-0.2, 1.2),
    temperature: float = 0.5,
    friction: float = 1.0,
    timeStep: float = 0.001,
    start: np.ndarray = np.array([0.6, 0.0]),
    sampleFrequency: int = 100,
    seed: int = 12,
):
    """
    Metadynamics along the progress parameter s of a path collective variable.

    Parameters:
    - initialPath, fixedNodes: the initial path and its two fixed nodes (see generatePath).
    - sigma, height, pace: width, height and deposition pace of the Gaussians along s.
    - pathPace (int): the path is updated every `pathPace` steps (0: the path remains fixed).
    - halfLife (float): half-life of the weights in the path update, in units of the number of steps at which
      a node is visited: the accumulated weight (and displacement) of a node is halved after this number of visits
      (<= 0: no fading). See the explanation in Exercise 4.
    - kappaTube (float): force constant of the tube potential 0.5 * kappaTube * z^2.
    - sWalls: harmonic walls keep s between these two values.

    Returns:
    - positions (numpy.ndarray): array of shape (numberOfSteps // sampleFrequency, 2).
    - pathVariables (numpy.ndarray): s and z at the sampled steps.
    - hills (numpy.ndarray): the centers (in s) of the Gaussians.
    - paths (numpy.ndarray): the path after every update (or only the initial path if it is fixed).
    """
    np.random.seed(seed)
    lower = np.array([-1.5, -0.5])
    upper = np.array([1.5, 2.5])
    kappaWall = 1000.0

    c1 = np.exp(-0.5 * friction * timeStep)
    c2 = np.sqrt((1.0 - c1 * c1) * temperature)
    fade = 1.0
    if halfLife > 0.0:
        fade = np.exp(-np.log(2.0) / halfLife)

    path = initialPath.copy()
    numberOfNodes = len(path)
    reparametrizePath(path, fixedNodes)
    displacement = np.zeros((numberOfNodes, 2))
    weight = np.zeros(numberOfNodes)
    numberOfPathUpdates = 0
    if pathPace > 0:
        numberOfPathUpdates = numberOfSteps // pathPace
    paths = np.zeros((numberOfPathUpdates + 1, numberOfNodes, 2))
    paths[0] = path

    pos = start.copy()
    vel = np.sqrt(temperature) * np.random.randn(2)
    positions = np.zeros((numberOfSteps // sampleFrequency, 2))
    pathVariables = np.zeros((numberOfSteps // sampleFrequency, 2))
    hills = np.zeros(numberOfSteps // pace)
    numberOfHills = 0

    # the derivative dV/ds of the bias potential is stored on a fine grid (instead of summing over all
    # Gaussians every step); a new Gaussian is added to this grid when it is deposited
    gridSpacing = sigma / 50.0
    gridStart = sWalls[0] - 1.0
    sGrid = gridStart + gridSpacing * np.arange(int((sWalls[1] - sWalls[0] + 2.0) / gridSpacing) + 1)
    dVdsGrid = np.zeros(len(sGrid))

    potentialEnergy, dudx, dudy = mullerBrownPotentialAndGradient(pos)
    wallEnergy, wallGradient = wallEnergyAndGradient(pos, lower, upper, kappaWall)
    force = -np.array([dudx, dudy]) - wallGradient

    # the initial force also contains the walls on s and the tube potential (there are no Gaussians yet);
    # this only matters if the simulation does not start on the path
    s, z, gradS, gradZ, i1, i2, w1, w2, toPath = pathCV(pos, path, fixedNodes)
    dVds = 0.0
    if s < sWalls[0]:
        dVds = kappaWall * (s - sWalls[0])
    elif s > sWalls[1]:
        dVds = kappaWall * (s - sWalls[1])
    # start refactor
    force -= np.zeros(2)  # replace with the same bias gradient as in the loop below
    # end refactor

    # checks that the marked lines below have been completed (see the end of this function)
    biasApplied = False
    pathUpdateExpected = False
    pathMoved = False

    for step in range(numberOfSteps):
        vel = c1 * vel + c2 * np.random.randn(2)
        vel += 0.5 * timeStep * force
        pos += timeStep * vel

        potentialEnergy, dudx, dudy = mullerBrownPotentialAndGradient(pos)
        wallEnergy, wallGradient = wallEnergyAndGradient(pos, lower, upper, kappaWall)

        s, z, gradS, gradZ, i1, i2, w1, w2, toPath = pathCV(pos, path, fixedNodes)

        # accumulate the (weighted) distance to the path, and the weight, for the two closest nodes. The
        # displacement and the weight are faded in the same way, at every visit of the node, such that the update
        # displacement / weight is a weighted average in which every sample has the same weight in the numerator
        # and in the denominator: a node never moves beyond the average position of the sampled points.
        # (A node is only faded at the steps at which it is visited: beyond the ends of the path, s < 0 or s > 1,
        # one of the two weights is zero, and fading that node without adding a displacement would make it more
        # and more mobile while the system stays in the stable state.)
        if w1 > 0.0:
            displacement[i1] = fade * displacement[i1] + w1 * toPath
            weight[i1] = fade * weight[i1] + w1
        if w2 > 0.0:
            displacement[i2] = fade * displacement[i2] + w2 * toPath
            weight[i2] = fade * weight[i2] + w2

        # metadynamics bias along s: dV/ds by linear interpolation on the grid
        g = min(max((s - gridStart) / gridSpacing, 0.0), len(sGrid) - 1.001)
        k = int(g)
        dVds = (1.0 - (g - k)) * dVdsGrid[k] + (g - k) * dVdsGrid[k + 1]

        # walls on s
        if s < sWalls[0]:
            dVds += kappaWall * (s - sWalls[0])
        elif s > sWalls[1]:
            dVds += kappaWall * (s - sWalls[1])

        # chain rule: the bias on s and the tube potential on z give forces on (x, y)
        # start refactor
        biasGradient = np.zeros(2)  # replace with the gradient of the bias and the tube potential
        # end refactor
        if biasGradient[0] != 0.0 or biasGradient[1] != 0.0:
            biasApplied = True

        force = -np.array([dudx, dudy]) - wallGradient - biasGradient

        vel += 0.5 * timeStep * force
        vel = c1 * vel + c2 * np.random.randn(2)

        # deposit a new Gaussian at the current value of s
        if (step + 1) % pace == 0:
            hills[numberOfHills] = s
            numberOfHills += 1
            # start refactor
            dVdsGrid -= 0.0  # replace with the derivative of the new Gaussian on the grid
            # end refactor

        if (step + 1) % sampleFrequency == 0:
            positions[(step + 1) // sampleFrequency - 1] = pos
            pathVariables[(step + 1) // sampleFrequency - 1, 0] = s
            pathVariables[(step + 1) // sampleFrequency - 1, 1] = z

        # path update: move the nodes to the average position of the sampled points
        if pathPace > 0 and (step + 1) % pathPace == 0:
            # the fixed nodes do not move: their accumulated displacements and weights are discarded
            weight[fixedNodes[0]] = 0.0
            weight[fixedNodes[1]] = 0.0
            displacement[fixedNodes[0]] = 0.0
            displacement[fixedNodes[1]] = 0.0
            for i in range(numberOfNodes):
                if weight[i] > 0.0:
                    oldNodeX, oldNodeY = path[i, 0], path[i, 1]
                    # start refactor
                    path[i] += 0.0  # replace with the path update in Exercise 4
                    # end refactor
                    if displacement[i, 0] != 0.0 or displacement[i, 1] != 0.0:
                        pathUpdateExpected = True
                    if path[i, 0] != oldNodeX or path[i, 1] != oldNodeY:
                        pathMoved = True
                    displacement[i] = 0.0
            reparametrizePath(path, fixedNodes)
            paths[(step + 1) // pathPace] = path
            # The force is not recomputed with the new path: the first half-kick of the next step still uses the force
            # of the old path, and the second one that of the new path. The path is thus effectively changed in the
            # middle of the next step instead of at its start, a shift of half a time step every pathPace steps.
            # (The same holds for a new Gaussian, whose force change in half a time step is negligible.)

    # Gaussians were deposited, but the derivative of the bias is still zero: the simulation was not biased, and
    # the free energy computed from the Gaussians would be meaningless
    if numberOfHills > 0 and height != 0.0 and not np.any(dVdsGrid != 0.0):
        raise NotImplementedError(
            "The derivative of the bias is zero: complete the marked lines of pathMetadynamics in pmd.py "
            "(and restart the kernel of the notebook)."
        )
    # the Gaussians are on the grid, but no bias force (and no tube force) was ever applied to the particle
    if np.any(dVdsGrid != 0.0) and not biasApplied:
        raise NotImplementedError(
            "The bias force is zero: complete the lines marked with biasGradient in pathMetadynamics in pmd.py "
            "(and restart the kernel of the notebook)."
        )
    # adaptive path: there were nodes to move, but the path did not change
    if pathUpdateExpected and not pathMoved:
        raise NotImplementedError(
            "The path did not move: complete the path update of pathMetadynamics in pmd.py (Exercise 4; restart "
            "the kernel of the notebook)."
        )

    return positions, pathVariables, hills, paths


def freeEnergyAlongPath(hills, sigma, height, sGrid):
    """Free energy estimate F(s) = -V_bias(s), shifted such that its minimum is zero."""
    bias = np.sum(height * np.exp(-0.5 * ((sGrid[:, None] - hills[None, :]) / sigma) ** 2), axis=1)
    return bias.max() - bias


@numba.njit
def exactFreeEnergyAlongPath(path, fixedNodes, temperature, kappaTube, sEdges, numberOfGridPoints=600):
    """
    Exact free energy along s for a given (fixed) path, by numerical integration of the
    Boltzmann factor of the Müller-Brown potential (plus the tube potential) over the (x, y) plane.
    """
    numberOfBins = len(sEdges) - 1
    logWeights = np.full(numberOfBins, -1e30)
    xs = np.linspace(-1.5, 1.5, numberOfGridPoints)
    ys = np.linspace(-0.5, 2.5, numberOfGridPoints)
    pos = np.zeros(2)
    for i in range(numberOfGridPoints):
        for j in range(numberOfGridPoints):
            pos[0] = xs[i]
            pos[1] = ys[j]
            s, z, gradS, gradZ, i1, i2, w1, w2, toPath = pathCV(pos, path, fixedNodes)
            if s <= sEdges[0] or s >= sEdges[-1]:
                continue
            k = int((s - sEdges[0]) / (sEdges[1] - sEdges[0]))
            # rounding can give k == numberOfBins for s just below the last edge (numba does not check array bounds)
            if k < 0 or k >= numberOfBins:
                continue
            energy, dudx, dudy = mullerBrownPotentialAndGradient(pos)
            logWeight = -(energy + 0.5 * kappaTube * z * z) / temperature
            # log-sum-exp, to avoid overflow at low temperature
            m = max(logWeights[k], logWeight)
            logWeights[k] = m + np.log(np.exp(logWeights[k] - m) + np.exp(logWeight - m))
    freeEnergy = -temperature * logWeights
    return freeEnergy - freeEnergy.min()


def plotPathRun(positions, pathVariables, hills, paths, fixedNodes, sigma, height, kappaTube, temperature=0.5, sampleFrequency=100):
    """Plots the sampled configurations and the path, the progress s as a function of time and the free energy along s."""
    fig, ax = plt.subplots(1, 3, figsize=(19, 5))
    fig.colorbar(plotPotential(ax[0]), ax=ax[0], label="U(x, y)")
    ax[0].scatter(*positions.T, s=0.5, c="lime")
    if len(paths) > 1:
        ax[0].plot(*paths[0].T, ":", color="cyan", lw=1.5, label="initial path")
    ax[0].plot(*paths[-1].T, "r.-", ms=3, lw=1, label="path")
    ax[0].plot(*paths[-1][list(fixedNodes)].T, "wx", ms=10, mew=2)
    ax[0].legend()

    ax[1].plot(sampleFrequency * np.arange(1, len(positions) + 1), pathVariables[:, 0], lw=0.4)
    ax[1].set_xlabel("step")
    ax[1].set_ylabel("s")
    ax[1].ticklabel_format(axis="x", style="sci", scilimits=(0, 0))

    sEdges = np.linspace(-0.2, 1.2, 71)
    sValues = 0.5 * (sEdges[1:] + sEdges[:-1])
    freeEnergy = freeEnergyAlongPath(hills, sigma, height, sValues)
    exact = exactFreeEnergyAlongPath(paths[-1], fixedNodes, temperature, kappaTube, sEdges)
    ax[2].plot(sValues, freeEnergy, label=r"metadynamics: $-V_{\mathrm{bias}}(s)$")
    ax[2].plot(sValues, exact, "k--", label="exact (for the final path)" if len(paths) > 1 else "exact")
    ax[2].set_xlabel("s")
    ax[2].set_ylabel("free energy")
    ax[2].set_ylim(-5, 250)
    ax[2].legend()

    numberOfTransitions = countStateChanges(pathVariables[:, 0] < 0.15, pathVariables[:, 0] > 0.85)
    rms = np.std((freeEnergy - exact)[(sValues > -0.1) & (sValues < 1.1)])
    print(f"Number of transitions between A (s < 0.15) and B (s > 0.85): {numberOfTransitions}")
    print(f"Root-mean-square difference with the exact free energy for -0.1 < s < 1.1: {rms:.1f}")
    return fig
