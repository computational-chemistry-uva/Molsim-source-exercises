import numpy as np
import numba
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.animation import FuncAnimation
from IPython.display import HTML


@numba.njit
def checkOverlapWalls(newPosition: np.ndarray, boxSize: float):
    """
    Checks if placing a particle at newPosition overlaps the box walls (if no PBC are applied).

    Parameters:
        newPosition (np.ndarray): The proposed position of the particle.
        boxSize (float): The size of the simulation box along each dimension.

    Returns:
        bool: True if there is an overlap (or invalid placement), False otherwise.
    """
    # Define boundary limits and return whether x or y is outside limits
    # start refactor
    return False
    # end refactor


@numba.njit
def checkOverlapParticles(
    newPosition: np.ndarray, positions: np.ndarray, boxSize: float, particleIdx: int, periodicBoundary: bool
):
    """
    Checks if placing a particle at a new position causes overlap with any other particle.

    Parameters:
        newPosition (np.ndarray): The proposed position of the particle.
        positions (np.ndarray): Current positions of all particles, shape (N, dim).
        boxSize (float): The size of the simulation box along each dimension.
        particleIdx (int): Index of the particle that is being moved.
        periodicBoundary (bool): Whether to apply periodic boundary conditions (PBC).

    Returns:
        bool: True if there is an overlap (or invalid placement), False otherwise.
    """
    # Compute displacement vectors to all other particles
    dr = newPosition - positions

    # If periodic boundaries are active, apply the minimum image convention
    if periodicBoundary:
        # start refactor
        # dr = ...  (apply the minimum image convention to the displacement vectors dr)
        pass
        # end refactor

    # Compute squared distances to all particles
    d = np.sum(dr**2, axis=-1)

    # Ignore the particle itself
    d[particleIdx] = np.inf

    # Check if any particle is too close (overlap)
    return np.any(d < 1.0)


@numba.njit
def lowerTriangularDistMatrix(positions: np.ndarray, numberOfParticles: int, boxSize: float, periodicBoundary: bool):
    """
    Computes the lower triangular portion of the pairwise distance matrix for a set of particles.

    Parameters:
        positions (np.ndarray): A 2D array of shape (numberOfParticles, dim), where dim is the dimensionality
                                of the space. Each row represents the coordinates of a particle.
        numberOfParticles (int): The total number of particles in the system.
        boxSize (float): The size of the simulation box along each dimension (assumes a square or cubic box).
        periodicBoundary (bool): Whether to apply periodic boundary conditions (PBC) to compute distances.

    Returns:
        np.ndarray: A 1D array containing the pairwise distances in the lower triangular part of the distance matrix
                    (excluding the diagonal). The length of the array is 0.5 * numberOfParticles * (numberOfParticles - 1).
    """

    # Initialize an array to store pairwise distances in the lower triangular format
    dist = np.zeros(int(0.5 * numberOfParticles * (numberOfParticles - 1)))

    # Counter to track the position in the `dist` array
    counter = 0

    # Loop over all unique pairs (i, j) with i < j
    for i in range(numberOfParticles - 1):
        for j in range(i + 1, numberOfParticles):
            # start refactor
            # Vector difference between particle positions
            # Apply periodic boundary conditions if requested: shift dr into the minimum image convention range
            # Compute Euclidean distance
            pass
            # end refactor

            # Move to the next pair for storing in dist array
            counter += 1

    return dist


@numba.njit
def normalizeRdf(
    unnormalizedRdf: np.ndarray, edges: np.ndarray, numberOfParticles: int, boxSize: float, sampleCounter: int
):
    """
    Normalizes the radial distribution function (RDF).

    unnormalizedRdf[k] is the number of pair distances in bin k (between edges[k] and edges[k + 1]), summed over all
    sampleCounter samples, with every pair counted twice (once for each of its two disks: the histogram of the
    N (N - 1) / 2 distances of lowerTriangularDistMatrix is added with a factor 2). Normalize it such that g(r) = 1
    for disks at uncorrelated random positions in the periodic box. Around a given disk there are N - 1 other disks,
    so the reference density is (N - 1) / L^2, not N / L^2: the difference is small for many disks, but a factor of
    two for the two disks of question 7.2.

    Parameters:
        unnormalizedRdf (np.ndarray): The RDF histogram values to be normalized (see above).
        edges (np.ndarray): Bin edges from np.histogram.
        numberOfParticles (int): Total number of particles.
        boxSize (float): The size of the simulation box.
        sampleCounter (int): The total number of RDF samples collected.

    Returns:
        np.ndarray: The normalized RDF (a new array of floats: the histogram that is passed in is not modified).
    """
    # Work on a copy: the input is not changed (and it may be an integer histogram of np.histogram)
    normalizedRdf = unnormalizedRdf.astype(np.float64)
    # start implementation
    # end implementation
    return normalizedRdf


@numba.njit
def initialLattice(numberOfParticles: int, boxSize: float, periodicBoundary: bool):
    """
    Generates the initial positions of the disks: randomly selected sites of a lattice on which the disks
    (diameter 1) do not overlap with each other (and, without periodic boundary conditions, not with the walls).

    If the disks fit on it, a square lattice with unit spacing is used, which has int(boxSize)**2 sites: neighbouring
    disks touch. This lattice cannot hold densities close to 1 if the box size is not an integer, and no densities
    above 1. In that case a triangular lattice that fills the box is used: rows with a spacing of at least
    sqrt(3) / 2, in which the disks are at least 1 apart, and with every second row shifted by half the spacing
    of the disks. Depending on the box size this reaches densities above 1 (close packing is 2 / sqrt(3) = 1.155).

    Parameters:
        numberOfParticles (int): Number of particles in the system.
        boxSize (float): Size of the simulation box along each dimension.
        periodicBoundary (bool): Whether periodic boundary conditions (PBC) are applied.

    Returns:
        np.ndarray: The positions of the particles, shape (numberOfParticles, 2).
    """
    if numberOfParticles < 1:
        raise ValueError("numberOfParticles must be at least 1.")

    latticeSites = int(boxSize)
    if numberOfParticles <= latticeSites**2:
        # square lattice with unit spacing in x and y
        sites = np.zeros((latticeSites**2, 2))
        count = 0
        for ix in range(latticeSites):
            for iy in range(latticeSites):
                sites[count] = np.array([ix + 0.5, iy + 0.5])
                count += 1
    else:
        rowDistance = 0.5 * np.sqrt(3.0)
        if periodicBoundary:
            # nx disks per row with spacing boxSize / nx >= 1, and an even number of rows (the first and the last row
            # are neighbours through the periodic boundary, so they have to be shifted with respect to each other)
            nx = latticeSites
            ny = 2 * int(0.5 * boxSize / rowDistance)
            spacingX = boxSize / max(nx, 1)
            spacingY = boxSize / max(ny, 1)
            offset = 0.25 * spacingX
        else:
            # the centers of the disks are at least 0.5 from the walls: a square of size boxSize - 1 is available
            available = boxSize - 1.0
            nx = max(int(available + 0.5), 0)
            ny = int(available / rowDistance) + 1 if available >= 0.0 else 0
            spacingX = available / (nx - 0.5) if nx > 0 else 0.0
            spacingY = available / (ny - 1) if ny > 1 else 0.0
            offset = 0.5
        if numberOfParticles > nx * ny:
            raise ValueError(
                "numberOfParticles is too large for the box: the disks do not fit on the initial lattice "
                "(the density is too high)."
            )
        sites = np.zeros((nx * ny, 2))
        count = 0
        for iy in range(ny):
            for ix in range(nx):
                x = offset + (ix + 0.5 * (iy % 2)) * spacingX
                y = (iy + 0.5) * spacingY if periodicBoundary else 0.5 + iy * spacingY
                if not periodicBoundary:
                    # rounding can put the last disk of a row (or the last row) just beyond the wall
                    x = min(x, boxSize - 0.5)
                    y = min(y, boxSize - 0.5)
                sites[count] = np.array([x, y])
                count += 1

    # Randomly select 'numberOfParticles' unique sites of the lattice
    numberOfSites = sites.shape[0]
    return sites[np.random.choice(numberOfSites, numberOfSites, replace=False)[:numberOfParticles]]


@numba.njit
def dynamicHardDisks(
    numberOfInitCycles: int,
    numberOfProdCycles: int,
    numberOfParticles: int,
    maxDisplacement: float,
    sampleFrequency: int,
    boxSize: float,
    rdfBins: int,
    periodicBoundary: bool,
    sampleOnlyAcceptedMoves: bool = False,
):
    """
    Performs a dynamic Monte Carlo simulation of hard disks in a 2D box.

    Parameters:
        numberOfInitCycles (int): Number of equilibration (initialization) cycles.
        numberOfProdCycles (int): Number of production cycles after initialization.
        numberOfParticles (int): Number of particles in the system.
        maxDisplacement (float): Width of the interval for random moves: the displacement in x and y is
                                 drawn uniformly from [-maxDisplacement / 2, maxDisplacement / 2].
        sampleFrequency (int): Frequency of sampling particle positions and RDF.
        boxSize (float): Size of the simulation box along each dimension.
        rdfBins (int): Number of bins for the radial distribution function (RDF).
        periodicBoundary (bool): Whether to apply periodic boundary conditions (PBC).
        sampleOnlyAcceptedMoves (bool): If True, a sample is only taken when the trial move of the sampling cycle was
                                        accepted: the old configuration is not counted again after a rejected move.
                                        This is NOT a correct Monte Carlo scheme, it is used in question 7 to show
                                        the consequences of this error. Default is False.

    Note that one cycle is a single trial move of a single particle.

    Returns:
        acceptanceRatio (float): Fraction of accepted trial moves in the production.
        samplePositions (np.ndarray): Array of shape (numberOfSamples, numberOfParticles, 2) with sampled positions.
        rdf (list): Bin centers and the computed radial distribution function.
        moveRejected (np.ndarray): Array of shape (numberOfSamples, 2) with the index of the particle that was selected
                                   for the trial move and whether the move was rejected (1) or accepted (0).

    numberOfSamples is the number of samples that were taken: one every sampleFrequency production cycles
    (fewer if sampleOnlyAcceptedMoves is set, because the samples after a rejected move are skipped).
    """

    if numberOfParticles < 1:
        raise ValueError("numberOfParticles must be at least 1.")
    if sampleFrequency < 1 or rdfBins < 1 or not boxSize > 0.0:
        raise ValueError("sampleFrequency, rdfBins and boxSize must be positive.")
    if numberOfInitCycles < 0 or numberOfProdCycles < 0:
        raise ValueError("numberOfInitCycles and numberOfProdCycles cannot be negative.")
    # a not-a-number displacement would never overlap, so that every move would be accepted
    if not (np.isfinite(maxDisplacement) and maxDisplacement >= 0.0 and np.isfinite(boxSize)):
        raise ValueError("maxDisplacement must be finite and not negative, and boxSize must be finite.")

    # Put the disks on randomly selected sites of a lattice without overlaps
    positions = initialLattice(numberOfParticles, boxSize, periodicBoundary)

    # Set up sampling arrays
    numberOfSamples = (numberOfProdCycles + sampleFrequency - 1) // sampleFrequency
    samplePositions = np.zeros((numberOfSamples, numberOfParticles, 2))
    moveRejected = np.zeros((numberOfSamples, 2))
    sampleCounter = 0
    unnormalizedRdf = np.zeros(rdfBins)
    edges = np.linspace(0.0, 0.5 * boxSize, rdfBins + 1)

    # Track move attempts and acceptances
    numberOfAttemptedMoves = 0
    numberOfAcceptedMoves = 0

    # Main Monte Carlo loop
    for cycle in range(numberOfInitCycles + numberOfProdCycles):
        # The acceptance fraction is that of the production: the moves of the initialization, in which the
        # initial lattice melts, are not counted
        if cycle == numberOfInitCycles:
            numberOfAttemptedMoves = 0
            numberOfAcceptedMoves = 0
        numberOfAttemptedMoves += 1

        # Random displacement and particle selection
        displacement = (np.random.rand(2) - 0.5) * maxDisplacement
        particleIdx = np.random.choice(numberOfParticles)
        newPosition = positions[particleIdx] + displacement

        overlap = False
        if not periodicBoundary:
            overlap = checkOverlapWalls(newPosition, boxSize)

        # Check if the proposed move causes overlap
        if not overlap:
            overlap = checkOverlapParticles(newPosition, positions, boxSize, particleIdx, periodicBoundary)

        if not overlap:
            # Accept the move
            positions[particleIdx] = newPosition
            numberOfAcceptedMoves += 1

        # Perform sampling after initialization. After a rejected move the old configuration is sampled again
        # (unless sampleOnlyAcceptedMoves is set, see question 7).
        sampleCycle = cycle >= numberOfInitCycles and (cycle - numberOfInitCycles) % sampleFrequency == 0
        if sampleCycle and not (sampleOnlyAcceptedMoves and overlap):
            samplePositions[sampleCounter] = positions
            moveRejected[sampleCounter, 0] = particleIdx
            moveRejected[sampleCounter, 1] = overlap

            # Compute RDF from the sample
            dist = lowerTriangularDistMatrix(positions, numberOfParticles, boxSize, periodicBoundary)
            hist, edges = np.histogram(dist, bins=rdfBins, range=(0, 0.5 * boxSize))
            unnormalizedRdf += 2 * hist

            sampleCounter += 1

    # Without production cycles there is no acceptance fraction of the production (the reset above was not reached)
    if numberOfProdCycles == 0:
        numberOfAttemptedMoves = 0
        numberOfAcceptedMoves = 0

    # Normalize the RDF
    if sampleCounter > 0 and numberOfParticles > 1:
        normalizedRdf = normalizeRdf(unnormalizedRdf, edges, numberOfParticles, boxSize, sampleCounter)
    else:
        normalizedRdf = np.full(rdfBins, np.nan)

    # Print the acceptance fraction
    acceptanceRatio = numberOfAcceptedMoves / numberOfAttemptedMoves if numberOfAttemptedMoves > 0 else np.nan
    print("The acceptance fraction:", acceptanceRatio)

    # Return only the samples that were taken (with sampleOnlyAcceptedMoves fewer samples are taken than allocated)
    samplePositions = samplePositions[:sampleCounter]
    moveRejected = moveRejected[:sampleCounter]

    outputPositions = samplePositions % boxSize if periodicBoundary else samplePositions
    return acceptanceRatio, outputPositions, [(edges[1:] + edges[:-1]) / 2, normalizedRdf], moveRejected


@numba.njit
def hardDiskMeanSquaredDisplacement(
    numberOfInitCycles: int,
    numberOfProdCycles: int,
    numberOfParticles: int,
    maxDisplacement: float,
    boxSize: float,
    numberOfSamples: int = 200,
    initializationDisplacement: float = 0.5,
):
    """
    Performs a dynamic Monte Carlo simulation of hard disks in a periodic 2D box (the same scheme as
    dynamicHardDisks) and computes how far the disks travel: the mean squared displacement of the disks
    as a function of the number of trial moves per particle. This measures how fast the Markov chain
    moves through configuration space.

    Parameters:
        numberOfInitCycles (int): Number of equilibration (initialization) cycles.
        numberOfProdCycles (int): Number of production cycles after initialization.
        numberOfParticles (int): Number of particles in the system.
        maxDisplacement (float): Width of the interval for random moves: the displacement in x and y is
                                 drawn uniformly from [-maxDisplacement / 2, maxDisplacement / 2].
        boxSize (float): Size of the simulation box along each dimension.
        numberOfSamples (int): Number of configurations that are stored during the production (at regular intervals).
        initializationDisplacement (float): During the initialization the maximum displacement is at least this
                                            value (see below), to equilibrate the system also when maxDisplacement
                                            is very small.

    Note that one cycle is a single trial move of a single particle.

    Returns:
        acceptanceRatio (float): Fraction of accepted trial moves in the production.
        movesPerParticle (np.ndarray): The number of trial moves per particle between two configurations
                                       (numberOfSamples // 2 values, starting at zero).
        msd (np.ndarray): The mean squared displacement for these intervals, averaged over all particles
                          and over all pairs of stored configurations that are this interval apart.
    """

    if numberOfParticles < 1:
        raise ValueError("numberOfParticles must be at least 1.")
    if numberOfSamples < 1 or not boxSize > 0.0:
        raise ValueError("numberOfSamples and boxSize must be positive.")
    # a not-a-number displacement would never overlap, so that every move would be accepted
    if not (np.isfinite(maxDisplacement) and maxDisplacement >= 0.0 and np.isfinite(boxSize)):
        raise ValueError("maxDisplacement must be finite and not negative, and boxSize must be finite.")

    # Put the disks on randomly selected sites of a lattice without overlaps
    positions = initialLattice(numberOfParticles, boxSize, True)

    # The positions are never wrapped into the box, so that they can be used to compute displacements
    sampleInterval = max(numberOfProdCycles // numberOfSamples, 1)
    trajectory = np.zeros((numberOfSamples, numberOfParticles, 2))
    sampleCounter = 0

    numberOfAttemptedMoves = 0
    numberOfAcceptedMoves = 0

    # Main Monte Carlo loop
    for cycle in range(numberOfInitCycles + numberOfProdCycles):
        # The acceptance fraction is that of the production: the moves of the initialization are not counted
        if cycle == numberOfInitCycles:
            numberOfAttemptedMoves = 0
            numberOfAcceptedMoves = 0
        numberOfAttemptedMoves += 1

        # Random displacement and particle selection. The initialization uses a maximum displacement of at least
        # initializationDisplacement: with a very small maximum displacement the initial lattice (on which the
        # disks touch) would not melt during the initialization, and the equilibrium distribution does not
        # depend on the maximum displacement.
        delta = maxDisplacement if cycle >= numberOfInitCycles else max(maxDisplacement, initializationDisplacement)
        displacement = (np.random.rand(2) - 0.5) * delta
        particleIdx = np.random.choice(numberOfParticles)
        newPosition = positions[particleIdx] + displacement

        if not checkOverlapParticles(newPosition, positions, boxSize, particleIdx, True):
            # Accept the move
            positions[particleIdx] = newPosition
            numberOfAcceptedMoves += 1

        # Store the configuration
        if (
            cycle >= numberOfInitCycles
            and (cycle - numberOfInitCycles) % sampleInterval == 0
            and sampleCounter < numberOfSamples
        ):
            trajectory[sampleCounter] = positions
            sampleCounter += 1

    # Without production cycles there is no acceptance fraction of the production (the reset above was not reached)
    if numberOfProdCycles == 0:
        numberOfAttemptedMoves = 0
        numberOfAcceptedMoves = 0

    # Mean squared displacement between all pairs of stored configurations that are `lag` samples apart
    numberOfLags = min(numberOfSamples, sampleCounter) // 2
    msd = np.zeros(numberOfLags)
    for lag in range(1, numberOfLags):
        dr = trajectory[lag:sampleCounter] - trajectory[: sampleCounter - lag]
        msd[lag] = np.sum(dr**2) / (dr.shape[0] * numberOfParticles)
    movesPerParticle = np.arange(numberOfLags) * sampleInterval / numberOfParticles

    acceptanceRatio = numberOfAcceptedMoves / numberOfAttemptedMoves if numberOfAttemptedMoves > 0 else np.nan
    return acceptanceRatio, movesPerParticle, msd


@numba.njit
def staticHardDisks(
    numberOfInitCycles: int,
    numberOfProdCycles: int,
    numberOfParticles: int,
    maxDisplacement: float,
    sampleFrequency: int,
    boxSize: float,
    rdfBins: int,
    periodicBoundary: bool,
):
    """
    Simulates a static Monte Carlo hard disk system.
    In this mode, all particles are put at new, completely random, positions in every cycle. The new
    configuration does not depend on the previous one: there is no Markov chain.

    A generated configuration has a Boltzmann weight of 1 (no overlap) or 0 (at least one overlap), and the
    RDF is the weighted average over the generated configurations: only the configurations without overlap
    contribute, and each of them is counted once. These configurations are independent and are all generated
    with the same probability, so this gives the correct averages. To limit the computational cost the RDF is
    not computed for every configuration without overlap: every sampleFrequency cycles a sample is due, and the
    first configuration without overlap that is generated from then on is sampled. If no configuration without
    overlap is generated at all, the RDF is undefined and NaN is returned.

    Without periodic boundary conditions the random positions are generated such that the disks are inside the
    walls of the box, so only overlaps between the disks have to be checked.

    Note that one cycle is a single newly generated configuration.

    Parameters:
        numberOfInitCycles (int): Number of initialization cycles (these are not needed in the static scheme, because
                                  every configuration is generated from scratch, but they are kept to make the
                                  runs of the static and the dynamic scheme equally long).
        numberOfProdCycles (int): Number of production cycles.
        numberOfParticles (int): Number of particles in the system.
        maxDisplacement (float): Maximum displacement for random moves (not utilized in static mode).
        sampleFrequency (int): Frequency of sampling positions and RDF.
        boxSize (float): Size of the simulation box.
        rdfBins (int): Number of bins for the radial distribution function (RDF).
        periodicBoundary (bool): Whether to apply periodic boundary conditions (PBC).

    Returns:
        acceptanceRatio (float): Fraction of the generated configurations without overlap (Boltzmann weight 1). All
                                 cycles are counted, also those of the initialization: the configurations are
                                 independent, so (unlike in the dynamic scheme) there is no equilibration to exclude.
        samplePositions (np.ndarray): Array of shape (numberOfSamples, numberOfParticles, 2) for the visualization:
                                      the most recent configuration without overlap at every sampling cycle
                                      (the initial lattice as long as there is none).
        rdf (list): Bin centers and the computed radial distribution function.
    """

    if numberOfParticles < 1:
        raise ValueError("numberOfParticles must be at least 1.")
    if sampleFrequency < 1 or rdfBins < 1 or not boxSize > 0.0:
        raise ValueError("sampleFrequency, rdfBins and boxSize must be positive.")
    if numberOfInitCycles < 0 or numberOfProdCycles < 0:
        raise ValueError("numberOfInitCycles and numberOfProdCycles cannot be negative.")
    # (an infinite box would give not-a-number positions)
    if not np.isfinite(boxSize):
        raise ValueError("boxSize must be finite.")

    # Put the disks on randomly selected sites of a lattice without overlaps
    positions = initialLattice(numberOfParticles, boxSize, periodicBoundary)

    # Set up arrays for sampling
    numberOfSamples = (numberOfProdCycles + sampleFrequency - 1) // sampleFrequency
    samplePositions = np.zeros((numberOfSamples, numberOfParticles, 2))
    sampleCounter = 0
    rdfSampleCounter = 0
    unnormalizedRdf = np.zeros(rdfBins)
    edges = np.linspace(0.0, 0.5 * boxSize, rdfBins + 1)

    numberOfAttemptedMoves = 0
    numberOfAcceptedMoves = 0

    # The initial lattice is only used for visualization until the first configuration without overlap is found.
    # sampleDue is True when the next configuration without overlap has to be sampled.
    sampleDue = False

    # Main Monte Carlo loop
    for cycle in range(numberOfInitCycles + numberOfProdCycles):
        numberOfAttemptedMoves += 1

        # In static mode, new positions are completely random each move
        newPositions = np.random.rand(numberOfParticles, 2) * boxSize

        # scale positions such that they always fit within the box
        if not periodicBoundary:
            # (np.minimum: rounding can give a value just beyond boxSize - 0.5)
            newPositions = np.minimum((1 - 1 / boxSize) * newPositions + 0.5, boxSize - 0.5)

        # Check for overlaps in the new configuration
        overlap = False
        for i in range(numberOfParticles - 1):
            if checkOverlapParticles(newPositions[i], newPositions, boxSize, i, periodicBoundary):
                overlap = True
                break

        # If no overlap, this configuration has a Boltzmann weight of 1 (otherwise 0)
        if not overlap:
            positions = newPositions
            numberOfAcceptedMoves += 1

        # Sample after initialization
        if cycle >= numberOfInitCycles and (cycle - numberOfInitCycles) % sampleFrequency == 0:
            # for the visualization: the most recent configuration without overlap
            samplePositions[sampleCounter] = positions
            sampleCounter += 1
            sampleDue = True

        # Compute the RDF of the newly generated configuration if it has no overlap (weight 1) and a sample is due.
        # A configuration is never sampled twice.
        if sampleDue and not overlap:
            dist = lowerTriangularDistMatrix(positions, numberOfParticles, boxSize, periodicBoundary)
            hist, edges = np.histogram(dist, bins=rdfBins, range=(0, 0.5 * boxSize))
            unnormalizedRdf += 2 * hist
            rdfSampleCounter += 1
            sampleDue = False

    # Normalize the RDF
    if rdfSampleCounter > 0 and numberOfParticles > 1:
        normalizedRdf = normalizeRdf(unnormalizedRdf, edges, numberOfParticles, boxSize, rdfSampleCounter)
    else:
        if rdfSampleCounter == 0:
            print("No configuration without overlap was generated in the production cycles: the RDF is undefined.")
        normalizedRdf = np.full(rdfBins, np.nan)

    # Print the fraction of generated configurations without overlap (of all cycles: initialization and production)
    acceptanceRatio = numberOfAcceptedMoves / numberOfAttemptedMoves if numberOfAttemptedMoves > 0 else np.nan
    print("The acceptance fraction:", acceptanceRatio)

    outputPositions = samplePositions % boxSize if periodicBoundary else samplePositions
    return (
        acceptanceRatio,
        outputPositions,
        [(edges[1:] + edges[:-1]) / 2, normalizedRdf],
    )


def hardDiskTrajectory(trajectory, moveRejected, boxSize, periodicBoundary=True, dynamic=True):
    """
    Displays an animation of particle trajectories over time.

    Parameters:
        trajectory (np.ndarray): Particle positions at each frame of shape (n_frames, n_particles, 2).
                                 trajectory[frame, particle] = (x, y).
        moveRejected (np.ndarray): Array of shape (n_frames, 2) as returned by dynamicHardDisks, or None.
                                   moveRejected[frame, 0] is the index of the particle that was selected for
                                   the trial move (it is highlighted in red), and moveRejected[frame, 1]
                                   is 1 if the move was rejected (the disk is filled) and 0 if it was accepted.
        boxSize (float): Size of the simulation box.
        periodicBoundary (bool, optional): Whether periodic boundary conditions are considered in the visualization.
        dynamic (bool, optional): Whether to highlight the particle of the trial move (requires moveRejected).
                                  Default is True.

    Returns:
        HTML: An HTML object containing the animation.
    """

    # Extract the shape of the trajectory
    x = trajectory
    n_frames = x.shape[0]
    n_particles = x.shape[1]

    # Internal helper function to compute positions for periodic images
    def getPeriodicOffsets(boxSize):
        return [
            np.array([0, 0]),
            np.array([boxSize, 0]),
            np.array([-boxSize, 0]),
            np.array([0, boxSize]),
            np.array([0, -boxSize]),
            np.array([boxSize, boxSize]),
            np.array([-boxSize, boxSize]),
            np.array([boxSize, -boxSize]),
            np.array([-boxSize, -boxSize]),
        ]

    # Set up the figure and axes
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.set_xlim(-0.25 * boxSize, boxSize * 1.25)
    ax.set_ylim(-0.25 * boxSize, boxSize * 1.25)

    # Draw box boundaries as dashed lines
    ax.axhline(0, color="gray", linestyle="--", linewidth=0.5)
    ax.axhline(boxSize, color="gray", linestyle="--", linewidth=0.5)
    ax.axvline(0, color="gray", linestyle="--", linewidth=0.5)
    ax.axvline(boxSize, color="gray", linestyle="--", linewidth=0.5)

    ax.set_aspect("equal")
    ax.set_xlabel("X Position")
    ax.set_ylabel("Y Position")
    ax.set_title("Particle Trajectory Animation")
    ax.grid(False)

    # Determine offsets for periodic boundary visualization
    offsets = getPeriodicOffsets(boxSize) if periodicBoundary else [np.array([0, 0])]
    n_offsets = len(offsets)

    # Create circle patches for all particles and their periodic images
    circle_patches = []
    for _ in range(n_particles * n_offsets):
        # Each circle represents one particle in one periodic image
        # Radius is 0.5 (from overlap check), chosen for visualization
        circle = Circle((0, 0), 0.5, edgecolor="blue", fill=False, linewidth=1)
        circle_patches.append(circle)
        ax.add_patch(circle)

    def update(frame):
        # Update particle positions for the given frame (wrap only when periodic boundaries are active)
        positions = x[frame] % boxSize if periodicBoundary else x[frame]

        # Identify which particles to highlight
        modifiedIdx = []
        if moveRejected is not None:
            # moveRejected[frame, 0] = particle index, moveRejected[frame, 1] = move rejected (fill the disk)
            particles_to_modify = int(moveRejected[frame, 0])
            if 0 <= particles_to_modify < n_particles:
                modifiedIdx = [particles_to_modify * n_offsets + i for i in range(n_offsets)]

        # Update circles for each particle and each periodic image
        index = 0
        for pos in positions:
            for offset in offsets:
                # Set the circle center
                circle_patches[index].center = pos + offset

                # If dynamic coloring is enabled and particle was recently moved
                if dynamic and index in modifiedIdx:
                    circle_patches[index].set_edgecolor("red")
                    circle_patches[index].set_fill(bool(moveRejected[frame, 1]))
                    circle_patches[index].set_facecolor("red")
                else:
                    # Default styling
                    circle_patches[index].set_edgecolor("blue")
                    circle_patches[index].set_fill(False)

                index += 1

    # Create the animation
    ani = FuncAnimation(fig, update, frames=n_frames, interval=100, repeat=True)

    # Close the figure to avoid static display
    plt.close(fig)

    # Return HTML object
    return HTML(ani.to_jshtml())
