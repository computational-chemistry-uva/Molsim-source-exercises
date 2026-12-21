"""
Grand-canonical Monte Carlo of a rigid molecule in a rigid framework (adsorption), with four
insertion/deletion schemes: conventional, CBMC, CFCMC and CB/CFCMC, Widom insertion and
thermodynamic integration.

This sub-package is self-contained: it does not use the other parts of molsim. The simulation
itself is written in C++ (cfcmc.h, cfcmc.cpp); this file defines the system and analyses the results.
The algorithms follow RASPA3.

Units: Angstrom, Kelvin (energies are U/kB), elementary charge; the fugacity is in Pa.
"""

import itertools
from dataclasses import dataclass

import numpy as np

from ._cfcmc import GrandCanonicalMC, scalingVDW, scalingCoulomb

__all__ = [
    "PseudoAtom",
    "Framework",
    "Molecule",
    "AdsorptionMonteCarlo",
    "CuBTC",
    "CO2",
    "GrandCanonicalMC",
    "pseudoAtomsCO2CuBTC",
    "scalingVDW",
    "scalingCoulomb",
    "simpson",
    "integrateDUdlambda",
]

boltzmannConstant = 1.380650324e-23  # J/K
molarGasConstant = 8.314464919  # J/(mol K)
avogadroConstant = 6.0221419947e23

# two-sided 95% critical values of the Student t-distribution, as a function of the degrees of freedom
_studentT = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}


@dataclass
class PseudoAtom:
    """An atom type: Lennard-Jones parameters (epsilon in K, sigma in Angstrom), charge (e) and mass (amu)."""

    name: str
    epsilon: float
    sigma: float
    charge: float
    mass: float


def _symmetryOperations(spaceGroup):
    """Rotation matrices and translations of the space group (only P1 and Fm-3m are available)."""
    if spaceGroup == "P1":
        return [(np.eye(3), np.zeros(3))]
    if spaceGroup == "Fm-3m":
        # the 48 operations of the point group m-3m (all permutations of x, y, z with all sign changes),
        # combined with the 4 translations of the face-centred lattice
        operations = []
        centerings = [(0, 0, 0), (0, 0.5, 0.5), (0.5, 0, 0.5), (0.5, 0.5, 0)]
        for permutation in itertools.permutations(range(3)):
            for signs in itertools.product((1, -1), repeat=3):
                rotation = np.zeros((3, 3))
                for row in range(3):
                    rotation[row, permutation[row]] = signs[row]
                for centering in centerings:
                    operations.append((rotation, np.array(centering)))
        return operations
    raise ValueError(f"Unknown space group {spaceGroup}: use 'P1' or 'Fm-3m'")


class Framework:
    """
    A rigid framework in an orthorhombic unit cell.

    Parameters:
    - name: name of the framework
    - boxLengths: lengths (a, b, c) of the unit cell in Angstrom
    - atoms: list of (pseudo-atom name, (x, y, z)) with fractional positions of the asymmetric unit
    - spaceGroup: 'P1' or 'Fm-3m'; the symmetry operations are used to generate all atoms of the unit cell
    """

    def __init__(self, name, boxLengths, atoms, spaceGroup="P1"):
        self.name = name
        self.boxLengths = np.array(boxLengths, dtype=float)
        operations = _symmetryOperations(spaceGroup)

        positions = []
        types = []
        for atomType, fractional in atoms:
            for rotation, translation in operations:
                position = (rotation @ np.array(fractional) + translation) % 1.0
                positions.append(position * self.boxLengths)
                types.append(atomType)
        # (an empty framework, atoms=[], gives an array of shape (0, 3))
        positions = np.array(positions, dtype=float).reshape(-1, 3)

        # remove the duplicates (atoms on symmetry elements are generated several times)
        keep = np.ones(len(positions), dtype=bool)
        for i in range(len(positions)):
            d = positions[i + 1 :] - positions[i]
            d -= self.boxLengths * np.rint(d / self.boxLengths)
            if np.any(np.sum(d * d, axis=1) < 0.1**2):
                keep[i] = False
        self.positions = positions[keep]
        self.types = [t for t, k in zip(types, keep) if k]

    @property
    def numberOfAtoms(self):
        return len(self.positions)

    def mass(self, pseudoAtoms):
        masses = {p.name: p.mass for p in pseudoAtoms}
        return sum(masses[t] for t in self.types)

    def netCharge(self, pseudoAtoms):
        charges = {p.name: p.charge for p in pseudoAtoms}
        return sum(charges[t] for t in self.types)


class Molecule:
    """A rigid molecule: list of (pseudo-atom name, (x, y, z)) with positions in Angstrom."""

    def __init__(self, name, atoms):
        self.name = name
        self.types = [atomType for atomType, _ in atoms]
        self.positions = np.array([position for _, position in atoms], dtype=float)


def pseudoAtomsCO2CuBTC():
    """Force field for CO2 in the metal-organic framework Cu-BTC."""
    return [
        PseudoAtom("Cu1", epsilon=2.5161, sigma=3.11369, charge=1.248, mass=63.5460),
        PseudoAtom("O1", epsilon=48.1581, sigma=3.03315, charge=-0.624, mass=15.9994),
        PseudoAtom("C1", epsilon=47.8562, sigma=3.47299, charge=0.494, mass=12.0107),
        PseudoAtom("C2", epsilon=47.8562, sigma=3.47299, charge=0.13, mass=12.0107),
        PseudoAtom("C3", epsilon=47.8562, sigma=3.47299, charge=-0.156, mass=12.0107),
        PseudoAtom("H1", epsilon=7.64893, sigma=2.84642, charge=0.156, mass=1.00794),
        PseudoAtom("C_co2", epsilon=29.933, sigma=2.745, charge=0.6512, mass=12.0),
        PseudoAtom("O_co2", epsilon=85.671, sigma=3.017, charge=-0.3256, mass=15.9994),
    ]


def CuBTC():
    """The metal-organic framework Cu-BTC (624 atoms in the cubic unit cell)."""
    return Framework(
        name="Cu-BTC",
        boxLengths=(26.343, 26.343, 26.343),
        spaceGroup="Fm-3m",
        atoms=[
            ("Cu1", (0.2853, 0.2853, 0.0)),
            ("O1", (0.3166, 0.2431, 0.9478)),
            ("C1", (0.2968, 0.2032, 0.9313)),
            ("C2", (0.322, 0.178, 0.887)),
            ("C3", (0.3655, 0.1994, 0.8655)),
            ("H1", (0.3802, 0.228, 0.8802)),
        ],
    )


def CO2():
    """Rigid, linear carbon dioxide."""
    return Molecule(
        name="CO2",
        atoms=[("O_co2", (0.0, 0.0, 1.149)), ("C_co2", (0.0, 0.0, 0.0)), ("O_co2", (0.0, 0.0, -1.149))],
    )


def _blockError(blockValues, overall):
    """
    95% confidence interval from block averages. With fewer than 2 blocks the error cannot be estimated: the result
    is then not-a-number (not zero, which would look like an exact result).
    """
    blockValues = np.asarray(blockValues, dtype=float)
    n = len(blockValues)
    if n < 2:
        return np.nan
    dof = n - 1
    standardDeviation = np.sqrt(np.sum((blockValues - overall) ** 2) / dof)
    if dof in _studentT:
        t = _studentT[dof]
    else:
        # more than 10 blocks: the 97.5% point of Student's t distribution (it approaches 1.96 only slowly:
        # 2.228 for 10 and 2.042 for 30 degrees of freedom)
        from scipy.stats import t as studentT

        t = float(studentT.ppf(0.975, dof))
    return t * standardDeviation / np.sqrt(n)


def simpson(values, spacing):
    """Composite Simpson rule (1/3 rule; 3/8 rule for the last three intervals if odd, trapezoidal if 1 interval)."""
    values = np.asarray(values, dtype=float)
    intervals = len(values) - 1
    if intervals < 1:
        return 0.0
    if intervals == 1:
        return 0.5 * spacing * (values[0] + values[1])
    if intervals % 2 == 0:
        return spacing / 3.0 * (values[0] + values[-1] + 4.0 * values[1:-1:2].sum() + 2.0 * values[2:-1:2].sum())
    first = values[:-3]
    result = 0.0
    if len(first) > 1:
        result = spacing / 3.0 * (first[0] + first[-1] + 4.0 * first[1:-1:2].sum() + 2.0 * first[2:-1:2].sum())
    return result + 3.0 * spacing / 8.0 * (values[-4] + 3.0 * values[-3] + 3.0 * values[-2] + values[-1])



def integrateDUdlambda(values, spacing):
    """
    Integral of <dU/dlambda> over lambda from 0 to 1 with the composite Simpson rule, split at lambda = 1/2.
    The van der Waals interactions are switched on for lambda < 1/2 and the charges for lambda > 1/2, so that the
    slope of <dU/dlambda> jumps at lambda = 1/2. Simpson's rule assumes a smooth (quadratic) function on every pair of
    intervals, so lambda = 1/2 has to be the end point of an application of the rule. Integrating both halves
    separately ensures this for every odd number of lambda values (from 5 values); for 1 (mod 4) values (e.g. 21 and 41) the result is
    the same as that of a single composite rule. With an even number of values lambda = 1/2 is not a grid point and the
    rule cannot be split there.
    """
    values = np.asarray(values, dtype=float)
    if len(values) >= 5 and len(values) % 2 == 1:
        middle = len(values) // 2
        return simpson(values[: middle + 1], spacing) + simpson(values[middle:], spacing)
    return simpson(values, spacing)

class AdsorptionMonteCarlo:
    """
    Monte Carlo simulation of adsorption in the grand-canonical ensemble.

    Parameters:
    - framework, molecule, pseudoAtoms: the system and the force field
    - temperature: temperature in K
    - fugacity: fugacity of the reservoir in Pa
    - swapProbability, swapCBMCProbability, swapCFCMCProbability, swapCBCFCMCProbability:
      relative probabilities of the four insertion/deletion schemes
    - translationProbability, rotationProbability, reinsertionProbability: relative probabilities of the other moves
    - widomProbability: relative probability of Widom test-particle insertions (only during production)
    - numberOfLambdaBins: number of lambda values of the fractional molecule (CFCMC)
    - numberOfBlocks: number of blocks used to compute the error bars
    - numberOfTrialDirections: number of trial positions/orientations in CBMC
    - cutOffVDW, cutOffCoulomb (in Angstrom), shifted: cutoffs, and whether the VDW potential is shifted to zero there
    - optimizeMCMovesEvery, rescaleWangLandauEvery: cycles between adjustments of the maximum changes, and between
      halvings of the Wang-Landau modification factor
    - seed: seed of the random-number generator (default 12). A simulation with the same settings and seed is
      reproducible: use different seeds for independent repeats.
    """

    def __init__(
        self,
        framework,
        molecule,
        pseudoAtoms,
        temperature,
        fugacity,
        translationProbability=0.5,
        rotationProbability=0.5,
        reinsertionProbability=0.5,
        swapProbability=0.0,
        swapCBMCProbability=0.0,
        swapCFCMCProbability=0.0,
        swapCBCFCMCProbability=0.0,
        widomProbability=0.0,
        cutOffVDW=12.0,
        cutOffCoulomb=12.0,
        shifted=True,
        numberOfLambdaBins=21,
        numberOfBlocks=5,
        numberOfTrialDirections=10,
        optimizeMCMovesEvery=2000,
        rescaleWangLandauEvery=2000,
        seed=12,
    ):
        self.framework = framework
        self.molecule = molecule
        self.pseudoAtoms = pseudoAtoms
        self.temperature = float(temperature)
        self.fugacity = float(fugacity)
        self.numberOfLambdaBins = numberOfLambdaBins
        self.numberOfBlocks = numberOfBlocks
        self.usesCBMC = swapCBMCProbability > 0.0
        self.usesCFCMC = swapCFCMCProbability > 0.0 or swapCBCFCMCProbability > 0.0
        self.usesWidom = widomProbability > 0.0

        index = {p.name: i for i, p in enumerate(pseudoAtoms)}
        self.frameworkMass = framework.mass(pseudoAtoms)
        self.moleculeMass = sum(pseudoAtoms[index[t]].mass for t in molecule.types)

        self.system = GrandCanonicalMC(
            boxLengths=list(framework.boxLengths),
            frameworkPositions=framework.positions.tolist(),
            frameworkTypes=[index[t] for t in framework.types],
            frameworkCharges=[pseudoAtoms[index[t]].charge for t in framework.types],
            epsilon=[p.epsilon for p in pseudoAtoms],
            sigma=[p.sigma for p in pseudoAtoms],
            moleculePositions=molecule.positions.tolist(),
            moleculeTypes=[index[t] for t in molecule.types],
            moleculeCharges=[pseudoAtoms[index[t]].charge for t in molecule.types],
            moleculeMasses=[pseudoAtoms[index[t]].mass for t in molecule.types],
            temperature=self.temperature,
            fugacity=self.fugacity,
            cutOffVDW=cutOffVDW,
            cutOffCoulomb=cutOffCoulomb,
            shifted=shifted,
            translationProbability=translationProbability,
            rotationProbability=rotationProbability,
            reinsertionProbability=reinsertionProbability,
            swapProbability=swapProbability,
            swapCBMCProbability=swapCBMCProbability,
            swapCFCMCProbability=swapCFCMCProbability,
            swapCBCFCMCProbability=swapCBCFCMCProbability,
            widomProbability=widomProbability,
            numberOfLambdaBins=numberOfLambdaBins,
            numberOfBlocks=numberOfBlocks,
            numberOfTrialDirections=numberOfTrialDirections,
            optimizeMCMovesEvery=optimizeMCMovesEvery,
            rescaleWangLandauEvery=rescaleWangLandauEvery,
            seed=seed,
        )

    # ------------------------------------------------------------------------------------------------------------
    # running
    # ------------------------------------------------------------------------------------------------------------

    def run(
        self,
        numberOfCycles,
        numberOfInitializationCycles=0,
        numberOfEquilibrationCycles=0,
        printEvery=100,
        progress=True,
    ):
        """
        Runs the simulation: initialization, equilibration (in which the lambda-bias is determined
        for CFCMC) and production (in which the averages are sampled).

        run() can be called only once per simulation: the block averages are defined by the number of production
        cycles, and the lambda-bias is fixed once the production has started. For a longer simulation, create a new
        AdsorptionMonteCarlo with more cycles.
        """
        for name, value in (
            ("numberOfCycles", numberOfCycles),
            ("numberOfInitializationCycles", numberOfInitializationCycles),
            ("numberOfEquilibrationCycles", numberOfEquilibrationCycles),
        ):
            if value < 0:
                raise ValueError(f"{name} cannot be negative.")
        # the cycles are run in chunks of printEvery cycles (a value below 1 would never finish)
        if printEvery < 1:
            raise ValueError("printEvery must be at least 1 (use progress=False to run without a progress bar).")
        if getattr(self, "_hasRun", False):
            raise RuntimeError(
                "AdsorptionMonteCarlo.run() can be called only once; create a new AdsorptionMonteCarlo for a new run."
            )
        self._hasRun = True
        stages = [
            ("Initialization", numberOfInitializationCycles, self.system.initialize),
            (" Equilibration", numberOfEquilibrationCycles, self.system.equilibrate),
            ("    Production", numberOfCycles, lambda n: self.system.production(n, numberOfCycles)),
        ]
        bar = None
        if progress:
            try:
                from tqdm import tqdm

                bar = tqdm(total=numberOfInitializationCycles + numberOfEquilibrationCycles + numberOfCycles)
            except ImportError:
                bar = None
        for name, cycles, function in stages:
            if bar is not None:
                bar.set_description(name.strip())
            done = 0
            while done < cycles:
                chunk = min(printEvery, cycles - done)
                function(chunk)
                done += chunk
                if bar is not None:
                    bar.update(chunk)
        if bar is not None:
            bar.close()
        # without production cycles the production is still started, so that the state is the same as after a
        # production run: the statistics are cleared and the bias factors are shifted to a minimum of zero
        if numberOfCycles == 0:
            self.system.production(0, 0)
        return self

    # ------------------------------------------------------------------------------------------------------------
    # loading
    # ------------------------------------------------------------------------------------------------------------

    @property
    def numberOfMolecules(self):
        """Current number of (integer) molecules."""
        return self.system.numberOfIntegerMolecules()

    def _filledBlocks(self):
        weights = np.array(self.system.blockWeight)
        return weights > 0.0

    @property
    def loadingBlocks(self):
        """Average number of molecules per unit cell in every block."""
        weights = np.array(self.system.blockWeight)
        loadings = np.array(self.system.blockWeightedLoading)
        filled = self._filledBlocks()
        return loadings[filled] / weights[filled]

    @property
    def loading(self):
        """
        Average number of (integer) molecules per unit cell. With a fractional molecule (CFCMC) this is the average over
        all values of lambda, reweighted with exp(-bias): the average in the (unbiased) expanded ensemble. It differs
        slightly from the grand-canonical average, because at lambda > 0 the fractional molecule, which is not counted,
        occupies space: when the fractional molecule is mostly (nearly) fully coupled, the difference is
        d ln<N>/d ln f - 1 molecules: 0 in the Henry regime and -1 towards saturation, but positive (and possibly more
        than one molecule) where the isotherm is steeper than linear (the steep part of an S-shaped isotherm, pore
        condensation). Here it is smaller than the error bars. The exact grand-canonical average is loadingLambdaZero, which has a larger statistical error.
        """
        weights = np.array(self.system.blockWeight)
        if weights.sum() == 0.0:
            return 0.0
        return np.sum(self.system.blockWeightedLoading) / weights.sum()

    @property
    def loadingLambdaZero(self):
        """
        Average number of molecules per unit cell in the samples with lambda = 0 (CFCMC only), where the fractional
        molecule does not interact: this is exactly the grand-canonical average.
        """
        if not self.usesCFCMC:
            return self.loading
        counts = np.array(self.system.blockLambdaHistogram)[:, 0]
        return np.sum(self.system.blockLambdaZeroLoading) / max(counts.sum(), 1.0)

    @property
    def loadingError(self):
        """95% confidence interval of the loading."""
        return _blockError(self.loadingBlocks, self.loading)

    def writeLoadings(self):
        lines = [f"The fugacity is: {self.fugacity} Pa", "", "Loadings", "=" * 67, "", f"Component 0 ({self.molecule.name})"]
        for i, value in enumerate(self.loadingBlocks):
            lines.append(f"  Block[{i:3d}]  {value:12.6e}")
        lines.append("  " + "-" * 65)
        # (without a framework the loading per mass of framework is undefined)
        toMolPerKg = 1000.0 / self.frameworkMass if self.frameworkMass > 0.0 else np.nan
        toMgPerG = self.moleculeMass * toMolPerKg
        lines.append(f"  Abs. loading average  {self.loading:12.6e} +/- {self.loadingError:12.6e} [molecules/cell]")
        lines.append(
            f"  Abs. loading average  {self.loading * toMolPerKg:12.6e} +/- {self.loadingError * toMolPerKg:12.6e} [mol/kg-framework]"
        )
        lines.append(
            f"  Abs. loading average  {self.loading * toMgPerG:12.6e} +/- {self.loadingError * toMgPerG:12.6e} [mg/g-framework]"
        )
        return "\n".join(lines)

    # ------------------------------------------------------------------------------------------------------------
    # move statistics
    # ------------------------------------------------------------------------------------------------------------

    _moveNames = [
        "Translation",
        "Rotation",
        "Reinsertion (CBMC)",
        "Swap insertion",
        "Swap deletion",
        "Swap (CBMC) insertion",
        "Swap (CBMC) deletion",
        "Swap (CFCMC) insertion",
        "Swap (CFCMC) deletion",
        "Swap (CFCMC) lambda change",
        "Widom",
    ]

    @property
    def moveStatistics(self):
        """Dictionary: name of the move -> (number of attempts, number of accepted moves)."""
        return {name: tuple(s) for name, s in zip(self._moveNames, self.system.moveStatistics())}

    def _acceptance(self, names):
        statistics = self.moveStatistics
        attempts = sum(statistics[n][0] for n in names)
        accepted = sum(statistics[n][1] for n in names)
        return accepted / attempts if attempts > 0 else 0.0

    @property
    def insertionAcceptance(self):
        """Fraction of accepted insertions (of the insertion scheme that is used)."""
        return self._acceptance(["Swap insertion", "Swap (CBMC) insertion", "Swap (CFCMC) insertion"])

    @property
    def deletionAcceptance(self):
        """Fraction of accepted deletions (of the insertion scheme that is used)."""
        return self._acceptance(["Swap deletion", "Swap (CBMC) deletion", "Swap (CFCMC) deletion"])

    def writeMCMoveStatistics(self):
        lines = ["Monte-Carlo moves statistics", "=" * 67, ""]
        for name, (attempts, accepted) in self.moveStatistics.items():
            if attempts > 0:
                if name == "Widom":
                    lines.append(
                        f"  {name:28s} attempts: {int(attempts):10d}  non-overlap: {int(accepted):7d}  ratio: {accepted / attempts:9.6f}"
                    )
                else:
                    lines.append(
                        f"  {name:28s} attempts: {int(attempts):10d}  accepted: {int(accepted):10d}  ratio: {accepted / attempts:9.6f}"
                    )
        lines.append("")
        lines.append(f"  Insertion acceptance: {self.insertionAcceptance:.6f}")
        lines.append(f"  Deletion acceptance:  {self.deletionAcceptance:.6f}")
        return "\n".join(lines)

    # ------------------------------------------------------------------------------------------------------------
    # lambda histogram, bias and thermodynamic integration (CFCMC)
    # ------------------------------------------------------------------------------------------------------------

    @property
    def lambdas(self):
        return np.linspace(0.0, 1.0, self.numberOfLambdaBins)

    @property
    def biasFactors(self):
        """Bias eta(lambda) of the fractional molecule (determined with the Wang-Landau method)."""
        return np.array(self.system.biasFactors)

    @property
    def lambdaHistogram(self):
        """Histogram of the visited lambda values, normalized such that a flat histogram is 1 everywhere."""
        counts = np.sum(self.system.blockLambdaHistogram, axis=0)
        return counts / max(counts.sum(), 1.0) * self.numberOfLambdaBins

    @property
    def dUdlambda(self):
        """Average of dU/dlambda [K] for every lambda value."""
        counts = np.sum(self.system.blockLambdaHistogram, axis=0)
        sums = np.sum(self.system.blockDUdlambdaSum, axis=0)
        return np.divide(sums, counts, out=np.zeros_like(sums), where=counts > 0)

    # ------------------------------------------------------------------------------------------------------------
    # chemical potentials
    # ------------------------------------------------------------------------------------------------------------

    def _toFugacity(self, excess, density):
        """Fugacity [Pa] from the excess chemical potential [K] and the density [molecules/A^3]."""
        return density * np.exp(excess / self.temperature) * boltzmannConstant * self.temperature * 1.0e30

    def _result(self, excess, density, blockExcess, blockDensity, complete=True):
        """
        Collects the chemical potential (ideal-gas part kT ln(rho), excess part) and the fugacity with errors.
        complete is False if a block with samples could not be used (for example no successful Widom insertion in
        that block): the remaining blocks are then a biased selection, and the errors are reported as not-a-number.
        """
        T = self.temperature
        toKJ = molarGasConstant / 1000.0
        blockExcess = np.asarray(blockExcess, dtype=float)
        blockDensity = np.asarray(blockDensity, dtype=float)
        ideal = T * np.log(density) if density > 0 else -np.inf
        fugacity = self._toFugacity(excess, density)
        blockFugacity = self._toFugacity(blockExcess, blockDensity)
        excessError = _blockError(blockExcess, excess) if complete else np.nan
        # if no molecule was sampled at all (a very low loading) the fugacity is zero in every block: the density is
        # not converged, and the spread of the blocks (zero) is not a meaningful error
        fugacityError = _blockError(blockFugacity, fugacity) if complete and density > 0 else np.nan
        return {
            "excess [K]": excess,
            "excess error [K]": excessError,
            "excess [kJ/mol]": excess * toKJ,
            "ideal gas [kJ/mol]": ideal * toKJ,
            "total [kJ/mol]": (excess + ideal) * toKJ,
            "fugacity [Pa]": fugacity,
            "fugacity error [Pa]": fugacityError,
            "imposed fugacity [Pa]": self.fugacity,
        }

    def chemicalPotentialWidom(self):
        """Chemical potential from Widom test-particle insertions: mu_ex = -kT ln <W>."""
        weights = np.array(self.system.blockWidomWeight)
        rosenbluth = np.array(self.system.blockWidomRosenbluth)
        densities = np.array(self.system.blockWidomDensity)
        filled = (weights > 0.0) & (rosenbluth > 0.0)
        if weights.sum() == 0.0 or rosenbluth.sum() == 0.0:
            raise RuntimeError("No (successful) Widom insertions: use widomProbability > 0")
        T = self.temperature
        excess = -T * np.log(rosenbluth.sum() / weights.sum())
        density = densities.sum() / weights.sum()
        blockExcess = -T * np.log(rosenbluth[filled] / weights[filled])
        blockDensity = densities[filled] / weights[filled]
        # a block with insertions but without a successful one (mu_ex = infinity in that block): the estimate is
        # not converged, and no error can be given
        complete = not np.any((weights > 0.0) & (rosenbluth == 0.0))
        return self._result(excess, density, blockExcess, blockDensity, complete)

    def _densities(self):
        """
        Number of samples at lambda = 0 and the sum of the densities in these samples, for every block.
        At lambda = 0 the fractional molecule does not interact, so that the integer molecules sample the grand-canonical
        ensemble exactly; this is the density that belongs to p(lambda=1)/p(lambda=0) and to thermodynamic integration:
        <N>_{lambda=0} = beta f V p(lambda=1)/p(lambda=0). The reweighted average over all lambda (the property
        loading) is slightly different, because at lambda > 0 the fractional molecule occupies space.
        """
        counts = np.array(self.system.blockLambdaHistogram)[:, 0]
        loadings = np.array(self.system.blockLambdaZeroLoading)
        return counts, loadings / self.system.volume

    def chemicalPotentialCFCMC(self):
        """
        Chemical potential from the lambda-histogram of the fractional molecule:
        mu_ex = -kT ln [p(lambda=1) / p(lambda=0)], corrected for the bias.
        """
        if not self.usesCFCMC:
            raise RuntimeError("The lambda-histogram is only available for CFCMC or CB/CFCMC")
        T = self.temperature
        histogram = np.array(self.system.blockLambdaHistogram)
        bias = self.biasFactors
        weights, densities = self._densities()
        total = histogram.sum(axis=0)
        if total[0] == 0 or total[-1] == 0:
            raise RuntimeError("lambda = 0 and lambda = 1 have not both been sampled")
        biasTerm = T * (bias[-1] - bias[0])
        excess = -T * np.log(total[-1] / total[0]) + biasTerm
        # the density of the grand-canonical ensemble: the average at lambda = 0
        density = densities.sum() / weights.sum()
        filled = (histogram[:, 0] > 0) & (histogram[:, -1] > 0)
        blockExcess = -T * np.log(histogram[filled, -1] / histogram[filled, 0]) + biasTerm
        blockDensity = densities[filled] / weights[filled]
        # a block with samples in which lambda = 0 or lambda = 1 was not visited cannot be used: no error is given
        complete = not np.any((histogram.sum(axis=1) > 0) & ~filled)
        return self._result(excess, density, blockExcess, blockDensity, complete)

    def chemicalPotentialThermodynamicIntegration(self):
        """Chemical potential from thermodynamic integration: mu_ex = integral of <dU/dlambda> from 0 to 1."""
        if not self.usesCFCMC:
            raise RuntimeError("Thermodynamic integration is only available for CFCMC or CB/CFCMC")
        histogram = np.array(self.system.blockLambdaHistogram)
        sums = np.array(self.system.blockDUdlambdaSum)
        weights, densities = self._densities()
        spacing = 1.0 / (self.numberOfLambdaBins - 1)
        if np.any(histogram.sum(axis=0) == 0):
            raise RuntimeError("Not all lambda values have been sampled")
        excess = integrateDUdlambda(self.dUdlambda, spacing)
        # the density of the grand-canonical ensemble: the average at lambda = 0
        density = densities.sum() / weights.sum()
        filled = np.all(histogram > 0, axis=1)
        blockExcess = [integrateDUdlambda(sums[b] / histogram[b], spacing) for b in np.where(filled)[0]]
        blockDensity = densities[filled] / weights[filled]
        # a block with samples in which not all values of lambda were visited cannot be used: no error is given
        complete = not np.any((histogram.sum(axis=1) > 0) & ~filled)
        return self._result(excess, density, blockExcess, blockDensity, complete)

    def writeChemicalPotentials(self):
        lines = ["Chemical potentials", "=" * 67, ""]
        methods = []
        if self.usesWidom:
            methods.append(("Widom insertion", self.chemicalPotentialWidom))
        if self.usesCFCMC:
            methods.append(("Lambda histogram (CFCMC)", self.chemicalPotentialCFCMC))
            methods.append(("Thermodynamic integration", self.chemicalPotentialThermodynamicIntegration))
        for name, method in methods:
            try:
                result = method()
            except RuntimeError as error:
                lines += [name, f"  not available: {error}", ""]
                continue
            lines.append(name)
            lines.append(f"  excess chemical potential:    {result['excess [kJ/mol]']:12.6f} [kJ/mol]")
            lines.append(f"  ideal-gas chemical potential: {result['ideal gas [kJ/mol]']:12.6f} [kJ/mol]")
            lines.append(f"  total chemical potential:     {result['total [kJ/mol]']:12.6f} [kJ/mol]")
            lines.append(f"  measured fugacity:            {result['fugacity [Pa]']:12.6e} +/- {result['fugacity error [Pa]']:12.6e} [Pa]")
            lines.append(f"  imposed fugacity:             {self.fugacity:12.6e} [Pa]")
            lines.append("")
        return "\n".join(lines)
