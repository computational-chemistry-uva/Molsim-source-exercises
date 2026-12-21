#include "cfcmc.h"

#include <algorithm>
#include <limits>
#include <numbers>
#include <stdexcept>

namespace cfcmc
{
// conversion factors (energies are in Kelvin)
static constexpr double coulombicConversionFactor = 167101.08000665612;  // e^2 / (4 pi eps0 Angstrom kB) [K]
static constexpr double boltzmannConstant = 1.380650324e-23;             // [J/K]
static constexpr double overlapCriteria = 1.202724284692786e6;           // [K]
static constexpr double chargeOnlyHardCoreSquared = 1.0;                 // hard core of charge-only pairs [A^2]
static constexpr double ewaldChargeOffset = 0.01;                        // soft-core offset of scaled charges [A]
static constexpr double ewaldPrecision = 1.0e-6;

GrandCanonicalMC::GrandCanonicalMC(std::array<double, 3> boxLengths,
                                   std::vector<std::array<double, 3>> frameworkPositions_,
                                   std::vector<int> frameworkTypes_, std::vector<double> frameworkCharges_,
                                   std::vector<double> epsilon, std::vector<double> sigma,
                                   std::vector<std::array<double, 3>> moleculePositions_,
                                   std::vector<int> moleculeTypes_, std::vector<double> moleculeCharges_,
                                   std::vector<double> moleculeMasses_, double temperature, double fugacity,
                                   double cutOffVDW, double cutOffCoulomb, bool shifted,
                                   double translationProbability, double rotationProbability,
                                   double reinsertionProbability, double swapProbability, double swapCBMCProbability,
                                   double swapCFCMCProbability, double swapCBCFCMCProbability, double widomProbability,
                                   int numberOfLambdaBins, int numberOfBlocks, int numberOfTrialDirections,
                                   int optimizeMCMovesEvery, int rescaleWangLandauEvery, int seed)
    : box(boxLengths),
      volume(boxLengths[0] * boxLengths[1] * boxLengths[2]),
      temperature(temperature),
      beta(1.0 / temperature),
      fugacity(fugacity),
      numberOfLambdaBins(numberOfLambdaBins),
      numberOfBlocks(numberOfBlocks),
      numberOfTrialDirections(numberOfTrialDirections),
      frameworkTypes(frameworkTypes_),
      frameworkCharges(frameworkCharges_),
      numberOfTypes(epsilon.size()),
      cutOffVDWSquared(cutOffVDW * cutOffVDW),
      cutOffCoulombSquared(cutOffCoulomb * cutOffCoulomb),
      moleculeTypes(moleculeTypes_),
      moleculeCharges(moleculeCharges_),
      moleculeMasses(moleculeMasses_),
      numberOfAtoms(moleculePositions_.size()),
      generator(static_cast<std::uint64_t>(seed)),
      optimizeMCMovesEvery(optimizeMCMovesEvery),
      rescaleWangLandauEvery(rescaleWangLandauEvery)
{
  if (numberOfLambdaBins < 2) throw std::runtime_error("numberOfLambdaBins must be at least 2.");
  if (numberOfBlocks < 1) throw std::runtime_error("numberOfBlocks must be at least 1.");
  if (numberOfTrialDirections < 1) throw std::runtime_error("numberOfTrialDirections must be at least 1.");
  if (moleculePositions_.empty()) throw std::runtime_error("moleculePositions must not be empty.");
  // (written as !(x > 0.0) and with std::isfinite, so that a nan or an infinite value is also rejected)
  if (!(temperature > 0.0) || !std::isfinite(temperature))
    throw std::runtime_error("temperature must be positive (and finite).");
  // the acceptance rule of the deletion divides by beta f V
  if (!(fugacity > 0.0) || !std::isfinite(fugacity))
    throw std::runtime_error("fugacity must be positive (and finite).");
  if (optimizeMCMovesEvery < 1) throw std::runtime_error("optimizeMCMovesEvery must be at least 1.");
  if (rescaleWangLandauEvery < 1) throw std::runtime_error("rescaleWangLandauEvery must be at least 1.");

  // consistency of the force field, the framework and the molecule (std::invalid_argument: ValueError in Python)
  for (std::size_t d = 0; d < 3; ++d)
    if (!(box[d] > 0.0) || !std::isfinite(box[d])) throw std::invalid_argument("boxLengths must be positive.");
  if (!(cutOffVDW > 0.0) || !(cutOffCoulomb > 0.0) || !std::isfinite(cutOffVDW) || !std::isfinite(cutOffCoulomb))
    throw std::invalid_argument("The cutoffs must be positive (and finite).");
  if (epsilon.empty() || sigma.size() != epsilon.size())
    throw std::invalid_argument("epsilon and sigma must have the same (non-zero) length: one value per atom type.");
  if (frameworkTypes_.size() != frameworkPositions_.size() || frameworkCharges_.size() != frameworkPositions_.size())
    throw std::invalid_argument("frameworkTypes and frameworkCharges must have one value per framework position.");
  if (moleculeTypes_.size() != moleculePositions_.size() || moleculeCharges_.size() != moleculePositions_.size() ||
      moleculeMasses_.size() != moleculePositions_.size())
    throw std::invalid_argument("moleculeTypes, moleculeCharges and moleculeMasses must have one value per atom.");
  // a negative epsilon would give sqrt(negative) = nan in the mixing rule (or, for two negative values, silently a
  // positive well depth); epsilon = sigma = 0 is allowed (a site with only a charge)
  for (std::size_t i = 0; i < epsilon.size(); ++i)
    if (!(epsilon[i] >= 0.0) || !std::isfinite(epsilon[i]) || !(sigma[i] >= 0.0) || !std::isfinite(sigma[i]))
      throw std::invalid_argument("epsilon and sigma must be finite and not negative.");
  // the soft-core potential divides by sigma^2
  for (std::size_t i = 0; i < epsilon.size(); ++i)
    if (epsilon[i] > 0.0 && !(sigma[i] > 0.0))
      throw std::invalid_argument("sigma must be positive for an atom type with epsilon > 0.");
  for (int t : frameworkTypes_)
    if (t < 0 || static_cast<std::size_t>(t) >= epsilon.size())
      throw std::invalid_argument("frameworkTypes must be indices into epsilon and sigma.");
  for (int t : moleculeTypes_)
    if (t < 0 || static_cast<std::size_t>(t) >= epsilon.size())
      throw std::invalid_argument("moleculeTypes must be indices into epsilon and sigma.");
  // The first atom is the first bead of the configurational-bias growth and is placed on its own: without a
  // Lennard-Jones repulsion a charge would be drawn onto the charges of opposite sign (the Boltzmann factor
  // diverges there), after which the rest of the molecule can not be placed.
  if (epsilon[static_cast<std::size_t>(moleculeTypes_[0])] == 0.0 && moleculeCharges_[0] != 0.0)
    throw std::invalid_argument(
        "The first atom of the molecule is a site with only a charge (epsilon = 0): reorder the atoms of the "
        "molecule so that the first atom has a Lennard-Jones interaction.");
  // (a nan or an infinite coordinate, charge or mass would silently give nan energies)
  for (const auto &p : frameworkPositions_)
    if (!std::isfinite(p[0]) || !std::isfinite(p[1]) || !std::isfinite(p[2]))
      throw std::invalid_argument("frameworkPositions must be finite.");
  for (const auto &p : moleculePositions_)
    if (!std::isfinite(p[0]) || !std::isfinite(p[1]) || !std::isfinite(p[2]))
      throw std::invalid_argument("moleculePositions must be finite.");
  for (double q : frameworkCharges_)
    if (!std::isfinite(q)) throw std::invalid_argument("frameworkCharges must be finite.");
  for (double q : moleculeCharges_)
    if (!std::isfinite(q)) throw std::invalid_argument("moleculeCharges must be finite.");
  double totalMass = 0.0;
  for (double m : moleculeMasses_)
  {
    if (!(m >= 0.0) || !std::isfinite(m)) throw std::invalid_argument("moleculeMasses must be finite and not negative.");
    totalMass += m;
  }
  if (!(totalMass > 0.0)) throw std::invalid_argument("The total mass of the molecule must be positive.");

  if (cutOffVDW > 0.5 * std::min({box[0], box[1], box[2]}) || cutOffCoulomb > 0.5 * std::min({box[0], box[1], box[2]}))
  {
    throw std::runtime_error("The cutoff must be smaller than half the box length.");
  }

  // beta f V: the fugacity is given in Pa, the volume in A^3
  betaFugacityVolume = fugacity * volume * 1.0e-30 / (boltzmannConstant * temperature);
  // (the acceptance rules multiply with and divide by beta f V: an underflow to zero or an overflow gives nan)
  if (!std::isnormal(betaFugacityVolume))
    throw std::invalid_argument("The fugacity is out of range: beta f V underflows or overflows.");

  for (const auto &p : frameworkPositions_) frameworkPositions.emplace_back(p[0], p[1], p[2]);

  // Lorentz-Berthelot mixing rules; the potential is shifted to zero at the cutoff
  pairEpsilon4.resize(numberOfTypes * numberOfTypes);
  pairSigma2.resize(numberOfTypes * numberOfTypes);
  pairShift.resize(numberOfTypes * numberOfTypes);
  for (std::size_t i = 0; i < numberOfTypes; ++i)
  {
    for (std::size_t j = 0; j < numberOfTypes; ++j)
    {
      double eps = std::sqrt(epsilon[i] * epsilon[j]);
      double sig = 0.5 * (sigma[i] + sigma[j]);
      double sr6 = std::pow(sig / cutOffVDW, 6);
      pairEpsilon4[i * numberOfTypes + j] = 4.0 * eps;
      pairSigma2[i * numberOfTypes + j] = sig * sig;
      pairShift[i * numberOfTypes + j] = shifted ? 4.0 * eps * (sr6 * sr6 - sr6) : 0.0;
    }
  }

  // molecule: positions relative to the centre of mass
  std::vector<Vec3> positions;
  for (const auto &p : moleculePositions_) positions.emplace_back(p[0], p[1], p[2]);
  Vec3 com = centerOfMass(positions);
  for (const auto &p : positions) bodyPositions.push_back(p - com);

  // cumulative move probabilities
  std::array<double, 8> probabilities{translationProbability, rotationProbability,  reinsertionProbability,
                                      swapProbability,        swapCBMCProbability,  swapCFCMCProbability,
                                      swapCBCFCMCProbability, widomProbability};
  double sum = 0.0;
  std::size_t lastNonZero = 0;
  for (std::size_t i = 0; i < probabilities.size(); ++i)
  {
    // (a nan would otherwise pass all checks and silently turn every move into a translation)
    if (!(probabilities[i] >= 0.0) || !std::isfinite(probabilities[i]))
      throw std::runtime_error("Move probabilities must be non-negative (and finite).");
    if (probabilities[i] > 0.0) lastNonZero = i;
    sum += probabilities[i];
  }
  if (!(sum > 0.0) || !std::isfinite(sum))
    throw std::runtime_error("At least one move probability must be larger than zero.");
  double cumulative = 0.0;
  for (std::size_t i = 0; i < probabilities.size(); ++i)
  {
    cumulative += probabilities[i] / sum;
    cumulativeProbabilities[i] = (i >= lastNonZero) ? 1.0 : cumulative;
  }

  // Ewald summation: alpha and the wave vectors follow from the precision and the cutoff
  // (the estimate of alpha takes the logarithm of ewaldPrecision * cutOffCoulomb, which has to be smaller than one)
  if (!(ewaldPrecision * cutOffCoulomb < 1.0))
    throw std::invalid_argument("cutOffCoulomb is too large for the precision of the Ewald summation.");
  // (for a cutoff much smaller than an atom the estimates below break down: the arguments of the other two
  // logarithms become larger than one, and close to that point no wave vector is left)
  if (!(cutOffCoulomb >= 1.0)) throw std::invalid_argument("cutOffCoulomb must be at least 1 Angstrom.");
  double tol = std::sqrt(-std::log(ewaldPrecision * cutOffCoulomb));
  if (!(ewaldPrecision * cutOffCoulomb * tol < 1.0))
    throw std::invalid_argument("cutOffCoulomb is out of range for the precision of the Ewald summation.");
  ewaldAlpha = std::sqrt(-std::log(ewaldPrecision * cutOffCoulomb * tol)) / cutOffCoulomb;
  if (!(ewaldPrecision * cutOffCoulomb * (2.0 * tol * ewaldAlpha) * (2.0 * tol * ewaldAlpha) < 1.0))
    throw std::invalid_argument("cutOffCoulomb is out of range for the precision of the Ewald summation.");
  double tol1 = std::sqrt(-std::log(ewaldPrecision * cutOffCoulomb * (2.0 * tol * ewaldAlpha) * (2.0 * tol * ewaldAlpha)));
  double reach = ewaldAlpha * tol1 / std::numbers::pi;
  // (a box that is very large compared to the cutoff needs a huge number of wave vectors: refuse it instead of
  // running out of memory)
  for (std::size_t i = 0; i < 3; ++i)
    if (!(box[i] * reach < 64.0))
      throw std::invalid_argument(
          "The box is too large compared to cutOffCoulomb: the Ewald summation would need more than 64 wave "
          "vectors in a direction. Use a larger cutOffCoulomb.");
  for (std::size_t i = 0; i < 3; ++i) kmax[i] = std::max(1, static_cast<int>(std::floor(box[i] * reach)));
  numberOfWaveVectors = kmax;
  double reciprocalCutOffSquared = 4.0 * ewaldAlpha * ewaldAlpha * tol1 * tol1;
  double prefactor = coulombicConversionFactor * 2.0 * std::numbers::pi / volume;
  for (int kx = 0; kx <= kmax[0]; ++kx)
  {
    for (int ky = -kmax[1]; ky <= kmax[1]; ++ky)
    {
      for (int kz = -kmax[2]; kz <= kmax[2]; ++kz)
      {
        if (kx == 0 && ky == 0 && kz == 0) continue;
        double rkx = 2.0 * std::numbers::pi * kx / box[0];
        double rky = 2.0 * std::numbers::pi * ky / box[1];
        double rkz = 2.0 * std::numbers::pi * kz / box[2];
        double rksq = rkx * rkx + rky * rky + rkz * rkz;
        if (rksq >= reciprocalCutOffSquared) continue;
        double factor = (kx == 0 ? 1.0 : 2.0) * prefactor * std::exp(-0.25 * rksq / (ewaldAlpha * ewaldAlpha)) / rksq;
        waveVectors.push_back({kx, ky, kz, factor});
      }
    }
  }

  // table of erfc(alpha r)/r as a function of r^2 (with its derivative), for fully interacting pairs
  coulombTableSpacing = cutOffCoulombSquared / static_cast<double>(coulombTableSize);
  // The table starts at r = 0, where erfc(alpha r)/r diverges: the first intervals can not be interpolated. The
  // table is used from interval 16 on (relative error below 1e-6) and for r > 1 A; closer pairs are computed.
  // (for a cutoff up to 16 A this is r > 1 A; without the lower bound a cutoff above 64 A would use interval 0)
  coulombTableMinimum = std::max(1.0, 16.0 * coulombTableSpacing);
  coulombTable.resize(2 * (coulombTableSize + 2));
  for (std::size_t i = 0; i < coulombTableSize + 2; ++i)
  {
    double rr = std::max(static_cast<double>(i) * coulombTableSpacing, 1.0e-10);
    double r = std::sqrt(rr);
    double value = std::erfc(ewaldAlpha * r) / r;
    double dValuedR = -(value / r + 2.0 * ewaldAlpha * std::numbers::inv_sqrtpi * std::exp(-ewaldAlpha * ewaldAlpha * rr) / r);
    coulombTable[2 * i] = value;
    coulombTable[2 * i + 1] = dValuedR / (2.0 * r) * coulombTableSpacing;  // derivative with respect to the table index
  }

  // lambda bias and samples
  hasFractional = (swapCFCMCProbability > 0.0 || swapCBCFCMCProbability > 0.0);
  biasFactors.assign(numberOfLambdaBins, 0.0);
  blockWeight.assign(numberOfBlocks, 0.0);
  blockWeightedLoading.assign(numberOfBlocks, 0.0);
  blockLambdaHistogram.assign(numberOfBlocks, std::vector<double>(numberOfLambdaBins, 0.0));
  blockDUdlambdaSum.assign(numberOfBlocks, std::vector<double>(numberOfLambdaBins, 0.0));
  blockLambdaZeroLoading.assign(numberOfBlocks, 0.0);
  blockWidomWeight.assign(numberOfBlocks, 0.0);
  blockWidomRosenbluth.assign(numberOfBlocks, 0.0);
  blockWidomDensity.assign(numberOfBlocks, 0.0);

  // the fractional molecule starts at lambda = 0 (no interactions) at a random position
  if (hasFractional)
  {
    Molecule fractional;
    fractional.positions = randomMolecule();
    fractional.scalingVDW = 0.0;
    fractional.scalingCoulomb = 0.0;
    molecules.push_back(fractional);
    currentLambdaBin = 0;
  }

  recomputeStructureFactors();
  runningEnergy = totalEnergy();
}

// ---------------------------------------------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------------------------------------------

Vec3 GrandCanonicalMC::centerOfMass(const std::vector<Vec3> &positions) const
{
  Vec3 com;
  double mass = 0.0;
  for (std::size_t i = 0; i < positions.size(); ++i)
  {
    com = com + positions[i] * moleculeMasses[i];
    mass += moleculeMasses[i];
  }
  return com * (1.0 / mass);
}

Mat3 GrandCanonicalMC::randomRotationMatrix()
{
  // uniformly distributed random unit quaternion
  double s = uniform();
  double sigma1 = std::sqrt(1.0 - s);
  double sigma2 = std::sqrt(s);
  double theta1 = 2.0 * std::numbers::pi * uniform();
  double theta2 = 2.0 * std::numbers::pi * uniform();
  double w = sigma2 * std::cos(theta2), x = sigma1 * std::sin(theta1), y = sigma1 * std::cos(theta1),
         z = sigma2 * std::sin(theta2);
  Mat3 r;
  r.m[0][0] = 1.0 - 2.0 * (y * y + z * z);
  r.m[0][1] = 2.0 * (x * y - w * z);
  r.m[0][2] = 2.0 * (x * z + w * y);
  r.m[1][0] = 2.0 * (x * y + w * z);
  r.m[1][1] = 1.0 - 2.0 * (x * x + z * z);
  r.m[1][2] = 2.0 * (y * z - w * x);
  r.m[2][0] = 2.0 * (x * z - w * y);
  r.m[2][1] = 2.0 * (y * z + w * x);
  r.m[2][2] = 1.0 - 2.0 * (x * x + y * y);
  return r;
}

std::vector<Vec3> GrandCanonicalMC::randomMolecule()
{
  // random position of the centre of mass and random orientation
  Mat3 rotation = randomRotationMatrix();
  Vec3 com = randomPosition();
  std::vector<Vec3> positions(numberOfAtoms);
  for (std::size_t i = 0; i < numberOfAtoms; ++i) positions[i] = com + rotation * bodyPositions[i];
  return positions;
}

std::vector<std::vector<std::array<double, 3>>> GrandCanonicalMC::getMoleculePositions() const
{
  // the integer molecules only (the fractional molecule, stored first, is skipped): the counterpart of
  // setMoleculePositions, such that setMoleculePositions(getMoleculePositions()) leaves the system unchanged
  std::vector<std::vector<std::array<double, 3>>> result;
  for (std::size_t i = (hasFractional ? 1 : 0); i < molecules.size(); ++i)
  {
    const Molecule &molecule = molecules[i];
    std::vector<std::array<double, 3>> atoms;
    for (const Vec3 &p : molecule.positions) atoms.push_back({p.x, p.y, p.z});
    result.push_back(atoms);
  }
  return result;
}

void GrandCanonicalMC::setMoleculePositions(const std::vector<std::vector<std::array<double, 3>>> &positions)
{
  // replaces all integer molecules (a fractional molecule is kept)
  for (const auto &atoms : positions)
  {
    if (atoms.size() != numberOfAtoms) throw std::runtime_error("Every molecule must have the same number of atoms as the model.");
    for (const auto &p : atoms)
      if (!std::isfinite(p[0]) || !std::isfinite(p[1]) || !std::isfinite(p[2]))
        throw std::invalid_argument("The positions must be finite.");
  }
  // The molecules are rigid and are stored as a whole (not wrapped atom by atom into the box): the rotation and the
  // Ewald self-exclusion use the distances within a molecule without periodic boundary conditions. Coordinates
  // that were wrapped into the box atom by atom (as in many trajectory files) are therefore first made whole
  // again: every atom is placed at the periodic image closest to the first atom (for a whole molecule this
  // changes nothing). After that the geometry has to be that of the model.
  std::vector<std::vector<Vec3>> wholeMolecules;
  for (const auto &atoms : positions)
  {
    std::vector<Vec3> whole;
    for (const auto &p : atoms)
    {
      Vec3 q(p[0], p[1], p[2]);
      q.x -= box[0] * std::rint((q.x - atoms[0][0]) / box[0]);
      q.y -= box[1] * std::rint((q.y - atoms[0][1]) / box[1]);
      q.z -= box[2] * std::rint((q.z - atoms[0][2]) / box[2]);
      whole.push_back(q);
    }
    for (std::size_t a = 0; a < numberOfAtoms; ++a)
    {
      for (std::size_t b = a + 1; b < numberOfAtoms; ++b)
      {
        Vec3 d = whole[a] - whole[b];
        Vec3 e = bodyPositions[a] - bodyPositions[b];
        double distance = std::sqrt(d.x * d.x + d.y * d.y + d.z * d.z);
        double reference = std::sqrt(e.x * e.x + e.y * e.y + e.z * e.z);
        if (!(std::abs(distance - reference) < 1.0e-3))
          throw std::invalid_argument(
              "The positions do not have the (rigid) geometry of the molecule: the distances between the atoms "
              "of a molecule must be those of moleculePositions.");
      }
    }
    wholeMolecules.push_back(whole);
  }
  if (hasFractional)
    molecules.resize(1);
  else
    molecules.clear();
  for (const auto &whole : wholeMolecules)
  {
    Molecule molecule;
    molecule.positions = whole;
    molecules.push_back(molecule);
  }
  recomputeStructureFactors();
  runningEnergy = totalEnergy();
}

std::vector<std::array<double, 2>> GrandCanonicalMC::moveStatistics() const
{
  std::vector<std::array<double, 2>> result;
  for (const MoveStatistics *s :
       {&statisticsTranslation, &statisticsRotation, &statisticsReinsertion, &statisticsSwapInsertion,
        &statisticsSwapDeletion, &statisticsSwapCBMCInsertion, &statisticsSwapCBMCDeletion, &statisticsCFCMCInsertion,
        &statisticsCFCMCDeletion, &statisticsCFCMCLambda, &statisticsWidom})
  {
    result.push_back({s->attempts, s->accepted});
  }
  return result;
}

void GrandCanonicalMC::clearStatistics()
{
  for (MoveStatistics *s :
       {&statisticsTranslation, &statisticsRotation, &statisticsReinsertion, &statisticsSwapInsertion,
        &statisticsSwapDeletion, &statisticsSwapCBMCInsertion, &statisticsSwapCBMCDeletion, &statisticsCFCMCInsertion,
        &statisticsCFCMCDeletion, &statisticsCFCMCLambda, &statisticsWidom})
  {
    *s = MoveStatistics();
  }
}

// ---------------------------------------------------------------------------------------------------------------
// pair interactions
// ---------------------------------------------------------------------------------------------------------------

// Lennard-Jones interaction scaled with 'scaling'. For scaling < 1 a soft-core potential is used.
// Returns the energy; 'derivative' is the derivative of the energy with respect to the scaling.
static inline double potentialVDW(double rr, double epsilon4, double sigma2, double shift, double scaling,
                                  double &derivative)
{
  // no Lennard-Jones interaction (e.g. a site with only a charge, epsilon = sigma = 0): the soft-core form below
  // would divide by sigma^2 = 0
  if (epsilon4 == 0.0)
  {
    derivative = 0.0;
    return 0.0;
  }
  if (scaling == 1.0)
  {
    double invRR = sigma2 / std::max(rr, 1.0e-20);
    double rri3 = invRR * invRR * invRR;
    double term = epsilon4 * (rri3 * (rri3 - 1.0)) - shift;
    derivative = term;
    return term;
  }
  double temp = rr / sigma2;
  double temp3 = temp * temp * temp;
  double inverseScaling = 1.0 - scaling;
  double rri3 = 1.0 / (temp3 + 0.5 * inverseScaling * inverseScaling);
  double rri6 = rri3 * rri3;
  double term = epsilon4 * (rri3 * (rri3 - 1.0)) - shift;
  derivative = term + epsilon4 * scaling * inverseScaling * (2.0 * rri6 * rri3 - rri6);
  return scaling * term;
}

// real-space part of the Ewald summation, for charges scaled with 'scaling' (qq includes the conversion factor)
static inline double potentialCoulomb(double r, double qq, double alpha, double scaling, double &derivative)
{
  double s = r + ewaldChargeOffset * (1.0 - scaling);
  double inverseS = 1.0 / s;
  double erfcTerm = std::erfc(alpha * s);
  double gaussian = std::exp(-alpha * alpha * s * s) * std::numbers::inv_sqrtpi;
  double phi = erfcTerm * inverseS;
  double phiPrime = -(erfcTerm * inverseS * inverseS + 2.0 * alpha * gaussian * inverseS);
  derivative = qq * (phi - scaling * ewaldChargeOffset * phiPrime);
  return scaling * qq * phi;
}

ExternalEnergy GrandCanonicalMC::externalEnergy(const Vec3 *positions, const int *types, const double *charges,
                                                std::size_t n, double sVDW, double sCoulomb, int skipMolecule,
                                                int skipSecondMolecule) const
{
  ExternalEnergy energy;
  if (sVDW == 0.0 && sCoulomb == 0.0) return energy;

  const double inverseBox[3] = {1.0 / box[0], 1.0 / box[1], 1.0 / box[2]};

  for (std::size_t a = 0; a < n; ++a)
  {
    const Vec3 &posA = positions[a];
    const std::size_t typeOffset = static_cast<std::size_t>(types[a]) * numberOfTypes;
    const double chargeA = coulombicConversionFactor * charges[a];

    // interaction with the framework
    for (std::size_t b = 0; b < frameworkPositions.size(); ++b)
    {
      double dx = posA.x - frameworkPositions[b].x;
      double dy = posA.y - frameworkPositions[b].y;
      double dz = posA.z - frameworkPositions[b].z;
      dx -= box[0] * std::rint(dx * inverseBox[0]);
      dy -= box[1] * std::rint(dy * inverseBox[1]);
      dz -= box[2] * std::rint(dz * inverseBox[2]);
      double rr = dx * dx + dy * dy + dz * dz;

      if (rr < cutOffVDWSquared && sVDW != 0.0)
      {
        std::size_t index = typeOffset + static_cast<std::size_t>(frameworkTypes[b]);
        double derivative;
        double u = potentialVDW(rr, pairEpsilon4[index], pairSigma2[index], pairShift[index], sVDW, derivative);
        if (u > overlapCriteria)
        {
          energy.overlap = true;
          return energy;
        }
        energy.frameworkVDW += u;
        energy.dUdScalingVDW += derivative;
      }
      if (rr < cutOffCoulombSquared && sCoulomb != 0.0)
      {
        double qq = chargeA * frameworkCharges[b];
        if (qq != 0.0)
        {
          // Two charges of opposite sign of which (at least) one has no Lennard-Jones interaction (epsilon = 0)
          // are not kept apart by a repulsion: the energy would go to minus infinity. Such a pair has a hard core.
          if (qq < 0.0 && rr < chargeOnlyHardCoreSquared &&
              pairEpsilon4[typeOffset + static_cast<std::size_t>(frameworkTypes[b])] == 0.0)
          {
            energy.overlap = true;
            return energy;
          }
          // (the tabulated branch does not add to dUdScalingCoulomb: that is only allowed because the derivative
          // of the scaling function, scalingCoulombDerivative, is zero at lambda = 1, where sCoulomb == 1)
          if (sCoulomb == 1.0 && rr > coulombTableMinimum)
          {
            energy.frameworkReal += qq * tabulatedCoulomb(rr);
          }
          else
          {
            double derivative;
            energy.frameworkReal += potentialCoulomb(std::sqrt(rr), qq, ewaldAlpha, sCoulomb, derivative);
            energy.dUdScalingCoulomb += derivative;
          }
        }
      }
    }

    // interaction with the other molecules
    for (std::size_t m = 0; m < molecules.size(); ++m)
    {
      if (static_cast<int>(m) == skipMolecule || static_cast<int>(m) == skipSecondMolecule) continue;
      const Molecule &molecule = molecules[m];
      const double scalingVDWPair = sVDW * molecule.scalingVDW;
      const double scalingCoulombPair = sCoulomb * molecule.scalingCoulomb;
      if (scalingVDWPair == 0.0 && scalingCoulombPair == 0.0) continue;

      for (std::size_t b = 0; b < numberOfAtoms; ++b)
      {
        double dx = posA.x - molecule.positions[b].x;
        double dy = posA.y - molecule.positions[b].y;
        double dz = posA.z - molecule.positions[b].z;
        dx -= box[0] * std::rint(dx * inverseBox[0]);
        dy -= box[1] * std::rint(dy * inverseBox[1]);
        dz -= box[2] * std::rint(dz * inverseBox[2]);
        double rr = dx * dx + dy * dy + dz * dz;

        if (rr < cutOffVDWSquared && scalingVDWPair != 0.0)
        {
          std::size_t index = typeOffset + static_cast<std::size_t>(moleculeTypes[b]);
          double derivative;
          double u =
              potentialVDW(rr, pairEpsilon4[index], pairSigma2[index], pairShift[index], scalingVDWPair, derivative);
          if (u > overlapCriteria)
          {
            energy.overlap = true;
            return energy;
          }
          energy.moleculeVDW += u;
          energy.dUdScalingVDW += molecule.scalingVDW * derivative;
        }
        if (rr < cutOffCoulombSquared && scalingCoulombPair != 0.0)
        {
          double qq = chargeA * moleculeCharges[b];
          if (qq != 0.0)
          {
            // (hard core for opposite charges without a Lennard-Jones repulsion, see the framework loop above)
            if (qq < 0.0 && rr < chargeOnlyHardCoreSquared &&
                pairEpsilon4[typeOffset + static_cast<std::size_t>(moleculeTypes[b])] == 0.0)
            {
              energy.overlap = true;
              return energy;
            }
            // (no contribution to dUdScalingCoulomb in the tabulated branch, see the framework loop above)
            if (scalingCoulombPair == 1.0 && rr > coulombTableMinimum)
            {
              energy.moleculeReal += qq * tabulatedCoulomb(rr);
            }
            else
            {
              double derivative;
              energy.moleculeReal += potentialCoulomb(std::sqrt(rr), qq, ewaldAlpha, scalingCoulombPair, derivative);
              energy.dUdScalingCoulomb += molecule.scalingCoulomb * derivative;
            }
          }
        }
      }
    }
  }
  return energy;
}

// ---------------------------------------------------------------------------------------------------------------
// Ewald summation: Fourier part
// ---------------------------------------------------------------------------------------------------------------

void GrandCanonicalMC::addToStructureFactors(const std::vector<ChargeSite> &sites, double sign,
                                             std::vector<std::complex<double>> &sum)
{
  std::vector<std::complex<double>> eikx(static_cast<std::size_t>(kmax[0]) + 1);
  std::vector<std::complex<double>> eiky(2 * static_cast<std::size_t>(kmax[1]) + 1);
  std::vector<std::complex<double>> eikz(2 * static_cast<std::size_t>(kmax[2]) + 1);

  for (const ChargeSite &site : sites)
  {
    if (site.charge == 0.0) continue;
    const double twoPi = 2.0 * std::numbers::pi;
    for (int k = 0; k <= kmax[0]; ++k) eikx[k] = std::polar(1.0, twoPi * k * site.position.x / box[0]);
    for (int k = -kmax[1]; k <= kmax[1]; ++k) eiky[k + kmax[1]] = std::polar(1.0, twoPi * k * site.position.y / box[1]);
    for (int k = -kmax[2]; k <= kmax[2]; ++k) eikz[k + kmax[2]] = std::polar(1.0, twoPi * k * site.position.z / box[2]);

    const double charge = sign * site.charge;
    for (std::size_t i = 0; i < waveVectors.size(); ++i)
    {
      const WaveVector &k = waveVectors[i];
      sum[i] += charge * (eikx[k.kx] * eiky[k.ky + kmax[1]] * eikz[k.kz + kmax[2]]);
    }
  }
}

void GrandCanonicalMC::appendSites(std::vector<ChargeSite> &sites, const std::vector<Vec3> &positions,
                                   double sCoulomb) const
{
  if (sCoulomb == 0.0) return;
  for (std::size_t i = 0; i < numberOfAtoms; ++i) sites.push_back({positions[i], sCoulomb * moleculeCharges[i]});
}

void GrandCanonicalMC::recomputeStructureFactors()
{
  structureFactors.assign(waveVectors.size(), std::complex<double>(0.0, 0.0));
  std::vector<ChargeSite> sites;
  for (std::size_t i = 0; i < frameworkPositions.size(); ++i)
    sites.push_back({frameworkPositions[i], frameworkCharges[i]});
  for (const Molecule &molecule : molecules) appendSites(sites, molecule.positions, molecule.scalingCoulomb);
  addToStructureFactors(sites, 1.0, structureFactors);
  trialStructureFactors = structureFactors;
}

// energy difference of the Fourier part when the charges 'oldSites' are replaced by 'newSites'
double GrandCanonicalMC::fourierDifference(const std::vector<ChargeSite> &newSites,
                                           const std::vector<ChargeSite> &oldSites)
{
  trialStructureFactors = structureFactors;
  if (newSites.empty() && oldSites.empty()) return 0.0;
  addToStructureFactors(newSites, 1.0, trialStructureFactors);
  addToStructureFactors(oldSites, -1.0, trialStructureFactors);
  double energy = 0.0;
  for (std::size_t i = 0; i < waveVectors.size(); ++i)
  {
    energy += waveVectors[i].factor * (std::norm(trialStructureFactors[i]) - std::norm(structureFactors[i]));
  }
  return energy;
}

// Self-interaction and intramolecular exclusion of the Ewald summation for one (rigid) molecule
// whose charges are scaled with 'sCoulomb'. Optionally also the derivative with respect to this scaling.
double GrandCanonicalMC::intraEwald(double sCoulomb, double *derivative) const
{
  double energy = 0.0;
  double dEnergy = 0.0;
  const double prefactorSelf = coulombicConversionFactor * ewaldAlpha / std::sqrt(std::numbers::pi);
  for (std::size_t i = 0; i < numberOfAtoms; ++i)
  {
    energy -= prefactorSelf * sCoulomb * sCoulomb * moleculeCharges[i] * moleculeCharges[i];
    dEnergy -= 2.0 * prefactorSelf * sCoulomb * moleculeCharges[i] * moleculeCharges[i];
  }
  const double scalingTotal = sCoulomb * sCoulomb;
  for (std::size_t i = 0; i < numberOfAtoms; ++i)
  {
    for (std::size_t j = i + 1; j < numberOfAtoms; ++j)
    {
      Vec3 d = bodyPositions[i] - bodyPositions[j];
      double r = std::sqrt(d.x * d.x + d.y * d.y + d.z * d.z);
      double s = r + ewaldChargeOffset * (1.0 - scalingTotal);
      double gaussian = ewaldAlpha * 2.0 * std::numbers::inv_sqrtpi * std::exp(-ewaldAlpha * ewaldAlpha * s * s);
      // two sites at the same position (s = 0 at full coupling): the limit erf(alpha s)/s -> 2 alpha/sqrt(pi),
      // with a vanishing derivative, instead of 0/0
      double potential = (s > 0.0) ? std::erf(ewaldAlpha * s) / s : gaussian;
      double firstDerivative = (s > 0.0) ? (gaussian - potential) / s : 0.0;
      double qq = coulombicConversionFactor * moleculeCharges[i] * moleculeCharges[j];
      energy -= scalingTotal * qq * potential;
      dEnergy -= 2.0 * sCoulomb * qq * (potential - scalingTotal * ewaldChargeOffset * firstDerivative);
    }
  }
  if (derivative) *derivative = dEnergy;
  return energy;
}

// derivative of the Fourier energy with respect to the Coulomb scaling of the fractional molecule
double GrandCanonicalMC::fourierDUdScaling()
{
  std::vector<std::complex<double>> fractional(waveVectors.size(), std::complex<double>(0.0, 0.0));
  std::vector<ChargeSite> sites;
  appendSites(sites, molecules[0].positions, 1.0);
  addToStructureFactors(sites, 1.0, fractional);
  double derivative = 0.0;
  for (std::size_t i = 0; i < waveVectors.size(); ++i)
  {
    derivative += 2.0 * waveVectors[i].factor * (structureFactors[i] * std::conj(fractional[i])).real();
  }
  return derivative;
}

// ---------------------------------------------------------------------------------------------------------------
// total energies
// ---------------------------------------------------------------------------------------------------------------

std::vector<double> GrandCanonicalMC::computeTotalEnergies()
{
  std::vector<double> energies(6, 0.0);
  bool overlap = false;
  for (std::size_t m = 0; m < molecules.size(); ++m)
  {
    // every molecule-molecule pair is counted twice
    ExternalEnergy e = moleculeEnergy(molecules[m].positions, molecules[m].scalingVDW, molecules[m].scalingCoulomb,
                                      static_cast<int>(m));
    // at an overlap the energy calculation stops early and the partial sums are meaningless
    overlap = overlap || e.overlap;
    energies[0] += e.frameworkVDW;
    energies[1] += e.frameworkReal;
    energies[2] += 0.5 * e.moleculeVDW;
    energies[3] += 0.5 * e.moleculeReal;
    energies[5] += intraEwald(molecules[m].scalingCoulomb);
  }

  // Fourier part: the (constant) framework-framework contribution is subtracted
  std::vector<std::complex<double>> all(waveVectors.size(), std::complex<double>(0.0, 0.0));
  std::vector<std::complex<double>> framework(waveVectors.size(), std::complex<double>(0.0, 0.0));
  std::vector<ChargeSite> sites;
  for (std::size_t i = 0; i < frameworkPositions.size(); ++i)
    sites.push_back({frameworkPositions[i], frameworkCharges[i]});
  addToStructureFactors(sites, 1.0, framework);
  all = framework;
  sites.clear();
  for (const Molecule &molecule : molecules) appendSites(sites, molecule.positions, molecule.scalingCoulomb);
  addToStructureFactors(sites, 1.0, all);
  for (std::size_t i = 0; i < waveVectors.size(); ++i)
  {
    energies[4] += waveVectors[i].factor * (std::norm(all[i]) - std::norm(framework[i]));
  }
  if (overlap)
  {
    // report an infinite (van der Waals) energy instead of a finite sum from which the overlapping pair is missing
    energies[0] = std::numeric_limits<double>::infinity();
  }
  return energies;
}

double GrandCanonicalMC::totalEnergy()
{
  std::vector<double> energies = computeTotalEnergies();
  double sum = 0.0;
  for (double e : energies) sum += e;
  return sum;
}

double GrandCanonicalMC::energyAtLambdaBin(int bin)
{
  if (bin < 0 || bin >= numberOfLambdaBins) throw std::out_of_range("Lambda bin index out of range.");
  if (!hasFractional) return totalEnergy();
  Molecule saved = molecules[0];
  molecules[0].scalingVDW = scalingVDW(lambdaValue(bin));
  molecules[0].scalingCoulomb = scalingCoulomb(lambdaValue(bin));
  double energy = totalEnergy();
  molecules[0] = saved;
  return energy;
}

void GrandCanonicalMC::setLambdaBin(int bin)
{
  if (bin < 0 || bin >= numberOfLambdaBins) throw std::out_of_range("Lambda bin index out of range.");
  if (!hasFractional) return;
  currentLambdaBin = bin;
  molecules[0].scalingVDW = scalingVDW(lambdaValue(bin));
  molecules[0].scalingCoulomb = scalingCoulomb(lambdaValue(bin));
  recomputeStructureFactors();
  runningEnergy = totalEnergy();
}

void GrandCanonicalMC::setBiasFactors(const std::vector<double> &values)
{
  if (static_cast<int>(values.size()) != numberOfLambdaBins)
    throw std::invalid_argument("biasFactors must have length numberOfLambdaBins.");
  for (double value : values)
    if (!std::isfinite(value)) throw std::invalid_argument("biasFactors must be finite.");
  // as in equilibrate(): the bias may not change once production samples have been taken with it
  if (productionStarted) throw std::runtime_error("biasFactors cannot be changed after the production has started.");
  biasFactors = values;
}

// dU/dlambda of the fractional molecule at the current lambda (for thermodynamic integration),
// split in the Van der Waals, real-space Coulomb, Fourier and self + exclusion contributions
std::vector<double> GrandCanonicalMC::dUdlambdaComponents()
{
  std::vector<double> result(4, 0.0);
  if (!hasFractional) return result;
  const Molecule &fractional = molecules[0];
  double lambda = lambdaValue(currentLambdaBin);
  double dVDW = scalingVDWDerivative(lambda);
  double dCoulomb = scalingCoulombDerivative(lambda);
  ExternalEnergy e = moleculeEnergy(fractional.positions, fractional.scalingVDW, fractional.scalingCoulomb, 0);
  if (e.overlap)
  {
    // the energy routine returns at the first overlap, so the derivatives are incomplete partial sums: dU/dlambda
    // is not defined (this does not happen in a simulation, only for positions that are set by hand)
    std::fill(result.begin(), result.end(), std::numeric_limits<double>::quiet_NaN());
    return result;
  }
  if (dVDW != 0.0) result[0] = dVDW * e.dUdScalingVDW;
  if (dCoulomb != 0.0)
  {
    double dIntra;
    intraEwald(fractional.scalingCoulomb, &dIntra);
    result[1] = dCoulomb * e.dUdScalingCoulomb;
    result[2] = dCoulomb * fourierDUdScaling();
    result[3] = dCoulomb * dIntra;
  }
  return result;
}

double GrandCanonicalMC::currentDUdlambda()
{
  std::vector<double> components = dUdlambdaComponents();
  return components[0] + components[1] + components[2] + components[3];
}

std::vector<double> GrandCanonicalMC::energiesAtLambdaBin(int bin)
{
  if (bin < 0 || bin >= numberOfLambdaBins) throw std::out_of_range("Lambda bin index out of range.");
  if (!hasFractional) return computeTotalEnergies();
  Molecule saved = molecules[0];
  molecules[0].scalingVDW = scalingVDW(lambdaValue(bin));
  molecules[0].scalingCoulomb = scalingCoulomb(lambdaValue(bin));
  std::vector<double> energies = computeTotalEnergies();
  molecules[0] = saved;
  return energies;
}

// ---------------------------------------------------------------------------------------------------------------
// configurational-bias Monte Carlo for a rigid molecule
// ---------------------------------------------------------------------------------------------------------------

// Converts the logarithms of the Boltzmann factors of the trial configurations (-beta U, or -infinity for an overlap)
// to Boltzmann factors and returns their sum. Normally these are simply exp(-beta U) and the returned shift is zero.
// For very favourable energies (-beta U > 709: low temperatures, strong binding sites) the exponentials overflow; the
// factors are then all divided by the largest one, exp(shift): the selection probabilities do not change, and the
// logarithm of the sum is shift + log(sum).
static double boltzmannFactorsFromLogarithms(const std::vector<double> &logFactors, std::vector<double> &factors,
                                             double &shift)
{
  shift = 0.0;
  double sum = 0.0;
  for (std::size_t i = 0; i < logFactors.size(); ++i)
  {
    factors[i] = std::exp(logFactors[i]);
    sum += factors[i];
  }
  if (!std::isfinite(sum))
  {
    shift = *std::max_element(logFactors.begin(), logFactors.end());
    sum = 0.0;
    for (std::size_t i = 0; i < logFactors.size(); ++i)
    {
      factors[i] = std::exp(logFactors[i] - shift);
      sum += factors[i];
    }
  }
  return sum;
}

// Grows a molecule: the first atom is placed at the best of several random positions,
// then the rest of the molecule is placed in the best of several random orientations.
std::optional<GrowResult> GrandCanonicalMC::growMolecule(double sVDW, double sCoulomb, int skipMolecule,
                                                         FirstBead scheme)
{
  const std::size_t k = static_cast<std::size_t>(numberOfTrialDirections);
  const double minusInfinity = -std::numeric_limits<double>::infinity();
  GrowResult result;
  result.positions.resize(numberOfAtoms);

  // first bead
  std::vector<Vec3> trialPositions(k);
  std::vector<double> boltzmannFactors(k, 0.0);
  std::vector<double> logFactors(k, minusInfinity);
  for (std::size_t i = 0; i < k; ++i)
  {
    trialPositions[i] = randomPosition();
    ExternalEnergy e = externalEnergy(&trialPositions[i], moleculeTypes.data(), moleculeCharges.data(), 1, sVDW,
                                      sCoulomb, skipMolecule);
    logFactors[i] = e.overlap ? minusInfinity : -beta * e.total();
  }
  double shift = 0.0;
  double sum = boltzmannFactorsFromLogarithms(logFactors, boltzmannFactors, shift);
  if (!(sum > 0.0)) return std::nullopt;
  double ws = uniform() * sum;
  std::size_t selected = 0;
  double cumulative = boltzmannFactors[0];
  while ((boltzmannFactors[selected] == 0.0 || cumulative < ws) && selected < k - 1)
    cumulative += boltzmannFactors[++selected];
  result.positions[0] = trialPositions[selected];
  result.restFirstBead = sum - boltzmannFactors[selected];
  result.shiftFirstBead = shift;
  (void)scheme;
  result.logRosenbluthWeight = shift + std::log(sum / static_cast<double>(k));
  if (numberOfAtoms == 1) return result;

  // orientations of the rest of the molecule
  std::vector<std::vector<Vec3>> trialOrientations(k, std::vector<Vec3>(numberOfAtoms - 1));
  for (std::size_t i = 0; i < k; ++i)
  {
    Mat3 rotation = randomRotationMatrix();
    for (std::size_t a = 1; a < numberOfAtoms; ++a)
      trialOrientations[i][a - 1] = result.positions[0] + rotation * (bodyPositions[a] - bodyPositions[0]);
    ExternalEnergy e = externalEnergy(trialOrientations[i].data(), moleculeTypes.data() + 1,
                                      moleculeCharges.data() + 1, numberOfAtoms - 1, sVDW, sCoulomb, skipMolecule);
    logFactors[i] = e.overlap ? minusInfinity : -beta * e.total();
  }
  sum = boltzmannFactorsFromLogarithms(logFactors, boltzmannFactors, shift);
  if (!(sum > 0.0)) return std::nullopt;
  ws = uniform() * sum;
  selected = 0;
  cumulative = boltzmannFactors[0];
  while ((boltzmannFactors[selected] == 0.0 || cumulative < ws) && selected < k - 1)
    cumulative += boltzmannFactors[++selected];
  for (std::size_t a = 1; a < numberOfAtoms; ++a) result.positions[a] = trialOrientations[selected][a - 1];
  result.logRosenbluthWeight += shift + std::log(sum / static_cast<double>(k));
  return result;
}

// Rosenbluth weight of an existing molecule: the existing configuration is one of the trial configurations.
// 'restFirstBead' (in units of exp(shiftFirstBead)) is only used for the reinsertion. If 'oldOverlap' is given, it
// is set when the existing configuration itself has an overlap.
double GrandCanonicalMC::retraceMolecule(const std::vector<Vec3> &positions, double sVDW, double sCoulomb,
                                         int skipMolecule, FirstBead scheme, double restFirstBead,
                                         double shiftFirstBead, bool *oldOverlap)
{
  const std::size_t k = static_cast<std::size_t>(numberOfTrialDirections);
  const double minusInfinity = -std::numeric_limits<double>::infinity();
  std::vector<double> boltzmannFactors(k, 0.0);
  std::vector<double> logFactors(k, minusInfinity);
  double shift = 0.0;
  double sum = 0.0;
  if (oldOverlap) *oldOverlap = false;

  // first bead
  ExternalEnergy eOld =
      externalEnergy(&positions[0], moleculeTypes.data(), moleculeCharges.data(), 1, sVDW, sCoulomb, skipMolecule);
  if (eOld.overlap && oldOverlap) *oldOverlap = true;
  // (with an overlap the energy is not complete: the Boltzmann factor is zero, as for the trial positions; an
  // existing molecule only overlaps if overlapping positions were set with setMoleculePositions: the weight is then
  // zero and its logarithm -infinity, so that removing the molecule is always accepted)
  logFactors[0] = eOld.overlap ? minusInfinity : -beta * eOld.total();
  if (scheme == FirstBead::Reinsertion)
  {
    // the other trial positions are those of the new configuration
    shift = shiftFirstBead;
    sum = std::exp(logFactors[0] - shift) + restFirstBead;
    if (!std::isfinite(sum))
    {
      // the Boltzmann factor of the existing position overflows: it becomes the unit
      sum = 1.0 + restFirstBead * std::exp(shift - logFactors[0]);
      shift = logFactors[0];
    }
  }
  else
  {
    for (std::size_t i = 1; i < k; ++i)
    {
      Vec3 trial = randomPosition();
      ExternalEnergy e =
          externalEnergy(&trial, moleculeTypes.data(), moleculeCharges.data(), 1, sVDW, sCoulomb, skipMolecule);
      logFactors[i] = e.overlap ? minusInfinity : -beta * e.total();
    }
    sum = boltzmannFactorsFromLogarithms(logFactors, boltzmannFactors, shift);
  }
  double logRosenbluthWeight = shift + std::log(sum / static_cast<double>(k));
  if (numberOfAtoms == 1) return logRosenbluthWeight;

  // orientations
  eOld = externalEnergy(&positions[1], moleculeTypes.data() + 1, moleculeCharges.data() + 1, numberOfAtoms - 1, sVDW,
                        sCoulomb, skipMolecule);
  if (eOld.overlap && oldOverlap) *oldOverlap = true;
  logFactors[0] = eOld.overlap ? minusInfinity : -beta * eOld.total();
  std::vector<Vec3> trial(numberOfAtoms - 1);
  for (std::size_t i = 1; i < k; ++i)
  {
    Mat3 rotation = randomRotationMatrix();
    for (std::size_t a = 1; a < numberOfAtoms; ++a)
      trial[a - 1] = positions[0] + rotation * (bodyPositions[a] - bodyPositions[0]);
    ExternalEnergy e = externalEnergy(trial.data(), moleculeTypes.data() + 1, moleculeCharges.data() + 1,
                                      numberOfAtoms - 1, sVDW, sCoulomb, skipMolecule);
    logFactors[i] = e.overlap ? minusInfinity : -beta * e.total();
  }
  sum = boltzmannFactorsFromLogarithms(logFactors, boltzmannFactors, shift);
  logRosenbluthWeight += shift + std::log(sum / static_cast<double>(k));
  return logRosenbluthWeight;
}

// ---------------------------------------------------------------------------------------------------------------
// Monte Carlo moves
// ---------------------------------------------------------------------------------------------------------------

void GrandCanonicalMC::translationMove()
{
  if (molecules.empty()) return;
  int selected = randomIndex(static_cast<int>(molecules.size()));
  Molecule &molecule = molecules[selected];
  std::size_t direction = static_cast<std::size_t>(randomIndex(3));
  statisticsTranslation.attempts += 1.0;

  std::vector<Vec3> newPositions = molecule.positions;
  double displacement = maxDisplacement[direction] * 2.0 * (uniform() - 0.5);
  for (Vec3 &p : newPositions) p[direction] += displacement;

  ExternalEnergy eNew = moleculeEnergy(newPositions, molecule.scalingVDW, molecule.scalingCoulomb, selected);
  if (eNew.overlap) return;
  ExternalEnergy eOld = moleculeEnergy(molecule.positions, molecule.scalingVDW, molecule.scalingCoulomb, selected);

  std::vector<ChargeSite> newSites, oldSites;
  appendSites(newSites, newPositions, molecule.scalingCoulomb);
  appendSites(oldSites, molecule.positions, molecule.scalingCoulomb);
  double deltaU = eNew.total() - eOld.total() + fourierDifference(newSites, oldSites);

  // An existing molecule only overlaps if overlapping positions were set by hand (setMoleculePositions, setLambdaBin):
  // its energy sum is then incomplete, and stands for an infinite energy. The move away from the overlap is accepted
  // (the running energy is recomputed in performCycle).
  if (eOld.overlap || uniform() < std::exp(-beta * deltaU))
  {
    molecule.positions = newPositions;
    acceptFourier();
    runningEnergy += eOld.overlap ? std::numeric_limits<double>::infinity() : deltaU;
    statisticsTranslation.accepted += 1.0;
  }
}

void GrandCanonicalMC::rotationMove()
{
  if (molecules.empty()) return;
  int selected = randomIndex(static_cast<int>(molecules.size()));
  Molecule &molecule = molecules[selected];
  std::size_t axis = static_cast<std::size_t>(randomIndex(3));
  statisticsRotation.attempts += 1.0;

  // rotation around the x, y or z axis through the centre of mass
  double angle = maxRotation[axis] * 2.0 * (uniform() - 0.5);
  double c = std::cos(angle), s = std::sin(angle);
  std::size_t i = (axis + 1) % 3, j = (axis + 2) % 3;
  Vec3 com = centerOfMass(molecule.positions);
  std::vector<Vec3> newPositions = molecule.positions;
  for (Vec3 &p : newPositions)
  {
    Vec3 d = p - com;
    Vec3 r = d;
    r[i] = c * d[i] - s * d[j];
    r[j] = s * d[i] + c * d[j];
    p = com + r;
  }

  ExternalEnergy eNew = moleculeEnergy(newPositions, molecule.scalingVDW, molecule.scalingCoulomb, selected);
  if (eNew.overlap) return;
  ExternalEnergy eOld = moleculeEnergy(molecule.positions, molecule.scalingVDW, molecule.scalingCoulomb, selected);

  std::vector<ChargeSite> newSites, oldSites;
  appendSites(newSites, newPositions, molecule.scalingCoulomb);
  appendSites(oldSites, molecule.positions, molecule.scalingCoulomb);
  double deltaU = eNew.total() - eOld.total() + fourierDifference(newSites, oldSites);

  // An existing molecule only overlaps if overlapping positions were set by hand (setMoleculePositions, setLambdaBin):
  // its energy sum is then incomplete, and stands for an infinite energy. The move away from the overlap is accepted
  // (the running energy is recomputed in performCycle).
  if (eOld.overlap || uniform() < std::exp(-beta * deltaU))
  {
    molecule.positions = newPositions;
    acceptFourier();
    runningEnergy += eOld.overlap ? std::numeric_limits<double>::infinity() : deltaU;
    statisticsRotation.accepted += 1.0;
  }
}

// the molecule is removed and regrown at a random position with CBMC
void GrandCanonicalMC::reinsertionMove()
{
  if (molecules.empty()) return;
  int selected = randomIndex(static_cast<int>(molecules.size()));
  Molecule &molecule = molecules[selected];
  statisticsReinsertion.attempts += 1.0;

  std::optional<GrowResult> grown =
      growMolecule(molecule.scalingVDW, molecule.scalingCoulomb, selected, FirstBead::Reinsertion);
  if (!grown) return;
  bool oldOverlap = false;
  double logOld = retraceMolecule(molecule.positions, molecule.scalingVDW, molecule.scalingCoulomb, selected,
                                  FirstBead::Reinsertion, grown->restFirstBead, grown->shiftFirstBead, &oldOverlap);

  std::vector<ChargeSite> newSites, oldSites;
  appendSites(newSites, grown->positions, molecule.scalingCoulomb);
  appendSites(oldSites, molecule.positions, molecule.scalingCoulomb);
  double deltaFourier = fourierDifference(newSites, oldSites);

  // (an overlap of the existing molecule, only possible for positions that were set by hand, stands for an infinite
  // energy: the move away from the overlap is accepted, as in the translation move)
  if (oldOverlap || uniform() < std::exp(-beta * deltaFourier + grown->logRosenbluthWeight - logOld))
  {
    ExternalEnergy eOld = moleculeEnergy(molecule.positions, molecule.scalingVDW, molecule.scalingCoulomb, selected);
    ExternalEnergy eNew = moleculeEnergy(grown->positions, molecule.scalingVDW, molecule.scalingCoulomb, selected);
    molecule.positions = grown->positions;
    acceptFourier();
    runningEnergy +=
        eOld.overlap ? std::numeric_limits<double>::infinity() : eNew.total() - eOld.total() + deltaFourier;
    statisticsReinsertion.accepted += 1.0;
  }
}

// conventional insertion and deletion
void GrandCanonicalMC::swapMove()
{
  const int numberOfIntegers = numberOfIntegerMolecules();
  if (uniform() < 0.5)
  {
    // insertion of a molecule at a random position with a random orientation
    statisticsSwapInsertion.attempts += 1.0;
    std::vector<Vec3> positions = randomMolecule();
    ExternalEnergy e = moleculeEnergy(positions, 1.0, 1.0, -1);
    if (e.overlap) return;
    std::vector<ChargeSite> newSites;
    appendSites(newSites, positions, 1.0);
    double deltaU = e.total() + fourierDifference(newSites, {}) + intraEwald(1.0);

    if (uniform() < betaFugacityVolume / static_cast<double>(numberOfIntegers + 1) * std::exp(-beta * deltaU))
    {
      Molecule molecule;
      molecule.positions = positions;
      molecules.push_back(molecule);
      acceptFourier();
      runningEnergy += deltaU;
      statisticsSwapInsertion.accepted += 1.0;
    }
  }
  else
  {
    // deletion of a randomly selected molecule
    statisticsSwapDeletion.attempts += 1.0;
    if (numberOfIntegers == 0) return;
    int selected = (hasFractional ? 1 : 0) + randomIndex(numberOfIntegers);
    ExternalEnergy e = moleculeEnergy(molecules[selected].positions, 1.0, 1.0, selected);
    std::vector<ChargeSite> oldSites;
    appendSites(oldSites, molecules[selected].positions, 1.0);
    double deltaU = -e.total() + fourierDifference({}, oldSites) - intraEwald(1.0);

    // (a molecule at an overlap, which is only possible for positions that were set by hand, has an infinite energy:
    // it is deleted, and the running energy is recomputed in performCycle)
    if (e.overlap || uniform() < static_cast<double>(numberOfIntegers) / betaFugacityVolume * std::exp(-beta * deltaU))
    {
      molecules[selected] = molecules.back();
      molecules.pop_back();
      acceptFourier();
      runningEnergy += e.overlap ? std::numeric_limits<double>::infinity() : deltaU;
      statisticsSwapDeletion.accepted += 1.0;
    }
  }
}

// insertion and deletion using configurational-bias Monte Carlo
void GrandCanonicalMC::swapCBMCMove()
{
  const int numberOfIntegers = numberOfIntegerMolecules();
  if (uniform() < 0.5)
  {
    statisticsSwapCBMCInsertion.attempts += 1.0;
    std::optional<GrowResult> grown = growMolecule(1.0, 1.0, -1, FirstBead::Swap);
    if (!grown) return;
    std::vector<ChargeSite> newSites;
    appendSites(newSites, grown->positions, 1.0);
    double deltaEwald = fourierDifference(newSites, {}) + intraEwald(1.0);

    // the Boltzmann factor of the conventional scheme is replaced by the Rosenbluth weight
    if (uniform() < betaFugacityVolume / static_cast<double>(numberOfIntegers + 1) *
                        std::exp(grown->logRosenbluthWeight - beta * deltaEwald))
    {
      ExternalEnergy e = moleculeEnergy(grown->positions, 1.0, 1.0, -1);
      Molecule molecule;
      molecule.positions = grown->positions;
      molecules.push_back(molecule);
      acceptFourier();
      runningEnergy += e.total() + deltaEwald;
      statisticsSwapCBMCInsertion.accepted += 1.0;
    }
  }
  else
  {
    statisticsSwapCBMCDeletion.attempts += 1.0;
    if (numberOfIntegers == 0) return;
    int selected = (hasFractional ? 1 : 0) + randomIndex(numberOfIntegers);
    bool oldOverlap = false;
    double logOld =
        retraceMolecule(molecules[selected].positions, 1.0, 1.0, selected, FirstBead::Swap, 0.0, 0.0, &oldOverlap);
    std::vector<ChargeSite> oldSites;
    appendSites(oldSites, molecules[selected].positions, 1.0);
    double deltaEwald = fourierDifference({}, oldSites) - intraEwald(1.0);

    // (a molecule at an overlap, only possible for positions that were set by hand, is deleted: see swapMove)
    if (oldOverlap ||
        uniform() < static_cast<double>(numberOfIntegers) / betaFugacityVolume * std::exp(-logOld - beta * deltaEwald))
    {
      ExternalEnergy e = moleculeEnergy(molecules[selected].positions, 1.0, 1.0, selected);
      molecules[selected] = molecules.back();
      molecules.pop_back();
      acceptFourier();
      runningEnergy += e.overlap ? std::numeric_limits<double>::infinity() : -e.total() + deltaEwald;
      statisticsSwapCBMCDeletion.accepted += 1.0;
    }
  }
}

// Widom test-particle insertion (using CBMC): the molecule is not really inserted
void GrandCanonicalMC::widomMove()
{
  statisticsWidom.attempts += 1.0;
  double value = 0.0;
  // Note for simulations with a fractional molecule (CFCMC): the test molecule also interacts with the fractional
  // molecule (no molecule is skipped, and the structure factors contain the fractional molecule). This is exact for
  // the fugacity: inserting an integer test molecule next to N integer molecules and the fractional molecule at
  // coupling lambda gives the state with N + 1 integer molecules at the same lambda, so that at every lambda
  //   beta f V <W>_lambda = <N>_lambda,
  // and therefore beta f <w W> = <w rho> for any weight w(lambda) that is used for both averages (here the weight
  // w = exp(-eta(lambda)) of the unbiased expanded ensemble). Only the split into an ideal-gas and an excess part
  // refers to the expanded ensemble: <rho> is the average over all lambda, which is slightly lower than the
  // grand-canonical average at lambda = 0 when the fractional molecule is mostly close to lambda = 1, and mu_ex is
  // higher by the same amount. Leaving the fractional molecule out would be wrong: at large lambda it occupies a
  // cavity that the test molecule would then find empty.
  std::optional<GrowResult> grown = growMolecule(1.0, 1.0, -1, FirstBead::Swap);
  if (grown)
  {
    std::vector<ChargeSite> newSites;
    appendSites(newSites, grown->positions, 1.0);
    double deltaEwald = fourierDifference(newSites, {}) + intraEwald(1.0);
    value = std::exp(grown->logRosenbluthWeight - beta * deltaEwald);
    statisticsWidom.accepted += 1.0;
  }
  double w = weight();
  blockWidomWeight[currentBlock] += w;
  blockWidomRosenbluth[currentBlock] += w * value;
  blockWidomDensity[currentBlock] += w * static_cast<double>(numberOfIntegerMolecules()) / volume;
}

// Continuous Fractional Component Monte Carlo: a random change of lambda of the fractional molecule.
//  - lambda stays between 0 and 1: only the interactions of the fractional molecule change
//  - lambda > 1: the fractional molecule becomes a normal molecule and a new fractional molecule is inserted
//  - lambda < 0: the fractional molecule is removed and a randomly chosen molecule becomes the fractional molecule
// With 'useCBMC' the molecule that is inserted/removed is grown/retraced with CBMC (CB/CFCMC).
void GrandCanonicalMC::swapCFCMCMove(bool useCBMC)
{
  const int n = numberOfLambdaBins;
  const int numberOfIntegers = numberOfIntegerMolecules();
  const int oldBin = currentLambdaBin;

  // new lambda: a random step of at most 'maximumStep' bins (never zero)
  const int maximumStep = std::max(1, static_cast<int>(maxLambdaChange * static_cast<double>(n)));
  const int draw = std::min(2 * maximumStep - 1, static_cast<int>(uniform() * static_cast<double>(2 * maximumStep)));
  const int step = draw < maximumStep ? draw - maximumStep : draw - maximumStep + 1;
  const int selectedNewBin = oldBin + step;

  const double oldScalingVDW = molecules[0].scalingVDW;
  const double oldScalingCoulomb = molecules[0].scalingCoulomb;

  if (selectedNewBin >= n)
  {
    // insertion
    statisticsCFCMCInsertion.attempts += 1.0;
    const int newBin = selectedNewBin - n;
    const double newScalingVDW = scalingVDW(lambdaValue(newBin));
    const double newScalingCoulomb = scalingCoulomb(lambdaValue(newBin));

    // step 1: the fractional molecule becomes a normal molecule
    ExternalEnergy eOld = moleculeEnergy(molecules[0].positions, oldScalingVDW, oldScalingCoulomb, 0);
    ExternalEnergy eFull = moleculeEnergy(molecules[0].positions, 1.0, 1.0, 0);
    if (eFull.overlap) return;
    double deltaU = eFull.total() - eOld.total();

    // step 2: a new fractional molecule is inserted with the new lambda
    molecules[0].scalingVDW = 1.0;
    molecules[0].scalingCoulomb = 1.0;
    std::vector<Vec3> newPositions;
    double logRosenbluthWeight = 0.0;
    bool failed = false;
    if (useCBMC)
    {
      std::optional<GrowResult> grown = growMolecule(newScalingVDW, newScalingCoulomb, -1, FirstBead::Swap);
      if (grown)
      {
        newPositions = grown->positions;
        logRosenbluthWeight = grown->logRosenbluthWeight;
      }
      else
        failed = true;
    }
    else
    {
      newPositions = randomMolecule();
    }
    ExternalEnergy eNew;
    if (!failed)
    {
      eNew = moleculeEnergy(newPositions, newScalingVDW, newScalingCoulomb, -1);
      failed = eNew.overlap;
    }
    molecules[0].scalingVDW = oldScalingVDW;
    molecules[0].scalingCoulomb = oldScalingCoulomb;
    if (failed) return;

    std::vector<ChargeSite> newSites, oldSites;
    appendSites(newSites, molecules[0].positions, 1.0);
    appendSites(newSites, newPositions, newScalingCoulomb);
    appendSites(oldSites, molecules[0].positions, oldScalingCoulomb);
    double deltaEwald = fourierDifference(newSites, oldSites) + intraEwald(1.0) - intraEwald(oldScalingCoulomb) +
                        intraEwald(newScalingCoulomb);

    // with CBMC the Boltzmann factor of the inserted molecule is replaced by its Rosenbluth weight
    double logBoltzmann = useCBMC ? logRosenbluthWeight - beta * (deltaU + deltaEwald)
                                  : -beta * (deltaU + eNew.total() + deltaEwald);
    double bias = biasFactors[newBin] - biasFactors[oldBin];

    if (uniform() <
        betaFugacityVolume / static_cast<double>(numberOfIntegers + 1) * std::exp(logBoltzmann + bias))
    {
      Molecule promoted = molecules[0];
      promoted.scalingVDW = 1.0;
      promoted.scalingCoulomb = 1.0;
      molecules.push_back(promoted);
      molecules[0].positions = newPositions;
      molecules[0].scalingVDW = newScalingVDW;
      molecules[0].scalingCoulomb = newScalingCoulomb;
      currentLambdaBin = newBin;
      acceptFourier();
      runningEnergy += deltaU + eNew.total() + deltaEwald;
      statisticsCFCMCInsertion.accepted += 1.0;
    }
  }
  else if (selectedNewBin < 0)
  {
    // deletion
    statisticsCFCMCDeletion.attempts += 1.0;
    if (numberOfIntegers == 0) return;
    const int newBin = selectedNewBin + n;
    const double newScalingVDW = scalingVDW(lambdaValue(newBin));
    const double newScalingCoulomb = scalingCoulomb(lambdaValue(newBin));
    int selected = 1 + randomIndex(numberOfIntegers);

    // step 1: the fractional molecule is removed
    ExternalEnergy eOld = moleculeEnergy(molecules[0].positions, oldScalingVDW, oldScalingCoulomb, 0);
    double logRosenbluthWeight = 0.0;
    if (useCBMC)
    {
      logRosenbluthWeight =
          retraceMolecule(molecules[0].positions, oldScalingVDW, oldScalingCoulomb, 0, FirstBead::Swap, 0.0, 0.0);
    }

    // step 2: the selected molecule becomes the fractional molecule with the new lambda
    ExternalEnergy eSelectedFull = moleculeEnergy(molecules[selected].positions, 1.0, 1.0, selected, 0);
    ExternalEnergy eSelectedNew =
        moleculeEnergy(molecules[selected].positions, newScalingVDW, newScalingCoulomb, selected, 0);
    // (an overlap is only possible for positions that were set by hand: the energy sum is then incomplete)
    if (eSelectedNew.overlap) return;
    // An overlap in the old state (also only possible for positions that were set by hand) stands for an infinite
    // energy: the move that removes it is accepted, as in the translation move.
    const bool oldOverlap = eOld.overlap || eSelectedFull.overlap;
    double deltaU = eSelectedNew.total() - eSelectedFull.total();

    std::vector<ChargeSite> newSites, oldSites;
    appendSites(newSites, molecules[selected].positions, newScalingCoulomb);
    appendSites(oldSites, molecules[0].positions, oldScalingCoulomb);
    appendSites(oldSites, molecules[selected].positions, 1.0);
    double deltaEwald = fourierDifference(newSites, oldSites) - intraEwald(oldScalingCoulomb) +
                        intraEwald(newScalingCoulomb) - intraEwald(1.0);

    double logBoltzmann = useCBMC ? -logRosenbluthWeight - beta * (deltaU + deltaEwald)
                                  : -beta * (-eOld.total() + deltaU + deltaEwald);
    double bias = biasFactors[newBin] - biasFactors[oldBin];

    if (oldOverlap ||
        uniform() < static_cast<double>(numberOfIntegers) / betaFugacityVolume * std::exp(logBoltzmann + bias))
    {
      molecules[0] = molecules[selected];
      molecules[0].scalingVDW = newScalingVDW;
      molecules[0].scalingCoulomb = newScalingCoulomb;
      molecules[selected] = molecules.back();
      molecules.pop_back();
      currentLambdaBin = newBin;
      acceptFourier();
      runningEnergy += oldOverlap ? std::numeric_limits<double>::infinity() : -eOld.total() + deltaU + deltaEwald;
      statisticsCFCMCDeletion.accepted += 1.0;
    }
  }
  else
  {
    // change of lambda
    statisticsCFCMCLambda.attempts += 1.0;
    const int newBin = selectedNewBin;
    const double newScalingVDW = scalingVDW(lambdaValue(newBin));
    const double newScalingCoulomb = scalingCoulomb(lambdaValue(newBin));

    ExternalEnergy eNew = moleculeEnergy(molecules[0].positions, newScalingVDW, newScalingCoulomb, 0);
    if (eNew.overlap) return;
    ExternalEnergy eOld = moleculeEnergy(molecules[0].positions, oldScalingVDW, oldScalingCoulomb, 0);

    std::vector<ChargeSite> newSites, oldSites;
    appendSites(newSites, molecules[0].positions, newScalingCoulomb);
    appendSites(oldSites, molecules[0].positions, oldScalingCoulomb);
    double deltaU = eNew.total() - eOld.total() + fourierDifference(newSites, oldSites) +
                    intraEwald(newScalingCoulomb) - intraEwald(oldScalingCoulomb);
    double bias = biasFactors[newBin] - biasFactors[oldBin];

    // (an overlap in the old state, set by hand, stands for an infinite energy: see the deletion above)
    if (eOld.overlap || uniform() < std::exp(-beta * deltaU + bias))
    {
      molecules[0].scalingVDW = newScalingVDW;
      molecules[0].scalingCoulomb = newScalingCoulomb;
      currentLambdaBin = newBin;
      acceptFourier();
      runningEnergy += eOld.overlap ? std::numeric_limits<double>::infinity() : deltaU;
      statisticsCFCMCLambda.accepted += 1.0;
    }
  }
}

// the maximum changes are adjusted to obtain an acceptance of 50%
void GrandCanonicalMC::optimizeMaxChanges()
{
  auto adjust = [](MoveStatistics &statistics, double &maxChange, double lower, double upper)
  {
    if (statistics.attempts > 0.0)
    {
      double ratio = statistics.accepted / (statistics.attempts + 1.0);
      maxChange = std::clamp(maxChange * std::clamp(ratio / 0.5, 0.5, 1.5), lower, upper);
    }
    statistics = MoveStatistics();
  };
  double translation = maxDisplacement[0];
  adjust(statisticsTranslation, translation, 0.01, 1.5);
  maxDisplacement = {translation, translation, translation};
  double rotation = maxRotation[0];
  adjust(statisticsRotation, rotation, 0.01, 1.5);
  maxRotation = {rotation, rotation, rotation};
  adjust(statisticsCFCMCLambda, maxLambdaChange, 0.1, 1.0);
}

void GrandCanonicalMC::performCycle(Stage stage, int steps)
{
  for (int step = 0; step < steps; ++step)
  {
    double r = uniform();
    std::size_t move = 0;
    while (move < cumulativeProbabilities.size() - 1 && r >= cumulativeProbabilities[move]) ++move;
    switch (move)
    {
      case 0:
        translationMove();
        break;
      case 1:
        rotationMove();
        break;
      case 2:
        reinsertionMove();
        break;
      case 3:
        swapMove();
        break;
      case 4:
        swapCBMCMove();
        break;
      case 5:
        swapCFCMCMove(false);
        break;
      case 6:
        swapCFCMCMove(true);
        break;
      case 7:
        if (stage == Stage::Production) widomMove();
        break;
      default:
        break;
    }

    // The running energy is only not finite if an overlapping configuration was set by hand (setMoleculePositions,
    // setLambdaBin): the energy differences of the moves cannot bring it back, so it is recomputed until the
    // overlap has been removed by the moves.
    if (!std::isfinite(runningEnergy)) runningEnergy = totalEnergy();

    // Wang-Landau: the bias of the current lambda is lowered, which makes the lambda-histogram flat
    if (stage == Stage::Equilibration && hasFractional)
    {
      biasFactors[currentLambdaBin] -= wangLandauScalingFactor;
    }
  }
}

void GrandCanonicalMC::initialize(int numberOfCycles)
{
  if (numberOfCycles < 0) throw std::invalid_argument("initialize: numberOfCycles cannot be negative.");
  // the initialization comes first: it has no Wang-Landau updates and no sampling
  if ((equilibrationStarted || productionStarted) && numberOfCycles > 0)
    throw std::runtime_error(
        "initialize: the initialization cannot be continued after the equilibration or production has started.");
  for (int cycle = 0; cycle < numberOfCycles; ++cycle)
  {
    performCycle(Stage::Initialization, std::max(static_cast<int>(molecules.size()), 20));
    if ((initializationCycle + 1) % optimizeMCMovesEvery == 0) optimizeMaxChanges();
    ++initializationCycle;
  }
}

void GrandCanonicalMC::equilibrate(int numberOfCycles)
{
  if (numberOfCycles < 0) throw std::invalid_argument("equilibrate: numberOfCycles cannot be negative.");
  // the Wang-Landau bias may not change once production samples have been taken with it
  if (productionStarted && numberOfCycles > 0)
    throw std::runtime_error("equilibrate: the equilibration cannot be continued after the production has started.");
  if (!equilibrationStarted && numberOfCycles > 0)
  {
    equilibrationStarted = true;
    wangLandauScalingFactor = 0.01;
  }
  for (int cycle = 0; cycle < numberOfCycles; ++cycle)
  {
    performCycle(Stage::Equilibration, std::max(static_cast<int>(molecules.size()), 20));
    equilibrationMoleculeCounts.push_back(static_cast<double>(molecules.size()));
    if ((equilibrationCycle + 1) % optimizeMCMovesEvery == 0) optimizeMaxChanges();
    if ((equilibrationCycle + 1) % rescaleWangLandauEvery == 0) wangLandauScalingFactor *= 0.5;
    ++equilibrationCycle;
  }
}

void GrandCanonicalMC::production(int numberOfCycles, int totalNumberOfProductionCycles)
{
  if (numberOfCycles < 0) throw std::invalid_argument("production: numberOfCycles cannot be negative.");
  // the block of a cycle is determined from totalNumberOfProductionCycles: a continuation beyond it would put all
  // further cycles in the last block (and distort the error bars)
  // (written as a difference: the sum productionCycle + numberOfCycles could overflow)
  if (totalNumberOfProductionCycles < productionCycle ||
      numberOfCycles > totalNumberOfProductionCycles - productionCycle)
    throw std::runtime_error("production: the total number of production cycles (" + std::to_string(productionCycle) +
                             " + " + std::to_string(numberOfCycles) + ") exceeds totalNumberOfProductionCycles (" +
                             std::to_string(totalNumberOfProductionCycles) + ").");
  if (!productionStarted)
  {
    productionStarted = true;
    clearStatistics();

    // the bias is fixed during the production run (shifted such that the smallest value is zero)
    double minimum = *std::min_element(biasFactors.begin(), biasFactors.end());
    for (double &b : biasFactors) b -= minimum;

    // the number of steps per cycle is fixed: the average number of molecules in the second half of the equilibration
    double mean = static_cast<double>(molecules.size());
    if (!equilibrationMoleculeCounts.empty())
    {
      std::size_t half = equilibrationMoleculeCounts.size() / 2;
      double sum = 0.0;
      for (std::size_t i = half; i < equilibrationMoleculeCounts.size(); ++i) sum += equilibrationMoleculeCounts[i];
      mean = sum / static_cast<double>(equilibrationMoleculeCounts.size() - half);
    }
    stepsPerProductionCycle = std::max(static_cast<int>(mean + 0.5), 20);
    runningEnergy = totalEnergy();
  }

  for (int cycle = 0; cycle < numberOfCycles; ++cycle)
  {
    currentBlock = std::min(
        static_cast<int>(static_cast<long long>(productionCycle) * numberOfBlocks /
                         std::max(totalNumberOfProductionCycles, 1)),
        numberOfBlocks - 1);
    performCycle(Stage::Production, stepsPerProductionCycle);

    // sampling: in the expanded ensemble, averages are reweighted with exp(-bias)
    double w = weight();
    blockWeight[currentBlock] += w;
    blockWeightedLoading[currentBlock] += w * static_cast<double>(numberOfIntegerMolecules());
    if (hasFractional)
    {
      blockLambdaHistogram[currentBlock][currentLambdaBin] += 1.0;
      blockDUdlambdaSum[currentBlock][currentLambdaBin] += currentDUdlambda();
      // at lambda = 0 the fractional molecule does not interact: the integer molecules then sample the
      // grand-canonical ensemble exactly (at other values of lambda the fractional molecule occupies space)
      if (currentLambdaBin == 0) blockLambdaZeroLoading[currentBlock] += static_cast<double>(numberOfIntegerMolecules());
    }
    ++productionCycle;
  }
}
}  // namespace cfcmc
