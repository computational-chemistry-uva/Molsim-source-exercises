#pragma once

// Grand-canonical Monte Carlo of a rigid molecule in a rigid framework, with four insertion/deletion schemes:
// conventional, CBMC, CFCMC and CB/CFCMC, plus Widom insertion and thermodynamic integration.
//
// This code is self-contained (it does not use the other parts of molsim). The algorithms and the
// lambda-scaling of the interactions follow RASPA3. Units: Angstrom, Kelvin (energies are U/kB), elementary charge.

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <optional>
#include <random>
#include <string>
#include <vector>

namespace cfcmc
{
struct Vec3
{
  double x{0.0}, y{0.0}, z{0.0};
  Vec3() = default;
  Vec3(double x, double y, double z) : x(x), y(y), z(z) {}
  Vec3 operator+(const Vec3 &b) const { return {x + b.x, y + b.y, z + b.z}; }
  Vec3 operator-(const Vec3 &b) const { return {x - b.x, y - b.y, z - b.z}; }
  Vec3 operator*(double s) const { return {x * s, y * s, z * s}; }
  double &operator[](std::size_t i) { return i == 0 ? x : (i == 1 ? y : z); }
  double operator[](std::size_t i) const { return i == 0 ? x : (i == 1 ? y : z); }
};

struct Mat3
{
  double m[3][3];
  Vec3 operator*(const Vec3 &v) const
  {
    return {m[0][0] * v.x + m[0][1] * v.y + m[0][2] * v.z, m[1][0] * v.x + m[1][1] * v.y + m[1][2] * v.z,
            m[2][0] * v.x + m[2][1] * v.y + m[2][2] * v.z};
  }
};

// lambda-scaling of the Van der Waals and Coulomb interactions of the fractional molecule:
// the Van der Waals interactions are switched on for 0 < lambda < 1/2, the charges for 1/2 < lambda < 1.
inline double scalingVDW(double lambda)
{
  double t = 2.0 * lambda;
  return lambda < 0.5 ? t * t / (t * t + (1.0 - t) * (1.0 - t)) : 1.0;
}
inline double scalingCoulomb(double lambda)
{
  double t = 2.0 * (lambda - 0.5);
  return lambda > 0.5 ? t * t / (t * t + (1.0 - t) * (1.0 - t)) : 0.0;
}
inline double scalingVDWDerivative(double lambda)
{
  double t = 1.0 - 4.0 * lambda + 8.0 * lambda * lambda;
  return lambda < 0.5 ? (8.0 * (1.0 - 2.0 * lambda) * lambda) / (t * t) : 0.0;
}
inline double scalingCoulombDerivative(double lambda)
{
  double t = 5.0 + 4.0 * lambda * (2.0 * lambda - 3.0);
  return lambda > 0.5 ? -(8.0 * (lambda - 1.0) * (2.0 * lambda - 1.0)) / (t * t) : 0.0;
}

struct Molecule
{
  std::vector<Vec3> positions;
  double scalingVDW{1.0};
  double scalingCoulomb{1.0};
};

// energy of a set of atoms with the framework and with the other molecules
struct ExternalEnergy
{
  double frameworkVDW{0.0};
  double frameworkReal{0.0};
  double moleculeVDW{0.0};
  double moleculeReal{0.0};
  double dUdScalingVDW{0.0};      // derivative with respect to the Van der Waals scaling of these atoms
  double dUdScalingCoulomb{0.0};  // derivative with respect to the Coulomb scaling (real-space part)
  bool overlap{false};
  double total() const { return frameworkVDW + frameworkReal + moleculeVDW + moleculeReal; }
};

struct MoveStatistics
{
  double attempts{0.0};
  double accepted{0.0};
  double ratio() const { return attempts > 0.0 ? accepted / attempts : 0.0; }
};

struct GrowResult
{
  std::vector<Vec3> positions;
  double logRosenbluthWeight{0.0};
  // sum of the Boltzmann factors of the non-selected first-bead positions, in units of exp(shiftFirstBead)
  // (the shift is zero unless the Boltzmann factors overflow)
  double restFirstBead{0.0};
  double shiftFirstBead{0.0};
};

class GrandCanonicalMC
{
 public:
  GrandCanonicalMC(std::array<double, 3> boxLengths, std::vector<std::array<double, 3>> frameworkPositions,
                   std::vector<int> frameworkTypes, std::vector<double> frameworkCharges, std::vector<double> epsilon,
                   std::vector<double> sigma, std::vector<std::array<double, 3>> moleculePositions,
                   std::vector<int> moleculeTypes, std::vector<double> moleculeCharges,
                   std::vector<double> moleculeMasses, double temperature, double fugacity, double cutOffVDW,
                   double cutOffCoulomb, bool shifted, double translationProbability, double rotationProbability,
                   double reinsertionProbability, double swapProbability, double swapCBMCProbability,
                   double swapCFCMCProbability, double swapCBCFCMCProbability, double widomProbability,
                   int numberOfLambdaBins, int numberOfBlocks, int numberOfTrialDirections, int optimizeMCMovesEvery,
                   int rescaleWangLandauEvery, int seed);

  // the three stages of a simulation; they can be called in chunks
  void initialize(int numberOfCycles);
  void equilibrate(int numberOfCycles);
  void production(int numberOfCycles, int totalNumberOfProductionCycles);

  // energies
  std::vector<double> computeTotalEnergies();  // [fw VDW, fw real, mol VDW, mol real, Fourier, self + exclusion]
  double totalEnergy();
  double runningEnergy{0.0};
  double currentDUdlambda();
  std::vector<double> dUdlambdaComponents();  // [Van der Waals, real-space Coulomb, Fourier, self + exclusion]
  std::vector<double> energiesAtLambdaBin(int bin);
  double energyAtLambdaBin(int bin);  // total energy if the fractional molecule had this lambda (for testing)
  void setLambdaBin(int bin);         // sets lambda of the fractional molecule (for testing)
  // sets the bias of the lambda bins (finite values, one per bin; not after the production has started)
  void setBiasFactors(const std::vector<double> &values);

  // access to the state: the positions of the integer molecules (the fractional molecule is not included)
  std::vector<std::vector<std::array<double, 3>>> getMoleculePositions() const;
  void setMoleculePositions(const std::vector<std::vector<std::array<double, 3>>> &positions);
  int numberOfIntegerMolecules() const { return static_cast<int>(molecules.size()) - (hasFractional ? 1 : 0); }
  int currentLambdaBin{0};
  bool hasFractional{false};

  // parameters
  std::array<double, 3> box;
  double volume;
  double temperature;
  double beta;
  double fugacity;
  double betaFugacityVolume;
  double ewaldAlpha;
  std::array<int, 3> numberOfWaveVectors;
  int numberOfLambdaBins;
  int numberOfBlocks;
  int numberOfTrialDirections;
  int stepsPerProductionCycle{20};

  // maximum changes
  std::array<double, 3> maxDisplacement{1.0, 1.0, 1.0};
  std::array<double, 3> maxRotation{1.0, 1.0, 1.0};
  double maxLambdaChange{0.5};

  // statistics of the moves
  MoveStatistics statisticsTranslation, statisticsRotation, statisticsReinsertion;
  MoveStatistics statisticsSwapInsertion, statisticsSwapDeletion;
  MoveStatistics statisticsSwapCBMCInsertion, statisticsSwapCBMCDeletion;
  MoveStatistics statisticsCFCMCInsertion, statisticsCFCMCDeletion, statisticsCFCMCLambda;
  MoveStatistics statisticsWidom;
  std::vector<std::array<double, 2>> moveStatistics() const;

  // lambda bias (Wang-Landau) and samples per block
  std::vector<double> biasFactors;
  double wangLandauScalingFactor{0.01};
  std::vector<double> blockWeight;                        // sum of the weights
  std::vector<double> blockWeightedLoading;               // sum of weight * number of integer molecules
  std::vector<std::vector<double>> blockLambdaHistogram;  // number of visits of every lambda bin
  std::vector<std::vector<double>> blockDUdlambdaSum;     // sum of dU/dlambda for every lambda bin
  std::vector<double> blockLambdaZeroLoading;  // sum of the number of integer molecules when lambda = 0 (CFCMC)
  std::vector<double> blockWidomWeight;                   // Widom insertion: sum of the weights
  std::vector<double> blockWidomRosenbluth;               // sum of weight * Rosenbluth weight
  std::vector<double> blockWidomDensity;                  // sum of weight * density

 private:
  enum class Stage { Initialization, Equilibration, Production };

  // framework and force field
  std::vector<Vec3> frameworkPositions;
  std::vector<int> frameworkTypes;
  std::vector<double> frameworkCharges;
  std::size_t numberOfTypes;
  std::vector<double> pairEpsilon4, pairSigma2, pairShift;
  double cutOffVDWSquared, cutOffCoulombSquared;

  // table of erfc(alpha r)/r (cubic Hermite interpolation in r^2); the derivative of the energy with respect
  // to the scaling is not needed for fully interacting pairs, because dU/dlambda is then multiplied by zero
  static constexpr std::size_t coulombTableSize = 4096;
  double coulombTableSpacing;
  double coulombTableMinimum;  // the table is used for r^2 larger than this value
  std::vector<double> coulombTable;
  inline double tabulatedCoulomb(double rr) const
  {
    double x = rr / coulombTableSpacing;
    std::size_t i = static_cast<std::size_t>(x);
    double t = x - static_cast<double>(i);
    const double *p = &coulombTable[2 * i];
    double t2 = t * t, t3 = t2 * t;
    return (2.0 * t3 - 3.0 * t2 + 1.0) * p[0] + (t3 - 2.0 * t2 + t) * p[1] + (-2.0 * t3 + 3.0 * t2) * p[2] +
           (t3 - t2) * p[3];
  }

  // molecule template (positions relative to the centre of mass)
  std::vector<Vec3> bodyPositions;
  std::vector<int> moleculeTypes;
  std::vector<double> moleculeCharges;
  std::vector<double> moleculeMasses;
  std::size_t numberOfAtoms;

  // state
  std::vector<Molecule> molecules;  // if there is a fractional molecule, it is molecule 0
  std::mt19937_64 generator;
  std::uniform_real_distribution<double> uniformDistribution{0.0, 1.0};
  double uniform() { return uniformDistribution(generator); }
  // a random index 0 ... n - 1 (std::min: uniform() can round to 1.0, LWG 2524)
  int randomIndex(int n) { return std::min(n - 1, static_cast<int>(uniform() * static_cast<double>(n))); }

  // move probabilities (cumulative)
  std::array<double, 8> cumulativeProbabilities;

  // Ewald summation
  struct WaveVector
  {
    int kx, ky, kz;
    double factor;
  };
  std::vector<WaveVector> waveVectors;
  std::array<int, 3> kmax;
  std::vector<std::complex<double>> structureFactors;       // framework + molecules
  std::vector<std::complex<double>> trialStructureFactors;  // after the trial move
  struct ChargeSite
  {
    Vec3 position;
    double charge;
  };
  void addToStructureFactors(const std::vector<ChargeSite> &sites, double sign, std::vector<std::complex<double>> &sum);
  double fourierDifference(const std::vector<ChargeSite> &newSites, const std::vector<ChargeSite> &oldSites);
  void acceptFourier() { std::swap(structureFactors, trialStructureFactors); }
  void appendSites(std::vector<ChargeSite> &sites, const std::vector<Vec3> &positions, double scalingCoulomb) const;
  double intraEwald(double scalingCoulomb, double *derivative = nullptr) const;  // self + exclusion of one molecule
  double fourierDUdScaling();
  void recomputeStructureFactors();

  // energies
  ExternalEnergy externalEnergy(const Vec3 *positions, const int *types, const double *charges, std::size_t n,
                                double scalingVDW, double scalingCoulomb, int skipMolecule,
                                int skipSecondMolecule = -1) const;
  ExternalEnergy moleculeEnergy(const std::vector<Vec3> &positions, double sVDW, double sCoulomb, int skip,
                                int skipSecond = -1) const
  {
    return externalEnergy(positions.data(), moleculeTypes.data(), moleculeCharges.data(), numberOfAtoms, sVDW,
                          sCoulomb, skip, skipSecond);
  }

  // helpers
  Vec3 randomPosition() { return {box[0] * uniform(), box[1] * uniform(), box[2] * uniform()}; }
  Mat3 randomRotationMatrix();
  std::vector<Vec3> randomMolecule();
  Vec3 centerOfMass(const std::vector<Vec3> &positions) const;
  double lambdaValue(int bin) const { return static_cast<double>(bin) / static_cast<double>(numberOfLambdaBins - 1); }
  double weight() const { return hasFractional ? std::exp(-biasFactors[currentLambdaBin]) : 1.0; }

  // CBMC
  enum class FirstBead { Swap, Reinsertion };
  std::optional<GrowResult> growMolecule(double sVDW, double sCoulomb, int skipMolecule, FirstBead scheme);
  double retraceMolecule(const std::vector<Vec3> &positions, double sVDW, double sCoulomb, int skipMolecule,
                         FirstBead scheme, double restFirstBead, double shiftFirstBead,
                         bool *oldOverlap = nullptr);

  // moves
  void performCycle(Stage stage, int steps);
  void translationMove();
  void rotationMove();
  void reinsertionMove();
  void swapMove();
  void swapCBMCMove();
  void swapCFCMCMove(bool useCBMC);
  void widomMove();
  void optimizeMaxChanges();
  void clearStatistics();

  // bookkeeping of the stages
  int optimizeMCMovesEvery;
  int rescaleWangLandauEvery;
  int initializationCycle{0};
  int equilibrationCycle{0};
  int productionCycle{0};
  bool equilibrationStarted{false};
  bool productionStarted{false};
  std::vector<double> equilibrationMoleculeCounts;
  int currentBlock{0};
};
}  // namespace cfcmc
