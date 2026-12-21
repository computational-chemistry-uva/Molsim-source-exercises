#include "mc.h"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <algorithm>
#include <cmath>
#include <exception>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "writePDB.h"

MonteCarlo::MonteCarlo(int numberOfParticles, int numberOfInitCycles, int numberOfProdCycles, double temperature,
                       double boxSize, double maxDisplacement, double translationProbability, bool optimizeMCMoves,
                       double pressure, double volumeProbability, double maxVolumeChange, double swapProbability,
                       int sampleFrequency, int logLevel, bool outputPDB, int seed, bool fccLattice)
    : numberOfParticles(numberOfParticles),
      temperature(temperature),
      boxSize(boxSize),
      numberOfInitCycles(numberOfInitCycles),
      numberOfProdCycles(numberOfProdCycles),
      sampleFrequency(sampleFrequency),
      maxDisplacement(maxDisplacement),
      translationProbability(translationProbability),
      pressure(pressure),
      volumeProbability(volumeProbability),
      maxVolumeChange(maxVolumeChange),
      swapProbability(swapProbability),
      optimizeMCMoves(optimizeMCMoves),
      outputPDB(outputPDB),
      seed(seed),
      mt(seed),
      uniform_dist(0.0, 1.0),
      excessChemicalPotentials(5),
      fugacities(5),
      idealGasChemicalPotentials(5),
      totalChemicalPotentials(5),
      rdfSampler(numberOfParticles, boxSize, cutOff),
      logger(logLevel)

{
  if (numberOfParticles < 0)
  {
    throw std::invalid_argument("numberOfParticles cannot be negative.");
  }
  if (numberOfInitCycles < 0 || numberOfProdCycles < 0)
  {
    throw std::invalid_argument("numberOfInitCycles and numberOfProdCycles cannot be negative.");
  }
  // the cycle counter is an int: the total number of cycles has to fit
  if (numberOfInitCycles > std::numeric_limits<int>::max() - numberOfProdCycles)
  {
    throw std::invalid_argument("numberOfInitCycles + numberOfProdCycles is too large.");
  }
  // The checks are written as !(x > 0.0) and with std::isfinite, so that a nan (for example a placeholder np.nan)
  // or an infinite value is also rejected: every comparison with a nan is false.
  if (!(temperature > 0.0) || !std::isfinite(temperature))
  {
    throw std::invalid_argument("temperature must be positive (and finite).");
  }
  if (!(pressure >= 0.0) || !std::isfinite(pressure))
  {
    throw std::invalid_argument("pressure cannot be negative (or nan, or infinite).");
  }
  if (!(maxDisplacement > 0.0) || !std::isfinite(maxDisplacement) || !(maxVolumeChange > 0.0) ||
      !std::isfinite(maxVolumeChange))
  {
    throw std::invalid_argument("maxDisplacement and maxVolumeChange must be positive (and finite).");
  }
  if (sampleFrequency < 1)
  {
    throw std::invalid_argument("sampleFrequency must be at least 1.");
  }
  positions.resize(numberOfParticles);

  // Calculate cutoff energy, and system properties
  if (!(boxSize >= 2.0 * cutOff) || !std::isfinite(boxSize))
  {
    throw std::invalid_argument("boxSize must be at least 2 * cutOff (= " + std::to_string(2.0 * cutOff) +
                                ") for the minimum image convention, use more particles.");
  }
  volume = boxSize * boxSize * boxSize;
  density = numberOfParticles / volume;
  beta = 1 / temperature;

  double invCutoff = 1.0 / cutOff;
  double r3i = invCutoff * invCutoff * invCutoff;
  cutOffPrefactor = EnergyVirial((8.0 / 3.0) * M_PI * ((1.0 / 3.0) * r3i * r3i * r3i - r3i),
                                 (16.0 / 3.0) * M_PI * ((2.0 / 3.0) * r3i * r3i * r3i - r3i));

  // Initialize MC simulation
  logger.info("Class MC created.");

  // Calculate number of grid points and grid spacing based on number of particles.
  // The grid fills the whole periodic box, such that the particles start at the largest possible spacing.
  // (at least one grid point, also for an empty box)
  int numGrids = std::max(1, static_cast<int>(std::ceil(std::cbrt(static_cast<double>(numberOfParticles)) - 1e-9)));
  double gridSize = boxSize / static_cast<double>(numGrids);
  logger.debug("numGrids " + std::to_string(numGrids) + " gridSize " + std::to_string(gridSize));

  if (fccLattice)
  {
    // Face-centered cubic lattice: numCells^3 cubic unit cells with four particles each. This is the crystal
    // structure of the Lennard-Jones solid; from the simple cubic grid a dense system does not find it by itself.
    int numCells = static_cast<int>(std::round(std::cbrt(numberOfParticles / 4.0)));
    if (numCells < 1 || 4LL * numCells * numCells * numCells != numberOfParticles)
    {
      throw std::invalid_argument("an fcc lattice requires 4 n^3 particles with n >= 1 (4, 32, 108, 256, 500, 864, ...).");
    }
    const double basis[4][3] = {{0.0, 0.0, 0.0}, {0.5, 0.5, 0.0}, {0.5, 0.0, 0.5}, {0.0, 0.5, 0.5}};
    double cellSize = boxSize / static_cast<double>(numCells);
    int counter = 0;
    for (int i = 0; i < numCells; ++i)
    {
      for (int j = 0; j < numCells; ++j)
      {
        for (int k = 0; k < numCells; ++k)
        {
          for (int b = 0; b < 4; ++b)
          {
            positions[counter] = double3{(i + basis[b][0] + 0.01 * (uniform() - 0.5)) * cellSize,
                                         (j + basis[b][1] + 0.01 * (uniform() - 0.5)) * cellSize,
                                         (k + basis[b][2] + 0.01 * (uniform() - 0.5)) * cellSize};
            ++counter;
          }
        }
      }
    }
  }
  else
  {
    // Initialize particle positions on a grid with slight random perturbations
    int counter = 0;
    for (int i = 0; i < numGrids; ++i)
    {
      for (int j = 0; j < numGrids; ++j)
      {
        for (int k = 0; k < numGrids; ++k)
        {
          if (counter < numberOfParticles)
          {
            positions[counter] =
                double3{(i + 0.01 * (uniform() - 0.5)) * gridSize, (j + 0.01 * (uniform() - 0.5)) * gridSize,
                        (k + 0.01 * (uniform() - 0.5)) * gridSize};
            ++counter;
          }
        }
      }
    }
  }

  if (!(translationProbability >= 0.0) || !(volumeProbability >= 0.0) || !(swapProbability >= 0.0) ||
      !std::isfinite(translationProbability + volumeProbability + swapProbability))
  {
    throw std::invalid_argument("the move probabilities cannot be negative (or nan, or infinite).");
  }

  // normalize and accumulate move probabilities
  double totalProbability = translationProbability + volumeProbability + swapProbability;
  if (totalProbability <= 0)
  {
    throw std::runtime_error("No moves selected, set at least one probability to > 0.0.");
  }
  // Note: the constructor arguments hide the members of the same name, so the members are assigned via 'this'.
  // The members hold the cumulative probabilities that are used to select a move in run().
  this->volumeProbability = volumeProbability / totalProbability;
  this->swapProbability = (volumeProbability + swapProbability) / totalProbability;

  totalEnergyVirial = systemEnergyVirial(positions, boxSize, cutOff, cutOffPrefactor);
  runningEnergyVirial = totalEnergyVirial;

  logger.info("(Init) completed. Total energy: " + std::to_string(totalEnergyVirial.energy) +
              ", Total virial: " + std::to_string(totalEnergyVirial.virial));
  logger.info(repr());
};

void MonteCarlo::computePressure()
{
  // Compute pressure using virial theorem and record it (the virial includes the tail correction)
  virialPressure = (density / beta) + (runningEnergyVirial.virial / (3.0 * volume));
  pressures.push_back(virialPressure);
}

void MonteCarlo::computeChemicalPotential()
{
  // Estimate chemical potential by inserting random particles
  double widomWeight = 0.0;
  for (int k = 0; k < 10; k++)
  {
    double3 randomPosition = boxSize * double3{uniform(), uniform(), uniform()};
    EnergyVirial insertionEnergy = particleEnergyVirial(positions, randomPosition, -1, boxSize, cutOff);
    insertionEnergy += (cutOffEnergyVirial(numberOfParticles + 1, boxSize, cutOffPrefactor) -
                        cutOffEnergyVirial(numberOfParticles, boxSize, cutOffPrefactor));

    // An overlap contributes a weight of zero. The threshold only skips the evaluation of the exponent: exp(-750) is
    // zero in double precision, at every temperature (the comparison is also false for a nan energy). The swap and
    // translation moves need no threshold: an infinite or nan energy is always rejected.
    if (beta * insertionEnergy.energy < 750.0)
    {
      widomWeight += std::exp(-beta * insertionEnergy.energy);
    }
  }

  widomWeight /= 10;
  widomWeights.push_back(widomWeight);
  widomVolumes.push_back(volume);
  widomParticleCounts.push_back(numberOfParticles);
}

void MonteCarlo::run()
{
  // swapProbability and volumeProbability are the cumulative probabilities of the volume and swap moves
  bool volumeMoves = volumeProbability > 0.0;
  bool swapMoves = swapProbability > volumeProbability;
  if (swapMoves && !(pressure > 0.0))
  {
    // in the grand-canonical ensemble the argument pressure is the fugacity of the reservoir: with zero fugacity no
    // particle is ever inserted and every deletion is accepted (the acceptance rule divides by the fugacity)
    throw std::invalid_argument("swap moves (muVT) require a positive pressure, which is the fugacity of the reservoir.");
  }
  if (volumeMoves && !(pressure > 0.0))
  {
    // at zero pressure the partition function of the NPT ensemble diverges: once the particles are beyond the cutoff
    // every expansion is accepted and the volume grows without limit
    throw std::invalid_argument("volume moves (NPT) require a positive pressure.");
  }
  if (swapMoves && volumeMoves)
  {
    // with mu, p and T fixed there is no extensive variable left: the system either evaporates or grows without limit
    throw std::invalid_argument(
        "a single box cannot have both volume and swap moves (mu, p and T are not independent); for two boxes use "
        "runGibbsEnsemble.");
  }

  // every run has its own samples, also if run() is called more than once (the simulation continues from the
  // current configuration)
  pressures.clear();
  driftEnergies.clear();
  energies.clear();
  volumes.clear();
  particleCounts.clear();
  densities.clear();
  widomWeights.clear();
  widomVolumes.clear();
  widomParticleCounts.clear();
  // the move statistics (which also drive the adjustment of the trial moves) are those of this run
  resetMoveStatistics();

  // The radial distribution function is only sampled when the number of particles and the volume are constant
  // (swapProbability is the cumulative probability of the volume and swap moves)
  bool sampleRDF = (swapProbability == 0.0);
  rdfSampler = SampleRDF(numberOfParticles, boxSize, cutOff);

  // Empty movie.pdb and write the initial configuration when running a single-box simulation
  if (outputPDB)
  {
    std::ofstream file("movie.pdb");
    file.close();
    frameNumber = 1;
    writePDB("movie.pdb", positions, boxSize, frameNumber);
    ++frameNumber;
  }

  int prodMovesPerCycle = std::max(20, numberOfParticles);

  // Main simulation loop
  for (cycle = 0; cycle < numberOfInitCycles + numberOfProdCycles; ++cycle)
  {
    // The production consists of the cycles numberOfInitCycles, ..., numberOfInitCycles + numberOfProdCycles - 1
    bool production = cycle >= numberOfInitCycles;

    // At the start of the production: restart the move statistics, so that the reported acceptance ratios
    // are those of the production run (with the final, fixed, maximum displacement and volume change),
    // and fix the number of moves per cycle so cycle-boundary sampling does not depend on instantaneous N.
    if (cycle == numberOfInitCycles)
    {
      resetMoveStatistics();
      prodMovesPerCycle = std::max(20, numberOfParticles);
    }

    int movesThisCycle = production ? prodMovesPerCycle : std::max(20, numberOfParticles);

    // Attempt MC moves
    for (int i = 0; i < movesThisCycle; ++i)
    {
      double rand = uniform();
      if (rand < volumeProbability)
      {
        volumeMove();
      }
      else if (rand < swapProbability)
      {
        swapMove();
        // swapCBMCMove();
      }
      else
      {
        translationMove();
      }
    }

    // The pressure is sampled every 10 production cycles, independent of sampleFrequency (it is cheap, as the
    // virial is kept up to date during the moves): more samples than the energy at the default sampleFrequency of 100
    if (production && (cycle - numberOfInitCycles) % 10 == 0)
    {
      computePressure();
    }
    // The chemical potential (10 Widom test insertions) is measured every production cycle, in all ensembles. In the
    // NVT ensemble it is not always needed, but leaving it out would change the random-number stream, and with that all
    // seeded results.
    if (production)
    {
      computeChemicalPotential();
    }

    // Every sampleFrequency cycles, compute and log properties.
    // In the production the cycles are counted from its start, which gives numberOfProdCycles / sampleFrequency
    // samples. The cycle counter starts at 0 and the samples are taken after the moves of the cycle, i.e. after
    // production cycles 1, sampleFrequency + 1, ... (not after the last one). Likewise, the first adjustment of the
    // maximum displacement and volume change is made after the first initialization cycle; this only affects the
    // initialization. (Changing this schedule would change all seeded results.)
    if ((production ? cycle - numberOfInitCycles : cycle) % sampleFrequency == 0)
    {
      totalEnergyVirial = systemEnergyVirial(positions, boxSize, cutOff, cutOffPrefactor);

      updateMoveStatistics();

      logger.debug(repr());

      // The maximum displacement and volume change are only adjusted during the initialization:
      // changing the trial moves during the production would violate detailed balance.
      if (optimizeMCMoves && !production)
      {
        optimizeMaxDisplacement();
        optimizeVolumeChange();
      }
      // If in production phase, compute observables
      if (production)
      {
        driftEnergies.push_back(runningEnergyVirial.energy - totalEnergyVirial.energy);
        energies.push_back(runningEnergyVirial.energy);
        volumes.push_back(volume);
        particleCounts.push_back(numberOfParticles);
        densities.push_back(numberOfParticles / volume);
        if (sampleRDF)
        {
          rdfSampler.sample(positions);
        }
      }
    }

    // The movie has a frame every sampleFrequency cycles, counted from the initial configuration (frame 1): after
    // cycles sampleFrequency, 2 sampleFrequency, ..., including the final configuration if the total number of cycles
    // is a multiple of sampleFrequency.
    if (outputPDB && (cycle + 1) % sampleFrequency == 0)
    {
      writePDB("movie.pdb", positions, boxSize, frameNumber);
      ++frameNumber;
    }
  }

  // without production cycles the loop never reached the reset above: the moves of the initialization are not
  // reported as the acceptance ratios of the production
  if (numberOfProdCycles == 0) resetMoveStatistics();
  updateMoveStatistics();

  if (volumeMovesTotal > 0.0 && volumeMovesRejectedByCutOff > 0.01 * volumeMovesTotal)
  {
    logger.error(std::to_string(100.0 * volumeMovesRejectedByCutOff / volumeMovesTotal) +
                 " % of the volume moves were rejected because the box would become smaller than 2 * cutOff. "
                 "The volume is biased: use more particles.");
  }

  totalEnergyVirial = systemEnergyVirial(positions, boxSize, cutOff, cutOffPrefactor);
  logger.info(repr());

  // the frames are written every sampleFrequency cycles (in the loop); the file is closed with an END record
  if (outputPDB)
  {
    endPDB("movie.pdb");
  }

  logThermodynamicalAverages();
}

void MonteCarlo::logThermodynamicalAverages(bool gibbsEnsemble)
{
  std::string s;
  std::pair<double, double> avePressure = blockAverage(pressures);
  std::pair<double, double> avePotentialEnergy = blockAverage(energies);
  std::pair<double, double> aveDriftEnergy = blockAverage(driftEnergies);
  std::pair<double, double> aveVolumes = blockAverage(volumes);
  std::pair<double, double> aveParticleCounts = blockAverage(particleCounts);
  std::pair<double, double> aveDensities = blockAverage(densities);

  s += "Thermodynamical averages\n";
  s += "----------------------------\n";
  s += "Pressure                   : " + std::to_string(avePressure.first) + " ± " +
       std::to_string(avePressure.second) + "\n";
  s += "Potential energy           : " + std::to_string(avePotentialEnergy.first) + " ± " +
       std::to_string(avePotentialEnergy.second) + "\n";
  s += "Drift energy               : " + std::to_string(aveDriftEnergy.first) + " ± " +
       std::to_string(aveDriftEnergy.second) + "\n";
  s += "Volume                     : " + std::to_string(aveVolumes.first) + " ± " + std::to_string(aveVolumes.second) +
       "\n";
  s += "Number of particles        : " + std::to_string(aveParticleCounts.first) + " ± " +
       std::to_string(aveParticleCounts.second) + "\n";
  s += "Density                    : " + std::to_string(aveDensities.first) + " ± " +
       std::to_string(aveDensities.second) + "\n";

  // block averaging of the chemical potential (in units Lambda = 1), with the Widom weights volume-weighted,
  // <V exp(-beta dU)> / <V>, which is required when the volume fluctuates. Exactly,
  //   exp(-beta mu) = Q(N + 1) / Q(N) = <V exp(-beta dU)>_N / <N>_{N+1},
  // with <N>_{N+1} the average number of particles in the box after the insertion.
  // NVT, muVT and the Gibbs ensemble: beta mu = ln(<N> / <V>) - ln(<V exp(-beta dU)> / <V>), with the ideal-gas part
  // from the average density. This is exact in the grand-canonical ensemble (<N> does not depend on the insertion).
  // At constant N it is the usual convention, which differs from the chemical potential of the (N+1)-th particle by
  // ln((N + 1) / N). In box i of the Gibbs ensemble <N_i>_{N+1} - <N_i>_N is between 0 and 1. Note that the form
  // beta mu = -ln <(V / (N + 1)) exp(-beta dU)> is wrong when a box is often empty (low loading, the Henry regime):
  // it equals exp(-beta mu) (1 - P_{N+1}(N_i = 0)), so that it underestimates the Henry coefficient.
  // NPT (N fixed, so the box is never empty): beta mu = -ln(<V exp(-beta dU)> / (N + 1)), the exact Widom identity.
  // The ideal-gas part <N> / <V> would give a fugacity that is a factor N / (N + 1) too small for an ideal gas in the
  // NPT ensemble, for which <V> = (N + 1) / (beta p). For the split into an ideal-gas and an excess part the average
  // density <N / V> is used, which is exactly beta p for an ideal gas (<1 / V> = beta p / N), so that the excess
  // chemical potential of an ideal gas is zero (with <N> / <V> it would be kT ln((N + 1) / N)).
  std::vector<double> widomSums(5);
  std::vector<double> widomVolumeSums(5);
  std::vector<double> nptWidomSums(5);
  std::vector<int> widomCounts(5);
  std::vector<double> particleCountSums(5);
  std::vector<double> volumeSums(5);
  std::vector<double> densitySums(5);

  // contiguous blocks as in blockAverage (utils.h) and numpy.array_split: the first size % 5 blocks have one sample more
  // (for a multiple of 5 samples all blocks have the same size)
  size_t blockSize = widomWeights.size() / 5;
  size_t remainder = widomWeights.size() % 5;
  for (size_t i = 0; i < widomWeights.size(); ++i)
  {
    size_t bin = (i < remainder * (blockSize + 1)) ? i / (blockSize + 1)
                                                   : remainder + (i - remainder * (blockSize + 1)) / blockSize;
    widomSums[bin] += widomVolumes[i] * widomWeights[i];
    widomVolumeSums[bin] += widomVolumes[i];
    nptWidomSums[bin] += (widomVolumes[i] / (widomParticleCounts[i] + 1.0)) * widomWeights[i];
    particleCountSums[bin] += widomParticleCounts[i];
    volumeSums[bin] += widomVolumes[i];
    densitySums[bin] += widomParticleCounts[i] / widomVolumes[i];
    ++widomCounts[bin];
  }

  // with fewer than 5 samples at least one of the blocks is empty, and the chemical potential is not-a-number
  bool enoughSamples = widomWeights.size() >= 5;
  if (!enoughSamples)
  {
    s += "(the chemical potential requires at least 5 samples: increase the number of production cycles)\n";
  }

  for (int i = 0; i < 5; ++i)
  {
    double nan = std::numeric_limits<double>::quiet_NaN();
    idealGasChemicalPotentials[i] = enoughSamples ? std::log(particleCountSums[i] / volumeSums[i]) / beta : nan;
    if (!gibbsEnsemble && volumeProbability > 0.0)
    {
      idealGasChemicalPotentials[i] = enoughSamples ? std::log(densitySums[i] / widomCounts[i]) / beta : nan;
      double nptWidomAverage = enoughSamples ? nptWidomSums[i] / widomCounts[i] : nan;
      totalChemicalPotentials[i] = -std::log(nptWidomAverage) / beta;
      excessChemicalPotentials[i] = totalChemicalPotentials[i] - idealGasChemicalPotentials[i];
    }
    else
    {
      double widomAverage = enoughSamples ? widomSums[i] / widomVolumeSums[i] : nan;
      excessChemicalPotentials[i] = -std::log(widomAverage) / beta;
      totalChemicalPotentials[i] = excessChemicalPotentials[i] + idealGasChemicalPotentials[i];
    }
    fugacities[i] = std::exp(beta * totalChemicalPotentials[i]) / beta;
  }

  // a block without a single insertion without overlap (or, for the ideal gas part, without particles) gives the
  // logarithm of zero: the chemical potential is then infinite for that block and its error is not-a-number
  for (int i = 0; enoughSamples && i < 5; ++i)
  {
    // (in an empty NPT box the total is finite but the ideal-gas and excess parts are not)
    if (!std::isfinite(totalChemicalPotentials[i]) || !std::isfinite(idealGasChemicalPotentials[i]) ||
        !std::isfinite(excessChemicalPotentials[i]))
    {
      s += "(the chemical potential could not be determined in at least one of the 5 blocks: no successful Widom "
           "insertions or no particles; increase the number of production cycles)\n";
      break;
    }
  }

  // The reported values are the averages of the 5 block values (the same values that are available in Python, so
  // that the exercises can reproduce them). The chemical potential and the fugacity are nonlinear (convex) functions
  // of the block-averaged Widom weight, so the mean of the block values has a small positive bias of about half the
  // variance of a block value (in units of kT, for the chemical potential), compared to transforming the average over
  // the whole run. This is well within the reported confidence interval unless the blocks are far too short.
  // variance() is the population variance of the 5 blocks, dividing by 4 gives the standard error squared
  double excessChemPotConf95 = 2.776 * std::sqrt(variance(excessChemicalPotentials) / 4);
  double idealChemPotConf95 = 2.776 * std::sqrt(variance(idealGasChemicalPotentials) / 4);
  double totalChemPotConf95 = 2.776 * std::sqrt(variance(totalChemicalPotentials) / 4);
  double fugConf95 = 2.776 * std::sqrt(variance(fugacities) / 4);

  s += "Ideal Chemical potential   : " + std::to_string(average(idealGasChemicalPotentials)) + " ± " +
       std::to_string(idealChemPotConf95) + "\n";
  s += "Excess Chemical potential  : " + std::to_string(average(excessChemicalPotentials)) + " ± " +
       std::to_string(excessChemPotConf95) + "\n";
  s += "Total Chemical potential   : " + std::to_string(average(totalChemicalPotentials)) + " ± " +
       std::to_string(totalChemPotConf95) + "\n";
  s += "Fugacity                   : " + std::to_string(average(fugacities)) + " ± " + std::to_string(fugConf95) + "\n";

  logger.info(s);
}

std::string MonteCarlo::repr()
{
  std::string s;
  EnergyVirial drift = (runningEnergyVirial - totalEnergyVirial);
  // relative drift; the absolute drift if the total is zero (an empty box, or no particles within the cutoff)
  auto relativeDrift = [](double difference, double total) { return (total != 0.0) ? difference / total : difference; };

  s += "Monte Carlo program\n";
  s += "----------------------------\n";
  s += "Number of particles  : " + std::to_string(numberOfParticles) + "\n";
  s += "Temperature          : " + std::to_string(temperature) + "\n";
  s += "Pressure             : " + std::to_string(pressure) + "\n";
  s += "Box length           : " + std::to_string(boxSize) + "\n";
  s += "Volume               : " + std::to_string(volume) + "\n";
  s += "Density              : " + std::to_string(density) + "\n";
  s += "CutOff radius        : " + std::to_string(cutOff) + "\n";
  // tail correction of the whole system (included in the running and total energy below)
  s += "Tail energy          : " +
       std::to_string(cutOffEnergyVirial(numberOfParticles, boxSize, cutOffPrefactor).energy) + "\n";
  s += "Cycles run           : " + std::to_string(cycle) + "\n";
  s += "Max displacement     : " + std::to_string(maxDisplacement) + "\n";
  s += "Translation acc.     : " + std::to_string(translationAcceptance) + "\n";
  if (volumeProbability != 0.0)
  {
    s += "Max volume change    : " + std::to_string(maxVolumeChange) + "\n";
    s += "Volume acc.          : " + std::to_string(volumeAcceptance) + "\n";
  }
  // swapProbability is the cumulative probability of the volume and swap moves
  if (swapProbability > volumeProbability)
  {
    s += "Insertion acc.       : " + std::to_string(insertionAcceptance) + "\n";
    s += "Deletion acc.        : " + std::to_string(deletionAcceptance) + "\n";
  }
  s += "Running energy       : " + std::to_string(runningEnergyVirial.energy) + "\n";
  s += "Total energy         : " + std::to_string(totalEnergyVirial.energy) + "\n";
  s += "Rel. drift energy    : " + std::to_string(relativeDrift(drift.energy, totalEnergyVirial.energy)) + "\n";
  s += "Running virial       : " + std::to_string(runningEnergyVirial.virial) + "\n";
  s += "Total virial         : " + std::to_string(totalEnergyVirial.virial) + "\n";
  s += "Rel. drift virial    : " + std::to_string(relativeDrift(drift.virial, totalEnergyVirial.virial)) + "\n";
  s += "\n";
  return s;
}
