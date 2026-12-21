#include "gibbs.h"
#include "writePDB.h"


#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>
#include <random>

void gibbsVolumeMove(MonteCarlo& systemA, MonteCarlo& systemB)
{
  systemA.volumeAttempted++;
  systemB.volumeAttempted++;
  systemA.volumeMovesTotal++;
  systemB.volumeMovesTotal++;

  double volumeA = systemA.volume;
  double volumeB = systemB.volume;
  double numberOfParticlesA = systemA.numberOfParticles;
  double numberOfParticlesB = systemB.numberOfParticles;
  double beta = systemA.beta;

  double totalVolume = volumeA + volumeB;

  double logVolumeRatio = std::log(volumeA / volumeB);
  double deltaVolume = (systemA.uniform() - 0.5) * systemA.maxVolumeChange;
  double newLogVolumeRatio = logVolumeRatio + deltaVolume;
  double newVolumeRatio = std::exp(newLogVolumeRatio);

  double newVolumeA = totalVolume * newVolumeRatio / (1.0 + newVolumeRatio);
  double newVolumeB = totalVolume - newVolumeA;

  double newBoxLengthA = std::cbrt(newVolumeA);
  double newBoxLengthB = std::cbrt(newVolumeB);

  // The minimum image convention requires both boxes to be at least twice the cutoff: such a trial move is rejected.
  // If this happens often the results are biased (a warning is printed at the end of the run).
  // This includes a box that collapses to zero volume (for a large |newLogVolumeRatio| the volume fraction rounds to
  // 0 or 1), and, because the comparisons are negated, the NaN volumes that result when exp(newLogVolumeRatio)
  // overflows (inf / inf).
  if (!(newBoxLengthA >= 2.0 * systemA.cutOff) || !(newBoxLengthB >= 2.0 * systemB.cutOff))
  {
    systemA.volumeMovesRejectedByCutOff++;
    systemB.volumeMovesRejectedByCutOff++;
    return;
  }

  double scaleA = newBoxLengthA / systemA.boxSize;
  double scaleB = newBoxLengthB / systemB.boxSize;

  std::vector<double3> newPositionsA(systemA.positions);
  std::vector<double3> newPositionsB(systemB.positions);

  for (auto& pos : newPositionsA)
  {
    pos *= scaleA;
  }
  for (auto& pos : newPositionsB)
  {
    pos *= scaleB;
  }

  EnergyVirial newEnergyVirialA =
      systemEnergyVirial(newPositionsA, newBoxLengthA, systemA.cutOff, systemA.cutOffPrefactor);
  EnergyVirial newEnergyVirialB =
      systemEnergyVirial(newPositionsB, newBoxLengthB, systemB.cutOff, systemB.cutOffPrefactor);

  double deltaEnergyA = newEnergyVirialA.energy - systemA.runningEnergyVirial.energy;
  double deltaEnergyB = newEnergyVirialB.energy - systemB.runningEnergyVirial.energy;

  double prefactorA = (numberOfParticlesA + 1.0) * std::log(newVolumeA / volumeA);
  double prefactorB = (numberOfParticlesB + 1.0) * std::log(newVolumeB / volumeB);

  double Pacc = std::exp(prefactorA + prefactorB - beta * (deltaEnergyA + deltaEnergyB));

  if (systemA.uniform() < Pacc)
  {
    systemA.volumeAccepted++;
    systemB.volumeAccepted++;

    systemA.positions.swap(newPositionsA);
    systemB.positions.swap(newPositionsB);

    systemA.boxSize = newBoxLengthA;
    systemB.boxSize = newBoxLengthB;

    systemA.volume = newVolumeA;
    systemB.volume = newVolumeB;

    systemA.density = numberOfParticlesA / newVolumeA;
    systemB.density = numberOfParticlesB / newVolumeB;

    systemA.runningEnergyVirial = newEnergyVirialA;
    systemB.runningEnergyVirial = newEnergyVirialB;
  }
}

void gibbsSwapMove(MonteCarlo& systemA, MonteCarlo& systemB)
{
  double volumeA = systemA.volume;
  double volumeB = systemB.volume;
  int numberOfParticlesA = systemA.numberOfParticles;
  int numberOfParticlesB = systemB.numberOfParticles;
  double beta = systemA.beta;

  // a transfer out of an empty box is an attempted (and rejected) move
  systemA.deletionAttempted++;
  systemB.insertionAttempted++;

  if (numberOfParticlesA == 0) return;

  // std::min: uniform() can round to 1.0 (LWG 2524)
  int selectedParticle = std::min(numberOfParticlesA - 1, static_cast<int>(systemA.uniform() * numberOfParticlesA));
  double3 oldPosition = systemA.positions[selectedParticle];
  double3 newPosition = systemB.boxSize * double3{systemA.uniform(), systemA.uniform(), systemA.uniform()};

  EnergyVirial energyDifferenceA =
      particleEnergyVirial(systemA.positions, oldPosition, selectedParticle, systemA.boxSize, systemA.cutOff);
  energyDifferenceA *= -1.0;
  energyDifferenceA += (cutOffEnergyVirial(numberOfParticlesA - 1, systemA.boxSize, systemA.cutOffPrefactor) -
                        cutOffEnergyVirial(numberOfParticlesA, systemA.boxSize, systemA.cutOffPrefactor));

  EnergyVirial energyDifferenceB =
      particleEnergyVirial(systemB.positions, newPosition, numberOfParticlesB, systemB.boxSize, systemB.cutOff);
  energyDifferenceB += (cutOffEnergyVirial(numberOfParticlesB + 1, systemB.boxSize, systemB.cutOffPrefactor) -
                        cutOffEnergyVirial(numberOfParticlesB, systemB.boxSize, systemB.cutOffPrefactor));

  double deltaEnergy = energyDifferenceA.energy + energyDifferenceB.energy;
  double prefactor = static_cast<double>(numberOfParticlesA) * volumeB /
                     ((static_cast<double>(numberOfParticlesB) + 1.0) * volumeA);
  double Pacc = prefactor * std::exp(-beta * deltaEnergy);

  if (systemA.uniform() < Pacc)
  {
    systemA.deletionAccepted++;
    systemB.insertionAccepted++;

    systemA.runningEnergyVirial += energyDifferenceA;
    systemB.runningEnergyVirial += energyDifferenceB;

    systemA.numberOfParticles--;
    systemB.numberOfParticles++;

    systemA.density = systemA.numberOfParticles / systemA.volume;
    systemB.density = systemB.numberOfParticles / systemB.volume;

    systemA.positions.erase(systemA.positions.begin() + selectedParticle);
    systemB.positions.push_back(newPosition);
  }
}

void runGibbsEnsemble(MonteCarlo& systemA, MonteCarlo& systemB)
{
  // the same object for both boxes would be changed twice by every volume and swap move
  if (&systemA == &systemB) throw std::invalid_argument("Gibbs ensemble requires two different boxes.");

  // (a relative tolerance: the moves that couple the boxes use the temperature of systemA)
  if (std::abs(systemA.temperature - systemB.temperature) >
      1e-8 * std::max(std::abs(systemA.temperature), std::abs(systemB.temperature)))
    throw std::runtime_error("Gibbs ensemble requires both boxes at the same temperature.");

  if (std::abs(systemA.cutOff - systemB.cutOff) > 1e-8)
    throw std::runtime_error("Gibbs ensemble requires both boxes to use the same cutOff.");

  // The coupled simulation is driven by the settings of systemA: its cycle counts, sampleFrequency and move
  // probabilities (and maxVolumeChange) are used for both boxes. The cycle counts and the sampling must be the same.
  if (systemA.numberOfInitCycles != systemB.numberOfInitCycles ||
      systemA.numberOfProdCycles != systemB.numberOfProdCycles || systemA.sampleFrequency != systemB.sampleFrequency)
  {
    throw std::invalid_argument(
        "Gibbs ensemble: both boxes must have the same numberOfInitCycles, numberOfProdCycles and sampleFrequency "
        "(the settings of systemA are used for the coupled simulation).");
  }
  if (systemA.volumeProbability != systemB.volumeProbability || systemA.swapProbability != systemB.swapProbability)
  {
    systemA.logger.info(
        "Gibbs ensemble: the move probabilities of systemA are used for both boxes (those of systemB are replaced).");
    // systemB reports the statistics of the moves that are actually done (repr shows the volume and swap moves only
    // if their probabilities are non-zero)
    systemB.volumeProbability = systemA.volumeProbability;
    systemB.swapProbability = systemA.swapProbability;
  }

  int totalNumberOfParticles = systemA.numberOfParticles + systemB.numberOfParticles;

  // Both boxes have their own random number generator. With the same seed (the default seed is 12 for both) the two
  // generators produce the same sequence, so that every random number used by box B (its translations, Widom
  // insertions and B -> A swaps) would be a replay of one used earlier by box A: the streams are then correlated.
  // This is also the case if the boxes have different numbers of particles: the generators are then at different
  // positions of the same sequence (the constructor uses three random numbers per particle), so the seeds are compared
  // and not only the states. Box B then gets a different state, derived from the generator of box A.
  if (systemA.seed == systemB.seed || systemA.mt == systemB.mt)
  {
    unsigned int derivedSeed = static_cast<unsigned int>(systemA.mt());
    std::seed_seq seedSequence{derivedSeed, 0x9e3779b9u};
    systemB.mt.seed(seedSequence);
    // box B has its own stream from now on (also in a following call for the same boxes)
    systemB.seed = static_cast<int>(derivedSeed ^ 0x9e3779b9u);
    if (systemB.seed == systemA.seed) systemB.seed = ~systemA.seed;
  }

  // every run has its own samples, also if the function is called more than once for the same boxes
  for (MonteCarlo* system : {&systemA, &systemB})
  {
    system->pressures.clear();
    system->driftEnergies.clear();
    system->energies.clear();
    system->volumes.clear();
    system->particleCounts.clear();
    system->densities.clear();
    system->widomWeights.clear();
    system->widomVolumes.clear();
    system->widomParticleCounts.clear();
    // the radial distribution function is not sampled in the Gibbs ensemble: remove the one of an earlier run()
    system->rdfSampler = SampleRDF(system->numberOfParticles, system->boxSize, system->cutOff);
    // the move statistics (which also drive the adjustment of the trial moves) are those of this run
    system->resetMoveStatistics();
  }

  // Empty the movie files and write the initial configurations (MODEL 1)
  if (systemA.outputPDB)
  {
    std::ofstream file("movie_systemA.pdb");
    file.close();
    systemA.frameNumber = 1;
    writePDB("movie_systemA.pdb", systemA.positions, systemA.boxSize, systemA.frameNumber);
    systemA.frameNumber++;
  }
  if (systemB.outputPDB)
  {
    std::ofstream file("movie_systemB.pdb");
    file.close();
    systemB.frameNumber = 1;
    writePDB("movie_systemB.pdb", systemB.positions, systemB.boxSize, systemB.frameNumber);
    systemB.frameNumber++;
  }

  for (int cycle = 0; cycle < systemA.numberOfInitCycles + systemA.numberOfProdCycles; ++cycle)
  {
    systemA.cycle = cycle;
    systemB.cycle = cycle;

    // The production consists of the cycles numberOfInitCycles, ..., numberOfInitCycles + numberOfProdCycles - 1
    bool production = cycle >= systemA.numberOfInitCycles;

    // At the start of the production: restart the move statistics, so that the reported acceptance ratios
    // are those of the production run (with the final, fixed, maximum displacement and volume change)
    if (cycle == systemA.numberOfInitCycles)
    {
      systemA.resetMoveStatistics();
      systemB.resetMoveStatistics();
    }

    for (int move = 0; move < std::max(20, totalNumberOfParticles); ++move)
    {
      double p = systemA.uniform();
      if (p < systemA.volumeProbability)
      {
        gibbsVolumeMove(systemA, systemB);
      }
      else if (p < systemA.swapProbability)
      {
        // account for move asymmetry
        if (systemA.uniform() < 0.5)
        {
          gibbsSwapMove(systemA, systemB);
        }
        else
        {
          gibbsSwapMove(systemB, systemA);
        }
      }
      else
      {
        double q = systemA.uniform() * totalNumberOfParticles;
        if (q < systemA.numberOfParticles)
        {
          systemA.translationMove();
        }
        else
        {
          systemB.translationMove();
        }
      }
    }

    // as in MonteCarlo::run, the pressure is sampled every 10 production cycles, independent of sampleFrequency
    if (production && (cycle - systemA.numberOfInitCycles) % 10 == 0)
    {
      systemA.computePressure();
      systemB.computePressure();
    }
    if (production)
    {
      systemA.computeChemicalPotential();
      systemB.computeChemicalPotential();
    }
    // as in MonteCarlo::run: samples after production cycles 1, sampleFrequency + 1, ... (the counter starts at 0),
    // and the first adjustment of the trial moves after the first initialization cycle
    if ((production ? cycle - systemA.numberOfInitCycles : cycle) % systemA.sampleFrequency == 0)
    {
      systemA.totalEnergyVirial =
          systemEnergyVirial(systemA.positions, systemA.boxSize, systemA.cutOff, systemA.cutOffPrefactor);
      systemB.totalEnergyVirial =
          systemEnergyVirial(systemB.positions, systemB.boxSize, systemB.cutOff, systemB.cutOffPrefactor);

      systemA.updateMoveStatistics();
      systemB.updateMoveStatistics();

      systemA.logger.debug("System A:\n" + systemA.repr());
      systemB.logger.debug("System B:\n" + systemB.repr());
      // The maximum displacement and volume change are only adjusted during the initialization:
      // changing the trial moves during the production would violate detailed balance.
      // Note: systemA's cycle counts, move probabilities, and maxVolumeChange drive the coupled simulation
      // (gibbsVolumeMove uses systemA.maxVolumeChange), so only systemA optimizes its volume change.
      if (systemA.optimizeMCMoves && !production)
      {
        systemA.optimizeMaxDisplacement();
        systemA.optimizeVolumeChange();
        // keep the (unused) value of systemB equal, so that both systems report the volume change that is used
        systemB.maxVolumeChange = systemA.maxVolumeChange;
      }
      if (systemB.optimizeMCMoves && !production)
      {
        systemB.optimizeMaxDisplacement();
      }

      if (production)
      {
        systemA.driftEnergies.push_back(systemA.runningEnergyVirial.energy - systemA.totalEnergyVirial.energy);
        systemA.energies.push_back(systemA.runningEnergyVirial.energy);
        systemA.volumes.push_back(systemA.volume);
        systemA.particleCounts.push_back(systemA.numberOfParticles);
        systemA.densities.push_back(systemA.density);

        systemB.driftEnergies.push_back(systemB.runningEnergyVirial.energy - systemB.totalEnergyVirial.energy);
        systemB.energies.push_back(systemB.runningEnergyVirial.energy);
        systemB.volumes.push_back(systemB.volume);
        systemB.particleCounts.push_back(systemB.numberOfParticles);
        systemB.densities.push_back(systemB.density);
      }
    }

    // as in MonteCarlo::run, the movies have a frame every sampleFrequency cycles, counted from the initial
    // configurations (frame 1)
    if ((cycle + 1) % systemA.sampleFrequency == 0)
    {
      if (systemA.outputPDB)
      {
        writePDB("movie_systemA.pdb", systemA.positions, systemA.boxSize, systemA.frameNumber);
        systemA.frameNumber++;
      }
      if (systemB.outputPDB)
      {
        writePDB("movie_systemB.pdb", systemB.positions, systemB.boxSize, systemB.frameNumber);
        systemB.frameNumber++;
      }
    }
  }

  systemA.cycle = systemA.numberOfInitCycles + systemA.numberOfProdCycles;
  systemB.cycle = systemA.cycle;

  // (without production cycles the statistics of the initialization are not reported as those of the production)
  if (systemA.numberOfProdCycles == 0)
  {
    systemA.resetMoveStatistics();
    systemB.resetMoveStatistics();
  }
  systemA.updateMoveStatistics();
  systemB.updateMoveStatistics();

  systemA.totalEnergyVirial =
      systemEnergyVirial(systemA.positions, systemA.boxSize, systemA.cutOff, systemA.cutOffPrefactor);
  systemB.totalEnergyVirial =
      systemEnergyVirial(systemB.positions, systemB.boxSize, systemB.cutOff, systemB.cutOffPrefactor);

  systemA.logger.info("System A:\n" + systemA.repr());
  systemB.logger.info("System B:\n" + systemB.repr());

  // the frames are written every sampleFrequency cycles (in the loop); the files are closed with an END record
  if (systemA.outputPDB)
  {
    endPDB("movie_systemA.pdb");
  }
  if (systemB.outputPDB)
  {
    endPDB("movie_systemB.pdb");
  }

  systemA.logThermodynamicalAverages(true);
  systemB.logThermodynamicalAverages(true);

  if (systemA.volumeMovesTotal > 0.0 && systemA.volumeMovesRejectedByCutOff > 0.01 * systemA.volumeMovesTotal)
  {
    systemA.logger.error(
        std::to_string(100.0 * systemA.volumeMovesRejectedByCutOff / systemA.volumeMovesTotal) +
        " % of the volume moves were rejected because one of the boxes would become smaller than 2 * cutOff. "
        "The volumes are biased: use more particles.");
  }
}