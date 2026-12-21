#pragma once

#include <cmath>
#include <random>
#include <string>
#include <vector>

#include "double3.h"
#include "energyVirial.h"
#include "sample.h"
#include "utils.h"

/**
 * \brief Monte Carlo simulation class for particle systems.
 *
 * The MonteCarlo class encapsulates the Monte Carlo simulation methods and properties
 * for simulating particle interactions in a defined system. It includes system settings,
 * particle positions, energy calculations, and simulation control functions.
 */
struct MonteCarlo
{
  int numberOfParticles;
  double temperature;
  double boxSize;
  int numberOfInitCycles;
  int numberOfProdCycles;
  int sampleFrequency;
  double maxDisplacement;
  double translationProbability;
  double pressure;
  double volumeProbability;
  double maxVolumeChange;
  double swapProbability;
  bool optimizeMCMoves;
  bool outputPDB;

  double cutOff{3.0};
  EnergyVirial cutOffPrefactor;
  double volume;
  double density;
  double beta;

  int cycle{0};
  double translationAttempted{0.0};
  double translationAccepted{0.0};
  double translationAcceptance{0.0};
  double volumeAttempted{0.0};
  double volumeAccepted{0.0};
  double volumeMovesTotal{0.0};             ///< Total number of volume moves (not reset by the optimization).
  double volumeMovesRejectedByCutOff{0.0};  ///< Volume moves rejected because the box would be smaller than 2 * cutOff.
  double volumeAcceptance{0.0};

  double insertionAttempted{0.0};
  double insertionAccepted{0.0};
  double insertionAcceptance{0.0};
  double deletionAttempted{0.0};
  double deletionAccepted{0.0};
  double deletionAcceptance{0.0};

  std::vector<double3> positions;

  int seed;  ///< Seed of the random number generator.
  std::mt19937 mt;
  std::uniform_real_distribution<double> uniform_dist;

  EnergyVirial runningEnergyVirial;
  EnergyVirial totalEnergyVirial;

  double virialPressure{0.0};
  std::vector<double> driftEnergies;
  std::vector<double> pressures;
  std::vector<double> widomWeights;
  std::vector<double> widomVolumes;
  std::vector<double> widomParticleCounts;
  std::vector<double> energies;
  std::vector<double> volumes;
  std::vector<double> particleCounts;
  std::vector<double> densities;

  // block averaged values
  std::vector<double> excessChemicalPotentials;
  std::vector<double> fugacities;
  std::vector<double> idealGasChemicalPotentials;
  std::vector<double> totalChemicalPotentials;

  SampleRDF rdfSampler;  ///< Radial distribution function sampler (only at constant number of particles and volume).

  Logger logger;
  int frameNumber = 1;

  /**
   * \brief Constructs a MonteCarlo simulation object.
   *
   * Initializes the Monte Carlo simulation with the specified parameters.
   *
   * \param numberOfParticles Number of particles in the system.
   * \param numberOfInitCycles Number of initialization cycles.
   * \param numberOfProdCycles Number of production cycles.
   * \param temperature Temperature of the system.
   * \param boxSize Size of the simulation box.
   * \param maxDisplacement Width of the interval of the trial displacements: each component of a displacement is
   * drawn uniformly from [-maxDisplacement / 2, maxDisplacement / 2].
   * \param translationProbability Relative weight of the translation move. The three weights translationProbability,
   * volumeProbability and swapProbability are normalized by their sum: a move is selected with a probability equal to
   * its weight divided by the sum of the three weights. For example, swapProbability = 0.5 with the default
   * translationProbability = 1.0 gives a swap in 1/3 of the moves (not in 1/2).
   * \param optimizeMCMoves Flag whether to optimize maximum displacement and volume change during initialization.
   * \param pressure Pressure to couple to for NPT, also used as the reservoir fugacity for particle swaps.
   * \param volumeProbability Relative weight of the volume move (not negative; see translationProbability).
   * \param maxVolumeChange Width of the interval of the change in ln(V) of a volume move: the change is drawn
   * uniformly from [-maxVolumeChange / 2, maxVolumeChange / 2].
   * \param swapProbability Relative weight of the move that adds or deletes a particle (not negative; see
   * translationProbability).
   * \param sampleFrequency Number of cycles between the samples of the energy, volume, number of particles,
   * density and g(r), and between the frames of the movie. The pressure is sampled every 10 cycles and the chemical
   * potential (Widom insertion) every cycle.
   * \param logLevel Logging level.
   * \param outputPDB Flag whether to write the configurations to the file movie.pdb (default: false). The frames
   * of a simulation with particle swaps have different numbers of atoms and the frames of a simulation with volume
   * moves have different boxes; not all programs can read such a movie (the viewer of the notebooks, pyiraspa,
   * requires a constant number of atoms).
   * \param seed Seed for random number generator.
   * \param fccLattice Flag whether the particles start on a face-centered cubic lattice (requires 4 n^3 particles)
   * instead of on a simple cubic grid.
   */
  MonteCarlo(int numberOfParticles, int numberOfInitCycles, int numberOfProdCycles, double temperature, double boxSize,
             double maxDisplacement, double translationProbability = 1.0, bool optimizeMCMoves = true,
             double pressure = 0.0, double volumeProbability = 0.0, double maxVolumeChange = 1.0,
             double swapProbability = 0.0, int sampleFrequency = 100, int logLevel = 0, bool outputPDB = false,
             int seed = 12, bool fccLattice = false);

  /**
   * \brief Generates a uniform random number between 0 and 1.
   *
   * \return A random double between 0 and 1.
   */
  double uniform() { return uniform_dist(mt); }

  /**
   * \brief Updates the acceptance ratios of the Monte Carlo moves.
   *
   * Helper method that updates all statistics for the Monte Carlo moves based off attempted and accepted numbers.
   */
  void updateMoveStatistics();

  /**
   * \brief Performs a translation move on a particle.
   *
   * Attempts to move a particle to a new position and accepts or rejects based on energy change.
   */
  void translationMove();

  /**
   * \brief Optimizes the maximum displacement based on acceptance rate.
   *
   * Adjusts the maximum displacement to achieve an optimal acceptance rate.
   */
  void optimizeMaxDisplacement();

  /**
   * \brief Resets the counters of attempted and accepted moves.
   *
   * Called at the end of the initialization, so that the acceptance ratios are those of the production run.
   */
  void resetMoveStatistics();

  /**
   * \brief Performs a volume move on the box.
   *
   * Attempts to change the boxSize and accepts or rejects based on energy change.
   */
  void volumeMove();

  /**
   * \brief Optimizes the maximum volume displacement based on acceptance rate.
   *
   * Adjusts the maxvolume change to achieve an optimal acceptance rate.
   */
  void optimizeVolumeChange();

  /**
   * \brief Performs an insertion or deletion move on the box.
   *
   * Attempts to change the particle number and accepts or rejects based on energy change.
   */
  void swapMove();

  /**
   * \brief Performs an insertion or deletion move on the box.
   *
   * Attempts to change the particle number based on configurational bias method and accepts or rejects based on
   * energy change.
   */
  void swapCBMCMove();

  /**
   * \brief Computes the pressure of the system.
   *
   * Calculates the current pressure and records it.
   */
  void computePressure();

  /**
   * \brief Computes the chemical potential of the system.
   *
   * Estimates the chemical potential and records it.
   */
  void computeChemicalPotential();

  /**
   * \brief Runs the Monte Carlo simulation.
   *
   * Executes the simulation for the specified number of cycles.
   */
  void run();

  void logThermodynamicalAverages(bool gibbsEnsemble = false);

  /**
   * \brief Returns a string representation of the Monte Carlo simulation.
   *
   * Provides detailed information about the current state of the simulation.
   *
   * \return A string containing the representation.
   */
  std::string repr();
};