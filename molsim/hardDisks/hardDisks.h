#pragma once

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <cmath>
#include <random>
#include <string>
#include <vector>

#include "double2.h"

/**
 * \brief Monte Carlo simulation of hard disks (diameter 1) in a square box in two dimensions.
 *
 * Two schemes are available: the dynamic scheme (trial displacements of single disks, rejected if the disk
 * overlaps) and the static scheme (every configuration is generated from scratch at random positions, and
 * discarded if two disks overlap). The box has either periodic boundaries or hard walls. The radial distribution
 * function is sampled during the production cycles. The random number generator is seeded from
 * std::random_device: every run is different.
 */
struct HardDisks
{
  /// The sampling scheme.
  enum class Method
  {
    Dynamic,  ///< Trial displacements of single disks.
    Static    ///< Every configuration is generated from scratch.
  };

  int numberOfInitCycles;  ///< Number of initialization cycles (no sampling).
  int numberOfProdCycles;  ///< Number of production cycles.
  int numberOfParticles;   ///< Number of disks.
  double maxDisplacement;  ///< Maximum displacement of a trial move (dynamic scheme).
  int sampleFrequency;     ///< The radial distribution function is sampled every sampleFrequency production cycles.
  double boxSize;          ///< Length of the square box, in units of the disk diameter.
  bool periodicBoundary;   ///< Periodic boundaries (true) or hard walls (false).

  Method method;  ///< The sampling scheme (dynamic or static).

  std::vector<double2> positions;  ///< Positions of the disks.

  int numberOfAttemptedMoves{0};  ///< Number of trial moves (dynamic) or generated configurations (static).
  int numberOfAcceptedMoves{0};   ///< Number of accepted moves (dynamic) or configurations without overlap (static).
  double acceptanceRatio{0.0};    ///< numberOfAcceptedMoves / numberOfAttemptedMoves.
  int numberOfSamples{0};         ///< Number of samples of the radial distribution function.

  std::vector<double> rdf;  ///< Histogram of the pair distances (not normalized).
  int rdfBins;              ///< Number of bins of the radial distribution function.
  double delta;             ///< Bin width: half the box length divided by rdfBins.
  double halfBoxSizeSq;     ///< Square of half the box length: the largest distance that is sampled, squared.

  std::random_device rd;   ///< Source of the seed.
  std::mt19937 gen{rd()};  ///< Random number generator.

  /**
   * \brief Sets up the simulation with the disks at randomly selected sites of a lattice without overlaps (a square
   * lattice with unit spacing if the disks fit on it, otherwise a triangular lattice).
   *
   * \param numberOfInitCycles Number of initialization cycles.
   * \param numberOfProdCycles Number of production cycles.
   * \param numberOfParticles Number of disks: at most int(boxSize)^2 on the square lattice, more on the triangular
   *        lattice (see above); an exception is thrown if the disks do not fit.
   * \param maxDisplacement Maximum displacement of a trial move.
   * \param sampleFrequency Number of production cycles between two samples.
   * \param boxSize Length of the box.
   * \param rdfBins Number of bins of the radial distribution function.
   * \param periodicBoundary Periodic boundaries (true) or hard walls (false).
   * \param runStatic Use the static scheme (true) or the dynamic scheme (false).
   */
  HardDisks(int numberOfInitCycles, int numberOfProdCycles, int numberOfParticles, double maxDisplacement,
            int sampleFrequency, double boxSize, int rdfBins, bool periodicBoundary, bool runStatic);

  /// Runs the simulation with the selected scheme.
  void run();
  /// Returns true if a disk at newPosition overlaps with a wall of the box.
  bool checkOverlapWalls(double2& newPosition);
  /// Returns true if a disk at newPosition overlaps with one of the other disks (all except particleIdx).
  bool checkOverlapParticles(double2& newPosition, std::vector<double2>& referencePositions, int particleIdx);
  /// The dynamic scheme: trial displacements of single disks.
  void dynamicRun();
  /// The static scheme: every configuration is generated from scratch.
  void staticRun();
  /// Adds the pair distances of the current configuration to the histogram.
  void sampleRDF();
  /// Returns the normalized radial distribution function g(r) in the bins of width delta (one-dimensional array).
  pybind11::array_t<double> getRDF();
};
