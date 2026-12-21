#pragma once

// Note: this header is not included in any of the compiled sources and is not exposed to Python. It is a C++ reference
// implementation of the parallel-tempering exchange; the parallel-tempering exercise (day 5) is done in Python.

#include <cmath>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

#include "mc.h"

/**
 * \brief Attempts to exchange the configurations of two systems at different temperatures (parallel tempering).
 *
 * The configurations (the positions and their energies) are exchanged, and every system keeps its own
 * temperature. The samples of a system (energies, pressures, Widom weights, ...) and its maximum displacement
 * therefore always belong to one temperature. Exchanging the temperatures instead would mix samples of
 * different temperatures in the time series of a system.
 *
 * The acceptance rule, min(1, exp[(beta_b - beta_a) (U_b - U_a)]), only contains the energies: the two systems
 * must have the same number of particles and the same box.
 *
 * \return true if the swap is accepted.
 */
inline bool parallelTemperingSwap(MonteCarlo& a, MonteCarlo& b)
{
  if (a.numberOfParticles != b.numberOfParticles || a.boxSize != b.boxSize || a.cutOff != b.cutOff)
  {
    throw std::invalid_argument(
        "parallelTemperingSwap: the systems must have the same number of particles, box size and cutoff.");
  }

  double acc = std::exp((b.beta - a.beta) * (b.runningEnergyVirial.energy - a.runningEnergyVirial.energy));

  if (a.uniform() < acc)
  {
    std::swap(a.positions, b.positions);
    std::swap(a.runningEnergyVirial, b.runningEnergyVirial);
    std::swap(a.totalEnergyVirial, b.totalEnergyVirial);
    return true;
  }
  return false;
}
