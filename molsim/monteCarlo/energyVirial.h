#pragma once

#include <algorithm>
#include <vector>

#include "double3.h"
#include "utils.h"

/**
 * \brief Represents the energy and virial of a system or particle.
 *
 * The EnergyVirial struct encapsulates the total energy and virial contributions
 * which are used in the calculations of system properties in Monte Carlo simulations.
 */
struct EnergyVirial
{
  double energy;
  double virial;

  /**
   * \brief Constructs an EnergyVirial object with specified energy and virial.
   *
   * \param energy Initial energy value.
   * \param virial Initial virial value.
   */
  EnergyVirial(double energy = 0.0, double virial = 0.0) : energy(energy), virial(virial) {};

  EnergyVirial& operator+=(const EnergyVirial& other)
  {
    this->energy += other.energy;
    this->virial += other.virial;
    return *this;
  };

  EnergyVirial& operator-=(const EnergyVirial& other)
  {
    this->energy -= other.energy;
    this->virial -= other.virial;
    return *this;
  };

    EnergyVirial& operator*=(const double& s)
  {
    this->energy *= s;
    this->virial *= s;
    return *this;
  };
};

static inline EnergyVirial operator-(const EnergyVirial& a, const EnergyVirial& b)
{
  return {a.energy - b.energy, a.virial - b.virial};
};

static inline EnergyVirial operator+(const EnergyVirial& a, const EnergyVirial& b)
{
  return {a.energy + b.energy, a.virial + b.virial};
};

static inline EnergyVirial operator/(const EnergyVirial& a, const EnergyVirial& b)
{
  return {a.energy / b.energy, a.virial / b.virial};
};

/**
 * \brief Calculates the energy and virial for a particle.
 *
 * Computes the energy and virial contributions of a particle at a given position, from its interactions
 * with all other particles within the cutoff (without tail correction).
 *
 * \param positions Positions of all particles.
 * \param particlePosition Position of the particle (not necessarily its current position).
 * \param particleIdx Index of the particle, which is excluded from the sum (use an index outside the range of
 * positions, such as -1, for a new particle).
 * \param boxSize Length of the periodic box.
 * \param cutOff Cutoff radius.
 * \return EnergyVirial object containing energy and virial.
 */
inline EnergyVirial particleEnergyVirial(const std::vector<double3>& positions, const double3& particlePosition,
                                         int particleIdx, const double& boxSize, const double& cutOff)
{
  EnergyVirial particleEnergyVirial;
  double cutOffSquared = cutOff * cutOff;
  // Compute energy and virial contributions from interactions with other particles
  for (int i = 0; i < static_cast<int>(positions.size()); i++)
  {
    if (i != particleIdx)
    {
      double3 dr = particlePosition - positions[i];
      dr = wrap(dr, boxSize);
      double r2 = double3::dot(dr, dr);
      if (r2 < cutOffSquared)
      {
        // r2 is bounded from below, so that (nearly) coinciding particles give a huge but finite energy instead of
        // inf - inf = nan (which would make the sum of the Boltzmann weights of a CBMC move nan)
        double r2i = 1.0 / std::max(r2, 1.0e-20);
        double r6i = r2i * r2i * r2i;

        particleEnergyVirial.energy += 4.0 * (r6i * r6i - r6i);
        particleEnergyVirial.virial += 48.0 * (r6i * r6i - 0.5 * r6i);
      }
    }
  }
  return particleEnergyVirial;
}

/**
 * \brief Calculates the tail correction of the energy and virial.
 *
 * \param numberOfParticles Number of particles.
 * \param boxSize Length of the periodic box.
 * \param cutOffPrefactor Prefactors of the tail corrections, to be multiplied by N^2 / V.
 * \return EnergyVirial object containing the tail energy and virial (the virial as 3 V P_tail).
 */
inline EnergyVirial cutOffEnergyVirial(const int numberOfParticles, const double& boxSize,
                                       const EnergyVirial& cutOffPrefactor)
{
  double volume = boxSize * boxSize * boxSize;
  double cutOffEnergy = cutOffPrefactor.energy * numberOfParticles * numberOfParticles / volume;
  // stored as a virial, i.e. 3 V P_tail, such that virial / (3 V) yields the tail pressure
  double cutOffVirial = 3.0 * cutOffPrefactor.virial * numberOfParticles * numberOfParticles / volume;
  return EnergyVirial(cutOffEnergy, cutOffVirial);
}

/**
 * \brief Calculates the total energy and virial of the system.
 *
 * Computes the total energy and virial contributions of all particles, including the tail corrections.
 *
 * \param positions Positions of all particles.
 * \param boxSize Length of the periodic box.
 * \param cutOff Cutoff radius.
 * \param cutOffPrefactor Prefactors of the tail corrections.
 * \return EnergyVirial object containing total energy and virial.
 */
inline EnergyVirial systemEnergyVirial(const std::vector<double3>& positions, const double& boxSize,
                                       const double& cutOff, const EnergyVirial& cutOffPrefactor)
{
  EnergyVirial systemEnergyVirial;
  for (int i = 0; i < static_cast<int>(positions.size()); i++)
  {
    systemEnergyVirial += particleEnergyVirial(positions, positions[i], i, boxSize, cutOff);
  }
  systemEnergyVirial.energy /= 2.0;
  systemEnergyVirial.virial /= 2.0;

  // Calculate ignored cutoff tail energy and virial
  systemEnergyVirial += cutOffEnergyVirial(static_cast<int>(positions.size()), boxSize, cutOffPrefactor);
  return systemEnergyVirial;
}