#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

#include "mc.h"

void MonteCarlo::updateMoveStatistics()
{
  // An acceptance ratio is only updated when there are attempts since the last reset: the counters of the translation
  // and volume moves are set to zero by optimizeMaxDisplacement() and optimizeVolumeChange(), and the ratio of the
  // last interval must then not be overwritten with zero (resetMoveStatistics() sets the ratios to zero).
  if (translationAttempted > 0) translationAcceptance = translationAccepted / translationAttempted;
  if (volumeAttempted > 0) volumeAcceptance = volumeAccepted / volumeAttempted;
  if (insertionAttempted > 0) insertionAcceptance = insertionAccepted / insertionAttempted;
  if (deletionAttempted > 0) deletionAcceptance = deletionAccepted / deletionAttempted;
}

void MonteCarlo::resetMoveStatistics()
{
  translationAttempted = 0;
  translationAccepted = 0;
  volumeAttempted = 0;
  volumeAccepted = 0;
  volumeMovesTotal = 0.0;
  volumeMovesRejectedByCutOff = 0.0;
  insertionAttempted = 0;
  insertionAccepted = 0;
  deletionAttempted = 0;
  deletionAccepted = 0;
  translationAcceptance = 0.0;
  volumeAcceptance = 0.0;
  insertionAcceptance = 0.0;
  deletionAcceptance = 0.0;
}

void MonteCarlo::translationMove()
{
  // nothing to move in an empty box (possible in the grand-canonical ensemble)
  if (numberOfParticles == 0)
  {
    return;
  }

  translationAttempted++;
  // Generate random displacement
  // std::min: uniform() can round to 1.0 (LWG 2524)
  int particleIdx = std::min(numberOfParticles - 1, static_cast<int>(uniform() * numberOfParticles));
  double3 displacement = maxDisplacement * (double3{uniform(), uniform(), uniform()} - 0.5);
  double3 trialPosition = positions[particleIdx] + displacement;

  // Calculate old and new energy and virial
  EnergyVirial oldEnergyVirial = particleEnergyVirial(positions, positions[particleIdx], particleIdx, boxSize, cutOff);
  EnergyVirial newEnergyVirial = particleEnergyVirial(positions, trialPosition, particleIdx, boxSize, cutOff);

  // Accept or reject the move based on Metropolis criterion
  if (uniform() < std::exp(-beta * (newEnergyVirial.energy - oldEnergyVirial.energy)))
  {
    translationAccepted++;
    positions[particleIdx] = trialPosition;
    runningEnergyVirial += (newEnergyVirial - oldEnergyVirial);
  }
}

void MonteCarlo::optimizeMaxDisplacement()
{
  // Adjust max displacement to maintain optimal acceptance ratio
  if (translationAttempted > 100)
  {
    double acceptance = translationAccepted / translationAttempted;
    double scaling = std::clamp(2.0 * acceptance, 0.5, 1.5);
    maxDisplacement = std::clamp(scaling * maxDisplacement, 0.0001, 0.49 * boxSize);
    translationAccepted = 0;
    translationAttempted = 0;
  }
}

void MonteCarlo::volumeMove()
{
  volumeAttempted++;
  volumeMovesTotal++;

  // random walk in ln(V): the change in ln(V) is drawn from [-maxVolumeChange / 2, maxVolumeChange / 2]
  double logVolumeChange = (uniform() - 0.5) * maxVolumeChange;

  double newVolume = volume * std::exp(logVolumeChange);
  // used in the acceptance rule (in the exercise version the rule is a stub, hence maybe_unused)
  [[maybe_unused]] double volumeChange = newVolume - volume;

  double newBoxSize = std::cbrt(newVolume);
  double scale = newBoxSize / boxSize;

  // The minimum image convention requires the box to be at least twice the cutoff: such a trial move is rejected.
  // If this happens often, the system wants to be denser than is possible for this number of particles,
  // and the results are biased (a warning is printed at the end of the run).
  // (the negated comparison also rejects a NaN box size)
  if (!(newBoxSize >= 2.0 * cutOff))
  {
    volumeMovesRejectedByCutOff++;
    return;
  }
  // a volume that overflows (only possible for a very large maxVolumeChange) is rejected
  if (!std::isfinite(newVolume))
  {
    return;
  }

  std::vector<double3> trialPositions(positions);
  for (int i = 0; i < numberOfParticles; i++)
  {
    trialPositions[i] *= scale;
  }
  EnergyVirial newEnergyVirial = systemEnergyVirial(trialPositions, newBoxSize, cutOff, cutOffPrefactor);

  // start refactor
  if (uniform() < 0.0)
  // end refactor
  {
    volumeAccepted++;
    positions = trialPositions;
    boxSize = newBoxSize;
    volume = boxSize * boxSize * boxSize;
    density = numberOfParticles / volume;
    runningEnergyVirial = newEnergyVirial;
  }
}

void MonteCarlo::optimizeVolumeChange()
{
  if (volumeAttempted > 100)
  {
    double acceptance = volumeAccepted / volumeAttempted;
    double scaling = std::clamp(2.0 * acceptance, 0.5, 1.5);
    maxVolumeChange = std::clamp(scaling * maxVolumeChange, 0.001, 0.5);
    volumeAccepted = 0;
    volumeAttempted = 0;
  }
}

void MonteCarlo::swapMove()
{
  if (uniform() < 0.5)
  {
    insertionAttempted++;
    // trial insertion of new particle
    double3 newParticle = boxSize * double3{uniform(), uniform(), uniform()};
    EnergyVirial diffEnergyVirial = particleEnergyVirial(positions, newParticle, numberOfParticles, boxSize, cutOff);

    // add increase tail energy (N+1)**2 - N**2
    diffEnergyVirial += (cutOffEnergyVirial(numberOfParticles + 1, boxSize, cutOffPrefactor) -
                         cutOffEnergyVirial(numberOfParticles, boxSize, cutOffPrefactor));

    double Pacc = (pressure * beta * volume / static_cast<double>(numberOfParticles + 1.0)) *
                  std::exp(-beta * diffEnergyVirial.energy);

    if (uniform() < Pacc)
    {
      // accept
      insertionAccepted++;
      runningEnergyVirial += diffEnergyVirial;
      numberOfParticles++;
      density = numberOfParticles / volume;
      positions.push_back(newParticle);
    }
  }
  else
  {
    // a deletion from an empty box is an attempted (and rejected) move
    deletionAttempted++;
    if (numberOfParticles == 0)
    {
      // cannot delete if there are no particles
      return;
    }

    // trial deletion
    int selectedParticle = std::min(numberOfParticles - 1, static_cast<int>(uniform() * numberOfParticles));
    EnergyVirial diffEnergyVirial =
        particleEnergyVirial(positions, positions[selectedParticle], selectedParticle, boxSize, cutOff);
    diffEnergyVirial *= -1.0;

    // removed tail energy
    diffEnergyVirial += (cutOffEnergyVirial(numberOfParticles - 1, boxSize, cutOffPrefactor) -
                         cutOffEnergyVirial(numberOfParticles, boxSize, cutOffPrefactor));

    double Pacc = (numberOfParticles / (pressure * beta * volume)) * std::exp(-beta * diffEnergyVirial.energy);

    if (uniform() < Pacc)
    {
      deletionAccepted++;
      runningEnergyVirial += diffEnergyVirial;
      numberOfParticles--;
      density = numberOfParticles / volume;
      positions.erase(positions.begin() + selectedParticle);
    }
  }
}

// Configurational-bias version of the swap move (Rosenbluth sampling of 10 trial positions for an insertion). It is not
// used by run() (the call is commented out there) and not exposed to Python: an alternative that can be tried in place
// of swapMove().
void MonteCarlo::swapCBMCMove()
{
  int numberOfTrialLocations = 10;

  if (uniform() < 0.5)
  {
    insertionAttempted++;

    // trial insertion of new particle
    std::vector<double3> newParticles(numberOfTrialLocations);
    std::vector<EnergyVirial> trialEnergies(numberOfTrialLocations);
    double sumBoltzmann = 0.0;
    std::vector<double> boltzmannWeights(numberOfTrialLocations);

    // calculate energy and Boltzmann weights for all particles
    for (int i = 0; i < numberOfTrialLocations; i++)
    {
      newParticles[i] = boxSize * double3{uniform(), uniform(), uniform()};
      trialEnergies[i] = particleEnergyVirial(positions, newParticles[i], numberOfParticles, boxSize, cutOff);
      boltzmannWeights[i] = std::exp(-beta * trialEnergies[i].energy);
      sumBoltzmann += boltzmannWeights[i];
    }

    // All trial positions overlap: the acceptance probability is zero. No finite threshold is used here,
    // as the reverse (deletion) move has none either and detailed balance would be violated.
    if (sumBoltzmann == 0.0) return;

    // select
    double x = uniform() * sumBoltzmann;
    double cumulative = 0.0;
    int selectedParticle = -1;

    for (int i = 0; i < numberOfTrialLocations; ++i)
    {
      if (boltzmannWeights[i] > 0.0)
      {
        selectedParticle = i;
        cumulative += boltzmannWeights[i];
        if (x < cumulative)
        {
          break;
        }
      }
    }
    // no trial position with a positive weight (only possible if the weights are not-a-number)
    if (selectedParticle < 0) return;

    // add increase tail energy (N+1)**2 - N**2
    EnergyVirial tailEnergyDifference = (cutOffEnergyVirial(numberOfParticles + 1, boxSize, cutOffPrefactor) -
                                         cutOffEnergyVirial(numberOfParticles, boxSize, cutOffPrefactor));

    double Pacc = (pressure * beta * volume / static_cast<double>(numberOfParticles + 1.0)) * sumBoltzmann /
                  numberOfTrialLocations;
    Pacc *= std::exp(-beta * tailEnergyDifference.energy);

    if (uniform() < Pacc)
    {
      // accept
      insertionAccepted++;
      runningEnergyVirial += (tailEnergyDifference + trialEnergies[selectedParticle]);
      numberOfParticles++;
      density = numberOfParticles / volume;
      positions.push_back(newParticles[selectedParticle]);
    }
  }
  else
  {
    // a deletion from an empty box is an attempted (and rejected) move
    deletionAttempted++;
    if (numberOfParticles == 0)
    {
      // cannot delete if there are no particles
      return;
    }

    // trial deletion
    int selectedParticle = std::min(numberOfParticles - 1, static_cast<int>(uniform() * numberOfParticles));

    std::vector<double3> newParticles(numberOfTrialLocations);
    std::vector<EnergyVirial> trialEnergies(numberOfTrialLocations);
    double sumBoltzmann = 0.0;
    std::vector<double> boltzmannWeights(numberOfTrialLocations);

    newParticles[0] = positions[selectedParticle];

    // calculate energy and Boltzmann weights for all particles
    for (int i = 1; i < numberOfTrialLocations; i++)
    {
      newParticles[i] = boxSize * double3{uniform(), uniform(), uniform()};
    }
    for (int i = 0; i < numberOfTrialLocations; i++)
    {
      // the selected particle is excluded: trialEnergies are computed in the system without it
      trialEnergies[i] = particleEnergyVirial(positions, newParticles[i], selectedParticle, boxSize, cutOff);
      boltzmannWeights[i] = std::exp(-beta * trialEnergies[i].energy);
      sumBoltzmann += boltzmannWeights[i];
    }

    // remove tail energy (N-1)**2 - N**2
    EnergyVirial tailEnergyDifference = (cutOffEnergyVirial(numberOfParticles - 1, boxSize, cutOffPrefactor) -
                                         cutOffEnergyVirial(numberOfParticles, boxSize, cutOffPrefactor));

    // If all Boltzmann weights are zero (the selected particle overlaps, which has zero probability in equilibrium,
    // and so do all other trial positions) the limit of the acceptance probability is used: the deletion is accepted.
    // This avoids a division by zero, and is consistent with the insertion, which can never create such a state.
    bool accept = true;
    if (sumBoltzmann > 0.0)
    {
      double Pacc = (numberOfParticles / (pressure * beta * volume)) * numberOfTrialLocations / sumBoltzmann;
      Pacc *= std::exp(-beta * tailEnergyDifference.energy);
      accept = uniform() < Pacc;
    }

    if (accept)
    {
      deletionAccepted++;
      runningEnergyVirial += (tailEnergyDifference - trialEnergies[0]);
      numberOfParticles--;
      density = numberOfParticles / volume;
      positions.erase(positions.begin() + selectedParticle);
    }
  }
}