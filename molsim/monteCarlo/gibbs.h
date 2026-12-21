#pragma once

#include "mc.h"

/**
 * \brief Volume exchange between the two boxes of the Gibbs ensemble at constant total volume.
 *
 * A random walk is made in ln(V_A / V_B), with a step drawn from [-maxVolumeChange / 2, maxVolumeChange / 2] (the
 * value of systemA). The particle positions of both boxes are scaled with the box lengths. A trial move for which
 * one of the boxes would become smaller than twice the cutoff is rejected (and counted in
 * volumeMovesRejectedByCutOff).
 */
void gibbsVolumeMove(MonteCarlo& systemA, MonteCarlo& systemB);
/**
 * \brief Transfer of a randomly selected particle of systemA to a random position in systemB.
 *
 * Counted as a deletion for systemA and an insertion for systemB. A transfer out of an empty box is rejected.
 */
void gibbsSwapMove(MonteCarlo& systemA, MonteCarlo& systemB);
/**
 * \brief Gibbs-ensemble simulation of two coupled boxes (volume exchange and particle transfers).
 *
 * The settings of systemA (numberOfInitCycles, numberOfProdCycles, sampleFrequency, the move probabilities and
 * maxVolumeChange) drive the coupled simulation. systemB must have the same cycle counts and sampleFrequency (an
 * std::invalid_argument is thrown otherwise); its move probabilities are replaced by those of systemA.
 */
void runGibbsEnsemble(MonteCarlo& systemA, MonteCarlo& systemB);