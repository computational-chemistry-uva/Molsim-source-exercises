#!/usr/bin/env python

# Grand-canonical Monte Carlo simulation of CO2 in the metal-organic framework Cu-BTC.
# Usage: python run_cb_cfcmc.py [fugacity in Pa] [temperature in K]

import sys
from molsim.cfcmc import AdsorptionMonteCarlo, CuBTC, CO2, pseudoAtomsCO2CuBTC

# change input fugacity/pressure [Pa]
inputFugacity = float(sys.argv[1]) if len(sys.argv) > 1 else 1e3

# change input temperature [K]
temperature = float(sys.argv[2]) if len(sys.argv) > 2 else 200

swapProbability = 0.0
swapCBMCProbability = 0.0
swapCFCMCProbability = 0.0
swapCBCFCMCProbability = 1.0
widomProbability = 1.0

numberOfCycles = 10000
numberOfInitializationCycles = 5000
numberOfEquilibrationCycles = 10000

mc = AdsorptionMonteCarlo(
    CuBTC(),
    CO2(),
    pseudoAtomsCO2CuBTC(),
    temperature=temperature,
    fugacity=inputFugacity,
    translationProbability=0.5,
    rotationProbability=0.5,
    reinsertionProbability=0.5,
    swapProbability=swapProbability,
    swapCBMCProbability=swapCBMCProbability,
    swapCFCMCProbability=swapCFCMCProbability,
    swapCBCFCMCProbability=swapCBCFCMCProbability,
    widomProbability=widomProbability,
    numberOfLambdaBins=41,
)

# initialization, equilibration (in which the bias factors are measured for CFCMC) and production
mc.run(numberOfCycles, numberOfInitializationCycles, numberOfEquilibrationCycles)

print(mc.writeLoadings())
print()
print(mc.writeMCMoveStatistics())
print()
print(mc.writeChemicalPotentials())
