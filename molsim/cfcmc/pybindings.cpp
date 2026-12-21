#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <stdexcept>

#include "cfcmc.h"

namespace py = pybind11;
using cfcmc::GrandCanonicalMC;

PYBIND11_MODULE(_cfcmc, m)
{
  m.doc() = "Grand-canonical Monte Carlo with conventional, CBMC, CFCMC and CB/CFCMC insertions";

  // vectorized: these accept a scalar (and then return a float) or a NumPy array of lambda values
  m.def("scalingVDW", py::vectorize(&cfcmc::scalingVDW), py::arg("lambda"));
  m.def("scalingCoulomb", py::vectorize(&cfcmc::scalingCoulomb), py::arg("lambda"));

  py::class_<GrandCanonicalMC>(m, "GrandCanonicalMC")
      .def(py::init<std::array<double, 3>, std::vector<std::array<double, 3>>, std::vector<int>, std::vector<double>,
                    std::vector<double>, std::vector<double>, std::vector<std::array<double, 3>>, std::vector<int>,
                    std::vector<double>, std::vector<double>, double, double, double, double, bool, double, double,
                    double, double, double, double, double, double, int, int, int, int, int, int>(),
           py::arg("boxLengths"), py::arg("frameworkPositions"), py::arg("frameworkTypes"),
           py::arg("frameworkCharges"), py::arg("epsilon"), py::arg("sigma"), py::arg("moleculePositions"),
           py::arg("moleculeTypes"), py::arg("moleculeCharges"), py::arg("moleculeMasses"), py::arg("temperature"),
           py::arg("fugacity"), py::arg("cutOffVDW") = 12.0, py::arg("cutOffCoulomb") = 12.0,
           py::arg("shifted") = true, py::arg("translationProbability") = 0.5,
           py::arg("rotationProbability") = 0.5, py::arg("reinsertionProbability") = 0.5,
           py::arg("swapProbability") = 0.0, py::arg("swapCBMCProbability") = 0.0,
           py::arg("swapCFCMCProbability") = 0.0, py::arg("swapCBCFCMCProbability") = 0.0,
           py::arg("widomProbability") = 0.0, py::arg("numberOfLambdaBins") = 21, py::arg("numberOfBlocks") = 5,
           py::arg("numberOfTrialDirections") = 10, py::arg("optimizeMCMovesEvery") = 2000,
           py::arg("rescaleWangLandauEvery") = 2000, py::arg("seed") = 12)
      .def("initialize", &GrandCanonicalMC::initialize, py::arg("numberOfCycles"))
      .def("equilibrate", &GrandCanonicalMC::equilibrate, py::arg("numberOfCycles"))
      .def("production", &GrandCanonicalMC::production, py::arg("numberOfCycles"),
           py::arg("totalNumberOfProductionCycles"))
      .def("computeTotalEnergies", &GrandCanonicalMC::computeTotalEnergies)
      .def("totalEnergy", &GrandCanonicalMC::totalEnergy)
      .def("currentDUdlambda", &GrandCanonicalMC::currentDUdlambda)
      .def("energyAtLambdaBin", &GrandCanonicalMC::energyAtLambdaBin)
      .def("energiesAtLambdaBin", &GrandCanonicalMC::energiesAtLambdaBin)
      .def("dUdlambdaComponents", &GrandCanonicalMC::dUdlambdaComponents)
      .def("setLambdaBin", &GrandCanonicalMC::setLambdaBin)
      .def("getMoleculePositions", &GrandCanonicalMC::getMoleculePositions)
      .def("setMoleculePositions", &GrandCanonicalMC::setMoleculePositions)
      .def("numberOfIntegerMolecules", &GrandCanonicalMC::numberOfIntegerMolecules)
      .def("moveStatistics", &GrandCanonicalMC::moveStatistics)
      .def_readonly("runningEnergy", &GrandCanonicalMC::runningEnergy)
      .def_readonly("currentLambdaBin", &GrandCanonicalMC::currentLambdaBin)
      .def_readonly("hasFractional", &GrandCanonicalMC::hasFractional)
      .def_readonly("box", &GrandCanonicalMC::box)
      .def_readonly("volume", &GrandCanonicalMC::volume)
      .def_readonly("temperature", &GrandCanonicalMC::temperature)
      .def_readonly("fugacity", &GrandCanonicalMC::fugacity)
      .def_readonly("betaFugacityVolume", &GrandCanonicalMC::betaFugacityVolume)
      .def_readonly("ewaldAlpha", &GrandCanonicalMC::ewaldAlpha)
      .def_readonly("numberOfWaveVectors", &GrandCanonicalMC::numberOfWaveVectors)
      .def_readonly("numberOfLambdaBins", &GrandCanonicalMC::numberOfLambdaBins)
      .def_readonly("numberOfBlocks", &GrandCanonicalMC::numberOfBlocks)
      .def_readonly("stepsPerProductionCycle", &GrandCanonicalMC::stepsPerProductionCycle)
      .def_readonly("maxDisplacement", &GrandCanonicalMC::maxDisplacement)
      .def_readonly("maxRotation", &GrandCanonicalMC::maxRotation)
      .def_readonly("maxLambdaChange", &GrandCanonicalMC::maxLambdaChange)
      .def_property(
          "biasFactors", [](const GrandCanonicalMC &self) { return self.biasFactors; },
          &GrandCanonicalMC::setBiasFactors)
      .def_readonly("blockWeight", &GrandCanonicalMC::blockWeight)
      .def_readonly("blockWeightedLoading", &GrandCanonicalMC::blockWeightedLoading)
      .def_readonly("blockLambdaHistogram", &GrandCanonicalMC::blockLambdaHistogram)
      .def_readonly("blockDUdlambdaSum", &GrandCanonicalMC::blockDUdlambdaSum)
      .def_readonly("blockLambdaZeroLoading", &GrandCanonicalMC::blockLambdaZeroLoading)
      .def_readonly("blockWidomWeight", &GrandCanonicalMC::blockWidomWeight)
      .def_readonly("blockWidomRosenbluth", &GrandCanonicalMC::blockWidomRosenbluth)
      .def_readonly("blockWidomDensity", &GrandCanonicalMC::blockWidomDensity);
}
