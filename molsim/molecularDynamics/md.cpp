#include "md.h"

#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "writePDB.h"

namespace
{
int validateParticleCount(int numberOfParticles)
{
  if (numberOfParticles < 2)
  {
    // with a single particle there are no degrees of freedom left (3 N - 3 = 0) after removing the total momentum
    throw std::invalid_argument("numberOfParticles must be at least 2.");
  }
  return numberOfParticles;
}

// The checks are written as !(value > 0.0) and with std::isfinite, so that a nan (for example a placeholder np.nan)
// or an infinite value is also rejected: every comparison with a nan is false.
double validatePositive(double value, const char* name)
{
  if (!(value > 0.0) || !std::isfinite(value))
  {
    throw std::invalid_argument(std::string(name) + " must be positive (and finite).");
  }
  return value;
}

double validateNonZero(double value, const char* name)
{
  if (value == 0.0 || !std::isfinite(value))
  {
    throw std::invalid_argument(std::string(name) + " must be non-zero (and finite).");
  }
  return value;
}

int validateSampleFrequency(int sampleFrequency)
{
  if (sampleFrequency < 1)
  {
    throw std::invalid_argument("sampleFrequency must be at least 1.");
  }
  return sampleFrequency;
}
}  // namespace

MolecularDynamics::MolecularDynamics(int numberOfParticles, double temperature, double dt, double boxSize,
                                     int numberOfEquilibrationSteps, int numberOfProductionSteps, bool outputPDB,
                                     int sampleFrequency, int logLevel, int seed, bool useNoseHoover,
                                     int noseHooverTimeScaleParameter)
    : numberOfParticles(validateParticleCount(numberOfParticles)),
      temperature(validatePositive(temperature, "temperature")),
      dt(validateNonZero(dt, "dt")),
      boxSize(boxSize),
      numberOfEquilibrationSteps(numberOfEquilibrationSteps),
      numberOfProductionSteps(numberOfProductionSteps),
      sampleFrequency(validateSampleFrequency(sampleFrequency)),
      outputPDB(outputPDB),
      useNoseHoover(useNoseHoover),
      degreesOfFreedom(3 * this->numberOfParticles - 3),
      velocityScaling(this->temperature, degreesOfFreedom),
      noseHoover(this->temperature, degreesOfFreedom,
                 validatePositive(static_cast<double>(noseHooverTimeScaleParameter), "noseHooverTimeScaleParameter") *
                     std::abs(this->dt),
                 // (seed + 1 would overflow for the largest int)
                 this->dt, seed < std::numeric_limits<int>::max() ? seed + 1 : 0),
      positions(this->numberOfParticles),
      momenta(this->numberOfParticles),
      forces(this->numberOfParticles),
      mt(seed),
      uniform_dist(0.0, 1.0),
      normal_dist(0.0, 1.0),
      rdfSampler(this->numberOfParticles, boxSize, cutOff),
      msdSampler(this->numberOfParticles, std::abs(this->dt) * this->sampleFrequency),
      logger(logLevel)

{
  if (numberOfEquilibrationSteps < 0 || numberOfProductionSteps < 0)
  {
    throw std::invalid_argument("numberOfEquilibrationSteps and numberOfProductionSteps cannot be negative.");
  }
  // the step counter is an int (and runs up to the total number of steps + 1): the total has to fit
  if (numberOfEquilibrationSteps >= std::numeric_limits<int>::max() - numberOfProductionSteps)
  {
    throw std::invalid_argument("numberOfEquilibrationSteps + numberOfProductionSteps is too large.");
  }

  // Calculate cutoff radius, cutoff energy, and system properties

  // $U(r_c) = 4.0 * (r_c^{-12} - r_c^{-6})$
  double cutOffi6 = std::pow(cutOff, -6.0);
  cutOffEnergy = 4.0 * (cutOffi6 * cutOffi6 - cutOffi6);

  if (!(boxSize >= 2.0 * cutOff) || !std::isfinite(boxSize))
  {
    throw std::invalid_argument("boxSize must be at least 2 * cutOff (= " + std::to_string(2.0 * cutOff) +
                                ") for the minimum image convention, use more particles.");
  }
  volume = boxSize * boxSize * boxSize;
  density = numberOfParticles / volume;

  // Initialize MD simulation (the state is logged at the end of the initialization)
  logger.info("Class MD created.");

  // Initialize momenta with random Gaussian distribution and compute total momentum
  kineticEnergy = 0.0;
  for (int i = 0; i < numberOfParticles; ++i)
  {
    momenta[i] = double3{normal(), normal(), normal()} * std::sqrt(temperature);
    totalMomentum += momenta[i];
    kineticEnergy += 0.5 * double3::dot(momenta[i], momenta[i]);
  }
  totalMomentum /= static_cast<double>(numberOfParticles);
  logger.debug("(Init) initialized momenta.");

  // Zero total momentum, and compute the kinetic energy of the resulting momenta
  kineticEnergy = 0.0;
  for (int i = 0; i < numberOfParticles; ++i)
  {
    momenta[i] -= totalMomentum;
    kineticEnergy += 0.5 * double3::dot(momenta[i], momenta[i]);
  }
  observedTemperature = 2.0 * kineticEnergy / degreesOfFreedom;
  logger.debug("(Init) Zeroed momentum.");

  latticeInitialization();
  gradientDescent();

  // The state before the first integration step: the total momentum is zero (the average momentum was
  // subtracted above), the pressure also has its kinetic part (gradientDescent only computes the virial part),
  // and the conserved energy is that of the initial configuration.
  // The kinetic part is $\rho k_B T$ with the observed temperature $T = 2 K / (3 N - 3)$: the total momentum is
  // zero, so the kinetic energy has only 3 N - 3 degrees of freedom and $2 K / (3 V)$ would be a factor
  // (1 - 1 / N) too small.
  totalMomentum = double3();
  pressure += density * observedTemperature;
  conservedEnergy = kineticEnergy + potentialEnergy;
  if (useNoseHoover)
  {
    conservedEnergy += noseHoover.getEnergy();
  }

  logger.info("(Init) completed. Final energy: " + std::to_string(potentialEnergy));
  logger.debug(repr());
};

void MolecularDynamics::latticeInitialization()
{
  // Place the particles on a face-centered cubic (fcc) lattice that fills the whole periodic box.
  // The fcc lattice is the crystal structure of the Lennard-Jones solid and has 4 particles per unit cell,
  // so N = 4 n^3 particles (32, 108, 256, 500, ...) give a perfect crystal.

  // $n_cells = \lceil \cbrt{N / 4} \rceil$
  int numCells = static_cast<int>(std::ceil(std::cbrt(static_cast<double>(numberOfParticles) / 4.0) - 1e-9));

  // lattice constant $a = L / n_cells$
  gridSize = boxSize / static_cast<double>(numCells);
  logger.info("numCells " + std::to_string(numCells) + " lattice constant " + std::to_string(gridSize));

  const double3 basis[4] = {double3(0.0, 0.0, 0.0), double3(0.5, 0.5, 0.0), double3(0.5, 0.0, 0.5),
                            double3(0.0, 0.5, 0.5)};

  int counter = 0;
  for (int i = 0; i < numCells; ++i)
  {
    for (int j = 0; j < numCells; ++j)
    {
      for (int k = 0; k < numCells; ++k)
      {
        for (const double3& site : basis)
        {
          if (counter < numberOfParticles)
          {
            // lattice site with a slight random perturbation to break the symmetry
            positions[counter] = double3{(i + site.x + 0.01 * (uniform() - 0.5)) * gridSize,
                                         (j + site.y + 0.01 * (uniform() - 0.5)) * gridSize,
                                         (k + site.z + 0.01 * (uniform() - 0.5)) * gridSize};
            ++counter;
          }
        }
      }
    }
  }
}

void MolecularDynamics::gradientDescent()
{
  // Initialize step size and variables for gradient descent
  // initial step: 20% of the nearest-neighbour distance of the fcc lattice
  double dx = 0.2 * gridSize / std::sqrt(2.0);
  double previousEnergy = 0.0;
  double previousPressure = 0.0;
  std::vector<double3> oldForces(numberOfParticles);
  std::vector<double3> oldPositions(numberOfParticles);

  for (int iteration = 0; iteration < 1000; ++iteration)
  {
    if (iteration == 0)
    {
      // On first step, calculate initial forces and energy
      calculateForceFast();
      previousEnergy = potentialEnergy;
      previousPressure = pressure;
      logger.debug("(Init) initial energy: " + std::to_string(previousEnergy));
    }

    // Save current positions and forces before attempting step
    std::copy(positions.begin(), positions.end(), oldPositions.begin());
    std::copy(forces.begin(), forces.end(), oldForces.begin());

    // Calculate maximum force component to determine scaling factor
    // $F_{max} = max(F_{0x}, F_{0y}, ... F_{Nz})$
    double maxForce = 0.0;
    for (double3& force : forces)
    {
      maxForce = std::max(maxForce, std::abs(force.x));
      maxForce = std::max(maxForce, std::abs(force.y));
      maxForce = std::max(maxForce, std::abs(force.z));
    }
    // no forces (e.g. a dilute gas where all particles are beyond the cutoff): nothing to minimize
    if (maxForce <= 0.0)
    {
      break;
    }

    // $s = dx / F_{max}$
    double scaleGradient = dx / maxForce;

    // Update positions in the direction of forces (gradient descent step)
    // $q_{i+1} = q_i + s * F_i$
    for (int i = 0; i < numberOfParticles; ++i)
    {
      positions[i] += scaleGradient * forces[i];
      positions[i] = wrap(positions[i], boxSize);
    }

    // Recalculate forces and potential energy after position update
    calculateForceFast();

    // Accept or reject the new positions based on energy change, adjust step size accordingly
    if (potentialEnergy < previousEnergy)
    {
      logger.debug("(Init) accepted gradient descent at iteration " + std::to_string(iteration) +
                   " energy difference = " + std::to_string(potentialEnergy - previousEnergy));
      previousEnergy = potentialEnergy;
      previousPressure = pressure;
      dx = std::min(0.5 * boxSize, 1.2 * dx);
    }
    else
    {
      logger.debug("(Init) rejected gradient descent at iteration " + std::to_string(iteration) +
                   " energy difference = " + std::to_string(potentialEnergy - previousEnergy));
      std::copy(oldPositions.begin(), oldPositions.end(), positions.begin());
      std::copy(oldForces.begin(), oldForces.end(), forces.begin());
      // the energy and pressure also have to be those of the restored positions
      potentialEnergy = previousEnergy;
      pressure = previousPressure;
      dx *= 0.1;
    }
  }
  logger.debug(repr());
}

void MolecularDynamics::calculateForceFast()
{
  // Initialize forces to zero and reset potential energy and pressure
  double cutOffSquared = cutOff * cutOff;

  for (int i = 0; i < numberOfParticles; ++i)
  {
    forces[i] = double3();
  }

  potentialEnergy = 0.0;
  pressure = 0.0;

  // Loop over all unique particle pairs to compute interactions
  for (int i = 0; i < numberOfParticles - 1; ++i)
  {
    for (int j = i + 1; j < numberOfParticles; ++j)
    {
      // Calculate minimum image distance between particles
      double3 dr = positions[i] - positions[j];
      dr = wrap(dr, boxSize);

      // Get squared distance $r^2 = (x_i - x_j)^2 + (y_i - y_j)^2 + (z_i - z_j)^2$
      double r2 = double3::dot(dr, dr);

      // If within cutoff radius, compute Lennard-Jones potential and force
      if (r2 < cutOffSquared)
      {
        double r2i = 1.0 / r2;
        double r6i = r2i * r2i * r2i;

        // Update potential energy and pressure
        // $U(r) = 4 (r^{-12} - r^{-6}) - U(r_{c})$
        potentialEnergy += 4.0 * r6i * (r6i - 1.0) - cutOffEnergy;

        // $F(r) \cdot r = -r \frac{\partial U}{\partial r} = 48.0 * (r^{-12} - \frac{1}{2} r^{-6})$
        double virial = 48.0 * r6i * (r6i - 0.5);
        pressure += virial;

        // Add forces to particles i and j
        forces[i] += virial * r2i * dr;
        forces[j] -= virial * r2i * dr;
      }
    }
  }

  // Normalize pressure by dividing by 3 times the volume
  pressure /= 3.0 * volume;
}

void MolecularDynamics::calculateForceSlow()
{
  // Initialize forces to zero and reset potential energy and pressure
  for (int i = 0; i < numberOfParticles; ++i)
  {
    forces[i] = double3();
  }

  potentialEnergy = 0.0;
  pressure = 0.0;

  // Loop over all ordered particle pairs (every pair is visited twice) to compute interactions
  for (size_t i = 0; i < positions.size(); ++i)
  {
    for (size_t j = 0; j < positions.size(); ++j)
    {
      if (i != j)
      {
        // Calculate minimum image distance between particles
        double3 dr = positions[i] - positions[j];
        dr = wrap(dr, boxSize);

        // Get squared distance $r^2 = (x_i - x_j)^2 + (y_i - y_j)^2 + (z_i - z_j)^2$
        double r2 = double3::dot(dr, dr);
        double r = std::sqrt(r2);

        // If within cutoff radius, compute Lennard-Jones potential and force
        if (r < cutOff)
        {
          // Update potential energy and pressure (factor 0.5: every pair is visited twice)
          // $U(r) = 4 (r^{-12} - r^{-6}) - U(r_{c})$
          potentialEnergy += 0.5 * (4.0 * (std::pow(r, -12) - std::pow(r, -6)) - cutOffEnergy);

          // $F(r) \cdot r = -r \frac{\partial U}{\partial r} = 48.0 * (r^{-12} - \frac{1}{2} r^{-6})$
          double virial = 48.0 * (std::pow(r, -12) - 0.5 * std::pow(r, -6));
          pressure += 0.5 * virial;

          // Add force to particle i (the counter-force on j is added when the pair (j, i) is visited)
          forces[i] += virial * dr / r2;
        }
      }
    }
  }

  // Normalize pressure by dividing by 3 times the volume
  pressure /= 3.0 * volume;
}

void MolecularDynamics::thermostat()
{
  if (useNoseHoover)
  {
    noseHoover.scale(momenta, kineticEnergy);
  }
  else
  {
    // only use hard velocity scaling in equilibration when not using Nose Hoover
    // (not at all without equilibration, also not if integrate() is called directly before run())
    // (also not if integrate() is called after run(): 'equilibrating' is only set during the equilibration of run())
    if (equilibrating)
    {
      velocityScaling.scale(momenta, kineticEnergy);
    }
  }
}

void MolecularDynamics::integrate()
{
  // First half step of the Nose-Hoover thermostat (the second half step follows after the velocity-Verlet step)
  if (useNoseHoover)
  {
    noseHoover.scale(momenta, kineticEnergy);
  }

  // Update momenta half step
  // $p(t + 0.5 \Delta t) = p(t) + 0.5 * F(t) * \Delta t$
  for (int i = 0; i < numberOfParticles; ++i)
  {
    momenta[i] += 0.5 * forces[i] * dt;
  }

  // Update positions
  // $q(t + \Delta t) = q(t) + p(t + 0.5 \Delta t) * \Delta t$
  for (int i = 0; i < numberOfParticles; ++i)
  {
    positions[i] += momenta[i] * dt;
  }

  // start refactor
  calculateForceSlow();
  // end refactor

  // Update momenta half step and compute kinetic energy
  kineticEnergy = 0.0;

  // $p(t + \Delta t) = p(t + 0.5 \Delta t) + 0.5 * F(t + \Delta t) * \Delta t$
  for (int i = 0; i < numberOfParticles; ++i)
  {
    momenta[i] += 0.5 * forces[i] * dt;
    kineticEnergy += 0.5 * double3::dot(momenta[i], momenta[i]);
  }
  thermostat();

  // total momentum of the momenta after the thermostat (conserved, so it stays zero up to rounding)
  totalMomentum = double3();
  for (int i = 0; i < numberOfParticles; ++i)
  {
    totalMomentum += momenta[i];
  }

  // (also set here, so that it is up to date when integrate() is called directly from Python)
  observedTemperature = 2.0 * kineticEnergy / degreesOfFreedom;

  // conserved energy, evaluated after the thermostat has rescaled the momenta
  conservedEnergy = kineticEnergy + potentialEnergy;
  if (useNoseHoover)
  {
    conservedEnergy += noseHoover.getEnergy();
  }

  // kinetic part of the pressure (virial part computed in calculateForce): $\rho k_B T$ with the observed
  // temperature $T = 2 K / (3 N - 3)$ (3 N - 3 degrees of freedom, because the total momentum is zero)
  pressure += density * 2.0 * kineticEnergy / degreesOfFreedom;
}

void MolecularDynamics::run()
{
  time.clear();
  observedTemperatures.clear();
  pressures.clear();
  potentialEnergies.clear();
  kineticEnergies.clear();
  conservedEnergies.clear();
  rdfSampler = SampleRDF(numberOfParticles, boxSize, cutOff);
  msdSampler = SampleMSD(numberOfParticles, std::abs(dt) * sampleFrequency);

  // Empty movie.pdb (an existing movie is left untouched if no movie is written) and write the configuration at the
  // start of this run: the first frame is the minimized initial configuration, not the lattice before the minimization.
  // The movie contains both the equilibration and the production.
  if (outputPDB)
  {
    std::ofstream file("movie.pdb");
    file.close();
    frameNumber = 1;
    writePDB("movie.pdb", positions, boxSize, frameNumber);
    ++frameNumber;
  }

  if (numberOfEquilibrationSteps == 0)
  {
    baselineEnergy = kineticEnergy + potentialEnergy + (useNoseHoover ? noseHoover.getEnergy() : 0.0);
  }

  // Main simulation loop: steps 1..numberOfEquilibrationSteps equilibrate,
  // steps numberOfEquilibrationSteps+1..numberOfEquilibrationSteps+numberOfProductionSteps produce samples.
  for (step = 1; step <= numberOfEquilibrationSteps + numberOfProductionSteps; ++step)
  {
    // Update forces and integrate positions and momenta
    equilibrating = step <= numberOfEquilibrationSteps;
    integrate();
    if (step == numberOfEquilibrationSteps) baselineEnergy = conservedEnergy;

    observedTemperature = 2.0 * kineticEnergy / degreesOfFreedom;

    // Log and sample data every sampleFrequency steps
    bool inProduction = step > numberOfEquilibrationSteps;
    int phaseStep = inProduction ? (step - numberOfEquilibrationSteps) : step;
    if (phaseStep % sampleFrequency == 0)
    {
      logger.debug(repr());
      if (outputPDB)
      {
        writePDB("movie.pdb", positions, boxSize, frameNumber);
        ++frameNumber;
      }
      if (inProduction)
      {
        time.push_back(phaseStep * dt);
        observedTemperatures.push_back(observedTemperature);
        pressures.push_back(pressure);
        potentialEnergies.push_back(potentialEnergy);
        kineticEnergies.push_back(kineticEnergy);
        conservedEnergies.push_back(conservedEnergy);

        rdfSampler.sample(positions);
        msdSampler.sample(positions, momenta);
      }
    }
  }

  // the loop ends with step = numberOfEquilibrationSteps + numberOfProductionSteps + 1: the number of steps run
  step = numberOfEquilibrationSteps + numberOfProductionSteps;
  equilibrating = false;

  if (outputPDB)
  {
    endPDB("movie.pdb");
  }

  logThermodynamicalAverages();
}

void MolecularDynamics::logThermodynamicalAverages()
{
  std::string s;
  std::pair<double, double> aveTemperature = blockAverage(observedTemperatures);
  std::pair<double, double> avePressure = blockAverage(pressures);
  std::pair<double, double> avePotentialEnergy = blockAverage(potentialEnergies);
  std::pair<double, double> aveKineticEnergy = blockAverage(kineticEnergies);
  std::pair<double, double> aveConservedEnergy = blockAverage(conservedEnergies);

  // average relative drift of the conserved energy with respect to the start of the production run
  driftEnergy = 0.0;
  for (const double& energy : conservedEnergies)
  {
    driftEnergy += (baselineEnergy != 0.0) ? std::abs((energy - baselineEnergy) / baselineEnergy)
                                           : std::abs(energy - baselineEnergy);
  }
  // without samples (numberOfProductionSteps < sampleFrequency) the drift is undefined, like the block averages
  driftEnergy = conservedEnergies.empty() ? std::numeric_limits<double>::quiet_NaN()
                                          : driftEnergy / static_cast<double>(conservedEnergies.size());

  s += "Thermodynamical averages\n";
  s += "----------------------------\n";
  s += "Temperature          : " + std::to_string(aveTemperature.first) + " ± " +
       std::to_string(aveTemperature.second) + "\n";
  s +=
      "Pressure             : " + std::to_string(avePressure.first) + " ± " + std::to_string(avePressure.second) + "\n";
  s += "Potential energy     : " + std::to_string(avePotentialEnergy.first) + " ± " +
       std::to_string(avePotentialEnergy.second) + "\n";
  s += "Kinetic energy       : " + std::to_string(aveKineticEnergy.first) + " ± " +
       std::to_string(aveKineticEnergy.second) + "\n";
  s += "Conserved energy     : " + std::to_string(aveConservedEnergy.first) + " ± " +
       std::to_string(aveConservedEnergy.second) + "\n";
  s += "Drift energy         : " + std::to_string(driftEnergy) + "\n";

  logger.info(s);
}

std::string MolecularDynamics::repr()
{
  std::string s;
  s += "Molecular Dynamics program\n";
  s += "----------------------------\n";
  s += "Number of particles  : " + std::to_string(numberOfParticles) + "\n";
  s += "Temperature          : " + std::to_string(temperature) + "\n";
  s += "delta t              : " + std::to_string(dt) + "\n";
  s += "Box length           : " + std::to_string(boxSize) + "\n";
  s += "Density              : " + std::to_string(density) + "\n";
  s += "CutOff radius        : " + std::to_string(cutOff) + "\n";
  s += "CutOff energy        : " + std::to_string(cutOffEnergy) + "\n";
  s += "Steps run            : " + std::to_string(step) + "\n";
  s += "Observed temperature : " + std::to_string(observedTemperature) + "\n";
  s += "Pressure             : " + std::to_string(pressure) + "\n";
  s += "Potential energy     : " + std::to_string(potentialEnergy) + "\n";
  s += "Kinetic energy       : " + std::to_string(kineticEnergy) + "\n";
  s += "Conserved energy     : " + std::to_string(conservedEnergy) + "\n";
  if (useNoseHoover)
  {
    s += "Thermostat energy    : " + std::to_string(noseHoover.getEnergy()) + "\n";
  }
  if (step > numberOfEquilibrationSteps)
  {
    double drift = (baselineEnergy != 0.0) ? std::abs((conservedEnergy - baselineEnergy) / baselineEnergy)
                                           : std::abs(conservedEnergy - baselineEnergy);
    s += "Drift energy         : " + std::to_string(drift) + "\n";
  }
  s += "\n";
  return s;
}
