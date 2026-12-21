#include "thermostats.h"

#include <cmath>
#include <stdexcept>

VelocityScaling::VelocityScaling(double temperature, int degreesOfFreedom)
    : temperature(temperature), degreesOfFreedom(degreesOfFreedom)
{
}

void VelocityScaling::scale(std::vector<double3>& velocities, double& kineticEnergy)
{
  if (kineticEnergy <= 0.0)
  {
    return;
  }

  // $s = \sqrt{T * g / (2K)}$
  double velocityScaling = std::sqrt(temperature * degreesOfFreedom / (2.0 * kineticEnergy));

  // $v(t) = s * v'(t)$
  for (size_t i = 0; i < velocities.size(); ++i)
  {
    velocities[i] *= velocityScaling;
  }
  kineticEnergy *= velocityScaling * velocityScaling;
}

NoseHooverNVT::NoseHooverNVT(double temperature, int degreesOfFreedom, double timescaleParameter, double timeStep,
                             int seed)
    : temperature(temperature),
      degreesOfFreedom(degreesOfFreedom),
      timescaleParameter(timescaleParameter),
      timeStep(timeStep),
      mt(seed),
      normal_dist(0.0, 1.0)
{
  // !(x > 0.0) also rejects a nan, and std::isfinite an infinite value
  if (!(temperature > 0.0) || !std::isfinite(temperature) || degreesOfFreedom <= 0 || !(timescaleParameter > 0.0) ||
      !std::isfinite(timescaleParameter) || !std::isfinite(timeStep))
  {
    throw std::invalid_argument("NoseHooverNVT requires positive temperature, degreesOfFreedom, and timescaleParameter.");
  }

  // $Q = g k_B T \tau^2$
  thermostatMass = degreesOfFreedom * temperature * timescaleParameter * timescaleParameter;

  // $\zeta(0) = N(0, 1) * \sqrt{T / Q}$
  thermostatVelocity = normal_dist(mt) * std::sqrt(temperature / thermostatMass);
}

void NoseHooverNVT::scale(std::vector<double3>& velocities, double& kineticEnergy)
{
  // Time-reversible propagation of the thermostat over half a time step, $\delta t = \Delta t / 2$.
  // It is applied before and after the velocity-Verlet step (symmetric Trotter splitting, Martyna et al. 1996),
  // and is itself symmetric: half an update of $\zeta$, the scaling of the velocities, half an update of $\zeta$.
  double halfTimeStep = 0.5 * timeStep;

  // $\dot{\zeta} = \frac{2K - g k_B T}{Q}$
  thermostatForce = (2.0 * kineticEnergy - degreesOfFreedom * temperature) / thermostatMass;

  // $\zeta(t + \delta t / 2) = \zeta(t) + \dot{\zeta}(t) \delta t / 2$
  thermostatVelocity += 0.5 * thermostatForce * halfTimeStep;

  // $s = \exp(-\zeta \delta t)$
  double velocityScaling = std::exp(-thermostatVelocity * halfTimeStep);

  // $\eta(t + \delta t) = \eta(t) + \zeta \delta t$
  thermostatPosition += thermostatVelocity * halfTimeStep;

  // $v(t) = s * v'(t)$
  for (size_t i = 0; i < velocities.size(); ++i)
  {
    velocities[i] *= velocityScaling;
  }
  kineticEnergy *= velocityScaling * velocityScaling;

  // recompute the force on the thermostat with the scaled velocities
  // $\zeta(t + \delta t) = \zeta(t + \delta t / 2) + \dot{\zeta}(t + \delta t) \delta t / 2$
  thermostatForce = (2.0 * kineticEnergy - degreesOfFreedom * temperature) / thermostatMass;
  thermostatVelocity += 0.5 * thermostatForce * halfTimeStep;
}

double NoseHooverNVT::getEnergy()
{
  // $E_{NH} = \frac{1}{2} Q \zeta^2 + g k_B T \eta$
  return 0.5 * thermostatMass * thermostatVelocity * thermostatVelocity +
         degreesOfFreedom * temperature * thermostatPosition;
}