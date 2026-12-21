#include "sample.h"

#include <cmath>
#include <iostream>
#include <vector>

#include "double3.h"
#include "utils.h"

/**
  -------------------------------------------------------------
  -------------            RDF               ------------------
  -------------------------------------------------------------
 */

SampleRDF::SampleRDF(int numberOfParticles, double boxSize, double cutOff)
    : histogram(numberOfBins), numberOfParticles(numberOfParticles), boxSize(boxSize), cutOff(cutOff), r(numberOfBins)
{
  delta = cutOff / static_cast<double>(numberOfBins);
  for (int i = 0; i < numberOfBins; ++i)
  {
    r[i] = (i + 0.5) * delta;
  }
};

void SampleRDF::sample(std::vector<double3>& positions)
{
  ++numberOfSamples;

  // Loop over unique particle pairs
  for (int i = 0; i < numberOfParticles - 1; ++i)
  {
    for (int j = i + 1; j < numberOfParticles; ++j)
    {
      double3 dr = positions[i] - positions[j];
      dr = wrap(dr, boxSize);
      double dist = std::sqrt(double3::dot(dr, dr));
      if (dist < cutOff)
      {
        // rounding in the division can give bin == numberOfBins for a distance just below the cutoff
        int bin = static_cast<int>(dist / delta);
        if (bin >= 0 && bin < numberOfBins)
        {
          histogram[bin] += 2.0;
        }
      }
    }
  }
}

pybind11::array_t<double> SampleRDF::getResults()
{
  std::vector<double> normalizedHistogram(numberOfBins);

  // Function to calculate (i+1)**3 - i**3
  // (evaluated in floating point: the integer expression overflows for a large number of bins)
  auto cubeDifference = [](int i) -> double { return 3.0 * i * (i + 1.0) + 1.0; };

  // Normalization factors
  double volume = boxSize * boxSize * boxSize;
  // Around a given particle there are N - 1 other particles, so the reference density is (N - 1) / V, not N / V:
  // with this g(r) = 1 for uncorrelated particles (an ideal gas) for every N.
  double density = (numberOfParticles - 1) / volume;
  double dV = delta * delta * delta;
  const double PI = 3.14159265358979323846;
  double prefactor = (4.0 * PI / 3.0) * density * dV * numberOfSamples * numberOfParticles;

  for (int i = 0; i < numberOfBins; ++i)
  {
    // without samples or without pairs of particles the RDF is undefined (not-a-number)
    normalizedHistogram[i] = (numberOfSamples > 0 && numberOfParticles > 1)
                                 ? histogram[i] / (cubeDifference(i) * prefactor)
                                 : std::nan("");
  }

  // convert to numpy array
  pybind11::array_t<double> result({static_cast<ssize_t>(numberOfBins), static_cast<ssize_t>(2)});
  auto result_mutable = result.mutable_unchecked<2>();
  for (int i = 0; i < numberOfBins; ++i)
  {
    result_mutable(i, 0) = r[i];
    result_mutable(i, 1) = normalizedHistogram[i];
  }

  return result;
}

/**
  -------------------------------------------------------------
  -------------             MSD              ------------------
  -------------------------------------------------------------
 */

SampleMSD::SampleMSD(int numberOfParticles, double sampleTime)
    : numberOfParticles(numberOfParticles),
      sampleTime(sampleTime),
      sampleCounts(numberOfCorrelationTimes),
      originTimes(maxOriginTimes),
      meanSquareDisplacements(numberOfCorrelationTimes),
      velocityAutocorrelation(numberOfCorrelationTimes),
      velocityAtOrigin(maxOriginTimes, std::vector<double3>(numberOfParticles)),
      positionAtOrigin(maxOriginTimes, std::vector<double3>(numberOfParticles))
{
}

void SampleMSD::sample(std::vector<double3>& unwrappedPositions, std::vector<double3>& velocities)
{
  // Periodically record origin configurations (starting at time == 0 so the first samples are not discarded)
  if (time % resetOriginInterval == 0)
  {
    int originIndex = originTimeCounter % maxOriginTimes;
    originTimes[originIndex] = time;
    ++originTimeCounter;

    std::copy(unwrappedPositions.begin(), unwrappedPositions.end(), positionAtOrigin[originIndex].begin());
    std::copy(velocities.begin(), velocities.end(), velocityAtOrigin[originIndex].begin());
  }

  for (int i = 0; i < std::min(originTimeCounter, maxOriginTimes); ++i)
  {
    int correlationTime = time - originTimes[i];
    if (correlationTime < numberOfCorrelationTimes)
    {
      ++sampleCounts[correlationTime];
      for (int j = 0; j < numberOfParticles; ++j)
      {
        velocityAutocorrelation[correlationTime] += double3::dot(velocities[j], velocityAtOrigin[i][j]);

        // Positions are unwrapped, so no periodic boundary conditions are applied to the displacement
        double3 dr = unwrappedPositions[j] - positionAtOrigin[i][j];
        meanSquareDisplacements[correlationTime] += double3::dot(dr, dr);
      }
    }
  }

  ++time;
}

pybind11::array_t<double> SampleMSD::getResults()
{
  // Only the correlation times that have been sampled are returned: a short run does not reach the
  // longest correlation times, and these would otherwise be 0 / 0.
  int numberOfSampledTimes = 0;
  while (numberOfSampledTimes < numberOfCorrelationTimes && sampleCounts[numberOfSampledTimes] > 0)
  {
    ++numberOfSampledTimes;
  }

  std::vector<double> normalizedMSD(numberOfSampledTimes);
  std::vector<double> normalizedVACF(numberOfSampledTimes);
  std::vector<double> cumulativeVACF(numberOfSampledTimes);

  for (int i = 0; i < numberOfSampledTimes; ++i)
  {
    normalizedMSD[i] = meanSquareDisplacements[i] / (numberOfParticles * static_cast<double>(sampleCounts[i]));
    normalizedVACF[i] = velocityAutocorrelation[i] / (numberOfParticles * static_cast<double>(sampleCounts[i]));

    // Green-Kubo: $D(t) = \frac{1}{3} \int_0^t \langle v(0) \cdot v(t') \rangle dt'$, integrated with the
    // trapezoidal rule (so that D(0) = 0)
    cumulativeVACF[i] =
        (i > 0) ? cumulativeVACF[i - 1] + 0.5 * sampleTime * (normalizedVACF[i - 1] + normalizedVACF[i]) / 3.0 : 0.0;
  }

  pybind11::array_t<double> result({static_cast<ssize_t>(numberOfSampledTimes), static_cast<ssize_t>(5)});
  auto result_mutable = result.mutable_unchecked<2>();
  for (int i = 0; i < numberOfSampledTimes; ++i)
  {
    result_mutable(i, 0) = sampleTime * i;
    result_mutable(i, 1) = normalizedMSD[i];
    // Einstein: $D(t) = \langle r^2(t) \rangle / (6 t)$, not defined at t = 0
    result_mutable(i, 2) = (i > 0) ? normalizedMSD[i] / (6.0 * i * sampleTime) : 0.0;
    result_mutable(i, 3) = normalizedVACF[i];
    result_mutable(i, 4) = cumulativeVACF[i];
  }

  return result;
}
