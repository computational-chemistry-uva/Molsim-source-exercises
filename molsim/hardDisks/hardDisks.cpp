#include "hardDisks.h"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

HardDisks::HardDisks(int numberOfInitCycles, int numberOfProdCycles, int numberOfParticles, double maxDisplacement,
                     int sampleFrequency, double boxSize, int rdfBins, bool periodicBoundary, bool runStatic)
    : numberOfInitCycles(numberOfInitCycles),
      numberOfProdCycles(numberOfProdCycles),
      numberOfParticles(numberOfParticles),
      maxDisplacement(maxDisplacement),
      sampleFrequency(sampleFrequency),
      boxSize(boxSize),
      periodicBoundary(periodicBoundary),
      rdfBins(rdfBins)
{
  if (numberOfParticles < 1)
  {
    throw std::invalid_argument("numberOfParticles must be at least 1.");
  }
  if (numberOfInitCycles < 0 || numberOfProdCycles < 0)
  {
    throw std::invalid_argument("numberOfInitCycles and numberOfProdCycles cannot be negative.");
  }
  // the cycle counter is an int: the total number of cycles has to fit
  if (numberOfInitCycles > std::numeric_limits<int>::max() - numberOfProdCycles)
  {
    throw std::invalid_argument("numberOfInitCycles + numberOfProdCycles is too large.");
  }
  // written as !(x > 0.0) so that a nan (for example a placeholder np.nan) is also rejected
  if (sampleFrequency < 1 || rdfBins < 1 || !(boxSize > 0.0) || !std::isfinite(boxSize))
  {
    throw std::invalid_argument("sampleFrequency, rdfBins and boxSize must be positive (and finite).");
  }
  if (!(maxDisplacement >= 0.0) || !std::isfinite(maxDisplacement))
  {
    throw std::invalid_argument("maxDisplacement must be a finite, non-negative number.");
  }
  // the initial lattice has about int(boxSize)^2 sites, all of which are stored: limit its size (the cast to int,
  // the number of sites and the memory would overflow for very large boxes)
  if (boxSize > 3000.0)
  {
    throw std::invalid_argument("boxSize cannot be larger than 3000 (all sites of the initial lattice are stored).");
  }
  positions.resize(numberOfParticles);
  rdf.resize(rdfBins);

  // Initial positions: randomly selected sites of a lattice on which the disks (diameter 1) do not overlap.
  // If the disks fit on it, a square lattice with unit spacing is used (int(boxSize)^2 sites: neighbouring disks
  // touch). Otherwise (densities close to or above 1) a triangular lattice that fills the box is used: rows with a
  // spacing of at least sqrt(3) / 2, in which the disks are at least 1 apart, and with every second row shifted by
  // half the spacing of the disks.
  int latticeSites = static_cast<int>(boxSize);
  std::vector<double2> latticePositions;
  if (numberOfParticles <= latticeSites * latticeSites)
  {
    latticePositions.reserve(latticeSites * latticeSites);
    for (int iy = 0; iy < latticeSites; iy++)
    {
      for (int ix = 0; ix < latticeSites; ix++)
      {
        latticePositions.push_back(double2(ix + 0.5, iy + 0.5));
      }
    }
  }
  else
  {
    const double rowDistance = 0.5 * std::sqrt(3.0);
    int nx = 0;
    int ny = 0;
    double spacingX = 0.0;
    double spacingY = 0.0;
    double offset = 0.0;
    if (periodicBoundary)
    {
      // nx disks per row with spacing boxSize / nx >= 1, and an even number of rows (the first and the last row
      // are neighbours through the periodic boundary, so they have to be shifted with respect to each other)
      nx = latticeSites;
      ny = 2 * static_cast<int>(0.5 * boxSize / rowDistance);
      spacingX = boxSize / std::max(nx, 1);
      spacingY = boxSize / std::max(ny, 1);
      offset = 0.25 * spacingX;
    }
    else
    {
      // the centers of the disks are at least 0.5 from the walls: a square of size boxSize - 1 is available
      double available = boxSize - 1.0;
      nx = std::max(static_cast<int>(available + 0.5), 0);
      ny = (available >= 0.0) ? static_cast<int>(available / rowDistance) + 1 : 0;
      spacingX = (nx > 0) ? available / (nx - 0.5) : 0.0;
      spacingY = (ny > 1) ? available / (ny - 1) : 0.0;
      offset = 0.5;
    }
    if (numberOfParticles > nx * ny)
    {
      throw std::invalid_argument(
          "numberOfParticles is too large for the box: the disks do not fit on the initial lattice (the density is "
          "too high).");
    }
    latticePositions.reserve(nx * ny);
    for (int iy = 0; iy < ny; iy++)
    {
      for (int ix = 0; ix < nx; ix++)
      {
        double x = offset + (ix + 0.5 * (iy % 2)) * spacingX;
        double y = periodicBoundary ? (iy + 0.5) * spacingY : 0.5 + iy * spacingY;
        if (!periodicBoundary)
        {
          // rounding can put the last disk of a row (or the last row) just beyond the wall, at boxSize - 0.5
          x = std::min(x, boxSize - 0.5);
          y = std::min(y, boxSize - 0.5);
        }
        latticePositions.push_back(double2(x, y));
      }
    }
  }
  std::sample(latticePositions.begin(), latticePositions.end(), positions.begin(), positions.size(), gen);

  delta = 0.5 * boxSize / (static_cast<double>(rdfBins));
  halfBoxSizeSq = 0.25 * boxSize * boxSize;

  method = runStatic ? Method::Static : Method::Dynamic;
}

void HardDisks::run()
{
  // every run has its own statistics, also if run() is called more than once (the simulation continues from
  // the current positions)
  numberOfAttemptedMoves = 0;
  numberOfAcceptedMoves = 0;
  numberOfSamples = 0;
  std::fill(rdf.begin(), rdf.end(), 0.0);

  switch (method)
  {
    case Method::Dynamic:
      dynamicRun();
      break;
    case Method::Static:
      staticRun();
      break;
    default:
      break;
  }

  acceptanceRatio = (numberOfAttemptedMoves > 0)
                        ? static_cast<double>(numberOfAcceptedMoves) / static_cast<double>(numberOfAttemptedMoves)
                        : 0.0;
  // pybind11::print writes to the Python sys.stdout, so that the output appears in the Jupyter cell
  pybind11::print("Acceptance fraction:", acceptanceRatio);
}

bool HardDisks::checkOverlapWalls(double2& newPosition)
{
  return (newPosition.x < 0.5 || newPosition.y < 0.5 || newPosition.x > (boxSize - 0.5) ||
          newPosition.y > (boxSize - 0.5));
}

bool HardDisks::checkOverlapParticles(double2& newPosition, std::vector<double2>& referencePositions, int particleIdx)
{
  for (int i = 0; i < numberOfParticles; i++)
  {
    // avoid computing for particle itself
    if (i != particleIdx)
    {
      double2 dr = newPosition - referencePositions[i];
      if (periodicBoundary)
      {
        dr = wrap(dr, boxSize);
      }

      double r2 = dot(dr, dr);
      if (r2 < 1.0)
      {
        return true;
      }
    }
  }
  return false;
}

void HardDisks::dynamicRun()
{
  std::uniform_int_distribution<> indexDist(0, numberOfParticles - 1);
  std::uniform_real_distribution<> uniform(-0.5, 0.5);
  for (int cycle = 0; cycle < numberOfInitCycles + numberOfProdCycles; cycle++)
  {
    // the acceptance fraction is that of the production: the moves of the initialization, in which the initial
    // lattice melts, are not counted
    if (cycle == numberOfInitCycles)
    {
      numberOfAttemptedMoves = 0;
      numberOfAcceptedMoves = 0;
    }
    numberOfAttemptedMoves++;

    // generate new particle position
    int particleIdx = indexDist(gen);
    double2 newPosition = positions[particleIdx];
    newPosition.x += maxDisplacement * uniform(gen);
    newPosition.y += maxDisplacement * uniform(gen);

    bool overlap = false;

    // check if new position overlaps with walls or is outside box
    if (!periodicBoundary)
    {
      overlap = checkOverlapWalls(newPosition);
    }

    // if it does not overlap with walls, check if it overlaps with other particles
    if (!overlap)
    {
      overlap = checkOverlapParticles(newPosition, positions, particleIdx);
    }

    // if it does not overlap, accept
    if (!overlap)
    {
      positions[particleIdx] = newPosition;
      numberOfAcceptedMoves++;
    }
    // sample during the production
    if (cycle >= numberOfInitCycles && (cycle - numberOfInitCycles) % sampleFrequency == 0)
    {
      sampleRDF();
    }
  }
  // without production cycles there is no acceptance fraction of the production (the loop did not reach the reset)
  if (numberOfProdCycles == 0)
  {
    numberOfAttemptedMoves = 0;
    numberOfAcceptedMoves = 0;
  }
}

void HardDisks::staticRun()

{
  std::uniform_real_distribution<> uniform(0.0, boxSize);

  // Every generated configuration has a Boltzmann weight of 1 (no overlap) or 0 (at least one overlap).
  // Every sampleFrequency cycles a sample is due: the first configuration without overlap that is generated
  // from then on is sampled. A configuration is never sampled twice (and the initial lattice is never sampled).
  bool sampleDue = false;

  // The acceptance fraction (the fraction of the generated configurations without overlap) is that of all cycles,
  // including the initialization: the configurations are independent, so unlike in the dynamic scheme there is no
  // equilibration to exclude.
  for (int cycle = 0; cycle < numberOfInitCycles + numberOfProdCycles; cycle++)
  {
    numberOfAttemptedMoves++;

    // generate new positions
    std::vector<double2> newPositions(positions.size());
    for (int i = 0; i < numberOfParticles; i++)
    {
      // (braces: the two random numbers are drawn from left to right with every compiler, see double3.h)
      newPositions[i] = double2{uniform(gen), uniform(gen)};

      // scale positions such that they always fit in the box
      if (!periodicBoundary)
      {
        // (std::min: rounding can give a value just beyond boxSize - 0.5)
        newPositions[i].x = std::min((1.0 - 1.0 / boxSize) * newPositions[i].x + 0.5, boxSize - 0.5);
        newPositions[i].y = std::min((1.0 - 1.0 / boxSize) * newPositions[i].y + 0.5, boxSize - 0.5);
      }
    }

    // check if there is overlap between particles
    bool overlap = false;
    for (int i = 0; i < numberOfParticles - 1; i++)
    {
      if (checkOverlapParticles(newPositions[i], newPositions, i))
      {
        overlap = true;
        break;
      }
    }

    // if there is no overlap, the configuration has weight 1
    if (!overlap)
    {
      positions = newPositions;
      numberOfAcceptedMoves++;
    }

    if (cycle >= numberOfInitCycles && (cycle - numberOfInitCycles) % sampleFrequency == 0)
    {
      sampleDue = true;
    }

    // compute the rdf of the newly generated configuration if it has no overlap and a sample is due
    if (sampleDue && !overlap)
    {
      sampleRDF();
      sampleDue = false;
    }
  }
}

void HardDisks::sampleRDF()
{
  numberOfSamples++;
  for (int i = 0; i < numberOfParticles - 1; i++)
  {
    for (int j = i + 1; j < numberOfParticles; j++)
    {
      double2 dr = positions[i] - positions[j];
      if (periodicBoundary)
      {
        dr = wrap(dr, boxSize);
      }

      double r2 = dot(dr, dr);
      if (r2 < halfBoxSizeSq)
      {
        // rounding in the square root and the division can give idx == rdfBins for r just below half the box
        int idx = static_cast<int>(std::sqrt(r2) / delta);
        if (idx >= 0 && idx < rdfBins)
        {
          rdf[idx] += 2.0;
        }
      }
    }
  }
}

pybind11::array_t<double> HardDisks::getRDF()
{
  // no samples (e.g. the static scheme never generated a configuration without overlap) or no pairs
  // (a single particle): the RDF is undefined
  std::vector<double> normalizedRDF(rdf.size(), std::nan(""));
  for (int i = 0; i < rdfBins && numberOfSamples > 0 && numberOfParticles > 1; i++)
  {
    double areaDiff = M_PI * delta * delta * (2.0 * i + 1.0);  // (i + 1)^2 - i^2, in floating point
    double invDensitySq = boxSize * boxSize / (static_cast<double>(numberOfParticles) * (numberOfParticles - 1));
    normalizedRDF[i] = rdf[i] * invDensitySq / (areaDiff * static_cast<double>(numberOfSamples));
  }
  return pybind11::array_t<double>(normalizedRDF.size(), normalizedRDF.data());
}
