#pragma once

#include <fstream>
#include <iomanip>
#include <stdexcept>
#include <string>
#include <vector>

#include "double3.h"

/**
 * \brief Writes atomic positions and simulation box information to a PDB file.
 *
 * The writePDB function appends a new frame to the specified PDB (Protein Data Bank) file,
 * including the model number, crystal parameters, and atomic coordinates. It formats the
 * data according to PDB file standards and ensures atomic positions are wrapped within
 * the simulation box boundaries.
 *
 * \param fileName    The name of the PDB file to write to. If the file does not exist, it will be created.
 * \param positions   A vector of double3 structures representing the positions of atoms in the current frame.
 * \param boxSize     The size of the simulation box. Used to wrap atomic positions to ensure they are within bounds.
 * \param frameNumber The current frame number to be written to the PDB file.
 *
 * The coordinates are in reduced units (sigma), which viewers read as Angstrom. The particles are written as
 * hydrogen, the element with the smallest covalent radius: viewers that compute bonds from the distances then (almost)
 * never draw bonds between particles at the typical Lennard-Jones contact distance of about 1.1 sigma (a heavier
 * element such as argon would be bonded to all its neighbours). Serial and residue numbers restart at 1 after the
 * largest number that fits in the fixed-width PDB columns (99999 and 9999). The file is closed with endPDB.
 * The coordinates are written with 3 decimals; for a box of (about) 10000 or larger (a very dilute gas) with fewer
 * decimals, such that they still fit in the fixed-width columns (an error is thrown for a box of 10^7 or larger).
 */
inline void writePDB(const std::string &fileName, const std::vector<double3> &positions, double boxSize,
                     int frameNumber)
{
  std::ofstream file(fileName, std::ios::app);

  if (!file.is_open())
  {
    throw std::runtime_error("writePDB: could not open the file " + fileName);
  }

  // The coordinate columns are 8 wide (the box lengths 9): use fewer decimals for a very large box. A wrapped
  // coordinate can be (almost) equal to the box size, so the limits are those at which the box size itself, rounded
  // to the number of decimals, still fits in 8 characters (9999.9996 would be written as 10000.000).
  // written as !(boxSize > 0.0) so that a nan is also rejected (the positions are wrapped with a division by boxSize)
  if (!(boxSize > 0.0))
  {
    throw std::runtime_error("writePDB: the box size must be positive");
  }
  if (!(boxSize < 9999999.0))
  {
    throw std::runtime_error("writePDB: the box is too large for the fixed-width columns of the PDB format");
  }
  int precision = boxSize < 9999.999 ? 3 : (boxSize < 99999.99 ? 2 : (boxSize < 999999.9 ? 1 : 0));

  file << "MODEL " << std::setw(8) << frameNumber << "\n";
  file << "CRYST1" << std::setw(9) << std::fixed << std::setprecision(precision) << boxSize << std::setw(9) << boxSize
       << std::setw(9) << boxSize << "  90.00  90.00  90.00 P 1           1\n";

  for (size_t i = 0; i < positions.size(); ++i)
  {
    double3 wrapped = wrapFloor(positions[i], boxSize);
    // columns: serial 7-11, atom name 13-16, residue name 18-20, residue number 23-26, x/y/z 31-54, element 77-78
    file << "ATOM  " << std::setw(5) << i % 99999 + 1 << "  H   LJ   " << std::setw(4) << i % 9999 + 1 << "    "
         << std::fixed << std::setprecision(precision) << std::setw(8) << wrapped.x << std::setw(8) << wrapped.y
         << std::setw(8) << wrapped.z << "  1.00  0.00" << std::setw(12) << "H" << "\n";
  }

  file << "ENDMDL\n";
  file.close();
}

/**
 * \brief Closes a (multi-model) PDB file written with writePDB with an END record.
 *
 * \param fileName The name of the PDB file.
 */
inline void endPDB(const std::string &fileName)
{
  std::ofstream file(fileName, std::ios::app);
  if (!file.is_open())
  {
    throw std::runtime_error("endPDB: could not open the file " + fileName);
  }
  file << "END\n";
}
