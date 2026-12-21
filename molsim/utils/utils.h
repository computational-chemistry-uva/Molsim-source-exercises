#pragma once

#include <pybind11/iostream.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

#include "double3.h"

/**
 * \brief Provides logging functionalities with different log levels.
 *
 * The Logger class allows logging messages at various levels (debug, info, error)
 * using pybind11 to print the messages. The log level determines which messages
 * are displayed based on their severity.
 */
struct Logger
{
  int logLevel{0};  ///< The current log level determining message verbosity.

  /**
   * \brief Constructs a Logger object with the specified log level.
   *
   * \param logLevel The initial log level. Lower values enable more verbose logging.
   */
  Logger(int logLevel) : logLevel(logLevel) {}

  /**
   * \brief Logs a debug message if the log level allows.
   *
   * \param message The debug message to be logged.
   */
  void debug(const std::string &message)
  {
    if (logLevel < 1)
    {
      pybind11::print("[DEBUG]: ", message);
    }
  }

  /**
   * \brief Logs an info message if the log level allows.
   *
   * \param message The info message to be logged.
   */
  void info(const std::string &message)
  {
    if (logLevel < 2)
    {
      pybind11::print("[INFO]: ", message);
    }
  }

  /**
   * \brief Logs an error message.
   *
   * \param message The error message to be logged.
   */
  void error(const std::string &message) { pybind11::print("[ERROR]: ", message); }
};

inline double average(const std::vector<double> &data)
{
  return (data.size()) ? std::accumulate(data.begin(), data.end(), 0.0) / static_cast<double>(data.size()) : 0.0;
}

inline double variance(const std::vector<double> &data)
{
  double size = static_cast<double>(data.size());
  if (size == 0.0)
  {
    return 0.0;
  }
  // two passes: the sum of the squared deviations from the mean, which (unlike <x^2> - <x>^2) does not lose precision
  // for data with a large average and small fluctuations
  double mean = std::accumulate(data.begin(), data.end(), 0.0) / size;
  double sumOfSquares = 0.0;
  for (double x : data)
  {
    sumOfSquares += (x - mean) * (x - mean);
  }
  return sumOfSquares / size;
}

/**
 * @brief Calculates the block average and its 95% confidence interval of a dataset.
 *
 * Divides the data into 5 blocks, computes the average for each block, and then
 * calculates the overall average and the half-width of the 95% confidence interval,
 * 2.776 * sqrt(variance of the block averages / 5), where 2.776 is the Student t-value for 4 degrees of freedom.
 *
 * With fewer than 5 data points the blocks cannot be filled: the plain average is returned,
 * and the confidence interval is not-a-number (as is the average, if there is no data at all).
 *
 * @param data The dataset to be averaged.
 * @return A pair containing the total average and the half-width of the 95% confidence interval.
 */
inline std::pair<double, double> blockAverage(const std::vector<double> &data)
{
  if (data.size() < 5)
  {
    double nan = std::numeric_limits<double>::quiet_NaN();
    return std::make_pair(data.empty() ? nan : average(data), nan);
  }

  std::vector<double> averages(5);
  std::vector<int> counts(5);

  // Sum data into blocks
  // contiguous blocks as numpy.array_split (and blockAverage in molsim/utils.py): the first data.size() % 5 blocks
  // have one sample more than the others
  size_t blockSize = data.size() / 5;
  size_t remainder = data.size() % 5;
  size_t start = 0;
  for (size_t bin = 0; bin < 5; ++bin)
  {
    size_t end = start + blockSize + (bin < remainder ? 1 : 0);
    for (size_t i = start; i < end; ++i)
    {
      averages[bin] += data[i];
      ++counts[bin];
    }
    start = end;
  }

  double totalAverage = 0.0;
  // Calculate average for each block
  for (int i = 0; i < 5; ++i)
  {
    averages[i] /= counts[i];
    totalAverage += averages[i] / 5;
  }

  double totalVariance = 0.0;
  // Compute variance from block averages
  for (int i = 0; i < 5; ++i)
  {
    totalVariance += (averages[i] - totalAverage) * (averages[i] - totalAverage);
  }
  totalVariance /= 4;  // Using N-1 for variance calculation
  double confidence = 2.776 * std::sqrt(totalVariance / 5);

  return std::make_pair(totalAverage, confidence);
};
