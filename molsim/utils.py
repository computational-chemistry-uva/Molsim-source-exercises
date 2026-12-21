import numpy as np


def blockAverage(data: np.ndarray):
    numberOfBlocks = 5
    data = np.asarray(data, dtype=float)
    if data.ndim != 1:
        raise ValueError(f"blockAverage requires a one-dimensional array of samples, got an array of shape {data.shape}")
    if data.shape[0] < numberOfBlocks:
        raise ValueError(f"blockAverage requires at least {numberOfBlocks} samples, got {data.shape[0]}")

    # split the data into k contiguous blocks (of nearly equal size if not divisible; the average is the average of
    # the block averages, as in the C++ blockAverage, which then differs marginally from the average of all samples)
    blocks = np.array_split(data, numberOfBlocks)

    # accumulate results
    blockAverage = np.array([np.mean(block) for block in blocks])
    totalAverage = np.mean(blockAverage)
    totalVariance = np.var(blockAverage, ddof=1)
    confidence95 = 2.776 * np.sqrt(totalVariance / numberOfBlocks)
    return totalAverage, confidence95
