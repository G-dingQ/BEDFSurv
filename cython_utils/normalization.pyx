# cython_utils/normalization.pyx
import numpy as np
cimport numpy as np
cimport cython

@cython.boundscheck(False)
@cython.wraparound(False)
def row_normalize(double[:, :] features):
    cdef int n = features.shape[0]
    cdef int d = features.shape[1]
    cdef np.ndarray[np.double_t, ndim=2] normalized = np.zeros((n, d), dtype=np.double)
    cdef double row_sum
    
    for i in range(n):
        row_sum = 0.0
        for j in range(d):
            row_sum += features[i, j]
        for j in range(d):
            normalized[i, j] = features[i, j] / (row_sum + 1e-6)
    return normalized