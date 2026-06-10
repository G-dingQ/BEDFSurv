# cython_utils/risk_matrix.pyx
import numpy as np
cimport numpy as np
cimport cython

@cython.boundscheck(False)
@cython.wraparound(False)
def build_risk_matrix(double[:] ytime):
    cdef int n = ytime.shape[0]
    cdef np.ndarray[np.int32_t, ndim=2] R = np.zeros((n, n), dtype=np.int32)
    
    for i in range(n):
        for j in range(n):
            if ytime[j] >= ytime[i]:
                R[i, j] = 1
    return R