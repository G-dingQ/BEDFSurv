# cython_utils/metrics.pyx
# cython: language_level=3, boundscheck=False, wraparound=False
cimport cython
import numpy as np
cimport numpy as cnp

@cython.boundscheck(False)
@cython.wraparound(False)
def cindex_cython(cnp.ndarray[cnp.float64_t, ndim=1] pred,
                 cnp.ndarray[cnp.float64_t, ndim=1] ytime,
                 cnp.ndarray[cnp.int32_t, ndim=1] ystatus):
    cdef int N = ytime.shape[0]
    cdef double concord = 0.0
    cdef int total = 0
    cdef int i, j

    for i in range(N):
        if ystatus[i] == 1:
            for j in range(N):
                if ytime[j] > ytime[i]:
                    total += 1
                    if pred[j] < pred[i]:
                        concord += 1
                    elif pred[j] == pred[i]:
                        concord += 0.5
    return concord / total if total > 0 else 0.0