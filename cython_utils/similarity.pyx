# cython_utils/similarity.pyx
# cython: language_level=3, boundscheck=False, wraparound=False
cimport cython
import numpy as np
cimport numpy as cnp
from libc.math cimport exp

@cython.boundscheck(False)
@cython.wraparound(False)

def compute_distance_matrix_cython(cnp.ndarray[cnp.float32_t, ndim=2] features, 
                                  int batch_size):
    cdef:
        int num_samples = features.shape[0]
        cnp.ndarray[cnp.float32_t, ndim=2] W = np.zeros((num_samples, num_samples), dtype=np.float32)
        int i, j, end_i, end_j
    
    # 分块计算欧氏距离
    for i in range(0, num_samples, batch_size):
        end_i = min(i + batch_size, num_samples)
        features1_batch = features[i:end_i, None, :]
        
        for j in range(0, num_samples, batch_size):
            end_j = min(j + batch_size, num_samples)
            features2_batch = features[j:end_j][None, :, :]
            W_batch = ((features1_batch - features2_batch) ** 2).sum(axis=2)
            W[i:end_i, j:end_j] = W_batch
    
    return W  # 仅返回原始距离矩阵