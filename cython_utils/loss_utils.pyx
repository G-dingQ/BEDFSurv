# cython_utils/loss_utils.pyx
# cython: boundscheck=False, wraparound=False

import numpy as np
cimport numpy as np
cimport cython
from libc.math cimport exp, log  # 使用C标准库的exp和log函数

def compute_cox_loss(
    double[::1] theta,       # 一维数组，C连续
    double[:, ::1] R_matrix, # 二维数组，C连续
    double[::1] ystatus      # 一维数组，C连续
):
    cdef:
        int n = theta.shape[0]
        np.ndarray[np.double_t, ndim=1] loss_terms = np.zeros(n, dtype=np.float64)
        int i, j
        double sum_exp, log_sum_exp
    
    # 单线程计算（无需OpenMP）
    for i in range(n):
        sum_exp = 0.0
        # 计算风险总和：sum(R_matrix[i,j] * exp(theta_j))
        for j in range(n):
            sum_exp += R_matrix[i, j] * exp(theta[j])
        
        # 处理log(0)的情况
        if sum_exp > 1e-16:
            log_sum_exp = log(sum_exp)
        else:
            log_sum_exp = -1e10
        
        # 损失项：(theta_i - log(sum_exp)) * ystatus_i
        loss_terms[i] = (theta[i] - log_sum_exp) * ystatus[i]
    
    # 返回平均负对数似然
    return -np.mean(loss_terms)