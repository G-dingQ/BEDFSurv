# cython_utils/auc_utils.pyx
# cython: boundscheck=False, wraparound=False, cdivision=True

import numpy as np
cimport numpy as np
cimport cython
from libc.math cimport fabs

def compute_auc(
    np.ndarray[np.float64_t, ndim=1] pred,
    np.ndarray[np.float64_t, ndim=1] ytime_test,
    np.ndarray[np.int32_t, ndim=1] ystatus_test  # 改为 int32
):
    """
    加速版AUC计算（三个时间点：1年、5年、10年）
    """
    # 定义时间点（天）
    cdef double time1 = 365.0   # 1年
    cdef double time5 = 1825.0  # 5年
    cdef double time10 = 3650.0 # 10年
    
    cdef:
        int n = ystatus_test.shape[0]
        int i, j
        double total_pairs = 0.0
        double correct_pairs = 0.0
        double theta_i, theta_j
        double eps = 1e-9  # 浮点数比较容差
    
    # 第一年时间点
    for i in range(n):
        if ystatus_test[i] == 1 and ytime_test[i] < time1:
            theta_i = pred[i]
            for j in range(n):
                if ytime_test[j] > time1:
                    theta_j = pred[j]
                    total_pairs += 1
                    if theta_j < theta_i:
                        correct_pairs += 1
                    elif fabs(theta_j - theta_i) < eps:
                        correct_pairs += 0.5
    
    # 第五年时间点
    for i in range(n):
        if ystatus_test[i] == 1 and ytime_test[i] < time5:
            theta_i = pred[i]
            for j in range(n):
                if ytime_test[j] > time5:
                    theta_j = pred[j]
                    total_pairs += 1
                    if theta_j < theta_i:
                        correct_pairs += 1
                    elif fabs(theta_j - theta_i) < eps:
                        correct_pairs += 0.5
    
    # 第十年时间点
    for i in range(n):
        if ystatus_test[i] == 1 and ytime_test[i] < time10:
            theta_i = pred[i]
            for j in range(n):
                if ytime_test[j] > time10:
                    theta_j = pred[j]
                    total_pairs += 1
                    if theta_j < theta_i:
                        correct_pairs += 1
                    elif fabs(theta_j - theta_i) < eps:
                        correct_pairs += 0.5
    
    if total_pairs == 0:
        return 0.0
    
    return correct_pairs / total_pairs