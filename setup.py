# setup.py
from setuptools import setup, Extension
from Cython.Build import cythonize
import numpy as np

extensions = [
    Extension("cython_utils.similarity",
              sources=["cython_utils/similarity.pyx"],
              include_dirs=[np.get_include()]),
    Extension("cython_utils.metrics",
              sources=["cython_utils/metrics.pyx"],
              include_dirs=[np.get_include()]),
    Extension("cython_utils.risk_matrix", 
              sources=["cython_utils/risk_matrix.pyx"],
              include_dirs=[np.get_include()]),
    Extension("cython_utils.normalization", 
              sources=["cython_utils/normalization.pyx"],
              include_dirs=[np.get_include()]),
    Extension("cython_utils.loss_utils", 
              sources=["cython_utils/loss_utils.pyx"],
              include_dirs=[np.get_include()]),
    Extension("cython_utils.auc_utils", 
              sources=["cython_utils/auc_utils.pyx"],
              include_dirs=[np.get_include()])              
]

setup(
    name="Survival Cython Utils",
    ext_modules=cythonize(extensions, compiler_directives={'language_level': "3"}),
    packages=["cython_utils"]
)