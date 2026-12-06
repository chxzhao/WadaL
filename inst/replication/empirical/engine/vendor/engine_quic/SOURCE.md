# QUIC provenance

QUIC 1.2 by Cho-Jui Hsieh and Matyas A. Sustik, from skggm 0.2.8 source distribution.
Upstream: https://github.com/skggm/skggm/tree/master/inverse_covariance/pyquic
Download: https://pypi.org/project/skggm/0.2.8/
The source header specifies GNU GPL version 3. License text: https://www.gnu.org/licenses/gpl-3.0.txt

Local adaptation: the LAPACK dimension and info declarations use `int` instead of
`ptrdiff_t`, matching the default LP64 macOS Accelerate ABI. No optimization
algorithm, objective, or tuning parameter is altered. The Python ctypes binding
is in ../baseengine.py. For redistribution, retain upstream authorship and
GPL obligations; the adapted source and license text are included here.

The empirical runner copies these sources to the external output directory. It compiles a platform library there using a C++ compiler and macOS Accelerate or Linux LP64 LAPACK/BLAS. On Linux, the CXX environment variable selects the compiler.
