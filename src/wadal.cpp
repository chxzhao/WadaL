#define R_NO_REMAP
#include <R.h>
#include <Rinternals.h>
#include <R_ext/Rdynload.h>
#include <R_ext/Visibility.h>
#include <cstdint>
#include <algorithm>
#include "QUIC.h"

extern "C" SEXP wadal_quic(SEXP correlation, SEXP penalty)
{
    if (!Rf_isReal(correlation) || !Rf_isMatrix(correlation) ||
        Rf_nrows(correlation) != Rf_ncols(correlation))
        Rf_error("correlation must be a square numeric matrix");
    uint32_t n = Rf_nrows(correlation);
    if (n == 0 || n > 46340)
        Rf_error("QUIC block dimension must be between 1 and 46340");
    const double lambda = Rf_asReal(penalty);
    if (!R_FINITE(lambda) || lambda <= 0) Rf_error("invalid penalty");
    const size_t size = static_cast<size_t>(n) * n;
    SEXP out = PROTECT(Rf_allocVector(VECSXP, 2));
    SEXP precision = PROTECT(Rf_allocMatrix(REALSXP, n, n));
    SEXP covariance = PROTECT(Rf_allocMatrix(REALSXP, n, n));
    double *w = reinterpret_cast<double *>(R_alloc(size, sizeof(double)));
    std::fill(w, w + size, lambda);
    std::fill(REAL(precision), REAL(precision) + size, 0.0);
    std::fill(REAL(covariance), REAL(covariance) + size, 0.0);
    for (size_t i = 0; i < n; ++i) {
        w[i*(n+1)] = 0;
        REAL(precision)[i*(n+1)] = REAL(covariance)[i*(n+1)] = 1;
    }
    uint32_t length = 1, maximum = 300, iteration = 0;
    int32_t verbosity = 0;
    double path = 1, tolerance = 1e-8, objective = 0, elapsed = 0, gap = 0;
    QUIC('d', n, REAL(correlation), w, length, &path, tolerance,
         verbosity, maximum, REAL(precision), REAL(covariance), &objective,
         &elapsed, &iteration, &gap);
    if (iteration >= maximum)
        Rf_error("graphical lasso did not converge after 300 iterations");
    SET_VECTOR_ELT(out, 0, precision);
    SET_VECTOR_ELT(out, 1, covariance);
    UNPROTECT(3);
    return out;
}

static const R_CallMethodDef methods[] = {
    {"wadal_quic", reinterpret_cast<DL_FUNC>(&wadal_quic), 2},
    {NULL, NULL, 0}
};

extern "C" void attribute_visible R_init_WadaL(DllInfo *dll)
{
    R_registerRoutines(dll, NULL, methods, NULL, NULL);
    R_useDynamicSymbols(dll, FALSE);
    R_forceSymbols(dll, TRUE);
}
