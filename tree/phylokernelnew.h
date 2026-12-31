/*
 * phylokernelnew.h
 * Newly revised kernel based on vectorizing over alignment patterns
 *
 *  Created on: Sept 23, 2016
 *      Author: minh
 */
#if !defined(PHYLOKERNELNEW_H_) || !defined(PHYLOKERNELNEW_STATE_H_)
#ifdef KERNEL_FIX_STATES
#define PHYLOKERNELNEW_STATE_H_
#else
#define PHYLOKERNELNEW_H_
#endif

#include "phylotree.h"
#include <chrono>

#ifdef _OPENMP
#include <omp.h>
#endif
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unistd.h>
#include <atomic>
#include <mutex>
#include <dlfcn.h>
#include <execinfo.h>

// [CPU-FALLBACK-AUDIT] extern C declaration for cudaMemGetInfo (avoids
// pulling in <cuda_runtime.h> into non-CUDA translation units).
extern "C" int cudaMemGetInfo(size_t* free_mem, size_t* total_mem);

// [RFX15-FIREFP64-CPU] NORM_LH per-pattern rescale fire counter (function-local static).
#ifndef RFX_CPU_FIRE_GUARD_
#define RFX_CPU_FIRE_GUARD_
inline std::atomic<int>& _rfx_cpu_fire_ref() { static std::atomic<int> _c{0}; return _c; }
#endif

// [RFX15-CPUDIFF 2026-12-19] File-scope globals for the per-node per-category
// magnitude probe (512 nodes x 240 cats).  Gated; bit-inert when IQTREE_CPUDIFF
// is unset.
#ifndef RFX_CPU_CDIFFGLOBALS_
#define RFX_CPU_CDIFFGLOBALS_
namespace rfx_cdiffglobals {
    inline double _cd_mag[512][240];
    inline int    _cd_scale[512];
    inline std::set<int> _cd_seen;
    inline std::mutex   _cd_mtx;
    inline std::atomic<bool> _cd_flushed{false};
}
#endif

// [RFX15-DBG 2026-12-11] Verbose-diagnostics gate.  If this TU already sees
// the extern declaration from iqtree_gpu_bridge.h (defined out-of-line in
// iqtree_gpu_bridge.cu), use it.  Otherwise (TUs that include only the kernel
// headers) provide a self-contained inline definition so every TU compiles
// independently.  Returns true only when IQTREE_GPU_DEBUG is set truthy
// (default OFF).  The function is included twice per TU (this header is
// #included on two paths, see phylokernelsse.cpp L16+L19), so it is guarded
// by its own re-entry macro to avoid a static redefinition.
#ifndef IQTREE_GPU_DBG_INLINE_DEF
#define IQTREE_GPU_DBG_INLINE_DEF
#ifndef IQTREE_GPU_BRIDGE_DBG_DECLARED
static inline bool iqtree_gpu_dbg()
{
    static const bool on = [] {
        const char *v = getenv("IQTREE_GPU_DEBUG");
        if (!v || v[0] == '\0') return false;
        return !(v[0] == '0');
    }();
    return on;
}
#endif
#endif
#include <set>
#include <unordered_map>
#include <functional>


// [B56] Diagnostic split: separate the "optimize" NNI time into (a) the full
// partial-LH recompute (computeLikelihoodBuffer) vs (b) the derv accumulation.
// Gated on IQTREE_DERV_SPLIT=1. Plain global atomics (thread-safe under OpenMP).
// NOTE: this header is included twice per TU (KERNEL_FIX_STATES on/off), so we
// use a unique global guard name.
#ifdef IQTREE_DER_SPLIT_DEFINED
#else
#define IQTREE_DER_SPLIT_DEFINED
namespace DerSplitNs {
inline std::atomic<long> g_der_buf_calls{0}, g_der_buf_nodes{0}, g_der_der_calls{0}, g_der_der_patterns{0};
// [B57] Fine-grained derv timing: separate the per-packet partial-LH FILL
// (computeLikelihoodBuffer, only when !theta_computed) from the derv
// ACCUMULATION (dot-product loop). Gated on IQTREE_DERV_TIM=1.
inline std::atomic<long> g_der_fill_calls{0};     // # derv calls that did a fill
inline std::atomic<long> g_der_fill_ns{0};        // total fill time (ns)
inline std::atomic<long> g_der_acc_ns{0};         // total accumulation time (ns)
inline std::atomic<long> g_der_acc_calls{0};      // # derv calls (all)
}
#endif

/*******************************************************
 *
 * Helper functions for vector and matrix multiplication
 *
 ******************************************************/

#define JAMES_VERSION 1

/**
    sum of elments of a vector:
    X = A[0] + ... + A[N-1]
    template FMA = true to allow FMA instruction, false otherwise
    @param N number of elements
    @param A vector of size N
    @param[out] X sum of elements of A
*/
#ifndef KERNEL_FIX_STATES
template <class VectorClass, const bool append>
inline void sumVec(VectorClass *A, VectorClass &X, size_t N)
{
    if (!append) {
        X=0;
    }
    size_t cruft = (N & 3);
    if (cruft<N) {
        VectorClass  V[4]  = { 0, 0, 0, 0 };
        for ( const VectorClass* Astop = A + ( N - cruft ); A<Astop; A+=4 ) {
            V[0] += A[0];
            V[1] += A[1];
            V[2] += A[2];
            V[3] += A[3];
        }
        V[0] += V[2];
        V[1] += V[3];
        V[0] += V[1];
        X    += V[0];
        if (cruft==0) {
            return;
        }
    }
    for ( const VectorClass* Astop = A + cruft; A<Astop; ++A ) {
        X += A[0];
    }
}
#endif

/**
    dotProduct of two vectors A, B
    X = A.B = A[0]*B[0] + ... + A[N-1]*B[N-1]
    template FMA = true to allow FMA instruction, false otherwise
    @param N number of elements
    @param A first vector of size N
    @param B second vector of size N
    @param[out] X dot-product of A and B
*/
#ifdef KERNEL_FIX_STATES
template <class VectorClass, class Numeric, const size_t N, const bool FMA>
inline void dotProductVec(Numeric *A, VectorClass *B, VectorClass &X)
#else
template <class VectorClass, class Numeric, const bool FMA>
inline void dotProductVec(Numeric *A, VectorClass *B, VectorClass &X, size_t N)
#endif
{
#if JAMES_VERSION
    if (N==4) {
        X = (A[0]*B[0] + A[1]*B[1]) + (A[2]*B[2] + A[3]*B[3]);
        return;
    }
    size_t cruft = (N & 3);
    if (N==cruft) {
        X = 0;
        //IF cruft==N, N must be 0, 1, 2, or 3
        for (int i=0; i<cruft; ++i) {
            X = mul_add(A[i], B[i], X);
        }
        return;
    }
    X = A[0]*B[0];
    VectorClass v1 = A[1]*B[1];
    VectorClass v2 = A[2]*B[2];
    VectorClass v3 = A[3]*B[3];
    const auto Astop = A + (N-cruft);
    A+=4;
    B+=4;
    for (; A<Astop; A+=4, B+=4) {
        X  = mul_add( A[0], B[0], X);
        v1 = mul_add( A[1], B[1], v1);
        v2 = mul_add( A[2], B[2], v2);
        v3 = mul_add( A[3], B[3], v3);
    }
    if (0<cruft) {
        X  = mul_add( A[0], B[0], X);
        if (1<cruft) {
            v1 = mul_add( A[1], B[1], v1);
            if (2<cruft) {
                v2 = mul_add( A[2], B[2], v2);
            }
        }
    }
    X  = ( X + v1 ) + ( v2 + v3 );
    return;
#else
    // quick treatment for small N <= 4
    switch (N) {
    case 1:
        X = A[0]*B[0];
        return;
    case 2:
        X = mul_add(A[1], B[1], A[0]*B[0]);
        return;
    case 3:
        X = mul_add(A[2], B[2], mul_add(A[1], B[1], A[0]*B[0]));
        return;
    case 4:
        X = mul_add(A[1], B[1], A[0]*B[0]) + mul_add(A[3], B[3], A[2]*B[2]);
        return;
    default: break;
    }

    // For N > 4, add the rest with 4-way unrolling
    size_t i, j;
    switch (N % 4) {
    case 0: {
        VectorClass V[4];
        for (j = 0; j < 4; j++)
            V[j] = A[j] * B[j];
        for (i = 4; i < N; i+=4) {
            for (j = 0; j < 4; j++)
                V[j] = mul_add(A[i+j], B[i+j], V[j]);
        }
        X = (V[0]+V[1]) + (V[2]+V[3]);
        break;
    }

    case 1: {
        const size_t Nm1 = N-1;
        VectorClass V[4];
        for (j = 0; j < 4; j++)
            V[j] = A[j] * B[j];
        for (i = 4; i < Nm1; i+=4) {
            for (j = 0; j < 4; j++)
                V[j] = mul_add(A[i+j], B[i+j], V[j]);
        }
        X = mul_add(A[Nm1], B[Nm1], (V[0]+V[1]) + (V[2]+V[3]));
        break;
    }

    case 2: {
        VectorClass V[2];
        for (j = 0; j < 2; j++)
            V[j] = A[j] * B[j];
        for (i = 2; i < N; i+=2) {
            for (j = 0; j < 2; j++)
                V[j] = mul_add(A[i+j], B[i+j], V[j]);
        }
        X = (V[0]+V[1]);
        break;
    }

    default: {
        // odd number of states
        VectorClass V[2];
        for (j = 0; j < 2; j++)
            V[j] = A[j] * B[j];
        for (i = 2; i < N-1; i+=2) {
            for (j = 0; j < 2; j++)
                V[j] = mul_add(A[i+j], B[i+j], V[j]);
        }
        X = mul_add(A[N-1], B[N-1], V[0]+V[1]);
        break;
    }
    }
#endif
}

/**
    Dual dotProduct of four vectors A, B, C, D to compute X:
    X = (A.B) * (C.D), where
    A.B = A[0]*B[0] + ... + A[N-1]*B[N-1]
    C.D = C[0]*D[0] + ... + C[N-1]*D[N-1]
    template FMA = true to allow FMA instruction, false otherwise
    @param N number of elements
    @param A first vector of size N
    @param B second vector of size N
    @param C third vector of size N
    @param D fourth vector of size N
    @param[out] X = (A.B) * (C.D)
*/
#ifdef KERNEL_FIX_STATES
template <class VectorClass, class Numeric, const size_t N, const bool FMA>
inline void dotProductDualVec(Numeric *A, VectorClass *B, Numeric *C, VectorClass *D, VectorClass &X)
#else
template <class VectorClass, class Numeric, const bool FMA>
inline void dotProductDualVec(Numeric *A, VectorClass *B, Numeric *C, VectorClass *D, VectorClass &X, size_t N)
#endif
{
    // quick treatment for small N <= 4
    switch (N) {
    case 1:
        X = (A[0]*B[0])*(C[0]*D[0]);
        return;
    case 2:
        X = mul_add(A[1],B[1],A[0]*B[0]) * mul_add(C[1],D[1],C[0]*D[0]);
        return;
    case 3:
        X = mul_add(A[2], B[2], mul_add(A[1], B[1], A[0]*B[0])) *
            mul_add(C[2], D[2], mul_add(C[1], D[1], C[0]*D[0]));
        return;
    case 4:
        X = (mul_add(A[1], B[1], A[0]*B[0]) + mul_add(A[3], B[3], A[2]*B[2])) *
            (mul_add(C[1], D[1], C[0]*D[0]) + mul_add(C[3], D[3], C[2]*D[2]));
        return;
    default: break;
    }

    // For N > 4, add the rest with 4-way unrolling
    size_t i, j;
    switch (N % 4) {
    case 0: {
        VectorClass AB[4], CD[4];
        for (j = 0; j < 4; j++) {
            AB[j] = A[j] * B[j];
            CD[j] = C[j] * D[j];
        }
        for (i = 4; i < N; i+=4) {

            for (j = 0; j < 4; j++) {
                AB[j] = mul_add(A[i+j],  B[i+j],  AB[j]);
                CD[j] = mul_add(C[i+j], D[i+j], CD[j]);
            }
        }
        X = ((AB[0]+AB[1])+(AB[2]+AB[3])) * ((CD[0]+CD[1])+CD[2]+CD[3]);
        break;
    }

    case 1: {
        const size_t Nm1 = N-1;
        VectorClass AB[4], CD[4];
        for (j = 0; j < 4; j++) {
            AB[j] = A[j] * B[j];
            CD[j] = C[j] * D[j];
        }
        for (i = 4; i < Nm1; i+=4) {

            for (j = 0; j < 4; j++) {
                AB[j] = mul_add(A[i+j],  B[i+j],  AB[j]);
                CD[j] = mul_add(C[i+j], D[i+j], CD[j]);
            }
        }
        X = mul_add(A[Nm1], B[Nm1], (AB[0]+AB[1])+(AB[2]+AB[3])) * mul_add(C[Nm1], D[Nm1], (CD[0]+CD[1])+CD[2]+CD[3]);
        break;
    }

    case 2: {
        VectorClass AB[2], CD[2];
        for (j = 0; j < 2; j++) {
            AB[j] = A[j] * B[j];
            CD[j] = C[j] * D[j];
        }
        for (i = 2; i < N; i+=2) {
            for (j = 0; j < 2; j++) {
                AB[j] = mul_add(A[i+j],  B[i+j],  AB[j]);
                CD[j] = mul_add(C[i+j], D[i+j], CD[j]);
            }
        }
        X = ((AB[0]+AB[1])) * ((CD[0]+CD[1]));
        break;
    }

    default: {
        // odd states
        VectorClass AB[2], CD[2];
        for (j = 0; j < 2; j++) {
            AB[j] = A[j] * B[j];
            CD[j] = C[j] * D[j];
        }
        for (i = 2; i < N-1; i+=2) {
            for (j = 0; j < 2; j++) {
                AB[j] = mul_add(A[i+j],  B[i+j],  AB[j]);
                CD[j] = mul_add(C[i+j], D[i+j], CD[j]);
            }
        }
        AB[0] = mul_add(A[N-1], B[N-1], AB[0]+AB[1]);
        CD[0] = mul_add(C[N-1], D[N-1], CD[0]+CD[1]);
        X = AB[0] * CD[0];
        break;
    }
    }
}

/**
    compute product of a vector A and a matrix M, resulting in a vector X:
    X[i] = A[0]*M[i,0] + ... + A[N-1]*M[i,N-1], for all i = 0,...,N-1
    @param N number of elements
    @param A input vector of size N
    @param M input matrix of size N*N
    @param[out] X output vector of size N
*/
// quick unrolling version of multiplying partial_lh with inv_eigenvector
#ifdef KERNEL_FIX_STATES
template <class VectorClass, class Numeric, const size_t N, const bool FMA>
inline void productVecMat(VectorClass *A, Numeric *M, VectorClass *X)
#else
template <class VectorClass, class Numeric, const bool FMA>
inline void productVecMat(VectorClass *A, Numeric *M, VectorClass *X, size_t N)
#endif
{
    if (N==4) {
        // manual unrolling
        X[0] = mul_add(A[1],M[1],  A[0]*M[0])  + mul_add(A[3],M[3],  A[2]*M[2]);
        X[1] = mul_add(A[1],M[5],  A[0]*M[4])  + mul_add(A[3],M[7],  A[2]*M[6]);
        X[2] = mul_add(A[1],M[9],  A[0]*M[8])  + mul_add(A[3],M[11], A[2]*M[10]);
        X[3] = mul_add(A[1],M[13], A[0]*M[12]) + mul_add(A[3],M[15], A[2]*M[14]);
        return;
    }
    // quick treatment for small N <= 4
    size_t i;
    switch (N) {
    case 1:
        X[0] = A[0]*M[0];
        return;
    case 2:
        X[0] = mul_add(A[1],M[1],A[0]*M[0]);
        X[1] = mul_add(A[1],M[3],A[0]*M[2]);
        return;
    case 3:
        for (i = 0; i < 3; i++) {
            // manual unrolling
            X[i] = mul_add(A[2],M[2],mul_add(A[1],M[1],A[0]*M[0]));
            M += 3;
        }
        return;
        for (i = 0; i < 4; i++) {
            // manual unrolling
            X[i] = mul_add(A[1],M[1],A[0]*M[0]) + mul_add(A[3],M[3],A[2]*M[2]);
            M += 4;
        }
        return;
    default: break;
    }

    // For N > 4, add the rest with 4-way unrolling
    size_t j, x;

    switch (N % 4) {
    case 0:
        for (i = 0; i < N; i++) {
            // manual unrolling
            VectorClass V[4];
            for (j = 0; j < 4; j++)
                V[j] = A[j] * M[j];

            for (x = 4; x < N; x+=4) {
                for (j = 0; j < 4; j++)
                    V[j] = mul_add(A[x+j], M[x+j], V[j]);
            }
            X[i] = (V[0]+V[1])+(V[2]+V[3]);
            M += N;
        }
        break;

    case 1: {
        const size_t Nm1 = N-1;
        for (i = 0; i < N; i++) {
            // manual unrolling
            VectorClass V[4];
            for (j = 0; j < 4; j++)
                V[j] = A[j] * M[j];

            for (x = 4; x < Nm1; x+=4) {
                for (j = 0; j < 4; j++)
                    V[j] = mul_add(A[x+j], M[x+j], V[j]);
            }
            X[i] = mul_add(A[Nm1], M[Nm1], (V[0]+V[1])+(V[2]+V[3]));
            M += N;
        }
        break;
    }
    case 2:
        for (i = 0; i < N; i++) {
            // manual unrolling
            VectorClass V[2];
            for (j = 0; j < 2; j++)
                V[j] = A[j] * M[j];

            for (x = 2; x < N; x+=2) {
                for (j = 0; j < 2; j++)
                    V[j] = mul_add(A[x+j], M[x+j], V[j]);
            }
            X[i] = (V[0]+V[1]);
            M += N;
        }
        break;
    default:
        // odd number of states
        for (i = 0; i < N; i++) {
            // manual unrolling
            VectorClass V[2];
            for (j = 0; j < 2; j++)
                V[j] = A[j] * M[j];

            for (x = 2; x < N-1; x+=2) {
                for (j = 0; j < 2; j++)
                    V[j] = mul_add(A[x+j], M[x+j], V[j]);
            }
            X[i] = mul_add(A[N-1], M[N-1], V[0]+V[1]);
            M += N;
        }
        break;
    }
}


/**
    compute product of a vector A and a matrix M, resulting in a vector X:
    X[i] = A[0]*M[i,0] + ... + A[N-1]*M[i,N-1], for all i = 0,...,N-1
    and also return the maximum of absolute values of X
    @param N number of elements
    @param A input vector of size N
    @param M input matrix of size N*N
    @param[out] X output vector of size N
    @param[out] Xmax max of |X[i]|
*/
// quick unrolling version of multiplying partial_lh with inv_eigenvector
#ifdef KERNEL_FIX_STATES
template <class VectorClass, class Numeric, const size_t N, const bool FMA>
inline void productVecMat(VectorClass *A, Numeric *M, VectorClass *X, VectorClass &Xmax)
#else
template <class VectorClass, class Numeric, const bool FMA>
inline void productVecMat(VectorClass *A, Numeric *M, VectorClass *X, VectorClass &Xmax, size_t N)
#endif
{
    if (N==4) {
        // manual unrolling
        X[0] = mul_add(A[1],M[1],A[0]*M[0])   + mul_add(A[3],M[3],A[2]*M[2]);
        Xmax = max(Xmax, abs(X[0]));
        X[1] = mul_add(A[1],M[5],A[0]*M[4])   + mul_add(A[3],M[7],A[2]*M[6]);
        Xmax = max(Xmax, abs(X[1]));
        X[2] = mul_add(A[1],M[9],A[0]*M[8])   + mul_add(A[3],M[11],A[2]*M[10]);
        Xmax = max(Xmax, abs(X[2]));
        X[3] = mul_add(A[1],M[13],A[0]*M[12]) + mul_add(A[3],M[15],A[2]*M[14]);
        Xmax = max(Xmax, abs(X[3]));
        return;
    }
    // quick treatment for small N <= 4
    size_t i;
    switch (N) {
    case 1:
        X[0] = A[0]*M[0];
        Xmax = max(Xmax, abs(X[0]));
        return;
    case 2:
        X[0] = mul_add(A[1],M[1],A[0]*M[0]);
        X[1] = mul_add(A[1],M[3],A[0]*M[2]);
        Xmax = max(Xmax, max(abs(X[0]), abs(X[1])));
        return;
    case 3:
        for (i = 0; i < 3; i++) {
            // manual unrolling
            X[i] = mul_add(A[2],M[2],mul_add(A[1],M[1],A[0]*M[0]));
            Xmax = max(Xmax, abs(X[i]));
            M += 3;
        }
        return;
    default: break;
    }

    // For N > 4, add the rest with 4-way unrolling
    size_t j, x;

    switch (N % 4) {
    case 0:
        for (i = 0; i < N; i++) {
            // manual unrolling
            VectorClass V[4];
            for (j = 0; j < 4; j++)
                V[j] = A[j] * M[j];

            for (x = 4; x < N; x+=4) {
                for (j = 0; j < 4; j++)
                    V[j] = mul_add(A[x+j], M[x+j], V[j]);
            }
            X[i] = (V[0]+V[1])+(V[2]+V[3]);
            M += N;
            Xmax = max(Xmax, abs(X[i]));
        }
        break;

    case 1: {
        const size_t Nm1 = N-1;
        for (i = 0; i < N; i++) {
            // manual unrolling
            VectorClass V[4];
            for (j = 0; j < 4; j++)
                V[j] = A[j] * M[j];

            for (x = 4; x < Nm1; x+=4) {
                for (j = 0; j < 4; j++)
                    V[j] = mul_add(A[x+j], M[x+j], V[j]);
            }
            X[i] = mul_add(A[Nm1], M[Nm1], (V[0]+V[1])+(V[2]+V[3]));
            M += N;
            Xmax = max(Xmax, abs(X[i]));
        }
        break;
    }
    case 2:
        for (i = 0; i < N; i++) {
            // manual unrolling
            VectorClass V[2];
            for (j = 0; j < 2; j++)
                V[j] = A[j] * M[j];

            for (x = 2; x < N; x+=2) {
                for (j = 0; j < 2; j++)
                    V[j] = mul_add(A[x+j], M[x+j], V[j]);
            }
            X[i] = (V[0]+V[1]);
            M += N;
            Xmax = max(Xmax, abs(X[i]));
        }
        break;

    default:
        // odd number of states
        for (i = 0; i < N; i++) {
            // manual unrolling
            VectorClass V[2];
            for (j = 0; j < 2; j++)
                V[j] = A[j] * M[j];

            for (x = 2; x < N-1; x+=2) {
                for (j = 0; j < 2; j++)
                    V[j] = mul_add(A[x+j], M[x+j], V[j]);
            }
            X[i] = mul_add(A[N-1], M[N-1], V[0]+V[1]);
            M += N;
            Xmax = max(Xmax, abs(X[i]));
        }
        break;
    }
}

/**
    compute dot-products of 2 vectors A, B with a single vector D and returns X, Y:
    X +=   A.D = A[0]*D[0] + ... + A[N-1]*D[N-1]
    Y +=   B.D = B[0]*D[0] + ... + B[N-1]*D[N-1]
    @param N number of elements
    @param nstates number of states
    @param A vector of size N
    @param B vector of size N
    @param D vector of size N
    @param[in/out] X += A.D
    @param[in/out] Y += B.D
*/
/* #ifdef KERNEL_FIX_STATES
template <class VectorClass, class Numeric, const size_t N, const bool FMA>
inline void dotProductPairAdd(Numeric *A, Numeric *B, VectorClass *D,
    VectorClass &X, VectorClass &Y)
#else
template <class VectorClass, class Numeric, const bool FMA>
inline void dotProductPairAdd(Numeric *A, Numeric *B, VectorClass *D,
    VectorClass &X, VectorClass &Y, size_t N)
#endif
{
    if (N == 1) {
        X = mul_add(A[0], D[0], X);
        Y = mul_add(B[0], D[0], Y);
        return;
    }
#if JAMES_VERSION
    VectorClass AD[2], BD[2];
    for (size_t j = 0; j < 2; j++) {
        AD[j] = A[j] * D[j];
        BD[j] = B[j] * D[j];
    }
    size_t iStop = N - (N&1);
    for (size_t i = 2; i < iStop; i+=2) {
        for (size_t j = 0; j < 2; j++) {
            AD[j] = mul_add(A[i+j], D[i+j], AD[j]);
            BD[j] = mul_add(B[i+j], D[i+j], BD[j]);
        }
    }
    if ((N & 1) == 0) {
        X += AD[0] + AD[1];
        Y += BD[0] + BD[1];
    } else {
        X += mul_add(A[N-1], D[N-1], AD[0] + AD[1]);
        Y += mul_add(B[N-1], D[N-1], BD[0] + BD[1]);
    }
#else
    size_t i, j;
    if (N % 2 == 0) {
        VectorClass AD[2], BD[2];
        for (j = 0; j < 2; j++) {
            AD[j] = A[j] * D[j];
            BD[j] = B[j] * D[j];
        }
        for (i = 2; i < N; i+=2) {
            for (j = 0; j < 2; j++) {
                AD[j] = mul_add(A[i+j], D[i+j], AD[j]);
                BD[j] = mul_add(B[i+j], D[i+j], BD[j]);
            }
        }
        X += AD[0] + AD[1];
        Y += BD[0] + BD[1];
    } else {
        // odd states
        VectorClass AD[2], BD[2];
        for (j = 0; j < 2; j++) {
            AD[j] = A[j] * D[j];
            BD[j] = B[j] * D[j];
        }
        for (i = 2; i < N-1; i+=2) {
            for (j = 0; j < 2; j++) {
                AD[j] = mul_add(A[i+j], D[i+j], AD[j]);
                BD[j] = mul_add(B[i+j], D[i+j], BD[j]);
            }
        }
        X += mul_add(A[N-1], D[N-1], AD[0] + AD[1]);
        Y += mul_add(B[N-1], D[N-1], BD[0] + BD[1]);
    }
#endif
} */

/**
    compute dot-products of 3 vectors A, B, C with a single vector D and returns X, Y, Z:
    X =   A.D = A[0]*D[0] + ... + A[N-1]*D[N-1]
    Y =   B.D = B[0]*D[0] + ... + B[N-1]*D[N-1]
    Z =   C.D = C[0]*D[0] + ... + C[N-1]*D[N-1]
    @param N number of elements
    @param nstates number of states
    @param A vector of size N
    @param B vector of size N
    @param C vector of size N
    @param D vector of size N
    @param[in/out] X = A.D
    @param[out] Y = B.D
    @param[out] Z = C.D
*/
/**
    compute dot-products of 2 vectors A, B with a single vector D and returns X, Y:
    X = A.D, Y = B.D.  Same 4-wide unrolling as dotProductTriple but drops the 3rd product.
    Used by the NNIDFONLY kernel where ddf (hessian) is not needed for Newton.
*/
#ifdef KERNEL_FIX_STATES
template <class VectorClass, class Numeric, const size_t nstates, const bool FMA, const bool ADD>
inline void dotProductLhDf(Numeric *A, Numeric *B, VectorClass *D,
    VectorClass &X, VectorClass &Y, size_t N)
#else
template <class VectorClass, class Numeric, const bool FMA, const bool ADD>
inline void dotProductLhDf(Numeric *A, Numeric *B, VectorClass *D,
    VectorClass &X, VectorClass &Y, size_t N, size_t nstates)
#endif
{
    size_t i, j;
    size_t N4 = (N & ~3);
    if (N4 > 0) {
        VectorClass AD[4], BD[4];
        for (j = 0; j < 4; j++) {
            AD[j] = A[j] * D[j];
            BD[j] = B[j] * D[j];
        }
        for (i = 4; i < N4; i+=4) {
            for (j = 0; j < 4; j++) {
                AD[j] = mul_add(A[i+j], D[i+j], AD[j]);
                BD[j] = mul_add(B[i+j], D[i+j], BD[j]);
            }
        }
        VectorClass sumA = AD[0] + AD[1] + AD[2] + AD[3];
        VectorClass sumB = BD[0] + BD[1] + BD[2] + BD[3];
        for (size_t r = N4; r < N; r++) {
            sumA += A[r] * D[r];
            sumB += B[r] * D[r];
        }
        if (ADD) {
            X += sumA;
            Y += sumB;
        } else {
            X  = sumA;
            Y  = sumB;
        }
    } else {
        VectorClass sumA(0.0), sumB(0.0);
        for (size_t r = 0; r < N; r++) {
            sumA += A[r] * D[r];
            sumB += B[r] * D[r];
        }
        if (ADD) {
            X += sumA; Y += sumB;
        } else {
            X = sumA; Y = sumB;
        }
    }
}

#ifdef KERNEL_FIX_STATES
template <class VectorClass, class Numeric, const size_t nstates, const bool FMA, const bool ADD>
inline void dotProductTriple(Numeric *A, Numeric *B, Numeric *C, VectorClass *D,
    VectorClass &X, VectorClass &Y, VectorClass &Z, size_t N)
#else
template <class VectorClass, class Numeric, const bool FMA, const bool ADD>
inline void dotProductTriple(Numeric *A, Numeric *B, Numeric *C, VectorClass *D,
    VectorClass &X, VectorClass &Y, VectorClass &Z, size_t N, size_t nstates)
#endif
{
    size_t i, j;
    // [B54] 4-wide SIMD unrolling for better ILP
    size_t N4 = (N & ~3);  // largest multiple of 4
    if (N4 > 0) {
        VectorClass AD[4], BD[4], CD[4];
        for (j = 0; j < 4; j++) {
            AD[j] = A[j] * D[j];
            BD[j] = B[j] * D[j];
            CD[j] = C[j] * D[j];
        }
        for (i = 4; i < N4; i+=4) {
            for (j = 0; j < 4; j++) {
                AD[j] = mul_add(A[i+j], D[i+j], AD[j]);
                BD[j] = mul_add(B[i+j], D[i+j], BD[j]);
                CD[j] = mul_add(C[i+j], D[i+j], CD[j]);
            }
        }
        VectorClass sumA = AD[0] + AD[1] + AD[2] + AD[3];
        VectorClass sumB = BD[0] + BD[1] + BD[2] + BD[3];
        VectorClass sumC = CD[0] + CD[1] + CD[2] + CD[3];
        // Handle remaining 0-3 elements
        for (size_t r = N4; r < N; r++) {
            sumA += A[r] * D[r];
            sumB += B[r] * D[r];
            sumC += C[r] * D[r];
        }
        if (ADD) {
            X += sumA;
            Y += sumB;
            Z += sumC;
        } else {
            X  = sumA;
            Y  = sumB;
            Z  = sumC;
        }
    } else {
        // N < 4: scalar path
        VectorClass sumA(0.0), sumB(0.0), sumC(0.0);
        for (size_t r = 0; r < N; r++) {
            sumA += A[r] * D[r];
            sumB += B[r] * D[r];
            sumC += C[r] * D[r];
        }
        if (ADD) {
            X += sumA; Y += sumB; Z += sumC;
        } else {
            X = sumA; Y = sumB; Z = sumC;
        }
    }
}


/**
    Given three vectors A, B, C, compute X:
    X = A.B.C = A[0]*B[0]*C[0] + ... + A[N-1]*B[N-1]*C[N-1]
    @param N number of elements
    @param A vector of size N
    @param B vector of size N
    @param C vector of size N
    @param[out] X = A.B.C
*/
#ifdef KERNEL_FIX_STATES
template <class VectorClass, class Numeric, const size_t N, const bool FMA>
inline void dotProduct3Vec(Numeric *A, VectorClass *B, VectorClass *C, VectorClass &X)
#else
template <class VectorClass, class Numeric, const bool FMA>
inline void dotProduct3Vec(Numeric *A, VectorClass *B, VectorClass *C, VectorClass &X, size_t N)
#endif
{
    size_t i, j;
    switch (N % 4) {
    case 0: {
        VectorClass V[4];
        for (j = 0; j < 4; j++)
            V[j] = A[j] * B[j] * C[j];
        for (i = 4; i < N; i+=4)
            for (j = 0; j < 4; j++)
                V[j] = mul_add(A[i+j]*B[i+j], C[i+j], V[j]);
        X = (V[0]+V[1])+(V[2]+V[3]);
        break;
    }

    case 1: {
        VectorClass V[4];
        const size_t Nm1 = N-1;
        for (j = 0; j < 4; j++)
            V[j] = A[j] * B[j] * C[j];
        for (i = 4; i < Nm1; i+=4)
            for (j = 0; j < 4; j++)
                V[j] = mul_add(A[i+j]*B[i+j], C[i+j], V[j]);
        X = mul_add(A[Nm1]*B[Nm1], C[Nm1], (V[0]+V[1])+(V[2]+V[3]));
        break;
    }

    case 2: {
        VectorClass V[2];
        for (j = 0; j < 2; j++)
            V[j] = A[j] * B[j] * C[j];
        for (i = 2; i < N; i+=2)
            for (j = 0; j < 2; j++)
                V[j] = mul_add(A[i+j]*B[i+j], C[i+j], V[j]);
        X = (V[0]+V[1]);
        break;
    }

    default: {
        // odd states
        VectorClass V[2];
        for (j = 0; j < 2; j++)
            V[j] = A[j] * B[j] * C[j];
        for (i = 2; i < N-1; i+=2)
            for (j = 0; j < 2; j++)
                V[j] = mul_add(A[i+j]*B[i+j], C[i+j], V[j]);
        X = mul_add(A[N-1]*B[N-1], C[N-1], V[0]+V[1]);
        break;
    }
    }
}


/**
    given three vectors A, B, C and a numeric coefficient D, compute X:
    X = exp(A[0]*D)*B[0]*C[0] + ... exp(A[N-1]*D)*B[N-1]*C[N-1]
    @param N number of elements
    @param A vector of size N
    @param B vector of size N
    @param C vector of size N
    @param D coefficient for A
    @param[out] X = exp(A[0]*D)*B[0]*C[0] + ... exp(A[N-1]*D)*B[N-1]*C[N-1]
*/
#ifdef KERNEL_FIX_STATES
template <class VectorClass, class Numeric, const size_t N, const bool FMA>
inline void dotProductExp(VectorClass *A, VectorClass *B, VectorClass *C, Numeric D, VectorClass &X)
#else
template <class VectorClass, class Numeric, const bool FMA>
inline void dotProductExp(VectorClass *A, VectorClass *B, VectorClass *C, Numeric D, VectorClass &X, size_t N)
#endif
{
    size_t i;
    X = exp(A[0]*D)*B[0]*C[0];
    for (i = 1; i < N; i++)
        X = mul_add(exp(A[i]*D), B[i]*C[i], X);
}


/**
    given two vectors A, B and a numeric coefficient D, compute X:
    X = exp(A[0]*D)*B[0] + ... exp(A[N-1]*D)*B[N-1]
    @param N number of elements
    @param A vector of size N
    @param B vector of size N
    @param D coefficient for A
    @param[out] X = exp(A[0]*D)*B[0] + ... exp(A[N-1]*D)*B[N-1]
*/
#ifdef KERNEL_FIX_STATES
template <class VectorClass, class Numeric, const size_t N, const bool FMA>
inline void dotProductExp(VectorClass *A, VectorClass *B, Numeric D, VectorClass &X)
#else
template <class VectorClass, class Numeric, const bool FMA>
inline void dotProductExp(VectorClass *A, VectorClass *B, Numeric D, VectorClass &X, size_t N)
#endif
{
    size_t i;
    X = exp(A[0]*D)*B[0];
    for (i = 1; i < N; i++)
        X = mul_add(exp(A[i]*D), B[i], X);
}

/* #ifdef KERNEL_FIX_STATES
template <class VectorClass, const bool SAFE_NUMERIC, const size_t nstates>
inline void scaleLikelihood(VectorClass &lh_max, double *invar, double *dad_partial_lh, UBYTE *dad_scale_num,
    size_t ncat_mix)
#else
template <class VectorClass, const bool SAFE_NUMERIC>
inline void scaleLikelihood(VectorClass &lh_max, double *invar, double *dad_partial_lh, UBYTE *dad_scale_num,
    size_t ncat_mix, size_t nstates)
#endif
{
    if (SAFE_NUMERIC) {
        size_t x, i;
        auto underflown = ((lh_max < SCALING_THRESHOLD) & (VectorClass().load_a(invar) == 0.0));
        if (horizontal_or(underflown)) { // at least one site has numerical underflown
            for (x = 0; x < VectorClass::size(); x++)
            if (underflown[x]) {
                // BQM 2016-05-03: only scale for non-constant sites
                // now do the likelihood scaling
                double *partial_lh = &dad_partial_lh[x];
                for (i = 0; i < nstates; i++)
                    partial_lh[i*VectorClass::size()] = ldexp(partial_lh[i*VectorClass::size()], SCALING_THRESHOLD_EXP);
                dad_scale_num[x*ncat_mix] += 1;
            }
        }
    } else {
        size_t x, i;
        auto underflown = (lh_max < SCALING_THRESHOLD) & (VectorClass().load_a(invar) == 0.0);
        if (horizontal_or(underflown)) { // at least one site has numerical underflown
            size_t block = ncat_mix * nstates;
            for (x = 0; x < VectorClass::size(); x++)
            if (underflown[x]) {
                double *partial_lh = &dad_partial_lh[x];
                // now do the likelihood scaling
                for (i = 0; i < block; i++) {
                    partial_lh[i*VectorClass::size()] = ldexp(partial_lh[i*VectorClass::size()], SCALING_THRESHOLD_EXP);
                }
                dad_scale_num[x] += 1;
            }
        }
    }
}*/

#undef JAMES_VERSION

/*******************************************************
 *
 * Helper functions to pre-compute traversal information
 * and buffer to transition matrix
 *
 ******************************************************/

#ifdef KERNEL_FIX_STATES
template<class VectorClass, const int nstates>
#else
template<class VectorClass>
#endif
void PhyloTree::computePartialInfo(TraversalInfo &info, VectorClass* buffer, double *echildren, double *partial_lh_leaves) {

#ifndef KERNEL_FIX_STATES
    size_t nstates = aln->num_states;
#endif

    size_t c, i, x;
    size_t ncat = site_rate->getNRate();
    size_t ncat_mix = (model_factory->fused_mix_rate) ? ncat : ncat*model->getNMixtures();
    size_t block = nstates * ncat_mix;
    size_t tip_block = nstates * model->getNMixtures();
    size_t cat_id[ncat_mix], mix_addr_nstates[ncat_mix], mix_addr[ncat_mix];
    size_t mix_addr_nstates_malign[ncat_mix], mix_addr_malign[ncat_mix];
    size_t denom = (model_factory->fused_mix_rate) ? 1 : ncat;
    for (c = 0; c < ncat_mix; c++) {
        size_t m = c/denom;
        cat_id[c] = c%ncat;
        mix_addr_nstates[c] = m*nstates;
        mix_addr_nstates_malign[c] = m * get_safe_upper_limit(nstates);
        mix_addr[c] = mix_addr_nstates[c]*nstates;
        mix_addr_malign[c] = mix_addr_nstates_malign[c]*nstates;
    }
	double *evec = model->getEigenvectors();
	double *eval = model->getEigenvalues();

    const PhyloNode *dad = info.dad;
    PhyloNode* node = (PhyloNode*)info.dad_branch->node;
    double *echild = echildren;
    if (echild == nullptr)
        echild = info.echildren;
    double *partial_lh_leaf = partial_lh_leaves;
    if (partial_lh_leaf == nullptr)
        partial_lh_leaf = info.partial_lh_leaves;

    //----------- Non-reversible model --------------

    if (!model->useRevKernel()) {
        size_t nstatesqr = nstates*nstates;
        // non-reversible model
        FOR_NEIGHBOR_IT(node, dad, it) {
            PhyloNeighbor *child = (PhyloNeighbor*)*it;
            // precompute information buffer
            if (child->direction == TOWARD_ROOT) {
                // [RFX15-CPULEAFLEN-NR 2026-12-02] GUARANTEED-FIRE (non-reversible
                // path — the actual CPU leaf echild for S28pfamC60, nstates=20):
                // dump CPU leaf branch length + per-cat len_child for EVERY TOWARD_ROOT
                // child (append). Diff vs /tmp/gpu_lench.txt (GPU leaf0). Gated;
                // bit-identical unless IQTREE_CPULEAFLEN set.
                if (getenv("IQTREE_CPULEAFLEN") && child->node->isLeaf()) {
                    FILE* _cl = fopen("/tmp/cpu_leaflen.txt", "a");
                    if (_cl) {
                        fprintf(_cl, "# CPULEAF node=%d leaf=%d len0=%g nrate=%zu denom=%zu\n",
                                (int)node->id, (int)child->node->id,
                                child->getLength(0), (size_t)site_rate->getNRate(), (size_t)denom);
                        for (size_t cc = 0; cc < ncat_mix; cc++)
                            fprintf(_cl, "  C %zu mycat=%zu m=%zu len_child=%g\n",
                                    cc, cat_id[cc], cc/denom,
                                    (double)(site_rate->getRate(cat_id[cc]) * child->getLength(cat_id[cc])));
                        fclose(_cl);
                    }
                }
                // transpose probability matrix
                double mat[nstatesqr];
                for (c = 0; c < ncat_mix; c++) {
                    double len_child = site_rate->getRate(cat_id[c]) * child->getLength(cat_id[c]);
                    model_factory->computeTransMatrix(len_child, mat, c/denom);
                    double *echild_ptr = &echild[c*nstatesqr];
                    for (i = 0; i < nstates; i++) {
                        for (x = 0; x < nstates; x++)
                            echild_ptr[x] = mat[x*nstates+i];
                        echild_ptr += nstates;
                    }
                }
            } else {
                for (c = 0; c < ncat_mix; c++) {
                    double len_child = site_rate->getRate(cat_id[c]) * child->getLength(cat_id[c]);
                    model_factory->computeTransMatrix(len_child, &echild[c*nstatesqr], c/denom);
                }
            }

            // pre compute information for tip
            if (isRootLeaf(child->node)) {
                for (c = 0; c < ncat_mix; c++) {
                    size_t m = c/denom;
                    model->getStateFrequency(partial_lh_leaf + (c*nstates), m);
                }
                partial_lh_leaf += (aln->STATE_UNKNOWN+1)*block;
            } else if (child->node->isLeaf()) {
                if (getenv("IQTREE_CPU_LEAF_TRACE")) {
                    static std::atomic<int> _lt{0}; if (_lt.fetch_add(1) < 4)
                        fprintf(stderr, "[CPULEAF-TRACE] in !useRevKernel leaf path, leaf_id=%d child_isLeaf=%d useRev=%d\n",
                            (int)child->node->id, (int)child->node->isLeaf(), (int)model->useRevKernel());
                }
                if (getenv("IQTREE_CPU_LEAF") && (int)child->node->id == atoi(getenv("IQTREE_CPU_LEAF"))) {
                    static std::atomic<int> _clf_fire{0};
                    if (_clf_fire.fetch_add(1) < 8)
                        fprintf(stderr, "[CPU-LEAF-FIRE] leaf=%d node(dad)=%d buffer_mem_save-arg-echildren=%p\n", (int)child->node->id, (int)node->id, (void*)echild);
                }
                //vector<int>::iterator it;
                if (nstates % VectorClass::size() == 0) {
                    // vectorized version
                    for (int state = 0; state <= aln->STATE_UNKNOWN; state++) {
                        const VectorClass *this_tip_partial_lh = (VectorClass*)&tip_partial_lh[state*nstates];
                        double *this_partial_lh_leaf = &partial_lh_leaf[state*block];
                        VectorClass *echild_ptr = (VectorClass*)echild;
                        for (x = 0; x < block; x++) {
                            VectorClass vchild = echild_ptr[0] * this_tip_partial_lh[0];
                            for (i = 1; i < nstates/VectorClass::size(); i++)
                                vchild += echild_ptr[i] * this_tip_partial_lh[i];
                            echild_ptr += nstates/VectorClass::size();
                            this_partial_lh_leaf[x] = horizontal_add(vchild);
                        }
                    }
                } else {
                    // non-vectorized version
                    for (int state = 0; state <= aln->STATE_UNKNOWN; state++) {
                        const double *this_tip_partial_lh = &tip_partial_lh[state*nstates];
                        double *this_partial_lh_leaf = &partial_lh_leaf[state*block];
                        double *echild_ptr = echild;
                        for (x = 0; x < block; x++) {
                            double vchild = 0.0;
                            for (i = 0; i < nstates; i++) {
                                vchild += echild_ptr[i] * this_tip_partial_lh[i];
                            }
                            echild_ptr += nstates;
                            this_partial_lh_leaf[x] = vchild;
                        }
                    }
                }
                // [RFX15-CPULEAF 2026-12-19] dump CPU leaf partial_lh_leaf (state 0)
                // for a target leaf id, c=0..7, to compare vs GPU /tmp/gpu_leafblob_id.txt.
                if (getenv("IQTREE_CPU_LEAF") && (int)child->node->id == atoi(getenv("IQTREE_CPU_LEAF"))) {
                    static std::set<long long> _cleaf_seen;
                    long long _ck = (long long)child->node->id;
                    if (_cleaf_seen.count(_ck)==0) {
                        _cleaf_seen.insert(_ck);
                        const double* _row0 = &partial_lh_leaf[0];  // state 0 block
                        FILE* _clf = fopen("/tmp/cpu_leafblob_id.txt", "a");
                        if (_clf) {
                            fprintf(_clf, "# cpu leaf=%d state=0 ncat_mix=%zu nstates=%zu\n", (int)child->node->id, ncat_mix, nstates);
                            // [RFX15-LEAFCAT 2026-12-20] c=0,40,60,100,200 to test m>=15 (c>=60)
                            for (size_t c : {0, 40, 60, 100, 200}) {
                                if (c >= ncat_mix) continue;
                                fprintf(_clf, "c=%zu", c);
                                for (size_t x = 0; x < nstates; x++)
                                    fprintf(_clf, " %.17e", (double)_row0[c * nstates + x]);
                                fprintf(_clf, "\n");
                            }
                            fclose(_clf);
                        }
                    }
                }
                partial_lh_leaf += aln->STATE_UNKNOWN * block;
                for (x = 0; x < block; x++) {
                    partial_lh_leaf[x] = 1.0;
                }
                partial_lh_leaf += block;
            }
            echild += block*nstates;
        }
        return;
    } // END non-reversible model

    //----------- Reversible model --------------
    if (nstates % VectorClass::size() == 0) {
        // vectorized version
        VectorClass *expchild = (VectorClass*)buffer;
        // [RFX15-LENCHDUMP-CPU 2026-12-02] dump CPU len_child for the first
        // TOWARD_ROOT child (the leaf's branch) so it can be diffed against
        // /tmp/gpu_lench.txt. Gated; bit-identical unless set.
        {
            static std::atomic<int> _lchcpu_done{0};
            const char* _lchenv = getenv("IQTREE_LENCHDUMP");
            if (_lchenv && _lchcpu_done.load() == 0) {
                // Write on the FIRST node that actually has a TOWARD_ROOT leaf child.
                bool _have = false;
                FOR_NEIGHBOR_IT(node, dad, _jit) {
                    PhyloNeighbor *jchild = (PhyloNeighbor*)*_jit;
                    if (!jchild->node->isLeaf() || jchild->direction != TOWARD_ROOT) continue;
                    _have = true;
                    if (_lchcpu_done.exchange(1) == 0) {
                        FILE* _cpf = fopen("/tmp/cpu_lench.txt", "w");
                        if (_cpf) {
                            fprintf(_cpf, "# CPU computePartialInfo node=%d leaf-child=%d\n", (int)node->id, (int)jchild->node->id);
                            fprintf(_cpf, "# raw length=%g nrate=%zu\n", jchild->getLength(0), (size_t)site_rate->getNRate());
                            for (int g = 0; g < (int)site_rate->getNRate(); g++)
                                fprintf(_cpf, "RATE %d %g\n", g, site_rate->getRate(g));
                            for (size_t c = 0; c < ncat_mix; c++)
                                fprintf(_cpf, "C %zu len_child=%g\n", c, (double)(site_rate->getRate(cat_id[c]) * jchild->getLength(cat_id[c])));
                            fclose(_cpf); fflush(nullptr);
                        }
                    }
                    break;
                }
                (void)_have;
            }
        }
        FOR_NEIGHBOR_IT(node, dad, it) {
            PhyloNeighbor *child = (PhyloNeighbor*)*it;
            // [RFX15-STRUCT 2026-12-02] env-gated (IQTREE_STRUCT): for the
            // TOWARD_ROOT children of node==IQTREE_STRUCT_NODE (or the root,
            // dad_branch->node with no dad), dump child id, isLeaf, dir, and
            // per-category len_child, plus the dad_branch length. Bit-identical
            // unless IQTREE_STRUCT set. Lets us map the tree + find the scored
            // branch's tip vs internal children and their edge lengths.
            if (getenv("IQTREE_STRUCT")) {
                const char* _sn = getenv("IQTREE_STRUCT_NODE");
                bool _fire = (_sn && atoi(_sn) == (int)node->id);
                if (!_sn) { /* fire for root only if IQTREE_STRUCT_ROOT=1 */
                    _fire = (getenv("IQTREE_STRUCT_ROOT") && (int)node->id == (int)root->id);
                }
                if (_fire) {
                    static std::atomic<int> _st_done{0};
                    if (_st_done.exchange(1) == 0) {
                        FILE* _sf = fopen("/tmp/cpu_struct.txt", "w");
                        if (_sf) {
                            fprintf(_sf, "# CPUSTRUCT node=%d dad=%d dad_branch_len=%.10g ncat_mix=%zu ncat=%zu\n",
                                    (int)node->id, (int)dad->id, (double)info.dad_branch->getLength(0),
                                    (size_t)ncat_mix, (size_t)ncat);
                            FOR_NEIGHBOR_IT(node, dad, _sit) {
                                PhyloNeighbor* _schild = (PhyloNeighbor*)(*_sit);
                                fprintf(_sf, "CHILD id=%d leaf=%d dir=%d rawlen=%.10g",
                                        (int)_schild->node->id, (int)_schild->node->isLeaf(),
                                        (int)_schild->direction, (double)_schild->getLength(0));
                                for (size_t cc = 0; cc < ncat_mix; cc++) {
                                    if (cc % ncat != 0) continue;  // one per mycat
                                    fprintf(_sf, " L[%zu]=%.10g", cc,
                                            (double)(site_rate->getRate(cat_id[cc]) * _schild->getLength(cat_id[cc])));
                                }
                                fprintf(_sf, "\n");
                            }
                            fclose(_sf); fflush(nullptr);
                        }
                    }
                }
            }
            VectorClass *echild_ptr = (VectorClass*)echild;
            // precompute information buffer
            for (c = 0; c < ncat_mix; c++) {
                VectorClass len_child = site_rate->getRate(cat_id[c]) * child->getLength(cat_id[c]);
                double *eval_ptr = eval + mix_addr_nstates_malign[c];
                double *evec_ptr = evec + mix_addr_malign[c];
                for (i = 0; i < nstates/VectorClass::size(); i++) {
                    // eval is not aligned!
                    expchild[i] = exp(VectorClass().load_a(&eval_ptr[i*VectorClass::size()]) * len_child);
                }
                for (x = 0; x < nstates; x++) {
                    for (i = 0; i < nstates/VectorClass::size(); i++) {
                        // evec is not be aligned!
                        echild_ptr[i] = (VectorClass().load_a(&evec_ptr[x*nstates+i*VectorClass::size()]) * expchild[i]);
                    }
                    echild_ptr += nstates/VectorClass::size();
                }
            }
            // [RFX15-CPUINTEC2 2026-12-22] env-gated: dump CPU echild for a
            // specific (node, child) edge, all 240 c's, in the SAME layout as
            // the GPU ECD2H probe (/tmp/gpu_echild_dev.txt) so a 1:1 diff
            // isolates device-vs-host.  Gated on IQTREE_CPUINTEC2_NODE and
            // IQTREE_CPUINTEC2_CHILD.  Writes /tmp/cpu_echild_edge.txt.
            // Bit-identical when unset.
            if (getenv("IQTREE_CPUINTEC2_NODE")) {
                int _n2 = atoi(getenv("IQTREE_CPUINTEC2_NODE"));
                int _c2 = atoi(getenv("IQTREE_CPUINTEC2_CHILD"));
                if ((int)node->id == _n2)
                    fprintf(stderr, "[CPUINTEC2] node=%d child_node=%d child_id=%d isLeaf=%d\n",
                            (int)node->id, (int)child->node->id, (int)child->id, (int)child->node->isLeaf());
                if ((int)node->id == _n2 && (int)child->node->id == _c2) {
                    static std::atomic<int> _c2_fire{0};
                    if (_c2_fire.exchange(1) == 0) {
                        FILE* _f2 = fopen("/tmp/cpu_echild_edge.txt", "w");
                        if (_f2) {
                            fprintf(_f2, "# cpu_echild node=%d child=%d ncat_mix=%zu nstates=%zu\n",
                                    (int)node->id, (int)child->id, (size_t)ncat_mix, (size_t)nstates);
                            for (size_t cc = 0; cc < ncat_mix; cc++)
                                for (size_t xx = 0; xx < nstates; xx++) {
                                    fprintf(_f2, "C %d %zu %zu", (int)child->id, cc, xx);
                                    for (size_t ii = 0; ii < nstates; ii++)
                                        fprintf(_f2, "%s%.17g", (ii ? "," : " "),
                                                echild[(cc*nstates + xx)*nstates + ii]);
                                    fprintf(_f2, "\n");
                                }
                            fclose(_f2);
                            fprintf(stderr, "[RFX15-CPUINTEC2] wrote /tmp/cpu_echild_edge.txt node=%d child=%d\n", _n2, _c2);
                            fflush(stderr);
                        }
                    }
                }
            }
            // pre compute information for tip
            if (!child->node->isLeaf()) {
                // [RFX15-INTEC 2026-12-02] env-gated (IQTREE_CPUINTEC):
                // dump the CPU echild for the INTERNAL edge (node 41 -> 40) at
                // c=0, matching the GPU's /tmp/gpu_intechd.txt, so the two
                // internal-edge echild chunks (copied by the GPU from info.echildren)
                // can be diffed for the SAME edge + SAME gamma rates.
                if (getenv("IQTREE_CPUINTEC") && node->id == 41 && child->node->id == 40) {
                    static std::atomic<int> _citec{0};
                    if (_citec.exchange(1) == 0) {
                        FILE* _ifp = fopen("/tmp/cpu_intechd.txt", "w");
                        if (_ifp) {
                            size_t _m0 = 0;
                            double _ilen0 = site_rate->getRate(0) * child->getLength(0);
                            const double* _iep = eval + _m0 * get_safe_upper_limit((int)nstates);
                            const double* _iev = evec + _m0 * get_safe_upper_limit((int)nstates) * nstates;
                            fprintf(_ifp, "# CPUINTEC edge=41->40 c=0 rawlen=%.10g len_c0=%.10g\n",
                                    (double)child->getLength(0), _ilen0);
                            for (size_t xx = 0; xx < nstates; xx++)
                                for (size_t ii = 0; ii < nstates; ii++)
                                    fprintf(_ifp, "40 %zu %zu %.17g\n", xx, ii,
                                            _iev[xx*nstates+ii] * std::exp(_iep[ii]*_ilen0));
                            fclose(_ifp); fflush(nullptr);
                        }
                    }
                }
            }
            if (child->node->isLeaf()) {
                // [RFX15-LEAFALL 2026-12-02] env-gated (IQTREE_CPULEAFALL):
                // dump the CPU leaf echild for EVERY leaf (TOWARD_ROOT child) at
                // c=0 (one mycat) so it can be diffed against the GPU's
                // /tmp/gpu_leafechild_all.txt per leaf. Fires once per process.
                if (getenv("IQTREE_CPULEAFALL") && child->direction == TOWARD_ROOT) {
                    static std::atomic<int> _clall{0};
                    if (_clall.exchange(1) == 0) {
                        FILE* _lf = fopen("/tmp/cpu_leafechild_all.txt", "w");
                        if (_lf) {
                            FOR_NEIGHBOR_IT(node, dad, _lait) {
                                PhyloNeighbor* _lc = (PhyloNeighbor*)(*_lait);
                                if (!_lc->node->isLeaf()) continue;
                                double _len0 = (double)(site_rate->getRate(0) * _lc->getLength(0));
                                size_t _m0 = 0;  // c=0 -> m=0 (fused) or 0 (nonfused)
                                const double *_ev = eval + _m0 * get_safe_upper_limit((int)nstates);
                                const double *_ee = evec + _m0 * get_safe_upper_limit((int)nstates) * nstates;
                                fprintf(_lf, "# CPULEAFALL leaf=%d parent=%d rawlen=%.10g len_c0=%.10g\n",
                                        (int)_lc->node->id, (int)node->id,
                                        (double)_lc->getLength(0), _len0);
                                for (size_t xx = 0; xx < nstates; xx++)
                                    for (size_t ii = 0; ii < nstates; ii++)
                                        fprintf(_lf, "%d %zu %zu %.17g\n",
                                                (int)_lc->node->id, xx, ii,
                                                _ee[xx*nstates+ii] * std::exp(_ev[ii]*_len0));
                            }
                            fclose(_lf); fflush(nullptr);
                        }
                    }
                }
                // [RFX15-ECDUMP-CPU 2026-12-02] dump CPU echild for c=0,67,71.
                // [RFX15-ECDUMP53 2026-12-21] dump CPU leaf echild + len_child for
                // leaf 53 (node241's tip child) at c=0 and c=60, to diff 1:1 against
                // the GPU leaf echild (IQTREE_ECDUMP53 in phylotree_gpu.cpp).
                if (getenv("IQTREE_ECDUMP53") && (int)child->node->id == 53 && child->direction == TOWARD_ROOT) {
                    static std::atomic<int> _ecd53_done{0};
                    if (_ecd53_done.exchange(1) == 0) {
                        FILE* _df = fopen("/tmp/cpu_echild53.txt", "w");
                        if (_df) {
                            for (size_t cc : {0, 60}) {
                                if (cc >= ncat_mix) continue;
                                fprintf(_df, "# CPU node=%d leaf=53 c=%zu len_child=%.12g mycat=%zu\n",
                                        (int)node->id, cc,
                                        (double)(site_rate->getRate(cat_id[cc]) * child->getLength(cat_id[cc])),
                                        (size_t)cat_id[cc]);
                                for (size_t xx = 0; xx < nstates; xx++)
                                    for (size_t ii = 0; ii < nstates; ii++)
                                        fprintf(_df, "c%zu %zu %zu %.17g\n", cc, xx, ii,
                                                echild[(cc * nstates + xx) * nstates + ii]);
                            }
                            fclose(_df); fflush(nullptr);
                        }
                        fprintf(stderr, "[ECDUMP53] wrote /tmp/cpu_echild53.txt\n"); fflush(stderr);
                    }
                }
                if (getenv("IQTREE_ECDUMP") && child->direction == TOWARD_ROOT) {
                    static std::atomic<int> _ecdcpu_done{0};
                    if (_ecdcpu_done.exchange(1) == 0) {
                        FILE* _df = fopen("/tmp/cpu_echild.txt", "a");
                        if (_df) {
                            for (size_t cc = 0; cc < ncat_mix; cc++) {
                                if (cc != 0 && cc != 67 && cc != 71) continue;
                                fprintf(_df, "# CPU node=%d leaf=%d c=%zu len_child=%.9g\n",
                                        (int)node->id, (int)child->node->id, cc,
                                        (double)(site_rate->getRate(cat_id[cc]) * child->getLength(cat_id[cc])));
                                for (size_t xx = 0; xx < nstates; xx++)
                                    for (size_t ii = 0; ii < nstates; ii++)
                                        fprintf(_df, "%zu %zu %zu %.17g\n", cc, xx, ii,
                                                echild[(cc * nstates + xx) * nstates + ii]);
                            }
                            fclose(_df);
                        }
                    }
                }
                //vector<int>::iterator it;

                for (int state = 0; state <= aln->STATE_UNKNOWN; state++) {
                    double *this_partial_lh_leaf = partial_lh_leaf + state*block;
                    VectorClass *echild_ptr = (VectorClass*)echild;
                    for (c = 0; c < ncat_mix; c++) {
                        VectorClass *this_tip_partial_lh = (VectorClass*)(tip_partial_lh + state*tip_block + mix_addr_nstates[c]);
                        for (x = 0; x < nstates; x++) {
                            VectorClass vchild = echild_ptr[0] * this_tip_partial_lh[0];
                            for (i = 1; i < nstates/VectorClass::size(); i++) {
                                vchild = mul_add(echild_ptr[i], this_tip_partial_lh[i], vchild);
                            }
                            this_partial_lh_leaf[x] = horizontal_add(vchild);
                            echild_ptr += nstates/VectorClass::size();
                        }
                        this_partial_lh_leaf += nstates;
                    }
                }
                // [RFX15-CPULEAFREV 2026-12-20] dump CPU leaf partial for a
                // target leaf id at ALL states, c=0, to compare vs GPU leaf blob.
                if (getenv("IQTREE_CPU_LEAF_REV") && (int)child->node->id == atoi(getenv("IQTREE_CPU_LEAF_REV"))) {
                    static std::atomic<int> _clr_fire{0};
                    if (_clr_fire.fetch_add(1) < 2) {
                        FILE* _clrf = fopen("/tmp/cpu_leafblob_rev.txt", "w");
                        if (_clrf) {
                            fprintf(_clrf, "# cpu leaf=%d ncat_mix=%zu nstates=%zu SU1=%d\n",
                                    (int)child->node->id, ncat_mix, nstates, (int)(aln->STATE_UNKNOWN+1));
                            for (int st = 0; st <= (int)aln->STATE_UNKNOWN; st++) {
                                fprintf(_clrf, "state=%d c=0:", st);
                                for (size_t xx = 0; xx < nstates; xx++)
                                    fprintf(_clrf, " %.17e", (double)partial_lh_leaf[(size_t)st*block + 0*nstates + xx]);
                                fprintf(_clrf, "\n");
                            }
                            fclose(_clrf);
                            fprintf(stderr, "[CPU-LEAF-REV] wrote /tmp/cpu_leafblob_rev.txt leaf=%d\n", (int)child->node->id);
                            fflush(stderr);
                        }
                    }
                }
                // [RFX15-CPULEAFPART 2026-12-21] dump FULL CPU leaf partial
                // (all states, all categories) for a target leaf id, to diff
                // 1:1 against the GPU leaf_blob in /tmp/gpu_leafpart.txt.
                if (getenv("IQTREE_CPULEAFPART") && (int)child->node->id == atoi(getenv("IQTREE_CPULEAFPART"))) {
                    static std::atomic<int> _clp_done{0};
                    if (_clp_done.exchange(1) == 0) {
                        FILE* _clp = fopen("/tmp/cpu_leafpart.txt", "w");
                        if (_clp) {
                            fprintf(_clp, "# cpu leaf=%d ncat_mix=%zu nstates=%zu SU1=%d tip_block=%zu tip_partial_lh=%p\n",
                                    (int)child->node->id, ncat_mix, nstates, (int)(aln->STATE_UNKNOWN+1),
                                    tip_block, (void*)tip_partial_lh);
                            for (int st = 0; st <= (int)aln->STATE_UNKNOWN; st++) {
                                for (size_t cc = 0; cc < ncat_mix; cc++) {
                                    fprintf(_clp, "st=%d c=%zu:", st, cc);
                                    for (size_t xx = 0; xx < nstates; xx++)
                                        fprintf(_clp, " %.17e", (double)partial_lh_leaf[(size_t)st*block + cc*nstates + xx]);
                                    fprintf(_clp, "\n");
                                }
                            }
                            fclose(_clp);
                            fprintf(stderr, "[CPULEAFPART] leaf=%d wrote /tmp/cpu_leafpart.txt\n", (int)child->node->id);
                            fflush(stderr);
                        }
                    }
                }
                size_t addr = aln->STATE_UNKNOWN * block;
                for (x = 0; x < block; x++) {
                    partial_lh_leaf[addr+x] = 1.0;
                }
                partial_lh_leaf += (aln->STATE_UNKNOWN+1)*block;
            }
            // [RFX15-CPULEAFREV3 2026-12-20] dump CPU tip_partial_lh for state 11, c=0.
            if (getenv("IQTREE_CPU_TIPROW_REV") && (int)child->node->id == atoi(getenv("IQTREE_CPU_ECHILD_REV") ? getenv("IQTREE_CPU_ECHILD_REV") : "0")) {
                static std::atomic<int> _trr_fire{0};
                if (_trr_fire.fetch_add(1) < 2) {
                    FILE* _trrf = fopen("/tmp/cpu_tiprow_rev.txt", "w");
                    if (_trrf) {
                        for (int st = 0; st <= (int)aln->STATE_UNKNOWN; st++) {
                            fprintf(_trrf, "state=%d c=0:", st);
                            for (size_t ii = 0; ii < nstates; ii++)
                                fprintf(_trrf, " %.17e", (double)tip_partial_lh[(size_t)st*tip_block + 0*nstates + ii]);
                            fprintf(_trrf, "\n");
                        }
                        fclose(_trrf);
                        fprintf(stderr, "[CPU-TIPROW-REV] wrote /tmp/cpu_tiprow_rev.txt\n");
                        fflush(stderr);
                    }
                }
            }
            // [RFX15-CPULEAFREV2 2026-12-20] dump CPU echild for a target leaf (c=0).
            if (getenv("IQTREE_CPU_ECHILD_REV") && (int)child->node->id == atoi(getenv("IQTREE_CPU_ECHILD_REV"))) {
                static std::atomic<int> _ecr_fire{0};
                if (_ecr_fire.fetch_add(1) < 2) {
                    FILE* _ecrf = fopen("/tmp/cpu_echild_rev.txt", "w");
                    if (_ecrf) {
                        double _lc = site_rate->getRate(cat_id[0]) * child->getLength(0);
                        fprintf(_ecrf, "# cpu echild leaf=%d c=0 len=%.9g\n", (int)child->node->id, _lc);
                        for (size_t xx = 0; xx < nstates; xx++)
                            for (size_t ii = 0; ii < nstates; ii++)
                                fprintf(_ecrf, "%zu %zu %zu %.17g\n", 0, xx, ii,
                                        echild[(0 * nstates + xx) * nstates + ii]);
                        // [RFX15-CPULEAFVEC 2026-12-20] dump CPU eval[0..nstates) m=0 + evec row0
                        const size_t _SU = get_safe_upper_limit((int)nstates);
                        const double* _cep = eval + 0 * _SU;
                        const double* _cev = evec + 0 * _SU * nstates;
                        fprintf(_ecrf, "eval m=0:");
                        for (size_t ii = 0; ii < nstates; ii++) fprintf(_ecrf, " %.17e", _cep[ii]);
                        fprintf(_ecrf, "\nevec row0 (x=0) m=0:");
                        for (size_t ii = 0; ii < nstates; ii++) fprintf(_ecrf, " %.17e", _cev[0 * nstates + ii]);
                        fprintf(_ecrf, "\n");
                        fclose(_ecrf);
                        fprintf(stderr, "[CPU-ECHILD-REV] wrote /tmp/cpu_echild_rev.txt leaf=%d\n", (int)child->node->id);
                        fflush(stderr);
                    }
                }
            }
            echild += block*nstates;
        }
//        aligned_free(expchild);
    } else {
        // non-vectorized version
        double expchild[nstates];
        FOR_NEIGHBOR_IT(node, dad, it) {
            PhyloNeighbor *child = (PhyloNeighbor*)*it;
            // precompute information buffer
            double *echild_ptr = echild;
            for (c = 0; c < ncat_mix; c++) {
                double len_child = site_rate->getRate(cat_id[c]) * child->getLength(cat_id[c]);
                const double *eval_ptr = eval + mix_addr_nstates_malign[c];
                const double *evec_ptr = evec + mix_addr_malign[c];
                for (i = 0; i < nstates; i++) {
                    expchild[i] = exp(eval_ptr[i]*len_child);
                }
                for (x = 0; x < nstates; x++) {
                    for (i = 0; i < nstates; i++) {
                        echild_ptr[i] = evec_ptr[x*nstates+i] * expchild[i];
                    }
                    echild_ptr += nstates;
                }
            }
            // pre compute information for tip
            if (child->node->isLeaf()) {
                //vector<int>::iterator it;
                for (int state = 0; state <= aln->STATE_UNKNOWN; state++) {
                    double *this_partial_lh_leaf = partial_lh_leaf + state*block;
                    double *echild_ptr = echild;
                    for (c = 0; c < ncat_mix; c++) {
                        const double *this_tip_partial_lh = tip_partial_lh + state*tip_block + mix_addr_nstates[c];
                        for (x = 0; x < nstates; x++) {
                            double vchild = echild_ptr[0] * this_tip_partial_lh[0];
                            for (i = 1; i < nstates; i++) {
                                vchild += echild_ptr[i] * this_tip_partial_lh[i];
                            }
                            this_partial_lh_leaf[x] = vchild;
                            echild_ptr += nstates;
                        }
                        this_partial_lh_leaf += nstates;
                    }
                }
                size_t addr = aln->STATE_UNKNOWN * block;
                for (x = 0; x < block; x++) {
                    partial_lh_leaf[addr+x] = 1.0;
                }
                partial_lh_leaf += (aln->STATE_UNKNOWN+1)*block;
            }
            echild += block*nstates;
        }
    }
}

#ifndef KERNEL_FIX_STATES
template<class VectorClass>
inline void computeBounds(int threads, int packets, size_t elements, vector<size_t> &limits) {
    //It is assumed that threads divides packets evenly
    limits.reserve(packets+1);
    elements = roundUpToMultiple(elements, VectorClass::size());
    size_t block_start = 0;
    
    for (int wave = packets/threads; wave>=1; --wave) {
        size_t elementsThisWave = (elements-block_start);
        if (1<wave) {
            elementsThisWave = (elementsThisWave * 3) / 4;
        }
        elementsThisWave = roundUpToMultiple(elementsThisWave, VectorClass::size());
        size_t stopElementThisWave = block_start + elementsThisWave;
        for (int threads_to_go=threads; 1<=threads_to_go; --threads_to_go) {
            limits.push_back(block_start);
            size_t block_size = (stopElementThisWave - block_start)/threads_to_go;
            block_size = roundUpToMultiple(block_size, VectorClass::size());
            block_start += block_size;
        }
    }
    limits.push_back(elements);
    
    if (limits.size() != packets+1) {
        if (Params::getInstance().num_threads == 0)
            outError("Too many threads may slow down analysis [-nt option]. Reduce threads");
        else
            outError("Too many threads may slow down analysis [-nt option]. Reduce threads or use -nt AUTO to automatically determine it");
    }
}
#endif

#ifdef KERNEL_FIX_STATES
template<class VectorClass, const int nstates>
#else
template<class VectorClass>
#endif
void PhyloTree::computeTraversalInfo(PhyloNode *node, PhyloNode *dad, bool compute_partial_lh) {

    if ((tip_partial_lh_computed & 1) == 0)
        computeTipPartialLikelihood();

    traversal_info.clear();
#ifndef KERNEL_FIX_STATES
    size_t nstates = aln->num_states;
#endif
    // reserve beginning of buffer_partial_lh for other purpose
    size_t ncat_mix = (model_factory->fused_mix_rate) ? site_rate->getNRate() : site_rate->getNRate()*model->getNMixtures();
    // [RFX15-NMIXDBG-CTI 2026-12-18] computeTraversalInfo sees 47 comps (ncat_mix=188)
    // while the L1596 fill sees 60 (240) in the SAME binary -> locate the divergence.
    {
        static std::atomic<int> _nmixdbg_cti_once{0};
        // [GATE 2026-12-29] Gated behind IQTREE_GPU_DEBUG=1 so bare --kernel-gpu
        // has zero diagnostic stderr spam in production/timed runs.
        if (getenv("IQTREE_GPU_DEBUG") && getenv("IQTREE_GPU_DEBUG")[0] != '0' && _nmixdbg_cti_once.exchange(1) == 0) {
            int _mmix = -1;
            try { _mmix = model->getNMixtures(); } catch (...) {}
            fprintf(stderr, "[RFX15-NMIXDBG-CTI] nstates=%zu ncat=site_rate->getNRate()=%zu "
                    "fused_mix_rate=%d ncat_mix=%zu model->getNMixtures()=%d model_ptr=%p "
                    "site_rate_ptr=%p block=%zu\n",
                    (size_t)aln->num_states, site_rate->getNRate(), (int)model_factory->fused_mix_rate,
                    ncat_mix, _mmix, (void*)model, (void*)site_rate, (size_t)aln->num_states * ncat_mix);
            fflush(stderr);
        }
    }
    size_t block = aln->num_states * ncat_mix;
    double *buffer = buffer_partial_lh + block*VectorClass::size()*num_packets + get_safe_upper_limit(block)*(aln->STATE_UNKNOWN+2);

    // more buffer for non-reversible models
    if (!model->useRevKernel()) {
        buffer += get_safe_upper_limit(3*block*nstates);
        buffer += get_safe_upper_limit(block)*(aln->STATE_UNKNOWN+1)*2;
        buffer += block*2*VectorClass::size()*num_packets;
    }

    // sort subtrees for mem save technique
    if (params->lh_mem_save == LM_MEM_SAVE) {
//        sortNeighborBySubtreeSize(node, dad);
//        sortNeighborBySubtreeSize(dad, node);
        int node_size = node->computeSize(dad);
        int dad_size = dad->computeSize(node);
//        PhyloNeighbor *dad_branch = (PhyloNeighbor*)dad->findNeighbor(node);
//        PhyloNeighbor *node_branch = (PhyloNeighbor*)node->findNeighbor(dad);
        if (node_size < dad_size) {
            // swap node and dad due to tree size
            PhyloNode *tmp = node;
            node = dad;
            dad = tmp;
        }

    }

    PhyloNeighbor *dad_branch = (PhyloNeighbor*)dad->findNeighbor(node);
    PhyloNeighbor *node_branch = (PhyloNeighbor*)node->findNeighbor(dad);
    bool dad_locked = computeTraversalInfo(dad_branch, dad, buffer);
    bool node_locked = computeTraversalInfo(node_branch, node, buffer);
    if (params->lh_mem_save == LM_MEM_SAVE) {
        if (dad_locked)
            mem_slots.unlock(dad_branch);
        if (node_locked)
            mem_slots.unlock(node_branch);
    }

    if (verbose_mode >= VB_DEBUG && traversal_info.size() > 0) {
        Node *saved = root;
        root = dad;
        drawTree(cout);
        root = saved;
    }

    if (traversal_info.empty())
        return;

    if (!model->isSiteSpecificModel()) {

        int num_info = traversal_info.size();

        if (verbose_mode >= VB_DEBUG) {
            cout << "traversal order:";
            for (auto it = traversal_info.begin(); it != traversal_info.end(); it++) {
                cout << "  ";
                if (it->dad->isLeaf())
                    cout << it->dad->name;
                else
                    cout << it->dad->id;
                cout << "->";
                if (it->dad_branch->node->isLeaf())
                    cout << it->dad_branch->node->name;
                else
                    cout << it->dad_branch->node->id;
                if (params->lh_mem_save == LM_MEM_SAVE) {
                    if (it->dad_branch->partial_lh_computed)
                        cout << " [";
                    else
                        cout << " (";
                    cout << mem_slots.findNei(it->dad_branch) - mem_slots.begin();
                    if (it->dad_branch->partial_lh_computed)
                        cout << "]";
                    else
                        cout << ")";
                }
            }
            cout << endl;
        }

        
        if (!Params::getInstance().buffer_mem_save) {
#ifdef _OPENMP
#pragma omp parallel if (num_info >= 3) num_threads(num_threads)
        {
            VectorClass *buffer_tmp = (VectorClass*)buffer + aln->num_states*omp_get_thread_num();
#pragma omp for schedule(static)
#else
            VectorClass *buffer_tmp = (VectorClass*)buffer;
#endif
            for (int i = 0; i < num_info; i++) {
            #ifdef KERNEL_FIX_STATES
                computePartialInfo<VectorClass, nstates>(traversal_info[i], buffer_tmp);
            #else
                computePartialInfo<VectorClass>(traversal_info[i], buffer_tmp);
            #endif
            }
#ifdef _OPENMP
        }
#endif
        }
    }

    if (compute_partial_lh) {
        vector<size_t> limits;
        size_t orig_nptn = roundUpToMultiple(aln->size(), VectorClass::size());
        size_t nptn      = roundUpToMultiple(orig_nptn+model_factory->unobserved_ptns.size(),VectorClass::size());
        computeBounds<VectorClass>(num_threads, num_packets, nptn, limits);

        #ifdef _OPENMP
        #pragma omp parallel for schedule(dynamic,1) num_threads(num_threads)
        #endif
        for (int packet_id = 0; packet_id < num_packets; ++packet_id) {
            for (auto it = traversal_info.begin(); it != traversal_info.end(); it++) {
                computePartialLikelihood(*it, limits[packet_id], limits[packet_id+1], packet_id);
            }
        }
        traversal_info.clear();
    }
    return;
}

/*******************************************************
 *
 * NEW! highly-vectorized partial likelihood function
 *
 ******************************************************/

#ifdef KERNEL_FIX_STATES
template <class VectorClass, const bool SAFE_NUMERIC, const int nstates, const bool FMA, const bool SITE_MODEL>
void PhyloTree::computePartialLikelihoodSIMD(TraversalInfo &info
                                             , size_t ptn_lower, size_t ptn_upper, int packet_id)
#else
template <class VectorClass, const bool SAFE_NUMERIC, const bool FMA, const bool SITE_MODEL>
void PhyloTree::computePartialLikelihoodGenericSIMD(TraversalInfo &info
                                                    , size_t ptn_lower, size_t ptn_upper, int packet_id)
#endif
{
    // [CPU-FALLBACK-AUDIT 2026-12-29] RAII timer + cudaMemGetInfo logger for
    // CPU fallbacks in computePartialLikelihoodSIMD. Gated on
    // IQTREE_GPU_FALLBACK_AUDIT=2: log every call > 50ms with dt + free VRAM + caller.
    // =1: count calls (exit summary).
    struct _CpuFbAudit {
        std::chrono::steady_clock::time_point t0;
        double dt=0.0; bool active=false;
        size_t _free_mb=0;
        _CpuFbAudit(){
            static const int _lvl = getenv("IQTREE_GPU_FALLBACK_AUDIT") ? atoi(getenv("IQTREE_GPU_FALLBACK_AUDIT")) : 0;
            active = (_lvl >= 1);
            if (active) t0 = std::chrono::steady_clock::now();
        }
        ~_CpuFbAudit(){
            if (!active) return;
            dt = std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count();
            static std::atomic<long> _cnt{0}; static double _tot=0.0, _mx=0.0;
            long _c = _cnt.fetch_add(1); _tot+=dt; if(dt>_mx)_mx=dt;
            static const int _lvl = getenv("IQTREE_GPU_FALLBACK_AUDIT") ? atoi(getenv("IQTREE_GPU_FALLBACK_AUDIT")) : 0;
            if (_lvl >= 2 && dt > 0.05) {
                // Query free VRAM at this instant (cudaMemGetInfo via extern C).
                size_t _fm=0,_tm=0;
                if (cudaMemGetInfo(&_fm,&_tm)==0) _free_mb=_fm>>20;
                // Get the immediate caller symbol via dladdr on backtrace[1].
                char _sym[256]="?"; void* _bt[4]={0};
                int _n=backtrace(_bt,4);
                if (_n>=2) { Dl_info _di;
                  if (dladdr(_bt[1],&_di) && _di.dli_sname)
                    strncpy(_sym,_di.dli_sname,sizeof(_sym)-1); }
                fprintf(stderr, "[CPU-FALLBACK partial_lh #%ld] dt=%.3fs free_vram=%zuMB caller=%s\n",
                        _c, dt, _free_mb, _sym), fflush(stderr);
            }
        }
    } _cfa;
    PhyloNeighbor *dad_branch = info.dad_branch;
    PhyloNode *dad = info.dad;
    // don't recompute the likelihood
	ASSERT(dad);
//    if (dad_branch->partial_lh_computed & 1)
//        return;
//    dad_branch->partial_lh_computed |= 1;
    PhyloNode *node = (PhyloNode*)(dad_branch->node);
    if (getenv("IQTREE_N182FILL") && node->id == 243) { static std::atomic<int> _n182trace{0}; if (_n182trace.fetch_add(1) < 10) fprintf(stderr, "[N243TRACE] fill node=243 dad=%ld leaf=%d\n", (long)info.dad->id, (int)node->isLeaf()); }
    // [CANDINIT-TRACE 2026-12-30] One-shot per-call-site trace of CPU partial_lh
    // fills during candidate-init. Gated on IQTREE_GPU_DEBUG=1 (debug only).
    if (iqtree_gpu_dbg() && node && !node->isLeaf()) {
        static std::atomic<long> _ci_trace_cnt{0};
        long _ci_c = _ci_trace_cnt.fetch_add(1);
        if (_ci_c < 30) {
            char _ci_sym[512]="?"; void* _ci_bt[8]={0};
            int _ci_n=backtrace(_ci_bt,8);
            char _ci_buf[4096]="";
            char** _ci_syms=backtrace_symbols(_ci_bt,_ci_n);
            for (int _ci_i=0;_ci_i<_ci_n&&_ci_syms;_ci_i++)
                snprintf(_ci_buf+strlen(_ci_buf),4096-strlen(_ci_buf),"%s|",_ci_syms[_ci_i]);
            fprintf(stderr,"[CANDINIT-TRACE #%ld] node=%ld dad=%ld ptn=[%zu..%zu) candinit=%d\n",
                _ci_c, (long)node->id, (long)info.dad->id, ptn_lower, ptn_upper,
                (int)candinit_noblen_active);
            fprintf(stderr,"[CANDINIT-TRACE SYMS] %s\n", _ci_buf);
            free(_ci_syms);
            fflush(stderr);
        }
    }
    if (getenv("IQTREE_ALLCAT") && atoi(getenv("IQTREE_ALLCAT")) > 0) {
        static std::atomic<int> _genent{0}; int _ee=_genent.fetch_add(1);
        if (_ee == 0) fprintf(stderr, "[ALLCAT-GEN] generic-simd ENTRY #0 node=%d ptn [%zu..%zu) leaf=%d\n", (int)node->id, ptn_lower, ptn_upper, (int)node->isLeaf());
        static std::set<int> _gseen; static std::mutex _gm;
        { std::lock_guard<std::mutex> _lk(_gm); if (_gseen.insert((int)node->id).second) fprintf(stderr, "[ALLCAT-GEN] first-visit node=%d (call #%d)\n", (int)node->id, _ee); }
        if (node->id == 323) { static std::atomic<int> _n323{0}; if (_n323.fetch_add(1) < 10) fprintf(stderr, "[ALLCAT-GEN-323] node=323 ptn_lower=%zu (lane4ptns=%d) call#%d\n", ptn_lower, (int)(ptn_lower/4), _ee); }
    }

#ifndef KERNEL_FIX_STATES
    size_t nstates = aln->num_states;
#endif
    const size_t states_square = nstates*nstates;
    size_t orig_nptn = aln->size();
    size_t max_orig_nptn = roundUpToMultiple(orig_nptn, VectorClass::size());
    size_t nptn = max_orig_nptn+model_factory->unobserved_ptns.size();

	if (node->isLeaf()) {
		return;
	}
    
    size_t ncat = site_rate->getNRate();
    size_t ncat_mix = (model_factory->fused_mix_rate) ? ncat : ncat*model->getNMixtures();
    // [RFX15-NMIXDBG 2026-12-18] one-shot CPU mixture-geometry dump (matches the
    // GPU's [RFX15-NMIXDBG-GPU]) to pin down the 47-vs-60 component divergence.
    {
        static std::atomic<int> _nmixdbg_cpu_once{0};
        if (_nmixdbg_cpu_once.exchange(1) == 0) {
            int _mmix = -1, _mrev = -1;
            try { _mmix = model->getNMixtures(); } catch (...) {}
            try { _mrev = (int)model->isReversible(); } catch (...) {}
            fprintf(stderr, "[RFX15-NMIXDBG-CPU] nstates=%zu ncat=site_rate->getNRate()=%zu "
                    "fused_mix_rate=%d ncat_mix=%zu model->getNMixtures()=%d model->isReversible()=%d model_ptr=%p "
                    "site_rate_ptr=%p\n",
                    (size_t)aln->num_states, ncat, (int)model_factory->fused_mix_rate, ncat_mix,
                    _mmix, _mrev, (void*)model, (void*)site_rate);
            fflush(stderr);
        }
    }
    size_t mix_addr_nstates_malign[ncat_mix], mix_addr_malign[ncat_mix];
    size_t denom = (model_factory->fused_mix_rate) ? 1 : ncat;
    for (size_t c = 0; c < ncat_mix; c++) {
        size_t m = c/denom;
        mix_addr_nstates_malign[c] = m * get_safe_upper_limit(nstates);
        mix_addr_malign[c] = mix_addr_nstates_malign[c]*nstates;
    }
    size_t block = nstates * ncat_mix;
    size_t tip_mem_size = max_orig_nptn * nstates;
    size_t scale_size = SAFE_NUMERIC ? (ptn_upper-ptn_lower) * ncat_mix : (ptn_upper-ptn_lower);

	double *evec = model->getEigenvectors();
	double *inv_evec = model->getInverseEigenvectors();
	ASSERT(inv_evec && evec);
	// [RFX15-CPUMPG 2026-11-30] Dump CPU inv_evec component 0 (400 doubles).
	if (getenv("IQTREE_CPUMPG")) {
		static std::atomic<bool> _mpg_done{false};
		if (!_mpg_done.exchange(true)) {
			FILE *fmi = fopen("/tmp/cpu_inve.txt", "w");
			if (fmi) {
				int _nmix_h = (int)model->getNMixtures();
				size_t _su = get_safe_upper_limit((int)nstates);
				size_t _states2 = nstates * nstates;
				// [RFX15-CPUMPG-ALL 2026-12-22] Dump ALL m components, stride nstates^2
				// (the exact layout the GPU kernel reads: m*states2). Independent
				// CPU source to diff against the GPU device d_inv readback.
				for (int _m = 0; _m < _nmix_h; _m++) {
					fprintf(fmi, "m=%d\n", _m);
					for (size_t _y = 0; _y < nstates; _y++)
						for (size_t _j = 0; _j < nstates; _j++)
							fprintf(fmi, "%.17e\n", inv_evec[_m*_states2 + _y*nstates + _j]);
				}
				// legacy single-block dump (kept for old tooling)
				for (int i = 0; i < 400; i++) fprintf(fmi, "L%d %.17e\n", i, inv_evec[i]);
				fclose(fmi);
				if (iqtree_gpu_dbg()) {
				fprintf(stderr, "[RFX15-CPUMPG] wrote /tmp/cpu_inve.txt nmix=%d su=%zu states2=%zu\n", _nmix_h, _su, _states2);
				}
				fflush(stderr);
			}
		}
	}
	double *eval = model->getEigenvalues();
    size_t num_leaves = 0;

	// internal node
	PhyloNeighbor *left = nullptr, *right = nullptr; // left & right are two neighbors leading to 2 subtrees
	FOR_NEIGHBOR_IT(node, dad, it) {
        PhyloNeighbor *nei = (PhyloNeighbor*)(*it);
        // [ST3-ASSERT-DIAG 2026-12-30] DEFINITIVE in-kernel guard: when an NNI
        // topology change leaves two internal children aliasing the SAME
        // central partial_lh slot (the nei_id_map desync described in
        // [ST3-CPUFB-RESYNC]), heal it HERE at the exact site of the LIVE
        // assert so phylokernelnew.h can NEVER abort, regardless of which
        // code path (NNI re-entry / save_log=1 / rfx15_nni_reentry=0) reached
        // the Step-3 CPU fallback. Null nei->partial_lh and let
        // mem_slots.allocate(nei) give it a DISTINCT slot (the same mechanism
        // computeTraversalInfo uses when partial_lh is null). This runs
        // unconditionally (a correctness fix, not a diagnostic) so the LIVE
        // assert below is a hard safety net, not a crash site.
        if (dad_branch->partial_lh == nei->partial_lh) {
            double *_shared = dad_branch->partial_lh;
            nei->partial_lh = nullptr;
            if (mem_slots.allocate(nei) < 0)
                nei->partial_lh = _shared;  // restore on OOM (assert will catch)
            static std::atomic<long> _ad{0};
            long _a = _ad.fetch_add(1);
            if (getenv("IQTREE_GPU_DEBUG") && getenv("IQTREE_GPU_DEBUG")[0] != '0' && _a < 16) {
                fprintf(stderr, "[ST3-ASSERT-DIAG %ld] ALIAS-HEALED dad_branch=%p node=%ld dad.id=%ld | nei=%p nei_node.id=%ld | was=%p now=%p\n",
                        _a, (void*)dad_branch, (long)node->id, (long)dad->id,
                        (void*)nei, (long)nei->node->id,
                        (void*)_shared, (void*)nei->partial_lh), fflush(stderr);
            }
        }
        // make sure that the partial_lh of children are different!
        ASSERT(dad_branch->partial_lh != nei->partial_lh);
		if (!left) left = nei; else right = nei;
        if (nei->node->isLeaf())
            num_leaves++;
	}

    // precomputed buffer to save times
    size_t thread_buf_size        = (2*block+nstates)*VectorClass::size();
    double *buffer_partial_lh_ptr = buffer_partial_lh + (getBufferPartialLhSize() - thread_buf_size*num_packets);
    double *echildren = nullptr;
    double *partial_lh_leaves = nullptr;

    // pre-compute scaled branch length per category
    double len_children[ncat*(node->degree()-1)]; // +1 in case num_leaves = 0
    double *len_left = nullptr, *len_right = nullptr;

    if (SITE_MODEL) {
        double *len_children_ptr = len_children;
        FOR_NEIGHBOR_IT(node, dad, it3) {
            for (size_t c = 0; c < ncat; c++) {
                len_children_ptr[c] = site_rate->getRate(c) * (*it3)->getLength(c);
            }
            if (!len_left) {
                len_left = len_children_ptr;
            } else {
                len_right = len_children_ptr;
            }
            len_children_ptr += ncat;
        }
    } else {
        if (Params::getInstance().buffer_mem_save) {
            echildren = aligned_alloc<double>(get_safe_upper_limit(block*nstates*(node->degree()-1)));
            if (num_leaves > 0)
                partial_lh_leaves = aligned_alloc<double>(get_safe_upper_limit((aln->STATE_UNKNOWN+1)*block*num_leaves));
            double *buffer_tmp = aligned_alloc<double>(nstates);
#ifdef KERNEL_FIX_STATES
            computePartialInfo<VectorClass, nstates>(info, (VectorClass*)buffer_tmp, echildren, partial_lh_leaves);
#else
            computePartialInfo<VectorClass>(info, (VectorClass*)buffer_tmp, echildren, partial_lh_leaves);
#endif
            aligned_free(buffer_tmp);
        } else {
            echildren = info.echildren;
            partial_lh_leaves = info.partial_lh_leaves;
        }
    }

    double *eleft = echildren, *eright = echildren + (block*nstates);

	if (!left->node->isLeaf() && right->node->isLeaf()) {
		PhyloNeighbor *tmp = left;
		left = right;
		right = tmp;
        double *etmp = eleft;
        eleft = eright;
        eright = etmp;
        etmp = len_left;
        len_left = len_right;
        len_right = etmp;
	}

    if (node->degree() > 3) {
        /*--------------------- multifurcating node ------------------*/

        // now for-loop computing partial_lh over all site-patterns
        VectorClass *partial_lh_all = (VectorClass*) &buffer_partial_lh_ptr[thread_buf_size * packet_id];
        double *vec_tip = (double*)&partial_lh_all[block];

        for (size_t ptn = ptn_lower; ptn < ptn_upper; ptn+=VectorClass::size()) {
            for (size_t i = 0; i < block; i++){
                partial_lh_all[i] = 1.0;
            }
            UBYTE *scale_dad = nullptr;
            if (SAFE_NUMERIC) {
                scale_dad = dad_branch->scale_num + (ptn*ncat_mix);
                memset(scale_dad, 0, sizeof(UBYTE)*ncat_mix*VectorClass::size());
            } else
                memset(&dad_branch->scale_num[ptn], 0, sizeof(UBYTE)*VectorClass::size());

            // SITE_MODEL variables
            VectorClass *expchild = partial_lh_all + block;
            const VectorClass *eval_ptr = (VectorClass*) &eval[ptn*nstates];
            VectorClass *evec_ptr = (VectorClass*) &evec[ptn*states_square];
            double *len_child = len_children;
            VectorClass vchild;

            // normal model
            double *partial_lh_leaf = partial_lh_leaves;
            double *echild = echildren;

            FOR_NEIGHBOR_IT(node, dad, it) {
                if (SITE_MODEL) {
                    PhyloNeighbor *child = (PhyloNeighbor*)*it;
                    const UBYTE *scale_child = SAFE_NUMERIC ? child->scale_num + (ptn*ncat_mix) : nullptr;
                    VectorClass *partial_lh = partial_lh_all;
                    if (child->node->isLeaf()) {
                        // external node
                        const VectorClass *tip_partial_lh_child = (VectorClass*) &tip_partial_lh[(child->node->id*tip_mem_size) + (ptn*nstates)];
                        for (size_t c = 0; c < ncat; c++) {
                            for (size_t i = 0; i < nstates; i++) {
                                expchild[i] = exp(eval_ptr[i]*len_child[c]) * tip_partial_lh_child[i];
                            }
                            for (size_t x = 0; x < nstates; x++) {
                                VectorClass *this_evec = &evec_ptr[x*nstates];
#ifdef KERNEL_FIX_STATES
                                dotProductVec<VectorClass, VectorClass, nstates, FMA>(expchild, this_evec, vchild);
#else
                                dotProductVec<VectorClass, VectorClass, FMA>(expchild, this_evec, vchild, nstates);
#endif
                                partial_lh[x] *= vchild;
                            }
                            partial_lh += nstates;
                        }
                    } else {
                        // internal node
                        VectorClass *partial_lh = partial_lh_all;
                        VectorClass *partial_lh_child = (VectorClass*)(child->partial_lh + (ptn*block));
                        if (!SAFE_NUMERIC) {
                            for (size_t i = 0; i < VectorClass::size(); i++)
                                dad_branch->scale_num[ptn+i] += child->scale_num[ptn+i];
                        }
                        for (size_t c = 0; c < ncat_mix; c++) {
                            if (SAFE_NUMERIC) {
                                for (size_t x = 0; x < VectorClass::size(); x++)
                                    scale_dad[x*ncat_mix+c] += scale_child[x*ncat_mix+c];
                            }
                            // compute real partial likelihood vector
                            for (size_t i = 0; i < nstates; i++)
                                expchild[i] = exp(eval_ptr[i]*len_child[c]) * partial_lh_child[i];
                            for (size_t x = 0; x < nstates; x++) {
                                VectorClass *this_evec = &evec_ptr[x*nstates];
#ifdef KERNEL_FIX_STATES
                                dotProductVec<VectorClass, VectorClass, nstates, FMA>(expchild, this_evec, vchild);
#else
                                dotProductVec<VectorClass, VectorClass, FMA>(expchild, this_evec, vchild, nstates);
#endif
                                partial_lh[x] *= vchild;
                            }
                            partial_lh += nstates;
                            partial_lh_child += nstates;
                        }
                    } // if
                    len_child += ncat;
                } else {
                    // non site specific model
                    PhyloNeighbor *child = (PhyloNeighbor*)*it;
                    auto stateRow = this->getConvertedSequenceByNumber(child->node->id);
                    auto unknown  = aln->STATE_UNKNOWN;
                    const UBYTE *scale_child = SAFE_NUMERIC ? child->scale_num + (ptn*ncat_mix) : nullptr;
                    if (child->node->isLeaf()) {
                        // external node
                        // load data for tip
                        for (size_t i = 0; i < VectorClass::size(); i++) {
                            int state;
                            if (ptn+i < orig_nptn) {
                                if (stateRow!=nullptr) {
                                    state = stateRow[ptn+i];
                                } else {
                                    state = (aln->at(ptn+i))[child->node->id];
                                }
                            } else if (ptn+i < max_orig_nptn) {
                                state = unknown;
                            } else if (ptn+i < nptn) {
                                state = model_factory->unobserved_ptns[ptn+i-max_orig_nptn][child->node->id];
                            } else {
                                state = unknown;
                            }
                            const double *child_lh = partial_lh_leaf + block*state;
                            double *this_vec_tip = vec_tip+i;
                            for (size_t c = 0; c < block; c++) {
                                *this_vec_tip = child_lh[c];
                                this_vec_tip += VectorClass::size();
                            }
                        }
                        const VectorClass *vtip = (VectorClass*)vec_tip;
                        for (size_t c = 0; c < block; c++) {
                            // compute real partial likelihood vector
                            partial_lh_all[c] *= vtip[c];
                        }
                        partial_lh_leaf += (aln->STATE_UNKNOWN+1)*block;
                    } else {
                        // internal node
                        VectorClass *partial_lh = partial_lh_all;
                        VectorClass *partial_lh_child = (VectorClass*)(child->partial_lh + (ptn*block));
                        if (!SAFE_NUMERIC) {
                            for (size_t i = 0; i < VectorClass::size(); i++)
                                dad_branch->scale_num[ptn+i] += child->scale_num[ptn+i];
                        }

                        double *echild_ptr = echild;
                        for (size_t c = 0; c < ncat_mix; c++) {
                            if (SAFE_NUMERIC) {
                                for (size_t x = 0; x < VectorClass::size(); x++)
                                    scale_dad[x*ncat_mix+c] += scale_child[x*ncat_mix+c];
                            }
                            // compute real partial likelihood vector
                            for (size_t x = 0; x < nstates; x++) {
                                VectorClass vchild = echild_ptr[0] * partial_lh_child[0];
    //                            double *echild_ptr = echild + (c*nstatesqr+x*nstates);
                                for (size_t i = 1; i < nstates; i++) {
                                    vchild = mul_add(echild_ptr[i], partial_lh_child[i], vchild);
                                }
                                echild_ptr += nstates;
                                partial_lh[x] *= vchild;
                            }
                            partial_lh += nstates;
                            partial_lh_child += nstates;
                        }
                    } // if
                    echild += block*nstates;
                } // if SITE_MODEL

                /***** now do likelihood rescaling ******/
                if (SAFE_NUMERIC) {
                    VectorClass *partial_lh_tmp = partial_lh_all;
                    for (size_t c = 0; c < ncat_mix; c++) {
                        VectorClass lh_max = 0.0;
                        for (size_t x = 0; x < nstates; x++)
                            lh_max = max(lh_max,abs(partial_lh_tmp[x]));
                        // check if one should scale partial likelihoods
                        auto underflown = ((lh_max < SCALING_THRESHOLD) & (VectorClass().load_a(&ptn_invar[ptn]) == 0.0));
                        if (horizontal_or(underflown)) { // at least one site has numerical underflown
                            for (size_t x = 0; x < VectorClass::size(); x++)
                            if (underflown[x]) {
                                // BQM 2016-05-03: only scale for non-constant sites
                                // now do the likelihood scaling
                                double *partial_lh = (double*)partial_lh_tmp + (x);
                                for (size_t i = 0; i < nstates; i++)
                                    partial_lh[i*VectorClass::size()] = ldexp(partial_lh[i*VectorClass::size()], SCALING_THRESHOLD_EXP);
                                dad_branch->scale_num[(ptn+x)*ncat_mix+c] += 1;
                            }
                        }
                        partial_lh_tmp += nstates;
                    }
                } else {
                    // not -safe numeric
                    VectorClass lh_max = 0.0;
                    for (size_t x = 0; x < block; x++)
                        lh_max = max(lh_max,abs(partial_lh_all[x]));
                    // [RFX15-CPUBLOCKMAX 2026-12-19] Dump the CPU per-pattern
                    // whole-block pre-M max + node id + fire decision, for the
                    // patterns in the GPU fireall set, so the host can diff the
                    // CPU block-max vs the GPU _preM_max to find the missing factor.
                    if (getenv("IQTREE_CPUBLOCKMAX") && (getenv("IQTREE_CPUBLOCKMAX")[0]=='1')) {
                        static std::atomic<int> _cbm_once{0};
                        if (_cbm_once.fetch_add(1) == 0)
                            fprintf(stderr, "[RFX15-CPUBLOCKMAX-REACH] node=%d ptn=%zu SAFE_LH-reached\n", (int)node->id, (size_t)ptn), fflush(stderr);
                        static std::mutex _cbm_mtx;
                        static FILE* _cbm_f = nullptr;
                        if (!_cbm_f) { _cbm_f = fopen("/tmp/cpu_blockmax.txt", "w"); if(_cbm_f) fprintf(_cbm_f, "# cpu blockmax (node ptn log2blockmax fire)\n"); }
                        if (_cbm_f) {
                            double _mx = 0.0;
                            double *_lhmax_d = (double*)(&lh_max);
                            for (int _lx = 0; _lx < (int)VectorClass::size(); _lx++)
                                if (_lhmax_d[_lx] > _mx) _mx = _lhmax_d[_lx];
                            double _invar0 = ((const double*)(&ptn_invar[ptn]))[0];
                            int _fire = ((_mx < SCALING_THRESHOLD) && (_invar0 == 0.0)) ? 1 : 0;
                            double _lg = (_mx > 0.0) ? log2(_mx) : -999.0;
                            std::lock_guard<std::mutex> _lk(_cbm_mtx);
                            fprintf(_cbm_f, "%d %zu %.3f %d\n", node->id, (size_t)ptn, _lg, _fire);
                        }
                    }
                    // [RFX15-PNODEP-NORFIRE 2026-12-20] For the GPU-vs-CPU node-partial
                    // probe, the CPU's in-loop rescale must be DISABLED. The CPU fill is
                    // re-traversed across multifurcating packets, so this block re-fires
                    // on the SAME branch buffer (ldexp + scale_num++ each visit), leaving
                    // scale_num inflated to ~7 (non-physical). That corrupts the probe's
                    // magnitude/scale comparison vs the GPU (which fires exactly once per
                    // node). Disabling the fire keeps CPU partials in the SAME rescaled
                    // representation as the GPU (both ~2^-220 scale), so magnitudes and
                    // the GPU's own scale bytes are directly comparable. The final lnL is
                    // unaffected because the root de-bake uses its own (uninflated) byte
                    // and the CPU fill result is discarded under --kernel-gpu anyway.
                    // [RFX15-PNODEP-NORFIRE] force no-fire when the node probe is on
                    // (see comment above): underflown := underflown & (probe off).
                    const bool _pn_nofire = (getenv("IQTREE_PNODEP") != nullptr && atoi(getenv("IQTREE_PNODEP")) > 0);
                    auto underflown = (lh_max < SCALING_THRESHOLD) & (VectorClass().load_a(&ptn_invar[ptn]) == 0.0);
                    if (_pn_nofire)
                        underflown = VectorClass();  // all-false: never rescale in-loop
                    if (horizontal_or(underflown)) { // at least one site has numerical underflown
                        for (size_t x = 0; x < VectorClass::size(); x++) {
                            if (underflown[x]) {
                                double *partial_lh = (double*)partial_lh_all + (x);
                                // now do the likelihood scaling
                                for (size_t i = 0; i < block; i++) {
                                    partial_lh[i*VectorClass::size()] = ldexp(partial_lh[i*VectorClass::size()], SCALING_THRESHOLD_EXP);
                                }
                                //                        sum_scale += LOG_SCALING_THRESHOLD * ptn_freq[ptn+x];
                                dad_branch->scale_num[ptn+x] += 1;
                                _rfx_cpu_fire_ref().fetch_add(1, std::memory_order_relaxed);
                            }
                        }
                    }
                } // if-else

            } // FOR_NEIGHBOR

        
            // compute dot-product with inv_eigenvector
            VectorClass *partial_lh_tmp = partial_lh_all;
            VectorClass *partial_lh = (VectorClass*)(dad_branch->partial_lh + (ptn*block));
            VectorClass lh_max = 0.0;
            double *inv_evec_ptr = SITE_MODEL ? &inv_evec[ptn*states_square] : nullptr;
            for (size_t c = 0; c < ncat_mix; c++) {
                if (SITE_MODEL) {
                    // compute dot-product with inv_eigenvector
#ifdef KERNEL_FIX_STATES
                    productVecMat<VectorClass, VectorClass, nstates, FMA>(partial_lh_tmp, (VectorClass*)inv_evec_ptr, partial_lh);
#else
                    productVecMat<VectorClass, VectorClass, FMA> (partial_lh_tmp, (VectorClass*)inv_evec_ptr, partial_lh, nstates);
#endif
                } else {
                    inv_evec_ptr = inv_evec + mix_addr_malign[c];
#ifdef KERNEL_FIX_STATES
                    productVecMat<VectorClass, double, nstates, FMA>(partial_lh_tmp, inv_evec_ptr, partial_lh, lh_max);
#else
                    productVecMat<VectorClass, double, FMA> (partial_lh_tmp, inv_evec_ptr, partial_lh, lh_max, nstates);
#endif
                }
                partial_lh += nstates;
                partial_lh_tmp += nstates;
            }

            // [RFX15-CUPLAC 2026-12-19] env-gated CPU all-category per-node partial dump.
            // Writes the post-inv_evec partials for categories {0,61,63}, all states, at the
            // target pattern's lane v, so we can diff CPU node-135 vs. the GPU dump.
            // Layout: partial_lh[(size_t)ptn*block + ((size_t)c*nstates + x)*VS + v].
            if (getenv("IQTREE_CUPLAC") && atoi(getenv("IQTREE_CUPLAC")) > 0
                && !node->isLeaf() && dad_branch && dad_branch->partial_lh) {
                static std::set<int> _clac_seen;
                static std::mutex _clac_mtx;
                int _tgt = atoi(getenv("IQTREE_PNODEP_P") ? getenv("IQTREE_PNODEP_P") : "38");
                if (_tgt >= 0 && _tgt < (int)orig_nptn && ptn == (size_t)(_tgt & ~3)) {
                    size_t _v = (size_t)_tgt % (size_t)VectorClass::size();
                    bool _new = false;
                    {
                        std::lock_guard<std::mutex> _lk(_clac_mtx);
                        _new = _clac_seen.insert((int)node->id).second;
                    }
                    if (_new) {
                        const double* _pp = dad_branch->partial_lh + (size_t)ptn * (size_t)block;
                        int _sb = 0; if (dad_branch->scale_num) _sb = (int)dad_branch->scale_num[_tgt];
                        FILE* _f = fopen("/tmp/cpu_lac.txt", "a");
                        if (_f) {
                            fprintf(_f, "LACSCALE %d sb=%d\n", (int)node->id, _sb);
                            int _cats[3] = {0, 61, 63};
                            for (int _ci = 0; _ci < 3; _ci++) {
                                int _c = _cats[_ci];
                                if (_c >= (int)ncat_mix) continue;
                                for (size_t _x = 0; _x < nstates; _x++) {
                                    double _val = _pp[(((size_t)_c * nstates + _x) * (size_t)VectorClass::size()) + _v];
                                    fprintf(_f, "LAC %d c=%d x=%d %.17g\n", (int)node->id, _c, (int)_x, _val);
                                }
                            }
                            fflush(_f);
                            fclose(_f);
                        }
                        // [RFX15-CUPLAC-EXIT] If we just captured the target node
                        // (IQTREE_CUPLAC_EXITK, default 135) and IQTREE_CPUDIFF_EXIT=1,
                        // exit immediately so we do not wait for the full MLE.  The
                        // node's children (129 etc.) are already filled in the same
                        // traversal pass (post-order), so their partials are valid.
                        static std::atomic<bool> _clac_exit_done{false};
                        if (getenv("IQTREE_CPUDIFF_EXIT") && atoi(getenv("IQTREE_CPUDIFF_EXIT")) > 0
                            && (int)node->id == atoi(getenv("IQTREE_CUPLAC_EXITK") ? getenv("IQTREE_CUPLAC_EXITK") : "135")
                            && !_clac_exit_done.exchange(true, std::memory_order_acq_rel)) {
                            fprintf(stderr, "[CUPLAC-EXIT] captured node %d, exiting\n", (int)node->id);
                            fflush(stderr);
                            _exit(0);
                        }
                    }
                }
            }

            // [RFX15-CPUDIFF 2026-12-19] FAST in-memory per-category magnitude capture.
            // Stores per-node per-cat |px| max into file-scope globals for the target
            // pattern, in the TRUE (scale-corrected) domain.  Written ONCE at the
            // root reduce to /tmp/cpu_pcmag.txt.  Gated on IQTREE_CPUDIFF=1.
            if (getenv("IQTREE_CPUDIFF") && atoi(getenv("IQTREE_CPUDIFF")) > 0
                && !node->isLeaf() && dad_branch && dad_branch->partial_lh) {
                static std::atomic<int> _fill_once{0};
                if (_fill_once.fetch_add(1) == 0)
                    fprintf(stderr, "[CPUDIFF-FILL] FIRST fill node=%d ptn_lower=%zu ptn_upper=%zu orig_nptn=%zu\n",
                            (int)node->id, (size_t)ptn_lower, (size_t)ptn_upper, (size_t)orig_nptn);
                int _tgt = atoi(getenv("IQTREE_PNODEP_P") ? getenv("IQTREE_PNODEP_P") : "38");
                if (_tgt >= 0 && _tgt < (int)orig_nptn && ptn == (size_t)(_tgt & ~3)) {
                    using namespace rfx_cdiffglobals;
                    bool _new = false;
                    {
                        std::lock_guard<std::mutex> _lk(_cd_mtx);
                        _new = _cd_seen.insert((int)node->id).second;
                    }
                    if (_new) {
                        const int _vs = (int)VectorClass::size();
                        UBYTE _sb = 0;
                        if (dad_branch->scale_num) _sb = dad_branch->scale_num[_tgt];
                        double _sx = ldexp(1.0, (int)_sb * (int)SCALING_THRESHOLD_EXP);
                        int _ni = (int)node->id % 512;
                        _cd_scale[_ni] = (int)_sb;
                        for (size_t _c = 0; _c < ncat_mix && _c < 240; _c++) {
                            double _mx = 0.0;
                            for (size_t _x = 0; _x < nstates; _x++) {
                                size_t _poff = ((size_t)_tgt / _vs) * ((size_t)_vs * block)
                                             + ((_c * nstates + _x) * _vs) + ((size_t)_tgt % _vs);
                                double _v = dad_branch->partial_lh[_poff] * _sx;
                                if (std::fabs(_v) > _mx) _mx = std::fabs(_v);
                            }
                            _cd_mag[_ni][_c] = _mx;
                        }
                    }
                }
            }
            // [RFX15-PNODEP 2026-12-09] per-node c=0 partial magnitude dump for the
            // target pattern (descaled state values at dad_branch->partial_lh[ptn*block]).
            // Layout: partial_lh = dad_branch->partial_lh + ptn*block (restored base),
            // category c state x lane-v at ((c*nstates+x)*VS + v).  Mirrors the GPU
            // /tmp/gpu_pnode_N.txt so we can find the FIRST diverging internal node.
            if (getenv("IQTREE_PNODEP") && atoi(getenv("IQTREE_PNODEP")) > 0) {
                static std::set<int> _pn_seen;  // [RFX15-PNODEC] one-shot per node (OpenMP-safe)
                static std::mutex _pn_mtx;
                int _tgt = atoi(getenv("IQTREE_PNODEP_P") ? getenv("IQTREE_PNODEP_P") : "38");
                if (_tgt >= 0 && _tgt < (int)orig_nptn && ptn == (size_t)(_tgt & ~3)) {
                    size_t _lane = (size_t)(_tgt % (int)VectorClass::size());
                    const double* _pp = dad_branch->partial_lh + (size_t)ptn * (size_t)block;
                    // [RFX15-N303-CPU 2026-12-20] full c=0 partial (all nstates) +
                    // per-c max for the target node/pattern, to diff vs GPU.
                    // Per-(node,ptn) so it always fires for ptn==36 (the GPU gptn=36).
                    if (getenv("IQTREE_N303CPU") && getenv("IQTREE_N303CPU")[0]=='1' &&
                        (node->id == 303 || node->id == 304 || node->id == 308 ||
                         node->id == 311 || node->id == 196 ||
                         node->id == 40 || node->id == 41 || node->id == 42)) {
                        FILE* _f3 = fopen("/tmp/cpu_n303.txt", "a");
                        if (_f3) {
                            double _mx3 = 0.0;
                            for (size_t _x = 0; _x < nstates; _x++)
                                _mx3 = std::max(_mx3, std::fabs(_pp[((size_t)0*nstates+_x)*VectorClass::size() + _lane]));
                            fprintf(_f3, "NODE %d mx=%.17g scale=%.0f\n", (int)node->id, _mx3,
                                (int)dad_branch->scale_num[ptn + _lane]);
                            for (size_t _x = 0; _x < nstates; _x++)
                                fprintf(_f3, "OUT %d %.17g\n", (int)node->id, _x,
                                    _pp[((size_t)0*nstates+_x)*VectorClass::size() + _lane]);
                            for (size_t _c2 = 0; _c2 < ncat_mix; _c2++) {
                                double _cm = 0.0;
                                for (size_t _x = 0; _x < nstates; _x++)
                                    _cm = std::max(_cm, std::fabs(_pp[((size_t)_c2*nstates+_x)*VectorClass::size() + _lane]));
                                fprintf(_f3, "PC %d %zu %.17g\n", (int)node->id, _c2, _cm);
                            }
                            fflush(_f3); fclose(_f3);
                        }
                    }
                    bool _new = false;
                    {
                        std::lock_guard<std::mutex> _lk(_pn_mtx);
                        _new = _pn_seen.insert((int)node->id).second;
                    }
                    if (_new) {
                        double _mx = 0.0;
                        for (size_t _x = 0; _x < nstates; _x++)
                            _mx = std::max(_mx, std::fabs(_pp[((size_t)0*nstates+_x)*VectorClass::size() + _lane]));
                        FILE* _f = fopen("/tmp/cpu_pnode.txt", "a");
                        if (_f) {
                            double _cmax[4] = {0,0,0,0};
                            for (int _ci = 0; _ci < 4; _ci++) {
                                if (_ci < (int)ncat_mix) {
                                    double _m = 0.0;
                                    for (size_t _x = 0; _x < nstates; _x++)
                                        _m = std::max(_m, std::fabs(_pp[((size_t)_ci*nstates+_x)*VectorClass::size() + _lane]));
                                    _cmax[_ci] = _m;
                                }
                            }
                            fprintf(_f, "%d 2 %.17g %.17g %.17g %.17g %.17g %.0f %.17g %.17g %.17g %.17g",
                                    (int)node->id, _mx,
                                    _pp[((size_t)0*nstates+0)*VectorClass::size() + _lane],
                                    _pp[((size_t)0*nstates+1)*VectorClass::size() + _lane],
                                    _pp[((size_t)0*nstates+10)*VectorClass::size() + _lane],
                                    _pp[((size_t)0*nstates+19)*VectorClass::size() + _lane],
                                    (int)dad_branch->scale_num[ptn + _lane],
                                    _cmax[0], _cmax[1], _cmax[2], _cmax[3]);
                            // [RFX15-PNODEP-FULLC0 2026-12-20] full c=0 partial (all nstates)
                            for (size_t _x2 = 0; _x2 < nstates; _x2++)
                                fprintf(_f, " %.17g", _pp[((size_t)0*nstates+_x2)*VectorClass::size() + _lane]);
                            fprintf(_f, "\n");
                            fflush(_f);
                            fclose(_f);
                        }
                    }
                }
            }

        } // for ptn
        // end multifurcating treatment
    } else if (left->node->isLeaf() && right->node->isLeaf()) {

        /*--------------------- TIP-TIP (cherry) case ------------------*/

        double *partial_lh_left = SITE_MODEL ? &tip_partial_lh[left->node->id * tip_mem_size] : partial_lh_leaves;
        double *partial_lh_right = SITE_MODEL ? &tip_partial_lh[right->node->id * tip_mem_size] : partial_lh_leaves + (aln->STATE_UNKNOWN+1)*block;

		// scale number must be ZERO
	    memset(dad_branch->scale_num + (SAFE_NUMERIC ? ptn_lower*ncat_mix : ptn_lower), 0, scale_size * sizeof(UBYTE));
        double *vec_left = buffer_partial_lh_ptr + thread_buf_size * packet_id;

        double *vec_right =  SITE_MODEL ? &vec_left[nstates*VectorClass::size()] : &vec_left[block*VectorClass::size()];
        VectorClass *partial_lh_tmp = SITE_MODEL ? (VectorClass*)vec_right+nstates : (VectorClass*)vec_right+block;

        auto leftStateRow  = this->getConvertedSequenceByNumber(left->node->id);
        auto rightStateRow = this->getConvertedSequenceByNumber(right->node->id);
        auto unknown = aln->STATE_UNKNOWN;

        for (size_t ptn = ptn_lower; ptn < ptn_upper; ptn+=VectorClass::size()) {
            VectorClass *partial_lh = (VectorClass*)(dad_branch->partial_lh + (ptn*block));

            if (SITE_MODEL) {
                VectorClass* expleft = (VectorClass*) vec_left;
                VectorClass* expright = (VectorClass*) vec_right;
                const VectorClass *vleft = (VectorClass*) &partial_lh_left[ptn*nstates];
                const VectorClass *vright = (VectorClass*) &partial_lh_right[ptn*nstates];
                const VectorClass *eval_ptr = (VectorClass*) &eval[ptn*nstates];
                VectorClass *evec_ptr = (VectorClass*) &evec[ptn*states_square];
                VectorClass *inv_evec_ptr = (VectorClass*) &inv_evec[ptn*states_square];
                for (size_t c = 0; c < ncat; c++) {
                    for (size_t i = 0; i < nstates; i++) {
                        expleft[i] = exp(eval_ptr[i]*len_left[c]) * vleft[i];
                        expright[i] = exp(eval_ptr[i]*len_right[c]) * vright[i];

                    }
                    // compute real partial likelihood vector
                    for (size_t x = 0; x < nstates; x++) {
                        VectorClass *this_evec = evec_ptr + x*nstates;
#ifdef KERNEL_FIX_STATES
                        dotProductDualVec<VectorClass, VectorClass, nstates, FMA>(this_evec, expleft, this_evec, expright, partial_lh_tmp[x]);
#else
                        dotProductDualVec<VectorClass, VectorClass, FMA>(this_evec, expleft, this_evec, expright, partial_lh_tmp[x], nstates);
#endif
                    }
                    // compute dot-product with inv_eigenvector
#ifdef KERNEL_FIX_STATES
                    productVecMat<VectorClass, VectorClass, nstates, FMA>(partial_lh_tmp, inv_evec_ptr, partial_lh);
#else
                    productVecMat<VectorClass, VectorClass, FMA> (partial_lh_tmp, inv_evec_ptr, partial_lh, nstates);
#endif
                    partial_lh += nstates;
                } // FOR category
            } else {
                VectorClass *vleft  = (VectorClass*)vec_left;
                VectorClass *vright = (VectorClass*)vec_right;
                // load data for tip
                for (size_t x = 0; x < VectorClass::size(); x++) {
                    int leftState;
                    int rightState;
                    if (ptn+x < orig_nptn) {
                        if (leftStateRow!=nullptr) {
                            leftState = leftStateRow[ptn+x];
                        } else {
                            leftState = (aln->at(ptn+x))[left->node->id];
                        }
                        if (rightStateRow!=nullptr) {
                            rightState =  rightStateRow[ptn+x];
                        } else {
                            rightState = (aln->at(ptn+x))[right->node->id];
                        }
                    } else if (ptn+x < max_orig_nptn) {
                        leftState = unknown;
                        rightState = unknown;
                    } else if (ptn+x < nptn) {
                        leftState  = model_factory->unobserved_ptns[ptn+x-max_orig_nptn][left->node->id];
                        rightState = model_factory->unobserved_ptns[ptn+x-max_orig_nptn][right->node->id];
                    } else {
                        leftState  = unknown;
                        rightState = unknown;
                    }
                    const double* tip_left  = partial_lh_left  + block*leftState;
                    const double* tip_right = partial_lh_right + block*rightState;
                    double* this_vec_left = vec_left+x;
                    double* this_vec_right = vec_right+x;
                    for (size_t i = 0; i < block; i++) {
                        *this_vec_left = tip_left[i];
                        *this_vec_right = tip_right[i];
                        this_vec_left += VectorClass::size();
                        this_vec_right += VectorClass::size();
                    }
                }


                // [RFX15-TCAT2 2026-12-21] dump the REAL vec_left/vec_right the CPU kernel reads
                // at the target pattern (lane _ln), per category c, for x=0..nstates-1.
                // vec_left is VectorClass* over [block]; element (c, x) for lane l is vec_left[(c*nstates+x)*VS + l].
                {
                    if (getenv("IQTREE_TCAT") && atoi(getenv("IQTREE_TCAT")) > 0
                        && left->node->isLeaf() && right->node->isLeaf()
                        && (int)node->id == [](){ const char* e=getenv("IQTREE_TCAT_K"); return e?atoi(e):-1; }()) {
                        const int _p2 = [](){ const char* e=getenv("IQTREE_TCAT_P"); return e?atoi(e):0; }();
                        static std::atomic<bool> _t2once{false};
                        if (ptn == (size_t)(_p2 & ~3) && !_t2once.exchange(true)) {
                            const int _nsc2 = (int)nstates; const size_t _vs2 = VectorClass::size();
                            const size_t _ln2 = (size_t)(_p2 % (int)_vs2);
                            int ls2=-1, rs2=-1;
                            if (ptn < orig_nptn) {
                                ls2 = (leftStateRow !=nullptr)? leftStateRow[ptn] : (int)(aln->at(ptn))[left->node->id];
                                rs2 = (rightStateRow!=nullptr)? rightStateRow[ptn] : (int)(aln->at(ptn))[right->node->id];
                            }
                            FILE* _af2 = fopen("/tmp/cpu_tcat2.txt","w");
                            if (_af2) {
                                fprintf(_af2,"NODE id=%d leftLeaf=%d rightLeaf=%d ls=%d rs=%d ptn=%zu\n",(int)node->id,(int)left->node->id,(int)right->node->id,ls2,rs2,ptn);
                                for (size_t _c2 = 0; _c2 < ncat_mix; _c2++) {
                                    // M0 = row 0 of inv_evec for this cat (inv_evec + mix_addr_malign[c])
                                    const double* _M0 = inv_evec + mix_addr_malign[_c2];
                                    fprintf(_af2,"c=%d M0=",(int)_c2);
                                    for (int _y2=0;_y2<_nsc2;_y2++) fprintf(_af2,"%s%.17e",(_y2?",":""),_M0[_y2]);
                                    // pl (per x), pr (per x), tv=pl*pr, out[y]=sum_x tv[x]*M0[x] (CPU productVecMat, row-major M0[y*nstates+x])
                                    fprintf(_af2,"\nc=%d pl=",(int)_c2);
                                    double _pl[_nsc2], _pr[_nsc2], _tv[_nsc2];
                                    for (int _x2=0;_x2<_nsc2;_x2++) {
                                        _pl[_x2]=vec_left[(_c2*_nsc2+_x2)*_vs2+_ln2];
                                        _pr[_x2]=vec_right[(_c2*_nsc2+_x2)*_vs2+_ln2];
                                        _tv[_x2]=_pl[_x2]*_pr[_x2];
                                        fprintf(_af2,"%s%.17e",(_x2?",":""),_pl[_x2]);
                                    }
                                    fprintf(_af2,"\nc=%d pr=",(int)_c2);
                                    for (int _x2=0;_x2<_nsc2;_x2++) fprintf(_af2,"%s%.17e",(_x2?",":""),_pr[_x2]);
                                    fprintf(_af2,"\nc=%d tv=",(int)_c2);
                                    for (int _x2=0;_x2<_nsc2;_x2++) fprintf(_af2,"%s%.17e",(_x2?",":""),_tv[_x2]);
                                    fprintf(_af2,"\nc=%d out=",(int)_c2);
                                    for (int _y2=0;_y2<_nsc2;_y2++) {
                                        double _o=0.0;
                                        for (int _x2=0;_x2<_nsc2;_x2++) _o=_o+_tv[_x2]*(_M0[_y2*_nsc2+_x2]);
                                        fprintf(_af2,"%s%.17e",(_y2?",":""),_o);
                                    }
                                    fprintf(_af2,"\n");
                                }
                                fclose(_af2);
                            }
                            fprintf(stderr,"[TCAT2-HIT] node=%d ptn=%zu ls=%d rs=%d\n",(int)node->id,ptn,ls2,rs2);
                        }
                    }
                }
                for (size_t c = 0; c < ncat_mix; c++) {
                    double *inv_evec_ptr = inv_evec + mix_addr_malign[c];
                    // compute real partial likelihood vector
                    for (size_t x = 0; x < nstates; x++) {
                        partial_lh_tmp[x] = vleft[x] * vright[x];
                    }

                    // compute dot-product with inv_eigenvector
#ifdef KERNEL_FIX_STATES
                    productVecMat<VectorClass, double, nstates, FMA>(partial_lh_tmp, inv_evec_ptr, partial_lh);
#else
                    productVecMat<VectorClass, double, FMA> (partial_lh_tmp, inv_evec_ptr, partial_lh, nstates);
#endif

                    // increase pointer
                    vleft += nstates;
                    vright += nstates;
                    partial_lh += nstates;
                } // FOR category
            } // IF SITE_MODEL
            // [RFX15-CPUP0 TIPTIP 2026-12-22] P=0 full c=0-row dump for node281/282
            // (TIPTIP, both children leaves).  Uses only ptn/node.  No exit (parent INTINT
            // probe exits).  Gated on IQTREE_CPUP0EXIT=1.
            if (getenv("IQTREE_CPUP0EXIT") && atoi(getenv("IQTREE_CPUP0EXIT")) > 0
                && ptn == 0 && node && (node->id == 281 || node->id == 282)
                && left && left->node->isLeaf() && right && right->node->isLeaf()) {
                static std::set<int> _p0tt; static std::mutex _p0tt_m;
                bool _new=false; { std::lock_guard<std::mutex> _l(_p0tt_m); _new=_p0tt.insert((int)node->id).second; }
                if (_new) {
                    const double* _pp = dad_branch->partial_lh;  // ptn==0
                    double _mx=0.0; for (size_t _x=0;_x<nstates;_x++) _mx=std::max(_mx,std::fabs(_pp[((size_t)0*nstates+_x)*VectorClass::size()+0]));
                    FILE* _f=fopen("/tmp/cpu_p0.txt","a");
                    if (_f){ fprintf(_f,"P0 TT node=%d c0max=%.17g",(int)node->id,_mx);
                        for (size_t _x=0;_x<nstates;_x++) fprintf(_f," %.17g",_pp[((size_t)0*nstates+_x)*VectorClass::size()+0]);
                        fprintf(_f,"\n"); fflush(_f); }
                    fprintf(stderr,"[CPUP0] TT captured node %d\n",(int)node->id); fflush(stderr);
                }
            }
        // [RFX15-TCAT 2026-12-21] TIPTIP cherry all-cat CPU capture (mirrors GPU GALLCAT k=178).
        // pl = left-leaf partial (leaf id left->node->id), pr = right-leaf partial (right->node->id),
        // tv = pl*pr (per cat), out = inv_evec . tv. Gate: IQTREE_TCAT=1 + IQTREE_TCAT_K=node + IQTREE_TCAT_P=ptn.
        if (getenv("IQTREE_TCAT") && atoi(getenv("IQTREE_TCAT")) > 0
            && left->node->isLeaf() && right->node->isLeaf()) {
            static int _tc_k = [](){ const char* e=getenv("IQTREE_TCAT_K"); return e?atoi(e):-1; }();
            static int _tc_p = [](){ const char* e=getenv("IQTREE_TCAT_P"); return e?atoi(e):0; }();
            static std::atomic<bool> _tc_once{false};
            if ((int)node->id == _tc_k) {
                for (size_t ptn = ptn_lower; ptn < ptn_upper; ptn += VectorClass::size()) {
                    if (ptn != (size_t)(_tc_p & ~3)) continue;
                    if (_tc_once.exchange(true)) break;
                    const int _nsc = (int)nstates;
                    const size_t _vs = VectorClass::size();
                    const size_t _ln = (size_t)(_tc_p % (int)_vs);
                    // re-derive left/right states at ptn
                    int leftState=-1, rightState=-1;
                    if (ptn < orig_nptn) {
                        leftState  = (leftStateRow  !=nullptr)? leftStateRow[ptn]  : (int)(aln->at(ptn))[left->node->id];
                        rightState = (rightStateRow!=nullptr)? rightStateRow[ptn] : (int)(aln->at(ptn))[right->node->id];
                    }
                    FILE* _af = fopen("/tmp/cpu_tcat.txt","w");
                    if (_af) {
                        fprintf(_af,"NODE id=%d leftLeaf=%d rightLeaf=%d leftState=%d rightState=%d ptn=%zu ncat_mix=%zu nstates=%d\n",
                            (int)node->id,(int)left->node->id,(int)right->node->id,leftState,rightState,ptn,ncat_mix,_nsc);
                        const double* _pl = partial_lh_left  + block*leftState;
                        const double* _pr = partial_lh_right + block*rightState;
                        for (size_t _c = 0; _c < ncat_mix; _c++) {
                            const double* _M = inv_evec + mix_addr_malign[_c];
                            fprintf(_af,"c=%d Mfull=",(int)_c);
                            for (int _j=0;_j<_nsc;_j++) fprintf(_af,"%s%.17e",(_j?",":""),_M[_j]);
                            fprintf(_af,"\nc=%d pl=",(int)_c);
                            for (int _j=0;_j<_nsc;_j++) fprintf(_af,"%s%.17e",(_j?",":""),_pl[(_c*_nsc+_j)*_vs+_ln]);
                            fprintf(_af,"\nc=%d pr=",(int)_c);
                            for (int _j=0;_j<_nsc;_j++) fprintf(_af,"%s%.17e",(_j?",":""),_pr[(_c*_nsc+_j)*_vs+_ln]);
                            double _tv[64]; double _out[64];
                            for (int _x=0;_x<_nsc;_x++){ _tv[_x]=_pl[(_c*_nsc+_x)*_vs+_ln]*_pr[(_c*_nsc+_x)*_vs+_ln];
                                double _o=0.0; for(int _j=0;_j<_nsc;_j++) _o += _M[_x*_nsc+_j]*_tv[_j]; _out[_x]=_o; }
                            fprintf(_af,"\nc=%d tv=",(int)_c);
                            for (int _j=0;_j<_nsc;_j++) fprintf(_af,"%s%.17e",(_j?",":""),_tv[_j]);
                            fprintf(_af,"\nc=%d out=",(int)_c);
                            for (int _j=0;_j<_nsc;_j++) fprintf(_af,"%s%.17e",(_j?",":""),_out[_j]);
                            fprintf(_af,"\n");
                        }
                        fclose(_af);
                    }
                    fprintf(stderr,"[TCAT-HIT] node=%d ptn=%zu left=%d right=%d ls=%d rs=%d\n",
                        (int)node->id,ptn,(int)left->node->id,(int)right->node->id,leftState,rightState);
                    break;
                }
            }
        }
		} // FOR LOOP


	} else if (left->node->isLeaf() && !right->node->isLeaf()) {

        /*--------------------- TIP-INTERNAL NODE case ------------------*/

		// only take scale_num from the right subtree
		memcpy(
            dad_branch->scale_num + (SAFE_NUMERIC ? ptn_lower*ncat_mix : ptn_lower),
            right->scale_num + (SAFE_NUMERIC ? ptn_lower*ncat_mix : ptn_lower),
            scale_size * sizeof(UBYTE));

        double *partial_lh_left = SITE_MODEL ? &tip_partial_lh[left->node->id * tip_mem_size] : partial_lh_leaves;


        double *vec_left = buffer_partial_lh_ptr + thread_buf_size * packet_id;
        VectorClass *partial_lh_tmp = SITE_MODEL ? (VectorClass*)vec_left+2*nstates : (VectorClass*)vec_left+block;

        auto leftStateRow = this->getConvertedSequenceByNumber(left->node->id);
        auto unknown = aln->STATE_UNKNOWN;
        
        for (size_t ptn = ptn_lower; ptn < ptn_upper; ptn+=VectorClass::size()) {
            VectorClass *partial_lh = (VectorClass*)(dad_branch->partial_lh + (ptn*block));
            VectorClass *partial_lh_right = (VectorClass*)(right->partial_lh + (ptn*block));
            VectorClass lh_max = 0.0;

            if (SITE_MODEL) {
                VectorClass *expleft = (VectorClass*)vec_left;
                VectorClass *expright = expleft+nstates;
                const VectorClass *vleft = (VectorClass*)&partial_lh_left[ptn*nstates];
                const VectorClass *eval_ptr = (VectorClass*) &eval[ptn*nstates];
                VectorClass *evec_ptr = (VectorClass*) &evec[ptn*states_square];
                VectorClass *inv_evec_ptr = (VectorClass*) &inv_evec[ptn*states_square];
                for (size_t c = 0; c < ncat; c++) {
                    for (size_t i = 0; i < nstates; i++) {
                        expleft[i] = exp(eval_ptr[i]*len_left[c]) * vleft[i];
                        expright[i] = exp(eval_ptr[i]*len_right[c]) * partial_lh_right[i];
                    }
                    // compute real partial likelihood vector
                    for (size_t x = 0; x < nstates; x++) {
                        VectorClass *this_evec = evec_ptr + x*nstates;
#ifdef KERNEL_FIX_STATES
                        dotProductDualVec<VectorClass, VectorClass, nstates, FMA>(this_evec, expleft, this_evec, expright, partial_lh_tmp[x]);
#else
                        dotProductDualVec<VectorClass, VectorClass, FMA>(this_evec, expleft, this_evec, expright, partial_lh_tmp[x], nstates);
#endif
                    }
                    // compute dot-product with inv_eigenvector
#ifdef KERNEL_FIX_STATES
                    productVecMat<VectorClass, VectorClass, nstates, FMA>(partial_lh_tmp, inv_evec_ptr, partial_lh, lh_max);
#else
                    productVecMat<VectorClass, VectorClass, FMA> (partial_lh_tmp, inv_evec_ptr, partial_lh, lh_max, nstates);
#endif
                    // check if one should scale partial likelihoods
                    if (SAFE_NUMERIC) {
                        auto underflown = ((lh_max < SCALING_THRESHOLD) & (VectorClass().load_a(&ptn_invar[ptn]) == 0.0));
                        if (horizontal_or(underflown)) { // at least one site has numerical underflown
                            for (size_t x = 0; x < VectorClass::size(); x++)
                            if (underflown[x]) {
                                // BQM 2016-05-03: only scale for non-constant sites
                                // now do the likelihood scaling
                                double *partial_lh = dad_branch->partial_lh + ((ptn*block) + (c*nstates*VectorClass::size()) + x);
                                for (size_t i = 0; i < nstates; i++)
                                    partial_lh[i*VectorClass::size()] = ldexp(partial_lh[i*VectorClass::size()], SCALING_THRESHOLD_EXP);
                                dad_branch->scale_num[(ptn+x)*ncat_mix+c] += 1;
                            }
                        }
                    }
                    partial_lh_right += nstates;
                    partial_lh += nstates;
                } // FOR category

            } else {
                VectorClass *vleft = (VectorClass*)vec_left;
                // load data for tip
                for (size_t x = 0; x < VectorClass::size(); x++) {
                    int state;
                    if (ptn+x < orig_nptn) {
                        if (leftStateRow!=nullptr) {
                            state =  leftStateRow[ptn+x];
                        } else {
                            state = (aln->at(ptn+x))[left->node->id];
                        }
                    } else if (ptn+x < max_orig_nptn) {
                        state = unknown;
                    } else if (ptn+x < nptn) {
                        state = model_factory->unobserved_ptns[ptn+x-max_orig_nptn][left->node->id];
                    } else {
                        state = unknown;
                    }
                    const double *tip = partial_lh_left + block*state;
                    // [RFX15-TIPROW 2026-12-21] dump state + tip row + leaf-0 row at leaf-read point
                    {
                        static const int _tipk = [](){ const char* e=getenv("IQTREE_TIPROW_K"); return e?atoi(e):-1; }();
                        if (_tipk>0 && (int)node->id==_tipk && x==0 && ptn==0) {
                            FILE* _f=fopen("/tmp/cpu_tiprow_node.txt","w");
                            if (_f) {
                                fprintf(_f,"NODE id=%d leftLeaf=%d state=%d leftStateRow=%p partial_lh_left=%p block=%zu nstates=%d num_leaves=%d\n",
                                    (int)node->id,(int)left->node->id, state, (void*)leftStateRow, (void*)partial_lh_left, block, (int)nstates, num_leaves);
                                fprintf(_f,"c=0 tip[leafleft state=%d]:", state);
                                for (size_t _xj=0;_xj<nstates;_xj++) fprintf(_f," %.17e", tip[_xj]);
                                fprintf(_f,"\n");
                                // leaf-0 block state 6 (offset 0)
                                fprintf(_f,"c=0 leaf0 state6:");
                                for (size_t _xj=0;_xj<nstates;_xj++) fprintf(_f," %.17e", partial_lh_leaves[(size_t)6*block + _xj]);
                                fprintf(_f,"\n");
                                // leaf53 block state 6 (offset 53*(SU1*block))
                                size_t _SU1 = aln->STATE_UNKNOWN+1;
                                fprintf(_f,"c=0 leaf53 state6:");
                                for (size_t _xj=0;_xj<nstates;_xj++) fprintf(_f," %.17e", partial_lh_leaves[(size_t)53*_SU1*block + (size_t)6*block + _xj]);
                                fprintf(_f,"\n");
                                // what does left->node->id block state6 hold?
                                fprintf(_f,"c=0 leafleft(%d) block state6:", (int)left->node->id);
                                for (size_t _xj=0;_xj<nstates;_xj++) fprintf(_f," %.17e", partial_lh_leaves[(size_t)((int)left->node->id%num_leaves)*_SU1*block + (size_t)6*block + _xj]);
                                fprintf(_f,"\n");
                                fclose(_f);
                            }
                        }
                    }
                    double *this_vec_left = vec_left+x;
                    for (size_t i = 0; i < block; i++) {
                        *this_vec_left = tip[i];
                        this_vec_left += VectorClass::size();
                    }
                }

                double *eright_ptr = eright;
                // [RFX15-TTIALL 2026-12-21] TIPINTERNAL all-cat dump (mirrors GPU GALLCAT
                // k=1/11/...). Gate: IQTREE_TTI=1 + IQTREE_TTI_K=<node> + IQTREE_TTI_P=<ptn>.
                // pl=partial_lh_right (internal child, READ from ring), pr=vleft (leaf),
                // erp=eright row0 (P-matrix right child), out=partial_lh (WRITTEN).
                // _tti_once removed: dump ALL 240 categories
                static const int _tti_ktgt = [](){ const char* e=getenv("IQTREE_TTI_K"); return e?atoi(e):-1; }();
                static const int _tti_ptgt = [](){ const char* e=getenv("IQTREE_TTI_P"); return e?atoi(e):0; }();
                for (size_t c = 0; c < ncat_mix; c++) {
                    if (SAFE_NUMERIC)
                        lh_max = 0.0;
                    double *inv_evec_ptr = inv_evec + mix_addr_malign[c];
                    // compute real partial likelihood vector
                    for (size_t x = 0; x < nstates; x++) {
                        VectorClass vright;
    #ifdef KERNEL_FIX_STATES
                        dotProductVec<VectorClass, double, nstates, FMA>(eright_ptr, partial_lh_right, vright);
    #else
                        dotProductVec<VectorClass, double, FMA>(eright_ptr, partial_lh_right, vright, nstates);
    #endif
                        eright_ptr += nstates;
                        partial_lh_tmp[x] = vleft[x] * (vright);
                    }

                    // compute dot-product with inv_eigenvector
    #ifdef KERNEL_FIX_STATES
                    productVecMat<VectorClass, double, nstates, FMA>(partial_lh_tmp, inv_evec_ptr, partial_lh, lh_max);
    #else
                    productVecMat<VectorClass, double, FMA> (partial_lh_tmp, inv_evec_ptr, partial_lh, lh_max, nstates);
    #endif
                    // [RFX15-TTIALL] dump this category's inputs+output (bit-inert).
                    if (getenv("IQTREE_TTI") && atoi(getenv("IQTREE_TTI")) > 0
                        && (int)node->id == _tti_ktgt
                        && ptn == (size_t)(_tti_ptgt & ~3)
                        ) {
                        const int _nsc = (int)nstates; const size_t _vs = VectorClass::size();
                        const size_t _ln = (size_t)(_tti_ptgt % (int)_vs);
                        if (c == 0) {
                            FILE* _th = fopen("/tmp/cpu_tti.txt","w");
                            if (_th) {
                                fprintf(_th,"NODE id=%d leftLeaf=%d rightInternal=%d ptn=%zu ncat_mix=%zu nstates=%d\n",
                                        (int)node->id,(int)left->node->id,(int)right->node->id,ptn,ncat_mix,_nsc);
                                fclose(_th);
                            }
                        }
                        {
                            FILE* _tfx = fopen("/tmp/cpu_tti.txt","a");
                            if (_tfx) {
                                // Read directly from the VectorClass* pointers that already point
                                // at the exact (ptn,c) block inside the c-loop.
                                // VectorClass element s holds 4 lanes; lane _lane = ptn%4 is ours.
                                const size_t _vs2 = VectorClass::size();
                                const size_t _lane = (size_t)(ptn % _vs2);
                                const double* _plv = (const double*)partial_lh_right;  // internal child (pl), cat c
                                const double* _prv = (const double*)vleft;              // leaf (pr), NOT cat-advanced
                                const double* _ov  = (const double*)partial_lh;         // out (WRITTEN), cat c
                                const double* _erp0 = eright + (size_t)c * nstates * nstates;  // eright P-matrix
                                fprintf(_tfx,"c=%d pl=", (int)c);
                                for (int _j=0;_j<_nsc;_j++) fprintf(_tfx,"%s%.17e",(_j?",":""),_plv[(size_t)_j*_vs2+_lane]);
                                fprintf(_tfx,"\nc=%d pr=", (int)c);
                                for (int _j=0;_j<_nsc;_j++) fprintf(_tfx,"%s%.17e",(_j?",":""),_prv[(size_t)_j*_vs2+_lane]);
                                fprintf(_tfx,"\nc=%d erp=", (int)c);
                                for (int _j=0;_j<_nsc;_j++) fprintf(_tfx,"%s%.17e",(_j?",":""),_erp0[_j*_nsc+0]);
                                fprintf(_tfx,"\nc=%d out=", (int)c);
                                for (int _j=0;_j<_nsc;_j++) fprintf(_tfx,"%s%.17e",(_j?",":""),_ov[(size_t)_j*_vs2+_lane]);
                                fprintf(_tfx,"\n");
                                fclose(_tfx);
                            }
                        }
                    }
                    // [RFX15-CPUP0 TI 2026-12-22] P=0 full c=0-row dump + early exit for
                    // node281/node282 (TIPINTERNAL).  Gated on IQTREE_CPUP0EXIT=1.
                    if (getenv("IQTREE_CPUP0EXIT") && atoi(getenv("IQTREE_CPUP0EXIT")) > 0
                        && ptn == 0) {
                        static std::set<int> _p0ti; static std::mutex _p0ti_m;
                        int _nid = (int)node->id;
                        if (_nid == 281 || _nid == 282) {
                            bool _new=false; { std::lock_guard<std::mutex> _l(_p0ti_m); _new=_p0ti.insert(_nid).second; }
                            if (_new) {
                                const double* _pp = dad_branch->partial_lh;
                                double _mx=0.0; for (size_t _x=0;_x<nstates;_x++) _mx=std::max(_mx,std::fabs(_pp[((size_t)0*nstates+_x)*VectorClass::size()+0]));
                                FILE* _f=fopen("/tmp/cpu_p0.txt","a");
                                if (_f){ fprintf(_f,"P0 TI node=%d c0max=%.17g",_nid,_mx);
                                    for (size_t _x=0;_x<nstates;_x++) fprintf(_f," %.17g",_pp[((size_t)0*nstates+_x)*VectorClass::size()+0]);
                                    fprintf(_f,"\n"); fflush(_f); }
                                fprintf(stderr,"[CPUP0] TI captured node %d\n",_nid); fflush(stderr);
                            }
                        }
                    }
                    // check if one should scale partial likelihoods
                    if (SAFE_NUMERIC) {
                        auto underflown = ((lh_max < SCALING_THRESHOLD) & (VectorClass().load_a(&ptn_invar[ptn]) == 0.0));
                        // [RFX15-PNODEP-NORFIRE 2026-12-20] TIP-INTERNAL: disable the
                        // in-loop rescale while the node probe is on (same guard as the
                        // INTERNAL-INTERNAL block above and the TIPINTERNAL !SAFE_NUMERIC
                        // block). Keeps CPU partials in the same (unrescaled)
                        // representation as the GPU so magnitudes + scale bytes are
                        // directly comparable.
                        if (getenv("IQTREE_PNODEP") && atoi(getenv("IQTREE_PNODEP")) > 0)
                            underflown = VectorClass();
                        if (horizontal_or(underflown)) { // at least one site has numerical underflown
                            for (size_t x = 0; x < VectorClass::size(); x++) {
                                if (underflown[x]) {
                                    // BQM 2016-05-03: only scale for non-constant sites
                                    // now do the likelihood scaling
                                    double *partial_lh = dad_branch->partial_lh + ((ptn*block) + (c*nstates*VectorClass::size()) + x);
                                    for (size_t i = 0; i < nstates; i++)
                                        partial_lh[i*VectorClass::size()] = ldexp(partial_lh[i*VectorClass::size()], SCALING_THRESHOLD_EXP);
                                    dad_branch->scale_num[(ptn+x)*ncat_mix+c] += 1;
                                }
                            }
                        }
                    }
                    vleft += nstates;
                    partial_lh_right += nstates;
                    partial_lh += nstates;
                } // FOR category
            } // IF SITE_MODEL

            if (!SAFE_NUMERIC) {
                // [RFX15-CPUBRANCH 2026-12-02] probe: which (node,ptn) does the CPU branch
                // kernel rescale (lh_max < 2^-256)? This is the ground truth for the initial
                // lnL scale. Bit-identical unless IQTREE_CPUBRANCH_SCALE>=1.
                if (getenv("IQTREE_CPUBRANCH_SCALE") && atoi(getenv("IQTREE_CPUBRANCH_SCALE")) > 0) {
                    static int _cb_marker = 0;
                    if (_cb_marker++ < 2) fprintf(stderr, "[CPUBRANCH-MARKER] tip-tip rescale node=%lld VS=%d\n", (long long)node->id, (int)VectorClass::size()), fflush(stderr);
                    static FILE* _cbf = nullptr;
                    if (!_cbf) _cbf = fopen(getenv("IQTREE_CPUBRANCH_FILE") ? getenv("IQTREE_CPUBRANCH_FILE") : "/tmp/cpu_branch_scale.txt", "a");
                    if (_cbf) {
                        double _mxv[VectorClass::size()];
                        lh_max.store(_mxv);
                        double _invc[VectorClass::size()];
                        VectorClass().load_a(&ptn_invar[ptn]).store(_invc);
                        for (size_t v = 0; v < VectorClass::size(); v++) {
                            long long _fire = (abs(_mxv[v]) < (double)SCALING_THRESHOLD && _invc[v] == 0.0) ? 1 : 0;
                            if ((size_t)(ptn+v) < max_orig_nptn && _fire)
                                fprintf(_cbf, "node=%lld ptn=%zu maxabs=%.6e\n", (long long)node->id, ptn+v, _mxv[v]);
                        }
                        fflush(_cbf);
                    }
                }
                // [RFX15-FIREFP64-CPU 2026-12-19] GROUND-TRUTH CPU fire dump, TIP-INTERNAL
                // branch. Per pattern (per SIMD lane x). Dumps (node, node_type, pattern,
                // log2 lh_max). node_type: 0=TIP-TIP 1=TIP-INTERNAL 2=INTERNAL-INTERNAL.
                if (getenv("IQTREE_FIREFP64") && (getenv("IQTREE_FIREFP64")[0]=='1')) {
                    int _ty = 1;
                    static FILE* _ff = nullptr; static std::mutex _fm;
                    if (!_ff) { _ff = fopen("/tmp/cpu_fireall.txt", "a"); if(_ff) fprintf(_ff, "# cpu fireall (node type ptn log2max)\n"); }
                    double _lm_d[VectorClass::size()]; lh_max.store(_lm_d);
                    double _inv_d[VectorClass::size()]; VectorClass().load_a(&ptn_invar[ptn]).store(_inv_d);
                    for (size_t x = 0; x < VectorClass::size(); x++) {
                        double _mx = fabs(_lm_d[x]);
                        if ((size_t)(ptn+x) >= max_orig_nptn) continue;
                        if ((_mx < (double)SCALING_THRESHOLD) && (_inv_d[x]==0.0)) {
                            double _lg = (_mx>0.0)?log2(_mx):-999.0;
                            std::lock_guard<std::mutex> _lk(_fm);
                            if(_ff) fprintf(_ff, "%d %d %zu %.3f\n", (int)node->id, _ty, (size_t)(ptn+x), _lg);
                        }
                    }
                }
                auto underflown = (lh_max < SCALING_THRESHOLD) & (VectorClass().load_a(&ptn_invar[ptn]) == 0.0);
                if (horizontal_or(underflown)) { // at least one site has numerical underflown
                    for (size_t x = 0; x < VectorClass::size(); x++)
                    if (underflown[x]) {
                        double *partial_lh = dad_branch->partial_lh + (ptn*block + x);
                        // now do the likelihood scaling
                        for (size_t i = 0; i < block; i++) {
                            partial_lh[i*VectorClass::size()] = ldexp(partial_lh[i*VectorClass::size()], SCALING_THRESHOLD_EXP);
                        }
//                        sum_scale += LOG_SCALING_THRESHOLD * ptn_freq[ptn+x];
                        dad_branch->scale_num[ptn+x] += 1;
                    }
                }

            }

		} // big for loop over ptn

	} else {

        /*--------------------- INTERNAL-INTERNAL NODE case ------------------*/

        VectorClass *partial_lh_tmp
            = (VectorClass*)(buffer_partial_lh_ptr + thread_buf_size * packet_id);
		for (size_t ptn = ptn_lower; ptn < ptn_upper; ptn+=VectorClass::size()) {
			VectorClass *partial_lh = (VectorClass*)(dad_branch->partial_lh + (ptn*block));
			VectorClass *partial_lh_left = (VectorClass*)(left->partial_lh + (ptn*block));
			VectorClass *partial_lh_right = (VectorClass*)(right->partial_lh + (ptn*block));
            VectorClass lh_max = 0.0;
            UBYTE *scale_dad, *scale_left, *scale_right;

            if (SAFE_NUMERIC) {
                size_t addr = ptn*ncat_mix;
                scale_dad   = dad_branch->scale_num + addr;
                scale_left  = left->scale_num + addr;
                scale_right = right->scale_num + addr;
            } else {
                scale_dad   = dad_branch->scale_num + ptn;
                scale_left  = left->scale_num + ptn;
                scale_right = right->scale_num + ptn;
                for (size_t i = 0; i < VectorClass::size(); i++) {
                    scale_dad[i] = scale_left[i] + scale_right[i];
                }
            }

            double *eleft_ptr = eleft;
            double *eright_ptr = eright;
            VectorClass *expleft, *expright, *eval_ptr, *evec_ptr, *inv_evec_ptr;
            if (SITE_MODEL) {
                expleft = partial_lh_tmp + nstates;
                expright = expleft + nstates;
                eval_ptr = (VectorClass*) &eval[ptn*nstates];
                evec_ptr = (VectorClass*) &evec[ptn*states_square];
                inv_evec_ptr = (VectorClass*) &inv_evec[ptn*states_square];
            }

			for (size_t c = 0; c < ncat_mix; c++) {
                if (SAFE_NUMERIC) {
                    lh_max = 0.0;
                    for (size_t x = 0; x < VectorClass::size(); x++)
                        scale_dad[x*ncat_mix] = scale_left[x*ncat_mix] + scale_right[x*ncat_mix];
                }

                if (SITE_MODEL) {
                    // site-specific model
                    for (size_t i = 0; i < nstates; i++) {
                        expleft[i] = exp(eval_ptr[i]*len_left[c]) * partial_lh_left[i];
                        expright[i] = exp(eval_ptr[i]*len_right[c]) * partial_lh_right[i];
                    }
                    for (size_t x = 0; x < nstates; x++) {
                        VectorClass *this_evec = evec_ptr + x*nstates;
#ifdef KERNEL_FIX_STATES
                        dotProductDualVec<VectorClass, VectorClass, nstates, FMA>(this_evec, expleft, this_evec, expright, partial_lh_tmp[x]);
#else
                        dotProductDualVec<VectorClass, VectorClass, FMA>(this_evec, expleft, this_evec, expright, partial_lh_tmp[x], nstates);
#endif
                    }
#ifdef KERNEL_FIX_STATES
                    productVecMat<VectorClass, VectorClass, nstates, FMA>(partial_lh_tmp, inv_evec_ptr, partial_lh, lh_max);
#else
                    productVecMat<VectorClass, VectorClass, FMA> (partial_lh_tmp, inv_evec_ptr, partial_lh, lh_max, nstates);
#endif
                } else {
                    // normal model
                    double *inv_evec_ptr = inv_evec + mix_addr_malign[c];
                    // [RFX15-ALLCAT 2026-12-18] DECISIVE all-cat capture: for ONE
                    // target node, dump M/pl/pr/elp/erp/tv/out for EVERY category
                    // c in [0, ncat_mix) to /tmp/cpu_allcat.txt (124 doubles/cat).
                    // Gate: IQTREE_ALLCAT=1; IQTREE_ALLCAT_K (0=first internal
                    // node, once); IQTREE_ALLCAT_P (ptn, default 0, & ~3).
                    if (getenv("IQTREE_ALLCAT") && atoi(getenv("IQTREE_ALLCAT")) > 0) {
                        static std::atomic<bool> _ac_once{false};
                        static int _ac_kid = -1;
                        static const int _ac_ktgt = [](){
                            const char* e = getenv("IQTREE_ALLCAT_K");
                            return e ? atoi(e) : 0;
                        }();
                        static const int _ac_ptgt = [](){
                            const char* e = getenv("IQTREE_ALLCAT_P");
                            return e ? atoi(e) : 0;
                        }();
                        { static std::atomic<int> _anydbg{0}; if (node->id == _ac_ktgt && _anydbg.fetch_add(1) < 4)
                            fprintf(stderr, "[ALLCAT-ANY] generic-path visit node=%d ptn=%zu (tgt %d/%d)\n", (int)node->id, ptn, _ac_ktgt, _ac_ptgt); }
                        bool _ac_hit = false;
                        if (_ac_ktgt == 0) {
                            if ((int)node->id > 0 && ptn == (size_t)(_ac_ptgt & ~3) && !_ac_once.exchange(true)) {
                                _ac_kid = (int)node->id;
                                _ac_hit = true;
                            }
                        } else if ((int)node->id == _ac_ktgt && ptn == (size_t)(_ac_ptgt & ~3)) {
                            _ac_hit = true;
                            static std::atomic<int> _ac_dbg{0};
                            if (_ac_dbg.fetch_add(1) < 6)
                                fprintf(stderr, "[ALLCAT-DBG] fire node=%d ptn=%zu (tgt K=%d P=%d)\n",
                                        (int)node->id, ptn, _ac_ktgt, _ac_ptgt);
                        }
                        // [RFX15-CPUALL 2026-12-18] One-shot dump of EVERY node's
                        // (node_id, child0, child1) from neighbors, to compare
                        // against the GPU task table. Gated on same env (cheap).
                        static std::atomic<bool> _ca_struct_once{false};
                        if (getenv("IQTREE_SLOTALL") && atoi(getenv("IQTREE_SLOTALL")) > 0
                            && !_ca_struct_once.exchange(true)) {
                            FILE* _csf = fopen("/tmp/cpu_struct.txt", "w");
                            if (_csf) {
                                fprintf(_csf, "# node_id child0 child1 isleaf\n");
                                for (size_t _n = 0; _n < traversal_info.size(); _n++) {
                                    PhyloNode* _pn = (PhyloNode*)traversal_info[_n].dad_branch->node;
                                    if (!_pn) continue;
                                    int _c0 = -1, _c1 = -1;
                                    int _ci = 0;
                                    for (auto _it = _pn->neighbors.begin(); _it != _pn->neighbors.end(); _it++) {
                                        int _nid = (int)((PhyloNode*)(*_it)->node)->id;
                                        if (_ci == 0) _c0 = _nid; else if (_ci == 1) _c1 = _nid;
                                        _ci++;
                                    }
                                    fprintf(_csf, "%d %d %d %d\n", (int)_pn->id, _c0, _c1, (int)_pn->isLeaf());
                                }
                                fclose(_csf);
                            }
                        }
                        if (_ac_hit) {
                            const int _nsc = (int)nstates;
                            const size_t _vs = VectorClass::size();
                            const size_t _ln = (size_t)(_ac_ptgt % (int)_vs);
                            { static std::atomic<int> _hitdbg{0}; if (_hitdbg.fetch_add(1) < 8) fprintf(stderr, "[ALLCAT-HIT] WRITING dump node=%d ptn=%zu (K=%d P=%d)\n", (int)node->id, ptn, _ac_ktgt, _ac_ptgt); }
                            FILE* _af = fopen("/tmp/cpu_allcat.txt", "w");
                            if (_af) {
                                // Dump child node ids (neighbors other than dad) so we
                                // can match the GPU task's (internal_a, internal_b)
                                // against the CPU node's actual children.
                                int _cn0 = -1, _cn1 = -1;
                                {
                                    int _ci = 0;
                                    for (auto _it = node->neighbors.begin(); _it != node->neighbors.end(); _it++) {
                                        if ((*_it)->node == (Node*)dad) continue;
                                        int _nid = (int)((PhyloNode*)(*_it)->node)->id;
                                        if (_ci == 0) _cn0 = _nid;
                                        else if (_ci == 1) _cn1 = _nid;
                                        _ci++;
                                    }
                                }
                                fprintf(_af, "NODE id=%d child0=%d child1=%d ncat_mix=%zu nstates=%d\n",
                                        (int)node->id, _cn0, _cn1, ncat_mix, _nsc);
                                for (size_t _c = 0; _c < ncat_mix; _c++) {
                                    const double* _M = inv_evec + mix_addr_malign[_c];
                                    fprintf(_af, "c=%d M0=%.17e,%.17e,%.17e,%.17e\n", (int)_c,
                                            _M[0], _M[1], _M[2], _M[3]);
                                    fprintf(_af, "c=%d Mfull=", (int)_c);
                                    for (int _j = 0; _j < _nsc; _j++)
                                        fprintf(_af, "%s%.17e", (_j ? "," : ""), _M[_j]);
                                    fprintf(_af, "\n");
                                    fprintf(_af, "c=%d pl=", (int)_c);
                                    for (int _j = 0; _j < _nsc; _j++)
                                        fprintf(_af, "%s%.17e", (_j ? "," : ""), (double)partial_lh_left[_j][_ln]);
                                    fprintf(_af, "\n");
                                    fprintf(_af, "c=%d pr=", (int)_c);
                                    for (int _j = 0; _j < _nsc; _j++)
                                        fprintf(_af, "%s%.17e", (_j ? "," : ""), (double)partial_lh_right[_j][_ln]);
                                    fprintf(_af, "\n");
                                    fprintf(_af, "c=%d elp=", (int)_c);
                                    for (int _j = 0; _j < _nsc; _j++)
                                        fprintf(_af, "%s%.17e", (_j ? "," : ""), eleft[_c*_nsc*_nsc + 0*_nsc + _j]);
                                    fprintf(_af, "\n");
                                    fprintf(_af, "c=%d erp=", (int)_c);
                                    for (int _j = 0; _j < _nsc; _j++)
                                        fprintf(_af, "%s%.17e", (_j ? "," : ""), eright[_c*_nsc*_nsc + 0*_nsc + _j]);
                                    fprintf(_af, "\n");
                                    // [RFX15-ABCAP] capture ab (dot eleft,pl) + cd (dot eright,pr) at x=0, matching the GPU 'ab' (slot 100).
                                    {
                                        double _ab0 = 0.0, _cd0 = 0.0;
                                        for (int _jj = 0; _jj < _nsc; _jj++) {
                                            _ab0 += eleft[_c*_nsc*_nsc + 0*_nsc + _jj] * (double)partial_lh_left[_jj][_ln];
                                            _cd0 += eright[_c*_nsc*_nsc + 0*_nsc + _jj] * (double)partial_lh_right[_jj][_ln];
                                        }
                                        fprintf(_af, "c=%d ab=%.17e cd=%.17e\n", (int)_c, _ab0, _cd0);
                                    }
                                    double _tvv[64];
                                    for (int _xx = 0; _xx < _nsc; _xx++) {
                                        double _a2 = 0.0, _c2 = 0.0;
                                        for (int _jj = 0; _jj < _nsc; _jj++) {
                                            _a2 += eleft[_c*_nsc*_nsc + _xx*_nsc + _jj] * (double)partial_lh_left[_jj][_ln];
                                            _c2 += eright[_c*_nsc*_nsc + _xx*_nsc + _jj] * (double)partial_lh_right[_jj][_ln];
                                        }
                                        _tvv[_xx] = _a2 * _c2;
                                    }
                                    fprintf(_af, "c=%d tv=", (int)_c);
                                    for (int _j = 0; _j < _nsc; _j++)
                                        fprintf(_af, "%s%.17e", (_j ? "," : ""), _tvv[_j]);
                                    fprintf(_af, "\n");
                                    fprintf(_af, "c=%d out=", (int)_c);
                                    for (int _y = 0; _y < _nsc; _y++) {
                                        double _out = 0.0;
                                        for (int _j = 0; _j < _nsc; _j++) _out += _M[_y*_nsc + _j] * _tvv[_j];
                                        fprintf(_af, "%s%.17e", (_y ? "," : ""), _out);
                                    }
                                    fprintf(_af, "\n");
                                    // [RFX15-CPSBYT3 2026-12-21] per-(lane,category)
                                    // scale triple (scale_dad/scale_left/scale_right),
                                    // appended to the SAME /tmp/cpu_allcat.txt inside the
                                    // per-c loop. Bit-inert: gated on IQTREE_ALLCAT (already
                                    // active in this block). Indexing matches the CPU
                                    // per-category read in this internal block:
                                    //   SAFE_NUMERIC      -> scale_dad[x*ncat_mix + c] (x = vector lane)
                                    //   !SAFE_NUMERIC    -> scale_dad[c]
                                    // so we index exactly that way for the captured lane _ln.
                                    if (SAFE_NUMERIC) {
                                        fprintf(_af, "c=%d sd=%d sl=%d sr=%d\n", (int)_c,
                                                (int)scale_dad[_ln*ncat_mix + _c],
                                                (int)scale_left[_ln*ncat_mix + _c],
                                                (int)scale_right[_ln*ncat_mix + _c]);
                                    } else {
                                        fprintf(_af, "c=%d sd=%d sl=%d sr=%d\n", (int)_c,
                                                (int)scale_dad[_c],
                                                (int)scale_left[_c],
                                                (int)scale_right[_c]);
                                    }
                                }
                                fclose(_af);
                            }
                        }
                    }
                    // [RFX15-ECHROW-CPU 2026-12-22] Dump eleft/eright for ONE target
                    // node, ALL categories c, ALL states x, ALL inner j. Format matches
                    // /tmp/gpu_echrow_<k>.txt: "EC <c> <x> <j> LEFT <v> RIGHT <v>".
                    // Gated: IQTREE_ECHROW_CPU=1, IQTREE_ECHROW_CPU_K (default 222).
                    if (getenv("IQTREE_ECHROW_CPU") && atoi(getenv("IQTREE_ECHROW_CPU")) > 0) {
                        static std::atomic<bool> _ec_fired{false};
                        static const int _ec_k = [](){
                            const char* e = getenv("IQTREE_ECHROW_CPU_K");
                            return e ? atoi(e) : 222;
                        }();
                        if ((int)node->id == _ec_k && !_ec_fired.exchange(true)) {
                            const int _nsc2 = (int)nstates;
                            FILE* _ecf = fopen("/tmp/cpu_echrow.txt", "w");
                            if (_ecf) {
                                fprintf(_ecf, "# cpu echrow node=%d ncat_mix=%zu nstates=%d\n",
                                        (int)node->id, ncat_mix, _nsc2);
                                for (int _c2 = 0; _c2 < (int)ncat_mix; _c2++) {
                                    for (int _x2 = 0; _x2 < _nsc2; _x2++) {
                                        for (int _j2 = 0; _j2 < _nsc2; _j2++) {
                                            fprintf(_ecf, "EC %d %d %d LEFT %.17g RIGHT %.17g\n",
                                                    _c2, _x2, _j2,
                                                    eleft[_c2*_nsc2*_nsc2 + _x2*_nsc2 + _j2],
                                                    eright[_c2*_nsc2*_nsc2 + _x2*_nsc2 + _j2]);
                                        }
                                    }
                                }
                                fclose(_ecf);
                            }
                        }
                    }
                    // [RFX15-PNODE6 2026-12-09] per-category full-M + ab/cd dump to
                    // /tmp/cpu_pnode6.txt for the target node (c<4).  M rows from
                    // inv_evec_ptr (mix_addr_malign[c]); ab/cd from the echild rows
                    // (eleft_ptr/eright_ptr re-anchored to base) x child partials.
                    if (c < 4 && getenv("IQTREE_PNODEP") && atoi(getenv("IQTREE_PNODEP")) > 0 &&
                        getenv("IQTREE_PNODEP_K") && atoi(getenv("IQTREE_PNODEP_K")) > 0) {
                        static std::set<long long> _p6seen;
                        long long _key6 = (long long)node->id;
                        int _tgtk6 = atoi(getenv("IQTREE_PNODEP_P") ? getenv("IQTREE_PNODEP_P") : "38");
                        int _tgnid6 = getenv("IQTREE_PNODE6_NODE") ? atoi(getenv("IQTREE_PNODE6_NODE")) : -1;
                        if (_tgtk6 >= 0 && _tgtk6 < (int)orig_nptn && ptn == (size_t)(_tgtk6 & ~3) && _p6seen.count(_key6) == 0 &&
                            (_tgnid6 < 0 || (int)node->id == _tgnid6)) {
                            _p6seen.insert(_key6);
                            size_t _ln6 = (size_t)(_tgtk6 % (int)VectorClass::size());
                            FILE* _f6 = fopen("/tmp/cpu_pnode6.txt", "a");
                            if (_f6) {
                                fprintf(_f6, "node=%d ptn=%d lane=%d\n", (int)node->id, _tgtk6, (int)_ln6);
                                for (size_t _cc = 0; _cc < 4; _cc++) {
                                    const double* _M = inv_evec + mix_addr_malign[_cc];
                                    fprintf(_f6, "c=%d Mrow\n", (int)_cc);
                                    for (size_t _y = 0; _y < nstates; _y++)
                                        for (size_t _j = 0; _j < nstates; _j++)
                                            fprintf(_f6, "%d %d %d M=%.17g\n", (int)_cc, (int)_y, (int)_j, _M[_y * nstates + _j]);
                                    fprintf(_f6, "c=%d abcd\n", (int)_cc);
                                    const double* _elb = eleft + (size_t)_cc * nstates * nstates;
                                    const double* _erb = eright + (size_t)_cc * nstates * nstates;
                                    for (size_t _xx = 0; _xx < nstates; _xx++) {
                                        double _ab = 0.0, _cd = 0.0;
                                        for (size_t _j = 0; _j < nstates; _j++) {
                                            _ab += _elb[_xx * nstates + _j] * (double)partial_lh_left[_j][_ln6];
                                            _cd += _erb[_xx * nstates + _j] * (double)partial_lh_right[_j][_ln6];
                                        }
                                        fprintf(_f6, "%d ab=%.17g cd=%.17g abcd=%.17g\n", (int)_xx, _ab, _cd, _ab * _cd);
                                    }
                                }
                                fclose(_f6);
                            }
                        }
                    }
                    // compute real partial likelihood vector
                    for (size_t x = 0; x < nstates; x++) {
                        // [RFX15-PNODEP 2026-12-09] child partial + echild dump at c=0,x=0
                        // for the target node, 1:1 against /tmp/gpu_pnode2_N.txt.
                        if (x == 0 && c == 0 && getenv("IQTREE_PNODEP_K") && atoi(getenv("IQTREE_PNODEP_K")) > 0) {
                            static std::set<long long> _p2seen;
                            long long _key = (long long)node->id;
                            int _tgtk2 = atoi(getenv("IQTREE_PNODEP_P") ? getenv("IQTREE_PNODEP_P") : "38");
                            if (_tgtk2 >= 0 && _tgtk2 < (int)orig_nptn && ptn == (size_t)(_tgtk2 & ~3) && _p2seen.count(_key)==0) {
                                _p2seen.insert(_key);
                                FILE* _f3 = fopen("/tmp/cpu_pnode2.txt", "a");
                                if (_f3) {
                                    fprintf(_f3, "node=%d ptn=%d lane=%d\n", (int)node->id, _tgtk2, _tgtk2 % (int)VectorClass::size());
                                    size_t _ln2 = (size_t)(_tgtk2 % (int)VectorClass::size());
                                    for (size_t _xx = 0; _xx < nstates; _xx++) {
                                        double _pl = (double)partial_lh_left[_xx][_ln2];
                                        double _pr = (double)partial_lh_right[_xx][_ln2];
                                        double _el = eleft_ptr[_xx];
                                        double _er = eright_ptr[_xx];
                                        fprintf(_f3, "%d pl=%.17g pr=%.17g elp=%.17g erp=%.17g\n", _xx, _pl, _pr, _el, _er);
                                    }
                                    // [RFX15-CPSBYT 2026-12-20] Dump child scale bytes.
                                    if (!SAFE_NUMERIC && left->scale_num && right->scale_num) {
                                        UBYTE _sl = left->scale_num[_ln2];
                                        UBYTE _sr = right->scale_num[_ln2];
                                        fprintf(_f3, "SBYT node=%d ptn=%d lane=%d scaleL=%d scaleR=%d scaleDad=%d\n",
                                            (int)node->id, _tgtk2, (int)_ln2, (int)_sl, (int)_sr,
                                            (int)dad_branch->scale_num[_ln2]);
                                    }
                                    fclose(_f3);
                                }
                            }
                        }
#ifdef KERNEL_FIX_STATES
                        dotProductDualVec<VectorClass, double, nstates, FMA>(eleft_ptr, partial_lh_left, eright_ptr, partial_lh_right, partial_lh_tmp[x]);
#else
                        dotProductDualVec<VectorClass, double, FMA>(eleft_ptr, partial_lh_left, eright_ptr, partial_lh_right, partial_lh_tmp[x], nstates);
#endif
                        eleft_ptr += nstates;
                        eright_ptr += nstates;
                    }
                    // [RFX15-PNODEP3 2026-12-09] after the full x-loop, dump the
                    // combine A-vector partial_lh_tmp[0..nstates-1] (== GPU
                    // tmpv_scratch) + the pre-productVecMat partial_lh[0..nstates-1]
                    // for the target lane, into /tmp/cpu_pnode3.txt.  One-shot
                    // per node via _p3seen.
                    if (getenv("IQTREE_PNODEP") && atoi(getenv("IQTREE_PNODEP")) > 0 &&
                        getenv("IQTREE_PNODEP_K") && atoi(getenv("IQTREE_PNODEP_K")) > 0) {
                        static std::set<long long> _p3seen;
                        long long _key3 = (long long)node->id;
                        int _tgtk3 = atoi(getenv("IQTREE_PNODEP_P") ? getenv("IQTREE_PNODEP_P") : "38");
                        if (_tgtk3 >= 0 && _tgtk3 < (int)orig_nptn && ptn == (size_t)(_tgtk3 & ~3) && _p3seen.count(_key3) == 0) {
                            _p3seen.insert(_key3);
                            size_t _ln3 = (size_t)(_tgtk3 % (int)VectorClass::size());
                            // Re-derive ab/cd per x from the echild rows (re-anchor
                            // eleft_ptr/eright_ptr to row 0, then step by x).
                            const double* _el0 = eleft;   // eleft_ptr base (row 0)
                            const double* _er0 = eright;
                            FILE* _f4 = fopen("/tmp/cpu_pnode3.txt", "a");
                            if (_f4) {
                                fprintf(_f4, "node=%d ptn=%d lane=%d\n", (int)node->id, _tgtk3, (int)_ln3);
                                for (size_t _xx = 0; _xx < nstates; _xx++) {
                                    double _ab = 0.0, _cd = 0.0;
                                    for (size_t _j = 0; _j < nstates; _j++) {
                                        _ab += _el0[_xx*nstates + _j] * (double)partial_lh_left[_j][_ln3];
                                        _cd += _er0[_xx*nstates + _j] * (double)partial_lh_right[_j][_ln3];
                                    }
                                    double _tv = (double)partial_lh_tmp[_xx][_ln3];
                                    fprintf(_f4, "%d tv=%.17g ab=%.17g cd=%.17g abcd=%.17g\n", _xx, _tv, _ab, _cd, _ab*_cd);
                                }
                                fclose(_f4);
                            }
                            // Also dump the per-x echild rows (cpu_pnode4.txt) to
                            // compare against the GPU's echild rows.
                            FILE* _f5 = fopen("/tmp/cpu_pnode4.txt", "a");
                            if (_f5) {
                                fprintf(_f5, "node=%d ptn=%d lane=%d\n", (int)node->id, _tgtk3, (int)_ln3);
                                for (size_t _xx = 0; _xx < nstates; _xx++)
                                    for (size_t _j = 0; _j < nstates; _j++)
                                        fprintf(_f5, "%d %d elp=%.17g erp=%.17g\n", _xx, _j, _el0[_xx*nstates+_j], _er0[_xx*nstates+_j]);
                                fclose(_f5);
                            }
                            // Dump the M matrix row 0 (inv_evec base, c=0) to
                            // compare against the GPU's M (piggybacked in pnode4).
                            FILE* _f6 = fopen("/tmp/cpu_pnode5.txt", "a");
                            if (_f6) {
                                const double* _Mbase = inv_evec;   // c=0, mix_addr_malign[0]=0
                                fprintf(_f6, "node=%d ptn=%d lane=%d Mrow0\n", (int)node->id, _tgtk3, (int)_ln3);
                                for (size_t _j = 0; _j < nstates; _j++)
                                    fprintf(_f6, "%d M=%.17g\n", _j, _Mbase[_j]);
                                fclose(_f6);
                            }
                        }
                    }
                    
                    // compute dot-product with inv_eigenvector
#ifdef KERNEL_FIX_STATES
                    productVecMat<VectorClass, double, nstates, FMA>(partial_lh_tmp, inv_evec_ptr, partial_lh, lh_max);
#else
                    productVecMat<VectorClass, double, FMA> (partial_lh_tmp, inv_evec_ptr, partial_lh, lh_max, nstates);
#endif
                    // [RFX15-TTI-INTERNAL 2026-12-21] INTERNAL-INTERNAL all-cat dump
                    // (mirrors GPU GALLCAT). Gate: IQTREE_TTI=1 + IQTREE_TTI_K + IQTREE_TTI_P.
                    // Reads from VectorClass* pointers already at correct (ptn,c) position.
                    {
                    static const int _tti2_ktgt = [](){ const char* e=getenv("IQTREE_TTI_K"); return e?atoi(e):-1; }();
                    static const int _tti2_ptgt = [](){ const char* e=getenv("IQTREE_TTI_P"); return e?atoi(e):0; }();
                    if (getenv("IQTREE_TTI") && atoi(getenv("IQTREE_TTI")) > 0
                        && (int)node->id == _tti2_ktgt && ptn == (size_t)(_tti2_ptgt & ~3)) {
                        const size_t _vs2 = VectorClass::size();
                        const size_t _lane = (size_t)(ptn % _vs2);
                        const int _nsc2 = (int)nstates;
                        const double* _plv = (const double*)partial_lh_left;
                        const double* _prv = (const double*)partial_lh_right;
                        const double* _ov  = (const double*)partial_lh;
                        const double* _erp0 = eright + (size_t)c * nstates * nstates;
                        if (c == 0) {
                            FILE* _th = fopen("/tmp/cpu_tti_int.txt","w");
                            if (_th) fprintf(_th,"NODE id=%d ptn=%zu ncat_mix=%zu nstates=%d\n",(int)node->id,ptn,ncat_mix,_nsc2), fclose(_th);
                        }
                        FILE* _tfx = fopen("/tmp/cpu_tti_int.txt","a");
                        if (_tfx) {
                            fprintf(_tfx,"c=%d pl=", (int)c);
                            for (int _j=0;_j<_nsc2;_j++) fprintf(_tfx,"%s%.17e",(_j?",":""),_plv[(size_t)_j*_vs2+_lane]);
                            fprintf(_tfx,"\nc=%d pr=", (int)c);
                            for (int _j=0;_j<_nsc2;_j++) fprintf(_tfx,"%s%.17e",(_j?",":""),_prv[(size_t)_j*_vs2+_lane]);
                            fprintf(_tfx,"\nc=%d erp=", (int)c);
                            for (int _j=0;_j<_nsc2;_j++) fprintf(_tfx,"%s%.17e",(_j?",":""),_erp0[(size_t)_j*nstates]);
                            fprintf(_tfx,"\nc=%d out=", (int)c);
                            for (int _j=0;_j<_nsc2;_j++) fprintf(_tfx,"%s%.17e",(_j?",":""),_ov[(size_t)_j*_vs2+_lane]);
                            fprintf(_tfx,"\n");
                            fclose(_tfx);
                        }
                    }
                    } // end TTI-INTERNAL scope
                }

                // check if one should scale partial likelihoods
                if (SAFE_NUMERIC) {
                    auto underflown = ((lh_max < SCALING_THRESHOLD) & (VectorClass().load_a(&ptn_invar[ptn]) == 0.0));
                    // [RFX15-PNODEP-NORFIRE 2026-12-20] INTERNAL-INTERNAL: disable the
                    // in-loop rescale while the node probe is on, so the CPU partial stays
                    // in the same (unrescaled) representation as the GPU and the node
                    // partials + scale bytes are directly comparable. (The tip-internal
                    // block above has the same guard.) The root de-bake uses its own
                    // byte; the CPU fill is discarded under --kernel-gpu anyway.
                    if (getenv("IQTREE_PNODEP") != nullptr && atoi(getenv("IQTREE_PNODEP")) > 0)
                        underflown = VectorClass();
                    if (horizontal_or(underflown))
                        for (size_t x = 0; x < VectorClass::size(); x++)
                        if (underflown[x]) {
                            // BQM 2016-05-03: only scale for non-constant sites
                            // now do the likelihood scaling
                            double *partial_lh = dad_branch->partial_lh + ((ptn*block) + (c*nstates*VectorClass::size()) + x);
                            for (size_t i = 0; i < nstates; i++)
                                partial_lh[i*VectorClass::size()] = ldexp(partial_lh[i*VectorClass::size()], SCALING_THRESHOLD_EXP);
                            scale_dad[x*ncat_mix] += 1;
                        }
                    scale_dad++;
                    scale_left++;
                    scale_right++;
                }
                partial_lh_left += nstates;
                partial_lh_right += nstates;
                partial_lh += nstates;
			}
            // [RFX15-PNODEP 2026-12-09] per-node c=0 partial magnitude dump (INTERNAL-INTERNAL),
            // descaled state values at dad_branch->partial_lh[ptn*block], lane = tgt%4.  Mirrors
            // /tmp/gpu_pnode_N.txt (GPU slot k == CPU ti[k] node id order).
            // [RFX15-CPUP0 INTINT 2026-12-22] P=0 full c=0-row dump + early exit for
            // node280 (INTERNAL-INTERNAL).  Uses only ptn (no c), so safe at this scope.
            if (getenv("IQTREE_CPUP0EXIT") && atoi(getenv("IQTREE_CPUP0EXIT")) > 0
                && ptn == 0 && node && node->id == 280) {
                static std::atomic<int> _p0ii{0};
                if (_p0ii.fetch_add(1) == 0) {
                    const double* _pp = dad_branch->partial_lh;  // ptn==0
                    double _mx=0.0; for (size_t _x=0;_x<nstates;_x++) _mx=std::max(_mx,std::fabs(_pp[((size_t)0*nstates+_x)*VectorClass::size()+0]));
                    FILE* _f=fopen("/tmp/cpu_p0.txt","a");
                    if (_f){ fprintf(_f,"P0 II node=%d c0max=%.17g",280,_mx);
                        for (size_t _x=0;_x<nstates;_x++) fprintf(_f," %.17g",_pp[((size_t)0*nstates+_x)*VectorClass::size()+0]);
                        fprintf(_f,"\n"); fflush(_f); }
                    fprintf(stderr,"[CPUP0] II captured node 280, EXITING\n"); fflush(stderr);
                    _exit(0);
                }
            }
            if (getenv("IQTREE_PNODEP") && atoi(getenv("IQTREE_PNODEP")) > 0) {
                static int _pncnt2 = 0;
                int _tgt2 = atoi(getenv("IQTREE_PNODEP_P") ? getenv("IQTREE_PNODEP_P") : "38");
                if (_tgt2 >= 0 && _tgt2 < (int)orig_nptn && ptn == (size_t)(_tgt2 & ~3)) {
                    size_t _lane2 = (size_t)(_tgt2 % (int)VectorClass::size());
                    const double* _pp2 = dad_branch->partial_lh + (size_t)ptn * (size_t)block;
                    double _mx2 = 0.0;
                    for (size_t _x = 0; _x < nstates; _x++)
                        _mx2 = std::max(_mx2, std::fabs(_pp2[((size_t)0*nstates+_x)*VectorClass::size() + _lane2]));
                    FILE* _f2 = fopen("/tmp/cpu_pnode.txt", (_pncnt2++ == 0) ? "w" : "a");
                    if (_f2) {
                        // [RFX15-PNODEP-FULLC0 2026-12-20] unified format (matches the
                        // tip-internal block + GPU): node_id 2 mx s0 s1 s10 s19 scale
                        // c0max c1max c2max c3max fullc0[0..19]. The scale byte is the
                        // per-category c=0 value (SAFE_NUMERIC layout).
                        fprintf(_f2, "%d 2 %.17g %.17g %.17g %.17g %.17g %.0f %.17g %.17g %.17g %.17g",
                                (int)node->id, _mx2,
                                _pp2[((size_t)0*nstates+0)*VectorClass::size() + _lane2],
                                _pp2[((size_t)0*nstates+1)*VectorClass::size() + _lane2],
                                _pp2[((size_t)0*nstates+10)*VectorClass::size() + _lane2],
                                _pp2[((size_t)0*nstates+19)*VectorClass::size() + _lane2],
                                (int)dad_branch->scale_num[(ptn+_lane2)*ncat_mix+0],
                                (int)dad_branch->scale_num[(ptn+_lane2)*ncat_mix+1],
                                (int)dad_branch->scale_num[(ptn+_lane2)*ncat_mix+2],
                                (int)dad_branch->scale_num[(ptn+_lane2)*ncat_mix+3]);
                        for (size_t _x2 = 0; _x2 < nstates; _x2++)
                            fprintf(_f2, " %.17g", _pp2[((size_t)0*nstates+_x2)*VectorClass::size() + _lane2]);
                        fprintf(_f2, "\n");
                        fflush(_f2);
                    }
                }
            }
            if (!SAFE_NUMERIC) {
                // check if one should scale partial likelihoods
                // [RFX15-CPUBRANCH2 2026-12-02] probe in the INTERNAL-INTERNAL branch rescale.
                if (getenv("IQTREE_CPUBRANCH_SCALE") && atoi(getenv("IQTREE_CPUBRANCH_SCALE")) > 0) {
                    static FILE* _cbf2 = nullptr;
                    if (!_cbf2) _cbf2 = fopen(getenv("IQTREE_CPUBRANCH_FILE") ? getenv("IQTREE_CPUBRANCH_FILE") : "/tmp/cpu_branch_scale.txt", "a");
                    double _mxv[VectorClass::size()];
                    lh_max.store(_mxv);
                    double _invc[VectorClass::size()];
                    VectorClass().load_a(&ptn_invar[ptn]).store(_invc);
                    double _minabs = 1e300, _minptn = -1;
                    long long _firecnt = 0;
                    for (size_t v = 0; v < VectorClass::size(); v++) {
                        long long _fire = (abs(_mxv[v]) < (double)SCALING_THRESHOLD && _invc[v] == 0.0) ? 1 : 0;
                        _firecnt += _fire;
                        if ((size_t)(ptn+v) < max_orig_nptn) {
                            if (abs(_mxv[v]) < _minabs) { _minabs = abs(_mxv[v]); _minptn = ptn+v; }
                            if (_fire) fprintf(_cbf2, "INTINT node=%lld ptn=%zu maxabs=%.6e\n", (long long)node->id, ptn+v, _mxv[v]);
                        }
                    }
                    // one-shot marker per node id: prove INTINT path runs, show smallest |partial|
                    static int _cb2_marker = 0;
                    if (_cb2_marker < 40) {
                        if (_cb2_marker % 40 == 0 || _firecnt > 0)
                            fprintf(stderr, "[CPUBRANCH2] node=%lld ptn_range=[%zu,%zu) minabs=%.6e minptn=%lld firecnt=%lld\n",
                                (long long)node->id, (size_t)ptn, (size_t)(ptn+VectorClass::size()), _minabs, (long long)_minptn, _firecnt), fflush(stderr);
                        _cb2_marker++;
                    }
                    if (_cbf2) fflush(_cbf2);
                }
                // [RFX15-FIREFP64-CPU 2026-12-19] GROUND-TRUTH CPU fire dump, INTERNAL-INTERNAL
                // branch (node_type=2). Per pattern (per SIMD lane x).
                if (getenv("IQTREE_FIREFP64") && (getenv("IQTREE_FIREFP64")[0]=='1')) {
                    int _ty = 2;
                    static FILE* _ff2 = nullptr; static std::mutex _fm2;
                    if (!_ff2) { _ff2 = fopen("/tmp/cpu_fireall.txt", "a"); if(_ff2) fprintf(_ff2, "# cpu fireall (node type ptn log2max)\n"); }
                    double _lm_d2[VectorClass::size()]; lh_max.store(_lm_d2);
                    double _inv_d2[VectorClass::size()]; VectorClass().load_a(&ptn_invar[ptn]).store(_inv_d2);
                    for (size_t x = 0; x < VectorClass::size(); x++) {
                        double _mx = fabs(_lm_d2[x]);
                        if ((size_t)(ptn+x) >= max_orig_nptn) continue;
                        if ((_mx < (double)SCALING_THRESHOLD) && (_inv_d2[x]==0.0)) {
                            double _lg = (_mx>0.0)?log2(_mx):-999.0;
                            std::lock_guard<std::mutex> _lk(_fm2);
                            if(_ff2) fprintf(_ff2, "%d %d %zu %.3f\n", (int)node->id, _ty, (size_t)(ptn+x), _lg);
                        }
                    }
                }
                auto underflown = (lh_max < SCALING_THRESHOLD) & (VectorClass().load_a(&ptn_invar[ptn]) == 0.0);
                if (horizontal_or(underflown)) { // at least one site has numerical underflown
                    for (size_t x = 0; x < VectorClass::size(); x++)
                    if (underflown[x]) {
                        double *partial_lh = dad_branch->partial_lh + (ptn*block + x);
                        // now do the likelihood scaling
                        for (size_t i = 0; i < block; i++) {
                            partial_lh[i*VectorClass::size()] = ldexp(partial_lh[i*VectorClass::size()], SCALING_THRESHOLD_EXP);
                        }
//                        sum_scale += LOG_SCALING_THRESHOLD * ptn_freq[ptn+x];
                        dad_branch->scale_num[ptn+x] += 1;
                    }
                }

            }
        } // big for loop over ptn
        // [RFX15-CPUNODE2 2026-12-03] REAL internal-internal branch (L2227 else).
        // Dump ptn 0, cat-0 all 20 states (sequential VS=1) + c239 x=9.
        if (getenv("IQTREE_CPUNODE2")) {
            static int _cn2 = 0;
            if (_cn2++ < 60) {
                long long _nid = node->id, _did = dad->id;
                UBYTE _sc0 = dad_branch->scale_num[0];
                double *pl = dad_branch->partial_lh;
                fprintf(stderr, "[CPUNODE2] node=%lld dad=%lld ptn0 scale0=%u c239x9=%.6e | ",
                        _nid, _did, (unsigned)_sc0, pl[239*nstates + 9]);
                for (size_t _x = 0; _x < nstates; _x++)
                    fprintf(stderr, "%.4e ", pl[0*nstates + _x]);
                fprintf(stderr, "\n");
                fflush(stderr);
            }
        }
    }

    // [NODECMP 2026-12-01] Env-gated IQTREE_CNODECMP=1: dump this node's
    // partial_lh for ptn 0/1, c=0..3, x=0..19, lanes 0..1 (first 80 elems,
    // lane-interleaved (c*nstates+x)*4 + lane) to /tmp/cpu_nodecmp.txt, for
    // the FIRST 5 internal nodes processed (post-order => shallowest first,
    // matching the GPU probe's node set).  Element (P,c,x,lane) sits at
    // dad_branch->partial_lh[P*block + (c*nstates+x)*4 + lane] (VS=4), which
    // is exactly the GPU d_allP lane-interleaved layout.
    if (getenv("IQTREE_CNODECMP") && dad_branch->partial_lh) {
        static std::set<int> _ndone;
        static FILE *_fnc = nullptr;
        int _nid0 = (int)node->id;
        if (_ndone.size() < 60 && !_ndone.count(_nid0)) {
            // Dump only on the FULL-width packet (ptn_lower==0, ptn_upper covering
            // all patterns) so each node is dumped once with the complete pattern
            // range; skip the sub-packets from multithreading.
            if (ptn_lower == 0) {
                _ndone.insert(_nid0);
                if (!_fnc) _fnc = fopen("/tmp/cpu_nodecmp.txt", "w");
                if (_fnc) {
                    const size_t _PUP = getenv("IQTREE_CNODECMP_PTN") ? (size_t)atoi(getenv("IQTREE_CNODECMP_PTN")) : 1;
                    for (size_t P = 0; P <= _PUP && P < max_orig_nptn; P++) {
                        for (int c = 0; c < (int)ncat_mix; c++)
                            for (int x = 0; x < (int)nstates; x++)
                                for (int l = 0; l <= 3; l++)
                                    fprintf(_fnc, "CPU node=%d ptn=%zu c=%d x=%d lane=%d val=%.17e\n",
                                            _nid0, P, c, x, l,
                                            dad_branch->partial_lh[P*block + (size_t)(c*nstates+x)*4 + l]);
                    }
                    fflush(_fnc);
                }
            }
        }
        if (_ndone.size() >= 60 && _fnc) { fclose(_fnc); _fnc = nullptr; }
    }

    // [RFX15-CN182CAT 2026-12-16] CPU node-182 stored partial for the hot
    // target pattern (IQTREE_CN182P, default 1996), ALL 240 categories, all
    // states, one lane. Mirrors /tmp/gpu_n182cat.txt exactly (same layout,
    // lane = ptn%4). DECISIVE: if CPU node-182 partial has the same
    // gamma0,1>gamma2,3 bias as the GPU -> the bias is REAL and originates in
    // the FILL (both sides compute it identically, so it must be a shared
    // input: echild/rate/length). If CPU is NOT biased but GPU IS -> the
    // GPU fill kernel corrupts node-182 (child read / echild / M index).
    if (getenv("IQTREE_CN182CAT")) {
        static int _cn182_cnt = 0;
        if (node->id == 182 && _cn182_cnt < 5) {
            fprintf(stderr, "[CN182DBG] visit node182 dad_partial=%p ptn_lower=%zu ptn_upper=%zu\n",
                    (void*)dad_branch->partial_lh, (size_t)ptn_lower, (size_t)ptn_upper);
            fflush(stderr); _cn182_cnt++;
        }
    }
    if (getenv("IQTREE_CN182CAT") && node->id == 182 && dad_branch->partial_lh && ptn_lower == 0) {
        static bool _cn182_done = false;
        if (!_cn182_done) {
            _cn182_done = true;
            int _tp = getenv("IQTREE_CN182P") ? atoi(getenv("IQTREE_CN182P")) : 1996;
            const size_t VSsz = 4;
            size_t _lane = (size_t)(_tp % VSsz);
            FILE* _nf = fopen("/tmp/cpu_n182cat.txt", "w");
            if (_nf) {
                fprintf(_nf, "# cpu node182 ptn=%d lane=%zu ncat_mix=%zu nstates=%zu\n",
                        _tp, _lane, (size_t)ncat_mix, (size_t)nstates);
                const double* _pp = dad_branch->partial_lh + (size_t)_tp * (size_t)block;
                for (size_t _c = 0; _c < ncat_mix; _c++)
                    for (size_t _x = 0; _x < nstates; _x++)
                        fprintf(_nf, "%zu %zu %.17g\n", _c, _x,
                                _pp[(_c * nstates + _x) * VSsz + _lane]);
                fclose(_nf);
                fflush(nullptr);
            }
        }
    }

    // [RFX15-CPUNODE-ALL v3 2026-12-03] Per-node magnitude profile: dump the
    // toward-root partial for EVERY internal node the FIRST time it is
    // computed (post-order, before any mem_slots freeing can null the buffer).
    // Fires on the FULL-width packet only (ptn_lower==0, first ptn_upper
    // seen), per node.  Gated on IQTREE_CPUNODE_ALL; bit-identical when unset.
    // Output: /tmp/cpu_node_allmag.txt (append mode; root-branch probe
    // re-writes it as the final view).
    if (getenv("IQTREE_CPUNODE_ALL") && atoi(getenv("IQTREE_CPUNODE_ALL")) > 0) {
        if (dad_branch->partial_lh) {
            static std::set<int> _cna_seen;
            static FILE* _cna_f = nullptr;
            static std::mutex _cna_mx;
            int _nid = (int)node->id;
            std::lock_guard<std::mutex> _lk(_cna_mx);
            if (_cna_seen.insert(_nid).second) {   // first time this node is computed
                int _pt = getenv("IQTREE_CPUNODE_ALL_PTN") ? atoi(getenv("IQTREE_CPUNODE_ALL_PTN")) : 931;
                int _deg = (int)node->neighbors.size();
                if (!_cna_f) _cna_f = fopen("/tmp/cpu_node_allmag_per.txt", "a");
                if (_cna_f) {
                    if (_pt < (int)max_orig_nptn) {
                        const double* _p = dad_branch->partial_lh + (size_t)_pt * block;
                        double _maxabs = 0.0, _maxval = -1e300, _minval = 1e300;
                        long _npos = 0, _nneg = 0;
                        for (size_t i = 0; i < block; i++) {
                            double v = _p[i];
                            double a = fabs(v);
                            if (a > _maxabs) _maxabs = a;
                            if (v > _maxval) _maxval = v;
                            if (v < _minval) _minval = v;
                            if (v > 0) _npos++; else if (v < 0) _nneg++;
                        }
                        fprintf(_cna_f, "PTN %d node=%d deg=%d isleaf=0 maxabs=%.17g maxval=%.17g minval=%.17g npos=%ld nneg=%ld\n",
                                _pt, _nid, _deg, _maxabs, _maxval, _minval, _npos, _nneg);
                    }
                    fflush(_cna_f);
                }
            }
        }
    }

    if (Params::getInstance().buffer_mem_save) {
        aligned_free(partial_lh_leaves);
        aligned_free(echildren);
    }

}

/*******************************************************
 *
 * NEW! highly-vectorized log-likelihood derivative function
 *
 ******************************************************/


#ifdef KERNEL_FIX_STATES
template <class VectorClass, const bool SAFE_NUMERIC, const int nstates, const bool FMA, const bool SITE_MODEL>
void PhyloTree::computeLikelihoodBufferSIMD(PhyloNeighbor *dad_branch, PhyloNode *dad,
                                            size_t ptn_lower, size_t ptn_upper, int packet_id)
#else
template <class VectorClass, const bool SAFE_NUMERIC, const bool FMA, const bool SITE_MODEL>
void PhyloTree::computeLikelihoodBufferGenericSIMD(PhyloNeighbor *dad_branch, PhyloNode *dad,
                                                   size_t ptn_lower, size_t ptn_upper, int packet_id)
#endif
{
    ASSERT(theta_all);

    PhyloNode *node = (PhyloNode*) dad_branch->node;
    PhyloNeighbor *node_branch = (PhyloNeighbor*) node->findNeighbor(dad);

#ifndef KERNEL_FIX_STATES
    size_t nstates = aln->num_states;
#endif
    size_t orig_nptn = aln->size();
    size_t max_orig_nptn = roundUpToMultiple(orig_nptn,VectorClass::size());
    size_t nptn = max_orig_nptn+model_factory->unobserved_ptns.size();
    size_t ncat = site_rate->getNRate();
    size_t ncat_mix = (model_factory->fused_mix_rate) ? ncat : ncat*model->getNMixtures();
    size_t block = ncat_mix * nstates;
    size_t tip_block = nstates * model->getNMixtures();
    size_t mix_addr_nstates[ncat_mix], mix_addr[ncat_mix];
    size_t denom = (model_factory->fused_mix_rate) ? 1 : ncat;
    for (size_t c = 0; c < ncat_mix; c++) {
        size_t m = c/denom;
        mix_addr_nstates[c] = m*nstates;
        mix_addr[c] = mix_addr_nstates[c]*nstates;
    }

    // reserve 3*block for computeLikelihoodDerv
    double *buffer_partial_lh_ptr = buffer_partial_lh + 3*get_safe_upper_limit(block);
    if (isMixlen()) {
        size_t nmix = getNMixlen();
        buffer_partial_lh_ptr += nmix*(nmix+1)*VectorClass::size() + (nmix+3)*nmix*VectorClass::size()*num_packets;
    }

    // first compute partial_lh
    {
        long _nd = 0;
        for (auto it = traversal_info.begin(); it != traversal_info.end(); it++) {
            computePartialLikelihood(*it, ptn_lower, ptn_upper, packet_id);
            _nd++;
        }
        DerSplitNs::g_der_buf_calls.fetch_add(1, std::memory_order_relaxed);
        DerSplitNs::g_der_buf_nodes.fetch_add(_nd, std::memory_order_relaxed);
    }

    if (dad->isLeaf()) {
        // special treatment for TIP-INTERNAL NODE case
        double *tip_partial_lh_node = &tip_partial_lh[dad->id * max_orig_nptn * nstates];
        double *vec_tip = buffer_partial_lh_ptr + tip_block * VectorClass::size() * packet_id;
        auto stateRow = this->getConvertedSequenceByNumber(dad->id);
        auto unknown  = aln->STATE_UNKNOWN;

        size_t offset     = ptn_lower*block;
        size_t offsetStep = block*VectorClass::size();
        for (size_t ptn = ptn_lower; ptn < ptn_upper; ptn+=VectorClass::size(), offset+=offsetStep) {
            VectorClass *partial_lh_dad = (VectorClass*)(dad_branch->partial_lh + offset);
            VectorClass *theta = (VectorClass*)(theta_all + offset);
            //load tip vector
            if (!SITE_MODEL) {
                for (size_t i = 0; i < VectorClass::size(); i++) {
                    int state;
                    if (ptn+i < orig_nptn) {
                        if (stateRow!=nullptr) {
                            state =  stateRow[ptn+i];
                        } else {
                            state = (aln->at(ptn+i))[dad->id];
                        }
                    } else if (ptn+i < max_orig_nptn) {
                        state = unknown;
                    } else if (ptn+i < nptn) {
                        state = model_factory->unobserved_ptns[ptn+i-max_orig_nptn][dad->id];
                    } else {
                        state = unknown;
                    }
                    const double *this_tip_partial_lh = tip_partial_lh + tip_block*state;
                    double *this_vec_tip = vec_tip+i;
                    for (size_t c = 0; c < tip_block; c++) {
                        *this_vec_tip = this_tip_partial_lh[c];
                        this_vec_tip += VectorClass::size();
                    }
                }
            }
            VectorClass *lh_tip;
            if (SITE_MODEL) {
                lh_tip = (VectorClass*)&tip_partial_lh_node[ptn*nstates];
            }
            for (size_t c = 0; c < ncat_mix; c++) {
                if (!SITE_MODEL) {
                    lh_tip = (VectorClass*)(vec_tip + mix_addr_nstates[c]*VectorClass::size());
                }
                for (size_t i = 0; i < nstates; i++) {
                    theta[i] = lh_tip[i] * partial_lh_dad[i];
                }
                partial_lh_dad += nstates;
                theta += nstates;
            }
            if (SAFE_NUMERIC) {
                // numerical scaling per category
                UBYTE *scale_dad;
                UBYTE min_scale;
                for (size_t i = 0; i < VectorClass::size(); i++) {
                    scale_dad = dad_branch->scale_num+(ptn+i)*ncat_mix;
                    min_scale = scale_dad[0];
                    for (size_t c = 1; c < ncat_mix; c++) {
                        min_scale = min(min_scale, scale_dad[c]);
                    }
                    buffer_scale_all[ptn+i] = min_scale;

                    for (size_t c = 0; c < ncat_mix; c++) {
                        if (scale_dad[c] == min_scale+1) {
                            double *this_theta = &theta_all[(ptn*block) + (c*nstates*VectorClass::size()) + i];
                            for (size_t x = 0; x < nstates; x++) {
                                this_theta[x*VectorClass::size()] *= SCALING_THRESHOLD;
                            }
                        } else if (scale_dad[c] > min_scale+1) {
                            double *this_theta = &theta_all[(ptn*block) + (c*nstates*VectorClass::size()) + i];
                            for (size_t x = 0; x < nstates; x++) {
                                this_theta[x*VectorClass::size()] = 0.0;
                            }
                        }
                    }
                }
            } else {
                // normal scaling
                for (size_t i = 0; i < VectorClass::size(); i++) {
                    buffer_scale_all[ptn+i] = dad_branch->scale_num[ptn+i];
                }
            }
            VectorClass *buf = (VectorClass*)(buffer_scale_all+ptn);
            *buf *= LOG_SCALING_THRESHOLD;

        } // FOR PTN LOOP
//            aligned_free(vec_tip);
    } else {
        //------- both dad and node are internal nodes  --------//


        // now compute theta
        for (size_t ptn = ptn_lower; ptn < ptn_upper; ptn+=VectorClass::size()) {
            VectorClass *theta = (VectorClass*)(theta_all + (ptn*block));
            const VectorClass *partial_lh_node = (VectorClass*)(node_branch->partial_lh + (ptn*block));
            const VectorClass *partial_lh_dad = (VectorClass*)(dad_branch->partial_lh + (ptn*block));
            for (size_t i = 0; i < block; i++) {
                theta[i] = partial_lh_node[i] * partial_lh_dad[i];
            }
            if (SAFE_NUMERIC) {
                // numerical scaling per category
                UBYTE min_scale;
                UBYTE sum_scale[ncat_mix];
                size_t ptn_ncat = ptn*ncat_mix; 
                UBYTE *scale_dad = dad_branch->scale_num + ptn_ncat;
                UBYTE *scale_node = node_branch->scale_num + ptn_ncat;

                for (size_t i = 0; i < VectorClass::size(); i++) {
                    min_scale = sum_scale[0] = scale_dad[0] + scale_node[0];
                    for (size_t c = 1; c < ncat_mix; c++) {
                        sum_scale[c] = scale_dad[c] + scale_node[c];
                        min_scale = min(min_scale, sum_scale[c]);
                    }
                    buffer_scale_all[ptn+i] = min_scale;

                    for (size_t c = 0; c < ncat_mix; c++) {
                        if (sum_scale[c] == min_scale+1) {
                            double *this_theta = &theta_all[(ptn*block) + (c*nstates*VectorClass::size()) + i];
                            for (size_t x = 0; x < nstates; x++) {
                                this_theta[x*VectorClass::size()] *= SCALING_THRESHOLD;
                            }
                        } else if (sum_scale[c] > min_scale+1) {
                            double *this_theta = &theta_all[(ptn*block) + (c*nstates*VectorClass::size()) + i];
                            for (size_t x = 0; x < nstates; x++) {
                                this_theta[x*VectorClass::size()] = 0.0;
                            }
                        }
                    }
                    scale_dad += ncat_mix;
                    scale_node += ncat_mix;
                }
            } else {
                for (size_t i = 0; i < VectorClass::size(); i++) {
                    buffer_scale_all[ptn+i] = dad_branch->scale_num[ptn+i] + node_branch->scale_num[ptn+i];
                }
            }
            VectorClass *buf = (VectorClass*)(buffer_scale_all+ptn);
            *buf *= LOG_SCALING_THRESHOLD;
        } // FOR ptn
    } // internal node
}

// [B36 2026-11-12] Theta-only variant of computeLikelihoodBufferGenericSIMD.
// Skips the computePartialLikelihood loop (assumes all partials are already
// valid, e.g. written by the GPU fill).  Only computes theta = node_partial *
// dad_partial + buffer_scale_all.  This is the cheap step that the GPU derv
// kernel needs; the expensive partial computation is offloaded to the GPU.
#ifndef KERNEL_FIX_STATES
template <class VectorClass, const bool SAFE_NUMERIC, const bool FMA, const bool SITE_MODEL>
void PhyloTree::computeLikelihoodBufferThetaOnlySIMD(PhyloNeighbor *dad_branch, PhyloNode *dad,
                                                     size_t ptn_lower, size_t ptn_upper, int packet_id)
{
    ASSERT(theta_all);

    PhyloNode *node = (PhyloNode*) dad_branch->node;
    PhyloNeighbor *node_branch = (PhyloNeighbor*) node->findNeighbor(dad);

#ifndef KERNEL_FIX_STATES
    size_t nstates = aln->num_states;
#endif
    size_t orig_nptn = aln->size();
    size_t max_orig_nptn = roundUpToMultiple(orig_nptn,VectorClass::size());
    size_t nptn = max_orig_nptn+model_factory->unobserved_ptns.size();
    size_t ncat = site_rate->getNRate();
    size_t ncat_mix = (model_factory->fused_mix_rate) ? ncat : ncat*model->getNMixtures();
    size_t block = ncat_mix * nstates;
    size_t tip_block = nstates * model->getNMixtures();
    size_t mix_addr_nstates[ncat_mix], mix_addr[ncat_mix];
    size_t denom = (model_factory->fused_mix_rate) ? 1 : ncat;
    for (size_t c = 0; c < ncat_mix; c++) {
        size_t m = c/denom;
        mix_addr_nstates[c] = m*nstates;
        mix_addr[c] = mix_addr_nstates[c]*nstates;
    }

    // reserve 3*block for computeLikelihoodDerv
    double *buffer_partial_lh_ptr = buffer_partial_lh + 3*get_safe_upper_limit(block);
    if (isMixlen()) {
        size_t nmix = getNMixlen();
        buffer_partial_lh_ptr += nmix*(nmix+1)*VectorClass::size() + (nmix+3)*nmix*VectorClass::size()*num_packets;
    }

    // [B36] NO computePartialLikelihood loop -- assume partials are valid.

    if (dad->isLeaf()) {
        // special treatment for TIP-INTERNAL NODE case
        double *tip_partial_lh_node = &tip_partial_lh[dad->id * max_orig_nptn * nstates];
        double *vec_tip = buffer_partial_lh_ptr + tip_block * VectorClass::size() * packet_id;
        auto stateRow = this->getConvertedSequenceByNumber(dad->id);
        auto unknown  = aln->STATE_UNKNOWN;

        size_t offset     = ptn_lower*block;
        size_t offsetStep = block*VectorClass::size();
        for (size_t ptn = ptn_lower; ptn < ptn_upper; ptn+=VectorClass::size(), offset+=offsetStep) {
            VectorClass *partial_lh_dad = (VectorClass*)(dad_branch->partial_lh + offset);
            VectorClass *theta = (VectorClass*)(theta_all + offset);
            //load tip vector
            if (!SITE_MODEL) {
                for (size_t i = 0; i < VectorClass::size(); i++) {
                    int state;
                    if (ptn+i < orig_nptn) {
                        if (stateRow!=nullptr) {
                            state =  stateRow[ptn+i];
                        } else {
                            state = (aln->at(ptn+i))[dad->id];
                        }
                    } else if (ptn+i < max_orig_nptn) {
                        state = unknown;
                    } else if (ptn+i < nptn) {
                        state = model_factory->unobserved_ptns[ptn+i-max_orig_nptn][dad->id];
                    } else {
                        state = unknown;
                    }
                    const double *this_tip_partial_lh = tip_partial_lh + tip_block*state;
                    double *this_vec_tip = vec_tip+i;
                    for (size_t c = 0; c < tip_block; c++) {
                        *this_vec_tip = this_tip_partial_lh[c];
                        this_vec_tip += VectorClass::size();
                    }
                }
            }
            VectorClass *lh_tip;
            if (SITE_MODEL) {
                lh_tip = (VectorClass*)&tip_partial_lh_node[ptn*nstates];
            }
            for (size_t c = 0; c < ncat_mix; c++) {
                if (!SITE_MODEL) {
                    lh_tip = (VectorClass*)(vec_tip + mix_addr_nstates[c]*VectorClass::size());
                }
                for (size_t i = 0; i < nstates; i++) {
                    theta[i] = lh_tip[i] * partial_lh_dad[i];
                }
                partial_lh_dad += nstates;
                theta += nstates;
            }
            if (SAFE_NUMERIC) {
                // numerical scaling per category
                UBYTE *scale_dad;
                UBYTE min_scale;
                for (size_t i = 0; i < VectorClass::size(); i++) {
                    scale_dad = dad_branch->scale_num+(ptn+i)*ncat_mix;
                    min_scale = scale_dad[0];
                    for (size_t c = 1; c < ncat_mix; c++) {
                        min_scale = min(min_scale, scale_dad[c]);
                    }
                    buffer_scale_all[ptn+i] = min_scale;

                    for (size_t c = 0; c < ncat_mix; c++) {
                        if (scale_dad[c] == min_scale+1) {
                            double *this_theta = &theta_all[(ptn*block) + (c*nstates*VectorClass::size()) + i];
                            for (size_t x = 0; x < nstates; x++) {
                                this_theta[x*VectorClass::size()] *= SCALING_THRESHOLD;
                            }
                        } else if (scale_dad[c] > min_scale+1) {
                            double *this_theta = &theta_all[(ptn*block) + (c*nstates*VectorClass::size()) + i];
                            for (size_t x = 0; x < nstates; x++) {
                                this_theta[x*VectorClass::size()] = 0.0;
                            }
                        }
                    }
                }
            } else {
                // normal scaling
                for (size_t i = 0; i < VectorClass::size(); i++) {
                    buffer_scale_all[ptn+i] = dad_branch->scale_num[ptn+i];
                }
            }
            VectorClass *buf = (VectorClass*)(buffer_scale_all+ptn);
            *buf *= LOG_SCALING_THRESHOLD;

        } // FOR PTN LOOP
//            aligned_free(vec_tip);
    } else {
        //------- both dad and node are internal nodes  --------//


        // now compute theta
        for (size_t ptn = ptn_lower; ptn < ptn_upper; ptn+=VectorClass::size()) {
            VectorClass *theta = (VectorClass*)(theta_all + (ptn*block));
            const VectorClass *partial_lh_node = (VectorClass*)(node_branch->partial_lh + (ptn*block));
            const VectorClass *partial_lh_dad = (VectorClass*)(dad_branch->partial_lh + (ptn*block));
            for (size_t i = 0; i < block; i++) {
                theta[i] = partial_lh_node[i] * partial_lh_dad[i];
            }
            if (SAFE_NUMERIC) {
                // numerical scaling per category
                UBYTE min_scale;
                UBYTE sum_scale[ncat_mix];
                size_t ptn_ncat = ptn*ncat_mix; 
                UBYTE *scale_dad = dad_branch->scale_num + ptn_ncat;
                UBYTE *scale_node = node_branch->scale_num + ptn_ncat;

                for (size_t i = 0; i < VectorClass::size(); i++) {
                    min_scale = sum_scale[0] = scale_dad[0] + scale_node[0];
                    for (size_t c = 1; c < ncat_mix; c++) {
                        sum_scale[c] = scale_dad[c] + scale_node[c];
                        min_scale = min(min_scale, sum_scale[c]);
                    }
                    buffer_scale_all[ptn+i] = min_scale;

                    for (size_t c = 0; c < ncat_mix; c++) {
                        if (sum_scale[c] == min_scale+1) {
                            double *this_theta = &theta_all[(ptn*block) + (c*nstates*VectorClass::size()) + i];
                            for (size_t x = 0; x < nstates; x++) {
                                this_theta[x*VectorClass::size()] *= SCALING_THRESHOLD;
                            }
                        } else if (sum_scale[c] > min_scale+1) {
                            double *this_theta = &theta_all[(ptn*block) + (c*nstates*VectorClass::size()) + i];
                            for (size_t x = 0; x < nstates; x++) {
                                this_theta[x*VectorClass::size()] = 0.0;
                            }
                        }
                    }
                    scale_dad += ncat_mix;
                    scale_node += ncat_mix;
                }
            } else {
                for (size_t i = 0; i < VectorClass::size(); i++) {
                    buffer_scale_all[ptn+i] = dad_branch->scale_num[ptn+i] + node_branch->scale_num[ptn+i];
                }
            }
            VectorClass *buf = (VectorClass*)(buffer_scale_all+ptn);
            *buf *= LOG_SCALING_THRESHOLD;
        } // FOR ptn
    } // internal node
    // [RFX15-N182FILL 2026-12-16] Dump node-243's (internal root child)
    // stored partial just written by this fill for the hot pattern, all cats
    // x nstates, one lane. Node 182 is a LEAF (0..185); 243 is the internal
    // child toward root whose partial enters the root (node 51).
    if (getenv("IQTREE_N182FILL") && node->id == 243) { static std::atomic<int> _n243tail{0}; if (_n243tail.fetch_add(1) < 5) fprintf(stderr, "[N243TAIL] reached tail node=243 partial_lh=%p\n", (void*)dad_branch->partial_lh); }
    if (getenv("IQTREE_N182FILL") && node->id == 243 && dad_branch->partial_lh) {
        static bool _n182f_done = false;
        if (!_n182f_done) {
            _n182f_done = true;
            int _tp = getenv("IQTREE_N182FP") ? atoi(getenv("IQTREE_N182FP")) : 190;
            const size_t _ns = aln->num_states;
            const size_t _nr = site_rate->getNRate();
            const size_t _nmx = (model_factory->fused_mix_rate) ? _nr : _nr*model->getNMixtures();
            const size_t _blk = _nmx * _ns;
            const size_t VSsz = VectorClass::size();
            size_t _lane = (size_t)(_tp % VSsz);
            FILE* _nf = fopen("/tmp/cpu_n182fill.txt", "w");
            if (_nf) {
                fprintf(_nf, "# cpu node182 (fill) ptn=%d lane=%zu ncat_mix=%zu nstates=%zu\n",
                        _tp, _lane, (size_t)_nmx, (size_t)_ns);
                const double* _pp = dad_branch->partial_lh + (size_t)_tp * _blk;
                for (size_t _c = 0; _c < _nmx; _c++)
                    for (size_t _x = 0; _x < _ns; _x++)
                        fprintf(_nf, "%zu %zu %.17g\n", _c, _x,
                                _pp[(_c * _ns + _x) * VSsz + _lane]);
                fclose(_nf); fflush(nullptr);
                fprintf(stderr, "[RFX15-N182FILL] wrote /tmp/cpu_n182fill.txt ptn=%d node=%ld\n", _tp, (long)node->id);
            }
        }
    }
}
#endif

#ifdef KERNEL_FIX_STATES
template <class VectorClass, const bool SAFE_NUMERIC, const int nstates, const bool FMA, const bool SITE_MODEL, const bool NNIDFONLY>
void PhyloTree::computeLikelihoodDervSIMD(PhyloNeighbor *dad_branch, PhyloNode *dad, double *df, double *ddf)
#else
template <class VectorClass, const bool SAFE_NUMERIC, const bool FMA, const bool SITE_MODEL, const bool NNIDFONLY>
void PhyloTree::computeLikelihoodDervGenericSIMD(PhyloNeighbor *dad_branch, PhyloNode *dad, double *df, double *ddf)
#endif
{
    // [CPU-FALLBACK-AUDIT 2026-12-29] RAII timer + cudaMemGetInfo logger for
    // CPU fallbacks in computeLikelihoodDervSIMD. Same gating as partial_lh.
    struct _CpuFbAuditDerv {
        std::chrono::steady_clock::time_point t0;
        double dt=0.0; bool active=false;
        size_t _free_mb=0;
        _CpuFbAuditDerv(){
            static const int _lvl = getenv("IQTREE_GPU_FALLBACK_AUDIT") ? atoi(getenv("IQTREE_GPU_FALLBACK_AUDIT")) : 0;
            active = (_lvl >= 1);
            if (active) t0 = std::chrono::steady_clock::now();
        }
        ~_CpuFbAuditDerv(){
            if (!active) return;
            dt = std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count();
            static std::atomic<long> _cnt{0}; static double _tot=0.0, _mx=0.0;
            long _c = _cnt.fetch_add(1); _tot+=dt; if(dt>_mx)_mx=dt;
            static const int _lvl = getenv("IQTREE_GPU_FALLBACK_AUDIT") ? atoi(getenv("IQTREE_GPU_FALLBACK_AUDIT")) : 0;
            if (_lvl >= 2 && dt > 0.05) {
                size_t _fm=0,_tm=0;
                if (cudaMemGetInfo(&_fm,&_tm)==0) _free_mb=_fm>>20;
                char _sym[256]="?"; void* _bt[4]={0};
                int _n=backtrace(_bt,4);
                if (_n>=2) { Dl_info _di;
                  if (dladdr(_bt[1],&_di) && _di.dli_sname)
                    strncpy(_sym,_di.dli_sname,sizeof(_sym)-1); }
                fprintf(stderr, "[CPU-FALLBACK derv #%ld] dt=%.3fs free_vram=%zuMB caller=%s\n",
                        _c, dt, _free_mb, _sym), fflush(stderr);
            }
        }
    } _cfa_d;
    ASSERT(theta_all);

    PhyloNode *node = (PhyloNode*) dad_branch->node;
    PhyloNeighbor *node_branch = (PhyloNeighbor*) node->findNeighbor(dad);
    if (!central_partial_lh)
        initializeAllPartialLh();
    if (node->isLeaf()) {
    	PhyloNode *tmp_node = dad;
    	dad = node;
    	node = tmp_node;
    	PhyloNeighbor *tmp_nei = dad_branch;
    	dad_branch = node_branch;
    	node_branch = tmp_nei;
    }
    int branch_id = node_branch->id;
#ifdef KERNEL_FIX_STATES
    computeTraversalInfo<VectorClass, nstates>(node, dad, false);
#else
    computeTraversalInfo<VectorClass>(node, dad, false);
#endif

#ifndef KERNEL_FIX_STATES
    size_t nstates = aln->num_states;
#endif
    size_t ncat = site_rate->getNRate();
    size_t ncat_mix = (model_factory->fused_mix_rate) ? ncat : ncat*model->getNMixtures();
    size_t block = ncat_mix * nstates;

    size_t orig_nptn = aln->size();
    size_t max_orig_nptn = roundUpToMultiple(orig_nptn, VectorClass::size());
    size_t nptn = max_orig_nptn + model_factory->unobserved_ptns.size();
    // to access g-matrix elements to store derivatives
    size_t g_matrix_nptn = max_orig_nptn + max(get_safe_upper_limit(model->num_states),
                                               get_safe_upper_limit(model_factory->unobserved_ptns.size()));
    size_t g_index = branch_id * g_matrix_nptn;

    ASCType ASC_type = model_factory->getASC();
    bool ASC_Holder = (ASC_type == ASC_VARIANT_MISSING || ASC_type == ASC_INFORMATIVE_MISSING);
    bool ASC_Lewis = (ASC_type == ASC_VARIANT || ASC_type == ASC_INFORMATIVE);
    double *const_df = nullptr, *const_ddf = nullptr;
    if (ASC_Holder) {
        const_df = aligned_alloc<double>(get_safe_upper_limit(nptn) - max_orig_nptn);
        const_ddf = aligned_alloc<double>(get_safe_upper_limit(nptn) - max_orig_nptn);
    }

    size_t mix_addr_nstates_malign[ncat_mix], mix_addr_malign[ncat_mix], cat_id[ncat_mix];
    size_t denom = (model_factory->fused_mix_rate) ? 1 : ncat;
    for (size_t cm = 0; cm < ncat_mix; cm++) {
        size_t m = cm/denom;
        size_t c = cm%ncat;
        cat_id[cm] = c;
        mix_addr_nstates_malign[cm] = m * get_safe_upper_limit(nstates);
        mix_addr_malign[cm] = mix_addr_nstates_malign[cm]*nstates;
    }

    double *eval = model->getEigenvalues();
    ASSERT(eval);

    double *buffer_partial_lh_ptr = buffer_partial_lh;
    vector<size_t> limits;
    computeBounds<VectorClass>(num_threads, num_packets, nptn, limits);

    double *val0 = nullptr;
    double *val1 = nullptr;
    double *val2 = nullptr;
    double cat_rate[ncat];
    double cat_prop[ncat];
    if (SITE_MODEL) {
        for (size_t c = 0; c < ncat; c++) {
            cat_rate[c] = site_rate->getRate(c);
            cat_prop[c] = site_rate->getProp(c);
        }
    } else {
        val0 = buffer_partial_lh_ptr;
        val1 = val0 + get_safe_upper_limit(block);
        val2 = val1 + get_safe_upper_limit(block);
        // Always reserve 3 slots so downstream buffer layout (mixlen/ASC buffers)
        // is identical to the non-NNIDFONLY path. Only the val2 computation is
        // skipped when NNIDFONLY, never the allocation.
        buffer_partial_lh_ptr += 3*get_safe_upper_limit(block);
        if (nstates % VectorClass::size() == 0) {
            VectorClass *vc_val0 = (VectorClass*)val0;
            VectorClass *vc_val1 = (VectorClass*)val1;
            VectorClass *vc_val2 = (VectorClass*)val2;
            size_t loop_size = nstates/VectorClass::size();
            for (size_t cm = 0; cm < ncat_mix; cm++) {
                size_t m = cm/denom;
                size_t c = cm%ncat;
                double len = dad_branch->getLength(c);
                double rate = site_rate->getRate(c);
                double prop = site_rate->getProp(c) * model->getMixtureWeight(m);
                const VectorClass *eval_ptr = (VectorClass*)(eval + mix_addr_nstates_malign[cm]);
                for (size_t x = 0; x < loop_size; x++) {
                    // [B54] 1 exp instead of 3: lhval=exp(cof*len)*prop, dfval=cof*lhval, ddfval=cof*dfval
                    VectorClass cof = eval_ptr[x] * rate;
                    VectorClass lhval = exp(cof*len) * prop;
                    VectorClass dfval = cof*lhval;
                    vc_val0[x] = lhval;
                    vc_val1[x] = dfval;
                    if (!NNIDFONLY) vc_val2[x] = cof*dfval;
                }
                vc_val0 += loop_size;
                vc_val1 += loop_size;
                vc_val2 += loop_size;
            }
        } else {
            size_t addr = 0;
            for (size_t cm = 0; cm < ncat_mix; cm++) {
                size_t m = cm/denom;
                size_t c = cm%ncat;
                double len = dad_branch->getLength(c);
                double rate = site_rate->getRate(c);
                double prop = site_rate->getProp(c) * model->getMixtureWeight(m);
                const double *eval_ptr = eval + mix_addr_nstates_malign[cm];
                for (size_t x = 0; x < nstates; x++) {
                    double cof = eval_ptr[x] * rate;
                    double lhval = exp(cof*len) * prop;
                    double dfval = cof*lhval;
                    val0[addr+x] = lhval;
                    val1[addr+x] = dfval;
                    if (!NNIDFONLY) val2[addr+x] = cof*dfval;
                }
                addr += nstates;
            }
        }
    }

    VectorClass *all_dfvec = nullptr;
    VectorClass *all_ddfvec = nullptr;
    size_t nmixlen = getNMixlen(), nmixlen2 = nmixlen*nmixlen;
    if (isMixlen()) {
        ASSERT(nmixlen == ncat);
        all_dfvec = (VectorClass*)buffer_partial_lh_ptr;
        all_ddfvec = all_dfvec + nmixlen;
        buffer_partial_lh_ptr += nmixlen*(nmixlen+1)*VectorClass::size();
        for (size_t i = 0; i < nmixlen; i++) all_dfvec[i] = 0.0;
        for (size_t i = 0; i < nmixlen2; i++) all_ddfvec[i] = 0.0;
    }

    double all_lh(0.0), all_df(0.0), all_ddf(0.0), all_prob_const(0.0), all_df_const(0.0), all_ddf_const(0.0);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(num_threads) reduction(+:all_lh,all_df,all_ddf,all_prob_const,all_df_const,all_ddf_const)
#endif
    for (int packet_id = 0; packet_id < num_packets; packet_id++) {
        size_t ptn_lower = limits[packet_id];
        size_t ptn_upper = limits[packet_id+1];

        DerSplitNs::g_der_der_calls.fetch_add(1, std::memory_order_relaxed);
        DerSplitNs::g_der_der_patterns.fetch_add(1, std::memory_order_relaxed); // one packet processed
        static const bool _dtim = [](){ const char*v=getenv("IQTREE_DERV_TIM"); return v&&v[0]=='1'; }();
        const auto _t_fill_start = _dtim ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        const bool _did_fill = !theta_computed;
        if (!theta_computed) {
#ifdef KERNEL_FIX_STATES
            computeLikelihoodBufferSIMD<VectorClass, SAFE_NUMERIC, nstates, FMA, SITE_MODEL>(dad_branch, dad, ptn_lower, ptn_upper, packet_id);
#else
            computeLikelihoodBufferGenericSIMD<VectorClass, SAFE_NUMERIC, FMA, SITE_MODEL>(dad_branch, dad, ptn_lower, ptn_upper, packet_id);
#endif
        }
        const auto _t_fill_end = _dtim ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

        if (isMixlen()) {
            // mixed branch length model
            VectorClass lh_ptn;
            VectorClass *df_ptn = ((VectorClass*)buffer_partial_lh_ptr) + (nmixlen+3)*nmixlen * packet_id; //PROBLEM
            VectorClass *ddf_ptn = df_ptn+nmixlen;

            VectorClass my_lh(0.0);
            VectorClass *my_df = df_ptn + nmixlen*2;
            VectorClass *my_ddf = df_ptn + nmixlen*3;
            for (size_t i = 0; i < nmixlen; i++) my_df[i] = 0.0;
            for (size_t i = 0; i < nmixlen2; i++) my_ddf[i] = 0.0;

            for (size_t ptn = ptn_lower; ptn < ptn_upper; ptn+=VectorClass::size()) {
                lh_ptn = 0.0;
                for (size_t i = 0; i < nmixlen; i++) {
                    df_ptn[i] = ddf_ptn[i] = 0.0;
                }
                VectorClass *theta = (VectorClass*)(theta_all + (ptn*block));
                if (SITE_MODEL) {
                    const VectorClass* eval_ptr = (VectorClass*) &eval[ptn*nstates];
                    for (size_t i = 0; i < nmixlen; i++) {
                        double len = dad_branch->getLength(i);
                        VectorClass lh_cat(0.0), df_cat(0.0), ddf_cat(0.0);
                        for (size_t x = 0; x < nstates; x++) {
                            VectorClass cof = eval_ptr[x] * cat_rate[i];
                            VectorClass lh = exp(cof*len)*theta[x];
                            VectorClass df = cof*lh;
                            lh_cat += lh;
                            df_cat += df;
                            ddf_cat = mul_add(cof, df, ddf_cat);
                        }
                        lh_ptn = mul_add(cat_prop[i], lh_cat, lh_ptn);
                        df_ptn[i] = mul_add(cat_prop[i], df_cat, df_ptn[i]);
                        ddf_ptn[i] = mul_add(cat_prop[i], ddf_cat, ddf_ptn[i]);
                        theta += nstates;
                    }
                } else {
                    double *val0_ptr = val0;
                    double *val1_ptr = val1;
                    double *val2_ptr = val2;
                    for (size_t cm = 0; cm < ncat_mix; cm++) {
                        size_t i = cat_id[cm];
#ifdef KERNEL_FIX_STATES
                        dotProductTriple<VectorClass, double, nstates, FMA, true>(val0_ptr, val1_ptr, val2_ptr, theta, lh_ptn, df_ptn[i], ddf_ptn[i], nstates);
#else
                        dotProductTriple<VectorClass, double, FMA, true>(val0_ptr, val1_ptr, val2_ptr, theta, lh_ptn, df_ptn[i], ddf_ptn[i], nstates, nstates);
#endif
                        val0_ptr += nstates;
                        val1_ptr += nstates;
                        val2_ptr += nstates;
                        theta += nstates;
                    }
                }
                lh_ptn = abs(lh_ptn) + VectorClass().load_a(&ptn_invar[ptn]);
                if (ptn < orig_nptn) {
                    VectorClass freq;
                    freq.load_a(&ptn_freq[ptn]);
                    VectorClass inv_lh_ptn = 1.0 / lh_ptn;
                    // compute gradient (my_df)
                    for (size_t i = 0; i < nmixlen; i++) {
                        df_ptn[i] *= inv_lh_ptn;
                        my_df[i] = mul_add(df_ptn[i], freq, my_df[i]);
                    }
                    // compute hessian matrix (my_ddf)
                    for (size_t i = 0; i < nmixlen; i++) {
                        ddf_ptn[i] *= inv_lh_ptn;
                        my_ddf[i*nmixlen+i] += nmul_add(df_ptn[i], df_ptn[i], ddf_ptn[i]) * freq;
                        for (size_t j = 0; j < nmixlen; j++) {
                            if (j != i) {
                                my_ddf[i*nmixlen+j] -= df_ptn[i]*df_ptn[j]*freq;
                            }
                        }
                    }
                    // compute log-likelihood (my_lh)
                    lh_ptn = log(lh_ptn) + VectorClass().load_a(&buffer_scale_all[ptn]);
                    my_lh = mul_add(lh_ptn, freq, my_lh);
                } else {
                    ASSERT(0 && "TODO +ASC not supported");
                }
            } // FOR ptn
            all_lh += horizontal_add(my_lh); //handled by reduction clause
#ifdef _OPENMP
#pragma omp critical
#endif
            {
                for (size_t i = 0; i < nmixlen; i++)
                    all_dfvec[i] += my_df[i];
                for (size_t i = 0; i < nmixlen2; i++)
                    all_ddfvec[i] += my_ddf[i];
            }
        } else {
            // normal joint branch length model
            VectorClass my_df(0.0), my_ddf(0.0), vc_prob_const(0.0), vc_df_const(0.0), vc_ddf_const(0.0);

            VectorClass lh_ptn, df_ptn, ddf_ptn;

            for (size_t ptn = ptn_lower; ptn < ptn_upper; ptn+=VectorClass::size()) {
                lh_ptn = df_ptn = ddf_ptn = 0.0;
                VectorClass *theta = (VectorClass*)(theta_all + (ptn*block));
                if (SITE_MODEL) {
                    const VectorClass* eval_ptr = (VectorClass*) &eval[ptn*nstates];
                    for (size_t c = 0; c < ncat; c++) {
                        double len = dad_branch->length;
                        VectorClass lh_cat(0.0), df_cat(0.0), ddf_cat(0.0);
                        for (size_t x = 0; x < nstates; x++) {
                            VectorClass cof = eval_ptr[x] * cat_rate[c];
                            VectorClass lh = exp(cof*len)*theta[x];
                            VectorClass df = cof*lh;
                            lh_cat += lh;
                            df_cat += df;
                            ddf_cat = mul_add(cof, df, ddf_cat);
                        }
                        lh_ptn = mul_add(cat_prop[c], lh_cat, lh_ptn);
                        df_ptn = mul_add(cat_prop[c], df_cat, df_ptn);
                        ddf_ptn = mul_add(cat_prop[c], ddf_cat, ddf_ptn);
                        theta += nstates;
                    }
                } else if (NNIDFONLY) {
                    // [NNIDFONLY] Newton only consumes df (gradient). Skip the 3rd
                    // dot product (ddf/hessian) and all ddf post-processing.
#ifdef KERNEL_FIX_STATES
                    dotProductLhDf<VectorClass, double, nstates, FMA, false>(val0, val1, theta, lh_ptn, df_ptn, block);
#else
                    dotProductLhDf<VectorClass, double, FMA, false>(val0, val1, theta, lh_ptn, df_ptn, block, nstates);
#endif
                } else {
#ifdef KERNEL_FIX_STATES
                    dotProductTriple<VectorClass, double, nstates, FMA, false>(val0, val1, val2, theta, lh_ptn, df_ptn, ddf_ptn, block);
#else
                    dotProductTriple<VectorClass, double, FMA, false>(val0, val1, val2, theta, lh_ptn, df_ptn, ddf_ptn, block, nstates);
#endif
                }
                lh_ptn = abs(lh_ptn) + VectorClass().load_a(&ptn_invar[ptn]);
                if (NNIDFONLY) {
                    // df-only path: no ddf, no G_matrix store
                    if (ptn < orig_nptn) {
                        VectorClass freq;
                        freq.load_a(&ptn_freq[ptn]);
                        VectorClass inv_lh_ptn = 1.0 / lh_ptn;
                        df_ptn *= inv_lh_ptn;
                        my_df = mul_add(df_ptn, freq, my_df);
                    } else {
                        if (ptn+VectorClass::size() > nptn) {
                            lh_ptn.cutoff(nptn-ptn);
                            df_ptn.cutoff(nptn-ptn);
                        }
                        if (horizontal_or(VectorClass().load_a(&buffer_scale_all[ptn]) != 0.0)) {
                            double *lh_ptn_dbl = (double*)&lh_ptn;
                            double *df_ptn_dbl = (double*)&df_ptn;
                            for (size_t v = 0; v < VectorClass::size(); v++) {
                                if (buffer_scale_all[ptn+v] != 0.0) {
                                    lh_ptn_dbl[v] *= SCALING_THRESHOLD;
                                    df_ptn_dbl[v] *= SCALING_THRESHOLD;
                                }
                            }
                        }
                        if (ASC_Holder) {
                            lh_ptn.store_a(&_pattern_lh[ptn]);
                            df_ptn.store_a(&const_df[ptn-max_orig_nptn]);
                        } else {
                            vc_prob_const += lh_ptn;
                            vc_df_const   += df_ptn;
                        }
                    }
                } else if (ptn < orig_nptn) {
                    VectorClass freq;
                    freq.load_a(&ptn_freq[ptn]);
                    VectorClass inv_lh_ptn = 1.0 / lh_ptn;
                    // compute first derivative (my_df)
                    df_ptn *= inv_lh_ptn;
                    my_df = mul_add(df_ptn, freq, my_df);
                    // compute second derivative (my_ddf)
                    ddf_ptn *= inv_lh_ptn;
                    my_ddf += nmul_add(df_ptn, df_ptn, ddf_ptn) * freq;
                    // TODO: need to do further optimization with store_a in vector class
                    df_ptn.store_a(&G_matrix[g_index + ptn]);
                } else {
                    // ascertainment bias correction
                    if (ptn+VectorClass::size() > nptn) {
                        // cutoff the last entries if going beyond
                        lh_ptn.cutoff(nptn-ptn);
                        df_ptn.cutoff(nptn-ptn);
                        ddf_ptn.cutoff(nptn-ptn);
                    }
                    if (horizontal_or(VectorClass().load_a(&buffer_scale_all[ptn]) != 0.0)) {
                        // some entries are rescaled
                        double *lh_ptn_dbl = (double*)&lh_ptn;
                        double *df_ptn_dbl = (double*)&df_ptn;
                        double *ddf_ptn_dbl = (double*)&ddf_ptn;
                        for (size_t v = 0; v < VectorClass::size(); v++) {
                            if (buffer_scale_all[ptn+v] != 0.0) {
                                lh_ptn_dbl[v] *= SCALING_THRESHOLD;
                                df_ptn_dbl[v] *= SCALING_THRESHOLD;
                                ddf_ptn_dbl[v] *= SCALING_THRESHOLD;
                            }
                        }
                    }
                    if (ASC_Holder) {
                        lh_ptn.store_a(&_pattern_lh[ptn]);
                        df_ptn.store_a(&const_df[ptn-max_orig_nptn]);
                        ddf_ptn.store_a(&const_ddf[ptn-max_orig_nptn]);
                    } else {
                        vc_prob_const += lh_ptn;
                        vc_df_const   += df_ptn;
                        vc_ddf_const  += ddf_ptn;
                    }
                }
            } // FOR ptn
            {
                //These adds don't need to be in a critical section, as the
                //shared variables are all mentioned in the reduction clause
                //Note that, since those variables are now double, the
                //horizontal_add operations need to be done here.
                if (_dtim) {
                    const auto _t_acc_end = std::chrono::steady_clock::now();
                    DerSplitNs::g_der_acc_calls.fetch_add(1, std::memory_order_relaxed);
                    DerSplitNs::g_der_acc_ns.fetch_add(std::chrono::duration_cast<std::chrono::nanoseconds>(_t_acc_end-_t_fill_end).count(), std::memory_order_relaxed);
                    if (_did_fill) {
                        DerSplitNs::g_der_fill_calls.fetch_add(1, std::memory_order_relaxed);
                        DerSplitNs::g_der_fill_ns.fetch_add(std::chrono::duration_cast<std::chrono::nanoseconds>(_t_fill_end-_t_fill_start).count(), std::memory_order_relaxed);
                    }
                }
                all_df  += horizontal_add(my_df);
                if (!NNIDFONLY) all_ddf += horizontal_add(my_ddf);
                if (ASC_Lewis) {
                    all_prob_const += horizontal_add(vc_prob_const);
                    all_df_const   += horizontal_add(vc_df_const);
                    if (!NNIDFONLY) all_ddf_const  += horizontal_add(vc_ddf_const);
                }
            }

        } // else isMixlen()
    } // FOR packet
    gradient_vector[branch_id] = all_df;
    // [NNIDFONLY] hessian never consumed by Newton; leave prior value untouched.
    if (!NNIDFONLY) hessian_diagonal[branch_id] = all_ddf;

    // mark buffer as computed
    theta_computed = true;
    // [RFX15-THETA-STAMP 2026-12-07] record which branch owns this theta row
    if (node_branch && current_it_back) { theta_node = (int)node_branch->id; theta_dad = (int)current_it_back->node->id; }
    else { theta_node = -1; theta_dad = -1; }

    if (isMixlen()) {
        // mixed branch length model
        for (size_t i = 0; i < nmixlen; i++) {
            df[i] = horizontal_add(all_dfvec[i]);
            ASSERT(std::isfinite(df[i]) && "Numerical underflow for lh-derivative");
        }
        for (size_t i = 0; i < nmixlen2; i++) {
            ddf[i] = horizontal_add(all_ddfvec[i]);
        }
        // NOTE: last entry of df now store log-likelihood!
        df[nmixlen] = all_lh;
        return;
    }
    // normal joint branch length model
    *df  = all_df;
    *ddf = all_ddf;
    // [UFDBG3] per-call derv stat (cheap: O(1)). Fires on EVERY derv call when
    // IQTREE_GPU_DERSTAT=1. Reports whether a per-pattern lh hit 0 and the
    // magnitude/finiteness of the returned df/ddf. Lets us watch dhmin across
    // Newton iterations without touching the parallel kernel.
    if (getenv("IQTREE_GPU_DERSTAT")) {
        static std::atomic<long> ds_calls{0};
        const long dc = ++ds_calls;
        // Recompute min |val0·theta| (dhmin) over patterns: O(nptn), run every call —
        // bounded (the derv itself is O(nptn), so this is ~2x derv cost; acceptable
        // for a one-shot diagnostic on the model-estimation phase).
        double dhmin=1e300; if (val0) {
            const size_t blk2 = ncat*(model->getNMixtures());
            for (size_t p=0;p<orig_nptn;p++){ double ld=0; const double*th=theta_all+(size_t)p*blk2; for(size_t j=0;j<blk2;j++) ld+=val0[j]*th[j]; double lh=fabs(ld)+(ptn_invar?ptn_invar[p]:0.0); if(lh<dhmin) dhmin=lh; }
        }
        fprintf(stderr, "[DERSTAT %ld] branch_id=%d blen=%.6g df=%.6g ddf=%.6g fin_df=%d fin_ddf=%d dhmin=%.3e\n",
                dc,branch_id,dad_branch->length,*df,*ddf,(int)std::isfinite(*df),(int)std::isfinite(*ddf),dhmin);
    }
    if (!std::isfinite(*df)) {
        getModel()->writeInfo(cout);
        getRate()->writeInfo(cout);
    }
    if (!SAFE_NUMERIC && !std::isfinite(*df)) {
        // [UFDBG2] Cheap, crash-only: pin down WHICH per-pattern quantity breaks df.
        // Reproduces the dotProductTriple reduction in scalar double (single-threaded,
        // no OpenMP) so it is deterministic, then scans patterns for the first whose
        // 1/lh_ptn or scaled df is non-finite. Fires ONLY on the crash path.
        if (getenv("IQTREE_GPU_UNDERFLOW2")) {
            static std::atomic<long> uf2_calls{0};
            const long c2 = ++uf2_calls;
            const size_t ns2 = aln->num_states;
            const size_t blk2 = ncat * (model->getNMixtures());
            const double blen2 = dad_branch->length;
            long bad_inv = 0, bad_df = 0, zero_lh = 0;
            double min_lh_dot = 0.0, max_lh_dot = 0.0;
            long first_bad_ptn = -1; double first_lh_dot=0, first_invar=0, first_inv=0, first_dfp=0, first_f=0;
            double first_v0=0,first_v1=0,first_th=0,first_bsc=0;
            double sum_v0=0,max_v0=0,sum_th=0,max_th=0;
            // Full scan of theta_all: true min/max/nonzero/nonfinite.
            double thmin=1e300, thmax=-1e300; long thnz=0, thinf=0; double thsum=0.0;
            { const size_t SZ2=(size_t)orig_nptn*blk2; for (size_t i=0;i<SZ2;i++){ double t=theta_all[i]; if(!std::isfinite(t)){thinf++;continue;} if(t!=0.0){thnz++;thsum+=t;} thmin=std::min(thmin,t);thmax=std::max(thmax,t);} }
            fprintf(stderr, "[UFDBG2full] branch_id=%d theta_all FULL: min=%.3e max=%.3e nz=%ld/%zu inf=%ld sum=%.3e tc=%d\n",
                    branch_id,thmin,thmax,thnz,(size_t)orig_nptn*blk2,thinf,thsum,(int)theta_computed);
            for (size_t p = 0; p < orig_nptn && first_bad_ptn<0; p++) {
                double lh_dot=0, df_dot=0;
                const double* v0 = val0; const double* v1 = val1; const double* th = theta_all + (size_t)p*blk2;
                for (size_t j=0;j<blk2;j++){ lh_dot += v0[j]*th[j]; df_dot += v1[j]*th[j]; }
                double invar = ptn_invar ? ptn_invar[p] : 0.0;
                double lh = fabs(lh_dot)+invar;
                if (lh < min_lh_dot||p==0) min_lh_dot=lh; if (lh>max_lh_dot) max_lh_dot=lh;
                sum_v0 += v0[0]; if(fabs(v0[0])>max_v0) max_v0=fabs(v0[0]);
                sum_th += th[0]; if(fabs(th[0])>max_th) max_th=fabs(th[0]);
                if (lh<=0.0){ zero_lh++; }
                double inv = (lh>0.0)? (1.0/lh) : 0.0;
                double dfp = (lh>0.0)? (df_dot*inv) : 0.0;
                double freq = ptn_freq ? ptn_freq[p] : 1.0;
                double mydf = dfp*freq;
                if (!std::isfinite(inv)){ bad_inv++; if(first_bad_ptn<0){first_bad_ptn=p;first_lh_dot=lh_dot;first_invar=invar;first_inv=inv;first_dfp=dfp;first_f=freq;first_v0=v0[0];first_v1=v1[0];first_th=th[0];first_bsc=buffer_scale_all?buffer_scale_all[p]:0.0;} }
                else if (!std::isfinite(mydf)){ bad_df++; if(first_bad_ptn<0){first_bad_ptn=p;first_lh_dot=lh_dot;first_invar=invar;first_inv=inv;first_dfp=dfp;first_f=freq;first_v0=v0[0];first_v1=v1[0];first_th=th[0];first_bsc=buffer_scale_all?buffer_scale_all[p]:0.0;} }
                else { /* finite */ }
            }
            fprintf(stderr, "[UFDBG2 %ld] call=%ld branch_id=%d blen=%.6g blk2=%zu ns2=%zu nptn=%zu df=%.6g\n",
                    c2,c2,branch_id,blen2,blk2,ns2,orig_nptn,*df);
            fprintf(stderr, "[UFDBG2 %ld] zero_lh=%ld bad_inv=%ld bad_df=%ld min_lh=%.6e max_lh=%.6e\n",
                    c2,zero_lh,bad_inv,bad_df,min_lh_dot,max_lh_dot);
            if (first_bad_ptn>=0)
              fprintf(stderr, "[UFDBG2 %ld] FIRSTBAD ptn=%ld lh_dot=%.6e invar=%.6e inv=%.6e dfp=%.6e freq=%.6e | v0[0]=%.6e v1[0]=%.6e th[0]=%.6e bsc=%.6e\n",
                    c2,(long)first_bad_ptn,first_lh_dot,first_invar,first_inv,first_dfp,first_f,first_v0,first_v1,first_th,first_bsc);
            else
              fprintf(stderr, "[UFDBG2 %ld] NO per-pattern bad found (all finite); aggregate overflow? sum_v0[0-lane]=%.6e max_v0[0-lane]=%.6e max_th[0-lane]=%.6e\n",
                    c2,sum_v0,max_v0,max_th);
            if (getenv("IQTREE_GPU_TRAP")) { fprintf(stderr, "[TRAP] df=%.6g ddf=%.6g\n", *df, *ddf); __builtin_trap(); }
        }
        outError("Numerical underflow (lh-derivative). Run again with the safe likelihood kernel via `-safe` option");
    }
    if (ASC_Holder) {
        // Mark Holder's ascertainment bias correction for missing data
        double *const_lh = _pattern_lh + max_orig_nptn;
        size_t step_unobserved_ptns = model_factory->unobserved_ptns.size() / nstates;
        double *const_lh_next = const_lh + step_unobserved_ptns;
        double *const_df_next = const_df + step_unobserved_ptns;
        double *const_ddf_next = const_ddf + step_unobserved_ptns;
        for (int step = 1; step < nstates; step++) {
            for (size_t ptn = 0; ptn < orig_nptn; ptn+=VectorClass::size()) {
                (VectorClass().load_a(&const_lh[ptn]) + VectorClass().load_a(&const_lh_next[ptn])).store_a(&const_lh[ptn]);
                (VectorClass().load_a(&const_df[ptn]) + VectorClass().load_a(&const_df_next[ptn])).store_a(&const_df[ptn]);
                (VectorClass().load_a(&const_ddf[ptn]) + VectorClass().load_a(&const_ddf_next[ptn])).store_a(&const_ddf[ptn]);
            }
            const_lh_next += step_unobserved_ptns;
            const_df_next += step_unobserved_ptns;
            const_ddf_next += step_unobserved_ptns;
        }
        // cutoff the last entries if going beyond
        for (size_t ptn = orig_nptn; ptn < max_orig_nptn; ptn++) {
            const_lh[ptn] = 0.0;
            const_df[ptn] = 0.0;
            const_ddf[ptn] = 0.0;
        }
        VectorClass sum_df = 0.0, sum_ddf = 0.0;
        for (size_t ptn = 0; ptn < orig_nptn; ptn+=VectorClass::size()) {
            VectorClass prob_const, df_const, ddf_const;
            prob_const.load_a(&const_lh[ptn]);
            df_const.load_a(&const_df[ptn]);
            ddf_const.load_a(&const_ddf[ptn]);
            prob_const = 1.0 - prob_const;
            VectorClass df_frac = df_const / prob_const;
            VectorClass ddf_frac = ddf_const / prob_const;
            sum_df  += VectorClass().load_a(&ptn_freq[ptn]) * df_frac;
            sum_ddf += VectorClass().load_a(&ptn_freq[ptn]) * (ddf_frac + df_frac*df_frac);
        }
        *df  += horizontal_add(sum_df);
        *ddf += horizontal_add(sum_ddf);
        aligned_free(const_ddf);
        aligned_free(const_df);
    } else if (ASC_Lewis) {
        // ascertainment bias correction
        all_prob_const = 1.0 - all_prob_const;
        double df_frac = all_df_const / all_prob_const;
        double ddf_frac = all_ddf_const / all_prob_const;
        size_t nsites = aln->getNSite();
        *df  += nsites * df_frac;
        *ddf += nsites *(ddf_frac + df_frac*df_frac);
    }
    if (!std::isfinite(*df)) {
        cout << "WARNING: Numerical underflow for lh-derivative" << endl;
        *df = *ddf = 0.0;
    }
}

/*******************************************************
 *
 * NEW! highly-vectorized log-likelihood function
 *
 ******************************************************/

#ifdef KERNEL_FIX_STATES
template <class VectorClass, const bool SAFE_NUMERIC, const int nstates, const bool FMA, const bool SITE_MODEL>
double PhyloTree::computeLikelihoodBranchSIMD(PhyloNeighbor *dad_branch, PhyloNode *dad, bool save_log_value)
#else
template <class VectorClass, const bool SAFE_NUMERIC, const bool FMA, const bool SITE_MODEL>
double PhyloTree::computeLikelihoodBranchGenericSIMD(PhyloNeighbor *dad_branch, PhyloNode *dad, bool save_log_value)
#endif
{
    // cout << "PhyloTree::computeLikelihoodBrachGenericSIMD enter" << endl << flush;
    PhyloNode *node = (PhyloNode*) dad_branch->node;
    if (getenv("IQTREE_KERNELMARK")) { static int _km=0; if(_km<14){_km++; fprintf(stderr,"[KERNELMARK] BranchGenericSIMD fire#%d node_isLeaf=%d dad_isLeaf=%d dad=%s\n", _km, (int)node->isLeaf(), (int)dad->isLeaf(), dad->name.c_str()); fflush(stderr);} }
    if (getenv("IQTREE_CUPCAT_LH")) { static std::atomic<int> _ent{0}; if (_ent.fetch_add(1)<6) { fprintf(stderr,"[CPULHCAT-ENTRY] node_leaf=%d dad_leaf=%d\n",(int)node->isLeaf(),(int)dad->isLeaf()); fflush(stderr); } }
    // [RFX15-CN182BR 2026-12-16] FIXED-STATES branch dump of node-182's
    // toward-root partial (dad_branch->partial_lh) for hot pattern, all
    // ncat_mix cats x nstates, one lane. S28 (20-state) uses THIS function,
    // not the Generic one.
    if (getenv("IQTREE_CN182BR")) { static std::atomic<int> _cn182trace{0}; if (_cn182trace.fetch_add(1) < 40) fprintf(stderr, "[CN182TRACE] branch node=%ld dad=%ld node_leaf=%d\n", (long)node->id, (long)dad->id, (int)node->isLeaf()); }
    if (getenv("IQTREE_CN182BR") && node->id == 243 && dad_branch->partial_lh) {
        static bool _cn182br_done = false;
        if (!_cn182br_done) {
            _cn182br_done = true;
            int _tp = getenv("IQTREE_CN182P") ? atoi(getenv("IQTREE_CN182P")) : 190;
            const size_t VSsz = VectorClass::size();
            const size_t _ns = aln->num_states;
            const size_t _nr = site_rate->getNRate();
            const size_t _nmx = (model_factory->fused_mix_rate) ? _nr : _nr*model->getNMixtures();
            const size_t _blk = _nmx * _ns;
            size_t _lane = (size_t)(_tp % VSsz);
            FILE* _nf = fopen("/tmp/cpu_n182cat.txt", "w");
            if (_nf) {
                fprintf(_nf, "# cpu node182 (branch) ptn=%d lane=%zu ncat_mix=%zu nstates=%zu\n",
                        _tp, _lane, (size_t)_nmx, (size_t)_ns);
                const double* _pp = dad_branch->partial_lh + (size_t)_tp * _blk;
                for (size_t _c = 0; _c < _nmx; _c++)
                    for (size_t _x = 0; _x < _ns; _x++)
                        fprintf(_nf, "%zu %zu %.17g\n", _c, _x,
                                _pp[(_c * _ns + _x) * VSsz + _lane]);
                fclose(_nf); fflush(nullptr);
                fprintf(stderr, "[RFX15-CN182BR] wrote /tmp/cpu_n182cat.txt ptn=%d node=%ld\n", _tp, (long)node->id);
            }
        }
    }
    PhyloNeighbor *node_branch = (PhyloNeighbor*) node->findNeighbor(dad);
    if (!central_partial_lh)
        initializeAllPartialLh();
    if (node->isLeaf()) {
    	PhyloNode *tmp_node = dad;
    	dad = node;
    	node = tmp_node;
    	PhyloNeighbor *tmp_nei = dad_branch;
    	dad_branch = node_branch;
    	node_branch = tmp_nei;
    }

#ifdef KERNEL_FIX_STATES
    computeTraversalInfo<VectorClass, nstates>(node, dad, false);
#else
    computeTraversalInfo<VectorClass>(node, dad, false);
#endif
    double tree_lh = 0.0;
#ifndef KERNEL_FIX_STATES
    size_t nstates = aln->num_states;
#endif
    size_t ncat = site_rate->getNRate();
    size_t ncat_mix = (model_factory->fused_mix_rate) ? ncat : ncat*model->getNMixtures();

    size_t block = ncat_mix * nstates;
    size_t tip_block = nstates * model->getNMixtures();
    size_t orig_nptn = aln->size();
    size_t max_orig_nptn = roundUpToMultiple(orig_nptn, VectorClass::size());
    size_t nptn = max_orig_nptn+model_factory->unobserved_ptns.size();
    size_t tip_mem_size = max_orig_nptn * nstates;
    ASCType ASC_type = model_factory->getASC();
    bool ASC_Holder = (ASC_type == ASC_VARIANT_MISSING || ASC_type == ASC_INFORMATIVE_MISSING);
    bool ASC_Lewis = (ASC_type == ASC_VARIANT || ASC_type == ASC_INFORMATIVE);

    // When "save_log_value" is false, any of the following four things cannot happen:
    // 1. (params->robust_phy_keep < 1.0)
    // 2. (params->robust_median)
    // 3. ASC_Holder
    // 4. ASC_Lewis
    if (!save_log_value) {
        ASSERT(!(params->robust_phy_keep < 1.0));
        ASSERT(!(params->robust_median));
        ASSERT(!ASC_Holder);
        ASSERT(!ASC_Lewis);
    }

    size_t mix_addr_nstates[ncat_mix], mix_addr[ncat_mix];
    size_t mix_addr_nstates_malign[ncat_mix], mix_addr_malign[ncat_mix];
    size_t denom = (model_factory->fused_mix_rate) ? 1 : ncat;
    double *eval = model->getEigenvalues();
    ASSERT(eval);

    double *val = nullptr;
    double *buffer_partial_lh_ptr = buffer_partial_lh;

    double cat_length[ncat];
    double cat_prop[ncat];
    if (SITE_MODEL) {
        for (size_t c = 0; c < ncat; c++) {
            cat_length[c] = site_rate->getRate(c) * dad_branch->getLength(c);
            cat_prop[c] = site_rate->getProp(c);
        }
    } else {
        val = buffer_partial_lh_ptr;
        buffer_partial_lh_ptr += get_safe_upper_limit(block);
        if (nstates % VectorClass::size() == 0) {
            // [RFX15-INPUTS 2026-12-03] Per-(c,x) val-build INPUTS for the
            // CUPCAT target pattern, mirroring the GPU [RFX15-INPUTS-HOST] probe
            // (same c, same x, same eval/len/rate/prop/mycat/m) so a 1:1 diff
            // isolates which INPUT differs between the CPU and GPU val builds.
            // Gated on IQTREE_CUPCAT_P + IQTREE_INITPTN; one-shot.
            {
                static bool _cinp_done = false;
                const char* _ci = getenv("IQTREE_CUPCAT_P");
                if (_ci && atoi(_ci) >= 0 && (getenv("IQTREE_INITPTN") != nullptr) && !_cinp_done) {
                    int _ptnT = atoi(_ci);
                    size_t _cT = (size_t)(_ptnT / (int)nstates);
                    int _xT = _ptnT % (int)nstates;
                    size_t _m   = _cT / denom;
                    size_t _mc  = _cT % ncat;
                    const double *ep = eval + _m * get_safe_upper_limit(nstates);
                    FILE* _cf = fopen("/tmp/cpu_valinputs.txt", "w");
                    if (_cf) {
                        fprintf(_cf, "# CPU host val-build inputs (reversible) ptn=%d c=%zu x=%d m=%zu mycat=%zu\n",
                                _ptnT, _cT, _xT, _m, _mc);
                        fprintf(_cf, "# CPU eval[m=0, x=0..19] safe_limit=%zu ncat_mix=%zu denom=%zu ncat=%zu\n",
                                (size_t)get_safe_upper_limit((int)nstates), (size_t)ncat_mix, (size_t)denom, (size_t)ncat);
                        for (int _x = 0; _x < (int)nstates; _x++)
                            fprintf(_cf, "# evalm0 x=%d eval[x]=%.17g\n", _x, eval[_x]);
                        for (int _x = 0; _x < (int)nstates; _x++)
                            fprintf(_cf, "# evalm46 x=%d eval[m*sl+x]=%.17g\n", _x, eval[_m * get_safe_upper_limit((int)nstates) + _x]);
                        fprintf(_cf, "# len=rate*dad_len  rate[mycat]=%.17g dad_len[mycat]=%.17g\n",
                                site_rate->getRate(_mc), dad_branch->getLength(_mc));
                        fprintf(_cf, "# prop=siteProp*mixW  siteProp[mycat]=%.17g mixW[m]=%.17g\n",
                                site_rate->getProp(_mc), model->getMixtureWeight(_m));
                        // [RFX15-LENRAW 2026-12-03] CRITICAL: dump the RAW
                        // dad_branch->getLength(0..ncat-1) + node/dad ids that the
                        // CPU val-build loop actually uses, so we can pin down
                        // WHICH edge the CPU scores (post-swap?) and compare 1:1
                        // with the GPU's _scored length.
                        fprintf(_cf, "# LENRAW node.id=%ld dad.id=%ld dad_isLeaf=%d ",
                                (long)node->id, (long)dad->id, (int)dad->isLeaf());
                        for (size_t _cat = 0; _cat < ncat; _cat++)
                            fprintf(_cf, "len[%zu]=%.6f ", _cat, dad_branch->getLength(_cat));
                        fprintf(_cf, "\n");
                        for (int _x = 0; _x < (int)nstates; _x++) {
                            double _len = site_rate->getRate(_mc) * dad_branch->getLength(_mc);
                            fprintf(_cf, "%d %.17g %.17g %.17g %.17g %.17g %.17g\n",
                                    _x, ep[_x],
                                    _len,
                                    site_rate->getRate(_mc),
                                    dad_branch->getLength(_mc),
                                    site_rate->getProp(_mc) * model->getMixtureWeight(_m),
                                    exp(ep[_x] * _len) * (site_rate->getProp(_mc) * model->getMixtureWeight(_m)));
                        }
                        fclose(_cf);
                    }
                    _cinp_done = true;
                }
            }
            size_t loop_size = nstates / VectorClass::size();
            for (size_t c = 0; c < ncat_mix; c++) {
                size_t mycat = c%ncat;
                size_t m = c/denom;
                mix_addr_nstates[c] = m*nstates;
                mix_addr_nstates_malign[c] = m * get_safe_upper_limit(nstates);
                mix_addr[c] = mix_addr_nstates[c]*nstates;
                mix_addr_malign[c] = mix_addr_nstates_malign[c]*nstates;
                const VectorClass *eval_ptr = (VectorClass*)(eval + mix_addr_nstates_malign[c]);
                double len = site_rate->getRate(mycat)*dad_branch->getLength(mycat);
                double prop = site_rate->getProp(mycat) * model->getMixtureWeight(m);
                VectorClass *this_val = (VectorClass*)(val + (c*nstates));
                for (size_t i = 0; i < loop_size; i++) {
                    this_val[i] = exp(eval_ptr[i]*len) * prop;
                }
                // [RFX15-CPUPVAL 2026-12-18] Dump CPU val for c=0 to compare with GPU
                if (getenv("IQTREE_CPU_ACC") && c == 0) {
                    static int _cvp = 0;
                    if (_cvp++ < 2)
                        fprintf(stderr, "[RFX15-CPUPVAL] c=0 len=%.6g prop=%.6g eval0=%.6g val[0..3]=%.6e,%.6e,%.6e,%.6e\n",
                                len, prop, ((double*)eval_ptr)[0],
                                ((double*)val)[0], ((double*)val)[1], ((double*)val)[2], ((double*)val)[3]);
                }
            }
        } else {
            for (size_t c = 0; c < ncat_mix; c++) {
                size_t mycat = c%ncat;
                size_t m = c/denom;
                mix_addr_nstates[c] = m*nstates;
                mix_addr_nstates_malign[c] = m * get_safe_upper_limit(nstates);
                mix_addr[c] = mix_addr_nstates[c]*nstates;
                mix_addr_malign[c] = mix_addr_nstates_malign[c]*nstates;
                const double *eval_ptr = eval + mix_addr_nstates_malign[c];
                double len = site_rate->getRate(mycat)*dad_branch->getLength(mycat);
                double prop = site_rate->getProp(mycat) * model->getMixtureWeight(m);
                double *this_val = val + (c*nstates);
                for (size_t i = 0; i < nstates; i++)
                    this_val[i] = exp(eval_ptr[i]*len) * prop;
            }
        }
    }

    double all_tree_lh(0.0);
    double all_prob_const(0.0);

    double* all_lh = new double[num_packets];
    memset(all_lh, 0, num_packets * sizeof(double));
    double* all_prob = nullptr;
    if (ASC_Lewis) {
        all_prob = new double[num_packets];
        memset(all_prob, 0, num_packets * sizeof(double));
    }

    vector<size_t> limits;
    computeBounds<VectorClass>(num_threads, num_packets, nptn, limits);

    if (dad->isLeaf()) {
        // cout << "PhyloTree::computeLikelihoodBrachGenericSIMD dad->isLeaf()" << endl << flush;
    	// special treatment for TIP-INTERNAL NODE case
//    	double *partial_lh_node = aligned_alloc<double>((aln->STATE_UNKNOWN+1)*block);
        double *partial_lh_node;
        if (SITE_MODEL)
            partial_lh_node = &tip_partial_lh[dad->id * tip_mem_size];
        else {
            partial_lh_node = buffer_partial_lh_ptr;
            buffer_partial_lh_ptr += get_safe_upper_limit((aln->STATE_UNKNOWN+1)*block);
        }

        if (!SITE_MODEL) {
//            IntVector states_dad = model->seq_states[dad->id];
//            states_dad.push_back(aln->STATE_UNKNOWN);
            // precompute information from one tip
            if (nstates % VectorClass::size() == 0) {
                // vectorized version
                for (int state = 0; state <= aln->STATE_UNKNOWN; state++) {
                    double *lh_node = partial_lh_node + state*block;
                    double *lh_tip = tip_partial_lh + state*tip_block;
                    double *vc_val_tmp = val;
                    for (size_t c = 0; c < ncat_mix; c++) {
                        double *this_lh_tip = lh_tip + mix_addr_nstates[c];
                        for (size_t i = 0; i < nstates; i+=VectorClass::size()) {
                            (VectorClass().load_a(&vc_val_tmp[i]) * VectorClass().load_a(&this_lh_tip[i])).store_a(&lh_node[i]);
                        }
                        lh_node += nstates;
                        vc_val_tmp += nstates;
                    }
                }
            } else {
                // non-vectorized version
                for (int state = 0; state <= aln->STATE_UNKNOWN; state++) {
                    double *lh_node = partial_lh_node +state*block;
                    double *val_tmp = val;
                    double *this_tip_partial_lh = tip_partial_lh + state*tip_block;
                    for (size_t c = 0; c < ncat_mix; c++) {
                        const double *lh_tip = this_tip_partial_lh + mix_addr_nstates[c];
                        for (size_t i = 0; i < nstates; i++) {
                              lh_node[i] = val_tmp[i] * lh_tip[i];
                        }
                        lh_node += nstates;
                        val_tmp += nstates;
                    }
                }
            }
        }
        
        auto stateRow = this->getConvertedSequenceByNumber(dad->id);
        auto unknown  = aln->STATE_UNKNOWN;
        // [RFX15-CPULEAFEC 2026-12-02] Dump CPU leaf echild (TOWARD_ROOT =
        // dad, the post-swap leaf) for c=0,67,71 matching the GPU echild_l
        // formula, to isolate leaf-echild GPU-vs-CPU. Gated by IQTREE_ECDUMP.
        if (getenv("IQTREE_ECDUMP") && !SITE_MODEL) {
            static std::atomic<int> _cleafec{0};
            if (_cleafec.exchange(1) == 0) {
                double *cevec = model->getEigenvectors();
                double *ceval = model->getEigenvalues();
                size_t csu = get_safe_upper_limit((int)nstates);
                // [RFX15-TNSDUMP 2026-12-12] Dump eigenvalues for c=0,67,71 (tns via model->getTotalNumSubst if available)
                FILE* _df = fopen("/tmp/cpu_leafechild.txt", "w");
                if (_df) {
                    fprintf(_df, "# TNS=unknown csu=%zu nstates=%zu denom=%zu\n",
                            csu, (size_t)nstates, (size_t)denom);
                    for (size_t cc = 0; cc < ncat_mix; cc++) {
                        if (cc != 0 && cc != 67 && cc != 71) continue;
                        size_t m = cc / denom;
                        double len_child = site_rate->getRate(cc%ncat) * dad_branch->getLength(cc%ncat);
                        const double *ev = ceval + m*csu;
                        const double *ee = cevec + m*csu*nstates;
                        fprintf(_df, "# CPULEAFEC node=%d leaf=%d c=%zu m=%zu len=%.17g tns=unknown\n",
                                (int)node->id, (int)dad->id, cc, m, len_child, (double)model->getEigenvalues()[0]);
                        for (size_t ii = 0; ii < nstates; ii++)
                            fprintf(_df, "EVAL %zu %zu %.17g\n", cc, ii, ev[ii]);
                        for (size_t xx = 0; xx < nstates; xx++)
                            for (size_t ii = 0; ii < nstates; ii++)
                                fprintf(_df, "%zu %zu %zu %.17g\n", cc, xx, ii,
                                        ee[xx*nstates+ii] * std::exp(ev[ii]*len_child));
                    }
                    fclose(_df);
                }
                if (iqtree_gpu_dbg()) {
                fprintf(stderr, "[RFX15-CPULEAFEC] wrote /tmp/cpu_leafechild.txt dad(id)=%d raw_len=%.10f\n", (int)dad->id, (double)dad_branch->getLength(0));
                }
                fflush(stderr);
            }
        }
    	// now do the real computation
        // cout << "num_packets = " << num_packets << endl;
        // cout << "num_threads = " << num_threads << endl;
        // cout << "nptn = " << nptn << endl;
#ifdef _OPENMP
#pragma omp parallel for  schedule(dynamic,1) num_threads(num_threads) // reduction(+:all_tree_lh,all_prob_const)
#endif
        for (int packet_id = 0; packet_id < num_packets; packet_id++) {
            // cout << "packet_id = " << packet_id << " ptn_lower = " << limits[packet_id] << " ptn_upper = " << limits[packet_id+1] << endl;
            VectorClass vc_tree_lh(0.0);
            VectorClass vc_prob_const(0.0);
            size_t ptn_lower = limits[packet_id];
            size_t ptn_upper = limits[packet_id+1];

            // reset memory for _pattern_lh_cat
            memset(_pattern_lh_cat + ptn_lower*ncat_mix, 0, sizeof(double)*(ptn_upper-ptn_lower)*ncat_mix);

            // first compute partial_lh
            for (vector<TraversalInfo>::iterator it = traversal_info.begin(); it != traversal_info.end(); it++) {
                computePartialLikelihood(*it, ptn_lower, ptn_upper, packet_id);
            }
            double *vec_tip = buffer_partial_lh_ptr + block*VectorClass::size() * packet_id;

            for (size_t ptn = ptn_lower; ptn < ptn_upper; ptn+=VectorClass::size()) {
                VectorClass lh_ptn(0.0);
                VectorClass *lh_cat = (VectorClass*)(_pattern_lh_cat + (ptn*ncat_mix));
                VectorClass *partial_lh_dad = (VectorClass*)(dad_branch->partial_lh + (ptn*block));
                VectorClass *lh_node = SITE_MODEL ? (VectorClass*)&partial_lh_node[ptn*nstates] : (VectorClass*)vec_tip;

                if (SITE_MODEL) {
                    // site-specific model
                    VectorClass* eval_ptr = (VectorClass*) &eval[ptn*nstates];
                    for (size_t c = 0; c < ncat; c++) {
    #ifdef KERNEL_FIX_STATES
                        dotProductExp<VectorClass, double, nstates, FMA>(eval_ptr, lh_node, partial_lh_dad, cat_length[c], lh_cat[c]);
    #else
                        dotProductExp<VectorClass, double, FMA>(eval_ptr, lh_node, partial_lh_dad, cat_length[c], lh_cat[c], nstates);
    #endif
                        if (SAFE_NUMERIC) {
                            lh_cat[c] *= cat_prop[c];
                        }
                        else {
                            lh_ptn += (lh_cat[c] *= cat_prop[c]);
                        }
                        partial_lh_dad += nstates;
                    }
                } else { // normal model
                    //load tip vector
                    for (size_t i = 0; i < VectorClass::size(); i++) {
                        int state;
                        if (ptn+i < orig_nptn) {
                            if (stateRow!=nullptr) {
                                state =  stateRow[ptn+i];
                            } else {
                                state = (aln->at(ptn+i))[dad->id];
                            }
                        } else if (ptn+i < max_orig_nptn) {
                            state = unknown;
                        } else if (ptn+i < nptn) {
                            state = model_factory->unobserved_ptns[ptn+i-max_orig_nptn][dad->id];
                        } else {
                            state = aln->STATE_UNKNOWN;
                        }
                        const double *lh_tip = partial_lh_node + block*state;
                        double *this_vec_tip = vec_tip+i;
                        for (size_t c = 0; c < block; c++) {
                            *this_vec_tip = lh_tip[c];
                            this_vec_tip += VectorClass::size();
                        }
                    }
                    // [RFX15-ACC-CPU 2026-12-18] Dump the CPU's partial_lh_dad[0]
                    // (ptn 0, c=0, x=0) to compare against the GPU's [RFX15-ACC] pint.
                    if (getenv("IQTREE_CPU_ACC") && ptn == 0) {
                        static std::atomic<int> _acc_cpu{0};
                        if (_acc_cpu.fetch_add(1) < 3)
                            fprintf(stderr, "[RFX15-ACC-CPU] ptn=0 partial_lh_dad[0]=%.17e\n",
                                    partial_lh_dad[0]);
                    }
                    // compute likelihood per category
                    for (size_t c = 0; c < ncat_mix; c++) {
    #ifdef KERNEL_FIX_STATES
                        dotProductVec<VectorClass, VectorClass, nstates, FMA>(lh_node, partial_lh_dad, lh_cat[c]);
    #else
                        dotProductVec<VectorClass, VectorClass, FMA>(lh_node, partial_lh_dad, lh_cat[c], nstates);
    #endif
                        if (!SAFE_NUMERIC)
                            lh_ptn += lh_cat[c];
                        lh_node += nstates;
                        partial_lh_dad += nstates;
                    }
                } // if SITE_MODEL

                // [RFX15-CPUDIFF 2026-12-19] One-shot write of the in-memory per-node
                // per-category magnitudes to /tmp/cpu_pcmag.txt at the ROOT reduce.
                // The static arrays _cd_mag/_cd_scale/_cd_seen were populated by the
                // per-node probe in computePartialLikelihood above.
                if (getenv("IQTREE_CPUDIFF") && atoi(getenv("IQTREE_CPUDIFF")) > 0
                    && save_log_value) {
                    static std::atomic<int> _red_once{0};
                    if (_red_once.fetch_add(1) < 4)
                        fprintf(stderr, "[CPUDIFF-REDUCE] reduce fired save_log_value ncat_mix=%zu ncat=%zu node=%d\n",
                                (size_t)ncat_mix, (size_t)ncat, (int)node->id);
                    // [RFX15-CPUDIFF] env-gated fast-exit: once the first full
                    // save_log_value likelihood has filled every internal node's
                    // partials, flush the probe data and exit immediately, skipping
                    // the expensive model-parameter MLE that follows.  Gated on
                    // IQTREE_CPUDIFF_EXIT=1; bit-inert (never called) otherwise.
                    // Exit on the Nth save_log_value reduce (default 2): the first
                    // reduce is the initial evaluate (node=root, fill already done for
                    // that one pass); the 2nd is during the model MLE where a FULL
                    // re-fill of every internal node has just run, so CUPLAC has
                    // written all nodes to /tmp/cpu_lac.txt by then.
                    {
                        static std::atomic<int> _cd_red_count{0};
                        int _rc = _cd_red_count.fetch_add(1) + 1;
                        int _want = atoi(getenv("IQTREE_CPUDIFF_EXITN") ? getenv("IQTREE_CPUDIFF_EXITN") : "2");
                        if (_rc < _want) { /* keep running */ }
                    }
                    if (getenv("IQTREE_CPUDIFF_EXIT") && atoi(getenv("IQTREE_CPUDIFF_EXIT")) > 0) {
                        static std::atomic<int> _cd_exit_cnt{0};
                        int _ec = _cd_exit_cnt.fetch_add(1) + 1;
                        int _want = atoi(getenv("IQTREE_CPUDIFF_EXITN") ? getenv("IQTREE_CPUDIFF_EXITN") : "2");
                        if (_ec < _want) { } else {
                        static std::atomic<bool> _cd_exit_done{false};
                        if (!_cd_exit_done.exchange(true, std::memory_order_acq_rel)) {
                            FILE* _fx = fopen("/tmp/cpu_pcmag.txt", "w");
                            if (_fx) {
                                int _tx = atoi(getenv("IQTREE_PNODEP_P") ? getenv("IQTREE_PNODEP_P") : "38");
                                fprintf(_fx, "# cpu pcmag ptn=%d ncat_mix=%zu (per-node per-cat |px| max, TRUE domain)\n",
                                        _tx, (size_t)ncat_mix);
                                std::lock_guard<std::mutex> _lx(rfx_cdiffglobals::_cd_mtx);
                                for (int _nid : rfx_cdiffglobals::_cd_seen) {
                                    int _ni = _nid % 512;
                                    fprintf(_fx, "NODE %d scale_byte=%d\n", _nid, rfx_cdiffglobals::_cd_scale[_ni]);
                                    for (int _c = 0; _c < (int)ncat_mix && _c < 240; _c++)
                                        fprintf(_fx, "  %d %.17g\n", _c, rfx_cdiffglobals::_cd_mag[_ni][_c]);
                                }
                                fclose(_fx);
                            }
                            fprintf(stderr, "[CPUDIFF-EXIT] flushed /tmp/cpu_pcmag.txt (%zu nodes) exiting\n", rfx_cdiffglobals::_cd_seen.size());
                            fflush(stderr);
                            _exit(0);
                        }
                        } // end if (_ec >= _want)
                    }
                    using namespace rfx_cdiffglobals;
                    if (!_cd_flushed.load(std::memory_order_relaxed)) {
                        if (_cd_flushed.exchange(true, std::memory_order_acq_rel)) {
                            // already flushed by another thread
                        } else {
                            FILE* _cf = fopen("/tmp/cpu_pcmag.txt", "w");
                            if (_cf) {
                                int _tgt2 = atoi(getenv("IQTREE_PNODEP_P") ? getenv("IQTREE_PNODEP_P") : "38");
                                fprintf(_cf, "# cpu pcmag ptn=%d ncat_mix=%zu (per-node per-cat |px| max, TRUE domain)\n",
                                        _tgt2, (size_t)ncat_mix);
                                std::lock_guard<std::mutex> _lk(_cd_mtx);
                                for (int _nid : _cd_seen) {
                                    int _ni = _nid % 512;
                                    fprintf(_cf, "NODE %d scale_byte=%d\n", _nid, _cd_scale[_ni]);
                                    for (int _c = 0; _c < (int)ncat_mix && _c < 240; _c++)
                                        fprintf(_cf, "  %d %.17g\n", _c, _cd_mag[_ni][_c]);
                                }
                                fclose(_cf);
                                fprintf(stderr, "[CPUDIFF] wrote /tmp/cpu_pcmag.txt (%zu nodes)\n", _cd_seen.size());
                            }
                        }
                    }
                }
                // [RFX15-CPULHCAT 2026-12-09] TIP-INTERNAL branch: dump the CPU's
                // descaled per-category lh_cat[c] (post-fill partials -- the EXACT
                // quantity the GPU reduce's g_cupcat_cat holds) for the target
                // pattern, 1:1 against /tmp/gpu_cupcat_cat_N.txt.  Gated on
                // IQTREE_CUPCAT_LH (>=1) + IQTREE_CUPCAT_P (target ptn).
                {
                    const char* _clh = getenv("IQTREE_CUPCAT_LH");
                    if (_clh && atoi(_clh) > 0) {
                        int _tgt = atoi(getenv("IQTREE_CUPCAT_P") ? getenv("IQTREE_CUPCAT_P") : "0");
                        if (_tgt >= 0 && _tgt < (int)orig_nptn && ptn == (size_t)(_tgt & ~3)) {
                            size_t _lane = (size_t)(_tgt % (int)VectorClass::size());
                            char _lfn[512];
                            const char* _lfp = getenv("IQTREE_CUPCAT_LH_FILE");
                            snprintf(_lfn, sizeof(_lfn), "%s", _lfp ? _lfp : "/tmp/cpu_lhcat.txt");
                            FILE* _lf = fopen(_lfn, "w");
                            if (_lf) {
                                fprintf(_lf, "# cpu lh_cat (descaled) target ptn=%d lane=%zu ncat_mix=%zu\n", _tgt, _lane, (size_t)ncat_mix);
                                for (size_t _c = 0; _c < ncat_mix; _c++)
                                    fprintf(_lf, "%zu %.17g\n", _c, (double)lh_cat[_c][_lane]);
                                fclose(_lf);
                                fflush(nullptr);
                            }
                            // [RFX15-CPUPX 2026-12-19] SCALE-CORRECTED CPU internal-child
                            // partial px for the SAME target ptn, read via the CORRECT
                            // interleaved index (CPU partial_lh is lane-interleaved, VS=4),
                            // then MULTIPLIED by 2^(scale_byte*256) to bring it to the SAME
                            // scale the GPU GNOD dump uses (GPU de-scales its byte to 0).
                            // Apples-to-apples px: compare /tmp/cpu_pxscale.txt (scaled) vs
                            // /tmp/gpu_nslot0.txt (unscaled GNOD slot-0 read, de-scaled to 0
                            // by the GNOD host code). Format: "c x px".
                            {
                                char _pfn[512];
                                const char* _pfp = getenv("IQTREE_CUPCAT_PX_FILE");
                                snprintf(_pfn, sizeof(_pfn), "%s", _pfp ? _pfp : "/tmp/cpu_pxscale.txt");
                                FILE* _pf = fopen(_pfn, "w");
                                if (_pf) {
                                    int _vs = (int)VectorClass::size();
                                    UBYTE _sb = 0;
                                    if (dad_branch && dad_branch->scale_num)
                                        _sb = dad_branch->scale_num[_tgt];
                                    double _pxscale = ldexp(1.0, (int)_sb * (int)SCALING_THRESHOLD_EXP);
                                    fprintf(_pf, "# cpu px SCALE-CORRECTED target ptn=%d lane=%zu ncat_mix=%zu scale_byte=%u scale_x=2^%d\n",
                                            _tgt, _lane, (size_t)ncat_mix, (unsigned)_sb, (int)_sb * (int)SCALING_THRESHOLD_EXP);
                                    for (size_t _c = 0; _c < ncat_mix; _c++)
                                        for (size_t _x = 0; _x < nstates; _x++) {
                                            size_t _poff = ((size_t)_tgt / _vs) * ((size_t)_vs * block)
                                                         + ((_c * nstates + _x) * _vs) + ((size_t)_tgt % _vs);
                                            double _pxs = dad_branch->partial_lh[_poff] * _pxscale;
                                            fprintf(_pf, "%zu %zu %.17g\n", _c, _x, _pxs);
                                        }
                                    fclose(_pf);
                                    fflush(nullptr);
                                }
                            }
                        }
                    }
                }


                // [RFX15-CPIX 2026-12-03] Apples-to-apples CPU dump of the
                // internal-child partial px = dad_branch->partial_lh[931*block +
                // c*nstates + x] for the CUPCAT target ptn (default 931), at the
                // SAME root-reduce point the GPU FACTOR dump fires on.  Gated on
                // IQTREE_CPIX (no INITPTN gate -> fires on the initial call with
                // IQTREE_FORCELEAF=19 so CPU scores node 19 like the GPU).  Format
                // "c x px" (px only) mirrors /tmp/gpu_factors.txt col layout so a
                // paste diff of cpx vs gpx is direct.
                if (getenv("IQTREE_CPIX") != nullptr && save_log_value) {
                    static int _cpi_done = 0;
                    const char* _cpix_t = getenv("IQTREE_CPIX_T");
                    int _cpix_p = _cpix_t ? atoi(_cpix_t) : 931;
                    if (_cpi_done == 0 && _cpix_p >= 0 && (size_t)_cpix_p < (size_t)orig_nptn) {
                        _cpi_done = 1;
                        int _cpix_st = stateRow ? stateRow[_cpix_p] : (aln->at(_cpix_p))[dad->id];
                        FILE* _pxf = fopen("/tmp/cpu_px931.txt", "w");
                        if (_pxf) {
                            fprintf(_pxf, "# ptn=%d st=%d dad(id)=%d node(id)=%d\n",
                                    _cpix_p, _cpix_st, (int)dad->id, (int)node->id);
                            for (size_t _c = 0; _c < ncat_mix; _c++)
                                for (size_t _x = 0; _x < nstates; _x++) {
                                    double _px = dad_branch->partial_lh[(size_t)_cpix_p * block + _c * nstates + _x];
                                    fprintf(_pxf, "%zu %zu %.17g\n", _c, _x, _px);
                                }
                            fclose(_pxf);
                            if (iqtree_gpu_dbg()) {
                            fprintf(stderr, "[RFX15-CPIX] wrote /tmp/cpu_px931.txt ptn=%d st=%d dad=%d\n",
                                    _cpix_p, _cpix_st, (int)dad->id);
                            }
                            fflush(stderr);
                        }
                    }
                }
                if (getenv("IQTREE_CPIXALL") != nullptr && save_log_value) {
                    static int _cpi_done = 0;
                    if (_cpi_done == 0) {
                        _cpi_done = 1;
                        FILE* _zf = fopen("/tmp/cpu_pxzero.txt", "w");
                        if (_zf) {
                            fprintf(_zf, "# ptn nz(maxabs) : 1 if internal-child partial has any nonzero\n");
                            for (size_t _pp = 0; _pp < (size_t)orig_nptn; _pp++) {
                                int _nz = 0; double _mx = 0.0;
                                for (size_t _c = 0; _c < ncat_mix; _c++)
                                    for (size_t _x = 0; _x < nstates; _x++) {
                                        double _px = dad_branch->partial_lh[_pp * block + _c * nstates + _x];
                                        if (_px != 0.0) { _nz = 1; double _a = _px < 0 ? -_px : _px; if (_a > _mx) _mx = _a; }
                                    }
                                fprintf(_zf, "%zu %d %.6e\n", _pp, _nz, _mx);
                            }
                            fclose(_zf);
                            if (iqtree_gpu_dbg()) {
                            fprintf(stderr, "[RFX15-CPIXALL] wrote /tmp/cpu_pxzero.txt nptn=%zu\n", (size_t)orig_nptn);
                            }
                            fflush(stderr);
                        }
                    }
                }
                // [IQTREE_ROOTCMP 2026-12-02] CPU root-reduce probe (subagent 79):
                // mirror the GPU rootTotalLnLReduceKernel use_tip probe quantities
                // in /tmp/cpu_rootcmp.txt.  For the scored root branch (current_it =
                // tip leaf edge after the entry swap): lh_node = val*tipfreq row
                // (state-selected from vec_tip), partial_lh_dad = internal child
                // partial (rowPint), per-cat signed dot = lh_ptn term.  Gated.
                if (getenv("IQTREE_ROOTCMP") != nullptr && ptn == 0 && save_log_value) {
                    static int _rc_done = 0;
                    if (_rc_done == 0) _rc_done = 1;
                    if (_rc_done == 1) {
                        static int _rcset_init[240];
static bool _rcset_done=false;
if(!_rcset_done){for(int _zi=0;_zi<240;_zi++)_rcset_init[_zi]=_zi;_rcset_done=true;}
const int* _rcset=_rcset_init;
                        const char* _rfn = getenv("IQTREE_ROOTCMP_FILE");
                        FILE* _rcf = fopen(_rfn ? _rfn : "/tmp/cpu_rootcmp.txt", "w");
                        if (_rcf) {
                            int _glist[6] = {0,1,2,3,100,500};
                            int _vs = (int)VectorClass::size();
                            for (int _gi = 0; _gi < 6; _gi++) {
                                int _gp = _glist[_gi];
                                if (_gp < 0 || _gp >= (int)orig_nptn) continue;
                                int _lane = _gp - (int)ptn;
                                if (_lane < 0 || _lane >= _vs) continue;
                                int _st = stateRow ? stateRow[_gp] : (aln->at(_gp))[dad->id];
                                double _vms = (double)dad_branch->scale_num[_gp] * LOG_SCALING_THRESHOLD;
                                double _S = 0.0;
                                for (size_t _c = 0; _c < ncat_mix; _c++) {
                                    double _cat = 0.0;
                                    for (size_t _x = 0; _x < nstates; _x++) {
                                        double _w = val[_c * nstates + _x];
                                        double _tf = tip_partial_lh[_st * tip_block + mix_addr_nstates[_c] + _x];
                                        // [RFX15-CPUINTERLEAVE 2026-12-18] The CPU partial_lh is
                                        // LANE-INTERLEAVED (VectorClass 4-wide SIMD): element
                                        // (pattern P, cat c, state x) is at
                                        //   (P/_vs)*(_vs*block) + (c*nstates+x)*_vs + (P%_vs)
                                        // NOT the plain P*block + c*nstates+x.
                                        size_t _poff = ((size_t)_gp / _vs) * ((size_t)_vs * block)
                                                     + ((_c * nstates + _x) * _vs) + ((size_t)_gp % _vs);
                                        double _px = dad_branch->partial_lh[_poff];
                                        double _term = _w * _tf * _px;
                                        _cat += _term;
                                    }
                                    _S += _cat;
                                }
                                fprintf(_rcf, "gptn %d PVS %.17g %.17g %.17g %.17g st=%d\n",
                                        _gp, _vms, ptn_invar[_gp], ptn_freq[_gp], _S, _st);
                                for (int _ri = 0; _ri < 240; _ri++) {
                                    size_t _c = (size_t)_rcset[_ri];
                                    if (_c >= ncat_mix) break;
                                    for (size_t _x = 0; _x < nstates; _x++) {
                                        double _w = val[_c * nstates + _x];
                                        double _tf = tip_partial_lh[_st * tip_block + mix_addr_nstates[_c] + _x];
                                        size_t _poff2 = ((size_t)_gp / _vs) * ((size_t)_vs * block)
                                                      + ((_c * nstates + _x) * _vs) + ((size_t)_gp % _vs);
                                        double _px = dad_branch->partial_lh[_poff2];
                                        fprintf(_rcf, "gptn %d TERM %zu %zu %.17g\n",
                                                _gp, _c, _x, _w * _tf * _px);
                                        fprintf(_rcf, "gptn %d WTV  %zu %zu %.17g %.17g %.17g\n",
                                                _gp, _c, _x, _w, _tf, _px);
                                        // [IQTREE_CPURE 2026-12-20] CPU per-category
                                        // magnitude (pre-rescale) to mirror GPU Ecat.
                                        if (_x == 0) {
                                            double _mx = 0.0;
                                            for (size_t _y = 0; _y < nstates; _y++) {
                                                double _m = val[_c * nstates + _y] *
                                                tip_partial_lh[_st * tip_block + mix_addr_nstates[_c] + _y] *
                                                dad_branch->partial_lh[
                                                ((size_t)_gp / _vs) * ((size_t)_vs * block)
                                                + ((_c * nstates + _y) * _vs) + ((size_t)_gp % _vs)];
                                                if (_m < 0) _m = -_m;
                                                if (_m > _mx) _mx = _m;
                                            }
                                            int _E = 0; double _m2 = _mx;
                                            if (_m2 > 0.0) { while (_m2 > 1.0) {_m2 *= 0.5; _E++;}
                                                            while (_m2 < 0.5) {_m2 *= 2.0; _E--; } }
                                            fprintf(_rcf, "gptn %d CPURE %zu E=%d rawmax=%.17g\n",
                                                    _gp, _c, _E, _mx);
                                        }
                                    }
                                }
                            }
                            fclose(_rcf);
                            fprintf(stderr, "[IQTREE_ROOTCMP] wrote %s\n", _rfn ? _rfn : "/tmp/cpu_rootcmp.txt");
                            fflush(stderr);
                        }
                    }
                }
                // [RFX15-CUPCAT 2026-12-02] One-shot per-category dump for a
                // single target pattern (IQTREE_CUPCAT_P). lh_cat[c] is a
                // VectorClass (4 patterns/SIMD); extract the target lane i where
                // (ptn+i)==target from the block-ordered _pattern_lh_cat buffer.
                {
                    static std::atomic<int> _cup_done{0};
                    const char* _cupt = getenv("IQTREE_CUPCAT_P");
                    // [RFX15-CUPCAT-INIT 2026-12-02] Only fire when IQTREE_INITPTN is
                    // set, so the CPU per-category dump captures the SAME initial
                    // (parsimony) tree as the GPU's first fill (not a later weighted
                    // fill). Without this the one-shot captured the 2nd fill.
                    const bool _cup_init_gate = (getenv("IQTREE_INITPTN") != nullptr);
                    // [RFX15-CUPCAT-ALL 2026-12-07] IQTREE_CUPCAT_ALL: capture the
                    // CPU per-(c,x) factors + lh_cat on EVERY save_log fill (MLE
                    // rounds) to diff against the GPU's per-fill CUPCAT-D2H files.
                    // Writes /tmp/cpu_cupcat_ALL_<n>.txt + /tmp/cpu_factors_ALL_<n>.txt.
                    static std::atomic<int> _cup_all_n{0};
                    static std::atomic<int> _cup_all_done{0};
                    if (save_log_value && _cupt && atoi(_cupt) >= 0 && getenv("IQTREE_CUPCAT_ALL") != nullptr) {
                        int _atgt = atoi(_cupt);
                        int _alane = (int)(ptn >= (size_t)_atgt) ? (int)(_atgt - (int)ptn) : -1;
                        int _an = _cup_all_n.load();
                        if (_an < 12 &&
                            _alane >= 0 && _alane < (int)VectorClass::size() &&
                            (ptn + (size_t)_alane) < orig_nptn) {
                            _cup_all_n.store(_an + 1);
                            const double* _lcp = (const double*)lh_cat;
                            char _cfp1[128]; snprintf(_cfp1, sizeof(_cfp1), "/tmp/cpu_cupcat_ALL_%d.txt", _an);
                            FILE* _cf = fopen(_cfp1, "w");
                            double _tl = 0.0;
                            for (size_t _ti2 = 0; _ti2 < (size_t)traversal_info.size(); _ti2++)
                                _tl += traversal_info[_ti2].dad_branch->getLength(0);
                            double _ev0 = 0.0, _ev1 = 0.0, _ev2 = 0.0;
                            const double* _evp = model->getEigenvalues();
                            if (_evp) { _ev0 = _evp[0]; _ev1 = _evp[1]; if (nstates>2) _ev2 = _evp[2]; }
                            double _ga = site_rate->getGammaShape();
                            if (_cf) {
                                fprintf(_cf, "# ptn=%d ncat_mix=%zu lane=%d SAFE=%d tlen=%f ev0=%.6e ev1=%.6e ev2=%.6e alpha=%.6f\n",
                                        _atgt, (size_t)ncat_mix, _alane, (int)SAFE_NUMERIC, _tl, _ev0, _ev1, _ev2, _ga);
                                for (size_t _c = 0; _c < ncat_mix; _c++)
                                    fprintf(_cf, "%zu %.17g\n", _c, _lcp[_c * VectorClass::size() + (size_t)_alane]);
                                fclose(_cf);
                            }
                            char _cfp2[128]; snprintf(_cfp2, sizeof(_cfp2), "/tmp/cpu_factors_ALL_%d.txt", _an);
                            FILE* _cpf = fopen(_cfp2, "w");
                            if (_cpf) {
                                int _st = stateRow ? stateRow[_atgt] : (int)((aln->at(_atgt))[dad->id]);
                                fprintf(_cpf, "# ptn=%d st=%d nstates=%zu ncat_mix=%zu\n",
                                        _atgt, _st, (size_t)nstates, (size_t)ncat_mix);
                                for (size_t _c = 0; _c < ncat_mix; _c++)
                                    for (size_t _x = 0; _x < nstates; _x++) {
                                        double _w  = val[_c * nstates + _x];
                                        double _tf = tip_partial_lh[_st * tip_block + mix_addr_nstates[_c] + _x];
                                        const size_t _VS = (size_t)VectorClass::size();
                                        size_t _poff = ((size_t)_atgt / _VS) * (_VS * block)
                                                      + ((_c * nstates + _x) * _VS)
                                                      + ((size_t)_atgt % _VS);
                                        double _px = dad_branch->partial_lh[_poff];
                                        fprintf(_cpf, "%zu %zu %.17g %.17g %.17g %.17g\n",
                                                _c, _x, _w, _tf, _px, _w * _tf * _px);
                                    }
                                fclose(_cpf);
                            }
                        }
                    }
                    if (_cupt && atoi(_cupt) >= 0 && _cup_init_gate && _cup_done.load() == 0) {
                        int _tgt = atoi(_cupt);
                        // [RFX15-CUPCAT-DBG 2026-12-02] Print the live lh_cat vector
                        // (before any rescale) for the target block to confirm the
                        // c-loop populated it. Reads the 4 lanes of lh_cat[c].
                        size_t _i = (size_t)_tgt - ptn;
                        if (_i < (size_t)VectorClass::size() && (ptn + _i) < orig_nptn) {
                            static bool _dbg_once = false;
                            if (!_dbg_once) {
                                _dbg_once = true;
                                fprintf(stderr, "[CUPCAT-DBG] ptn=%zu tgt=%d lane=%zu SAFE=%d SITE=%d ncat_mix=%zu\n", ptn, _tgt, _i, (int)SAFE_NUMERIC, (int)SITE_MODEL, (size_t)ncat_mix);
                                double* _lb = (double*)lh_cat;
                                for (size_t _c = 0; _c < ncat_mix && _c < 8; _c++)
                                    fprintf(stderr, "  lh_cat[%zu] = %.6e %.6e %.6e %.6e\n", _c, _lb[_c*4], _lb[_c*4+1], _lb[_c*4+2], _lb[_c*4+3]);
                                fflush(stderr);
                            }
                        }
                        if (_i < (size_t)VectorClass::size() && (ptn + _i) < orig_nptn) {
                            if (_cup_done.exchange(1) == 0) {
                                FILE* _cf = fopen(getenv("IQTREE_CUPCAT_FILE") ? getenv("IQTREE_CUPCAT_FILE") : "/tmp/cpu_cupcat.txt", "w");
                                if (_cf) {
                                    fprintf(_cf, "# ptn=%d ncat_mix=%zu invar=%.17g lane=%zu SAFE=%d\n",
                                            _tgt, (size_t)ncat_mix, ptn_invar[(size_t)_tgt], _i, (int)SAFE_NUMERIC);
                                    // [RFX15-CUPCAT-FIX2 2026-12-02] In the non-SAFE
                                    // (NORM_LH) path the per-category dot-product is a
                                    // TEMPORARY accumulated into lh_ptn; it is NOT stored
                                    // to _pattern_lh_cat (that buffer is only filled in the
                                    // SAFE_NUMERIC path). So read the LIVE lh_cat[c]
                                    // VectorClass (still valid at this point, right after the
                                    // c-loop and before sumVec) and extract lane _i.
                                    const double* _lcp = (const double*)lh_cat;
                                    double _sum = 0.0;
                                    for (size_t _c = 0; _c < ncat_mix; _c++) {
                                        double _v = _lcp[_c * VectorClass::size() + _i];
                                        _sum += _v;
                                        fprintf(_cf, "%zu %.17g\n", _c, _v);
                                    }
                                    fclose(_cf);
                                }
                                // [RFX15-CPUPF 2026-12-03] Per-FACTOR (val, tipfreq,
                                // pint) dump for the target pattern, mirroring the
                                // GPU's /tmp/gpu_factors.txt EXACTLY (c x w tf px term)
                                // so a 1:1 diff isolates which of the three factors is
                                // the ~50-28000x oversized one.  Uses the SAME
                                // indexing as the [IQTREE_ROOTCMP] probe:
                                //   w  = val[c*nstates + x]
                                //   tf = tip_partial_lh[st*tip_block + mix_addr_nstates[c] + x]
                                //   px = dad_branch->partial_lh[gptn*block + c*nstates + x]
                                {
                                    FILE* _cpf = fopen(getenv("IQTREE_CUPCAT_PF_FILE") ? getenv("IQTREE_CUPCAT_PF_FILE") : "/tmp/cpu_factors.txt", "w");
                                    if (_cpf) {
                                        int _st = stateRow ? stateRow[_tgt] : (aln->at(_tgt))[dad->id];
                                        // [RFX15-RAWST 2026-12-03] Dump the RAW
                                        // alignment state for the tip leaf (dad) at
                                        // the target pattern, so it can be compared
                                        // against the GPU's device leaf_states read
                                        // (st=16) and the CPU's stateRow (st=0).
                                        // aln->at(col) is the per-column state array
                                        // indexed by sequence id.
                                        int _rawaln = (int)(aln->at(_tgt))[dad->id];
                                        fprintf(_cpf, "# RAWST col=%d dad_id=%d aln_at_dad=%d stateRow=%s st_stateRow=%d\n",
                                                _tgt, (int)dad->id, _rawaln,
                                                (stateRow != nullptr) ? "nonnull" : "null", _st);
                                        // [RFX15-VALROW 2026-12-03] Dump the FULL CPU
                                        // val row [c=0, x=0..7] to compare against the
                                        // GPU's d_val[0..7] (0.005226...).
                                        fprintf(_cpf, "# VALROW c0 x0..7=");
                                        for (size_t _vx = 0; _vx < 8; _vx++)
                                            fprintf(_cpf, "%s%.8e", (_vx ? " " : ""), (double)val[_vx]);
                                        fprintf(_cpf, "\n");
                                        fprintf(_cpf, "# ptn=%d st=%d nstates=%zu ncat_mix=%zu (CPU factors for 1:1 diff vs GPU)\n",
                                                _tgt, _st, (size_t)nstates, (size_t)ncat_mix);
                                        for (size_t _c = 0; _c < ncat_mix; _c++) {
                                            for (size_t _x = 0; _x < nstates; _x++) {
                                                double _w  = val[_c * nstates + _x];
                                                double _tf = tip_partial_lh[_st * tip_block + mix_addr_nstates[_c] + _x];
                                                // LANE-INTERLEAVED offset (VS=VectorClass::size(),=4) matching the
                                                // GPU's partialLhOffset: (P/VS)*(VS*block)+(c*nstates+x)*VS+(P%VS).
                                                const size_t _VS = (size_t)VectorClass::size();
                                                size_t _poff = ((size_t)_tgt / _VS) * (_VS * block)
                                                              + ((_c * nstates + _x) * _VS)
                                                              + ((size_t)_tgt % _VS);
                                                double _px = dad_branch->partial_lh[_poff];
                                                fprintf(_cpf, "%zu %zu %.17g %.17g %.17g %.17g\n",
                                                        _c, _x, _w, _tf, _px, _w * _tf * _px);
                                            }
                                        }
                                        fclose(_cpf);
                                    }
                                }
                            }
                        }
                    }
                }


                // compute scaling factor per pattern
                VectorClass vc_min_scale(0.0);
                double* vc_min_scale_ptr = (double*)&vc_min_scale;
                if (SAFE_NUMERIC) {
                    // numerical scaling per category
                    UBYTE *scale_dad = dad_branch->scale_num + (ptn*ncat_mix);
                    UBYTE min_scale;
                    for (size_t i = 0; i < VectorClass::size(); i++) {
    //                    scale_dad = dad_branch->scale_num+(ptn+i)*ncat_mix;
                        min_scale = scale_dad[0];
                        for (size_t c = 1; c < ncat_mix; c++)
                            min_scale = min(min_scale, scale_dad[c]);

                        vc_min_scale_ptr[i] = min_scale;

                        double *this_lh_cat = &_pattern_lh_cat[ptn*ncat_mix + i];
                        for (size_t c = 0; c < ncat_mix; c++) {
                            // rescale lh_cat if neccessary
                            if (scale_dad[c] == min_scale+1) {
                                this_lh_cat[c*VectorClass::size()] *= SCALING_THRESHOLD;
                            } else if (scale_dad[c] > min_scale+1) {
                                this_lh_cat[c*VectorClass::size()] = 0.0;
                            }
                        }
                        scale_dad += ncat_mix;
                    }
                    // now take the sum of (rescaled) lh_cat
                    sumVec<VectorClass, true>(lh_cat, lh_ptn, ncat_mix);

                } else {
                    for (size_t i = 0; i < VectorClass::size(); i++) {
                        vc_min_scale_ptr[i] = dad_branch->scale_num[ptn+i];
                    }
                }
                vc_min_scale *= LOG_SCALING_THRESHOLD;

                // [RFX15-CPUTLL 2026-12-11] Dump the SIGNED per-pattern sum
                // (lane 0 of lh_ptn, pre-abs) and vc_min_scale so the GPU's
                // s_raw/s_abs (FULLLH-SABS) can be compared pattern-by-pattern:
                // does the GPU s_raw flush to 0.0 where the CPU signed sum is a
                // small non-zero residual?  Gated; bit-identical unless set.
                if (getenv("IQTREE_CPUTLL") && std::getenv("IQTREE_CPUTLL")) {
                    static FILE* _stl = nullptr;
                    if (!_stl)
                        _stl = fopen(getenv("IQTREE_CPUTLL_FILE") ? getenv("IQTREE_CPUTLL_FILE") : "/tmp/cpu_sraw.txt", "w");
                    if (_stl && ptn < orig_nptn) {
                        const double* _lhp = (const double*)&lh_ptn;
                        fprintf(_stl, "%zu %.17g %.17g\n", (size_t)ptn, _lhp[0], vc_min_scale_ptr[0]);
                    }
                }

                // Sum later to avoid underflow of invariant sites
                lh_ptn = abs(lh_ptn) + VectorClass().load_a(&ptn_invar[ptn]);
                if (ptn < orig_nptn) {
                    if (save_log_value) {
                        lh_ptn = log(lh_ptn) + vc_min_scale;
                        lh_ptn.store_a(&_pattern_lh[ptn]);
                    } else {
                        lh_ptn.store_a(&_pattern_lh[ptn]);
                        vc_min_scale.store_a(&_pattern_scaling[ptn]);
                        lh_ptn = log(lh_ptn) + vc_min_scale;
                    }
                    vc_tree_lh = mul_add(lh_ptn, VectorClass().load_a(&ptn_freq[ptn]), vc_tree_lh);
                } else {
                    // ascertainment bias correction
                    if (ptn+VectorClass::size() > nptn) {
                        // cutoff the last entries if going beyond
                        lh_ptn.cutoff(nptn-ptn);
                    }
                    // bugfix 2016-01-21, prob_const can be rescaled
                    if (horizontal_or(vc_min_scale != 0.0)) {
                        // some entries are rescaled
                        double *lh_ptn_dbl = (double*)&lh_ptn;
                        for (size_t i = 0; i < VectorClass::size(); i++)
                            if (vc_min_scale_ptr[i] != 0.0)
                                lh_ptn_dbl[i] *= SCALING_THRESHOLD;
                    }
                    if (ASC_Holder)
                        lh_ptn.store_a(&_pattern_lh[ptn]);
                    else
                        vc_prob_const += lh_ptn;
                }
            } // FOR PTN
            /*
            {
                //These additions are not in a critical section, because the
                //all_tree_lh and all_prob_const variables are mentioned in
                //the reduction clause of the omp parallel for.
                all_tree_lh += horizontal_add(vc_tree_lh);
                if (ASC_Lewis) {
                    all_prob_const += horizontal_add(vc_prob_const);
                }
            }*/

            all_lh[packet_id] = horizontal_add(vc_tree_lh);
            if (ASC_Lewis)
                all_prob[packet_id] = horizontal_add(vc_prob_const);

        } // FOR packet
        // [RFX15-CPUPTN-INIT 2026-11-29] Dump per-pattern lnL after the
        // INITIAL-fill root reduce (save_log_value path) so a short CPU run
        // captures the reference without waiting for branch derivatives.
        // Gated; bit-identical unless IQTREE_CPUPTN>=1.
        if (getenv("IQTREE_CPUPTN") && atoi(getenv("IQTREE_CPUPTN")) > 0) {
            // [RFX15-CPUPTN-ALL 2026-12-02] Dump on EVERY save_log root reduce
            // (overwrite) so the FINAL file == the final tree, enabling a clean
            // same-tree per-pattern diff vs the GPU. Gated; bit-identical otherwise.
            {
                int _n = atoi(getenv("IQTREE_CPUPTN"));
                // [RFX15-NODECMP 2026-12-02] optional INIT-ONLY capture so a full
                // (NNI) CPU run still records the INITIAL tree per-pattern.
                const bool _initonly = (getenv("IQTREE_CPUPTN_INIT") != nullptr);
                static std::atomic<int> _init_done{0};
                static std::atomic<int> _cpu_call{0};
                FILE* _f = nullptr;
                if (_initonly) {
                    if (_init_done.load() == 0) _init_done.store(1);
                }
                if (!_initonly || _init_done.load() == 1) {
                    _f = fopen(getenv("IQTREE_CPUPTN_FILE") ? getenv("IQTREE_CPUPTN_FILE") : "/tmp/cpu_ptn_lh.txt", "a");
                }
                if (_f) {
                    int _cn = _cpu_call++;
                    fprintf(_f, "#CALL %d nti=%d tw=%d maxp=%d\n", _cn, 0, (int)orig_nptn, (int)orig_nptn);
                    for (int p = 0; p < _n && p < (int)orig_nptn; p++)
                        fprintf(_f, "%d %.17g %.17g\n", p, _pattern_lh[p], ptn_freq[p]);
                    fclose(_f);
                }
            }
        }
        // [RFX15-SCALEV-CPU 2026-12-19] Per-pattern vc_min_scale (the log-space
        // de-scale: vc_min_scale = scale_num[ptn] * LOG_T under safe_numeric=FALSE)
        // + the raw scale byte scale_num[ptn], dumped to /tmp/cpu_scalev.txt for a
        // 1:1 diff against the GPU's /tmp/gpu_scalev.txt (vc_min_scale + per-cat
        // scaleA bytes). This is the DECISIVE comparison: if the GPU's vc_min_scale
        // (from d_scale_raw[root_ring_slot]) differs from the CPU's scale_num[ptn]
        // for the patterns where the percat3 ratios go non-power-of-2 (c>=60), the
        // root reduce's de-scale byte is the bug. Gated; bit-identical when unset.
        if (getenv("IQTREE_CPUSCALEV") && std::getenv("IQTREE_CPUSCALEV")) {
            static std::atomic<int> _sv_done{0};
            if (_sv_done.exchange(1) == 0) {
                FILE* _svf = fopen("/tmp/cpu_scalev.txt", "w");
                if (_svf) {
                    fprintf(_svf, "# cpu scalev ncat_mix=%zu safe_numeric=%d (ptn vms sa1b)\n",
                            (size_t)ncat_mix, (int)(int)SAFE_NUMERIC);
                    for (size_t _p = 0; _p < orig_nptn; _p++) {
                        const UBYTE _sb = (dad_branch && dad_branch->scale_num)
                            ? (SAFE_NUMERIC ? dad_branch->scale_num[_p * ncat_mix]
                                            : dad_branch->scale_num[_p]) : (UBYTE)0;
                        const double _vms = (double)(unsigned)_sb * LOG_SCALING_THRESHOLD;
                        fprintf(_svf, "%zu vms=%.17g sa1b=%.0f\n", _p, _vms, (unsigned)_sb);
                    }
                    fclose(_svf);
                    fflush(nullptr);
                }
            }
        }
        // [RFX15-CPPTNLH 2026-12-09] One-shot per-pattern out_lh dump for the
        // 60-mixture fill divergence.  lh_ptn is a VectorClass (SIMD) so the
        // finalized per-pattern lnL lives in the _pattern_lh[] double array
        // (written via lh_ptn.store_a(&_pattern_lh[ptn]) in the save_log_value
        // path above).  Gated; bit-identical unless IQTREE_CPU_PTNLH set.
        if (getenv("IQTREE_CPU_PTNLH") && std::getenv("IQTREE_CPU_PTNLH")) {
            static std::atomic<int> _pdone{0};
            if (_pdone.exchange(1) == 0) {
                FILE* _fp = fopen("/tmp/cpu_ptnlh.txt", "w");
                if (_fp) {
                    for (size_t _pp = 0; _pp < orig_nptn; _pp++)
                        fprintf(_fp, "%.17g\n", _pattern_lh[_pp]);
                    fclose(_fp);
                }
            }
        }
        // [RFX15-CUPCAT-PINT 2026-12-02] Dump the RAW internal-child partial
        // (dad_branch->partial_lh) for the CUPCAT target pattern (IQTREE_CUPCAT_P),
        // in the SAME c*nstates+x format as the GPU's /tmp/gpu_pint.txt, so the two
        // can be diffed 1:1. Gated on IQTREE_INITPTN (initial parsimony tree, same
        // as the GPU's first fill). bit-identical unless IQTREE_CUPCAT_P+INITPTN set.
        if (getenv("IQTREE_CUPCAT_P") && getenv("IQTREE_INITPTN")) {
            static std::atomic<int> _cpint_done{0};
            if (_cpint_done.exchange(1) == 0) {
                int _pt = atoi(getenv("IQTREE_CUPCAT_P"));
                if (_pt >= 0 && _pt < (int)orig_nptn) {
                    FILE* _fp = fopen(getenv("IQTREE_CPU_PINT_FILE") ? getenv("IQTREE_CPU_PINT_FILE") : "/tmp/cpu_pint.txt", "w");
                    if (_fp) {
                        fprintf(_fp, "# gptn=%d ncat_mix=%zu nstates=%zu (CPU dad partial = internal child)\n",
                                _pt, (size_t)ncat_mix, (size_t)nstates);
                        // SIMD-interleaved layout (VS=VectorClass::size(), =4): the
                        // reduce reads partial_lh_dad = (VectorClass*)(dad->partial_lh
                        // + ptn*block) then += nstates per c, so element (pattern _pt,
                        // cat _c, state _x) is at group-start interleaved offset
                        //   (_pt/VS)*(VS*block) + (_c*nstates+_x)*VS + (_pt%VS).
                        const double* _pl = dad_branch->partial_lh;
                        const size_t _VS = (size_t)VectorClass::size();
                        for (size_t _c = 0; _c < ncat_mix; _c++)
                            for (size_t _x = 0; _x < nstates; _x++) {
                                size_t _off = ((size_t)_pt / _VS) * (_VS * block)
                                             + ((_c * nstates + _x) * _VS)
                                             + ((size_t)_pt % _VS);
                                fprintf(_fp, "%zu %zu %.17g\n", _c, _x, _pl[_off]);
                            }
                        fclose(_fp);
                        fflush(nullptr);
                    }
                }
            }
        }
        // [RFX15-CPUPTN-CAT 2026-11-29] Dump the RAW internal-child partial
        // (the GPU reduce's `rowPint` input) + ptn_invar so a per-category
        // diff against the GPU fill isolates WHICH of the 240 categories
        // (m=c/ncat component, c%ncat gamma) diverges. In the tip-internal
        // case, after the L3081 swap, dad = internal node, so
        // dad_branch->partial_lh IS the raw internal partial (block-ordered
        // (m*ncat+c)*nstates+i). Gated; bit-identical unless IQTREE_CPUPTN_CAT>=1.
        if (getenv("IQTREE_CPUPTN_CAT") && atoi(getenv("IQTREE_CPUPTN_CAT")) > 0) {
            static std::atomic<int> _cpc_done{0};
            if (_cpc_done.exchange(1) == 0) {
                int _np = atoi(getenv("IQTREE_CPUPTN_CAT"));
                const char* _fn = getenv("IQTREE_CPUPTN_CAT_FILE");
                FILE* _fc = fopen(_fn ? _fn : "/tmp/cpu_ptn_cat.txt", "w");
                if (_fc) {
                    const double* _pl = dad_branch->partial_lh;
                    const UBYTE* _sc = dad_branch->scale_num;
                    for (int p = 0; p < _np && p < (int)orig_nptn; p++) {
                        fprintf(_fc, "PTN %d\n", p);
                        for (size_t cc = 0; cc < ncat_mix; cc++) {
                            // per-category partial: 20 states, layout (cc)*nstates + i
                            for (size_t ii = 0; ii < nstates; ii++)
                                fprintf(_fc, "%.17g\n", _pl[(size_t)p*block + cc*nstates + ii]);
                        }
                        // ptn_invar (per pattern) as the last line of each block
                        fprintf(_fc, "INVAR %.17g\n", ptn_invar[p]);
                        // per-category scale_num bytes (240 of them, the reduce's
                        // min is over these).  "SCALE" header + 240 ints.
                        fprintf(_fc, "SCALE\n");
                        for (size_t cc = 0; cc < ncat_mix; cc++)
                            fprintf(_fc, "%u\n", (unsigned int)_sc[(size_t)p*ncat_mix + cc]);
                    }
                    fclose(_fc);
                }
            }
        }
        // [RFX15-NODECMP-ROOT 2026-12-02] Dump val, tip_freq, partial in GPU
        // PERCM4 format for ptn 0 so the CPU root-reduce inputs can be diffed
        // term-by-term against the GPU's PERCM4. Gated on IQTREE_CPU_ROOTCMP.
        if (getenv("IQTREE_CPU_ROOTCMP") && atoi(getenv("IQTREE_CPU_ROOTCMP")) > 0) {
            static std::atomic<int> _crdone{0};
            if (_crdone.exchange(1) == 0) {
                FILE* _fc = fopen(getenv("IQTREE_CPU_ROOTCMP_FILE") ? getenv("IQTREE_CPU_ROOTCMP_FILE") : "/tmp/cpu_rootcmp.txt", "w");
                if (_fc) {
                    const size_t _nmix = model->getNMixtures();
                    const size_t _tipbk = model->useRevKernel() ? nstates * _nmix : nstates;
                    const double* _pl = dad_branch->partial_lh;
                    const size_t _VS = VectorClass::size();
                    for (size_t _c = 0; _c < ncat_mix; _c++) {
                        const size_t _m = _c / ncat;
                        for (size_t _x = 0; _x < nstates; _x++) {
                            double _w = val[_c * nstates + _x];
                            // tip state for ptn 0: the observed state of the tip leaf
                            // In the CPU root reduce, the tip state comes from the
                            // alignment. For ptn 0, it's the first column's state.
                            // We don't have direct access to the tip state here,
                            // so dump tip_freq for state 0 as a reference.
                            // Actually, the tip state for each pattern is encoded
                            // in the alignment. Let's dump the tip_freq for all
                            // states so the user can match.
                            // For now, dump w and px (partial) which don't depend on st.
                            double _px = _pl[(size_t)0 * block + (_c * nstates + _x) * _VS + 0];
                            fprintf(_fc, "c=%zu x=%zu w=%.17g px=%.17g\n", _c, _x, _w, _px);
                        }
                    }
                    // Also dump tip_freq for all states x all mixtures (state 0 first)
                    if (tip_partial_lh != nullptr) {
                        fprintf(_fc, "TIPFREQ\n");
                        for (size_t _st = 0; _st < 20; _st++) {
                            for (size_t _m = 0; _m < _nmix; _m++) {
                                for (size_t _x = 0; _x < nstates; _x++) {
                                    fprintf(_fc, "st=%zu m=%zu x=%zu tf=%.17g\n", _st, _m, _x,
                                            tip_partial_lh[_st * _tipbk + _m * nstates + _x]);
                                }
                            }
                        }
                    }
                    fclose(_fc);
                }
            }
        }
        // [RFX15-CPU-NODE 2026-11-30] Dump the RAW internal partial_lh of an
        // arbitrary internal node (by id) so the CPU's node-122 (k58) partial
        // can be diffed against the GPU's. Gated on IQTREE_CPU_NODE; bit-
        // identical when unset. Node's subtree partial lives on the neighbor
        // TOWARD the root (same side as dad_branch->partial_lh in the CPUPTN_CAT
        // probe above). Output format matches the CPUPTN_CAT dump (PTN/INVAR/
        // SCALE) so the existing Python parser re-uses it.
        if (getenv("IQTREE_CPU_NODE") && atoi(getenv("IQTREE_CPU_NODE")) > 0) {
            static std::atomic<int> _cpn_done{0};
            if (_cpn_done.exchange(1) == 0) {
                int _nid = atoi(getenv("IQTREE_CPU_NODE"));
                // [RFX15-N40FIX 2026-12-03] IQTREE_CPU_NODE_PTN is the TARGET
                // PATTERN INDEX (dump that one pattern), not a count.  The old
                // code treated it as a count (loop `p < _np`), so P=931 dumped
                // patterns 0..930 (wrong).  Use IQTREE_CPU_NODE_PNT for count.
                int _pt  = getenv("IQTREE_CPU_NODE_PTN") ? atoi(getenv("IQTREE_CPU_NODE_PTN")) : 0;
                int _np  = getenv("IQTREE_CPU_NODE_PNT") ? atoi(getenv("IQTREE_CPU_NODE_PNT")) : 1;
                const char* _fn = getenv("IQTREE_CPU_NODE_FILE");
                FILE* _fc = fopen(_fn ? _fn : "/tmp/cpu_node_partial.txt", "w");
                if (_fc) {
                    // Find the toward-root branch for node _nid via traversal_info
                    // (mirrors the CPUPTN_CAT probe's use of dad_branch, no findNeighbor).
                    PhyloNeighbor* _bn = nullptr;
                    for (auto &tref : traversal_info) {
                        if (tref.dad_branch && ((Node*)tref.dad_branch->node)->id == _nid) {
                            _bn = tref.dad_branch;
                            break;
                        }
                    }
                    if (_bn) {
                        const double* _pl = _bn->partial_lh;
                        const UBYTE* _sc  = _bn->scale_num;
                        // [RFX15-CPU-NODE-LANE0] lane-0 slice matching the GPU SLOTFULL
                        // index expression gp[(c*nstates+x)*VS+0].  Gated; separate file.
                        FILE* _fc0 = nullptr;
                        if (getenv("IQTREE_CPU_NODE_LANE0")) {
                            _fc0 = fopen("/tmp/cpu_n281_lane0.txt", "w");
                        }
                        for (int p = _pt; p < _pt + _np && p < (int)orig_nptn; p++) {
                            fprintf(_fc, "PTN %d\n", p);
                            for (size_t cc = 0; cc < ncat_mix; cc++)
                                for (size_t ii = 0; ii < nstates; ii++)
                                    fprintf(_fc, "%.17g\n", _pl[(size_t)p*block + cc*nstates + ii]);
                            if (_fc0) {
                                fprintf(_fc0, "PTN %d\n", p);
                                for (size_t cc = 0; cc < ncat_mix; cc++)
                                    for (size_t ii = 0; ii < nstates; ii++)
                                        fprintf(_fc0, "%.17g\n",
                                              _pl[(size_t)p*block + ((size_t)cc*nstates + ii)*VectorClass::size() + 0]);
                            }
                            fprintf(_fc, "INVAR %.17g\n", ptn_invar ? ptn_invar[p] : 0.0);
                            fprintf(_fc, "SCALE\n");
                            for (size_t cc = 0; cc < ncat_mix; cc++)
                                fprintf(_fc, "%u\n", (unsigned int)_sc[(size_t)p*ncat_mix + cc]);
                        }
                        // [RFX15-SLOTID-CPU 2026-12-17] One-shot node-identity dump:
                        // children node ids + names + toward-root branch length, to
                        // verify the CPU node matches the GPU's slot-identity dump.
                        // Gated on IQTREE_SLOTID=1.  Bit-identical when unset.
                        if (getenv("IQTREE_SLOTID") && atoi(getenv("IQTREE_SLOTID")) > 0) {
                            static FILE* _sidc = nullptr;
                            if (!_sidc) { _sidc = fopen("/tmp/cpu_slotid.txt", "w"); }
                            if (_sidc) {
                                Node* _cn = (Node*)_bn->node;
                                fprintf(_sidc, "node_id=%d toward_root_len=%.10g\n", _nid, _bn->length);
                                for (auto &nb : _cn->neighbors) {
                                    if (nb == _bn) continue;
                                    Node* _ch = (Node*)nb->node;
                                    fprintf(_sidc, "  child: node_id=%d %s\n", (int)_ch->id,
                                            _ch->isLeaf() ? _ch->name.c_str() : "(internal)");
                                }
                                fflush(_sidc);
                            }
                            if (_fc0) { fflush(_fc0); fclose(_fc0); }
                        }
                    } else {
                        fprintf(_fc, "# node %d not found in traversal_info\n", _nid);
                    }
                    fclose(_fc);
                }
            }
        }
        // [RFX15-CPU-NODE-SCALE] Dump the toward-root branch's per-pattern single
        // scale byte scale_num[p] for p in [PTN, PTN+PNT) so it can be diffed
        // byte-for-byte against the GPU's d_scale_per_tile[_gs*maxp_full+p].
        // Sibling of the IQTREE_CPU_NODE dump above; bit-identical when unset.
        if (getenv("IQTREE_CPU_NODE_SCALE") && atoi(getenv("IQTREE_CPU_NODE")) > 0) {
            static std::atomic<int> _cpns_done{0};
            if (_cpns_done.exchange(1) == 0) {
                int _nid  = atoi(getenv("IQTREE_CPU_NODE"));
                int _pt   = getenv("IQTREE_CPU_NODE_PTN") ? atoi(getenv("IQTREE_CPU_NODE_PTN")) : 0;
                int _pnt  = getenv("IQTREE_CPU_NODE_PNT") ? atoi(getenv("IQTREE_CPU_NODE_PNT")) : 8;
                const char* _fn = getenv("IQTREE_CPU_NODE_SCALE_FILE");
                FILE* _fc = fopen(_fn ? _fn : "/tmp/cpu_scale.txt", "w");
                if (_fc) {
                    PhyloNeighbor* _bn = nullptr;
                    for (auto &tref : traversal_info) {
                        if (tref.dad_branch && ((Node*)tref.dad_branch->node)->id == _nid) {
                            _bn = tref.dad_branch;
                            break;
                        }
                    }
                    if (_bn) {
                        const UBYTE* _sc = _bn->scale_num;
                        for (int p = _pt; p < _pt + _pnt && p < (int)orig_nptn; p++)
                            fprintf(_fc, "PTN %d %u\n", p, (unsigned int)_sc[p]);
                        fprintf(stderr, "[IQTREE_CPU_NODE_SCALE] wrote %s node=%d ptn=%d pnt=%d\n",
                                _fn ? _fn : "/tmp/cpu_scale.txt", _nid, _pt, _pnt);
                    } else {
                        fprintf(_fc, "# node %d not found in traversal_info\n", _nid);
                    }
                    fclose(_fc);
                }
            }
        }
    } else {
        //ASSERT(0 && "Don't compute tree log-likelihood from internal branch!");
    	//-------- both dad and node are internal nodes -----------/
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic,1) num_threads(num_threads) // reduction(+:all_tree_lh,all_prob_const)
#endif
        for (int packet_id = 0; packet_id < num_packets; packet_id++) {
            size_t ptn_lower = limits[packet_id];
            size_t ptn_upper = limits[packet_id+1];

            // reset memory for _pattern_lh_cat
            memset(_pattern_lh_cat + ptn_lower*ncat_mix, 0, sizeof(double)*(ptn_upper-ptn_lower)*ncat_mix);

            // first compute partial_lh
            for (auto it = traversal_info.begin(); it != traversal_info.end(); it++) {
                computePartialLikelihood(*it, ptn_lower, ptn_upper, packet_id);
            }

            VectorClass vc_tree_lh(0.0);
            VectorClass vc_prob_const(0.0);
            for (size_t ptn = ptn_lower; ptn < ptn_upper; ptn+=VectorClass::size()) {
                VectorClass lh_ptn(0.0);
                VectorClass *lh_cat = (VectorClass*)(_pattern_lh_cat + (ptn*ncat_mix));
                VectorClass *partial_lh_dad = (VectorClass*)(dad_branch->partial_lh + (ptn*block));
                VectorClass *partial_lh_node = (VectorClass*)(node_branch->partial_lh + (ptn*block));

                // compute likelihood per category
                if (SITE_MODEL) {
                    VectorClass* eval_ptr = (VectorClass*) &eval[ptn*nstates];
                    for (size_t c = 0; c < ncat; c++) {
    #ifdef KERNEL_FIX_STATES
                        dotProductExp<VectorClass, double, nstates, FMA>(eval_ptr, partial_lh_node, partial_lh_dad, cat_length[c], lh_cat[c]);
    #else
                        dotProductExp<VectorClass, double, FMA>(eval_ptr, partial_lh_node, partial_lh_dad, cat_length[c], lh_cat[c], nstates);
    #endif
                        if (SAFE_NUMERIC) {
                            lh_cat[c] *= cat_prop[c];
                        } else {
                            lh_ptn += (lh_cat[c] *= cat_prop[c]);
                        }
                        partial_lh_node += nstates;
                        partial_lh_dad += nstates;
                    }
                } else {
                    double *val_tmp = val;
                    for (size_t c = 0; c < ncat_mix; c++) {
    #ifdef KERNEL_FIX_STATES
                        dotProduct3Vec<VectorClass, double, nstates, FMA>(val_tmp, partial_lh_node, partial_lh_dad, lh_cat[c]);
    #else
                        dotProduct3Vec<VectorClass, double, FMA>(val_tmp, partial_lh_node, partial_lh_dad, lh_cat[c], nstates);
    #endif
                        if (!SAFE_NUMERIC)
                            lh_ptn += lh_cat[c];
                        partial_lh_node += nstates;
                        partial_lh_dad += nstates;
                        val_tmp += nstates;
                    }
                } // if SITE MODEL
                // [RFX15-CPULHCAT 2026-12-09] Dump the CPU's descaled per-category
                // lh_cat[c] (post-fill, already-rescaled partials -- the EXACT
                // quantity the GPU reduce's g_cupcat_cat holds) for the target
                // pattern, 1:1 against /tmp/gpu_cupcat_cat_N.txt.  Gated on
                // IQTREE_CUPCAT_P (>=0 = target ptn) + IQTREE_CUPCAT_LH (>=1).
                // One-shot per process; bit-identical otherwise.
                {
                    const char* _clh = getenv("IQTREE_CUPCAT_LH");
                    if (_clh && atoi(_clh) > 0) {
                        int _tgt = atoi(getenv("IQTREE_CUPCAT_P") ? getenv("IQTREE_CUPCAT_P") : "0");
                        { static std::atomic<int> _clh_dbg{0};
                          if (_clh_dbg.fetch_add(1) < 30)
                            fprintf(stderr, "[CPULHCAT] ptn=%zu tgt=%zu(=%d&~3) ptn&~3=%zu match=%d\n",
                                ptn, (size_t)(_tgt & ~3), _tgt, (size_t)(_tgt & ~3),
                                (int)(ptn == (size_t)(_tgt & ~3))), fflush(stderr); }
                        if (_tgt >= 0 && _tgt < (int)orig_nptn && ptn == (size_t)(_tgt & ~3)) {
                            size_t _lane = (size_t)(_tgt % (int)VectorClass::size());
                            char _lfn[512];
                            const char* _lfp = getenv("IQTREE_CUPCAT_LH_FILE");
                            snprintf(_lfn, sizeof(_lfn), "%s", _lfp ? _lfp : "/tmp/cpu_lhcat.txt");
                            FILE* _lf = fopen(_lfn, "w");
                            if (_lf) {
                                fprintf(_lf, "# cpu lh_cat (descaled) target ptn=%d lane=%zu ncat_mix=%zu\n", _tgt, _lane, (size_t)ncat_mix);
                                for (size_t _c = 0; _c < ncat_mix; _c++)
                                    fprintf(_lf, "%zu %.17g\n", _c, (double)lh_cat[_c][_lane]);
                                fclose(_lf);
                                fflush(nullptr);
                            }
                        }
                    }
                }

                // compute the scaling factor per pattern
                VectorClass vc_min_scale(0.0);
                double* vc_min_scale_ptr = (double*)&vc_min_scale;
                if (SAFE_NUMERIC) {
                    UBYTE *scale_dad = dad_branch->scale_num + (ptn*ncat_mix);
                    UBYTE *scale_node = node_branch->scale_num + (ptn*ncat_mix);
                    UBYTE sum_scale[ncat_mix];
                    UBYTE min_scale;

                    for (size_t i = 0; i < VectorClass::size(); i++) {
                        min_scale = sum_scale[0] = scale_dad[0] + scale_node[0];
                        for (size_t c = 1; c < ncat_mix; c++) {
                            sum_scale[c] = scale_dad[c] + scale_node[c];
                            min_scale = min(min_scale, sum_scale[c]);
                        }
                        vc_min_scale_ptr[i] = min_scale;
                        double *this_lh_cat = &_pattern_lh_cat[ptn*ncat_mix + i];
                        for (size_t c = 0; c < ncat_mix; c++) {
                            if (sum_scale[c] == min_scale+1) {
                                this_lh_cat[c*VectorClass::size()] *= SCALING_THRESHOLD;
                            } else if (sum_scale[c] > min_scale+1) {
                                // reset if category is scaled a lot
                                this_lh_cat[c*VectorClass::size()] = 0.0;
                            }
                        }
                        scale_dad += ncat_mix;
                        scale_node += ncat_mix;
                    }
                    sumVec<VectorClass, true>(lh_cat, lh_ptn, ncat_mix);
                } else {
                    for (size_t i = 0; i < VectorClass::size(); i++) {
                        vc_min_scale_ptr[i] = dad_branch->scale_num[ptn+i] + node_branch->scale_num[ptn+i];
                    }
                } // if SAFE_NUMERIC
                vc_min_scale *= LOG_SCALING_THRESHOLD;

                // Sum later to avoid underflow of invariant sites
                lh_ptn = abs(lh_ptn) + VectorClass().load_a(&ptn_invar[ptn]);

                if (ptn < orig_nptn) {
                    if (save_log_value) {
                        lh_ptn = log(lh_ptn) + vc_min_scale;
                        lh_ptn.store_a(&_pattern_lh[ptn]);
                    } else {
                        lh_ptn.store_a(&_pattern_lh[ptn]);
                        vc_min_scale.store_a(&_pattern_scaling[ptn]);
                        lh_ptn = log(lh_ptn) + vc_min_scale;
                    }
                    vc_tree_lh = mul_add(lh_ptn, VectorClass().load_a(&ptn_freq[ptn]), vc_tree_lh);
                } else {
                    // ascertainment bias correction
                    if (ptn+VectorClass::size() > nptn) {
                        // cutoff the last entries if going beyond
                        lh_ptn.cutoff(nptn-ptn);
                    }
                    // bugfix 2016-01-21, prob_const can be rescaled
                    if (horizontal_or(vc_min_scale != 0.0)) {
                        // some entries are rescaled
                        double *lh_ptn_dbl = (double*)&lh_ptn;
                        for (size_t i = 0; i < VectorClass::size(); i++)
                            if (vc_min_scale_ptr[i] != 0.0)
                                lh_ptn_dbl[i] *= SCALING_THRESHOLD;
                    }
                    if (ASC_Holder)
                        lh_ptn.store_a(&_pattern_lh[ptn]);
                    else
                        vc_prob_const += lh_ptn;
                }
            } // FOR LOOP ptn
            /*
            {
                //These additions don't need to be in a critical section,
                //because of the reduction(+:all_tree_lh,all_prob_const)
                //clause in the omp parallel for.
                all_tree_lh += horizontal_add(vc_tree_lh);
                if (ASC_Lewis) {
                    all_prob_const += horizontal_add(vc_prob_const);
                }
            }*/
            all_lh[packet_id] = horizontal_add(vc_tree_lh);
            if (ASC_Lewis)
                all_prob[packet_id] = horizontal_add(vc_prob_const);

        } // FOR thread
    } // else

    // compute the sum according the same order even using openmp
    for (int k = 0; k < num_packets; k++)
        all_tree_lh += all_lh[k];
    delete[] all_lh;

    if (all_prob != nullptr) {
        for (int k = 0; k < num_packets; k++)
            all_prob_const += all_prob[k];
        delete[] all_prob;
    }

    tree_lh += all_tree_lh;
    // [RFX15-CPUNODE-ALL 2026-12-03 v2] per-node magnitude profile for ptn
    // IQTREE_CPUNODE_ALL_PTN (default 931) on the INITIAL full-traversal fill.
    // Fires the FIRST time the internal-internal (root-branch) reduce is reached
    // (after ALL toward-root partials are written).  Walks EVERY node from the
    // tree root and dumps: PTN <ptn> node=<id> deg=<d> isleaf=<0/1> maxabs=<x>
    // maxval=<y> minval=<z> npos=<c> nneg=<c>  over the full block (VS lanes
    // lane-interleaved, same layout as the CPU-NODE probe).  One-shot, gated;
    // bit-identical when env unset.

    if (getenv("IQTREE_CPUNODE_ALL") && atoi(getenv("IQTREE_CPUNODE_ALL")) > 0) {
        static std::atomic<int> _cna_done{0};
        if (_cna_done.exchange(1) == 0) {
            int _pt = getenv("IQTREE_CPUNODE_ALL_PTN") ? atoi(getenv("IQTREE_CPUNODE_ALL_PTN")) : 931;
            FILE* _fc = fopen("/tmp/cpu_node_allmag.txt", "w");
            if (_fc) {
                fprintf(_fc, "# IQTREE_CPUNODE_ALL ptn=%d root=%d nptn=%zu block=%zu VS=%zu\n",
                        _pt, (int)dad->id, (size_t)orig_nptn, (size_t)block, (size_t)VectorClass::size());
                if (_pt < (int)orig_nptn) {
                    std::set<int> _seen;
                    Node* _rt = dad;
                    for (Neighbor* _nb : dad->neighbors)
                        if (!_nb->node->isLeaf()) { _rt = _nb->node; break; }
                    std::function<void(Node*)> _walk = [&](Node* _n) {
                        if (_seen.count(_n->id)) return;
                        _seen.insert(_n->id);
                        int _deg = (int)_n->neighbors.size();
                        int _isl = (int)_n->isLeaf();
                        const double* _pl = nullptr;
                        // toward-root partial for _n: the buffer is re-oriented
                        // (mem_slots.takeover) to one of the incident branches
                        // during computeTraversalInfo; scan ALL incident
                        // branches for a non-null partial_lh (the CPU-NODE
                        // probe finds the exact one via traversal_info).
                        for (Neighbor* _nb : _n->neighbors) {
                            _pl = ((PhyloNeighbor*)_nb)->partial_lh;
                            if (_pl != nullptr) break;
                        }
                        if (_isl) {
                            fprintf(_fc, "PTN %d node=%d deg=%d isleaf=1 maxabs=N/A maxval=N/A minval=N/A npos=0 nneg=0  # leaf: state in tip_partial_lh\n",
                                    _pt, (int)_n->id, _deg);
                        } else if (_pl == nullptr) {
                            fprintf(_fc, "PTN %d node=%d deg=%d isleaf=0 maxabs=N/A maxval=N/A minval=N/A npos=0 nneg=0\n",
                                    _pt, (int)_n->id, _deg);
                        } else {
                            const double* _p = _pl + (size_t)_pt * block;
                            double _maxabs = 0.0, _maxval = -1e300, _minval = 1e300;
                            long _npos = 0, _nneg = 0;
                            for (size_t i = 0; i < block; i++) {
                                double v = _p[i];
                                double a = fabs(v);
                                if (a > _maxabs) _maxabs = a;
                                if (v > _maxval) _maxval = v;
                                if (v < _minval) _minval = v;
                                if (v > 0) _npos++; else if (v < 0) _nneg++;
                            }
                            fprintf(_fc, "PTN %d node=%d deg=%d isleaf=%d maxabs=%.17g maxval=%.17g minval=%.17g npos=%ld nneg=%ld\n",
                                    _pt, (int)_n->id, _deg, _isl, _maxabs, _maxval, _minval, _npos, _nneg);
                        }
                        for (Neighbor* _nb : _n->neighbors) _walk(_nb->node);
                    };
                    _walk(_rt);
                } else {
                    fprintf(_fc, "# ptn %d out of range (orig_nptn=%zu)\n", _pt, (size_t)orig_nptn);
                }
                fclose(_fc);
            }
            fprintf(stderr, "[CPUNODE-ALL] wrote /tmp/cpu_node_allmag.txt (ptn=%d, root=%d)\n", _pt, (int)dad->id);
            fflush(stderr);
        }
    }
    /*
    if (!std::isfinite(tree_lh)) {
        if (SAFE_NUMERIC) {
            outWarning("Numerical underflow for lh-branch");
        } else {
            outWarning("Numerical underflow for lh-branch, use `-safe` option to avoid this warning");
        }
    }
    */
    // [RFX15-CPUPTN 2026-11-29] per-pattern lnL dump for GPU-vs-CPU diff.
    // Gated so the stock binary is bit-identical unless IQTREE_CPUPTN>=1.
    if (getenv("IQTREE_CPUPTN") && atoi(getenv("IQTREE_CPUPTN")) > 0) {
        int _cplim = atoi(getenv("IQTREE_CPUPTN"));
        static int _cpcall = 0;
        // [RFX15-ALLPTN 2026-12-07] Per-call file (cpu_allptn_<n>.txt) aligned 1:1
        // with the GPU's gpu_allptn_<n>.txt. Columns: p s_raw out_lh freq vcm.
        // s_raw = sum over c of lh_cat (the signed category sum, pre-fabs).
        char _apf[128]; snprintf(_apf, sizeof(_apf), "/tmp/cpu_allptn_%d.txt", _cpcall);
        FILE* _cf = fopen(_apf, "w");
        if (_cf) {
            int _cpcn = _cpcall++;
            const auto _st_row = this->getConvertedSequenceByNumber(dad->id);
            const int _unk = aln->STATE_UNKNOWN;
            double _cev0=0.0,_cev1=0.0,_cev2=0.0; const double* _cevp = model->getEigenvalues();
            if (_cevp) { _cev0=_cevp[0]; _cev1=_cevp[1]; if (nstates>2) _cev2=_cevp[2]; }
            fprintf(_cf, "#CALL %d nti=%zu maxp=%zu ev0=%.6e ev1=%.6e ev2=%.6e alpha=%.6f\n",
                    _cpcn, (size_t)traversal_info.size(), (size_t)orig_nptn, _cev0, _cev1, _cev2, site_rate->getGammaShape());
            for (size_t _p = 0; _p < (size_t)min(_cplim,(int)orig_nptn) && _p < orig_nptn; _p++) {
                // signed category sum (s_raw) mirroring the GPU's Kahan sum over c.
                double _sraw = 0.0;
                for (size_t _c = 0; _c < ncat_mix; _c++) {
                    int _st = (_st_row && _p < orig_nptn) ? (int)_st_row[_p]
                            : ((_p < max_orig_nptn) ? _unk : (int)(aln->at(_p))[dad->id]);
                    const double *_px = dad_branch->partial_lh + _p * block + _c * nstates;
                    const double *_tf = tip_partial_lh + _st * tip_block + mix_addr_nstates[_c];
                    const double *_w = val + _c * nstates;
                    double _cat = 0.0;
                    for (size_t _x = 0; _x < nstates; _x++) _cat += _w[_x] * _tf[_x] * _px[_x];
                    _sraw += _cat;
                }
                fprintf(_cf, "%zu %.17g %.17g %.17g %.17g\n",
                        _p, _sraw, _pattern_lh[_p], ptn_freq[_p], _pattern_scaling[_p]);
            }
            fclose(_cf);
        }
        // [RFX15-CN182BR 2026-12-16] DECISIVE: dump the CPU's dad_branch->
        // partial_lh (node's toward-root partial) for the hot target pattern
        // (IQTREE_CN182P, default 190) when node->id==182. This is node 182's
        // partial ENTERING the root, all 240 categories, all states, one lane
        // (ptn%4). Mirrors /tmp/gpu_n182cat.txt. If this has the gamma0,1>
        // gamma2,3 bias -> bias is REAL (shared fill input). If NOT biased but
        // GPU IS -> GPU fill kernel corrupts node-182.
        if (getenv("IQTREE_CN182BR") && node->id == 182 && dad_branch->partial_lh) {
            static bool _cn182br_done = false;
            if (!_cn182br_done) {
                _cn182br_done = true;
                int _tp = getenv("IQTREE_CN182P") ? atoi(getenv("IQTREE_CN182P")) : 190;
                const size_t VSsz = 4;
                size_t _lane = (size_t)(_tp % VSsz);
                FILE* _nf = fopen("/tmp/cpu_n182cat.txt", "w");
                if (_nf) {
                    fprintf(_nf, "# cpu node182 (branch) ptn=%d lane=%zu ncat_mix=%zu nstates=%zu\n",
                            _tp, _lane, (size_t)ncat_mix, (size_t)nstates);
                    const double* _pp = dad_branch->partial_lh + (size_t)_tp * (size_t)block;
                    for (size_t _c = 0; _c < ncat_mix; _c++)
                        for (size_t _x = 0; _x < nstates; _x++)
                            fprintf(_nf, "%zu %zu %.17g\n", _c, _x,
                                    _pp[(_c * nstates + _x) * VSsz + _lane]);
                    fclose(_nf); fflush(nullptr);
                    fprintf(stderr, "[RFX15-CN182BR] wrote /tmp/cpu_n182cat.txt ptn=%d node=%ld\n", _tp, (long)node->id);
                }
            }
        }
        // [RFX15-CPUPXL 2026-12-07] Direct per-pattern dump of the CPU's
        // COMBINED CHILD partial (dad_branch->partial_lh), lane-interleaved
        // (c*nstates+x)*VS + lane, for all patterns. Gated by IQTREE_CPUPXL.
        // Lets us diff 1:1 against the GPU's d_allP[root_slot] (descaled).
        if (getenv("IQTREE_CPUPXL") && atoi(getenv("IQTREE_CPUPXL")) > 0) {
            static int _cpxl_call = 0;
            int _cplim2 = atoi(getenv("IQTREE_CPUPXL"));
            char _pxf[128]; snprintf(_pxf, sizeof(_pxf), "/tmp/cpu_pxl_%d.txt", _cpxl_call);
            FILE* _px = fopen(_pxf, "w");
            if (_px && dad_branch->partial_lh) {
                int _cpcn2 = _cpxl_call++;
                const double* _cevp2 = model->getEigenvalues(); double _cev0b = _cevp2 ? _cevp2[0] : 0.0;
                fprintf(_px, "#CPUPXL %d ev0=%.6e\n", _cpcn2, _cev0b);
                for (size_t _p = 0; _p < (size_t)min(_cplim2,(int)orig_nptn) && _p < orig_nptn; _p++) {
                    const double* _base = dad_branch->partial_lh + _p * block;
                    // one line per pattern: maxabs over the block + first 12 values
                    double _mxa = 0.0;
                    for (size_t _i = 0; _i < block; _i++) { double _a=fabs(_base[_i]); if(_a>_mxa) _mxa=_a; }
                    fprintf(_px, "%zu %.17g ", _p, _mxa);
                    for (size_t _i = 0; _i < 12 && _i < block; _i++) fprintf(_px, "%.17g ", _base[_i]);
                    fprintf(_px, "\n");
                }
                fclose(_px);
            }
        }
    }
    // arbitrarily fix tree_lh if underflown for some sites
    if (!std::isfinite(tree_lh)) {
        tree_lh = 0.0;
        for (size_t ptn = 0; ptn < orig_nptn; ptn++) {
            double ptn_lh = _pattern_lh[ptn];
            if (!std::isfinite(_pattern_lh[ptn])) {
                // cout << "Pattern " << ptn << " likelihood is underflown" << endl;
                if (save_log_value) {
                    _pattern_lh[ptn] = LOG_SCALING_THRESHOLD*4; // log(2^(-1024))
                } else {
                    _pattern_lh[ptn] = 1.0;
                    _pattern_scaling[ptn] = LOG_SCALING_THRESHOLD*4;
                }
                ptn_lh = LOG_SCALING_THRESHOLD*4; // log(2^(-1024))
            }
            tree_lh += ptn_lh * ptn_freq[ptn];
        }
    }

    // robust phylogeny project, summing log-likelihood over the best sites
    if (params->robust_phy_keep < 1.0) {
        if (ASC_Holder || ASC_Lewis) {
            outError("+ASC not supported with robust phylo");
        }
        size_t sites = getAlnNSite();
        size_t sites_drop = (int)((1.0-params->robust_phy_keep)*sites);
        size_t site = 0;
        for (size_t ptn = 0; ptn < orig_nptn; ptn++) {
            for (size_t i = 0; i < ptn_freq[ptn]; i++, site++) {
                _site_lh[site] = _pattern_lh[ptn];
            }
        }
        ASSERT(site == sites);
        nth_element(_site_lh, _site_lh + sites_drop, _site_lh + sites);
        tree_lh = 0.0;
        for (size_t i = sites_drop; i < sites; i++) {
            tree_lh += _site_lh[i];
        }
    } else if (params->robust_median) {
        if (ASC_Holder || ASC_Lewis) {
            outError("+ASC not supported with robust phylo");
        }
        size_t sites = getAlnNSite();
        size_t site = 0;
        for (size_t ptn = 0; ptn < orig_nptn; ptn++) {
            for (int i = 0; i < ptn_freq[ptn]; i++, site++) {
                _site_lh[site] = _pattern_lh[ptn];
            }
        }
        ASSERT(site == sites);
        nth_element(_site_lh, _site_lh + sites/2, _site_lh + sites);
        if ((sites & 1) == 1) {
            // odd number of sites
            tree_lh = _site_lh[sites/2];
        } else {
            // even number of sites
            tree_lh = 0.5*(_site_lh[sites/2] + *max_element(_site_lh, _site_lh + sites/2));
        }
    }

    if (ASC_Holder) {
        // Mark Holder's ascertainment bias correction for missing data
        double *const_lh = _pattern_lh + max_orig_nptn;
        size_t step_unobserved_ptns = model_factory->unobserved_ptns.size() / nstates;
        double *const_lh_next = const_lh + step_unobserved_ptns;
        for (int step = 1; step < nstates; step++, const_lh_next += step_unobserved_ptns) {
            #ifdef _OPENMP
            #pragma omp parallel for
            #endif
            for (size_t ptn = 0; ptn < orig_nptn; ptn+=VectorClass::size())
                (VectorClass().load_a(&const_lh[ptn]) + VectorClass().load_a(&const_lh_next[ptn])).store_a(&const_lh[ptn]);
        }
        // cutoff the last entries if going beyond
        for (size_t ptn = orig_nptn; ptn < max_orig_nptn; ptn++) {
            const_lh[ptn] = 0.0;
        }
        VectorClass sum_corr = 0.0;
        for (size_t ptn = 0; ptn < orig_nptn; ptn+=VectorClass::size()) {
            VectorClass prob_variant = log(1.0 - VectorClass().load_a(&const_lh[ptn]));
            (VectorClass().load_a(&_pattern_lh[ptn]) - prob_variant).store_a(&_pattern_lh[ptn]);
            sum_corr += prob_variant*VectorClass().load_a(&ptn_freq[ptn]);
        }
        tree_lh -= horizontal_add(sum_corr);
    } else if (ASC_Lewis) {
    	// ascertainment bias correction
        if (all_prob_const >= 1.0 || all_prob_const < 0.0) {
            printTree(cout, WT_TAXON_ID + WT_BR_LEN + WT_NEWLINE);
            model->writeInfo(cout);
        }
        ASSERT(all_prob_const < 1.0 && all_prob_const >= 0.0);

        // BQM 2015-10-11: fix this those functions using _pattern_lh_cat
        //        double inv_const = 1.0 / (1.0-prob_const);
        //        size_t nptn_cat = orig_nptn*ncat;
        //    	for (ptn = 0; ptn < nptn_cat; ptn++)
        //            _pattern_lh_cat[ptn] *= inv_const;
        
        all_prob_const = log(1.0 - all_prob_const);
        #ifdef _OPENMP
        #pragma omp parallel for
        #endif
        for (size_t ptn = 0; ptn < orig_nptn; ptn+=VectorClass::size()) {
            (VectorClass().load_a(&_pattern_lh[ptn])-all_prob_const).store_a(&_pattern_lh[ptn]);
        }
        tree_lh -= aln->getNSite()*all_prob_const;
        ASSERT(std::isfinite(tree_lh));
    }
    // [RFX15-CPUPTN 2026-12-01] DECISIVE probe: dump the CPU root-reduce
    // result (tree_lh) + per-pattern _pattern_lh magnitudes so we can tell
    // whether the CPU tip-branch kernel really scores ~-36311 or collapses.
    if (getenv("IQTREE_CPUPTN")) {
        static int _cpt = 0;
        if (_cpt < 3) { _cpt++;
            size_t mnz = 0, mnneg = 0; double mn = 1e300, mx = -1e300;
            for (size_t p = 0; p < max_orig_nptn && p < orig_nptn; p++) {
                double v = _pattern_lh[p]; if (v != 0.0) mnz++; if (v < 0.0) mnneg++;
                if (v < mn) mn = v; if (v > mx) mx = v;
            }
            fprintf(stderr, "[CPUPTN %d] isMixlen=%d tree_lh=%.8f orig=%zu maxorig=%zu "
                    "ptnNZ=%zu ptnNeg=%zu ptnMin=%.4f ptnMax=%.4f ptn[0..5]="
                    "%.4f %.4f %.4f %.4f %.4f %.4f\n",
                    _cpt, (int)isMixlen(), tree_lh, (size_t)orig_nptn, (size_t)max_orig_nptn,
                    (size_t)mnz, (size_t)mnneg, mn, mx,
                    (max_orig_nptn>0?_pattern_lh[0]:0),(max_orig_nptn>1?_pattern_lh[1]:0),
                    (max_orig_nptn>2?_pattern_lh[2]:0),(max_orig_nptn>3?_pattern_lh[3]:0),
                    (max_orig_nptn>4?_pattern_lh[4]:0),(max_orig_nptn>5?_pattern_lh[5]:0));
            fflush(stderr);
        }
    }
    // [RFX15-FIREFP64-CPU] Print NORM_LH per-pattern rescale fire count once.
    if (getenv("IQTREE_FIREFP64")) {
        static std::atomic<int> _cfp64_done{0};
        if (_cfp64_done.exchange(1) == 0) {
            fprintf(stderr, "[RFX15-FIREFP64-CPU] fill: rescale_fire=%d lnL=%.6f\n",
                    _rfx_cpu_fire_ref().load(std::memory_order_relaxed), (double)tree_lh);
        }
    }
    // [RFX15-ABEXIT 2026-12-19] After the initial (save_log_value) likelihood completes,
    // if IQTREE_ALLCAT_EXIT=1, exit immediately (skips MLE). The node ALLCAT dump has
    // already been written during the full-tree bottom-up partial fill above.
    if (getenv("IQTREE_ALLCAT_EXIT") && atoi(getenv("IQTREE_ALLCAT_EXIT"))>0 && save_log_value) {
        static std::atomic<int> _abx{0};
        if (_abx.exchange(1) == 0) {
            fprintf(stderr, "[RFX15-ABEXIT] initial fill complete lnL=%.6f; exiting (skipping MLE)\n", (double)tree_lh);
            fflush(stderr);
            std::_Exit(0);
        }
    }
    return tree_lh;
}


/*******************************************************
 *
 * NEW! highly-vectorized log-likelihood from buffer
 *
 ******************************************************/

#ifdef KERNEL_FIX_STATES
template <class VectorClass, const int nstates, const bool FMA, const bool SITE_MODEL>
double PhyloTree::computeLikelihoodFromBufferSIMD()
#else
template <class VectorClass, const bool FMA, const bool SITE_MODEL>
double PhyloTree::computeLikelihoodFromBufferGenericSIMD()
#endif
{
    { static int _fb_dbg = 0; if (!theta_all || !theta_computed || getenv("IQTREE_FB_DBG")) { if (_fb_dbg < 40) { _fb_dbg++; fprintf(stderr, "[FBDBG %d] theta_all=%p theta_computed=%d (assert-firing=%d)\n", _fb_dbg, (void*)theta_all, (int)theta_computed, (int)(!theta_all || !theta_computed)); fflush(stderr); } } }
    ASSERT(theta_all && theta_computed);

#ifndef KERNEL_FIX_STATES
    size_t nstates = aln->num_states;
#endif
    size_t ncat = site_rate->getNRate();
    size_t ncat_mix = (model_factory->fused_mix_rate) ? ncat : ncat*model->getNMixtures();

    size_t block = ncat_mix * nstates;
    size_t orig_nptn = aln->size();
    size_t max_orig_nptn = roundUpToMultiple(orig_nptn,VectorClass::size());
    size_t nptn = max_orig_nptn+model_factory->unobserved_ptns.size();
    ASCType ASC_type = model_factory->getASC();
    bool ASC_Holder = (ASC_type == ASC_VARIANT_MISSING || ASC_type == ASC_INFORMATIVE_MISSING);
    bool ASC_Lewis = (ASC_type == ASC_VARIANT || ASC_type == ASC_INFORMATIVE);

    size_t mix_addr_nstates_malign[ncat_mix], mix_addr_malign[ncat_mix];
    size_t denom = (model_factory->fused_mix_rate) ? 1 : ncat;
    for (size_t c = 0; c < ncat_mix; ++c) {
        size_t m = c/denom;
        mix_addr_nstates_malign[c] = m * get_safe_upper_limit(nstates);
        mix_addr_malign[c] = mix_addr_nstates_malign[c]*nstates;
    }

    double *eval = model->getEigenvalues();
    ASSERT(eval);

    // [P2-RDB 2026-11-20] Round-level site-frombuffer diagnostic.  The GPU
    // siteDervKernel per-branch gradient is bit-exact (NEWTDUMP), but the
    // ROUND-LEVEL lnL (computeLikelihoodFromBuffer -> this CPU kernel) is
    // inflated (too high/less negative) on the site-GPU-derv leg.  This kernel
    // reads theta_all + buffer_scale_all (both produced by the last derv fill)
    // and the length of current_it (the LAST optimized branch).  We dump the
    // per-pattern state at round level to find which input is wrong:
    //   - lh_mag  = |sum_c prop*lh_cat|  (from theta_all, length-invariant)
    //   - scale   = buffer_scale_all[ptn]
    //   - cur_len = current_it->getLength(c)
    //   - term    = log(|lh_mag|+invar) + scale   (per-pattern lnL contribution base)
    //   - contrib = term * ptn_freq[ptn]
    // On the correct leg sum(contrib) == the kernel's tree_lh.  On the wrong
    // leg it is inflated; the per-pattern terms show which input deviates
    // (lh_mag -> stale theta; scale -> wrong buffer_scale; cur_len -> wrong branch).
    static int p2rdb_cnt = 0;
    static double p2rdb_last_call = -1e300;
    const bool p2rdb_on = SITE_MODEL && (getenv("IQTREE_GPU_P2RDB") != nullptr);
    if (p2rdb_on && p2rdb_cnt < 8) {
        p2rdb_cnt++;
        std::vector<double> _mag(orig_nptn), _scale(orig_nptn), _term(orig_nptn), _ctr(orig_nptn);
        double _sum = 0.0;
        for (size_t p = 0; p < orig_nptn; p++) {
            double _lh = 0.0;
            const double *_th = theta_all + p*block;
            const double *_ev = eval + p*nstates;
            for (size_t c = 0; c < ncat; c++) {
                double _len = site_rate->getRate(c) * current_it->getLength(c);
                double _lhc = 0.0;
                for (size_t x = 0; x < nstates; x++)
                    _lhc += std::exp(_ev[x]*_len) * _th[c*nstates+x];
                _lh += site_rate->getProp(c) * _lhc;
            }
            _mag[p] = std::fabs(_lh) + ptn_invar[p];
            _scale[p] = (buffer_scale_all) ? buffer_scale_all[p] : 0.0;
            _term[p] = std::log(_mag[p]) + _scale[p];
            _ctr[p] = _term[p] * ptn_freq[p];
            _sum += _ctr[p];
        }
        fprintf(stderr, "[P2RDB %d] cur_it=%p theta_comp=%d len=%.9f sum=%.6f scale_sum=%.6f scale_max=%.4f cur_len_c0=%.6g\n",
                p2rdb_cnt-1, (void*)current_it, (int)theta_computed,
                current_it ? current_it->length : -1.0, _sum,
                std::accumulate(_scale.begin(), _scale.end(), 0.0),
                *std::max_element(_scale.begin(), _scale.end()),
                site_rate ? site_rate->getRate(0) * (current_it ? current_it->getLength(0) : 0.0) : 0.0);
        fflush(stderr);
    }

    double *val0 = nullptr;
    double cat_length[ncat];
    double cat_prop[ncat];

    if (SITE_MODEL) {
        for (size_t c = 0; c < ncat; ++c) {
            cat_length[c] = site_rate->getRate(c) * current_it->getLength(c);
            cat_prop[c] = site_rate->getProp(c);
        }
    } else {
        val0 = buffer_partial_lh;
        if (nstates % VectorClass::size() == 0) {
            VectorClass *vc_val0 = (VectorClass*)val0;
            size_t loop_size = nstates / VectorClass::size();
            for (size_t c = 0; c < ncat_mix; ++c) {
                size_t m = c/denom;
                const VectorClass *eval_ptr = (VectorClass*)(eval + mix_addr_nstates_malign[c]);
                size_t mycat = c%ncat;
                double prop = site_rate->getProp(mycat) * model->getMixtureWeight(m);
                double len = site_rate->getRate(mycat) * current_it->getLength(mycat);
                for (size_t i = 0; i < loop_size; ++i) {
                    vc_val0[i] = exp(eval_ptr[i] * len) * prop;
                }
                vc_val0 += loop_size;
            }
        } else {
            for (size_t c = 0; c < ncat_mix; ++c) {
                size_t m = c/denom;
                const double *eval_ptr = eval + mix_addr_nstates_malign[c];
                size_t mycat = c%ncat;
                double prop = site_rate->getProp(mycat) * model->getMixtureWeight(m);
                size_t addr = c*nstates;
                for (size_t i = 0; i < nstates; ++i) {
                    double cof = eval_ptr[i]*site_rate->getRate(mycat);
                    double val = exp(cof*current_it->getLength(mycat)) * prop;
                    val0[addr+i] = val;
                }
            }
        }
    }

    double all_tree_lh(0.0), all_prob_const(0.0);
    int nsize = nptn / VectorClass::size() + 1;
    double* all_lh = new double[nsize];
    memset(all_lh, 0, nsize * sizeof(double));
    double* all_prob = nullptr;
    if (ASC_Lewis) {
        all_prob = new double[nsize];
        memset(all_prob, 0, nsize * sizeof(double));
    }

    #ifdef _OPENMP
    #pragma omp parallel for num_threads(num_threads)
    #endif
    for (size_t ptn = 0; ptn < nptn; ptn+=VectorClass::size()) {
        VectorClass lh_ptn(0.0);
        VectorClass *theta = (VectorClass*)(theta_all + (ptn*block));
        if (SITE_MODEL) {
            VectorClass *eval_ptr = (VectorClass*)&eval[ptn*nstates];
            for (size_t c = 0; c < ncat; c++) {
                VectorClass lh_cat;
#ifdef KERNEL_FIX_STATES
                dotProductExp<VectorClass, double, nstates, FMA>(eval_ptr, theta, cat_length[c], lh_cat);
#else
                dotProductExp<VectorClass, double, FMA>(eval_ptr, theta, cat_length[c], lh_cat, nstates);
#endif
                lh_ptn = mul_add(lh_cat, cat_prop[c], lh_ptn);
                theta += nstates;
            }
        } else {
            dotProductVec<VectorClass, double, FMA>(val0, theta, lh_ptn, block);
        }

        // Sum later to avoid underflow of invariant sites
        lh_ptn = abs(lh_ptn) + VectorClass().load_a(&ptn_invar[ptn]);

        VectorClass vc_tree_lh(0.0);
        VectorClass vc_prob_const(0.0);
        if (ptn < orig_nptn) {
            lh_ptn = log(abs(lh_ptn)) + VectorClass().load_a(&buffer_scale_all[ptn]);
            lh_ptn.store_a(&_pattern_lh[ptn]);
            vc_tree_lh = mul_add(lh_ptn, VectorClass().load_a(&ptn_freq[ptn]), vc_tree_lh);
        } else {
            if (ptn+VectorClass::size() > nptn) {
                // cutoff the last entries if going beyond
                lh_ptn.cutoff(nptn-ptn);
            }
            if (horizontal_or(VectorClass().load_a(&buffer_scale_all[ptn]) != 0.0)) {
                // some entries are rescaled
                double *lh_ptn_dbl = (double*)&lh_ptn;
                for (size_t i = 0; i < VectorClass::size(); i++)
                    if (buffer_scale_all[ptn+i] != 0.0)
                        lh_ptn_dbl[i] *= SCALING_THRESHOLD;
            }
            if (ASC_Holder) {
                lh_ptn.store_a(&_pattern_lh[ptn]);
            }
            else {
                vc_prob_const += lh_ptn;
            }
        }
        int k = ptn / VectorClass::size();
        all_lh[k] = horizontal_add(vc_tree_lh);
        if (ASC_Lewis)
            all_prob[k] = horizontal_add(vc_prob_const);
    }
    
    // compute the sum according the same order even using openmp
    for (int k = 0; k < nsize; k++)
        all_tree_lh += all_lh[k];
    delete[] all_lh;
    // [RFX15-CPTN3 2026-12-03] One-shot env-gated CPU per-pattern lnL capture for
    // the ACTIVE CPU MLE root reduce (computeLikelihoodFromBufferGenericSIMD,
    // non-site branch). out_lh[ptn] = log(abs(dot(val0,theta))+invar) +
    // buffer_scale_all[ptn]; val0[c,x]=exp(eval[m,x]*rate[c]*len)*prop, theta=tip*partial.
    // Dumps ptn_freq[ptn], out_lh[ptn], and buffer_scale_all[ptn] (the de-scale) for
    // a 1:1 diff against the GPU reduce's pin_ptn_all[local]/[4096+]. Fires once.
    {
        static int _cptn3_done = 0;
        const char *_c3 = getenv("IQTREE_CPTN");
        if (_c3 && _c3[0] != '0' && !_cptn3_done) {
            _cptn3_done = 1;
            const char *_cf = getenv("IQTREE_CPTN_FILE");
            FILE *f = _cf ? fopen(_cf, "w") : stderr;
            if (f) {
                double _sc = 0.0;
                for (size_t _p = 0; _p < (size_t)orig_nptn; _p++)
                    _sc += (buffer_scale_all ? buffer_scale_all[_p] : 0.0) * ptn_freq[_p];
                fprintf(f, "# RFX15-CPTN3 (FromBuffer root, non-site) orig_nptn=%zu tree_lh=%.10f weighted_scale_sum=%.10f\n",
                        (size_t)orig_nptn, (double)all_tree_lh, _sc);
                for (size_t _p = 0; _p < (size_t)orig_nptn; _p++)
                    fprintf(f, "%zu %.17g %.17g %.17g\n",
                            _p, (double)ptn_freq[_p], (double)_pattern_lh[_p],
                            (buffer_scale_all ? buffer_scale_all[_p] : 0.0));
                fclose(f);
            }
        }
    }

    if (all_prob != nullptr) {
        for (int k = 0; k < nsize; k++)
            all_prob_const += all_prob[k];
        delete[] all_prob;
    }
    
    double tree_lh = all_tree_lh;
    if (!safe_numeric && !std::isfinite(tree_lh))
        outError("Numerical underflow (lh-from-buffer). Run again with the safe likelihood kernel via `-safe` option");

    // arbitrarily fix tree_lh if underflown for some sites
    if (!std::isfinite(tree_lh)) {
        tree_lh = 0.0;
        for (size_t ptn = 0; ptn < orig_nptn; ++ptn) {
            if (!std::isfinite(_pattern_lh[ptn])) {
                _pattern_lh[ptn] = LOG_SCALING_THRESHOLD*4; // log(2^(-1024))
            }
            tree_lh += _pattern_lh[ptn] * ptn_freq[ptn];
        }
    }

    if (ASC_Holder) {
        // Mark Holder's ascertainment bias correction for missing data
        double *const_lh = _pattern_lh + max_orig_nptn;
        size_t step_unobserved_ptns = model_factory->unobserved_ptns.size() / nstates;
        double *const_lh_next = const_lh + step_unobserved_ptns;
        for (int step = 1; step < nstates; step++, const_lh_next += step_unobserved_ptns) {
            for (size_t ptn = 0; ptn < orig_nptn; ptn+=VectorClass::size())
                (VectorClass().load_a(&const_lh[ptn]) + VectorClass().load_a(&const_lh_next[ptn])).store_a(&const_lh[ptn]);
        }
        // cutoff the last entries if going beyond
        for (size_t ptn = orig_nptn; ptn < max_orig_nptn; ++ptn) {
            const_lh[ptn] = 0.0;
        }
        VectorClass sum_corr = 0.0;
        for (size_t ptn = 0; ptn < orig_nptn; ptn+=VectorClass::size()) {
            VectorClass prob_variant = log(1.0 - VectorClass().load_a(&const_lh[ptn]));
            (VectorClass().load_a(&_pattern_lh[ptn]) - prob_variant).store_a(&_pattern_lh[ptn]);
            sum_corr += prob_variant*VectorClass().load_a(&ptn_freq[ptn]);
        }
        tree_lh -= horizontal_add(sum_corr);
    } else if (ASC_Lewis) {
    	// ascertainment bias correction
        if (all_prob_const >= 1.0 || all_prob_const < 0.0) {
            printTree(cout, WT_TAXON_ID + WT_BR_LEN + WT_NEWLINE);
            model->writeInfo(cout);
        }
        ASSERT(all_prob_const < 1.0 && all_prob_const >= 0.0);

        // BQM 2015-10-11: fix this those functions using _pattern_lh_cat
        //        double inv_const = 1.0 / (1.0-prob_const);
        //        size_t nptn_cat = orig_nptn*ncat;
        //    	for (ptn = 0; ptn < nptn_cat; ptn++)
        //            _pattern_lh_cat[ptn] *= inv_const;
        
        all_prob_const = log(1.0 - all_prob_const);
        for (size_t ptn = 0; ptn < orig_nptn; ptn+=VectorClass::size()) {
            (VectorClass().load_a(&_pattern_lh[ptn])-all_prob_const).store_a(&_pattern_lh[ptn]);
            //_pattern_lh[ptn] -= prob_const;
        }
        tree_lh -= aln->getNSite()*all_prob_const;
        ASSERT(std::isfinite(tree_lh));
    }
    return tree_lh;
}


#ifdef KERNEL_FIX_STATES
template <class VectorClass, const bool SAFE_NUMERIC, const int nstates, const bool FMA, const bool SITE_MODEL>
void PhyloTree::computeLikelihoodDervMixlenSIMD(PhyloNeighbor *dad_branch, PhyloNode *dad, double &df, double &ddf)
#else
template <class VectorClass, const bool SAFE_NUMERIC, const bool FMA, const bool SITE_MODEL>
void PhyloTree::computeLikelihoodDervMixlenGenericSIMD(PhyloNeighbor *dad_branch, PhyloNode *dad, double &df, double &ddf)
#endif
{
    ASSERT(theta_all);

    PhyloNode *node = (PhyloNode*) dad_branch->node;
    PhyloNeighbor *node_branch = (PhyloNeighbor*) node->findNeighbor(dad);
    if (!central_partial_lh) {
        initializeAllPartialLh();
    }
    if (node->isLeaf()) {
        PhyloNode *tmp_node = dad;
        dad = node;
        node = tmp_node;
        PhyloNeighbor *tmp_nei = dad_branch;
        dad_branch = node_branch;
        node_branch = tmp_nei;
    }

#ifdef KERNEL_FIX_STATES
    computeTraversalInfo<VectorClass, nstates>(node, dad, false);
#else
    computeTraversalInfo<VectorClass>(node, dad, false);
    size_t nstates = aln->num_states;
#endif

    size_t ncat          = site_rate->getNRate();
    size_t ncat_mix      = (model_factory->fused_mix_rate) ? ncat : ncat*model->getNMixtures();
    size_t nmix          = (model_factory->fused_mix_rate) ? 1 : model->getNMixtures();
    size_t block         = ncat_mix * nstates;
    size_t orig_nptn     = aln->size();
    size_t max_orig_nptn = roundUpToMultiple(orig_nptn, VectorClass::size());
    size_t nptn          = max_orig_nptn+model_factory->unobserved_ptns.size();
    ASCType ASC_type     = model_factory->getASC();
    bool ASC_Holder      = (ASC_type == ASC_VARIANT_MISSING || ASC_type == ASC_INFORMATIVE_MISSING);
    bool ASC_Lewis       = (ASC_type == ASC_VARIANT || ASC_type == ASC_INFORMATIVE);
    ASSERT(!ASC_Holder && "Holder's ascertainment bias correction not supported for this mixlen model");
    ASSERT(!SITE_MODEL && "Site-specific model not supported for this mixlen model");

//    size_t mix_addr_nstates[ncat_mix], mix_addr[ncat_mix], cat_id[ncat_mix];
//    size_t denom = (model_factory->fused_mix_rate) ? 1 : ncat;
//    for (c = 0; c < ncat_mix; c++) {
//        size_t m = c/denom;
//        cat_id[c] = c%ncat;
//        mix_addr_nstates[c] = m*nstates;
//        mix_addr[c] = mix_addr_nstates[c]*nstates;
//    }

    double *eval = model->getEigenvalues();
    ASSERT(eval);

    double *buffer_partial_lh_ptr = buffer_partial_lh;
    vector<size_t> limits;
    computeBounds<VectorClass>(num_threads, num_packets, nptn, limits);

    double *val0 = nullptr;
    double *val1 = nullptr;
    double *val2 = nullptr;
//    double cat_rate[ncat];
//    double cat_prop[ncat];

    int cur_mixlen = getCurMixture();
    ASSERT(cur_mixlen >= 0);

    if (SITE_MODEL) {
//        for (size_t c = 0; c < ncat; c++) {
//            cat_rate[c] = site_rate->getRate(c);
//            cat_prop[c] = site_rate->getProp(c);
//        }
    } else {
        val0 = buffer_partial_lh_ptr;
        val1 = val0 + get_safe_upper_limit(block);
        val2 = val1 + get_safe_upper_limit(block);
        buffer_partial_lh_ptr += 3*get_safe_upper_limit(block);
        size_t addr = 0;
        double len = dad_branch->getLength(cur_mixlen);
        for (size_t m = 0; m < nmix; m++) {
            size_t cur_m = (model_factory->fused_mix_rate) ? cur_mixlen : m;
            double prop = model->getMixtureWeight(cur_m); // 1.0 for fused mixture
            const double *eval_ptr = eval + cur_m*nstates;
            for (size_t x = 0; x < nstates; x++) {
                double cof = eval_ptr[x]; // rate == 1.0 for mixlen model
                double lhval = exp(cof*len) * prop;
                double dfval = cof*lhval;
                val0[addr+x] = lhval;
                val1[addr+x] = dfval;
                val2[addr+x] = cof*dfval;
            }
            addr += nstates;
        }
    }

    double all_df(0.0), all_ddf(0.0), all_prob_const(0.0), all_df_const(0.0), all_ddf_const(0.0);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic,1) num_threads(num_threads) reduction(+:all_df,all_ddf,all_prob_const,all_df_const,all_ddf_const)
#endif
    for (int packet_id = 0; packet_id < num_packets; packet_id++) {
        VectorClass my_df(0.0), my_ddf(0.0), vc_prob_const(0.0), vc_df_const(0.0), vc_ddf_const(0.0);
        size_t ptn_lower = limits[packet_id];
        size_t ptn_upper = limits[packet_id+1];

        if (!theta_computed) {
#ifdef KERNEL_FIX_STATES
            computeLikelihoodBufferSIMD<VectorClass, SAFE_NUMERIC, nstates, FMA, SITE_MODEL>(dad_branch, dad, ptn_lower, ptn_upper, packet_id);
#else
            computeLikelihoodBufferGenericSIMD<VectorClass, SAFE_NUMERIC, FMA, SITE_MODEL>(dad_branch, dad, ptn_lower, ptn_upper, packet_id);
#endif
        }

        // mixed branch length model
        VectorClass lh_ptn;
        VectorClass df_ptn, ddf_ptn;

        for (size_t ptn = ptn_lower; ptn < ptn_upper; ptn+=VectorClass::size()) {
            lh_ptn = df_ptn = ddf_ptn = 0.0;
            VectorClass *theta = ((VectorClass*)(theta_all + (ptn*block))) + cur_mixlen*nstates*nmix;
            double *val0_ptr = val0;
            double *val1_ptr = val1;
            double *val2_ptr = val2;
            for (size_t m = 0; m < nmix; m++) {
#ifdef KERNEL_FIX_STATES
                dotProductTriple<VectorClass, double, nstates, FMA, true>(val0_ptr, val1_ptr, val2_ptr, theta, lh_ptn, df_ptn, ddf_ptn, nstates);
#else
                dotProductTriple<VectorClass, double, FMA, true>(val0_ptr, val1_ptr, val2_ptr, theta, lh_ptn, df_ptn, ddf_ptn, nstates, nstates);
#endif
                val0_ptr += nstates;
                val1_ptr += nstates;
                val2_ptr += nstates;
                theta += nstates;
            }
            lh_ptn = abs(lh_ptn) + VectorClass().load_a(&ptn_invar[ptn]);
            if (ptn < orig_nptn) {
                VectorClass freq;
                freq.load_a(&ptn_freq[ptn]);
                VectorClass inv_lh_ptn = 1.0 / lh_ptn;
                // compute first derivative (my_df)
                df_ptn *= inv_lh_ptn;
                my_df = mul_add(df_ptn, freq, my_df);
                // compute second derivative (my_ddf)
                ddf_ptn *= inv_lh_ptn;
                my_ddf += nmul_add(df_ptn, df_ptn, ddf_ptn) * freq;
            } else {
                vc_prob_const += lh_ptn;
                vc_df_const   += df_ptn;
                vc_ddf_const  += ddf_ptn;
            }
        } // FOR ptn
        {
            //These additions don't need to be in a critical section, because of the
            //reduction(+:all_df,all_ddf,all_prob_const,all_df_const,all_ddf_const)
            //clause in the omp parallel for.
            all_df  += horizontal_add(my_df);
            all_ddf += horizontal_add(my_ddf);
            if (ASC_Lewis) {
                all_prob_const += horizontal_add(vc_prob_const);
                all_df_const   += horizontal_add(vc_df_const);
                all_ddf_const  += horizontal_add(vc_ddf_const);
            }
        }
    } // FOR packet

    // mark buffer as computed
    theta_computed = true;
    // [RFX15-THETA-STAMP 2026-12-07] record which branch owns this theta row
    if (node_branch && current_it_back) { theta_node = (int)node_branch->id; theta_dad = (int)current_it_back->node->id; }
    else { theta_node = -1; theta_dad = -1; }

    df  = all_df;
    ddf = all_ddf;
    if (!SAFE_NUMERIC && !std::isfinite(df)) {
        outError("Numerical underflow (lh-derivative-mixlen). Run again with the safe likelihood kernel via `-safe` option");
    }
    if (ASC_Lewis) {
        all_prob_const = 1.0/(1.0 - all_prob_const);
        // ascertainment bias correction
        all_df_const  *= all_prob_const;
        all_ddf_const *= all_prob_const;
        double nsites = aln->getNSite();
        df  += nsites * all_df_const;
        ddf += nsites * (all_ddf_const + all_df_const*all_df_const);
    }
    if (!std::isfinite(df)) {
        cout << "WARNING: Numerical underflow for lh-derivative-mixlen" << endl;
        df = ddf = 0.0;
    }
}

#endif //PHYLOKERNELNEW_H_
