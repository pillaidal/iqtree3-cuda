// ===========================================================================
// iqtree_gpu_fused.cu
// [RFX15-BYVALUE 2026-12-12] Standalone TU for fused-branch GPU kernels.
//
// ROOT-CAUSE FIX for the Xid 31 @0x0 crash: the previous revision used
// device-side printf with %zu and %p format specifiers (CFGPROBE / FUSED-NULL
// / REDUCEPROBE probes). On sm_70 those specifiers are NOT SUPPORTED by
// CUDA device printf, and the resulting va_list handling CORRUPTS the
// device printf buffer state, producing an illegal-memory access @ 0x0
// (Xid 31). All such probes are removed entirely.
//
// Config delivery: FusedBranchArgs (~224 bytes) is passed BY VALUE as a
// kernel parameter (the 4 KB CUDA param bank handles this cleanly, and it is
// the SASS-correct path on sm_70). No __device__ globals, no __constant__
// memory, no cudaMemcpyToSymbol, no per-field flat copies.
// ===========================================================================
#include "iqtree_gpu_fused_types.h"

__global__ void fusedBranchResidentKernel(
    FusedBranchArgs a, double *out_lh)
{
    int ptn = blockIdx.x * blockDim.x + threadIdx.x;
    if (ptn >= a.orig_nptn) return;
    // [DIAG] Device-side null guard: abort with -1e308 if a pointer the path
    // actually reads is null. (No printf here — %zu/%p device printf crashes
    // sm_70 with Xid 31 @0x0; keep the guard silent.)
    {
        bool use_fillp = (a.fillp_buf != nullptr);
        bool inkernel_tip = (a.is_tip && a.tip_table != nullptr && !a.site_model);
        if (a.allS == nullptr || a.eval == nullptr ||
            a.ptn_invar == nullptr || (a.is_tip && !inkernel_tip && a.tip_lh == nullptr) ||
            (a.is_tip && inkernel_tip && (a.tip_table == nullptr || a.tip_states == nullptr)) ||
            (use_fillp && a.fillp_buf == nullptr) ||
            (use_fillp && a.root_full != nullptr && a.fillp_pstride <= 0) ||
            out_lh == nullptr) {
            if (out_lh != nullptr && ptn < 10) out_lh[ptn] = -1e308;
            return;
        }
    }
    fusedBranchComputeBody(a, ptn, out_lh);
}

// ===========================================================================
// [B69-P4-α 2026-11-14] In-kernel tree-log-likelihood reduction.
//
// The scalar tree log-likelihood is the frequency-weighted sum over patterns
// of the per-pattern log-LH that fusedBranchResidentKernel wrote to out_lh:
//
//     tree_lh = sum_ptn  out_lh[ptn] * ptn_freq[ptn]
//
// The reduction runs ON-DEVICE in a single 512-thread block and writes the
// scalar to pinned host memory (pin_tree_lh) — a direct pinned write ordered
// behind the kernel on the stream. out_lh (d_lh) is still produced so the
// pattern_lh_out host path is bit-identical to before.
//
// NOTE: the REDUCEPROBE printf (with %p) has been REMOVED — device printf
// with %zu/%p is unsupported on sm_70 and corrupts va_list (Xid 31 @0x0).
// The kernel logic is unchanged.
// ===========================================================================
__global__ void fusedTreeLhReduceKernelPinned(const double *in_lh, const double *ptn_freq,
                                              int orig_nptn, double *pin_tree_lh, int probe) {
    (void)probe;
    extern __shared__ double sbuf[];
    int tid = threadIdx.x;
    double acc = 0.0;
    for (int ptn = tid; ptn < orig_nptn; ptn += blockDim.x)
        acc += in_lh[ptn] * ptn_freq[ptn];
    sbuf[tid] = acc;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) sbuf[tid] += sbuf[tid + stride];
        __syncthreads();
    }
    if (tid == 0 && pin_tree_lh != nullptr) pin_tree_lh[0] = sbuf[0];   // direct pinned write (no separate D2H needed)
}
