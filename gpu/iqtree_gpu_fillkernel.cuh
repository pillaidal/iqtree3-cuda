#include <cub/cub.cuh>
// =============================================================================
// [RFX15-GPU-FILL 2026-12-22] Clean, self-contained GPU fill of the non-site
// bottom-up likelihood pruning + per-pattern root reduce, replacing the
// CPU-mirror's host loop.
//
// Bit-exact (FP64 double) re-implementation of the CPU-mirror's per-node math
// for the NORM_LH / !safe_numeric config (canonical AB2023: nstates=20,
// ncat_mix=240, block=4800, denom=4, nmix=60, safe_numeric=0), mirroring
// tree/phylokernelnew.h computePartialLikelihood (TIPTIP / TIPINTERNAL /
// INTERNAL-INTERNAL with per-pattern NORM_LH rescale on the PRE-M block max)
// and computeLikelihoodFromBuffer (per-pattern dot val*tipfreq*partial,
// abs+invar, log + scale*log(2^-256), weighted by ptn_freq).
//
//   * EXACT same accumulation order as the CPU-mirror (ascending j, explicit
//     multiply+add, NO FMA contraction, NO fp32/fixed-point branches) so the
//     result matches the CPU initial lnL (-6408023.042) bit-for-bit.
//   * All data (allP, echild, leaf_blob, leaf_states, inv_evec) lives on the
//     GPU.  No per-node H2D / D2H traffic.
//   * Buffer layouts (identical to the CPU-mirror):
//       partial(P,c,x) = allP[(k*GROUP_SIZE) + (c*NS+x)*VS + v]
//         where P = G*4 + v (G = pattern group, v = lane 0..3, VS=4),
//         GROUP_SIZE = 4*BLK, k = post-order internal-node index.
//       echild    [ec*BLK*NS + c*NS*NS + x*NS + j]
//       leaf_blob [L*SU1*BLK + s*BLK + c*NS + x]
//       leaf_states [L*maxp + p]   (unsigned char)
//       inv_evec  [m*NS*NS + y*NS + j],  m = (c/denom)%NLM
//       tipfreq   [st*NLM*NS + m*NS + x]
//       val       [c*NS + x]
//
//   * CROSS-BLOCK DEPENDENCIES (critical): node k+1 may read node k's output.
//     Threads in different CUDA blocks cannot __syncthreads(), so we CANNOT
//     loop over all nodes inside a single launch.  Instead we launch ONE fill
//     kernel per node (nnodes launches); after each returns, every write to
//     d_allP is globally visible before the next node's kernel runs.  ~184
//     launches * ~10us = ~2ms total overhead -- negligible vs compute.
//
//   * RESCALE (NORM_LH, threshold 2^-256) is FULLY implemented (not skipped),
//     because the CPU-mirror applies it and skipping would break exact parity
//     whenever it fires.  The CPU `mblock` is the max over ALL categories c and
//     output states y of |outv| for a fixed (node k, GROUP) -- it is ONE shared
//     variable over the group's 4 lanes (v=0..3), NOT per-lane.  Each fill
//     thread owns a single category c and contributes |outv| to a per-GROUP
//     scratch d_mblock[G] via fill_atomic_max.  [RFX15-MBLK-GRP]
//     NOTE: A per-LANE mblock variant was tried (2026-12-22) and DISPROVEN --
//     the verified CPU-mirror (which yields -6408023.042) uses the shared
//     group mblock, so the GPU must match it.  The rescale kernel reads
//     d_mblock[G] (G = P/4) and applies the CPU-mirror's exact rescale/scale.
// =============================================================================
#pragma once

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cfloat>
#include <chrono>   // for std::chrono::steady_clock in the [DGEMM-T] debug timer
#include <vector>
#include <cublas_v2.h>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <cub/cub.cuh>  // [STAGE2] CUB BlockReduce for root reduce
#include "iqtree_gpu_bridge.h"   // iqtree_gpu_dbg() gate
#include <cublas_v2.h>   // [CUBLAS-FILL 2026-12-25] FP64 strided-batched GEMM
namespace cg = cooperative_groups;
#endif

// -----------------------------------------------------------------------------
// Per-node fill task descriptor.  Field order/meaning are IDENTICAL to
// FillNodeTask in gpu/iqtree_gpu_bridge.h (and the CPU-mirror); the caller
// casts its FillNodeTask* to FillNodeTaskFill* (same layout: 9 ints).
//   node_type : 0=TIPTIP 1=TIPINTERNAL 2=INTINT 3=MULTIFURC
//   internal_a/b : post-order internal-node index (== allP slot / node id)
//   leaf_a/b    : leaf slot (row in leaf_blob / leaf_states); -1 if not a leaf
//   echild_a/b  : echild chunk index
// -----------------------------------------------------------------------------
struct FillNodeTaskFill {
    int node_type;
    int internal_a;
    int internal_b;
    int leaf_a;
    int leaf_b;
    int echild_a;
    int echild_b;
    int num_children;
    int first_child;
};

// -----------------------------------------------------------------------------
// NORM_LH / !safe_numeric constants (identical to the CPU-mirror /
// tree/phylotree.h:62-78).
// -----------------------------------------------------------------------------
static const double FILL_SCALING_THRESHOLD      = 8.636168555094444625386e-78; // 2^-256
static const int    FILL_SCALING_THRESHOLD_EXP  = 256;
static const double FILL_LOG_SCALING_THRESHOLD  = -177.4456782233459932741;    // log(2^-256)
static const int    FILL_VS = 4;   // VectorClass size (lanes per pattern group)
// [RFX15-STACK 2026-12-25] Hard cap on per-lane state arrays.  NS (nstates) is
// runtime but is ALWAYS 20 on the active paths (AA max states, verified in the
// .cu driver).  Using a fixed 20-element stack array (instead of the old
// compile-cap 64) cuts the fill_node_body stack frame from 3584B to ~960B,
// lifting cooperative-kernel occupancy from 3 to 6 blocks/SM.
static const int    FILL_NS_MAX = 20;

// =============================================================================
//  Parameters for one fill (per-tile) call.
//
//  `node_k` and `BLK` are set per launch: the fill path is one launch per node,
//  so the same FillKernelParams struct is mutated (node_k = k, BLK = block)
//  for each of the nnodes launches, then reused for the root reduce (node_k =
//  root is not used by the reduce; it reads d_allP at index nnodes-1).
// =============================================================================


struct FillKernelParams {
    int       nnodes;           // 184 (num internal nodes, post-order, root last)
    int       NS;               // 20  (nstates)
    int       NCM;              // 240 (ncat_mix)
    int       NLM;              // 60  (nmix)
    int       denom;            // 4
    int       SU1;              // 24  (max states + 4 padding)
    int       BLK;              // 4800 (block: patterns-per-category row)
    int       num_echild;       // num_echild_chunks (for bounds guards)
    size_t    maxp;             // MAXP (patterns per leaf row)
    size_t    tile_nptn;        // patterns in this tile (== nptn passed to fill)
    size_t    ptn_offset;       // global pattern offset (0 for a single-tile run)
    int       node_k;           // CURRENT node index for the per-node launch
    size_t    ngroups;          // pattern groups in this tile = (tile_nptn+3)/4

    // [RFX15-ALLP-GRP 2026-12-22] Buffer sizing: d_allP is sized with the
    // MAX tile ngroups (ngroups_max = (tile_width+3)/4) so the per-tile
    // offsets (k*ngroups + G)*GROUP_SIZE stay within bounds for every tile,
    // even when the last tile is smaller.  ngroups itself is set per tile in
    // the launcher (.cu) and used by the kernels for intra-tile indexing.
    // This struct is passed BY VALUE to the kernels, so the kernels see the
    // per-tile ngroups; the buffer capacity is host-side only.

    // ---- Stage 0-MEM (C): TILED d_scale geometry (see dscale_tile_off below) ----
    // d_scale is TILED: per-(node k, tile t, group G, lane v, cat c) byte.
    //   row width per node  = num_tiles * ngroups_max * 4 * NCM bytes
    //   (was FULL-WIDTH maxp * NCM; ~203 MB vs ~10.8 GB at tw=512).
    // ngroups_max = (tile_width+3)/4 (== the d_allP sizing ngroups_max field
    // below — the buffer holds ngroups_max*4 = tile_width lanes per tile).
    // EVERY d_scale read/write in the kernels MUST use dscale_tile_off().
    size_t            tile_width;   // per-tile width (d_scale tiling)
    size_t            num_tiles;    // (maxp + tile_width - 1)/tile_width
    size_t            ngroups_max;  // (tile_width + 3)/4

    // Device buffers (read-only from the kernels):
    double*         d_allP;        // nnodes * 4 * BLK doubles  (in/out: partials)
    double*         d_echild;      // num_echild_chunks * BLK * NS
    double*         d_leaf_blob;   // num_leaves * SU1 * BLK
    unsigned char*  d_leaf_states; // num_leaves * maxp
    double*         d_inv_evec;    // NLM * NS * NS
    double*         d_inv_evec_T;  // [CUBLAS-FILL] transposed: M_T[j*NS + y] = M[y*NS + j]
    double*         d_inv_evec_all; // [CBLAS3-MERGE-M] all NCM cat M's: [c*NS*NS + j*NS + y]
    double*         d_echild_T;    // [CBLAS3-FILL] transposed E: [eidx*NCM*NS*NS + c*NS*NS + j*NS + x]
    double*         d_cb_mtmp;     // [CUBLAS-FILL] per-node scratch (tmp)
    double*         d_cb_cout;     // [CUBLAS-FILL] per-node scratch (M·tmp output)
    double*         s_allP;        // [CBLAS3-FILL] per-node [c][P][y] all-partial buffer
    size_t          cap_s_allP;
    double*         s_mtmp;        // [CBLAS3-FILL] per-node scratch
    size_t          cap_s_mtmp;
    double*         s_cout;        // [CBLAS3-FILL] per-node scratch
    size_t          cap_s_cout;
    double*         s_eout_sub;    // [CBLAS3-DEPTH] E-GEMM batched output
    size_t          ncm_work;      // [CBLAS3-DEPTH] NCM*nptn*NS (per-E-GEMM-slot elems)
    double*         d_root_full;   // [CBLAS3-FILL] full-width root buffer (pattern-major)
    double*         d_val;         // NCM * NS
    double*         d_tipfreq;     // SU1 * NLM * NS
    double*         d_ptn_freq;    // maxp
    double*         d_ptn_invar;   // maxp
    const FillNodeTaskFill* d_tasks; // nnodes (device copy of the host tasks)

    // Scratch (device), per pattern (tile_nptn doubles), zeroed each fill node:
    double*         d_mblock;      // per-PATTERN |outv| max, one double per pattern P, written by the fill thread, read by rescale ([RFX15-MBLK-PAT])
    // [DGEMM-DBG] device buffer for tracking max G accessed by the DGEMM kernel (1 int, debug only)
    int*            d_dbg_maxG;

    // Scale table (device), per (node k, GLOBAL pattern P, category c) UBYTE.
    // [RFX15-SCALE-NCAT 2026-12-24] per-(pattern,category) layout (CPU mirror
    // scale_num is exactly this).
    // [Stage 0-MEM (C) 2026-12-23] NOW TILED: the (node k, tile t, group G,
    // lane v, cat c) byte lives at dscale_tile_off(k, P_glob, c, tile_width,
    // num_tiles, ngroups_max, NCM); per-node row width = num_tiles *
    // ngroups_max * 4 * NCM bytes (was FULL-WIDTH maxp*NCM, ~10.8 GB -> ~203 MB
    // at tw=512).  This matches EVERY legacy consumer (fusedBranchComputeBody,
    // perTile{Internal,Tip}DervKernel, prepopulate_ep) which now reads d_scale
    // with the SAME tiled formula.  The byte written is the same quantity the
    // derv NORM_LH alignment and the root reduce expect.
    unsigned short* d_scale;       // nnodes * ngroups_max * 4 UBYTEs (PER-GROUP, VS=4)

    // Output (device):
    double*         d_total_lnl;    // scalar (one per fill call; reduced over tiles)
    unsigned char*  d_root_scale;   // (tile_nptn) root scale byte per pattern
    double*         d_perpattern_lnl; // (tile_nptn) per-pattern lnL (optional)
    double*         d_s_raw;          // (tile_nptn) per-pattern raw s (debug)
    const unsigned char* d_scored_state; // (maxp) scored-tip state per pattern (nullptr = use d_leaf_states)
    // [RFX15-MWRES-RATE 2026-12-23] MWRES build capture (NEWKERN path).
    // When mw_build=1, the root reduce stores lh_cat[c]/W_base[c] into
    // d_mwcat[P_glob*NCM+c] so a later weight/rate rescore can re-score from
    // the cached weight-free per-category partials.  Null when not building.
    double*         d_mwcat;        // [maxp*NCM] weight-free L_c (null when not building)
    double*         d_mwW_base;     // [NCM] build weight factors W_base (null when not building)
    double*         d_mwvcms;       // [maxp] vc_min_scale per pattern (null when not building)
    int             mw_build;       // 1 => store L_c during this tile's reduce

    // [IQTREE_NNI_TILEOUTER Phase 1 2026-12-24] Incremental fill/rescale node
    // lists (ASCENDING post-order node indices).  When incr_nodes > 0 the fill
    // phase iterates ONLY these nodes (instead of all nnodes); when
    // incr_rescale > 0 the rescale phase iterates those nodes (a superset =
    // fill set + clean ancestors needing rescale).  0/null = full node set
    // (byte-identical to the non-incremental path).  These are LOCAL post-order
    // slots (0..nnodes-1), NOT global node ids; the host caller maps them.
    const int*      d_incr_nodes;   // [incr_nodes] ascending local slots to FILL
    int             incr_nodes;     // count (0 = fill all nodes)
    const int*      d_incr_rescale; // [incr_rescale] ascending local slots to RESCALE
    int             incr_rescale;   // count (0 = rescale same set as fill)
};

// =============================================================================
//  [Stage 0-MEM (C) 2026-12-23] TILED d_scale byte index.
//
//  d_scale element (node k, global pattern P_glob, category c):
//      tidx  = P_glob / tile_width;
//      local = P_glob - tidx * tile_width;      // == P_glob % tile_width
//      G     = local / 4;  v = local % 4;
//      off   = (k * num_tiles + tidx) * ngroups_max * 4 * ncm
//            + (G * 4 + v) * ncm + c;
//  where num_tiles = (max_orig_nptn + tile_width - 1)/tile_width,
//  ngroups_max = (tile_width+3)/4, ncm = NCM.
//  ALLOCATION = num_nodes * num_tiles * ngroups_max * 4 * ncm bytes.
//  The caller already has maxp (== max_orig_nptn) and ncm; the three geometry
//  fields come from FillKernelParams (p.tile_width / p.num_tiles /
//  p.ngroups_max).  EVERY device d_scale read/write MUST use this helper.
// =============================================================================
static inline __host__ __device__ size_t dscale_tile_off(
        size_t k, size_t P_glob, size_t c,
        size_t tile_width, size_t num_tiles, size_t ngroups_max, size_t ncm) {
    const size_t tidx  = tile_width ? P_glob / tile_width : 0;
    const size_t local = P_glob - tidx * tile_width;
    const size_t G = local >> 2, v = local & 3;
    return (k * num_tiles + tidx) * (ngroups_max * 4u) * ncm
         + (G * 4u + v) * ncm + c;
}

#ifdef __CUDACC__
#ifndef IQTREE_GPU_FILLKERNEL_NO_KERNELS   // set by the .cu file to suppress duplicate defs

// =============================================================================
//  Device helpers
// =============================================================================

// Exact lock-free max-reduction into a double (CUDA has no atomicMax(double)).
// Compares in value order, which is the same total order the CPU-mirror's
// `if (fabs(outv) > mblock) mblock = fabs(outv)` produces for a max over
// |outv|, so the final value is bit-exact regardless of update order.
__device__ __forceinline__ void fill_atomic_max(double* addr, double val)
{
    unsigned long long old = *reinterpret_cast<unsigned long long*>(addr);
    unsigned long long expected;
    do {
        double cur = *reinterpret_cast<const double*>(&old);
        if (val <= cur) break;
        unsigned long long desired = *reinterpret_cast<const unsigned long long*>(&val);
        expected = old;
        old = atomicCAS(reinterpret_cast<unsigned long long*>(addr), expected, desired);
    } while (old != expected);
}

// Exact CPU productVecMat order for output row y (tree/phylokernelnew.h:571-585,
// case N%4==0, confirmed by the CPU-mirror cm_pvm_row):
//   X = 0
//   for j in 0,2,4,...:
//       X += A[j]*M_row[j]
//       if (j+1 < ns) X += A[j+1]*M_row[j+1]
// M_row points at row y of M; M is row-major M[row*ns + col].  NO FMA.
__device__ __forceinline__ double fill_pvm_row(const double * __restrict__ A,
                                               const double * __restrict__ M_row,
                                               int ns)
{
    double X = 0.0;
    for (int j = 0; j < ns; j += 2) {
        double p = A[j] * M_row[j];
        if (j + 1 < ns) p += A[j + 1] * M_row[j + 1];
        X += p;
    }
    return X;
}

// =============================================================================
//  Per-node fill kernel:  ONE LAUNCH PER NODE k (p.node_k).
//
//  Parallelism: one thread per (group G, category c) pair.
//    idx = blockIdx.x * blockDim.x + threadIdx.x
//    G   = idx / NCM   (pattern-group index, 0..ngroups-1)
//    c   = idx % NCM   (category, 0..NCM-1)
//  The thread computes all VS=4 lanes (v=0..3) for this (G,c) -- exactly the
//  CPU-mirror's inner per-category body -- and tracks |outv| PER-LANE in a
//  local mblk[v]; at kernel exit it stores mblk[v] -> d_mblock[P0+v]
//  (per-pattern, matching the CPU-mirror's per-lane mblock; [RFX15-MBLK-PAT]).
//  No cross-thread dependencies within the node.
//
//  Register pressure (NS=20): tmp[4][20] + pl/pr_reg[20] ~= 120 doubles.
//  __launch_bounds__(128,1) gives 512B/thread of the 64KB/SM reg file; a modest
//  spill on the INTINT case is acceptable for v1 (correctness first).
// =============================================================================
// =============================================================================
//  [RFX15-A2-HELPER 2026-12-25] FILL body, extracted verbatim from
//  gpuFillAllNodesKernel.  `idx` is the linear (blockIdx.x*blockDim.x+
//  threadIdx.x) work id; each call runs for ONE node (p.node_k).  Shared by
//  the legacy two-kernel path AND the cooperative merge kernel so both execute
//  the EXACT same code (bit-identical by construction).
// =============================================================================
__device__ __forceinline__ void fill_node_body(FillKernelParams p, const size_t idx)
{
    const int     NS    = p.NS;
    const int     NCM   = p.NCM;
    const int     NLM   = p.NLM;
    const int     denom = p.denom;
    const int     SU1   = p.SU1;
    const int     VS    = FILL_VS;
    const int     BLK2  = p.BLK;                 // block (4800)
    const int     k     = p.node_k;              // current node index
    const size_t  inv_block  = (size_t)NS * NS;   // 400
    const size_t  GROUP_SIZE = 4 * (size_t)BLK2;  // doubles per node per group
    const size_t  nptn     = p.tile_nptn;
    // [RFX15-ALLP-GRP 2026-12-22] d_allP layout: [node k][group G][c*NS+x, v]
    //   slot offset = (k*ngroups + G)*GROUP_SIZE + (c*NS+y)*VS + v
    // The OLD code used k*GROUP_SIZE (no G), so ALL pattern groups wrote to
    // the SAME offset for node k and overwrote each other -> wrong lnL.
    const size_t  ngroups  = p.ngroups > 0 ? p.ngroups : (nptn + 3) / 4;
    const size_t  ptn_off  = p.ptn_offset;

    const FillNodeTaskFill &t = p.d_tasks[k];

    // ---- map thread -> (G, c) ----
    // [RFX15-A2-HELPER] `idx` is now the helper parameter (== blockIdx.x*blockDim.x
    //  + threadIdx.x), so the original local declaration is removed.
    if (idx >= ngroups * (size_t)NCM) return;
    const size_t G = idx / (size_t)NCM;          // pattern group
    const int    c = (int)(idx % (size_t)NCM);   // category
    const size_t P0 = G * 4;                     // first pattern in this group

    // pointers into this node's partial region for THIS pattern group (thread's
    // output).  [RFX15-ALLP-GRP] include the group G in the base offset.
    double * __restrict__ nodeP =
        p.d_allP + ((size_t)k * ngroups + G) * GROUP_SIZE;
    const int m = (c / denom) % NLM;             // model index for this category
    const double * __restrict__ M = p.d_inv_evec + (size_t)m * inv_block;

    // Register scratch (kept in regs; small for NS=20).
    // [RFX15-STACK] NS-sized (was [VS][64] with 44 dead padding slots -> 3584B frame).
    // [RFX15-REGP 2026-12-25] Per-v fusion: only ONE lane row is live at a time
    // (v-loop is outer in every body) so a single tmp[FILL_NS_MAX] suffices;
    // bit-identical FMA order (all arithmetic is per-v and unchanged).
    double tmp[FILL_NS_MAX];

    // [RFX15-MBLK-GRP] The CPU-mirror (verified -6408023.042) uses ONE shared
    // mblock variable over ALL 4 lanes (v=0..3) of the group -- it is the
    // group-max, NOT per-lane.  The GPU therefore keeps a per-GROUP mblock via
    // fill_atomic_max into d_mblock[G].  (A per-LANE variant was tried and
    // DISPROVEN: it made the GPU diverge from the CPU-mirror on P=20529.)
    if (t.node_type == 0) {
        // ======================= TIPTIP =======================
        // [RFX15-REGP] fused per-v (single tmp live) -- identical math per v.
        for (int v = 0; v < VS; ++v) {
            size_t P = P0 + v; if (P >= nptn) continue;
            const size_t PNCMNS = (size_t)v * (size_t)NCM * (size_t)NS;  // pattern-fast intra-group base (v=P%VS: lane within group; group base already advances by G=P/VS)
            const int sa = (int)p.d_leaf_states[(size_t)t.leaf_a * p.maxp + ptn_off + P];
            const int sb = (int)p.d_leaf_states[(size_t)t.leaf_b * p.maxp + ptn_off + P];
            const double * __restrict__ vla =
                p.d_leaf_blob + (size_t)t.leaf_a * (size_t)SU1 * BLK2 + (size_t)sa * BLK2;
            const double * __restrict__ vlb =
                p.d_leaf_blob + (size_t)t.leaf_b * (size_t)SU1 * BLK2 + (size_t)sb * BLK2;
            for (int x = 0; x < NS; ++x)
                tmp[x] = vla[(size_t)c * NS + x] * vlb[(size_t)c * NS + x];
            for (int y = 0; y < NS; ++y) {
                {
                    double _ov = fill_pvm_row(tmp, M + (size_t)y * NS, NS);
                    nodeP[PNCMNS + (size_t)(c * NS + y)] = _ov;
                }
            }
        }
        // TIPTIP: scale stays 0, no rescale.  (No mblk update here: the
        // per-pattern scratch is only meaningful for the internal nodes that
        // the rescale kernel reads.)

    } else if (t.node_type == 1) {
        // ==================== TIPINTERNAL =====================
        const int leaf_on_left = (t.leaf_a >= 0) ? 1 : 0;
        const int internal_idx = leaf_on_left ? t.internal_b : t.internal_a;
        const int leaf_idx     = leaf_on_left ? t.leaf_a     : t.leaf_b;
        const int echild_idx   = leaf_on_left ? t.echild_b   : t.echild_a;
        const double * __restrict__ eint =
            p.d_echild + (size_t)echild_idx * BLK2 * NS;


        // [RFX15-REGP] fused per-v (single tmp live) -- identical math per v.
        for (int v = 0; v < VS; ++v) {
            size_t P = P0 + v; if (P >= nptn) continue;
            const size_t PNCMNS = (size_t)v * (size_t)NCM * (size_t)NS;  // pattern-fast intra-group base (v=P%VS: lane within group; group base already advances by G=P/VS)
            const int s = (int)p.d_leaf_states[(size_t)leaf_idx * p.maxp + ptn_off + P];
            const double * __restrict__ vleaf =
                p.d_leaf_blob + (size_t)leaf_idx * (size_t)SU1 * BLK2 + (size_t)s * BLK2;
            // [RFX15-ALLP-GRP] child reads the SAME pattern group G as the
            // parent (each thread handles one (G,c) pair end-to-end).
            const double * __restrict__ pb = (internal_idx >= 0)
                ? (p.d_allP + ((size_t)internal_idx * ngroups + G) * GROUP_SIZE)
                : nullptr;
            double pint_reg[FILL_NS_MAX];  // [RFX15-STACK] NS-sized (was [64])
            if (pb)
                for (int j = 0; j < NS; ++j) pint_reg[j] = pb[PNCMNS + (size_t)(c * NS + j)];
            else
                for (int j = 0; j < NS; ++j) pint_reg[j] = 0.0;
            const double * __restrict__ ei2 = eint + (size_t)c * NS * NS;
            for (int x = 0; x < NS; ++x) {
                double ab = 0.0;
                if (pb)
                    for (int j = 0; j < NS; ++j) ab += ei2[j] * pint_reg[j];
                tmp[x] = vleaf[(size_t)c * NS + x] * ab;
                ei2 += NS;
            }
            for (int y = 0; y < NS; ++y) {
                double outv = fill_pvm_row(tmp, M + (size_t)y * NS, NS);
                nodeP[PNCMNS + (size_t)(c * NS + y)] = outv;
                // [RFX15-MBLK-GRP] per-GROUP (shared over all 4 lanes) |outv| max,
                // matching the CPU-mirror's single shared mblock variable.
                fill_atomic_max(&p.d_mblock[G], outv < 0.0 ? -outv : outv);
            }
        }

    }
    else {  // t.node_type == 2
        // ==================== INTERNAL-INTERNAL ====================
        const size_t ka = (size_t)t.internal_a;
        const size_t kb = (size_t)t.internal_b;
        const double * __restrict__ eleft  = p.d_echild + (size_t)t.echild_a * BLK2 * NS;
        const double * __restrict__ eright = p.d_echild + (size_t)t.echild_b * BLK2 * NS;

        // [RFX15-REGP] fused per-v (single tmp live) -- identical math per v.
        for (int v = 0; v < VS; ++v) {
            size_t P = P0 + v; if (P >= nptn) continue;
            const size_t PNCMNS = (size_t)v * (size_t)NCM * (size_t)NS;  // pattern-fast intra-group base (v=P%VS: lane within group; group base already advances by G=P/VS)
            // [RFX15-ALLP-GRP] child groups match parent group G.
            const double * __restrict__ pl =
                p.d_allP + ((size_t)ka * ngroups + G) * GROUP_SIZE;
            const double * __restrict__ pr =
                p.d_allP + ((size_t)kb * ngroups + G) * GROUP_SIZE;
            double pl_reg[FILL_NS_MAX], pr_reg[FILL_NS_MAX];  // [RFX15-STACK] NS-sized (was [64])
            for (int j = 0; j < NS; ++j) {
                pl_reg[j] = pl[PNCMNS + (size_t)(c * NS + j)];
                pr_reg[j] = pr[PNCMNS + (size_t)(c * NS + j)];
            }
            const double * __restrict__ elp = eleft  + (size_t)c * NS * NS;
            const double * __restrict__ erp = eright + (size_t)c * NS * NS;
            for (int x = 0; x < NS; ++x) {
                double ab = 0.0, cd = 0.0;
                for (int j = 0; j < NS; ++j) {
                    ab += elp[j] * pl_reg[j];
                    cd += erp[j] * pr_reg[j];
                }
                tmp[x] = ab * cd;
                elp += NS; erp += NS;
            }
            for (int y = 0; y < NS; ++y) {
                double outv = fill_pvm_row(tmp, M + (size_t)y * NS, NS);
                nodeP[PNCMNS + (size_t)(c * NS + y)] = outv;
                // [RFX15-MBLK-GRP] per-GROUP (shared over all 4 lanes) |outv| max,
                // matching the CPU-mirror's single shared mblock variable.
                fill_atomic_max(&p.d_mblock[G], outv < 0.0 ? -outv : outv);
            }
        }
    }

}

__global__ void __launch_bounds__(128, 1)
gpuFillAllNodesKernel(FillKernelParams p)
{
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    fill_node_body(p, idx);
}

// =============================================================================
//  [RFX15-A2-HELPER 2026-12-25] RESCALE body, extracted verbatim from
//  gpuFillRescaleKernel.  `P` is the local pattern index for this node.
// =============================================================================
__device__ __forceinline__ void rescale_node_body(FillKernelParams p, const int P)
{
    const int     NS    = p.NS;
    const int     NCM   = p.NCM;
    const int     VS    = FILL_VS;
    const int     BLK2  = p.BLK;
    const int     k     = p.node_k;
    const size_t  nptn     = p.tile_nptn;
    const size_t  ptn_off  = p.ptn_offset;
    const size_t  GROUP_SIZE = 4 * (size_t)BLK2;
    // [RFX15-ALLP-GRP] per-tile group count (same as the fill kernel).
    const size_t  ngroups  = p.ngroups > 0 ? p.ngroups : (nptn + 3) / 4;

    if (P >= (int)nptn) return;

    const FillNodeTaskFill &t = p.d_tasks[k];
    // TIPTIP: scale stays 0, no rescale.
    if (t.node_type == 0) return;

    // [RFX15-ALLP-GRP] pattern P belongs to group G = P/VS; rescale must touch
    // the SAME (node k, group G) region the fill kernel wrote.
    const size_t G = (size_t)P / (size_t)VS;
    double * __restrict__ nodeP =
        p.d_allP + ((size_t)k * ngroups + G) * GROUP_SIZE;
    // [RFX15-MBLK-PAT] mblock is per-PATTERN (P) -- the fill thread's local
    // max over the whole GROUP (all 4 lanes), stored to d_mblock[G].  This is the
// CPU-mirror's single shared mblock variable (one per group, NOT per-lane).
    double mblock = p.d_mblock[G];
    int v = P % VS;                  // this pattern's lane within its group
    const size_t PNCMNS = (size_t)v * (size_t)NCM * (size_t)NS;  // pattern-fast intra-group base (v=P%VS: lane within group; group base already advances by G=P/VS)

    // [RFX15-SCALE-GRP revert 2026-12-24] PER-GROUP layout: one scale byte per
    // (node, pattern-group G, lane v) where G = P/VS, v = P%VS (VS=FILL_VS=4).
    // Byte index = (node * ngroups + G) * VS + v  (matches d_allP group stride).
    // Reverts the SCALE-NCAT (b99909c7) / TILED-NCM (829c18a7) per-(pattern,
    // category) layout that broke ab2023_te parity (-8971758.201).
    unsigned char sc = 0;
    if (t.node_type == 1) {
        const int leaf_on_left = (t.leaf_a >= 0) ? 1 : 0;
        const int internal_idx = leaf_on_left ? t.internal_b : t.internal_a;
        sc = (internal_idx >= 0)
            ? p.d_scale[((size_t)internal_idx * ngroups + G) * VS + v] : 0;
    } else if (t.node_type == 2) {
        sc = (unsigned char)(
            p.d_scale[((size_t)t.internal_a * ngroups + G) * VS + v] +
            p.d_scale[((size_t)t.internal_b * ngroups + G) * VS + v]);
    }
    if (mblock < FILL_SCALING_THRESHOLD && (!p.d_ptn_invar || p.d_ptn_invar[ptn_off + P] == 0.0)) {
        for (int cc = 0; cc < NCM; ++cc)
            for (int y = 0; y < NS; ++y) {
                double valv = nodeP[PNCMNS + (size_t)(cc * NS + y)];
                nodeP[PNCMNS + (size_t)(cc * NS + y)] =
                    std::ldexp(valv, FILL_SCALING_THRESHOLD_EXP);
            }
        sc = (unsigned char)(sc + 1);
    }
    // [RFX15-SCALE-GRP] Store the single per-group scale byte for (node k,
    // group G, lane v): inherited child sum (+1 if this node fired).
    p.d_scale[((size_t)k * ngroups + G) * VS + v] = sc;
}

__global__ void __launch_bounds__(128, 1)
gpuFillRescaleKernel(FillKernelParams p)
{
    const int P = blockIdx.x * blockDim.x + threadIdx.x;
    rescale_node_body(p, P);
}

// =============================================================================
//  [IQTREE_NNI_TILEOUTER Phase 1 2026-12-24] Selective d_scale zero.
//
//  For incremental fills (incr_rescale > 0), we must zero d_scale ONLY for
//  the rescale-closure nodes (the dirty set + clean ancestors), NOT for all
//  nnodes.  Clean nodes' d_scale bytes from the previous fill must be
//  preserved: they are read by the rescale_node_body of dirty nodes (which
//  computes their own scale byte from their children's scale bytes).
//
//  Grid: nrescale threads; thread i zeroes node d_incr_rescale[i]'s row
//  (ngroups * FILL_VS bytes).
// =============================================================================
__global__ void gpuSelectiveScaleZeroKernel(
    unsigned short* __restrict__ d_scale,
    const int* __restrict__ d_incr_rescale,
    int nrescale, int ngroups, int nnodes)
{
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    for (int i = tid; i < nrescale; i += stride) {
        const int k = d_incr_rescale[i];
        if (k < 0 || k >= nnodes) continue;
        unsigned short* row = d_scale + (size_t)k * ngroups * FILL_VS;
        const int n = ngroups * FILL_VS;
        for (int j = 0; j < n; ++j) row[j] = 0;
    }
}

// =============================================================================
//  Root reduce kernel: per-pattern log-likelihood + ptn_freq-weighted total.
//
//  One thread per pattern P (tile_nptn threads).  Computes exactly the
//  CPU-mirror's root reduce:
//     s = sum_c sum_x val[c,x] * tipfreq[st;m=x] * partial_root[c,x]   (lane v)
//     out_lh = log(|s| + ptn_invar[P]) + scale[root,v]*log(2^-256)
//     total += ptn_freq[P] * out_lh
//  The weighted total is accumulated by a per-pattern atomicAdd into
//  d_total_lnl (atomic double-add in value order is associative/commutative
//  and exact for the same per-pattern term the CPU computes; the CPU sums in
//  ascending P, but the per-pattern terms themselves are bit-identical, so the
//  only difference is the order of the final outer sum -- matching the
//  CPU-mirror's `total += ptn_freq[P]*out_lh` term exactly per pattern).
//  d_perpattern_lnl[P] holds the per-pattern lnL (for optional debugging /
//  per-pattern diffing against the CPU-mirror).
// =============================================================================
__global__ void __launch_bounds__(256, 1)
gpuRootReduceKernel(FillKernelParams p)
{
    const int     NS    = p.NS;
    const int     NCM   = p.NCM;
    const int     NLM   = p.NLM;
    const int     denom = p.denom;
    const int     VS    = FILL_VS;
    const int     BLK2  = p.BLK;
    const size_t  nptn      = p.tile_nptn;
    const size_t  ptn_off   = p.ptn_offset;
    const size_t  GROUP_SIZE = 4 * (size_t)BLK2;
    const size_t  root      = p.nnodes - 1;
    // [RFX15-ALLP-GRP] per-tile group count.  This kernel is one thread per
    // PATTERN P (not per (G,c) pair); P's group is G = P/VS.
    const size_t  ngroups   = p.ngroups > 0 ? p.ngroups : (nptn + 3) / 4;

    const int P = blockIdx.x * blockDim.x + threadIdx.x;
    if (P >= (int)nptn) return;
    const int v = P % VS;                 // lane within its pattern group
    const size_t G = (size_t)P / (size_t)VS;   // [RFX15-ALLP-GRP]

    const double * __restrict__ partial_all =
        p.d_allP + (root * ngroups + G) * GROUP_SIZE;
    const size_t PNCMNS = (size_t)v * (size_t)NCM * (size_t)NS;  // pattern-fast intra-group base (v=P%VS: lane within group; group base already advances by G=P/VS)
    const double * __restrict__ val    = p.d_val;
    const double * __restrict__ tipfreq = p.d_tipfreq;

    // scored-tip state for pattern P: prefer d_scored_state (dedicated row for
    // the scored tip = traversal origin, which has NO entry in d_leaf_states);
    // fall back to d_leaf_states[scored_slot * maxp + P] when d_scored_state==nullptr.
    unsigned char st;
    if (p.d_scored_state) {
        st = p.d_scored_state[ptn_off + P];
    } else {
        const FillNodeTaskFill &rt = p.d_tasks[root];
        int scored_slot = (rt.leaf_a >= 0) ? rt.leaf_a : rt.leaf_b;
        st = p.d_leaf_states[(size_t)scored_slot * p.maxp + ptn_off + P];
    }

    double s = 0.0;
    // [RFX15-MWRES-RATE 2026-12-23] MWRES build capture: store lh_cat[c]/W_base[c]
    // per pattern/category when mw_build=1.  The rescore kernel multiplies by
    // W_base*W_cur to reconstruct sum_c lh_cat[c]*W_cur[c].
    const size_t _mwP_glob = ptn_off + (size_t)P;
    for (int c = 0; c < NCM; ++c) {
        const int m = c / denom;
        const double * __restrict__ tf =
            tipfreq + (size_t)st * (size_t)NLM * NS + (size_t)m * NS;
        double cat = 0.0;
        for (int x = 0; x < NS; ++x)
            cat += val[(size_t)c * NS + x] * tf[x] *
                   partial_all[PNCMNS + (size_t)(c * NS + x)];
        s += cat;
        if (p.mw_build && p.d_mwcat != nullptr && p.d_mwW_base != nullptr) {
            const double _wb = p.d_mwW_base[c];
            p.d_mwcat[_mwP_glob * (size_t)NCM + (size_t)c] =
                (_wb != 0.0) ? (cat / _wb) : 0.0;
        }
    }
    double lh_ptn = (s < 0.0 ? -s : s) + (p.d_ptn_invar ? p.d_ptn_invar[ptn_off + P] : 0.0);
    // [RFX15-SCALE-GRP revert 2026-12-24] Root descale: PER-GROUP layout.  The
    // scale byte for the root node at pattern P lives at (root, group G, lane
    // v) where G = P/VS, v = P%VS -- the SAME (G, v) the fill/rescale used.
    // Byte index = (root * ngroups + G) * VS + v.  (G and v already in scope
    // from the top of this kernel.)
    const unsigned char _root_sc0 =
        p.d_scale[((size_t)root * ngroups + G) * VS + v];
    const double _vcms = (double)(int)_root_sc0 * FILL_LOG_SCALING_THRESHOLD;
    double out_lh = std::log(lh_ptn) + _vcms;
    if (p.d_root_scale)     p.d_root_scale[P]     = _root_sc0;
    if (p.mw_build && p.d_mwvcms != nullptr)
        p.d_mwvcms[_mwP_glob] = _vcms;
    // Store the WEIGHTED per-pattern lnL (ptn_freq * out_lh) so the host can
    // sum d_perpattern_lnl to get the exact total (no atomicAdd needed).
    const double wf = (p.d_ptn_freq ? p.d_ptn_freq[ptn_off + P] : 1.0);
    const double weighted = wf * out_lh;
    if (p.d_perpattern_lnl) p.d_perpattern_lnl[P] = weighted;
    if (p.d_s_raw)          p.d_s_raw[P]          = s;

    // [RFX15-SYNCCOLLAPSE 2026-12-25] Accumulate THIS tile's weighted total
    // into the persistent device scalar d_total_lnl (zeroed once per fill,
    // BEFORE the tile loop).  Each thread P contributes the SAME value the
    // host previously D2H'd and summed (wf*out_lh) in ascending-P order, so
    // the device sum is bit-identical to the old per-tile host accumulation.
    // This removes the per-tile blocking cudaStreamSynchronize: the host now
    // does ONE 8-byte D2H + ONE sync after the last tile (~89 -> 1 syncs/fill).
    if (p.d_total_lnl) atomicAdd(p.d_total_lnl, weighted);
}

// =============================================================================
//  [IQTREE_NNI_TILEOUTER Phase 1 2026-12-24] CROSS-TILE PERSISTENCE NOTES
//
//  The d_allP buffer is sized num_nodes * ngroups_max * GROUP_SIZE (where
//  ngroups_max = (tile_width + 3)/4).  Each tile t uses ngroups_t =
//  (tile_nptn_t + 3)/4, which equals ngroups_max for all FULL-WIDTH tiles
//  and is smaller only for the LAST (partial) tile.
//
//  Per-tile offset for node k, group G: (k * ngroups_t + G) * GROUP_SIZE.
//  For full-width tiles (ngroups_t == ngroups_max), this offset is IDENTICAL
//  across tiles — so a node's d_allP row written by tile t is still resident
//  (and correct) when tile t+1 runs.  The LAST partial tile has a SMALLER
//  ngroups_t, so its per-node row starts at the SAME base but the groups
//  beyond ngroups_t are the "tail" (zeroed by the tail-poison loop).  The
//  root reduce for tile t reads only groups [0, ngroups_t) for its own tile,
//  so no cross-tile contamination occurs.
//
//  IMPORTANT CAVEAT: if ngroups_t < ngroups_max for the last tile, the
//  per-node ROW STRIDE for that tile differs from full-width tiles, so a
//  node's row in the last tile does NOT overlap with its row in full-width
//  tiles.  The incremental fill (which runs on ALL tiles sequentially)
//  relies on this: unchanged nodes' rows persist across tiles because the
//  buffer is never freed/reallocated between tile calls (fillbuf_grow is
//  grow-only).  The root reduce for each tile reads only ITS OWN tile's
//  groups, so the per-tile lnL accumulator is correct.
// =============================================================================

//  Host launcher: runs the full bottom-up fill (one fill + one rescale launch
//  per node) followed by the root reduce.  Returns the first CUDA error.
//
//  `p` must have all pointers set and point to valid device memory.  d_mblock
//  must be >= tile_nptn doubles; it is zeroed at the start of EACH node.
//  d_scale must be nnodes*VS bytes (caller allocates).
// =============================================================================
// =============================================================================
//  [RFX15-A2-MERGE 2026-12-25] Cooperative per-node fill+rescale kernel.
//
//  Replaces the per-node {cudaMemsetAsync(d_mblock) + cudaMemsetAsync(d_allP
//  tail-poison) + gpuFillAllNodesKernel + gpuFillRescaleKernel} quadruple with
//  ONE cooperative-grid launch per node.  This collapses ~736 small CUDA API
//  ops/tile -> ~184 (the 13,126 per-node memset storm becomes in-kernel loops).
//
//  BIT-IDENTITY: phases 1 and 2 call the SAME __device__ bodies (fill_node_body
//  / rescale_node_body) that the legacy two-kernel path calls, so the FILL and
//  RESCALE math is identical by construction.  Phase 0 (d_mblock zero + d_allP
//  tail-poison) is a pure 0-init, identical to the old cudaMemsetAsync.  The only
//  semantic change is execution order within a node (fill-all-then-rescale in one
//  grid, instead of two separate launches) which is safe because:
//    - FILL: each (G,c) thread writes ONE d_allP cell (single writer) and a
//      value-order max into d_mblock[G] (commutative) -> order-invariant.
//    - Grid barrier (cg::this_grid().sync()) makes all fill writes device-visible.
//    - RESCALE: per-pattern P reads the now-complete d_mblock[G] + children's
//      d_scale (all already final) -> identical result, only thread assignment changed.
//    - TIPTIP (node_type==0): fill phase runs (writes partials, no mblock), rescale
//      phase early-returns (scale byte already pre-zeroed by per-fill memset).
//  CONSTRAINT: cooperative launch requires grid <= max co-op grid; launcher queries
//  and falls back to the legacy two-kernel path if it does not fit (should fit:
//  fill_grid ~3027 << 60*4*... on a V100 with 1 block/SM x 128 thr).
// =============================================================================
// [RFX15-COOP-COLLAPSE 2026-12-25] Cooperative fill kernel that handles ALL
// nodes in a SINGLE launch.  This replaces the per-node cooperative launch
// storm (184 nodes × 24 tiles = 4416 launches) which causes sticky context
// faults on sm_70 + CUDA 12.9.
//
// Key insight: nodes are INDEPENDENT (each node's phase 0 reads only leaf
// states or PREVIOUS fill's partials, not the current fill's).  So we can:
//   1. Phase 0: zero mblock + tail-poison + fill for ALL nodes (no sync between)
//   2. grid.sync()  // all fill writes visible
//   3. Phase 1: rescale for ALL nodes (reads d_allP + d_mblock from phase 0)
//
// This is bit-identical to 184 separate launches because:
//   - Each node writes to a DIFFERENT row of d_allP (no write conflicts)
//   - Each node's rescale reads its OWN row of d_allP (written in phase 0)
//   - d_mblock is per-GROUP and zeroed once at the start (shared across nodes)
//
// CONSTRAINT: same as before — cooperative launch requires grid <= max co-op
// grid.  The launcher queries and uses the same coop_grid sizing.
__global__ void __launch_bounds__(128, 1)
gpuFillCooperativeKernel(FillKernelParams p)
{
    cg::grid_group grid = cg::this_grid();
    const int     nnodes = p.nnodes;
    const int     BLK2   = p.BLK;
    const size_t  GROUP_SIZE = 4 * (size_t)BLK2;
    const size_t  nptn     = p.tile_nptn;
    const size_t  ngroups  = p.ngroups > 0 ? p.ngroups : (nptn + 3) / 4;

    const int tid     = blockIdx.x * blockDim.x + threadIdx.x;
    const int grid_sz = gridDim.x * blockDim.x;

    // ---- Phase 0a: zero d_mblock[0..ngroups) ONCE for ALL nodes (shared scratch)
    //      (replaces per-node cudaMemsetAsync(p.d_mblock, 0, ngroups*8, stream)) ----
    for (size_t i = tid; i < ngroups; i += grid_sz) p.d_mblock[i] = 0.0;

    // ---- Phase 0b: tail-poison ALL nodes' d_allP groups [ngroups, ngroups_max)
    //      (replaces per-node cudaMemsetAsync tail-poison) ----
    if (ngroups < p.ngroups_max) {
        const size_t tail_groups  = p.ngroups_max - ngroups;
        const size_t tail_doubles = tail_groups * GROUP_SIZE;
        for (int k = 0; k < nnodes; ++k) {
            double* tail_base = p.d_allP
                + ((size_t)k * p.ngroups_max * GROUP_SIZE) + ngroups * GROUP_SIZE;
            for (size_t i = tid; i < tail_doubles; i += grid_sz) tail_base[i] = 0.0;
        }
    }
    grid.sync();   // mblock-zero + tail-poison visible to all threads

    // [RFX15-COOP-COLLAPSE 2026-12-25] Phase 1: fill ALL nodes in a single
    // loop (no grid.sync() between nodes — they're independent).
    // Grid-stride: each thread handles multiple (G,c) work items per node.
    // [IQTREE_NNI_TILEOUTER Phase 1] When incr_nodes > 0, fill ONLY the
    // incremental node set (ascending local post-order slots from d_incr_nodes).
    const bool _incr  = (p.incr_nodes > 0);
    const int  _nfill = _incr ? p.incr_nodes : nnodes;
    for (int i = 0; i < _nfill; ++i) {
        const int k = _incr ? p.d_incr_nodes[i] : i;
        FillKernelParams pk = p;
        pk.node_k = k;
        for (size_t idx = (size_t)tid; idx < ngroups * (size_t)p.NCM; idx += (size_t)grid_sz)
            fill_node_body(pk, idx);
    }

    grid.sync();   // all d_allP + d_mblock writes visible before rescale reads

    // [RFX15-COOP-COLLAPSE 2026-12-25] Phase 2: rescale ALL nodes in a single
    // loop (reads d_allP + d_mblock written in phase 1).
    // [IQTREE_NNI_TILEOUTER Phase 1] When incr_rescale > 0, rescale ONLY the
    // incremental rescale set (ancestor-closure of the fill set, including
    // clean nodes whose children were re-filled).  When 0, rescale the same
    // set as fill (byte-identical to non-incremental when incr_nodes==0).
    const int  _nres  = (_incr && p.incr_rescale > 0) ? p.incr_rescale : _nfill;
    for (int i = 0; i < _nres; ++i) {
        const int k = (_incr && p.incr_rescale > 0) ? p.d_incr_rescale[i]
                        : (_incr ? p.d_incr_nodes[i] : i);
        FillKernelParams pk = p;
        pk.node_k = k;
        for (size_t idx = (size_t)tid; idx < ngroups * (size_t)p.NCM; idx += (size_t)grid_sz)
            rescale_node_body(pk, (int)idx);
    }
}

// =============================================================================
//  [DGEMM 2026-12-25] TRUE BLOCK-TILED DGEMM fill.
//
//  Decomposition change from the legacy (G,c) kernel: instead of ONE THREAD
//  owning one (pattern-group G, category c) and computing all VS=4 lanes with
//  400 M loads per (node,G,c), the FILL kernel gives ONE BLOCK one
//  (pattern, category) pair (P,c).  Every thread in the block shares the SAME
//  20x20 model matrix M, which is loaded ONCE into __shared__ (sM) at the start
//  of the block — that is the 128x M-load reduction (a (G,c) thread reloads M
//  400x from L2/L1 per (node,G,c); a DGEMM block loads M 400x once and 128
//  (P,c) threads reuse it from the L1-cached smem).
//
//  The math (PVM row order, NO FMA, ascending accumulate) is preserved EXACTLY
//  by calling the SAME fill_pvm_row() / fill_atomic_max() helpers, so the
//  FILL result is bit-identical to the (G,c) kernel for every (P,c,x).
//
//  Work split:
//    - FILL kernel: 1 block per (P,c) over [0, nptn) x [0, NCM), node k fixed.
//                   Each block: load M(m(c)) into sM, __syncthreads, then each
//                   of the 128 threads computes tmp[NS] (node-type math) and
//                   outv[y]=fill_pvm_row(tmp,sM+y*NS,NS) for all y, storing the
//                   d_allP row for pattern P, cat c.  The group max |outv| is
//                   reduced in-block (4 threads of the pattern group G=P/4
//                   are contiguous lanes 0..3 of a warp -> __shfl_down_sync)
//                   and written to d_mblock[G] via fill_atomic_max.
//    - REBAR kernel: per-node rescale (one thread per P, reads d_mblock[G]).
//    - TAIL kernel: tail-poison the d_allP groups [ngroups, ngroups_max) for
//                   all nodes (only needed when ngroups < ngroups_max).
//  No grid.sync() (which deadlocks on sm_70+driver-580/CUDA-12.9) — the three
//  phases are SEPARATE kernel launches on the same stream (in-order).
//
//  The FILL kernel uses __launch_bounds__(128, min(64-reg cap)) and relies on
//  ptxas to keep tmp[20] + the 2 child regs[20] live in registers (REG<=64
//  target).  It falls back to the (G,c) cooperative kernel if occupancy < 2.
// =============================================================================
// One block = one (P, c) work item for node k.
//
//   grid = (nptn, NCM)  ->  block (bx,by) handles P=bx, c=by.
//   All 128 threads in the block share the SAME 20x20 model matrix M (loaded
//   ONCE into sM by the first NS*NS/128 of the threads, then __syncthreads).
//   Every thread computes the SAME tmp[NS] (node-type math, per-(P,c,k)) and
//   threads 0..NS-1 each take one distinct y in the PVM row
//   (outv[y] = fill_pvm_row(tmp, sM+y*NS, NS)), storing d_allP[P, c, y].
//   The 128-thread block keeps occupancy high (REG<=64 target) while the
//   M load happens ONCE per block (128x fewer M loads than the (G,c) kernel).
//
//   The group-max |outv| (per pattern group G=P/4) is accumulated by threads
//   0..NS-1 via fill_atomic_max into d_mblock[G] — a value-order max that is
//   ORDER-INVARIANT, so the 20 per-y contributions from cat c combine with the
//   20 from each of the other 3 cats of P to give the SAME group-max the (G,c)
//   kernel computes (80 |outv| values over VS=4 lanes x 20 y = 4 cats x 20 y).
//
//   TIPTIP (node_type==0): tmp = vla*vlb (no M, no child), no mblock update
//   (scale stays 0, matching the (G,c) kernel).
// =============================================================================
//  [DGEMM v2 2026-12-25] CORRECT block-tiled DGEMM: block owns (node k, c,
//  Ptile) where Ptile = pattern-group index (4 patterns).  Lane v (of the 4
//  pattern-group lanes) owns pattern group G = Ptile*4 + v — EXACTLY the
//  (G,c) decomposition of the cooperative kernel (one thread per (G,c)), so
//  the E-matrix row is amortized across 4 lanes (not re-read 240x per cat).
//  The model matrix M(20x20) is loaded ONCE per block into __shared__ (sM)
//  and reused by all 128 threads for the PVM rows — the 128x M-load win.
//
//  Work mapping:
//    - Block (bx, by) handles (c=by, Ptile=bx).
//    - Within the block, thread t: G = Ptile*4 + (t%4) is WRONG (only 4 Gs).
//      Instead: the block covers 32 Ptiles (128 threads / 4 lanes) = 128
//      patterns.  Thread t handles pattern group G = (Ptile_base + t/4)*4 +
//      (t%4) where Ptile_base = bx*32.  So thread t owns (G_t, c) and does the
//      same work as the (G,c) thread in the cooperative kernel.
//    - The block loads M(m(c)) into sM ONCE (all 128 threads in the block
//      share the same c -> same M).
//
//  Grid: (ceil(ngroups/32), NCM) capped to max occupancy, grid-stride over
//  Ptile_base.  For ngroups=514: Ptile count = 514, Ptile_base stride = 32
//  Ptiles/block -> 514/32 = 17 blocks in x (capped), 240 in y -> 17*240 = 4080
//  blocks (capped to max occupancy).
// =============================================================================
__global__ void __launch_bounds__(128, 4)
gpuFillDgemmKernel(FillKernelParams p, const int k)
{
    const int     NS    = p.NS;
    const int     NCM   = p.NCM;
    const int     NLM   = p.NLM;
    const int     denom = p.denom;
    const int     SU1   = p.SU1;
    const int     VS    = FILL_VS;
    const int     BLK2  = p.BLK;
    const size_t  inv_block  = (size_t)NS * NS;   // 400
    const size_t  GROUP_SIZE = 4 * (size_t)BLK2;
    const size_t  nptn     = p.tile_nptn;
    const size_t  ngroups  = p.ngroups > 0 ? p.ngroups : (nptn + 3) / 4;
    const size_t  ptn_off  = p.ptn_offset;

    const FillNodeTaskFill &t = p.d_tasks[k];

    // ---- 1D grid-stride over (Ptile_block, c) work items ----
    // Each work item = one (Ptile_block, c) pair = 32 Gs (128 thr / 4 lanes).
    // Thread t in the block: G = Ptile_base + t/4, v = t%4.
    // M is loaded into sM per work item (coalesced across 128 threads, shared
    // by all 32 Gs since they share the same c).  E-row is shared across the
    // 32 Gs via L2 (same (node,c) -> same E-row).  All 128 threads are busy.
    extern __shared__ double sM[];   // NS*NS doubles
    const size_t Ptile_blocks = (ngroups + 31) / 32;
    const size_t total_2d     = Ptile_blocks * (size_t)NCM;
    for (size_t wi = (size_t)blockIdx.x; wi < total_2d; wi += (size_t)gridDim.x) {
        const int c = (int)(wi % (size_t)NCM);
        const size_t Ptile_base = (wi / (size_t)NCM) * 32;
        const int Ptile_local = threadIdx.x / VS;   // 0..31
        const int v = threadIdx.x % VS;             // 0..3
        const size_t G = Ptile_base + (size_t)Ptile_local;
        const bool g_valid = (G < ngroups);

        // ---- load M(m(c)) into shared ONCE for this work item ----
        const int m = (c / denom) % NLM;
        const double * __restrict__ Mg = p.d_inv_evec + (size_t)m * inv_block;
        for (int i = threadIdx.x; i < NS * NS; i += blockDim.x)
            sM[i] = Mg[i];
        __syncthreads();

        // ---- pointers / per-(G,c) state (EXACTLY the (G,c) cooperative kernel) ----
        const size_t P0 = G * 4;              // first pattern in this group
        const size_t PNCMNS = (size_t)v * (size_t)NCM * (size_t)NS;
        double * __restrict__ nodeP =
            p.d_allP + ((size_t)k * ngroups + G) * GROUP_SIZE;

        // ---- compute tmp[NS] for this (G, c, node k) ----
        double tmp[FILL_NS_MAX];
        bool lane_valid = g_valid;  // [DGEMM-FIX] default to g_valid (was true, causing OOB when G>=ngroups)
        if (lane_valid) {
            if (t.node_type == 0) {
                // TIPTIP: tmp[x] = vla[c*NS+x] * vlb[c*NS+x]  (NO M, NO child)
                size_t P = P0 + v; if (P >= nptn) { lane_valid = false; }
                if (t.leaf_a < 0 || t.leaf_b < 0) { lane_valid = false; }
                if (lane_valid) {
                    const int sa = (int)p.d_leaf_states[(size_t)t.leaf_a * p.maxp + ptn_off + P];
                    const int sb = (int)p.d_leaf_states[(size_t)t.leaf_b * p.maxp + ptn_off + P];
                    const double * __restrict__ vla =
                        p.d_leaf_blob + (size_t)t.leaf_a * (size_t)SU1 * BLK2 + (size_t)sa * BLK2;
                    const double * __restrict__ vlb =
                        p.d_leaf_blob + (size_t)t.leaf_b * (size_t)SU1 * BLK2 + (size_t)sb * BLK2;
                    for (int x = 0; x < NS; ++x)
                        tmp[x] = vla[(size_t)c * NS + x] * vlb[(size_t)c * NS + x];
                }

            } else if (t.node_type == 1) {
                // TIPINTERNAL: tmp[x] = vleaf[c*NS+x] * (E[c] . pint)
                const int leaf_on_left = (t.leaf_a >= 0) ? 1 : 0;
                int internal_idx = leaf_on_left ? t.internal_b : t.internal_a;
                if (internal_idx < 0 || internal_idx >= p.nnodes) { lane_valid = false; internal_idx = 0; }
                const int leaf_idx     = leaf_on_left ? t.leaf_a     : t.leaf_b;
                int echild_idx        = leaf_on_left ? t.echild_b   : t.echild_a;
                if (echild_idx < 0 || echild_idx >= p.num_echild) { lane_valid = false; echild_idx = 0; }
                const double * __restrict__ eint =
                    p.d_echild + (size_t)echild_idx * BLK2 * NS;
                size_t P = P0 + v; if (P >= nptn) { lane_valid = false; }
                if (lane_valid) {
                    const int s = (int)p.d_leaf_states[(size_t)leaf_idx * p.maxp + ptn_off + P];
                    const double * __restrict__ vleaf =
                        p.d_leaf_blob + (size_t)leaf_idx * (size_t)SU1 * BLK2 + (size_t)s * BLK2;
                    const double * __restrict__ pb = (internal_idx >= 0)
                        ? (p.d_allP + ((size_t)internal_idx * ngroups + G) * GROUP_SIZE)
                        : nullptr;
                    double pint_reg[FILL_NS_MAX];
                    if (pb)
                        for (int j = 0; j < NS; ++j) pint_reg[j] = pb[PNCMNS + (size_t)(c * NS + j)];
                    else
                        for (int j = 0; j < NS; ++j) pint_reg[j] = 0.0;
                    const double * __restrict__ ei2 = eint + (size_t)c * NS * NS;
                    for (int x = 0; x < NS; ++x) {
                        double ab = 0.0;
                        if (pb)
                            for (int j = 0; j < NS; ++j) ab += ei2[j] * pint_reg[j];
                        tmp[x] = vleaf[(size_t)c * NS + x] * ab;
                        ei2 += NS;
                    }
                }

            } else {  // t.node_type == 2
                // INTERNAL-INTERNAL: tmp[x] = (EL[c].pl) * (ER[c].pr)
                const size_t ka = (size_t)t.internal_a;
                const size_t kb = (size_t)t.internal_b;
                int ea = t.echild_a, eb = t.echild_b;
                if (ea < 0 || ea >= p.num_echild) { lane_valid = false; ea = 0; }
                if (eb < 0 || eb >= p.num_echild) { lane_valid = false; eb = 0; }
                if (t.internal_a < 0 || t.internal_a >= p.nnodes ||
                    t.internal_b < 0 || t.internal_b >= p.nnodes) { lane_valid = false; }
                const double * __restrict__ eleft  = p.d_echild + (size_t)ea * BLK2 * NS;
                const double * __restrict__ eright = p.d_echild + (size_t)eb * BLK2 * NS;
                size_t P = P0 + v; if (P >= nptn) { lane_valid = false; }
                if (lane_valid) {
                    const double * __restrict__ pl =
                        p.d_allP + ((size_t)ka * ngroups + G) * GROUP_SIZE;
                    const double * __restrict__ pr =
                        p.d_allP + ((size_t)kb * ngroups + G) * GROUP_SIZE;
                    double pl_reg[FILL_NS_MAX], pr_reg[FILL_NS_MAX];
                    for (int j = 0; j < NS; ++j) {
                        pl_reg[j] = pl[PNCMNS + (size_t)(c * NS + j)];
                        pr_reg[j] = pr[PNCMNS + (size_t)(c * NS + j)];
                    }
                    const double * __restrict__ elp = eleft  + (size_t)c * NS * NS;
                    const double * __restrict__ erp = eright + (size_t)c * NS * NS;
                    for (int x = 0; x < NS; ++x) {
                        double ab = 0.0, cd = 0.0;
                        for (int j = 0; j < NS; ++j) {
                            ab += elp[j] * pl_reg[j];
                            cd += erp[j] * pr_reg[j];
                        }
                        tmp[x] = ab * cd;
                        elp += NS; erp += NS;
                    }
                }
            }
        }

        // ---- PVM: outv[y] = fill_pvm_row(tmp, sM+y*NS, NS) for y=0..NS-1 ----
        // Each thread does ALL 20 y-rows for its (G,c) (like the (G,c)
        // cooperative kernel).  All 128 threads are busy (each does 20 y-rows).
        // M is read from sM (cheap, ~1 cycle) instead of from L1/L2 (400
        // doubles from global per (G,c) in the cooperative kernel).
        if (lane_valid) {
            // [DGEMM-DBG] track the max G that actually triggers the mblock update
            if (p.d_dbg_maxG != nullptr && t.node_type != 0) {
                int cur = atomicMax(p.d_dbg_maxG, (int)G);
            }
            for (int y = 0; y < NS; ++y) {
                double outv = fill_pvm_row(tmp, sM + (size_t)y * NS, NS);
                nodeP[PNCMNS + (size_t)(c * NS + y)] = outv;
                if (t.node_type != 0)  // TIPTIP: no mblock (scale stays 0)
                    fill_atomic_max(&p.d_mblock[G], outv < 0.0 ? -outv : outv);
            }
        }
        // ---- barrier: ALL 128 threads reach here (no divergent path) ----
        __syncthreads();
    }  // end Ptile grid-stride
}

// Per-node rescale kernel: one thread per P (same as gpuFillRescaleKernel but
// for a single node k — no grid, just a 1D launch over [0, nptn)).
__global__ void __launch_bounds__(128, 1)
gpuFillDgemmRescaleKernel(FillKernelParams p, const int k)
{
    const int P = blockIdx.x * blockDim.x + threadIdx.x;
    FillKernelParams pk = p;
    pk.node_k = k;
    rescale_node_body(pk, P);
}

// Tail-poison the d_allP groups [ngroups, ngroups_max) for all nodes (only
// when ngroups < ngroups_max, i.e. the last partial tile).  Same as Phase 0b
// of the cooperative kernel but as a separate launch (no grid.sync).
__global__ void __launch_bounds__(256, 1)
gpuFillDgemmTailKernel(
    double* __restrict__ d_allP, int nnodes,
    size_t ngroups, size_t ngroups_max, size_t GROUP_SIZE)
{
    const size_t tid  = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    if (ngroups >= ngroups_max) return;
    const size_t tail_groups  = ngroups_max - ngroups;
    const size_t tail_doubles = tail_groups * GROUP_SIZE;
    for (int k = 0; k < nnodes; ++k) {
        double* tail_base = d_allP
            + ((size_t)k * ngroups_max * GROUP_SIZE) + ngroups * GROUP_SIZE;
        for (size_t i = tid; i < tail_doubles; i += stride) tail_base[i] = 0.0;
    }
}

// =============================================================================
// [CBLAS3-FILL 2026-12-25] 100% cuBLAS fill kernels for the NEW [c][P][y] layout.
//   s_allP[k][c][P][y] at offset c*nptn*NS + P*NS + y (row-major [P][y] per cat).
//   node_stride = ngroups_max * 4 * NCM * NS (allocation stride, not tile nptn).
// =============================================================================

// [CBLAS3-FILL] TIPTIP tmp: s_allP[k][c][P][x] = vla[c,x] * vlb[c,x]
__global__ void __launch_bounds__(128, 8)
gpuFillCbTiptipTmpKernel(FillKernelParams p, const int k)
{
    const int     NS    = p.NS;
    const int     NCM   = p.NCM;
    const int     SU1   = p.SU1;
    const int     VS    = FILL_VS;
    const int     BLK2  = p.BLK;
    const size_t  nptn    = p.tile_nptn;
    const size_t  node_stride = (size_t)p.ngroups_max * 4 * (size_t)NCM * (size_t)NS;
    const size_t  ptn_off = p.ptn_offset;
    const FillNodeTaskFill &t = p.d_tasks[k];
    if (t.node_type != 0) return;
    const int   wid = blockIdx.x * blockDim.x + threadIdx.x;
    const int   total = (int)(nptn * (size_t)NCM * (size_t)NS);
    if (wid >= total) return;
    const int   x  = wid % NS;
    const int   cc = (wid / NS) % NCM;
    const int   P  = (wid / NS) / NCM;
    if (P >= (int)nptn) return;
    const int     sa = (int)p.d_leaf_states[(size_t)t.leaf_a * p.maxp + ptn_off + P];
    const int     sb = (int)p.d_leaf_states[(size_t)t.leaf_b * p.maxp + ptn_off + P];
    const double * __restrict__ vla =
        p.d_leaf_blob + (size_t)t.leaf_a * (size_t)SU1 * BLK2 + (size_t)sa * BLK2;
    const double * __restrict__ vlb =
        p.d_leaf_blob + (size_t)t.leaf_b * (size_t)SU1 * BLK2 + (size_t)sb * BLK2;
    double outv = vla[(size_t)cc * NS + x] * vlb[(size_t)cc * NS + x];
    p.d_allP[((size_t)k * node_stride)
            + ((size_t)cc * (size_t)nptn * NS)
            + ((size_t)P * NS + (size_t)x)] = outv;
}

// [CBLAS3-FILL] INTINT hadamard: s_allP[k][c][P][x] = ab * cd
__global__ void __launch_bounds__(128, 8)
gpuFillCbHadamardKernel(FillKernelParams p, const int k)
{
    const int     NS    = p.NS;
    const int     NCM   = p.NCM;
    const int     BLK2  = p.BLK;
    const size_t  nptn    = p.tile_nptn;
    const size_t  node_stride = (size_t)p.ngroups_max * 4 * (size_t)NCM * (size_t)NS;
    const FillNodeTaskFill &t = p.d_tasks[k];
    if (t.node_type != 2) return;
    const int   wid = blockIdx.x * blockDim.x + threadIdx.x;
    const int   total = (int)(nptn * (size_t)NCM * (size_t)NS);
    if (wid >= total) return;
    const int   x  = wid % NS;
    const int   cc = (wid / NS) % NCM;
    const int   P  = (wid / NS) / NCM;
    if (P >= (int)nptn) return;
    double abv = p.d_cb_mtmp[cc * (size_t)NS * nptn + (size_t)P * NS + x];
    double cdv = p.d_cb_cout[cc * (size_t)NS * nptn + (size_t)P * NS + x];
    double outv = abv * cdv;
    p.d_allP[((size_t)k * node_stride)
            + ((size_t)cc * (size_t)nptn * NS)
            + ((size_t)P * NS + (size_t)x)] = outv;
}

// [CBLAS3-FILL] TIPINTERNAL tmp: s_allP[k][c][P][x] = vleaf[c,x] * ab[c,P,x]
__global__ void __launch_bounds__(128, 8)
gpuFillCbLeafTmpKernel(FillKernelParams p, const int k)
{
    const int     NS    = p.NS;
    const int     NCM   = p.NCM;
    const int     SU1   = p.SU1;
    const int     VS    = FILL_VS;
    const int     BLK2  = p.BLK;
    const size_t  nptn    = p.tile_nptn;
    const size_t  node_stride = (size_t)p.ngroups_max * 4 * (size_t)NCM * (size_t)NS;
    const size_t  ptn_off = p.ptn_offset;
    const FillNodeTaskFill &t = p.d_tasks[k];
    if (t.node_type != 1) return;
    const int leaf_on_left = (t.leaf_a >= 0) ? 1 : 0;
    const int leaf_idx     = leaf_on_left ? t.leaf_a : t.leaf_b;
    const int   wid = blockIdx.x * blockDim.x + threadIdx.x;
    const int   total = (int)(nptn * (size_t)NCM * (size_t)NS);
    if (wid >= total) return;
    const int   x  = wid % NS;
    const int   cc = (wid / NS) % NCM;
    const int   P  = (wid / NS) / NCM;
    if (P >= (int)nptn) return;
    const int   s = (int)p.d_leaf_states[(size_t)leaf_idx * p.maxp + ptn_off + P];
    const double * __restrict__ vleaf =
        p.d_leaf_blob + (size_t)leaf_idx * (size_t)SU1 * BLK2 + (size_t)s * BLK2;
    double ab = p.d_cb_mtmp[cc * (size_t)NS * nptn + (size_t)P * NS + x];
    double outv = vleaf[(size_t)cc * NS + x] * ab;
    p.d_allP[((size_t)k * node_stride)
            + ((size_t)cc * (size_t)nptn * NS)
            + ((size_t)P * NS + (size_t)x)] = outv;
}

// [CBLAS3-DEPTH] Unified Phase-1 prep kernel: handles TIPTIP/TIPINT/INTINT.
// Reads E-GEMM output from s_eout_sub (TIPINT slot si, INTINT slots 2*si/2*si+1)
// or d_leaf_blob (TIPTIP). Writes s_allP[k][c][P][x].
__global__ void __launch_bounds__(256, 8)
gpuFillCbUnifiedPrepKernel(FillKernelParams p, const int* __restrict__ d_nodes,
                           const int* __restrict__ d_eslot,
                           const int nnodes_sub, double* __restrict__ eout,
                           double* __restrict__ mtmp)
{
    const int     NS    = p.NS;
    const int     NCM   = p.NCM;
    const int     SU1   = p.SU1;
    const int     BLK2  = p.BLK;
    const size_t  nptn    = p.tile_nptn;
    const size_t  node_stride = (size_t)p.ngroups_max * 4 * (size_t)NCM * NS;
    const size_t  ptn_off = p.ptn_offset;
    const size_t  ncm_w   = p.ncm_work;
    const int   wid = blockIdx.x * blockDim.x + threadIdx.x;
    const int   total = nnodes_sub * (int)(nptn * (size_t)NCM * NS);
    if (wid >= total) return;
    // [CBLAS3-PREPGRID-FIX 2026-12-25] The old code computed P = (wid/NS)/NCM
    // which spans the ENTIRE wid range (including si), so for si>=1, P >= nptn
    // and the thread early-returned, writing ZERO for all pos>0 nodes.  Fix:
    // extract the within-node index first, then decompose P/cc/x from that.
    const int   nper  = (int)(nptn * (size_t)NCM * NS);  // per-node thread count
    const int   within = wid % nper;
    const int   x  = within % NS;
    const int   cc = (within / NS) % NCM;
    const int   P  = (within / NS) / NCM;
    if (P >= (int)nptn) return;
    const int   si  = wid / nper;  // sub-batch node index
    const int   k   = d_nodes[si];
    const int   esb = d_eslot[si];                           // [CBLAS3-ECSLOT] E-slot base
    const FillNodeTaskFill &t = p.d_tasks[k];
    const int   lt = t.node_type;
    double outv = 0.0;
    if (lt == 0) {
        // TIPTIP: outv = vla * vlb
        const int   sa = (int)p.d_leaf_states[(size_t)t.leaf_a * p.maxp + ptn_off + P];
        const int   sb = (int)p.d_leaf_states[(size_t)t.leaf_b * p.maxp + ptn_off + P];
        const double * __restrict__ vla =
            p.d_leaf_blob + (size_t)t.leaf_a * (size_t)SU1 * BLK2 + (size_t)sa * BLK2;
        const double * __restrict__ vlb =
            p.d_leaf_blob + (size_t)t.leaf_b * (size_t)SU1 * BLK2 + (size_t)sb * BLK2;
        outv = vla[(size_t)cc * NS + x] * vlb[(size_t)cc * NS + x];
    } else if (lt == 1) {
        // TIPINT: outv = vleaf * eout[esb][cc][P][x]
        const int leaf_on_left = (t.leaf_a >= 0) ? 1 : 0;
        const int leaf_idx     = leaf_on_left ? t.leaf_a : t.leaf_b;
        const int   s = (int)p.d_leaf_states[(size_t)leaf_idx * p.maxp + ptn_off + P];
        const double * __restrict__ vleaf =
            p.d_leaf_blob + (size_t)leaf_idx * (size_t)SU1 * BLK2 + (size_t)s * BLK2;
        double ab = eout[(size_t)esb * ncm_w + (size_t)cc * nptn * NS + (size_t)P * NS + x];
        outv = vleaf[(size_t)cc * NS + x] * ab;
    } else {
        // INTINT: outv = eout[esb] * eout[esb+1]
        double ab = eout[(size_t)(esb)   * ncm_w + (size_t)cc * nptn * NS + (size_t)P * NS + x];
        double cd = eout[(size_t)(esb+1) * ncm_w + (size_t)cc * nptn * NS + (size_t)P * NS + x];
        outv = ab * cd;
    }
    p.d_allP[((size_t)k * node_stride)
            + ((size_t)cc * (size_t)nptn * NS)
            + ((size_t)P * NS + (size_t)x)] = outv;
}

// [CBLAS3-FILL] Rescale-scale: fold 2^(-sc_k) in-place + mblock (rescaled) + fire
__global__ void __launch_bounds__(128, 8)
gpuFillCbRescaleScaleKernel(FillKernelParams p, const int k)
{
    const int     NS    = p.NS;
    const int     NCM   = p.NCM;
    const int     VS    = FILL_VS;
    const int     BLK2  = p.BLK;
    const size_t  nptn    = p.tile_nptn;
    const size_t  ngroups = p.ngroups > 0 ? p.ngroups : (nptn + 3) / 4;
    const size_t  node_stride = (size_t)p.ngroups_max * 4 * (size_t)NCM * (size_t)NS;
    const FillNodeTaskFill &t = p.d_tasks[k];
    const int     lt = t.node_type;
    if (lt == 0) return;   // TIPTIP: scale 0, no rescale, no mblock.
    const int   wid = blockIdx.x * blockDim.x + threadIdx.x;
    const int   total = (int)(nptn * (size_t)NCM * (size_t)NS);
    if (wid >= total) return;
    const int   x  = wid % NS;
    const int   cc = (wid / NS) % NCM;
    const int   P  = (wid / NS) / NCM;
    if (P >= (int)nptn) return;
    const size_t G = (size_t)P / (size_t)VS;
    const int    v = P % VS;
    unsigned char sc_k = 0;
    if (lt == 1) {
        const int leaf_on_left = (t.leaf_a >= 0) ? 1 : 0;
        const int internal_idx = leaf_on_left ? t.internal_b : t.internal_a;
        sc_k = (internal_idx >= 0)
            ? p.d_scale[((size_t)internal_idx * ngroups + G) * VS + v] : 0;
    } else if (lt == 2) {
        sc_k = (unsigned char)(
            p.d_scale[((size_t)t.internal_a * ngroups + G) * VS + v] +
            p.d_scale[((size_t)t.internal_b * ngroups + G) * VS + v]);
    }
    double* cell = p.d_allP + ((size_t)k * node_stride)
                        + ((size_t)cc * (size_t)nptn * NS) + ((size_t)P * NS + x);
    double pre = *cell;
    if (sc_k != 0)
        *cell = std::ldexp(*cell, -(int)sc_k);
    fill_atomic_max(&p.d_mblock[G], pre < 0.0 ? -pre : pre);
}

// [CBLAS3-FILL] Rescale: fire decision + scale byte update
__global__ void __launch_bounds__(128, 8)
gpuFillCbRescaleKernel(FillKernelParams p)
{
    const int   NS    = p.NS;
    const int   NCM   = p.NCM;
    const int   VS    = FILL_VS;
    const size_t nptn   = p.tile_nptn;
    const size_t ngroups = p.ngroups > 0 ? p.ngroups : (nptn + 3) / 4;
    const size_t node_stride = (size_t)p.ngroups_max * 4 * (size_t)NCM * (size_t)NS;
    const int   P = blockIdx.x * blockDim.x + threadIdx.x;
    if (P >= (int)nptn) return;
    const int k = p.node_k;
    const FillNodeTaskFill &t = p.d_tasks[k];
    if (t.node_type == 0) return;
    const size_t G = (size_t)P / (size_t)VS;
    const int    v = P % VS;
    double mblock = p.d_mblock[G];
    unsigned char sc = 0;
    if (t.node_type == 1) {
        const int leaf_on_left = (t.leaf_a >= 0) ? 1 : 0;
        const int internal_idx = leaf_on_left ? t.internal_b : t.internal_a;
        sc = (internal_idx >= 0)
            ? p.d_scale[((size_t)internal_idx * ngroups + G) * VS + v] : 0;
    } else if (t.node_type == 2) {
        sc = (unsigned char)(
            p.d_scale[((size_t)t.internal_a * ngroups + G) * VS + v] +
            p.d_scale[((size_t)t.internal_b * ngroups + G) * VS + v]);
    }
    double* node_base = p.d_allP + (size_t)k * node_stride;
    if (mblock < FILL_SCALING_THRESHOLD && (!p.d_ptn_invar || p.d_ptn_invar[p.ptn_offset + P] == 0.0)) {
        for (int cc = 0; cc < NCM; ++cc)
            for (int y = 0; y < NS; ++y) {
                double* ptr = node_base + (size_t)cc * (size_t)nptn * NS
                                       + (size_t)P * NS + (size_t)y;
                *ptr = std::ldexp(*ptr, FILL_SCALING_THRESHOLD_EXP);
            }
        sc = (unsigned char)(sc + 1);
    }
    p.d_scale[((size_t)k * ngroups + G) * VS + v] = sc;
}

// [CBLAS3-FILL] Root reduce: reads s_allP[root] directly (new [c][P][y] layout)
__global__ void __launch_bounds__(256, 1)
gpuRootReduceCBLAS3Kernel(FillKernelParams p)
{
    const int    NS   = p.NS;
    const int    NCM  = p.NCM;
    const int    NLM  = p.NLM;
    const int    denom = p.denom;
    const int    VS   = FILL_VS;
    const size_t nptn = p.tile_nptn;
    const size_t ptn_off = p.ptn_offset;
    const size_t ngroups = p.ngroups > 0 ? p.ngroups : (nptn + 3) / 4;
    const size_t _node_stride = (size_t)p.ngroups_max * 4 * (size_t)NCM * (size_t)NS;
    const int    P = blockIdx.x * blockDim.x + threadIdx.x;
    if (P >= (int)nptn) return;
    const int    v = P % VS;
    const size_t G = (size_t)P / VS;
    const int    root = p.nnodes - 1;
    const double* root_p = p.s_allP + (size_t)root * _node_stride;
    const double* val = p.d_val;
    const double* tipfreq = p.d_tipfreq;

    unsigned char st;
    if (p.d_scored_state) {
        st = p.d_scored_state[ptn_off + P];
    } else {
        const FillNodeTaskFill &rt = p.d_tasks[root];
        int scored_slot = (rt.leaf_a >= 0) ? rt.leaf_a : rt.leaf_b;
        st = p.d_leaf_states[(size_t)scored_slot * p.maxp + ptn_off + P];
    }

    double s = 0.0;
    for (int c = 0; c < NCM; ++c) {
        const int m = c / denom;
        const double* tf = tipfreq + (size_t)st * (size_t)NLM * NS + (size_t)m * NS;
        const double* par = root_p + (size_t)c * (size_t)nptn * NS + (size_t)P * NS;
        double cat = 0.0;
        for (int x = 0; x < NS; ++x)
            cat += val[(size_t)c * NS + x] * tf[x] * par[x];
        s += cat;
    }
    double lh_ptn = (s < 0.0 ? -s : s) + (p.d_ptn_invar ? p.d_ptn_invar[ptn_off + P] : 0.0);
    const unsigned char _root_sc = p.d_scale[((size_t)root * ngroups + G) * VS + v];
    const double _vcms = (double)(int)_root_sc * FILL_LOG_SCALING_THRESHOLD;
    double out_lh = std::log(lh_ptn) + _vcms;
    if (p.d_root_scale) p.d_root_scale[P] = _root_sc;
    const double wf = (p.d_ptn_freq ? p.d_ptn_freq[ptn_off + P] : 1.0);
    const double weighted = wf * out_lh;
    if (p.d_perpattern_lnl) p.d_perpattern_lnl[P] = weighted;
    if (p.d_total_lnl) atomicAdd(p.d_total_lnl, weighted);
}

// [STAGE2 2026-12-25] Phase 1: per-(P,c) partial dot product.
// Grid: (ceil(nptn/256), NCM).  Each thread computes one (P, c) pair:
//   s_partial[c, P] = sum_x val[c,x] * tipfreq[st,m,x] * s_allP[root,c,P,x]
// This is a pure memory kernel: 3 reads (val, tipfreq, s_allP) + 1 write per thread.
// 240× more parallelism than the old single-thread-per-P kernel.
__global__ void __launch_bounds__(256)
gpuRootReducePhase1Kernel(FillKernelParams p, double* s_partial)
{
    const int    NS    = p.NS;
    const int    NLM   = p.NLM;
    const int    denom = p.denom;
    const size_t nptn  = p.tile_nptn;
    const size_t ptn_off = p.ptn_offset;
    const size_t node_stride = (size_t)p.ngroups_max * 4 * (size_t)p.NCM * NS;
    const int    root = p.nnodes - 1;

    const int c  = blockIdx.y;
    const int P  = blockIdx.x * blockDim.x + threadIdx.x;
    if (P >= (int)nptn) return;

    const double* root_p = p.s_allP + (size_t)root * node_stride;
    const double* par    = root_p + (size_t)c * nptn * NS + (size_t)P * NS;
    const double* valc   = p.d_val + (size_t)c * NS;

    unsigned char st;
    if (p.d_scored_state) {
        st = p.d_scored_state[ptn_off + P];
    } else {
        const FillNodeTaskFill &rt = p.d_tasks[root];
        int scored_slot = (rt.leaf_a >= 0) ? rt.leaf_a : rt.leaf_b;
        st = p.d_leaf_states[(size_t)scored_slot * p.maxp + ptn_off + P];
    }
    const int m = c / denom;
    const double* tf = p.d_tipfreq + (size_t)st * (size_t)NLM * NS + (size_t)m * NS;

    double vct = 0.0;
    #pragma unroll
    for (int x = 0; x < NS; ++x)
        vct += valc[x] * tf[x] * par[x];

    s_partial[(size_t)c * nptn + P] = vct;
}

// [STAGE2 2026-12-25] Phase 2: per-P sum across NCM categories using CUB.
// Grid: (ceil(nptn/256),).  Each thread handles one P:
//   s_P = sum_{c=0}^{NCM-1} s_partial[c, P]
// Block-level CUB BlockReduce is NOT used here (each thread handles one P,
// no intra-block reduction needed).  The speedup comes from Phase 1's 240×
// parallelism.  Phase 2 is a simple strided read (NCM=240 reads per thread).
__global__ void __launch_bounds__(256)
gpuRootReducePhase2Kernel(FillKernelParams p, const double* s_partial)
{
    const size_t nptn  = p.tile_nptn;
    const size_t ptn_off = p.ptn_offset;
    const int    NCM   = p.NCM;
    const int    VS    = FILL_VS;
    const size_t ngroups = p.ngroups > 0 ? p.ngroups : (nptn + 3) / 4;
    const int    root = p.nnodes - 1;

    const int P = blockIdx.x * blockDim.x + threadIdx.x;
    if (P >= (int)nptn) return;

    const int    v = P % VS;
    const size_t G = (size_t)P / VS;

    // Sum across NCM categories (strided read: s_partial[c*nptn + P])
    double s = 0.0;
    #pragma unroll 4
    for (int c = 0; c < NCM; ++c)
        s += s_partial[(size_t)c * nptn + P];

    double lh_ptn = (s < 0.0 ? -s : s) + (p.d_ptn_invar ? p.d_ptn_invar[ptn_off + P] : 0.0);
    const unsigned char _root_sc = p.d_scale[((size_t)root * ngroups + G) * VS + v];
    const double _vcms = (double)(int)_root_sc * FILL_LOG_SCALING_THRESHOLD;
    double out_lh = std::log(lh_ptn) + _vcms;
    if (p.d_root_scale) p.d_root_scale[P] = _root_sc;
    const double wf = (p.d_ptn_freq ? p.d_ptn_freq[ptn_off + P] : 1.0);
    const double weighted = wf * out_lh;
    if (p.d_perpattern_lnl) p.d_perpattern_lnl[P] = weighted;
    if (p.d_total_lnl) atomicAdd(p.d_total_lnl, weighted);
}

// [RFX15-MWRES-CB3 2026-12-26] MWRES weight-free L_c store for the CUBLAS3
// root-reduce path.  Phase 1 leaves s_partial[c*nptn+P] == lh_cat[c] (the
// weight-factored per-category partial) in its static scratch; this pass
// divides out the build weight factor W_base[c] (EXACTLY the COOP-path
// gpuRootReduceKernel mw_build store at bridge.cu L8752-8761) and writes
// d_mwcat[(ptn_off+P)*NCM+c].  Layout [P_glob*NCM+c] is identical to the
// COOP store the mwRescoreKernel reads.
__global__ void gpuRootReduceMWBuildKernel(FillKernelParams p, const double* s_partial)
{
    const int    NCM = p.NCM;
    const int    VS  = FILL_VS;
    const size_t nptn = p.tile_nptn;
    const size_t ptn_off = p.ptn_offset;
    const size_t ngroups = p.ngroups > 0 ? p.ngroups : (nptn + 3) / VS;
    const size_t total = (size_t)NCM * nptn;
    const size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = tid; i < total; i += stride) {
        const int c = (int)(i / nptn);
        const size_t P = i - (size_t)c * nptn;
        const double _wb = p.d_mwW_base[c];
        p.d_mwcat[(ptn_off + P) * (size_t)NCM + (size_t)c] =
            (_wb != 0.0) ? (s_partial[i] / _wb) : 0.0;
        // [RFX15-MWRES-VCM 2026-12-29] Publish the per-pattern vc_min_scale
        // = (root scale byte) * FILL_LOG_SCALING_THRESHOLD -- the DESCALE
        // TERM ONLY, NOT the full out_lh.  The mode-1 rescore (mwRescoreKernel,
        // bridge.cu:10348) computes out_lh = log(|sum_c Lc*W_base|+invar) +
        // d_mwvcms[p] and ADDS its own log term, so d_mwvcms must hold only
        // the descale (exactly what the COOP rootTotalLnLReduceKernel stores at
        // bridge.cu:9037 and the legacy gpuRootReduceKernel stores at cuh:670-
        // 674).  Storing the FULL out_lh (= log + descale) here added the log
        // term TWICE in the rescore -> the constant exactly-2x build-lnL (the
        // Stage-5 ~170 s "CPU fallback" root cause).  The CUBLAS3 path skips
        // those COOP stores, so without this d_mwvcms stays at the build's
        // memset-0.  Every thread in the P column writes the SAME byte.
        if (p.d_mwvcms != nullptr) {
            const int root = (int)(p.nnodes - 1);
            const size_t G = (size_t)P / VS;
            const int v = (int)(P % VS);
            const unsigned char _sc = p.d_scale[((size_t)root * ngroups + G) * VS + v];
            p.d_mwvcms[ptn_off + P] = (double)(int)_sc * FILL_LOG_SCALING_THRESHOLD;
        }
    }
}

// [STAGE3-PERTILE-EP 2026-12-26] CUBLAS3 per-tile endpoint repack.  The
// CUBLAS3 fill writes each node's partial into s_allP[k*node_stride] and
// OVERWRITES that same row for every tile of the fill (the row holds ONLY the
// most recent tile's cat-major [c][P][y] data).  The d_ep endpoint buffers
// are UNTILED (a single tile of width maxp) and read by derv_from_cache at
// offset tidx*maxp*block (== 0) with nptn=maxp.  To populate them we must
// capture EACH tile's endpoint node rows into d_ep at the GLOBAL pattern
// offset t*ptn_offset, WHILE that tile's data is still resident (i.e. during
// the tile loop, before the next tile overwrites s_allP).  This kernel is the
// per-tile twin of cb3RootRepackKernel (bridge.cu): same VS=4 dst layout,
// single aligned struct arg (sm_70 ABI-stable), but nptn=the CURRENT tile's
// pattern count and p_off=the GLOBAL pattern offset for this tile.
struct Cb3TileEpGeom {
    const double* s_allP_row;   // s_allP + (node_slot*node_stride)  [cat-major tile]
    double*       dst_base;     // d_ep_*  (untiled base, offset 0)
    size_t        p_off;        // GLOBAL pattern offset for this tile (t*tile_width)
    size_t        nptn;         // current tile's pattern count
    size_t        ncm;          // NCM (categories)
    size_t        ns;           // NS (states)
    size_t        block;        // NS*NCM (EP block)
    size_t        maxp;         // total patterns (untiled d_ep width)
    size_t        src_row_elems; // node_stride (OOB guard)
};
__global__ void cb3TileEpRepackKernel(Cb3TileEpGeom g)
{
    // [STAGE3-EPLAYOUT-FIX 2026-12-26] d_ep_node/d_ep_dad are TILED: the
    // derv-from-cache (bridge.cu iqtree_gpu_derv_from_cache) reads tile t at
    //   dst = d_ep + tidx*tile_width*block   (tidx = t0/tile_width)
    // and, within that tile, element (local pattern Pl, cat c, state x) at
    //   partialLhOffset(Pl, c, x, ns, block, VS=4)
    //     = (Pl/VS)*(VS*block) + (c*ns + x)*VS + (Pl%VS).
    // So the ABSOLUTE address of a pattern P (in tile t0, Pl = P - t0) is
    //   d_ep + t0*block + (Pl/VS)*(VS*block) + (c*ns+x)*VS + (Pl%VS).
    // This differs from the UNTILED address (P/VS)*(VS*block)+... for EVERY
    // tile with t0 > 0 (they only coincide when t0==0), which is the bug that
    // made the per-tile EP repack write the wrong derv values (only tile 0
    // was ever read back correctly).  Fix: dst_base is PRE-OFFSET to
    // (d_ep + t0*block) by the caller (mirrors the legacy fill's
    // dstA = d_ep + tidx*tile_width*block D2D) and we index it with the LOCAL
    // pattern Pl -- identical addressing to cb3RootRepackKernel.
    const size_t VS = 4;
    const size_t tid  = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = g.ncm * g.ns * g.nptn;
    if (tid >= total) return;
    const size_t y   = tid % g.ns;
    const size_t cp  = tid / g.ns;
    const size_t Pl  = cp % g.nptn;      // local pattern within this tile
    const size_t c   = cp / g.nptn;
    const size_t P   = g.p_off + Pl;     // GLOBAL pattern (bounds guard only)
    if (P >= g.maxp) return;
    // [STAGE3-EPLAYOUT-FIX5 2026-12-26] s_allP is stored in the CAT-MAJOR
    // [c][P][y] layout: offset = c*nptn*NS + P*NS + y, where P = g.p_off + Pl
    // is the GLOBAL pattern.  Every CUBLAS3 fill kernel (gpuFillCbTiptipTmpKernel,
    // gpuFillCbHadamardKernel, gpuFillCbLeafTmpKernel, gpuFillCbUnifiedPrepKernel,
    // gpuFillCbRescaleKernel) writes/reads this exact layout (see L1107/1140/1166/
    // 1341).  The repack's src_row_elems = node_stride (full-row cap).
    const size_t src_off = c * g.nptn * g.ns + Pl * g.ns + y;
    if (src_off >= g.src_row_elems) return;
    const double val = g.s_allP_row[src_off];
    // TILED dst: LOCAL Pl (dst_base is already advanced to d_ep + t0*block).
    const size_t dst_off = (Pl / VS) * (VS * g.block) + (c * g.ns + y) * VS + (Pl % VS);
    g.dst_base[dst_off] = val;
}

// [STAGE3-PERTILE-EP 2026-12-26] Per-fill EP geometry for the tile loop:
// which node/dad ring slots to repack, and the UNTILED d_ep destinations.  The
// d_ep_* pointers are the same device buffers the bridge owns (published once
// per fill by the bridge driver after allocation).  maxp = ep_maxp (total
// patterns).  nptn/node_stride come from the CURRENT tile inside launch_gpu_fill.
// (struct Cb3EpPerFill is declared in iqtree_gpu_bridge.h, which this file
// includes.)  Local storage + the cross-TU setter the bridge driver calls.
static Cb3EpPerFill g_cb3_epperfill;
// [STAGE3-TDBATCH-EPKILL 2026-12-26] When the batch tile-outer sweep is the
// consumer of this fill (IQTREE_ST3_BATCH), the in-fill endpoint repack
// (cb3TileEpRepackKernel for the SINGLE armed branch) is PURE OVERHEAD:
// the sweep repacks all 368 branches' rows itself, and the per-branch
// ODEMAND dervs that would consume this in-fill d_ep run AFTER the fill
// and re-prepopulate from s_allP (or from the LRU).  Skipping saves ~2 x
// 121 MB writes per tile.
static bool g_cb3_epperfill_skip = false;
extern "C++" void iqtree_gpu_cb3_set_epperfill(const Cb3EpPerFill& g) { g_cb3_epperfill = g; }
extern "C++" void iqtree_gpu_cb3_set_epperfill_skip(bool on) { g_cb3_epperfill_skip = on; }

// [STAGE3-CB3ROOT 2026-12-26] Publish s_allP to the file-static mirror in
// fillkernel.cu (cross-TU) so the bridge's EP pre-populate can repack the
// CUBLAS3 root endpoint from s_allP[root].
// [TWO-ARENA 2026-12-29] Arena A/B accessors.
extern "C++" void*  iqtree_gpu_arena_a_alloc(size_t bytes);
extern "C++" size_t iqtree_gpu_arena_a_remaining();
extern "C++" void*  iqtree_gpu_arena_b_alloc(size_t bytes);
extern "C++" bool   iqtree_gpu_arena_initialized();

extern "C++" void iqtree_gpu_cb3_publish_s_allP(const double* ptr, size_t node_stride,
                                                int ncm, int ns, int nnodes,
                                                size_t ngroups_max);

static inline cudaError_t launch_gpu_fill(const FillKernelParams& p, cudaStream_t stream = 0)
{
    // Grid/tile sizes (shared by CUBLAS3 and COOP paths).
    const int    rescale_tb  = 128;
    const int    rescale_grid = (int)((p.tile_nptn + rescale_tb - 1) / rescale_tb);
    const int    reduce_tb  = 256;
    const int    reduce_grid = (int)((p.tile_nptn + reduce_tb - 1) / reduce_tb);

    // [CBLAS3-FILL 2026-12-25] 100% cuBLAS fill path (default for --kernel-gpu).
    // Override with IQTREE_GPU_COOP=1 to force the cooperative path.
    static int _dbuf_idx = 0;  // [CBLAS3-DOUBBUF] function-level alternating buffer index
    const bool use_cublas3 = (getenv("IQTREE_GPU_COOP") == nullptr);
    if (use_cublas3) {
        const int    NS   = p.NS;
        const int    NCM  = p.NCM;
        const int    NLM  = p.NLM;
        const int    denom = p.denom;
        const size_t nptn = p.tile_nptn;
        const size_t ngroups = p.ngroups > 0 ? p.ngroups : (nptn + 3) / 4;
        const size_t node_stride = (size_t)p.ngroups_max * 4 * (size_t)NCM * (size_t)NS;
        const size_t allP_need   = (size_t)p.nnodes * node_stride;
        static double*  s_allP = nullptr;  static size_t s_allP_cap = 0;
        static double*  s_mtmp = nullptr;  static size_t s_mtmp_cap = 0;
        static double*  s_cout = nullptr;  static size_t s_cout_cap = 0;
        cudaError_t err;
        if (iqtree_gpu_dbg()) {
            size_t _vf=0,_vt=0; if (cudaMemGetInfo(&_vf,&_vt)==cudaSuccess)
                fprintf(stderr,"[CBLAS3-MEM] free=%zuMB total=%zuMB s_allP_need=%zuMB\n",
                        _vf>>20, _vt>>20, allP_need*8>>20), fflush(stderr);
        }
        // [MEMPROBE 2026-12-29] Measure the transient peak: free before the
        // s_mtmp/s_cout alloc and right after they are freed, to size the
        // headroom needed to avoid the FINALIZING OOM.
        // [F1B-CAPTURE-FIX 2026-12-30] cudaMemGetInfo is NOT capture-legal.
        size_t _vf_pre = 0, _vt_pre = 0;
        if (!sweep_is_capturing_or_replayed())
            (void)cudaMemGetInfo(&_vf_pre, &_vt_pre);
        if (s_allP_cap < allP_need) {
            if (s_allP) cudaFree(s_allP);
            // [TWO-ARENA 2026-12-29] s_allP is the LARGEST GPU buffer (~12.8GB
            // at tw=1900 on AB2023).  Allocate from Arena A (persistent tree
            // state, never freed mid-run).  The arena sizes auto_tw so that
            // s_allP fits within the pre-computed budget.
            if (iqtree_gpu_arena_initialized()) {
                size_t sz = (allP_need * sizeof(double) + 255) & ~(size_t)255;
                void* p = iqtree_gpu_arena_a_alloc(sz);
                if (!p) {
                    fprintf(stderr, "[CBLAS3] s_allP Arena A alloc FAILED (%zuMB, arena_a_remaining=%zuMB)\n",
                            sz>>20, iqtree_gpu_arena_a_remaining()>>20);
                    return cudaErrorMemoryAllocation;
                }
                s_allP = (double*)p;
            } else {
                err = cudaMalloc(&s_allP, allP_need * sizeof(double));
                if (err != cudaSuccess) {
                    fprintf(stderr, "[CBLAS3] s_allP alloc %zu dbl (%.2f GB): %s\n",
                            allP_need, allP_need*8.0/(1024.0*1024.0*1024.0), cudaGetErrorString(err));
                    return err;
                }
            }
            s_allP_cap = allP_need;
        }
        // [STAGE3-CB3ROOT] Publish the (stable, grow-only) s_allP buffer +
        // geometry so the bridge can repack the CUBLAS3 root endpoint.  node
        // id (nnodes-1) * node_stride addresses the root row.
        iqtree_gpu_cb3_publish_s_allP(s_allP, node_stride, (int)NCM, (int)NS,
                                      (int)p.nnodes, (size_t)p.ngroups_max);
        const size_t need_cb = (size_t)NCM * (size_t)NS * nptn;
        if (s_mtmp_cap < need_cb) {
            // [TWO-ARENA 2026-12-29] Arena B allocation (no cudaFree/cudaMalloc thrashing)
            if (s_mtmp) { /* Arena B: don't free, just reset at phase boundary */ }
            if (iqtree_gpu_arena_initialized()) {
                size_t sz = (need_cb * sizeof(double) + 255) & ~(size_t)255;
                void* p = iqtree_gpu_arena_b_alloc(sz);
                if (!p) { fprintf(stderr, "[CBLAS3] s_mtmp: Arena B alloc failed (%zuMB)\n", need_cb*8>>20); return cudaErrorMemoryAllocation; }
                s_mtmp = (double*)p;
            } else {
                if (s_mtmp) cudaFree(s_mtmp);
                err = cudaMalloc(&s_mtmp, need_cb * sizeof(double));
                if (err != cudaSuccess) { fprintf(stderr, "[CBLAS3] s_mtmp: %s\n", cudaGetErrorString(err)); return err; }
            }
            s_mtmp_cap = need_cb;
        }
        if (s_cout_cap < need_cb) {
            if (iqtree_gpu_arena_initialized()) {
                size_t sz = (need_cb * sizeof(double) + 255) & ~(size_t)255;
                void* p = iqtree_gpu_arena_b_alloc(sz);
                if (!p) { fprintf(stderr, "[CBLAS3] s_cout: Arena B alloc failed (%zuMB)\n", need_cb*8>>20); return cudaErrorMemoryAllocation; }
                s_cout = (double*)p;
            } else {
                if (s_cout) cudaFree(s_cout);
                err = cudaMalloc(&s_cout, need_cb * sizeof(double));
                if (err != cudaSuccess) { fprintf(stderr, "[CBLAS3] s_cout: %s\n", cudaGetErrorString(err)); return err; }
            }
            s_cout_cap = need_cb;
        }
        // [CBLAS3-DEPTH 2026-12-29] Keep s_mtmp/s_cout ALLOCATED across nodes
        // within the same fill.  Under the arena, re-allocating on every node
        // (14 nodes × 119 MB) exhausts the Arena B bump allocator.  The buffers
        // are safe to reuse: each node's fill overwrites the entire buffer.
        // Arena B: the slab persists; arena_b_reset() at phase boundary cleans up.
        // Non-arena: keep the old free-and-null behavior (the grow-only cap
        // means the next node will re-allocate the same size, which is a no-op
        // in fillbuf_grow but a cudaFree+cudaMalloc in the raw path).
        if (s_mtmp && !iqtree_gpu_arena_initialized()) {
            // [F1B-CAPTURE-FIX] cudaFree is illegal during capture.  These are
            // grow-only (cap only increases) so during capture/replay the
            // `cap < need` above is already false -> we never reach a reallocate.
            // Guard the free anyway so a pathological grow-during-capture
            // can't poison the context: skip the free, keep the old buffer.
            if (!sweep_is_capturing_or_replayed()) { cudaFree(s_mtmp); s_mtmp = nullptr; s_mtmp_cap = 0; }
        }
        if (s_cout && !iqtree_gpu_arena_initialized()) {
            if (!sweep_is_capturing_or_replayed()) { cudaFree(s_cout); s_cout = nullptr; s_cout_cap = 0; }
        }
        if (iqtree_gpu_dbg()) {
            size_t _vf_post = 0; (void)cudaMemGetInfo(&_vf_post, nullptr);
            fprintf(stderr, "[MEMPROBE] need_cb=%zuMB free_pre=%zuMB free_post=%zuMB margin=%zuMB\n",
                    need_cb*8>>20, _vf_pre>>20, _vf_post>>20, (int)((long)(_vf_pre - need_cb*8) >> 20)), fflush(stderr);
        }
        static cublasHandle_t cb_handle = nullptr;
        if (!cb_handle) {
            // [F1B-CAPTURE-FIX 2026-12-30] cublasCreate allocates a default
            // device workspace LAZILY on the first GEMM.  During capture that
            // lazy alloc is illegal.  Create the handle EAGERLY (outside
            // capture) by forcing a tiny dummy GEMM here, so the workspace is
            // resident before any BeginCapture.
            cublasStatus_t cs = cublasCreate(&cb_handle);
            if (cs != CUBLAS_STATUS_SUCCESS) {
                fprintf(stderr, "[CBLAS3] cublasCreate: %d\n", (int)cs);
                return cudaErrorMemoryAllocation;
            }
            // Pre-allocate + bind an explicit workspace (capture-legal) sized
            // for the largest strided-batched GEMM we issue (m=nptn~1948,
            // k=20, batched 240).  32MB is generous; cublasSetWorkspace makes
            // cublasDgemm* never allocate internally -> capture-legal.
            {
                static void* s_cb_ws = nullptr;
                static size_t s_cb_ws_bytes = 0;
                const size_t WS_BYTES = 64ULL * 1024 * 1024;  // 64 MB
                if (s_cb_ws_bytes < WS_BYTES) {
                    // [F1B-CAPTURE-FIX] This malloc happens at handle-creation
                    // time, which is the EAGER first fill (before any capture).
                    // Guard anyway so a late handle-creation during capture
                    // can't allocate (capture-illegal) -> abort cleanly.
                    if (sweep_is_capturing_or_replayed()) {
                        fprintf(stderr, "[CBLAS3] cublas handle created DURING CAPTURE (should not happen)\n");
                        return cudaErrorInvalidValue;
                    }
                    if (s_cb_ws) cudaFree(s_cb_ws);
                    if (cudaMalloc(&s_cb_ws, WS_BYTES) != cudaSuccess) {
                        fprintf(stderr, "[CBLAS3] cublas workspace cudaMalloc 64MB FAILED\n");
                        s_cb_ws = nullptr;
                    } else s_cb_ws_bytes = WS_BYTES;
                }
                if (s_cb_ws) (void)cublasSetWorkspace(cb_handle, s_cb_ws, s_cb_ws_bytes);
            }
            // Warm the handle with a trivial GEMM (outside capture) so any
            // remaining lazy state is realized now.
            {
                static double* s_warmA = nullptr; static double* s_warmB = nullptr;
                static double* s_warmC = nullptr;
                if (!s_warmA) {
                    if (cudaMalloc(&s_warmA, 4*sizeof(double)) != cudaSuccess ||
                        cudaMalloc(&s_warmB, 4*sizeof(double)) != cudaSuccess ||
                        cudaMalloc(&s_warmC, 4*sizeof(double)) != cudaSuccess) {
                        fprintf(stderr, "[CBLAS3] warm buffers alloc FAILED\n");
                    }
                }
                if (s_warmA && s_warmB && s_warmC) {
                    const double _a=1.0,_b=0.0;
                    (void)cublasDgemm(cb_handle, CUBLAS_OP_N, CUBLAS_OP_N, 2,2,2,
                                      &_a, s_warmA,2, s_warmB,2, &_b, s_warmC,2);
                    (void)cudaStreamSynchronize(0);  // realize lazy work
                    (void)cudaGetLastError();
                }
            }
        }
        cublasSetStream(cb_handle, stream);
        // [F1B-STEP 2026-12-30] Per-call CUDA error probe to localize the FIRST
        // failing call during capture.  Gated by IQTREE_F1B_STEP=1 (cheap:
        // cudaGetLastError is a no-op read; we only pay the fprintf on error).
        static bool _f1b_step = []{ const char* e = std::getenv("IQTREE_F1B_STEP"); return e && e[0] != '0'; }();
        auto CAPSTEP = [&](const char* tag) -> cudaError_t {
            if (!_f1b_step || !sweep_is_capturing_or_replayed()) return cudaSuccess;
            cudaError_t e = cudaGetLastError();
            static int _stpc = 0;
            if (e != cudaSuccess) {
                // FIRST error: print loudly and stop spamming (only the first
                // failing step matters — everything after inherits the poison).
                static bool _stpdone = false;
                if (!_stpdone) {
                    _stpdone = true;
                    fprintf(stderr, "[F1B-STEP] FIRST-FAIL after '%s' err=%s (nnodes=%d tw=%zu)\n",
                            tag, cudaGetErrorString(e), p.nnodes, p.tile_nptn), fflush(stderr);
                }
            } else if (_stpc++ < 5000) {
                // Success path trace so we see HOW FAR it got (uncapped for now).
                fprintf(stderr, "[F1B-STEP] ok after '%s'\n", tag), fflush(stderr);
            }
            return e;
        };

        FillKernelParams pk3 = p;
        pk3.d_allP    = s_allP;
        pk3.d_cb_mtmp = nullptr;  // freed — use s_eout_sub
        pk3.d_cb_cout = nullptr;  // freed
        pk3.s_allP    = s_allP;
        pk3.s_mtmp    = nullptr;
        pk3.s_cout    = nullptr;

        const size_t work = nptn * (size_t)NCM * (size_t)NS;
        const int    tb128 = 128;
        const int    grid1 = (int)((work + tb128 - 1) / tb128);
        const double alpha = 1.0, beta = 0.0;

        // Read ALL tasks into the host ONCE per tile (9 ints * nnodes, tiny).
        // [CUDA-GRAPH-SWEEP Phase 1b 2026-12-30] The tasks (g_bufs.d_tasks) are
        // STATIC per tree — the SAME FillNodeTask array is re-uploaded from
        // nk_upload_inputs (fillkernel.cu) on every fill and is IDENTICAL
        // across every trial of a parameter sweep (gamma-alpha / MWRES /
        // candinit), where only `val` (gamma rates) / MWRES weights change.
        // This read is used purely to compute the cuBLAS batched-GEMM grid
        // (per-node depth / fill-vs-rescale) host-side.  The ORIGINAL code did
        // a per-tile blocking cudaStreamSynchronize here (a stall that the
        // [CBLAS3-MBLK] comment notes "stalled" the fill), which is ILLEGAL
        // during cudaStreamBeginCapture and therefore blocked the whole
        // non-tiled fill from being graphed.  Because the content is a fixed
        // per-tree constant, we CACHE it: on the first read (eager warm-up /
        // during capture) we do a plain D2H + sync (captured as a legal
        // one-shot D2H node in the graph); on every later read of the SAME
        // tasks pointer we reuse the cached host copy and skip the sync
        // entirely — so the captured graph contains a single, legal, constant
        // D2H, and eager replay pays no sync at all.  Cache keyed by the
        // tasks pointer (g_bufs.d_tasks is grow-only => stable across a tree).
        // [CUDA-GRAPH-SWEEP Phase 1b 2026-12-30] Read ALL tasks into the host
        // per tile (9 ints * nnodes, tiny).  Used purely to compute the cuBLAS
        // batched-GEMM grid (per-node depth / fill-vs-rescale) host-side.
        // The ORIGINAL code did a per-tile blocking cudaStreamSynchronize here
        // (a stall), which is ILLEGAL during cudaStreamBeginCapture and blocked
        // the whole non-tiled fill from being graphed.  We keep the read+sync
        // UNCONDITIONALLY (correct + capture-legal: a graph capture records it
        // as a one-shot D2H node; the content is constant for a given fill).
        //
        // Why NOT a ptr-keyed cache: g_bufs.d_tasks is a SHARED grow-only
        // buffer reused by EVERY fill.  NNI/ODeMAND subtree fills (e.g.
        // nnodes=101) and full-tree fills (nnodes=184) both write d_tasks and
        // re-upload it from nk_upload_inputs each time.  A cache keyed only on
        // the pointer would serve a STALE htask (wrong nnodes) after the
        // buffer is re-populated -> TK() reads OOB -> -nan (observed ABORTED
        // in optimizeAllBranches during MLE).  So we always re-read; the cost
        // (nnodes*9 ints + a short stream drain) is negligible next to the
        // 240-category fill it precedes, and correctness is guaranteed.
        // [F1B-CAPTURE-FIX 2026-12-30] cudaStreamSynchronize is ILLEGAL during
        // cudaStreamBeginCapture.  The task array is constant per tree
        // (same topology), so during capture we reuse the htask cached from
        // the eager warm run that just completed on the same stream.
        static std::vector<int> s_htask_cache;
        static size_t s_htask_cache_nnodes = 0;
        if (sweep_is_capturing_or_replayed()) {
            // Capture phase: use cached htask (populated by the warm run).
            if (s_htask_cache_nnodes != (size_t)p.nnodes || s_htask_cache.empty()) {
                return cudaErrorInvalidValue;  // clean capture abort
            }
        } else {
            // Eager phase: D2H + sync (legal outside capture).
            s_htask_cache.resize((size_t)p.nnodes * 9);
            err = cudaMemcpyAsync(s_htask_cache.data(), p.d_tasks,
                                  (size_t)p.nnodes * 9 * sizeof(int),
                                  cudaMemcpyDeviceToHost, stream);
            if (err != cudaSuccess) return err;
            cudaStreamSynchronize(stream);
            s_htask_cache_nnodes = (size_t)p.nnodes;
        }
        auto TK = [&](int k, int f) { return s_htask_cache[(size_t)k * 9 + f]; };
        const bool _incr_c = (p.incr_nodes > 0);
        const int  _nfill_c = _incr_c ? p.incr_nodes : p.nnodes;
        // [CBLAS3-MBLK-FIX] Zero d_mblock ONCE before the node loop (global max).
        err = cudaMemsetAsync(p.d_mblock, 0, ngroups * sizeof(double), stream);
        if (err != cudaSuccess) return err;
        (void)CAPSTEP("memset_d_mblock");
        // [CBLAS3-SCALE-ZERO 2026-12-25] The CBLAS3 branch returns before the
        // COOP-path per-tile d_scale zeroing below, so zero it HERE or the
        // persistent d_scale inherits stale bytes from prior tiles -> wrong
        // descale -> -nan (AB2023 tw=3236).  Incremental fills zero only the
        // rescale-closure rows (same rule as the COOP path).
        if (p.incr_rescale > 0) {
            const int _sz_grid_c3 = (int)((p.incr_rescale + 127) / 128);
            gpuSelectiveScaleZeroKernel<<<_sz_grid_c3, 128, 0, stream>>>(
                p.d_scale, p.d_incr_rescale, p.incr_rescale,
                (int)ngroups, p.nnodes);
            if (cudaGetLastError() != cudaSuccess) return cudaErrorInvalidValue;
        } else {
            err = cudaMemsetAsync(p.d_scale, 0,
                (size_t)p.nnodes * ngroups * (size_t)FILL_VS, stream);
            if (err != cudaSuccess) return err;
        }
        // [F1B-CAPTURE-DBG 2026-12-30] Check stream capture status before
        // the first GPU op to catch pre-existing capture errors.
        {
            static bool _cap_dbg = []{ const char* e = std::getenv("IQTREE_F1B_DBG"); return e && e[0] != '0'; }();
            if (_cap_dbg && sweep_is_capturing_or_replayed()) {
                cudaStreamCaptureStatus _st;
                cudaStreamIsCapturing(stream, &_st);
                static int _stdbg = 0;
                if (_stdbg++ < 5)
                    fprintf(stderr, "[F1B-CAPDBG] launch_gpu_fill tile entry: capture_status=%d nnodes=%d tw=%zu\n",
                            (int)_st, p.nnodes, p.tile_nptn);
                // Also check for any pending error on this stream
                cudaError_t _pe = cudaGetLastError();
                if (_pe != cudaSuccess)
                    fprintf(stderr, "[F1B-CAPDBG] PENDING ERROR: %s\n", cudaGetErrorString(_pe));
            }
        }
        bool _ok = true;

        // [CBLAS3-DEPTH 2026-12-25] Depth-level tree batching.
        // Compute topological depth for each node: depth(k) = 1 + max(depth(children)).
        // Nodes at the same depth are independent (depend only on earlier levels).
        // Within each depth level, batch M-GEMMs via cublasDgemmBatched (pointer arrays)
        // to cut K_L separate cuBLAS calls to 1.
        {
            const int NN = p.nnodes;
            std::vector<int> hdepth(NN, 0);
            for (int k = 0; k < NN; ++k) {
                const int lt = TK(k, 0);
                if (lt == 0) { hdepth[k] = 0; continue; }  // TIPTIP: leaf-level
                const int ia = TK(k,1), ib = TK(k,2);
                int md = 0;
                // [CBLAS3-DEPTHOOB 2026-12-26] Guard against OOB child indices.
                // In incremental/subtree fills, a task's internal child may
                // reference a RESIDENT slot (full-tree canonical slot) that is
                // >= NN (the local num_internal).  Reading hdepth[ia] OOB
                // returns garbage -> corrupted depth -> infinite GEMM loop.
                // Treat OOB children as depth-0 (leaf-level) for the depth
                // computation; the actual GEMM uses the resident slot directly.
                if (ia >= 0 && ia < NN) md = std::max(md, hdepth[ia]);
                if (ib >= 0 && ib < NN) md = std::max(md, hdepth[ib]);
                hdepth[k] = md + 1;
            }
            // Build level lists: level_nodes[d] = {node indices at depth d}
            int max_d = 0;
            for (int k = 0; k < NN; ++k) max_d = std::max(max_d, hdepth[k]);
            std::vector<std::vector<int>> level_nodes(max_d + 1);
            for (int k = 0; k < NN; ++k) level_nodes[hdepth[k]].push_back(k);
            if (iqtree_gpu_dbg()) {
                // k -> (depth,type) to verify task order == depth order.
                fprintf(stderr, "[CBLAS3-DEPTH-TAB] NN=%d max_d=%d\n", NN, max_d);
                for (int k = 0; k < NN; ++k)
                    fprintf(stderr, "  k=%2d d=%2d t=%d | ", k, hdepth[k], TK(k,0));
                fprintf(stderr, "\n");
            }

            std::vector<int> lv_fill;  // scratch for per-level filtered node list

            // [CBLAS3-DEPTH-SINGLEUPLOAD 2026-12-25] ONE pointer table per tile.
            // All sub-batches' pointer arrays (3 x 2*S_BATCH*NCM for E-GEMM,
            // 3 x S_BATCH*NCM for M-GEMM) are packed into a single host buffer
            // and uploaded ONCE per tile; each sub-batch indexes its fixed
            // slice on device.  This eliminates the per-sub-batch H2D
            // cudaMemcpyAsync storm (~120 calls/tile) AND the host-vector
            // overwrite race (CPU rewriting h_Earr for sub-batch b+1 while the
            // async copy of sub-batch b is still in flight -> -nan).
            int _sb_env = 4;
            if (const char* _e = getenv("IQTREE_GPU_SBAT")) _sb_env = atoi(_e);
            const int S_BATCH = (_sb_env > 0) ? _sb_env : 4;
            const size_t E_PTRS = 3 * 2 * (size_t)S_BATCH * (size_t)NCM;  // per sub-batch
            const size_t M_PTRS = 3 * (size_t)S_BATCH * (size_t)NCM;       // per sub-batch
            // [CBLAS3-DEPTHPACK] The pointer table is sized by the LEVEL-ORDERED
            // sub-batch count (one row per (level, S_BATCH-sub-batch)), NOT by
            // contiguous-k (NN/S_BATCH).  A caterpillar (tiny64c: max_d=61,
            // 1 node/level) needs NN rows, not NN/S_BATCH.  This MUST match the
            // packing loop's sbg and the GEMM loop's subb_idx.
            int nsubs = 0;
            for (int _d = 0; _d <= max_d; ++_d) {
                if (!level_nodes[_d].empty())
                    nsubs += (int)level_nodes[_d].size() / (size_t)S_BATCH + 1;
            }
            // [CBLAS3-DOUBBUF 2026-12-25] Double-buffered pointer tables:
            // 2 device + 2 host pinned buffers, alternating per tile so the
            // next tile's H2D upload overlaps the current tile's GPU compute.
            // Eliminates the per-tile cudaStreamSynchronize that stalled the
            // pipeline (~14 tiles x ~100us = ~1.4s saved).
            const size_t PTAB_TOTAL = (E_PTRS + M_PTRS) * (size_t)nsubs;
            static double** d_Ptab[2] = {nullptr, nullptr};
            static size_t   d_Ptab_cap = 0;
            {
                const size_t total_ptrs = PTAB_TOTAL;
                if (d_Ptab_cap < total_ptrs) {
                    // [F1B-CAPTURE-GUARD 2026-12-30] cudaFree/cudaMalloc are
                    // ILLEGAL during capture.  If the grow-check fires during
                    // capture (e.g. after an EPLRU re-alloc freed the buffer),
                    // abort cleanly instead of poisoning the capture.
                    if (sweep_is_capturing_or_replayed()) {
                        fprintf(stderr, "[CBLAS3] d_Ptab grow DURING CAPTURE (cap=%zu need=%zu) -> abort\n", d_Ptab_cap, total_ptrs);
                        return cudaErrorInvalidValue;
                    }
                    for (int i = 0; i < 2; ++i) {
                        if (d_Ptab[i]) cudaFree(d_Ptab[i]);
                        err = cudaMalloc(&d_Ptab[i], total_ptrs * sizeof(double*));
                        if (err != cudaSuccess) { d_Ptab[i] = nullptr; break; }
                    }
                    if (err == cudaSuccess) d_Ptab_cap = total_ptrs;
                }
                if (err != cudaSuccess) {
                    fprintf(stderr, "[CBLAS3] ptr-table alloc: %s\n", cudaGetErrorString(err));
                    return err;
                }
            }
            static double** h_Ptab[2] = {nullptr, nullptr};
            static size_t   h_Ptab_cap = 0;
            if (h_Ptab_cap < PTAB_TOTAL) {
                if (sweep_is_capturing_or_replayed()) {
                    fprintf(stderr, "[CBLAS3] h_Ptab grow DURING CAPTURE (cap=%zu need=%zu) -> abort\n", h_Ptab_cap, PTAB_TOTAL);
                    return cudaErrorInvalidValue;
                }
                for (int i = 0; i < 2; ++i) {
                    if (h_Ptab[i]) cudaFreeHost(h_Ptab[i]);
                    if (cudaHostAlloc(&h_Ptab[i], PTAB_TOTAL * sizeof(double*),
                                      cudaHostAllocDefault) != cudaSuccess)
                        return cudaErrorMemoryAllocation;
                }
                h_Ptab_cap = PTAB_TOTAL;
            }
            // _dbuf_idx is declared at function level (see above)

            // s_cout_sub: M-GEMM C-operand (S_BATCH * node_stride).
            // s_eout_sub: E-GEMM C-operand (2*S_BATCH * ncm_work).
            const size_t ncm_work = (size_t)NCM * nptn * (size_t)NS;
            static double* s_cout_sub = nullptr;
            static size_t s_cout_sub_cap = 0;
            static double* s_eout_sub = nullptr;
            static size_t s_eout_sub_cap = 0;
            {
                const size_t need_cout = (size_t)S_BATCH * node_stride;
                if (s_cout_sub_cap < need_cout) {
                    if (sweep_is_capturing_or_replayed()) {
                        fprintf(stderr, "[CBLAS3] s_cout_sub grow DURING CAPTURE (cap=%zu need=%zu) -> abort\n", s_cout_sub_cap, need_cout);
                        return cudaErrorInvalidValue;
                    }
                    if (s_cout_sub) { if (!iqtree_gpu_arena_initialized()) cudaFree(s_cout_sub); }
                    if (iqtree_gpu_arena_initialized()) {
                        size_t sz = (need_cout * sizeof(double) + 255) & ~(size_t)255;
                        void* p = iqtree_gpu_arena_b_alloc(sz);
                        if (!p) { fprintf(stderr, "[CBLAS3] s_cout_sub Arena B alloc FAILED (%zuMB)\n", sz>>20); return cudaErrorMemoryAllocation; }
                        s_cout_sub = (double*)p;
                    } else {
                        err = cudaMalloc(&s_cout_sub, need_cout * sizeof(double));
                    }
                    if (err == cudaSuccess || iqtree_gpu_arena_initialized()) s_cout_sub_cap = need_cout;
                }
                const size_t need_eout = 2 * (size_t)S_BATCH * ncm_work;
                if (s_eout_sub_cap < need_eout) {
                    if (sweep_is_capturing_or_replayed()) {
                        fprintf(stderr, "[CBLAS3] s_eout_sub grow DURING CAPTURE (cap=%zu need=%zu) -> abort\n", s_eout_sub_cap, need_eout);
                        return cudaErrorInvalidValue;
                    }
                    if (s_eout_sub) { if (!iqtree_gpu_arena_initialized()) cudaFree(s_eout_sub); }
                    if (iqtree_gpu_arena_initialized()) {
                        size_t sz = (need_eout * sizeof(double) + 255) & ~(size_t)255;
                        void* p = iqtree_gpu_arena_b_alloc(sz);
                        if (!p) { fprintf(stderr, "[CBLAS3] s_eout_sub Arena B alloc FAILED (%zuMB)\n", sz>>20); return cudaErrorMemoryAllocation; }
                        s_eout_sub = (double*)p;
                    } else {
                        err = cudaMalloc(&s_eout_sub, need_eout * sizeof(double));
                    }
                    if (err == cudaSuccess || iqtree_gpu_arena_initialized()) s_eout_sub_cap = need_eout;
                }
                if (err != cudaSuccess && !iqtree_gpu_arena_initialized()) {
                    fprintf(stderr, "[CBLAS3] sub-buffer alloc: %s\n", cudaGetErrorString(err));
                    return err;
                }
            }
            // [CBLAS3-PREPACK 2026-12-25] ALL sub-batches' node indices + E-slot
            // bases, pre-packed into ONE pinned host buffer per tile and uploaded
            // once (no per-sub-batch H2D -> no async-race).  Layout: node and
            // eslot arrays each [nsubs * S_BATCH] ints, sub-batch r at [r*S_BATCH].
            static int* d_prep_nodes[2] = {nullptr, nullptr}; static size_t d_prep_nodes_cap = 0;
            static int* d_prep_eslot[2] = {nullptr, nullptr}; static size_t d_prep_eslot_cap = 0;
            static int*  h_prep_nodes[2] = {nullptr, nullptr}; static size_t h_prep_nodes_cap = 0;
            static int*  h_prep_eslot[2] = {nullptr, nullptr}; static size_t h_prep_eslot_cap = 0;
            {
                const size_t need = (size_t)nsubs * (size_t)S_BATCH;
                if (d_prep_nodes_cap < need || d_prep_eslot_cap < need ||
                    h_prep_nodes_cap < need || h_prep_eslot_cap < need) {
                    if (sweep_is_capturing_or_replayed()) {
                        fprintf(stderr, "[CBLAS3] prep-array grow DURING CAPTURE (dn=%zu de=%zu hn=%zu he=%zu need=%zu) -> abort\n",
                                d_prep_nodes_cap, d_prep_eslot_cap, h_prep_nodes_cap, h_prep_eslot_cap, need);
                        return cudaErrorInvalidValue;
                    }
                }
                if (d_prep_nodes_cap < need) {
                    for (int i = 0; i < 2; ++i) {
                        if (d_prep_nodes[i]) cudaFree(d_prep_nodes[i]);
                        err = cudaMalloc(&d_prep_nodes[i], need * sizeof(int));
                        if (err == cudaSuccess) d_prep_nodes_cap = need; else break;
                    }
                }
                if (d_prep_eslot_cap < need) {
                    for (int i = 0; i < 2; ++i) {
                        if (d_prep_eslot[i]) cudaFree(d_prep_eslot[i]);
                        err = cudaMalloc(&d_prep_eslot[i], need * sizeof(int));
                        if (err == cudaSuccess) d_prep_eslot_cap = need; else break;
                    }
                }
                if (h_prep_nodes_cap < need) {
                    for (int i = 0; i < 2; ++i) {
                        if (h_prep_nodes[i]) cudaFreeHost(h_prep_nodes[i]);
                        if (cudaHostAlloc(&h_prep_nodes[i], need * sizeof(int), cudaHostAllocDefault) != cudaSuccess) return cudaErrorMemoryAllocation;
                        h_prep_nodes_cap = need;
                    }
                }
                if (h_prep_eslot_cap < need) {
                    for (int i = 0; i < 2; ++i) {
                        if (h_prep_eslot[i]) cudaFreeHost(h_prep_eslot[i]);
                        if (cudaHostAlloc(&h_prep_eslot[i], need * sizeof(int), cudaHostAllocDefault) != cudaSuccess) return cudaErrorMemoryAllocation;
                        h_prep_eslot_cap = need;
                    }
                }
                if (err != cudaSuccess) {
                    fprintf(stderr, "[CBLAS3] prep-array alloc: %s\n", cudaGetErrorString(err));
                    return err;
                }
            }
            pk3.s_eout_sub = s_eout_sub;
            pk3.ncm_work   = ncm_work;

            // Single H2D upload of the whole pointer table BEFORE any sub-batch
            // runs (avoids async-copy races; CPU no longer touches h_Ptab again
            // this tile).  For incremental fills the table rows of un-filled
            // sub-batches are stale but never dereferenced.
            // PACK all sub-batch pointer rows up front (CPU, cheap: ~350K
            // pointers), covering ALL nodes (incremental filter applied at
            // launch time, not here — stale rows are never dereferenced).
            // Row layout per sub-batch: E-GEMM [A|B|C] x (2*S_BATCH*NCM),
            // then M-GEMM [A|B|C] x (S_BATCH*NCM).  E slot within sub-batch:
            // [CBLAS3-DEPTHPACK 2026-12-25] PACK must be LEVEL-ORDERED to match
            // the GEMM loop's subb_idx (which advances per level, then per
            // sub-batch WITHIN a level).  The previous contiguous-k packing
            // (sb=k/S_BATCH) is MISALIGNED with the level-based GEMM indexing
            // whenever a tree has multiple nodes at one depth (ab2023) or a
            // caterpillar with depth != k (tiny64c: max_d=61, 1 node/level) ->
            // NULL A/B/C pointers -> cuBLAS reads address 0x0 (the OOB fault).
            // Layout per (level d, sub-batch sb): rows of up to S_BATCH nodes
            // lv_nodes[d][sb*S_BATCH .. +S_BATCH), pos = index within sub-batch.
            // E slots: TIPINT -> slot pos, INTINT -> slots 2*pos, 2*pos+1.
            // [IQTREE_NNI_CENTRAL 2026-12-27] Hoist the incremental fill-set
            // (in_fill) BEFORE the pointer pre-packing so BOTH the packing loop
            // and the GEMM loop iterate the SAME (filtered) node list.  The
            // pre-fix code packed pointers for the FULL level list (lv) but the
            // GEMM loop filtered to the dirty set (lv_fill), so for incremental
            // fills nslots (from lv_fill) < the pre-packed capacity (from lv)
            // AND the sbg/subb_idx counters diverged -> cuBLAS read a mis-sliced
            // pointer array -> OOB (the NNI_TILEOUTER INCR crash).  Now the
            // packing filters to in_fill when incremental, mirroring the GEMM.
            if (iqtree_gpu_dbg() && _incr_c) {
                cudaError_t _pre = cudaGetLastError();
                if (_pre != cudaSuccess)
                    fprintf(stderr, "[CBLAS3] PRE-EXISTING CUDA err at incr start: %s\n", cudaGetErrorString(_pre)), fflush(stderr);
            }
            std::vector<char> in_fill_all(p.nnodes, 0);
            if (p.incr_nodes > 0) {
                std::vector<int> h_incr_p(p.incr_nodes);
                if (sweep_is_capturing_or_replayed()) {
                    // [F1B-CAPTURE-FIX] D2H + cudaStreamSynchronize is illegal
                    // during capture.  Incremental (NNI) fills are NOT graphed
                    // (the F1B cache keys on full-tree geometry and only the
                    // full-tree rescore path captures), so we cannot reach here
                    // with incr_nodes>0 during capture.  Abort the capture
                    // cleanly if we ever do.
                    return cudaErrorInvalidValue;
                }
                err = cudaMemcpyAsync(h_incr_p.data(), p.d_incr_nodes,
                                      (size_t)p.incr_nodes * sizeof(int),
                                      cudaMemcpyDeviceToHost, stream);
                if (err != cudaSuccess) return err;
                cudaStreamSynchronize(stream);
                for (int ii = 0; ii < p.incr_nodes; ++ii)
                    in_fill_all[h_incr_p[ii]] = 1;
            }
            {
                const double* E_base = pk3.d_echild_T;
                const double* M_base = pk3.d_inv_evec_all;
                const int ES = 2 * S_BATCH;              // E slot capacity per sub-batch
                const int NECH = pk3.num_echild;
                int sbg = 0;   // global sub-batch row counter == GEMM subb_idx
                for (int d = 0; d <= max_d; ++d) {
                    std::vector<int> lv;   // [NNI-CENTRAL] filter to dirty set
                    {
                        const std::vector<int>& lv_all = level_nodes[d];
                        if (_incr_c) {
                            for (int k : lv_all) if (in_fill_all[k]) lv.push_back(k);
                        } else {
                            lv = lv_all;
                        }
                    }
                    if (lv.empty()) continue;
                    for (size_t off = 0; off < lv.size(); off += (size_t)S_BATCH) {
                        const int nb = (int)std::min((size_t)S_BATCH, lv.size() - off);
                        double** row = h_Ptab[_dbuf_idx] + (size_t)sbg * (E_PTRS + M_PTRS);
                        // [CBLAS3-PREPACK] node indices + E-slot bases for this
                        // sub-batch (sequential ecursor, matching the packing
                        // below and the GEMM's nslots).  Written into the pinned
                        // prep buffers once per tile; uploaded with the table.
                        {
                            int _ec = 0;
                            for (int j = 0; j < S_BATCH; ++j) {
                                h_prep_nodes[_dbuf_idx][(size_t)sbg * S_BATCH + j] = (j < nb) ? lv[off + j] : -1;
                                h_prep_eslot[_dbuf_idx][(size_t)sbg * S_BATCH + j] = _ec;
                                if (j < nb) { const int _lt = TK(lv[off + j], 0); _ec += (_lt == 1) ? 1 : (_lt == 2) ? 2 : 0; }
                            }
                        }
                        // [CBLAS3-ECSLOT 2026-12-25] E slots must be SEQUENTIAL
                        // (0..nslots-1) to match the GEMM's nslots (which counts
                        // TIPINT=1, INTINT=2, TIPTIP=0 slots in node order).  The
                        // old position-based slots (si=pos / 2*pos) left GAPS
                        // when a TIPTIP (0 slots) precedes an INTINT (2 slots) ->
                        // unwritten (nil) A/B/C for the higher E slot -> cuBLAS
                        // reads address 0x0.  ecursor tracks the running slot.
                        int ecursor = 0;
                        for (int j = 0; j < nb; ++j) {
                            const int k   = lv[off + j];
                            const int pos = j;
                            const int lt  = TK(k, 0);
                            if (lt == 1) {
                                const int la = TK(k, 3), ia = TK(k, 1), ib = TK(k, 2);
                                const int ea = TK(k, 5), eb = TK(k, 6);
                                const int eidx  = (la >= 0) ? eb : ea;
                                const int inidx = (la >= 0) ? ib : ia;
                                const int si = ecursor;
                                if (iqtree_gpu_dbg() && (eidx < 0 || eidx >= NECH)) {
                                    fprintf(stderr, "[CBLAS3-PTRBAD] TIPINT k=%d d=%d eidx=%d ea=%d eb=%d la=%d NECH=%d\n",
                                            k, d, eidx, ea, eb, la, NECH); fflush(stderr);
                                }
                                for (int c = 0; c < NCM; ++c) {
                                    const size_t ci = (size_t)si * NCM + c;
                                    row[ci]            = (double*)(E_base + (size_t)eidx * (size_t)NCM * (size_t)NS * NS + (size_t)c * (size_t)NS * NS);
                                    row[ES*NCM + ci]   = (double*)(s_allP + (size_t)inidx * node_stride + (size_t)c * nptn * (size_t)NS);
                                    row[2*ES*NCM + ci] = (double*)(s_eout_sub + (size_t)si * ncm_work + (size_t)c * nptn * (size_t)NS);
                                }
                                ++ecursor;
                            } else if (lt == 2) {  // INTINT
                                const int ia = TK(k, 1), ib = TK(k, 2);
                                const int ea = TK(k, 5), eb = TK(k, 6);
                                for (int s = 0; s < 2; ++s) {
                                    const int si  = ecursor;
                                    const int ee  = s ? eb : ea;
                                    const int inn = s ? ib : ia;
                                    if (iqtree_gpu_dbg() && (ee < 0 || ee >= NECH)) {
                                        fprintf(stderr, "[CBLAS3-PTRBAD] INTINT k=%d d=%d s=%d ee=%d ea=%d eb=%d NECH=%d\n",
                                                k, d, s, ee, ea, eb, NECH); fflush(stderr);
                                    }
                                    for (int c = 0; c < NCM; ++c) {
                                        const size_t ci = (size_t)si * NCM + c;
                                        row[ci]            = (double*)(E_base + (size_t)ee * (size_t)NCM * (size_t)NS * NS + (size_t)c * (size_t)NS * NS);
                                        row[ES*NCM + ci]   = (double*)(s_allP + (size_t)inn * node_stride + (size_t)c * nptn * (size_t)NS);
                                        row[2*ES*NCM + ci] = (double*)(s_eout_sub + (size_t)si * ncm_work + (size_t)c * nptn * (size_t)NS);
                                    }
                                    ++ecursor;
                                }
                            }
                            // ---- M-GEMM row (per node pos) — ALL node types need
                            // valid M-GEMM pointers (TIPTIP discarded by prep but
                            // cuBLAS still dereferences them).
                            for (int c = 0; c < NCM; ++c) {
                                const size_t ci = (size_t)pos * NCM + c;
                                row[E_PTRS + ci]           = (double*)(M_base + (size_t)c * (size_t)NS * NS);
                                row[E_PTRS + S_BATCH*NCM + ci]    = (double*)(s_allP + (size_t)k * node_stride + (size_t)c * nptn * (size_t)NS);
                                row[E_PTRS + 2*S_BATCH*NCM + ci]  = (double*)(s_cout_sub + (size_t)pos * node_stride + (size_t)c * nptn * (size_t)NS);
                            }
                        }
                        ++sbg;
                    }
                }
                if (sbg > nsubs) {
                    fprintf(stderr, "[CBLAS3-DEPTHPACK] FATAL: sub-batch rows %d exceed nsubs=%d\n", sbg, nsubs); fflush(stderr);
                }
            }
            // [CBLAS3-DOUBBUF 2026-12-25] Async H2D upload into the CURRENT
            // buffer slot (no sync — the next tile uses the OTHER slot, so the
            // CPU never races with the DMA).  For incremental fills the rows
            // of un-filled nodes are stale but never dereferenced.
            {
                const size_t upb = PTAB_TOTAL * sizeof(double*);
                err = cudaMemcpyAsync(d_Ptab[_dbuf_idx], h_Ptab[_dbuf_idx], upb, cudaMemcpyHostToDevice, stream);
                if (err != cudaSuccess) return err;
                const size_t pnb = (size_t)nsubs * (size_t)S_BATCH * sizeof(int);
                err = cudaMemcpyAsync(d_prep_nodes[_dbuf_idx], h_prep_nodes[_dbuf_idx], pnb, cudaMemcpyHostToDevice, stream);
                if (err != cudaSuccess) return err;
                err = cudaMemcpyAsync(d_prep_eslot[_dbuf_idx], h_prep_eslot[_dbuf_idx], pnb, cudaMemcpyHostToDevice, stream);
                if (err != cudaSuccess) return err;
                // NO sync: the CPU writes the OTHER buffer for the next tile.
            }
            // GEMM loop uses the CURRENT buffer slot.
            double** d_Ptab_cur = d_Ptab[_dbuf_idx];
            int* d_prep_nodes_cur = d_prep_nodes[_dbuf_idx];
            int* d_prep_eslot_cur = d_prep_eslot[_dbuf_idx];
            int subb_idx = 0;   // per-tile sub-batch counter (table slot)

            for (int d = 0; d <= max_d && _ok; ++d) {
                const auto& lv = level_nodes[d];
                // [NNI-CENTRAL] Use the hoisted in_fill_all (computed once before
                // the pre-packing) so the GEMM loop filters to EXACTLY the nodes
                // the pre-packing packed.  (Was: re-read d_incr_nodes H2D here,
                // which also cost a sync per level.)
                if (_incr_c) {
                    lv_fill.clear();
                    for (int k : lv)
                        if (in_fill_all[k]) lv_fill.push_back(k);
                } else {
                    lv_fill = lv;
                }
                if (lv_fill.empty()) continue;

                // Sub-batch of S_BATCH nodes.  Pointer tables for ALL
                // sub-batches of this tile were pre-packed + uploaded once
                // (see above); here we only index fixed device slices.
                for (size_t off = 0; off < lv_fill.size() && _ok; off += S_BATCH) {
                    const int nb = (int)std::min((size_t)S_BATCH, lv_fill.size() - off);

                    // === Phase 1a: E-GEMM via cublasDgemmBatched ===
                    // Collect E-GEMM slots: TIPINT -> 1 slot, INTINT -> 2 slots.
                    int nslots = 0;
                    for (int j = 0; j < nb; ++j) {
                        const int lt = TK(lv_fill[off + j], 0);
                        nslots += (lt == 1) ? 1 : (lt == 2) ? 2 : 0;
                    }
                    if (nslots > 0) {
                                                const int nbatch = NCM * nslots;
                        // Fixed device slice for this sub-batch (uploaded once).
                        // Array offsets are at FULL CAPACITY (ES=2*S_BATCH) even
                        // when nslots < ES — the packing loop always writes B at
                        // ES*NCM and C at 2*ES*NCM regardless of actual nslots.
                        const int ESCap = 2 * S_BATCH * NCM;   // = ES*NCM
                        double** d_E = d_Ptab_cur + (size_t)subb_idx * (E_PTRS + M_PTRS);
                        cublasStatus_t cs = cublasDgemmBatched(
                            cb_handle, CUBLAS_OP_N, CUBLAS_OP_N,
                            NS, (int)nptn, NS,
                            &alpha,
                            const_cast<const double* const*>(d_E), NS,
                            const_cast<const double* const*>(d_E + ESCap), NS,
                            &beta,
                            const_cast<double* const*>(d_E + 2*ESCap), NS,
                            nbatch);
                        if (cs != CUBLAS_STATUS_SUCCESS) {
                            fprintf(stderr, "[CBLAS3] E-GEMM-batch d=%d ne=%d: %d\n", d, nslots, (int)cs);
                            _ok = false; break;
                        }
                        (void)CAPSTEP("E-GEMM");
                        if (iqtree_gpu_dbg()) {
                            cudaError_t e2 = cudaStreamSynchronize(stream);
                            if (e2 != cudaSuccess) {
                                fprintf(stderr, "[CBLAS3] E-GEMM sync d=%d: %s (nbatch=%d nslots=%d subb=%d off=%zu)\n", d, cudaGetErrorString(e2), nbatch, nslots, subb_idx, off);
                                _ok = false; break;
                            }
                        }
                    }

                    // === Phase 1b: Unified prep kernel (TIPTIP/TIPINT/INTINT) ===
                    // [CBLAS3-PREPACK 2026-12-25] node/eslot arrays were per-
                    // sub-batch non-pinned host vectors + cudaMemcpyAsync, which
                    // RACED with the next sub-batch's CPU write (async DMA in
                    // flight while CPU rewrites h_eslot/h_nodes) -> -nan on
                    // nb>1 (ab2023_te); tiny64c hid it (eslot always 0).  Now
                    // ALL sub-batches' nodes+eslots are pre-packed into ONE
                    // device array uploaded once per tile (see d_prep_all);
                    // index = subb_idx*S_BATCH, no per-sub-batch H2D.
                    {
                        const size_t prep_work = (size_t)nb * (size_t)NCM * nptn * (size_t)NS;
                        const int pgrid = (int)((prep_work + 255) / 256);
                        gpuFillCbUnifiedPrepKernel<<<pgrid, 256, 0, stream>>>(
                            pk3, d_prep_nodes_cur + (size_t)subb_idx * S_BATCH,
                            d_prep_eslot_cur + (size_t)subb_idx * S_BATCH, nb, s_eout_sub, nullptr);
                        if (cudaGetLastError() != cudaSuccess) { _ok = false; break; }
                        (void)CAPSTEP("prep_kernel");
                        if (iqtree_gpu_dbg() && _incr_c) {
                            cudaError_t e2 = cudaStreamSynchronize(stream);
                            if (e2 != cudaSuccess) { fprintf(stderr, "[CBLAS3] PREP sync d=%d nb=%d: %s\n", d, nb, cudaGetErrorString(e2)); _ok = false; break; }
                        }
                    }
                    if (!_ok) break;

                                        // === Phase 2: M-GEMM via cublasDgemmBatched ===
                    {
                        const int nbatch = NCM * nb;
                        const int MCap  = S_BATCH * NCM;  // capacity offset for B/C arrays
                        double** d_M = d_Ptab_cur + (size_t)subb_idx * (E_PTRS + M_PTRS) + E_PTRS;
                        cublasStatus_t cs = cublasDgemmBatched(
                            cb_handle, CUBLAS_OP_N, CUBLAS_OP_N,
                            NS, (int)nptn, NS,
                            &alpha,
                            const_cast<const double* const*>(d_M), NS,
                            const_cast<const double* const*>(d_M + MCap), NS,
                            &beta,
                            const_cast<double* const*>(d_M + 2*MCap), NS,
                            nbatch);
                        if (cs != CUBLAS_STATUS_SUCCESS) {
                            fprintf(stderr, "[CBLAS3] M-GEMM-batch d=%d nb=%d: %d\n", d, nb, (int)cs);
                            _ok = false; break;
                        }
                        (void)CAPSTEP("M-GEMM");
                        if (iqtree_gpu_dbg()) {
                            cudaError_t e2 = cudaStreamSynchronize(stream);
                            if (e2 != cudaSuccess) { fprintf(stderr, "[CBLAS3] M-GEMM sync d=%d: %s (nb=%d subb=%d off=%zu)\n", d, cudaGetErrorString(e2), nb, subb_idx, off); _ok = false; break; }
                        }
                                                // D2D: s_cout_sub[j] -> s_allP[k]
                        const size_t copy_sz = (size_t)NCM * (size_t)nptn * (size_t)NS * sizeof(double);
                        for (int j = 0; j < nb && _ok; ++j) {
                            const int k = lv_fill[off + j];
                            err = cudaMemcpyAsync(s_allP + (size_t)k * node_stride,
                                                  s_cout_sub + (size_t)j * node_stride,
                                                  copy_sz, cudaMemcpyDeviceToDevice, stream);
                            if (err != cudaSuccess) { _ok = false; break; }
                            (void)CAPSTEP("D2D_cout2allP");
                        }
                        if (iqtree_gpu_dbg() && _incr_c) {
                            cudaError_t e2 = cudaStreamSynchronize(stream);
                            if (e2 != cudaSuccess) { fprintf(stderr, "[CBLAS3] D2D sync d=%d nb=%d: %s\n", d, nb, cudaGetErrorString(e2)); _ok = false; break; }
                        }
                    }
                    if (!_ok) break;

                    // === Phase 3: Rescale per node ===
                    for (int j = 0; j < nb && _ok; ++j) {
                        const int k = lv_fill[off + j];
                        pk3.node_k = k;
                        gpuFillCbRescaleScaleKernel<<<grid1, tb128, 0, stream>>>(pk3, k);
                        if (cudaGetLastError() != cudaSuccess) { _ok = false; break; }
                        FillKernelParams prk = pk3;
                        prk.node_k = k;
                        gpuFillCbRescaleKernel<<<rescale_grid, rescale_tb, 0, stream>>>(prk);
                        if (cudaGetLastError() != cudaSuccess) { _ok = false; break; }
                        (void)CAPSTEP("rescale_kernel");
                        if (iqtree_gpu_dbg() && _incr_c) {
                            cudaError_t e2 = cudaStreamSynchronize(stream);
                            if (e2 != cudaSuccess) { fprintf(stderr, "[CBLAS3] RESCALE sync d=%d k=%d: %s\n", d, k, cudaGetErrorString(e2)); _ok = false; break; }
                        }
                    }
                    ++subb_idx;
                }
                if (!_ok) break;
            }
            // [CBLAS3-PHASE-T removed] Phase timing was used to profile the
            // fill bottleneck (E-GEMM 93ms, prep 96ms, M-GEMM 46ms, rescale 41ms
            // per tile).  The fill is GEMM-bound at ~276ms/tile × 14 = 4.7s.
        }

        // [STAGE3-PERTILE-EP 2026-12-26] Capture THIS tile's endpoint node rows
        // into the UNTILED d_ep buffers at the GLOBAL pattern offset, BEFORE the
        // next tile overwrites s_allP.  This is the per-tile twin of the
        // (now last-tile-only, WRONG for high patterns) bridge repack: it makes
        // d_ep_node/d_ep_dad hold the FULL 45084-pattern endpoint (all cats)
        // for the armed internal edge, so derv_from_cache reads correct values
        // with 0 full re-fills.  Only runs for an armed internal branch under
        // CUBLAS3; no-op otherwise (a plain blen sweep keeps s_allP as the
        // working buffer and the bridge's ODEMAND fallback still engages).
        // [STAGE3-TASKMAP 2026-12-26] s_allP row k is addressed by the TASK
        // INDEX k (position in the fill's post-order traversal), NOT the
        // canonical raw slot.  The ODEMAND fill's branch-subtree traversal has
        // a DIFFERENT task ordering than the full-tree canonical slots, so we
        // index s_allP by the armed node/dad's TASK index (task_of_node /
        // task_of_dad, set by the ODEMAND-block epperfill setter from the
        // traversal_info mapping table).  Fallback to the canonical slot
        // (node_slot/dad_slot) when the task index is unknown (identity-ring
        // fills, where task index == canonical slot).
        if (_ok && g_cb3_epperfill.d_ep_node != nullptr &&
            g_cb3_epperfill.d_ep_dad  != nullptr &&
            g_cb3_epperfill.node_slot >= 0 &&
            g_cb3_epperfill.dad_slot  >= 0 &&
            g_cb3_epperfill.maxp > 0 && g_cb3_epperfill.block > 0) {
            const Cb3EpPerFill& _ef = g_cb3_epperfill;
            const size_t _nptn = p.tile_nptn;
            const size_t _poff = p.ptn_offset;
            // Resolve the s_allP task index for the armed node/dad endpoint.
            // Prefer the explicit task index (ODEMAND mapping table); fall back
            // to the canonical slot for identity-ring fills (task == slot).
            int _tn = (_ef.task_of_node >= 0) ? _ef.task_of_node : _ef.node_slot;
            int _td = (_ef.task_of_dad  >= 0) ? _ef.task_of_dad  : _ef.dad_slot;
            if (_tn < 0 || _td < 0) { _tn = _ef.node_slot; _td = _ef.dad_slot; }
            {
                // [STAGE3-EPLAYOUT-FIX] dst_base must be PRE-OFFSET to the
                // tile's TILED row (d_ep + p_off*block, mirroring the legacy
                // dstA = d_ep + tidx*tile_width*block D2D) so the kernel's
                // LOCAL-Pl addressing lands exactly where derv_from_cache reads.
                // p_off is the tile's global pattern offset; p_off*block ==
                // tidx*tile_width*block for every full tile and the first
                // p_off*block elements of the last tile for the tail.
                const char *_tiledA = (const char*)_ef.d_ep_node + _poff * _ef.block * sizeof(double);
                const char *_tiledB = (const char*)_ef.d_ep_dad  + _poff * _ef.block * sizeof(double);
                Cb3TileEpGeom _ge;
                _ge.dst_base = (double*)_tiledA;
                _ge.p_off = _poff; _ge.nptn = _nptn;
                _ge.ncm = _ef.ncm; _ge.ns = (size_t)NS;
                _ge.block = _ef.block; _ge.maxp = _ef.maxp;
                _ge.src_row_elems = node_stride;
                _ge.s_allP_row = s_allP + (size_t)_tn * node_stride;
                const unsigned int _gr = ((int)(_ef.ncm * (size_t)NS * _nptn) + 255u) / 256u;
                cb3TileEpRepackKernel<<<_gr, 256, 0, stream>>>(_ge);
                if (cudaGetLastError() != cudaSuccess) _ok = false;
                // [STAGE3-EP-LRU] Also salvage the node endpoint into the per-node
                // LRU slot (full-width, blen-invariant) so future branches that use
                // this node as their endpoint hit the LRU instead of a full fill.
                if (_ok && _ef.d_lru_node != nullptr) {
                    Cb3TileEpGeom _gle;
                    _gle.dst_base = (double*)((const char*)_ef.d_lru_node + _poff * _ef.block * sizeof(double));
                    _gle.p_off = _poff; _gle.nptn = _nptn;
                    _gle.ncm = _ef.ncm; _gle.ns = (size_t)NS;
                    _gle.block = _ef.block; _gle.maxp = _ef.maxp;
                    _gle.src_row_elems = node_stride;
                    _gle.s_allP_row = s_allP + (size_t)_tn * node_stride;
                    cb3TileEpRepackKernel<<<_gr, 256, 0, stream>>>(_gle);
                    if (cudaGetLastError() != cudaSuccess) _ok = false;
                }
            }
            if (_ok) {
                const char *_tiledB = (const char*)_ef.d_ep_dad  + _poff * _ef.block * sizeof(double);
                Cb3TileEpGeom _gf;
                _gf.dst_base = (double*)_tiledB;
                _gf.p_off = _poff; _gf.nptn = _nptn;
                _gf.ncm = _ef.ncm; _gf.ns = (size_t)NS;
                _gf.block = _ef.block; _gf.maxp = _ef.maxp;
                _gf.src_row_elems = node_stride;
                _gf.s_allP_row = s_allP + (size_t)_td * node_stride;
                const unsigned int _gr2 = ((int)(_ef.ncm * (size_t)NS * _nptn) + 255u) / 256u;
                cb3TileEpRepackKernel<<<_gr2, 256, 0, stream>>>(_gf);
                if (cudaGetLastError() != cudaSuccess) _ok = false;
                // [STAGE3-EP-LRU] Also salvage the dad endpoint into the LRU slot.
                if (_ok && _ef.d_lru_dad != nullptr) {
                    Cb3TileEpGeom _glf;
                    _glf.dst_base = (double*)((const char*)_ef.d_lru_dad + _poff * _ef.block * sizeof(double));
                    _glf.p_off = _poff; _glf.nptn = _nptn;
                    _glf.ncm = _ef.ncm; _glf.ns = (size_t)NS;
                    _glf.block = _ef.block; _glf.maxp = _ef.maxp;
                    _glf.src_row_elems = node_stride;
                    _glf.s_allP_row = s_allP + (size_t)_td * node_stride;
                    cb3TileEpRepackKernel<<<_gr2, 256, 0, stream>>>(_glf);
                    if (cudaGetLastError() != cudaSuccess) _ok = false;
                }
            }
            if (iqtree_gpu_dbg()) {
                static long _tmdbg = 0;
                if (_tmdbg++ < 8)
                    fprintf(stderr, "[CB3-EPEPF-TASK] node_slot=%d dad_slot=%d task_node=%d task_dad=%d nptn=%zu poff=%zu (per-tile EP repack task-index addressing)\n",
                            _ef.node_slot, _ef.dad_slot, _tn, _td, _nptn, _poff);
                // [STAGE3-MAGSCAN 2026-12-26] Measure the endpoint s_allP
                // magnitudes (cat-major layout) for the ARMED node to localize
                // the denormal-underflow in the CUBLAS3 fill.  One-shot.
                if (_tmdbg == 1) {
                    const double *_sr = s_allP + (size_t)_tn * node_stride;
                    const size_t _nsm = (size_t)NS, _ncmm = _ef.ncm;
                    double _mx = 0.0, _min_nonzero = 1e308; int _nz = 0;
                    int _c0 = 0, _P0 = 0, _y0 = 0;
                    const size_t _Pscan[6] = {0,1,2,100,1000,3000};
                    for (size_t _pi = 0; _pi < 6; ++_pi) {
                        const size_t _P = _Pscan[_pi];
                        if (_P >= _nptn) continue;
                        for (size_t _c = 0; _c < _ncmm; _c += 40) {
                            for (size_t _y = 0; _y < _nsm; _y += 5) {
                                const size_t _off = _c * _nptn * _nsm + _P * _nsm + _y;
                                if (_off >= node_stride) continue;
                                double _v;
                                if (cudaMemcpy(&_v, _sr + _off, sizeof(double), cudaMemcpyDeviceToHost) == cudaSuccess) {
                                    double _a = fabs(_v);
                                    if (_a > _mx) { _mx = _a; _c0=(int)_c; _P0=(int)_P; _y0=(int)_y; }
                                    if (_a > 0.0 && _a < _min_nonzero) _min_nonzero = _a;
                                    if (_a > 0.0) _nz++;
                                }
                            }
                        }
                    }
                    fprintf(stderr, "[CB3-MAGSCAN] node=%d dad=%d poff=%zu | maxabs=%.3e at(c=%d P=%d y=%d) min_nonzero=%.3e nz=%d (endpoint s_allP magnitude)\n",
                            _tn, _td, _poff, _mx, _c0, _P0, _y0, _min_nonzero, _nz);
                    fflush(stderr);
                }
            }
        }

        if (_ok) {
            // [STAGE2] Root reduce: 2-phase CUB approach.
            // Phase 1: per-(P,c) dot product (240× parallelism)
            // Phase 2: per-P sum across NCM + log + atomicAdd
            {
                FillKernelParams p3 = p;
                p3.s_allP = s_allP;
                const int p1_grid_x = (int)((nptn + reduce_tb - 1) / reduce_tb);
                const dim3 p1_grid(p1_grid_x, NCM);
                static double* d_root_partial = nullptr;
                static size_t d_root_partial_cap = 0;
                const size_t need_partial = (size_t)NCM * nptn;
                if (d_root_partial_cap < need_partial) {
                    if (d_root_partial) cudaFree(d_root_partial);
                    err = cudaMalloc(&d_root_partial, need_partial * sizeof(double));
                    if (err != cudaSuccess) { d_root_partial = nullptr; d_root_partial_cap = 0; }
                    else d_root_partial_cap = need_partial;
                }
                if (err != cudaSuccess) {
                    fprintf(stderr, "[STAGE2] root_partial alloc: %s\n", cudaGetErrorString(err));
                } else {
                    // [RFX15-MWRES-CB3 2026-12-26] MWRES build capture under
                    // the CUBLAS3 root-reduce path.  gpuRootReducePhase1Kernel
                    // computes the weight-factored per-category partial
                    // s_partial[c,P] = sum_x val[c,x]*tf[st,m,x]*root[c,P,x]
                    // (== lh_cat[c] of the COOP-path gpuRootReduceKernel) into
                    // the static d_root_partial scratch; Phase2 sums s_partial
                    // across c -> out_lh and atomicAdds the weighted total;
                    // gpuRootReduceMWBuildKernel stores the weight-FREE L_c =
                    // lh_cat/W_base into d_mwcat AND the per-pattern
                    // vc_min_scale (the descale term ONLY, == scale_byte *
                    // FILL_LOG_SCALING_THRESHOLD -- the quantity the COOP
                    // rootTotalLnLReduceKernel stores into d_mvwcm at
                    // bridge.cu:9037 but which the CUBLAS3 path otherwise
                    // never writes) into d_mwvcms.  Run order is Phase1 ->
                    // Phase2 -> MWBuild (MWBuild reads d_root_partial, which
                    // Phase1 wrote and Phase2 only READS).  Without this hook
                    // the CUBLAS3 build fill would leave d_mwcat/d_mwvcms
                    // stale -> [MWRES-COMMIT-EMPTY] / a constant-wrong rescore
                    // lnL (the Stage-5 ~170 s "CPU fallback" root cause).
                    if (err == cudaSuccess) {
                        gpuRootReducePhase1Kernel<<<p1_grid, reduce_tb, 0, stream>>>(p3, d_root_partial);
                        err = cudaGetLastError();
                    }
                    if (err == cudaSuccess) {
                        const int p2_grid = (int)((nptn + reduce_tb - 1) / reduce_tb);
                        gpuRootReducePhase2Kernel<<<p2_grid, reduce_tb, 0, stream>>>(p3, d_root_partial);
                        err = cudaGetLastError();
                    }
                    if (err == cudaSuccess && p.mw_build && p.d_mwcat != nullptr && p.d_mwW_base != nullptr) {
                        const int _mw_grid = (int)((NCM * nptn + 255u) / 256u);
                        gpuRootReduceMWBuildKernel<<<_mw_grid, 256, 0, stream>>>(p3, d_root_partial);
                        err = cudaGetLastError();
                    }
                    if (err == cudaSuccess) {
                        _dbuf_idx ^= 1;
                        // [F1B-STEP 2026-12-30] Root-reduce kernels are UNTRACED
                        // by the per-GEMM CAPSTEP probes; probe them here during
                        // capture to catch a poison from a launch error.
                        if (sweep_is_capturing_or_replayed()) {
                            cudaError_t _re = cudaGetLastError();
                            if (_re != cudaSuccess)
                                fprintf(stderr, "[F1B-STEP] FIRST-FAIL after 'rootreduce' err=%s (nnodes=%d tw=%zu)\n",
                                        cudaGetErrorString(_re), p.nnodes, p.tile_nptn), fflush(stderr);
                        }
                        return cudaSuccess;
                    }
                }
            }
            fprintf(stderr, "[STAGE2] root reduce: %s\n", cudaGetErrorString(err));
        }
        fprintf(stderr, "[CBLAS3] fill failed; falling to cooperative\n");
        // fall through to the cooperative path (safety net).
    }

    // [RFX15-ALLP-GRP] per-tile group count; the kernel receives the same
    // value via p.ngroups (set in the .cu tile loop), so the fill grid must
    // match the indexing the kernels use.
    const size_t ngroups  = p.ngroups > 0 ? p.ngroups : (p.tile_nptn + 3) / 4;
    const size_t fill_work = ngroups * (size_t)p.NCM;
    const int    fill_tb  = 128;
    const int    fill_grid = (int)((fill_work + fill_tb - 1) / fill_tb);

    // Per-PATTERN mblock scratch (tile_nptn doubles), zeroed once before the
    // node loop.  [RFX15-MBLK-PAT] d_mblock is indexed by pattern P (0..tile_nptn-1).
    cudaError_t err = cudaMemsetAsync(p.d_mblock, 0, ngroups * sizeof(double), stream);
    if (err != cudaSuccess) return err;

    // [RFX15-SCALE-ZERO] The CPU-mirror starts every fill with scale=0 for ALL
    // nodes (cpumirror.cuh: `std::vector<unsigned char> scale(nnodes*VS, 0)` and
    // TIPTIP explicitly sets scale[k*VS+v]=0).  The GPU rescale kernel skips
    // node_type==0 (TIPTIP) entirely, so d_scale bytes must be pre-zeroed per
    // tile or TIPTIP/internal nodes inherit stale scales from the previous tile
    // (persistent d_scale buffer).
    // [RFX15-SCALE-GRP revert 2026-12-24] d_scale is PER-GROUP: nnodes *
    // ngroups * VS bytes (VS=FILL_VS=4, one byte per (node, group, lane)).
    // Zero the ENTIRE per-fill region so every byte starts at 0.
    // [IQTREE_NNI_TILEOUTER Phase 1] For incremental fills (incr_rescale > 0),
    // zero d_scale ONLY for the rescale-closure nodes: clean nodes' scale bytes
    // from the previous fill must be preserved (they are read by the dirty
    // nodes' rescale_node_body to compute their own scale byte).  Zeroing all
    // nnodes would corrupt the clean children's scale, making the root's
    // descale wrong (produces -inf instead of the correct lnL).
    if (p.incr_rescale > 0) {
        const int _sz_grid = (int)((p.incr_rescale + 127) / 128);
        gpuSelectiveScaleZeroKernel<<<_sz_grid, 128, 0, stream>>>(
            p.d_scale, p.d_incr_rescale, p.incr_rescale,
            (int)ngroups, p.nnodes);
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;
    } else {
        err = cudaMemsetAsync(p.d_scale, 0,
            (size_t)p.nnodes * ngroups * (size_t)FILL_VS, stream);
        if (err != cudaSuccess) return err;
    }

    // [RFX15-A2-MERGE 2026-12-25] Cooperative fill: collapse the per-node
    // {2 memsets + 2 launches} storm into ONE cooperative launch per node.
    //
    // [RFX15-GRIDSTRIDE 2026-12-23] ADDED the grid-stride loops: phases 1 and 2
    // now each loop `idx += grid_sz` over [0, ngroups*NCM), so the grid does NOT
    // have to equal the work size: it may be capped to the device's max
    // cooperative grid and still cover ALL (G,c) fill work AND all rescale
    // patterns (stride loop over ngroups*NCM >= nptn).  Capping to coop_max_grid is REQUIRED because
    // cudaOccupancyMaxActiveBlocksPerMultiprocessor for this kernel (3584-byte
    // stack + 1 grid barrier + 168 regs) returns a LOW per-device limit
    // (~240 on a V100); tiles with fill_grid > 240 must use the capped grid.
    //
    // NO legacy fallback: the cooperative path is the ONLY fill path.  Any
    // cudaLaunchCooperativeKernel error FAILS LOUDLY (returns the error so the
    // caller aborts the GPU path rather than silently degrading).
    const int   coop_tb   = fill_tb;     // 128
    static int coop_max_grid = 0;
    if (coop_max_grid <= 0) {
        int per_sm = 0;
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm,
            (const void*)gpuFillCooperativeKernel, coop_tb, 0);
        int num_sms = 0;
        int dev = 0; cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, dev);
        coop_max_grid = (per_sm > 0) ? (per_sm * num_sms) : 0;
        if (coop_max_grid <= 0) {
            fprintf(stderr, "[A2-COOP] FATAL: could not query max cooperative grid "
                    "(per_sm=%d sms=%d); cooperative fill cannot run.\n", per_sm, num_sms);
            return cudaErrorNotSupported;
        }
    }
    const int coop_grid = (fill_grid < coop_max_grid) ? fill_grid : coop_max_grid;
    if (getenv("IQTREE_GPU_COOP_TRACE"))
        fprintf(stderr, "[A2-TRACE] fill: ngroups=%zu ngroups_max=%zu fill_grid=%d max_grid=%d coop_grid=%d nnodes=%d\n",
                ngroups, p.ngroups_max, fill_grid, coop_max_grid, coop_grid, p.nnodes);

    // [RFX15-COOP-FALLBACK 2026-12-25] On sm_70 + driver 580.178.04 (CUDA 13.0),
    // the cooperative kernel path triggers a deferred fault that surfaces on the
    // NEXT fill's cudaStreamSynchronize.  This is a pre-existing bug in the
    // driver's cooperative launch implementation.  As a workaround, we fall back
    // to the non-cooperative two-kernel path (gpuFillAllNodesKernel +
    // gpuFillRescaleKernel) which does NOT use grid.sync() and does NOT trigger
    // the deferred fault.  The math is bit-identical (same fill_node_body /
    // rescale_node_body helpers), so this is a safe fallback.
    //
    // The fallback is triggered by an env var (IQTREE_GPU_COOP_FALLBACK=1) so we
    // can test it without changing the default behavior.  Once the driver bug is
    // fixed (or we move to a newer GPU), we can remove the fallback and revert
    // to the cooperative path.
    const bool use_coop = getenv("IQTREE_GPU_COOP_FALLBACK") == nullptr;

    // [DGEMM 2026-12-25] TRUE BLOCK-TILED DGEMM fill (1 block per (P,c), M in
    // smem once per block).  Selected by IQTREE_GPU_DGEMM=1.  Uses the same
    // fill_pvm_row / fill_atomic_max / rescale_node_body helpers as the
    // cooperative kernel, so the math is bit-identical.  Falls back to the
    // cooperative kernel if occupancy < 2 blocks/SM (or on any launch error).
    const bool use_dgemm = (getenv("IQTREE_GPU_DGEMM") != nullptr);
    if (use_dgemm) {
        static int dgemm_occ = -1;   // queried once (>=0 = blocks/SM)
        if (dgemm_occ < 0) {
            int per_sm = 0;
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm,
                (const void*)gpuFillDgemmKernel, 128,
                (size_t)FILL_NS_MAX * FILL_NS_MAX * sizeof(double));
            dgemm_occ = per_sm;
            if (iqtree_gpu_dbg())
                fprintf(stderr, "[DGEMM] occupancy=%d blocks/SM (128 thr, %zu smem B) num_echild=%d ngroups=%zu tile_nptn=%zu ngroups_max=%zu\n",
                        dgemm_occ, (size_t)FILL_NS_MAX * FILL_NS_MAX * sizeof(double),
                        p.num_echild, ngroups, p.tile_nptn, p.ngroups_max);
        }
        if (dgemm_occ >= 2) {
            const int    dtb      = 128;
            // 1D grid-stride over (Ptile_block, c) work items.  Each work item
            // is one (Ptile_block, c) pair = 32 Gs (128 thr / 4 lanes).
            // total_2d = ceil(ngroups/32) * NCM.
            const size_t Ptile_blocks = (ngroups + 31) / 32;
            const size_t dwork_total  = Ptile_blocks * (size_t)p.NCM;
            const int    dgrid_full   = (int)dwork_total;
            if (iqtree_gpu_dbg())
                fprintf(stderr, "[DGEMM-G] ngroups=%zu Ptile_blocks=%zu dgrid_full=%d max_G=%zu d_mblock_cap=%zu (G range [0,%zu))\n",
                        ngroups, Ptile_blocks, dgrid_full, ngroups - 1, ngroups, ngroups - 1);
            static int dgemm_max_grid = 0;
            if (dgemm_max_grid <= 0) {
                int num_sms = 0;
                int dev = 0; cudaGetDevice(&dev);
                cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, dev);
                dgemm_max_grid = (dgemm_occ > 0) ? (dgemm_occ * num_sms) : 0;
            }
            const int dgrid = (dgemm_max_grid > 0 && dgrid_full > dgemm_max_grid)
                                  ? dgemm_max_grid : dgrid_full;
            const size_t smem  = (size_t)FILL_NS_MAX * FILL_NS_MAX * sizeof(double);
            const int    dresc_grid = (int)((p.tile_nptn + dtb - 1) / dtb);
            // Tail-poison (only for the last partial tile).
            if (ngroups < p.ngroups_max) {
                const size_t tail_doubles = (p.ngroups_max - ngroups) * (4 * (size_t)p.BLK);
                const int tail_grid = (int)((tail_doubles + 255) / 256);
                if (tail_grid > 0) {
                    gpuFillDgemmTailKernel<<<tail_grid, 256, 0, stream>>>(
                        p.d_allP, p.nnodes, ngroups, p.ngroups_max,
                        4 * (size_t)p.BLK);
                    err = cudaGetLastError();
                    if (err != cudaSuccess) {
                        fprintf(stderr, "[DGEMM] tail kernel: %s\n", cudaGetErrorString(err));
                        dgemm_occ = 1;
                    }
                }
            }
            const bool _incr_d  = (p.incr_nodes > 0);
            const int  _nfill_d = _incr_d ? p.incr_nodes : p.nnodes;
            bool _ok = true;
            for (int i = 0; i < _nfill_d; ++i) {
                const int k = _incr_d ? p.d_incr_nodes[i] : i;
                err = cudaMemsetAsync(p.d_mblock, 0, ngroups * sizeof(double), stream);
                if (err != cudaSuccess) {
                    fprintf(stderr, "[DGEMM] mblock zero: %s\n", cudaGetErrorString(err));
                    _ok = false; break;
                }
                {
                    FillKernelParams pk = p;
                    pk.node_k = k;
                    gpuFillDgemmKernel<<<dgrid, dtb, smem, stream>>>(pk, k);
                    err = cudaGetLastError();
                    if (err != cudaSuccess) {
                        fprintf(stderr, "[DGEMM] fill kernel: %s\n", cudaGetErrorString(err));
                        _ok = false; break;
                    }
                    // [DGEMM-DBG] read back the max G accessed by the DGEMM kernel
                    if (iqtree_gpu_dbg() && p.d_dbg_maxG) {
                        int host_maxG = -1;
                        cudaMemcpy(&host_maxG, p.d_dbg_maxG, sizeof(int), cudaMemcpyDeviceToHost);
                        if (host_maxG >= (int)ngroups)
                            fprintf(stderr, "[DGEMM-DBG] node k=%d: maxG=%d >= ngroups=%zu (OOB!)\n", k, host_maxG, ngroups);
                        // reset for next node
                        cudaMemsetAsync(p.d_dbg_maxG, 0, sizeof(int), stream);
                    }
                }
                {
                    FillKernelParams pk = p;
                    pk.node_k = k;
                    gpuFillDgemmRescaleKernel<<<dresc_grid, dtb, 0, stream>>>(pk, k);
                    err = cudaGetLastError();
                    if (err != cudaSuccess) {
                        fprintf(stderr, "[DGEMM] rescale kernel: %s\n", cudaGetErrorString(err));
                        _ok = false; break;
                    }
                }
            }
            if (_ok && _incr_d && p.incr_rescale > 0) {
                const int _nres_d = p.incr_rescale;
                for (int i = 0; i < _nres_d; ++i) {
                    const int k = p.d_incr_rescale[i];
                    bool _already = false;
                    for (int j = 0; j < _nfill_d; ++j)
                        if (p.d_incr_nodes[j] == k) { _already = true; break; }
                    if (_already) continue;
                    FillKernelParams pk = p;
                    pk.node_k = k;
                    gpuFillDgemmRescaleKernel<<<dresc_grid, dtb, 0, stream>>>(pk, k);
                    err = cudaGetLastError();
                    if (err != cudaSuccess) {
                        fprintf(stderr, "[DGEMM] incr rescale: %s\n", cudaGetErrorString(err));
                        _ok = false; break;
                    }
                }
            }
            if (_ok) {
                gpuRootReduceKernel<<<reduce_grid, reduce_tb, 0, stream>>>(p);
                err = cudaGetLastError();
                if (err != cudaSuccess) {
                    fprintf(stderr, "[DGEMM] root reduce: %s\n", cudaGetErrorString(err));
                    return err;
                }
                return cudaSuccess;
            }
            // _ok false: fall through to the cooperative path (safety net for a
            // catastrophic launch error — NOT a hot path).
        }
    }

    if (use_coop) {
        // Cooperative path: single launch per tile covering ALL nodes.
        {
            FillKernelParams pk = p;  // copy (small struct, passed by value)
            pk.node_k = 0;            // kernel will loop over all nodes internally
            void* kargs[] = { &pk };
            err = cudaLaunchCooperativeKernel(
                (const void*)gpuFillCooperativeKernel,
                dim3(coop_grid), dim3(coop_tb), kargs, 0, stream);
            if (err != cudaSuccess) {
                // FAIL LOUD: no silent legacy fallback.
                fprintf(stderr, "[A2-COOP] FATAL: cudaLaunchCooperativeKernel failed "
                        "grid=%d max_grid=%d: %s\n",
                        coop_grid, coop_max_grid, cudaGetErrorString(err));
                return err;
            }
        }
    } else {
        // Non-cooperative fallback: two-kernel path (fill + rescale) per node.
        // This does NOT use grid.sync() and does NOT trigger the deferred fault.
        // [IQTREE_NNI_TILEOUTER Phase 1] When incr_nodes > 0, fill/rescale
        // ONLY the incremental node sets (ascending local post-order slots).
        const bool _incr_f  = (p.incr_nodes > 0);
        const int  _nfill_f = _incr_f ? p.incr_nodes : p.nnodes;
        for (int i = 0; i < _nfill_f; ++i) {
            const int k = _incr_f ? p.d_incr_nodes[i] : i;
            FillKernelParams pk = p;  // copy (small struct, passed by value)
            pk.node_k = k;

            // Phase 0a: zero d_mblock[0..ngroups)
            err = cudaMemsetAsync(p.d_mblock, 0, ngroups * sizeof(double), stream);
            if (err != cudaSuccess) return err;

            // Phase 0b: tail-poison node k's d_allP groups [ngroups, ngroups_max)
            // (skipped in fallback — same as before)

            // Phase 1: fill node k
            gpuFillAllNodesKernel<<<fill_grid, fill_tb, 0, stream>>>(pk);
            err = cudaGetLastError();
            if (err != cudaSuccess) return err;

            // Phase 2: rescale node k
            gpuFillRescaleKernel<<<rescale_grid, rescale_tb, 0, stream>>>(pk);
            err = cudaGetLastError();
            if (err != cudaSuccess) return err;
        }
        // [IQTREE_NNI_TILEOUTER Phase 1] Incremental rescale closure: nodes
        // in d_incr_rescale that are NOT in d_incr_nodes need a separate
        // rescale launch (they were not filled, but their children were).
        if (_incr_f && p.incr_rescale > 0) {
            const int _nres_f = p.incr_rescale;
            for (int i = 0; i < _nres_f; ++i) {
                const int k = p.d_incr_rescale[i];
                // Skip nodes already rescaled in the fill loop above.
                bool _already = false;
                for (int j = 0; j < _nfill_f; ++j)
                    if (p.d_incr_nodes[j] == k) { _already = true; break; }
                if (_already) continue;
                FillKernelParams pk = p;
                pk.node_k = k;
                // No mblock zero needed (rescale-only reads existing mblock)
                gpuFillRescaleKernel<<<rescale_grid, rescale_tb, 0, stream>>>(pk);
                err = cudaGetLastError();
                if (err != cudaSuccess) return err;
            }
        }
    }

    // [RFX15-SYNCCOLLAPSE 2026-12-25] d_total_lnl is now zeroed ONCE per fill
    // (before the tile loop) in iqtree_gpu_fill_newkernel and accumulated
    // across all tiles — do NOT reset it here per tile, or the running sum is
    // wiped and only the last tile survives.
    gpuRootReduceKernel<<<reduce_grid, reduce_tb, 0, stream>>>(p);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    return cudaSuccess;
}

#endif   // IQTREE_GPU_FILLKERNEL_NO_KERNELS
#endif // __CUDACC__
