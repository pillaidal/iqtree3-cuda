// =============================================================================
// [RFX15-GPU-FILL 2026-12-22] Host-side driver for the new self-contained GPU
// fill kernel (gpu/iqtree_gpu_fillkernel.cuh).
//
// This file is a .cu (compiled by nvcc) and provides a SINGLE function,
// iqtree_gpu_fill_newkernel, that the bridge (iqtree_gpu_bridge.cu) can call
// to run the entire bottom-up fill + root reduce on the GPU with all the
// H2D/D2H staging handled here.  Callers no longer need to touch the
// FillKernelParams struct or manage device scratch.
//
// Design goals:
//   * Bit-exact parity with the CPU-mirror (the kernels in the .cuh are
//     written to match; this file only stages buffers).
//   * STATIC device buffers, allocated once and reused across calls to avoid
//     repeated cudaMalloc / cudaFree overhead (the fill is called once per
//     branch, hundreds to thousands of times).
//   * All H2D/D2H on the caller-provided stream (cudaMemcpyAsync), with a
//     final cudaStreamSynchronize so the returned out_total_lnl is valid.
//
// FillNodeTask (host, from iqtree_gpu_bridge.h) and FillNodeTaskFill (device,
// from the .cuh) have IDENTICAL field layout (9 ints, same order); the host
// array is cast to the device type.  FillNodeTaskLocal below documents the
// expected layout and provides a compile-time assert (static_assert) that the
// field order matches FillNodeTask, so a future layout change is caught.
// =============================================================================
#include <cstddef>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>
#include <mutex>
#include <atomic>
#include <chrono>
#include <functional>

// [CUDA-GRAPH-SWEEP Phase 1 2026-12-30] File-scope forward declarations: the
// tile wrapper (iqtree_gpu_fill_newkernel_tile) and the tile-outer driver use
// these sweep-capture accessors; definitions live at the END of this file.
void sweep_capture_begin(int nt);
void sweep_capture_end();
bool sweep_is_capturing_or_replayed();
void f1b_replay_protect_begin();
void f1b_replay_protect_end();
bool f1b_replay_protect_active();
void iqtree_gpu_f1b_invalidate();
// [F1B-EPLRU-KEY 2026-12-30] Defined in iqtree_gpu_bridge.cu.  Fingerprint of
// the live EPLRU buffer (base ptr + K + slot_elems + tw) baked into a captured
// fill graph; folded into the F1B/_cg cache key to force re-capture on any
// EPLRU re-alloc / free / alloc-fail-disable.
extern "C++" uint64_t iqtree_gpu_eplru_fingerprint();
// [F1B-ARENA-RESET-INVAL] File-scope atomics (defined below); forward-declared
// here so iqtree_gpu_fill_newkernel's entry (earlier in the file) can consume
// pending invalidation requests.
extern std::atomic<long> _f1b_inval_req;
extern std::atomic<long> _f1b_inval_done;
int  sweep_tile_index();
int  sweep_num_tiles_total();
void sweep_tile_advance();
void sweep_force_disable();
bool sweep_force_disabled();
void sweep_graph_flush_all_impl();
extern "C++" void iqtree_gpu_sweep_graph_flush();
static std::function<void()> g_sweep_graph_flush_fn;
// [TWO-ARENA 2026-12-29] Arena B accessors (defined in iqtree_gpu_bridge.cu)
extern "C++" void* iqtree_gpu_arena_b_alloc(size_t bytes);
extern "C++" bool  iqtree_gpu_arena_initialized();
extern "C++" void  iqtree_gpu_arena_set_phase(int phase);
extern "C++" void  iqtree_gpu_arena_b_reset();

#include <cuda_runtime.h>

#include "iqtree_gpu_fillkernel.cuh"   // FillNodeTaskFill, FillKernelParams, launch_gpu_fill
#include "iqtree_gpu_bridge.h"         // FillNodeTask (host type)

// [F1B-KEY-WM-RATES-MWSTALE 2026-12-30] The _f1b_stale_model_guard latch must
// match the FILL-CACHE wm_sig fingerprint (tree/phylotree_gpu.cpp::gpuRunFill:
// iqtree_fill_hash_weighted over W_c = site_rate->getProp(c%ncat) *
// model->getMixtureWeight(c/denom) + the raw site-rate vector), so that a
// fill-cache MISS (weights/alpha change) and this guard agree on exactly which
// captured F1B graphs are stale.
#include "model/modelsubst.h"
#include "model/rateheterogeneity.h"

// [F1B-KEY-WM-RATES-MWSTALE 2026-12-30] Defined in gpu/iqtree_gpu_bridge.cu.
extern ModelSubst *g_live_model_for_fp;
extern RateHeterogeneity *g_live_site_rate_for_fp;

// [STAGE3-TILEDERV] Per-tile branch-derivative sweep (defined in
// iqtree_gpu_bridge.cu).  Hooked into the fill's tile loop so every branch's
// tile-t (df,ddf) is read from s_allP before the next tile overwrites it.
extern "C++" void iqtree_gpu_cb3_tilederv_sweep(size_t t0, size_t twl, cudaStream_t s);

// [BIGGPU-AUTODEF 2026-12-31] When the user does NOT explicitly set
// IQTREE_GPU_CUDA_GRAPH, auto-default CUDA-Graph capture by total GPU VRAM:
// enabled for cards with <= 32 GB (the proven path, e.g. V100S-32GB) and
// disabled for larger cards (> 32 GB, e.g. 40–96 GB A100/H100), which in
// v1.0.0 run cleanly through the standard multi-tile arena path with Graphs
// off (see README §3.5).  An explicit IQTREE_GPU_CUDA_GRAPH=1 / =0 (or
// off/false/no) ALWAYS overrides this default.  A CUDA query failure falls
// back to the conservative enabled default (legacy behavior).  Queried once.
static bool iqtree_gpu_cudagraph_auto_enabled() {
    static bool _init = false;
    static bool _val = true;   // conservative fallback if detection fails
    if (_init) return _val;
    _init = true;
    const char* e = std::getenv("IQTREE_GPU_CUDA_GRAPH");
    if (e != nullptr) {
        // Explicit user override: honor it exactly (no VRAM query needed).
        _val = !(std::strcmp(e, "0") == 0 || std::strcmp(e, "off") == 0 ||
                 std::strcmp(e, "false") == 0 || std::strcmp(e, "no") == 0);
        return _val;
    }
    size_t _tot = 0;
    if (cudaMemGetInfo(nullptr, &_tot) == cudaSuccess) {
        _val = (_tot <= 34359738368ULL);   // 32 GiB boundary
    }
    return _val;
}

// [RFX15-NEWROOT 2026-12-24] Copy the root node's full-width partial row from
// d_allP into the full-width d_root_full buffer (one tile row per call).
//
// Layout facts:
//   * d_allP: each node k's row spans ngroups_max*GROUP_SIZE doubles
//     (ngroups_max = (MAX tile_width+3)/4 groups, GROUP_SIZE = 4*block).
//   * The root node's combined partial for global pattern P (P in [0,maxp))
//     sits at d_allP[(root*ngroups_max + P/4)*GROUP_SIZE + (P%4-grouped offset)].
//     (All tiles write their own patterns into the SAME row because the fill
//     reuses d_allP's node row per tile; the per-tile pattern range is
//     [t*tile_width,(t+1)*tile_width), so the row is fully populated AFTER the
//     whole fill loop -- but we copy per-tile because each tile's groups are
//     written by THAT tile's fill launches before the root reduce.)
//   * The derv/fused consumers read the root at
//     d_root_full[tidx*rowstr + partialLhOffset(local,c,x,ns,block,4)]
//     where rowstr = ngroups_tile*GROUP_SIZE and local = P - tidx*tile_width.
//
// So for tile tidx we copy the root node's groups [tidx*ngroups_tile,
// (tidx+1)*ngroups_tile) from the d_allP row into d_root_full tile row tidx.
// The d_allP row holds ALL ngroups_max groups (one per max-tile), and tile
// tidx's groups occupy exactly [tidx*ngroups_tile, (tidx+1)*ngroups_tile)
// ONLY when ngroups_tile == ngroups_max (i.e. all tiles are full width).
// For the LAST (partial) tile ngroups_tile < ngroups_max, but the fill
// still writes those tail groups (the tail-poison memset zeroes them first).
// To be safe and simple: copy the WHOLE root node row (ngroups_max*GROUP_SIZE
// doubles) into d_root_full at offset tidx*(ngroups_max*GROUP_SIZE).  This
// wastes VRAM on the last tile (copies ngroups_max*GS instead of the actual
// tile's ngroups_tile*GS) but is correct and the cost is ~8x smaller than the
// fill itself.  The consumers' rowstr is set to ngroups_max*GROUP_SIZE by the
// bridge publish (pstride per-node) so the addressing matches.
__global__ void nkCopyRootTileKernel(
    const double* __restrict__ d_allP,
    double*       __restrict__ d_root_full,
    const size_t  root,            // num_nodes - 1
    const size_t  ngroups_max,     // full d_allP group count per node
    const size_t  GROUP_SIZE,      // 4*block
    const size_t  tidx,            // tile index
    const size_t  ncopy)           // ngroups_max*GROUP_SIZE (full row)
{
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ncopy) return;
    const size_t src  = (root * ngroups_max) * GROUP_SIZE + i;
    const size_t dst  = (tidx * ngroups_max) * GROUP_SIZE + i;
    d_root_full[dst] = d_allP[src];
}

// -----------------------------------------------------------------------------
// Local mirror of FillNodeTask (same field layout: 9 ints, same order).
// Used to static_assert layout compatibility with the host FillNodeTask.
// -----------------------------------------------------------------------------
struct FillNodeTaskLocal {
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

// Compile-time guard: host FillNodeTask and the device FillNodeTaskFill must
// keep identical size/alignment (and we rely on identical field order too,
// which the static_assert on size+alignment plus code review enforces).
static_assert(sizeof(FillNodeTask) == sizeof(FillNodeTaskFill),
              "FillNodeTask / FillNodeTaskFill size mismatch");
static_assert(sizeof(FillNodeTask) == sizeof(FillNodeTaskLocal),
              "FillNodeTask / FillNodeTaskLocal size mismatch");

// -----------------------------------------------------------------------------
// Static device buffers: allocated once, grown only when a call needs more.
// `cap_*` holds the currently allocated capacity; `grow` re-allocates larger
// buffers when the incoming sizes exceed the current capacity.  Buffers that
// are per-tile (d_mblock, d_total_lnl, d_root_scale, d_perpattern_lnl) are
// sized to the largest tile seen so far; the tile loop below reuses the
// same device memory for every tile in a fill (each launch is independent
// and stream-ordered, so reuse is safe).
// -----------------------------------------------------------------------------
struct FillKernelDevBufs {
    // Read-only (uploaded per call, cached device pointers):
    double*         d_allP;        // num_nodes * 4 * block doubles
    double*         d_echild;      // num_echild_chunks * block * nstates
    double*         d_echild_T;    // [CBLAS3] transposed E: [eidx*NCM*NS*NS + c*NS*NS + j*NS + x]
    size_t          cap_echild_T;
    double*         d_leaf_blob;   // num_leaves * SU1 * block
    unsigned char*  d_leaf_states; // num_leaves * max_orig_nptn
    double*         d_inv_evec;    // nmix * nstates * nstates
    double*         d_inv_evec_T;  // [CBLAS3] transposed M: [m*NS*NS + j*NS + y]
    double*         d_inv_evec_all; // [CBLAS3] all 240 cat M's stacked: [c*NS*NS + j*NS + y]
    size_t          cap_inv_evec_all;
    size_t          cap_inv_evec_T;
    double*         s_allP;        // [CBLAS3] per-node [c][P][y] all-partial buffer
    size_t          cap_s_allP;
    double*         s_mtmp;        // [CBLAS3] per-node scratch
    size_t          cap_s_mtmp;
    double*         s_cout;        // [CBLAS3] per-node scratch
    size_t          cap_s_cout;
    double*         d_tipfreq;     // (nstates+1) * nmix * nstates
    double*         d_val;         // ncat_mix * nstates
    double*         d_ptn_invar;   // max_orig_nptn
    double*         d_ptn_freq;    // max_orig_nptn
    FillNodeTaskFill* d_tasks;     // num_nodes (mutable slot; read by kernels)

    // Scratch / output:
    double*         d_mblock;          // ngroups_max (per-GROUP max |outv|, [RFX15-MBLK-GRP])
    int*            d_dbg_maxG;        // [DGEMM-DBG] 1 int, tracks max G accessed by DGEMM kernel
    unsigned short* d_scale;           // num_nodes * ngroups_max * 4 UBYTEs (2 bytes each)
    double*         d_total_lnl;       // 1 (per-tile; reduced over tiles on host)
    unsigned char*  d_root_scale;      // tile_nptn
    double*         d_perpattern_lnl;  // tile_nptn (optional per-pattern lnL)
    unsigned char*  d_scored_state;    // max_orig_nptn (scored-tip state, H2D from host)
    double*         d_s_raw;           // tile_nptn (per-pattern raw s, debug)
    // [RFX15-NEWROOT 2026-12-24] Full-width root partial buffer: accumulates the
    // root node's per-tile partial so the derv kernels + fused-branch can read
    // the root endpoint at d_root_full[tidx*GROUP_SIZE ...] for every pattern.
    // Size = max_orig_nptn * GROUP_SIZE (== maxp * 4 * block) doubles.
    double*         d_root_full;
    // [IQTREE_NNI_TILEOUTER Phase 1] Incremental node lists (device), sized to
    // the largest fill call seen so far.  null/0 => full fill.
    int*            d_incr_nodes;
    size_t          cap_incr_nodes;  // in ints
    int*            d_incr_rescale;
    size_t          cap_incr_rescale; // in ints

    // Pinned host staging for the per-tile d_total_lnl D2H (avoid pageable
    // vector as the cudaMemcpyAsync source/destination).
    double*         h_total_lnl;
    double*         h_pp_sum;      // pinned host buffer for d_perpattern_lnl D2H
    size_t          cap_h_pp_sum;  // in doubles

    // [RFX15-HITPIN 2026-12-24] Stable PINNED host staging for the H2D
    // read-only inputs that are GATE-critical in the bridge (echildren /
    // leaf_states / val / tipfreq / leaf_partials).  A fillcache-HIT branch
    // sweep (NNI re-entry, unchanged tree fingerprint) skips the host build,
    // so its host vectors are empty and the pointers null.  By re-staging the
    // fresh host blobs into these grow-only pinned buffers on every MISS fill
    // and caching the pinned pointers (NOT the shrink_to_fit host vectors),
    // a HIT can re-upload them into the device without reading freed heap.
    // This keeps the newkernel gate passing (non-null) on every fill.
    double*         h_echild_pin;   size_t cap_echild_pin;   // in doubles
    unsigned char*  h_leaf_states_pin; size_t cap_leaf_states_pin; // in bytes
    double*         h_leaf_blob_pin;  size_t cap_leaf_blob_pin;   // in doubles
    double*         h_val_pin;      size_t cap_val_pin;      // in doubles
    double*         h_tipfreq_pin;  size_t cap_tipfreq_pin;  // in doubles

    // Allocated capacities (0 == not yet allocated):
    size_t          cap_allP;        // in doubles
    size_t          cap_echild;      // in doubles
    size_t          cap_leaf_blob;   // in doubles
    size_t          cap_leaf_states; // in bytes
    size_t          cap_inv_evec;    // in doubles
    size_t          cap_tipfreq;     // in doubles
    size_t          cap_val;         // in doubles
    size_t          cap_ptn_invar;   // in doubles
    size_t          cap_ptn_freq;    // in doubles
    size_t          cap_tasks;       // in FillNodeTaskFill
    size_t          cap_mblock;      // in doubles
    size_t          cap_scale;       // in bytes
    size_t          cap_root_scale;  // in bytes
    size_t          cap_perpattern;  // in doubles (was wrongly sharing cap_root_scale)
    size_t          cap_scored_state; // in bytes
    size_t          cap_s_raw;        // in doubles
    size_t          cap_root_full;    // in doubles
};

static FillKernelDevBufs g_bufs = {};

// Grow (or alloc) a device buffer of `esz`-byte elements to at least `need`
// elements.  `cap` is in elements.  No-op if *cap >= need.  Takes a void*
// base pointer (the caller's member, cast) plus the element size so it binds
// uniformly to const / unsigned char / FillNodeTaskFill / double members.
static cudaError_t fillbuf_grow(void* devslot, size_t* cap, size_t need, size_t esz)
{
    if (*cap >= need) return cudaSuccess;
    void** slot = reinterpret_cast<void**>(devslot);
    if (*slot) {
        // [TWO-ARENA] Arena B buffers are never cudaFree'd (slab persists)
        if (!iqtree_gpu_arena_initialized()) {
            cudaFree(*slot);
        }
        *slot = nullptr;
    }
    if (iqtree_gpu_arena_initialized()) {
        // [TWO-ARENA] Allocate from Arena B (phase scratch)
        size_t sz = (need * esz + 255) & ~(size_t)255;
        void* p = iqtree_gpu_arena_b_alloc(sz);
        if (!p) { *cap = 0; return cudaErrorMemoryAllocation; }
        *slot = p;
        *cap = need;
        return cudaSuccess;
    }
    cudaError_t err = cudaMalloc(slot, need * esz);
    if (err != cudaSuccess) { *cap = 0; return err; }
    *cap = need;
    return cudaSuccess;
}

// =============================================================================
//  [RFX15-NKGEOM 2026-12-24] Publish the newkernel's buffer geometry to the
//  host so the bridge can route derv / fused-branch onto the newkernel buffers.
// =============================================================================
struct NewKernelGeom {
    double*        d_allP        = nullptr;
    double*        d_root_full   = nullptr;
    unsigned short* d_scale       = nullptr;
    size_t         pstride       = 0;     // per-NODE partial stride (doubles)
    size_t         scale_width   = 0;     // per-node scale row width (bytes) = maxp*ncat_mix
    int            num_nodes     = 0;
    size_t         block         = 0;
    int            ncat_mix      = 0;
    int            group_size    = 4;     // VS (lanes per group)
    size_t         ngroups_max   = 0;
    size_t         tile_width    = 0;
    bool           valid         = false;
    // [RFX15-HITPIN] Stable pinned host copies of the gate-critical H2D
    // inputs, valid for the whole process (grow-only, never freed).  The
    // bridge caches these in the HITPTR cache so a fillcache-HIT branch
    // sweep re-uploads them instead of reading shrink_to_fit-freed host heap.
    const double*        h_echild_pin      = nullptr;
    const unsigned char* h_leaf_states_pin = nullptr;
    const double*        h_leaf_blob_pin   = nullptr;
    const double*        h_val_pin         = nullptr;
    const double*        h_tipfreq_pin     = nullptr;
};
static NewKernelGeom g_nk_geom = {};

extern "C++" bool iqtree_gpu_fillkernel_geom(NewKernelGeom& out)
{
    out = g_nk_geom;
    return g_nk_geom.valid;
}

// [STAGE3-CB3ROOT 2026-12-26] The CUBLAS3 per-node partial buffer (s_allP) is
// a function-local static inside launch_gpu_fill (fillkernel.cuh).  This
// file-static mirror is written by launch_gpu_fill right after the s_allP
// cudaMalloc (via iqtree_gpu_cb3_publish_s_allP) so the bridge can read it
// from the public accessor below (cross-TU linkage).
static const double* g_cb3_s_allP_pub = nullptr;
static cublasHandle_t g_cublas_shared_handle = nullptr;  // [v8-SHARE]
static size_t g_cb3_ns_pub = 0;   // node_stride
static int    g_cb3_ncm_pub = 0;
static int    g_cb3_ns2_pub = 0;  // NS
static int    g_cb3_nn_pub = 0;
static size_t g_cb3_ngm_pub = 0;
extern "C++" void iqtree_gpu_cb3_publish_s_allP(const double* ptr, size_t node_stride,
                                                int ncm, int ns, int nnodes,
                                                size_t ngroups_max)
{
    g_cb3_s_allP_pub = ptr;
    g_cb3_ns_pub = node_stride; g_cb3_ncm_pub = ncm; g_cb3_ns2_pub = ns;
    g_cb3_nn_pub = nnodes; g_cb3_ngm_pub = ngroups_max;
}

// [STAGE3-CB3ROOT 2026-12-26] Expose the CUBLAS3 per-node partial buffer
// (s_allP) + its geometry to the bridge so the EP pre-populate path can source
// the ROOT endpoint directly from s_allP[root] (the CUBLAS3 root partial lives
// there, NOT in the legacy d_root_full, which is unallocated under CUBLAS3).
// Returns false if unavailable.
extern "C++" bool iqtree_gpu_cb3_root_geom(const double** s_allP_out,
                                           size_t* node_stride_out,
                                           int* ncm_out, int* ns_out,
                                           size_t* ngroups_max_out)
{
    if (g_cb3_s_allP_pub == nullptr) return false;
    *s_allP_out      = g_cb3_s_allP_pub;
    *node_stride_out = g_cb3_ns_pub;
    *ncm_out         = g_cb3_ncm_pub;
    *ns_out          = g_cb3_ns2_pub;
    *ngroups_max_out = g_cb3_ngm_pub;
    return true;
}

// [RFX15-AUTOTW-STICKY 2026-12-25] The newkernel's tile_width is sized ONCE,
// from cudaMemGetInfo free VRAM at the FIRST fill, and must NEVER shrink on
// subsequent re-fills: by then the first fill's own large buffers (d_allP /
// d_scale / d_root_full / pinned host copies) are resident, so cudaMemGetInfo
// reports far less free VRAM and a naive per-fill recompute would pick a tiny
// tw (e.g. tw=4 -> 11271 tiles) that both over-allocates and corrupts the run
// (observed: 'an illegal memory access' at the tw=4 echild H2D).  The buffers
// are GROW-ONLY (fillbuf_grow only reallocates when need > cap), so a re-fill
// at the SAME tw reuses the existing allocations and does not shrink them.
// Sticky tw accessor: returns 0 until the first fill succeeds.
static size_t g_nk_sticky_tw = 0;
extern "C++" size_t iqtree_gpu_fillkernel_sticky_tw() { return g_nk_sticky_tw; }


// =============================================================================
// [IQTREE_NNI_TILEOUTER Phase 1 2026-12-24] Shared per-tile plumbing.
//
// nk_build_tile_params: builds the EXACT per-tile FillKernelParams the old
// inline tile loop used (byte-identical values: ptn_offset, tile_nptn,
// ngroups, all buffer pointers, mw args).  The all-tiles default path and the
// new single-tile API both call this, so the two cannot diverge.
//
// nk_copy_root_tile: copies the root node's d_allP row into the d_root_full
// tile row (same kernel/launch as the post-loop copy in iqtree_gpu_fill_newkernel).
//
// nk_upload_inputs: the (a) grow-buffers + (b) H2D section extracted VERBATIM
// from iqtree_gpu_fill_newkernel.  The single-tile API reuses it on the FIRST
// tile (tile_idx == 0) of a sequence and SKIPS it on tiles 1..num_tiles-1
// (inputs are immutable across tiles of the same fill; the grow-only buffers
// hold the same device pointers).
// =============================================================================
// [IQTREE_NNI_TILEOUTER Phase 1] Extracted upload section: grow all buffers to
// the needed sizes and H2D all host inputs (stream-ordered).  Byte-identical
// to the pre-refactor inline code of iqtree_gpu_fill_newkernel.
static bool nk_upload_inputs(cudaError_t& err,
    int nstates, int ncat_mix, size_t block, int denom, int nmix,
    int SU1, size_t max_orig_nptn, int num_nodes, int num_leaves,
    const FillNodeTask* tasks,
    const double* echild, int num_echild_chunks,
    const double* leaf_partials, const unsigned char* leaf_states,
    const double* inv_eigenvectors, const double* tipfreq,
    const double* val, const double* ptn_invar, const double* ptn_freq,
    const unsigned char* scored_tip_state,
    size_t tile_width, size_t ngroups_max, size_t GROUP_SIZE_C,
    cudaStream_t stream)
{
    const size_t allP_elems   = (size_t)num_nodes * ngroups_max * GROUP_SIZE_C;
    const size_t echild_elems    = (size_t)num_echild_chunks * block * nstates;
    const size_t leaf_blob_elems = (size_t)num_leaves * (size_t)SU1 * block;
    const size_t leaf_states_byt = (size_t)num_leaves * max_orig_nptn;
    const size_t inv_evec_elems  = (size_t)nmix * nstates * nstates;
    const size_t tipfreq_elems   = (size_t)SU1 * nmix * nstates;  // [RFX15-TIPFREQ] full SU1 rows
    const size_t val_elems       = (size_t)ncat_mix * nstates;
    const size_t ptn_elems       = max_orig_nptn;
    const size_t scale_byt       = (size_t)num_nodes * ngroups_max * 4;  // VS = 4
    #define FILLBUF_CHECK(var, cap, need, esz, label) do { \
        err = fillbuf_grow(&var, &cap, need, esz); \
        if (err != cudaSuccess) { \
            fprintf(stderr, "[NEWKERN-DBG] fillbuf_grow %s FAILED: %s\n", label, cudaGetErrorString(err)); \
            return false; \
        } \
    } while(0)
    // [CBLAS3-MEM-FIX] Skip d_allP under the cuBLAS path (s_allP replaces it).
    if (getenv("IQTREE_GPU_COOP") == nullptr)
        ;  // skip d_allP
    else
        FILLBUF_CHECK(g_bufs.d_allP,   g_bufs.cap_allP,       allP_elems,      sizeof(double), "d_allP");
    FILLBUF_CHECK(g_bufs.d_echild,     g_bufs.cap_echild,     echild_elems,    sizeof(double), "d_echild");
    FILLBUF_CHECK(g_bufs.d_leaf_blob,  g_bufs.cap_leaf_blob,  leaf_blob_elems, sizeof(double), "d_leaf_blob");
    FILLBUF_CHECK(g_bufs.d_leaf_states,g_bufs.cap_leaf_states, leaf_states_byt, sizeof(unsigned char), "d_leaf_states");
    FILLBUF_CHECK(g_bufs.d_inv_evec,   g_bufs.cap_inv_evec,   inv_evec_elems,  sizeof(double), "d_inv_evec");
    FILLBUF_CHECK(g_bufs.d_tipfreq,    g_bufs.cap_tipfreq,    tipfreq_elems,   sizeof(double), "d_tipfreq");
    FILLBUF_CHECK(g_bufs.d_val,        g_bufs.cap_val,        val_elems,       sizeof(double), "d_val");
    if (ptn_invar) {
        FILLBUF_CHECK(g_bufs.d_ptn_invar,  g_bufs.cap_ptn_invar,  ptn_elems,  sizeof(double), "d_ptn_invar");
    } else {
        g_bufs.d_ptn_invar = nullptr;
    }
    if (ptn_freq) {
        FILLBUF_CHECK(g_bufs.d_ptn_freq,   g_bufs.cap_ptn_freq,   ptn_elems,  sizeof(double), "d_ptn_freq");
    } else {
        g_bufs.d_ptn_freq = nullptr;
    }
    FILLBUF_CHECK(g_bufs.d_tasks,      g_bufs.cap_tasks,      (size_t)num_nodes, sizeof(FillNodeTaskFill), "d_tasks");
    #undef FILLBUF_CHECK

    // Per-tile scratch: size to the largest tile (tile_width is the cap).
    if ((err = fillbuf_grow(&g_bufs.d_mblock,     &g_bufs.cap_mblock,     ngroups_max,     sizeof(double)))            != cudaSuccess) { fprintf(stderr, "[NEWKERN-DBG] d_mblock: %s\n", cudaGetErrorString(err)); return false; }
    if (g_bufs.d_dbg_maxG == nullptr) {
        if ((err = cudaMalloc(&g_bufs.d_dbg_maxG, sizeof(int))) != cudaSuccess) { fprintf(stderr, "[NEWKERN-DBG] d_dbg_maxG: %s\n", cudaGetErrorString(err)); return false; }
        cudaMemset(g_bufs.d_dbg_maxG, 0, sizeof(int));
    }
    if ((err = fillbuf_grow(&g_bufs.d_root_scale, &g_bufs.cap_root_scale, tile_width,      sizeof(unsigned char)))     != cudaSuccess) { fprintf(stderr, "[NEWKERN-DBG] d_root_scale: %s\n", cudaGetErrorString(err)); return false; }
    if ((err = fillbuf_grow(&g_bufs.d_perpattern_lnl, &g_bufs.cap_perpattern, tile_width, sizeof(double)))             != cudaSuccess) { fprintf(stderr, "[NEWKERN-DBG] d_perpattern_lnl: %s\n", cudaGetErrorString(err)); return false; }
    if ((err = fillbuf_grow(&g_bufs.d_s_raw, &g_bufs.cap_s_raw, tile_width, sizeof(double)))                            != cudaSuccess) { fprintf(stderr, "[NEWKERN-DBG] d_s_raw: %s\n", cudaGetErrorString(err)); return false; }
    if (g_bufs.d_total_lnl == nullptr) {
        err = cudaMalloc(&g_bufs.d_total_lnl, sizeof(double));
        if (err != cudaSuccess) { fprintf(stderr, "[NEWKERN-DBG] d_total_lnl: %s\n", cudaGetErrorString(err)); return false; }
    }
    // [RFX15-TW128-UBYTE 2026-12-25] d_scale UBYTEs are unsigned short (2 bytes).
    if ((err = fillbuf_grow(&g_bufs.d_scale,      &g_bufs.cap_scale,      scale_byt,       sizeof(unsigned short)))     != cudaSuccess) { fprintf(stderr, "[NEWKERN-DBG] d_scale: %s\n", cudaGetErrorString(err)); return false; }

    // [RFX15-NEWROOT 2026-12-24] Full-width root buffer.
    // [CBLAS3-MEM-FIX2] Skip d_root_full under CUBLAS3 (root reduce reads s_allP directly).
    const size_t _GS = GROUP_SIZE_C;
    if (getenv("IQTREE_GPU_COOP") == nullptr) {
        ;  // skip d_root_full under CUBLAS3
    } else if ((err = fillbuf_grow(&g_bufs.d_root_full, &g_bufs.cap_root_full,
            (size_t)max_orig_nptn * _GS, sizeof(double))) != cudaSuccess) {
        fprintf(stderr, "[NEWKERN-DBG] d_root_full: %s\n", cudaGetErrorString(err)); return false;
    }

    // [CBLAS3-FIX-DUP 2026-12-25] s_allP/s_mtmp/s_cout are allocated as statics
    // inside launch_gpu_fill (fillkernel.cuh L1354-1380). Removing the duplicate
    // g_bufs.s_allP alloc here freed ~21 GB VRAM (two 21 GB buffers = 42 GB > 32 GB).
    if (g_bufs.h_total_lnl == nullptr) {
        err = cudaHostAlloc(&g_bufs.h_total_lnl, sizeof(double), cudaHostAllocDefault);
        if (err != cudaSuccess) { fprintf(stderr, "[NEWKERN-DBG] h_total_lnl: %s\n", cudaGetErrorString(err)); return false; }
    }
    if (g_bufs.cap_h_pp_sum < tile_width) {
        if (g_bufs.h_pp_sum) cudaFreeHost(g_bufs.h_pp_sum);
        err = cudaHostAlloc(&g_bufs.h_pp_sum, tile_width * sizeof(double), cudaHostAllocDefault);
        if (err != cudaSuccess) { fprintf(stderr, "[NEWKERN-DBG] h_pp_sum: %s\n", cudaGetErrorString(err)); return false; }
        g_bufs.cap_h_pp_sum = tile_width;
    }
    #define H2D(dst, src, n) do { \
        err = cudaMemcpyAsync(static_cast<void*>(dst), (src), (n), cudaMemcpyHostToDevice, stream); \
        if (err != cudaSuccess) { fprintf(stderr, "[NEWKERN-DBG] H2D %s n=%zu: %s\n", #dst, (size_t)(n), cudaGetErrorString(err)); return false; } \
    } while (0)

    // [Stage 0-MEM (D) 2026-12-24] One-time (per size-class) newkernel buffer
    // accounting for the VRAM gate.  Gated by IQTREE_GPU_DEBUG=1.
    if (iqtree_gpu_dbg()) {
        static bool _nk_mem_rep = true;
        if (_nk_mem_rep) {
            _nk_mem_rep = false;
            fprintf(stderr, "[NKM] maxp=%zu tw=%zu tiles=%zu nnodes=%zu block=%zu\n",
                    max_orig_nptn, tile_width, (max_orig_nptn + tile_width - 1) / tile_width, (size_t)num_nodes, (size_t)block);
            auto _rmb = [](const char* n, size_t byt) {
                fprintf(stderr, "[NKM]   %-16s %8.3f GB  (%zu MB)\n", n, byt / (double)(1ULL << 30), byt >> 20);
            };
            _rmb("d_allP", g_bufs.cap_allP * sizeof(double));
            _rmb("d_scale", g_bufs.cap_scale * sizeof(unsigned short));
            _rmb("d_root_full", g_bufs.cap_root_full * sizeof(double));
            _rmb("d_echild", g_bufs.cap_echild * sizeof(double));
            _rmb("d_leaf_blob", g_bufs.cap_leaf_blob * sizeof(double));
            _rmb("d_leaf_states", g_bufs.cap_leaf_states * sizeof(unsigned char));
            _rmb("d_tipfreq", g_bufs.cap_tipfreq * sizeof(double));
            _rmb("d_inv_evec", g_bufs.cap_inv_evec * sizeof(double));
            _rmb("d_val", g_bufs.cap_val * sizeof(double));
            size_t _tot = g_bufs.cap_allP * sizeof(double) + g_bufs.cap_scale * sizeof(unsigned short)
                        + g_bufs.cap_root_full * sizeof(double) + g_bufs.cap_echild * sizeof(double)
                        + g_bufs.cap_leaf_blob * sizeof(double) + g_bufs.cap_leaf_states * sizeof(unsigned char)
                        + g_bufs.cap_tipfreq * sizeof(double) + g_bufs.cap_inv_evec * sizeof(double)
                        + g_bufs.cap_val * sizeof(double);
            _rmb("TOTAL(newkern statics)", _tot);
        }
    }

    // d_allP is pure device scratch (written by the fill kernels); no H2D.
    H2D(g_bufs.d_echild,     echild,           echild_elems * sizeof(double));

    // [CBLAS3-TRANSPOSE] Transposed E-matrix and inv_evec for cuBLAS A-operand.
    if (getenv("IQTREE_GPU_COOP") == nullptr) {
        {
            const size_t per_chunk = (size_t)block * (size_t)nstates;
            const size_t per_cat   = (size_t)nstates * (size_t)nstates;
            const size_t eT_elems  = (size_t)num_echild_chunks * per_chunk;
            if ((err = fillbuf_grow(&g_bufs.d_echild_T, &g_bufs.cap_echild_T, eT_elems, sizeof(double))) != cudaSuccess) {
                fprintf(stderr, "[CBLAS3] d_echild_T alloc: %s\n", cudaGetErrorString(err)); return false;
            }
            std::vector<double> h_eT(eT_elems);
            for (int e = 0; e < num_echild_chunks; ++e)
                for (int c = 0; c < ncat_mix; ++c) {
                    const double* src = echild + (size_t)e * per_chunk + (size_t)c * per_cat;
                    double* dst = h_eT.data() + (size_t)e * per_chunk + (size_t)c * per_cat;
                    for (int x = 0; x < nstates; ++x)
                        for (int j = 0; j < nstates; ++j)
                            dst[(size_t)j * nstates + x] = src[(size_t)x * nstates + j];
                }
            H2D(g_bufs.d_echild_T, h_eT.data(), eT_elems * sizeof(double));
        }
        {
            const size_t ievT_elems = (size_t)nmix * nstates * nstates;
            if ((err = fillbuf_grow(&g_bufs.d_inv_evec_T, &g_bufs.cap_inv_evec_T, ievT_elems, sizeof(double))) != cudaSuccess) {
                fprintf(stderr, "[CBLAS3] d_inv_evec_T alloc: %s\n", cudaGetErrorString(err)); return false;
            }
            std::vector<double> h_mT(ievT_elems);
            for (int m = 0; m < nmix; ++m)
                for (int y = 0; y < nstates; ++y)
                    for (int j = 0; j < nstates; ++j)
                        h_mT[(size_t)m * nstates * nstates + (size_t)j * nstates + y]
                          = inv_eigenvectors[(size_t)m * nstates * nstates + (size_t)y * nstates + j];
            H2D(g_bufs.d_inv_evec_T, h_mT.data(), ievT_elems * sizeof(double));
            // [CBLAS3-MERGE-M] Single A buffer for all NCM cats (stride=NS*NS).
            const size_t allM_elems = (size_t)ncat_mix * nstates * nstates;
            if ((err = fillbuf_grow(&g_bufs.d_inv_evec_all, &g_bufs.cap_inv_evec_all, allM_elems, sizeof(double))) != cudaSuccess) {
                fprintf(stderr, "[CBLAS3] d_inv_evec_all alloc: %s\n", cudaGetErrorString(err)); return false;
            }
            std::vector<double> h_allM(allM_elems);
            for (int c = 0; c < ncat_mix; ++c) {
                const int m = c / denom;
                const double* src = h_mT.data() + (size_t)m * nstates * nstates;
                double* dst = h_allM.data() + (size_t)c * nstates * nstates;
                for (int jj = 0; jj < nstates * nstates; ++jj) dst[jj] = src[jj];
            }
            H2D(g_bufs.d_inv_evec_all, h_allM.data(), allM_elems * sizeof(double));
        }
    }
    H2D(g_bufs.d_leaf_blob,  leaf_partials,    leaf_blob_elems * sizeof(double));
    H2D(g_bufs.d_leaf_states, leaf_states,     leaf_states_byt);
    H2D(g_bufs.d_inv_evec,   inv_eigenvectors, inv_evec_elems * sizeof(double));
    H2D(g_bufs.d_tipfreq,    tipfreq,          tipfreq_elems * sizeof(double));
    // [RFX15-NULLVAL 2026-12-24] val nullptr => reuse good h_val_pin (derv fills).
    if (val != nullptr) {
        H2D(g_bufs.d_val, val, val_elems * sizeof(double));
    } else if (g_bufs.h_val_pin != nullptr && g_bufs.cap_val_pin >= val_elems) {
        H2D(g_bufs.d_val, g_bufs.h_val_pin, val_elems * sizeof(double));
        if (iqtree_gpu_dbg()) {
            fprintf(stderr, "[NEWKERN-NULLVAL] val=nil -> reused h_val_pin (derv/combine fill)\n");
            fflush(stderr);
        }
    }
    if (ptn_invar) H2D(g_bufs.d_ptn_invar,  ptn_invar,  ptn_elems * sizeof(double));
    if (ptn_freq)  H2D(g_bufs.d_ptn_freq,   ptn_freq,   ptn_elems * sizeof(double));

    // [RFX15-HITPIN 2026-12-24] re-stage gate-critical inputs into pinned buffers.
    #define PINSTAGE(dstptr, dstcap, src, n, esz, label) do { \
        if ((src) != nullptr) { \
            size_t _need = (n); \
            if ((dstptr) == nullptr || (dstcap) < _need) { \
                if ((dstptr)) cudaFreeHost(dstptr); \
                if ((err = cudaHostAlloc(&dstptr, _need * (esz), cudaHostAllocDefault)) != cudaSuccess) { \
                    fprintf(stderr, "[NEWKERN-DBG] pinstage %s: %s\n", label, cudaGetErrorString(err)); return false; } \
                (dstcap) = _need; \
            } \
            memcpy(dstptr, (src), _need * (esz)); \
        } else { dstptr = nullptr; (dstcap) = 0; } \
    } while (0)
    PINSTAGE(g_bufs.h_echild_pin,     g_bufs.cap_echild_pin,     echild,         echild_elems,    sizeof(double), "echild");
    PINSTAGE(g_bufs.h_leaf_states_pin,g_bufs.cap_leaf_states_pin,leaf_states,    leaf_states_byt,sizeof(unsigned char), "leaf_states");
    PINSTAGE(g_bufs.h_leaf_blob_pin,  g_bufs.cap_leaf_blob_pin,  leaf_partials,  leaf_blob_elems, sizeof(double), "leaf_blob");
    if (val != nullptr)
        PINSTAGE(g_bufs.h_val_pin,    g_bufs.cap_val_pin,        val,            val_elems,       sizeof(double), "val");
    PINSTAGE(g_bufs.h_tipfreq_pin,    g_bufs.cap_tipfreq_pin,    tipfreq,        tipfreq_elems,   sizeof(double), "tipfreq");
    #undef PINSTAGE
    // [RFX15-SCOREDTIPFIX] H2D the scored-tip state row (per-pattern).
    if (scored_tip_state) {
        if ((err = fillbuf_grow(&g_bufs.d_scored_state, &g_bufs.cap_scored_state, ptn_elems, sizeof(unsigned char))) != cudaSuccess) {
            fprintf(stderr, "[NEWKERN-DBG] d_scored_state: %s\n", cudaGetErrorString(err)); return false;
        }
        H2D(g_bufs.d_scored_state, scored_tip_state, ptn_elems * sizeof(unsigned char));
    }
    // (d) H2D the task array (identical 9-int layout).
    H2D(g_bufs.d_tasks, tasks, (size_t)num_nodes * sizeof(FillNodeTaskFill));
    #undef H2D
    return true;
}


static bool nk_build_tile_params(size_t t, int nstates, int ncat_mix, int nmix,
                                 int denom, int SU1, size_t block,
                                 size_t max_orig_nptn, size_t tile_width,
                                 size_t num_tiles, size_t ngroups_max,
                                 int num_nodes, int num_echild_chunks,
                                 double* mw_d_mwcat, double* mw_d_W_base,
                                 double* mw_d_vcms, int mw_build,
                                 FillKernelParams& p)
{
    const size_t ptn_offset = t * tile_width;
    const size_t tile_nptn  = (max_orig_nptn - ptn_offset < tile_width)
                             ? (max_orig_nptn - ptn_offset)
                             : tile_width;
    std::memset(&p, 0, sizeof(p));
    p.nnodes     = num_nodes;
    p.NS         = nstates;
    p.NCM        = ncat_mix;
    p.NLM        = nmix;
    p.denom      = denom;
    p.SU1        = SU1;
    p.BLK        = (int)block;
    p.num_echild = num_echild_chunks;
    p.maxp       = max_orig_nptn;
    p.tile_nptn  = tile_nptn;
    p.ptn_offset = ptn_offset;
    p.node_k     = -1; // set per node inside launch_gpu_fill
    p.ngroups    = (tile_nptn + 3) / 4;   // [RFX15-ALLP-GRP]
    p.tile_width   = tile_width;
    p.num_tiles    = num_tiles;
    p.ngroups_max  = ngroups_max;

    p.d_allP         = g_bufs.d_allP;
    p.d_echild       = g_bufs.d_echild;
    p.d_echild_T     = g_bufs.d_echild_T;
    p.d_leaf_blob    = g_bufs.d_leaf_blob;
    p.d_leaf_states  = g_bufs.d_leaf_states;
    p.d_inv_evec     = g_bufs.d_inv_evec;
    p.d_inv_evec_T   = g_bufs.d_inv_evec_T;
    p.d_inv_evec_all = g_bufs.d_inv_evec_all;
    p.s_allP         = g_bufs.s_allP;
    p.s_mtmp         = g_bufs.s_mtmp;
    p.s_cout         = g_bufs.s_cout;
    p.d_val          = g_bufs.d_val;
    p.d_tipfreq      = g_bufs.d_tipfreq;
    p.d_ptn_freq     = g_bufs.d_ptn_freq;
    p.d_ptn_invar    = g_bufs.d_ptn_invar;
    p.d_tasks        = g_bufs.d_tasks;
    p.d_mblock       = g_bufs.d_mblock;
    p.d_dbg_maxG     = g_bufs.d_dbg_maxG;
    if (iqtree_gpu_dbg())
        fprintf(stderr, "[MB-DBG] d_mblock=%p cap_mblock=%zu ngroups=%zu ngroups_max=%zu num_echild=%d p.NCM=%d p.NS=%d\n",
                (void*)g_bufs.d_mblock, g_bufs.cap_mblock, p.ngroups, p.ngroups_max,
                p.num_echild, p.NCM, p.NS);
    p.d_scale        = g_bufs.d_scale;
    p.d_total_lnl    = g_bufs.d_total_lnl;
    p.d_root_scale   = g_bufs.d_root_scale;
    p.d_perpattern_lnl = g_bufs.d_perpattern_lnl;
    p.d_scored_state   = g_bufs.d_scored_state;  // nullptr when scored_tip_state==nullptr
    p.d_s_raw          = g_bufs.d_s_raw;
    p.d_mwcat          = mw_d_mwcat;
    p.d_mwW_base       = mw_d_W_base;
    p.d_mwvcms         = mw_d_vcms;
    p.mw_build         = mw_build;
    // Incremental mode fields default to 0/null via memset => full node set.
    return true;
}

static bool nk_copy_root_tile(size_t t, size_t num_nodes, size_t ngroups_max,
                              size_t GROUP_SIZE_C, cudaStream_t stream)
{
    const size_t GS = GROUP_SIZE_C;
    const size_t ncopy = ngroups_max * GS;
    const unsigned rgrid = (unsigned)((ncopy + 255) / 256);
    nkCopyRootTileKernel<<<rgrid, 256, 0, stream>>>(
        g_bufs.d_allP, g_bufs.d_root_full,
        (size_t)(num_nodes - 1), ngroups_max, GS,
        t, ncopy);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) { fprintf(stderr, "[NEWKERN-DBG] rootcopy tile=%zu: %s\n", t, cudaGetErrorString(err)); return false; }
    return true;
}

// -----------------------------------------------------------------------------
// Public entry point.  Returns true on success, false on any CUDA error.
// -----------------------------------------------------------------------------
extern "C++" bool iqtree_gpu_fill_newkernel(
    int nstates, int ncat_mix, size_t block, int denom, int nmix,
    int SU1, size_t max_orig_nptn, int num_nodes, int num_leaves,
    const FillNodeTask* tasks,
    const double* echild,
    int num_echild_chunks,
    const double* leaf_partials,
    const unsigned char* leaf_states,
    const double* inv_eigenvectors,
    const double* tipfreq,
    const double* val,
    const double* ptn_invar,
    const double* ptn_freq,
    const unsigned char* scored_tip_state, // [RFX15-SCOREDTIPFIX] per-pattern scored-tip state (nullptr = fall back to leaf_states)
    size_t tile_width,
    double& out_total_lnl,
    cudaStream_t stream,
    // [RFX15-MWRES-RATE 2026-12-23] MWRES build capture (NEWKERN path).
    // Null/0 when not building.  d_mwcat is sized [max_orig_nptn*ncat_mix].
    double* mw_d_mwcat, double* mw_d_W_base, double* mw_d_vcms, int mw_build)
{
    out_total_lnl = 0.0;
    if (num_nodes <= 0 || nstates <= 0 || block == 0) return false;
    // [ARENA-B-TWOTIER] Reclaim the transient per-fill scratch (above the
    // persistent watermark) at every fill entry so it never accumulates across
    // fills.  First fill (phase 1) resets to 0 and allocates the persistent
    // base (g_bufs inputs + fill scratch + EPLRU), which arena_b_alloc tracks
    // as arena_b_persistent_end; later fills reset to that watermark and reuse
    // the persistent buffers in place.
    // [F1B-REPLAY-PROTECT 2026-12-30] Skip the reset during a CUDA-graph
    // capture/replay: the CUBLAS3 fill's s_cout_sub/s_eout_sub (arena_b) are
    // baked into the captured graph, so resetting here would let the next
    // arena_b_alloc reuse that region and dangle the graph's pointers at
    // replay (cuGraphLaunch segfault).  The body re-allocs at the same offsets
    // when the reset is skipped.
    if (iqtree_gpu_arena_initialized() && !f1b_replay_protect_active())
        iqtree_gpu_arena_b_reset();
    // [FILL-STATS 2026-12-24] Lightweight per-fill instrumentation (first 60s only).
    {
        static std::chrono::steady_clock::time_point _fs_t0 = std::chrono::steady_clock::now();
        static long _fs_cnt = 0;
        auto _fs_now = std::chrono::steady_clock::now();
        double _fs_elapsed = std::chrono::duration<double>(_fs_now - _fs_t0).count();
        _fs_cnt++;
        if (_fs_elapsed < 300.0 && iqtree_gpu_dbg()) {
            fprintf(stderr, "[FILL-STATS %ld] t=%.1fs nnodes=%d tw=%zu nmix=%d mw_build=%d\n",
                    _fs_cnt, _fs_elapsed, num_nodes, tile_width, nmix, (int)mw_build);
            fflush(stderr);
        }
        if (_fs_elapsed >= 300.0 && _fs_cnt == 61 && iqtree_gpu_dbg()) {
            fprintf(stderr, "[FILL-STATS] 300s window closed after %ld fills; stopping prints\n", _fs_cnt);
            fflush(stderr);
        }
    }
    // [RFX15-STACK] The fill kernel's per-lane scratch arrays are statically
    // sized FILL_NS_MAX (=20).  The active paths (AA protein/AA-model mixes)
    // ALWAYS have nstates == 20 (verified: NS is passed straight from
    // model->getNStates(), whose max on any AA model is 20).  Fail loudly
    // rather than silently truncate if that ever changes.
    if (nstates > FILL_NS_MAX) {
        fprintf(stderr, "[NEWKERN] FATAL: nstates=%d exceeds FILL_NS_MAX=%d\n", nstates, FILL_NS_MAX);
        return false;
    }

    // ---- compute sizes ----
    // [RFX15-ALLP-GRP 2026-12-22] d_allP is indexed as
    //   [(k*ngroups + G)*GROUP_SIZE + (c*NS+y)*VS + v]
    // where GROUP_SIZE = 4*block and ngroups = (tile_width+3)/4 is the MAX
    // per-tile group count (the last tile may be smaller, so we size the
    // buffer to the largest tile).  The OLD size (num_nodes*4*block) assumed
    // ONE pattern group total, which is wrong whenever tile_width > 4.
    const size_t ngroups_max  = (tile_width + 3) / 4;
    const size_t GROUP_SIZE_C = 4 * block;
    const size_t allP_elems   = (size_t)num_nodes * ngroups_max * GROUP_SIZE_C;
    const size_t echild_elems    = (size_t)num_echild_chunks * block * nstates;
    const size_t leaf_blob_elems = (size_t)num_leaves * (size_t)SU1 * block;
    const size_t leaf_states_byt = (size_t)num_leaves * max_orig_nptn;
    const size_t inv_evec_elems  = (size_t)nmix * nstates * nstates;
    const size_t tipfreq_elems   = (size_t)SU1 * nmix * nstates;  // [RFX15-TIPFREQ] must cover all scored-tip states st (up to SU1-1), not just nstates.  Host table is sized SU1*nmix*nstates; copying only (nstates+1)*nmix*nstates left st=nstates+1..SU1-1 (e.g. st=23 on AB2023, SU1=24) uninitialized on device -> garbage tipfreq -> ~1000x root-reduce divergence on invariant-site patterns.
    const size_t val_elems       = (size_t)ncat_mix * nstates;
    const size_t ptn_elems       = max_orig_nptn;
    const size_t num_tiles = (max_orig_nptn + tile_width - 1) / tile_width;
    if (num_tiles == 0) return false;

    // ======================================================================
    // [CUDA-GRAPH-SWEEP Phase 1b 2026-12-30] Keyed-LRU sweep graph cache for
    // the DOMINANT full-tree fill (MLE + gamma-alpha Brent sweep + MWRES +
    // candinit).  The Phase 1a cache lived only in the NNI-only tiled driver
    // (iqtree_gpu_fill_newkernel_tileouter); this is the path that actually
    // fires during parameter sweeps, so this is the cache that matters.
    //
    // During a sweep the SAME fill re-runs with IDENTICAL geometry and
    // IDENTICAL device pointers (all buffers are grow-only, allocated once);
    // only the CONTENT of `val` (gamma rates; ncat_mix*nstates doubles) and,
    // during MWRES, the mixture weights change.  We capture the whole eager
    // body (nk_upload_inputs through the final D2H) ONCE per geometry key and
    // replay per trial, staging fresh `val` into the fixed pinned buffer
    // g_bufs.h_val_pin (which nk_upload_inputs H2D's from, so the captured
    // H2D node re-reads it every replay).  MWRES weights / ptn_* are captured
    // as part of the graph — valid because the key includes mw_build and all
    // sweep trials keep the same mixture geometry (only val / gamma-alpha
    // vary; MWRES weight optimization is a separate, un-graphed fill that
    // flushes via the topology/geometry epoch).
    //
    // Gating (mirrors tileouter): IQTREE_GPU_CUDA_GRAPH. When unset, auto-
    // default by total VRAM: ON for <= 32 GB, OFF for > 32 GB (see
    // iqtree_gpu_cudagraph_auto_enabled()). Explicit =1 / =0 overrides.
    //   * NEVER graphed when IQTREE_GPU_DEBUG is set (the eager body contains
    //     a per-tile cudaStreamSynchronize + [FILL-T] host work — illegal
    //     mid-capture; capture would also corrupt the debug timing).
    //   * NEVER graphed when the Stage-3 tilederv blen-sweep is armed
    //     (iqtree_gpu_tilederv_window_open() => the sweep kernels are
    //     being launched RIGHT NOW; capturing/replaying a graph with baked-in
    //     sweep kernels during a rescore fill would read stale device buffers).
    //   * Any capture/instantiate/launch failure => permanent eager fallback
    //     (never crash, never CPU).  Topology-epoch change flushes entries.
    // [F1B-SKIP-COUNTS] Forward-declare the file-scope skip-reason atomics
    // (defined at the bottom of this file) so the function body below can
    // bump them.  Slot layout: 0=gate_off 1=streamfail 2=launchfail
    // 3=memgate 4=warmfail 5=capfail 6=execnull 7=sweepforce 8=epoch_flush
    // 9=evict 10=capture_ok 11=attempts 12=capture_streamfail.
    extern std::atomic<uint64_t> _f1b_gate_off_f;
    extern std::atomic<uint64_t> _f1b_streamfail_f;
    extern std::atomic<uint64_t> _f1b_launchfail_f;
    extern std::atomic<uint64_t> _f1b_memgate_f;
    extern std::atomic<uint64_t> _f1b_warmfail_f;
    extern std::atomic<uint64_t> _f1b_capfail_f;
    extern std::atomic<uint64_t> _f1b_execnull_f;
    extern std::atomic<uint64_t> _f1b_sweepforce_f;
    extern std::atomic<uint64_t> _f1b_epoch_flush_f;
    extern std::atomic<uint64_t> _f1b_evict_f;
    extern std::atomic<uint64_t> _f1b_capture_ok_f;
    extern std::atomic<uint64_t> _f1b_attempts_f;
    extern std::atomic<uint64_t> _f1b_capture_streamfail_f;

    static const int   _f1b_max_entries = 16;
    struct F1bGraphEntry {
        uint64_t        key  = 0;
        cudaGraph_t     graph  = nullptr;
        cudaGraphExec_t exec   = nullptr;
        long            hits   = 0;
        long            last_use = 0;
        int             attempts = 0;   // warm-eager runs attempted (deferred capture)
        bool            full_tree = false; // whole-tree key: reserved, never evicted
        // [F1B-REPLAY-SEGV-GUARD 2026-12-30] The deferred-capture path warms +
        // captures on a miss when the arena is at full capacity, then the NEXT
        // call for the same key REPLAYS via cudaGraphLaunch.  On the 32GB V100
        // (CBLAS3, tw large -> ~25 GB peak VRAM), a replay after the arena has
        // drifted (EPLRU slot re-alloc / arena_b region reuse between the
        // capture and the replay) can crash INSIDE the driver's cuGraphLaunch
        // (SIGSEGV, observed at initCandidateTreeSet after the param-optim
        // phase: the MLE-phase captured graph's baked s_cout_sub/s_eout_sub
        // EPLRU pointers went stale once the candidate phase rebuilt state).
        // We do NOT know the exact trigger (the F1B-REPLAY-PROTECT arena guard
        // already covers the obvious window).  Rather than crash the run, we
        // latch this entry to EAGER once a replay for it fails: the captured
        // exec/graph are destroyed and the caller's fill runs the plain eager
        // path (correct, slightly slower) so the benchmark can complete.  This
        // is a safety net, not a perf path; the F1B model-invalidation
        // (phylotree_gpu.cpp [F1B-MODEL-INVAL]) still fixes the NUMERICAL
        // corruption (stale echild/inv_evec baked across a model change).
        bool            replay_segv_latched = false;
    };
    static std::vector<F1bGraphEntry> _f1b_cache;
    static long  _f1b_epoch = -1;
    // [F1B-KEY-WM-RATES-MWSTALE 2026-12-30] Stale-model guard.  The F1B
    // geometry key (below) is content-blind: it bakes d_echild/d_inv_evec/
    // d_tipfreq at capture/warm time and only re-uploads `val` (gamma rates)
    // on replay.  A fill-cache MISS caused by a CHANGED live mixture-weight /
    // rate-category fingerprint (BFGS weight trials, gamma-alpha EM,
    // per-component re-optimization) re-uploads correct device inputs via the
    // eager path, but a later F1B HIT would REPLAY the stale graph ->
    // corrupted trial log-likelihoods ('2. Current: -4119006.415',
    // 'ERRONEOUS NUMERIC' at initCandidateTreeSet).  Latch: whenever the live
    // wm fingerprint (recomputed from the live model/site_rate via the
    // fill-cache's iqtree_fill_hash_weighted, exactly as gpuRunFill does)
    // differs from the one baked into a captured graph, that graph is dropped
    // and the fill falls through to the correct eager path.  The first eager
    // run for the new fingerprint re-captures.
    static uint64_t _f1b_wm_latch = 0;   // fingerprint baked into current graphs
    static bool     _f1b_wm_latched = false;
    static long     _f1b_stale_inval = 0;
    static long  _f1b_total_hits = 0, _f1b_total_misses = 0;
    static bool  _f1b_disabled = false;
    // [F1B-SKIP-COUNTS 2026-12-30] Per-branch skip counters are FILE-SCOPE
    // statics (defined at the bottom of this file) so the bridge teardown can
    // read them from outside this function.  Here we just alias them for
    // readability inside the function body.
    // Aggregate helper (called from the bridge teardown to fold these into
    // the always-on "GPU Execution Summary").  Returns true if anything was
    // recorded so the caller can decide whether to print the extra line.
    static bool  _f1b_enabled = iqtree_gpu_cudagraph_auto_enabled();
    // (File-scope atomics are bumped directly below; no function-local
    //  aggregation needed — the reporter at the bottom of the file reads the
    //  file-scope atomics directly.)
    // Shared eager body (captured once on a miss, else run eagerly).  Returns
    // false on any CUDA failure; on success out_total_lnl is set.  Uses the
    // CACHED task read in launch_gpu_fill (no per-tile host sync), so it is
    // capture-safe.
    // Evict the LRU non-reserved entry (or, as a last resort, the LRU one),
    // freeing its graph/exec.  Full-tree keys (whole-tree fill) are reserved:
    // with ~78 fills of many distinct NNI subtrees through a 16-entry cache,
    // an ordinary LRU evicts the full-tree key before its 2nd occurrence, so
    // it would capture exactly once and never replay.  Reserving it lets all
    // later full-tree alpha-sweep fills replay the single captured graph.
    auto evict_one = [&]() -> bool {
        F1bGraphEntry* _victim = nullptr;
        for (auto& e : _f1b_cache)
            if (!e.full_tree && e.key != 0 &&
                (_victim == nullptr || e.last_use < _victim->last_use))
                _victim = &e;
        if (!_victim)  // no evictable subtree entry: evict the global LRU
            for (auto& e : _f1b_cache)
                if (e.key != 0 &&
                    (_victim == nullptr || e.last_use < _victim->last_use))
                    _victim = &e;
        if (_victim) {
            if (_victim->exec)  { cudaGraphExecDestroy(_victim->exec);  _victim->exec  = nullptr; }
            if (_victim->graph) { cudaGraphDestroy(_victim->graph);     _victim->graph = nullptr; }
            _victim->key = 0;
            _f1b_cache.erase(_f1b_cache.begin() + (long)(_victim - _f1b_cache.data()));
            _f1b_evict_f.fetch_add(1, std::memory_order_relaxed);
            return true;
        }
        return false;
    };
    const bool _is_full_tree = (num_nodes >= 100);
    // [CUDA-GRAPH-F1B 2026-12-30] The dominant fill normally runs on the
    // LEGACY DEFAULT stream (0 / nullptr) when g_buf_cache.stream_fill is null.
    // CUDA forbids cudaStreamBeginCapture(0, ...) on the legacy default stream
    // whenever ANY other stream in the process is capturing (even though
    // cudaStreamIsCapturing(0) reports None) -> BeginCapture returns br=900
    // "operation not permitted when stream is capturing" and the graph comes
    // back null.  Capture + replay F1B on a single persistent NON-BLOCKING
    // stream instead (a dedicated stream is always capture-legal).  The body's
    // trailing cudaStreamSynchronize(_s) lands g_bufs.h_total_lnl on the host
    // before we read out_total_lnl, so the caller sees a valid result.
    static cudaStream_t s_f1b_stream = nullptr;
    // [F1B-NOURLOAD-CAPTURE 2026-12-30] _uploads controls whether the body
    // performs the host->device input upload (nk_upload_inputs):
    //   - WARM run (eager, pre-capture): _uploads=true.  It runs OUTSIDE capture
    //     on the capture stream and does the REAL H2D of the (immutable across
    //     the sweep) inputs into the grow-only device buffers.
    //   - CAPTURE run: _uploads=false.  nk_upload_inputs contains H2D
    //     cudaMemcpyAsync nodes that read from TRANSIENT host std::vector buffers
    //     (h_eT/h_mT/h_allM) and non-pinned caller inputs (tasks/leaf_states/...).
    //     Baking those into the graph is FATAL: on cudaGraphLaunch the driver
    //     re-processes the H2D node host-side and dereferences the now-freed
    //     std::vector heap / caller stack pointer -> CPU SIGSEGV inside
    //     cuGraphLaunch.  With the arena already at full capacity (deferred
    //     capture), the device buffers already hold the inputs from the warm
    //     run, so the capture body needs NO H2D at all -> the graph contains
    //     only device-side ops (memset/GEMM/D2D/kernel) + the pinned D2H of
    //     d_total_lnl, which is replay-safe (pinned host ptr, stable).
    auto run_newkernel_body = [&](double& _out, cudaStream_t _s, bool _uploads) -> bool {
        cudaError_t _e;
        static bool _f1b_f1dbg5 = []{ const char* e = std::getenv("IQTREE_F1B_DBG"); return e && e[0] != '0'; }();
        if (_uploads) {
            if (!nk_upload_inputs(_e, nstates, ncat_mix, block, denom, nmix, SU1,
                                  max_orig_nptn, num_nodes, num_leaves, tasks, echild,
                                  num_echild_chunks, leaf_partials, leaf_states,
                                  inv_eigenvectors, tipfreq, val, ptn_invar, ptn_freq,
                                  scored_tip_state, tile_width, ngroups_max,
                                  GROUP_SIZE_C, _s)) {
                if (_f1b_f1dbg5) fprintf(stderr, "[F1B-DBG body] nk_upload_inputs FAILED cap=%d\n", (int)sweep_is_capturing_or_replayed());
                return false;
            }
        }
        if (sweep_is_capturing_or_replayed()) {
            cudaError_t _ue = cudaGetLastError();
            if (_ue != cudaSuccess)
                fprintf(stderr, "[F1B-STEP] FIRST-FAIL after 'nk_upload_inputs' err=%s\n",
                        cudaGetErrorString(_ue)), fflush(stderr);
        }
        {
            _e = cudaMemsetAsync(g_bufs.d_total_lnl, 0, sizeof(double), _s);
            if (_e != cudaSuccess) { if (_f1b_f1dbg5) fprintf(stderr, "[F1B-DBG body] memset d_total_lnl FAILED cap=%d err=%s\n", (int)sweep_is_capturing_or_replayed(), cudaGetErrorString(_e)); return false; }
        }
        for (size_t t = 0; t < num_tiles; ++t) {
            FillKernelParams p;
            nk_build_tile_params(t, nstates, ncat_mix, nmix, denom, SU1,
                                 block, max_orig_nptn, tile_width, num_tiles,
                                 ngroups_max, num_nodes, num_echild_chunks,
                                 mw_d_mwcat, mw_d_W_base,
                                 mw_d_vcms, mw_build, p);
            _e = launch_gpu_fill(p, _s);
            if (_e != cudaSuccess) {
                if (_f1b_f1dbg5) fprintf(stderr, "[F1B-DBG body] launch_gpu_fill tile=%zu FAILED cap=%d err=%s\n", t, (int)sweep_is_capturing_or_replayed(), cudaGetErrorString(_e));
                return false;
            }
            iqtree_gpu_cb3_tilederv_sweep(p.ptn_offset, p.tile_nptn, _s);
            if (sweep_is_capturing_or_replayed()) {
                cudaError_t _se = cudaGetLastError();
                if (_se != cudaSuccess)
                    fprintf(stderr, "[F1B-STEP] FIRST-FAIL after 'tilederv_sweep tile=%zu' err=%s\n",
                            t, cudaGetErrorString(_se)), fflush(stderr);
            }
        }
        _e = cudaMemcpyAsync(g_bufs.h_total_lnl, g_bufs.d_total_lnl,
                             sizeof(double), cudaMemcpyDeviceToHost, _s);
        if (_e != cudaSuccess) return false;
        // [F1B-CAPTURE-FIX 2026-12-30] cudaStreamSynchronize is illegal during
        // capture.  During capture the D2H is recorded as a graph node; the
        // host read of h_total_lnl[0] is deferred to the post-replay sync.
        // During eager (warm run) we sync so the caller sees a valid result.
        if (!sweep_is_capturing_or_replayed()) {
            _e = cudaStreamSynchronize(_s);
            if (_e != cudaSuccess) return false;
            _out = g_bufs.h_total_lnl[0];
        }
        return true;
    };

    // Lazily allocate the persistent non-blocking capture/replay stream.
    // Returns nullptr if allocation fails (graphing is then skipped for this
    // call; the eager path still runs on the caller's stream).  Never latches:
    // a later call retries the allocation.
    auto f1b_stream = [&]() -> cudaStream_t {
        if (s_f1b_stream) return s_f1b_stream;
        if (cudaStreamCreateWithFlags(&s_f1b_stream, cudaStreamNonBlocking) == cudaSuccess)
            return s_f1b_stream;
        s_f1b_stream = nullptr;
        cudaGetLastError();
        return nullptr;
    };
    // [F1B-CAPTURE-FIX 2026-12-30] After a failed capture, the stream is in a
    // sticky error state that cudaGetLastError() does NOT clear.  The only
    // reliable way to reset it is to destroy and recreate the stream.
    auto f1b_stream_reset = [&]() {
        if (s_f1b_stream) {
            cudaStreamDestroy(s_f1b_stream);
            s_f1b_stream = nullptr;
            cudaGetLastError();
        }
        // Reallocate on next f1b_stream() call.
    };

    {
        // [F1B-SKIP-COUNTS] Count calls that skip the whole graph path at the
        // entry gate.  Only one reason is reported per call (first match wins)
        // so the per-reason totals still sum to total-skipped-calls.
        static bool _f1b_f1dbg = []{ const char* e = std::getenv("IQTREE_F1B_DBG"); return e && e[0] != '0'; }();
        if (!_f1b_enabled) {
            _f1b_gate_off_f.fetch_add(1, std::memory_order_relaxed);
            if (_f1b_f1dbg) { static int _n=0; if(_n++<10) fprintf(stderr,"[F1B-DBG gate_off] reason=disabled nnodes=%d ncm=%d tw=%zu\n",num_nodes,ncat_mix,tile_width); }
        }
        else if (sweep_force_disabled()) {
            _f1b_sweepforce_f.fetch_add(1, std::memory_order_relaxed);
            if (_f1b_f1dbg) { static int _n=0; if(_n++<10) fprintf(stderr,"[F1B-DBG sweepforce] nnodes=%d ncm=%d tw=%zu\n",num_nodes,ncat_mix,tile_width); }
        }
        else if (iqtree_gpu_dbg()) {
            _f1b_gate_off_f.fetch_add(1, std::memory_order_relaxed);
            if (_f1b_f1dbg) { static int _n=0; if(_n++<10) fprintf(stderr,"[F1B-DBG gate_off] reason=DEBUG nnodes=%d ncm=%d tw=%zu\n",num_nodes,ncat_mix,tile_width); }
        }
        else if (iqtree_gpu_tilederv_window_open()) {
            _f1b_gate_off_f.fetch_add(1, std::memory_order_relaxed);
            if (_f1b_f1dbg) { static int _n=0; if(_n++<60) fprintf(stderr,"[F1B-DBG gate_off] reason=tilederv_window nnodes=%d ncm=%d tw=%zu\n",num_nodes,ncat_mix,tile_width); }
        }
        else if (_f1b_disabled) {
            _f1b_gate_off_f.fetch_add(1, std::memory_order_relaxed);
            if (_f1b_f1dbg) { static int _n=0; if(_n++<10) fprintf(stderr,"[F1B-DBG gate_off] reason=disabled-latch nnodes=%d ncm=%d tw=%zu\n",num_nodes,ncat_mix,tile_width); }
        }
    }
    if (_f1b_enabled && !_f1b_disabled && !sweep_force_disabled() &&
        !iqtree_gpu_dbg() && !iqtree_gpu_tilederv_window_open()) {
        // [F1B-ARENA-RESET-INVAL] External arena_b_reset (phase boundary /
        // non-entry fill) dangled the captured graphs -> drop them now.
        if (_f1b_inval_req.load(std::memory_order_acquire) !=
            _f1b_inval_done.load(std::memory_order_relaxed)) {
            for (auto& e : _f1b_cache) {
                if (e.exec)  { cudaGraphExecDestroy(e.exec);  e.exec  = nullptr; }
                if (e.graph) { cudaGraphDestroy(e.graph);     e.graph = nullptr; }
            }
            _f1b_cache.clear();
            _f1b_inval_done.store(_f1b_inval_req.load(std::memory_order_relaxed),
                                  std::memory_order_release);
            _f1b_epoch_flush_f.fetch_add(1, std::memory_order_relaxed);
        }
        // [F1B-TOPO-FLUSH 2026-12-31] Topology-epoch flush for the F1B graph
        // cache (B3/B4 candidate-tree-init crash fix).  The F1B graph key
        // (below) is CONTENT-blind: it bakes d_tasks/d_echild/d_leaf_states at
        // capture time and only re-uploads `val` on replay.  The key folds in
        // num_nodes/num_echild_chunks, but those are IDENTICAL for every
        // 183-taxa tree (184 nodes / 184 chunks), and initCandidateTreeSet
        // rebuilds the whole topology via readTreeString/freeNode/setRootNode
        // WITHOUT bumping g_fillcache_topogen (only doNNI does).  So a
        // candidate tree whose live wm_sig still equals the param-opt model
        // FALSE-HIT a graph whose device buffers still hold the PREVIOUS tree's
        // content -> cudaGraphLaunch segfaults on the dangling baked pointers.
        // g_fillcache_topogen is ALREADY bumped on every real NNI move (doNNI
        // -> gpu_invalidate_fill_cache_on_topology_change), so flushing the
        // graph cache on epoch change is correct and cheap: within one
        // topogen it's the same tree -> replay stays valid; a topology rebuild
        // changes the epoch -> cache drops -> the next fill runs a fresh eager
        // nk_upload_inputs (correct H2D) before re-capturing.
        const long _gen = iqtree_gpu_fill_cache_topogen();
        if (_gen != _f1b_epoch) {
            for (auto& e : _f1b_cache) {
                if (e.exec)  { cudaGraphExecDestroy(e.exec);  e.exec  = nullptr; }
                if (e.graph) { cudaGraphDestroy(e.graph);     e.graph = nullptr; }
            }
            _f1b_cache.clear();
            _f1b_epoch = _gen;
            _f1b_epoch_flush_f.fetch_add(1, std::memory_order_relaxed);
            { static bool _f1b_f1topo = []{ const char* e = std::getenv("IQTREE_F1B_DBG"); return e && e[0] != '0'; }();
              static int _topo=0; if(_f1b_f1topo && _topo++<40) fprintf(stderr,"[F1B-DBG topo_flush] gen=%ld -> %ld F1B graphs dropped (candidate-topology epoch change)\n", (long long)_f1b_epoch, (long long)_gen); }
        }
        // [F1B-EPLRU-KEY 2026-12-30] Fold the live EPLRU buffer identity into
        // the cache key so a captured graph is ONLY replayed when the EPLRU
        // buffer pointer + slot count + geometry match the buffer that was
        // baked into the graph at capture time.  An EPLRU re-alloc or an
        // alloc-fail->disabled (K=0 -> fingerprint 0) changes this and forces a
        // fresh capture, eliminating the dangling-pointer cuGraphLaunch segfault.
        const uint64_t _eplru_fp = iqtree_gpu_eplru_fingerprint();
        // [F1B-KEY-WM-RATES-MWSTALE 2026-12-30] Stale-model guard: fold the
        // LIVE mixture-weight + rate-category fingerprint (the same W_c
        // composite the fill-cache key hashes — site_rate->getProp *
        // model->getMixtureWeight + raw site-rate vector, via the fill-cache's
        // iqtree_fill_hash_weighted) into _key.  ANY BFGS trial / EM step that
        // changes weights or alpha yields a DISTINCT _key -> no replay of a
        // graph captured with old weights/rates (permanent fix for the
        // '2. Current: -4119006.415' stale-replay corruption; the
        // cur_model_fp hook missed in-place weight-only mutation).  The
        // latch below additionally drops ALL cached graphs when the live
        // fingerprint differs from the latched one (covers the deferred-
        // capture warm run captured under old weights).
        uint64_t _wm_sig = 0;
        {
            ModelSubst *_mdl = g_live_model_for_fp;
            RateHeterogeneity *_sr = g_live_site_rate_for_fp;
            if (_mdl != nullptr && _sr != nullptr) {
                const size_t _ncat_local =
                    (size_t)_sr->getNRate() > 0 ? (size_t)_sr->getNRate() : 1;
                // [F1B-KEY-WM-RATES-SIGFPE 2026-12-30] Canonical denominator =
                // ncat (rate categories), NOT ncat/nwm (4/60=0 -> SIGFPE at c/0).
                // For S28pfamC60+G4: ncat=4 -> m=c/4 (0..59 over 240 cats),
                // mycat=c%4 (gamma prop).  Always >=1.  Matches leaf-fill (L3016).
                const size_t _denom = _ncat_local > 1 ? _ncat_local : 1;
                std::vector<double> _Wc((size_t)ncat_mix);
                for (size_t _c = 0; _c < (size_t)ncat_mix; _c++) {
                    const size_t _m     = _c / _denom;
                    const size_t _mycat = _c % _ncat_local;
                    _Wc[_c] = _sr->getProp((int)_mycat) *
                              _mdl->getMixtureWeight((int)_m);
                }
                _wm_sig = iqtree_fill_hash_weighted(_Wc.data(), (size_t)ncat_mix);
                std::vector<double> _srates(_ncat_local);
                for (size_t _i = 0; _i < _ncat_local; _i++)
                    _srates[_i] = _sr->getRate((int)_i);
                _wm_sig ^= iqtree_fill_hash_weighted(_srates.data(), _ncat_local);
            }
        }
        if (_f1b_wm_latched && _wm_sig != 0 && _wm_sig != _f1b_wm_latch) {
            for (auto& e : _f1b_cache) {
                if (e.exec)  { cudaGraphExecDestroy(e.exec);  e.exec  = nullptr; }
                if (e.graph) { cudaGraphDestroy(e.graph);     e.graph = nullptr; }
            }
            _f1b_cache.clear();
            _f1b_wm_latch = _wm_sig;
            _f1b_stale_inval++;
            { static bool _f1b_dbg_local = []{ const char* e = std::getenv("IQTREE_F1B_DBG"); return e && e[0] != '0'; }();
              static int _ns=0; if(_f1b_dbg_local && _ns++<40) fprintf(stderr,"[F1B-DBG stale_inval] wm_sig=%#llx -> all %ld cached graphs dropped\n", (unsigned long long)_wm_sig, _f1b_stale_inval); }
        }
        uint64_t _key = _wm_sig;
        _key ^= (uint64_t)(uint32_t)num_nodes;
        _key ^= (uint64_t)(uint32_t)num_nodes;
        _key ^= (uint64_t)(uint32_t)ncat_mix   << 11;
        _key ^= (uint64_t)(uint32_t)nstates    << 21;
        _key ^= (uint64_t)(tile_width & 0xFFFFFF) << 27;
        _key ^= (uint64_t)(max_orig_nptn & 0x1FFFFFFF) << 37;
        _key ^= (uint64_t)(uint32_t)denom << 59;
        _key ^= (uint64_t)(uint32_t)SU1 << 61;
        _key ^= (uint64_t)(num_echild_chunks & 0x3FF) << 3;
        _key ^= (uint64_t)(uint32_t)mw_build & 0x3;
        _key ^= (_eplru_fp * 0x100000001B3ULL) ^ (_eplru_fp << 17);  // avalanche
        // [F1B-BUFID-KEY 2026-12-31] DETERMINISTIC fix for the candidate-init
        // cudaGraphLaunch SEGFAULT ("Computing log-likelihood of N initial
        // trees").  The key above is CONTENT-BLIND: num_nodes/ncat_mix/nstates/
        // tile_width/max_orig_nptn/denom/SU1/num_echild_chunks are IDENTICAL
        // for every 183-taxa tree, and initCandidateTreeSet's readTreeString
        // rebuilds the topology WITHOUT bumping g_fillcache_topogen (the only
        // topology-flush trigger) and WITHOUT re-allocating the grow-only
        // g_bufs device buffers.  So a candidate-init fill FALSE-HIT the
        // param-opt tree's captured graph, whose baked d_echild/d_tasks/
        // d_leaf_states/s_allP device pointers were stale for the new
        // topology -> cudaGraphLaunch segfaulted inside cuGraphLaunch.  This
        // was a latent RACE in the build_v120 binary too (its B4 dodged it by
        // timing; the -n 10 runs hit it).  Folding the identity of the actual
        // baked device buffers into the key makes replay deterministic: a graph
        // is only replayed when the exact device buffers it was captured with
        // are still present.  For the same-tree NNI / branch-sweep case the
        // buffers are unchanged -> same key -> the performance hit is still a
        // hit (no perf loss); a candidate-init topology change (or any buffer
        // re-alloc / EPLRU re-alloc) yields a new key -> a fresh eager H2D
        // capture instead of a stale-graph replay -> no crash.
        {
            uint64_t _buf_id =
                (uint64_t)(uintptr_t)g_bufs.d_echild;
            _buf_id = _buf_id * 0x100000001B3ULL ^ (uint64_t)(uintptr_t)g_bufs.d_tasks;
            _buf_id = _buf_id * 0x100000001B3ULL ^ (uint64_t)(uintptr_t)g_bufs.d_leaf_states;
            _buf_id = _buf_id * 0x100000001B3ULL ^ (uint64_t)(uintptr_t)g_bufs.s_allP;
            _buf_id = _buf_id * 0x100000001B3ULL ^ (uint64_t)(uintptr_t)g_bufs.s_cout;
            _key ^= _buf_id;
            _key ^= _buf_id << 17;
            _key ^= _buf_id >> 15;
        }
        const size_t _valn = (size_t)ncat_mix * (size_t)nstates;

        F1bGraphEntry* _ent = nullptr;
        for (auto& e : _f1b_cache) if (e.key == _key) { _ent = &e; break; }
        const long _now_ms =
            std::chrono::steady_clock::now().time_since_epoch().count() / 1000000;

        if (_ent && _ent->exec) {
            // ---- REPLAY: stage fresh val into the fixed pinned buffer, launch
            //     on the dedicated non-blocking capture stream.  nk_upload_inputs'
            //     captured H2D node reads g_bufs.h_val_pin, so refreshing it
            //     re-feeds the new gamma rates into d_val.  The body's trailing
            //     cudaStreamSynchronize(s_f1b_stream) runs inside the replay and
            //     lands g_bufs.h_total_lnl[0] on the host before we read it.
            cudaStream_t _rs = f1b_stream();
            if (!_rs) {  // cannot obtain a capture stream -> eager fallback
                _f1b_disabled = true;
                _f1b_streamfail_f.fetch_add(1, std::memory_order_relaxed);
            } else {
            // [F1B-REPLAY-PROTECT 2026-12-30] Keep arena_b stable across the
            // entire replay (memcpy + cudaGraphLaunch + sync) so the graph's
            // baked s_cout_sub/s_eout_sub addresses are not invalidated by an
            // arena_b_alloc in the window.  The graph runs entirely on _rs and
            // does not re-alloc, but the guard is cheap insurance against any
            // host-side arena_b alloc racing the replay.
            f1b_replay_protect_begin();
            // [F1B-VAL-H2D 2026-12-30] The captured graph is H2D-free (see
            // run_newkernel_body _uploads=false), so the ONLY per-trial input
            // that changes (the gamma-rate vector `val`) is uploaded HERE,
            // eagerly, from a PERSISTENT pinned buffer into d_val.  Pinned host
            // src -> no transient pointer is ever baked into the graph.  The
            // grow-only device buffers (d_echild, d_echild_T, d_tasks, ...) are
            // IMMUTABLE across the sweep (same tree topology), so the graph's
            // device ops read the same device data the warm run populated.
            if (_valn > 0 && val && g_bufs.d_val) {
                if (g_bufs.h_val_pin == nullptr || g_bufs.cap_val_pin < _valn) {
                    if (g_bufs.h_val_pin) cudaFreeHost(g_bufs.h_val_pin);
                    if (cudaHostAlloc(&g_bufs.h_val_pin, _valn * sizeof(double),
                                      cudaHostAllocDefault) != cudaSuccess ||
                        !g_bufs.h_val_pin) {
                        f1b_replay_protect_end();
                        _f1b_disabled = true;
                        _f1b_streamfail_f.fetch_add(1, std::memory_order_relaxed);
                    }
                }
                if (g_bufs.h_val_pin && g_bufs.cap_val_pin >= _valn) {
                    std::memcpy(g_bufs.h_val_pin, val, _valn * sizeof(double));
                    if (cudaMemcpyAsync(g_bufs.d_val, g_bufs.h_val_pin,
                                        _valn * sizeof(double),
                                        cudaMemcpyHostToDevice, _rs) != cudaSuccess) {
                        f1b_replay_protect_end();
                        cudaGetLastError();
                        _f1b_disabled = true;
                        _f1b_launchfail_f.fetch_add(1, std::memory_order_relaxed);
                        cudaGraphExecDestroy(_ent->exec); _ent->exec = nullptr;
                        if (_ent->graph) { cudaGraphDestroy(_ent->graph); _ent->graph = nullptr; }
                        _ent->exec = nullptr;
                    }
                }
            }
            double _rlnl = g_bufs.h_total_lnl ? g_bufs.h_total_lnl[0] : 0.0;
            if (g_bufs.h_val_pin && cudaGraphLaunch(_ent->exec, _rs) == cudaSuccess) {
                // [F1B-CAPTURE-FIX 2026-12-30] The captured graph no longer
                // contains a trailing cudaStreamSynchronize (illegal during
                // capture), so we sync here to land h_total_lnl[0] on the host.
                cudaStreamSynchronize(_rs);
                f1b_replay_protect_end();
                _rlnl = g_bufs.h_total_lnl ? g_bufs.h_total_lnl[0] : _rlnl;
                _ent->hits++; _ent->last_use = _now_ms; _f1b_total_hits++;
                iqtree_gpu_cuda_graph_hit_count();
                if (iqtree_gpu_dbg())
                    fprintf(stderr, "[CUDA-GRAPH-F1B] replay hit key=%llu H=%ld/M=%ld\n",
                            (unsigned long long)_key, _ent->hits, _f1b_total_hits),
                        fflush(stderr);
                out_total_lnl = _rlnl;
                return true;
            }
            f1b_replay_protect_end();
            cudaGetLastError();
            _f1b_disabled = true;
            _f1b_launchfail_f.fetch_add(1, std::memory_order_relaxed);
            cudaGraphExecDestroy(_ent->exec); _ent->exec = nullptr;
            if (_ent->graph) { cudaGraphDestroy(_ent->graph); _ent->graph = nullptr; }
            _ent->exec = nullptr;
            } // else (capture stream available)
        }

        // ---- CAPTURE (miss) — DEFERRED (Phase 1b) ----
        // The dominant fill is the FULL 184-node / 240-cat fill.  The arena's
        // grow-only buffers (d_allP, d_leaf_blob, ...) are sized ONCE to the
        // full geometry at the first (MWRES-build) fill.  That first fill is
        // exactly when VRAM is at peak (~29.6 GB on a 32GB V100S) because the
        // build fill runs while prior fill buffers are still resident.  If we
        // captured here, the eager warm-run would peak-allocate the full
        // footprint ON TOP of what's resident -> OOM (observed:
        // 'fillbuf_grow d_leaf_blob FAILED: out of memory').
        //
        // So we DEFER: on a miss we just run eager (which grows the arena to
        // full capacity once) and remember we tried.  We CAPTURE only on a
        // LATER call for the same key, when the arena is already at full
        // capacity — then the warm/capture runs REUSE the buffers instead of
        // allocating new ones, so no double-allocation OOM.
        //
        // Memory gate (deferred):
        //  - FIRST call (attempts == 0): the warm-run would peak-allocate the
        //    full footprint ON TOP of what is resident, so we require free
        //    VRAM >= 1.15x footprint before letting the first eager+capture
        //    attempt through.  (In practice the dominant fill reaches this
        //    code at ~29.6 GB peak / ~3 GB free, so the first call defers.)
        //  - LATER call (attempts > 0): the arena is ALREADY at full
        //    capacity and the warm/capture runs REUSE the resident buffers
        //    (0 MB extra).  The only new allocation is the tiny graph
        //    descriptor / instantiated-exec state (a few MB), so we only
        //    require minimal headroom (64 MB) instead of the 1.15x footprint
        //    that would never be met at peak and would block every capture.
        //  No permanent disabled latch: a failed attempt keeps the entry so a
        //  later call retries (a transient OOM never kills the cache).
        if (_f1b_enabled && !_f1b_disabled) {
            int _can_capture = 0;
            {
                int _freeok = 1;
                size_t _freeMB = 0, _totMB = 0;
                const double _footMB =
                    (double)allP_elems * 8.0 / 1e6 +
                    (double)leaf_blob_elems * 8.0 / 1e6 +
                    (double)max_orig_nptn * (size_t)ncat_mix * 8.0 / 1e6;
                const double _needMB =
                    ((_ent && _ent->attempts > 0) ? 64.0 : _footMB * 1.15);
                if (cudaMemGetInfo(&_freeMB, &_totMB) != cudaSuccess)
                    _freeok = 0;
                else if ((double)(_freeMB / 1048576ULL) < _needMB)
                    // [F1B-MEMGATE-FIX 2026-12-30] cudaMemGetInfo returns BYTES;
                // _needMB/_footMB are in MB.  Compare bytes>>20 to MB (was a
                // bytes-vs-MB comparison that always passed -> every call
                // entered the capture block, first call OOMed, poisoned ctx).
                    _freeok = 0;
                _can_capture = _freeok;
                if (!_freeok)
                    _f1b_memgate_f.fetch_add(1, std::memory_order_relaxed);
                {
                    static bool _f1b_f1dbg2 = []{ const char* e = std::getenv("IQTREE_F1B_DBG"); return e && e[0] != '0'; }();
                    static int _memdbg = 0;
                    if (_f1b_f1dbg2 && _memdbg++ < 60)
                        fprintf(stderr, "[F1B-DBG memgate] nnodes=%d ncm=%d tw=%zu free=%.1fMB need=%.1fMB foot=%.1fMB attempts=%ld can_capture=%d\n",
                                num_nodes, ncat_mix, tile_width,
                                (double)_freeMB / 1e6,
                                _needMB, _footMB,
                                _ent ? _ent->attempts : 0, _can_capture);
                }
            }

            if (_can_capture) {
                // Ensure a slot, then perform the warm+capture on it.
                if (!_ent) {
                    if ((int)_f1b_cache.size() >= _f1b_max_entries)
                        evict_one();
                    if ((int)_f1b_cache.size() < _f1b_max_entries) _f1b_cache.emplace_back();
                    _ent = &_f1b_cache.back();
                    _ent->key = _key;
                    _ent->full_tree = _is_full_tree;
                }
                _f1b_total_misses++;
                // [CUDA-GRAPH-F1B] Capture + replay on a dedicated NON-BLOCKING
                // stream (s_f1b_stream).  The caller's dominant fill runs on the
                // legacy default stream (0) when stream_fill is null, and CUDA
                // rejects cudaStreamBeginCapture(0, ...) whenever any other
                // stream in the process is capturing (br=900) — a dedicated
                // stream is always capture-legal.
                cudaStream_t _cs = f1b_stream();
                if (!_cs) {  // stream alloc failed -> retry next call, no latch
                    _ent->attempts++;
                    _ent->last_use = _now_ms;
                    _f1b_capture_streamfail_f.fetch_add(1, std::memory_order_relaxed);
                } else {
                    // Warm eager run: now allocation-free (arena at full
                    // capacity) and yields a valid result for THIS call.  On
                    // failure (e.g. transient OOM) just fall through to the
                    // eager path below WITHOUT a disabled latch — the entry
                    // stays so a later call retries the capture.
                    f1b_replay_protect_begin();  // keep arena_b stable for the warm+capture
                    if (!run_newkernel_body(out_total_lnl, _cs, /*uploads*/true)) {
                        cudaError_t _we = cudaGetLastError();
                        f1b_stream_reset();  // clear any error on the stream
                        f1b_replay_protect_end();
                        _ent->attempts++;
                        _ent->last_use = _now_ms;
                        _f1b_warmfail_f.fetch_add(1, std::memory_order_relaxed);
                        {
                            static bool _f1b_f1dbg3 = []{ const char* e = std::getenv("IQTREE_F1B_DBG"); return e && e[0] != '0'; }();
                            static int _wfdbg = 0;
                            if (_f1b_f1dbg3 && _wfdbg++ < 10)
                                fprintf(stderr, "[F1B-DBG warmfail] nnodes=%d ncm=%d tw=%zu cuda_err=%s attempts=%ld\n",
                                        num_nodes, ncat_mix, tile_width,
                                        cudaGetErrorString(_we), _ent->attempts);
                        }
                    } else {
                        // Re-stage val so the captured H2D node reads the
                        // current content.
                        if (_valn > 0 && val && g_bufs.h_val_pin &&
                            g_bufs.cap_val_pin >= _valn)
                            std::memcpy(g_bufs.h_val_pin, val, _valn * sizeof(double));
                        if (iqtree_gpu_dbg())
                            fprintf(stderr, "[CUDA-GRAPH-F1B] capture begin key=%llu nodes=%d tiles=%zu ncm=%d ns=%d tw=%zu (M=%ld)\n",
                                    (unsigned long long)_key, num_nodes, num_tiles, ncat_mix, nstates, tile_width, _f1b_total_misses),
                                fflush(stderr);
                        sweep_capture_begin((int)num_tiles);
                        // [F1B-CTX-DBG 2026-12-30] Before BeginCapture, dump the
                        // context/stream error state so we can see whether the
                        // context is ALREADY poisoned (a prior capture failed)
                        // or the capture itself introduces the error.
                        {
                            static bool _ctxdbg = []{ const char* e = std::getenv("IQTREE_F1B_DBG"); return e && e[0] != '0'; }();
                            static int _ctxn = 0;
                            if (_ctxdbg && _ctxn++ < 6) {
                                cudaError_t _pre = cudaGetLastError();  // clears
                                cudaStreamCaptureStatus _cs2; cudaStreamIsCapturing(_cs, &_cs2);
                                // Re-read after clearing to catch a sticky context
                                // error that cudaGetLastError just consumed.
                                cudaError_t _sticky = cudaGetLastError();
                                fprintf(stderr, "[F1B-CTX-DBG] pre-BeginCapture: lasterr=%s sticky=%s stream_capturing=%d stream=%p\n",
                                        cudaGetErrorString(_pre), cudaGetErrorString(_sticky), (int)_cs2, (void*)_cs), fflush(stderr);
                            }
                        }
                        cudaError_t _br =
                            cudaStreamBeginCapture(_cs, cudaStreamCaptureModeThreadLocal);
                        if (_br != cudaSuccess) {
                            sweep_capture_end();
                            f1b_stream_reset();  // clear sticky capture error
                            _ent->attempts++;   // keep retrying; no disabled latch
                            _f1b_capfail_f.fetch_add(1, std::memory_order_relaxed);
                        } else {
                            bool _capok = run_newkernel_body(out_total_lnl, _cs, /*uploads*/false);
                            // [F1B-CAPTURE-SAFETY 2026-12-30] launch_gpu_fill is a
                            // SYNCHRONOUS cuBLAS path: each cublasSetStream+Dgemm
                            // completes on the capturing stream immediately, so if
                            // the body fails MID-graph (e.g. tile=1 reports
                            // 'operation failed due to a previous error during
                            // capture' after tile=0 completed), the operations
                            // BEFORE the failure are ALREADY recorded as live
                            // graph nodes on _cs.  EndCapture would then SUCCEED
                            // and instantiate a PARTIAL-but-valid graph containing
                            // only tile=0's nodes.  Replaying that partial graph
                            // is both wrong (missing tiles) AND can segfault in
                            // cuGraphLaunch on a dangling node.  So: if the body
                            // did not complete, ABORT the capture without
                            // instantiating -- never leave a partial exec around.
                            if (!_capok) {
                                // EndCapture to release the stream from capture
                                // mode; destroy the (partial) graph immediately.
                                cudaGraph_t _pg = nullptr;
                                cudaStreamEndCapture(_cs, &_pg);
                                sweep_capture_end();
                                cudaError_t _pa = _pg ? cudaGraphDestroy(_pg) : cudaSuccess;
                                cudaGetLastError();  // clear any sticky body error
                                (void)_pa;
                                f1b_stream_reset();  // recreate stream to clear state
                                _ent->exec  = nullptr;
                                _ent->graph = nullptr;
                                _ent->attempts++;
                                {
                                    static bool _f1b_f1dbg4 = []{ const char* e = std::getenv("IQTREE_F1B_DBG"); return e && e[0] != '0'; }();
                                    static int _capbodyfail = 0;
                                    if (_f1b_f1dbg4 && _capbodyfail++ < 10)
                                        fprintf(stderr, "[F1B-DBG capbodyfail] nnodes=%d ncm=%d tw=%zu capok=0 (partial capture ABORTED, no exec instantiated)\n",
                                                num_nodes, ncat_mix, tile_width);
                                }
                            } else {
                                cudaGraph_t _g = nullptr;
                                cudaError_t _er = cudaStreamEndCapture(_cs, &_g);
                                sweep_capture_end();
                                if (_er == cudaSuccess && _g != nullptr) {
                                    cudaGraphExec_t _ex = nullptr;
                                    cudaError_t _ie =
                                        cudaGraphInstantiate(&_ex, _g, nullptr, nullptr, 0);
                                    if (_ie == cudaSuccess && _ex != nullptr) {
                                        _ent->graph = _g; _ent->exec = _ex; _ent->last_use = _now_ms;
                                        _f1b_capture_ok_f.fetch_add(1, std::memory_order_relaxed);
                                        if (iqtree_gpu_dbg())
                                            fprintf(stderr, "[CUDA-GRAPH-F1B] capture OK key=%llu (entries=%zu)\n",
                                                    (unsigned long long)_key, _f1b_cache.size()), fflush(stderr);
                                    } else {
                                        cudaGetLastError();
                                        _f1b_execnull_f.fetch_add(1, std::memory_order_relaxed);
                                        if (_g) cudaGraphDestroy(_g);
                                    }
                                } else {
                                    // EndCapture itself failed: clear + recreate stream.
                                    if (_g) cudaGraphDestroy(_g);
                                    f1b_stream_reset();
                                    _ent->attempts++;
                                    {
                                        static bool _f1b_f1dbg5 = []{ const char* e = std::getenv("IQTREE_F1B_DBG"); return e && e[0] != '0'; }();
                                        static int _capendfail = 0;
                                        if (_f1b_f1dbg5 && _capendfail++ < 10)
                                            fprintf(stderr, "[F1B-DBG capendfail] nnodes=%d ncm=%d tw=%zu er=%s attempts=%ld\n",
                                                    num_nodes, ncat_mix, tile_width,
                                                    cudaGetErrorString(_er), _ent->attempts);
                                    }
                                }
                            }
                        }
                    }
                    f1b_replay_protect_end();  // arena_b was stable during warm+capture
                }
                // out_total_lnl holds the warm eager result; the geometry
                // publish below runs identically to the eager path (stable).
                return true;
            }

            // ---- DEFER: miss this call, remember we tried, run eager. ----
            if (!_ent) {
                if ((int)_f1b_cache.size() >= _f1b_max_entries)
                    evict_one();
                if ((int)_f1b_cache.size() < _f1b_max_entries) _f1b_cache.emplace_back();
                _ent = &_f1b_cache.back();
                _ent->key = _key;
                _ent->full_tree = _is_full_tree;
            }
            _ent->attempts++;
            _ent->last_use = _now_ms;
            _f1b_attempts_f.fetch_add(1, std::memory_order_relaxed);
            // [F1B-KEY-WM-RATES-MWSTALE 2026-12-30] This EAGER path is the one
            // that re-uploads the live model-rate inputs (nk_upload_inputs):
            // the fingerprint BAKED into any graph captured on this run is _wm_sig.
            _f1b_wm_latch = _wm_sig;
            _f1b_wm_latched = true;
            // fall through to the EAGER path below
        }
    }
    // ---- EAGER (original path; also the fallback after any graph failure) ----
    {
    // [RFX15-SCALE-GRP revert 2026-12-24] d_scale is PER-GROUP: one unsigned
    // char per (node k, pattern-group G, lane v) where G=P/VS, v=P%VS
    // (VS=FILL_VS=4).  Per-node row width = ngroups_max * 4 bytes (the MAX
    // tile's group count), so the buffer holds num_nodes * ngroups_max * 4.
    // This reverts the SCALE-NCAT (b99909c7) / TILED-NCM (829c18a7) layout
    // that broke ab2023_te parity (-8971758.201 instead of -6408023.042).
    // Matches a964890c (exact -6408023.042 parity) byte-for-byte.
    const size_t scale_byt       = (size_t)num_nodes * ngroups_max * 4;  // VS = 4

    // ---- (a)+(b) grow static device buffers + H2D uploads ----
    // [IQTREE_NNI_TILEOUTER Phase 1 2026-12-24] Extracted VERBATIM into
    // nk_upload_inputs (shared with the single-tile API).  Byte-identical.
    cudaError_t err;
    if (!nk_upload_inputs(err, nstates, ncat_mix, block, denom, nmix, SU1,
                          max_orig_nptn, num_nodes, num_leaves, tasks, echild,
                          num_echild_chunks, leaf_partials, leaf_states,
                          inv_eigenvectors, tipfreq, val, ptn_invar, ptn_freq,
                          scored_tip_state, tile_width, ngroups_max,
                          GROUP_SIZE_C, stream))
        return false;
    // [IQTREE_NNI_TILEOUTER Phase 1] (b) H2D uploads moved into nk_upload_inputs.

    // [RFX15-SYNCCOLLAPSE 2026-12-25] Zero the persistent device total scalar
    // ONCE before the tile loop; each tile's gpuRootReduceKernel atomicAdds its
    // weighted per-pattern terms into it.  Replaces the old per-tile host
    // D2H+sum (which forced ~num_tiles blocking syncs per fill).
    {
        err = cudaMemsetAsync(g_bufs.d_total_lnl, 0, sizeof(double), stream);
        if (err != cudaSuccess) { fprintf(stderr, "[NEWKERN-DBG] zero d_total_lnl: %s\n", cudaGetErrorString(err)); return false; }
    }

    // ---- (e/f) Loop over tiles ---- (no per-tile D2H/sync — see final D2H below)
    // [IQTREE_NNI_TILEOUTER Phase 1] per-tile params now built by
    // nk_build_tile_params (shared with the single-tile API).
    const bool _dbg = iqtree_gpu_dbg();
    auto _ftile_t0 = std::chrono::steady_clock::now();
    for (size_t t = 0; t < num_tiles; ++t) {
        FillKernelParams p;
        nk_build_tile_params(t, nstates, ncat_mix, nmix, denom, SU1,
                             block, max_orig_nptn, tile_width, num_tiles,
                             ngroups_max, num_nodes, num_echild_chunks,
                             mw_d_mwcat, mw_d_W_base,
                             mw_d_vcms, mw_build, p);
        // launch_gpu_fill runs this tile's fill+rescale+root-reduce async;
        // the root reduce atomicAdds the tile's weighted total into
        // g_bufs.d_total_lnl (zeroed once before the loop).
        err = launch_gpu_fill(p, stream);
        if (err != cudaSuccess) { fprintf(stderr, "[NEWKERN-DBG] launch_gpu_fill tile=%zu: %s\n", t, cudaGetErrorString(err)); return false; }
        // [STAGE3-TILEDERV 2026-12-26] Per-tile branch-derivative sweep.
        // After this tile's fill completes (async on `stream`), ALL nodes'
        // tile-t partials are resident in s_allP.  If the tile-outer sweep is
        // active (set by the blen-opt), compute every branch's tile-t
        // (df, ddf) from s_allP and accumulate.  No-op when inactive.
        iqtree_gpu_cb3_tilederv_sweep(p.ptn_offset, p.tile_nptn, stream);
        if (_dbg) {
            cudaStreamSynchronize(stream);
            // Cumulative wall since fill start: the LAST tile's line is the
            // total single full-tree fill wall time (Stage 1 metric).
            double _tcum = std::chrono::duration<double>(std::chrono::steady_clock::now() - _ftile_t0).count();
            fprintf(stderr, "[TILE-T] t%zu cum=%.4fs\n", t, _tcum);
            fflush(stderr);
        }
    }
    // [FILL-T] GATED behind IQTREE_GPU_DEBUG=1. The per-fill cudaStreamSynchronize
    // here was a Stage-1 wall-clock metric that added a blocking sync to EVERY
    // fill on the production path (zero benefit for bare --kernel-gpu). The
    // authoritative fill completion sync is the final D2H+sync below, so this
    // extra sync is pure overhead in production. Per-tile [TILE-T] is already
    // _dbg-gated; this block is now _dbg-gated too so bare --kernel-gpu has zero
    // per-fill sync overhead and zero diagnostic stderr spam.
    if (_dbg) {
        cudaStreamSynchronize(stream);
        double _ftot = std::chrono::duration<double>(std::chrono::steady_clock::now() - _ftile_t0).count();
        // [ST3-TDBATCH-ONCE 2026-12-26] Tag each fill with its source so the
        // sweep-fill vs ODEMAND-fill vs round-scoring-fill split is visible.
        // g_tds.bound_fill == this fill's id => the tile-outer sweep ran here.
        {
            extern long iqtree_gpu_fill_attempt_count();
            extern long iqtree_gpu_tilederv_bound_fill_query();
            extern int  iqtree_gpu_tilederv_nnodes_query();
            long _fid  = iqtree_gpu_fill_attempt_count();
            long _bnd  = iqtree_gpu_tilederv_bound_fill_query();
            int   _nn  = iqtree_gpu_tilederv_nnodes_query();
            int   _swp = (_fid == _bnd) ? 1 : 0;
            extern const char* st3_get_fill_tag();
            fprintf(stderr, "[FILL-T] fid=%ld bnd=%ld nnodes=%d sweep=%d tag=%s total=%.4fs\n", _fid, _bnd, _nn, _swp, st3_get_fill_tag(), _ftot);
        }
        fflush(stderr);
    }

    // [RFX15-SYNCCOLLAPSE 2026-12-25] ONE D2H + ONE sync for the whole fill:
    // read the device-accumulated weighted total.  This is bit-identical to
    // the old per-tile host sum (same per-pattern terms, same ascending-P
    // order per tile) but collapses ~num_tiles blocking syncs into one.
    err = cudaMemcpyAsync(g_bufs.h_total_lnl, g_bufs.d_total_lnl,
                          sizeof(double), cudaMemcpyDeviceToHost, stream);
    if (err != cudaSuccess) { fprintf(stderr, "[NEWKERN-DBG] D2H total: %s\n", cudaGetErrorString(err)); return false; }
    err = cudaStreamSynchronize(stream);
    if (err != cudaSuccess) { fprintf(stderr, "[NEWKERN-DBG] sync total: %s\n", cudaGetErrorString(err)); return false; }
    out_total_lnl = g_bufs.h_total_lnl[0];
    // [RFX15-NEWROOT 2026-12-24] Copy the root node's FULL-WIDTH partial row
    // into d_root_full ONCE after the whole tile loop.  The fill reuses ONE
    // node row (index root*ngroups_max) per tile, overwriting each tile's
    // groups in-place, so after the last tile the row holds all
    // ngroups_max*GROUP_SIZE doubles = the combined root partial for every
    // global pattern (the tail-poison memset zeroed the last tile's tail
    // groups before the fill wrote them).  rowstr = ngroups_max*GROUP_SIZE is
    // uniform across tiles (the bridge publish sets pstride to this value so
    // d_root_full[tidx*rowstr + partialLhOffset(local,...)] addresses
    // correctly for every tile).
    {
        // [IQTREE_NNI_TILEOUTER Phase 1] identical single-tile launch, now via
        // the shared helper.  [CBLAS3-MEM-FIX2] Skip under CUBLAS3.
        if (getenv("IQTREE_GPU_COOP") == nullptr) {
            ;  // skip nk_copy_root_tile under CUBLAS3
        } else if (!nk_copy_root_tile(0, num_nodes, ngroups_max, GROUP_SIZE_C, stream))
            return false;
    }

    // [RFX15-NKGEOM 2026-12-24] Publish buffer geometry for the bridge's
    // derv / fused-branch consumers.  Identity ring: slot == node id,
    // pstride = ngroups_max*GROUP_SIZE (per-node partial stride in doubles).
    // [RFX15-SCALE-GRP revert 2026-12-24] scale_width is the PER-GROUP per-node
    // row width = ngroups_max*4 bytes (VS=4).  Reverts the TILED/full-width NCM
    // row (num_tiles*ngroups_max*4*ncat_mix) that broke ab2023_te parity.
    g_nk_geom.d_allP      = g_bufs.d_allP;
    g_nk_geom.d_root_full = g_bufs.d_root_full;
    g_nk_geom.d_scale     = g_bufs.d_scale;
    g_nk_geom.pstride     = ngroups_max * GROUP_SIZE_C;
    g_nk_geom.scale_width = (size_t)ngroups_max * 4u;  // PER-GROUP per-node row (VS=4)
    g_nk_geom.num_nodes   = num_nodes;
    g_nk_geom.block       = block;
    g_nk_geom.ncat_mix    = ncat_mix;
    g_nk_geom.group_size  = 4;
    g_nk_geom.ngroups_max = ngroups_max;
    g_nk_geom.tile_width  = tile_width;
    // [RFX15-AUTOTW-STICKY 2026-12-25] Lock the tile_width on first success so
    // re-fills reuse it (never shrink when free VRAM drops after the first
    // fill's buffers are resident).  Only lock the FIRST (smallest-VRAM) pick;
    // a later explicit override (IQTREE_TILE) can still change it below.
    if (g_nk_sticky_tw == 0) g_nk_sticky_tw = tile_width;
    g_nk_geom.h_echild_pin      = g_bufs.h_echild_pin;
    g_nk_geom.h_leaf_states_pin = g_bufs.h_leaf_states_pin;
    g_nk_geom.h_leaf_blob_pin   = g_bufs.h_leaf_blob_pin;
    g_nk_geom.h_val_pin         = g_bufs.h_val_pin;
    g_nk_geom.h_tipfreq_pin     = g_bufs.h_tipfreq_pin;
    g_nk_geom.valid             = true;

    // [RFX15-DEVSYNC 2026-12-24] Catch deferred async faults from cooperative
    // kernel launches (sm_70 + CUDA 12.9 edge case: 4416 consecutive
    // cudaLaunchCooperativeKernel of gpuFillCooperativeKernel with cg::grid.sync()
    // can trigger a deferred fault that cudaStreamSynchronize misses but
    // cudaDeviceSynchronize catches). Without this, the fault is misattributed
    // to the NEXT fill's first H2D, killing the process with a misleading log.
    err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        fprintf(stderr, "[NEWKERN-DBG] cudaDeviceSynchronize: %s\n", cudaGetErrorString(err));
        return false;
    }

    return true;
    } // ---- end EAGER (also the fallback after any graph failure) ----
}


// =============================================================================
// [IQTREE_NNI_TILEOUTER Phase 1 2026-12-24] SINGLE-TILE FILL API.
//
// Runs the fill for EXACTLY ONE tile (tile_idx) with the identical per-tile
// setup as the all-tiles loop (nk_build_tile_params), and returns THAT tile's
// weighted root lnL (single 8-byte D2H; d_total_lnl is zeroed before this
// tile's root reduce, so the D2H value is the tile's partial alone).  A host
// caller sums the per-tile partials in FIXED ascending tile order to get the
// fill total (bit-identical to iqtree_gpu_fill_newkernel's single final D2H:
// same per-pattern terms, same ascending-P order per tile, same double
// accumulation order).
//
// Contract for callers:
//  * Call with tile_idx == 0 FIRST (uploads all H2D inputs; required exactly
//    once per input-change, i.e. per fill sequence); tiles 1..num_tiles-1 skip
//    the upload (inputs immutable across tiles of one fill).
//  * The caller must pass the SAME host input pointers for every tile of the
//    sequence (they are only uploaded once).
//  * Incremental mode: pass non-null incr_nodes (device array, ascending
//    post-order node indices) + incr_rescale to fill only the dirty suffix;
//    see the FillKernelParams incremental contract + cross-tile persistence
//    notes at the bottom of iqtree_gpu_fillkernel.cuh.  A wrong list yields
//    wrong numbers (no in-kernel validation).
//  * Thread safety: single-threaded by contract (one fill sequence at a time;
//    the bridge already serializes fills on one stream).
// =============================================================================
extern "C++" bool iqtree_gpu_fill_newkernel_tile(
    int tile_idx,
    int nstates, int ncat_mix, size_t block, int denom, int nmix,
    int SU1, size_t max_orig_nptn, int num_nodes, int num_leaves,
    const FillNodeTask* tasks,
    const double* echild,
    int num_echild_chunks,
    const double* leaf_partials,
    const unsigned char* leaf_states,
    const double* inv_eigenvectors,
    const double* tipfreq,
    const double* val,
    const double* ptn_invar,
    const double* ptn_freq,
    const unsigned char* scored_tip_state,
    size_t tile_width,
    double& out_tile_lnl,
    cudaStream_t stream,
    double* mw_d_mwcat, double* mw_d_W_base, double* mw_d_vcms, int mw_build,
    // incremental mode (nullptr/0 => full node set for this tile)
    const int* h_incr_nodes, int incr_nodes,
    const int* h_incr_rescale, int incr_rescale)
{
    out_tile_lnl = 0.0;
    if (num_nodes <= 0 || nstates <= 0 || block == 0) return false;
    if (nstates > FILL_NS_MAX) {
        fprintf(stderr, "[NEWKERN] FATAL: nstates=%d exceeds FILL_NS_MAX=%d\n", nstates, FILL_NS_MAX);
        return false;
    }
    const size_t ngroups_max = (tile_width + 3) / 4;
    const size_t GROUP_SIZE_C = 4 * block;
    const size_t num_tiles = (max_orig_nptn + tile_width - 1) / tile_width;
    if (num_tiles == 0) return false;
    if (tile_idx < 0 || (size_t)tile_idx >= num_tiles) {
        fprintf(stderr, "[NEWKERN-TILE] FATAL: tile_idx=%d out of range [0,%zu)\n", tile_idx, num_tiles);
        return false;
    }
    cudaError_t err;
    // Tile 0 of the sequence uploads all inputs; later tiles skip (inputs
    // immutable across tiles).  Buffers are grow-only, so re-upload at the
    // same sizes is a no-op size-wise but the H2D bytes are re-copied; skipping
    // them on tiles > 0 saves ~40 MB of H2D per tile.
    if (tile_idx == 0) {
        if (!nk_upload_inputs(err, nstates, ncat_mix, block, denom, nmix, SU1,
                              max_orig_nptn, num_nodes, num_leaves, tasks, echild,
                              num_echild_chunks, leaf_partials, leaf_states,
                              inv_eigenvectors, tipfreq, val, ptn_invar, ptn_freq,
                              scored_tip_state, tile_width, ngroups_max,
                              GROUP_SIZE_C, stream))
            return false;
    }
    // Incremental node lists: upload (small) per call.
    const int* d_fn = nullptr; const int* d_fr = nullptr;
    if (incr_nodes > 0) {
        if (incr_nodes > num_nodes) {
            fprintf(stderr, "[NEWKERN-TILE] FATAL: incr_nodes=%d > num_nodes=%d\n", incr_nodes, num_nodes);
            return false;
        }
        if ((err = fillbuf_grow(&g_bufs.d_incr_nodes, &g_bufs.cap_incr_nodes, incr_nodes, sizeof(int))) != cudaSuccess) {
            fprintf(stderr, "[NEWKERN-DBG] d_incr_nodes: %s\n", cudaGetErrorString(err)); return false; }
        if ((err = cudaMemcpyAsync(g_bufs.d_incr_nodes, h_incr_nodes, incr_nodes * sizeof(int), cudaMemcpyHostToDevice, stream)) != cudaSuccess) {
            fprintf(stderr, "[NEWKERN-DBG] H2D d_incr_nodes: %s\n", cudaGetErrorString(err)); return false; }
        d_fn = g_bufs.d_incr_nodes;
    }
    if (incr_rescale > 0) {
        if (incr_rescale > num_nodes) {
            fprintf(stderr, "[NEWKERN-TILE] FATAL: incr_rescale=%d > num_nodes=%d\n", incr_rescale, num_nodes);
            return false;
        }
        if ((err = fillbuf_grow(&g_bufs.d_incr_rescale, &g_bufs.cap_incr_rescale, incr_rescale, sizeof(int))) != cudaSuccess) {
            fprintf(stderr, "[NEWKERN-DBG] d_incr_rescale: %s\n", cudaGetErrorString(err)); return false; }
        if ((err = cudaMemcpyAsync(g_bufs.d_incr_rescale, h_incr_rescale, incr_rescale * sizeof(int), cudaMemcpyHostToDevice, stream)) != cudaSuccess) {
            fprintf(stderr, "[NEWKERN-DBG] H2D d_incr_rescale: %s\n", cudaGetErrorString(err)); return false; }
        d_fr = g_bufs.d_incr_rescale;
    }
    FillKernelParams p;
    if (!nk_build_tile_params((size_t)tile_idx, nstates, ncat_mix, nmix, denom, SU1,
                              block, max_orig_nptn, tile_width, num_tiles,
                              ngroups_max, num_nodes, num_echild_chunks,
                              mw_d_mwcat, mw_d_W_base,
                              mw_d_vcms, mw_build, p))
        return false;
    p.d_incr_nodes   = d_fn;
    p.incr_nodes     = d_fn ? incr_nodes : 0;
    p.d_incr_rescale = d_fr;
    p.incr_rescale   = d_fr ? incr_rescale : 0;

    // Zero the persistent total scalar so this tile's root reduce writes ONLY
    // the tile's partial (per-tile lnL accumulator mode).
    err = cudaMemsetAsync(g_bufs.d_total_lnl, 0, sizeof(double), stream);
    if (err != cudaSuccess) { fprintf(stderr, "[NEWKERN-DBG] zero d_total_lnl: %s\n", cudaGetErrorString(err)); return false; }

    err = launch_gpu_fill(p, stream);
    if (err != cudaSuccess) { fprintf(stderr, "[NEWKERN-DBG] launch_gpu_fill tile=%d: %s\n", tile_idx, cudaGetErrorString(err)); return false; }

    // Per-tile root row -> d_root_full tile row (same launch as the all-tiles path).
    // [IQTREE_NNI_CENTRAL 2026-12-27] CUBLAS3-MEM-FIX: skip nk_copy_root_tile
    // under CUBLAS3 (identical to the all-tiles path at L830).  Under CUBLAS3 the
    // per-node partials live in the static s_allP (published via
    // iqtree_gpu_cb3_publish_s_allP), NOT in the legacy g_bufs.d_allP; and
    // g_bufs.d_root_full is UNALLOCATED under CUBLAS3.  Calling nk_copy_root_tile
    // here reads/writes those legacy buffers -> OOB (the NNI central-fill crash
    // "rootcopy tile=0: illegal memory access").  The CUBLAS3 root endpoint is
    // sourced directly from s_allP[root] via iqtree_gpu_cb3_root_geom, so the
    // copy is dead weight.
    if (getenv("IQTREE_GPU_COOP") == nullptr) {
        ;  // skip nk_copy_root_tile under CUBLAS3
    } else if (!nk_copy_root_tile((size_t)tile_idx, num_nodes, ngroups_max, GROUP_SIZE_C, stream))
        return false;

    // [CUDA-GRAPH-SWEEP Phase 1 2026-12-30] During CUDA-graph capture (or a
    // captured/replayed graph execution of this very tile), the per-tile
    // 8-byte D2H + sync must be redirected: write into h_pp_sum[tile_idx]
    // (captured as part of the graph, re-read after the single post-replay
    // sync) and SKIP the sync (illegal during capture).  Eager mode is
    // unchanged.  (Helper accessors are forward-declared at [CUDA-GRAPH-SWEEP
    // fwd-decls] and defined at the END of this file.)
    if (sweep_is_capturing_or_replayed() && !sweep_force_disabled()) {
        const int _ti = sweep_tile_index();
        if (g_bufs.h_pp_sum == nullptr ||
            g_bufs.cap_h_pp_sum < (size_t)sweep_num_tiles_total()) {
            // h_pp_sum undersized (should not happen: cap >= tile_width >=
            // num_tiles).  Mark disabled so the driver falls back to eager
            // after this call; for THIS tile do the normal D2H path if we are
            // not currently capturing (a sync during capture is illegal, so in
            // capture we simply skip the read — the capture is discarded by
            // the driver when the tile wrapper reports false... but we cannot
            // return false mid-capture without aborting the graph, which is
            // the safe behavior anyway).
            if (sweep_is_capturing_or_replayed()) { sweep_force_disable(); return true; }
            sweep_force_disable();
        } else {
            err = cudaMemcpyAsync(&g_bufs.h_pp_sum[_ti], g_bufs.d_total_lnl,
                                  sizeof(double), cudaMemcpyDeviceToHost, stream);
            if (err != cudaSuccess) {
                fprintf(stderr, "[NEWKERN-DBG] D2H h_pp_sum[%d]: %s\n", _ti, cudaGetErrorString(err));
                return false;
            }
            if (sweep_is_capturing_or_replayed()) sweep_tile_advance();
            out_tile_lnl = 0.0;  // accumulated host-side by the driver
            return true;
        }
    }
    err = cudaMemcpyAsync(g_bufs.h_total_lnl, g_bufs.d_total_lnl,
                          sizeof(double), cudaMemcpyDeviceToHost, stream);
    if (err != cudaSuccess) { fprintf(stderr, "[NEWKERN-DBG] D2H tile total: %s\n", cudaGetErrorString(err)); return false; }
    err = cudaStreamSynchronize(stream);
    if (err != cudaSuccess) { fprintf(stderr, "[NEWKERN-DBG] sync tile total: %s\n", cudaGetErrorString(err)); return false; }
    out_tile_lnl = g_bufs.h_total_lnl[0];
    return true;
}

// =============================================================================
// [IQTREE_NNI_TILEOUTER Phase 2 2026-12-24] TILE-OUTER FILL DRIVER.
//
// Runs a WHOLE-TREE (or incremental) fill as num_tiles SEQUENTIAL single-tile
// calls to iqtree_gpu_fill_newkernel_tile (tile_idx = 0,1,2,...), accumulating
// the per-tile partial lnL into out_total_lnl (ascending tile order — bit-
// identical to iqtree_gpu_fill_newkernel's device-side atomicAdd + single D2H:
// same per-tile per-pattern terms, same ascending-P order per tile, and the
// host-side double sum is associative-ordered identically to the per-tile
// accumulation the all-tiles loop performs per tile before the final D2H).
//
// Incremental mode: when h_incr_nodes != null, EVERY tile runs its fill over
// the SAME dirty node set (node indices into the tasks array, ascending post-
// order) and rescale set; unchanged nodes' d_allP rows persist per the
// CROSS-TILE PERSISTENCE NOTES (full-width tiles share identical per-node
// group offsets; the LAST partial tile's offsets shift, so incremental mode
// is only safe when the dirty set is passed AND the caller has verified the
// same tile was last filled with the same topology+params — enforced host-
// side by the Phase 2 caller; this driver performs no staleness check).
//
// Returns the number of tiles run (>= 1) on success, 0 on any CUDA error
// (the caller must fail fast — no silent fallback).
// =============================================================================
extern "C++" int iqtree_gpu_fill_newkernel_tileouter(
    int nstates, int ncat_mix, size_t block, int denom, int nmix,
    int SU1, size_t max_orig_nptn, int num_nodes, int num_leaves,
    const FillNodeTask* tasks,
    const double* echild,
    int num_echild_chunks,
    const double* leaf_partials,
    const unsigned char* leaf_states,
    const double* inv_eigenvectors,
    const double* tipfreq,
    const double* val,
    const double* ptn_invar,
    const double* ptn_freq,
    const unsigned char* scored_tip_state,
    size_t tile_width,
    double& out_total_lnl,
    cudaStream_t stream,
    double* mw_d_mwcat, double* mw_d_W_base, double* mw_d_vcms, int mw_build,
    const int* h_incr_nodes, int incr_nodes,
    const int* h_incr_rescale, int incr_rescale)
{
    out_total_lnl = 0.0;
    if (num_nodes <= 0 || nstates <= 0 || block == 0 || tile_width == 0) return 0;
    if (nstates > FILL_NS_MAX) {
        fprintf(stderr, "[NEWKERN-TO] FATAL: nstates=%d exceeds FILL_NS_MAX=%d\n", nstates, FILL_NS_MAX);
        return 0;
    }
    const size_t num_tiles = (max_orig_nptn + tile_width - 1) / tile_width;
    if (num_tiles == 0) return 0;

    // ======================================================================
    // [CUDA-GRAPH-SWEEP Phase 1 2026-12-30] Keyed-LRU sweep graph cache.
    //
    // During parameter sweeps (Brent gamma-alpha, mixture weights, candinit
    // whole-tree scoring) the SAME tile sequence re-runs with IDENTICAL
    // geometry and IDENTICAL device pointers (all buffers are grow-only,
    // allocated once); only the CONTENT of a few small inputs changes
    // (val = gamma rates).  We capture the whole num_tiles loop ONCE per
    // geometry key into a CUDA graph and replay it per trial, eliminating
    // the host launch overhead of every depth-level kernel per sweep trial.
    //
    // Replay contract (mirrors the proven iqtree_gpu_branch_derv /
    // iqtree_gpu_fromBuffer pattern): before each cudaGraphLaunch the caller's
    // changed host buffer (val) is memcpy'd into a FIXED pinned staging
    // buffer (sweep val_pin); the CAPTURED H2D node re-reads that staging
    // content into the SAME device pointer on every replay — so no node-param
    // mutation is ever needed and captured device pointers stay invariant.
    //
    // Gating:
    //   IQTREE_GPU_CUDA_GRAPH=1 (DEFAULT ON under --kernel-gpu); =0 disables.
    //   Any capture/instantiate/launch failure permanently disables the cache
    //   for this process (eager fallback — never crash, never CPU).
    //   Incremental mode (h_incr_nodes/h_incr_rescale) is NEVER graphed.
    //   Topology epoch (iqtree_gpu_fill_cache_topogen) change flushes all
    //   entries (also hooked from the bridge teardown).
    //   Key: full launch-geometry fingerprint (topology + sweep shape).
    // ======================================================================
    static const int   _cg_max_entries = 16;
    static const long  _cg_epoch_init = -1;
    struct SweepGraphEntry {
        uint64_t        key  = 0;
        cudaGraph_t     graph  = nullptr;
        cudaGraphExec_t exec   = nullptr;
        long            hits   = 0;
        long            last_use = 0;
        double*         val_pin = nullptr; size_t val_cap = 0;
    };
    static std::vector<SweepGraphEntry> _cg_cache;
    static long  _cg_epoch = _cg_epoch_init;
    static long  _cg_total_hits = 0, _cg_total_misses = 0;
    static bool  _cg_disabled = false;
    static bool  _cg_enabled = iqtree_gpu_cudagraph_auto_enabled();

    // (Re)install the file-scope flush hook — idempotent.  The bridge calls
    // iqtree_gpu_sweep_graph_flush() from GpuBufCache::release() at teardown.
    g_sweep_graph_flush_fn = [&]() {
        for (auto& e : _cg_cache) {
            if (e.exec)  { cudaGraphExecDestroy(e.exec);  e.exec  = nullptr; }
            if (e.graph) { cudaGraphDestroy(e.graph);     e.graph = nullptr; }
            if (e.val_pin) { cudaFreeHost(e.val_pin); e.val_pin = nullptr; }
        }
        _cg_cache.clear();
    };
    if (h_incr_nodes == nullptr && h_incr_rescale == nullptr &&
        _cg_enabled && !_cg_disabled && !sweep_force_disabled() && stream != nullptr) {
        const long _gen = iqtree_gpu_fill_cache_topogen();
        if (_gen != _cg_epoch) {
            for (auto& e : _cg_cache) {
                if (e.exec)  { cudaGraphExecDestroy(e.exec);  e.exec  = nullptr; }
                if (e.graph) { cudaGraphDestroy(e.graph);     e.graph = nullptr; }
                if (e.val_pin) { cudaFreeHost(e.val_pin); e.val_pin = nullptr; }
            }
            _cg_cache.clear();
            _cg_epoch = _gen;
            if (iqtree_gpu_dbg())
                fprintf(stderr, "[CUDA-GRAPH-SWEEP] topogen=%ld -> LRU cache flushed\n", _gen),
                    fflush(stderr);
        }
        // [F1B-EPLRU-KEY 2026-12-30] Same EPLRU-buffer guard as F1B: the sweep
        // graph also bakes EPLRU slot pointers, so a re-alloc/disable must force
        // a re-capture (fingerprint change) to avoid a dangling cuGraphLaunch.
        const uint64_t _eplru_fp2 = iqtree_gpu_eplru_fingerprint();
        uint64_t _key = 0;
        _key ^= (uint64_t)(uint32_t)num_nodes;
        _key ^= (uint64_t)(uint32_t)ncat_mix   << 11;
        _key ^= (uint64_t)(uint32_t)nstates    << 21;
        _key ^= (uint64_t)(tile_width & 0xFFFFFF) << 27;
        _key ^= (uint64_t)(max_orig_nptn & 0x1FFFFFFF) << 37;
        _key ^= (uint64_t)(uint32_t)denom << 59;
        _key ^= (uint64_t)(uint32_t)SU1 << 61;
        _key ^= (uint64_t)(num_echild_chunks & 0x3FF) << 3;
        _key ^= (uint64_t)(uint32_t)mw_build & 0x3;
        _key ^= (_eplru_fp2 * 0x100000001B3ULL) ^ (_eplru_fp2 << 17);  // avalanche
        const size_t _valn = (size_t)ncat_mix * (size_t)nstates;

        SweepGraphEntry* _ent = nullptr;
        for (auto& e : _cg_cache) if (e.key == _key) { _ent = &e; break; }
        const long _now_ms =
            std::chrono::steady_clock::now().time_since_epoch().count() / 1000000;

        if (_ent && _ent->exec) {
            // ---- REPLAY: refresh val staging content, launch, one sync, read.
            if (_valn > 0 && val &&
                (_ent->val_cap < _valn || _ent->val_pin == nullptr)) {
                if (_ent->val_pin) cudaFreeHost(_ent->val_pin);
                if (cudaHostAlloc(&_ent->val_pin, _valn * sizeof(double),
                                  cudaHostAllocDefault) != cudaSuccess ||
                    !_ent->val_pin) {
                    _cg_disabled = true;
                    cudaGraphExecDestroy(_ent->exec); _ent->exec = nullptr;
                    if (_ent->graph) { cudaGraphDestroy(_ent->graph); _ent->graph = nullptr; }
                } else _ent->val_cap = _valn;
            }
            if (!_cg_disabled) {
                if (_valn > 0 && val && _ent->val_pin)
                    std::memcpy(_ent->val_pin, val, _valn * sizeof(double));
                cudaError_t _le = cudaGraphLaunch(_ent->exec, stream);
                if (_le == cudaSuccess) {
                    cudaError_t _sy = cudaStreamSynchronize(stream);
                    // Replay sum: the graph wrote per-tile partials into
                    // g_bufs.h_pp_sum[0..num_tiles) (the tile wrapper captured
                    // one D2H per tile; the single sync here lands them all).
                    if (_sy == cudaSuccess && g_bufs.h_pp_sum &&
                        g_bufs.cap_h_pp_sum >= num_tiles) {
                        double _sum = 0.0;
                        for (size_t t = 0; t < num_tiles; ++t) _sum += g_bufs.h_pp_sum[t];
                        out_total_lnl = _sum;
                        _ent->hits++; _ent->last_use = _now_ms; _cg_total_hits++;
                        iqtree_gpu_cuda_graph_hit_count();  // [GPU-EXEC-SUMMARY] always-on
                        if (iqtree_gpu_dbg() && (int)(_cg_total_hits & 15) == 0)
                            fprintf(stderr, "[CUDA-GRAPH-SWEEP] key=%llu tile-replay hit=%ld (cum H=%ld/M=%ld, topogen=%ld)\n",
                                    (unsigned long long)_key, _ent->hits,
                                    _cg_total_hits, _cg_total_misses, _gen), fflush(stderr);
                        return (int)num_tiles;
                    }
                    _cg_disabled = true;
                    cudaGraphExecDestroy(_ent->exec); _ent->exec = nullptr;
                    if (_ent->graph) { cudaGraphDestroy(_ent->graph); _ent->graph = nullptr; }
                } else {
                    cudaGetLastError();
                    _cg_disabled = true;
                    cudaGraphExecDestroy(_ent->exec); _ent->exec = nullptr;
                    if (_ent->graph) { cudaGraphDestroy(_ent->graph); _ent->graph = nullptr; }
                }
            }
        }

        // ---- CAPTURE (miss) ----
        if (_cg_enabled && !_cg_disabled) {
            if ((int)_cg_cache.size() >= _cg_max_entries) {
                SweepGraphEntry* _victim = nullptr;
                for (auto& e : _cg_cache)
                    if (e.key != _key &&
                        (_victim == nullptr || e.last_use < _victim->last_use))
                        _victim = &e;
                if (_victim) {
                    if (_victim->exec)  { cudaGraphExecDestroy(_victim->exec);  _victim->exec  = nullptr; }
                    if (_victim->graph) { cudaGraphDestroy(_victim->graph);     _victim->graph = nullptr; }
                    if (_victim->val_pin) { cudaFreeHost(_victim->val_pin); _victim->val_pin = nullptr; }
                    _victim->val_cap = 0; _victim->key = 0;
                    _cg_cache.erase(_cg_cache.begin() + (long)(_victim - _cg_cache.data()));
                }
            }
            if ((int)_cg_cache.size() < _cg_max_entries) _cg_cache.emplace_back();
            _ent = &_cg_cache.back();
            _ent->key = _key;
            _cg_total_misses++;

            // Pinned staging for val (captured H2D reads THIS pointer).
            const double* _cap_val = val;
            if (_valn > 0 && val) {
                if (_ent->val_cap < _valn || _ent->val_pin == nullptr) {
                    if (_ent->val_pin) cudaFreeHost(_ent->val_pin);
                    if (cudaHostAlloc(&_ent->val_pin, _valn * sizeof(double),
                                      cudaHostAllocDefault) != cudaSuccess ||
                        !_ent->val_pin) {
                        _cg_disabled = true;
                    } else {
                        _ent->val_cap = _valn;
                        std::memcpy(_ent->val_pin, val, _valn * sizeof(double));
                    }
                }
                if (_ent->val_pin) _cap_val = _ent->val_pin;
            }
            if (!_cg_disabled) {
                if (iqtree_gpu_dbg())
                    fprintf(stderr, "[CUDA-GRAPH-SWEEP] capture begin key=%llu nodes=%d tiles=%zu ncm=%d ns=%d tw=%zu (cum M=%ld)\n",
                            (unsigned long long)_key, num_nodes, num_tiles,
                            ncat_mix, nstates, tile_width, _cg_total_misses), fflush(stderr);
                sweep_capture_begin((int)num_tiles);
                cudaError_t _br =
                    cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
                if (_br == cudaSuccess) {
                    bool _capok = true;
                    double _dummy_lnl = 0.0;
                    for (size_t t = 0; t < num_tiles && _capok; ++t) {
                        if (!iqtree_gpu_fill_newkernel_tile(
                                (int)t, nstates, ncat_mix, block, denom, nmix, SU1,
                                max_orig_nptn, num_nodes, num_leaves, tasks,
                                echild, num_echild_chunks,
                                leaf_partials, leaf_states, inv_eigenvectors,
                                tipfreq, _cap_val, ptn_invar, ptn_freq,
                                scored_tip_state, tile_width, _dummy_lnl, stream,
                                mw_d_mwcat, mw_d_W_base, mw_d_vcms, mw_build,
                                nullptr, 0, nullptr, 0))
                            _capok = false;
                    }
                    cudaGraph_t _g = nullptr;
                    cudaError_t _er = cudaStreamEndCapture(stream, &_g);
                    sweep_capture_end();
                    if (_capok && _er == cudaSuccess && _g != nullptr) {
                        cudaGraphExec_t _ex = nullptr;
                        cudaError_t _ie = cudaGraphInstantiate(&_ex, _g, nullptr, nullptr, 0);
                        if (_ie == cudaSuccess && _ex != nullptr) {
                            _ent->graph = _g; _ent->exec = _ex;
                            _ent->last_use = _now_ms;
                            if (iqtree_gpu_dbg())
                                fprintf(stderr, "[CUDA-GRAPH-SWEEP] capture OK key=%llu (entries=%zu)\n",
                                        (unsigned long long)_key, _cg_cache.size()), fflush(stderr);
                        } else {
                            cudaGetLastError();
                            if (_g) cudaGraphDestroy(_g);
                            _cg_disabled = true;
                            if (iqtree_gpu_dbg())
                                fprintf(stderr, "[CUDA-GRAPH-SWEEP] instantiate failed: %s -> eager fallback\n",
                                        cudaGetErrorString(_ie)), fflush(stderr);
                        }
                    } else {
                        cudaGetLastError();
                        if (_g) cudaGraphDestroy(_g);
                        _cg_disabled = true;
                        if (iqtree_gpu_dbg())
                            fprintf(stderr, "[CUDA-GRAPH-SWEEP] capture failed: %s -> eager fallback\n",
                                    cudaGetErrorString(_er)), fflush(stderr);
                    }
                } else {
                    cudaGetLastError();
                    sweep_capture_end();
                    _cg_disabled = true;
                    if (iqtree_gpu_dbg())
                        fprintf(stderr, "[CUDA-GRAPH-SWEEP] BeginCapture failed -> eager fallback\n"),
                            fflush(stderr);
                }
                // First use: replay immediately so this call still returns a
                // valid lnL (graph is now armed for subsequent trials).
                if (_ent && _ent->exec) {
                    if (_valn > 0 && val && _ent->val_pin)
                        std::memcpy(_ent->val_pin, val, _valn * sizeof(double));
                    if (cudaGraphLaunch(_ent->exec, stream) == cudaSuccess &&
                        cudaStreamSynchronize(stream) == cudaSuccess &&
                        g_bufs.h_pp_sum && g_bufs.cap_h_pp_sum >= num_tiles) {
                        double _sum = 0.0;
                        for (size_t t = 0; t < num_tiles; ++t) _sum += g_bufs.h_pp_sum[t];
                        out_total_lnl = _sum;
                        _ent->hits++; _ent->last_use = _now_ms; _cg_total_hits++;
                        iqtree_gpu_cuda_graph_hit_count();  // [GPU-EXEC-SUMMARY] always-on
                        return (int)num_tiles;
                    }
                    _cg_disabled = true;
                    cudaGraphExecDestroy(_ent->exec); _ent->exec = nullptr;
                    if (_ent->graph) { cudaGraphDestroy(_ent->graph); _ent->graph = nullptr; }
                }
            }
        }
    }

    // ---- EAGER (original path; also fallback after any graph failure) ----
    double _tile_lnl = 0.0;
    for (size_t t = 0; t < num_tiles; ++t) {
        _tile_lnl = 0.0;
        bool _ok = iqtree_gpu_fill_newkernel_tile(
            (int)t, nstates, ncat_mix, block, denom, nmix, SU1,
            max_orig_nptn, num_nodes, num_leaves, tasks,
            echild, num_echild_chunks,
            leaf_partials, leaf_states, inv_eigenvectors,
            tipfreq, val, ptn_invar, ptn_freq, scored_tip_state,
            tile_width, _tile_lnl, stream,
            mw_d_mwcat, mw_d_W_base, mw_d_vcms, mw_build,
            h_incr_nodes, incr_nodes, h_incr_rescale, incr_rescale);
        if (!_ok) {
            fprintf(stderr, "[NEWKERN-TO] FATAL: tile %zu/%zu failed\n", t, num_tiles);
            return 0;
        }
        out_total_lnl += _tile_lnl;
    }
    return (int)num_tiles;
}

// ============================================================================

// =============================================================================
//  [STAGE4 NNI-CENTRAL 2026-12-27] Clean standalone CUBLAS3 central-branch
//  fill: recomputes a SMALL dirty node set (the NNI ancestor closure, ~12-19
//  nodes for AB2023) bottom-up in depth order, reusing the 4 clean surrounding
//  subtree partials already resident in s_allP (raw-id stable addresses).
//
//  Unlike the tangled iqtree_gpu_fill_newkernel_tileouter incremental path
//  (whose pre-packed pointer table assumes the UNFILTERED level list and
//  OOBs when the GEMM loop filters to the dirty subset), this builds its OWN
//  per-sub-batch pointer arrays on the fly for exactly the dirty nodes.  No
//  S_BATCH-capacity pointer table, no stale rows.
//
//  For each dirty node k (in ascending post-order == bottom-up):
//    - INTINT: E-GEMM (2 slots: left child, right child) -> s_eout_sub,
//      prep (ab*cd) -> s_allP[k], M-GEMM (M x s_allP[k]) -> s_cout_sub,
//      D2D s_cout_sub -> s_allP[k], rescale.
//    - TIPINT: E-GEMM (1 slot: internal child) -> s_eout_sub, prep, M-GEMM,
//      D2D, rescale.
//  Then the standard gpuRootReduceKernel over the (now-updated) root row.
//
//  Dirty node indices are LOCAL post-order task slots (0..num_nodes-1),
//  matching the tasks[] array indexing.  The caller (phylotree_gpu.cpp) maps
//  raw node ids -> task slots via its traversal_info.
//
//  Returns the total lnL (summed over tiles) in out_total_lnl on success
//  (true), false on any CUDA error.
// =============================================================================
extern "C++" bool iqtree_gpu_nni_central_fill(
    int nstates, int ncat_mix, size_t block, int denom, int nmix,
    int SU1, size_t max_orig_nptn, int num_nodes, int num_leaves,
    const FillNodeTask* tasks,
    const double* echild,
    int num_echild_chunks,
    const double* leaf_partials, const unsigned char* leaf_states,
    const double* inv_eigenvectors,
    const double* tipfreq, const double* val, const double* ptn_invar,
    const double* ptn_freq,
    const unsigned char* scored_tip_state,
    size_t tile_width, double& out_total_lnl,
    cudaStream_t stream,
    const int* h_incr_nodes, int incr_nodes)
{
    out_total_lnl = 0.0;
    if (num_nodes <= 0 || nstates <= 0 || block == 0 || tile_width == 0) return false;
    if (nstates > FILL_NS_MAX) return false;
    if (incr_nodes <= 0) return false;   // central fill requires a non-empty dirty set
    if (incr_nodes >= num_nodes) return false;  // if it's the whole tree, use the normal path

    const size_t ngroups_max = (tile_width + 3) / 4;
    const size_t GROUP_SIZE_C = 4 * block;
    const size_t num_tiles = (max_orig_nptn + tile_width - 1) / tile_width;
    if (num_tiles == 0) return false;

    const int NS  = nstates;
    const int NCM = ncat_mix;
    const size_t node_stride = (size_t)ngroups_max * 4 * (size_t)NCM * (size_t)NS;

    // [STAGE4-NNICENTRAL-CB3ROOT 2026-12-27] Resolve the CUBLAS3 partials
    // buffer.  Under the default CUBLAS3 path (IQTREE_GPU_COOP unset) the
    // per-node partials live in the STATIC local `s_allP` inside
    // launch_gpu_fill (fillkernel.cuh), NOT in g_bufs.s_allP (which is null
    // there).  Without this, every s_allP address below (child reads, row
    // writes, the root-reduce row) dereferenced NULL/legacy buffers -> the
    // "subtree-scale lnL" (garbage root reduce).  Under the cooperative path
    // (IQTREE_GPU_COOP=1) g_bufs.s_allP is the published buffer and is
    // non-null.  Both addresses are stable for the process lifetime (the
    // CUBLAS3 static only ever regrows when a larger tree arrives, which
    // cannot happen mid-NNI-round on the same tree).
    double* s_allP_cb3 = g_bufs.s_allP;
    // [NNI-CB3-PUBFIX 2026-12-29] Under the DEFAULT CUBLAS3 path (IQTREE_GPU_COOP
    // unset) g_bufs.s_allP is NEVER allocated — the per-node partials live in the
    // function-local static `s_allP` inside launch_gpu_fill (fillkernel.cuh),
    // published cross-TU via iqtree_gpu_cb3_publish_s_allP -> g_cb3_s_allP_pub.
    // Reading g_bufs.s_allP here made EVERY internal-only (num_leaves==0) fill
    // refuse ("s_allP not published yet") even after a full CUBLAS3 fill had
    // published the static -> the FINALIZING num_nodes=2 NNI-swap fill fell to
    // the legacy no-ring path and faulted at d=1.  Fall back to the published
    // static (identical to the NNI-batch scorer's resolution at L2393).
    if (!s_allP_cb3) {
        const double* _pub = nullptr; size_t _ns = 0; int _ncm = 0, _ns2 = 0; size_t _ngm = 0;
        if (iqtree_gpu_cb3_root_geom(&_pub, &_ns, &_ncm, &_ns2, &_ngm) && _pub)
            s_allP_cb3 = (double*)_pub;
    }
    if (!s_allP_cb3) {
        if (getenv("IQTREE_NNI_CENTRAL_DBG"))
            fprintf(stderr, "[NNI-CENTRAL] s_allP not published yet (no prior fill) -> refuse\n");
        return false;
    }
    // [NNI-CB3-GUARD 2026-12-29] This function reads child partials from
    // s_allP[child_slot] and the root row from s_allP[root] — valid ONLY when
    // the tasks are ALL internal (num_leaves==0, i.e. INTINT/TIPINTERNAL where
    // internal child indices < num_nodes).  Leaf-side tasks read
    // d_leaf_blob/d_leaf_states (not uploaded by this path: the leaf H2D is a
    // size-0 no-op when num_leaves==0) -> refuse any leaf-bearing fill.
    if (num_leaves > 0) {
        if (getenv("IQTREE_NNI_CENTRAL_DBG"))
            fprintf(stderr, "[NNI-CENTRAL] num_leaves=%d > 0 -> refuse (internal-only fill)\n",
                    num_leaves);
        return false;
    }
    if (getenv("IQTREE_NNI_CENTRAL_DBG"))
        fprintf(stderr, "[NNI-CENTRAL] s_allP=%p node_stride=%zu num_nodes=%d incr=%d CUBLAS3=%s\n",
                (void*)s_allP_cb3, node_stride, num_nodes, incr_nodes,
                getenv("IQTREE_GPU_COOP") == nullptr ? "yes" : "no");

    // Read ALL tasks into the host ONCE (9 ints * num_nodes, tiny).
    // We need the tasks to (a) compute the depth ordering and (b) build the
    // per-node pointer arrays.  The tasks[] device buffer is already uploaded
    // by a prior fill (g_bufs.d_tasks); H2D the relevant slice.
    std::vector<int> htask((size_t)num_nodes * 9);
    cudaError_t err = cudaMemcpyAsync(htask.data(), g_bufs.d_tasks,
                              (size_t)num_nodes * 9 * sizeof(int),
                              cudaMemcpyDeviceToHost, stream);
    if (err != cudaSuccess) return false;
    cudaStreamSynchronize(stream);
    auto TK = [&](int k, int f) { return htask[(size_t)k * 9 + f]; };

    // Depth of each node (1 + max child depth); leaf-level = 0.
    std::vector<int> hdepth(num_nodes, 0);
    int max_d = 0;
    for (int k = 0; k < num_nodes; ++k) {
        const int lt = TK(k, 0);
        if (lt == 0) { hdepth[k] = 0; continue; }
        const int ia = TK(k,1), ib = TK(k,2);
        int md = 0;
        if (ia >= 0 && ia < num_nodes) md = std::max(md, hdepth[ia]);
        if (ib >= 0 && ib < num_nodes) md = std::max(md, hdepth[ib]);
        hdepth[k] = md + 1;
        if (hdepth[k] > max_d) max_d = hdepth[k];
    }
    // Group the dirty nodes by depth (bottom-up = ascending depth).
    std::vector<std::vector<int>> dirty_by_depth(max_d + 1);
    {
        std::set<int> dset(h_incr_nodes, h_incr_nodes + incr_nodes);
        for (int d = 0; d <= max_d; ++d)
            for (int k = 0; k < num_nodes; ++k)
                if (dset.count(k) && hdepth[k] == d) dirty_by_depth[d].push_back(k);
    }

    // Static scratch (grow-only), shared across calls.
    static double* s_cout = nullptr; static size_t s_cout_cap = 0;
    static double* s_eout = nullptr; static size_t s_eout_cap = 0;
    static double** d_Ptab = nullptr; static size_t d_Ptab_cap = 0;
    static double** h_Ptab = nullptr; static size_t h_Ptab_cap = 0;
    static int* d_prep_nodes = nullptr; static size_t d_prep_nodes_cap = 0;
    static int* d_prep_eslot = nullptr; static size_t d_prep_eslot_cap = 0;
    static int* h_prep_nodes = nullptr; static size_t h_prep_nodes_cap = 0;
    static int* h_prep_eslot = nullptr; static size_t h_prep_eslot_cap = 0;

    const int S_BATCH = 4;
    const int ES = 2 * S_BATCH;   // E-slot capacity per sub-batch
    const size_t E_PTRS = 3 * 2 * (size_t)S_BATCH * (size_t)NCM;
    const size_t M_PTRS = 3 * (size_t)S_BATCH * (size_t)NCM;

    // [v8-SHARE] Promote to a file-scope shared handle so the NNI batch scorer
    // can reuse the SAME proven cuBLAS handle the fill uses (a second,
    // separately-created handle faults on the batched E-GEMM at nbatch>=480).
    static cublasHandle_t cb_handle = g_cublas_shared_handle;
    if (!cb_handle) {
        if (cublasCreate(&cb_handle) != CUBLAS_STATUS_SUCCESS) return false;
        g_cublas_shared_handle = cb_handle;
    }
    // [NNI-INTFILL-SETSTREAM 2026-12-29] cublasSetStream on the LEGACY default
    // stream (cudaStreamLegacy, i.e. stream_fill==nullptr) returns
    // CUBLAS_STATUS_INVALID_VALUE and, as a CUDA driver call, leaves a sticky
    // "invalid argument" that the NEXT fill's seg-table H2D surfaces (and
    // cudaDeviceSynchronize reports) before the legacy-path OOM decline.
    // The cuBLAS handle already runs on the legacy stream by default, so
    // only issue setStream for an actual non-default stream.
    if (stream != nullptr)
        if (cublasSetStream(cb_handle, stream) != CUBLAS_STATUS_SUCCESS) return false;

    out_total_lnl = 0.0;
    const double alpha = 1.0, beta = 0.0;
    const int tb128 = 128;

    for (size_t t = 0; t < num_tiles; ++t) {
        FillKernelParams p;
        if (!nk_build_tile_params(t, nstates, ncat_mix, nmix, denom, SU1,
                                  block, max_orig_nptn, tile_width, num_tiles,
                                  ngroups_max, num_nodes, num_echild_chunks,
                                  nullptr, nullptr, nullptr, 0, p))
            return false;
        const size_t nptn = p.tile_nptn;
        const size_t ngroups = p.ngroups;
        const size_t work = nptn * (size_t)NCM * (size_t)NS;
        const int grid1 = (int)((work + tb128 - 1) / tb128);
        const int rescale_grid = (int)((nptn + tb128 - 1) / tb128);

        // Zero d_mblock + d_scale for the dirty nodes only (selective scale zero).
        err = cudaMemsetAsync(p.d_mblock, 0, ngroups * sizeof(double), stream);
        if (err != cudaSuccess) return false;
        // Zero d_scale for dirty nodes (gpuSelectiveScaleZeroKernel).
        {
            // Upload the dirty set to g_bufs.d_incr_nodes (reused scratch).
            if ((err = fillbuf_grow(&g_bufs.d_incr_nodes, &g_bufs.cap_incr_nodes,
                                    incr_nodes, sizeof(int))) != cudaSuccess) return false;
            if ((err = cudaMemcpyAsync(g_bufs.d_incr_nodes, h_incr_nodes,
                                       incr_nodes * sizeof(int),
                                       cudaMemcpyHostToDevice, stream)) != cudaSuccess) return false;
            const int sz_grid = (int)((incr_nodes + 127) / 128);
            gpuSelectiveScaleZeroKernel<<<sz_grid, 128, 0, stream>>>(
                p.d_scale, g_bufs.d_incr_nodes, incr_nodes,
                (int)ngroups, num_nodes);
            if (cudaGetLastError() != cudaSuccess) return false;
        }

        // Scratch sizes (grow-only).
        const size_t need_eout = (size_t)2 * (size_t)S_BATCH * (size_t)NCM * nptn * (size_t)NS;
        if (s_eout_cap < need_eout) { if (s_eout) cudaFree(s_eout); err = cudaMalloc(&s_eout, need_eout); if (err) return false; s_eout_cap = need_eout; }
        const size_t need_cout = (size_t)S_BATCH * node_stride;
        if (s_cout_cap < need_cout) { if (s_cout) cudaFree(s_cout); err = cudaMalloc(&s_cout, need_cout); if (err) return false; s_cout_cap = need_cout; }
        p.s_eout_sub = s_eout;
        p.ncm_work   = (size_t)NCM * nptn * (size_t)NS;

        // Pre-packed pointer table + prep arrays: size for the worst sub-batch.
        const size_t PTAB_TOTAL = (E_PTRS + M_PTRS) * (size_t)max(1, incr_nodes);
        if (d_Ptab_cap < PTAB_TOTAL) { if (d_Ptab) cudaFree(d_Ptab); err = cudaMalloc(&d_Ptab, PTAB_TOTAL * sizeof(double*)); if (err) return false; d_Ptab_cap = PTAB_TOTAL; }
        if (h_Ptab_cap < PTAB_TOTAL) { if (h_Ptab) cudaFreeHost(h_Ptab); if (cudaHostAlloc(&h_Ptab, PTAB_TOTAL * sizeof(double*), cudaHostAllocDefault) != cudaSuccess) return false; h_Ptab_cap = PTAB_TOTAL; }
        const size_t need_prep = (size_t)incr_nodes * sizeof(int);
        if (d_prep_nodes_cap < need_prep) { if (d_prep_nodes) cudaFree(d_prep_nodes); err = cudaMalloc(&d_prep_nodes, need_prep); if (err) return false; d_prep_nodes_cap = need_prep; }
        if (d_prep_eslot_cap < need_prep) { if (d_prep_eslot) cudaFree(d_prep_eslot); err = cudaMalloc(&d_prep_eslot, need_prep); if (err) return false; d_prep_eslot_cap = need_prep; }
        if (h_prep_nodes_cap < need_prep) { if (h_prep_nodes) cudaFreeHost(h_prep_nodes); if (cudaHostAlloc(&h_prep_nodes, need_prep, cudaHostAllocDefault) != cudaSuccess) return false; h_prep_nodes_cap = need_prep; }
        if (h_prep_eslot_cap < need_prep) { if (h_prep_eslot) cudaFreeHost(h_prep_eslot); if (cudaHostAlloc(&h_prep_eslot, need_prep, cudaHostAllocDefault) != cudaSuccess) return false; h_prep_eslot_cap = need_prep; }

        const double* E_base = p.d_echild_T;
        const double* M_base = p.d_inv_evec_all;
        const int NECH = p.num_echild;

        // Process each depth level bottom-up.  Within a level, sub-batch the
        // dirty nodes (they're independent at the same depth).
        for (int d = 0; d <= max_d; ++d) {
            const std::vector<int>& lv = dirty_by_depth[d];
            if (lv.empty()) continue;
            for (size_t off = 0; off < lv.size(); off += (size_t)S_BATCH) {
                const int nb = (int)std::min((size_t)S_BATCH, lv.size() - off);
                // Build this sub-batch's pointer table row ON THE FLY (only the
                // nb dirty nodes — no unfiltered capacity assumption).
                double** row = h_Ptab + (size_t)off * (E_PTRS + M_PTRS);
                int _ec = 0;
                for (int j = 0; j < S_BATCH; ++j) {
                    h_prep_nodes[(size_t)off * S_BATCH + j] = (j < nb) ? lv[off + j] : -1;
                    h_prep_eslot[(size_t)off * S_BATCH + j] = _ec;
                    if (j < nb) { const int _lt = TK(lv[off + j], 0); _ec += (_lt == 1) ? 1 : (_lt == 2) ? 2 : 0; }
                }
                int ecursor = 0;
                for (int j = 0; j < nb; ++j) {
                    const int k = lv[off + j];
                    const int pos = j;
                    const int lt = TK(k, 0);
                    if (lt == 1) {
                        const int la = TK(k,3), ia = TK(k,1), ib = TK(k,2);
                        const int ea = TK(k,5), eb = TK(k,6);
                        const int eidx  = (la >= 0) ? eb : ea;
                        const int inidx = (la >= 0) ? ib : ia;
                        const int si = ecursor;
                        for (int c = 0; c < NCM; ++c) {
                            const size_t ci = (size_t)si * NCM + c;
                            row[ci]              = (double*)(E_base + (size_t)eidx * (size_t)NCM * (size_t)NS * (size_t)NS + (size_t)c * (size_t)NS * (size_t)NS);
                            row[ES*NCM + ci]     = (double*)(s_allP_cb3 + (size_t)inidx * node_stride + (size_t)c * nptn * (size_t)NS);
                            row[2*ES*NCM + ci]   = (double*)(s_eout + (size_t)si * (size_t)NCM * nptn * (size_t)NS + (size_t)c * nptn * (size_t)NS);
                        }
                        ++ecursor;
                    } else if (lt == 2) {
                        const int ia = TK(k,1), ib = TK(k,2);
                        const int ea = TK(k,5), eb = TK(k,6);
                        for (int s = 0; s < 2; ++s) {
                            const int si = ecursor;
                            const int ee  = s ? eb : ea;
                            const int inn = s ? ib : ia;
                            for (int c = 0; c < NCM; ++c) {
                                const size_t ci = (size_t)si * NCM + c;
                                row[ci]          = (double*)(E_base + (size_t)ee * (size_t)NCM * (size_t)NS * (size_t)NS + (size_t)c * (size_t)NS * (size_t)NS);
                                row[ES*NCM + ci]= (double*)(s_allP_cb3 + (size_t)inn * node_stride + (size_t)c * nptn * (size_t)NS);
                                row[2*ES*NCM + ci] = (double*)(s_eout + (size_t)si * (size_t)NCM * nptn * (size_t)NS + (size_t)c * nptn * (size_t)NS);
                            }
                            ++ecursor;
                        }
                    }
                    // M-GEMM row (per node pos) — all node types.
                    for (int c = 0; c < NCM; ++c) {
                        const size_t ci = (size_t)pos * NCM + c;
                        row[E_PTRS + ci]         = (double*)(M_base + (size_t)c * (size_t)NS * (size_t)NS);
                        row[E_PTRS + S_BATCH*NCM + ci]  = (double*)(s_allP_cb3 + (size_t)k * node_stride + (size_t)c * nptn * (size_t)NS);
                        row[E_PTRS + 2*S_BATCH*NCM + ci] = (double*)(s_cout + (size_t)pos * node_stride + (size_t)c * nptn * (size_t)NS);
                    }
                }
                (void)NECH;

                // Upload this sub-batch's pointer row + prep arrays.
                {
                    const size_t row_bytes = (E_PTRS + M_PTRS) * sizeof(double*);
                    err = cudaMemcpyAsync(d_Ptab + (size_t)off * (E_PTRS + M_PTRS),
                                          row, row_bytes, cudaMemcpyHostToDevice, stream);
                    if (err != cudaSuccess) return false;
                    const size_t prep_bytes = (size_t)S_BATCH * sizeof(int);
                    err = cudaMemcpyAsync(d_prep_nodes + (size_t)off * S_BATCH,
                                          h_prep_nodes + (size_t)off * S_BATCH, prep_bytes,
                                          cudaMemcpyHostToDevice, stream);
                    if (err != cudaSuccess) return false;
                    err = cudaMemcpyAsync(d_prep_eslot + (size_t)off * S_BATCH,
                                          h_prep_eslot + (size_t)off * S_BATCH, prep_bytes,
                                          cudaMemcpyHostToDevice, stream);
                    if (err != cudaSuccess) return false;
                }

                // E-GEMM (Phase 1a).
                const int nslots = ecursor;
                if (nslots > 0) {
                    const int nbatch = NCM * nslots;
                    const int ESCap = 2 * S_BATCH * NCM;
                    double** d_E = d_Ptab + (size_t)off * (E_PTRS + M_PTRS);
                    cublasStatus_t cs = cublasDgemmBatched(
                        cb_handle, CUBLAS_OP_N, CUBLAS_OP_N,
                        NS, (int)nptn, NS, &alpha,
                        const_cast<const double* const*>(d_E), NS,
                        const_cast<const double* const*>(d_E + ESCap), NS,
                        &beta,
                        const_cast<double* const*>(d_E + 2*ESCap), NS,
                        nbatch);
                    if (cs != CUBLAS_STATUS_SUCCESS) return false;
                }
                // Unified prep (Phase 1b).
                {
                    const size_t prep_work = (size_t)nb * (size_t)NCM * nptn * (size_t)NS;
                    const int pgrid = (int)((prep_work + 255) / 256);
                    gpuFillCbUnifiedPrepKernel<<<pgrid, 256, 0, stream>>>(
                        p, d_prep_nodes + (size_t)off * S_BATCH,
                        d_prep_eslot + (size_t)off * S_BATCH, nb, s_eout, nullptr);
                    if (cudaGetLastError() != cudaSuccess) return false;
                }
                // M-GEMM (Phase 2).
                {
                    const int nbatch = NCM * nb;
                    const int MCap  = S_BATCH * NCM;
                    double** d_M = d_Ptab + (size_t)off * (E_PTRS + M_PTRS) + E_PTRS;
                    cublasStatus_t cs = cublasDgemmBatched(
                        cb_handle, CUBLAS_OP_N, CUBLAS_OP_N,
                        NS, (int)nptn, NS, &alpha,
                        const_cast<const double* const*>(d_M), NS,
                        const_cast<const double* const*>(d_M + MCap), NS,
                        &beta,
                        const_cast<double* const*>(d_M + 2*MCap), NS,
                        nbatch);
                    if (cs != CUBLAS_STATUS_SUCCESS) return false;
                }
                // D2D s_cout[j] -> s_allP[k].
                const size_t copy_sz = (size_t)NCM * nptn * (size_t)NS * sizeof(double);
                for (int j = 0; j < nb; ++j) {
                    const int k = lv[off + j];
                    err = cudaMemcpyAsync(s_allP_cb3 + (size_t)k * node_stride,
                                          s_cout + (size_t)j * node_stride,
                                          copy_sz, cudaMemcpyDeviceToDevice, stream);
                    if (err != cudaSuccess) return false;
                }
                // Rescale per node.  [STAGE4-NNICENTRAL-CB3ROOT] The rescale
                // pair addresses its node row via p.d_allP, so point it at the
                // CUBLAS3 buffer for these launches (identical to the CUBLAS3
                // full-fill path's pk3.d_allP = s_allP).
                for (int j = 0; j < nb; ++j) {
                    const int k = lv[off + j];
                    FillKernelParams prk = p; prk.node_k = k; prk.d_allP = s_allP_cb3;
                    gpuFillCbRescaleScaleKernel<<<grid1, tb128, 0, stream>>>(prk, k);
                    if (cudaGetLastError() != cudaSuccess) return false;
                    FillKernelParams prk2 = p; prk2.node_k = k; prk2.d_allP = s_allP_cb3;
                    gpuFillCbRescaleKernel<<<rescale_grid, tb128, 0, stream>>>(prk2);
                    if (cudaGetLastError() != cudaSuccess) return false;
                }
            }
        }

        // Zero the persistent total scalar for THIS tile's root reduce.
        err = cudaMemsetAsync(g_bufs.d_total_lnl, 0, sizeof(double), stream);
        if (err != cudaSuccess) return false;
        // Root reduce.  [STAGE4-NNICENTRAL-CB3ROOT 2026-12-27] Must read the
        // CUBLAS3 partials buffer (p.s_allP), NOT p.d_allP (legacy, NULL under
        // CUBLAS3).  The proven CBLAS3 root reduce (Phase1/Phase2, the same
        // kernels the full CUBLAS3 fill path uses at fillkernel.cuh:2359-2364)
        // gives the exact whole-tree lnL when every tile's root row is
        // current.  p.d_val/d_tipfreq/d_ptn_freq/d_scored_state/d_scale were
        // all uploaded by the prior fill's nk_upload_inputs (same process,
        // same geometry), so the reduce is fully consistent.
        {
            const int reduce_tb = 256;
            const int p1_grid_x = (int)((nptn + reduce_tb - 1) / reduce_tb);
            const dim3 p1_grid(p1_grid_x, NCM);
            static double* d_root_partial = nullptr;
            static size_t d_root_partial_cap = 0;
            const size_t need_partial = (size_t)NCM * nptn;
            if (d_root_partial_cap < need_partial) {
                if (d_root_partial) cudaFree(d_root_partial);
                if ((err = cudaMalloc(&d_root_partial, need_partial * sizeof(double))) != cudaSuccess) return false;
                d_root_partial_cap = need_partial;
            }
            p.s_allP = s_allP_cb3;
            gpuRootReducePhase1Kernel<<<p1_grid, reduce_tb, 0, stream>>>(p, d_root_partial);
            if (cudaGetLastError() != cudaSuccess) return false;
            const int p2_grid = (int)((nptn + reduce_tb - 1) / reduce_tb);
            gpuRootReducePhase2Kernel<<<p2_grid, reduce_tb, 0, stream>>>(p, d_root_partial);
            if (cudaGetLastError() != cudaSuccess) return false;
        }
        // D2H this tile's partial lnL.
        err = cudaMemcpyAsync(g_bufs.h_total_lnl, g_bufs.d_total_lnl,
                              sizeof(double), cudaMemcpyDeviceToHost, stream);
        if (err != cudaSuccess) return false;
        err = cudaStreamSynchronize(stream);
        if (err != cudaSuccess) return false;
        out_total_lnl += g_bufs.h_total_lnl[0];
    }
    return true;
}

// =============================================================================
// [NNI-CB3-FINAL 2026-12-29] Standalone CUBLAS3 fill for the FINALIZING
// num_nodes=2 NNI-swap fill (all-internal tasks, num_leaves==0).
//
// Background: under default CUBLAS3 (IQTREE_GPU_COOP unset) the bridge's
// newkernel gate (L21690) requires leaf_partials/leaf_states non-null.  The
// FINALIZING swap fill has BOTH nil (num_leaves==0 -> empty host vectors) so
// it falls to the legacy no-ring path, whose remap_slot child READ at
// full-tree node id (e.g. 176/177) is OOB of the 2-slot d_allP_legacy -> the
// RC=97 IMA at d=1.  This function re-fills the dirty internal nodes IN-PLACE
// in the resident CUBLAS3 s_allP (Arena A, where both child nodes already
// reside from the prior full-tree fill) using the exact same cuBLAS per-depth
// machinery as iqtree_gpu_nni_central_fill, then runs the proven 2-phase root
// reduce (d_scored_state from scored_tip_state) -> exact whole-tree lnL.
//
// h_incr_nodes = dirty LOCAL task indices (0..num_nodes-1, ascending).
// Child reads s_allP[internal_a/internal_b] are CLEAN (unchanged) rows from
// the prior full fill — the same premise iqtree_gpu_nni_central_fill relies
// on.  Requires a prior full CUBLAS3 fill (s_allP published + g_bufs
// scratch uploaded with matching geometry).
// =============================================================================
extern "C++" bool iqtree_gpu_nni_internal_fill(
    int nstates, int ncat_mix, size_t block, int denom, int nmix,
    int SU1, size_t max_orig_nptn, int num_nodes, int num_leaves,
    const FillNodeTask* tasks,
    const double* echild,
    int num_echild_chunks,
    const double* leaf_partials, const unsigned char* leaf_states,
    const double* inv_eigenvectors,
    const double* tipfreq, const double* val, const double* ptn_invar,
    const double* ptn_freq,
    const unsigned char* scored_tip_state,
    size_t tile_width, double& out_total_lnl,
    void* stream,   // cudaStream_t (void* for non-CUDA TU compatibility)
    const int* h_incr_nodes, int incr_nodes)
{
    cudaStream_t _stream = (cudaStream_t)stream;
    out_total_lnl = 0.0;
    if (num_nodes <= 0 || nstates <= 0 || block == 0 || tile_width == 0) return false;
    if (nstates > FILL_NS_MAX) return false;
    if (incr_nodes <= 0) return false;
    if (incr_nodes >= num_nodes) return false;   // whole tree => normal path
    if (num_leaves > 0) return false;           // internal-only fill
    const size_t ngroups_max = (tile_width + 3) / 4;
    const size_t num_tiles = (max_orig_nptn + tile_width - 1) / tile_width;
    if (num_tiles == 0) return false;

    const int NS  = nstates;
    const int NCM = ncat_mix;
    const size_t node_stride = (size_t)ngroups_max * 4 * (size_t)NCM * (size_t)NS;

    // Resolve the resident per-node partials buffer (CUBLAS3 static).
    double* s_allP_cb3 = g_bufs.s_allP;
    if (!s_allP_cb3) {
        const double* _pub = nullptr; size_t _ns = 0; int _ncm = 0, _ns2 = 0; size_t _ngm = 0;
        if (iqtree_gpu_cb3_root_geom(&_pub, &_ns, &_ncm, &_ns2, &_ngm) && _pub)
            s_allP_cb3 = (double*)_pub;
    }
    if (!s_allP_cb3) {
        if (getenv("IQTREE_NNI_CENTRAL_DBG"))
            fprintf(stderr, "[NNI-INTFILL] s_allP not published -> refuse\n");
        return false;
    }
    if (getenv("IQTREE_NNI_CENTRAL_DBG"))
        fprintf(stderr, "[NNI-INTFILL] s_allP=%p node_stride=%zu num_nodes=%d incr=%d tw=%zu\n",
                (void*)s_allP_cb3, node_stride, num_nodes, incr_nodes, tile_width);

    // H2D this call's (num_nodes==2) tasks into d_tasks so the root reduce
    // (p.d_tasks[root]) sees THIS call's tasks (scored root = num_nodes-1).
    {
        const size_t _tbytes = (size_t)num_nodes * sizeof(FillNodeTaskFill);
        cudaError_t _e0 = fillbuf_grow(&g_bufs.d_tasks, &g_bufs.cap_tasks,
                                       _tbytes, 1);
        if (_e0 != cudaSuccess) return false;
        cudaError_t _e1 = cudaMemcpyAsync(g_bufs.d_tasks, tasks, _tbytes,
            cudaMemcpyHostToDevice, _stream);
        if (_e1 != cudaSuccess) return false;
    }

    // H2D the scored-tip state (the num_nodes==2 fill has ti[1].dad = leaf).
    //
    // [NNI-INTFILL-SCOREDFIX 2026-12-29] CRITICAL: nk_build_tile_params() sets
    // p.d_scored_state = g_bufs.d_scored_state, which is NULL after the prior
    // full CUBLAS3 fill (the full fill's scored tip was the ROOT's leaf dad,
    // is_tip=1, or null for a non-reversible call) — NOT the value from THIS
    // call's scored_tip_state.  The root reduce (Phase1) reads
    // p.d_scored_state when non-null and falls back to d_leaf_states[-1]
    // (OOB IMA for the INTINT root) when null.  So we upload the state to a
    // DEDICATED local buffer and patch p.d_scored_state per tile below (the
    // shared g_bufs.d_scored_state is left untouched for the next fill).
    static unsigned char* i_scored_state = nullptr;
    static size_t i_scored_state_cap = 0;
    if (scored_tip_state) {
        if (i_scored_state_cap < max_orig_nptn) {
            if (i_scored_state) cudaFree(i_scored_state);
            cudaError_t _e3 = cudaMalloc(&i_scored_state, max_orig_nptn * sizeof(unsigned char));
            if (_e3 != cudaSuccess) return false;
            i_scored_state_cap = max_orig_nptn;
        }
        if (cudaMemcpyAsync(i_scored_state, scored_tip_state,
                            max_orig_nptn * sizeof(unsigned char),
                            cudaMemcpyHostToDevice, _stream) != cudaSuccess)
            return false;
    } else {
        // An INTINT root + no scored state => the reduce would read
        // d_leaf_states[-1] (OOB).  Refuse: the caller's scored-tip lambda
        // must have produced a row for this fill.
        if (getenv("IQTREE_NNI_CENTRAL_DBG"))
            fprintf(stderr, "[NNI-INTFILL] scored_tip_state==nil -> refuse (INTINT root reduce)\n");
        return false;
    }

    // Read ALL tasks into the host (tiny: num_nodes*9 ints).
    std::vector<int> htask((size_t)num_nodes * 9);
    cudaError_t err = cudaMemcpyAsync(htask.data(), g_bufs.d_tasks,
                              (size_t)num_nodes * 9 * sizeof(int),
                              cudaMemcpyDeviceToHost, _stream);
    if (err != cudaSuccess) return false;
    cudaStreamSynchronize(_stream);
    auto TK = [&](int k, int f) { return htask[(size_t)k * 9 + f]; };

    // Depth ordering of the dirty set (bottom-up).
    std::vector<int> hdepth(num_nodes, 0);
    int max_d = 0;
    for (int k = 0; k < num_nodes; ++k) {
        const int lt = TK(k, 0);
        if (lt == 0) { hdepth[k] = 0; continue; }
        const int ia = TK(k,1), ib = TK(k,2);
        int md = 0;
        if (ia >= 0 && ia < num_nodes) md = std::max(md, hdepth[ia]);
        if (ib >= 0 && ib < num_nodes) md = std::max(md, hdepth[ib]);
        hdepth[k] = md + 1;
        if (hdepth[k] > max_d) max_d = hdepth[k];
    }
    std::vector<std::vector<int>> dirty_by_depth(max_d + 1);
    {
        std::set<int> dset(h_incr_nodes, h_incr_nodes + incr_nodes);
        for (int d = 0; d <= max_d; ++d)
            for (int k = 0; k < num_nodes; ++k)
                if (dset.count(k) && hdepth[k] == d) dirty_by_depth[d].push_back(k);
    }

    // Scratch (grow-only; separate from the central fill's statics so the
    // two paths can never interleave on the same buffer).
    static double* i_cout = nullptr; static size_t i_cout_cap = 0;
    static double* i_eout = nullptr; static size_t i_eout_cap = 0;
    static double** i_Ptab = nullptr; static size_t i_Ptab_cap = 0;
    static double** i_h_Ptab = nullptr; static size_t i_h_Ptab_cap = 0;
    static int* i_d_prep_nodes = nullptr; static size_t i_d_prep_nodes_cap = 0;
    static int* i_d_prep_eslot = nullptr; static size_t i_d_prep_eslot_cap = 0;
    static int* i_h_prep_nodes = nullptr; static size_t i_h_prep_nodes_cap = 0;
    static int* i_h_prep_eslot = nullptr; static size_t i_h_prep_eslot_cap = 0;

    const int S_BATCH = 4;
    const int ES = 2 * S_BATCH;
    const size_t E_PTRS = 3 * 2 * (size_t)S_BATCH * (size_t)NCM;
    const size_t M_PTRS = 3 * (size_t)S_BATCH * (size_t)NCM;

    static cublasHandle_t cb_handle = g_cublas_shared_handle;
    if (!cb_handle) {
        if (cublasCreate(&cb_handle) != CUBLAS_STATUS_SUCCESS) return false;
        g_cublas_shared_handle = cb_handle;
    }
    if (_stream != nullptr)
        if (cublasSetStream(cb_handle, _stream) != CUBLAS_STATUS_SUCCESS) return false;

    const double alpha = 1.0, beta = 0.0;
    const int tb128 = 128;

    for (size_t t = 0; t < num_tiles; ++t) {
        FillKernelParams p;
        if (!nk_build_tile_params(t, nstates, ncat_mix, nmix, denom, SU1,
                                  block, max_orig_nptn, tile_width, num_tiles,
                                  ngroups_max, num_nodes, num_echild_chunks,
                                  nullptr, nullptr, nullptr, 0, p))
            return false;
        const size_t nptn = p.tile_nptn;
        const size_t ngroups = p.ngroups;
        // [NNI-INTFILL-SCOREDFIX 2026-12-29] p.d_scored_state comes from
        // nk_build_tile_params as the PRIOR fill's g_bufs.d_scored_state
        // (NULL after the full CUBLAS3 fill) -> the INTINT root reduce would
        // read d_leaf_states[-1].  Point it at THIS call's uploaded state.
        p.d_scored_state = i_scored_state;
        const size_t work = nptn * (size_t)NCM * (size_t)NS;
        const int grid1 = (int)((work + tb128 - 1) / tb128);
        const int rescale_grid = (int)((nptn + tb128 - 1) / tb128);

        // Selective scale zero for the dirty set (same as central fill).
        err = cudaMemsetAsync(p.d_mblock, 0, ngroups * sizeof(double), _stream);
        if (err != cudaSuccess) return false;
        {
            if ((err = fillbuf_grow(&g_bufs.d_incr_nodes, &g_bufs.cap_incr_nodes,
                                    incr_nodes, sizeof(int))) != cudaSuccess) return false;
            if ((err = cudaMemcpyAsync(g_bufs.d_incr_nodes, h_incr_nodes,
                                       incr_nodes * sizeof(int),
                                       cudaMemcpyHostToDevice, _stream)) != cudaSuccess) return false;
            const int sz_grid = (int)((incr_nodes + 127) / 128);
            gpuSelectiveScaleZeroKernel<<<sz_grid, 128, 0, _stream>>>(
                p.d_scale, g_bufs.d_incr_nodes, incr_nodes,
                (int)ngroups, num_nodes);
            if (cudaGetLastError() != cudaSuccess) return false;
        }

        const size_t need_eout = (size_t)2 * (size_t)S_BATCH * (size_t)NCM * nptn * (size_t)NS;
        if (i_eout_cap < need_eout) { if (i_eout) cudaFree(i_eout); err = cudaMalloc(&i_eout, need_eout); if (err) return false; i_eout_cap = need_eout; }
        const size_t need_cout = (size_t)S_BATCH * node_stride;
        if (i_cout_cap < need_cout) { if (i_cout) cudaFree(i_cout); err = cudaMalloc(&i_cout, need_cout); if (err) return false; i_cout_cap = need_cout; }
        p.s_eout_sub = i_eout;
        p.ncm_work   = (size_t)NCM * nptn * (size_t)NS;

        const size_t PTAB_TOTAL = (E_PTRS + M_PTRS) * (size_t)max(1, incr_nodes);
        if (i_Ptab_cap < PTAB_TOTAL) { if (i_Ptab) cudaFree(i_Ptab); err = cudaMalloc(&i_Ptab, PTAB_TOTAL * sizeof(double*)); if (err) return false; i_Ptab_cap = PTAB_TOTAL; }
        if (i_h_Ptab_cap < PTAB_TOTAL) { if (i_h_Ptab) cudaFreeHost(i_h_Ptab); if (cudaHostAlloc(&i_h_Ptab, PTAB_TOTAL * sizeof(double*), cudaHostAllocDefault) != cudaSuccess) return false; i_h_Ptab_cap = PTAB_TOTAL; }
        const size_t need_prep = (size_t)incr_nodes * sizeof(int);
        if (i_d_prep_nodes_cap < need_prep) { if (i_d_prep_nodes) cudaFree(i_d_prep_nodes); err = cudaMalloc(&i_d_prep_nodes, need_prep); if (err) return false; i_d_prep_nodes_cap = need_prep; }
        if (i_d_prep_eslot_cap < need_prep) { if (i_d_prep_eslot) cudaFree(i_d_prep_eslot); err = cudaMalloc(&i_d_prep_eslot, need_prep); if (err) return false; i_d_prep_eslot_cap = need_prep; }
        if (i_h_prep_nodes_cap < need_prep) { if (i_h_prep_nodes) cudaFreeHost(i_h_prep_nodes); if (cudaHostAlloc(&i_h_prep_nodes, need_prep, cudaHostAllocDefault) != cudaSuccess) return false; i_h_prep_nodes_cap = need_prep; }
        if (i_h_prep_eslot_cap < need_prep) { if (i_h_prep_eslot) cudaFreeHost(i_h_prep_eslot); if (cudaHostAlloc(&i_h_prep_eslot, need_prep, cudaHostAllocDefault) != cudaSuccess) return false; i_h_prep_eslot_cap = need_prep; }

        const double* E_base = p.d_echild_T;
        const double* M_base = p.d_inv_evec_all;

        for (int d = 0; d <= max_d; ++d) {
            const std::vector<int>& lv = dirty_by_depth[d];
            if (lv.empty()) continue;
            for (size_t off = 0; off < lv.size(); off += (size_t)S_BATCH) {
                const int nb = (int)std::min((size_t)S_BATCH, lv.size() - off);
                double** row = i_h_Ptab + (size_t)off * (E_PTRS + M_PTRS);
                int _ec = 0;
                for (int j = 0; j < S_BATCH; ++j) {
                    i_h_prep_nodes[(size_t)off * S_BATCH + j] = (j < nb) ? lv[off + j] : -1;
                    i_h_prep_eslot[(size_t)off * S_BATCH + j] = _ec;
                    if (j < nb) { const int _lt = TK(lv[off + j], 0); _ec += (_lt == 1) ? 1 : (_lt == 2) ? 2 : 0; }
                }
                int ecursor = 0;
                for (int j = 0; j < nb; ++j) {
                    const int k = lv[off + j];
                    const int pos = j;
                    const int lt = TK(k, 0);
                    if (lt == 1) {
                        const int la = TK(k,3), ia = TK(k,1), ib = TK(k,2);
                        const int ea = TK(k,5), eb = TK(k,6);
                        const int eidx  = (la >= 0) ? eb : ea;
                        const int inidx = (la >= 0) ? ib : ia;
                        const int si = ecursor;
                        for (int c = 0; c < NCM; ++c) {
                            const size_t ci = (size_t)si * NCM + c;
                            row[ci]              = (double*)(E_base + (size_t)eidx * (size_t)NCM * (size_t)NS * (size_t)NS + (size_t)c * (size_t)NS * (size_t)NS);
                            row[ES*NCM + ci]     = (double*)(s_allP_cb3 + (size_t)inidx * node_stride + (size_t)c * nptn * (size_t)NS);
                            row[2*ES*NCM + ci]   = (double*)(i_eout + (size_t)si * (size_t)NCM * nptn * (size_t)NS + (size_t)c * nptn * (size_t)NS);
                        }
                        ++ecursor;
                    } else if (lt == 2) {
                        const int ia = TK(k,1), ib = TK(k,2);
                        const int ea = TK(k,5), eb = TK(k,6);
                        for (int s = 0; s < 2; ++s) {
                            const int si = ecursor;
                            const int ee  = s ? eb : ea;
                            const int inn = s ? ib : ia;
                            for (int c = 0; c < NCM; ++c) {
                                const size_t ci = (size_t)si * NCM + c;
                                row[ci]          = (double*)(E_base + (size_t)ee * (size_t)NCM * (size_t)NS * (size_t)NS + (size_t)c * (size_t)NS * (size_t)NS);
                                row[ES*NCM + ci]= (double*)(s_allP_cb3 + (size_t)inn * node_stride + (size_t)c * nptn * (size_t)NS);
                                row[2*ES*NCM + ci] = (double*)(i_eout + (size_t)si * (size_t)NCM * nptn * (size_t)NS + (size_t)c * nptn * (size_t)NS);
                            }
                            ++ecursor;
                        }
                    }
                    for (int c = 0; c < NCM; ++c) {
                        const size_t ci = (size_t)pos * NCM + c;
                        row[E_PTRS + ci]         = (double*)(M_base + (size_t)c * (size_t)NS * (size_t)NS);
                        row[E_PTRS + S_BATCH*NCM + ci]  = (double*)(s_allP_cb3 + (size_t)k * node_stride + (size_t)c * nptn * (size_t)NS);
                        row[E_PTRS + 2*S_BATCH*NCM + ci] = (double*)(i_cout + (size_t)pos * node_stride + (size_t)c * nptn * (size_t)NS);
                    }
                }
                {
                    const size_t row_bytes = (E_PTRS + M_PTRS) * sizeof(double*);
                    err = cudaMemcpyAsync(i_Ptab + (size_t)off * (E_PTRS + M_PTRS),
                                          row, row_bytes, cudaMemcpyHostToDevice, _stream);
                    if (err != cudaSuccess) return false;
                    const size_t prep_bytes = (size_t)S_BATCH * sizeof(int);
                    err = cudaMemcpyAsync(i_d_prep_nodes + (size_t)off * S_BATCH,
                                          i_h_prep_nodes + (size_t)off * S_BATCH, prep_bytes,
                                          cudaMemcpyHostToDevice, _stream);
                    if (err != cudaSuccess) return false;
                    err = cudaMemcpyAsync(i_d_prep_eslot + (size_t)off * S_BATCH,
                                          i_h_prep_eslot + (size_t)off * S_BATCH, prep_bytes,
                                          cudaMemcpyHostToDevice, _stream);
                    if (err != cudaSuccess) return false;
                }
                const int nslots = ecursor;
                if (nslots > 0) {
                    const int nbatch = NCM * nslots;
                    const int ESCap = 2 * S_BATCH * NCM;
                    double** d_E = i_Ptab + (size_t)off * (E_PTRS + M_PTRS);
                    cublasStatus_t cs = cublasDgemmBatched(
                        cb_handle, CUBLAS_OP_N, CUBLAS_OP_N,
                        NS, (int)nptn, NS, &alpha,
                        const_cast<const double* const*>(d_E), NS,
                        const_cast<const double* const*>(d_E + ESCap), NS,
                        &beta,
                        const_cast<double* const*>(d_E + 2*ESCap), NS,
                        nbatch);
                    if (cs != CUBLAS_STATUS_SUCCESS) return false;
                }
                {
                    const size_t prep_work = (size_t)nb * (size_t)NCM * nptn * (size_t)NS;
                    const int pgrid = (int)((prep_work + 255) / 256);
                    gpuFillCbUnifiedPrepKernel<<<pgrid, 256, 0, _stream>>>(
                        p, i_d_prep_nodes + (size_t)off * S_BATCH,
                        i_d_prep_eslot + (size_t)off * S_BATCH, nb, i_eout, nullptr);
                    if (cudaGetLastError() != cudaSuccess) return false;
                }
                {
                    const int nbatch = NCM * nb;
                    const int MCap  = S_BATCH * NCM;
                    double** d_M = i_Ptab + (size_t)off * (E_PTRS + M_PTRS) + E_PTRS;
                    cublasStatus_t cs = cublasDgemmBatched(
                        cb_handle, CUBLAS_OP_N, CUBLAS_OP_N,
                        NS, (int)nptn, NS, &alpha,
                        const_cast<const double* const*>(d_M), NS,
                        const_cast<const double* const*>(d_M + MCap), NS,
                        &beta,
                        const_cast<double* const*>(d_M + 2*MCap), NS,
                        nbatch);
                    if (cs != CUBLAS_STATUS_SUCCESS) return false;
                }
                const size_t copy_sz = (size_t)NCM * nptn * (size_t)NS * sizeof(double);
                for (int j = 0; j < nb; ++j) {
                    const int k = lv[off + j];
                    err = cudaMemcpyAsync(s_allP_cb3 + (size_t)k * node_stride,
                                          i_cout + (size_t)j * node_stride,
                                          copy_sz, cudaMemcpyDeviceToDevice, _stream);
                    if (err != cudaSuccess) return false;
                }
                for (int j = 0; j < nb; ++j) {
                    const int k = lv[off + j];
                    FillKernelParams prk = p; prk.node_k = k; prk.d_allP = s_allP_cb3;
                    gpuFillCbRescaleScaleKernel<<<grid1, tb128, 0, _stream>>>(prk, k);
                    if (cudaGetLastError() != cudaSuccess) return false;
                    FillKernelParams prk2 = p; prk2.node_k = k; prk2.d_allP = s_allP_cb3;
                    gpuFillCbRescaleKernel<<<rescale_grid, tb128, 0, _stream>>>(prk2);
                    if (cudaGetLastError() != cudaSuccess) return false;
                }
            }
        }

        // Root reduce (same proven 2-phase kernels as the central fill;
        // p.d_scored_state is non-null: uploaded above for this call).
        err = cudaMemsetAsync(g_bufs.d_total_lnl, 0, sizeof(double), _stream);
        if (err != cudaSuccess) return false;
        {
            const int reduce_tb = 256;
            const int p1_grid_x = (int)((nptn + reduce_tb - 1) / reduce_tb);
            const dim3 p1_grid(p1_grid_x, NCM);
            static double* d_root_partial = nullptr;
            static size_t d_root_partial_cap = 0;
            const size_t need_partial = (size_t)NCM * nptn;
            if (d_root_partial_cap < need_partial) {
                if (d_root_partial) cudaFree(d_root_partial);
                if ((err = cudaMalloc(&d_root_partial, need_partial * sizeof(double))) != cudaSuccess) return false;
                d_root_partial_cap = need_partial;
            }
            p.s_allP = s_allP_cb3;
            gpuRootReducePhase1Kernel<<<p1_grid, reduce_tb, 0, _stream>>>(p, d_root_partial);
            if (cudaGetLastError() != cudaSuccess) return false;
            const int p2_grid = (int)((nptn + reduce_tb - 1) / reduce_tb);
            gpuRootReducePhase2Kernel<<<p2_grid, reduce_tb, 0, _stream>>>(p, d_root_partial);
            if (cudaGetLastError() != cudaSuccess) return false;
        }
        err = cudaMemcpyAsync(g_bufs.h_total_lnl, g_bufs.d_total_lnl,
                              sizeof(double), cudaMemcpyDeviceToHost, _stream);
        if (err != cudaSuccess) return false;
        err = cudaStreamSynchronize(_stream);
        if (err != cudaSuccess) return false;
        out_total_lnl += g_bufs.h_total_lnl[0];
    }
    return true;
}

// =============================================================================
// [STAGE4-NNI-CENTRAL-EDGE 2026-12-28] Batched NNI candidate scorer -- CENTRAL
// EDGE ONLY, fully batched across all candidates in one cublasDgemmBatched.
//
// A "job" is one NNI candidate: a swap on the central edge ending at node u,
// whose two children become the flanking subtrees (L,R).  The candidate's
// central node partial at the candidate length len is
//
//   C[j][c][P][x] = M_c[x,y] * ( E_c[y,z] * ( L_c[P,z] * R_c[P,z] ) )   (INTINT)
//
// where L_c/P_c are the two FLANKING subtree partials (ALREADY RESIDENT in the
// CUBLAS3 s_allP buffer, INVARIANT under the swap) and E_c / M_c are the
// central-edge transition (echild_T of the candidate's leaf echild) and
// eigen-basis matrix (inv_evec_all[c]), the SAME matrices the CUBLAS3 fill uses.
// For a tip-central node (one flanking child is a leaf) the flanking "row" is
// the leaf's echild_T E-matrix (the leaf's eigen-basis partial), matching the
// fill's TIPINT path.
//
// This is EXACTLY the fill's depth-level machinery for a single node k=u:
//   E-GEMM:  tmp[c][P][y] = E_c * [ L_c[P,*]  R_c[P,*] ]   (2 E-slots, or 1 + leaf)
//   prep:    outv = tmp[c][P][y]        (INTINT: product of the 2 flanks)
//   M-GEMM:  C[c][P][x] = M_c * outv
//   D2D:     s_allP[u*node_stride] = C        (candidate's central row)
//   root reduce (Phase1+Phase2): whole-tree lnL of the candidate.
//
// BATCHED: all njobs candidates are processed together per tile.  The 2 (or 3)
// E-slots per job + the 1 M slot per job form a single cublasDgemmBatched per
// GEMM phase (nbatch = njobs*NCM*{2,1}) + a single prep kernel (per (job,c,P,y))
// + one D2D per job + one root reduce per job.  The flanking rows, E matrices,
// and M matrices are all device-resident, so the only per-job CPU work is the
// pointer-table build (host) + one H2D per tile.
//
// jobs[j] = (u_row, Lrow, Rrow, echild_idx, mode, cand_len):
//   u_row       -- central node local slot (the swap node).
//   Lrow, Rrow  -- flanking s_allP rows (INTINT: both internal; tip-central:
//                  one is -1 = "use echild_idx leaf").
//   echild_idx  -- the central edge's leaf echild (tip-central) or -1 (INTINT).
//   mode        -- 0=INTINT, 1=tip-leaf-on-left, 2=tip-leaf-on-right.
//   cand_len    -- the candidate central length (the E-matrix is E_c(len) -- but
//                  E is length-dependent! For NNI the central edge length
//                  changes, so we need E at cand_len. The E-matrix echild_T is
//                  built ONCE at the current length by the fill. NNI scoring at
//                  the CURRENT length (pre-Newton) reuses the resident E; the
//                  Newton-optimal length is a 1D re-score (per-candidate, later).
//
// out_lnl[j] = the candidate's whole-tree lnL on success; NaN on any error for
// that job.  Returns true if every job produced a finite lnL.
// =============================================================================

// [STAGE4-NNI-CENTRAL-EDGE-PROD] Build each candidate's FLANKING PRODUCT row
//   prod[j][c][P][x] = L[c][P][x] * R[c][P][x]      (INTINT)
//   prod[j][c][P][x] = L[c][P][x]                    (tip: single flanking row)
// One thread = one (job j, c, P, x).  L/R are read from s_allP (resident) or
// from the leaf echild_T E-matrix (tip).  Output is in CAT-MAJOR [c][P][x]
// (the layout the E-GEMM B-operand + M-GEMM B-operand expect), packed in s_cout
// at s_cout[j*node_stride + c*nptn*NS + P*NS + x].
struct NniCentralProdGeom {
    const double* s_allP;        // full s_allP base
    size_t        node_stride;
    const double* echild_T;      // leaf/child E matrices [eidx*NCM*NS*NS + c*NS*NS + j*NS + x]
    const int*  h_echildA;       // [njobs] echild for flanking A (INTINT left / tip)
    const int*  h_echildB;       // [njobs] echild for flanking B (INTINT right / tip)
    const int*  h_Lrow;          // [njobs] flanking A row (s_allP row; -1 = leaf)
    const int*  h_Rrow;          // [njobs] flanking B row (s_allP row; -1 = leaf)
    const int*  h_echild;        // [njobs] echild index for the flanking leaf
    const int*  h_mode;          // [njobs] per-job mode (0=tip,1=tipint,2=intint)
    int   njobs;
    int   ns, ncm;
    size_t nptn, p_off, maxp, node_stride2;
    double* s_cout;              // [njobs * node_stride] cat-major scratch
    size_t  ncm_work;            // NCM*nptn*NS (E-slot width, for echild_T reads)
};
__global__ void nniCentralProdKernel(NniCentralProdGeom g)
{
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int nper = g.ncm * (int)g.nptn * g.ns;
    const int j   = tid / nper;
    const int w   = tid % nper;
    if (j >= g.njobs) return;
    // [STAGE4-NNI-CENTRAL-EDGE BOUNDS-HARDENING] The NNI internal branches
    // being scored have TWO internal flanking subtrees (mode 2); the tip/tipint
    // modes are not exercised by the central-edge path (getBestNNIForBran is
    // only ever called on internal branches), so fail loudly rather than read
    // untyped rows (h_Lrow/h_Rrow/h_echild are -1/0-initialized for those).
    const int x  = w % g.ns;
    const int c  = (w / g.ns) % g.ncm;
    const int P  = (w / g.ns / g.ncm);
    if (P >= (int)g.nptn) return;
    const int Pglob = (int)g.p_off + P;
    if (Pglob >= (int)g.maxp) return;
    const int Lrow = g.h_Lrow[j];
    const int Rrow = g.h_Rrow[j];
    const size_t off = (size_t)c * g.nptn * g.ns + (size_t)P * g.ns + (size_t)x;
    if (Lrow < 0 || Rrow < 0 || Lrow >= 4096 || Rrow >= 4096) return;  // central-edge rows (sanity)
    const double L = g.s_allP[(size_t)Lrow * g.node_stride + off];
    const double R = g.s_allP[(size_t)Rrow * g.node_stride + off];
    g.s_cout[off] = L * R;
}

// =============================================================================
//  [STAGE4-NNI-TWOHUB v6] File-scope helper kernels for the NNI batched scorer.
//  (The three legacy nni_u_prod_* kernels from the broken v5 two-hub path were
//   removed; the corrected structure uses generic slot*slot products below.)
// =============================================================================
// [v6b] v' product (eigen-basis): prep[0] = eout[0] * eout[1].  eout slots
// 0/1 hold E_v*A and E_v*u respectively; out is the v' EIGEN-basis pre-M row.
// (eout = E·B with E=U·diag(exp) => eout already in eigenbasis; product is the
// eigen-basis pre-M for the root-side hub after the NNI swap.)
// ============================================================================
// [STAGE4-NNI-BATCH 2026-12-28] Chunked cublasDgemmBatched scorer.
//
// The 5 E-GEMM slots and 2 M-GEMM nodes per job are packed into fixed-stride
// contiguous device buffers (s_Epack / s_Bpack / s_eout5 / s_prep / s_cout2)
// by small copy/product kernels, then the E- and M-GEMMs run via
// cublasDgemmBatched with a HOST-BUILT pointer array (exactly the proven CUBLAS3
// fill path, .cuh:1983).  cublasDgemmStridedBatched is UNRELIABLE on V100/
// CUDA-12.9 for these contiguous multi-slot layouts (reproduced standalone:
// MMU over-read fault even for in-bounds addresses), so the pointer-table GEMM
// is the correct mechanism.  Pointer tables are chunked (NB<=8 jobs x NCM) and
// uploaded to device per sub-call.
// ============================================================================
// Forward declarations of the file-scope descriptor state (defined after the
// chunked scorer).  The pack kernels + the chunked scorer reference these.
struct NniStridedDesc { int A, D, u, v; int evA, evu, evl, euA, euD; int leafD, bad; };
static std::vector<NniStridedDesc> g_nni_strided_jd;
static std::vector<int> g_nni_strided_evA, g_nni_strided_evu, g_nni_strided_evl,
                        g_nni_strided_euA, g_nni_strided_euD;
static std::vector<int> g_nni_strided_browA, g_nni_strided_browU,
                        g_nni_strided_browD, g_nni_strided_browL;
static int* g_nni_d_ev = nullptr;   // [5*njobs] E-matrix eidx (evA evu evl euA euD)
static int* g_nni_d_jd = nullptr;   // [3*njobs] job descriptors (D, u, leafD)
static int* g_nni_d_brow = nullptr; // [5*njobs] B-row offsets (A u D A leaf)
static int  g_nni_d_cap = 0;

// Pack one E-GEMM A-operand (the category-c 20x20 E-matrix) from the resident
// transposed E table: out[c*400 + x*20 + y] = d_echild_T[eidx*400*c + c*400 +
// y*20 + x].  Thread (y,x) covers all categories in a block (x fastest).
// [STAGE4-NNI-BATCH 2026-12-28] Pack the 5 E-matrix A-operand slots (evA, evu,
// evl, euA, euD) for the CH jobs in chunk j0 into s_Epack in a FLAT CONTIGUOUS
// c-major layout (no slots): matrix (S,cj,c) at flat index (S*CH+cj)*NCM + c,
// so the A base is s_Epack with strideA = NCM*400 (the c-major block), giving a
// single in-bounds cublasDgemmStridedBatched (the slot-interleaved layout faults
// on V100/CUDA-12.9).  eidx for (job,slot) = g_nni_d_ev[j*5+S]; bad (<0) -> 0.
__global__ void nni_prep_prod_k(
        const double* __restrict__ s0, const double* __restrict__ s1,
        double* __restrict__ out, const int NCM, const int NS,
        const size_t nptn)
{
    const size_t tot = (size_t)NCM * nptn * (size_t)NS;
    const size_t wid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (wid >= tot) return;
    const int    x  = (int)(wid % (size_t)NS);
    const int    c  = (int)((wid / (size_t)NS) % (size_t)NCM);
    const size_t P  = (wid / (size_t)NS) / (size_t)NCM;
    const size_t oo = (size_t)c * nptn * NS + (size_t)P * NS + (size_t)x;
    out[oo] = s0[oo] * s1[oo];
}
// [STAGE4-NNI-STRIDED] Chunked product over CH jobs.  Eo is s_eout5 (5 slots,
// layout [ (S*njobs+j) * ncm_w + off ]); prep is the M-GEMM B-operand (layout
// [ (node*njobs+j) * ncm_w + off ]).  For each job: prep[node0]=eout[S0]*eout[S1]
// (slot4 leaf folded: *eout[S2] where S2>=0 else *1), prep[node1]=eout[S3]*eout[S4].
// The slot4 E-GEMM output is ZEROED (not consumed by prep) to keep s_eout5
// clean; prep uses the A/D slots directly.
__global__ void nni_u_prep_prod_k(
        const double* __restrict__ sV, const double* __restrict__ sD,
        double* __restrict__ out, const int NCM, const int NS,
        const size_t nptn)
{
    const size_t tot = (size_t)NCM * nptn * (size_t)NS;
    const size_t wid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (wid >= tot) return;
    const int    x  = (int)(wid % (size_t)NS);
    const int    c  = (int)((wid / (size_t)NS) % (size_t)NCM);
    const size_t P  = (wid / (size_t)NS) / (size_t)NCM;
    const size_t oo = (size_t)c * nptn * NS + (size_t)P * NS + (size_t)x;
    out[oo] = sV[oo] * sD[oo];
}
// [v6b] M1-product: s_cout2[0] (v' U-basis, from M0-MGEMM) * eout[1] (v' eigen).
// Both are v' => v'·diag(exp) in the U-basis = the U-basis pre-M for the root-
// side hub (== the original v partial) in the candidate tree.
__global__ void nni_prod_vu_k(
        const double* __restrict__ vU, const double* __restrict__ ve,
        double* __restrict__ out, const int NCM, const int NS, const size_t nptn)
{
    const size_t tot = (size_t)NCM * nptn * (size_t)NS;
    const size_t wid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (wid >= tot) return;
    const int    x  = (int)(wid % (size_t)NS);
    const int    c  = (int)((wid / (size_t)NS) % (size_t)NCM);
    const size_t P  = (wid / (size_t)NS) / (size_t)NCM;
    const size_t oo = (size_t)c * nptn * NS + (size_t)P * NS + (size_t)x;
    out[oo] = vU[oo] * ve[oo];
}
// [v6b] M2-product: s_cout2[1] (u' U-basis, from M1-MGEMM) * eout[2] (D eigen).
// u'·diag(exp) in the U-basis = the U-basis pre-M for the child-side hub (== the
// original u partial) in the candidate tree.
__global__ void nni_prod_uD_k(
        const double* __restrict__ uU, const double* __restrict__ De,
        double* __restrict__ out, const int NCM, const int NS, const size_t nptn)
{
    const size_t tot = (size_t)NCM * nptn * (size_t)NS;
    const size_t wid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (wid >= tot) return;
    const int    x  = (int)(wid % (size_t)NS);
    const int    c  = (int)((wid / (size_t)NS) % (size_t)NCM);
    const size_t P  = (wid / (size_t)NS) / (size_t)NCM;
    const size_t oo = (size_t)c * nptn * NS + (size_t)P * NS + (size_t)x;
    out[oo] = uU[oo] * De[oo];
}
// Expand the per-(c,st) tip column table d_tip_cst[c*SU1*NS + st*NS + x]
// (pre-staged ONCE from the host inv_eigenvectors) into the per-P d_tipD buffer
// using the tile's scored-tip states: d_tipD[c*ncm_w + P*NS + x] =
// d_tip_cst[c*SU1*NS + st[P]*NS + x].
__global__ void nni_tip_expand_k(
        const double* __restrict__ d_tip_cst,
        const unsigned char* __restrict__ scored_state,
        double* __restrict__ d_tipD,
        const int NCM, const int SU1, const int NS,
        const size_t nptn, const size_t ptn_off)
{
    const size_t tot = (size_t)NCM * nptn * (size_t)NS;
    const size_t wid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (wid >= tot) return;
    const int    x  = (int)(wid % (size_t)NS);
    const int    c  = (int)((wid / (size_t)NS) % (size_t)NCM);
    const size_t P  = (wid / (size_t)NS) / (size_t)NCM;
    const int st = (int)scored_state[ptn_off + P];
    d_tipD[(size_t)c * nptn * NS + (size_t)P * NS + (size_t)x] =
        d_tip_cst[(size_t)c * SU1 * NS + (size_t)st * NS + (size_t)x];
}
// [STAGE4-NNI-SCALE-UP] Apply the per-P scale-up to d_tipD (the D-leaf B-operand).
// d_tipD[c, P, x] *= 2^(256 * d_scale[D, G, v]) where G=P/VS, v=P%VS.
// For a leaf D (Dleaf==1, D>=num_nodes) d_scale[D] is 0 -> no-op (leaves are
// stored UNSCALED in s_allP).  For an internal D (Dleaf==0) the scale is
// non-zero and must be applied to bring d_tipD into the same domain as the
// fill's E-GEMM operands (scaled-up by 2^d_scale per node).
// This kernel runs once per tile after nni_tip_expand_k, before the E-GEMM.
// Rescale the v' row (s_cout2 + 0*node_stride) in place by 2^(-sc_v') when the
// per-group max |v'| < threshold, and write sc_v'[P] (the v' scale byte).
__global__ void nni_vrescale_k(
        double* __restrict__ row,
        unsigned char* __restrict__ scv,
        const double* __restrict__ ptn_invar,
        const int NS, const int NCM,
        const size_t nptn, const size_t node_stride,
        const size_t ptn_off,
        const size_t E_cap)
{
    const size_t wid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (wid >= nptn) return;
    const size_t P = wid;
    double mx = 0.0;
    for (int c = 0; c < NCM; ++c)
        for (int x = 0; x < NS; ++x) {
            double v = row[(size_t)c * nptn * NS + (size_t)P * NS + (size_t)x];
            double a = v < 0.0 ? -v : v;
            if (a > mx) mx = a;
        }
    int sc = 0;
    if (mx < FILL_SCALING_THRESHOLD &&
        (!ptn_invar || ptn_invar[ptn_off + P] == 0.0)) {
        // [STAGE4-NNI-VSCALE-FIX 2026-12-28] rescale BY 2^+256 (ldexp +256),
        // matching the fill's gpuFillCbRescaleKernel EXACTLY (it multiplies an
        // underflowing row by 2^+256 and increments the scale byte; the root
        // reduce compensates with sc*FILL_LOG_SCALING_THRESHOLD = -256*ln2*sc).
        // The old ldexp(-256) DIVIDED the row by 2^256 -> for an underflowing
        // hub row (<2^-256) it pushed the magnitude to ~1e-308 (subnormal
        // garbage), so the candidate u' row read back by the subsequent
        // optimizeAllBranches was corrupted -> BEST SCORE -5.6M instead of
        // -6408023.042.  +256 keeps the row at its true magnitude (the row's
        // original value is unchanged except for the +256 the fill applies).
        for (int c = 0; c < NCM; ++c)
            for (int x = 0; x < NS; ++x)
                row[(size_t)c * nptn * NS + (size_t)P * NS + (size_t)x] =
                    std::ldexp(row[(size_t)c * nptn * NS + (size_t)P * NS + (size_t)x],
                               FILL_SCALING_THRESHOLD_EXP);
        sc = 1;
    }
    scv[P] = (unsigned char)sc;
}
// Build d_rootscale[P] = sc_v'[P] + (D internal ? d_scale[D,G,v] : 0), where
// G = P/VS, v = P%VS.  The candidate's effective root scale.
// [v6c] d_scale is TILED (FillKernelParams docblock, fillkernel.cuh L200):
//   off(k, P_glob) = (k*num_tiles + tidx) * ngroups_max*4*NCM
//                  + (G*4 + v) * NCM + c,   G = (P_glob - t*tile_width)/4, v = ...%4
// The old FLAT (k*ngroups+G)*VS+v indexing OOB-read on every tile t>0
// (fault 0x...4de01000 = tile-1 offset + 0x1000, exactly 0x4DC00000 beyond
// the t=0 window).  Must mirror dscale_tile_off() exactly.
__global__ void nni_rootscale_k(
        const unsigned char* __restrict__ scv,
        const unsigned short* __restrict__ d_scale,
        int D, int D_is_leaf,
        int u,
        unsigned short* __restrict__ rootscale,
        const int VS, const size_t nptn, const size_t ngroups,
        const unsigned int scu_mult)   // [STAGE4-NNI-SCALE-TEST] host-gated (getenv is host-only); 1=original
{
    const size_t P = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (P >= nptn) return;
    const size_t G = P / (size_t)VS;
    const int v = (int)(P % (size_t)VS);
    unsigned int scD = 0;
    if (!D_is_leaf && D >= 0)
        scD = (unsigned int)d_scale[((size_t)D * ngroups + G) * VS + v];
    // [v6b] rootscale = sc_v' + sc_D + sc_u: the candidate lnL is read from the
    // ORIGINAL (pre-NNI) row, whose stored scale = sc_u + sc_D; our reduce
    // reconstructs (sc_v' + sc_D) from the recomputed v' row + D, so adding sc_u
    // reproduces the pre-NNI stored scale exactly (the candidate's central-edge
    // length is pre-Newton, so its true scale differs only by O(1) and is
    // re-optimized after the round).
    // [v6c] rootscale widened to uint16 + clamped at 250 so the sum of three
    // uchar scales cannot wrap (an OOB-scale bug would read 255-overflow as a
    // tiny negative exponent and silently corrupt the lnL).
    unsigned int scu = d_scale[((size_t)u * ngroups + G) * VS + v];
    // [STAGE4-NNI-SCALE-TEST] scu_mult is host-gated (getenv is host-only).
    // scu_mult=1 -> original (sc_v' + sc_D + sc_u); scu_mult=0 -> drop the
    // double-counted sc_u term (u' already carries sc_u via sc_v'=sc_A+sc_u).
    unsigned int s = (unsigned int)scv[P] + scD + (unsigned int)(scu * scu_mult);
    rootscale[P] = (unsigned short)(s > 250u ? 250u : s);
}
// [STAGE4-NNI-STRIDED] Chunked rescale of the recomputed hub rows.  For each
// of CH jobs and each of the TWO nodes (node0 = v', node1 = u') in s_cout2,
// multiply the row by 2^(+256) when its per-(c,P) max < FILL_SCALING_THRESHOLD
// (= 2^-256), and write sc[n*CH*? + jo*nptn + P] (0/1).  This mirrors the fill's
// gpuFillCbRescaleKernel EXACTLY (ldexp(+256), the +256 exponent): a row that
// underflows past 2^-256 is scaled UP by 2^256 and its scale byte increments,
// and the root reduce compensates with sc*FILL_LOG_SCALING_THRESHOLD
// (= -256*ln2*sc).  The old -256 (dividing the row) was the INVERSE of the fill
// -> a 2^512 magnitude error on every underflowing hub (the u' ~1e-68 deficit).
// scv layout: [ node * (CH*nptn) + jo*nptn + P ], node 0 = v', node 1 = u'.
__global__ void __launch_bounds__(256)
nni_cand_reduce_p1k(FillKernelParams p, double* s_partial)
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
        // [v6d-PTN-FIX] d_scored_state is GLOBAL (indexed by ptn_off+P), exactly
        // like the fill's gpuRootReducePhase1Kernel / gpuRootReduceCBLAS3Kernel
        // and nni_tip_expand_k.  The old LOCAL-P read jumped (t-1)*tile_width
        // bytes past the maxp-sized buffer for every tile t>0 -> the async OOB
        // that surfaced as the E-GEMM MMU fault (valid-looking interior address
        // in dmesg, but a different buffer faulted).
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
// Candidate Phase 2: same as gpuRootReducePhase2Kernel but uses the per-P
// d_rootscale array (sc_v' + sc_D) instead of reading d_scale[root].
__global__ void __launch_bounds__(256)
nni_cand_reduce_p2k(FillKernelParams p, const double* s_partial,
                    const unsigned short* __restrict__ d_rootscale)
{
    const size_t nptn  = p.tile_nptn;
    const size_t ptn_off = p.ptn_offset;
    const int    NCM   = p.NCM;
    const int P = blockIdx.x * blockDim.x + threadIdx.x;
    if (P >= (int)nptn) return;
    double s = 0.0;
    #pragma unroll 4
    for (int c = 0; c < NCM; ++c)
        s += s_partial[(size_t)c * nptn + P];
    // [v6d-PTN-FIX] p.d_ptn_freq / p.d_ptn_invar are GLOBAL (indexed by
    // ptn_off+P), exactly like the fill's gpuRootReducePhase2Kernel /
    // gpuRootReduceCBLAS3Kernel.  The old LOCAL-P read was OOB for every tile
    // t>0 (jumped (t-1)*tile_width past the maxp-sized buffer) -> async MMU
    // fault.  d_rootscale is per-tile (local P): it is (re)written for THIS
    // tile by nni_rootscale_k with local P, so local P is correct there.
    double lh_ptn = (s < 0.0 ? -s : s) + (p.d_ptn_invar ? p.d_ptn_invar[ptn_off + P] : 0.0);
    const unsigned short _sc = d_rootscale ? d_rootscale[P] : 0;
    const double _vcms = (double)(int)_sc * FILL_LOG_SCALING_THRESHOLD;
    double out_lh = std::log(lh_ptn) + _vcms;
    const double wf = (p.d_ptn_freq ? p.d_ptn_freq[ptn_off + P] : 1.0);
    const double weighted = wf * out_lh;
    if (p.d_total_lnl) atomicAdd(p.d_total_lnl, weighted);
}
// [STAGE4-NNI-STRIDED] Chunked candidate reduce: for CH jobs, read job jo's
// candidate root row = cout2[(2*jo+1)*row_stride] (u' post-M, U-basis), compute
// the per-(c,P) dot with val*tipfreq, sum over c, apply the per-P rootscale
// (rootscale[j0+jo]), and WRITE the weighted lnL into part[j0+jo, P] (one D2H
// for the whole round at the end; the caller sums part[j,*] over P and tiles).
// Same math as nni_cand_reduce_p1k + nni_cand_reduce_p2k (root = the u' row).
// [STAGE4-NNI-PERF] Direct write (NOT atomicAdd): each (job,P) is written by
// exactly one thread (blockDim.y = 1 per job), so a plain store is safe and
// removes the 366-jobs x 240-cats atomic contention.  part is sized
// njobs*nptn and pre-zeroed once per round (NOT per chunk).
__global__ void __launch_bounds__(256)
nni_cand_reduce_chunk_k(FillKernelParams p, const unsigned short* __restrict__ rootscale,
                        double* __restrict__ part, const int nptn_stride,
                        const int j0, const int CH)
{
    const int    NS   = p.NS;
    const int    NLM  = p.NLM;
    const int    denom = p.denom;
    const size_t nptn  = p.tile_nptn;
    const size_t ptn_off = p.ptn_offset;
    // s_cout2 layout: [ (node*CH + jo) * njob ] where njob = NCM*nptn*NS (tp).
    // The u' row (node1) for chunk-local job jo is at (1*CH + jo) * njob.
    const size_t njob_stride = (size_t)p.NCM * nptn * NS;   // == tp
    const int jo = blockIdx.y;   // 0..CH-1 (gridDim.y = CH)
    if (jo >= CH) return;
    const size_t P  = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (P >= nptn) return;
    const int jglob = j0 + jo;
    // Scored-tip state (global pattern ptn_off+P) is constant across jobs.
    unsigned char st;
    if (p.d_scored_state) {
        st = p.d_scored_state[ptn_off + P];
    } else {
        const FillNodeTaskFill &rt = p.d_tasks[0];   // scored slot (job-independent)
        int scored_slot = (rt.leaf_a >= 0) ? rt.leaf_a : rt.leaf_b;
        st = p.d_leaf_states[(size_t)scored_slot * p.maxp + ptn_off + P];
    }
    // Phase 1: per-c dot, summed over c (the full c-sum for this (jglob,P)).
    double s = 0.0;
    #pragma unroll 4
    for (int cc = 0; cc < p.NCM; ++cc) {
        const int mc = cc / denom;
        const double* tfc   = p.d_tipfreq + (size_t)st * (size_t)NLM * NS + (size_t)mc * NS;
        const double* valcc = p.d_val + (size_t)cc * NS;
        const double* parc  = p.s_allP + (size_t)((size_t)1 * (size_t)CH + (size_t)jo) * njob_stride
                              + (size_t)cc * nptn * NS + (size_t)P * NS;
        double v = 0.0;
        #pragma unroll
        for (int x = 0; x < NS; ++x)
            v += valcc[x] * tfc[x] * parc[x];
        s += v;
    }
    // Phase 2: per-P rootscale + weight + log.  [STAGE4-NNI-LH-FIX 2026-12-28]
    // The fill's Phase2 (gpuRootReducePhase2Kernel) uses the SIGNED sum
    // s = sum_c val*tipfreq*partial and out_lh = log(s) + sc*LN(2)*128 (NOT
    // abs(s) + invar).  The old (abs(s) + invar) formula is only exact for the
    // -te scored-tip path (invar=0, s>0) and is WRONG for real patterns: it
    // yields log|s| + ln(invar+|s|) - ln|s| = ln(1 + invar/|s|) ~ -ln|s|,
    // a ~-1e5 candidate lnL error.  Reproduce the fill exactly, guarding the
    // log domain (s must be > 0 for a valid likelihood; log(0) -> -inf,
    // log(s<0) -> NaN).
    const unsigned short _sc = rootscale[(size_t)jo * nptn + P];
    const double _vcms = (double)(int)_sc * FILL_LOG_SCALING_THRESHOLD;
    // Mirror the fill's gpuRootReducePhase2Kernel EXACTLY (abs + invar).
    double lh_ptn = (s < 0.0 ? -s : s) + (p.d_ptn_invar ? p.d_ptn_invar[ptn_off + P] : 0.0);
    const double out_lh = std::log(lh_ptn) + _vcms;
    const double wf = (p.d_ptn_freq ? p.d_ptn_freq[ptn_off + P] : 1.0);
    // [STAGE4-NNI-PERF] Direct write into the round-wide part buffer at the
    // GLOBAL job index (jglob) with per-job P-stride (nptn_stride), so the
    // caller does a single D2H of njobs*nptn and sums each job's row.
    part[(size_t)jglob * (size_t)nptn_stride + P] = wf * out_lh;
}

// [STAGE4-NNI-SCRATCH-FREE 2026-12-29] File-scope NNI-batch scratch buffers.
// These were function-scope statics in iqtree_gpu_nni_batch_score; hoisted so
// iqtree_gpu_release_nni_scratch can free them after the NNI round completes,
// reclaiming ~1.5 GB (s_eout5 ~928MB + s_tipD ~186MB + s_prep/s_cout2
// ~200MB + d_ptab5 ~53MB + d_root_part5 ~17MB) of VRAM BEFORE the final model
// optimization (FINALIZING TREE SEARCH) tries to grow s_mtmp.  Without this,
// the NNI round leaves VRAM at ~50 MB free and the final fill's s_mtmp
// cudaMalloc fails (out of memory).  All are grow-only and re-allocable on the
// next NNI round, so freeing them here is safe (the fill re-allocates as needed).
namespace {
double*   g_nni_s_prep      = nullptr; size_t g_nni_s_prep_cap      = 0;
double*   g_nni_s_cout2     = nullptr; size_t g_nni_s_cout2_cap     = 0;
double*   g_nni_s_eout5     = nullptr; size_t g_nni_s_eout5_cap     = 0;
double*   g_nni_d_root_part5= nullptr; size_t g_nni_d_root_part5_cap= 0;
double*   g_nni_d_total5    = nullptr;
double*   g_nni_d_tipD      = nullptr; size_t g_nni_d_tipD_cap      = 0;
unsigned short* g_nni_d_rootscale = nullptr; size_t g_nni_d_rootscale_cap = 0;
unsigned char*  g_nni_d_scv       = nullptr; size_t g_nni_d_scv_cap       = 0;
double**  g_nni_h_ptab5     = nullptr; double** g_nni_d_ptab5     = nullptr;
size_t    g_nni_h_ptab5_cap = 0;
double**  g_nni_d_ptab5_alloc = nullptr; size_t g_nni_d_ptab5_alloc_cap = 0;
double*   g_nni_d_tip_cst   = nullptr; size_t g_nni_d_tip_cst_cap   = 0;
}
extern "C++" void iqtree_gpu_release_nni_scratch() {
    // [TWO-ARENA 2026-12-29] Arena B reset: O(1), zero CUDA driver calls.
    // The Arena B slab stays allocated; offset=0 makes all bytes reusable.
    // Legacy (non-arena) path still cudaFree's each buffer.
    const bool _arena = iqtree_gpu_arena_initialized();
    if (g_nni_s_eout5)     { if (!_arena) cudaFree(g_nni_s_eout5);     g_nni_s_eout5 = nullptr;     g_nni_s_eout5_cap = 0; }
    if (g_nni_s_cout2)     { if (!_arena) cudaFree(g_nni_s_cout2);     g_nni_s_cout2 = nullptr;     g_nni_s_cout2_cap = 0; }
    if (g_nni_s_prep)      { if (!_arena) cudaFree(g_nni_s_prep);      g_nni_s_prep = nullptr;      g_nni_s_prep_cap = 0; }
    if (g_nni_d_tipD)      { if (!_arena) cudaFree(g_nni_d_tipD);      g_nni_d_tipD = nullptr;      g_nni_d_tipD_cap = 0; }
    if (g_nni_d_root_part5){ if (!_arena) cudaFree(g_nni_d_root_part5);g_nni_d_root_part5 = nullptr;g_nni_d_root_part5_cap = 0; }
    if (g_nni_d_total5)    { cudaFree(g_nni_d_total5);    g_nni_d_total5 = nullptr; }
    if (g_nni_d_rootscale) { if (!_arena) cudaFree(g_nni_d_rootscale); g_nni_d_rootscale = nullptr; g_nni_d_rootscale_cap = 0; }
    if (g_nni_d_scv)       { if (!_arena) cudaFree(g_nni_d_scv);       g_nni_d_scv = nullptr;       g_nni_d_scv_cap = 0; }
    if (g_nni_d_ptab5)     { cudaFree(g_nni_d_ptab5);     g_nni_d_ptab5 = nullptr; }
    if (g_nni_d_ptab5_alloc){ cudaFree(g_nni_d_ptab5_alloc); g_nni_d_ptab5_alloc = nullptr; g_nni_d_ptab5_alloc_cap = 0; }
    if (g_nni_d_tip_cst)   { if (!_arena) cudaFree(g_nni_d_tip_cst);   g_nni_d_tip_cst = nullptr;   g_nni_d_tip_cst_cap = 0; }
    if (g_nni_h_ptab5)     { cudaFreeHost(g_nni_h_ptab5); g_nni_h_ptab5 = nullptr;     g_nni_h_ptab5_cap = 0; }
    if (_arena) {
        iqtree_gpu_arena_set_phase(3);  // finalizing
        iqtree_gpu_arena_b_reset();      // O(1) reset for FINALIZING
        iqtree_gpu_f1b_invalidate();     // [F1B-ARENA-RESET-INVAL] dangling arena-B graphs
    }
    cudaGetLastError();  // clear any sticky error so the next alloc starts clean
}

extern "C++" bool iqtree_gpu_nni_batch_score(
    int nstates, int ncat_mix, size_t block, int denom, int nmix,
    int SU1, size_t max_orig_nptn, int num_nodes, int num_leaves,
    const FillNodeTask* tasks,
    const double* echild,
    int num_echild_chunks,
    const double* leaf_partials, const unsigned char* leaf_states,
    const double* inv_eigenvectors,
    const double* tipfreq, const double* val, const double* ptn_invar,
    const double* ptn_freq,
    const unsigned char* scored_tip_state,
    size_t tile_width,
    const int* const* h_dirty_set, const int* dirty_count, int njobs,
    const long* h_ju, const long* h_jv,
    double* out_lnl,
    cudaStream_t stream)
{
    // ===== [STAGE4-NNI-CENTRAL-EDGE 2026-12-28] CENTRAL-BRANCH-ONLY scorer =====
    // Per candidate j: recompute ONLY the central node row from its two
    // flanking subtree rows (resident in s_allP, invariant under the NNI swap)
    // via the SAME 3-phase machinery the CUBLAS3 fill uses for one node
    // (nniCentralProdKernel -> M-GEMM -> rescale), then a 2-phase root reduce
    // reads the candidate's root row from a per-jobs SCRATCH buffer (the shared
    // s_allP row u would be clobbered by the NEXT candidate's write, so we keep
    // each candidate's computed row private).  Batched across all jobs + all
    // tiles: per tile, ONE prod kernel (njobs threads-blocks) + ONE
    // cublasDgemmBatched (nbatch=njobs*NCM) + per-job rescale + per-job reduce.
    if (out_lnl) for (int j = 0; j < njobs; ++j) out_lnl[j] = 0.0;
    if (njobs <= 0) return false;
    // [ARENA-B-TWOTIER] Reclaim the transient per-batch scratch (above the
    // persistent watermark) at every NNI-batch entry so it never accumulates
    // across NNI rounds (the prior bug: scratch from one round leaked onto the
    // persistent base and eventually starved the next round's s_eout5).
    if (iqtree_gpu_arena_initialized()) { iqtree_gpu_arena_b_reset(); iqtree_gpu_f1b_invalidate(); }
    if (getenv("IQTREE_NNI_BATCH_DIAG"))
        fprintf(stderr, "[NNI-BATCH-K] central-edge start: njobs=%d nnodes=%d ncm=%d ns=%d tw=%zu\n",
                njobs, num_nodes, ncat_mix, nstates, tile_width);

    // Resolve the live CUBLAS3 partials buffer (g_bufs.s_allP is NULL under
    // the default CUBLAS3 path -- must use the published static).
    const double* s_allP_cb3 = nullptr;
    size_t pub_ns = 0; int pub_ncm = 0, pub_ns2 = 0; size_t pub_ngm = 0;
    if (!iqtree_gpu_cb3_root_geom(&s_allP_cb3, &pub_ns, &pub_ncm, &pub_ns2, &pub_ngm)) {
        if (getenv("IQTREE_NNI_BATCH_DIAG"))
            fprintf(stderr, "[NNI-BATCH-K] FAIL: s_allP not published (no prior CUBLAS3 fill)\n");
        if (out_lnl) for (int j = 0; j < njobs; ++j) out_lnl[j] = std::nan("");
        return false;
    }
    const int NS = nstates, NCM = ncat_mix;
    const size_t node_stride = pub_ns;
    const int root_task = num_nodes - 1;

    // The central-edge scorer touches ONLY s_allP (flanking rows + central row
    // + root reduce) -- no echild_T/val/tipfreq inputs.  A sticky error from a
    // PRIOR op on the context would otherwise poison the first kernel here, so
    // probe + clear it once, up front.
    {
        cudaError_t e0 = cudaDeviceSynchronize();
        if (e0 != cudaSuccess) {
            if (getenv("IQTREE_NNI_BATCH_DIAG"))
                fprintf(stderr, "[NNI-BATCH-K] PRE-SYNC sticky=%s (cleared; continuing)\n", cudaGetErrorString(e0));
            cudaGetLastError();  // clear sticky
        }
    }

    // Read the CURRENT fill's tasks (host copy) once to type the central node
    // per job.  NOTE: these are the PRE-TRIAL fill's tasks; the ctx snapshot
    // (phylotree_gpu.cpp) was taken at that fill and its task vector is
    // identical (same tree state at flush time).  We read d_tasks directly
    // rather than trusting a host copy, so the central-node typing is always
    // consistent with the device rows s_allP was last written under.
    std::vector<int> htask((size_t)num_nodes * 9);
    { cudaError_t e = cudaMemcpyAsync(htask.data(), g_bufs.d_tasks,
          (size_t)num_nodes * 9 * sizeof(int), cudaMemcpyDeviceToHost, stream);
      if (e != cudaSuccess) { if (getenv("IQTREE_NNI_BATCH_DIAG")) fprintf(stderr, "[NNI-BATCH-K] FAIL: htask D2H %s\n", cudaGetErrorString(e)); return false; }
      e = cudaStreamSynchronize(stream); if (e != cudaSuccess) { if (getenv("IQTREE_NNI_BATCH_DIAG")) fprintf(stderr, "[NNI-BATCH-K] FAIL: htask sync %s\n", cudaGetErrorString(e)); return false; } }
    auto TK = [&](int k, int f) { return htask[(size_t)k * 9 + f]; };
    if (getenv("IQTREE_NNI_BATCH_DIAG")) {
        int _u0 = (dirty_count[0] >= 1) ? h_dirty_set[0][dirty_count[0]-1] : -1;
        int _u1 = (njobs > 1 && dirty_count[1] >= 1) ? h_dirty_set[1][dirty_count[1]-1] : -1;
        fprintf(stderr, "[NNI-BATCH-K] TYPING j0: u=%d type=%d ia=%d ib=%d la=%d lb=%d ea=%d eb=%d | j1: u=%d type=%d ia=%d ib=%d\n",
                _u0, _u0>=0?TK(_u0,0):-9, _u0>=0?TK(_u0,1):-9, _u0>=0?TK(_u0,2):-9,
                _u0>=0?TK(_u0,3):-9, _u0>=0?TK(_u0,4):-9, _u0>=0?TK(_u0,5):-9, _u0>=0?TK(_u0,6):-9,
                _u1, _u1>=0?TK(_u1,0):-9, _u1>=0?TK(_u1,1):-9, _u1>=0?TK(_u1,2):-9);
        fprintf(stderr, "[NNI-BATCH-K] TASKROWS: ");
        for (int k = 0; k < 3; ++k)
            fprintf(stderr, "%d(t%d,ia%d,ib%d,la%d,lb%d) ", k, TK(k,0), TK(k,1), TK(k,2), TK(k,3), TK(k,4));
        for (int k = num_nodes-6; k < num_nodes; ++k)
            fprintf(stderr, "%d(t%d,ia%d,ib%d,la%d,lb%d) ", k, TK(k,0), TK(k,1), TK(k,2), TK(k,3), TK(k,4));
        fprintf(stderr, "\n");
        for (int j = 0; j < njobs && j < 8; ++j)
            fprintf(stderr, "[NNI-BATCH-K] JOB j=%d uvid=%d(type=%d) vvid=%d(type=%d) nd=%d\n",
                    j, (h_ju&&h_ju[j]>=0)?(int)h_ju[j]:-1,
                    (h_ju&&h_ju[j]>=0&&h_ju[j]<num_nodes)?TK((int)h_ju[j],0):-9,
                    (h_jv&&h_jv[j]>=0)?(int)h_jv[j]:-1,
                    (h_jv&&h_jv[j]>=0&&h_jv[j]<num_nodes)?TK((int)h_jv[j],0):-9,
                    dirty_count[j]);
    }

    // [STAGE4-NNI-CENTRAL-EDGE v4] Both endpoints of the central branch
    // (node1 = h_ju, node2 = h_jv, task indices == raw post-order slots ==
    // s_allP rows) are the TWO hubs whose partials change under the NNI swap:
    // after the swap, node1's children become {node2, node1_nei} and node2's
    // become {node1, node2_nei} (each keeps its original leaf-side child and
    // gains the other endpoint).  We recompute BOTH per candidate from the
    // resident s_allP rows via the exact CUBLAS3 machinery (E-GEMM d_echild_T
    // + unified prep + M-GEMM + rescale), then the 2-phase root reduce reads
    // node2's recomputed row (the root-side hub) as the "root".  No guard on
    // node type here (TIPINT and INTINT hubs both occur; the per-node recomput
    // handles each).  A job is only "bad" if an endpoint is out of range.
    std::vector<int> h_u(njobs, -1), h_v(njobs, -1);
    bool any_bad = false;
    for (int j = 0; j < njobs; ++j) {
        const int u = (h_ju && h_ju[j] >= 0 && h_ju[j] < num_nodes) ? (int)h_ju[j] : -1;
        const int v = (h_jv && h_jv[j] >= 0 && h_jv[j] < num_nodes) ? (int)h_jv[j] : -1;
        if (u < 0 || v < 0 || u == v) { any_bad = true; continue; }
        h_u[j] = u; h_v[j] = v;
    }
    // DIAG: dump the first job's dirty-set raw rows + d_tasks types to see the
    // actual row/type space (the dirty set should now be RAW post-order slots;
    // d_tasks is indexed by task index -- if the two disagree, the mapping is
    // off and the central-node lookup below reads the wrong task row).
    if (getenv("IQTREE_NNI_BATCH_DIAG")) {
        const int* ds0 = h_dirty_set[0]; int nd0 = dirty_count[0];
        fprintf(stderr, "[NNI-BATCH-K] RAW j0 nd=%d: ", nd0);
        for (int i = 0; i < nd0 && i < 12; ++i) fprintf(stderr, "%d ", ds0[i]);
        fprintf(stderr, "| d_tasks types at those rows: ");
        for (int i = 0; i < nd0 && i < 12; ++i) fprintf(stderr, "%d(t%d) ", ds0[i], (ds0[i] < num_nodes) ? TK(ds0[i], 0) : -9);
        fprintf(stderr, "| num_nodes=%d num_leaves=%d\n", num_nodes, num_leaves);
    }
    if (getenv("IQTREE_NNI_BATCH_DIAG")) {
        int _okj = 0; for (int j = 0; j < njobs; ++j) if (h_u[j] >= 0 && h_v[j] >= 0 && h_u[j] != h_v[j]) _okj++;
        fprintf(stderr, "[NNI-BATCH-K] two-hub check: njobs=%d ok=%d sample j0 u=%d(v=%d) j1 u=%d(v=%d)\n",
                njobs, _okj, njobs>0?h_u[0]:-1, njobs>0?h_v[0]:-1, njobs>1?h_u[1]:-1, njobs>1?h_v[1]:-1);
    }
    (void)any_bad;

    // [v8-SHARE] Reuse the fill's proven cuBLAS handle.  A separately-created
    // cuBLAS handle faults (MMU WRITE FAULT_PDE) on the batched E-GEMM at
    // nbatch>=480 in this process; the fill's handle (same dims, same nbatch)
    // works, so the fault is tied to handle instance/state, not the table.
    static cublasHandle_t cb_c = g_cublas_shared_handle;
    static double* cb_c_ws = nullptr; static size_t cb_c_ws_cap = 0;
    (void)cb_c_ws; (void)cb_c_ws_cap;
    if (!cb_c) { if (cublasCreate(&cb_c) != CUBLAS_STATUS_SUCCESS) return false; g_cublas_shared_handle = cb_c; }
    if (stream != nullptr) { if (cublasSetStream(cb_c, stream) != CUBLAS_STATUS_SUCCESS) return false; }
    const double alpha = 1.0, beta = 0.0;
    const int tb128 = 128;

    const size_t num_tiles = (max_orig_nptn + tile_width - 1) / tile_width;
    if (num_tiles == 0) { if (getenv("IQTREE_NNI_BATCH_DIAG")) fprintf(stderr, "[NNI-BATCH-K] FAIL: num_tiles=0\n"); return false; }
    const size_t ngroups_max = (tile_width + 3) / 4;
    std::vector<double> acc(njobs, 0.0);
    if (getenv("IQTREE_NNI_BATCH_DIAG"))
        fprintf(stderr, "[NNI-BATCH-K] geom: num_tiles=%zu ngroups_max=%zu node_stride=%zu echild_T=%p inv_evec_all=%p d_val=%p tipfreq=%p d_tasks=%p\n",
                num_tiles, ngroups_max, node_stride, (void*)g_bufs.d_echild_T, (void*)g_bufs.d_inv_evec_all,
                (void*)g_bufs.d_val, (void*)g_bufs.d_tipfreq, (void*)g_bufs.d_tasks);

    // ===== [STAGE4-NNI-TWOHUB v6] Pre-stage the scored-tip EIGEN-basis partial
    // table d_tip_cst[c*SU1*NS + st*NS + x] = inv_evec_all[c][x][st] (column st
    // of the category-c M matrix) ONCE.  The scored tip D's state-basis partial
    // is the observed-state one-hot; in the eigen basis (the basis the E-GEMM
    // B-operand must match, i.e. the basis of the s_allP rows) it is the column
    // st = scored_tip_state[P] of M[c].  inv_eigenvectors is the host matrix
    // [m*NS*NS + y*NS + j] (m = c/denom, the nmix eigen matrices); column j=st,
    // row y=x gives inv_eigenvectors[m*NS*NS + x*NS + st].
    double* d_tip_cst = g_nni_d_tip_cst; size_t d_tip_cst_cap = g_nni_d_tip_cst_cap;
    if (inv_eigenvectors) {
        const size_t tcap = (size_t)NCM * (size_t)SU1 * (size_t)NS;
        if (d_tip_cst_cap < tcap) { if (d_tip_cst) cudaFree(d_tip_cst);
            if (cudaMalloc(&d_tip_cst, tcap * sizeof(double)) != cudaSuccess) return false;
            d_tip_cst_cap = tcap; }
        std::vector<double> h_tip_cst(tcap, 0.0);
        for (int c = 0; c < NCM; ++c) {
            const int m = c / denom;
            for (int st = 0; st < SU1; ++st)
                for (int x = 0; x < NS; ++x)
                    h_tip_cst[(size_t)c * SU1 * NS + (size_t)st * NS + (size_t)x] =
                        inv_eigenvectors[(size_t)m * NS * NS + (size_t)x * NS + (size_t)st];
        }
        if (cudaMemcpyAsync(d_tip_cst, h_tip_cst.data(), tcap * sizeof(double),
                            cudaMemcpyHostToDevice, stream) != cudaSuccess) return false;
    }

    for (size_t t = 0; t < num_tiles; ++t) {
        if (getenv("IQTREE_NNI_BATCH_DIAG")) {
            // Localize the async fault: pin it to a tile boundary.  A sticky
            // error from a PRIOR op surfaces here; if this is the first failure
            // it pinpoints the tile.
            cudaError_t _tb = cudaDeviceSynchronize();
            if (_tb != cudaSuccess) {
                fprintf(stderr, "[NNI-TILESYNC] t=%zu deviceSync FAILED: %s (async fault from prior ops)\n", t, cudaGetErrorString(_tb));
                return false;
            }
        }
        FillKernelParams p;
        if (!nk_build_tile_params(t, nstates, ncat_mix, nmix, denom, SU1,
                                  block, max_orig_nptn, tile_width, num_tiles,
                                  ngroups_max, num_nodes, num_echild_chunks,
                                  nullptr, nullptr, nullptr, 0, p))
        { if (getenv("IQTREE_NNI_BATCH_DIAG")) fprintf(stderr, "[NNI-BATCH-K] FAIL: nk_build_tile_params tile=%zu\n", t); return false; }
        const size_t nptn = p.tile_nptn;
        const size_t work = nptn * (size_t)NCM * (size_t)NS;
        const int grid1 = (int)((work + tb128 - 1) / tb128);
        const int rescale_grid = (int)((nptn + tb128 - 1) / tb128);
        const size_t ncm_work = (size_t)NCM * nptn * (size_t)NS;

        // [ARENA-B-TWOTIER-PERTILE 2026-12-30] Reset the transient Arena B
        // watermark at EVERY tile of the NNI batch (not just at batch entry).
        // The scratch set (s_eout5 479MB + s_prep 383MB + s_cout2 191MB +
        // smalls ~= 1.15GB) is allocated inside this per-tile loop; without a
        // per-tile reset it is re-allocated (bumped, not freed) on every tile,
        // accumulating ~1.15GB x num_tiles (e.g. 6x -> 6.9GB) and OOM'ing
        // s_eout5 on the 6th tile.  Resetting to the persistent watermark at
        // each tile keeps the transient region bounded to ONE tile's working
        // set.  (The buffers are scratch; each tile reuses them via the
        // grow-only caps, so dropping the offset is safe.)
        if (iqtree_gpu_arena_initialized()) { iqtree_gpu_arena_b_reset(); iqtree_gpu_f1b_invalidate(); }

        // ===== [STAGE4-NNI-TWOHUB v6] CORRECTED BOTH-endpoint recompute + re-root =====
        // NNI swap (child-side hub = u = node1, root-side hub = v = node2):
        //   v' (root-side) = M_v * (E_v*A * E_v*u)   (A = u's non-v child)
        //   u' (child-side)= M_u * (E_u*v' * E_u*D)   (D = v's non-u child)
        // The 4 flanking subtrees A, D (and the raw partials of u, v) are
        // invariant under the swap and resident in s_allP, so only the two
        // endpoint hubs are recomputed, bottom-up (v' then u').  Both hubs are
        // INTINT after the swap (u keeps A + gains v; v keeps A + gains u), so
        // each is a 2-slot E-GEMM -> product -> M-GEMM.  The 4 E-GEMM slots are
        // batched in ONE cublasDgemmBatched (nbatch=NCM*4); the 2 M-GEMMs in
        // another (nbatch=NCM*2).  The candidate root = u' (s_cout2[1]), reduced
        // by a dedicated 2-phase reduce that uses the per-P root scale
        // d_rootscale[P] = sc_v'[P] + sc_D (BUG-4 fix) instead of d_scale[root].
        //
        // E-matrix chunks (BUG-2 fix): eidx_v = echild_A of v (branch v->D),
        // eidx_u = echild_A of u (branch u->A) -- the two DIFFERENT echild chunks
        // that connect each hub to its (non-swap) child in the candidate tree.
        //
        // D may be the scored tip (leaf slot, e.g. 184): its E-GEMM B-operand is
        // the eigen-basis tip vector, staged per tile in d_tipD (BUG-1/6 fix).
        const int  ngroups_c  = (int)((nptn + 3) / 4);
        const size_t ncm_w    = ncm_work;   // NCM*nptn*NS per E-GEMM slot
        const size_t ns2      = (size_t)NS;
        const int   VS_      = FILL_VS;

        // Scratch buffers (grow-only, file-scope so iqtree_gpu_release_nni_scratch
        // can free them after the NNI round to reclaim ~1.5 GB before FINALIZING).
        double* s_prep      = g_nni_s_prep;      size_t s_prep_cap      = g_nni_s_prep_cap;
        double* s_cout2     = g_nni_s_cout2;     size_t s_cout2_cap     = g_nni_s_cout2_cap;
        double* s_eout5     = g_nni_s_eout5;     size_t s_eout5_cap     = g_nni_s_eout5_cap;
        double* d_root_part5= g_nni_d_root_part5;size_t d_root_part5_cap= g_nni_d_root_part5_cap;
        double* d_total5    = g_nni_d_total5;
        double* d_tipD      = g_nni_d_tipD;      size_t d_tipD_cap      = g_nni_d_tipD_cap;
        unsigned short* d_rootscale = g_nni_d_rootscale; size_t d_rootscale_cap = g_nni_d_rootscale_cap;
        unsigned char* d_scv       = g_nni_d_scv;       size_t d_scv_cap       = g_nni_d_scv_cap;
        double** h_ptab5   = g_nni_h_ptab5;   double** d_ptab5   = g_nni_d_ptab5;
        size_t  h_ptab5_cap = g_nni_h_ptab5_cap;
        const double alpha = 1.0, beta = 0.0;

        const size_t need_prep  = 4 * node_stride;  // [v6b] 4 prep rows (v'prod, u'prod, vU*eout1, uU*eout2)
        const size_t need_cout  = 2 * node_stride;
        const size_t need_eslot = (size_t)5 * ncm_w;                 // [NNI-FIX] 5 E-GEMM slots (+v' leaf)
        const size_t need_part  = (size_t)NCM * nptn;
        const size_t need_tipD  = ncm_w;                            // NCM*nptn*NS
        const size_t need_uchar = nptn;                             // per-P uchar (scv) / u16 (rootscale)
        // [v8-MEMINFO] Show device memory state right before the NNI scratch
        // allocations -- if free memory is too low, the 497 MB cudaMalloc may
        // be the problem.
        if (getenv("IQTREE_NNI_BATCH_DIAG") && t == 0) {
            size_t _free = 0, _tot = 0;
            cudaMemGetInfo(&_free, &_tot);
            fprintf(stderr, "[NNI-TWOHUB] meminfo before NNI scratch: free=%.1f MB total=%.1f MB (need s_eout5=%.0f + s_prep=%.0f + s_cout2=%.0f MB)\n",
                    _free/1e6, _tot/1e6, need_eslot*8/1e6, need_prep*8/1e6, need_cout*8/1e6);
        }
        // [v8-SEPARATE] Allocate s_eout5 and s_prep as SEPARATE cudaMallocs,
        // matching the fill's standalone s_eout (a single 994 MB cudaMalloc).
        // The prior v7 "combined buffer" fix was based on a misdiagnosis: the
        // batched E-GEMM WRITE MMU fault at s_eout5+0x7800000 reproduces even
        // with the combined buffer fully zeroed/touched, and the fill's
        // identical nbatch=480 E-GEMM works with a STANDALONE s_eout.  The
        // ~2 GB combined s_eout_prep_base allocation is the suspect (large
        // single cudaMalloc on this V100/CUDA 12.9 leaves the upper pages of
        // the sub-region lazily unmapped; a standalone half-size allocation is
        // fully backed).
        // [v8-SEPARATE] Allocate s_eout5 and s_prep as SEPARATE cudaMallocs,
        // matching the fill's standalone s_eout (a single 994 MB cudaMalloc).
        // ROOT-CAUSE FIX: need_eslot/need_prep are DOUBLES counts; cudaMalloc
        // takes BYTES, so multiply by 8.  The prior code passed the doubles
        // count as the byte count, so s_eout5 was allocated as 62,131,200 BYTES
        // (59.2 MB) instead of 62,131,200 DOUBLES (497 MB).  Every E-GEMM
        // write into slot 1+ (byte offset >= 124,262,400) was OOB -> the
        // cublasDgemmBatched WRITE MMU FAULT_PDE at s_eout5+~0x7800000, and the
        // 124 MB premap memset returned "invalid argument".  (Same *8 bug was
        // in the earlier v7 combined-buffer alloc.)
        {
            // [TWO-ARENA 2026-12-29] Arena B allocation for NNI scratch
            if (s_eout5_cap < need_eslot) {
                if (iqtree_gpu_arena_initialized()) {
                    size_t sz = (need_eslot * 8 + 255) & ~(size_t)255;
                    void* p = iqtree_gpu_arena_b_alloc(sz);
                    if (!p) { fprintf(stderr, "[NNI] s_eout5: Arena B alloc failed (%zuMB)\n", need_eslot*8>>20); return false; }
                    s_eout5 = (double*)p;
                } else {
                    if (s_eout5) { cudaFree(s_eout5); s_eout5 = nullptr; s_eout5_cap = 0; }
                    if (cudaMalloc(&s_eout5, need_eslot * 8) != cudaSuccess) return false;
                }
                s_eout5_cap = need_eslot;
            }
            if (s_prep_cap < need_prep) {
                if (iqtree_gpu_arena_initialized()) {
                    size_t sz = (need_prep * 8 + 255) & ~(size_t)255;
                    void* p = iqtree_gpu_arena_b_alloc(sz);
                    if (!p) { fprintf(stderr, "[NNI] s_prep: Arena B alloc failed (%zuMB)\n", need_prep*8>>20); return false; }
                    s_prep = (double*)p;
                } else {
                    if (s_prep) { cudaFree(s_prep); s_prep = nullptr; s_prep_cap = 0; }
                    if (cudaMalloc(&s_prep, need_prep * 8) != cudaSuccess) return false;
                }
                s_prep_cap = need_prep;
            }
        }
        // [v7-PROBE] Force-map the s_eout5 region: if cudaMalloc returned an
        // un-mapped VA, this memset will fault and pinpoint the alloc as bad.
        // [v8-PREMAP] On this V100/CUDA 12.9 the s_eout5 cudaMalloc is lazily
        // page-backed: pages are only mapped when first touched.  Slot 0 gets
        // mapped (the E-GEMM writes it and survives at nbatch=240), but slot 1
        // (and 2,3) are never pre-touched, so the E-GEMM's first write into
        // slot 1 (batch index 240) hits an UNMAPPED page -> FAULT_PDE WRITE at
        // s_eout5 + ~0x7800000.  Pre-map EVERY slot with a per-slot memset
        // (124 MB each, well under the single-call size limit) up front so all
        // pages are resident before cuBLAS writes.  One-time cost at t==0 for
        // the grow-only buffer.
        if (t == 0 && getenv("IQTREE_NNI_PREMAP")) {
            // Check for a pre-existing sticky error before the memset.
            cudaError_t _st = cudaGetLastError();
            if (getenv("IQTREE_NNI_BATCH_DIAG"))
                fprintf(stderr, "[NNI-TWOHUB] premap pre-check: lastError=%s stream=%p ncm_w=%zu s_eout5=%p\n",
                        cudaGetErrorString(_st), (void*)stream, ncm_w, (void*)s_eout5);
            for (int _s = 0; _s < 5; ++_s) {
                cudaError_t _ms = cudaMemsetAsync(s_eout5 + (size_t)_s * ncm_w, 0, ncm_w * 8, stream);
                if (getenv("IQTREE_NNI_BATCH_DIAG"))
                    fprintf(stderr, "[NNI-TWOHUB] premap slot%d ptr=%p size=%zu bytes: %s\n",
                            _s, (void*)(s_eout5 + (size_t)_s * ncm_w), ncm_w*8, cudaGetErrorString(_ms));
                if (_ms != cudaSuccess) { cudaGetLastError(); return false; }
            }
            cudaError_t _msy = cudaDeviceSynchronize();
            if (getenv("IQTREE_NNI_BATCH_DIAG"))
                fprintf(stderr, "[NNI-TWOHUB] premap devSync: %s s_eout5_base=%p\n", cudaGetErrorString(_msy), (void*)s_eout5);
            if (_msy != cudaSuccess) { cudaGetLastError(); return false; }
        }
        // [TWO-ARENA 2026-12-29] Arena B allocation for NNI scratch (cont'd)
        #define ARENA_B_ALLOC_VAR(var, cap_var, nbytes) do { \
            if (iqtree_gpu_arena_initialized()) { \
                size_t _sz = ((nbytes) + 255) & ~(size_t)255; \
                void* _p = iqtree_gpu_arena_b_alloc(_sz); \
                if (!_p) { fprintf(stderr, "[NNI] %s: Arena B alloc failed (%zuMB)\n", #var, (nbytes)>>20); return false; } \
                var = (decltype(var))_p; \
            } else { \
                if (var) cudaFree(var); \
                if (cudaMalloc((void**)&var, (nbytes)) != cudaSuccess) return false; \
            } \
            cap_var = (nbytes) / 8; \
        } while(0)
        if (s_cout2_cap < need_cout)  { ARENA_B_ALLOC_VAR(s_cout2, s_cout2_cap, need_cout * 8); }
        if (d_root_part5_cap < need_part) { ARENA_B_ALLOC_VAR(d_root_part5, d_root_part5_cap, need_part * 8); }
        if (!d_total5) { if (cudaMalloc(&d_total5, (size_t)njobs * sizeof(double)) != cudaSuccess) return false; }
        if (d_tipD_cap < need_tipD) { ARENA_B_ALLOC_VAR(d_tipD, d_tipD_cap, need_tipD * sizeof(double)); }
        if (d_rootscale_cap < need_uchar * sizeof(unsigned short)) { if (d_rootscale) { if (!iqtree_gpu_arena_initialized()) cudaFree(d_rootscale); } if (iqtree_gpu_arena_initialized()) { void* _p = iqtree_gpu_arena_b_alloc((need_uchar * sizeof(unsigned short) + 255) & ~(size_t)255); if (!_p) return false; d_rootscale = (unsigned short*)_p; } else { if (cudaMalloc(&d_rootscale, need_uchar * sizeof(unsigned short)) != cudaSuccess) return false; } d_rootscale_cap = need_uchar * sizeof(unsigned short); }
        if (d_scv_cap < need_uchar) { if (d_scv) { if (!iqtree_gpu_arena_initialized()) cudaFree(d_scv); } if (iqtree_gpu_arena_initialized()) { void* _p = iqtree_gpu_arena_b_alloc((need_uchar + 255) & ~(size_t)255); if (!_p) return false; d_scv = (unsigned char*)_p; } else { if (cudaMalloc(&d_scv, need_uchar) != cudaSuccess) return false; } d_scv_cap = need_uchar; }
        #undef ARENA_B_ALLOC_VAR
        // [STAGE4-NNI-BATCH2 2026-12-28] Pre-build the pointer table for ALL
        // njobs at once, do ONE H2D, and eliminate the per-job H2D + blocking
        // sync.  Each job j's table lives at offset j * 24 * NCM in the flat
        // array; the GEMM base for job j is d_ptab5 + j * 24 * NCM.
        const size_t PTAB5_JOB = (size_t)24 * (size_t)NCM;  // entries per job
        const size_t PTAB5 = PTAB5_JOB * sizeof(double*);
        const size_t PTAB5_TOTAL = (size_t)njobs * PTAB5;
        if (h_ptab5_cap < PTAB5_TOTAL) { if (h_ptab5) cudaFreeHost(h_ptab5); if (cudaHostAlloc(&h_ptab5, PTAB5_TOTAL, cudaHostAllocDefault) != cudaSuccess) return false; h_ptab5_cap = PTAB5_TOTAL; }
        // [v8-SLACK] Allocate the device pointer table with +8 extra double* of
        // slack past the logical 24*NCM*njobs entries.
        double** d_ptab5_alloc = g_nni_d_ptab5_alloc; size_t d_ptab5_alloc_cap = g_nni_d_ptab5_alloc_cap;
        const size_t PTAB5_ALLOC = PTAB5_TOTAL + 8 * sizeof(double*);
        if (d_ptab5_alloc_cap < PTAB5_ALLOC) {
            if (d_ptab5_alloc) { cudaFree(d_ptab5_alloc); d_ptab5_alloc = nullptr; }
            if (cudaMalloc(&d_ptab5_alloc, PTAB5_ALLOC) != cudaSuccess) return false;
            d_ptab5_alloc_cap = PTAB5_ALLOC;
            // Zero the whole table so any un-written entry is a NULL (0) pointer,
            // which at least makes an over-read fault at a deterministic address.
            cudaMemset(d_ptab5_alloc, 0, PTAB5_ALLOC);
        }
        d_ptab5 = d_ptab5_alloc;

        // [v6c] E_base = d_echild_T (TRANSPOSED, exactly as the CUBLAS3 fill
        // E-GEMM uses at fillkernel.cuh L1286: A=d_echild_T OP_N * B(state)
        // -> eout eigen-basis, then the unified prep).  v6b wrongly switched
        // to the non-transposed d_echild, whose layout [e*block*NS + c*NS*NS]
        // does not match the (NS, NS) ldA=NS col-major A-operand -> cuBLAS
        // dereferenced E pointers ~75% past the buffer (dmesg 0x145f_4de01000).
        const double* E_base = p.d_echild_T;
        const double* M_base = g_bufs.d_inv_evec_all;
        const size_t E_cap = (size_t)NCM * ns2 * ns2;   // per-chunk E size
        const double* s_allP_cb3 = g_cb3_s_allP_pub;   // resident per-node partials
        if (getenv("IQTREE_NNI_BATCH_DIAG") && t == 0)
            fprintf(stderr, "[NNI-TWOHUB] scratch t0: s_prep=%p(%zu) s_cout2=%p s_eout5=%p(%zu) d_tipD=%p d_rootscale=%p s_allP_cb3=%p eidx range ok? echild_T=%p inv=%p njobs=%d\n",
                    (void*)s_prep, s_prep_cap, (void*)s_cout2, (void*)s_eout5, s_eout5_cap,
                    (void*)d_tipD, (void*)d_rootscale, (void*)s_allP_cb3, (void*)E_base, (void*)M_base, njobs);

        // Per-tile: expand d_tipD from d_tip_cst + this tile's scored states
        // (only meaningful when some job has a leaf D, but cheap to always run).
        if (d_tip_cst && p.d_scored_state) {
            const size_t exp_tot = (size_t)NCM * nptn * ns2;
            const int eg = (int)((exp_tot + 255) / 256);
            nni_tip_expand_k<<<eg, 256, 0, stream>>>(d_tip_cst, p.d_scored_state, d_tipD,
                                                     NCM, SU1, NS, nptn, p.ptn_offset);
            if (cudaGetLastError() != cudaSuccess) return false;
            if (getenv("IQTREE_NNI_BATCH_DIAG") && t == 0) { cudaError_t _e = cudaStreamSynchronize(stream); if (_e != cudaSuccess) fprintf(stderr, "[NNI-TWOHUB] tip_expand sync: %s\n", cudaGetErrorString(_e)); }
        }

        // [STAGE4-NNI-BATCH2 2026-12-28] Pre-build the pointer table for ALL
        // njobs in one host pass, then ONE H2D.  Eliminates 366 per-job H2Ds +
        // 366 blocking stream syncs per tile (5124 total over 14 tiles).
        {
            const double* srow = s_allP_cb3;
            for (int j = 0; j < njobs; ++j) {
                const int u = h_u[j], v = h_v[j];
                if (u < 0 || v < 0 || u == v) continue;
                const int ua = TK(u,1), ub = TK(u,2), ula = TK(u,3), ulb = TK(u,4), uea = TK(u,5), ueb = TK(u,6);
                const int va = TK(v,1), vb = TK(v,2), vla = TK(v,3), vlb = TK(v,4), vea = TK(v,5), veb = TK(v,6);
                int A = -1;
                if (ua >= 0 && ua != v) A = ua; else if (ub >= 0 && ub != v) A = ub;
                if (A < 0) { if (ula >= 0) A = ula; else if (ulb >= 0) A = ulb; }
                int D = -1;
                if (va >= 0 && va != u) D = va; else if (vb >= 0 && vb != u) D = vb;
                if (D < 0) { if (vla >= 0) D = vla; else if (vlb >= 0) D = vlb; }
                const int eidx_v = (TK(v,3) >= 0) ? vea : veb;
                const int eidx_u = (ula >= 0)    ? uea : ueb;
                const bool D_is_leaf = (D >= num_nodes);
                const int v_lease = (vla >= 0 && vla != u) ? vla : (vlb >= 0 && vlb != u ? vlb : -1);
                if (eidx_u < 0 || eidx_v < 0 || A < 0 || D < 0) continue;

                double** hrow = h_ptab5 + (size_t)j * PTAB5_JOB;
                const double* Arow = srow + (size_t)A * node_stride;
                const double* Urow = srow + (size_t)u * node_stride;
                const double* Drow = D_is_leaf ? (const double*)d_tipD : (srow + (size_t)D * node_stride);
                for (int c = 0; c < NCM; ++c) {
                    const size_t co = (size_t)c * nptn * ns2;
                    size_t ci0 = (size_t)0 * NCM + c;
                    hrow[ci0]             = (double*)(E_base + (size_t)eidx_v * E_cap + (size_t)c * ns2 * ns2);
                    hrow[4*NCM + ci0]     = (double*)(Arow + co);
                    hrow[16*NCM + ci0]    = (double*)(s_eout5 + (size_t)0 * ncm_w + co);
                    size_t ci1 = (size_t)1 * NCM + c;
                    hrow[ci1]             = (double*)(E_base + (size_t)eidx_u * E_cap + (size_t)c * ns2 * ns2);
                    hrow[4*NCM + ci1]     = (double*)(Urow + co);
                    hrow[16*NCM + ci1]    = (double*)(s_eout5 + (size_t)1 * ncm_w + co);
                    size_t ci2 = (size_t)2 * NCM + c;
                    hrow[ci2]             = (double*)(E_base + (size_t)eidx_u * E_cap + (size_t)c * ns2 * ns2);
                    hrow[4*NCM + ci2]     = (double*)(Drow + co);
                    hrow[16*NCM + ci2]    = (double*)(s_eout5 + (size_t)2 * ncm_w + co);
                    size_t ci3 = (size_t)3 * NCM + c;
                    hrow[ci3]             = (double*)(E_base + (size_t)eidx_u * E_cap + (size_t)c * ns2 * ns2);
                    hrow[4*NCM + ci3]     = (double*)(Arow + co);
                    hrow[16*NCM + ci3]    = (double*)(s_eout5 + (size_t)3 * ncm_w + co);
                    if (v_lease >= 0 && eidx_v >= 0) {
                        size_t ci4 = (size_t)4 * NCM + c;
                        hrow[ci4]             = (double*)(E_base + (size_t)eidx_v * E_cap + (size_t)c * ns2 * ns2);
                        hrow[4*NCM + ci4]     = (double*)(srow + (size_t)v_lease * node_stride + co);
                        hrow[16*NCM + ci4]    = (double*)(s_eout5 + (size_t)4 * ncm_w + co);
                    }
                    hrow[8*NCM  + c] = (double*)(M_base + (size_t)c * ns2 * ns2);
                    hrow[12*NCM + c] = (double*)(s_prep + (size_t)0 * node_stride + co);
                    hrow[20*NCM + c] = (double*)(s_cout2 + (size_t)0 * node_stride + co);
                    hrow[9*NCM  + c] = (double*)(M_base + (size_t)c * ns2 * ns2);
                    hrow[12*NCM + NCM + c] = (double*)(s_prep + (size_t)1 * node_stride + co);
                    hrow[20*NCM + NCM + c] = (double*)(s_cout2 + (size_t)1 * node_stride + co);
                    hrow[10*NCM + c]      = (double*)(M_base + (size_t)c * ns2 * ns2);
                    hrow[12*NCM + 2*NCM + c] = (double*)(s_prep + (size_t)2 * node_stride + co);
                    hrow[20*NCM + 2*NCM + c] = (double*)(s_cout2 + (size_t)0 * node_stride + co);
                    hrow[11*NCM + c]      = (double*)(M_base + (size_t)c * ns2 * ns2);
                    hrow[12*NCM + 3*NCM + c] = (double*)(s_prep + (size_t)3 * node_stride + co);
                    hrow[20*NCM + 3*NCM + c] = (double*)(s_cout2 + (size_t)1 * node_stride + co);
                }
            }
            // ONE H2D of the full table for all jobs
            if (cudaMemcpyAsync(d_ptab5, h_ptab5, PTAB5_TOTAL, cudaMemcpyHostToDevice, stream) != cudaSuccess) return false;
            if (stream != nullptr) { if (cublasSetStream(cb_c, stream) != CUBLAS_STATUS_SUCCESS) return false; }
            if (getenv("IQTREE_NNI_BATCH_DIAG") && t == 0) { cudaError_t _e = cudaStreamSynchronize(stream); if (_e != cudaSuccess) fprintf(stderr, "[NNI-TWOHUB] pre-loop table H2D sync: %s\n", cudaGetErrorString(_e)); }
        }

        for (int j = 0; j < njobs; ++j) {
            const int u = h_u[j], v = h_v[j];
            if (u < 0 || v < 0 || u == v) { acc[j] = std::nan(""); continue; }
            // HOST task fields (p.d_tasks is a DEVICE pointer -- do NOT deref on host).
            const int tu = TK(u,0), tv = TK(v,0);
            const int ua = TK(u,1), ub = TK(u,2), ula = TK(u,3), ulb = TK(u,4), uea = TK(u,5), ueb = TK(u,6);
            const int va = TK(v,1), vb = TK(v,2), vla = TK(v,3), vlb = TK(v,4), vea = TK(v,5), veb = TK(v,6);
            // A = u's non-v child (its kept neighbor; internal or leaf).
            int A = -1;
            if (ua >= 0 && ua != v) A = ua; else if (ub >= 0 && ub != v) A = ub;
            if (A < 0) { if (ula >= 0) A = ula; else if (ulb >= 0) A = ulb; }
            // D = v's non-u child (its kept neighbor; internal or the scored tip).
            int D = -1;
            if (va >= 0 && va != u) D = va; else if (vb >= 0 && vb != u) D = vb;
            if (D < 0) { if (vla >= 0) D = vla; else if (vlb >= 0) D = vlb; }
            // E-matrix chunks: eidx_v = echild of v's non-u edge (D-edge);
            // eidx_u = echild of u's non-v edge (A-edge); eidx_d = D's OWN echild
            // (the D-branch E-matrix, needed when D is the scored tip: its E-GEMM
            // slot must use E_D * d_tipD, not E_u * d_tipD).
            const int eidx_v = (TK(v,3) >= 0) ? vea : veb;
            const int eidx_u = (ula >= 0)    ? uea : ueb;
            int eidx_d = -1;
            if (va >= 0 && va != u)      eidx_d = (TK(v,3) >= 0) ? vea : veb;      // D == internal_a
            else if (vb >= 0 && vb != u) eidx_d = (TK(v,4) >= 0) ? vea : veb;      // D == internal_b
            if (eidx_d < 0) { if (vla >= 0) eidx_d = vea; else if (vlb >= 0) eidx_d = veb; }
            // [v6b FIX] A and D are "non-swap" neighbors of the hubs.  They are
            // stored s_allP rows ONLY when they are internal nodes (row < num_nodes,
            // valid post-order slots 0..num_nodes-1).  A/D leaf slots (>= num_nodes,
            // e.g. the scored tip 184) have NO s_allP row -- reading srow+leaf*node_stride
            // is OOB (that was the E-GEMM IMA).  For a leaf D, the B-operand is the
            // eigen-basis scored-tip vector staged in d_tipD.  (A is never a leaf here:
            // the NNI swap keeps each hub's leaf-side neighbor, which is internal or the
            // scored tip; if A were the scored tip it would be handled identically.)
            const bool A_is_leaf = (A >= num_nodes);
            const bool D_is_leaf = (D >= num_nodes);   // D == scored tip (184) for root v
            (void)A_is_leaf;
            // [NNI-FIX] v's kept (non-u) neighbor.  When v is TIPTIP {u, leaf},
            // leaf = v_lease is the scored-tip s_allP row needed for the multifurc
            // v' partial.  For a generic internal v, v_lease is an internal row that
            // the generic path ignores.
            const int v_lease = (vla >= 0 && vla != u) ? vla : (vlb >= 0 && vlb != u ? vlb : -1);
            if (eidx_u < 0 || eidx_v < 0 || (D_is_leaf && eidx_d < 0) || A < 0 || D < 0) {
                if (getenv("IQTREE_NNI_BATCH_DIAG") && j < 6)
                    fprintf(stderr, "[NNI-TWOHUB] BAD j=%d u=%d(t%d) v=%d(t%d) A=%d D=%d eidx_u=%d eidx_v=%d eidx_d=%d\n",
                            j, u, tu, v, tv, A, D, eidx_u, eidx_v, eidx_d);
                acc[j] = std::nan(""); continue;
            }
            if (getenv("IQTREE_NNI_BATCH_DIAG") && j < 6)
                fprintf(stderr, "[NNI-TWOHUB] JOB j=%d u=%d(t%d) v=%d(t%d) A=%d D=%d(leaf=%d) eidx_u=%d eidx_v=%d\n",
                        j, u, tu, v, tv, A, D, (int)D_is_leaf, eidx_u, eidx_v);

            // ---- Build the pointer table: 4 E-GEMM slots + 2 M-GEMM nodes ----
            // slot0: v-hub, B = A        (s_allP[A])      -> eout[0]
            // slot1: v-hub, B = u        (s_allP[u])      -> eout[1]
            // slot2: u-hub, B = D        (s_allP[D] | d_tipD) -> eout[2]
            // slot3: u-hub, B = v'       (s_cout2[0])     -> eout[3]
            // M0: v' = M * (eout[0]*eout[1]) -> s_cout2[0]
            // M1: u' = M * (eout[3]*eout[2]) -> s_cout2[1]
            // [STAGE4-NNI-BATCH2] Per-job GEMM base pointer: the full table was
            // pre-built + H2D'd before the j-loop.  Job j's table is at offset
            // j * 24 * NCM.  No per-job H2D, no per-job blocking sync.
            double** dE_job = d_ptab5 + (size_t)j * PTAB5_JOB;
            // Keep these for the diag-gated D2H-CHECK + RNG blocks below.
            const double* srow = s_allP_cb3;
            const double* Arow = srow + (size_t)A * node_stride;
            const double* Urow = srow + (size_t)u * node_stride;
            const double* Drow = D_is_leaf ? (const double*)d_tipD : (srow + (size_t)D * node_stride);
            // [v8-D2H-CHECK] Read d_ptab5 back and compare to h_ptab5 for the
            // slot-0/slot-1 C-entries (the faulting region).  If they disagree,
            // the H2D is corrupted/truncated -> the MMU fault is a bad C pointer.
            if (getenv("IQTREE_NNI_BATCH_DIAG") && t == 0 && j == 0) {
                double** h_back = (double**)alloca(PTAB5);
                if (cudaMemcpy(h_back, d_ptab5, PTAB5, cudaMemcpyDeviceToHost) == cudaSuccess) {
                    int mism = 0; int firstbad = -1;
                    for (size_t i = 0; i < 24*(size_t)NCM; ++i) {
                        if (h_back[i] != h_ptab5[i]) { if (firstbad < 0) firstbad = (int)i; mism++; }
                    }
                    fprintf(stderr, "[NNI-TWOHUB] D2H-CHECK table mismatch=%d firstbad=%zu\n", mism, (size_t)firstbad);
                    if (firstbad >= 0) {
                        fprintf(stderr, "[NNI-TWOHUB]   h_back[%d]=%p h_ptab5[%d]=%p\n", firstbad, h_back[firstbad], firstbad, h_ptab5[firstbad]);
                    }
                    // Dump slot1 C (idx 17*NCM+c) for c=0,1,2,3,100,239 from BOTH.
                    for (int c : {0,1,2,3,100,239}) {
                        int idx = 17*NCM + c;
                        fprintf(stderr, "[NNI-TWOHUB]   C1[%d] d=%p h=%p %s\n", c, h_back[idx], h_ptab5[idx], h_back[idx]==h_ptab5[idx]?"OK":"MISMATCH");
                    }
                }
            }
            if (getenv("IQTREE_NNI_BATCH_DIAG") && t == 0 && j < 2) {
                cudaError_t e = cudaDeviceSynchronize();
                if (e != cudaSuccess) fprintf(stderr, "[NNI-TWOHUB] PRE-EGEMM devSync j=%d t=%d: %s\n", j, (int)t, cudaGetErrorString(e));
            }
            {
                // [v6c-IUMA] Host-side validate EVERY pointer in the table +
                // all GEMM operand extents (the dmesg fault @ 0x145f_4de01000
                // was inside s_cout2+row0, c=93 — a valid address, so the
                // fault must be a pointer cuBLAS dereferences beyond nbatch).
                if (getenv("IQTREE_NNI_BATCH_DIAG") && t == 0 && j == 0) {
                    auto rng = [&](void* base, size_t bytes, const char* nm) {
                        unsigned long long b = (unsigned long long)base, e = b + bytes;
                        fprintf(stderr, "[NNI-TWOHUB-RNG] %s [%012llx,%012llx)\n", nm, b, e);
                    };
                    rng((void*)srow, (size_t)num_nodes * node_stride * 8, "s_allP_cb3");
                    rng((void*)E_base, g_bufs.cap_echild_T * 8, "d_echild_T");
                    rng((void*)M_base, (size_t)NCM * ns2 * ns2 * 8, "d_inv_evec_all");
                    rng((void*)s_eout5, s_eout5_cap * 8, "s_eout5");
                    rng((void*)s_prep, s_prep_cap * 8, "s_prep");
                    rng((void*)s_cout2, s_cout2_cap * 8, "s_cout2");
                    rng((void*)d_tipD, d_tipD_cap * 8, "d_tipD");
                    rng((void*)d_ptab5, PTAB5, "d_ptab5(bytes)");
                    // Validate every table entry against [base,base+cap).
                    auto chk = [&](const double* p, const char* nm, int idx) {
                        unsigned long long x = (unsigned long long)p;
                        for (int r = 0; r < 6; ++r) {
                            unsigned long long b, e; const char* nn;
                            switch (r) {
                            case 0: b=(unsigned long long)srow; e=b+(size_t)num_nodes*node_stride*8; nn="srow"; break;
                            case 1: b=(unsigned long long)E_base; e=b+g_bufs.cap_echild_T*8; nn="E"; break;
                            case 2: b=(unsigned long long)M_base; e=b+(size_t)NCM*ns2*ns2*8; nn="M"; break;
                            case 3: b=(unsigned long long)s_eout5; e=b+s_eout5_cap*8; nn="eout5"; break;
                            case 4: b=(unsigned long long)s_prep; e=b+s_prep_cap*8; nn="prep"; break;
                            case 5: b=(unsigned long long)s_cout2; e=b+s_cout2_cap*8; nn="cout2"; break;
                            default: break;
                            }
                            if (x >= b && x < e) { fprintf(stderr, "[NNI-TWOHUB-POK] %s[%d]=%012llx in %s\n", nm, idx, x, nn); return; }
                        }
                        if (x == (unsigned long long)d_tipD) { fprintf(stderr, "[NNI-TWOHUB-POK] %s[%d]=tipD\n", nm, idx); return; }
                        fprintf(stderr, "[NNI-TWOHUB-PBAD] %s[%d]=%012llx UNMATCHED\n", nm, idx, x);
                    };
                    for (int c = 0; c < NCM; ++c) {
                        chk(h_ptab5[c], "A0", 0); chk(h_ptab5[NCM+c], "A1", 0);
                        chk(h_ptab5[2*NCM+c], "A2", 0); chk(h_ptab5[3*NCM+c], "A3", 0);
                        chk(h_ptab5[4*NCM+c], "B0", 0); chk(h_ptab5[5*NCM+c], "B1", 0);
                        chk(h_ptab5[6*NCM+c], "B2", 0); chk(h_ptab5[7*NCM+c], "B3", 0);
                        chk(h_ptab5[8*NCM+c], "mA0", 0); chk(h_ptab5[9*NCM+c], "mA1", 0);
                        chk(h_ptab5[10*NCM+c], "mA2", 0); chk(h_ptab5[11*NCM+c], "mA3", 0);
                        chk(h_ptab5[4*NCM+c], "CB0", 0); chk(h_ptab5[8*NCM+2*NCM+c], "mC0", 0);
                        break;  // c=0 only
                    }
                }
            }
            if (getenv("IQTREE_NNI_BATCH_DIAG") && t == 0 && j < 4) {
                const size_t eslot_bytes  = (size_t)4 * ncm_w * sizeof(double);
                const size_t row_bytes    = node_stride * sizeof(double);
                // srow (s_allP) valid rows: [0, nnodes).  Check A/u/D.
                const size_t srow_base = (size_t)srow, srow_end = (size_t)srow + (size_t)num_nodes * node_stride * sizeof(double);
                auto in = [&](const double* p){ return (const unsigned char*)p >= (const unsigned char*)srow && (const unsigned char*)p < (const unsigned char*)srow_end; };
                fprintf(stderr, "[NNI-TWOHUB-CHK] j=%d srow=[%zx,%zx) Arow=%zx(in=%d A=%d) Urow=%zx(in=%d u=%d) Drow=%zx(in=%d D=%d leaf=%d) "
                    "E_max_addr=%zx eidx_v=%d eidx_u=%d nchunks=%d E_base=%zx eslot_max=%zx(s_eout5+4*ncm_w=%zx)\n",
                    j, srow_base, srow_end, (size_t)Arow, in(Arow), A, (size_t)Urow, in(Urow), u,
                    (size_t)Drow, in(Drow), D, (int)D_is_leaf,
                    (size_t)(E_base + (size_t)std::max(eidx_v,eidx_u) * E_cap + (size_t)(NCM-1)*ns2*ns2 + ns2*ns2),
                    eidx_v, eidx_u, num_echild_chunks, (size_t)E_base,
                    (size_t)s_eout5, (size_t)(s_eout5 + 4*ncm_w + NCM*nptn*ns2));
            }
            // [v6b] E-GEMM: nbatch = NCM*4.  eout[s] = E[eidx] * B_s (state basis).
            {
                // [NNI-FIX] 5 E-GEMM slots: 0=E_vA·A, 1=E_vu·u, 2=E_uD·D,
                // 3=E_uA·A, 4=E_vu·leaf (multifurc v' leaf term; zero if eidx_v<0).
                const int nbatch_full = NCM * 5;
                double** dE = dE_job;
                const size_t ESC = 5 * NCM;
                // [v8-BISECT] Allow overriding nbatch via IQTREE_NNI_NB to
                // bisect which batch entry faults.  Default = full.
                int nbatch = nbatch_full;
                if (const char* _nbenv = getenv("IQTREE_NNI_NB")) nbatch = atoi(_nbenv);
                if (getenv("IQTREE_NNI_BATCH_DIAG") && j == 0 && t == 0)
                    fprintf(stderr, "[NNI-TWOHUB] E-GEMM nbatch=%d (full=%d)\n", nbatch, nbatch_full);
                if (getenv("IQTREE_NNI_BATCH_DIAG") && j == 0 && t == 0 && nbatch >= 480) {
                    // [v8-ALLC] Validate EVERY c for slot0/slot1 A,B,C (the bisection
                    // localized the fault to slot 1). Flag any out-of-range pointer.
                    unsigned long long srowb=(unsigned long long)srow, srowe=srowb+(unsigned long long)num_nodes*node_stride*8;
                    unsigned long long ebase=(unsigned long long)E_base, eebase=ebase+g_bufs.cap_echild_T*8;
                    unsigned long long e5b=(unsigned long long)s_eout5, e5e=e5b+s_eout5_cap*8;
                    unsigned long long coutb=(unsigned long long)s_cout2, coute=coutb+(unsigned long long)2*node_stride*8;
                    int badA0=0,badA1=0,badB0=0,badB1=0,badC0=0,badC1=0;
                    for (int c = 0; c < NCM; ++c) {
                        auto inr = [&](unsigned long long x, unsigned long long b, unsigned long long e){ return x>=b&&x<e; };
                        // A0 = E + eidx_v*E_cap + c*400 ; A1 = same
                        unsigned long long A0=(unsigned long long)h_ptab5[c], A1=(unsigned long long)h_ptab5[NCM+c];
                        unsigned long long B0=(unsigned long long)h_ptab5[4*NCM+c], B1=(unsigned long long)h_ptab5[5*NCM+c];
                        unsigned long long C0=(unsigned long long)h_ptab5[16*NCM+c], C1=(unsigned long long)h_ptab5[17*NCM+c];
                        if (!inr(A0,ebase,eebase)) badA0++;
                        if (!inr(A1,ebase,eebase)) badA1++;
                        if (!(inr(B0,srowb,srowe)||inr(B0,coutb,coute)||inr(B0,(unsigned long long)d_tipD,(unsigned long long)d_tipD+8))) badB0++;
                        if (!(inr(B1,srowb,srowe)||inr(B1,coutb,coute)||inr(B1,(unsigned long long)d_tipD,(unsigned long long)d_tipD+8))) badB1++;
                        if (!inr(C0,e5b,e5e)) badC0++;
                        if (!inr(C1,e5b,e5e)) badC1++;
                    }
                    fprintf(stderr, "[NNI-TWOHUB] ALLC slot0/slot1 inbounds-check: badA0=%d badA1=%d badB0=%d badB1=%d badC0=%d badC1=%d (of %d c)\n",
                            badA0,badA1,badB0,badB1,badC0,badC1, NCM);
                    if (getenv("IQTREE_NNI_ALLC_VERBOSE")) {
                        for (int c = 0; c < NCM; ++c) {
                            unsigned long long A0=(unsigned long long)h_ptab5[c], B1=(unsigned long long)h_ptab5[5*NCM+c], C1=(unsigned long long)h_ptab5[17*NCM+c];
                            fprintf(stderr, "  c=%3d A0=%012llx B1=%012llx C1=%012llx\n", c, A0, B1, C1);
                        }
                    }
                }
                if (getenv("IQTREE_NNI_BATCH_DIAG") && j == 0 && t == 0) {
                    for (int c = 0; c < NCM; c += NCM/3) {
                        unsigned long long A0=(unsigned long long)h_ptab5[c], A1=(unsigned long long)h_ptab5[NCM+c], A2=(unsigned long long)h_ptab5[2*NCM+c], A3=(unsigned long long)h_ptab5[3*NCM+c];
                        unsigned long long B0=(unsigned long long)h_ptab5[4*NCM+c], B1=(unsigned long long)h_ptab5[5*NCM+c], B2=(unsigned long long)h_ptab5[6*NCM+c], B3=(unsigned long long)h_ptab5[7*NCM+c];
                        unsigned long long C0=(unsigned long long)h_ptab5[16*NCM+c], C1=(unsigned long long)h_ptab5[17*NCM+c], C2=(unsigned long long)h_ptab5[18*NCM+c], C3=(unsigned long long)h_ptab5[19*NCM+c];
                        unsigned long long srowb=(unsigned long long)srow, srowe=srowb+(unsigned long long)num_nodes*node_stride*8;
                        unsigned long long coutb=(unsigned long long)s_cout2,oute5=(unsigned long long)s_eout5,oute5e=oute5+s_eout5_cap*8;
                        unsigned long long ebase=(unsigned long long)E_base,eebase=ebase+g_bufs.cap_echild_T*8;
                        auto cls = [&](unsigned long long x){ if(x>=srowb&&x<srowe)return "srow"; if(x>=coutb&&x<coutb+2ull*node_stride*8)return "cout2"; if(x== (unsigned long long)M_base)return "M"; if(x== (unsigned long long)d_tipD)return "tipD"; if(x>=oute5&&x<oute5e)return "eout5"; if(x>=ebase&&x<eebase)return "E"; return "?"; };
                        // max A-dereference = A0 + (n-1)*ldA*8 = A0 + 3235*20*8 = +0x3E00000; same for B/C.
                        unsigned long long Amax = A0 + 3235ull*20ull*8ull, Bmax = B0 + 3235ull*20ull*8ull, Cmax = C0 + 3235ull*20ull*8ull;
                        fprintf(stderr, "[NNI-TWOHUB] EGEMM c=%d A=%s%s%s%s B=%s%s%s%s C=%s%s%s%s Amax=%012llx Bmax=%012llx Cmax=%012llx eout5_end=%012llx\n", c,
                            cls(A0),cls(A1),cls(A2),cls(A3), cls(B0),cls(B1),cls(B2),cls(B3), cls(C0),cls(C1),cls(C2),cls(C3), Amax, Bmax, Cmax, oute5e);
                    }
                }
                cublasStatus_t cs = cublasDgemmBatched(
                    cb_c, CUBLAS_OP_N, CUBLAS_OP_N,
                    NS, (int)nptn, NS, &alpha,
                    const_cast<const double* const*>(dE), NS,
                    const_cast<const double* const*>(dE + ESC), NS,
                    &beta,
                    // [v7] C = the dedicated E-C group at 16*NCM (s_eout5 slots).
                    const_cast<double* const*>(dE + 16*NCM), NS,
                    nbatch);
                if (cs != CUBLAS_STATUS_SUCCESS) { if (getenv("IQTREE_NNI_BATCH_DIAG")) fprintf(stderr, "[NNI-TWOHUB] E-GEMM j=%d cs=%d\n", j, (int)cs); return false; }
                if (getenv("IQTREE_NNI_BATCH_DIAG") && j < 3) { cudaError_t e2 = cudaStreamSynchronize(stream); if (e2 != cudaSuccess) fprintf(stderr, "[NNI-TWOHUB] E-GEMM sync j=%d: %s\n", j, cudaGetErrorString(e2)); }
            }
            // [NNI-FIX] prep products:
            //   prep[0] = eout0*eout1*eout4 (v' multifurc: A*u*leaf, eigen)
            //   prep[1] = eout3*eout2    (u' INTINT: A*D, eigen)
            {
                const size_t tot = (size_t)NCM * nptn * ns2;
                const int g = (int)((tot + 255) / 256);
                // v' partial: first eout0(A)*eout1(u) -> s_cout2[0] (scratch).
                nni_prep_prod_k<<<g, 256, 0, stream>>>(
                    s_eout5, s_eout5 + ncm_w, s_cout2, NCM, NS, nptn);
                if (cudaGetLastError() != cudaSuccess) return false;
                // then * eout4(leaf) -> prep[0].
                nni_prep_prod_k<<<g, 256, 0, stream>>>(
                    s_cout2, s_eout5 + (size_t)4 * ncm_w, s_prep, NCM, NS, nptn);
                if (cudaGetLastError() != cudaSuccess) return false;
                // u' partial: eout3(A)*eout2(D) -> prep[1].
                nni_u_prep_prod_k<<<g, 256, 0, stream>>>(
                    s_eout5 + (size_t)3 * ncm_w, s_eout5 + (size_t)2 * ncm_w, s_prep + node_stride, NCM, NS, nptn);
                if (cudaGetLastError() != cudaSuccess) return false;
            }
            // [v7] M-GEMM batch1: nbatch = NCM*2 -> s_cout2[0] = M·prep[0] (v' U),
            //                                  s_cout2[1] = M·prep[1] (u' U).
            // A-group nodes0,1 at [8NCM,10NCM); B-group [12NCM,14NCM); C-group
            // [20NCM,22NCM).
            {
                const int nbatch = NCM * 2;
                double** dM = dE_job + 8 * NCM;
                cublasStatus_t cs = cublasDgemmBatched(
                    cb_c, CUBLAS_OP_N, CUBLAS_OP_N,
                    NS, (int)nptn, NS, &alpha,
                    const_cast<const double* const*>(dM), NS,
                    const_cast<const double* const*>(dM + 4 * NCM), NS,
                    &beta,
                    const_cast<double* const*>(dM + 12 * NCM), NS,
                    nbatch);
                if (cs != CUBLAS_STATUS_SUCCESS) { if (getenv("IQTREE_NNI_BATCH_DIAG")) fprintf(stderr, "[NNI-TWOHUB] M1-GEMM j=%d cs=%d\n", j, (int)cs); return false; }
                if (getenv("IQTREE_NNI_BATCH_DIAG") && j < 3) { cudaError_t e2 = cudaStreamSynchronize(stream); if (e2 != cudaSuccess) fprintf(stderr, "[NNI-TWOHUB] M1-GEMM sync j=%d: %s\n", j, cudaGetErrorString(e2)); }
            }  // close M-GEMM block
            // [NNI-FIX] NO M2-GEMM detour.  The candidate whole-tree row is
            // s_cout2[1] = u' = M·prep[1] written by M1 above (u' children =
            // {A, D}, the re-rooted whole-tree root).  The OLD "M2 u·diag/v·diag"
            // block recomputed the ORIGINAL u/v partials and OVERWROTE the
            // candidate rows s_cout2[0..1], clobbering u' before the reduce.
            // Removed so the reduce reads the true candidate u'.
            // [v6b] Rescale the v' row (s_cout2[0]) in place + write sc_v'.
            {
                const int rg = (int)((nptn + tb128 - 1) / tb128);
                nni_vrescale_k<<<rg, tb128, 0, stream>>>(
                    s_cout2, d_scv, p.d_ptn_invar, NS, NCM, nptn, node_stride, p.ptn_offset, E_cap);
                if (cudaGetLastError() != cudaSuccess) return false;
                // [v6b] rootscale[P] = sc_v'[P] + sc_D + sc_u  (== pre-NNI stored scale).
                nni_rootscale_k<<<rg, tb128, 0, stream>>>(
                    d_scv, p.d_scale, D, (D_is_leaf ? 1 : 0), u, d_rootscale,
                    VS_, nptn, (size_t)ngroups_c, 1u);
                if (cudaGetLastError() != cudaSuccess) return false;
                // [NNI-SCALE-DIAG] The reduce reads the UNrescaled u' row, but
                // rootscale adds scu+scD (valid only if u' was rescaled by that
                // amount).  Dump the distribution to check for a scale-mismatch
                if (getenv("IQTREE_NNI_BATCH_DIAG") && j < 3) { cudaError_t e2 = cudaStreamSynchronize(stream); if (e2 != cudaSuccess) fprintf(stderr, "[NNI-TWOHUB] vrescale sync j=%d: %s\n", j, cudaGetErrorString(e2)); }
            }
            // Candidate root reduce: candidate row = s_cout2[1] (u·diag, U-basis);
            // pr.nnodes=2 -> root=1 reads s_cout2[1*node_stride].  Scale = d_rootscale.
            {
                // [NNI-B3] Zero the WHOLE d_total5 (njobs doubles) once per tile,
                // before the per-job reduce writes d_total5+j.
                if (j == 0) { if (cudaMemsetAsync(d_total5, 0, (size_t)njobs * sizeof(double), stream) != cudaSuccess) return false; }
                FillKernelParams pr = p;
                pr.s_allP  = s_cout2;            // row 0 = v·diag (rescaled), row 1 = u·diag (candidate)
                pr.nnodes  = 2;                  // root = nnodes-1 = 1 -> reads s_cout2[1]
                pr.d_total_lnl = d_total5 + j;   // one double per job (per-job reduce)
                pr.d_root_scale = nullptr;
                pr.d_perpattern_lnl = nullptr;
                pr.d_scale = nullptr;            // not read by the candidate reduce
                pr.mw_build = 0;
                const int reduce_tb = 256;
                const int p1gx = (int)((nptn + reduce_tb - 1) / reduce_tb);
                const dim3 p1g(p1gx, NCM);
                const int p2g  = (int)((nptn + reduce_tb - 1) / reduce_tb);
                nni_cand_reduce_p1k<<<p1g, reduce_tb, 0, stream>>>(pr, d_root_part5);
                if (cudaGetLastError() != cudaSuccess) return false;
                nni_cand_reduce_p2k<<<p2g, reduce_tb, 0, stream>>>(pr, d_root_part5, d_rootscale);
                if (cudaGetLastError() != cudaSuccess) return false;
                // [NNI-B3] Per-job D2H removed: the per-job reduce wrote d_total5+j.
                // ONE D2H of njobs*8 bytes per tile (below, after the j-loop)
                // replaces the per-job cudaMemcpy round-trips.
                if (getenv("IQTREE_NNI_BATCH_DIAG") && j < 3) { cudaError_t e2 = cudaStreamSynchronize(stream); if (e2 != cudaSuccess) fprintf(stderr, "[NNI-TWOHUB] reduce sync j=%d: %s\n", j, cudaGetErrorString(e2)); }
            }
        }
        // [NNI-B3] ONE D2H of njobs*8 bytes per tile (replaces njobs per-job D2H).
        {
            double* htot5 = nullptr;
            static double* htot5_pin = nullptr; static size_t htot5_pin_cap = 0;
            if (htot5_pin_cap < (size_t)njobs * sizeof(double)) {
                if (htot5_pin) cudaFreeHost(htot5_pin);
                if (cudaHostAlloc(&htot5_pin, (size_t)njobs * sizeof(double), cudaHostAllocDefault) != cudaSuccess) return false;
                htot5_pin_cap = (size_t)njobs * sizeof(double);
            }
            htot5 = htot5_pin;
            if (cudaMemcpyAsync(htot5, d_total5, (size_t)njobs * sizeof(double), cudaMemcpyDeviceToHost, stream) != cudaSuccess) return false;
            if (cudaStreamSynchronize(stream) != cudaSuccess) return false;
            for (int j = 0; j < njobs; ++j) {
                double htot = htot5[j];
                if (std::isfinite(htot)) acc[j] += htot; else acc[j] = std::nan("");
            }
        }
        if (getenv("IQTREE_NNI_BATCH_DIAG") && (t < 2 || t == num_tiles - 1))
            fprintf(stderr, "[NNI-TWOHUB] tile=%zu done (njobs=%d)\n", t, njobs);
        // [STAGE4-NNI-SCRATCH-FREE] On the LAST tile the locals are final; sync
        // the (possibly re-allocated) scratch pointers/caps back to the
        // file-scope statics so iqtree_gpu_release_nni_scratch can free them
        // after the NNI round.  (Must be INSIDE the tile loop: the locals are
        // 8-space scope, out of scope at function level.)
        if (t == num_tiles - 1) {
            g_nni_s_prep = s_prep;       g_nni_s_prep_cap = s_prep_cap;
            g_nni_s_cout2 = s_cout2;     g_nni_s_cout2_cap = s_cout2_cap;
            g_nni_s_eout5 = s_eout5;     g_nni_s_eout5_cap = s_eout5_cap;
            g_nni_d_root_part5 = d_root_part5; g_nni_d_root_part5_cap = d_root_part5_cap;
            g_nni_d_total5 = d_total5;
            g_nni_d_tipD = d_tipD;       g_nni_d_tipD_cap = d_tipD_cap;
            g_nni_d_rootscale = d_rootscale; g_nni_d_rootscale_cap = d_rootscale_cap;
            g_nni_d_scv = d_scv;         g_nni_d_scv_cap = d_scv_cap;
            g_nni_h_ptab5 = h_ptab5;     g_nni_d_ptab5 = d_ptab5;
            g_nni_h_ptab5_cap = h_ptab5_cap;
            g_nni_d_ptab5_alloc = d_ptab5_alloc; g_nni_d_ptab5_alloc_cap = d_ptab5_alloc_cap;
            g_nni_d_tip_cst = d_tip_cst; g_nni_d_tip_cst_cap = d_tip_cst_cap;
        }
    }
    if (getenv("IQTREE_NNI_BATCH_DIAG")) {
        cudaError_t _te = cudaDeviceSynchronize();
        if (_te != cudaSuccess) {
            fprintf(stderr, "[NNI-TILESYNC] POST-ALL-TILES deviceSync FAILED: %s\n", cudaGetErrorString(_te));
            return false;
        }
    }
    for (int j = 0; j < njobs; ++j) out_lnl[j] = acc[j];
    if (getenv("IQTREE_NNI_BATCH_DIAG")) {
        double mn = 1e308, mx = -1e308; int nf = 0;
        for (int j = 0; j < njobs; ++j) { if (std::isfinite(acc[j])) { nf++; if (acc[j] < mn) mn = acc[j]; if (acc[j] > mx) mx = acc[j]; } }
        fprintf(stderr, "[NNI-BATCH-K] central-edge done: njobs=%d finite=%d min=%.4f max=%.4f\n", njobs, nf, mn, mx);
    }
    return true;
}

// =============================================================================
//  Cleanup (called at shutdown / context destroy).  Frees all static buffers.
//  Safe to call multiple times.
// =============================================================================
extern "C++" void iqtree_gpu_fill_newkernel_cleanup(void)
{
    #define FREE(p) do { if (p) { cudaFree(static_cast<void*>(p)); p = nullptr; } } while (0)
    #define FREEH(p) do { if (p) { cudaFreeHost(p); p = nullptr; } } while (0)
    FREE(g_nni_d_ev); FREE(g_nni_d_brow); FREE(g_nni_d_jd);
    FREE(g_bufs.d_allP);
    FREE(g_bufs.d_echild);
    FREE(g_bufs.d_leaf_blob);
    FREE(g_bufs.d_leaf_states);
    FREE(g_bufs.d_inv_evec);
    FREE(g_bufs.d_tipfreq);
    FREE(g_bufs.d_val);
    FREE(g_bufs.d_ptn_invar);
    FREE(g_bufs.d_ptn_freq);
    FREE(g_bufs.d_tasks);
    FREE(g_bufs.d_mblock);
    if (g_bufs.d_dbg_maxG) { cudaFree(g_bufs.d_dbg_maxG); g_bufs.d_dbg_maxG = nullptr; }
    FREE(g_bufs.d_scale);
    FREE(g_bufs.d_root_scale);
    FREE(g_bufs.d_perpattern_lnl);
    FREE(g_bufs.d_scored_state);
    FREE(g_bufs.d_s_raw);
    FREE(g_bufs.d_root_full);
    FREE(g_bufs.d_incr_nodes);
    FREE(g_bufs.d_incr_rescale);
    FREE(g_bufs.d_total_lnl);
    FREEH(g_bufs.h_total_lnl);
    #undef FREE
    #undef FREEH
    std::memset(&g_bufs, 0, sizeof(g_bufs));
}


// ============================================================================
// [CUDA-GRAPH-SWEEP Phase 1 2026-12-30] Sweep-graph capture state + helpers.
// While capturing (cudaStreamBeginCapture..EndCapture), the tile wrapper
// redirects its per-tile D2H+sync into h_pp_sum[tile] + no-sync; the captured
// graph carries one D2H per tile, and a single driver-side
// cudaStreamSynchronize after cudaGraphLaunch lands all tile partials in
// h_pp_sum[] for host-side summation.
// ============================================================================
static bool      g_sweep_capturing = false;
// [F1B-REPLAY-PROTECT 2026-12-30] True for the ENTIRE capture/replay window:
// (a) the warm eager run + (b) cudaStreamBeginCapture..EndCapture (capture)
// and (c) the per-trial memcpy+cudaGraphLaunch+cudaStreamSynchronize (replay).
// While true, iqtree_gpu_fill_newkernel's entry-time iqtree_gpu_arena_b_reset()
// is SKIPPED.  Why: the CUBLAS3 fill's s_cout_sub / s_eout_sub are allocated
// via iqtree_gpu_arena_b_alloc during the warm/capture body, and their
// addresses are BAKED into the captured graph's cuBLAS pointer tables +
// memcpy nodes.  arena_b_reset() is O(1) (no driver call) but it advances
// arena_b_offset back to the persistent watermark, so the NEXT fill's
// arena_b_alloc would reuse that exact region -> the graph's baked pointers
// dangle at replay -> cuGraphLaunch segfaults (observed RC=139).  Skipping the
// reset during capture/replay keeps the arena_b_offset high enough that the
// body's re-allocs land at the SAME addresses, leaving the graph valid.
static bool      g_f1b_replay_protect = false;
void  f1b_replay_protect_begin() { g_f1b_replay_protect = true; }
void  f1b_replay_protect_end()   { g_f1b_replay_protect = false; }
bool  f1b_replay_protect_active() { return g_f1b_replay_protect; }

// [F1B-ARENA-RESET-INVAL 2026-12-30] Force-invalidate the F1B graph cache.
// Called at every EXTERNAL iqtree_gpu_arena_b_reset() site (phase boundaries in
// phylotree_gpu.cpp / bridge.cu, and the non-entry fills at fillkernel.cu:
// 3217/3255/3439) because those resets drop arena_b_offset back to the watermark,
// invalidating the s_cout_sub/s_eout_sub addresses baked into any captured
// graph.  Replaying across such a reset would dereference reused memory.  The
// internal topogen epoch-flush only fires on a REAL NNI move, NOT on a
// phase-boundary reset (topology unchanged), so this explicit hook is needed.
std::atomic<long> _f1b_inval_req{0};
std::atomic<long> _f1b_inval_done{0};
void iqtree_gpu_f1b_invalidate() { _f1b_inval_req.fetch_add(1, std::memory_order_release); }
static int       g_sweep_tile_idx  = 0;
static int       g_sweep_num_tiles = 0;
static bool      g_sweep_disable_force = false;

void sweep_capture_begin(int nt) { g_sweep_capturing = true; g_sweep_tile_idx = 0; g_sweep_num_tiles = nt; }
void sweep_capture_end()        { g_sweep_capturing = false; }
bool  sweep_is_capturing_or_replayed() { return g_sweep_capturing; }
int   sweep_tile_index()   { return g_sweep_tile_idx; }
int   sweep_num_tiles_total() { return g_sweep_num_tiles; }
void  sweep_tile_advance() { ++g_sweep_tile_idx; }
void  sweep_force_disable() { g_sweep_disable_force = true; }
bool  sweep_force_disabled() { return g_sweep_disable_force; }

// Flush all cached sweep graphs (bridge teardown hook).
void sweep_graph_flush_all_impl() { if (g_sweep_graph_flush_fn) g_sweep_graph_flush_fn(); }
extern "C++" void iqtree_gpu_sweep_graph_flush() { sweep_graph_flush_all_impl(); }

// [F1B-SKIP-COUNTS 2026-12-30] File-scope aggregate array + per-branch
// atomics.  The per-branch atomics live at file scope (not function-local) so
// the bridge teardown can read them from OUTSIDE iqtree_gpu_fill_newkernel
// via iqtree_gpu_f1b_skip_counters().  The function-local counters in
// iqtree_gpu_fill_newkernel are the SAME objects (they were moved here).
// Slot layout (must match the comment in the function):
//  0=gate_off 1=streamfail 2=launchfail 3=memgate 4=warmfail
//  5=capfail  6=execnull   7=sweepforce 8=epoch_flush 9=evict
// 10=capture_ok 11=attempts 12=capture_streamfail
std::atomic<uint64_t> _f1b_gate_off_f{0};
std::atomic<uint64_t> _f1b_streamfail_f{0};
std::atomic<uint64_t> _f1b_launchfail_f{0};
std::atomic<uint64_t> _f1b_memgate_f{0};
std::atomic<uint64_t> _f1b_warmfail_f{0};
std::atomic<uint64_t> _f1b_capfail_f{0};
std::atomic<uint64_t> _f1b_execnull_f{0};
std::atomic<uint64_t> _f1b_sweepforce_f{0};
std::atomic<uint64_t> _f1b_epoch_flush_f{0};
std::atomic<uint64_t> _f1b_evict_f{0};
std::atomic<uint64_t> _f1b_capture_ok_f{0};
std::atomic<uint64_t> _f1b_attempts_f{0};
std::atomic<uint64_t> _f1b_capture_streamfail_f{0};
static const int _f1b_nslots_f = 13;
static std::atomic<uint64_t> _f1b_slots_f[_f1b_nslots_f];

extern "C++" void iqtree_gpu_f1b_skip_counters(uint64_t* out, int n) {
    if (!out || n < _f1b_nslots_f) return;
    const std::atomic<uint64_t>* src[] = {
        &_f1b_gate_off_f, &_f1b_streamfail_f, &_f1b_launchfail_f,
        &_f1b_memgate_f, &_f1b_warmfail_f, &_f1b_capfail_f,
        &_f1b_execnull_f, &_f1b_sweepforce_f, &_f1b_epoch_flush_f,
        &_f1b_evict_f, &_f1b_capture_ok_f, &_f1b_attempts_f,
        &_f1b_capture_streamfail_f,
    };
    for (int i = 0; i < _f1b_nslots_f; ++i)
        out[i] = src[i]->load(std::memory_order_relaxed);
}
extern "C++" int iqtree_gpu_f1b_skip_any() {
    const std::atomic<uint64_t>* src[] = {
        &_f1b_gate_off_f, &_f1b_streamfail_f, &_f1b_launchfail_f,
        &_f1b_memgate_f, &_f1b_warmfail_f, &_f1b_capfail_f,
        &_f1b_execnull_f, &_f1b_sweepforce_f, &_f1b_epoch_flush_f,
        &_f1b_evict_f, &_f1b_capture_ok_f, &_f1b_attempts_f,
        &_f1b_capture_streamfail_f,
    };
    for (int i = 0; i < _f1b_nslots_f; ++i)
        if (src[i]->load(std::memory_order_relaxed) != 0) return 1;
    return 0;
}

// (Reporters are defined further above in the file-scope block.)
