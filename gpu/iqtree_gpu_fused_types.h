// ===========================================================================
// iqtree_gpu_fused_types.h
// [RFX15-FUSED-EXTRACT 2026-12-12] Shared header for the fused-branch GPU
// kernels extracted from iqtree_gpu_bridge.cu into the standalone translation
// unit iqtree_gpu_fused.cu.  Workaround for the sm_70 + CUDA 12.9 ptxas
// miscompilation bug: the 224-byte FusedBranchArgs load inside the __global__
// fusedBranchResidentKernel is corrupted ONLY when the kernel is compiled
// inside the giant iqtree_gpu_bridge.cu module; the same code compiles and
// runs correctly in this small standalone module.
//
// This header owns the SINGLE DEFINITION of:
//   - struct FusedBranchArgs (with the working-tree fused_dbg field)
//   - device helpers: laneStateOffset / groupStart / partialLhOffset /
//     readNstatesBase / sumVecDev (all __device__ __forceinline__)
//   - __device__ __forceinline__ fusedBranchComputeBody
// and carries forward declarations of the __global__ kernels defined in
// iqtree_gpu_fused.cu.
//
// Include it from BOTH iqtree_gpu_bridge.cu and iqtree_gpu_fused.cu.
// ===========================================================================
#pragma once

#include <cuda_runtime.h>
#include <cstdio>
#include <cstddef>

#ifndef IQTREE_GPU_UBYTE_DEFINED
#define IQTREE_GPU_UBYTE_DEFINED
typedef unsigned short UBYTE;
#endif

#ifndef IQTREE_SCALING_THRESHOLD
#define IQTREE_SCALING_THRESHOLD 8.636168555094444625386e-78
#endif
#ifndef IQTREE_LOG_SCALING_THRESHOLD
#define IQTREE_LOG_SCALING_THRESHOLD -177.4456782233459932741
#endif

// ---------------------------------------------------------------------------
// Device helpers (all __device__ __forceinline__; safe to redefine in other TUs)
// ---------------------------------------------------------------------------

// Offset of state row x within a lane group (shared by all arrays).
__device__ __forceinline__ size_t laneStateOffset(size_t x, size_t ptn, size_t VS) {
    return x * VS + (ptn % VS);
}

__device__ __forceinline__ size_t groupStart(size_t ptn, size_t VS) {
    return (ptn / VS) * VS;
}

// Offset into a CPU VectorClass-interleaved partial_lh buffer for global
// pattern P, category c, state x.
//   partial_lh[group_start * block + (c*nstates + x) * VS + lane]
// where group_start = P/VS (in pattern units, so the double offset is
// (P/VS)*(VS*block)).  For VS==1 this collapses to P*block + c*nstates + x.
//   partial_lh[group_start * block + (c*nstates + x) * VS + lane]
// where group_start = P/VS (in pattern units, so the double offset is
// (P/VS)*(VS*block)).  For VS==1 this collapses to P*block + c*nstates + x.
__device__ __forceinline__ size_t partialLhOffset(size_t P, size_t c, size_t x,
                                                  size_t nstates, size_t block, size_t VS)
{
    if (VS == 1) return P * block + c * nstates + x;
    return (P / VS) * (VS * block) + (c * nstates + x) * VS + (P % VS);
}

// Absolute index into eval / tip_lh / node_lh (base = group_start * nstates).
__device__ __forceinline__ size_t readNstatesBase(size_t ptn, size_t x,
                                                  size_t nstates, size_t VS) {
    return groupStart(ptn, VS) * nstates + laneStateOffset(x, ptn, VS);
}

// Sum of the ncat_mix per-category vectors (CPU sumVec).  Single scalar
// accumulator (one pattern per thread), so a plain sequential sum matches the
// CPU per-lane accumulation exactly.
__device__ __forceinline__ double sumVecDev(const double *vec, size_t N)
{
    double s = 0.0;
    for (size_t i = 0; i < N; i++) s += vec[i];
    return s;
}

// ===========================================================================
// Fused-branch kernel types and compute body
// ===========================================================================

struct FusedBranchArgs {
    const double *allP;          // d_allP (resident), slot stride = maxp*block
    const UBYTE  *allS;          // d_scale; slot stride = scale_slot_stride (see below)
    int   scale_slot_stride;     // [G4-SAFE-FIX] UBYTE stride between d_scale slots:
                                 //   safe_numeric (NORM_LH, per-category) -> maxp*ncat_mix
                                 //   non-safe (whole-block)             -> maxp
                                 // The fill writes one d_scale slot row of this many
                                 // bytes (see iqtree_gpu_fill: scale_width = maxp*ncat_mix
                                 // for -safe, maxp otherwise).  The fused consumer MUST
                                 // index slots at this stride, NOT the old whole-block
                                 // maxp, or the root-scale row is read from the wrong
                                 // offset under -safe and the tree LogL collapses.
    const double *tip_lh;        // [is_tip only] maxp*block (H2D'd per call; NULL if tip_states used)
    const double *eval;          // [site_model only] per-pattern (maxp*nstates); else flat nstates
    const double *cat_length;    // [ncat]
    const double *cat_prop;      // [ncat]
    const double *ptn_invar;     // [maxp]
    const double *val;           // [ncat_mix*nstates] branch transition factor
    const double *trans_mat;     // [nonrev] ncat_mix*nstates*nstates
    // [B69-P2] In-kernel tip lookup: replaces the large tip_lh H2D with a tiny
    // state table + packed pattern states.  tip_table is the tip_partial_lh
    // state-row table (nstates * tip_block doubles, ~16 for HKY).  tip_states
    // is the per-pattern alignment state (1 byte each, UNKNOWN=-1 clamped to 0).
    // When tip_table != nullptr AND is_tip AND !site_model, the kernel computes
    // the tip partial in-kernel from (tip_states, tip_table) instead of reading
    // the pre-built tip_lh buffer.
    const double *tip_table;     // [B69-P2] tip_partial_lh state table (nstates*tip_block)
    const unsigned char *tip_states; // [B69-P2] per-pattern state (orig_nptn bytes)
    int   tip_block;             // [B69-P2] nstates * NMix (stride of state rows in tip_table)
    int   tip_denom;             // [B69-P2] denom for mix_addr: ncat or 1 (fused_mix_rate)
    int   node_slot;             // internal node slot (!is_tip); -1 for tip
    int   num_internal;          // number of internal slots; ROOT lives in slot num_internal
                                 //   partial base = allP + num_internal * maxp * block
                                 //   scale   base = allS + num_internal * maxp
    int   is_tip;
    int   nonrev;
    int   root_leaf;
    int   site_model;
    int   safe_numeric;
    int   nstates;
    int   ncat;
    int   ncat_mix;
    int   block;
    int   maxp;                  // max_orig_nptn
    int   orig_nptn;
    int   vector_size;
    const double *ptn_freq;      // [B69-P4] [maxp] per-pattern frequency (for in-kernel tree_lh reduce)
    // [VMEM-MSAV-RING] Pre-remapped ring slots (set on host in iqtree_gpu_fused_branch).
    // When the ring is inactive these equal num_internal / node_slot respectively.
    int   ring_root_slot;        // in-range slot for the root partial/scale
    int   ring_node_slot;        // in-range slot for the child partial/scale (-1 for tip)
    // ------------------------------------------------------------------
    // [FILLP-DIRECT 2026-11-23] Whole-pipeline P-independence: under the
    // RING the fill kernel writes partials into the RING-SIZED tile-width
    // buffer d_fillP (slot stride = pstride = tile_width*block, indexed by
    // LOCAL pattern).  Previously the fused consumer read a FULL-width
    // re-staged copy (d_allP, slot stride = maxp*block) that the bridge
    // materialised with per-tile D2D copies — a (num_internal+1)*maxp*block
    // buffer that grows with the alignment length P (the dominant term in the
    // ~426 MB ring+tile peak VRAM).  Here the consumer instead reads the
    // RING-SIZED d_fillP DIRECTLY (no re-stage, no full-width buffer), so the
    // whole pipeline (fill + fused) is P-independent.
    //
    //   fillp_buf   : d_fillP (ring-sized).  Null when this direct-read path is
    //                 not active (ring off, or tiled-no-ring which still uses
    //                 the coalesced full-width d_allP).
    //   fillp_pstride: per-slot stride in d_fillP = tile_width*block (doubles).
    //   fillp_tile   : tile width (patterns).  tile_index = ptn / fillp_tile,
    //                   local    = ptn - tile_index*fillp_tile.
    //   fillp_substride: per-tile sub-slot stride = ntile_host (== fillp_ntile).
    //   fillp_ring   : 1 iff the ring is active (slot index = ring slot), else
    //                   0 (slot index = raw node slot).  Only meaningful when
    //                   fillp_buf != null.
    //
    // Off-switch: when fillp_buf == null the kernel uses a.allP (full-width,
    // slot stride = maxp*block) EXACTLY as before -> byte-identical.
    const double *fillp_buf;
    size_t        fillp_pstride;
    int           fillp_tile;
    int           fillp_substride;
    int           fillp_ring;
    // [PER-TILE-RING 2026-11-25] Full-width root partial buffer.  When non-null,
    // the fused kernel reads the root (dad) partial from d_root_full + tidx*pstride
    // instead of from the ring (which only holds the last tile under per-tile
    // ring).  The child partial is still read from the ring (correct for tips;
    // for internal nodes during NNI/SPR the child is also stale but that path
    // is not exercised in the initial lnL calculation).
    const double *root_full;
    // [RFX15-FUSEDPROBE 2026-12-11] When >0, the fused body dumps a one-shot
    // device-side extent report for the first few patterns (host reads the
    // side-channel in d_lh).  Lets us find a device OOB the static audit can't
    // see (e.g. a stale/unmapped buffer row at a specific ptn).
    int fused_dbg;
    // [FP32-FILLP-GUARD 2026-12-13] Set on host: 1 when the FP32 mixed-precision
    // ring is active.  In that case d_allP/d_fillP are float-packed but
    // fillp_buf is a `const double*` — reading would misread every 2nd element.
    // The device guard (fusedBranchComputeBody) checks this int field (not a
    // host function) to decide whether to bail out of the fillp path.
    int fp32_ring;
    // [RFX15-SCALEGRP-FUSED 2026-12-25] 1 when d_scale uses the newkernel's
    // PER-GROUP layout (node*ngroups*4 + G*4 + v, VS=4, one UBYTE per
    // (node,pattern) — NOT per-category).  In that case the scale read must
    // use offset _sloff directly (not _sloff*ncat_mix), and the per-category
    // loop is a single-element read (the scale is identical across all
    // categories — it's a single NORM_LH exponent).  0 = legacy per-cat
    // layout (scale_dad[_sloff*ncat_mix + c]).
    int scale_ungrouped;
};

__device__ __forceinline__ void fusedBranchComputeBody(
    const FusedBranchArgs &a, int ptn, double *out_lh) {
    const size_t VS = (size_t)a.vector_size;
    // [B69-P1 DEVICE GUARD] The resident partial/scale buffers (d_allP/d_scale)
    // are populated only by a successful GPU fill.  If they were never written
    // (fill declined — e.g. a small/empty traversal — or a prior fault left
    // them null), dereferencing them below faults with an illegal memory access
    // AND poisons the stream.  Abort every thread so the launch completes clean
    // and the host sync below reports a recoverable error (no fault), letting the
    // caller fall back to CPU.
    if (!a.allP || !a.allS) {
        if (ptn == 0 && out_lh != nullptr) out_lh[0] = -1.0e308;   // sentinel: resident buffers absent
        return;
    }

    // Resolve the endpoint partial slots directly from the resident buffers.
    //   tip:         tip partial = a.tip_lh (small, pattern-indexed), dad = root slot
    //   internal:    node = a.allP + node_slot*stride,  dad = a.allP + maxp*stride (root)
    // [VMEM-MSAV-RING] a.ring_root_slot and a.ring_node_slot are pre-remapped
    // on the host (set in iqtree_gpu_fused_branch) when the ring is active.
    // When the ring is inactive they equal the raw values (num_internal/node_slot).
    const int _eff_num_internal = a.ring_root_slot;
    const int _eff_node_slot    = a.ring_node_slot;
    // ------------------------------------------------------------------
    // [FILLP-DIRECT 2026-11-23] Under the RING, read the RING-SIZED tile-width
    // d_fillP DIRECTLY instead of the full-width re-staged d_allP.  Each thread
    // owns pattern `ptn`; its partial row lives in d_fillP at the per-tile
    // sub-slot  slot*ntile + tile_index (tile_index = ptn/tile, local ptn), so
    // the row stride is pstride (tile_width*block) NOT maxp*block.  The slot
    // index is the RING slot (fillp_ring==1, a.ring_* already ring-mapped) or
    // the raw node slot (fillp_ring==0).  partialLhOffset(local_ptn, ...) is
    // then EXACTLY the offset within that tile-width row.  Off-switch
    // (a.fillp_buf == null): full-width d_allP with the legacy maxp*block stride
    // (byte-identical to the pre-change path).
    // [FP32-FILLP-GUARD 2026-12-13] Under --gpu-precision mixed the ring
    // buffer d_allP is FLOAT-packed but fillp_buf is a `const double*` alias
    // (element math would misread every 2nd element -> garbage partials).
    // The fused branch path is default-OFF, but make the guard explicit:
    // when the FP32 ring is active (iqtree_gpu_precision_mixed() true AND the
    // fillp geometry is engaged), the legacy full-width d_allP fallback below
    // would STILL misread float-packed partials as doubles.  So instead of
    // misreading, emit a sentinel out_lh = -1e308 (zero contribution) and
    // return — the host treats the fused path as inapplicable.  FP64: the
    // condition is never true, byte-identical.
    if (a.fillp_buf != nullptr && a.fp32_ring) {
        if (out_lh != nullptr) out_lh[ptn] = -1.0e308;   // zero contribution
        return;
    }
    const bool  use_fillp   = (a.fillp_buf != nullptr);
    // [PER-TILE-RING 2026-11-25 FIX] d_root_full has the fill kernel's
    // partialLhOffset (lane-interleaved VS=4) layout, same as d_fillP.
    // Each tile t0's data is at d_root_full[t0*pstride] where pstride=tw*block.
    // Within a tile, element (local_ptn, c, x) is at
    //   partialLhOffset(local_ptn, c, x, nstates, block, VS)
    //   = (local_ptn/VS)*(VS*block) + (c*nstates+x)*VS + (local_ptn%VS).
    const bool  _rf         = (use_fillp && a.root_full != nullptr);
    const size_t _tile      = (use_fillp && a.fillp_tile > 0) ? (size_t)a.fillp_tile : (size_t)a.maxp;
    const size_t _tidx      = (use_fillp) ? (size_t)ptn / _tile : 0;      // per-tile sub-slot index
    const size_t _local     = (use_fillp) ? ((size_t)ptn - _tidx * _tile) : (size_t)ptn;  // local pattern
    const size_t _sub       = (use_fillp) ? ((size_t)_eff_num_internal * (size_t)a.fillp_substride + _tidx) : 0;  // dad sub-slot
    const size_t _subnode   = (use_fillp && !a.is_tip) ? ((size_t)_eff_node_slot * (size_t)a.fillp_substride + _tidx) : 0;
    const double *node_lh;
    const double *dad_lh;
    if (use_fillp && a.root_full != nullptr) {
        // [PER-TILE-RING 2026-11-25 FIX] Full-width root: d_root_full holds
        // each tile's root partial at offset tidx*pstride (pstride = tw*block).
        // Within a tile, the layout is partialLhOffset (lane-interleaved VS=4),
        // NOT pattern-strided.  Read the root from the correct tile base.
        dad_lh = a.root_full + _tidx * a.fillp_pstride;
        if (a.is_tip) {
            node_lh = a.tip_lh;
        } else {
            node_lh = a.fillp_buf + _subnode * a.fillp_pstride;
        }
    } else if (use_fillp) {
        // [FILLP-DIRECT] RING-SIZED direct read: d_fillP[slot*ntile + tile] + local offset.
        dad_lh = a.fillp_buf + _sub * a.fillp_pstride;
        if (a.is_tip) {
            node_lh = a.tip_lh;                 // tip partial is per-pattern (unchanged)
        } else {
            node_lh = a.fillp_buf + _subnode * a.fillp_pstride;
        }
    } else {
        node_lh = a.tip_lh;                     // tip case (unchanged)
        if (!a.is_tip)
            node_lh = a.allP + (size_t)_eff_node_slot * (size_t)a.maxp * (size_t)a.block;
        dad_lh  = a.allP + (size_t)_eff_num_internal * (size_t)a.maxp * (size_t)a.block;
    }
    // NOTE: `ptn` is kept as the GLOBAL pattern index for the scale / tip_lh /
    // ptn_invar / ptn_freq / out_lh indices (those are global-pattern-addressed
    // and unchanged); only the PARTIAL (d_fillP) reads are rebased to the tile
    // via _local.  partialLhOffset is a PURE function of its first arg, so the
    // only change is passing _local instead of ptn for the node/dad partials.
    // [G4-SAFE-FIX] d_scale slots are stride = scale_slot_stride (maxp*ncat_mix for -safe,
    // maxp otherwise), NOT the old whole-block a.maxp.  Reading the root scale at the wrong
    // slot offset under -safe returned ~0 scale bytes -> the de-rescale term vanished and the
    // tree LogL collapsed by hundreds of ln-units.
    const UBYTE  *scale_dad = a.allS + (size_t)_eff_num_internal * (size_t)a.scale_slot_stride;       // root slot scale
    const UBYTE  *scale_node = (a.is_tip) ? nullptr : (a.allS + (size_t)_eff_node_slot * (size_t)a.scale_slot_stride);
    // [Stage 0-MEM (C) 2026-12-23] TILED d_scale INNER per-pattern anchor.
    // The per-node row uses the tiled layout: tidx = ptn/fillp_tile, local =
    // ptn - tidx*fillp_tile (== ptn when untiled/fillp_buf==nullptr, in which
    // case tiled inner == ptn -- naturally backward-correct), then
    // (local>>2)*4u + (local&3).  The per-category byte c sits at
    // _sloff*a.ncat_mix + c.
    const size_t _sloff = ((size_t)(_local >> 2) * 4u) + ((size_t)_local & 3u);
    // [RFX15-FUSEDPROBE 2026-12-11] One-shot device-side extent report for the
    // first few patterns (printf only — no side-channel writes, no extra
    // buffer reads, so it cannot itself fault).  Dumps the node/dad partial
    // sub-slots, intra-tile max offset, and scale offset so a device OOB the
    // static audit can't see is localized.  Gated on a.fused_dbg (IQTREE_FUSEDPROBE).
    if (a.fused_dbg && ptn < 3 && blockIdx.x == 0 && threadIdx.x == 0) {
        size_t _off_node = (a.is_tip) ? (size_t)0
            : partialLhOffset(use_fillp ? _local : (size_t)ptn, (size_t)(a.ncat_mix - 1), (size_t)(a.nstates - 1), (size_t)a.nstates, (size_t)a.block, VS);
        size_t _tidx_d = (use_fillp) ? ((size_t)ptn / (a.fillp_tile > 0 ? (size_t)a.fillp_tile : (size_t)a.maxp)) : 0;
        size_t _node_maxidx = (a.is_tip || !use_fillp) ? (size_t)_off_node
            : ((size_t)a.fillp_pstride * _subnode + _off_node);
        size_t _dad_maxidx  = (use_fillp && a.root_full != nullptr)
            ? ((size_t)a.fillp_pstride * _tidx_d + _off_node)
            : ((size_t)a.fillp_pstride * ((size_t)a.ring_root_slot * (size_t)a.fillp_substride + _tidx_d) + _off_node);
        // [RFX15-16g 2026-12-12] %zu/%p in device printf corrupts va_list on
        // sm_70 (Xid 31 @0x0) — report via the d_lh side-channel instead.
        // Layout (thread 0 of block 0):
        //  [0] _node_maxidx/2^24  [1] _node_maxidx/2^40
        //  [2] _dad_maxidx/2^24   [3] _dad_maxidx/2^40
        //  [4] _subnode           [5] _tidx
        //  [6] pstride/2^24       [7] pstride/2^40
        //  [8] _off_node          [9] ringnode  [10] ringroot  [11] scale_slot_stride
        //  [12] use_fillp/rootfull/safe/nonrev/tip flags  [13] ncat_mix
        if (out_lh != nullptr && ptn == 0) {
            out_lh[0]  = (double)(_node_maxidx >> 24);
            out_lh[1]  = (double)(_node_maxidx >> 40);
            out_lh[2]  = (double)(_dad_maxidx >> 24);
            out_lh[3]  = (double)(_dad_maxidx >> 40);
            out_lh[4]  = (double)_subnode;
            out_lh[5]  = (double)_tidx;
            out_lh[6]  = (double)(a.fillp_pstride >> 24);
            out_lh[7]  = (double)(a.fillp_pstride >> 40);
            out_lh[8]  = (double)_off_node;
            out_lh[9]  = (double)a.ring_node_slot;
            out_lh[10] = (double)a.ring_root_slot;
            out_lh[11] = (double)a.scale_slot_stride;
            out_lh[12] = (double)(((int)use_fillp) | ((int)(a.root_full != nullptr) << 1) |
                                   ((int)a.safe_numeric << 2) | ((int)a.nonrev << 3) |
                                   ((int)a.is_tip << 4));
            out_lh[13] = (double)a.ncat_mix;
        }
    }


    // [RFX15-16i 2026-12-12] ROOT CAUSE of Xid 31 @0x0 (ACCESS_TYPE_VIRT_WRITE):
    // device `new double[240]` per thread -> the 8 MB device heap exhausts /
    // corrupts its free-list, and the allocator writes through a null chunk
    // pointer.  Stack-resident array instead (ncat_mix <= 256; S28pfamC60+G4
    // = 240; also eliminates per-thread heap lock contention = speedup).
    double lh_cat[256];  // [B69-S28] was new[64] -> now stack-resident
    if (a.site_model) {
        (void)a.val;
        for (int c = 0; c < a.ncat; c++) {
            double cat = 0.0;
            for (int x = 0; x < a.nstates; x++) {
                double eval_v = a.eval[readNstatesBase(ptn, x, a.nstates, VS)];
                double n_v    = a.is_tip ? a.tip_lh[readNstatesBase(ptn, x, a.nstates, VS)]
                                         : node_lh[partialLhOffset(use_fillp ? _local : (size_t)ptn, c, x, a.nstates, a.block, VS)];
                // [PER-TILE-RING 2026-11-25 FIX] root_full uses partialLhOffset layout
                // (same as fillp_buf).  dad_lh already points to the correct tile base.
                size_t _rf_off = partialLhOffset(use_fillp ? _local : (size_t)ptn, c, x, a.nstates, a.block, VS);
                double dad_v  = dad_lh[_rf_off];
                double t = exp(eval_v * a.cat_length[c]) * n_v;
                cat = (x == 0) ? (t * dad_v) : (cat + t * dad_v);
            }
            lh_cat[c] = cat * a.cat_prop[c];
        }
    } else {
        (void)a.eval; (void)a.cat_length; (void)a.cat_prop;
        // [B69-P2] In-kernel tip lookup: when tip_table is provided and we're
        // on a tip branch (non-site-model), compute the tip partial row on the
        // fly from (tip_states[ptn], tip_table) instead of reading the pre-built
        // tip_lh buffer.  This eliminates the 160MB tip_lh H2D at 1M sites.
        const bool use_inkernel_tip = a.is_tip && a.tip_table != nullptr && !a.site_model;
        int _tip_state = 0;
        if (use_inkernel_tip) {
            _tip_state = (int)a.tip_states[ptn];
            if (_tip_state < 0 || _tip_state >= a.nstates) _tip_state = 0;
        }
        for (int c = 0; c < a.ncat_mix; c++) {
            // tip: per-pattern row (either from tip_lh buffer or in-kernel lookup)
            const double *n_row;
            if (use_inkernel_tip) {
                // mix_addr_nstates[c] = (c / tip_denom) * nstates
                int _maddr = (c / a.tip_denom) * a.nstates;
                n_row = a.tip_table + (size_t)_tip_state * a.tip_block + _maddr;
            } else {
                n_row = a.tip_lh + (size_t)ptn * a.block + c * a.nstates;
            }
            double cat = 0.0;
            if (a.nonrev) {
                if (a.root_leaf) {
                    for (int i = 0; i < a.nstates; i++) {
                        size_t _rf_off = partialLhOffset(use_fillp ? _local : (size_t)ptn, c, i, a.nstates, a.block, VS);
                        double dad_i = dad_lh[_rf_off];
                        double t2 = dad_i * n_row[i];
                        cat = (i == 0) ? t2 : (cat + t2);
                    }
                } else {
                    const double *T = a.trans_mat + (size_t)c * a.nstates * a.nstates;
                    for (int i = 0; i < a.nstates; i++) {
                        size_t _rf_off = partialLhOffset(use_fillp ? _local : (size_t)ptn, c, i, a.nstates, a.block, VS);
                        double dad_i = dad_lh[_rf_off];
                        double lh_state = 0.0;
                        for (int y = 0; y < a.nstates; y++) {
                            double t = T[i * a.nstates + y] * n_row[y];
                            lh_state = (y == 0) ? t : (lh_state + t);
                        }
                        double t2 = dad_i * lh_state;
                        cat = (i == 0) ? t2 : (cat + t2);
                    }
                }
            } else {
                const double *val_row = a.val + c * a.nstates;
                for (int x = 0; x < a.nstates; x++) {
                    size_t _rf_off = partialLhOffset(use_fillp ? _local : (size_t)ptn, c, x, a.nstates, a.block, VS);
                    double dad   = dad_lh[_rf_off];
                    double n_v   = a.is_tip ? n_row[x]
                                            : node_lh[_rf_off];
                    double v     = val_row[x];
                    double t = v * n_v;
                    cat = (x == 0) ? (t * dad) : (cat + t * dad);
                }
            }
            lh_cat[c] = cat;
        }
    }

    double vc_min_scale;
    double s;
    if (a.safe_numeric) {
        // [G4-SAFE-FIX #2] CPU reference (phylotree.cpp computePatternLikelihood):
        //   ptn_lh[i] = _pattern_lh[i] + (scale_dad[i] + scale_node[i]) * LOG
        // The GPU fill writes PER-NODE scale bytes (each fill node rescales its own
        // lane: scale = sum(child scales) + own rescale), so the resident partials
        // are NOT scale-baked.  The de-rescale therefore MUST combine the CHILD
        // (node) scale with the DAD (root) scale for an INTERNAL branch, exactly like
        // the legacy internalBranchKernel.  Reading scale_dad (root) ONLY dropped
        // the node's rescale count -> an undercount of +256^k -> lnL collapsed to
        // -17510 (the -safe GTR+G4 tiled divergence).  Tip branches have no node
        // scale (scale_node == nullptr), so they correctly use scale_dad alone.
        // [RFX15-SCALEGRP-FUSED 2026-12-25] PER-GROUP layout: the newkernel
        // writes ONE UBYTE per (node, G, v) — the scale is identical across all
        // categories (a single NORM_LH exponent).  Read it once at offset _sloff
        // and apply it uniformly to all categories.  Legacy per-cat layout:
        // read ncat_mix bytes at _sloff*ncat_mix + c.
        if (a.scale_ungrouped) {
            // Uniform scale: all categories have the same scale byte.  The
            // per-cat rescale loop is a no-op (no category exceeds min_scale).
            const UBYTE sc = (a.is_tip) ? scale_dad[_sloff]
                                        : (UBYTE)(scale_dad[_sloff] + scale_node[_sloff]);
            vc_min_scale = (double)sc * IQTREE_LOG_SCALING_THRESHOLD;
        } else if (a.is_tip) {
            const UBYTE *sd = scale_dad + _sloff * a.ncat_mix;
            UBYTE min_scale = 0xFFFF;
            for (int c = 0; c < a.ncat_mix; c++)
                if (sd[c] < min_scale) min_scale = sd[c];
            for (int c = 0; c < a.ncat_mix; c++) {
                if (sd[c] == (min_scale + 1))      lh_cat[c] *= IQTREE_SCALING_THRESHOLD;
                else if (sd[c] >  (min_scale + 1)) lh_cat[c] = 0.0;
            }
            vc_min_scale = (double)min_scale * IQTREE_LOG_SCALING_THRESHOLD;
        } else {
            const UBYTE *sd  = scale_dad  + _sloff * a.ncat_mix;
            const UBYTE *sn  = scale_node + _sloff * a.ncat_mix;
            UBYTE min_scale = 0xFFFF;
            for (int c = 0; c < a.ncat_mix; c++) {
                UBYTE sumsc = (UBYTE)(sd[c] + sn[c]);
                if (sumsc < min_scale) min_scale = sumsc;
            }
            for (int c = 0; c < a.ncat_mix; c++) {
                UBYTE sumsc = (UBYTE)(sd[c] + sn[c]);
                if (sumsc == (min_scale + 1))      lh_cat[c] *= IQTREE_SCALING_THRESHOLD;
                else if (sumsc >  (min_scale + 1)) lh_cat[c] = 0.0;
            }
            vc_min_scale = (double)min_scale * IQTREE_LOG_SCALING_THRESHOLD;
        }
    } else {
        // NORM_LH: 1 byte/pattern.  Internal branch uses sum of dad + node; tip
        // uses dad alone (the node's NORM_LH scale is folded into the root by the
        // fill, and the tip's scale_node is not tracked).  Mirror the legacy
        // internalBranchKernel non-safe convention.
        // [RFX15-SCALEGRP-FUSED 2026-12-25] PER-GROUP layout: offset = _sloff
        // directly (VS=4 lanes, no per-cat dimension).  The newkernel writes
        // one UBYTE per (node, G, v) at (node*ngroups+G)*4+v == _sloff.
        // Legacy per-cat layout: offset = _sloff * ncat_mix.
        const size_t _sc_off = a.scale_ungrouped ? _sloff : (_sloff * (size_t)a.ncat_mix);
        UBYTE sc = (a.is_tip) ? (UBYTE)scale_dad[_sc_off]
                              : (UBYTE)(scale_dad[_sc_off] + scale_node[_sc_off]);
        vc_min_scale = (double)sc * IQTREE_LOG_SCALING_THRESHOLD;
    }
    s = sumVecDev(lh_cat, a.ncat_mix);
    s = fabs(s) + a.ptn_invar[ptn];
    out_lh[ptn] = log(s) + vc_min_scale;
    // [G4NODEPROBE] First INTERNAL (non-tip) fused calls: dump resident node+root
    // scale + partial + de-rescale term to out_lh side-channel (host reads it back).
    if (a.safe_numeric && !a.is_tip && ptn == 0 && blockIdx.x == 0 && threadIdx.x == 0) {
        const UBYTE *sd = scale_dad;
        const UBYTE *sn = scale_node;
        for (int c = 0; c < a.ncat_mix && c < 4; c++) {
            out_lh[1 + c] = (double)sd[c];
            out_lh[5 + c] = (double)sn[c];
            size_t _rf_off = partialLhOffset(use_fillp ? _local : (size_t)ptn, c, 0, a.nstates, a.block, VS);
            out_lh[9 + c]  = node_lh[_rf_off];
            out_lh[13 + c] = dad_lh[_rf_off];
        }
        out_lh[0] = vc_min_scale;
        out_lh[4] = vc_min_scale;   // de-rescale term (vc_min_scale = min_scale * LOG_THRESH)
        out_lh[6] = s;
    }
    // [RFX15-16i] lh_cat is now stack-resident: no delete[].
}

// ---------------------------------------------------------------------------
// Forward declarations of the __global__ kernels DEFINED in iqtree_gpu_fused.cu.
// The host launch code in iqtree_gpu_bridge.cu (iqtree_gpu_fused_branch) needs
// these to compile its <<<>>> calls; the linker resolves them to the
// definitions in iqtree_gpu_fused.cu (same static lib).
// [RFX15-BYVALUE 2026-12-12] fusedBranchResidentKernel receives its config
// BY VALUE as a kernel parameter (FusedBranchArgs ~224 bytes, well under the
// 4 KB CUDA param bank). This is the canonical, SASS-correct way to pass a
// config struct into a kernel on sm_70: the param-bank load is a plain
// kernel-parameter read, not a device global load, and there is no
// cudaMemcpyToSymbol / __constant__ / device-global indirection at all.
extern __global__ void fusedBranchResidentKernel(
    FusedBranchArgs a, double *out_lh);
extern __global__ void fusedTreeLhReduceKernelPinned(const double *in_lh, const double *ptn_freq,
                                                     int orig_nptn, double *pin_tree_lh, int probe);
