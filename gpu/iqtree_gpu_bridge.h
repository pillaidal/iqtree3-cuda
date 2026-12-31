#ifndef IQTREE_GPU_BRIDGE_H_
#define IQTREE_GPU_BRIDGE_H_
// [CBLAS3-BUILD-FIX 2026-12-25] nvcc -x cu rejects extern "C++" linkage specs.
// When compiled as CUDA, suppress the linkage spec (we only need the struct
// definitions, not the function declarations, in the .cu translation unit).
#ifdef __CUDACC__
#define EXTERN_CPP
#else
#define EXTERN_CPP extern "C++"
#endif

// Host-side bridge for the GPU per-pattern Felsenstein pruning-likelihood
// accumulation (SITE_MODEL / site-specific model path).
//
// This header is deliberately CUDA-free so the normal (non-CUDA) build of
// tree/ can #include it without seeing any CUDA types.  It declares the
// EXTERN_CPP entry point implemented in gpu/iqtree_gpu_bridge.cu.
//
// Call convention: the dispatcher (tree/phylotreeavx.cpp, when
// params->kernel_gpu is set AND the active kernel is the SAFE_NUMERIC
// site-model one) overrides
//     computeLikelihoodBranchPointer = &PhyloTree::computeLikelihoodBranchGPU;
// and PhyloTree::computeLikelihoodBranchGPU (tree/phylotree_gpu.cpp) first
// fills node/dad/tip partial likelihoods on the CPU SIMD path, then hands the
// final per-pattern accumulation to iqtree_gpu_branch_likelihood() below.
//
// DESIGN (pure pointer): the entry point below takes ONLY raw pointers and
// integer sizes.  It performs NO C++ member access at all, so it compiles
// cleanly under nvcc and needs no friend access to PhyloTree / PhyloNeighbor.
// All the IQ-TREE member access (reading the private partial_lh / scale_num
// arrays and writing back _pattern_lh / _pattern_scaling) happens in the
// PhyloTree member function that calls this bridge.
//
// Return value: true if the GPU produced the result (out_tree_lh holds the
// tree log-likelihood, pattern_lh_out and pattern_scaling_out are filled);
// false if the GPU path could not run (no CUDA build, alloc failure, or
// missing/invalid pointer) -- the caller MUST fall back to the CPU SIMD path.

#include <cstddef>
#include <cstdint>
#include <vector>

// [RFX15-DBG 2026-12-11] Central verbose-diagnostics gate.  Returns true only
// when IQTREE_GPU_DEBUG is set to a truthy value (default OFF).  Declared here
// (CUDA-free) so both the bridge (gpu/iqtree_gpu_bridge.cu) and the tree
// layer (tree/phylotree_gpu.cpp) can gate their [V12*]/[RFX15*]/[PERTILE*]/
// [DTL-*]/[FILLCALL]/[FILLALLOC]/[ROOTCOPY]/[STAGE1]/[MWRES-TILE]/[KTIM]/
// [NOB50CPU] stderr prints behind a single, default-off switch for clean
// benchmark / release runs.  Implemented in iqtree_gpu_bridge.cu.
#ifndef IQTREE_GPU_BRIDGE_DBG_DECLARED
#define IQTREE_GPU_BRIDGE_DBG_DECLARED
bool iqtree_gpu_dbg();
#endif

// UBYTE is IQ-TREE's per-pattern scaling counter type
// (see tree/phylonode.h: `typedef unsigned short UBYTE;`).
typedef unsigned short UBYTE;

// Per-node fill task descriptor (see FillNodeTask in iqtree_gpu_bridge.cu).
// node_type: 0=tip-tip, 1=tip-internal, 2=internal-internal, 3=multifurcating.
// internal_a/b are post-order node indices (slot in all_partials/scale);
// leaf_a/b are leaf slots (rows in leaf_partials); echild_a/b are echildren
// chunk indices.  num_children/first_child are used only for multifurcating.
struct FillNodeTask {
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

// Per-child descriptor for multifurcating nodes. kind: 0=internal,1=leaf.
struct FillChildDesc {
    int kind;
    int internal_idx;
    int leaf_slot;
    int echild_chunk;
};

// Run the per-pattern Felsenstein pruning-likelihood accumulation on the GPU.
//
// Arguments (all raw pointers; no IQ-TREE members are touched here):
//   is_tip           : tip-dad case (true) vs internal-internal case (false)
//   tip_lh           : tip partial for this dad leaf (is_tip=true only).
//                       SITE-model layout: PATTERNS-INDEXED, per-taxon block of
//                       max_orig_nptn * nstates doubles (the host has already
//                       applied the per-taxon offset: &tip_partial_lh[id*mem_size]).
//                       Pattern p holds nstates values at p*nstates, lane-
//                       interleaved within each VS-wide pattern group.  This
//                       matches the active CPU SITE_MODEL path, which reads
//                       &tip_partial_lh[dad->id*(max_orig_nptn*nstates)+ptn*nstates].
//   node_lh          : node_branch->partial_lh  (is_tip=false only),
//                       [orig_nptn * block]
//   dad_lh           : dad_branch->partial_lh   (both cases),
//                       [orig_nptn * block]
//   scale_dad        : dad_branch->scale_num    (both cases),
//                       [orig_nptn * ncat_mix]
//   scale_node       : node_branch->scale_num   (is_tip=false only),
//                       [orig_nptn * ncat_mix]
//   eval             : model->getEigenvalues()  [max_orig_nptn * nstates]
//   cat_length       : [ncat]  (site_rate->getRate(c) * dad_branch->getLength(c))
//   cat_prop         : [ncat]  (site_rate->getProp(c))
//   ptn_invar        : [nptn]  invariant-site contribution per pattern
//   ptn_freq         : [nptn]  pattern frequency
//   nstates          : number of states (aln->num_states)
//   ncat             : number of rate categories (site_rate->getNRate())
//   ncat_mix         : ncat (fused) or ncat * nmixtures
//   block            : ncat_mix * nstates
//   orig_nptn        : number of observed patterns (aln->size())
//   max_orig_nptn    : orig_nptn rounded up to Vec4d::size()
//   save_log_value   : unused by the bridge (per-pattern log-LH is the same
//                       either way); the member function decides the exact
//                       _pattern_lh / _pattern_scaling write-back convention.
//   pattern_lh_out   : [orig_nptn] OUT per-pattern log-LH (log(lh)+scale)
//   pattern_scaling_out: [orig_nptn] OUT per-pattern vc_min_scale; pass
//                       nullptr if save_log_value (then it is not filled)
//   out_tree_lh      : OUT tree log-likelihood (sum over patterns of
//                       ptn_freq[ptn] * log-LH[ptn])
EXTERN_CPP bool iqtree_gpu_branch_likelihood(
    bool           is_tip,
    bool           site_model,   // model_factory->model->isSiteSpecificModel()
    bool           safe_numeric, // true => per-category scale_num (ncat_mix bytes/ptn) + rescale; false => 1 byte/ptn, no rescale
    const double * tip_lh,
    const double * node_lh,
    const double * dad_lh,
    const UBYTE  * scale_dad,
    const UBYTE  * scale_node,
    const double * eval,
    const double * cat_length,
    const double * cat_prop,
    const double * ptn_invar,
    const double * ptn_freq,
    const double * val,           // [ncat_mix*nstates] branch transition factor
    const double * trans_mat,     // [ncat_mix*nstates*nstates] nonrev transition matrix (nullable)
    bool           nonrev,        // true => use trans_mat instead of val
    bool           root_leaf,     // true => nonrev root-leaf tip (skip T; tip_row = freq*prop)
    size_t         nstates,
    size_t         ncat,
    size_t         ncat_mix,
    size_t         block,
    size_t         orig_nptn,
    size_t         max_orig_nptn,
    size_t         vector_size,   // SIMD width (4) used by the CPU fill
    bool           save_log_value,
    double *       pattern_lh_out,
    double *       pattern_scaling_out,
    double *       out_tree_lh,
    // [B69-S28] In-kernel tip lookup (optional; mirrors iqtree_gpu_fused_branch).
    // When tip_table != nullptr AND tip_states != nullptr AND is_tip AND
    // !site_model, tipBranchKernel computes the per-pattern tip row on-device
    // from   row = tip_table[tip_states[p]*tip_block + (c/tip_denom)*nstates]
    // instead of reading the (previously required) flat max_orig_nptn*block
    // tip_lh buffer (which would be OOB when tip_lh is the shared
    // tip_partial_lh state-row table).  tip_table is the nstates*tip_block
    // state table; tip_states is orig_nptn bytes.
    const double *       tip_table,
    const unsigned char *tip_states,
    int                  tip_block,
    int                  tip_denom);

// [B69-P1] RESIDENT FUSED BRANCH ACCUMULATION.
// Reads the internal-node partials/scales DIRECTLY from the resident device
// buffers (d_allP / d_scale) written by a prior iqtree_gpu_fill() call, and the
// (tiny) tip partial from the H2D'd tip_lh.  Returns ONLY the scalar tree lnL
// (+ optional resident root partial/scale), so the ~1.69 GB all-nodes D2H +
// host writeback that iqtree_gpu_branch_likelihood() requires is never done.
//
//   node_slot      : GPU internal slot of the branch's near node (!is_tip); -1 for tip.
//                    Slot k = partial of the kth internal fill node (post-order);
//                    the ROOT lives in slot num_internal.
//   num_internal   : number of internal slots (root slot index = num_internal).
//   root_partial_out / root_scale_out : nullable; when non-null the resident
//                    root partial/scale (slot num_internal) is D2H'd.
// Returns true on success (out_tree_lh set), false otherwise (caller falls
// back to the CPU branch path).  Built without CUDA -> always false.
EXTERN_CPP bool iqtree_gpu_fused_branch(
    bool           is_tip,
    bool           site_model,
    bool           safe_numeric,
    const double * tip_lh,
    const double * eval,
    const double * cat_length,
    const double * cat_prop,
    const double * ptn_invar,
    const double * ptn_freq,
    const double * val,
    const double * trans_mat,
    bool           nonrev,
    bool           root_leaf,
    int            node_slot,
    size_t         num_internal,
    size_t         nstates,
    size_t         ncat,
    size_t         ncat_mix,
    size_t         block,
    size_t         orig_nptn,
    size_t         max_orig_nptn,
    size_t         vector_size,
    bool           save_log_value,
    double *       pattern_lh_out,
    double *       pattern_scaling_out,
    double *       root_partial_out,
    UBYTE *        root_scale_out,
    double *       out_tree_lh,
    // [B69-P2] In-kernel tip lookup (optional; when tip_table and tip_states
    // are non-null AND is_tip AND !site_model, the kernel dereferences the
    // tip_partial_lh state table itself instead of the pre-built tip_lh,
    // eliminating the large per-call tip_lh H2D.  Pass nullptr to fall back.)
    const double * tip_table,
    const unsigned char * tip_states,
    int            tip_block,
    int            tip_denom);

// Internal-internal branch-log-likelihood FIRST/SECOND DERIVATIVE (joint model).
// Offloads the per-pattern dotProductTriple accumulation of
// computeLikelihoodDervGenericSIMD to the GPU.  Returns true on success
// (out_df / out_ddf = ptn_freq-weighted first / second derivative of log-LH
// w.r.t. the branch length); false if CUDA is unavailable or any input is
// short (caller falls back to the CPU derv kernel).  `theta` is the
// RESCALED node*dad product buffer (PhyloTree::theta_all, written by the CPU
// fill computeLikelihoodBufferGenericSIMD) and `buffer_scale` is
// PhyloTree::buffer_scale_all; both are H2D'd verbatim so the GPU kernel
// matches the CPU derv bit-for-bit.  val0/val1/val2 are the per-(category,
// state) coefficient vectors built by the caller (val0=exp(cof*len)*prop,
// val1=cof*val0, val2=cof*val1).  `mem_size` is the theta_all row count
// (get_safe_upper_limit(orig_nptn)), which may exceed orig_nptn.
EXTERN_CPP bool iqtree_gpu_branch_derv(
    const double * theta,        // theta_all
    const double * buffer_scale, // buffer_scale_all (nullable, unused for df/ddf)
    const double * val0,
    const double * val1,
    const double * val2,
    const double * ptn_invar,
    const double * ptn_freq,
    size_t         nstates,
    size_t         ncat,
    size_t         ncat_mix,
    size_t         block,
    size_t         mem_size,
    size_t         orig_nptn,
    size_t         vector_size,
    bool           safe_numeric,
    double *       out_df,
    double *       out_ddf,
    uint64_t       theta_gen,
    // [P1-1 PHASE 2] Site-model derv inputs.  All four are nullptr for the
    // non-site path (the kernel uses the caller-built val0/val1/val2).  For
    // site models the per-pattern eigen row lives in `eval_per_ptn`
    // (ModelSet lane-interleaved, base ptn*nstates), rate[c]/cat_prop[c] are
    // the shared rate-heterogeneity vectors (site_rate->getRate/ getProp),
    // and `len_cat` is the per-category branch-length vector
    // dad_branch->getLength(c) (raw length for non-mixlen, lengths[c] for
    // PhyloNeighborMixlen) — matching the round-level frombuffer which uses
    // site_rate->getRate(c)*current_it->getLength(c).  When any of these is
    // non-null the site early-return path is taken and val0/val1/val2 are
    // ignored.
    const double * eval_per_ptn,
    const double * rate,
    const double * cat_prop,
    const double * len_cat);

// Score a topology/branch-length by re-reducing the theta_all buffer that the
// derv Newton fill already wrote (PhyloTree::computeLikelihoodFromBuffer).  This
// is the per-pattern hot reduction called once per NNI candidate.  Reuses the
// rescaled node*dad product (theta) + buffer_scale_all + a host-built val0
// (branch transition factor per (category,state)) and returns the total weighted
// log-LH (out_tree_lh) and optionally the per-pattern scaled log-LH (out_pattern_lh,
// may be null).  Returns false on CUDA failure (caller falls back to the CPU
// FromBuffer kernel).  Reversible, non-site-model, ASC_NONE, observed-patterns
// only -- the caller must decline to GPU in every other case.
EXTERN_CPP bool iqtree_gpu_from_buffer(
    const double * theta,        // theta_all (rescaled node*dad product)
    const double * buffer_scale, // buffer_scale_all (per-ptn log-scale, already *LOG_SCALING_THRESHOLD)
    const double * val0,         // [ncat_mix*nstates] exp(cof*len)*prop
    const double * ptn_invar,
    const double * ptn_freq,
    size_t         nstates,
    size_t         ncat_mix,
    size_t         block,
    size_t         mem_size,     // theta_all length / block (>= orig_nptn, SIMD-padded)
    size_t         orig_nptn,
    size_t         vector_size,
    double *       out_pattern_lh,   // optional [orig_nptn]; null to skip
    double *       out_tree_lh);     // OUT scalar: total weighted log-LH

// Run the entire post-order Felsenstein-pruning FILL of the branch subtree on
// the GPU (HKY+G4, non-site-model, NORM_LH, FMA=true).  Mirrors the CPU
// computePartialLikelihoodGenericSIMD across every node of traversal_info and
// leaves the ROOT's partial_lh + scale_num in out_* so the caller can feed
// them into iqtree_gpu_branch_likelihood().
//
// Returns true on success (root partial + scale written), false if CUDA is
// unavailable / a buffer is short / a launch fails -- the caller MUST fall
// back to the full CPU kernel.
// Obtain a reusable PINNED host buffer of at least `bytes` for the CPU to
// build the per-leaf partial-likelihood blob into before handing it to
// iqtree_gpu_fill().  A plain-heap (pageable) ~1.1 GiB buffer for the leaf
// partials collides with cudaMalloc'd device memory in the (UVA) virtual
// address space and the kernel faults reading it ("page not present") once
// the driver maps device segments.  A pinned buffer lives in the CUDA-managed
// host region and avoids that collision.  Returns nullptr if allocation fails
// (caller then falls back to the CPU fill).
EXTERN_CPP double * iqtree_gpu_leaf_stage(size_t bytes);

// ---------------------------------------------------------------------------
// Cross-call FILL input cache (2026-11-11 perf).
//
// During Newton-Raphson parameter optimization (and NNI tree search) the
// FILL leaf blob is rebuilt + re-uploaded on EVERY gpuRunFill call even
// though the (leaf branch lengths, model eigen values/vectors, rate-category
// rates, tip partials, observed states) that determine it are often
// unchanged between calls.  The bridge caches the device leaf/echild buffers
// keyed on a fingerprint of exactly those inputs; when the fingerprint is
// unchanged the builder skips its host build and the bridge skips the
// (potentially ~1 GiB) H2D.
//
// Usage from the builder (tree/phylotree_gpu.cpp):
//   1. Before building, compute a FillCacheKey from the current tree/model.
//   2. Call iqtree_gpu_fill_cache_check(key):
//        - true  -> device buffers already fresh; skip host build, call
//                   iqtree_gpu_fill(..., skip_uploads=true).
//        - false -> build the leaf blob + echild blob into the pinned
//                   staging buffer (iqtree_gpu_leaf_stage), call
//                   iqtree_gpu_fill(..., skip_uploads=false), then call
//                   iqtree_gpu_fill_cache_commit(key, leaf_bytes, ec_bytes).
// ---------------------------------------------------------------------------
struct FillCacheKey {
    size_t   maxp, ncat_mix, num_leaves, num_ec, SU1, block, nstates, leaf_stride;
    const void *leaf_evec;   // model eigenvectors pointer
    const void *leaf_eval;   // model eigenvalues pointer
    const void *tip;         // self->tip_partial_lh pointer
    uint64_t   length_sig;   // FNV-1a of leaf-edge branch lengths (per-cat)
    uint64_t   rate_sig;     // FNV-1a of rate-category rates (getRate(c))
    uint64_t   state_sig;    // FNV-1a of observed state rows (leaf_states)
    uint64_t   evec_sig;     // FNV-1a of model eigenvectors (safe_upper*nstates doubles)
    uint64_t   eval_sig;     // FNV-1a of model eigenvalues (safe_upper*nstates doubles)
    // [RFX15-GAMMA-FP 2026-12-07] Hash of the gamma shape + invar proportion.
    // The gamma shape changes the rate-category rates in place, but the
    // rate_sig above (which hashes getRate(c)) was NOT catching the change
    // because getRate() returned the same values (the rates[] buffer was
    // not yet recomputed when the fingerprint was taken).  Adding the
    // gamma shape + invar directly to the key ensures a MISS whenever
    // computeRates() runs with a new shape.
    uint64_t   gamma_shape_bits;   // raw bits of gamma shape (0 if no gamma)
    uint64_t   invar_bits;         // raw bits of invar proportion (0 if no I)
    // [RFX15-TIPSTALE 2026-12-07] Content fingerprint of tip_partial_lh (the
    // raw tip state rows).  It changes IN PLACE (same pointer) when the CPU
    // recomputes it after a length/model change, and the leaf blob + the
    // ROOT-lnLR tipfreq table are derived from it -- so a HIT without this
    // content hash served stale tip rows (the codon KILLSPIN oscillation).
    uint64_t   tip_sig;            // content fingerprint of tip_partial_lh
    // [F1B-KEY-WM-RATES 2026-12-30] LIVE mixture-weight + rate-category
    // fingerprint (FNV-1a over W_c = site_rate->getProp(c%ncat) *
    // model->getMixtureWeight(c/denom), c in 0..ncat_mix-1, plus the raw
    // site-rate vector).  BFGS ('Estimate model parameters') mutates the
    // weights / gamma alpha IN PLACE (ModelMixture::prop[c] / site_rate
    // props), so this fingerprint is the only field of the key that changes
    // on a weights-only BFGS trial -> forces a fill-cache MISS -> fresh
    // eager nk_upload_inputs H2D -> no stale d_echild/d_inv_evec/d_tipfreq
    // served to the F1B CUDA-graph path.
    uint64_t   wm_sig;
    // [RFX15-BUFCACHE-ID 2026-12-08] Tree-identity + model-identity tokens.
    // The cache is a PROCESS-LEVEL global (g_buf_cache).  Keying only on
    // model-content + shape fingerprints lets two DISTINCT trees that share
    // geometry false-HIT each other's device buffers: (a) ModelFinder (-m
    // MF/MFP) iterates candidate models that can share nstates/ncat_mix and
    // collide on the eigen/rate fingerprints across the switch (RC97 CUDA
    // poison from a stale buffer); (b) partitions (-p) are distinct PhyloTree*
    // instances (SIGSEGV in iqtree_gpu_fill from reusing another partition's
    // buffers).  Keying on the PhyloTree* identity + a model-identity
    // fingerprint forces a MISS (re-bind / re-alloc) on any tree or model
    // switch.  tree_ptr = self (PhyloTree*); model_id_sig = FNV-1a of the
    // model name (stable identity; content sigs already in the key).
    const void *tree_ptr;           // self (PhyloTree*) identity
    uint64_t   model_id_sig;        // FNV-1a of model name (0 = unnamed)
    // [RFX15-S2-TOPO 2026-12-23] Topology-generation counter (incremented by
    // doNNI on every real NNI move).  Forces a clean fill-cache MISS after a
    // topology change WITHOUT a full cache invalidate (which used to trigger a
    // ~38.9 ms echild H2D + ~13.2 ms d_allP memset on the next fill).  A
    // sequence of internal-branch Newton steps on the SAME topology keeps the
    // same topogen_sig -> still HITs.  See gpu/iqtree_gpu_bridge.cu
    // (g_buf_cache.fill_key_topogen_sig) + tree/phylotree_gpu.cpp (the global
    // counter + gpu_invalidate_fill_cache_on_topology_change).
    uint64_t   topogen_sig;
};

// True iff the device leaf-partials + echildren buffers already hold data
// for this exact fingerprint (i.e. the previous call with this fingerprint
// successfully H2D'd them).
EXTERN_CPP bool iqtree_gpu_fill_cache_check(const FillCacheKey &k);

// Record that the device buffers now hold data for `k`.  Call AFTER
// iqtree_gpu_fill(..., skip_uploads=false) returns true.  `leaf_bytes` and
// `ec_bytes` are informational (the bridge sizes the device buffers from the
// geometry, not these sizes, so they only matter for diagnostics).
EXTERN_CPP void iqtree_gpu_fill_cache_commit(const FillCacheKey &k,
                                               size_t leaf_bytes, size_t ec_bytes);

// Invalidation (called by the bridge's destructor; also callable by the
// builder after a NNI move that changes the tree topology, since the
// fingerprint's shape keys would catch it but being explicit is safer).
EXTERN_CPP void iqtree_gpu_fill_cache_invalidate();

// [RFX15-S2-TOPO 2026-12-23] Read the current topology-generation counter
// (bumped by doNNI on every real NNI move).  Callers stamp the value into
// FillCacheKey.topogen_sig so a topology change forces a clean fill-cache
// MISS without a full cache invalidate (which used to trigger a redundant
// ~38.9 ms echild H2D + ~13.2 ms d_allP memset on the next fill).  Defined
// in tree/phylotree_gpu.cpp (the same TU that builds the FillCacheKey
// fingerprint in gpuRunFill).
EXTERN_CPP uint64_t iqtree_gpu_fill_cache_topogen();

// Host-side helpers the builder uses to compute the fingerprint.  Each does
// a single pass over its input.
EXTERN_CPP uint64_t iqtree_fill_hash_branch_lengths(
    const double *lengths_per_leaf_per_cat, size_t num_leaves, size_t ncat);
EXTERN_CPP uint64_t iqtree_fill_hash_rate_categories(const double *rates, size_t ncat);
EXTERN_CPP uint64_t iqtree_fill_hash_state_rows(
    const unsigned char *const *state_rows, size_t num_leaves, size_t maxp);
// Generic FNV-1a over raw memory (for eigen arrays, etc.)
EXTERN_CPP uint64_t iqtree_fill_hash_mem(const void *p, size_t n);
// [F1B-KEY-WM-RATES 2026-12-30] FNV-1a over a double array with a DISTINCT
// salt (so the hash of a weight/rate table cannot collide with the
// iqtree_fill_hash_mem fingerprint of an eigen array of the same bytes).
EXTERN_CPP uint64_t iqtree_fill_hash_weighted(const double *p, size_t n);

EXTERN_CPP bool iqtree_gpu_fill(
    const FillNodeTask  *tasks,          // [num_nodes] post-order, root last
    const FillChildDesc *children,       // [num_children] (multifurcating)
    const double *echildren,             // [num_echild_chunks*block*nstates]
    const double *leaf_partials,         // [num_leaves*leaf_row_stride*block]
    const unsigned char *leaf_states,    // [num_leaves*max_orig_nptn] observed state per (leaf, pattern)
    const double *inv_eigenvectors,      // [safe_limit*nstates*nstates]
    const double *ptn_invar,             // [max_orig_nptn]
    double *root_partial_lh,             // out: [max_orig_nptn*block]
    UBYTE      *root_scale,              // out: [max_orig_nptn]
    double *all_partials,                // out (nullable): [num_internal*max_orig_nptn*block];
                                         //        all_partials[k] is the partial of internal
                                         //        slot k (k==0..num_internal-1); slot
                                         //        num_internal is the ROOT (-> root_partial_lh).
    UBYTE      *all_scales,              // out (nullable): [num_internal*max_orig_nptn]
    size_t nstates, size_t ncat_mix, size_t block, size_t max_orig_nptn,
    size_t num_nodes, size_t num_internal, size_t num_leaves,
    size_t num_echild_chunks, size_t safe_limit,
    size_t leaf_row_stride,              // per-leaf row stride = (STATE_UNKNOWN+1)
    size_t denom,                        // ncat (gamma) or 1 (fused mixture); inv-evec base = (c/denom)*safe_limit*nstates
    // ---- Site-model (PMSF/MUTSEL): nullptr/0 when not a site model ----
    bool site_model,
    const double *eval_per_ptn,          // [max_orig_nptn*nstates] lane-interleaved (ModelSet layout)
    const double *evec_per_ptn,          // [max_orig_nptn*nstates*nstates]
    const double *inv_evec_per_ptn,      // [max_orig_nptn*nstates*nstates]
    const double *len_children,          // [num_nodes*2*ncat] per-node [left;right] per-cat branch lengths
    const double *leaf_partials_site,    // [num_leaves*max_orig_nptn*nstates] per-pattern per-leaf tip partials
    size_t ncat,                         // rate categories (== ncat_mix for site models)
    bool skip_uploads,                   // true: skip leaf+echild H2D (cache hit)
    // ---- Depth-level batching: precomputed grouping of tasks by depth level.
    // depth_task_list is a flat [num_nodes] array of task indices grouped by
    // level (level d occupies [depth_level_starts[d], depth_level_starts[d+1])).
    // depth_levels is the number of levels; 0 => legacy per-node launch loop.
    // All three may be nullptr/0 to keep the legacy per-node behavior.
    const int *depth_task_list,          // [num_nodes] task indices grouped by level
    const int *depth_level_starts,       // [depth_levels+1]; nullptr when depth_levels==0
    int        depth_levels,             // number of depth levels (0 => disabled)
    // ---- [B5 PERF] Path-only D2H: only read back these slots ----
    // When path_nodes is non-null, only the listed slot indices are read
    // back from device to host (plus the root slot num_internal).  This
    // reduces the all_partials D2H from num_internal*stride doubles to
    // npath*stride (e.g. 72*16000 -> 7*16000 = 9x less traffic).
    const int  *path_nodes,              // [npath] slot indices; nullptr => read all
    int         npath,
    // [AB2023-G4FIT 2026-11-24] Host all_partials capacity in DOUBLES (NOT the
    // device d_allP size).  The no-path FULL all-nodes D2H writes num_nodes*stride
    // doubles into all_partials[raw_idx*stride]; when the host buffer is the
    // ring-predicted 1-slot minimum (the -te G4 full-traversal call, whose only
    // consumer reads the GPU-resident d_allP/d_scale directly), that write OOB's
    // -> SIGSEGV.  The bridge uses this to skip the full D2H when the host
    // buffer cannot hold num_nodes*stride doubles.  Pass 0 to disable the
    // guard (legacy behavior: always run the full D2H).
    size_t host_allp_doubles = 0,
    // [SAFE-NUMERIC-FIX 2026-11-26] Must match iqtree_gpu_fused_branch's
    // safe_numeric so the scale slot stride (maxp vs maxp*ncat_mix) is
    // identical.  Previously hardcoded to false, causing non-dominant
    // mixture categories to underflow to denormals/zero.
    bool safe_numeric = false,
    // [BUG2-INCREMENTAL 2026-11-26] For incremental dirty-path fills under an
    // active identity ring, the dirty node's FULL-TREE ring slot (== its
    // node_id under identity).  -1 => normal slot_ring[num_nodes-1] path.
    int root_full_ring_slot = -1,
    // [V12P 2026-11-26] For multi-node incremental fills, the canonical
    // full-tree raw slot for each in-traversal task.  nullptr => no remapping.
    const int *task_full_rawslots = nullptr,
    // [V12AL-ROOTLNLR 2026-11-28] Per-pattern frequency weights (host [maxp],
    // GLOBAL ptn).  When non-null and the fill is tiled, the per-tile ROOT-lnL
    // reduce accumulates out_lh[ptn]*ptn_freq[ptn] into a single host scalar
    // (read back via iqtree_gpu_root_total_lnl()).  nullptr disables the
    // reduce (root_total_lnl_valid stays false) -- used by site-model fills.
    const double *ptn_freq = nullptr,
    // [V12AL-ROOTLNLR-VAL 2026-11-28] Branch state-frequency factors (vc_val,
    // host [ncat_mix*nstates]) for the per-tile ROOT-lnL reduce's weighted
    // dot over states (matches the CPU mixture root, phylokernelmixture.h
    // L977).  nullptr => all-ones weight (site-model/nonrev fallback).
    const double *val = nullptr,
    // [ROOTLNLR-TIPFREQ 2026-11-28] RAW tip state-frequency table for the
    // per-tile ROOT-lnL reduce's use_tip (TIPINTERNAL root) path.  The CPU
    // mixture root (phylokernelmixture.h L779-840) scores the tip with the
    // BARE tip_partial_lh state row (NO E^len on the tip branch):
    //     lh_node[c,x] = vc_val[c,x] * tip_partial_lh[state*tip_block +
    //                                          m*nstates + x]
    // The GPU leaf blob (phylotree_gpu.cpp L1662/L1701) stores the
    // E^len-applied tip partial (correct for FILL tasks), so the reduce must
    // NOT read the blob for the tip.  This table is the RAW tip row, laid out
    // [state * nstates * nmix + m * nstates + x] (exactly tip_partial_lh's
    // non-site-model state-row table, [SU1 * nstates * nmix] doubles).  The
    // per-pattern observed state comes from a.leaf_states (already on device);
    // the mixture index m = c/denom (denom is a.leaf_denom on device).
    // nullptr => fall back to the (wrong) leaf blob (kept only for the
    // non-tip / site-model paths, which never use the tip table).
    const double *tipfreq = nullptr,
    // [ROOTLNLR-TIPFREQ 2026-11-28] Number of mixture components (host
    // getNMixtures()) used to address the tipfreq table as
    // [state*nstates*nmix + m*nstates + x].  The host builds the table to this
    // exact width, so the device and host agree on nmix.  0 => treated as 1.
    int tipfreq_nmix = 0,
    // [RFX15-ROOTTRANS 2026-12-03] Nonrev scored-edge transition matrix
    // (host [ncat_mix*nstates*nstates], prop*freq folded in). The per-tile
    // ROOT-lnL reduce's use_tip path needs T_c[x,st] to apply to the bare
    // one-hot tip row (the reduce cannot rely on val_vec under nonrev).
    // nullptr under rev.
    const double *root_trans_mat = nullptr,
    // [RFX15-SCOREDTIP 2026-12-03] The SCORED tip's leaf slot (0-based in the
    // leaf_states/leaf_slot map) for the use_tip ROOT-lnL reduce's st/tf.  For
    // a 3-neighbor root (one internal + two leaf children), the scored tip is
    // the root task's info.dad (== orig_dad == current_it_back->node), which is
    // DISTINCT from leaf_a (the OTHER leaf child).  The reduce dots
    // w (scored-edge E^len, from orig_dad) * tipfreq[state_scored] * node-40
    // partial, so st/tf MUST come from the scored tip's slot, not leaf_a.
    // -1 => fall back to leaf_a (legacy, WRONG for 3-neighbor scored roots).
    int root_scored_leaf_slot = -1,
    // [RFX15-SCOREDTIPFIX 2026-12-03] The SCORED tip's observed state per
    // pattern (host [maxp] unsigned char) for the use_tip ROOT-lnL reduce.
    // The scored tip is the traversal ORIGIN (info.dad) and has NO
    // leaf_states row, so the host builds this row directly from the
    // alignment (matching the CPU's stateRow = getConvertedSequenceByNumber).
    // nullptr => the reduce falls back to leaf_states_dev[tip_leaf_slot]
    // (legacy/wrong for 3-neighbor roots).
    const unsigned char *scored_tip_state_host = nullptr);

// [IQTREE_NNI_TILEOUTER Phase 2 2026-12-24] Tile-outer fill: runs the
// newkernel fill as sequential per-tile calls (iqtree_gpu_fill_newkernel_tileouter),
// summing per-tile lnL in ascending tile order (bit-identical to iqtree_gpu_fill).
// Incremental mode (h_incr_nodes != null) fills ONLY the dirty node set per tile.
// Returns the number of tiles run (>= 1) on success, 0 on failure.
EXTERN_CPP int iqtree_gpu_fill_tileouter(
    const FillNodeTask *tasks,
    const double *echildren,
    const double *leaf_partials,
    const unsigned char *leaf_states,
    const double *inv_eigenvectors,
    const double *ptn_invar,
    const double *tipfreq,
    const double *val,
    double *root_partial_lh,
    UBYTE *root_scale,
    double *all_partials,
    UBYTE *all_scales,
    size_t nstates, size_t ncat_mix, size_t block, size_t max_orig_nptn,
    size_t num_nodes, size_t num_internal, size_t num_leaves,
    size_t num_echild_chunks, size_t safe_limit, size_t leaf_row_stride,
    size_t denom,
    bool safe_numeric,
    const double *ptn_freq, int tipfreq_nmix,
    const double *root_trans_mat,
    const unsigned char *scored_tip_state_host,
    const int *h_incr_nodes, int incr_nodes,
    const int *h_incr_rescale, int incr_rescale);

// [STAGE4 NNI-CENTRAL 2026-12-27] Clean standalone CUBLAS3 central-branch fill:
// recomputes a SMALL dirty node set (the NNI ancestor closure, ~12-19 nodes for
// AB2023) bottom-up in depth order, reusing the 4 clean surrounding subtree
// partials already resident in s_allP (raw-id stable addresses).  Then runs the
// root reduce to yield the candidate's whole-tree lnL.
//
// h_incr_nodes = dirty LOCAL post-order task slots (0..num_nodes-1), ASCENDING
// post-order (the caller maps raw node ids -> task slots via traversal_info).
// Returns true on success (out_total_lnl = whole-tree lnL, summed over tiles);
// false on any CUDA error (caller must fail fast / fall back to full re-fill).
// Requires a prior full iqtree_gpu_fill to have populated s_allP + g_bufs.
EXTERN_CPP bool iqtree_gpu_nni_central_fill_host(
    const FillNodeTask *tasks,
    const double *echildren,
    const double *leaf_partials,
    const unsigned char *leaf_states,
    const double *inv_eigenvectors,
    const double *ptn_invar,
    const double *tipfreq,
    const double *val,
    size_t nstates, size_t ncat_mix, size_t block, size_t max_orig_nptn,
    size_t num_nodes, size_t num_leaves,
    size_t num_echild_chunks,
    size_t denom,
    const double *ptn_freq, int tipfreq_nmix,
    const unsigned char *scored_tip_state_host,
    const int *h_incr_nodes, int incr_nodes,
    double *out_total_lnl);

// [NNI-CB3-FINAL 2026-12-29] INTERNAL-ONLY CUBLAS3 FILL (device layer):
// re-fills a SMALL all-internal dirty set (num_leaves==0) in-place in the
// resident s_allP (Arena A) and runs the proven 2-phase root reduce (requires
// scored_tip_state non-null).  h_incr_nodes = dirty LOCAL task indices
// (0..num_nodes-1).  Returns true on success (out_total_lnl = whole-tree
// lnL, summed over tiles).  Used by iqtree_gpu_nni_internal_fill_host.
EXTERN_CPP bool iqtree_gpu_nni_internal_fill(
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
    const int* h_incr_nodes, int incr_nodes);

// [NNI-CB3-FINAL 2026-12-29] INTERNAL-ONLY CUBLAS3 FILL (host wrapper):
// Eliminates the legacy no-ring d_allP / d_root_full fallthrough for the
// FINALIZING num_nodes=2 NNI-swap fill (the RC=97 IMA: the root task's
// full-tree child READ slot was OOB of the 2-slot d_allP_legacy).  The sticky
// tw tile width matches the prior full CUBLAS3 fill's geometry.  Returns true
// on success (out_total_lnl = whole-tree lnL).
EXTERN_CPP bool iqtree_gpu_nni_internal_fill_host(
    const FillNodeTask *tasks,
    const double *echildren,
    const double *leaf_partials,
    const unsigned char *leaf_states,
    const double *inv_eigenvectors,
    const double *ptn_invar,
    const double *tipfreq,
    const double *val,
    size_t nstates, size_t ncat_mix, size_t block, size_t max_orig_nptn,
    size_t num_nodes, size_t num_leaves,
    size_t num_echild_chunks,
    size_t denom,
    const double *ptn_freq, int tipfreq_nmix,
    const unsigned char *scored_tip_state_host,
    const int *h_incr_nodes, int incr_nodes,
    double *out_total_lnl);

// [STAGE4-NNICENTRAL-WIRE 2026-12-27] Publish a whole-tree lnL computed by the
// standalone central fill (iqtree_gpu_nni_central_fill) so the KILLSPIN /
// FromBuffer-RING re-entry reads it via iqtree_gpu_root_total_lnl().  Mirrors
// exactly what iqtree_gpu_fill_tileouter publishes.
EXTERN_CPP void iqtree_gpu_publish_root_lnl(double lnl);

// [GPU-EXEC-SUMMARY 2026-12-30] Always-on atomic execution counters (no
// lock / no print / relaxed).  Implemented in gpu/iqtree_gpu_bridge.cu.
//   iqtree_gpu_fill_sweep_count(n)   : a full-tree newkernel GPU fill ran.
//   iqtree_gpu_cuda_graph_hit_count(): a sweep-graph replay hit (Phase 1).
//   iqtree_gpu_fallback_bump(reason): a likelihood phase fell back to CPU.
//     reason: 0=unsupported_model 1=vram_cap 2=tree_state 3=other.
// The bridge prints the "GPU Execution Summary" at teardown (release()).
EXTERN_CPP void iqtree_gpu_fill_sweep_count(unsigned long long n);
EXTERN_CPP void iqtree_gpu_cuda_graph_hit_count();
EXTERN_CPP void iqtree_gpu_fallback_bump(int reason);

// [STAGE4-NNI-BATCH 2026-12-28] Batched NNI candidate scorer (host wrapper).
// Scores a BATCH of NNI swap candidates in ONE call: each job j re-derives its
// small ancestor-chain dirty set from the resident s_allP (the 4 clean
// surrounding subtrees stay GPU-resident) via batched cuBLAS, then runs the
// CUBLAS3 2-phase root reduce -> out_lnl[j] = the candidate's whole-tree lnL
// (NaN on error).  No per-candidate full-tree fill.  The caller restores the
// pre-trial tree between jobs and reuses the current branch length, so all jobs
// share the same tasks[] (one per-tile d_tasks H2D serves the whole batch).
// Returns true if every job produced a finite lnL.
EXTERN_CPP bool iqtree_gpu_nni_batch_score_host(
    const FillNodeTask *tasks,
    const double *echildren,
    const double *leaf_partials,
    const unsigned char *leaf_states,
    const double *inv_eigenvectors,
    const double *ptn_invar,
    const double *tipfreq,
    const double *val,
    size_t nstates, size_t ncat_mix, size_t block, size_t max_orig_nptn,
    size_t num_nodes, size_t num_leaves,
    size_t num_echild_chunks,
    size_t denom,
    const double *ptn_freq, int tipfreq_nmix,
    const unsigned char *scored_tip_state_host,
    const int *const *h_dirty_set, const int *dirty_count, int njobs,
    const long *h_ju, const long *h_jv,
    double *out_lnl);

// [STAGE4-NNI-SCRATCH-FREE 2026-12-29] Free the transient NNI-batch scratch
// buffers (s_eout5 ~928MB, s_tipD ~186MB, s_prep/s_cout2 ~200MB, d_ptab5 ~53MB,
// d_root_part5 ~17MB, etc. — ~1.5 GB total on AB2023) allocated during
// iqtree_gpu_nni_batch_score.  Called after the NNI round so the VRAM is
// returned to steady-state (~1.5 GB free) before FINALIZING TREE SEARCH grows
// s_mtmp.  Safe to call repeatedly (idempotent); the buffers re-allocate on the
// next NNI round.
EXTERN_CPP void iqtree_gpu_release_nni_scratch();

// [TWO-ARENA 2026-12-29] Arena accessors (for phylotree_gpu.cpp phase boundaries)
EXTERN_CPP void* iqtree_gpu_arena_a_alloc(size_t bytes);
EXTERN_CPP void* iqtree_gpu_arena_b_alloc(size_t bytes);
EXTERN_CPP bool  iqtree_gpu_arena_initialized();
EXTERN_CPP void  iqtree_gpu_arena_set_phase(int phase);
EXTERN_CPP void  iqtree_gpu_arena_b_reset();
EXTERN_CPP void  iqtree_gpu_arena_b_budget_diag();
// [F1B-ARENA-RESET-INVAL 2026-12-30] Drop the F1B CUDA-graph cache.  Call this
// alongside every EXTERNAL iqtree_gpu_arena_b_reset() (phase boundaries /
// non-entry fills) so captured graphs whose s_cout_sub/s_eout_sub came from
// arena B are not replayed after the reset dangles those pointers.  No-op when
// the F1B cache is empty.
EXTERN_CPP void  iqtree_gpu_f1b_invalidate();
// [F1B-EPLRU-KEY 2026-12-30] Fingerprint of the EPLRU buffer baked into the
// captured fill graph: the device base pointer, slot count, and enabled state.
// Returned as a uint64_t to fold into the F1B cache key so a graph is only
// replayed when the EPLRU buffer pointer + K match exactly (a re-alloc or an
// alloc-fail->disabled changes the fingerprint and forces a re-capture).
EXTERN_CPP uint64_t iqtree_gpu_eplru_fingerprint();
EXTERN_CPP size_t iqtree_gpu_arena_auto_tw();
EXTERN_CPP size_t iqtree_gpu_arena_a_bytes();
EXTERN_CPP size_t iqtree_gpu_arena_b_bytes();
EXTERN_CPP size_t iqtree_gpu_arena_b_remaining();
EXTERN_CPP size_t iqtree_gpu_arena_a_remaining();

// [B69-P2] Tip-lh content generation: the host bumps this whenever the
// tip_lh buffer content changes (model param change, topology change,
// alignment change).  The fused path's per-thread cache compares against
// this to decide whether to skip the tipH2D.  During Newton optimization
// of a single branch (same model, same tree, only branch length changes)
// the gen is stable, so the ~22 MB tipH2D is skipped.
EXTERN_CPP void iqtree_gpu_tip_lh_bump();
EXTERN_CPP uint64_t iqtree_gpu_tip_lh_gen();

// [B69-P4] Persistent kernel cleanup: stops all persistent kernels.
// Called at process exit (or before CUDA context destruction).
EXTERN_CPP void iqtree_gpu_persistent_cleanup();

// [VMEM] Set the VRAM limit (in bytes) for the GPU bridge.  When the
// required d_allP buffer exceeds this limit AND available VRAM, the
// bridge uses cudaMallocManaged (unified memory) so the OS can page
// portions to system RAM.  -1 = unlimited (default).  Called once at
// startup from the host (phylotree_gpu.cpp) based on params.max_vmem_size.
EXTERN_CPP void iqtree_gpu_set_vmem_limit(double vmem_bytes);
// [RFX15-WARMUP 2026-12-20] One-time force-load + dummy launch of
// rootTotalLnLReduceKernel so the sm_70 first-launch param-bank cold start
// cannot corrupt the real launch-0 by-value cfg. Called from --kernel-gpu
// startup (phylotree_gpu.cpp vmem_init).
EXTERN_CPP void iqtree_gpu_warmup_reduce();

// [VMEM] Query whether the last d_allP allocation used managed memory.
EXTERN_CPP bool iqtree_gpu_vmem_managed_active();

// [AB2023-FIX 2026-11-23] Query the EFFECTIVE vmem limit in bytes (real -vmem
// wins; else IQTREE_VMEMP_BYTES env; else -1.0 = unlimited).  Lets the host
// forward-predict ring engagement before the fill (g_fillp_ring_active is only
// published after the fill, so it is stale at host-sizing time).
EXTERN_CPP double iqtree_gpu_vmem_limit_bytes();

// [Opt2 2026-11-26] Automatic VRAM + tile-width sizing.  Called once at
// startup (phylotree_gpu.cpp) when --kernel-gpu is active.  If
// vmem_override_bytes > 0 the user passed -vmem -> keep it (no-op here).
// Otherwise query cudaMemGetInfo() and set the effective -vmem bound to
// 0.90 * free_bytes (headroom for CUDA context + workspace + smalls).  The
// fill's tile_width lambda then auto-computes the largest tile width that
// fits.  Returns the chosen tile width (0 = none / full-width / not-yet-known).
EXTERN_CPP size_t iqtree_gpu_autosize_vmem_tile(double vmem_override_bytes, bool kernel_gpu_on);

// [Opt2] Query the auto-computed tile width (0 = unset / no auto-tile).
EXTERN_CPP size_t iqtree_gpu_auto_vmem_tile_width();
// [STAGE3-TDBATCH-EPGEOM] The CUBLAS3 fill's tile width (0 = no fill yet).
EXTERN_CPP size_t iqtree_gpu_cb3_fill_tile_width();

// [VMEM-MSAV-RDBUG] Publish the ring root slot computed by iqtree_gpu_fill
// so the fused/legacy readback paths can read the root from the correct
// (in-range) ring slot instead of the out-of-range raw num_internal slot.
// Call from inside iqtree_gpu_fill right after vmem_ring/vmem_ring_root are
// decided.  active=1 when the ring is engaged for this fill.
EXTERN_CPP void iqtree_gpu_set_ring_root(int active, int root_slot, int num_internal);

// Returns 1 if the last iqtree_gpu_fill call declined due to -vmem memory
// bound (not a CUDA error).  Caller should NOT permanently disable GPU fill
// when this is set.
EXTERN_CPP int iqtree_gpu_fill_declined();

// [G4-SAFE-FIX 2026-11-22] Expose the geometry of the coalesced FULL-WIDTH
// partial+scale buffers (g_buf_cache.d_allP/d_scale) materialised by the fused
// bridge at the end of iqtree_gpu_fill().  Needed because the legacy FULL
// all-nodes D2H into the host all_partials/all_scales is SKIPPED under tiling
// and the host buffers are path-sized (1 slot) otherwise, so a full-traversal
// CPU score must D2H these coalesced buffers directly.  Returns true if a fill
// has populated them; on success fills *d_allP (device), *d_scale (device),
// *num_internal (internal slots; root = slot num_internal), *stride_full
// (maxp*block partial row), *scale_width (maxp*ncat_mix), *stream.
// (stream is passed as void* to keep this header free of CUDA types; the
// caller casts it back to cudaStream_t.)
EXTERN_CPP bool iqtree_gpu_g4_fulltrav_geom(
    double **d_allP, UBYTE **d_scale,
    size_t *num_internal, size_t *stride_full,
    size_t *scale_width, void **stream);
// [D2H-CACHE 2026-11-22] Monotonic count of successful GPU fills (0 before the
// first fill).  The g4_fulltrav_override D2H cache uses this as part of its key
// so a key mismatch (topology/model change) always invalidates the host copy.
EXTERN_CPP uint64_t iqtree_gpu_g4_fill_serial();

// [FILLP-DIRECT 2026-11-23] Geometry of the RING-SIZED, tile-width buffer
// d_fillP written directly by the fill when the RING is active.  The fused
// consumer reads it directly (no full-width re-stage), and the full-traversal
// MLE writeback (phylotree_gpu.cpp) must read it the same way.  Returns false
// when the ring is inactive (the legacy full-width iqtree_gpu_g4_fulltrav_geom
// path is used instead).  On success fills:
//   *d_fillP   : device ring-sized buffer (ring * ntile * pstride doubles)
//   *fillp_ring: 1 iff ring active (slot index = ring slot)
//   *nslots    : ring (number of ring slots)
//   *pstride   : per-slot row width in doubles (tile_width*block)
//   *ntile     : per-slot tile count
//   *maxp      : full pattern count
//   *max_orig  : orig_nptn
//   *ring_root : ring slot the root partial lives in
//   *slot_table: host copy of slot_ring (raw->ring), length *slot_table_size
EXTERN_CPP bool iqtree_gpu_g4_fillp_geom(
    double **d_fillP,
    int  *fillp_ring,
    size_t *nslots, size_t *pstride, size_t *ntile,
    size_t *maxp, size_t *max_orig,
    int  *ring_root,
    const int **slot_table, int *slot_table_size);
// [VMEM-MSAV-RINGD2H 2026-11-23] Geometry of the RING-SIZED d_allP + d_scale
// buffers (ring*ntile*pstride doubles / ring*scale_width UBYTE).  Valid ONLY
// when the ring (VMEM-MSAV slot reuse) is active, even when tiling is OFF
// (untiled ring: ntile==1, pstride==maxp*block, d_fillP==d_allP).  The host
// (phylotree_gpu.cpp) uses this to D2H exactly ring*pstride doubles +
// ring*scale_width bytes from d_allP/d_scale -- a full-width
// (num_internal+1)-row D2H would OVERFLOW the ring-sized buffer and read
// garbage past it, silently corrupting the host-side partial writeback.
// *d_allP: device ring-sized partial buffer (d_allP==d_fillP when untiled).
// *d_scale: device ring-sized scale buffer (ring*scale_width UBYTE).
// *nslots: ring (number of ring slots).
// *pstride: per-slot partial row width in doubles (pstride==maxp*block untiled).
// *scale_width: per-slot scale row width in UBYTE (maxp*ncat_mix, ALWAYS full-width).
// *slot_table: host copy of slot_ring (raw internal node -> ring slot),
//   length *slot_table_size (num_nodes).  The root's slot is slot_table[num_nodes-1].
// Returns false when the ring is inactive.
EXTERN_CPP bool iqtree_gpu_g4_ring_geom(
    double **d_allP, UBYTE **d_scale,
    size_t *nslots, size_t *pstride, size_t *scale_width,
    const int **slot_table, int *slot_table_size,
    int *ring_root);

// [STAGE3-CB3INT 2026-12-26] CUBLAS3 s_allP root geometry latch.  Under the
// active CUBLAS3 newkernel fill, node partials live in s_allP[k*node_stride]
// (k = canonical post-order slot 0..nnodes-1) and d_allP/d_root_full are NULL.
// Returns false until the first fill publishes it (stable, grow-only).
EXTERN_CPP bool iqtree_gpu_cb3_root_geom(
    const double **s_allP_out, size_t *node_stride_out,
    int *ncm_out, int *ns_out, size_t *ngroups_max_out);

// [STAGE3-PERTILE-EP 2026-12-26] Per-fill CUBLAS3 endpoint repack geometry.
// The CUBLAS3 fill overwrites each node's s_allP row every tile (a row holds
// only the most recent tile's cat-major data), so the UNTILED d_ep endpoint
// buffers (width maxp) cannot be repacked from s_allP in one shot after the
// fill.  Instead the bridge publishes THIS geometry once per fill, and the
// fill's tile loop repacks the armed node/dad endpoint rows into d_ep at the
// GLOBAL pattern offset for each tile as it goes.  All zeros/NULLs = disabled.
struct Cb3EpPerFill {
    const double* d_ep_node = nullptr;
    const double* d_ep_dad  = nullptr;
    int           node_slot = -1;   // s_allP slot of the armed node endpoint (canonical slot)
    int           dad_slot  = -1;   // s_allP slot of the armed dad endpoint (canonical slot)
    int           root_slot = -1;   // s_allP root row (nnodes-1)
    int           task_of_node = -1; // TASK INDEX in the fill's traversal for the node (identity: == node_slot)
    int           task_of_dad  = -1; // TASK INDEX in the fill's traversal for the dad  (identity: == dad_slot)
    // [STAGE3-EP-LRU] Optional per-node LRU endpoint slots to ALSO populate
    // during the in-fill repack (device base pointers, already pre-offset per
    // tile by the caller == same layout as d_ep_node/d_ep_dad).  nullptr = skip.
    const double* d_lru_node = nullptr;
    const double* d_lru_dad  = nullptr;
    int           lru_node_key = -1; // canonical node slot this LRU slot is for
    int           lru_dad_key  = -1;
    size_t        maxp = 0;
    size_t        block = 0;
    size_t        ncm = 0;
    size_t        ns  = 0;
};
EXTERN_CPP void iqtree_gpu_cb3_set_epperfill(const Cb3EpPerFill& g);
// [STAGE3-TDBATCH-EPKILL] Disable the in-fill single-branch endpoint repack
// while the batch tile-outer sweep is the consumer (the sweep repacks all
// 368 branches' rows itself; the in-fill repack is pure overhead there).
EXTERN_CPP void iqtree_gpu_cb3_set_epperfill_skip(bool on);

// [VMEM-MSAV-RINGD2H 2026-11-23] 1 iff the last GPU fill was RING-SIZED (the
// -vmem ring engaged, tiled OR untiled).  The host full-traversal writeback
// must NOT do the legacy full-width (num_internal+1)-row D2H when this is 1
// (that read is OOB past the ring-sized device buffer); it must instead use
// the ring-sized geometry (iqtree_gpu_g4_fillp_geom for tiled,
// iqtree_gpu_g4_ring_geom for untiled) + host assembly.  Reset to 0 at the top
// of every iqtree_gpu_fill; set in the ring publish block(s) on success.
EXTERN_CPP int iqtree_gpu_g4_ring_geom_active();
// [RFX15-RESIDENCY-THETA 2026-12-18] Idempotent re-affirm of the per-fill ring
// flag (g_fillp_ring_geom) from the persistent residency record.  The caller
// verifies the residency prerequisites (d_allP/pstride/slot_ring/d_root_full)
// before calling, so this is a safe no-op guard flip.
EXTERN_CPP void iqtree_gpu_g4_ring_geom_set_active(int v);

// [V12U 2026-11-26] 1 iff the last GPU fill was RING-SIZED AND TILED
// (IQTREE_TILE < maxp, i.e. num_tiles > 1).  The C++ ODEMAND gate uses this to
// restrict the BUG2-dirty-clear INCREMENTAL fill to UNTILED mode only, where
// d_allP is full-width and every node's cached partial is resident.  In tiled
// mode only ONE tile is resident per slot, so an incremental dirty-path fill
// cannot read the cached partials of the unchanged subtrees -> it must be
// replaced by the standard full-traversal (ntrav=full) fill.
EXTERN_CPP int iqtree_gpu_g4_tiled();

// [V12AL-ROOTLNLR 2026-11-28] Per-tile ROOT-lnL reduce accessors.
// When the last GPU fill was tiled and the host passed a non-null ptn_freq,
// the fill's per-tile loop ran rootTotalLnLReduceKernel on each tile and
// accumulated the full tree log-likelihood into g_armed.root_total_lnl.
// These accessors let computeLikelihood() read the scalar directly (zero
// extra VRAM, zero d_allP D2H) instead of doing the full-width FILLP-DIRECT
// host reassembly (which is OOM-guarded off under rp_per_tile).
EXTERN_CPP double iqtree_gpu_root_total_lnl();
EXTERN_CPP bool   iqtree_gpu_root_total_lnl_valid();
// [RFX15-GENSTAMP] Monotonic generation of the published root_total_lnl.
EXTERN_CPP uint64_t iqtree_gpu_root_total_lnl_gen();
// [RFX15-HITPIN 2026-12-24] Stable PINNED host copies of the newkernel's
// gate-critical H2D inputs (echildren / leaf_states / leaf_blob / val /
// tipfreq).  Valid for the whole process (grow-only pinned).  gpuRunFill
// caches these in the HITPTR cache so a fillcache-HIT branch sweep
// re-uploads them instead of reading shrink_to_fit-freed host heap.
EXTERN_CPP const double*        iqtree_gpu_nkpin_echild();
EXTERN_CPP const unsigned char* iqtree_gpu_nkpin_leaf_states();
EXTERN_CPP const double*        iqtree_gpu_nkpin_leaf_blob();
EXTERN_CPP const double*        iqtree_gpu_nkpin_val();
EXTERN_CPP const double*        iqtree_gpu_nkpin_tipfreq();
EXTERN_CPP void   iqtree_gpu_set_fill_tlen(double tlen);
EXTERN_CPP void   iqtree_gpu_set_fill_ev(double e0, double e1, double e2, double alpha);
// [PHASE 2026-12-24] NNI candidate fill stats (defined in tree/phylotree_gpu.cpp).
EXTERN_CPP bool   iqtree_gpu_get_nni_fill_stats(long *out_cand_count, long *out_total_fill);
// [RFX15-TIPSTALE 2026-12-07] Re-upload the RAW tip state-frequency table +
// invalidate the published root_total_lnl (the reduce that produced it used
// the stale table).  Called by the KILLSPIN path when tip_partial_lh changed.
EXTERN_CPP bool iqtree_gpu_refresh_rootlnlr_tipfreq(const double *host_tbl, size_t elems,
                                                       size_t max_orig_nptn);
// [RFX15-ROOTLNLR-INVAL 2026-12-07] Clear the stale full-tree scalar lnL when
// the model (eigenvalues / freqs / alpha / rates) changes, so the KILLSPIN
// fast path never reads a pre-change tree lnL.  See iqtree_gpu_bridge.cu.
EXTERN_CPP void   iqtree_gpu_invalidate_root_total_lnl();

// [RFX15-SBREADBACK 2026-12-06] Single-branch GPU readback (ntrav=1, interior
// NNI candidate): reads the child node's toward-root partial from the ring slot
// + val_vec + ptn_invar + ptn_freq, de-scales, and reduces to the branch score.
// child_ring_slot / dad_ring_slot are the RAW post-order slots of the child
// and dad nodes (mapped to ring slots internally).
// Returns true on success (*out_lnl = branch score); false to decline (the
// caller then does whatever it does for this rare case).
EXTERN_CPP bool iqtree_gpu_single_branch_readback(
    int child_ring_slot,
    int dad_ring_slot,
    const double *val_vec,
    const double *ptn_invar,
    const double *ptn_freq,
    size_t nstates,
    size_t ncat_mix,
    size_t block,
    size_t orig_nptn,
    size_t maxp_full,
    double *out_lnl);

// [H4-MIXLEN 2026-12-06] Compute per-pattern, per-mixlen-category likelihoods
// on the GPU after a fill. Populates host_pattern_lh_cat [maxp*H] from the
// root partials in d_allP. Returns true on success; false to decline.
EXTERN_CPP bool iqtree_gpu_mixlen_pattern_lh_cat(
    double *host_pattern_lh_cat,
    size_t maxp, size_t max_orig_nptn,
    size_t ncat_mix, size_t nstates, size_t block,
    int H, int ncat_rate,
    const double *val_vec,
    int safe_numeric,
    const double *tipfreq_tbl,     // [H4-TIPFIX2] per-state tip freq [SU1*nmix*nstates]
    size_t SU1, size_t nmix,
    const unsigned char *tip_state_ptn);  // scored tip observed state per pattern [maxp]

// [RFX15-H1-PLHC 2026-12-07] H=1 (non-mixlen) sibling of the above: populate
// host_pattern_lh_cat [max_orig_nptn * ncat_mix] from the CURRENT fill's root
// partials (d_root_full / d_allP root slot) + val_vec, with NO scored-tip
// factor and NO WSL_RATECAT collapse (ncat_mix == ncat already).  Returns true
// on success; false to decline.
EXTERN_CPP bool iqtree_gpu_h1_pattern_lh_cat(
    double *host_pattern_lh_cat,
    size_t maxp, size_t max_orig_nptn,
    size_t ncat_mix, size_t nstates, size_t block,
    const double *val_vec,
    const double *tipfreq_tbl,
    const unsigned char *tip_state_ptn,
    int safe_numeric);

// [RFX15-EMFILL 2026-12-07] RateFree (R4) EM mode flag.  When RateFree::
// optimizeWithEM calls computePatternLhCat (which internally calls
// computeLikelihoodBranch -> computeLikelihoodBranchGPU), the fill gate must
// NOT be allowed to decline / short-circuit on a stale root-lnL total: the EM
// E-step reads the per-category _pattern_lh_cat, which is ONLY valid if a FRESH
// full-traversal GPU fill ran with the CURRENT branch lengths.  Setting this
// flag forces the next computeLikelihoodBranchGPU to do a full-traversal fill
// (after a clearAllPartialLH by the caller) and return the reduce's exact
// root-lnL, keeping score and _pattern_lh_cat consistent.
EXTERN_CPP void iqtree_gpu_set_em_mode(int on);
EXTERN_CPP int  iqtree_gpu_em_mode();

// [OPT1-MWRES 2026-12-05] -mwopt mixture-weight root-likelihood RESCORE cache.
// Gated on IQTREE_MWRES=1 (default OFF = zero behavior change).  build() is
// called before the first -mwopt weight eval's fill (the build fill stores the
// weight-free per-category partial L_c); commit() is called after that fill
// completes; rescore() returns the full-tree lnL for the current weights using
// the cached L_c with NO fill.  Validity key = (model_fp, node, dad, blen,
// ncat_mix, maxp); the host must call rescore only when the key still matches
// (see iqtree_gpu_mwcache_* in iqtree_gpu_bridge.cu).  Returns 0.0 on any
// error / when disabled.
// [MWRES-DEFAULT-ON 2026-12-06] Host signals that --kernel-gpu is active so
// the -mwopt mixture-weight rescore feature defaults ON (see mwres_env_on).
EXTERN_CPP void   iqtree_gpu_mwres_set_default(bool on);
EXTERN_CPP bool   iqtree_gpu_mwcache_build(const double *build_W, uint64_t model_fp,
                                             long node_id, long dad_id, double blen,
                                             int ncat_mix, int maxp);
EXTERN_CPP void   iqtree_gpu_mwcache_commit();
EXTERN_CPP double iqtree_gpu_mwcache_rescore(const double *cur_W);
// [RFX15-MWRES-RATE 2026-12-23] gamma/p_invar MLE fast rescore from the
// weight-free d_mwcat cache (see iqtree_gpu_bridge.cu).  invar_mode=0 uses the
// resident fill invar; invar_mode=1 uploads new_pinv_host[nptn] first.
// ptn_freq_host: per-pattern frequency weights (non-null, sized >= nptn) —
// required for the per-pattern weighted sum.  invar_mode=0 uses new_pinv_host
// as the resident ptn_invar (alpha-invariant); invar_mode=1 H2D-uploads it as
// the new +I invar.  All host pointers must be non-null when nptn > 0.
EXTERN_CPP double iqtree_gpu_mwcache_rate_rescore(const double *ptn_invar_host,
                                                    const double *ptn_freq_host,
                                                    size_t nptn, int invar_mode);
EXTERN_CPP bool   iqtree_gpu_mwcache_valid();
EXTERN_CPP void   iqtree_gpu_mwcache_invalidate();
// [RFX15-MWRES-MIXOPT 2026-12-12] ModelMixture::optimizeWeights scope flag.
// When true (set by a RAII guard in ModelMixture::optimizeWeights), MWRES
// builds on the first full-traversal fill and unconditionally HITs on every
// subsequent fill while active (branch lengths NEVER change inside
// optimizeWeights; only the mixture weights do).  Cleared at scope exit so it
// can NEVER stay stuck across branch optimization.
EXTERN_CPP void   iqtree_gpu_set_mixopt_active(bool on);
EXTERN_CPP bool   iqtree_gpu_mixopt_active();
// [RFX15-GPUPREC 2026-12-12] --gpu-precision mixed flag (see .cu).  TRUE stores
// interior partial buffers as FP32 (float4 loads, half VRAM, 2x tiles); root
// reduce / derv / polishing stay FP64.  FALSE (default) = fp64 bit-exact path.
// Must be set before the first fill so buffer allocation uses the right type.
EXTERN_CPP void   iqtree_gpu_set_precision(bool mixed);
EXTERN_CPP bool   iqtree_gpu_precision_mixed();
// Validity-key getters (host compares against the branch it is scoring before
// trusting the cache; the branch must be identical to the build's).
EXTERN_CPP uint64_t iqtree_gpu_mwcache_model_fp();
// [F1B-KEY-WM-RATES-MWSTALE 2026-12-30] Live model-parameter fingerprint,
// re-computed from the CURRENT model + site_rate each call (eigenvalues,
// state freqs, alpha, p_invar — the same fields the gpuRunFill hook hashes
// into cur_model_fp).  Returns 0 when the live model/site_rate pointers are
// unavailable.  Used by iqtree_gpu_mwcache_rescore to detect a STALE build
// cache after a model-parameter change (gamma-alpha EM / re-optimization).
EXTERN_CPP uint64_t iqtree_gpu_cur_model_fp_live();
EXTERN_CPP long   iqtree_gpu_mwcache_node();
EXTERN_CPP long   iqtree_gpu_mwcache_dad();
EXTERN_CPP double iqtree_gpu_mwcache_blen();
EXTERN_CPP int    iqtree_gpu_mwcache_ncatmix();

// [BUG2-INCREMENTAL 2026-11-26] Expose the persistent full-tree slot table
// (sized to the full-tree num_internal from the last FULL fill's
// iqtree_gpu_set_ring_root) so the C++ task builder can detect an incremental
// dirty-path fill (num_internal < table size) and remap resident children.
// Returns true iff g_ring_active>0 && table non-empty; *size is always set.
EXTERN_CPP bool iqtree_gpu_g4_slot_table(const int **table, int *size);

// [V12M 2026-11-26] Set/lookup the raw node_id -> post-order raw slot map.
// The C++ task builder (gpuRunFill) calls set() after building node_idx for a
// FULL-TREE fill (complete 184-entry map).  The incremental dirty-path fill
// queries get() to translate the dirty node's raw id (e.g. 243) and its
// resident children's raw ids (e.g. 242) to their 0..183 raw slots.
EXTERN_CPP void iqtree_gpu_g4_nodeid_rawslot_set(int max_node_id,
                                                    const int *node_id_to_rawslot);
EXTERN_CPP int iqtree_gpu_g4_rawslot(int node_id);

// [DERVERING 2026-11-25] 1 iff the last GPU fill ran under the PER-TILE RING
// (g_fillp_ring_active, published in the vmem_active ring block of
// iqtree_gpu_fill).  This is the precise condition under which the standalone
// GPU branch_derv (internalDervKernel) is NOT ring-aware: it reads d_allP with
// full-width / old-slot addressing, so under the per-tile ring it returns
// non-finite df/ddf and aborts the MLE.  The host (computeLikelihoodDervGPU)
// uses this to cleanly fall back branch_derv to the CPU (B52) while keeping
// the GPU fill + fused_branch likelihood on the GPU.  Distinct from
// iqtree_gpu_g4_ring_geom_active (which is 1 for ANY ring, tiled or untiled);
// the per-tile ring is the tiled -vmem case that needs the derv fallback.
EXTERN_CPP int iqtree_gpu_g4_fillp_ring_active();

// [RFX15 2026-11-25] Return the armed branch's (node_idx, dad_idx); 1 if armed.
// The consume path uses this instead of re-searching traversal_info (which is
// empty on Newton steps).  See iqtree_gpu_armed_indices in the .cu.
EXTERN_CPP int iqtree_gpu_armed_indices(int *node_idx, int *dad_idx);
// [RFX15-FIX-2026-11-25 22:33] Verify the armed branch matches (node_real_id, dad_real_id).
// Returns 1 if armed AND IDs match; 0 otherwise.  The derv uses this to detect
// stale armed state from a PREVIOUS fill (consumed+disarmed) that would leak
// the old _ni into the current derv call and bypass the CTI recompute.
EXTERN_CPP int iqtree_gpu_armed_matches(long node_real_id, long dad_real_id);
EXTERN_CPP void iqtree_gpu_dump_armed_state(const char *tag);

// ============================================================================
// [RFX15 2026-11-25] Armed-branch per-tile GPU branch derv.
//
// computeLikelihoodBranchGPU arms a branch (node_idx, dad_idx) before
// gpuRunFill; iqtree_gpu_fill's per-tile loop computes df/ddf for that branch
// tile-by-tile (while each tile's partials are live in the ring) and accumulates
// into a device buffer.  computeLikelihoodDervGPU then consumes the result
// directly (bypassing the CPU B52 fallback) when the ring is active.
//
//   val0/val1/val2: host-side [ncat_mix*nstates] arrays (exp(cof*len)*prop /
//     cof*val0 / cof*val1) -- identical layout to computeLikelihoodDervGPU.
//   ptn_invar/ptn_freq: host [orig_nptn] arrays.
//   is_tip: 1 iff node_idx is a leaf (tip-internal branch -> perTileTipDervKernel).
//   leaf_idx: leaf id of node_idx (only read when is_tip==1).
// ============================================================================
//   dad_raw_slot: RAW post-order slot of the dad endpoint.  == dad_idx when dad
//     is a traversal task; the fill's root raw slot (num_nodes-1) when dad is
//     the traversal root (dad_idx == -1, no traversal entry).  Used for the
//     derv kernel's d_scale lookup and the endpoint-copy ring resolution.
EXTERN_CPP void iqtree_gpu_arm_branch_derv(
    int node_idx, int dad_idx, const double *val0, const double *val1,
    const double *val2, size_t val_elems, const double *ptn_invar,
    const double *ptn_freq, int orig_nptn, double branch_len, bool is_tip,
    // [RFX15-INKERNEL-TIP] tip in-kernel lookup (device-side, H2D'd here).
    // tip_table_host: the tip_partial_lh state-row table (tip_table_elems
    //   doubles) fusedBranchComputeBody uses for THIS (node,dad) branch.
    // tip_states_host: [orig_nptn] 1 byte/pattern (tip alignment state).
    // tip_block / tip_denom: row geometry (nstates*NMix / ncat-or-1).
    // Pass nullptr/0 when NOT tip (kernel then uses leaf_idx fallback).
    const double *tip_table_host, size_t tip_table_elems,
    const unsigned char *tip_states_host,
    int tip_block, int tip_denom,
    size_t maxp, size_t block, int nstates, int ncat_mix,
    int dad_raw_slot,
    long node_real_id, long dad_real_id,
    int orig_nptn_valid);
EXTERN_CPP bool iqtree_gpu_derv_armed_now();
// [STAGE3-PERTILE-EP-ACCESSORS 2026-12-26] EPPRE-internal ODEMAND block
// accessors (set g_cb3_epperfill before the ODEMAND fill runs).
EXTERN_CPP bool   iqtree_gpu_derv_is_tip();
EXTERN_CPP int    iqtree_gpu_derv_node_idx();
EXTERN_CPP int    iqtree_gpu_derv_dad_idx();
EXTERN_CPP int    iqtree_gpu_derv_root_raw();
EXTERN_CPP const double* iqtree_gpu_derv_ep_node();
EXTERN_CPP const double* iqtree_gpu_derv_ep_dad();
EXTERN_CPP size_t iqtree_gpu_derv_ep_maxp();
EXTERN_CPP size_t iqtree_gpu_derv_ep_block();
// [STAGE3-TASKMAP 2026-12-26] Real node/dad ids for the ODEMAND block's
// canonical-slot -> task-index mapping table build.
EXTERN_CPP long   iqtree_gpu_derv_node_real_id();
EXTERN_CPP long   iqtree_gpu_derv_dad_real_id();
EXTERN_CPP bool iqtree_gpu_has_armed_derv(int node_idx, int dad_idx, double branch_len);
// [RFX15-LENMIX 2026-12-07] Length at which the armed acc was produced.
EXTERN_CPP double iqtree_gpu_armed_branch_len();
// [ROOTLNLR-DERV-GATE 2026-11-28] Set by computeLikelihoodDervGPU to signal
// that the active call is a REAL branch-derivative request (df/ddf non-null).
// computeLikelihoodBranchGPU (the MLE pre-fill arm site) checks this to decide
// whether to arm g_armed.  When false (plain computeLikelihood), the pre-fill
// arm is skipped so ROOTLNLR can run and publish root_total_lnl.
EXTERN_CPP void iqtree_gpu_set_derv_call(bool active);
EXTERN_CPP bool iqtree_gpu_derv_call_active();
// Copies (acc_df, acc_ddf) back and partially disarms (keeps endpoint cache).
EXTERN_CPP bool iqtree_gpu_consume_branch_derv(double *out_df, double *out_ddf);
// [V12AI-ACCLNL 2026-11-26] Cached per-branch lnL from the derv kernel.
// Returns the sum_p freq[p]*log(|lh_p|) for the most recent armed branch
// at the current branch length.  Valid only when iqtree_gpu_branch_lnl_valid()
// returns true (endpoint cache alive + derv kernel has run for current length).
EXTERN_CPP double iqtree_gpu_get_last_branch_lnl();
EXTERN_CPP bool iqtree_gpu_branch_lnl_valid();
// [V12AQ 2026-11-26] Blen-accurate cached-branch-lnL accessor (fillseq=8 fix).
// Returns true (and stores the lnL in *out_lnl) iff the last consumed derv was
// for THIS (node_id, dad_id) pair AND fabs(blen - last_blen) <= 1e-12.  Does
// NOT gate on ep_cached (which FRESHFILL wipes at a new-branch boundary), so
// the very first score of a new branch still hits.  Cleared only when a
// DIFFERENT (node,dad) starts (consume) or on model change (invalidate_branch_lnl).
EXTERN_CPP bool iqtree_gpu_get_cached_branch_lnl(long node_id, long dad_id,
                                                   double blen, double *out_lnl);
EXTERN_CPP void iqtree_gpu_invalidate_branch_lnl();
// [RFX15-EP] Newton-step fast path: re-run derv kernel on cached endpoints
// with new val0/1/2.  Zero tree fill.  Returns false if no endpoint cache.
EXTERN_CPP bool iqtree_gpu_derv_from_cache(
    const double *val0, const double *val1, const double *val2,
    size_t val_elems, const double *ptn_invar, const double *ptn_freq,
    int orig_nptn, double branch_len, double *out_df, double *out_ddf);
// Check if endpoint cache is valid for (node, dad) — works after consume.
// [GOOGLE-EPKEY 2026-11-25] keyed on REAL (node->id, dad->id), not the relative
// (node_idx, dad_idx) which collide across tip branches sharing a traversal child.
EXTERN_CPP bool iqtree_gpu_has_cached_endpoints(long node_id, long dad_id);
// ============================================================================
// [STAGE3-TILEDERV 2026-12-26] Tile-outer branch-derivative batch.
//   The blen-opt (phylotree_gpu.cpp) configures ONE branch (nbranches=1) into
//   g_tds and sets active=true BEFORE a full-tree fill.  The fill's per-tile
//   hook (fillkernel.cu) then sweeps that branch's tile-t (df,ddf) from s_allP
//   (both endpoints resident, correct, cat-major -> VS4 repack) and accumulates
//   into df_acc/ddf_acc across all 14 tiles.  The ODEMAND fill's derv set-point
//   reads g_tds.df_acc[0]/ddf_acc[0] and deactivates.
// ============================================================================
EXTERN_CPP void iqtree_gpu_tilederv_set_active(bool on);
EXTERN_CPP bool iqtree_gpu_tilederv_upload_pf(const double *ptn_invar,
                                              const double *ptn_freq, size_t nptn,
                                              double **d_inv, double **d_freq);
EXTERN_CPP void iqtree_gpu_tilederv_configure(
    int nbranches, const int *node_ids, const int *dad_ids, const double *blens,
    double *df_acc, double *ddf_acc,
    size_t val_elems, const double *d_ptn_invar, const double *d_ptn_freq,
    size_t maxp, const int *is_tip = nullptr);
// [STAGE3-TDBATCH-BATCHD2H] Re-arm the endpoint (d_ep_node/d_ep_dad) buffers at
// the FULL-tile geometry (tile_width = CUBLAS3 auto tw) BEFORE the batch sweep
// fill, so the sweep's per-branch repack (twl x block doubles) is in-bounds
// even if a prior per-branch ODEMAND derv armed them at a smaller width.
EXTERN_CPP bool iqtree_gpu_tilederv_ensure_ep_cache(size_t tile_width, size_t maxp, size_t block);
EXTERN_CPP void iqtree_gpu_tilederv_set_vals(const double *h_val0,
                                             const double *h_val1,
                                             const double *h_val2);
// [STAGE3-TILEDERV] Post-fill readout: returns true (and writes *df/*ddf) if the
// active g_tds produced a result for branch 0 during the last fill.  The
// ODEMAND derv set-point calls this to override the (stale/zero) consume value.
EXTERN_CPP bool iqtree_gpu_tilederv_result0(double *df, double *ddf);
// [STAGE3-TILEDERV] Resolve a full-tree canonical raw node id to its s_allP row
// index for the current fill (slot_ring[raw] under a colored ring, else raw).
// Returns -1 if unknown / geometry not published.
EXTERN_CPP int iqtree_gpu_tilederv_sallP_row(int node_id);
// [ST3-MEGADERV 2026-12-27] Single-MEGA-KERNEL Stage 3 branch-derivative sweep.
// Called per tile by iqtree_gpu_cb3_tilederv_sweep BEFORE the per-branch
// repack+derv loop.  Partitions the batch's valid branches into branch-groups
// (group's distinct endpoint s_allP rows <= chunk_rows, sized from free VRAM),
// and per group per tile repacks the group's rows ONCE into the mega_arena
// (cb3TileEpRepackMultiKernel, bit-identical VS4 layout) then launches ONE
// megaDervKernel over (group_branches x twl) evaluating all branches' (df,ddf)
// in-kernel with per-branch atomics.  The derv math is bit-identical to
// perTileDervPattern + perTileInternalDervKernel / perTileTipDervKernel, so the
// accumulated (df,ddf) match the per-branch sweep to atomic-summation-order
// rounding.  Returns true if this tile was fully handled (the caller must NOT
// run the per-branch loop); false -> the caller uses the per-branch path.
// stream is void* to keep this header free of CUDA types (cast on the caller side).
EXTERN_CPP bool iqtree_gpu_tilederv_mega_sweep(size_t t0, size_t twl, void *stream);
// [ST3-MEGADERV] Arm the SHARED global device tip metadata for the megakernel's
// tip branches (ALL tips read the SAME tip_partial_lh table + states + uniform
// block/denom/table_rows/nvalid).  tip_table/tip_states are POINTERS to DEVICE
// buffers owned by the caller (g_armed.d_tip_table / d_tip_states).  Called once
// per round by the blen-opt setup.  Returns true if tips can now be served.
// tip_table is a DEVICE buffer (caller-owned, g_armed.d_tip_table); 
// host_tip_states is a [nbranches * tip_states_stride] host array (row i =
// branch i's leaf state at each pattern; internal branches zero).
EXTERN_CPP bool iqtree_gpu_tilederv_set_tip_meta(
    const double* host_tip_table, size_t tip_table_elems,
    const unsigned char* host_tip_states, size_t host_tip_states_len, size_t tip_states_stride,
    int tip_block, int tip_denom, int tip_table_rows, int tip_nvalid);
// [STAGE3-TDBATCH 2026-12-26] Arm the pooled VS4 endpoint arena (184 rows)
// used by the multi-branch sweep.  pool=nullptr lets the bridge allocate its
// own (nnodes*tile_width*block doubles).  Returns false on OOM (the sweep
// falls back to the per-branch repack, still correct).  tile_width may be 0
// to let the bridge defer the allocation until the armed geometry is known.
EXTERN_CPP bool iqtree_gpu_tilederv_set_pool(double* pool, size_t nnodes, size_t tile_width);
// [STAGE3-TDBATCH] Pool arena state: if armed (set_pool called with
// nnodes*tw>0), allocate the (nnodes*tw*block) doubles arena on first call
// (armed geometry required) and return its base + tile width.  Returns
// false (and nulls) if not armed or allocation failed.
EXTERN_CPP bool iqtree_gpu_tilederv_pool_active(double **pool_base, size_t *tw_out);
// [STAGE3-TDBATCH] Batch readout: number of branches in the active sweep.
EXTERN_CPP size_t iqtree_gpu_tilederv_nbranches();
// [STAGE3-TDBATCH] The s_allP-row (node,dad) pair of batch branch i.
EXTERN_CPP bool iqtree_gpu_tilederv_branch_id(size_t i, long *nid, long *did);
// [STAGE3-TDBATCH] The accumulated (df,ddf) for batch branch i.
EXTERN_CPP bool iqtree_gpu_tilederv_result_i(int i, double *df, double *ddf);
// [STAGE3-TDBATCH] Publish the RAW (node,dad) node-id pair per batch branch
// (inverse of the s_allP-row mapping) so the readout can match by RAW node id.
EXTERN_CPP void iqtree_gpu_tilederv_publish_rawmap(int nb, const long *raw_nids, const long *raw_dids);
EXTERN_CPP size_t iqtree_gpu_tilederv_rawmap_size();
EXTERN_CPP bool iqtree_gpu_tilederv_raw_id(size_t i, long *nid, long *did);
EXTERN_CPP bool iqtree_gpu_tilederv_raw_match(double blen, long nid, long did, double *df, double *ddf);
// [STAGE3-TDBATCH-READOUT-EARLY 2026-12-26] 1 iff the batch tile-outer sweep is
// active AND has completed at least one full-tree fill (derv_ok > 0).  The
// derv readout (computeLikelihoodDervGPU) uses this to gate the O(1) batch
// raw_match lookup, avoiding a per-branch ODEMAND subtree fill.
EXTERN_CPP bool iqtree_gpu_tilederv_active();
// [F1B-WINDOW-GATE 2026-12-30] True only during the actual tilederv sweep
// window (active + window_open).  Used by the F1B graph cache gate to skip
// capture/replay ONLY while the sweep kernels are being launched, NOT after
// the sweep completes (when `active` is still true but `window_open` is
// auto-cleared).  See the comment in iqtree_gpu_bridge.cu.
EXTERN_CPP bool iqtree_gpu_tilederv_window_open();
// [STAGE3-READFIX 2026-12-26] Batch readout: returns the sweep's (df,ddf) for
// (nid,did) ONCE the bound sweep fill has fully completed (all 14 tiles
// folded).  false when the fill has not finished yet, or (nid,did) is not in
// the rawmap (caller falls back to the per-branch ODEMAND path after closing
// the sweep window via iqtree_gpu_tilederv_close_window).
EXTERN_CPP bool iqtree_gpu_tilederv_readout(double blen, long nid, long did, double *df, double *ddf);
EXTERN_CPP bool iqtree_gpu_tilederv_readout_done();
// [ST3-ACC-SUMMARY 2026-12-27] Print a compact accumulator summary (gated on
// IQTREE_ST3_TDDBG at the call site).  Reports nbranches, derv_ok, sweep_done,
// mean|df|/mean|ddf|/nz counts, and the first 8 branch (df,ddf) values.
EXTERN_CPP void iqtree_gpu_tilederv_acc_summary(int round);
// [STAGE3-READFIX 2026-12-26] Close the sweep window so a post-sweep ODEMAND
// fill does not re-bind the sweep (which would re-run the ~17 s sweep into
// the already-complete accumulators -> double-count).  Called by the derv
// path right before a batch-mode ODEMAND fill.
EXTERN_CPP void iqtree_gpu_tilederv_close_window();
EXTERN_CPP long iqtree_gpu_tilederv_bound_fill_query();
// [ST3-JACOBI-FILLDONE 2026-12-27] Restore sweep_fill_done after the trigger's
// minimizeNewton re-arms the sweep (set_window(true) resets it).  The sweep's
// accumulators are intact; this just re-flags completion for readout_done().
EXTERN_CPP void iqtree_gpu_tilederv_mark_sweep_done();
EXTERN_CPP int  iqtree_gpu_tilederv_nnodes_query();
EXTERN_CPP int  iqtree_gpu_tilederv_nbranches_query();
// [ST3-TDBATCH-ONCE] Fill source tag (set by phylotree_gpu.cpp before each
// gpuRunFill; read by the [FILL-T] marker in the fill kernel).
extern "C" const char* st3_get_fill_tag();
extern "C" void        st3_set_fill_tag(const char*);
EXTERN_CPP void iqtree_gpu_tilederv_set_window(bool on);
// [ST3-JACOBI-NEWTON 2026-12-26] Single-branch per-trial-length CUBLAS3 derv.
// For Newton iter 2+ (theta_computed=true) in batch mode, the round's sweep
// value is stale (at the round's STARTING lengths).  This function re-runs the
// per-tile CUBLAS3 derv (perTileInternalDervKernel / perTileTipDervKernel
// reading s_allP rows) for ONE branch at the CURRENT trial length across all
// tiles, returning the correct per-trial (df, ddf) WITHOUT the broken legacy
// ODEMAND/EP path.  node_row/dad_row are s_allP row indices (NOT raw node
// ids); pass node_row=-1 for tip branches.  is_tip selects the tip kernel.
// val0/val1/val2 are the per-(cat,state) transition coefficients at the trial
// length (size val_elems = ncat_mix*nstates), built by the caller from the
// model's eigenvalues.  ptn_invar/ptn_freq are the host-side pattern
// invariance/frequency arrays (size nptn).  Returns false on any failure
// (caller should fall through to the ODEMAND path).
// [ST3-TIPTABLE 2026-12-26] Tip endpoints need the tip_partial_lh state-row
// table (tip_table, nstates*tip_block doubles) + per-pattern tip_states
// (tip_states, [orig_nptn] bytes) to read the leaf side on-device (the
// g_armed.d_tip_table buffer is only H2D'd by the arm path, which the
// Newton single-branch derv does NOT go through).  The caller passes the
// PhyloTree tip_partial_lh pointer + per-pattern states so this function
// H2D's them lazily (cached by pointer identity).
EXTERN_CPP bool iqtree_gpu_tilederv_single_branch_derv(
    double blen, int node_row, int dad_row, bool is_tip,
    const double *val0, const double *val1, const double *val2, size_t val_elems,
    const double *ptn_invar, const double *ptn_freq, size_t nptn,
    double *out_df, double *out_ddf,
    const double *tip_table_host, size_t tip_table_elems,
    const unsigned char *tip_states_host, size_t tip_states_len,
    int tip_block, int tip_denom);
// [RFX15-EPPRE 2026-12-05] The CURRENT fill's resident partial-buffer geometry,
// captured once per fill at the tile loop.  Lets the on-demand re-fill site
// pre-populate the internal EP cache from resident ring partials (zero fill)
// instead of re-implementing the d_allP/ring/root address math.
struct Rfx15RingGeom {
    const double *d_allP      = nullptr;
    double       *d_root_full = nullptr;
    size_t        pstride     = 0;
    size_t        ring        = 0;
    std::vector<int> slot_ring;
    int           vmem_ring_root = -1;
    bool          safe_numeric  = false;
    const UBYTE  *d_scale       = nullptr;
};
EXTERN_CPP const Rfx15RingGeom &iqtree_gpu_ring_geom();
// [RFX15-EPPRE-STREAM 2026-12-05] The fill stream (void*; cast to cudaStream_t
// by the bridge).  Used by the on-demand re-fill site for the EP pre-populate.
EXTERN_CPP void *iqtree_gpu_g4_stream();
// [RFX15-EPPRE 2026-12-05] Ensure the armed branch's EP buffers are allocated
// for the current arm (idempotent, tw-persistent).  Called by the on-demand
// re-fill site before pre-populating the internal EP cache.
EXTERN_CPP bool iqtree_gpu_ensure_ep_cache_alloc(size_t block, size_t maxp);
// [RFX15-EPPRE 2026-12-05] Pre-populate the INTERNAL endpoint cache from the
// resident ring partials BEFORE the first Newton blen trial of a fresh internal
// edge (the ~14.7s/edge re-fill elimination).  Call AFTER iqtree_gpu_arm_branch_derv
// and BEFORE gpuRunFill.  `stream` is passed as void* (cast to cudaStream_t on
// the bridge side) to keep this header free of CUDA types.  Returns true if the
// internal EP cache was published (or was already valid); false on failure
// (caller then re-fills).
EXTERN_CPP bool iqtree_gpu_prepopulate_ep_cache_internal(
    const double *d_allP, double *d_root_full, size_t pstride,
    const std::vector<int> &slot_ring, size_t ring,
    int vmem_ring_root, const UBYTE *d_scale, bool safe_numeric,
    void *stream);
// [RFX15-EPPRE-TIP 2026-12-06] Pre-populate the TIP endpoint cache (d_ep_dad
// only) from the resident ring partial of the internal node so a fresh tip
// edge does NOT fall back to CPU B52 (the ti.size()<20 guard declines the
// re-fill for a single-node tip traversal).
EXTERN_CPP bool iqtree_gpu_prepopulate_ep_cache_tip(
    const double *d_allP, double *d_root_full, size_t pstride,
    const std::vector<int> &slot_ring, size_t ring,
    int vmem_ring_root, const UBYTE *d_scale, bool safe_numeric,
    void *stream);
// [V12AN-EPKEEP 2026-11-26] Is the armed branch a TIP branch (is_tip==1)?  For a
// tip branch d_ep_node is (nil) and only d_ep_dad (the leaf-side endpoint) is
// populated.  The CPU-side [V12AD-FRESHFILL] uses this to PRESERVE the tip's EP
// cache across new-branch derv calls (so the tip's Newton steps reuse d_ep_dad
// with ZERO extra fills) while still invalidating on internal branches.
EXTERN_CPP int iqtree_gpu_ep_is_tip();
// [RFX15-EP-HYGIENE 2026-11-25] Invalidate the endpoint partial cache when model
// parameters (mixture weights, gamma shape, eigenvalues, state freqs) change
// between rounds.  Stale endpoint partials from an old model must never be
// reused; calling this forces the next fill to re-stash d_ep_node/d_ep_dad.
EXTERN_CPP void iqtree_gpu_invalidate_endpoint_cache();

#endif // IQTREE_GPU_BRIDGE_H_

// [RCX-DBG 2026-11-23] crash-location probe for the recompute-on-eviction
// candidate loop (written by iqtree_gpu_bridge.cu's rc_recompute_level, read
// by main.cpp's funcAbort).  Lets a stripped Release binary still say WHERE in
// the loop the SEGV hit: 0 = never entered loop; k+1 = read par_live[k];
// k+1001 = read rc_written[k]; k+2001 = read tdepth[par_of[k]]; k+3001 = read
// slot_ring[k]; k+4001 = read slot_clob[slk]; k+5001 = after cand.push_back.
extern volatile int g_rc_chk;
EXTERN_CPP void iqtree_gpu_dump_ep_partials(const char *tag, int n_elems);

// [RFX15-ODCNT 2026-12-18] Global ODEMAND fire counter.
EXTERN_CPP long iqtree_gpu_odemand_count();
EXTERN_CPP void iqtree_gpu_odemand_bump();
EXTERN_CPP void iqtree_gpu_odemand_count_reset();
