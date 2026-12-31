/*
 * phylokernelfma.cpp
 *
 *  Created on: Sept 25, 2016
 *      Author: minh
 */


#include <vectorclass/vectorclass.h>
#include <vectorclass/vectormath_exp.h>
#include "phylokernel.h"
//#include "phylokernelsafe.h"
//#include "phylokernelmixture.h"
//#include "phylokernelmixrate.h"
//#include "phylokernelsitemodel.h"

#include "phylokernelnew.h"
#include "phylokernelnonrev.h"
#define KERNEL_FIX_STATES
#include "phylokernelnew.h"
#include "phylokernelnonrev.h"

#if !defined(__AVX2__) && !defined(__FMA__) && !defined(__ARM_NEON)
#error "You must compile this file with AVX2 or FMA enabled!"
#endif

void PhyloTree::setDotProductFMA() {
#ifdef BOOT_VAL_FLOAT
		dotProduct = &PhyloTree::dotProductSIMD<float, Vec8f>;
#else
		dotProduct = &PhyloTree::dotProductSIMD<double, Vec4d>;
#endif
        dotProductDouble = &PhyloTree::dotProductSIMD<double, Vec4d>;
}

void PhyloTree::setLikelihoodKernelFMA() {
    vector_size = 4;
    // [NNIDFONLY] When enabled, use the df-only derv kernel for NNI/Newton.
    // Newton only consumes the gradient (df); ddf (hessian) + G_matrix are
    // wasted work. Gated by env var for A/B testing.
    static const bool NNIDFONLY = [](){ const char* v = getenv("IQTREE_NNI_DFONLY"); return v && v[0]=='1'; }();
    static const bool FORCE_NREV = [](){ const char* v = getenv("IQTREE_FORCE_NONREV"); return v && v[0]=='1'; }();
    bool site_model = model_factory && model_factory->model->isSiteSpecificModel();
    // [H4-MIXLEN-GPU 2026-12-06] Mixlen (+H/*H) now supported on GPU:
    // iqtree_gpu_mixlen_pattern_lh_cat populates _pattern_lh_cat after each
    // GPU fill, so RateFree::optimizeWithEM no longer hits the ASSERT.
    // Removed the CPU bypass guard.
    // if (isMixlen()) return;  // [RFX15-MIXLEN-CPU] REMOVED
//    setParsimonyKernelAVX();
#ifdef IQTREE_GPU
    // [B15] GPU persistent partials: keep the CPU partial-likelihood buffer
    // warm across sibling branches so the GPU branch/derv kernels don't pay a
    // redundant CPU fill.  See the flag's doc comment in phylotree.h.
    // [B26] Do NOT skip the reverse-partial clear for the GPU path. B15
    // skipped it to keep the CPU partial buffer "warm" across sibling
    // branches, but that left STALE reverse partials that corrupted the
    // GPU derv (it read stale child partials -> wrong derivatives -> LL
    // -102557). The CPU path clears reverse partials at the end of each
    // optimizeOneBranch, which is what makes the derv's CTI short-circuit to
    // nti~0-1 (fast) while staying correct.  Match the CPU.
    gpu_skip_clear_reverse = false;
    static bool _dbg_flag_once = false;
    if (!_dbg_flag_once && getenv("IQTREE_GPU_DEBUG") && getenv("IQTREE_GPU_DEBUG")[0] != '0') {
        _dbg_flag_once = true;
        fprintf(stderr, "[B15DBG] setLikelihoodKernelFMA: kernel_gpu=%d -> gpu_skip_clear_reverse=%d\n",
                (params && params->kernel_gpu) ? 1 : 0, gpu_skip_clear_reverse ? 1 : 0);
    }
#endif

    if (site_model && ((model_factory && !model_factory->model->isReversible()) || params->kernel_nonrev))
        outError("Site-specific model is not yet supported for nonreversible models");
    
    computeLikelihoodDervMixlenPointer = NULL;

    if (site_model && safe_numeric) {
    	// safe site-specific model
        switch (aln->num_states) {
        case 4:
            computeLikelihoodBranchPointer     = &PhyloTree::computeLikelihoodBranchSIMD    <Vec4d, SAFE_LH, 4, true, true>;
            computeLikelihoodDervPointer       = &PhyloTree::computeLikelihoodDervSIMD      <Vec4d, SAFE_LH, 4, true, true>;
            computePartialLikelihoodPointer    =  &PhyloTree::computePartialLikelihoodSIMD  <Vec4d, SAFE_LH, 4, true, true>;
            computeLikelihoodFromBufferPointer = &PhyloTree::computeLikelihoodFromBufferSIMD<Vec4d, 4, true, true>;
            break;
        case 20:
            computeLikelihoodBranchPointer     = &PhyloTree::computeLikelihoodBranchSIMD    <Vec4d, SAFE_LH, 20, true, true>;
            computeLikelihoodDervPointer       = &PhyloTree::computeLikelihoodDervSIMD      <Vec4d, SAFE_LH, 20, true, true>;
            computePartialLikelihoodPointer    = &PhyloTree::computePartialLikelihoodSIMD   <Vec4d, SAFE_LH, 20, true, true>;
            computeLikelihoodFromBufferPointer = &PhyloTree::computeLikelihoodFromBufferSIMD<Vec4d, 20, true, true>;
            break;
        default:
            computeLikelihoodBranchPointer     = &PhyloTree::computeLikelihoodBranchGenericSIMD    <Vec4d, SAFE_LH, true, true>;
            computeLikelihoodDervPointer       = &PhyloTree::computeLikelihoodDervGenericSIMD      <Vec4d, SAFE_LH, true, true>;
            computePartialLikelihoodPointer    = &PhyloTree::computePartialLikelihoodGenericSIMD   <Vec4d, SAFE_LH, true, true>;
            computeLikelihoodFromBufferPointer = &PhyloTree::computeLikelihoodFromBufferGenericSIMD<Vec4d, true, true>;
            break;
        }
#ifdef IQTREE_GPU
        if (params->kernel_gpu) {
            // [RFX15-PLUSI-CPUFALLBACK] Capture exact-CPU triple before GPU swap.
            computeLikelihoodBranchPointerCPU     = computeLikelihoodBranchPointer;
            computePartialLikelihoodPointerCPU    = computePartialLikelihoodPointer;
            computeLikelihoodFromBufferPointerCPU = computeLikelihoodFromBufferPointer;
            computeLikelihoodBranchPointer = &PhyloTree::computeLikelihoodBranchGPU;
            computeLikelihoodDervPointer   = &PhyloTree::computeLikelihoodDervGPU;
        }
#endif
        return;
    }

    if (site_model) {
        switch (aln->num_states) {
        case 4:
            computeLikelihoodBranchPointer     = &PhyloTree::computeLikelihoodBranchSIMD    <Vec4d, NORM_LH, 4, true, true>;
            computeLikelihoodDervPointer       = &PhyloTree::computeLikelihoodDervSIMD      <Vec4d, NORM_LH, 4, true, true>;
            computePartialLikelihoodPointer    =  &PhyloTree::computePartialLikelihoodSIMD  <Vec4d, NORM_LH, 4, true, true>;
            computeLikelihoodFromBufferPointer = &PhyloTree::computeLikelihoodFromBufferSIMD<Vec4d, 4, true, true>;
            break;
        case 20:
            computeLikelihoodBranchPointer     = &PhyloTree::computeLikelihoodBranchSIMD    <Vec4d, NORM_LH, 20, true, true>;
            computeLikelihoodDervPointer       = &PhyloTree::computeLikelihoodDervSIMD      <Vec4d, NORM_LH, 20, true, true>;
            computePartialLikelihoodPointer    = &PhyloTree::computePartialLikelihoodSIMD   <Vec4d, NORM_LH, 20, true, true>;
            computeLikelihoodFromBufferPointer = &PhyloTree::computeLikelihoodFromBufferSIMD<Vec4d, 20, true, true>;
            break;
        default:
            ASSERT(0);
            break;
        }
#ifdef IQTREE_GPU
        if (params->kernel_gpu) {
            // [RFX15-PLUSI-CPUFALLBACK] Capture exact-CPU triple before GPU swap.
            computeLikelihoodBranchPointerCPU     = computeLikelihoodBranchPointer;
            computePartialLikelihoodPointerCPU    = computePartialLikelihoodPointer;
            computeLikelihoodFromBufferPointerCPU = computeLikelihoodFromBufferPointer;
            computeLikelihoodBranchPointer = &PhyloTree::computeLikelihoodBranchGPU;
            computeLikelihoodDervPointer   = &PhyloTree::computeLikelihoodDervGPU;
        }
#endif
        return;
    }

    if ((model_factory && !model_factory->model->isReversible()) || params->kernel_nonrev || FORCE_NREV) {
        // if nonreversible model
        if (safe_numeric)
        switch (aln->num_states) {
        case 4:
            computeLikelihoodBranchPointer  = &PhyloTree::computeNonrevLikelihoodBranchSIMD <Vec4d, SAFE_LH, 4, true>;
            computeLikelihoodDervPointer    = &PhyloTree::computeNonrevLikelihoodDervSIMD   <Vec4d, SAFE_LH, 4, true>;
            computePartialLikelihoodPointer = &PhyloTree::computeNonrevPartialLikelihoodSIMD<Vec4d, SAFE_LH, 4, true>;
            break;
        case 20:
            computeLikelihoodBranchPointer  = &PhyloTree::computeNonrevLikelihoodBranchSIMD <Vec4d, SAFE_LH, 20, true>;
            computeLikelihoodDervPointer    = &PhyloTree::computeNonrevLikelihoodDervSIMD   <Vec4d, SAFE_LH, 20, true>;
            computePartialLikelihoodPointer = &PhyloTree::computeNonrevPartialLikelihoodSIMD<Vec4d, SAFE_LH, 20, true>;
            break;
        default:
            computeLikelihoodBranchPointer  = &PhyloTree::computeNonrevLikelihoodBranchGenericSIMD <Vec4d, SAFE_LH, true>;
            computeLikelihoodDervPointer    = &PhyloTree::computeNonrevLikelihoodDervGenericSIMD   <Vec4d, SAFE_LH, true>;
            computePartialLikelihoodPointer = &PhyloTree::computeNonrevPartialLikelihoodGenericSIMD<Vec4d, SAFE_LH, true>;
            break;
        } else {
            switch (aln->num_states) {
                case 4:
                    computeLikelihoodBranchPointer  = &PhyloTree::computeNonrevLikelihoodBranchSIMD <Vec4d, NORM_LH, 4, true>;
                    computeLikelihoodDervPointer    = &PhyloTree::computeNonrevLikelihoodDervSIMD   <Vec4d, NORM_LH, 4, true>;
                    computePartialLikelihoodPointer = &PhyloTree::computeNonrevPartialLikelihoodSIMD<Vec4d, NORM_LH, 4, true>;
                    break;
                case 20:
                    computeLikelihoodBranchPointer  = &PhyloTree::computeNonrevLikelihoodBranchSIMD <Vec4d, NORM_LH, 20, true>;
                    computeLikelihoodDervPointer    = &PhyloTree::computeNonrevLikelihoodDervSIMD   <Vec4d, NORM_LH, 20, true>;
                    computePartialLikelihoodPointer = &PhyloTree::computeNonrevPartialLikelihoodSIMD<Vec4d, NORM_LH, 20, true>;
                    break;
                default:
                    computeLikelihoodBranchPointer  = &PhyloTree::computeNonrevLikelihoodBranchGenericSIMD <Vec4d, NORM_LH, true>;
                    computeLikelihoodDervPointer    = &PhyloTree::computeNonrevLikelihoodDervGenericSIMD   <Vec4d, NORM_LH, true>;
                    computePartialLikelihoodPointer = &PhyloTree::computeNonrevPartialLikelihoodGenericSIMD<Vec4d, NORM_LH, true>;
                    break;
            }
        }

        computeLikelihoodFromBufferPointer = NULL;
        return;        
    }

    if (safe_numeric) {
        switch(aln->num_states) {
        case 4:
            computeLikelihoodBranchPointer     = &PhyloTree::computeLikelihoodBranchSIMD    <Vec4d, SAFE_LH, 4, true>;
            computeLikelihoodDervPointer       = &PhyloTree::computeLikelihoodDervSIMD      <Vec4d, SAFE_LH, 4, true>;
            computeLikelihoodDervMixlenPointer = &PhyloTree::computeLikelihoodDervMixlenSIMD<Vec4d, SAFE_LH, 4, true>;
            computePartialLikelihoodPointer    = &PhyloTree::computePartialLikelihoodSIMD   <Vec4d, SAFE_LH, 4, true>;
            computeLikelihoodFromBufferPointer = &PhyloTree::computeLikelihoodFromBufferSIMD<Vec4d, 4, true>;
            break;
        case 20:
            computeLikelihoodBranchPointer     = &PhyloTree::computeLikelihoodBranchSIMD    <Vec4d, SAFE_LH, 20, true>;
            computeLikelihoodDervPointer       = &PhyloTree::computeLikelihoodDervSIMD      <Vec4d, SAFE_LH, 20, true>;
            computeLikelihoodDervMixlenPointer = &PhyloTree::computeLikelihoodDervMixlenSIMD<Vec4d, SAFE_LH, 20, true>;
            computePartialLikelihoodPointer    = &PhyloTree::computePartialLikelihoodSIMD   <Vec4d, SAFE_LH, 20, true>;
            computeLikelihoodFromBufferPointer = &PhyloTree::computeLikelihoodFromBufferSIMD<Vec4d, 20, true>;
            break;
        default:
            computeLikelihoodBranchPointer     = &PhyloTree::computeLikelihoodBranchGenericSIMD    <Vec4d, SAFE_LH, true>;
            computeLikelihoodDervPointer       = &PhyloTree::computeLikelihoodDervGenericSIMD      <Vec4d, SAFE_LH, true>;
            computeLikelihoodDervMixlenPointer = &PhyloTree::computeLikelihoodDervMixlenGenericSIMD<Vec4d, SAFE_LH, true>;
            computePartialLikelihoodPointer    = &PhyloTree::computePartialLikelihoodGenericSIMD   <Vec4d, SAFE_LH, true>;
            computeLikelihoodFromBufferPointer = &PhyloTree::computeLikelihoodFromBufferGenericSIMD<Vec4d, true>;
            break;
        }
#ifdef IQTREE_GPU
        if (params->kernel_gpu) {
            // [RFX15-PLUSI-CPUFALLBACK] Capture exact-CPU triple before GPU swap.
            computeLikelihoodBranchPointerCPU     = computeLikelihoodBranchPointer;
            computePartialLikelihoodPointerCPU    = computePartialLikelihoodPointer;
            computeLikelihoodFromBufferPointerCPU = computeLikelihoodFromBufferPointer;
            computeLikelihoodBranchPointer = &PhyloTree::computeLikelihoodBranchGPU;
            computeLikelihoodDervPointer   = &PhyloTree::computeLikelihoodDervGPU;
            computeLikelihoodFromBufferPointer = &PhyloTree::computeLikelihoodFromBufferGPU;
        }
#endif
        return;
    }

	switch(aln->num_states) {
	case 4:
        computeLikelihoodBranchPointer     = &PhyloTree::computeLikelihoodBranchSIMD    <Vec4d, NORM_LH, 4, true>;
        if (NNIDFONLY)
            computeLikelihoodDervPointer   = &PhyloTree::computeLikelihoodDervSIMD      <Vec4d, NORM_LH, 4, true, false, true>;
        else
            computeLikelihoodDervPointer   = &PhyloTree::computeLikelihoodDervSIMD      <Vec4d, NORM_LH, 4, true>;
        computeLikelihoodDervMixlenPointer = &PhyloTree::computeLikelihoodDervMixlenSIMD<Vec4d, NORM_LH, 4, true>;
        computePartialLikelihoodPointer    = &PhyloTree::computePartialLikelihoodSIMD   <Vec4d, NORM_LH, 4, true>;
        computeLikelihoodFromBufferPointer = &PhyloTree::computeLikelihoodFromBufferSIMD<Vec4d, 4, true>;
#ifdef IQTREE_GPU
        if (params && params->kernel_gpu) {
            // [RFX15-PLUSI-CPUFALLBACK] Capture exact-CPU triple before GPU swap.
            computeLikelihoodBranchPointerCPU     = computeLikelihoodBranchPointer;
            computePartialLikelihoodPointerCPU    = computePartialLikelihoodPointer;
            computeLikelihoodFromBufferPointerCPU = computeLikelihoodFromBufferPointer;
            computeLikelihoodBranchPointer = &PhyloTree::computeLikelihoodBranchGPU;
            computeLikelihoodDervPointer   = &PhyloTree::computeLikelihoodDervGPU;
            // NNI/Newton per-pattern score reduction -> GPU (reads the
            // CPU-produced theta_all the derv fill wrote; CPU-identical).
            computeLikelihoodFromBufferPointer = &PhyloTree::computeLikelihoodFromBufferGPU;
        }
#endif
		break;
	case 20:
        computeLikelihoodBranchPointer     = &PhyloTree::computeLikelihoodBranchSIMD    <Vec4d, NORM_LH, 20, true>;
        if (NNIDFONLY)
            computeLikelihoodDervPointer   = &PhyloTree::computeLikelihoodDervSIMD      <Vec4d, NORM_LH, 20, true, false, true>;
        else
            computeLikelihoodDervPointer   = &PhyloTree::computeLikelihoodDervSIMD      <Vec4d, NORM_LH, 20, true>;
        computeLikelihoodDervMixlenPointer = &PhyloTree::computeLikelihoodDervMixlenSIMD<Vec4d, NORM_LH, 20, true>;
        computePartialLikelihoodPointer    = &PhyloTree::computePartialLikelihoodSIMD   <Vec4d, NORM_LH, 20, true>;
        computeLikelihoodFromBufferPointer = &PhyloTree::computeLikelihoodFromBufferSIMD<Vec4d, 20, true>;
#ifdef IQTREE_GPU
        if (params && params->kernel_gpu) {
            // [RFX15-PLUSI-CPUFALLBACK] Capture exact-CPU triple before GPU swap.
            computeLikelihoodBranchPointerCPU     = computeLikelihoodBranchPointer;
            computePartialLikelihoodPointerCPU    = computePartialLikelihoodPointer;
            computeLikelihoodFromBufferPointerCPU = computeLikelihoodFromBufferPointer;
            computeLikelihoodBranchPointer = &PhyloTree::computeLikelihoodBranchGPU;
            computeLikelihoodDervPointer   = &PhyloTree::computeLikelihoodDervGPU;
            // [RFX15 2026-11-25] Bug #2 fix (Google): the host has FMA3, so THIS
            // setLikelihoodKernelFMA is the ACTIVE pointer selector (NOT
            // phylotreeavx.cpp). The NORM_LH reversible case-20 GPU override
            // previously left FromBuffer as computeLikelihoodFromBufferSIMD
            // <Vec4d,20,TRUE,false>, so optimizeOneBranch -> computeLikelihood
            // FromBuffer() called the SIMD kernel directly and hit
            // ASSERT(theta_all && theta_computed) when the GPU derv path
            // returned with theta_computed==0. Point it at the GPU FromBuffer
            // (exactly like the case-4 block above) so a !theta_computed
            // delegates cleanly to computeLikelihoodBranchGPU.
            computeLikelihoodFromBufferPointer = &PhyloTree::computeLikelihoodFromBufferGPU;
        }
#endif
		break;
	default:
        ASSERT(0);
		break;
	}
}

