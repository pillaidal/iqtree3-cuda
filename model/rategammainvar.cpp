/***************************************************************************
 *   Copyright (C) 2009-2015 by                                            *
 *   BUI Quang Minh <minh.bui@univie.ac.at>                                *
 *   Lam-Tung Nguyen <nltung@gmail.com>                                    *
 *                                                                         *
 *                                                                         *
 *   This program is free software; you can redistribute it and/or modify  *
 *   it under the terms of the GNU General Public License as published by  *
 *   the Free Software Foundation; either version 2 of the License, or     *
 *   (at your option) any later version.                                   *
 *                                                                         *
 *   This program is distributed in the hope that it will be useful,       *
 *   but WITHOUT ANY WARRANTY; without even the implied warranty of        *
 *   MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the         *
 *   GNU General Public License for more details.                          *
 *                                                                         *
 *   You should have received a copy of the GNU General Public License     *
 *   along with this program; if not, write to the                         *
 *   Free Software Foundation, Inc.,                                       *
 *   59 Temple Place - Suite 330, Boston, MA  02111-1307, USA.             *
 ***************************************************************************/
#include "rategammainvar.h"
#include "utils/tools.h"  // [RFX15-PLUSI-CPUFALLBACK] Params::getInstance().kernel_gpu

// [RFX15-PLUSI-MWRES-GUARD 2026-12-24] When the +I CPU-EM fallback is active,
// the MWRES rate-class cache must NOT be used for the gamma-shape Brent
// objective (RateGamma::computeFunction / targetFunk).  The MWRES cache was
// populated during a GPU fill whose ptn_invar / root partials are stale or
// underflowed for the +I model, so rescore-from-cache returns a wrong scalar
// (observed: pinvar=0 -> lnL -8106 vs pure-CPU -5369.9).  Setting this flag
// makes rfx15_mwres_rate_rescore_score() return false, forcing the exact CPU
// computeLikelihood path for every alpha trial during the +I EM.  Cleared
// before returning so subsequent (non-+I) rounds / model optimisation keep
// the MWRES fast path.
extern void rfx15_mwres_set_plusi_guard(bool on);

RateGammaInvar::RateGammaInvar(int ncat, double shape, bool median,
		double p_invar_sites, string optimize_alg, PhyloTree *tree, bool testParamDone) :
		RateInvar(p_invar_sites, tree), RateGamma(ncat, shape, median, tree) {
	name = "+I" + name;
	full_name = "Invar+" + full_name;
    this->optimize_alg = optimize_alg;
    cur_optimize = 0;
    this->testParamDone = testParamDone;
    for (int cat = 0; cat < ncategory; cat++) {
        rates[cat] = 1.0 / (1.0 - p_invar);
    }
	computeRates();
}

void RateGammaInvar::setPInvar(double pInvar) {
    p_invar = pInvar;
    for (int cat = 0; cat < ncategory; cat++)
        rates[cat] = 1.0/(1.0-p_invar);
    computeRates();
}

void RateGammaInvar::startCheckpoint() {
    checkpoint->startStruct("RateGammaInvar");
}

void RateGammaInvar::saveCheckpoint() {
    RateInvar::saveCheckpoint();
    RateGamma::saveCheckpoint();
}

void RateGammaInvar::restoreCheckpoint() {
    // should restore p_invar first before gamma, because RateGamma will call computeRates()
    RateInvar::restoreCheckpoint();
    for (int cat = 0; cat < ncategory; cat++) {
        rates[cat] = 1.0 / (1.0 - p_invar);
    }
    RateGamma::restoreCheckpoint();
}

void RateGammaInvar::setNCategory(int ncat) {
	RateGamma::setNCategory(ncat);
    for (int cat = 0; cat < ncategory; cat++) {
        rates[cat] = 1.0 / (1.0 - p_invar);
    }
	name = "+I" + name;
	full_name = "Invar+" + full_name;
	computeRates();
}

string RateGammaInvar::getNameParams() {
	return RateInvar::getNameParams() + RateGamma::getNameParams();
}

double RateGammaInvar::computeFunction(double value) {
	{
		static int _gri = 0;
		if (getenv("IQTREE_GS_TRACE") && _gri < 60)
			fprintf(stderr, "[GRI-ENTRY %d] RateGammaInvar::computeFunction value=%.6f cur_opt=%d this=%p\n",
					_gri++, value, cur_optimize, (void*)this), fflush(stderr);
	}
	if (cur_optimize == 0) {
		gamma_shape = value;
		{
			static int _gri2 = 0;
			if (getenv("IQTREE_GS_TRACE") && _gri2 < 20)
				fprintf(stderr, "[GRI-SET %d] gamma_shape=%.6f gs_field_now=%.6f this=%p ncat=%d rates[0..3]=%.4f,%.4f,%.4f,%.4f\n",
						_gri2++, value, gamma_shape, (void*)this, ncategory,
						ncategory>0?rates[0]:0, ncategory>1?rates[1]:0, ncategory>2?rates[2]:0, ncategory>3?rates[3]:0), fflush(stderr);
		}
	}
	else {
		p_invar = value;
        for (int cat = 0; cat < ncategory; cat++)
            rates[cat] = 1.0/(1.0-p_invar);
    }
	// need to compute rates again if p_inv or Gamma shape changes!
	computeRates();
	{
		static int _gri3 = 0;
		if (getenv("IQTREE_GS_TRACE") && _gri3 < 60)
			fprintf(stderr, "[GRI-AFTER %d] value=%.6f cur_opt=%d gs=%.6f pinv=%.6f ncat=%d rates[0..3]=%.4f,%.4f,%.4f,%.4f\n",
					_gri3++, value, cur_optimize, gamma_shape, p_invar, ncategory,
					ncategory>0?rates[0]:0, ncategory>1?rates[1]:0, ncategory>2?rates[2]:0, ncategory>3?rates[3]:0), fflush(stderr);
	}
	phylo_tree->clearAllPartialLH();
	{
		static int _gri4 = 0;
		if (getenv("IQTREE_GS_TRACE") && _gri4 < 30)
			fprintf(stderr, "[GRI-CALL %d] calling computeLikelihood value=%.6f gs=%.6f\n",
					_gri4++, value, gamma_shape), fflush(stderr);
	}
	double _lh = -phylo_tree->computeLikelihood();
	{
		static int _gri5 = 0;
		if (getenv("IQTREE_GS_TRACE") && _gri5 < 30)
			fprintf(stderr, "[GRI-RET %d] computeLikelihood returned lh=%.6f value=%.6f gs=%.6f\n",
					_gri5++, _lh, value, gamma_shape), fflush(stderr);
	}
	return _lh;
}

void RateGammaInvar::writeInfo(ostream &out) {
	RateInvar::writeInfo(out);
	RateGamma::writeInfo(out);
}

void RateGammaInvar::writeParameters(ostream &out) {
	RateInvar::writeParameters(out);
	RateGamma::writeParameters(out);
}

void RateGammaInvar::setVariables(double *variables) {
	RateGamma::setVariables(variables);
	int gid = RateGamma::getNDim();
	RateInvar::setVariables(variables+gid);
}

bool RateGammaInvar::getVariables(double *variables) {
	int gid = RateGamma::getNDim();
	bool changed = RateGamma::getVariables(variables);
	changed |= RateInvar::getVariables(variables+gid);
    if (changed) {
        // need to compute rates again if p_inv or Gamma shape changes!
        RateGamma::computeRates();
    }
    return changed;
}

double RateGammaInvar::targetFunk(double x[]) {
	ASSERT(phylo_tree);
	getVariables(x);
	phylo_tree->clearAllPartialLH();
	return -phylo_tree->computeLikelihood();
}

void RateGammaInvar::setBounds(double *lower_bound, double *upper_bound, bool *bound_check) {
	int gid = RateGamma::getNDim();
	RateGamma::setBounds(lower_bound, upper_bound, bound_check);
	RateInvar::setBounds(lower_bound+gid, upper_bound+gid, bound_check+gid);
}

double RateGammaInvar::optimizeParameters(double gradient_epsilon) {

	int ndim = getNDim();

	// return if nothing to be optimized
    if (ndim == 0) {
        return phylo_tree->computeLikelihood();
    }
    if (verbose_mode >= VB_MED) {
        cout << "Optimizing " << name << " model parameters by " << optimize_alg << " algorithm..." << endl;
    }
	if (optimize_alg.find("EM_RR") != string::npos) {
        return randomRestartOptimization(gradient_epsilon);
    } else if (optimize_alg.find("Brent") != string::npos || phylo_tree->aln->frac_const_sites == 0.0 || isFixPInvar() || isFixGammaShape()) {
		{
		if (getenv("IQTREE_GS_TRACE"))
			fprintf(stderr, "[GRI-PRELH] calling computeLikelihood for baseline\n"), fflush(stderr);
	}
	// [RFX15-BASELINE-CLEAR 2026-12-07] The baseline computeLikelihood()
	// returns 0.0 on the GPU when the current-it branch partials are already
	// computed: computeTraversalInfo short-circuits (partial_lh_computed set),
	// traversal_info stays empty, no full-traversal GPU fill runs, and the
	// branch-only CPU score is taken against zeroed subtree partials.
	// clearAllPartialLH() forces a fresh full-traversal GPU fill so the
	// KILLSPIN per-tile ROOT-lnL reduce returns the exact root lnL -- the
	// exact same fix the gamma-sweep computeFunction uses (rategamma.cpp).
	// This supersedes the old RFX15-GRI-ZEROLH -1e10 workaround (now removed),
	// restoring real meaning to the ASSERT(gamma_lh >= lh-0.1) sanity check.
	phylo_tree->clearAllPartialLH();
	double lh = phylo_tree->computeLikelihood();
	{
		if (getenv("IQTREE_GS_TRACE"))
			fprintf(stderr, "[GRI-PRELH] computeLikelihood returned lh=%.6f\n", lh), fflush(stderr);
	}
		cur_optimize = 0;
		double gamma_lh = RateGamma::optimizeParameters(gradient_epsilon);
		{
			if (getenv("IQTREE_GS_TRACE"))
				fprintf(stderr, "[GRI-ASSERT] gamma_lh=%.6f lh=%.6f diff=%.6f need=%.6f\n",
						gamma_lh, lh, gamma_lh - lh, lh - 0.1), fflush(stderr);
		}
		ASSERT(gamma_lh >= lh-0.1);
		cur_optimize = 1;
		double invar_lh = -DBL_MAX;
        invar_lh = RateInvar::optimizeParameters(gradient_epsilon);
		ASSERT(invar_lh >= gamma_lh-0.1);
        cur_optimize = 0;
        return invar_lh;
	} else if (optimize_alg.find("EM") != string::npos) {
        return optimizeWithEM(gradient_epsilon);
    } else if (optimize_alg.find("BFGS") != string::npos) {
        //if (freq_type == FREQ_ESTIMATE) scaleStateFreq(false);
        double *variables = new double[ndim+1];
        double *upper_bound = new double[ndim+1];
        double *lower_bound = new double[ndim+1];
        bool *bound_check = new bool[ndim+1];
        double score;

        // by BFGS algorithm
        setVariables(variables);
        setBounds(lower_bound, upper_bound, bound_check);

        score = -minimizeMultiDimen(variables, ndim, lower_bound, upper_bound, bound_check, max(gradient_epsilon, TOL_GAMMA_SHAPE));

        getVariables(variables);

        phylo_tree->clearAllPartialLH();
        score = phylo_tree->computeLikelihood();

        delete [] bound_check;
        delete [] lower_bound;
        delete [] upper_bound;
        delete [] variables;

        return score;
    } else {
        string errMsg = "Unknown optimization algorithm: " + optimize_alg;
        outError(errMsg.c_str());
        return 0.0;
    }
}


int RateGammaInvar::computePatternRates(DoubleVector &pattern_rates, IntVector &pattern_cat) {
	//cout << "Computing Gamma site rates by empirical Bayes..." << endl;

	phylo_tree->computePatternLhCat(WSL_RATECAT);

	int npattern = phylo_tree->aln->getNPattern();
	pattern_rates.resize(npattern);
	pattern_cat.resize(npattern);

	double *lh_cat = phylo_tree->_pattern_lh_cat;
	for (int i = 0; i < npattern; i++) {
		double sum_rate = 0.0, sum_lh = phylo_tree->ptn_invar[i];
		int best = 0;
        double best_lh = phylo_tree->ptn_invar[i];
		for (int c = 0; c < ncategory; c++) {
			sum_rate += rates[c] * lh_cat[c];
			sum_lh += lh_cat[c];
			if (lh_cat[c] > best_lh || (lh_cat[c] == best_lh && random_double()<0.5)) { // break tie at random
                best = c+1;
                best_lh = lh_cat[c];
            }
		}
		pattern_rates[i] = sum_rate / sum_lh;
		pattern_cat[i] = best;
		lh_cat += ncategory;
	}
    return ncategory+1;
}

double RateGammaInvar::optimizeWithEM(double gradient_epsilon) {
    // [RFX15-PLUSI-CPUFALLBACK 2026-12-24] When +I is active AND --kernel-gpu
    // is on, route the ENTIRE +I EM (E-step computePatternLhCat + M-step
    // computeLikelihood) to the EXACT CPU path.  The GPU fill's per-category
    // root partials underflow for higher gamma categories on small trees,
    // which corrupts the E-step's per-cat linear sum and drives p_invar to
    // the wrong value.  The CPU EM is fast enough for +I models (small
    // datasets, < 1 sec).  This is a clean, safe fallback — the GPU path
    // remains active for all non-+I models where parity is bit-exact.
    // [RFX15-PLUSI-CPUFALLBACK 2026-12-24] When +I is active AND --kernel-gpu
    // is on, route the ENTIRE +I EM (E-step computePatternLhCat + M-step
    // computeLikelihood) to the EXACT CPU path by swapping the kernel dispatch
    // pointer triple (Branch/Partial/FromBuffer) to the exact-CPU SIMD kernels
    // captured in setLikelihoodKernelAVX, then restoring the GPU triple.
    // The GPU +I fill's per-category root partials underflow for higher gamma
    // categories on small trees, corrupting the E-step's per-cat linear sum and
    // driving p_invar wrong.  The CPU EM is <1 sec on +I datasets, so a clean
    // CPU fallback is strictly safer.  (Flipping Params::kernel_gpu alone is NOT
    // sufficient — the dispatch pointers were already swapped to the GPU kernels
    // at startup in setLikelihoodKernelAVX.)
    const bool _plusi_cpu_em = Params::getInstance().kernel_gpu
        && (phylo_tree->computeLikelihoodBranchPointerCPU != nullptr);
    if (_plusi_cpu_em) {
        phylo_tree->computeLikelihoodBranchPointer     = phylo_tree->computeLikelihoodBranchPointerCPU;
        phylo_tree->computePartialLikelihoodPointer    = phylo_tree->computePartialLikelihoodPointerCPU;
        phylo_tree->computeLikelihoodFromBufferPointer = phylo_tree->computeLikelihoodFromBufferPointerCPU;
        // Clear GPU stale partials so the CPU EM recomputes from scratch.
        phylo_tree->clearAllPartialLH();
        // [RFX15-PLUSI-TIPFIX 2026-12-24] Recompute the tip partials from
        // scratch (CPU-side) so the CPU SIMD kernel does NOT read stale
        // GPU-written tip_partial_lh.  clearAllPartialLH() clears the flags
        // but does NOT recompute the tips; the CPU kernel assumes they are
        // already valid and reads them directly, giving a wrong lnL
        // (observed: pinvar=0 -> -8108 vs pure-CPU -5377.9).
        phylo_tree->computeTipPartialLikelihood();
        // [RFX15-PLUSI-MWRES-GUARD] Force the gamma-shape Brent objective to
        // use the exact CPU computeLikelihood (skip the stale MWRES cache).
        rfx15_mwres_set_plusi_guard(true);
    }
    double curlh = phylo_tree->computeLikelihood();
    cur_optimize = 0;
    double gamma_lh = RateGamma::optimizeParameters(gradient_epsilon);
    ASSERT(gamma_lh > curlh - 1.0);
    curlh = gamma_lh;

    size_t ncat = getNRate();
    size_t nptn = phylo_tree->aln->getNPattern();
    size_t nSites = phylo_tree->aln->getNSite();

    // Compute the pattern likelihood for each category (invariable and variable category)
    phylo_tree->computePatternLhCat(WSL_RATECAT);
    // [RFX15-PTNINVAR 2026-12-17] Snapshot ptn_invar AS SET BY THE FILL
    // (computePatternLhCat -> computeLikelihoodBranch -> GPU fill ->
    // computeTipPartialLikelihood -> computePtnInvar).  This is the value the
    // CPU path uses for its initial lnL.  computePtnInvar() is called AFTER
    // this snapshot (as in the upstream source) and may RESET the buffer.
    phylo_tree->computePtnInvar();

    double ppInvar = 0;
    for (size_t ptn = 0; ptn < nptn; ptn++) {
        double *this_lk_cat = phylo_tree->_pattern_lh_cat + ptn * ncat;
        double lk_ptn = phylo_tree->ptn_invar[ptn];
        for (size_t cat = 0; cat < ncat; cat++) {
            lk_ptn += this_lk_cat[cat];
        }
        ASSERT(lk_ptn != 0.0);
        ppInvar += (phylo_tree->ptn_invar[ptn]) * phylo_tree->ptn_freq[ptn] / lk_ptn;
    }

    double newPInvar = ppInvar / nSites;
    ASSERT(newPInvar < 1.0);
    //double curPInv = getPInvar();
//    setPInvar(newPInvar);
    p_invar = newPInvar;
    phylo_tree->clearAllPartialLH();
//    phylo_tree->scaleLength((1-newPInvar)/(1-curPInv));
    double pinvLH = phylo_tree->computeLikelihood();
    ASSERT(pinvLH > curlh - 1.0);
    if (_plusi_cpu_em) {
        // Restore the GPU dispatch pointers so subsequent rounds/fills use GPU.
        // computePartialLikelihoodPointer is NEVER swapped to a GPU kernel
        // (the GPU fill runs via free functions inside computeLikelihoodBranchGPU),
        // so it still holds the exact-CPU pointer we set above and needs no restore.
        phylo_tree->computeLikelihoodBranchPointer     = &PhyloTree::computeLikelihoodBranchGPU;
        phylo_tree->computeLikelihoodFromBufferPointer = &PhyloTree::computeLikelihoodFromBufferGPU;
        // [RFX15-PLUSI-MWRES-GUARD] Re-enable the MWRES fast path for the next
        // round's model optimisation (non-+I rounds keep the cache).
        rfx15_mwres_set_plusi_guard(false);
    }
    return pinvLH;
}

double RateGammaInvar::randomRestartOptimization(double gradient_epsilon) {
    if (testParamDone) {
        return optimizeWithEM(gradient_epsilon);
    }
    double frac_const = phylo_tree->aln->frac_const_sites;
    double bestLogl = phylo_tree->getCurScore();
    double bestAlpha = 0.0;
    double bestPInvar = 0.0;
    double testInterval = (frac_const - MIN_PINVAR*2) / 10;
    double initPInv = MIN_PINVAR;
    double initAlpha = getGammaShape();

    while (initPInv <= frac_const) {
        if (verbose_mode >= VB_MED) {
            cout << endl;
            cout << "Testing with init. pinv = " << initPInv << " / init. alpha = " << initAlpha << endl;
        }
        setPInvar(initPInv);
        setGammaShape(initAlpha);
        phylo_tree->clearAllPartialLH();
        double logl = optimizeWithEM(gradient_epsilon);
        double estAlpha = getGammaShape();
        double estPInv = getPInvar();

        if (verbose_mode >= VB_MED) {
            cout << "Est. alpha: " << estAlpha << " / Est. pinv: " << estPInv
            << " / Logl: " << logl << endl;
        }

        initPInv = initPInv + testInterval;

        if (logl > bestLogl) {
            bestLogl = logl;
            bestAlpha = estAlpha;
            bestPInvar = estPInv;
        }
    }

    if (verbose_mode >= VB_MED) {
        cout << "Best gamma shape: " << bestAlpha << " / best p_inv: " << bestPInvar
        << " / logl: " << bestLogl << endl;
    }

    setPInvar(bestPInvar);
    setGammaShape(bestAlpha);
    phylo_tree->clearAllPartialLH();
    testParamDone = true;
    return phylo_tree->computeLikelihood();
}


double RateGammaInvar::meanRates() {
	double ret = 0.0;
	for (int i = 0; i < ncategory; i++)
		ret += rates[i];
    ret *= (1.0-getPInvar())/ncategory;
	return ret;
}

/**
 * rescale rates s.t. mean rate is equal to 1, useful for FreeRate model
 * @return rescaling factor
 */
double RateGammaInvar::rescaleRates() {
	double norm = meanRates();
	for (int i = 0; i < ncategory; i++)
		rates[i] /= norm;
	return norm;
}






