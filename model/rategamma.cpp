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
#include "tree/phylotree.h"
#include "rategamma.h"
#include <cmath>
#include <chrono>
#include <atomic>
#include <limits>
#include <dlfcn.h>

// [RFX15-GAMMA-INVAL 2026-12-09] The GPU bridge publishes a full-tree scalar
// lnL (g_armed.root_total_lnl / _valid) after each full-traversal fill and
// the KILLSPIN fast path in computeLikelihoodBranchGPU returns it directly
// when valid.  That scalar is NOT keyed on the gamma rate distribution, and
// RateGamma::clearAllPartialLH() only clears CPU partial_lh flags (it does not
// touch root_total_lnl_valid), so a per-alpha scoring call that skips a fresh
// fill (FILL-SKIP / B69-P4 / KILLSPIN-EM) silently consumes the PREVIOUS
// alpha's tree lnL -> a flat/stale objective surface -> Brent mis-converges
// (alpha ~9.5 / -14425 instead of alpha ~998 / -14406).  Declare the
// bridge's invalidator (defined in gpu/iqtree_gpu_bridge.cu; extern "C++" so
// this model TU needs no include/link edge on the CUDA bridge) and call it on
// every gamma-rate change so the stale scalar is unconsumable.
// [RFX15-RATESCORE-CPU 2026-12-09] Goal #2 isolation experiment: provide a
// CPU-only definition of computeLikelihoodGPURescore() that returns NAN.  In
// the GPU binary this weak symbol is overridden by the real (strong)
// definition in tree/phylotree_gpu.cpp; in the CPU-only binary it links to
// this fallback so the IQTREE_RATESCORE=1 hook still compiles/links AND the
// optimizer falls through to the plain-CPU computeLikelihood() path.  This
// lets us A/B whether the alpha-misconvergence is GPU-specific or in the
// shared optimizer.  Bit-identical behavior in both builds (the hook is gated
// on IQTREE_RATESCORE=1; the real GPU def returns a finite value, the weak
// def returns NAN -> CPU path).
// Weak symbol: overridden by the strong GPU definition when present.
__attribute__((weak)) double PhyloTree::computeLikelihoodGPURescore() {
  return std::numeric_limits<double>::quiet_NaN();
}
// Weak default for the fill-cache invalidator function-pointer (null = CPU
// binary or bridge not loaded).  The CUDA bridge overrides this in a static
// initializer to point at iqtree_gpu_fill_cache_invalidate().
// [RFX15-GAMMA-INVAL-FILLCACHE 2026-12-09] ROOT-CAUSE FIX for the per-alpha
// RATESCORE surface mismatch: on every gamma-rate change, invalidate the GPU
// fill cache so the next fill is a MISS and the computePartialInfo echild-
// refresh loop rebuilds the echild blob with the CURRENT rates.  Without this,
// the fill-cache false-HITS on stale device buffers (the fill-cache key's
// rate_sig is built from a stale/frozen rate object and does NOT track the
// live per-alpha rates), flattening the per-alpha surface and mis-converging
// the GPU Brent optimizer.
__attribute__((weak)) void (*rfx15_gpu_fillcache_invalidate_fn)() = nullptr;

// Weak no-op fallback for the CUDA bridge's fill-cache invalidator.  The GPU
// binary links the strong definition from gpu/iqtree_gpu_bridge.cu (which
// also overwrites rfx15_gpu_fillcache_invalidate_fn to point at the real one);
// the CPU-only binary (IQTREE_GPU=OFF) links this stub so PhyloTree::setRate's
// one-time registration resolves and the invalidator is a harmless no-op.
__attribute__((weak)) void iqtree_gpu_fill_cache_invalidate() {}

// [RFX15-MWRES-RATE 2026-12-23] Fast rate-class rescore for the gamma-shape
// (alpha) MLE sweep.  The GPU bridge's MWRES cache stores weight/prop-FREE
// per-pattern per-category partials (d_mwcat), built during the first full
// fill of the MLE phase.  ptn_invar does NOT depend on alpha (only p_invar +
// constant/ambiguous mask), so an alpha-only trial can rescore lnL in ~0.5ms
// instead of a ~26s full fill.  Weak: null in the CPU binary / bridge-less
// builds -> every call returns 0.0 and the caller falls back to the full fill.
extern "C++" double iqtree_gpu_mwcache_rate_rescore(const double *ptn_invar_host,
                                                    const double *ptn_freq_host,
                                                    size_t nptn, int invar_mode);

// Weak symbol for the invalidator: resolves via dlsym at call time when the
// CUDA bridge is present; no-op (null) in the CPU-only binary.
static void rfx15_gpu_invalidate() {
  static void (*_fn)() = nullptr;
  static bool _init = false;
  if (!_init) {
    _init = true;
    _fn = (void(*)())dlsym(RTLD_DEFAULT, "iqtree_gpu_invalidate_root_total_lnl");
  }
  if (_fn) _fn();
  if (rfx15_gpu_fillcache_invalidate_fn) rfx15_gpu_fillcache_invalidate_fn();
}



RateGamma::RateGamma(int ncat, double shape, bool median, PhyloTree *tree) : RateHeterogeneity()
{
	ncategory = ncat;
	phylo_tree = tree;
	cut_median = median;
	//gamma_shape = MAX_GAMMA_SHAPE-1.0;
	gamma_shape = max(tree->params->min_gamma_shape, fabs(shape));
	fix_gamma_shape = false;
	rates = nullptr;
	if (shape > 0.0) {
		// true unless -optfromgiven cmd line option
		fix_gamma_shape = !(Params::getInstance().optimize_from_given_params);
	} else if (shape == 0.0) {
		gamma_shape = max(tree->params->min_gamma_shape*5.0, random_double());
		cout << "Randomize initial gamma shape (alpha): " << gamma_shape << endl;
	}
	setNCategory(ncat);
}

void RateGamma::startCheckpoint() {
    checkpoint->startStruct("RateGamma");
}

void RateGamma::saveCheckpoint() {
    startCheckpoint();
    CKP_SAVE(gamma_shape);
//    CKP_SAVE(fix_gamma_shape);
//    CKP_SAVE(cut_median);
//    CKP_SAVE(ncategory);
    endCheckpoint();
    RateHeterogeneity::saveCheckpoint();
}

void RateGamma::restoreCheckpoint() {
    RateHeterogeneity::restoreCheckpoint();
    startCheckpoint();
    CKP_RESTORE(gamma_shape);
//    CKP_RESTORE(fix_gamma_shape);
//    CKP_RESTORE(cut_median);
//    CKP_RESTORE(ncategory);
    endCheckpoint();
    // necessary compute rates after restoring gamma_shape
	computeRates();
}

void RateGamma::setNCategory(int ncat) {
	ncategory = ncat;
	delete [] rates;
	rates = new double[ncategory];
 	for (int cat = 0; cat < ncategory; cat++) {
		rates[cat] = 1.0;
	}
	name = "+G" + convertIntToString(ncategory);
	full_name = "Gamma with " + convertIntToString(ncategory) + " categories";
	computeRates();
}


string RateGamma::getNameParams() {
	ostringstream str;
	str << "+G" << ncategory << '{' << gamma_shape << '}';
	return str.str();
}

RateGamma::~RateGamma()
{
	delete [] rates;
	rates = nullptr;
}

void RateGamma::computeRates() {
	int cat; /* category id */
	double sum_rates = 0.0;
	if (ncategory == 1) {
		rates[0] = 1.0;
		return;
	}
    double curScale = 0.0;
	for (cat = 0; cat < ncategory; cat++) {
		curScale += rates[cat];
	}
	if (!cut_median) {
		computeRatesMean();
	} else {
		for (cat = 0; cat < ncategory; cat ++) {
			double prob = ( 2.0 * cat + 1 ) / (2.0 * ncategory);
			double perPoint_ = cmpPointChi2 (prob, 2.0 * gamma_shape) / (2.0 * gamma_shape);
			perPoint_ = perPoint_ < 0.0 ? -perPoint_ : perPoint_;
			rates[ cat ] = perPoint_;
		}

		//rescale in order to make mean equal to 1.0


		for (cat = 0; cat < ncategory; cat ++)
			sum_rates += rates[ cat];

		for (cat = 0; cat < ncategory; cat ++)
			rates[ cat ] = rates[ cat ] * ncategory / sum_rates;
	}

	/* BQM 2015-02-25: Testing if RAxML forgot this rate rescaling step */
	if (phylo_tree && phylo_tree->params && phylo_tree->params->no_rescale_gamma_invar)
		return;

    double newScale = 0.0;
    for (cat = 0; cat < ncategory; cat++)
        newScale += rates[cat];

    if (newScale != curScale) {
        for (cat = 0; cat < ncategory; cat++)
            rates[cat] *= curScale/newScale;    
    }

	/* if invariable sites are present */
//	if (Params::getInstance().optimize_alg_gammai != "EM") {
//		double p_inv = getPInvar();
//		for (cat = 0; cat < ncategory; cat++)
//			rates[cat] = rates[cat]/(1.0 - p_inv);
//	}

	/* check for very small rates */
//	for (cat = 0; cat < ncategory; cat ++)
//		if (rates[cat] < MIN_GAMMA_RATE)
//			rates[cat] = MIN_GAMMA_RATE;
}

/*double RateGamma::cmpPerPointGamma (const double prob, const double shape) {
}*/

void RateGamma::computeRatesMean () {
	int i;
	double lnga1=cmpLnGamma(gamma_shape+1);
	double *freqK = new double[ncategory];
	for (i=0; i<ncategory-1; i++) /* cutting points, Eq. 9 */
		freqK[i]=cmpPointChi2((i+1.0)/ncategory, 2.0 * gamma_shape) / (2.0 * gamma_shape);
	for (i=0; i<ncategory-1; i++) /* Eq. 10 */
		freqK[i]=cmpIncompleteGamma(freqK[i]*gamma_shape, gamma_shape+1, lnga1);

	rates[0] = freqK[0]*ncategory;
	rates[ncategory-1] = (1-freqK[ncategory-2])*ncategory;
	for (i=1; i<ncategory-1; i++)  rates[i] = (freqK[i]-freqK[i-1])*ncategory;
	delete [] freqK;
}

void RateGamma::setGammaShape(double gs) {
	gamma_shape = gs;
    computeRates();
}

// [RFX15-MWRES-RATE] Try the MWRES rate-class fast rescore for the CURRENT
// gamma shape.  On success writes *_score (the NEGATIVE lnL, matching the
// objective convention of computeFunction/targetFunk) and returns true; the
// caller MUST skip its full fill.  Returns false (fall back to full fill)
// whenever the bridge is absent, the mwcache is invalid/empty, or the rescore
// returns 0.0 (any internal guard failure).  ptn_invar is alpha-invariant, so
// invar_mode=0 (resident fill invar) is correct for every alpha trial.
static bool rfx15_plusi_mwres_guard = false;
// [RFX15-PLUSI-MWRES-GUARD 2026-12-24] Called by RateGammaInvar::optimizeWithEM
// to disable/enable the MWRES fast path during the +I CPU-EM fallback.
void rfx15_mwres_set_plusi_guard(bool on) { rfx15_plusi_mwres_guard = on; }
static bool rfx15_mwres_rate_rescore_score(PhyloTree *_tree, double *_score) {
    // [MWRES-RATE-DISABLED 2026-12-30] The mode-1 mwRescoreKernel is
    // ALPHAS-INVARIANT: it reweights d_mwcat with W_base (build weights) and
    // ptn_invar (alpha-invariant), so it returns a CONSTANT lnL for ALL
    // alphas.  This corrupts the Brent sweep (flat objective -> alpha blowup
    // to 245/64/373).  Disable by default; the 3-tier chain now falls through
    // to computeLikelihoodGPURescore() (full GPU fill, ~4.6s) which correctly
    // scores each trial alpha.  Re-enable with IQTREE_MWRES_RATE=1 after the
    // kernel is made alpha-aware (pass trial gamma rates to the kernel).
    static bool _off = true;
    static bool _init = false;
    if (!_init) { _init = true;
        const char *_e = getenv("IQTREE_MWRES_RATE");
        if (_e != nullptr && (_e[0]=='1' || _e[0]=='y' || _e[0]=='Y' ||
                              _e[0]=='t' || _e[0]=='T')) _off = false; }
    if (_off) return false;
    // [RFX15-PLUSI-MWRES-GUARD] During the +I CPU-EM fallback the MWRES cache
    // is stale -> force the exact CPU computeLikelihood.
    if (rfx15_plusi_mwres_guard) return false;
    // The rate rescore needs the host ptn_invar (alpha-invariant) + ptn_freq
    // arrays.  These live on the phylo_tree and are populated by the GPU fill
    // (same arrays the build fill's root-reduce used).  Guard against null.
    // The bridge uploads mw_maxp entries (the build fill's pattern dim), so we
    // just hand it the array bases; they are allocated >= max_orig_nptn.
    if (_tree == nullptr) return false;
    const double *invar = _tree->ptn_invar;
    const double *freq  = _tree->ptn_freq;
    if (invar == nullptr || freq == nullptr) {
        { static int _nnul = 0; _nnul++;
          if (getenv("IQTREE_GPU_DEBUG") && getenv("IQTREE_GPU_DEBUG")[0] != '0' && _nnul <= 5) {
            fprintf(stderr, "[MWRES-RATE-NUL] #%d invar=%p freq=%p\n",
                    _nnul, (void*)invar, (void*)freq);
            fflush(stderr);
          } }
        return false;
    }
    double _r = iqtree_gpu_mwcache_rate_rescore(invar, freq, 0, 0);
    { static int _ntry = 0; _ntry++;
      if (getenv("IQTREE_GPU_DEBUG") && getenv("IQTREE_GPU_DEBUG")[0] != '0') {
        if (_ntry <= 3) {
          fprintf(stderr, "[MWRES-RATE-TRY] #%d raw=%.6f invar[0..3]=%.4e %.4e %.4e %.4e freq[0..3]=%.4e %.4e %.4e %.4e\n",
                  _ntry, _r, invar[0], invar[1], invar[2], invar[3],
                  freq[0], freq[1], freq[2], freq[3]);
          fflush(stderr);
        }
      } }
    if (!std::isfinite(_r) || _r == 0.0) return false;
    *_score = -_r;
    return true;
}

double RateGamma::computeFunction(double shape) {
	// [RFX15-FREEZE-ALPHA 2026-12-09] When IQTREE_FREEZE_ALPHA=<a> is set,
	// evaluate the score EXACTLY once at that alpha and return immediately.
	// This pins a single computeLikelihood (CPU) / single GPU fill so the
	// per-category lh_cat dump (IQTREE_CUPCAT_LH) and the per-pattern surface
	// are reproducible at a KNOWN alpha for a clean GPU-vs-CPU A/B.  When unset,
	// zero behavior change (bit-identical).  Returns the (negative) lnL so the
	// optimizer (if it continues) sees a sane finite value.
	static double _fz_alpha = -1.0;
	static bool   _fz_init  = false;
	if (!_fz_init) { _fz_init = true;
		const char* _fz = getenv("IQTREE_FREEZE_ALPHA");
		if (_fz) _fz_alpha = atof(_fz); }
	if (_fz_alpha > 0.0) {
		shape = _fz_alpha;
		gamma_shape = shape; computeRates();
		phylo_tree->clearAllPartialLH();
		if (phylo_tree && phylo_tree->params && phylo_tree->params->kernel_gpu)
			rfx15_gpu_invalidate();
		double _score;
		{ double _gpu = phylo_tree->computeLikelihoodGPURescore();
		  if (std::isfinite(_gpu)) _score = -_gpu;
		  else _score = -phylo_tree->computeLikelihood(); }
		return _score;
	}
	// [RFX15-GAMMA-CLEAR 2026-12-07] ALWAYS clear partials before scoring, even
	// when gamma_shape==shape (the old guard skipped clearAllPartialLH on a
	// re-evaluation of the same shape, leaving the GPU's computeLikelihood to
	// return a stale 0.0 -> the gamma sweep's first computeFunction(1.0) call
	// fed Brent fb=0.0, trapping it at a false local min of alpha=1.0).  The
	// CPU was robust to the no-clear because its computeLikelihood re-fills;
	// the GPU is not.  Clearing unconditionally is bit-exact (the fill
	// re-derives the same partials) and makes CPU/GPU behavior identical.
	if (gamma_shape != shape) {
		gamma_shape = shape;
		computeRates();
		// [RFX15-GAMMA-INVAL 2026-12-09] gamma rates changed -> the GPU's
		// published full-tree scalar lnL (root_total_lnl) is stale for the new
		// alpha.  clearAllPartialLH() below only clears CPU flags, so clear the
		// GPU-side flag too, forcing the KILLSPIN fast path to require a fresh
		// fill.  No-op (harmless) when the GPU bridge is not engaged.
		if (phylo_tree && phylo_tree->params && phylo_tree->params->kernel_gpu)
			rfx15_gpu_invalidate();
	}
	phylo_tree->clearAllPartialLH();
	// [RFX15-MWRES-RATE 2026-12-23] Fast path: rescore from the weight-free
	// d_mwcat cache (~0.5ms) instead of a ~26s full fill when the bridge's
	// mwcache is valid.  alpha is the only thing that changed; ptn_invar is
	// alpha-invariant.  Falls through to the full fill when unavailable.
	{ double _frs;
	  if (rfx15_mwres_rate_rescore_score(phylo_tree, &_frs)) return _frs; }
	// [RFX15-RATESCORE 2026-12-09] Goal #2: GPU rescore under --kernel-gpu
	// (default-ON).  computeLikelihoodGPURescore() returns NAN when the GPU
	// fill declines (or when IQTREE_RATESCORE=0), so the CPU path below is
	// the exact fallback.
	double _rgcf_score;
	{ double _gpu = phylo_tree->computeLikelihoodGPURescore();
	  if (std::isfinite(_gpu)) _rgcf_score = -_gpu;
	  else _rgcf_score = -phylo_tree->computeLikelihood();
	  if (getenv("IQTREE_CFTRACE")) {
	    static long _n = 0; ++_n;
	    if (_n <= 5 || _n % 500 == 0) {
	      fprintf(stderr, "[CFTRACE %ld] MWRES-RATE=%s RATESCORE=%s gpu=%.4f cpu_fallback=%d shape=%.6f\n",
	          _n,
	          (_gpu != NAN) ? "hit" : "miss",
	          std::isfinite(_gpu) ? "ok" : "NAN",
	          _gpu, (int)(!std::isfinite(_gpu)), shape);
	      fflush(stderr);
	    }
	  }
	}
	return _rgcf_score;
}

double RateGamma::targetFunk(double x[]) {
	// [RFX15-TGTCLK 2026-12-05] Precise per-trial wall-clock: isolates the
	// ~68s host stall in G4/R10 alpha Brent. Gated on IQTREE_TGT=1 (bit-identical).
	static std::chrono::high_resolution_clock::time_point _t0;
	static bool _t0_init = false;
	static long _nclk = 0;
	const bool _clk = getenv("IQTREE_TGT") != nullptr;
	std::chrono::high_resolution_clock::time_point _t_start =
		_clk ? std::chrono::high_resolution_clock::now() : std::chrono::high_resolution_clock::time_point{};
	if (_clk && !_t0_init) { _t0 = _t_start; _t0_init = true; }
	// [RFX15-FREEZE-ALPHA-TGT 2026-12-09] Pin the sweep to a single alpha:
	// first call scores at IQTREE_FREEZE_ALPHA (one fill), all later calls
	// return +inf so Brent converges immediately to the frozen point.  Unset =>
	// bit-identical.  (targetFunk is the gamma-sweep objective; the first call
	// is the initial shape.)
	static double   _fzt_alpha = -1.0;
	static bool     _fzt_init  = false;
	static std::atomic<int> _fzt_calls{0};
	if (!_fzt_init) { _fzt_init = true;
		const char* _fzt = getenv("IQTREE_FREEZE_ALPHA");
		if (_fzt) _fzt_alpha = atof(_fzt); }
	if (_fzt_alpha > 0.0) {
		int _k = _fzt_calls.fetch_add(1);
		if (_k == 0) {
			gamma_shape = _fzt_alpha; computeRates();
			phylo_tree->clearAllPartialLH();
			if (phylo_tree && phylo_tree->params && phylo_tree->params->kernel_gpu)
				rfx15_gpu_invalidate();
			double _score;
			{ double _gpu = phylo_tree->computeLikelihoodGPURescore();
			  if (std::isfinite(_gpu)) _score = -_gpu;
			  else _score = -phylo_tree->computeLikelihood(); }
			return _score;
		}
		return 1.0e300;   // force Brent to stop at the frozen point
	}
	{
		const bool _changed = getVariables(x);
		// [RFX15-GAMMA-INVAL 2026-12-09] getVariables() recomputes the gamma
		// rates when the shape changed.  clearAllPartialLH() below only clears
		// CPU flags, so also clear the GPU bridge's published full-tree scalar
		// lnL, otherwise a per-alpha KILLSPIN/FILL-SKIP fast path returns the
		// PREVIOUS alpha's tree lnL and Brent mis-converges.
		if (_changed && phylo_tree && phylo_tree->params && phylo_tree->params->kernel_gpu)
			rfx15_gpu_invalidate();
	}
	phylo_tree->clearAllPartialLH();
	double _rg_score;
	// [RFX15-MWRES-RATE 2026-12-23] Fast path: MWRES rate-class rescore
	// (~0.5ms) instead of a full fill per Brent alpha trial.  Same guards as
	// computeFunction; fall-through keeps the legacy behavior exactly.
	{ double _frs;
	  if (rfx15_mwres_rate_rescore_score(phylo_tree, &_frs)) _rg_score = _frs;
	  else {
	    // [RFX15-RATESCORE 2026-12-09] Goal #2: GPU rescore under --kernel-gpu
	    // (default-ON); CPU fallback when the GPU fill declines.
	    double _gpu = phylo_tree->computeLikelihoodGPURescore();
	    if (std::isfinite(_gpu)) _rg_score = -_gpu;
	    else {
	      _rg_score = -phylo_tree->computeLikelihood();
	      if (getenv("IQTREE_CFTRACE")) {
	        static long _nt = 0; ++_nt;
	        if (_nt <= 5 || _nt % 500 == 0) {
	          fprintf(stderr, "[CFTRACE-TGT %ld] RATESCORE=NAN cpu_fallback=1 alpha=%.6f\n",
	              _nt, gamma_shape);
	          fflush(stderr);
	        }
	      }
	    }
	}
	}
	if (_clk) {
		_nclk++;
		auto _ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - _t_start).count();
		auto _since = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - _t0).count();
		if (_nclk <= 60 || (_nclk % 100 == 0))
			fprintf(stderr, "[TGTCLK %ld] +%6.2fs alpha=%.5f score=%.9f trial=%.1fms\n", _nclk, _since, gamma_shape, _rg_score, _ms), fflush(stderr);
	}
	// [P1-2b TGT] Alpha-dimension objective probe (HKY+G4: top-level RateGamma).
	if (getenv("IQTREE_TGT")) {
		static long n = 0; n++;
		if ((n <= 40) || (n % 200) == 0) {
			fprintf(stderr, "[TGT-RG %ld] ndim=%d x=%s alpha=%.6f score=%.9f\n",
				n, getNDim(), "", gamma_shape, _rg_score);
			fflush(stderr);
		}
	}
	return _rg_score;
}

void RateGamma::setBounds(double *lower_bound, double *upper_bound, bool *bound_check) {
	if (getNDim() == 0) return;
	lower_bound[1] = phylo_tree->params->min_gamma_shape;
	upper_bound[1] = MAX_GAMMA_SHAPE;
	bound_check[1] = false;
}

void RateGamma::setVariables(double *variables) {
	if (getNDim() == 0) return;
	variables[1] = gamma_shape;
}

bool RateGamma::getVariables(double *variables) {
	if (getNDim() == 0) return false;
    bool changed = (gamma_shape != variables[1]);
	gamma_shape = variables[1];
    if (changed)
        computeRates();
    return changed;
}

static double rfx15_gamma_tol = 0.0;  // 0 = use default TOL_GAMMA_SHAPE

double RateGamma::optimizeParameters(double gradient_epsilon, double min_gamma, double max_gamma) {
	if (fix_gamma_shape)
		return phylo_tree->computeLikelihood();
	// [RFX15-GAMMA-TOL 2026-12-16] IQTREE_GAMMA_TOL overrides Brent tolerance
	// for gamma-shape 1-D minimization: wider tol -> fewer full GPU fills/round.
	if (rfx15_gamma_tol == 0.0) {
		const char* env = getenv("IQTREE_GAMMA_TOL");
		if (env) rfx15_gamma_tol = atof(env);
	}
	const double gamma_tol = (rfx15_gamma_tol > 0.0) ? rfx15_gamma_tol : TOL_GAMMA_SHAPE;
	if (rfx15_gamma_tol > 0.0) {
		printf("[GAMMA-TOL] IQTREE_GAMMA_TOL=%.4f overriding TOL_GAMMA_SHAPE=%.4f\n",
		       rfx15_gamma_tol, TOL_GAMMA_SHAPE);
	}
	if (verbose_mode >= VB_MAX)
		cout << "Optimizing gamma shape..." << endl;
	double negative_lh;
	double current_shape = gamma_shape;
	double ferror, optx;
	optx = minimizeOneDimen(min_gamma, current_shape, max_gamma, max(gradient_epsilon, gamma_tol), &negative_lh, &ferror);
//	if (gamma_shape != optx) {
//		gamma_shape = optx;
//		computeRates();
//		phylo_tree->clearAllPartialLH();
//	}
//	return phylo_tree->computeLikelihood();
	return -computeFunction(optx);
}

double RateGamma::optimizeParameters(double gradient_epsilon) {
	if (fix_gamma_shape)
		return phylo_tree->computeLikelihood();
	if (verbose_mode >= VB_MAX)
		cout << "Optimizing gamma shape..." << endl;
	double negative_lh;
	double current_shape = gamma_shape;
	double ferror, optx;
	// [RFX15-GAMMA-TOL 2026-12-16] same IQTREE_GAMMA_TOL override
	if (rfx15_gamma_tol == 0.0) {
		const char* env = getenv("IQTREE_GAMMA_TOL");
		if (env) rfx15_gamma_tol = atof(env);
	}
	const double gamma_tol2 = (rfx15_gamma_tol > 0.0) ? rfx15_gamma_tol : TOL_GAMMA_SHAPE;
	optx = minimizeOneDimen(phylo_tree->params->min_gamma_shape, current_shape, MAX_GAMMA_SHAPE, max(gradient_epsilon, gamma_tol2), &negative_lh, &ferror);
//	gamma_shape = optx;
//	computeRates();
//	phylo_tree->clearAllPartialLH();
//	return -negative_lh;
	return -computeFunction(optx);
}

void RateGamma::writeInfo(ostream &out) {
	out << "Gamma shape alpha: " << gamma_shape << endl;
	//out << " (" << (cut_median ? "median" : "mean") << " rate per category)" << endl;
	//out << "Number of categories: " << ncategory << endl;
}

void RateGamma::writeParameters(ostream &out) {
	out << "\t" << gamma_shape;
}

int RateGamma::computePatternRates(DoubleVector &pattern_rates, IntVector &pattern_cat) {
	//cout << "Computing Gamma site rates by empirical Bayes..." << endl;

	phylo_tree->computePatternLhCat(WSL_RATECAT);

	int npattern = phylo_tree->aln->getNPattern();
	pattern_rates.resize(npattern);
	pattern_cat.resize(npattern);

	double *lh_cat = phylo_tree->_pattern_lh_cat;
	for (int i = 0; i < npattern; i++) {
		double sum_rate = 0.0, sum_lh = 0.0;
		int best = 0;
		for (int c = 0; c < ncategory; c++) {
			sum_rate += rates[c] * lh_cat[c];
			sum_lh += lh_cat[c];
			if (lh_cat[c] > lh_cat[best] || (lh_cat[c] == lh_cat[best] && random_double()<0.5))  // break tie at random
                best = c;
		}
		pattern_rates[i] = sum_rate / sum_lh;
		pattern_cat[i] = best;
		lh_cat += ncategory;
	}
    return ncategory;

//	pattern_rates.clear();
//	pattern_rates.insert(pattern_rates.begin(), ptn_rates, ptn_rates + npattern);
//	pattern_cat.resize(npattern, 0);
//	for (int i = 0; i < npattern; i++)
//		for (int j = 1; j < ncategory; j++)
//			if (fabs(rates[j] - ptn_rates[i]) < fabs(rates[pattern_cat[i]] - ptn_rates[i]))
//				pattern_cat[i] = j;
//	delete [] ptn_rates;
}


/*NUMERICAL SUBROUTINES
**************************************************************************************

**************************************************************************************
**************************************************************************************
**************************************************************************************
**************************************************************************************/

/* THE FOLLOWING CODE COMES FROM tools.c in Yang's PAML package */

//----------------------------------------------------------------------------------------
double RateGamma::cmpLnGamma (double alpha) {
	/* returns ln(gamma(alpha)) for alpha>0, accurate to 10 decimal places.
	   Stirling's formula is used for the central polynomial part of the procedure.
	   Pike MC & Hill ID (1966) Algorithm 291: Logarithm of the gamma function.
	   Communications of the Association for Computing Machinery, 9:684
	*/
	double x=alpha, f=0, z;

	if (x<7) {
		f=1;  z=x-1;
		while (++z<7)  f*=z;
		x=z;   f=-log(f);
	}
	z = 1/(x*x);
	return  f + (x-0.5)*log(x) - x + .918938533204673
	        + (((-.000595238095238*z+.000793650793651)*z-.002777777777778)*z
	           +.083333333333333)/x;
} //end of function cmpLnGamma

//----------------------------------------------------------------------------------------
double RateGamma::cmpIncompleteGamma (double x, double alpha, double ln_gamma_alpha) {
	/* returns the incomplete gamma ratio I(x,alpha) where x is the upper
		   limit of the integration and alpha is the shape parameter.
	   returns (-1) if in error
	   (1) series expansion     if (alpha>x || x<=1)
	   (2) continued fraction   otherwise

	   RATNEST FORTRAN by
	   Bhattacharjee GP (1970) The incomplete gamma integral.  Applied Statistics,
	   19: 285-287 (AS32)
	*/

	int i;
	double p=alpha, g=ln_gamma_alpha;
	double accurate=1e-8, overflow=1e30;
	double factor, gin=0, rn=0, a=0,b=0,an=0,dif=0, term=0, pn[6];

	if (x==0) return (0);
	if (x<0 || p<=0) return (-1);

	factor=exp(p*log(x)-x-g);
	if (x>1 && x>=p) goto l30;
	/* (1) series expansion */
	gin=1;  term=1;  rn=p;
l20:
	rn++;
	term*=x/rn;   gin+=term;

	if (term > accurate) goto l20;

	gin*=factor/p;
	goto l50;
l30:

	/* (2) continued fraction */
	a=1-p;   b=a+x+1;  term=0;
	pn[0]=1;  pn[1]=x;  pn[2]=x+1;  pn[3]=x*b;
	gin=pn[2]/pn[3];
l32:
	a++;  b+=2;  term++;   an=a*term;
	for (i=0; i<2; i++) pn[i+4]=b*pn[i+2]-an*pn[i];
	if (pn[5] == 0) goto l35;
	rn=pn[4]/pn[5];   dif=fabs(gin-rn);
	if (dif>accurate) goto l34;
	if (dif<=accurate*rn) goto l42;
l34:
	gin=rn;
l35:
	for (i=0; i<4; i++) pn[i]=pn[i+2];
	if (fabs(pn[4]) < overflow) goto l32;
	for (i=0; i<4; i++) pn[i]/=overflow;
	goto l32;
l42:
	gin=1-factor*gin;

l50:
	return (gin);
} //end of function cmpIncompleteGamma


//----------------------------------------------------------------------------------------
/* functions concerning the CDF and percentage points of the gamma and
   Chi2 distribution
*/
double RateGamma::cmpPointNormal (double prob) {
	/* returns z so that Prob{x<z}=prob where x ~ N(0,1) and (1e-12)<prob<1-(1e-12)
	   returns (-9999) if in error
	   Odeh RE & Evans JO (1974) The percentage points of the normal distribution.
	   Applied Statistics 22: 96-97 (AS70)

	   Newer methods:
	     Wichura MJ (1988) Algorithm AS 241: the percentage points of the
	       normal distribution.  37: 477-484.
	     Beasley JD & Springer SG  (1977).  Algorithm AS 111: the percentage
	       points of the normal distribution.  26: 118-121.

	*/
	double a0=-.322232431088, a1=-1, a2=-.342242088547, a3=-.0204231210245;
	double a4=-.453642210148e-4, b0=.0993484626060, b1=.588581570495;
	double b2=.531103462366, b3=.103537752850, b4=.0038560700634;
	double y, z=0, p=prob, p1;

	p1 = (p<0.5 ? p : 1-p);

	if (p1<1e-20) return (-9999);

	y = sqrt (log(1/(p1*p1)));
	z = y + ((((y*a4+a3)*y+a2)*y+a1)*y+a0) / ((((y*b4+b3)*y+b2)*y+b1)*y+b0);
	return (p<0.5 ? -z : z);
} //end of function cmpPointNormal



//----------------------------------------------------------------------------------------

double RateGamma::cmpPointChi2 (double prob, double v) {
	/* returns z so that Prob{x<z}=prob where x is Chi2 distributed with df=v
	   returns -1 if in error.   0.000002<prob<0.999998
	   RATNEST FORTRAN by
	       Best DJ & Roberts DE (1975) The percentage points of the
	       Chi2 distribution.  Applied Statistics 24: 385-388.  (AS91)
	   Converted into C by Ziheng Yang, Oct. 1993.
	*/
	double e=.5e-6, aa=.6931471805, p=prob, g;
	double xx, c, ch, a=0,q=0,p1=0,p2=0,t=0,x=0,b=0,s1,s2,s3,s4,s5,s6;

	if (p<.000002 || p>.999998 || v<=0) return (-1);

	g = cmpLnGamma (v/2);
	xx=v/2;   c=xx-1;
	if (v >= -1.24*log(p)) goto l1;

	ch=pow((p*xx*exp(g+xx*aa)), 1/xx);
	if (ch-e<0) return (ch);
	goto l4;
l1:
	if (v>.32) goto l3;
	ch=0.4;   a=log(1-p);
l2:
	q=ch;  p1=1+ch*(4.67+ch);  p2=ch*(6.73+ch*(6.66+ch));
	t=-0.5+(4.67+2*ch)/p1 - (6.73+ch*(13.32+3*ch))/p2;
	ch-=(1-exp(a+g+.5*ch+c*aa)*p2/p1)/t;
	if (fabs(q/ch-1)-.01 <= 0) goto l4;
	else                       goto l2;

l3:
	x=cmpPointNormal (p);
	p1=0.222222/v;   ch=v*pow((x*sqrt(p1)+1-p1), 3.0);
	if (ch>2.2*v+6)  ch=-2*(log(1-p)-c*log(.5*ch)+g);
l4:

	do {
		q=ch;   p1=.5*ch;
		if ((t=cmpIncompleteGamma (p1, xx, g))<0) {
			return (-1);
		}
		p2=p-t;
		t=p2*exp(xx*aa+g+p1-c*log(ch));
		b=t/ch;  a=0.5*t-b*c;

		s1=(210+a*(140+a*(105+a*(84+a*(70+60*a))))) / 420;
		s2=(420+a*(735+a*(966+a*(1141+1278*a))))/2520;
		s3=(210+a*(462+a*(707+932*a)))/2520;
		s4=(252+a*(672+1182*a)+c*(294+a*(889+1740*a)))/5040;
		s5=(84+264*a+c*(175+606*a))/2520;
		s6=(120+c*(346+127*c))/5040;
		ch+=t*(1+0.5*t*s1-b*c*(s1-b*(s2-b*(s3-b*(s4-b*(s5-b*s6))))));
	} while (fabs(q/ch-1) > e);

	return (ch);
} //end of function cmpPointChi2


/* THE END OF THE CODES COMMING FROM tools.c in Yang's PAML package */
