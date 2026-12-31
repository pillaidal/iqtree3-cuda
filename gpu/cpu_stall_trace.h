#pragma once
#include <cstdio>
#include <chrono>
namespace iqtrace {
// [RFX15-STALLGUARD 2026-12-11] A pure STALL/TIMING guard, NOT a fallback
// detector.  The prior build printed "[CPU-FALLBACK] <name> dt=..." whenever
// the wrapped call took >0.5s -- but the wrapped calls in this codebase
// (computeLikelihoodFromBuffer -> computeLikelihoodFromBufferGPU -> a ~100s
// GPU fill; computePatternLikelihood) are the GPU path itself, so the label
// claimed a CPU fallback that never happened (user-flagged 09:17: misleading
// marker on res=1 GPU calls).  Now the print is honest ("STALL"), so a
// [CPU-FALLBACK] string in a log means a genuine decline/fallback path
// (printed by the explicit pathlog_bump("...","CPU ...") / declined= sites).
struct CpuStallGuard {
    const char* name;
    std::chrono::steady_clock::time_point t0;
    explicit CpuStallGuard(const char* n) : name(n), t0(std::chrono::steady_clock::now()) {}
    ~CpuStallGuard() {
        // [PROD-CLEAN 2026-12-15] STALL timing print removed for release.
    }
};
}  // namespace iqtrace
