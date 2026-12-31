// [RFX15-CPU-STUB 2026-12-18] CPU-only build stubs for the GPU-bridge symbols that
// are referenced unconditionally from shared code (tree/phylotree.cpp,
// model/modelmixture.cpp) but are only *defined* in gpu/iqtree_gpu_bridge.cu
// when IQTREE_GPU=ON.  This file is compiled only when IQTREE_GPU=OFF so the
// CPU-only target links cleanly.  All functions are inert no-ops / return
// neutral values; the GPU code paths that would consume them are themselves
// gated behind #ifdef IQTREE_GPU and never run in a CPU build.
#ifdef IQTREE_GPU
#error "iqtree_gpu_cpu_stub.cpp must NOT be compiled when IQTREE_GPU=ON"
#else

#include <cstddef>

bool iqtree_gpu_dbg() { return false; }
long iqtree_gpu_odemand_count() { return 0L; }
void iqtree_gpu_odemand_bump() {}
void iqtree_gpu_odemand_count_reset() {}
void iqtree_gpu_set_mixopt_active(bool) {}
void iqtree_gpu_mwcache_invalidate() {}

#endif
