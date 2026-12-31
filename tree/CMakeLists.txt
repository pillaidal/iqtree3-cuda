add_library(tree
constrainttree.cpp
constrainttree.h
candidateset.cpp candidateset.h
iqtree.cpp
iqtree.h
iqtreemix.cpp
iqtreemix.h
iqtreemixhmm.cpp
iqtreemixhmm.h
matree.cpp
matree.h
memslot.cpp memslot.h
mexttree.cpp
mexttree.h
mtree.cpp
mtree.h
mtreeset.cpp
mtreeset.h
ncbitree.cpp
ncbitree.h
node.cpp
node.h
genomenode.h
genomenode.cpp
genometree.h
genometree.cpp
phylokernel.h
phylokernelnew.h
phylokernelnonrev.h
phylonode.cpp
phylonode.h
phylonodemixlen.cpp
phylonodemixlen.h
phylosuperhmm.cpp
phylosuperhmm.h
phylosupertree.cpp
phylosupertree.h
phylosupertreeplen.cpp
phylosupertreeplen.h
phylosupertreeunlinked.cpp
phylosupertreeunlinked.h
phylotree.cpp
phylotree.h
phylotreemixlen.cpp
phylotreemixlen.h
phylotreepars.cpp
phylotreesse.cpp
quartet.cpp
supernode.cpp
supernode.h
tinatree.cpp
tinatree.h
parstree.cpp
parstree.h
discordance.cpp
phylohmm.cpp
phylohmm.h
)

target_link_libraries(tree pll model alignment)

# [NNI-GUARD] phylotree.cpp (this target) calls the free function
# gpu_invalidate_fill_cache_on_topology_change(), defined only in tree/phylotree_gpu.cpp
# (the kerngpu target, GPU build). Give the 'tree' target the IQTREE_GPU define only
# when the GPU port is on so the call sites + declaration are active in the GPU build
# and cleanly compiled out in a pure-CPU build (no undefined reference).
# (kernelavx gets this define via the top-level CMakeLists; the tree target needed its own.)
if (IQTREE_GPU)
    target_compile_definitions(tree PRIVATE IQTREE_GPU=1)
endif()
