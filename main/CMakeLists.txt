add_library(main
    main.cpp
    phyloanalysis.cpp
    phyloanalysis.h
    phylotesting.cpp
    phylotesting.h
    treetesting.cpp
    treetesting.h
    timetree.cpp
    timetree.h
    alisim.cpp
    alisim.h
    terraceanalysis.cpp
    terraceanalysis.h
)


if (USE_BOOSTER)
    target_link_libraries(main booster)
endif()

if (USE_LSD2)
    target_link_libraries(main lsd2)
endif()

if (USE_NN OR USE_OLD_NN)
    target_link_libraries(main nn)
endif()

target_link_libraries(main pda whtest vectorclass terrace)

# [Opt3 2026-11-26] Bake GPU availability into the main target (which compiles
# main.cpp) so the runtime fail-fast check in main.cpp can detect whether the
# binary was built with CUDA support.  IQTREE_GPU is a cache variable set by
# the parent CMakeLists.txt.
if (IQTREE_GPU)
    target_compile_definitions(main PRIVATE IQTREE_GPU_AVAILABLE=1)
    # [RFX15-ARCHLIST 2026-12-23] main.cpp needs <cuda_runtime.h> for the
    # cudaGetDeviceCount fail-fast in the IQTREE_GPU_AVAILABLE branch.  The CUDA
    # toolkit include dir is only on the kernelpkg/kerngpu targets, so expose it
    # to the main target explicitly (SYSTEM so its headers do not pollute -Wall
    # on the rest of the TU).
    target_include_directories(main SYSTEM PRIVATE /usr/local/cuda/include)
endif()

if (USE_CMAPLE)
	target_link_libraries(main maple)
	
    if (USE_CMAPLE_AA)
        add_library(main-aa
        main.cpp
        phyloanalysis.cpp
        phyloanalysis.h
        phylotesting.cpp
        phylotesting.h
        treetesting.cpp
        treetesting.h
        timetree.cpp
        timetree.h
        alisim.cpp
        alisim.h
        terraceanalysis.cpp
        terraceanalysis.h
        )

        if (USE_BOOSTER)
                target_link_libraries(main-aa booster)
        endif()

        if (USE_LSD2)
                target_link_libraries(main-aa lsd2)
        endif()
        
        target_link_libraries(main-aa pda whtest vectorclass terrace maple-aa)
    endif()
endif()
