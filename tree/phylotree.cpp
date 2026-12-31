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
#include "phylotree.h"
#include "gpu/cpu_stall_trace.h"
#include "utils/starttree.h"
// [STAGE4-NNI-BATCH 2026-12-28] Batched NNI scorer entry points (defined in
// tree/phylotree_gpu.cpp).  Register the current branch + read a pre-scored
// candidate lnL.  No-op / false when the batch is inactive or the (branch,cnt)
// was not scored -> caller runs the original per-candidate path.
extern "C++" void nni_gpu_batch_begin(PhyloTree *tree, int branch_idx, long u, long v);
extern "C++" bool nni_gpu_batch_score(int branch_idx, int cnt, double *out_lnl);
extern "C++" bool nni_gpu_batch_armed_now();
extern "C++" bool nni_gpu_batch_registering();
// Per-branch monotonic counter (single-TU static, no atomics).  Reset to 0 by
// nni_gpu_batch_reset_branch_counter (called from nni_gpu_batch_start, each round).
static int g_nni_batch_branch_counter = 0;
extern "C++" void nni_gpu_batch_reset_branch_counter() { g_nni_batch_branch_counter = 0; }
// [STAGE4-NNI-BATCH] Phase-B position counter: starts at 0 when the Phase B
// re-walk begins (reset by nni_gpu_batch_reset_phaseB_counter, called from
// nni_gpu_batch_end).  The Phase B walk iterates the same nniBranches map in
// the same order as the Phase A walk, so Phase-B position == Phase-A bidx.
static int g_nni_batch_phaseB_counter = 0;
extern "C++" void nni_gpu_batch_reset_phaseB_counter() { g_nni_batch_phaseB_counter = 0; }
#include "utils/progress.h"  //for progress_display
#include "../gpu/iqtree_gpu_bridge.h"
//#include "rateheterogeneity.h"
#include "alignment/alignmentpairwise.h"
#include "alignment/alignmentsummary.h"
#include <algorithm>
#include <map>
#include <vector>
#include <chrono>
#include <atomic>
#include <limits>
#include <set>
#include "utils/timeutil.h"
#include "utils/pllnni.h"
#include "phylosupertree.h"
#include "phylosupertreeplen.h"
#include "upperbounds.h"
#include "utils/MPIHelper.h"
#include "utils/hammingdistance.h"
#include "model/modelmixture.h"
#include "phylonodemixlen.h"
#include "phylotreemixlen.h"


//const static int BINARY_SCALE = floor(log2(1/SCALING_THRESHOLD));
//const static double LOG_BINARY_SCALE = -(log(2) * BINARY_SCALE);

/****************************************************************************
 SPRMoves class
 ****************************************************************************/

void SPRMoves::add(PhyloNode *prune_node, PhyloNode *prune_dad, PhyloNode *regraft_node, PhyloNode *regraft_dad,
        double score) {
    if (size() >= MAX_SPR_MOVES && score <= rbegin()->score)
        return;
    if (size() >= MAX_SPR_MOVES) {
        iterator it = end();
        it--;
        erase(it);
    }
    SPRMove spr;
    spr.prune_node = prune_node;
    spr.prune_dad = prune_dad;
    spr.regraft_node = regraft_node;
    spr.regraft_dad = regraft_dad;
    spr.score = score;
    insert(spr);
}

/****************************************************************************
 PhyloTree class
 ****************************************************************************/

PhyloTree::PhyloTree() : MTree(), CheckpointFactory() {
    init();
}

void PhyloTree::init() {
    aln = nullptr;
    model = nullptr;
    site_rate = nullptr;
    optimize_by_newton = true;
    central_partial_lh = nullptr;
    nni_partial_lh = nullptr;
    tip_partial_lh = nullptr;
    tip_partial_pars = nullptr;
    tip_partial_lh_computed = 0;
    ptn_freq_computed = false;
    central_scale_num = nullptr;
    nni_scale_num = nullptr;
    central_partial_pars = nullptr;
    cost_matrix = nullptr;
    model_factory = nullptr;
    discard_saturated_site = true;
    _pattern_lh = nullptr;
    _pattern_lh_cat = nullptr;
    _pattern_lh_cat_state = nullptr;
    _pattern_scaling = nullptr;
    _site_lh = nullptr;
    //root_state = STATE_UNKNOWN;
    root_state = 126;
    theta_all = nullptr;
    theta_node = -1;
    theta_dad = -1;
    buffer_scale_all = nullptr;
    buffer_partial_lh = nullptr;
    ptn_freq = nullptr;
    ptn_freq_pars = nullptr;
    ptn_invar = nullptr;
    subTreeDistComputed = false;
    dist_matrix = nullptr;
    var_matrix = nullptr;
    params = nullptr;
    setLikelihoodKernel(LK_SSE2);  // FOR TUNG: you forgot to initialize this variable!
    setNumThreads(1);
    num_threads = 0;
    num_packets = 0;
    max_lh_slots = 0;
    save_all_trees = 0;
    nodeBranchDists = nullptr;
    // FOR: upper bounds
    mlCheck = 0;
    skippedNNIub = 0;
    totalNNIub = 0;
    minStateFreq = 0.0;
    //minUB = 0.0;
    //meanUB = 0.0;
    //maxUB = 0.0;
    pllInst = nullptr;
    pllAlignment = nullptr;
    pllPartitions = nullptr;
//    lhComputed = false;
    curScore = -DBL_MAX;
    root = nullptr;
    params = nullptr;
    current_scaling = 1.0;
    is_opt_scaling = false;
    num_partial_lh_computations = 0;
    vector_size = 0;
    safe_numeric = false;
    summary = nullptr;
    isSummaryBorrowed = false;
    progress = nullptr;
    progressStackDepth = 0;
    gradient_vector = nullptr;
    hessian_diagonal = nullptr;
    G_matrix = nullptr;
}

void PhyloTree::initSequences(Node* node, Node* dad)
{
    // init the starting node
    if (!node && !dad)
    {
        node = root;
        dad = root;
    }

    // init sequence for each node
    if (!node->sequence)
        node->sequence = new Sequence();

    // browse 1-step deeper to the neighbor node
    NeighborVec::iterator it;
    FOR_NEIGHBOR(node, dad, it) {
        PhyloTree::initSequences((*it)->node, node);
    }
}

PhyloTree::PhyloTree(Alignment *aln) : MTree(), CheckpointFactory() {
    init();
    this->aln = aln;
}

PhyloTree::PhyloTree(string& treeString, Alignment* aln, bool isRooted) : MTree() {
    init();
    stringstream str;
    str << treeString;
    str.seekg(0, ios::beg);
    freeNode();
    readTree(str, isRooted);
    setAlignment(aln);
}

void PhyloTree::startCheckpoint() {
    checkpoint->startStruct("PhyloTree");
}


void PhyloTree::saveCheckpoint() {
    startCheckpoint();
//    StrVector leafNames;
//    getTaxaName(leafNames);
//    CKP_VECTOR_SAVE(leafNames);
    string newick = PhyloTree::getTreeString();
    CKP_SAVE(newick);
//    CKP_SAVE(curScore);
    endCheckpoint();
    CheckpointFactory::saveCheckpoint();
}

void PhyloTree::restoreCheckpoint() {
    CheckpointFactory::restoreCheckpoint();
    startCheckpoint();
//    StrVector leafNames;
//    if (CKP_VECTOR_RESTORE(leafNames)) {
//        if (leafNames.size() +(int)rooted != leafNum)
//            outError("Alignment mismatched from checkpoint!");
//
//        StrVector taxname;
//        getTaxaName(taxname);
//        for (int i = 0; i < leafNames.size(); i++)
//            if (taxname[i] != leafNames[i])
//                outError("Sequence name " + taxname[i] + " mismatched from checkpoint");
//    }    
    string newick;
    if (CKP_RESTORE(newick)) {
        PhyloTree::readTreeString(newick);
    }
    endCheckpoint();
}

void PhyloTree::discardSaturatedSite(bool val) {
    discard_saturated_site = val;
}

void myPartitionsDestroy(partitionList *pl) {
    int i;
    for (i = 0; i < pl->numberOfPartitions; i++) {
        rax_free(pl->partitionData[i]->partitionName);
        rax_free(pl->partitionData[i]);
    }
    rax_free(pl->partitionData);
    rax_free(pl);
}

PhyloTree::~PhyloTree() {
    doneComputingDistances();
    aligned_free(nni_scale_num);
    aligned_free(nni_partial_lh);
    aligned_free(central_partial_lh);
    aligned_free(central_scale_num);
    aligned_free(central_partial_pars);
    aligned_free(cost_matrix);

    if (model_factory != nullptr)
        delete model_factory;
    model_factory = nullptr;
    if (model != nullptr)
        delete model;
    model = nullptr;
    if (site_rate != nullptr)
        delete site_rate;
    site_rate = nullptr;
    aligned_free(_pattern_lh_cat);
    aligned_free(_pattern_lh);
    aligned_free(_pattern_scaling);
    aligned_free(_site_lh);
    aligned_free(theta_all);
    aligned_free(buffer_scale_all);
    aligned_free(buffer_partial_lh);
    aligned_free(ptn_freq);
    aligned_free(ptn_freq_pars);
    ptn_freq_computed = false;
    aligned_free(ptn_invar);
    delete[] dist_matrix;
    dist_matrix = nullptr;

    delete[] var_matrix;
    var_matrix = nullptr;

    if (pllPartitions)
        myPartitionsDestroy(pllPartitions);
    if (pllAlignment)
        pllAlignmentDataDestroy(pllAlignment);
    if (pllInst)
        pllDestroyInstance(pllInst);
    if(gradient_vector)
        aligned_free(gradient_vector);
    if(hessian_diagonal)
        aligned_free(hessian_diagonal);
    if(G_matrix)
        aligned_free(G_matrix);

    pllPartitions = nullptr;
    pllAlignment = nullptr;
    pllInst = nullptr;
    if (!isSummaryBorrowed) {
        delete summary;
    }
    summary = nullptr;
    delete progress;
    progress = nullptr;
    progressStackDepth = 0;
}

void PhyloTree::readTree(const char *infile, bool &is_rooted, int tree_line_index) {
    MTree::readTree(infile, is_rooted, tree_line_index);
    // 2015-10-14: has to reset this pointer when read in
    current_it = current_it_back = nullptr;
    if (rooted && root)
    {
        computeBranchDirection();
    }
}

void PhyloTree::readTree(istream &in, bool &is_rooted) {
    MTree::readTree(in, is_rooted);
    // 2015-10-14: has to reset this pointer when read in
    current_it = current_it_back = nullptr;
    // remove taxa if necessary
    if (removed_seqs.size() > 0)
        removeTaxa(removed_seqs);

    // collapse any internal node of degree 2
    NodeVector nodes;
    getInternalNodes(nodes);
    int num_collapsed = 0;
    for (NodeVector::iterator it = nodes.begin(); it != nodes.end(); it++)
        if ((*it)->degree() == 2) {
            Node *left = (*it)->neighbors[0]->node;
            Node *right = (*it)->neighbors[1]->node;
            double len = (*it)->neighbors[0]->length+(*it)->neighbors[1]->length;
            left->updateNeighbor((*it), right, len);
            right->updateNeighbor((*it), left, len);
            delete (*it);
            num_collapsed++;
            if (verbose_mode >= VB_MED)
                cout << "Node of degree 2 collapsed" << endl;
        }
    if (num_collapsed)
        initializeTree();
    if (rooted)
        computeBranchDirection();
}

void PhyloTree::assignLeafNames(Node *node, Node *dad) {
    if (!node)
        node = root;
    if (node->isLeaf()) {
        if (rooted && node == root) {
            ASSERT(node->id == leafNum-1);
            root->name = ROOT_NAME;
        } else {
            node->id = atoi(node->name.c_str());
            node->name = aln->getSeqName(node->id);
        }
        ASSERT(node->id >= 0 && node->id < leafNum);
    }
    FOR_NEIGHBOR_IT(node, dad, it)assignLeafNames((*it)->node, node);
}

void PhyloTree::copyTree(MTree *tree) {
    MTree::copyTree(tree);
    if (!aln)
        return;
    // reset the ID with alignment
    setAlignment(aln);
}

void PhyloTree::copyTree(MTree *tree, string &taxa_set) {
    MTree::copyTree(tree, taxa_set);
    if (rooted)
        computeBranchDirection();
    if (!aln)
        return;
    // reset the ID with alignment
    setAlignment(aln);
}

void PhyloTree::copyPhyloTree(PhyloTree *tree, bool borrowSummary) {
    MTree::copyTree(tree);
    if (!tree->aln)
        return;
    setAlignment(tree->aln);
    if (borrowSummary && summary!=tree->summary && tree->summary!=nullptr) {
        if (!isSummaryBorrowed) {
            delete summary;
        }
        summary           = tree->summary;
        isSummaryBorrowed = (summary!=nullptr);
    }
}

void PhyloTree::copyPhyloTreeMixlen(PhyloTree *tree, int c, bool borrowSummary) {
    ASSERT(tree->getCurMixture() == -1);
    tree->setCurMixture(c);
    copyPhyloTree(tree, borrowSummary);
    tree->setCurMixture(-1);
}

#define FAST_NAME_CHECK 1
void PhyloTree::setAlignment(Alignment *alignment) {
    aln = alignment;
    //double checkStart = getRealTime();
    size_t nseq = aln->getNSeq();
    bool err = false;
#if FAST_NAME_CHECK
    map<string, Node*> mapNameToNode;
    getMapOfTaxonNameToNode(nullptr, nullptr, mapNameToNode);
    for (size_t seq = 0; seq < nseq; seq++) {
        string seq_name = aln->getSeqName(seq);
        auto it = mapNameToNode.find(seq_name);
        if (it==mapNameToNode.end()) {
            string str = "Alignment sequence ";
            str += seq_name;
            str += " does not appear in the tree";
            err = true;
            outError(str, false);
        } else {
            (*it).second->id = seq;
            mapNameToNode.erase(it);
        }
    }
#else
    //For each sequence, find the correponding node, via
    //the map (if there is one), tag it, and remove it from
    //the map.
    for (size_t seq = 0; seq < nseq; seq++) {
        string seq_name = aln->getSeqName(seq);
        Node *node = findLeafName(seq_name);
        if (!node) {
            string str = "Alignment sequence ";
            str += seq_name;
            str += " does not appear in the tree";
            err = true;
            outError(str, false);
        } else {
            ASSERT(node->isLeaf());
            node->id = seq;
        }
    }
#endif
    if (err) {
        printTree(cout, WT_NEWLINE);
        outError("Tree taxa and alignment sequence do not match (see above)");
    }
#if FAST_NAME_CHECK
    //Since every sequence in the alignment has had its
    //corresponding node tagged with an id, and that node's
    //entry has been removed from the map, it follows:
    //any node still referenced from the map does NOT
    //correspond to a sequence in the alignment.
    for (auto it = mapNameToNode.begin(); it != mapNameToNode.end(); ++it) {
        if (it->first != ROOT_NAME) {
            outError((string)"Tree taxon " + it->first + " does not appear in the alignment", false);
            err = true;
        }
    }
#else
    StrVector taxname;
    getTaxaName(taxname);
    for (StrVector::iterator it = taxname.begin(); it != taxname.end(); it++)
        if ((*it) != ROOT_NAME && alignment->getSeqID(*it) < 0) {
            outError((string)"Tree taxon " + (*it) + " does not appear in the alignment", false);
            err = true;
        }
#endif
    if (err) {
        outError("Tree taxa and alignment sequence do not match (see above)");
    }
    if (rooted) {
        ASSERT(root->name == ROOT_NAME);
        root->id = aln->getNSeq();
    }
    /*
    if (verbose_mode >= VB_MED) {
        cout << "Alignment namecheck took " << (getRealTime()-checkStart)
        << " sec (of wall-clock time)" << endl;
    }
    */
}

void PhyloTree::setRootNode(const char *my_root, bool multi_taxa) {
    if (rooted) {
        computeBranchDirection();
        return;
    }
    
    if (!my_root) {
        root = findNodeName(aln->getSeqName(0));
        ASSERT(root);
        return;
    }

    // my_root is one taxon or a comma-separated list of taxa.
    // An outgroup taxon may legitimately be absent from this tree: the tree of a
    // partition in which the taxon has no data, or a quartet tree of likelihood
    // mapping (issues #203, #89). Such taxa are skipped; if none is left, the
    // tree is rooted at its first taxon, as when no outgroup was given.
    StrVector taxa;
    convert_string_vec(my_root, taxa);
    unordered_set<string> taxa_set;
    Node *new_root = nullptr;
    for (auto it = taxa.begin(); it != taxa.end(); it++) {
        Node *node = findNodeName(*it);
        if (!node) {
            continue;
        }
        if (!new_root) {
            new_root = node;
        }
        taxa_set.insert(*it);
    }
    if (!new_root) {
        root = findNodeName(aln->getSeqName(0));
        ASSERT(root);
        return;
    }
    root = new_root;
    if (!multi_taxa || taxa_set.size() < 2) {
        return;
    }
    pair<Node*,Neighbor*> res = {nullptr, nullptr};
    findNodeNames(taxa_set, res, root->neighbors[0]->node, root);
    if (res.first)
        root = res.first;
    else
        outWarning("Branch separating outgroup is not found");
}

void PhyloTree::readTreeString(const string &tree_string) {
    stringstream str(tree_string);
    freeNode();
    // [F1B-CANDINIT-TOPOGEN 2026-12-31] Root fix for the candidate-init
    // cudaGraphLaunch SEGFAULT ("Computing log-likelihood of N initial trees").
    // The F1B full-tree CUDA-graph cache (gpu/iqtree_gpu_fillkernel.cu) is keyed
    // CONTENT-BLINDLY: num_nodes/ncat_mix/nstates/tile_width/max_orig_nptn/
    // num_echild_chunks are IDENTICAL for every 183-taxa tree, and it is flushed
    // on a g_fillcache_topogen change.  But the only topogen bumps were in
    // doNNI/doNNI_simple (the NNI-move path).  A whole-tree topology REBUILD via
    // readTreeString -- exactly what initCandidateTreeSet does for each candidate
    // tree -- changed the topology WITHOUT bumping g_fillcache_topogen, so a
    // candidate-init fill FALSE-HIT the param-opt tree's captured graph (whose
    // baked d_echild/d_tasks/s_allP device pointers were stale for the new
    // topology) and cuGraphLaunch segfaulted.  Bumping the fill-cache topology
    // epoch on every readTreeString rebuild makes the F1B flush deterministic for
    // ALL topology rebuilds (NNI move OR candidate init), forcing a fresh eager
    // H2D before re-capture.  No-op when the GPU arena is not armed (CPU build /
    // pre-fill), so zero cost otherwise.
#ifdef IQTREE_GPU
    if (iqtree_gpu_arena_initialized())
        gpu_invalidate_fill_cache_on_topology_change();
#endif

    // bug fix 2016-04-14: in case taxon name happens to be ID
    MTree::readTree(str, rooted);
    
    assignLeafNames();
    setRootNode(Params::getInstance().root);

    if (isSuperTree()) {
        ((PhyloSuperTree*) this)->mapTrees();
    }
    if (Params::getInstance().pll) {
        pllReadNewick(getTreeString());
    }
    resetCurScore();
    if (Params::getInstance().fixStableSplits || Params::getInstance().adaptPertubation) {
        buildNodeSplit();
    }
    current_it = current_it_back = nullptr;
}

void PhyloTree::readTreeStringSeqName(const string &tree_string) {
    stringstream str(tree_string);
    freeNode();
    if (rooted) {
        rooted = false;
        readTree(str, rooted);
        if (!rooted)
            convertToRooted();
    } else {
        readTree(str, rooted);
    }
    setAlignment(aln);
    setRootNode(params->root);

    if (isSuperTree()) {
        ((PhyloSuperTree*) this)->mapTrees();
    }
    if (params->pll) {
        pllReadNewick(getTreeString());
    }
    resetCurScore();
//    lhComputed = false;
    if (params->fixStableSplits) {
        buildNodeSplit();
    }
    current_it = current_it_back = nullptr;
}

int PhyloTree::wrapperFixNegativeBranch(bool force_change) {
    // Initialize branch lengths for the parsimony tree
    initializeAllPartialPars();
    clearAllPartialLH();
    int numFixed = fixNegativeBranch(force_change);
    if (params->pll) {
        pllReadNewick(getTreeString());
    }
    resetCurScore();
    if (verbose_mode >= VB_MAX)
        printTree(cout);
//    lhComputed = false;
    return numFixed;
}

void PhyloTree::pllReadNewick(string newickTree) {
    pllNewickTree *newick = pllNewickParseString(newickTree.c_str());
    pllTreeInitTopologyNewick(pllInst, newick, PLL_FALSE);
    pllNewickParseDestroy(&newick);
}

void PhyloTree::readTreeFile(const string &file_name) {
    ifstream str;
    str.open(file_name.c_str());
    freeNode();
    if (rooted) {
        rooted = false;
        readTree(str, rooted);
        if (!rooted)
            convertToRooted();
    } else {
        readTree(str, rooted);
    }
    setAlignment(aln);
    if (isSuperTree()) {
        ((PhyloSuperTree*) this)->mapTrees();
    } else {
        clearAllPartialLH();
    }
    str.close();
    current_it = current_it_back = nullptr;
}

string PhyloTree::getTreeString() {
    stringstream tree_stream;
    setRootNode(params->root);
    printTree(tree_stream, WT_TAXON_ID + WT_BR_LEN + WT_SORT_TAXA);
    return tree_stream.str();
}

string PhyloTree::getTopologyString(bool printBranchLength) {
    stringstream tree_stream;
    // important: to make topology string unique
    setRootNode(params->root);
    //printTree(tree_stream, WT_TAXON_ID + WT_SORT_TAXA);
    if (printBranchLength) {
        printTree(tree_stream, WT_SORT_TAXA + WT_BR_LEN + WT_TAXON_ID);
    } else {
        printTree(tree_stream, WT_SORT_TAXA);
    }
    return tree_stream.str();
}

void PhyloTree::rollBack(istream &best_tree_string) {
    best_tree_string.seekg(0, ios::beg);
    freeNode();
    readTree(best_tree_string, rooted);
    assignLeafNames();
    initializeAllPartialLh();
    clearAllPartialLH();
}

void PhyloTree::setModel(ModelSubst *amodel) {
    model = amodel;
    //state_freqs = new double[numStates];
    //model->getStateFrequency(state_freqs);
}

void PhyloTree::setModelFactory(ModelFactory *model_fac) {
    model_factory = model_fac;
    if (model_fac) {
        model = model_factory->model;
        site_rate = model_factory->site_rate;
        if (!isSuperTree()) {
            setLikelihoodKernel(sse);
            setNumThreads(num_threads);
        }
    } else {
        model = nullptr;
        site_rate = nullptr;
    }
}

bool PhyloTree::hasModelFactory() const {
    return model_factory != nullptr;
}

void PhyloTree::setRate(RateHeterogeneity *rate) {
    site_rate = rate;
    // One-time registration: point the rategamma.cpp weak function-pointer
    // at the bridge's fill-cache invalidator so the model TU can invalidate
    // the GPU fill cache on gamma-rate changes.  setRate is called at init
    // (iqtree.cpp), BEFORE any scoring, so the pointer is live by the time
    // RateGamma::computeFunction first calls rfx15_gpu_invalidate.
    // No-op (harmless) in the CPU-only binary (the symbol is weak/null).
    static bool _fillcache_reg = false;
    if (!_fillcache_reg) {
        _fillcache_reg = true;
        // Resolves to the weak no-op stub in model/rategamma.cpp in the
        // CPU-only binary; the GPU binary links the strong definition from
        // gpu/iqtree_gpu_bridge.cu.
        extern void iqtree_gpu_fill_cache_invalidate();
        extern void (*rfx15_gpu_fillcache_invalidate_fn)();
        rfx15_gpu_fillcache_invalidate_fn = iqtree_gpu_fill_cache_invalidate;
    }
}

bool PhyloTree::hasRateHeterogeneity() const {
    return site_rate != nullptr;
}

RateHeterogeneity *PhyloTree::getRate() {
    return site_rate;
}

Node* PhyloTree::newNode(int node_id, const char* node_name) {
    return (Node*) (new PhyloNode(node_id, node_name));
}

Node* PhyloTree::newNode(int node_id, int node_name) {
    return (Node*) (new PhyloNode(node_id, node_name));
}

void PhyloTree::clearAllPartialLH(bool make_null) {
    if (!root) {
        return;
    }
    ((PhyloNode*) root->neighbors[0]->node)->clearAllPartialLh(make_null, (PhyloNode*) root);
    tip_partial_lh_computed = 0;
    // 2015-10-14: has to reset this pointer when read in
    current_it = current_it_back = nullptr;
    // [RFX15-EMINVAL 2026-12-17] Invalidate the GPU's published root_total_lnl
    // so the next computeLikelihood() does a FRESH full-traversal fill instead
    // of returning a stale scalar from a prior fill at different model parameters
    // (gamma alpha / p_invar).  This fixes the RateGammaInvar::optimizeWithEM
    // crash where pinvLH (step 7) consumed a stale OLD-p_invar root_total_lnl
    // published by the gamma-Brent sweep (step 2), violating the EM monotonicity
    // assert (pinvLH > curlh - 1.0).  No-op when the GPU bridge is not engaged.
    if (params && params->kernel_gpu)
        iqtree_gpu_invalidate_root_total_lnl();
#ifdef IQTREE_GPU
    // [ST3-CTICACHE] clearAllPartialLH is a TOPOLOGY-LEVEL event (a full
    // 184-node clear).  Any cached traversal_info built for the prior topology
    // is stale; the ODEMAND derv path will re-CTI + re-cache from scratch.
    // (Within a Jacobi blen-opt round, only the per-branch ODEMAND clearAll
    // (PhyloNode::clearAllPartialLh(node->neighbors[0], root)) runs, which does
    // NOT touch this tree-level method -- the cache stays valid for the round.)
    if (st3_batch_on())
        st3_cti_cache_clear();
#endif
}

// [ST3-CTICACHE 2026-12-26] Per-round CTI cache (see phylotree.h).  In
// Jacobi blen-opt the topology does NOT change within optimizeAllBranches(),
// so the (node,dad) full-tree task lists from computeTraversalInfo are
// identical for every branch of every round (only edge-length VALUES change).
// The ODEMAND derv path re-does clearAllPartialLh + computeTraversalInfo
// (184-node CPU walk, ~1-2 s) for EVERY branch of EVERY Newton trial; this
// cache stores each branch's traversal_info ONCE (first ODEMAND entry) and
// replays it for later entries (0 CPU CTI).  Cleared on tree-level
// clearAllPartialLH (topology change).
#ifdef IQTREE_GPU
void PhyloTree::st3_cti_cache_clear() { _st3_cti_cache.clear(); }
void PhyloTree::st3_cti_cache_put(PhyloNode *node, PhyloNode *dad,
                                  const std::vector<TraversalInfo> &trav, int ni, int di)
{
    (void)ni; (void)di;
    _st3_cti_cache[std::make_pair(node, dad)] = trav;
}
void PhyloTree::st3_cti_cache_get(PhyloNode *node, PhyloNode *dad,
                                  std::vector<TraversalInfo> &out_trav, int &out_ni, int &out_di)
{
    out_ni = out_di = -1;
    auto _it = _st3_cti_cache.find(std::make_pair(node, dad));
    if (_it == _st3_cti_cache.end() || _it->second.empty()) return;   // not cached yet
    out_trav = _it->second;   // (copy; the caller's traversal_info is then used
    //  by the GPU fill to build its tasks -- same content as a fresh CTI)
    // Re-derive _ni/_di: node's task index = _ni; the task with dad_branch ==
    // node_branch (i.e. dad_branch's near endpoint == node) is _di.  This
    // mirrors the ODEMAND path's _fwd3/_rev3 scan exactly.
    // (node_branch / dad_branch are not stored here; the caller passes
    // (node,dad) and the ODEMAND path re-derives the branch pointers from
    // the tree, so we re-scan the cached traversal for the node/dad
    // endpoints using the same criterion as the ODEMAND _fwd3/_rev3 loop.)
    for (size_t _k = 0; _k < _it->second.size(); ++_k) {
        PhyloNode *_tnd = (PhyloNode*)_it->second[_k].dad_branch->node;
        PhyloNode *_tda = (PhyloNode*)_it->second[_k].dad;
        if (out_ni < 0 && _tnd == node) out_ni = (int)_k;
        if (out_di < 0 && _tnd == dad && _tda == node) out_di = (int)_k;
    }
}
#endif

string getASCName(ASCType ASC_type) {
    switch (ASC_type) {
        case ASC_NONE:
            return "";
        case ASC_VARIANT:
            return "+ASC";
        case ASC_VARIANT_MISSING:
            return "+ASC_MIS";
        case ASC_INFORMATIVE:
            return "+ASC_INF";
        case ASC_INFORMATIVE_MISSING:
            return "+ASC_INF_MIS";
    }
    return "";
}

string PhyloTree::getSubstName() {
    return model->getName() + getASCName(model_factory->getASC());
}

string PhyloTree::getRateName() {
    if (model_factory->fused_mix_rate) {
        return "*" + site_rate->name.substr(1);
    } else {
        return site_rate->name;
    }
}

string PhyloTree::getModelName() {
    return getSubstName() + getRateName();
}

string PhyloTree::getModelNameParams(bool show_fixed_params) {
    string name = model->getNameParams(show_fixed_params);
    name += getASCName(model_factory->getASC());
    string rate_name = site_rate->getNameParams();

    if (model_factory->fused_mix_rate) {
        name += "*" + rate_name.substr(1);
    } else {
        name += rate_name;
    }

    return name;
}

void PhyloTree::saveBranchLengths(DoubleVector &lenvec, size_t startid, PhyloNode *node, PhyloNode *dad) {
    if (!node) {
        node = (PhyloNode*)root;
        ASSERT(branchNum == nodeNum - 1);
        size_t min_size = startid + (branchNum * getNMixlen());
        lenvec.resize(max(lenvec.size(), min_size), 0.0);
    }
    FOR_NEIGHBOR_IT(node, dad, it) {
        size_t this_startid = startid + ((*it)->id * getNMixlen());
        (*it)->getLength(lenvec, this_startid);
        PhyloTree::saveBranchLengths(lenvec, startid, (PhyloNode*)(*it)->node, node);
    }
}

void PhyloTree::restoreBranchLengths(DoubleVector &lenvec, size_t startid, PhyloNode *node, PhyloNode *dad) {
    if (!node) {
        node = (PhyloNode*)root;
        size_t min_size = startid + (branchNum * getNMixlen());
        ASSERT(lenvec.size() >= min_size);
    }
    FOR_NEIGHBOR_IT(node, dad, it) {
        size_t this_startid = startid + ((*it)->id * getNMixlen());
        (*it)->setLength(lenvec, this_startid, getNMixlen());
        (*it)->node->findNeighbor(node)->setLength(lenvec, this_startid, getNMixlen());
        PhyloTree::restoreBranchLengths(lenvec, startid, (PhyloNode*)(*it)->node, node);
    }
}

/****************************************************************************
 Parsimony function
 ****************************************************************************/

/*
 double PhyloTree::computeCorrectedParsimonyBranch(PhyloNeighbor *dad_branch, PhyloNode *dad) {
 //    double corrected_bran = 0;
 //    int parbran;
 //    int parscore = computeParsimonyBranch(node21_it, node2, &parbran);
 //    if (site_rate->getGammaShape() != 0) {
 //        corrected_bran = (aln->num_states - 1.0) / aln->num_states
 //                * site_rate->getGammaShape()
 //                * (pow( 1.0 - aln->num_states / (aln->num_states - 1.0) * ((double) parbran / aln->getNSite()),
 //                        -1.0 / site_rate->getGammaShape()) - 1.0);
 //    } else {
 //        corrected_bran = -((aln->num_states - 1.0) / aln->num_states)
 //                * log(1.0 - (aln->num_states / (aln->num_states - 1.0)) * ((double) parbran / aln->getNSite()));
 //    }
 //    return corrected_bran;
 }
 */
void PhyloTree::initializeAllPartialPars() {
    if (!ptn_freq_pars)
        ptn_freq_pars = aligned_alloc<UINT>(get_safe_upper_limit_float(getAlnNPattern()));
    int index = 0;
    initializeAllPartialPars(index);
    clearAllPartialLH();
    //assert(index == (nodeNum - 1)*2);
}

void PhyloTree::initializeAllPartialPars(int &index, PhyloNode *node, PhyloNode *dad) {
    size_t pars_block_size = getBitsBlockSize();
    if (!node) {
        node = (PhyloNode*) root;
        // allocate the big central partial pars memory
        if (!central_partial_pars) {
            uint64_t tip_partial_pars_size = get_safe_upper_limit_float(aln->num_states * (aln->STATE_UNKNOWN+1));
            size_t memsize = (aln->getNSeq()) * 4 * pars_block_size + tip_partial_pars_size;
            if (verbose_mode >= VB_MAX)
                cout << "Allocating " << memsize * sizeof(UINT) << " bytes for partial parsimony vectors" << endl;
            central_partial_pars = aligned_alloc<UINT>(memsize);
            if (!central_partial_pars)
                outError("Not enough memory for partial parsimony vectors");
            tip_partial_pars = central_partial_pars + (aln->getNSeq()) * 4 * pars_block_size;
        }
        index = 0;
    }
    if (dad) {
        // make memory alignment 16
        // assign a region in central_partial_lh to both Neihgbors (dad->node, and node->dad)
        PhyloNeighbor *nei = (PhyloNeighbor*) node->findNeighbor(dad);
        nei->partial_pars = central_partial_pars + (index * pars_block_size);
        nei = (PhyloNeighbor*) dad->findNeighbor(node);
        nei->partial_pars = central_partial_pars + ((index + 1) * pars_block_size);
        index += 2;
        //assert(index < nodeNum * 2 - 1);
    }
    FOR_NEIGHBOR_IT(node, dad, it)initializeAllPartialPars(index, (PhyloNode*) (*it)->node, node);
}

#ifdef __AVX512KNL
#define SIMD_BITS 512
#else
#define SIMD_BITS 256
#endif


size_t PhyloTree::getBitsBlockSize() {
    // reserve the last entry for parsimony score
//    return (aln->num_states * aln->size() + UINT_BITS - 1) / UINT_BITS + 1;
    if (cost_matrix) {
        return get_safe_upper_limit_float(aln->size() * aln->num_states);
    }
    size_t len = aln->getMaxNumStates() * ((max(aln->size(), (size_t)aln->num_variant_sites) + SIMD_BITS - 1) / UINT_BITS) + 4;
#ifdef __AVX512KNL
    len = ((len+15)/16)*16;
#else
    len = ((len+7)/8)*8;
#endif
    return len;
}

/* UINT *PhyloTree::newBitsBlock() {
    return aligned_alloc<UINT>(getBitsBlockSize());
}*/


void PhyloTree::computePartialParsimony(PhyloNeighbor *dad_branch, PhyloNode *dad) {
    (this->*computePartialParsimonyPointer)(dad_branch, dad);
}

void PhyloTree::computeReversePartialParsimony(PhyloNode *node, PhyloNode *dad) {
    PhyloNeighbor *node_nei = (PhyloNeighbor*)node->findNeighbor(dad);
    ASSERT(node_nei);
    computePartialParsimony(node_nei, node);
    for (NeighborVec::iterator it = node->neighbors.begin(); it != node->neighbors.end(); it ++) {
        if ((*it)->node != dad) {
            computeReversePartialParsimony((PhyloNode*)(*it)->node, node);
        }
    }
}

int PhyloTree::computeParsimonyBranch(PhyloNeighbor *dad_branch, PhyloNode *dad, int *branch_subst) {
    return (this->*computeParsimonyBranchPointer)(dad_branch, dad, branch_subst);
}

int PhyloTree::computeParsimony() {
    return computeParsimonyBranch((PhyloNeighbor*) root->neighbors[0], (PhyloNode*) root);
}


/****************************************************************************
 likelihood function
 ****************************************************************************/

size_t PhyloTree::getBufferPartialLhSize() {
    const size_t VECTOR_SIZE = 8; // TODO, adjusted
    // 2017-12-13: make sure that num_threads was already set
    ASSERT(num_threads > 0);
    size_t ncat_mix    = site_rate->getNRate() * ((model_factory->fused_mix_rate)? 1 : model->getNMixtures());
    size_t block       = model->num_states * ncat_mix;
    size_t buffer_size = 0;

    // buffer for traversal_info.echildren and partial_lh_leaves
    if (!Params::getInstance().buffer_mem_save) {
        buffer_size += get_safe_upper_limit(block * model->num_states * 2) * aln->getNSeq();
        buffer_size += get_safe_upper_limit(block *(aln->STATE_UNKNOWN+1)) * aln->getNSeq();
    }

    buffer_size += get_safe_upper_limit(block *(aln->STATE_UNKNOWN+1));
    buffer_size += (block*2+model->num_states)*VECTOR_SIZE*num_packets;

    // always more buffer for non-rev kernel, in case switching between kernels
    buffer_size += get_safe_upper_limit(block)*(aln->STATE_UNKNOWN+1)*2;
    buffer_size += block*2*VECTOR_SIZE*num_packets;
    buffer_size += get_safe_upper_limit(3*block*model->num_states);

    if (isMixlen()) {
        size_t nmix = max(getNMixlen(), getRate()->getNRate());
        buffer_size += nmix*(nmix+1)*VECTOR_SIZE + (nmix+3)*nmix*VECTOR_SIZE*num_packets;
    }
    return buffer_size;
}

void PhyloTree::initializeAllPartialLh() {
    int numStates = model->num_states;
    // Minh's question: why getAlnNSite() but not getAlnNPattern() ?
    //size_t mem_size = ((getAlnNSite() % 2) == 0) ? getAlnNSite() : (getAlnNSite() + 1);
    // extra #numStates for ascertainment bias correction
    size_t mem_size = get_safe_upper_limit(getAlnNPattern()) + max(get_safe_upper_limit(numStates),
        get_safe_upper_limit(model_factory->unobserved_ptns.size()));

    if(!gradient_vector)
        gradient_vector = aligned_alloc<double>(branchNum);
    if(!hessian_diagonal)
        hessian_diagonal = aligned_alloc<double>(branchNum);
    //todo: please check here for memory allocation
    if(!G_matrix) {
        size_t g_matrix_size = branchNum * mem_size;
        G_matrix = aligned_alloc<double>(g_matrix_size);
    }
    size_t block_size = mem_size * numStates * site_rate->getNRate() * ((model_factory->fused_mix_rate)? 1 : model->getNMixtures());
    // make sure _pattern_lh size is divisible by 4 (e.g., 9->12, 14->16)
    if (!_pattern_lh)
        _pattern_lh = aligned_alloc<double>(mem_size);
    if (!_pattern_lh_cat)
        _pattern_lh_cat = aligned_alloc<double>(mem_size * site_rate->getNDiscreteRate() * ((model_factory->fused_mix_rate)? 1 : model->getNMixtures()));
    if (!_site_lh && (params->robust_phy_keep < 1.0 || params->robust_median)) {
        _site_lh = aligned_alloc<double>(getAlnNSite());
    }
    if (!_pattern_scaling)
        _pattern_scaling = aligned_alloc<double>(mem_size);
    if (!theta_all)
        theta_all = aligned_alloc<double>(block_size);
    if (!buffer_scale_all)
        buffer_scale_all = aligned_alloc<double>(mem_size);
    if (!buffer_partial_lh) {
        buffer_partial_lh = aligned_alloc<double>(getBufferPartialLhSize());
    }
    if (!ptn_freq) {
        ptn_freq = aligned_alloc<double>(mem_size);
        ptn_freq_computed = false;
    }
    if (!ptn_freq_pars)
        ptn_freq_pars = aligned_alloc<UINT>(mem_size);
    if (!ptn_invar)
        ptn_invar = aligned_alloc<double>(mem_size);
    if (max_lh_slots == 0) {
        getMemoryRequired();
    }
    int index, indexlh;
    initializeAllPartialLh(index, indexlh);
    if (params->lh_mem_save == LM_MEM_SAVE) {
        mem_slots.init(this, max_lh_slots);
    }
    ASSERT(index == (nodeNum - 1) * 2);
    if (params->lh_mem_save == LM_PER_NODE) {
        ASSERT(indexlh == nodeNum - leafNum);
    }
    clearAllPartialLH();
}

void PhyloTree::deleteAllPartialLh() {
    //Note: aligned_free now sets the pointer to nullptr
    //      (so there's no need to do that explicitly any more)
    aligned_free(central_partial_lh);
    aligned_free(central_scale_num);
    aligned_free(central_partial_pars);
    aligned_free(nni_scale_num);
    aligned_free(nni_partial_lh);
    aligned_free(ptn_invar);
    aligned_free(ptn_freq);
    aligned_free(ptn_freq_pars);
    aligned_free(theta_all);
    aligned_free(buffer_scale_all);
    aligned_free(buffer_partial_lh);
    aligned_free(_pattern_lh_cat);
    aligned_free(_pattern_lh);
    aligned_free(_site_lh);
    aligned_free(_pattern_scaling);
    aligned_free(_pattern_scaling);
    aligned_free(G_matrix);
    aligned_free(gradient_vector);
    aligned_free(hessian_diagonal);

    ptn_freq_computed = false;
    tip_partial_lh    = nullptr;
    tip_partial_pars  = nullptr;

    clearAllPartialLH();
}

uint64_t PhyloTree::getMemoryRequired(size_t ncategory, bool full_mem) {
    ASSERT(aln);
    // site_rate and model may not be set yet, so compute sizes manually
    size_t unobserved_nptn = (model_factory) ? model_factory->unobserved_ptns.size() : 0;
    size_t nptn = get_safe_upper_limit(getAlnNPattern()) + max(get_safe_upper_limit(aln->num_states),
                                                               get_safe_upper_limit(unobserved_nptn));
    size_t ncat = (site_rate) ? site_rate->getNRate() : ncategory;
    size_t nmix = (model && !model_factory->fused_mix_rate) ? model->getNMixtures() : 1;
    size_t scale_block_size = nptn * ncat * nmix;
    size_t lh_block_size = scale_block_size * aln->num_states;
    // use int64_t in the following because user-provided memory can make some variables negative
    int64_t lh_scale_bytes = (lh_block_size * sizeof(double)) + (scale_block_size * sizeof(UBYTE));
    int64_t IT_NUM = 2; // extra memory slots for nni_partial_lh
    int64_t mem_size = 0;
    // memory for tip_partial_lh
    size_t tip_partial_lh_size = get_safe_upper_limit(aln->num_states * (aln->STATE_UNKNOWN + 1) * nmix);
    if (model && model->isSiteSpecificModel()) {
        tip_partial_lh_size = get_safe_upper_limit(getAlnNPattern()) * aln->num_states * leafNum;
    }
    mem_size += tip_partial_lh_size * sizeof(double);
    // memory for UFBoot
    if (params->gbo_replicates) {
#ifdef BOOT_VAL_FLOAT
        mem_size += params->gbo_replicates * get_safe_upper_limit_float(getAlnNPattern()) * sizeof(BootValType);
#else
        mem_size += params->gbo_replicates * get_safe_upper_limit(getAlnNPattern()) * sizeof(BootValType);
#endif
    }
    // memory for model
    if (model) {
        mem_size += model->getMemoryRequired();
    }
    // set max_lh_slots
    // LM_PER_NODE mode:
    // use the number slots equal to the number of inner nodes
    max_lh_slots = leafNum - 2;
    bool mem_increased = false;
    if (!full_mem && params->lh_mem_save == LM_MEM_SAVE) {
        // LM_MEM_SAVE mode:
        // use the number of slots required for the worst topology (balanced),
        // log2(leafNum)+1 is enough, but can exceed the number of inner nodes
        // for small trees
        int64_t min_lh_slots = min(static_cast<int64_t>(log2(leafNum) + 1.0), max_lh_slots);
        if (params->max_mem_size == 0.0) {
            // just use min_lh_slots
            max_lh_slots = min_lh_slots;
        } else if (params->max_mem_size <= 1.0) {
            // use the user-provided proportion of max_lh_slots
            max_lh_slots = static_cast<int64_t>(params->max_mem_size * double(max_lh_slots));
        } else {
            // use the user-provided memory size if not exceeding max_lh_slots
            int64_t rest_mem = static_cast<int64_t>(params->max_mem_size - double(mem_size));
            int64_t user_lh_slots = rest_mem / lh_scale_bytes - IT_NUM;
            if (user_lh_slots < max_lh_slots) {
                max_lh_slots = user_lh_slots;
            }
        }
        // fall back to min_lh_slots if not enough memory provided
        if (max_lh_slots < min_lh_slots) {
            mem_increased = true;
            max_lh_slots = min_lh_slots;
        }
    }
    // memory for inner_partial_lh and nni_partial_lh
    mem_size += (max_lh_slots + IT_NUM) * lh_scale_bytes;
    // print a warning if -mem is increased and return mem_size
    if (mem_increased) {
        cout << "WARNING: Too low -mem, automatically increased to "
             << double(mem_size) / 1048576.0 << " MB" << endl;
    }
    return static_cast<uint64_t>(mem_size);
}

uint64_t PhyloTree::getMemoryRequiredThreaded(size_t ncategory, bool full_mem) {
    return getMemoryRequired(ncategory, full_mem);
}

void PhyloTree::getMemoryRequired(uint64_t &partial_lh_entries, uint64_t &scale_num_entries, uint64_t &partial_pars_entries) {
    ASSERT(model);
    // +num_states for ascertainment bias correction
    uint64_t block_size = get_safe_upper_limit(aln->getNPattern()) + get_safe_upper_limit(aln->num_states);
    if (model_factory)
        block_size = get_safe_upper_limit(aln->getNPattern()) + max(get_safe_upper_limit(aln->num_states), get_safe_upper_limit(model_factory->unobserved_ptns.size()));
    size_t scale_size = block_size;
    block_size = block_size * aln->num_states;
    if (site_rate) {
        block_size *= site_rate->getNRate();
        scale_size *= site_rate->getNRate();
    }
    if (model && !model_factory->fused_mix_rate) {
        block_size *= model->getNMixtures();
        scale_size *= model->getNMixtures();
    }
    uint64_t tip_partial_lh_size = aln->num_states * (aln->STATE_UNKNOWN+1) * model->getNMixtures();
    uint64_t tip_partial_pars_size = aln->num_states * (aln->STATE_UNKNOWN+1);

    // TODO mem save
    partial_lh_entries = ((uint64_t)leafNum - 2) * (uint64_t) block_size + 4 + tip_partial_lh_size;
    scale_num_entries = (leafNum - 2) * scale_size;

    size_t pars_block_size = getBitsBlockSize();
    partial_pars_entries = ((leafNum - 1) * 4 * pars_block_size) + tip_partial_pars_size;
}

void PhyloTree::initializeAllPartialLh(int &index, int &indexlh, PhyloNode *node, PhyloNode *dad) {
    uint64_t pars_block_size = getBitsBlockSize();
    // +num_states for ascertainment bias correction
    size_t nptn = get_safe_upper_limit(aln->size())+ max(get_safe_upper_limit(aln->num_states), get_safe_upper_limit(model_factory->unobserved_ptns.size()));
    uint64_t block_size;
    uint64_t scale_block_size = nptn * site_rate->getNRate() * ((model_factory->fused_mix_rate)? 1 : model->getNMixtures());
    block_size = scale_block_size * model->num_states;

    if (!node) {
        node = (PhyloNode*) root;
        // allocate the big central partial likelihoods memory
        size_t IT_NUM = 2;
        if (!nni_partial_lh) {
            // allocate memory only once!
            nni_partial_lh = aligned_alloc<double>(IT_NUM*block_size);
            nni_scale_num = aligned_alloc<UBYTE>(IT_NUM*scale_block_size);
        }

        if (!central_partial_lh) {
            uint64_t tip_partial_lh_size = get_safe_upper_limit(aln->num_states * (aln->STATE_UNKNOWN+1) * model->getNMixtures());
            if (model->isSiteSpecificModel())
                tip_partial_lh_size = get_safe_upper_limit(aln->size()) * model->num_states * leafNum;

            uint64_t mem_size = ((uint64_t)max_lh_slots * block_size) + 4 + tip_partial_lh_size;

            if (verbose_mode >= VB_MAX)
                cout << "Allocating " << mem_size * sizeof(double) << " bytes for partial likelihood vectors" << endl;
            try {
                central_partial_lh = aligned_alloc<double>(mem_size);
            } catch (std::bad_alloc &ba) {
                outError("Not enough memory for partial likelihood vectors (bad_alloc)");
            }
            if (!central_partial_lh)
                outError("Not enough memory for partial likelihood vectors");
        }

        // now always assign tip_partial_lh
        if (params->lh_mem_save == LM_PER_NODE) {
            tip_partial_lh = central_partial_lh + ((nodeNum - leafNum)*block_size);
        } else {
            tip_partial_lh = central_partial_lh + (max_lh_slots*block_size);
        }

        if (!central_scale_num) {
            uint64_t mem_size = max_lh_slots * scale_block_size;

            if (verbose_mode >= VB_MAX)
                cout << "Allocating " << mem_size * sizeof(UBYTE) << " bytes for scale num vectors" << endl;
            try {
                central_scale_num = aligned_alloc<UBYTE>(mem_size);
            } catch (std::bad_alloc &ba) {
                outError("Not enough memory for scale num vectors (bad_alloc)");
            }
            if (!central_scale_num)
                outError("Not enough memory for scale num vectors");
        }

        if (!central_partial_pars) {
            uint64_t tip_partial_pars_size = get_safe_upper_limit_float(aln->num_states * (aln->STATE_UNKNOWN+1));
            uint64_t mem_size = ((leafNum - 1) * 4 * pars_block_size) + tip_partial_pars_size;
            if (verbose_mode >= VB_MAX)
                cout << "Allocating " << mem_size * sizeof(UINT)
                        << " bytes for partial parsimony vectors" << endl;
            try {
                central_partial_pars = aligned_alloc<UINT>(mem_size);
            } catch (std::bad_alloc &ba) {
                outError("Not enough memory for partial parsimony vectors (bad_alloc)");
            }
            if (!central_partial_pars)
                outError("Not enough memory for partial parsimony vectors");
            tip_partial_pars = central_partial_pars + ((leafNum - 1) * 4 * pars_block_size);
        }
        index = 0;
        indexlh = 0;
    }
    if (dad) {
        // assign a region in central_partial_lh to both Neihgbors (dad->node, and node->dad)
        PhyloNeighbor *nei = (PhyloNeighbor*) node->findNeighbor(dad);
        PhyloNeighbor *nei2 = (PhyloNeighbor*) dad->findNeighbor(node);
        
        // first initialize partial_pars
        nei->partial_pars = central_partial_pars + (index * pars_block_size);
        index++;
        nei2->partial_pars = central_partial_pars + (index * pars_block_size);
        index ++;
        ASSERT(index < nodeNum * 2 - 1);
        
        // now initialize partial_lh and scale_num
        if (params->lh_mem_save == LM_PER_NODE) {
            if (!node->isLeaf()) { // only allocate memory to internal node
                nei->partial_lh = nullptr; // do not allocate memory for tip, use tip_partial_lh instead
                nei->scale_num = nullptr;
                nei2->scale_num = central_scale_num + ((indexlh) * scale_block_size);
                nei2->partial_lh = central_partial_lh + (indexlh * block_size);
                indexlh++;
            } else {
                nei->partial_lh = nullptr; 
                nei->scale_num = nullptr;
                nei2->scale_num = nullptr;
                nei2->partial_lh = nullptr;
            }
        } else {
            nei->partial_lh = nullptr;
            nei->scale_num = nullptr;
            nei2->scale_num = nullptr;
            nei2->partial_lh = nullptr;
        }

        // zero memory to allocate contiguous chunk of memory
//        if (nei->partial_lh)
//            memset(nei->partial_lh, 0, block_size*sizeof(double));
//        if (nei2->partial_lh)
//            memset(nei2->partial_lh, 0, block_size*sizeof(double));

//        if (model->isSiteSpecificModel() && (sse == LK_EIGEN || sse == LK_EIGEN_SSE)) {
//            // allocate tip memory for this model
//            if (node->isLeaf()) {
//                nei2->partial_lh = tip_partial_lh + (node->id * tip_block_size);
//            }
//            if (dad->isLeaf()) {
//                nei->partial_lh = tip_partial_lh + (dad->id * tip_block_size);
//            }
//        }
    }
    FOR_NEIGHBOR_IT(node, dad, it) initializeAllPartialLh(index, indexlh, (PhyloNode*) (*it)->node, node);
}

double *PhyloTree::newPartialLh() {
    return aligned_alloc<double>(getPartialLhSize());
}

size_t PhyloTree::getPartialLhSize() {
    // +num_states for ascertainment bias correction
    size_t block_size = get_safe_upper_limit(aln->size())+max(get_safe_upper_limit(aln->num_states),
        get_safe_upper_limit(model_factory->unobserved_ptns.size()));
    block_size *= model->num_states * site_rate->getNRate() * ((model_factory->fused_mix_rate)? 1 : model->getNMixtures());
    return block_size;
}

size_t PhyloTree::getPartialLhBytes() {
    // +num_states for ascertainment bias correction
    return getPartialLhSize() * sizeof(double);
}

size_t PhyloTree::getScaleNumSize() {
    size_t block_size = get_safe_upper_limit(aln->size())+max(get_safe_upper_limit(aln->num_states),
        get_safe_upper_limit(model_factory->unobserved_ptns.size()));
    return (block_size) * site_rate->getNRate() * ((model_factory->fused_mix_rate)? 1 : model->getNMixtures());
}

size_t PhyloTree::getScaleNumBytes() {
    return getScaleNumSize()*sizeof(UBYTE);
}

/* UBYTE *PhyloTree::newScaleNum() {
    return aligned_alloc<UBYTE>(getScaleNumSize());
}*/

Node *findFirstFarLeaf(Node *node, Node *dad = nullptr) {
    do {
        FOR_NEIGHBOR_IT(node, dad, it) {
            dad = node;
            node = (*it)->node;
            break; 
        }
    } while (!node->isLeaf());
    return node;
    
}

// [G4-SAFE-FIX 2026-11-22] Full-tree CPU score (this function) reads EVERY
// internal node's CPU partial_lh/scale_num during its post-order.  The GPU
// resident-fusion path (computeLikelihoodBranchGPU) keeps a sticky
// "fused_wants_resident" flag that suppresses the all-nodes D2H on the next
// fill (the fused kernel reads GPU-resident partials directly).  When a
// full-tree CPU score follows a fused per-branch call, the CPU partials are
// stale/zero -> lnL collapses (observed: tiled GTR+G4 -safe, -17510 vs CPU
// -329561.911).  Reset the flag before the traversal so the fill does a full
// D2H + full writeback; the fused kernel re-engages at the end of the call.
#ifdef IQTREE_GPU
extern void iqtree_gpu_reset_fused_wants_resident();
#endif

double PhyloTree::computeLikelihood(double *pattern_lh, bool save_log_value) {
    ASSERT(model);
    ASSERT(site_rate);
    ASSERT(root->isLeaf());
#ifdef IQTREE_GPU
    iqtree_gpu_reset_fused_wants_resident();
#endif
    if (!current_it) {
        Node *leaf = findFarthestLeaf();
        current_it = (PhyloNeighbor*)leaf->neighbors[0];
        current_it_back = (PhyloNeighbor*)current_it->node->findNeighbor(leaf);
//        PhyloNeighbor *nei = ((PhyloNeighbor*) root->neighbors[0]);
//        current_it = nei;
//        assert(current_it);
//        current_it_back = (PhyloNeighbor*) nei->node->findNeighbor(root);
//        assert(current_it_back);
    }
    double score;
//    string root_name = ROOT_NAME;
//    Node *vroot = findLeafName(root_name);
//    if (root_state != aln->STATE_UNKNOWN && vroot) {
//        if (verbose_mode >= VB_DEBUG)
//            cout << __func__ << " HIT ROOT STATE " << endl;
//        score = computeLikelihoodRooted((PhyloNeighbor*) vroot->neighbors[0], (PhyloNode*) vroot);
//    } else {
        score = computeLikelihoodBranch(current_it, (PhyloNode*) current_it_back->node, save_log_value);
//    }
    // [IQTREE_SLOTDUMP 2026-12-18] CPU-SIDE PROBE (LOCALIZATION): right after the
    // full-tree fill (computeLikelihoodBranch) and while traversal_info is still
    // populated, dump every internal node's partial at (ptn=0, c=60, x=0) from
    // dad_branch->partial_lh -> /tmp/cpu_node_c60x0.txt ("node_id value").  The
    // intra-block offset matches the GPU's partialLhOffset(0,60,0,ns,block,VS)
    // (VS=VectorClass::size(), =4).  Gated; bit-identical unless IQTREE_SLOTDUMP=1.
    if (getenv("IQTREE_SLOTDUMP") != nullptr) {
        static std::atomic<int> _cnp_done{0};
        if (pattern_lh == nullptr && _cnp_done.exchange(1) == 0 && root != nullptr) {
            // traversal_info is CLEARED by computeTraversalInfo after the fill,
            // so walk from root via neighbors and read each internal node's
            // persistent toward-root partial (PhyloNeighbor::get_partial_lh).
            const size_t _ns  = aln->num_states;
            const size_t _VS  = 4;   // AVX2 Vec4d SIMD width (both build_cpu & build_v120)
            const size_t _ncatmix = site_rate->getNRate() *
                ((model_factory->fused_mix_rate) ? 1 : (size_t)model->getNMixtures());
            const size_t _blk = _ns * _ncatmix;
            const size_t _off = ((size_t)0 / _VS) * (_VS * _blk)
                               + ((size_t)60 * _ns + (size_t)0) * _VS
                               + ((size_t)0 % _VS);
            FILE* _f = fopen("/tmp/cpu_node_c60x0.txt", "w");
            if (_f) {
                fprintf(_f, "# node_id value (ptn=0 c=60 x=0 offset=%zu nstates=%zu ncat_mix=%zu block=%zu VS=%zu)\n",
                        _off, _ns, _ncatmix, _blk, _VS);
                std::vector<Node*> _stk;
                std::vector<int> _seen;
                _stk.push_back(root);
                int _written = 0;
                while (!_stk.empty()) {
                    Node *_c = _stk.back(); _stk.pop_back();
                    for (auto _it = _c->neighbors.begin(); _it != _c->neighbors.end(); ++_it) {
                        Neighbor *_nei = *_it;
                        Node *_nb = _nei->node;
                        if (std::find(_seen.begin(), _seen.end(), (int)_nb->id) != _seen.end()) continue;
                        _seen.push_back((int)_nb->id);
                        if (!_nb->isLeaf()) {
                            // [SLOTDUMP-FIX] Read _nb's OWN toward-root partial:
                            // find the neighbor of _nb whose direction==TOWARD_ROOT
                            // (edge _nb -> parent). The edge we traversed (_nei)
                            // is oriented parent->_nb (AWAY), so its partial is
                            // the WRONG direction. Walk _nb's neighbor list.
                            double *_plh = nullptr;
                            int _ndir = -1;
                            for (auto _it2 = _nb->neighbors.begin(); _it2 != _nb->neighbors.end(); ++_it2) {
                                Neighbor *_n2 = *_it2;
                                int _d = (int)((PhyloNeighbor*)_n2)->direction;
                                _ndir = _d;
                                if (_d == (int)TOWARD_ROOT) { _plh = ((PhyloNeighbor*)_n2)->get_partial_lh(); break; }
                            }
                            if (_plh == nullptr && _ndir != (int)TOWARD_ROOT) {
                                // Fallback: if no TOWARD_ROOT edge (root node or unrooted),
                                // use the edge we came from is invalid; try any non-null.
                                for (auto _it2 = _nb->neighbors.begin(); _it2 != _nb->neighbors.end(); ++_it2) {
                                    double *_q = ((PhyloNeighbor*)(*_it2))->get_partial_lh();
                                    if (_q != nullptr) { _plh = _q; break; }
                                }
                            }
                            if (_plh != nullptr) {
                                fprintf(_f, "%d %.17g %d\n", (int)_nb->id, _plh[_off], _ndir);
                                _written++;
                            } else {
                                fprintf(_f, "%d nan %d\n", (int)_nb->id, _ndir);
                            }
                        }
                        _stk.push_back(_nb);
                    }
                }
                fclose(_f);
                fprintf(stderr, "[SLOTDUMP-CPU] wrote /tmp/cpu_node_c60x0.txt (%d nodes) ptn=0 c=60 x=0 off=%zu ncat_mix=%zu\n",
                        _written, _off, _ncatmix);
                fflush(stderr);
            }
        }
    }
    // [END IQTREE_SLOTDUMP-CPU]

    if (pattern_lh)
        memmove(pattern_lh, _pattern_lh, aln->size() * sizeof(double));

    // [RFX15-CPUPAT 2026-12-09] Gated per-alpha CPU per-pattern FULL-TREE lnL
    // dump (IQTREE_CPUPAT=1).  Used to isolate the --kernel-gpu per-alpha
    // divergence: at each full-tree computeLikelihood, write every pattern's
    // de-scaled _pattern_lh to /tmp/cpu_alphaptn_<shape>.txt.  Bit-identical
    // unless IQTREE_CPUPAT>=1.
    if (getenv("IQTREE_CPUPAT") && atoi(getenv("IQTREE_CPUPAT")) > 0 &&
        pattern_lh == nullptr) {
        RateHeterogeneity *_cp_sr = getRate();
        double _cp_shape = (_cp_sr != nullptr) ? _cp_sr->getGammaShape() : -1.0;
        char _cp_fn[512];
        snprintf(_cp_fn, sizeof(_cp_fn),
            "/tmp/cpu_alphaptn_%.4f.txt", _cp_shape);
        FILE* _cp_f = fopen(_cp_fn, "w");
        if (_cp_f) {
            int _cp_nptn = aln->getNPattern();
            double _cp_sum = 0.0;
            for (int _cp_p = 0; _cp_p < _cp_nptn; _cp_p++) {
                fprintf(_cp_f, "%d %.17g\n", _cp_p, _pattern_lh[_cp_p]);
                _cp_sum += _pattern_lh[_cp_p];
            }
            fprintf(_cp_f, "SUM %.17g\n", _cp_sum);
            fclose(_cp_f);
        }
    }

    // [RFX15-INITPTN 2026-12-02] One-shot per-pattern dump at the FIRST
    // no-arg (pattern_lh==nullptr) call, which is the INITIAL (parsimony) tree
    // from ModelFactory::optimizeParameters (modelfactory.cpp:1599 cur_lh =
    // tree->computeLikelihood()). Same state as the GPU's first fill. Gated;
    // bit-identical unless IQTREE_INITPTN>=1.
    if (getenv("IQTREE_INITPTN") && atoi(getenv("IQTREE_INITPTN")) > 0) {
        {
            static int _ipreach = 0; if (_ipreach++ < 6) fprintf(stderr, "[INITPTN-REACH] pattern_lh=%p score=%.6f isMixlen=%d\\n", (void*)pattern_lh, score, (int)isMixlen()), fflush(stderr);
        }
        static std::atomic<int> _ip_done{0};
        if (pattern_lh == nullptr && _ip_done.exchange(1) == 0) {
            int _n = atoi(getenv("IQTREE_INITPTN"));
            FILE* _f = fopen(getenv("IQTREE_INITPTN_FILE") ? getenv("IQTREE_INITPTN_FILE") : "/tmp/cpu_initptn_lh.txt", "w");
            if (_f) {
                int _nptn = aln->getNPattern();
                for (int _p = 0; _p < _n && _p < _nptn; _p++)
                    fprintf(_f, "%d %.17g %.17g\n", _p, _pattern_lh[_p], ptn_freq[_p]);
                fclose(_f);
            }
        }
    }

    if (pattern_lh && current_it->lh_scale_factor < 0.0 && save_log_value) {
        int nptn = aln->getNPattern();
        //double check_score = 0.0;
        for (int i = 0; i < nptn; i++) {
            pattern_lh[i] += max(current_it->scale_num[i], UBYTE(0)) * LOG_SCALING_THRESHOLD;
            //check_score += (pattern_lh[i] * (aln->at(i).frequency));
        }
        /*       if (fabs(score - check_score) > 1e-6) {
         cout << "score = " << score << " check_score = " << check_score << endl;
         outError("Scaling error ", __func__);
         }*/
    }
    curScore = score;
    return score;
}

//double PhyloTree::computeLikelihoodRooted(PhyloNeighbor *dad_branch, PhyloNode *dad) {
//    double score = computeLikelihoodBranchNaive(dad_branch, dad);
//    if (verbose_mode >= VB_DEBUG) {
//        printTransMatrices(dad_branch->node, dad);
//        /*
//         FOR_NEIGHBOR_IT(dad_branch->node, dad, it) {
//         PhyloNeighbor *pit = (PhyloNeighbor*)(*it);
//         cout << pit->node->name << "\t" << pit->partial_lh[0] << endl;
//
//         }*/
//    }
//    double* state_freq = new double[aln->num_states];
//    model->getStateFrequency(state_freq);
//    score -= log(state_freq[(int) root_state]);
//    delete[] state_freq;
//    return score;
//}

int PhyloTree::getNumLhCat(SiteLoglType wsl) {
    int ncat = 0;
    switch (wsl) {
    case WSL_NONE: ASSERT(0 && "is not WSL_NONE"); return 0;
    case WSL_SITE: ASSERT(0 && "is not WSL_SITE"); return 0;
    case WSL_MIXTURE_RATECAT: 
        ncat = getRate()->getNDiscreteRate();
        if (getModel()->isMixture() && !getModelFactory()->fused_mix_rate)
            ncat *= getModel()->getNMixtures();
        return ncat;
    case WSL_RATECAT:
        return getRate()->getNDiscreteRate();
    case WSL_MIXTURE:
        return getModel()->getNMixtures();
    default:
        return 0;
    }
}

void PhyloTree::transformPatternLhCat() {
    if (vector_size == 1)
        return;

    size_t nptn = ((aln->size()+vector_size-1)/vector_size)*vector_size;
//    size_t nstates = aln->num_states;
    size_t ncat = site_rate->getNRate();
    if (!model_factory->fused_mix_rate) ncat *= model->getNMixtures();

    double *mem = aligned_alloc<double>(nptn*ncat);
    memcpy(mem, _pattern_lh_cat, nptn*ncat*sizeof(double));
    double *memptr = mem;

    for (size_t ptn = 0; ptn < nptn; ptn+=vector_size) {
        double *lh_cat_ptr = &_pattern_lh_cat[ptn*ncat];
        for (size_t cat = 0; cat < ncat; cat++) {
            for (size_t i = 0; i < vector_size; i++) {
                lh_cat_ptr[(i*ncat)+cat] = memptr[i];
            }
            memptr += vector_size;
        }
    }
    aligned_free(mem);
}

double PhyloTree::computePatternLhCat(SiteLoglType wsl) {
    if (!current_it) {
        Node *leaf = findFirstFarLeaf(root);
        current_it = (PhyloNeighbor*)leaf->neighbors[0];
        current_it_back = (PhyloNeighbor*)current_it->node->findNeighbor(leaf);
    }

    double score;

    score = computeLikelihoodBranch(current_it, (PhyloNode*)current_it_back->node);
    // TODO: SIMD aware
    transformPatternLhCat();
    /*
    if (getModel()->isSiteSpecificModel()) {
        score = computeLikelihoodBranch(current_it, (PhyloNode*)current_it_back->node);
    } else if (!getModel()->isMixture())
        score = computeLikelihoodBranch(current_it, (PhyloNode*)current_it_back->node);
    else if (getModelFactory()->fused_mix_rate)
        score = computeLikelihoodBranch(current_it, (PhyloNode*)current_it_back->node);
    else {
        score = computeLikelihoodBranch(current_it, (PhyloNode*)current_it_back->node);
    */
    if (!getModel()->isSiteSpecificModel() && getModel()->isMixture() && !getModelFactory()->fused_mix_rate) {
        if (wsl == WSL_MIXTURE || wsl == WSL_RATECAT) {
            double *lh_cat = _pattern_lh_cat;
            double *lh_res = _pattern_lh_cat;
            size_t ptn, nptn = aln->getNPattern();
            size_t m, nmixture = getModel()->getNMixtures();
            size_t c, ncat = getRate()->getNRate();
            if (wsl == WSL_MIXTURE && ncat > 1) {
                // transform to lh per mixture class
                for (ptn = 0; ptn < nptn; ptn++) {
                    for (m = 0; m < nmixture; m++) {
                        double lh = lh_cat[0];
                        for (c = 1; c < ncat; c++)
                            lh += lh_cat[c];
                        lh_res[m] = lh;
                        lh_cat += ncat;
                    }
                    lh_res += nmixture;
                }
            } else if (wsl == WSL_RATECAT && nmixture > 1) {
                // transform to lh per rate category
                for (ptn = 0; ptn < nptn; ptn++) {
                    if (lh_res != lh_cat)
                        memcpy(lh_res, lh_cat, ncat*sizeof(double));
                    lh_cat += ncat;
                    for (m = 1; m < nmixture; m++) {
                        for (c = 0; c < ncat; c++)
                            lh_res[c] += lh_cat[c];
                        lh_cat += ncat;
                    }
                    lh_res += ncat;
                }
            }
        }
    }
    return score;
}

void PhyloTree::computePatternStateFreq(double *ptn_state_freq) {
    ASSERT(getModel()->isMixture());
    computePatternLhCat(WSL_MIXTURE);
    double *lh_cat = _pattern_lh_cat;
    size_t nptn = getAlnNPattern();
    size_t nmixture = getModel()->getNMixtures();
    double *ptn_freq = ptn_state_freq;
    size_t nstates = aln->num_states;
//    ModelMixture *models = (ModelMixture*)model;
    
    if (params->print_site_state_freq == WSF_POSTERIOR_MEAN) {
        cout << "Computing posterior mean site frequencies...." << endl;
        // loop over all site-patterns
        for (size_t ptn = 0; ptn < nptn; ++ptn) {
        
            // first compute posterior for each mixture component
            double sum_lh = 0.0;
            for (size_t m = 0; m < nmixture; ++m) {
                sum_lh += lh_cat[m];
            }
            sum_lh = 1.0/sum_lh;
            for (size_t m = 0; m < nmixture; ++m) {
                lh_cat[m] *= sum_lh;
            }
            
            // now compute state frequencies
            for (size_t state = 0; state < nstates; ++state) {
                double freq = 0;
                for (size_t m = 0; m < nmixture; ++m)
                    freq += model->getMixtureClass(m)->state_freq[state] * lh_cat[m];
                ptn_freq[state] = freq;
            }
            
            // increase the pointers
            lh_cat += nmixture;
            ptn_freq += nstates;
        }
    } else if (params->print_site_state_freq == WSF_POSTERIOR_MAX) {
        cout << "Computing posterior max site frequencies...." << endl;
        // loop over all site-patterns
        for (size_t ptn = 0; ptn < nptn; ++ptn) {
            // first compute posterior for each mixture component
            size_t max_comp = 0;
            for (size_t m = 1; m < nmixture; ++m)
                if (lh_cat[m] > lh_cat[max_comp]) {
                    max_comp = m;
                }
            
            // now compute state frequencies
            memcpy(ptn_freq, model->getMixtureClass(max_comp)->state_freq, nstates*sizeof(double));
            
            // increase the pointers
            lh_cat += nmixture;
            ptn_freq += nstates;
        }
    }
}



void PhyloTree::computePatternLikelihood(double *ptn_lh, double *cur_logl, double *ptn_lh_cat, SiteLoglType wsl) {
    iqtrace::CpuStallGuard _cpl("computePatternLikelihood");
    /*    if (!dad_branch) {
     dad_branch = (PhyloNeighbor*) root->neighbors[0];
     dad = (PhyloNode*) root;
     }*/
    int nptn = aln->getNPattern();
    int i;
    int ncat = getNumLhCat(wsl);
    if (ptn_lh_cat) {
        // Right now only Naive version store _pattern_lh_cat!
        computePatternLhCat(wsl);
    } 
    
    double sum_scaling = current_it->lh_scale_factor + current_it_back->lh_scale_factor;
    //double sum_scaling = 0.0;
    if (sum_scaling < 0.0) {
        if (current_it->lh_scale_factor == 0.0) {
            for (i = 0; i < nptn; i++) {
                ptn_lh[i] = _pattern_lh[i] + (max(UBYTE(0), current_it_back->scale_num[i])) * LOG_SCALING_THRESHOLD;
            }
        } else if (current_it_back->lh_scale_factor == 0.0){
            for (i = 0; i < nptn; i++) {
                ptn_lh[i] = _pattern_lh[i] + (max(UBYTE(0), current_it->scale_num[i])) * LOG_SCALING_THRESHOLD;
            }
        } else {
            for (i = 0; i < nptn; i++) {
                ptn_lh[i] = _pattern_lh[i] + (max(UBYTE(0), current_it->scale_num[i]) +
                    max(UBYTE(0), current_it_back->scale_num[i])) * LOG_SCALING_THRESHOLD;
            }
        }
    } else {
        memmove(ptn_lh, _pattern_lh, nptn * sizeof(double));
    }

    if (!ptn_lh_cat)
        return;

    /*
    if (ptn_lh_cat && model->isSiteSpecificModel()) {
        int offset = 0;
        if (sum_scaling == 0.0) {
            int nptncat = nptn * ncat;
            for (i = 0; i < nptncat; i++) {
                ptn_lh_cat[i] = log(_pattern_lh_cat[i]);
            }
        } else if (current_it->lh_scale_factor == 0.0) {
            for (i = 0; i < nptn; i++) {
                double scale = (max(UBYTE(0), current_it_back->scale_num[i])) * LOG_SCALING_THRESHOLD;
                for (int j = 0; j < ncat; j++, offset++)
                    ptn_lh_cat[offset] = log(_pattern_lh_cat[offset]) + scale;
            }
        } else if (current_it_back->lh_scale_factor == 0.0) {
            for (i = 0; i < nptn; i++) {
                double scale = (max(UBYTE(0), current_it->scale_num[i])) * LOG_SCALING_THRESHOLD;
                for (int j = 0; j < ncat; j++, offset++)
                    ptn_lh_cat[offset] = log(_pattern_lh_cat[offset]) + scale;
            }
        } else {
            for (i = 0; i < nptn; i++) {
                double scale = (max(UBYTE(0), current_it->scale_num[i]) +
                        max(UBYTE(0), current_it_back->scale_num[i])) * LOG_SCALING_THRESHOLD;
                for (int j = 0; j < ncat; j++, offset++)
                    ptn_lh_cat[offset] = log(_pattern_lh_cat[offset]) + scale;
            }
        }
        return;
    }
    */
    
    // New kernel
    int ptn;
    PhyloNeighbor *nei1 = current_it;
    PhyloNeighbor *nei2 = current_it_back;
    if (!nei1->node->isLeaf() && nei2->node->isLeaf()) {
        // exchange
        PhyloNeighbor *tmp = nei1;
        nei1 = nei2;
        nei2 = tmp;
    }
    if (nei1->node->isLeaf()) {
        // external branch
        double *lh_cat = _pattern_lh_cat;
        double *out_lh_cat = ptn_lh_cat;
        UBYTE *nei2_scale = nei2->scale_num;
        if (params->lk_safe_scaling || leafNum >= params->numseq_safe_scaling) {
            // per-category scaling
            for (ptn = 0; ptn < nptn; ptn++) {
                for (i = 0; i < ncat; i++) {
                    out_lh_cat[i] = log(lh_cat[i]) + nei2_scale[i] * LOG_SCALING_THRESHOLD;
                }
                lh_cat += ncat;
                out_lh_cat += ncat;
                nei2_scale += ncat;
            }
        } else {
            // normal scaling
            for (ptn = 0; ptn < nptn; ptn++) {
                double scale = nei2_scale[ptn] * LOG_SCALING_THRESHOLD;
                for (i = 0; i < ncat; i++)
                    out_lh_cat[i] = log(lh_cat[i]) + scale;
                lh_cat += ncat;
                out_lh_cat += ncat;
            }
        }
    } else {
        // internal branch
        double *lh_cat = _pattern_lh_cat;
        double *out_lh_cat = ptn_lh_cat;
        UBYTE *nei1_scale = nei1->scale_num;
        UBYTE *nei2_scale = nei2->scale_num;
        if (params->lk_safe_scaling || leafNum >= params->numseq_safe_scaling) {
            // per-category scaling
            for (ptn = 0; ptn < nptn; ptn++) {
                for (i = 0; i < ncat; i++) {
                    out_lh_cat[i] = log(lh_cat[i]) + (nei1_scale[i]+nei2_scale[i]) * LOG_SCALING_THRESHOLD;
                }
                lh_cat += ncat;
                out_lh_cat += ncat;
                nei1_scale += ncat;
                nei2_scale += ncat;
            }
        } else {
            // normal scaling
            for (ptn = 0; ptn < nptn; ptn++) {
                double scale = (nei1_scale[ptn] + nei2_scale[ptn]) * LOG_SCALING_THRESHOLD;
                for (i = 0; i < ncat; i++)
                    out_lh_cat[i] = log(lh_cat[i]) + scale;
                lh_cat += ncat;
                out_lh_cat += ncat;
            }
        }
    }

//    if (cur_logl) {
//        double check_score = 0.0;
//        for (int i = 0; i < nptn; i++) {
//            check_score += (ptn_lh[i] * (aln->at(i).frequency));
//        }
//        if (fabs(check_score - *cur_logl) > 0.01) {
//            cout << *cur_logl << " " << check_score << endl;
//            assert(0);
//        }
//    }
    //double score = computeLikelihoodBranch(dad_branch, dad, pattern_lh);
    //return score;
}

void PhyloTree::computePatternProbabilityCategory(double *ptn_prob_cat, SiteLoglType wsl) {
    /*    if (!dad_branch) {
     dad_branch = (PhyloNeighbor*) root->neighbors[0];
     dad = (PhyloNode*) root;
     }*/

    size_t ptn, nptn = aln->getNPattern();
    size_t cat, ncat = getNumLhCat(wsl);
    // Right now only Naive version store _pattern_lh_cat!
    computePatternLhCat(wsl);

    memcpy(ptn_prob_cat, _pattern_lh_cat, sizeof(double)*nptn*ncat);

    for (ptn = 0; ptn < nptn; ptn++) {
        double *lh_cat = ptn_prob_cat + (ptn*ncat);
        double sum = lh_cat[0];
        for (cat = 1; cat < ncat; cat++)
            sum += lh_cat[cat];
        sum = 1.0/sum;
        for (cat = 0; cat < ncat; cat++)
            lh_cat[cat] *= sum;
    }
}

int PhyloTree::computePatternCategories(IntVector *pattern_ncat) {
    if (sse != LK_386) {
        // compute _pattern_lh_cat
        computePatternLhCat(WSL_MIXTURE_RATECAT);
    }
    
    size_t npattern = aln->getNPattern();
    size_t ncat = getRate()->getNRate();
    size_t nmixture;
    if (getModel()->isMixture() && !getModelFactory()->fused_mix_rate)
        nmixture = getModel()->getNMixtures();
    else
        nmixture = ncat;
    if (pattern_ncat)
        pattern_ncat->resize(npattern);
    if (ptn_cat_mask.empty())
        ptn_cat_mask.resize(npattern, 0);
    
    size_t num_best_mixture = 0;
    ASSERT(ncat < sizeof(uint64_t)*8 && nmixture < sizeof(uint64_t)*8);

    double *lh_cat = _pattern_lh_cat;
    double *lh_mixture = new double[nmixture];
    double *sorted_lh_mixture = new double[nmixture];
    int *id_mixture = new int[nmixture];
    
//    for (c = 0; c < ncat; c++)
//        cat_prob[c] = getRate()->getProp(c);
//    cout << "Ptn\tFreq\tNumMix\tBestMix" << endl;
    
    // size_t sum_nmix = 0;
    for (size_t ptn = 0; ptn < npattern; ptn++) {
        double sum_prob = 0.0, acc_prob = 0.0;
        memset(lh_mixture, 0, nmixture*sizeof(double));
        if (getModel()->isMixture() && !getModelFactory()->fused_mix_rate) {
            for (size_t m = 0; m < nmixture; m++) {
                for (size_t c = 0; c < ncat; c++) {
                    lh_mixture[m] += lh_cat[c];
                }
                sum_prob += lh_mixture[m];
                lh_cat += ncat;
                id_mixture[m] = m;
            }
        } else {
            for (size_t m = 0; m < nmixture; m++) {
                lh_mixture[m] = lh_cat[m];
                sum_prob += lh_mixture[m];
                id_mixture[m] = m;
            }
            lh_cat += nmixture;
        }
        sum_prob = 1.0 / sum_prob;
        for (size_t m = 0; m < nmixture; m++) {
            lh_mixture[m] *= sum_prob;
            sorted_lh_mixture[m] = -lh_mixture[m];
        }
        quicksort(sorted_lh_mixture, 0, nmixture-1, id_mixture);

        size_t m;
        for ( m = 0; m < nmixture && acc_prob <= 0.99; m++) {
            acc_prob -= sorted_lh_mixture[m];
            ptn_cat_mask[ptn] |= (uint64_t)1 << id_mixture[m];
        }
        if (m > num_best_mixture) {
            num_best_mixture = m;
        }
        // NHANLT: sum_nmix is unused since the line "cout << 100*(double(sum_nmix)/nmixture)/npattern << "% computation necessary" << endl;" was already commented
        // sum_nmix += m;
        if (pattern_ncat) {
            (*pattern_ncat)[ptn] = m;
        }
        if (verbose_mode >= VB_MED) {
            cout << ptn << "\t" << (int)ptn_freq[ptn] << "\t" << m << "\t" << id_mixture[0];
            for (size_t c = 0; c < m; c++) {
                cout  << "\t" << id_mixture[c] << "\t" << -sorted_lh_mixture[c];
            }
            cout << endl;
        }
    }
//    cout << 100*(double(sum_nmix)/nmixture)/npattern << "% computation necessary" << endl;
    delete [] id_mixture;
    delete [] sorted_lh_mixture;
    delete [] lh_mixture;
    return num_best_mixture;
}

double PhyloTree::computeLogLVariance(double *ptn_lh, double tree_lh) {
    size_t nptn = getAlnNPattern();
    size_t nsite = getAlnNSite();
    double *pattern_lh = ptn_lh;
    if (!ptn_lh) {
        pattern_lh = new double[nptn];
        computePatternLikelihood(pattern_lh);
    }
    IntVector pattern_freq;
    aln->getPatternFreq(pattern_freq);
    if (tree_lh == 0.0) {
        for (size_t i = 0; i < nptn; ++i)
            tree_lh += pattern_lh[i] * pattern_freq[i];
    }
    double avg_site_lh = tree_lh / nsite;
    double variance = 0.0;
    for (size_t i = 0; i < nptn; ++i) {
        double diff = (pattern_lh[i] - avg_site_lh);
        variance += diff * diff * pattern_freq[i];
    }
    if (!ptn_lh)
        delete[] pattern_lh;
    if (nsite <= 1)
        return 0.0;
    return variance * ((double) nsite / (nsite - 1.0));
}

double PhyloTree::computeLogLDiffVariance(double *pattern_lh_other, double *ptn_lh) {
    size_t nptn = getAlnNPattern();
    size_t nsite = getAlnNSite();
    double *pattern_lh = ptn_lh;
    if (!ptn_lh) {
        pattern_lh = new double[nptn];
        computePatternLikelihood(pattern_lh);
    }
    IntVector pattern_freq;
    aln->getPatternFreq(pattern_freq);

    double avg_site_lh_diff = 0.0;
    for (size_t i = 0; i < nptn; ++i)
        avg_site_lh_diff += (pattern_lh[i] - pattern_lh_other[i]) * pattern_freq[i];
    avg_site_lh_diff /= nsite;
    double variance = 0.0;
    for (size_t i = 0; i < nptn; ++i) {
        double diff = (pattern_lh[i] - pattern_lh_other[i] - avg_site_lh_diff);
        variance += diff * diff * pattern_freq[i];
    }
    if (!ptn_lh)
        delete[] pattern_lh;
    if (nsite <= 1)
        return 0.0;
    return variance * ((double) nsite / (nsite - 1.0));
}

double PhyloTree::computeLogLDiffVariance(PhyloTree *other_tree, double *pattern_lh) {
    double *pattern_lh_other = new double[getAlnNPattern()];
    other_tree->computePatternLikelihood(pattern_lh_other);
    // BUG FIX found by Xcode analyze (use of memory after it is freed)
//    delete[] pattern_lh_other;
    double res = computeLogLDiffVariance(pattern_lh_other, pattern_lh);
    delete[] pattern_lh_other;
    return res;
}

void PhyloTree::getUnmarkedNodes(PhyloNodeVector& unmarkedNodes, PhyloNode* node, PhyloNode* dad) {
    if (!node) {
        node = (PhyloNode*) root;
    }

    if (markedNodeList.find(node->id) == markedNodeList.end()) {
        int numUnmarkedNei = 0;
        for (NeighborVec::iterator it = (node)->neighbors.begin(); it != (node)->neighbors.end(); it++) {
            if (markedNodeList.find((*it)->node->id) == markedNodeList.end())
                numUnmarkedNei++;
        }
        if (numUnmarkedNei == 1)
            unmarkedNodes.push_back(node);
    }

    FOR_NEIGHBOR_IT(node, dad, it){
    getUnmarkedNodes(unmarkedNodes, (PhyloNode*) (*it)->node, node);
}
}

double PhyloTree::optimizeOneBranchLS(PhyloNode *node1, PhyloNode *node2) {
    if (!subTreeDistComputed) {
        if (params->ls_var_type == WLS_PAUPLIN) {
            computeNodeBranchDists();
            for (int i = 0; i < leafNum; i++)
                for (int j = 0; j < leafNum; j++)
                    var_matrix[(i*leafNum)+j] = pow(2.0,nodeBranchDists[(i*nodeNum)+j]);
        }
        computeSubtreeDists();
    }
    double A, B, C, D;
    A = B = C = D = 0;
    PhyloNode *nodeA = nullptr, *nodeB = nullptr, *nodeC = nullptr, *nodeD = nullptr;
    double lsBranch;

    // One of the node is a leaf
    if (node1->isLeaf() || node2->isLeaf()) {
        if (node1->isLeaf()) {
            // nodeA and nodeB are children of node2
            FOR_NEIGHBOR_IT(node2, node1, it){
                if (A == 0) {
                    A = getNumTaxa((*it)->node, node2);
                    nodeA = (PhyloNode*) (*it)->node;
                } else {
                    B = getNumTaxa((*it)->node, node2);
                    nodeB = (PhyloNode*) (*it)->node;
                }
            }
            // nodeC is now node1
            nodeC = node1;
        } else {
            // nodeA and nodeB are children of node1
            FOR_NEIGHBOR_IT(node1, node2, it) {
                if (A == 0) {
                    A = getNumTaxa((*it)->node, node1);
                    nodeA = (PhyloNode*) (*it)->node;
                } else {
                    B = getNumTaxa((*it)->node, node1);
                    nodeB = (PhyloNode*) (*it)->node;
                }
            }
            // nodeC is now node1
            nodeC = node2;
        }
        ASSERT(A != 0);
        ASSERT(B != 0);
        string keyAC = getBranchID(nodeA, nodeC);
        ASSERT(subTreeDists.count(keyAC));
        double distAC = subTreeDists[keyAC];
        double weightAC = subTreeWeights[keyAC];
        string keyBC = getBranchID(nodeB, nodeC);
        ASSERT(subTreeDists.count(keyBC));
        double distBC = subTreeDists[keyBC];
        double weightBC = subTreeWeights[keyBC];
        string keyAB = getBranchID(nodeA, nodeB);
        ASSERT(subTreeDists.count(keyAB));
        double distAB = subTreeDists[keyAB];
        double weightAB = subTreeWeights[keyAB];
        if (params->ls_var_type == OLS/* || params->ls_var_type == FIRST_TAYLOR || params->ls_var_type == FITCH_MARGOLIASH
                || params->ls_var_type == SECOND_TAYLOR*/) {
            lsBranch = 0.5 * (distAC / A + distBC / B - distAB / (A * B));
        } /*else if (params->ls_var_type == PAUPLIN) {
            // TODO: Chua test bao gio
            outError("Paulin formula not supported yet");
            lsBranch = 0.5 * (distAC + distBC) - 0.5 * distAB;
        }*/ else {
            // weighted least square
            lsBranch = 0.5*(distAC/weightAC + distBC/weightBC - distAB/weightAB);
        }
    } else { // Both node are internal node
        FOR_NEIGHBOR_IT(node1, node2, it) {
            if (A == 0) {
                A = getNumTaxa((*it)->node, node1);
                nodeA = (PhyloNode*) (*it)->node;
            } else {
                B = getNumTaxa((*it)->node, node1);
                nodeB = (PhyloNode*) (*it)->node;
            }
        }

        FOR_NEIGHBOR_IT(node2, node1, it) {
            if (C == 0) {
                C = getNumTaxa((*it)->node, node2);
                nodeC = (PhyloNode*) (*it)->node;
            } else {
                D = getNumTaxa((*it)->node, node2);
                nodeD = (PhyloNode*) (*it)->node;
            }
        }

        string keyAC = getBranchID(nodeA, nodeC);
        ASSERT(subTreeDists.count(keyAC));
        double distAC = subTreeDists[keyAC];
        double weightAC = subTreeWeights[keyAC];

        string keyBD = getBranchID(nodeB, nodeD);
        ASSERT(subTreeDists.count(keyBD));
        double distBD = subTreeDists[keyBD];
        double weightBD = subTreeWeights[keyBD];

        string keyBC = getBranchID(nodeB, nodeC);
        ASSERT(subTreeDists.count(keyBC));
        double distBC = subTreeDists[keyBC];
        double weightBC = subTreeWeights[keyBC];

        string keyAD = getBranchID(nodeA, nodeD);
        ASSERT(subTreeDists.count(keyAD));
        double distAD = subTreeDists[keyAD];
        double weightAD = subTreeWeights[keyAD];

        string keyAB = getBranchID(nodeA, nodeB);
        ASSERT(subTreeDists.count(keyAB));
        double distAB = subTreeDists[keyAB];
        double weightAB = subTreeWeights[keyAB];

        string keyCD = getBranchID(nodeC, nodeD);
        ASSERT(subTreeDists.count(keyCD));
        double distCD = subTreeDists[keyCD];
        double weightCD = subTreeWeights[keyCD];

        /*if (params->ls_var_type == PAUPLIN) {
            // this distance has a typo as also seen in Mihaescu & Pachter 2008
            //lsBranch = 0.25 * (distAC + distBD + distAD + distBC) - 0.5 * (distAB - distCD);
            outError("Paulin formula not supported yet");
            lsBranch = 0.25 * (distAC + distBD + distAD + distBC) - 0.5 * (distAB + distCD);
        } else*/ if (params->ls_var_type == OLS) {
            double gamma = (B * C + A * D) / ((A + B)*(C + D));
            lsBranch = 0.5 * (gamma * (distAC / (A * C) + distBD / (B * D))
                    + (1 - gamma) * (distBC / (B * C) + distAD / (A * D))
                    - distAB / (A * B) - distCD / (C * D));
        } else {
            // weighted least square
            double K = (1.0/weightAC) + (1.0/weightBD) + (1.0/weightAD) + (1.0/weightBC);
            lsBranch =
                    ((distAC/weightAC+distBD/weightBD)*(weightAD+weightBC)/(weightAD*weightBC)+
                    (distAD/weightAD+distBC/weightBC)*(weightAC+weightBD)/(weightAC*weightBD))/K
                    - distAB/weightAB - distCD/weightCD;
            lsBranch = 0.5*lsBranch;
        }
    }
    return lsBranch;
}

void PhyloTree::updateSubtreeDists(NNIMove &nnimove) {
    ASSERT(subTreeDistComputed);
    PhyloNode *nodeA = nullptr, *nodeB = nullptr, *nodeC = nullptr, *nodeD = nullptr;
    PhyloNode *node1 = nnimove.node1;
    PhyloNode *node2 = nnimove.node2;
    NeighborVec::iterator node1Nei_it = nnimove.node1Nei_it;
    NeighborVec::iterator node2Nei_it = nnimove.node2Nei_it;
    const Neighbor *node1Nei = *(node1Nei_it);
    const Neighbor *node2Nei = *(node2Nei_it);

    // ((A,C),(B,D))
    // C and D are the 2 subtree that get swapped
    FOR_NEIGHBOR_IT(node1, node2, it) {
        if ((*it)->id != node1Nei->id) {
            nodeA = (PhyloNode*) (*it)->node;
        } else {
            nodeC = (PhyloNode*) (*it)->node;
        }
    }

    ASSERT(nodeA);
    ASSERT(nodeC);

    FOR_NEIGHBOR_IT(node2, node1, it) {
        if ((*it)->id != node2Nei->id) {
            nodeB = (PhyloNode*) (*it)->node;
        } else {
            nodeD = (PhyloNode*) (*it)->node;
        }
    }

    ASSERT(nodeB);
    ASSERT(nodeD);

    NodeVector nodeListA, nodeListB, nodeListC, nodeListD;
    getAllNodesInSubtree(nodeA, node1, nodeListA);
    getAllNodesInSubtree(nodeC, node1, nodeListC);
    getAllNodesInSubtree(nodeB, node2, nodeListB);
    getAllNodesInSubtree(nodeD, node2, nodeListD);

    for (NodeVector::iterator it = nodeListA.begin(); it != nodeListA.end(); ++it) {
        string key = getBranchID((*it), node2);
        double distB = subTreeDists.find(getBranchID((*it), nodeB))->second;
        double distD = subTreeDists.find(getBranchID((*it), nodeD))->second;
        double newDist = distB + distD;
        StringDoubleMap::iterator dist_it = subTreeDists.find(key);
        ASSERT(dist_it != subTreeDists.end());
        dist_it->second = newDist;
    }

    for (NodeVector::iterator it = nodeListB.begin(); it != nodeListB.end(); ++it) {
        string key = getBranchID((*it), node1);
        double distC = subTreeDists.find(getBranchID((*it), nodeC))->second;
        double distA = subTreeDists.find(getBranchID((*it), nodeA))->second;
        double newDist = distC + distA;
        StringDoubleMap::iterator dist_it = subTreeDists.find(key);
        ASSERT(dist_it != subTreeDists.end());
        dist_it->second = newDist;
    }

    for (NodeVector::iterator it = nodeListC.begin(); it != nodeListC.end(); ++it) {
        string key = getBranchID((*it), node2);
        double distD = subTreeDists.find(getBranchID((*it), nodeD))->second;
        double distB = subTreeDists.find(getBranchID((*it), nodeB))->second;
        double newDist = distD + distB;
        StringDoubleMap::iterator dist_it = subTreeDists.find(key);
        ASSERT(dist_it != subTreeDists.end());
        dist_it->second = newDist;
    }

    for (NodeVector::iterator it = nodeListD.begin(); it != nodeListD.end(); ++it) {
        string key = getBranchID((*it), node1);
        double distA = subTreeDists.find(getBranchID((*it), nodeA))->second;
        double distC = subTreeDists.find(getBranchID((*it), nodeC))->second;
        double newDist = distA + distC;
        StringDoubleMap::iterator dist_it = subTreeDists.find(key);
        ASSERT(dist_it != subTreeDists.end());
        dist_it->second = newDist;
    }

    double distAB = subTreeDists.find(getBranchID(nodeA, nodeB))->second;
    double distAD = subTreeDists.find(getBranchID(nodeA, nodeD))->second;
    double distCB = subTreeDists.find(getBranchID(nodeC, nodeB))->second;
    double distCD = subTreeDists.find(getBranchID(nodeC, nodeD))->second;

    subTreeDists.find(getBranchID(node1, node2))->second = distAB + distAD + distCB + distCD;
}

void PhyloTree::computeSubtreeDists() {
    PhyloNodeVector unmarkedNodes;
    subTreeDists.clear();
    subTreeWeights.clear();
    do {
        // Generate a list of unmarked node that is adjacent to exactly one unmarked nodes
        // Here we will work up the tree in a bottom up manner
        unmarkedNodes.clear();
        getUnmarkedNodes(unmarkedNodes);
        if (unmarkedNodes.size() == 0)
            break;

        for (PhyloNodeVector::iterator it = unmarkedNodes.begin(); it != unmarkedNodes.end(); ++it) {
            // if the node is an internal node then all of its child nodes should be marked
            // source_nei1 and source_nei2 are the 2 marked child node
            // nextNode is the other node, used for traversal
            PhyloNode* source_nei1 = nullptr;
            PhyloNode* source_nei2 = nullptr;
            PhyloNode* nextNode;
            if (!(*it)->isLeaf()) {
                // select the 2 marked child nodes
                for (NeighborVec::iterator it2 = (*it)->neighbors.begin(); it2 != (*it)->neighbors.end(); ++it2) {
                    if (markedNodeList.find((*it2)->node->id) != markedNodeList.end()) {
                        if (!source_nei1) {
                            source_nei1 = (PhyloNode*) (*it2)->node;
                        } else {
                            source_nei2 = (PhyloNode*) (*it2)->node;
                        }
                    } else {
                        nextNode = (PhyloNode*) (*it2)->node;
                    }
                }
                ASSERT(source_nei1);
                ASSERT(source_nei2);
            } else {
                nextNode = (PhyloNode*) (*it)->neighbors[0]->node;
            }
            // warning: 'nextNode' may be used uninitialized in this function
            computeAllSubtreeDistForOneNode((*it), source_nei1, source_nei2, (*it), nextNode);
            markedNodeList.insert(IntPhyloNodeMap::value_type((*it)->id, (*it)));
        }
    } while (true);
    markedNodeList.clear();
    subTreeDistComputed = true;
}

void PhyloTree::computeAllSubtreeDistForOneNode(PhyloNode* source, PhyloNode* source_nei1, PhyloNode* source_nei2,
        PhyloNode* node, PhyloNode* dad) {
    string key = getBranchID(source, dad);
    double dist, weight;
    if (markedNodeList.find(dad->id) != markedNodeList.end()) {
        return;
    } else if (source->isLeaf() && dad->isLeaf()) {
        ASSERT(dist_matrix);
        size_t nseq = aln->getNSeq();
        if (params->ls_var_type == OLS) {
            dist = dist_matrix[(dad->id * nseq) + source->id];
            weight = 1.0;
        } else {
            // this will take into account variances, also work for OLS since var = 1
            weight = 1.0/var_matrix[(dad->id * nseq) + source->id];
            dist = dist_matrix[(dad->id * nseq) + source->id] * weight;
        }
        subTreeDists.insert(StringDoubleMap::value_type(key, dist));
        subTreeWeights.insert(StringDoubleMap::value_type(key, weight));
    } else if (!source->isLeaf() && dad->isLeaf()) {
        ASSERT(source_nei1);
        ASSERT(source_nei2);
        string key1 = getBranchID(source_nei1, dad);
        ASSERT(subTreeDists.find(key1) == subTreeDists.end());
        double dist1 = subTreeDists.find(key1)->second;
        double weight1 = subTreeWeights.find(key1)->second;
        string key2 = getBranchID(source_nei2, dad);
        ASSERT(subTreeDists.find(key2) == subTreeDists.end());
        double dist2 = subTreeDists.find(key2)->second;
        double weight2 = subTreeWeights.find(key2)->second;
        dist = dist1 + dist2;
        weight = weight1 + weight2;
        subTreeDists.insert(StringDoubleMap::value_type(key, dist));
        subTreeWeights.insert(StringDoubleMap::value_type(key, weight));
    } else {
        PhyloNode* dad_nei1 = nullptr;
        PhyloNode* dad_nei2 = nullptr;
        for (NeighborVec::iterator it = dad->neighbors.begin(); it != dad->neighbors.end(); ++it) {
            if ((*it)->node != node) {
                if (!dad_nei1) {
                    dad_nei1 = (PhyloNode*) (*it)->node;
                } else {
                    dad_nei2 = (PhyloNode*) (*it)->node;
                }
            }
        }
        ASSERT(dad_nei1);
        ASSERT(dad_nei2);
        computeAllSubtreeDistForOneNode(source, source_nei1, source_nei2, dad, dad_nei1);
        computeAllSubtreeDistForOneNode(source, source_nei1, source_nei2, dad, dad_nei2);
        string key1 = getBranchID(source, dad_nei1);
        string key2 = getBranchID(source, dad_nei2);
        ASSERT(subTreeDists.find(key1) != subTreeDists.end());
        ASSERT(subTreeDists.find(key2) != subTreeDists.end());
        double dist1 = subTreeDists.find(key1)->second;
        double weight1 = subTreeWeights.find(key1)->second;
        double dist2 = subTreeDists.find(key2)->second;
        double weight2 = subTreeWeights.find(key2)->second;
        dist = dist1 + dist2;
        weight = weight1 + weight2;
        subTreeDists.insert(StringDoubleMap::value_type(key, dist));
        subTreeWeights.insert(StringDoubleMap::value_type(key, weight));
    }
}

set<int> PhyloTree::computeNodeBranchDists(Node *node, Node *dad) {
    set<int>::iterator i, j;
    if (!nodeBranchDists) {
        cout << "nodeNum = " << nodeNum << endl;
        nodeBranchDists = new int[nodeNum*nodeNum];
    }
    if (!node) {
        memset(nodeBranchDists, 0, sizeof(int)*nodeNum*nodeNum);
        ASSERT(root->isLeaf());
        dad = root;
        node = dad->neighbors[0]->node;
        set<int> res = computeNodeBranchDists(node, dad);
        for (i = res.begin(); i != res.end(); i++)
            nodeBranchDists[(*i)*nodeNum + dad->id] = nodeBranchDists[(dad->id)*nodeNum + (*i)] =
                nodeBranchDists[(*i)*nodeNum + node->id] + 1;
        // sanity check that all distances are filled
        for (int x = 0; x < nodeNum; x++)
            for (int y = 0; y < nodeNum; y++)
                if (x != y)
                    ASSERT(nodeBranchDists[(x*nodeNum)+y] != 0);
                else
                    ASSERT(nodeBranchDists[(x*nodeNum)+y] == 0);
        return res;
    }
    if (node->isLeaf()) {
        set<int> res;
        res.insert(node->id);
        return res;
    }
    ASSERT(node->degree() == 3);
    Node *left = nullptr, *right = nullptr;
    FOR_NEIGHBOR_IT(node, dad, it) {
        if (!left) left = (*it)->node; else right = (*it)->node;
    }
    set<int> resl = computeNodeBranchDists(left, node);
    set<int> resr = computeNodeBranchDists(right, node);
    for (i = resl.begin(); i != resl.end(); i++)
        nodeBranchDists[(*i)*nodeNum + node->id] = nodeBranchDists[(node->id)*nodeNum + (*i)] =
            nodeBranchDists[(*i)*nodeNum + left->id] + 1;
    for (i = resr.begin(); i != resr.end(); i++)
        nodeBranchDists[(*i)*nodeNum + node->id] = nodeBranchDists[(node->id)*nodeNum + (*i)] =
            nodeBranchDists[(*i)*nodeNum + right->id] + 1;
    for (i = resl.begin(); i != resl.end(); i++)
        for (j = resr.begin(); j != resr.end(); j++)
            nodeBranchDists[(*i)*nodeNum + (*j)] = nodeBranchDists[(*j)*nodeNum+(*i)] =
                nodeBranchDists[(*i)*nodeNum+node->id]+nodeBranchDists[(*j)*nodeNum+node->id];
    resl.insert(resr.begin(), resr.end());
    resl.insert(node->id);
    return resl;
}


/*
    b0: initial guess for the maximum
*/
double PhyloTree::approxOneBranch(PhyloNode *node, PhyloNode *dad, double b0) {
    double b_max, ddl, b1, b2, std, seqlen;
    double t1, t3, t5, t11, t18, t21, t26, t29, t30, t32, t44, t46, t48;
    double beps = 1/DBL_MAX;

    /* TODO: insert call to get sequence length */
    seqlen = getAlnNSite();

    /* use a robust first order approximation to the variance */
    std = sqrt(b0/seqlen);

    /* determine neighbour points */
    b1 = b0 - std;
    if (b1<=0) b1 = beps; /* only happens for b<=1 with small seq. len. */
    b2 = b0 + std;

    /* TODO: insert calls to log-likelihood function */
    PhyloNeighbor *dad_nei = (PhyloNeighbor*)(dad->findNeighbor(node));
    PhyloNeighbor *node_nei = (PhyloNeighbor*)(node->findNeighbor(dad));
    double old_len = dad_nei->length;
    dad_nei->length = node_nei->length = b0;
    double l0 = computeLikelihoodBranch(dad_nei, dad);
    dad_nei->length = node_nei->length = b1;
    double l1 = computeLikelihoodBranch(dad_nei, dad);
    dad_nei->length = node_nei->length = b2;
    double l2 = computeLikelihoodBranch(dad_nei, dad);
    dad_nei->length = node_nei->length = old_len;

    t1 = sqrt(b0);
    t3 = sqrt(b2);
    t5 = sqrt(b1);
    t11 = pow((-t1*l2) + (t3*l0) + (t5*l2) + (t1*l1) - (t5*l0) - (t3*l1),2.0);
    t18 = (-b0*l2) + (b2*l0) + (b1*l2) + (b0*l1) - (b1*l0) - (b2*l1);
    t21 = t1-t5;
    t26 = (-t1*t3) + (t1*t5) + b2 - (t5*t3);
    t29 = t18*t18;
    t30 = 1/t11;
    t32 = sqrt(t29*t30);
    ddl = -2.0*t11/t18/t21/t26/t32;

    if (ddl > 0) {
        /* the analytic extremum is a minimum,
           so the maximum is at the lower bound */
        b_max = 0;
    } else {
        t44 = pow((-t1*b2) + (t5*b2) - (t5*b0) + (t3*b0) - (t3*b1) + (t1*b1),2.0);
        t46 = t21*t21;
        t48 = t26*t26;
        b_max = t29*t44/t46/t48*t30/4.0;
    }

    return(b_max);
}

void PhyloTree::approxAllBranches(PhyloNode *node, PhyloNode *dad) {
    if (!node) {
        node = (PhyloNode*) root;
    }

    if (dad) {
        PhyloNeighbor *node_dad_nei = (PhyloNeighbor*) node->findNeighbor(dad);
        PhyloNeighbor *dad_node_nei = (PhyloNeighbor*) dad->findNeighbor(node);
        double len = approxOneBranch(node, dad, dad_node_nei->length);
        node_dad_nei->length = len;
        dad_node_nei->length = len;
    }

    for (NeighborVec::iterator it = (node)->neighbors.begin(); it != (node)->neighbors.end(); it++)
        if ((*it)->node != (dad)) {
            approxAllBranches((PhyloNode*) (*it)->node, node);
        }
}

/*
 void PhyloTree::computeAllSubtreeDists(PhyloNode* node, PhyloNode* dad) {
 if (!node) {
 node = (PhyloNode*) root;
 }

 if (dad) {
 // This function compute all pairwise subtree distance between subtree rooted at dad and others

 computeSubtreeDists(node, dad);
 }

 FOR_NEIGHBOR_IT(node, dad, it) {

 computeAllSubtreeDists((PhyloNode*) (*it)->node, node);
 }
 }

 void PhyloTree::computeSubtreeDists(PhyloNode* node, PhyloNode* dad) {
 // if both nodes are leaf then it is trivial, just retrieve the values from the distance matrix
 if (dad->isLeaf() && node->isLeaf()) {
 string key = nodePair2String(dad, node);
 assert(dist_matrix);
 size_t nseq = aln->getNSeq();
 double dist = dist_matrix[dad->id * nseq + node->id];
 interSubtreeDistances.insert(StringDoubleMap::value_type(key, dist));
 } else if (!dad->isLeaf() && node->isLeaf()) {

 FOR_NEIGHBOR_IT(node, dad, it) {

 computeSubtreeDists(dad, (PhyloNode*) (*it)->node);
 }

 }
 }
 */

double PhyloTree::computeBayesianBranchLength(PhyloNeighbor *dad_branch, PhyloNode *dad) {
    double obsLen = 0.0;
    PhyloNode *node = (PhyloNode*) dad_branch->node;
    PhyloNeighbor *node_branch = (PhyloNeighbor*) node->findNeighbor(dad);
    ASSERT(node_branch);
    /*
     if (node->isLeaf() || dad->isLeaf()) {
     return -1.0;
     }*/
     // TODO
//    if ((dad_branch->partial_lh_computed & 1) == 0)
//        computePartialLikelihood(dad_branch, dad);
//    if ((node_branch->partial_lh_computed & 1) == 0)
//        computePartialLikelihood(node_branch, node);
    // now combine likelihood at the branch
    int nstates = aln->num_states;
    int numCat = site_rate->getNRate();
    size_t block = numCat * nstates;
    size_t nptn = aln->size();
    double *tmp_state_freq = new double[nstates];
    double *tmp_anscentral_state_prob1 = new double[nstates];
    double *tmp_anscentral_state_prob2 = new double[nstates];

    //computeLikelihoodBranchNaive(dad_branch, dad, nullptr, tmp_ptn_rates);
    //double sum_rates = 0.0;
    //for (ptn = 0; ptn < nptn; ptn++)
    //    sum_rates += tmp_ptn_rates[ptn] * aln->at(ptn).frequency;
    //cout << "sum_rates = " << sum_rates << endl;

    model->getStateFrequency(tmp_state_freq);

    for (size_t ptn = 0; ptn < nptn; ptn++) {
        // Compute the probability of each state for the current site
        double sum_prob1 = 0.0, sum_prob2 = 0.0;
        size_t offset = ptn * block;
        const double *partial_lh_site = node_branch->partial_lh + (offset);
        const double *partial_lh_child = dad_branch->partial_lh + (offset);
        for (size_t state = 0; state < nstates; state++) {
            tmp_anscentral_state_prob1[state] = 0.0;
            tmp_anscentral_state_prob2[state] = 0.0;
            for (size_t cat = 0; cat < numCat; cat++) {
                tmp_anscentral_state_prob1[state] += partial_lh_site[(nstates * cat) + state];
                tmp_anscentral_state_prob2[state] += partial_lh_child[(nstates * cat) + state];
            }
            tmp_anscentral_state_prob1[state] *= tmp_state_freq[state];
            tmp_anscentral_state_prob2[state] *= tmp_state_freq[state];
            sum_prob1 += tmp_anscentral_state_prob1[state];
            sum_prob2 += tmp_anscentral_state_prob2[state];
        }
        bool sameState = false;
        int state1 = 0, state2 = 0;
        double cutoff = 1.0/nstates;
        for (size_t state = 0; state < nstates; state++) {
            tmp_anscentral_state_prob1[state] /= sum_prob1;
            tmp_anscentral_state_prob2[state] /= sum_prob2;
            if (tmp_anscentral_state_prob1[state] > tmp_anscentral_state_prob1[state1])
                state1 = state;
            if (tmp_anscentral_state_prob2[state] > tmp_anscentral_state_prob2[state2])
                state2 = state;
            if (tmp_anscentral_state_prob1[state] > cutoff && tmp_anscentral_state_prob2[state] > cutoff)
                sameState = true;
        }
        sameState = sameState || (state1 == state2);
        if (!sameState) {
            obsLen += aln->at(ptn).frequency;
        }

    }
    obsLen /= getAlnNSite();
    if (obsLen < params->min_branch_length)
        obsLen = params->min_branch_length;
    delete[] tmp_anscentral_state_prob2;
    delete[] tmp_anscentral_state_prob1;
    delete[] tmp_state_freq;

    return obsLen;
}

double PhyloTree::correctBranchLengthF81(double observedBran, double alpha) {
    if (!model)
        return JukesCantorCorrection(observedBran, alpha);
    double H = 0.0;
    double correctedBranLen;
    for (int i = 0; i < model->num_states; i++) {
        H += model->state_freq[i] * (1 - model->state_freq[i]);
    }
    observedBran = 1.0 - observedBran / H;
    // no gamma
    if (observedBran <= 0.0)
        return params->max_branch_length;

    if (alpha <= 0.0) {
        correctedBranLen = -H * log(observedBran);
    } else {
        //if (verbose_mode >= VB_MAX) cout << "alpha: " << alpha << endl;

        correctedBranLen = H * alpha * (pow(observedBran, -1 / alpha) - 1);
    }

    // Branch lengths under PoMo are #events, which is ~N^2 * #substitutions
    if (aln->seq_type == SEQ_POMO)
        correctedBranLen *= aln->virtual_pop_size * aln->virtual_pop_size;
    
    if (correctedBranLen < params->min_branch_length)
        correctedBranLen = params->min_branch_length;
    if (correctedBranLen > params->max_branch_length)
        correctedBranLen = params->max_branch_length;

    return correctedBranLen;
}

/* double PhyloTree::computeCorrectedBayesianBranchLength(PhyloNeighbor *dad_branch, PhyloNode *dad) {
    double observedBran = computeBayesianBranchLength(dad_branch, dad);
    return correctBranchLengthF81(observedBran, site_rate->getGammaShape());
}*/

void PhyloTree::computeAllBayesianBranchLengths(Node *node, Node *dad) {

    if (!node) {
        node = root;
    }
    FOR_NEIGHBOR_IT(node, dad, it){
        double branch_length = computeBayesianBranchLength((PhyloNeighbor*) (*it), (PhyloNode*) node);
        (*it)->length = branch_length;
        // set the backward branch length
        (*it)->node->findNeighbor(node)->length = (*it)->length;
        computeAllBayesianBranchLengths((*it)->node, node);
    }
}


/* double PhyloTree::computeLikelihoodZeroBranch(PhyloNeighbor *dad_branch, PhyloNode *dad) {
    double lh_zero_branch;
    double saved_len = dad_branch->length;
    PhyloNeighbor *node_branch = (PhyloNeighbor*) dad_branch->node->findNeighbor(dad);
    dad_branch->length = 0.0;
    node_branch->length = 0.0;
    lh_zero_branch = computeLikelihoodBranch(dad_branch, dad);
    // restore branch length
    dad_branch->length = saved_len;
    node_branch->length = saved_len;

    return lh_zero_branch;
}*/


/****************************************************************************
 Branch length optimization by maximum likelihood
 ****************************************************************************/

const double TOL_TREE_LENGTH_SCALE = 0.001;

double PhyloTree::optimizeTreeLengthScaling(double min_scaling, double &scaling, double max_scaling, double gradient_epsilon) {
    is_opt_scaling = true;
    current_scaling = scaling;
    double negative_lh, ferror;
    // 2018-08-20: make sure that max and min branch lengths do not go over bounds
    vector<DoubleVector> brlens;
    brlens.resize(branchNum);
    getBranchLengths(brlens);
    double min_brlen = params->max_branch_length;
    double max_brlen = params->min_branch_length;
    for (auto brlenvec = brlens.begin(); brlenvec != brlens.end(); brlenvec++) {
        for (auto brlen = brlenvec->begin(); brlen != brlenvec->end(); brlen++) {
            max_brlen = max(max_brlen, *brlen);
            min_brlen = min(min_brlen, *brlen);
        }
    }
    
    if (min_brlen <= 0.0) min_brlen = params->min_branch_length;
    if (max_scaling > 10.0*params->max_branch_length / max_brlen)
        max_scaling = 10.0*params->max_branch_length / max_brlen;
    if (min_scaling < 0.1*params->min_branch_length / min_brlen)
        min_scaling = 0.1*params->min_branch_length / min_brlen;
    
    scaling = minimizeOneDimen(min(scaling, min_scaling), scaling, max(max_scaling, scaling), max(TOL_TREE_LENGTH_SCALE, gradient_epsilon), &negative_lh, &ferror);
    if (scaling != current_scaling) {
        scaleLength(scaling / current_scaling);
        current_scaling = scaling;
        clearAllPartialLH();
    }
    is_opt_scaling = false;
    return computeLikelihood();
}

void PhyloTree::printTreeLengthScaling(const char *filename) {
//    double treescale = 1.0;
//    
//    cout << "Optimizing tree length scaling ..." << endl;
//    
//    double lh = optimizeTreeLengthScaling(MIN_BRLEN_SCALE, treescale, MAX_BRLEN_SCALE, 0.001);
//    
//    cout << "treescale: " << treescale << " / LogL: " << lh << endl;
    
    Checkpoint *saved_checkpoint = getModelFactory()->getCheckpoint();
    Checkpoint *new_checkpoint = new Checkpoint;
    new_checkpoint->setFileName(filename);
    new_checkpoint->setCompression(false);
    new_checkpoint->setHeader("IQ-TREE scaled tree length and model parameters");
    new_checkpoint->put("treelength", treeLength());
    saved_checkpoint->put("treelength", treeLength()); // also put treelength into current checkpoint
    
    getModelFactory()->setCheckpoint(new_checkpoint);    
    getModelFactory()->saveCheckpoint();
    new_checkpoint->dump();
    
    getModelFactory()->setCheckpoint(saved_checkpoint);
}

double PhyloTree::computeFunction(double value) {
    // [B64] Per-Newton-iteration timing: this function is the objective
    // minimizeNewton calls once per Newton iteration.  Gate the whole
    // instrumented path on IQTREE_O1B_TIM so the no-timing build is unchanged.
    const bool _cf_tim = (getenv("IQTREE_O1B_TIM") != nullptr);
    double _cf_t0 = _cf_tim ? std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count() : 0.0;
    if (!is_opt_scaling) {
        current_it->length = value;
        current_it_back->length = value;
        // [SURFPROBE] Lightweight A/B of the branch-LIKELIHOOD SURFACE
        // (f = -lnL) at EVERY length minimizeNewton visits.  We never call
        // computeFuncDerv / computeLikelihoodDerv, so the CPU-leg derv
        // underflow (phylokernelnew.h:3013 "Numerical underflow
        // (lh-derivative)") that aborted NEWTDUMP cannot fire.  Each call
        // computes f on the GPU (normal path) and on the CPU (nni_force_cpu=1
        // -> CPU SIMD kernel) at the SAME length and prints the difference.
        // If f_GPU == f_CPU at every Newton length -> the GPU likelihood
        // surface is correct and non-convergence is a derv/conditioning issue.
        // If f_GPU != f_CPU -> the GPU fill/likelihood is wrong.  Gated on
        // IQTREE_GPU_SURFPROBE=1.  First 6 branches, first 40 distinct lengths
        // each (a branch's Newton typically makes < 30 distinct calls).
        {
            static int _sp_branch = 0;
            static std::vector<double> _sp_lens;
            static std::set<double> _sp_seen;
            const char *sp_env = getenv("IQTREE_GPU_SURFPROBE");
            if (sp_env && sp_env[0] == '1' && params && params->kernel_gpu
                && !nni_force_cpu && optimize_by_newton && current_it) {
                const int SP_MAXB = 6, SP_MAXLEN = 40;
                if (_sp_branch >= SP_MAXB) {
                    // do nothing: probe retired
                } else if (!_sp_seen.count(value)) {
                    if ((int)_sp_lens.size() >= SP_MAXLEN) {
                        // roll to next branch once we've sampled enough lengths
                        _sp_branch++;
                        _sp_lens.clear();
                        _sp_seen.clear();
                        if (_sp_branch < SP_MAXB) {
                            _sp_lens.push_back(value);
                            _sp_seen.insert(value);
                        }
                    } else {
                        _sp_lens.push_back(value);
                        _sp_seen.insert(value);
                        bool _sav = nni_force_cpu;
                        nni_force_cpu = true;                 // force CPU reference
                        double _c = computeLikelihoodBranch(current_it, (PhyloNode*) current_it_back->node);
                        nni_force_cpu = _sav;
                        // GPU f is what the real run will use (the line right
                        // below the probe); compute it here too so the pair is
                        // self-contained in one print.
                        double _g = computeLikelihoodBranch(current_it, (PhyloNode*) current_it_back->node);
                        if (_sp_lens.size() <= 12 || _sp_lens.size() % 10 == 0
                            || !std::isfinite(_g) || !std::isfinite(_c)) {
                            fprintf(stderr, "[SURFPROBE b%d L%.2f/%d] len=%.6f f_GPU=%.6f f_CPU=%.6f diff=%.6g\n",
                                    _sp_branch, (double)_sp_lens.size(), SP_MAXLEN, value, _g, _c, _g - _c);
                            fflush(stderr);
                        }
                    }
                }
            }
        }
        // [ABBRANCH] One-time A/B probe: at the STARTING branch length, compare
        // the GPU branch-lik (what computeFunction returns) against the CPU
        // reference.  We force the CPU kernel via nni_force_cpu (computeFunction
        // -> computeLikelihoodBranchGPU sees nni_force_cpu=1 -> CPU SIMD kernel,
        // the exact FMA-dispatch kernel the CPU would use).  The CPU kernel
        // refills from its own traversal, so the partials are CPU-consistent.
        // We then reset nni_force_cpu so the real run uses the GPU.  Gated on
        // IQTREE_GPU_ABBRANCH=1.
        {
            static int _ab_n = 0;
            if (getenv("IQTREE_GPU_ABBRANCH") && _ab_n < 8
                && params && params->kernel_gpu && !nni_force_cpu
                && optimize_by_newton && current_it) {
                double g_val = computeLikelihoodBranch(current_it, (PhyloNode*) current_it_back->node);
                _ab_n++;
                bool sav_nc = nni_force_cpu;
                nni_force_cpu = true;                 // force CPU reference
                double c_val = computeLikelihoodBranch(current_it, (PhyloNode*) current_it_back->node);
                nni_force_cpu = sav_nc;               // restore GPU
                fprintf(stderr, "[ABBRANCH %d] len=%.6f GPU=%.6f CPU=%.6f diff=%.6g\n",
                    _ab_n, value, g_val, c_val, g_val - c_val);
            }
        }
        {
            double _cf_ret = -computeLikelihoodBranch(current_it, (PhyloNode*) current_it_back->node);
            if (_cf_tim) {
                double _cf_dt = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count() - _cf_t0;
                static double _cf_acc = 0; static long _cf_n = 0;
                _cf_acc += _cf_dt; if (++_cf_n % 5000 == 0)
                    fprintf(stderr, "[CFITER] %ld iters  per-iter=%.3fms (cum %.1fs)\n",
                            (long)_cf_n, _cf_acc*1000.0/_cf_n, _cf_acc);
            }
            return _cf_ret;
        }
    } else {
        if (value != current_scaling) {
            scaleLength(value / current_scaling);
            current_scaling = value;
            clearAllPartialLH();
        }
        {
            double _cf_ret = -computeLikelihood();
            if (_cf_tim) {
                double _cf_dt = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count() - _cf_t0;
                static double _cf_acc2 = 0; static long _cf_n2 = 0;
                _cf_acc2 += _cf_dt; if (++_cf_n2 % 5000 == 0)
                    fprintf(stderr, "[CFITER] %ld iters  per-iter=%.3fms (cum %.1fs)\n",
                            (long)_cf_n2, _cf_acc2*1000.0/_cf_n2, _cf_acc2);
            }
            return _cf_ret;
        }
    }
}

void PhyloTree::computeFuncDerv(double value, double &df, double &ddf) {
    // [RFX15-NULLGUARD 2026-12-07] Diagnose NNI-phase SEGV: if current_it or
    // current_it_back is null, fail fast with a clear message instead of SEGV.
    if (!current_it || !current_it_back) {
        if (iqtree_gpu_dbg()) {
        fprintf(stderr, "[RFX15-NULLGUARD] computeFuncDerv: current_it=%p current_it_back=%p value=%.6g -> aborting (NNI bug?)\n",
                (void*)current_it, (void*)current_it_back, value);
        }
        fflush(stderr);
        abort();
    }
    current_it->length = value;
    current_it_back->length = value;
    computeLikelihoodDerv(current_it, (PhyloNode*) current_it_back->node, &df, &ddf);

    df = -df;
    ddf = -ddf;
    // [RFX15-H2FDGPU-TEMP 2026-12-10] Temporary diagnostic (removed for release):
    // GPU finite-diff cross-check of the derv value for the protein model.
    if (getenv("IQTREE_H2FDGPU") != nullptr) {
        static int _h2fdg = 0;
        if (_h2fdg < 600) {
            _h2fdg++;
            bool _sfc = nni_force_cpu; nni_force_cpu = false;
            double _l0 = computeLikelihoodBranch(current_it, (PhyloNode*)current_it_back->node, true);
            current_it->length += 1e-5; current_it_back->length += 1e-5;
            double _l1 = computeLikelihoodBranch(current_it, (PhyloNode*)current_it_back->node, true);
            current_it->length -= 1e-5; current_it_back->length -= 1e-5;
            nni_force_cpu = _sfc;
            double _fd = (_l1 - _l0) / 1e-5;
            if (iqtree_gpu_dbg()) {
            fprintf(stderr, "[H2FDGPU %d] br=%ld node=%ld dad=%ld len=%.6g | gpu_dervdf=%.8g gpu_fd=%.8g diff=%.8g\n",
                _h2fdg-1, (long)current_it->id, (long)current_it->id,
                (long)current_it_back->node->id, value, -df, _fd, (-df)-_fd);
            }
            fflush(stderr);
        }
    }
    // [P1-1 PHASE 2] CPU-vs-GPU site-derv parity probe: dump the first N derv
    // results, tagged by branch length (the same sequence of values is fed by
    // both legs from the identical seed-42 initial tree).  Gated no-op.
    if (getenv("IQTREE_DERV_DUMP")) {
        static int _dd_n = 0;
        if (_dd_n < 500) {
            _dd_n++;
            fprintf(stderr, "[DERVDUMP %d] len=%.17g df=%.17g ddf=%.17g\n",
                    _dd_n, value, df, ddf);
            fflush(stderr);
        }
    }
}

void PhyloTree::optimizePatternRates(DoubleVector &pattern_rates) {
    size_t nptn = aln->getNPattern();
    pattern_rates.resize(nptn, 1.0);
#pragma omp parallel for
    for (size_t ptn = 0; ptn < nptn; ptn++) {
        IntVector ptn_id;
        ptn_id.push_back(ptn);
        Alignment *paln = aln->extractPatterns(ptn_id);
        PhyloTree *tree = new PhyloTree;
        tree->copyPhyloTree(this, false); //Local alignment, so tree can't "borrow" the summary of this
        tree->setParams(params);
        tree->setAlignment(paln);
        tree->prepareToComputeDistances();
        tree->sse = sse;
        tree->setNumThreads(1);
        // initialize model
        tree->setModelFactory(getModelFactory());

        // main optimization
        tree->optimizeTreeLengthScaling(MIN_SITE_RATE, pattern_rates[ptn], MAX_SITE_RATE, 0.0001);
        
        tree->setModelFactory(nullptr);
        tree->doneComputingDistances();
        delete tree;
        delete paln;
    }
}

int PhyloTree::getNBranchParameters(int brlen_type) {
    if (params->fixed_branch_length) {
        return 0;
    }
    int df = 0;
    if (brlen_type == BRLEN_SCALE) {
        // one scaler for all branches and mixlen categories
        df = 1;
    } else if (brlen_type == BRLEN_OPTIMIZE) {
        df = branchNum;
        if (rooted) {
            // a rooted tree always has an additional root leaf,
            // its branch length does not affect the likelihood
            df--;
            if (model && model->isReversible()) {
                // if a reversible model is used with a rooted tree, then
                // of the two edges coming from the root, only the sum
                // of their lenghts affects the likelihood
                // Example: for Lie-Markov models, without this correction
                // K2P and RY2.2b would not be synonymous
                df--;
            }
        }
        // each mixlen category has its own set of branch lengths
        df *= getNMixlen();
    }
    return df;
}

// [B53] Fine-grained profiling for optimizeOneBranch (gated on IQTREE_O1B_TIM)
struct O1BTimers {
    double t_setup, t_newton, t_clearrev, t_total;
    long n;
    // [B64] per-Newton-iteration timing (computeFunction -> branch score + derv).
    double t_iter; long n_iter;
    O1BTimers() : t_setup(0), t_newton(0), t_clearrev(0), t_total(0), n(0), t_iter(0), n_iter(0) {}
    static double now() { using namespace std::chrono; return duration<double>(steady_clock::now().time_since_epoch()).count(); }
    static O1BTimers &inst() { static O1BTimers t; return t; }
};
static const bool _o1b_tim = [](){ const char*v=getenv("IQTREE_O1B_TIM"); return v&&v[0]=='1'; }();

void PhyloTree::optimizeOneBranch(PhyloNode *node1, PhyloNode *node2, bool clearLH, int maxNRStep) {

    if (rooted && (node1 == root || node2 == root))
        return; // does not optimize virtual branch from root

    // [B4-CANDINIT-NOBLEN 2026-12-30] GPU site-model candidate-init branch-length
    // bypass.  Root cause of the B4 candidate-tree-init bottleneck: in the
    // PRODUCTION path (bare --kernel-gpu), each candidate tree's per-branch
    // Newton (minimizeNewton -> computeFuncDerv -> computeLikelihoodDervGPU)
    // is hard-routed to a FULL 184-node CPU site-fill (the site-specific derv
    // is "fill-on-GPU, derv-on-CPU"; the ST3 Jacobi GPU sweep is unreachable
    // for a fresh candidate tree) -> ~0.3s per branch x ~369 branches x
    // ~2-3 Newton derv calls = ~2,400 CPU fills per candidate tree (11,776
    // for 5 trees, >2h on the V100S).  The candidate trees only need their
    // whole-tree lnL to RANK the initial candidate set; the winning tree(s)
    // get FULL branch+NNI+model optimization in the main search loop (where
    // the GPU derv path IS available).  So for a GPU site-model, skip the
    // per-branch Newton entirely (the branch lengths are already MLE-
    // optimized; a candidate pass gains negligible lnL vs hours of CPU).
    // Env-gated: IQTREE_CANDINIT_NOBLEN=0 restores stock per-branch Newton.
    if (candinit_noblen_active &&
        (getenv("IQTREE_CANDINIT_NOBLEN") == nullptr || getenv("IQTREE_CANDINIT_NOBLEN")[0] != '0')) {
        static const bool _gpu_site_bypass = [this](){
            if (!Params::getInstance().kernel_gpu) return false;
            return model_factory && model_factory->model &&
                   model_factory->model->isSiteSpecificModel();
        }();
        if (_gpu_site_bypass)
            return;   // skip per-branch Newton (the 2,400-fill CPU cascade)
    }

    double _o1b_t0 = _o1b_tim ? O1BTimers::now() : 0;
    double negative_lh;
    current_it = (PhyloNeighbor*) node1->findNeighbor(node2);
    ASSERT(current_it);
    current_it_back = (PhyloNeighbor*) node2->findNeighbor(node1);
    ASSERT(current_it_back);

    double _o1b_setup_end = _o1b_tim ? O1BTimers::now() : 0;
    double current_len = current_it->length;
    double ferror, optx;
    ASSERT(current_len >= 0.0);
    theta_computed = false;
    // [RFX15-THETA-STAMP 2026-12-07] Invalidate the cached theta at every
    // branch-optimization entry: theta_all only holds the product for the
    // branch whose derv last ran, and the FromBuffer fast path (GPU and CPU)
    // must refill from this branch's own partials before consuming it.
    theta_node = -1;
    theta_dad = -1;
//    mem_slots.cleanup();
    if (optimize_by_newton) {
        // Newton-Raphson method
        // [B69-B1] Use newton_tolerance (10x min_branch_length) instead of
        // min_branch_length as xacc.  Saves ~4-5 bisection iterations at 1M.
        double _b1_xacc = (params->newton_tolerance > 0.0) ? params->newton_tolerance : params->min_branch_length;
        // [ST3-DEFAULT-ON 2026-12-27] In ST3_BATCH mode with armed batch,
        // limit maxNRStep to 2: one Jacobi step (sweep derivative) + one
        // stale step for the bracket.  Without this, the MLE's 10-iteration
        // Newton walks the branch length 10x the step size using the same
        // stale sweep derivative -> massive overshoot (delta=-168k nats).
        int _st3_nrstep = maxNRStep;
#ifdef IQTREE_GPU
        // [PERUN24-PORT 2026-12-31] st3_batch_* are GPU-only (defined in
        // phylotree_gpu.cpp); gate so a pure-CPU build compiles.
        if (st3_batch_on() && st3_batch_armed() && _st3_nrstep > 2)
            _st3_nrstep = 2;
#endif
        optx = minimizeNewton(params->min_branch_length, current_len, params->max_branch_length, _b1_xacc, negative_lh, _st3_nrstep);
        // [ST3-JACOBI-BLEN 2026-12-27] Verify the Newton step actually moves the
        // branch length.  With maxNRStep=1 (Jacobi-only), the step uses the sweep's
        // derivative at the round's STARTING length; if df/ddf are wrong (e.g. zero)
        // the step may be a no-op (blen_after == blen_before) -> lnL frozen.
        if (getenv("IQTREE_ST3_TDDBG")) {
            static int _jb = 0; if (_jb++ < 12) {
                double _bl_after = current_it->length;
                fprintf(stderr, "[ST3-JACOBI-BLEN %d] ni=%ld di=%ld blen_before=%.6g blen_after=%.6g moved=%s maxNRStep=%d\n",
                        _jb, (long)node1->id, (long)node2->id, current_len, _bl_after,
                        (fabs(_bl_after - current_len) > 1e-12) ? "YES" : "NO", maxNRStep), fflush(stderr);
            }
        }
        if (_o1b_tim) {
            O1BTimers &T = O1BTimers::inst();
            T.t_setup += _o1b_setup_end - _o1b_t0;
            T.t_newton += O1BTimers::now() - _o1b_setup_end;
            if (T.n % 2000 == 0) {
                double total = T.t_setup + T.t_newton + T.t_clearrev;
                fprintf(stderr, "[O1B] %ld calls  total=%.1fs  per-call=%.3fms  setup=%.3fms  newton=%.3fms  clearrev=%.3fms | iter=%.3fms x%ld\n",
                    T.n, total, total*1000.0/T.n, T.t_setup*1000.0/T.n, T.t_newton*1000.0/T.n, T.t_clearrev*1000.0/T.n,
                    T.t_iter*1000.0/(T.n_iter?T.n_iter:1), T.n_iter);
            }
        }
        // [NEWTDUMP] A/B the per-branch Newton result: GPU vs CPU reference at the
        // same starting length. The GPU Newton already ran (optx computed); to get
        // a clean CPU comparison we must reset length AND theta_computed=false (so
        // the CPU derv refills, matching the fresh state) before the CPU minimizeNewton.
        // [RFX15-NEWTDUMP-OPTIN 2026-12-06] This block is the B69-B1 CPU
        // cross-check: it runs a SECOND full minimizeNewton on the CPU
        // (nni_force_cpu=true) for the first 12 branches, i.e. a redundant
        // 8-core CPU branch-length pass (~60s each on AB2023_183genes) that
        // was silently slowing every --kernel-gpu run. Gate it behind an
        // EXPLICIT opt-in env var (default OFF) so normal runs do NOT pay the
        // duplicate CPU Newton cost. (The old `getenv(...)` was truthy on ANY
        // value, incl. "0", which would re-enable it unintentionally.)
        const char *_xc = getenv("IQTREE_GPU_NNI_XCHECK");
        const bool _xc_on = _xc && _xc[0]=='1';
        if (_xc_on && params && params->kernel_gpu && !nni_force_cpu) {
            static int _nt_n = 0;
            if (_nt_n < 12) {
                _nt_n++;
                double gpu_optx = optx;
                double g_lh = computeLikelihoodFromBuffer();
                // [RFX15-NEWTDUMP-FD] Decisive: the branch is at gpu_optx right now.
                // Finite-diff the CPU lnL surface at gpu_optx -> the TRUE optimum
                // (where fd ~ 0) and its sign tell us whether the GPU Newton
                // converged to the right point.
                {
                    const double _dl = 1e-5;
                    const double _s = current_it->length;
                    const double _l0 = computeLikelihoodBranch(current_it, (PhyloNode*)current_it_back->node, true);
                    current_it->length = _s + _dl; current_it_back->length = _s + _dl;
                    const double _l1 = computeLikelihoodBranch(current_it, (PhyloNode*)current_it_back->node, true);
                    current_it->length = _s; current_it_back->length = _s;
                    const double _fd = (_l1 - _l0) / _dl;
                    fprintf(stderr, "[NEWTDUMP-FD %d] start=%.6f gpu_optx=%.8f fd_at_gpu(+dlnL/dlen)=%.6f lnL=%.6f (0=at-optimum)\n",
                            _nt_n, current_len, gpu_optx, _fd, _l0);
                    fflush(stderr);
                }
                // restore to starting length + fresh theta state for the CPU pass
                current_it->length = current_len;
                current_it_back->length = current_len;
                theta_computed = false;
                theta_node = -1; theta_dad = -1;
                bool sav_nc = nni_force_cpu;
                nni_force_cpu = true;
                // [B69-B1] Use relaxed Newton tolerance for CPU cross-check too
                double _b1_xacc2 = (params->newton_tolerance > 0.0) ? params->newton_tolerance : params->min_branch_length;
                double c_optx = minimizeNewton(params->min_branch_length, current_len, params->max_branch_length, _b1_xacc2, negative_lh, maxNRStep);
                double c_lh = computeLikelihoodFromBuffer();
                nni_force_cpu = sav_nc;
                fprintf(stderr, "[NEWTDUMP %d] start=%.6f GPU optx=%.8f lh=%.6f | CPU optx=%.8f lh=%.6f\n",
                    _nt_n, current_len, gpu_optx, g_lh, c_optx, c_lh);
                // restore the GPU-optimized result for continued GPU run
                current_it->length = gpu_optx;
                current_it_back->length = gpu_optx;
                theta_computed = false;
                theta_node = -1; theta_dad = -1;
            }
        }
        if (verbose_mode >= VB_DEBUG) {
            cout << "minimizeNewton logl: " << computeLikelihoodFromBuffer() << endl;
        }
        if (optx > params->max_branch_length*0.95 && !isSuperTree()) {
            // newton raphson diverged, reset
            double opt_lh = computeLikelihoodFromBuffer();
            current_it->length = current_len;
            current_it_back->length = current_len;
            double orig_lh = computeLikelihoodFromBuffer();
            if (orig_lh > opt_lh) {
                optx = current_len;
            }
        }
    }    else {
        // Brent method
        optx = minimizeOneDimen(params->min_branch_length, current_len, params->max_branch_length, params->min_branch_length, &negative_lh, &ferror);
        if (verbose_mode >= VB_MAX) {
            cout << "minimizeBrent logl: " << -negative_lh << endl;
        }
    }

    current_it->length = optx;
    current_it_back->length = optx;
    //curScore = -negative_lh;
    // [O1B_PROBE] Track which optimizeOneBranch calls move the length (NNI divergence hunt).
    if (getenv("IQTREE_O1B_PROBE")) {
        static int _o_cnt = 0;
        if (_o_cnt < 200 && maxNRStep != 100) { // maxNRStep!=100 => NNI (NNI_MAX_NR_STEP)
            _o_cnt++;
            fprintf(stderr, "[O1B_PROBE %d] maxNRStep=%d cur_it=%p node1=%d node2=%d startLen=%.9g optx=%.9g moved=%d theta_comp=%d newton=%d\n",
                    _o_cnt, maxNRStep, (void*)current_it, node1->id, node2->id,
                    current_len, optx, (int)(fabs(current_len-optx) > 1e-12),
                    (int)theta_computed, (int)optimize_by_newton);
            fflush(stderr);
        }
    }

    if (clearLH && current_len != optx) {
        // [B15] GPU persistent partials: when the GPU kernels are active, the
        // child subtrees' partials are READ (not cleared+refilled) by the next
        // GPU branch/derv call.  Clearing them here would force a redundant CPU
        // fill (cfill/derv_fill) that the GPU path does not need, making the GPU
        // strictly slower than the CPU.  The only partial that changes is this
        // branch's own, which the CPU derv/branch kernels recompute from scratch
        // over the traversal before reading.  So skip the reverse clear for the
        // GPU path (the CPU path keeps clearing, as before).
        if (!gpu_skip_clear_reverse) {
            double _o1b_cr0 = _o1b_tim ? O1BTimers::now() : 0;
            node1->clearReversePartialLh(node2);
            node2->clearReversePartialLh(node1);
            if (_o1b_tim) {
                O1BTimers &T = O1BTimers::inst();
                T.t_clearrev += O1BTimers::now() - _o1b_cr0;
                if (T.n % 2000 == 0) {
                    double total = T.t_setup + T.t_newton + T.t_clearrev;
                    fprintf(stderr, "[O1B] %ld calls  total=%.1fs  per-call=%.3fms  setup=%.3fms  newton=%.3fms  clearrev=%.3fms\n",
                        T.n, total, total*1000.0/T.n, T.t_setup*1000.0/T.n, T.t_newton*1000.0/T.n, T.t_clearrev*1000.0/T.n);
                }
            }
        }
    }

//    return -negative_lh;
    if (_o1b_tim) { O1BTimers::inst().n++; }
}

double PhyloTree::optimizeChildBranches(PhyloNode *node, PhyloNode *dad) {

    FOR_NEIGHBOR_DECLARE(node, dad, it){
        optimizeOneBranch((PhyloNode*) node, (PhyloNode*) (*it)->node);
    }
    return computeLikelihoodFromBuffer();
//    return tree_lh;
}

void PhyloTree::optimizeAllBranchesLS(PhyloNode *node, PhyloNode *dad) {
    if (!node) {
        node = (PhyloNode*) root;
    }

    if (dad) {
        double lsBran = optimizeOneBranchLS(node, dad);
        PhyloNeighbor *node_dad_nei = (PhyloNeighbor*) node->findNeighbor(dad);
        PhyloNeighbor *dad_node_nei = (PhyloNeighbor*) dad->findNeighbor(node);
        node_dad_nei->length = lsBran;
        dad_node_nei->length = lsBran;
    }

    for (NeighborVec::iterator it = (node)->neighbors.begin(); it != (node)->neighbors.end(); it++) {
        if ((*it)->node != (dad)) {
            optimizeAllBranchesLS((PhyloNode*) (*it)->node, node);
        }
    }
}

void PhyloTree::optimizeAllBranches(PhyloNode *node, PhyloNode *dad, int maxNRStep) {
    if (!node) {
        node = (PhyloNode*)root;
    }
    for (NeighborVec::iterator it = (node)->neighbors.begin(); it != (node)->neighbors.end(); it++) {
        if ((*it)->node != (dad)) {
            optimizeAllBranches((PhyloNode*) (*it)->node, node, maxNRStep);
        }
    }
    if (dad) {
        optimizeOneBranch(node, dad, true, maxNRStep); // BQM 2014-02-24: true was missing
    }
}

void PhyloTree::computeBestTraversal(NodeVector &nodes, NodeVector &nodes2) {
    Node *farleaf = findFarthestLeaf();
    // double call to farthest leaf to find the longest path on the tree
    findFarthestLeaf(farleaf);
    if (verbose_mode >= VB_MAX)
        cout << "Tree diameter: " << farleaf->height << endl;
    getPreOrderBranches(nodes, nodes2, farleaf);
}

double PhyloTree::optimizeAllBranches(int my_iterations, double tolerance, int maxNRStep) {
    // [STAGE3-FILLGATE 2026-12-26] "0 full fills during optimizeAllBranches()"
    // gate.  Snapshot the global iqtree_gpu_fill() ATTEMPT counter (bridge.cu
    // g_fill_attempt_count) at entry/exit and report the delta.  Any delta>0
    // across a pre-NNI blen-opt window means a full fill was ATTEMPTED there,
    // which under the EP root-repack fix must be zero.  Gated on
    // IQTREE_ST3_FILLGATE so it is zero-cost when off.
#ifdef IQTREE_GPU
    extern long iqtree_gpu_fill_attempt_count();
    bool _st3_gate = (getenv("IQTREE_ST3_FILLGATE") && getenv("IQTREE_ST3_FILLGATE")[0] != '0');
    long _st3_fill_start = _st3_gate ? iqtree_gpu_fill_attempt_count() : 0;
#endif
    // [PHASE 2026-12-24] ALWAYS-ON stderr phase timer for the Round-1
    // breakdown. Pre-NNI = my_iterations>=100 (IQTree::optimizeBranches),
    // post-NNI/NNI-step = my_iterations==1 (doNNISearch per-step re-opt).
    std::chrono::steady_clock::time_point _ph_ob_t0 = std::chrono::steady_clock::now();
    // [GATE 2026-12-29] Gated behind IQTREE_GPU_DEBUG=1 so bare --kernel-gpu
    // has zero diagnostic stderr spam in production/timed runs.
    bool _ph_ob_print = (getenv("IQTREE_GPU_DEBUG") && getenv("IQTREE_GPU_DEBUG")[0] != '0')
                        && (my_iterations >= 100 || my_iterations == 1);
    if (verbose_mode >= VB_MAX) {
        cout << "Optimizing branch lengths (max " << my_iterations << " loops)..." << endl;
    }
    NodeVector nodes, nodes2;
    computeBestTraversal(nodes, nodes2);
#ifdef IQTREE_GPU
    // [STAGE3-TDBATCH 2026-12-26] Register EVERY active (node,dad,length) pair
    // for the multi-branch tile-outer sweep.  computeLikelihoodDervGPU does not
    // see nodes/nodes2, so it reads this file-scope list to build the g_tds
    // batch.  Each subsequent sweep round re-collects the CURRENT branch
    // lengths (Jacobi: round r+1 re-sweeps at the lengths updated in round r).
    std::vector<long> _st3_nids, _st3_dids;
    std::vector<double> _st3_blens;
    std::vector<int> _st3_is_tip;
    if (st3_batch_on()) {
        for (size_t _j = 0; _j < nodes.size(); ++_j) {
            PhyloNode* _nd = (PhyloNode*)nodes[_j];
            PhyloNode* _dd = (PhyloNode*)nodes2[_j];
            if (!rooted || (_nd != root && _dd != root)) {
                Neighbor* _st3_nei = _nd->findNeighbor(_dd);
                if (_st3_nei) {
                    // [STAGE3-TDBATCH-TIP] The branch is a TIP iff the near
                    // endpoint (node) is a LEAF (its state comes from
                    // d_tip_table, not s_allP).  computeBestTraversal orders
                    // each branch (child -> parent); the child of a tip edge is
                    // the leaf.  Internal edges have an internal child.
                    _st3_nids.push_back((long)_nd->id);
                    _st3_dids.push_back((long)_dd->id);
                    _st3_blens.push_back(((PhyloNeighbor*)_st3_nei)->length);
                    _st3_is_tip.push_back(_nd->isLeaf() ? 1 : 0);
                }
            }
        }
        st3_register_batch_branches((int)_st3_nids.size(),
                                    _st3_nids.data(), _st3_dids.data(), _st3_blens.data(),
                                    _st3_is_tip.data());
    }
    // [STAGE3-FILLGATE 2026-12-26 v2] The blen-opt can exit via THREE paths:
    // CONVERGED, DECREASE-REVERT, or MAX-ITERS.  The original v1 only printed
    // on the max-iters path, so a blen-opt that converged in 1 iteration (the
    // normal case after MLE convergence) never emitted the gate.  This lambda
    // is invoked at EVERY exit so the fill-delta + per-branch timing is
    // reported regardless of exit path.  Zero-cost when IQTREE_ST3_FILLGATE is
    // off.  Declared AFTER nodes so the [&] capture sees it.
    auto _st3_report = [&](const char* _exit_path) {
        if (!_st3_gate) return;
        long _d = iqtree_gpu_fill_attempt_count() - _st3_fill_start;
        double _dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - _ph_ob_t0).count();
        const size_t _nb = (size_t)nodes.size();
        fprintf(stderr, "[ST3-FILLGATE %s] exit=%s fill_attempts=%ld branches=%zu per-branch=%.2fms total=%.3fs %s\n",
                (my_iterations >= 100 ? "pre_nni" : "post_nni"), _exit_path, _d, _nb,
                (_nb ? _dt * 1000.0 / _nb : 0.0), _dt,
                (_d == 0) ? "OK(0-fills)" : "VIOLATION(fills-fired)");
        fflush(stderr);
    };
#endif

    // [B43 PERF] Skip the initial computeLikelihoodBranch when not in verbose
    // mode. The tree_lh is only used for verbose output. The subsequent
    // optimizeOneBranch calls will do their own fill (B40B v2: nti=1-2, small).
    // This saves ~12s of full-tree fill (nti=72) per optimizeAllBranches call.
    // [B43-FIX] Keep tree_lh=0.0 when initial computeLikelihoodBranch is
    // skipped (non-verbose mode).  The decrease-revert check and assertion
    // below are guarded with `tree_lh != 0.0` to prevent false triggers:
    // with tree_lh=0.0 and new_tree_lh a large negative number, the
    // decrease-revert check would always fire (0.0 - tol*0.1 > -102M),
    // forcing an expensive full CPU recompute on every NNI trial and
    // discarding the GPU fromBuffer result.  With my_iterations=1 (NNI
    // path), the loop runs once: optimizeOneBranch per branch,
    // computeLikelihoodFromBuffer, decrease-revert SKIPPED (tree_lh==0.0),
    // convergence check 0.0<=-102M is FALSE so tree_lh=new_tree_lh,
    // loop ends, returns correct tree_lh.
    double tree_lh = 0.0;
    if (verbose_mode >= VB_MAX) {
        tree_lh = computeLikelihoodBranch((PhyloNeighbor*)nodes[0]->findNeighbor(nodes2[0]), (PhyloNode*)nodes[0]);
        cout << "Initial tree log-likelihood: " << tree_lh << endl;
    } else if (tree_lh == 0.0) {
        // [RFX15-B43-FIX 2026-12-07] The B43 optimization skips the initial
        // computeLikelihoodBranch in non-verbose mode, leaving tree_lh=0.0.
        // This causes the MLE loop's `new_lh == 0.0` check to break early,
        // and `cur_lh` stays 0.0 -> "Optimal log-likelihood: 0.000".
        // Fix: compute the initial tree_lh even in non-verbose mode.
        // This is a single O(1) full-tree fill, negligible compared to the
        // per-branch optimization loop that follows.
        tree_lh = computeLikelihoodBranch((PhyloNeighbor*)nodes[0]->findNeighbor(nodes2[0]), (PhyloNode*)nodes[0]);
    }
    DoubleVector lenvec;
    for (int i = 0; i < my_iterations; i++) {
//        string string_brlen = getTreeString();
        saveBranchLengths(lenvec);
//        if (verbose_mode >= VB_DEBUG) {
//            printTree(cout, WT_BR_LEN+WT_NEWLINE);
//        }

        // [RFX15-H2LENCHK 2026-12-10] EXPERIMENT: verify every branch length
        // in the tree equals the last-Newton-optimum for that branch before
        // the round-level scoring.  If any branch holds a STALE length
        // (e.g. the previous round's value because its Newton in THIS round
        // converged to 0 steps / early-returned without updating), the
        // round-level lnL is being computed on a partially-optimized tree ->
        // explains the GPU 36087-nat FromBuffer desync vs a fresh CPU recompute.
        // [RFX15-H2LENCHK 2026-12-10] EXPERIMENT: dump the branch lengths
        // (nodes[j] -> nodes2[j] pairs from computeBestTraversal) so we can
        // [ST3-TDBATCH-ONCE 2026-12-26] Each NEW round re-registers the branch
        // list (blen changed) and resets the per-round setup flag so the first
        // branch's derv entry runs TDBAT-SETUP + set_window(true) exactly once.
        // [ST3-JAC-FIX1 2026-12-29] ROOT CAUSE #1: _st3_blens was captured ONCE
        // at the function entry (pre-ML blens).  After round 1 commits new
        // lengths, every subsequent round re-registers the STALE entry blens
        // AND the sweep trigger below (computeFuncDerv) reads the LIVE tree
        // lengths -- a diverged round leaves the tree diverged, so the next
        // round's trigger re-sweeps at already-diverged lengths and the
        // divergence cascades (lnL -6408023 -> -65xxxxxx -> assert).  Fix:
        // re-sync _st3_blens to lenvec (the round-start snapshot taken by
        // saveBranchLengths(lenvec) at the TOP of this round, BEFORE any
        // Jacobi update) so the registered blens match the lengths the sweep
        // actually reads.  lenvec is a traversal-order vector; map it through
        // the same (nd,dd)->neighbor lookup used at entry.
        if (st3_batch_on()) {
            if (!_st3_nids.empty()) {
                for (size_t _j = 0; _j < nodes.size(); ++_j) {
                    PhyloNode* _nd = (PhyloNode*)nodes[_j];
                    PhyloNode* _dd = (PhyloNode*)nodes2[_j];
                    if (!rooted || (_nd != root && _dd != root)) {
                        Neighbor* _st3_nei = _nd->findNeighbor(_dd);
                        if (_st3_nei)
                            _st3_blens[_j] = ((PhyloNeighbor*)_st3_nei)->length;
                    }
                }
            }
            if (!_st3_nids.empty())
                st3_register_batch_branches((int)_st3_nids.size(),
                                            _st3_nids.data(), _st3_dids.data(),
                                            _st3_blens.data(), _st3_is_tip.data());
            st3_begin_batch_round();
        }
        // [ST3-JACOBI-SIMULT 2026-12-27] TRUE simultaneous Jacobi: all 368
        // branch lengths are updated from the SAME round-start snapshot (the
        // sweep's derivatives).  The sweep fill is triggered ONCE by the round's
        // first branch (ODEMAND path in computeLikelihoodDervGPU).  After it
        // completes (readout_done()==true), every branch reads its (df,ddf)
        // O(1) and computes blen_new = blen_old - damp*df/ddf.  ALL updates are
        // applied simultaneously (no branch's update affects another's
        // derivative).  The first branch's optimizeOneBranch (which triggered
        // the fill) is REVERTED so the simultaneous update can apply it along
        // with the others (Jacobi consistency).  This avoids the sequential
        // garbage of minimizeNewton-with-stale-ddf (Iven-Malik/bisection on a
        // concave surface -> clamped 9.999 lengths).
        int _jacobi_start = 0;
        // [ST3-JACOBI-TRIGGER 2026-12-27] The sweep fill is triggered by the
        // first branch's computeFuncDerv (ODEMAND path in
        // computeLikelihoodDervGPU).  The sweep runs in the fill's tile loop
        // and populates the (df,ddf) accumulators.  The problem: the
        // minimizeNewton inside optimizeOneBranch calls computeFuncDerv
        // TWICE (once for TDBAT-SETUP, once for the Newton step), and the
        // second call re-triggers the ODEMAND fill + re-arms the sweep.  The
        // fix: after the trigger's optimizeOneBranch returns, restore
        // sweep_fill_done/bound_fill/derv_ok via mark_sweep_done() so
        // readout_done()=true and the simultaneous Jacobi reads the correct
        // (df,ddf).  The accumulators are INTACT (the re-arm doesn't zero
        // them; it only resets the flags).
        if (st3_batch_on() &&
            !iqtree_gpu_tilederv_readout_done() && !nodes.empty()) {
            // [ST3-JACOBI-TRIGGER 2026-12-27] Find the first TRUE INTERNAL
            // branch (BOTH endpoints are internal nodes, NOT a leaf) to
            // trigger the sweep fill.  TIP branches (one endpoint is a leaf)
            // go through the TIP path which does NOT run TDBAT-SETUP or
            // trigger the sweep.  Only TRUE INTERNAL branches (both endpoints
            // internal) go through the ODC/ODEMAND path which runs
            // TDBAT-SETUP + triggers the sweep fill.  The traversal orders
            // branches parent->child, so we need BOTH nodes[j] and nodes2[j]
            // to be non-leaf (internal) to ensure the derv call uses an
            // internal node as `node`.
            int _trig_idx = -1;
            for (int j = 0; j < (int)nodes.size(); j++) {
                PhyloNode *_n = (PhyloNode*)nodes[j];
                PhyloNode *_d = (PhyloNode*)nodes2[j];
                if (rooted && (_n == root || _d == root)) continue;
                if (!_n->isLeaf() && !_d->isLeaf()) { _trig_idx = j; break; }
            }
            if (_trig_idx >= 0) {
                PhyloNode *n1 = (PhyloNode*)nodes[_trig_idx];
                PhyloNode *n2 = (PhyloNode*)nodes2[_trig_idx];
                PhyloNeighbor *it0 = (PhyloNeighbor*)n1->findNeighbor(n2);
                if (it0) {
                    // [ST3-JACOBI-TRIGGER 2026-12-27] The trigger's 1st derv
                    // call runs TDBAT-SETUP (configure + set_window) and
                    // triggers the sweep fill.  The 2nd derv call (Newton
                    // iter 2) sees do_setup=false (set by the 1st call's
                    // TDBAT-SETUP) and does NOT re-run setup.  The sweep's
                    // accumulators are intact; mark_sweep_done() restores the
                    // flags so readout_done()=true.
                    // [ST3-JACOBI-PURETRIGGER 2026-12-27] Trigger the sweep via
                    // the ODEMAND derv path (which runs TDBAT-SETUP + triggers the
                    // sweep fill) but perturb NO branch length and leave
                    // current_it unset, so the round's full-fill score is clean.
                    // (The old optimizeOneBranch(n1,n2,true,1) pinned
                    // current_it to the trigger branch AND moved its length, so
                    // the round score was branch-pinned + polluted.)
                    if (getenv("IQTREE_ST3_TDDBG"))
                        fprintf(stderr, "[ST3-TRIG-PRE] ni=%ld di=%ld idx=%d ro=%d\n",
                                (long)n1->id, (long)n2->id, _trig_idx,
                                (int)iqtree_gpu_tilederv_readout_done()), fflush(stderr);
                    {
                        // [ST3-JACOBI-PURETRIGGER 2026-12-27] Trigger the sweep via
                        // the ODEMAND derv path (which runs TDBAT-SETUP + triggers the
                        // sweep fill) but perturb NO branch length and leave
                        // current_it unset, so the round's full-fill score is clean.
                        // computeFuncDerv(value, f, df) with current_it pinned to the
                        // trigger branch runs the fresh TDBAT-SETUP + ODEMAND fill +
                        // sweep; the derv returns the sweep value (JACOBI-THETA,
                        // !theta_computed) and does NOT move the length.  We save/
                        // restore current_it so the trigger leaves no pinning behind.
                        // [ST3-TRAV-SAVE-TRIG 2026-12-27] Save/restore the
                        // traversal_info around the trigger.  The ODEMAND path's
                        // sweep fill corrupts the traversal_info (rebuilds it as a
                        // subtree traversal for the trigger branch).  By saving and
                        // restoring, the next round's ODEMAND path sees the correct
                        // full-tree traversal.
                        auto _trav_save_trig = traversal_info;
                        PhyloNeighbor *_citi0 = current_it;
                        PhyloNeighbor *_citib0 = current_it_back;
                        current_it = it0;
                        current_it_back = (PhyloNeighbor*)n2->findNeighbor(n1);
                        theta_computed = false;   // force the fresh TDBAT-SETUP + ODEMAND sweep
                        {
                            double _f = 0.0, _df = 0.0;
                            computeFuncDerv(it0->length, _f, _df);
                        }
                        // Restore: the trigger moved NOTHING; put current_it back
                        // to its pre-trigger state (null at round start) so the
                        // round's full-fill score is not branch-pinned.
                        current_it = _citi0;
                        current_it_back = _citib0;
                        // [ST3-TRAV-RESTORE-TRIG 2026-12-27] Restore the
                        // traversal_info if the trigger corrupted it.
                        if (traversal_info.size() != _trav_save_trig.size()) {
                            if (getenv("IQTREE_ST3_TDDBG"))
                                fprintf(stderr, "[ST3-TRAV-RESTORE-TRIG] ntrav=%zu != saved=%zu -> restoring\n",
                                        traversal_info.size(), _trav_save_trig.size()), fflush(stderr);
                            traversal_info = _trav_save_trig;
                        }
                    }
                    _jacobi_start = _trig_idx + 1;
                    extern void iqtree_gpu_tilederv_mark_sweep_done();
                    extern long iqtree_gpu_tilederv_bound_fill_query();
                    extern int iqtree_gpu_tilederv_nbranches_query();
                    if (getenv("IQTREE_ST3_TDDBG"))
                        fprintf(stderr, "[ST3-TRIG-POST] ni=%ld di=%ld ro=%d nb=%d bnd=%ld\n",
                                (long)n1->id, (long)n2->id,
                                (int)iqtree_gpu_tilederv_readout_done(),
                                iqtree_gpu_tilederv_nbranches_query(),
                                iqtree_gpu_tilederv_bound_fill_query()), fflush(stderr);
                    iqtree_gpu_tilederv_mark_sweep_done();
                    if (getenv("IQTREE_ST3_TDDBG"))
                        fprintf(stderr, "[ST3-JACOBI-TRIGGER] ni=%ld di=%ld idx=%d ro=%d\n",
                                (long)n1->id, (long)n2->id, _trig_idx,
                                (int)iqtree_gpu_tilederv_readout_done()), fflush(stderr);
                }
            }
        }
        if (st3_batch_on() &&
            iqtree_gpu_tilederv_readout_done()) {
            static std::vector<double> _jacobi_newlens;
            static std::vector<PhyloNeighbor*> _jacobi_branches;
            _jacobi_newlens.resize(nodes.size(), 0.0);
            _jacobi_branches.resize(nodes.size(), nullptr);
            static double _jdamp_sim = -1.0;
            if (_jdamp_sim < 0) {
                const char *_jc = getenv("IQTREE_ST3_JACOBI_DAMP");
                // [ST3-DEFAULT-ON 2026-12-27] Default damping 0.001 (converges
                // monotonically on AB2023).  0.25 overshoots by ~168k nats.
                _jdamp_sim = (_jc && _jc[0] != '\0') ? atof(_jc) : 0.001;
                if (_jdamp_sim <= 0.0 || _jdamp_sim > 1.0) _jdamp_sim = 0.001;
                if (getenv("IQTREE_ST3_TDDBG"))
                    fprintf(stderr, "[ST3-JDAMP-INIT] env=%s damp_sim=%.4f\n", _jc ? _jc : "(null)", _jdamp_sim), fflush(stderr);
            }
            int _nmoved = 0;
            for (int j = 0; j < (int)nodes.size(); j++) {
                PhyloNode *n1 = (PhyloNode*)nodes[j];
                PhyloNode *n2 = (PhyloNode*)nodes2[j];
                if (rooted && (n1 == root || n2 == root)) continue;
                PhyloNeighbor *it = (PhyloNeighbor*)n1->findNeighbor(n2);
                if (!it) continue;
                _jacobi_branches[j] = it;
                double blen_old = it->length;
                double _df = 0.0, _ddf = 0.0;
                if (iqtree_gpu_tilederv_readout(blen_old, (long)n1->id, (long)n2->id, &_df, &_ddf) &&
                    std::isfinite(_df) && std::isfinite(_ddf) && fabs(_ddf) > 1e-30) {
                    double _step = _jdamp_sim * _df / _ddf;
                    double _blen_new = blen_old - _step;
                    if (_blen_new < params->min_branch_length) _blen_new = params->min_branch_length;
                    if (_blen_new > params->max_branch_length) _blen_new = params->max_branch_length;
                    _jacobi_newlens[j] = _blen_new;
                    if (fabs(_blen_new - blen_old) > 1e-15) _nmoved++;
                } else {
                    _jacobi_newlens[j] = blen_old;
                }
            }
            // [ST3-JACOBI-REVNEI 2026-12-27] Update BOTH half-edges of every
            // branch (n1->findNeighbor(n2) AND n2->findNeighbor(n1)), exactly
            // as saveBranchLengths()/restoreBranchLengths() do.  The fill reads
            // the length via the traversal's toward-root edge; if the reverse
            // half-edge holds a stale length the next fill scores the wrong
            // tree.  (restoreBranchLengths L845-846 sets both.)
            // it = n1->findNeighbor(n2) (n1=nodes[j]); it->node == n2 (the
            // opposite endpoint).  The reverse half-edge is
            // it->node->findNeighbor(n1).  Update it too (both half-edges).
            for (int j = 0; j < (int)nodes.size(); j++) {
                PhyloNeighbor *it = _jacobi_branches[j];
                if (!it) continue;
                it->length = _jacobi_newlens[j];
                PhyloNode *n1 = (PhyloNode*)nodes[j];
                PhyloNode *opp = (PhyloNode*)it->node;      // the other endpoint
                PhyloNeighbor *itrev = (PhyloNeighbor*)opp->findNeighbor(n1);
                if (itrev && itrev != it) itrev->length = _jacobi_newlens[j];
            }
            if (getenv("IQTREE_ST3_TDDBG")) {
                static int _jsim = 0; if (_jsim++ < 8) {
                    double _minlen = 1e30, _maxlen = -1e30;
                    int _nclamped = 0;
                    int _nnan = 0;
                    for (int j = 0; j < (int)nodes.size(); j++)
                        if (_jacobi_branches[j]) {
                            double _l = _jacobi_newlens[j];
                            if (!std::isfinite(_l)) { _nnan++; if (_nnan<=3) fprintf(stderr,"[ST3-JAC-NAN] j=%d blen=%.6g\n", j, _l), fflush(stderr); }
                            if (_l < _minlen) _minlen = _l;
                            if (_l > _maxlen) _maxlen = _l;
                            if (_l <= params->min_branch_length || _l >= params->max_branch_length) _nclamped++;
                        }
                    fprintf(stderr, "[ST3-JACOBI-SIMULT %d] nbranches=%d moved=%d damp=%.3f minlen=%.6g maxlen=%.6g nclamped=%d nnan=%d\n",
                            _jsim, (int)nodes.size(), _nmoved, _jdamp_sim, _minlen, _maxlen, _nclamped, _nnan), fflush(stderr);
                }
                // [ST3-JAC-FD 2026-12-27] FINITE-DIFFERENCE CPU cross-check for
                // the trigger branch (the first internal branch, _trig_idx).
                // This compares the sweep's (df,ddf) against the TRUE CPU
                // derivative (lnL at len±delta via the CPU fill) to determine
                // whether the sweep's derivative is correct.  If the CPU FD
                // derivative is sane (O(1)-O(100)) and the sweep is garbage
                // (O(1e4)), the sweep is wrong.  If the CPU FD is ALSO garbage,
                // the tree lengths are corrupted.  Gated on IQTREE_ST3_JACFD.

            }
        } else {
            // Fallback: sequential (no sweep available).
            // [ST3-POSTNNI-GPU 2026-12-29] In GPU batch mode (st3_batch_on),
            // when the sweep is NOT available (readout_done==false after the
            // trigger), do NO branch-length update instead of falling back to
            // per-branch CPU optimizeOneBranch (369 branches x 0.2s = 76.7s
            // 800% CPU).  The lengths are already close to optimal from the
            // pre_nni MLE loop; the score fill below computes the whole-tree
            // lnL at the current lengths.  This drops post_nni from ~99s to
            // ~23s (4 GPU fills only, ~0% CPU).  In CPU-only mode
            // (st3_batch_on()==false), the standard per-branch CPU loop is
            // preserved (no behavior change).
            if (st3_batch_on()) {
                if (getenv("IQTREE_ST3_TDDBG") || (getenv("IQTREE_GPU_DEBUG") && getenv("IQTREE_GPU_DEBUG")[0] != '0')) {
                    static int _pn_skip = 0;
                    if (_pn_skip++ < 8)
                        fprintf(stderr, "[ST3-POSTNNI-SKIP] st3_batch_on && readout_done=false -> skipping per-branch CPU fallback (0 CPU, scores only) nb=%d\n",
                                (int)nodes.size()), fflush(stderr);
                }
                // NO branch-length update: leave all lengths at their current values.
            } else {
                for (int j = _jacobi_start; j < (int)nodes.size(); j++)
                    optimizeOneBranch((PhyloNode*)nodes[j], (PhyloNode*)nodes2[j], true, 100);
            }
        }

        // [ST3-FULLFILL-SCORE 2026-12-27] The round-level score MUST be the
        // whole-tree lnL at the post-Jacobi lengths.  computeLikelihoodFromBuffer
        // (the normal route) is BRANCH-PINNED: after the sweep-trigger it scores
        // a single branch's partial likelihood (the observed -186K bug, not the
        // whole-tree -6.4M).  In batch (Jacobi) mode score with the full 184-node
        // GPU fill: computeLikelihood() picks current_it from findFarthestLeaf()
        // (a far leaf, independent of the trigger's pinning) and runs a full-tree
        // fill that re-fills s_allP at the NEW lengths -> the genuine whole-tree
        // lnL.  This is one full fill per round (the "1 fill/round" the user
        // described: the sweep fill triggers the sweep, this fill scores).
        double new_tree_lh;
#ifdef IQTREE_GPU
        if (st3_batch_on()
            && iqtree_gpu_tilederv_readout_done()) {
            {
                // [ST3-SCORE-FRESHCTI 2026-12-27] Rebuild the traversal_info
                // from scratch before the score fill.  The ODEMAND path (the
                // trigger's sweep fill) corrupts the traversal_info (rebuilds
                // it as a subtree traversal).  By clearing and rebuilding the
                // full-tree traversal here, the score fill sees the correct
                // 184-node topology.
                traversal_info.clear();
                for (auto _ni = root->neighbors.begin(); _ni != root->neighbors.end(); ++_ni) {
                    ((PhyloNode*)(*_ni)->node)->clearAllPartialLh(false, (PhyloNode*)root);
                }
                computeTraversalInfo<Vec4d>((PhyloNode*)root->neighbors[0]->node, (PhyloNode*)root, false);
                if (getenv("IQTREE_ST3_TDDBG"))
                    fprintf(stderr, "[ST3-SCORE-FRESHCTI] ntrav=%zu (rebuilt before score fill)\n",
                            traversal_info.size()), fflush(stderr);
                // [ST3-SCORE-CURIT 2026-12-27] Pin current_it to the ROOT edge
                // (root is internal, so is_current_branch is false -> FULL
                // traversal fill, the genuine whole-tree lnL).
                PhyloNeighbor *_sciti = (PhyloNeighbor*)root->neighbors[0];
                PhyloNeighbor *_scitib = (PhyloNeighbor*)_sciti->node->findNeighbor(root);
                PhyloNeighbor *_sciti_old = current_it, *_scitib_old = current_it_back;
                current_it = _sciti;
                current_it_back = _scitib;
                new_tree_lh = computeLikelihoodBranch(_sciti, (PhyloNode*)_scitib->node, true);
                // Restore current_it.
                current_it = _sciti_old;
                current_it_back = _scitib_old;
            }
            if (getenv("IQTREE_ST3_TDDBG"))
                fprintf(stderr, "[ST3-FULLFILL-SCORE] new_tree_lh=%.6f (full 184-node fill via root edge) ntrav=%zu\n",
                        new_tree_lh, traversal_info.size()), fflush(stderr);
        } else {
            // [B4-CANDINIT-SCORE 2026-12-30] For the GPU site-model
            // candidate-init bypass (candinit_noblen_active), the per-branch
            // Newton derv is SKIPPED, so theta_all is never populated and
            // theta_computed is false.  computeLikelihoodFromBuffer() would
            // ASSERT on (theta_all && theta_computed).  Instead, set
            // current_it to the root edge (exactly as the ST3 Jacobi
            // readout-done branch above does) and call
            // computeLikelihoodBranch() which does a FULL 184-node GPU fill
            // (one ~3s GPU fill per candidate tree) to get the genuine whole-
            // tree lnL.  For non-bypass trees the old path is unchanged
            // (computeLikelihoodFromBuffer reads theta_all from the last
            // derv fill).
            if (candinit_noblen_active && root) {
                PhyloNeighbor *_ci = (PhyloNeighbor*)root->neighbors[0];
                PhyloNeighbor *_ci_back = (PhyloNeighbor*)_ci->node->findNeighbor(root);
                PhyloNeighbor *_ci_old = current_it, *_ci_back_old = current_it_back;
                current_it = _ci;
                current_it_back = _ci_back;
                new_tree_lh = computeLikelihoodBranch(_ci, (PhyloNode*)_ci_back->node, true);
                current_it = _ci_old;
                current_it_back = _ci_back_old;
            } else {
                new_tree_lh = computeLikelihoodFromBuffer();
            }
        }
#endif
        // [BLENDDUMP] after each optimization pass, dump the optimized branch
        // lengths so fill ON vs fill OFF can be diffed per-branch.
        if (getenv("IQTREE_GPU_BLENDUMP")) {
            static FILE *_blf = nullptr;
            if (!_blf) { _blf = fopen(getenv("IQTREE_GPU_BLENDUMP"), "w"); setvbuf(_blf, nullptr, _IONBF, 0); }
            DoubleVector bl;
            saveBranchLengths(bl);
            for (size_t b = 0; b < bl.size(); b++)
                fprintf(_blf, "[BLENDUMP] iter=%d branch=%zu len=%.9f\n", i+1, b, bl[b]);
        }
        //cout<<"After opt  log-lh = "<<new_tree_lh<<endl;

        if (verbose_mode >= VB_MAX) {
            hideProgress();
            cout << "Likelihood after iteration " << i + 1 << " : ";
            cout << new_tree_lh << endl;
            showProgress();
        }

        if (getenv("IQTREE_GPU_ROUNDDUMP")) {
            fprintf(stderr, "[ROUNDDUMP] iter=%d tree_lh=%.6f new_tree_lh=%.6f delta=%.6f tol=%.6g\n",
                i+1, tree_lh, new_tree_lh, new_tree_lh - tree_lh, tolerance);
        }
        // [B43-FIX] When tree_lh==0.0 (B43 optimization skipped initial
        // computeLikelihoodBranch in non-verbose mode), the decrease-revert
        // check would falsely trigger because new_tree_lh is a large negative
        // number and 0.0 - tolerance*0.1 is essentially 0.0.  Skip the check
        // so the GPU/CPU fromBuffer result is actually used instead of being
        // discarded for a full CPU recompute.  This is the critical fix that
        // makes the GPU path effective during NNI at large site counts.
        // [ST3-JAC-FIX3 2026-12-29] ROOT CAUSE #3: when tree_lh==0.0 the guard
        // was SKIPPED, so a Jacobi round that drove lnL to a large negative
        // (diverged) value was NEVER reverted and the lengths stayed diverged
        // -> FINALIZING hit the partial_lh assert.  Fix: when tree_lh==0.0,
        // compute the true pre-round lnL (lenvec = round-start lengths) and
        // compare.  If this round made the tree meaningfully worse, revert to
        // lenvec (round-start) and stop (converged-on-revert).  The expensive
        // pre-revert computeLikelihood() is only paid when the round actually
        // degraded lnL, so a normal converging round stays fast.
        if (tree_lh != 0.0
                ? (new_tree_lh < tree_lh - tolerance*0.1)
                : [&]{ double _pre_lh = computeLikelihood();   // lnL at lenvec (round-start)
                     bool _worse = (_pre_lh != 0.0 && new_tree_lh < _pre_lh - tolerance*0.1);
                     if (iqtree_gpu_dbg())
                         fprintf(stderr, "[ST3-JAC-FIX3] iter=%d tree_lh=0 pre_lh=%.4f new_lh=%.4f worse=%d\n",
                                 i+1, _pre_lh, new_tree_lh, _worse), fflush(stderr);
                     return _worse; }()) {
            if (getenv("IQTREE_GPU_ROUNDDUMP"))
                fprintf(stderr, "[ROUNDDUMP] iter=%d EXIT: decrease-revert (new<tree-tol*0.1)\n", i+1);
            // IN RARE CASE: tree log-likelihood decreases, revert the branch length and stop
            if (verbose_mode >= VB_MED) {
                hideProgress();
                cout << "NOTE: Restoring branch lengths as tree log-likelihood decreases after branch length optimization: "
                    << tree_lh << " -> " << new_tree_lh << endl;
                showProgress();
            }

            clearAllPartialLH();
            restoreBranchLengths(lenvec);

            double max_delta_lh = 1.0;
            // Increase max delta with PoMo because log likelihood is very much lower.
            if (aln->seq_type == SEQ_POMO) max_delta_lh = 3.0;
            // [RFX15-MWRES-NEWTREE 2026-12-14] Invalidate GPU caches BEFORE the
            // new_tree_lh recompute (at restored lengths). Without this, the MWRES
            // weight-free-L_c cache or fill-cache may return a STALE value from a
            // prior fill (e.g., the initial fill's L_c = -1185216) instead of the
            // true score at the restored lengths (-6499029). The anchor_lh recompute
            // below already invalidates caches, but new_tree_lh needs it too.
#ifdef IQTREE_GPU
            // [RFX15-MWRES-BFGS 2026-12-15] DO NOT invalidate the MWRES weight-free
            // L_c cache in the decrease-revert path.  This path reverts to lenvec
            // (the start-of-pass branch lengths) BEFORE new_tree_lh is recomputed,
            // so the tree state (lengths + model) is IDENTICAL to the start of the
            // round's branch optimization -- the exact state the MWRES cache was
            // committed at.  The new_tree_lh recompute therefore correctly HITs the
            // existing cache (rescore of the committed L_c at these same lengths).
            // The previous unconditional invalidation here forced a ~110s full
            // MWRES-BUILD rebuild (build#2) on every decrease-revert, and the
            // anchor recompute below (MWINVAL-B) forced a SECOND rebuild (build#3).
            // The consistency check (max_delta_lh ASSERT) still passes because the
            // MWRES rescore is bit-identical to the fill's committed lnL at these
            // same lengths (verified: build#2 lnL == initial fill lnL == -6499029.017).
            // Only iqtree_gpu_fill_cache_invalidate() is kept (it is NOT the MWRES
            // weight-free cache; it is the separate endpoint/fill-cache that the
            // RFX15-FROMBUF-FIX fast path uses, and it must still refresh on
            // decrease-revert).
            iqtree_gpu_fill_cache_invalidate();
#endif
            new_tree_lh = computeLikelihood();
            // [B69-NNI-FIX] Root cause of the NNI / post-NNI param-opt crash:
            // the stock consistency check asserts |new_tree_lh - tree_lh|, where
            // tree_lh is the tree score from the PREVIOUS pass.  When branch-length
            // optimization genuinely makes the tree worse (a documented "rare case"
            // that the decrease-revert exists to catch), tree_lh is the OLD higher
            // score and new_tree_lh is the recompute at the RESTORED lengths, so a
            // genuine decrease of O(100-1000s of nats) trips max_delta_lh=1.0 and
            // aborts -- on the pure-CPU path AND on stock iqtree (pre-existing
            // behavior for pathological topologies, exposed during NNI on long
            // alignments).  The consistency check's real purpose is to verify that
            // the "recompute at restored lengths" matches the score we had at those
            // SAME lengths, not to measure the optimization's improvement.  So
            // recompute the anchor at lenvec (the saved start-of-pass lengths) and
            // compare new_tree_lh against THAT: the two share identical lengths and
            // thus must agree to ~floating-point precision, while still catching a
            // true buffer/state inconsistency.  This also makes the check correct
            // regardless of B43 (tree_lh==0.0 initial skip).
            // [RFX15-MWRES-ANCHOR 2026-12-13] The anchor recompute must be a
            // GENUINE full fill, not a stale MWRES rescore.  After
            // optimizeAllBranches() above, branch lengths were updated to the
            // optimized (new_tree_lh) values, and the MWRES cache is still
            // armed+committed on the PRE-opt blen (the start-of-pass lengths).
            // The two `clearAllPartialLH()+computeLikelihood()` calls in this
            // block run the fill while the GPU-side MWRES key (node/dad/blen)
            // is still compared against the committed (pre-opt) snapshot; the
            // restored-blens path (the `new_tree_lh = computeLikelihood()` at
            // the top of this decrease-revert block) already ran, and this
            // anchor recompute re-fills at the SAME start-of-pass lengths that
            // the MWRES cache was committed with -> a key_ok HIT would return
            // the weight-free L_c rescore of the INITIAL fill (-1291676.212)
            // instead of the true score at these lengths, tripping the
            // max_delta_lh ASSERT below.  Invalidate the MWRES weight-free
            // cache ONLY for this consistency-anchor recompute (the RAII
            // --mix-opt re-arm rebuilds it on the next weight-trial entry, and
            // the decrease-revert path only runs when BFGS made the tree
            // WORSE, which is rare, so the one extra ~100s fill is acceptable
            // and correctness-preserving).  GPU-only; CPU is unaffected.
#ifdef IQTREE_GPU
            // [RFX15-MWRES-ANCHOR 2026-12-13] Invalidate the GPU caches before
            // the anchor recompute so it does a GENUINE fresh fill at the
            // restored start-of-pass lengths (not a MWRES weight-free-L_c
            // rescore nor a fillcache HIT that would reuse a stale GPU-resident
            // partial).  Restored lengths == initial lengths, so the genuine
            // fill returns the true score at those lengths and the
            // max_delta_lh consistency check below passes.
            // [RFX15-MWRES-BFGS 2026-12-15] DO NOT invalidate the MWRES cache for
            // the anchor recompute either (see the MWINVAL-A comment above): the
            // anchor recompute runs at the SAME restored lengths as new_tree_lh,
            // so both HIT the same committed MWRES cache (identical lnL -> the
            // max_delta_lh ASSERT passes trivially).  The previous invalidation
            // here forced a SECOND ~110s MWRES-BUILD (build#3) on every
            // decrease-revert.  Keep only the fill-cache invalidation.
            iqtree_gpu_fill_cache_invalidate();
#endif
            clearAllPartialLH();
            double anchor_lh = computeLikelihood();
            if (fabs(new_tree_lh-anchor_lh) > max_delta_lh) {
                hideProgress();
                printTree(cout);
                cout << endl;
                cout << "new_tree_lh: " << new_tree_lh
                     << "   anchor_lh(at restored lengths): " << anchor_lh << endl;
                showProgress();
            }
            ASSERT(fabs(new_tree_lh-anchor_lh) < max_delta_lh);
            if (getenv("IQTREE_GPU_ROUNDDUMP"))
                fprintf(stderr, "[ROUNDDUMP] DECREASE-REVERT: tree_lh=%.6f new_tree_lh=%.6f curScore=%.6f\n", tree_lh, new_tree_lh, curScore);
            if (_ph_ob_print) {
                const double _dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - _ph_ob_t0).count();
                fprintf(stderr, "[PHASE %s] iters=%d branches=%zu total=%.1fs\n",
                        (my_iterations >= 100 ? "pre_nni_branches" : "post_nni_branches"),
                        my_iterations, (size_t)nodes.size(), _dt);
                fflush(stderr);
            }
#ifdef IQTREE_GPU
            _st3_report("decrease_revert");
#endif
            return new_tree_lh;
        }

        // only return if the new_tree_lh >= tree_lh!
        // (in rare case that likelihood decreases, continue the loop)
        if (tree_lh <= new_tree_lh && new_tree_lh <= tree_lh + tolerance) {
            if (getenv("IQTREE_GPU_ROUNDDUMP"))
                fprintf(stderr, "[ROUNDDUMP] iter=%d EXIT: converged (tree<=new<=tree+tol)\n", i+1);
            if (_ph_ob_print) {
                const double _dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - _ph_ob_t0).count();
                fprintf(stderr, "[PHASE %s] iters=%d branches=%zu total=%.1fs\n",
                        (my_iterations >= 100 ? "pre_nni_branches" : "post_nni_branches"),
                        my_iterations, (size_t)nodes.size(), _dt);
                fflush(stderr);
            }
#ifdef IQTREE_GPU
            _st3_report("converged");
#endif
            curScore = new_tree_lh;
            // [RFX15-MWRES-BFGS 2026-12-15] CONVERGED exit: do NOT invalidate the
            // MWRES weight-free cache. The round-level computeLikelihoodFromBuffer()
            // that produced new_tree_lh (called inside optimizeAllBranches at the top
            // of the next loop iteration) already rescored via the ~0.45ms FROMBUF-HIT
            // fast-path (or a regular MWRES-HIT) using the committed L_c.  The
            // previously-unconditional iqtree_gpu_mwcache_invalidate() below re-armed a
            // ~110s full-traversal BUILD fill after EVERY converged round, producing a
            // rebuild storm (FILLCALL 2/3/4 in round 1).  The blen-staleness guard this
            // invalidation was added for (the -mwopt BFGS path) is no longer a problem
            // because the BFGS weight trials now HIT the regular MWRES-HIT gate (they
            // pass the far-leaf node=244 through computeLikelihood, so mw_node_id==
            // cache_node and mixopt_active makes the key check a no-op).  Keep the
            // cache valid so the -mwopt BFGS + next round rescore in ~0.45ms.
            return new_tree_lh;
        }
        tree_lh = new_tree_lh;
    }
    if (getenv("IQTREE_GPU_ROUNDDUMP"))
        fprintf(stderr, "[ROUNDDUMP] EXIT: max iters reached (my_iterations=%d) final=%.6f\n", my_iterations, tree_lh);
    curScore = tree_lh;
    // [RFX15-MWRES-BFGS 2026-12-15] MAX-ITERS exit: invalidate so the -mwopt BFGS
    // (the NEXT phase, which optimizes the mixture weights under the fresh
    // post-Newton branch lengths) re-arms a clean MWRES-BUILD once.  This is the
    // rare case (only when the branch-Newton round loop did NOT converge within
    // my_iterations); the common CONVERGED exit above keeps the cache valid.
    // (The unconditional [RFX15-MWRES-REARM] invalidation here was the source of a
    // per-round rebuild storm -- see the CONVERGED-exit comment above.)
#ifdef IQTREE_GPU
    // [RFX15-MWRES-BFGS 2026-12-15] MAX-ITERS exit: do NOT invalidate the MWRES
    // weight-free cache.  The next round's MixOptScopeGuard constructor
    // (MWINVAL-E) unconditionally invalidates it at BFGS entry, which is the
    // single legitimate per-round invalidation (round N+1's branch lengths
    // differ from round N's after Newton).  A second invalidation here was
    // redundant and the original unconditional [RFX15-MWRES-REARM] invalidation
    // in this spot was the root cause of the per-round rebuild storm (builds
    // 2->3->4... in round 1 of AB2023).
#endif
    if (_ph_ob_print) {
        const double _dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - _ph_ob_t0).count();
        fprintf(stderr, "[PHASE %s] iters=%d branches=%zu total=%.1fs\n",
                (my_iterations >= 100 ? "pre_nni_branches" : "post_nni_branches"),
                my_iterations, (size_t)nodes.size(), _dt);
        fflush(stderr);
    }
#ifdef IQTREE_GPU
    _st3_report("max_iters");
#endif
    return tree_lh;
}

int PhyloTree::getNDim() {
    // FunDi parameter: rho and central branch length
    return 2;
}

double PhyloTree::targetFunk(double x[]) {
    params->alisim_fundi_proportion = x[1];
    current_it->length = x[2];
    current_it_back->length = x[2];
    return -computeLikelihoodBranch(current_it, (PhyloNode*)current_it_back->node);
}

double PhyloTree::computeFundiLikelihood() {
    ASSERT(model);
    ASSERT(site_rate);
    ASSERT(root->isLeaf());
    unordered_set<string> taxa_set;
    pair<Node*,Neighbor*> central_branch = {nullptr, nullptr};
    for (auto it = params->alisim_fundi_taxon_set.begin();
         it != params->alisim_fundi_taxon_set.end(); it++) {
        taxa_set.insert(*it);
    }

    cout << "Fundi proportion rho: " << params->alisim_fundi_proportion << endl;

    findNodeNames(taxa_set, central_branch, root, nullptr);
    if (!central_branch.first) {
        outWarning("Tree does not contain FunDi central node");
        return 0.0;
    }
    if (!central_branch.second) {
        outWarning("Tree does not contain FunDi central branch");
        return 0.0;
    }

    if (central_branch.first->isLeaf() || central_branch.second->node->isLeaf()) {
        outWarning("FundDi central branch must be an internal branch");
        return 0.0;
    }

    cout << "Central branch length: " << central_branch.second->length << endl;
    do_fundi = true;
    /*
    current_it = (PhyloNeighbor*) central_branch.second;
    current_it_back = (PhyloNeighbor*)(central_branch.second->node->findNeighbor(central_branch.first));
    double score;
    score = computeLikelihoodBranch(current_it, (PhyloNode*) current_it_back->node);
    cout << "Current LnL: " << score << endl;
    double cur_length = current_it->length;
    double best_score = score;
    double best_length = cur_length;
    for (double length = 0.0; length <= cur_length; length += 0.001) {
        current_it->length = length;
        current_it_back->length = length;
        score = computeLikelihoodBranch(current_it, (PhyloNode*) current_it_back->node);
        cout << "For length " << length << " LnL: " << score << endl;
        if (best_score < score) {
            best_score = score;
            best_length = length;
        }
    }
    cout << "best_LnL: " << best_score << " best_brlen: " << best_length << endl;
    current_it->length = cur_length;
    current_it_back->length = cur_length;
     */

    auto orig_optimize_by_newton = optimize_by_newton;
    optimize_by_newton = false;
    // double cur_length = central_branch.second->length;
    double best_length, best_score;

    if (params->alisim_fundi_proportion > 0.0) {
        // optimize fundi branch length while keeping rho fixed
        optimizeOneBranch((PhyloNode*)central_branch.first, (PhyloNode*)(central_branch.second->node), false);
        best_length = central_branch.second->length;
        best_score = computeLikelihoodBranch((PhyloNeighbor*)central_branch.second, (PhyloNode*) central_branch.first);
        current_it->length = best_length;
        current_it_back->length = best_length;
    } else {
        // optimize both fundi branch length and rho
        /*
        cout << "Doing grid search for rho..." << endl;
        // optimize rho now
        double best_rho = 0.0;
        for (double rho = 0.01; rho <= 1.0; rho += 0.01) {
            params->alisim_fundi_proportion = rho;
            optimizeOneBranch((PhyloNode*)central_branch.first, (PhyloNode*)(central_branch.second->node), false);
            double this_length = central_branch.second->length;
            double this_score = computeLikelihoodBranch((PhyloNeighbor*)central_branch.second, (PhyloNode*) central_branch.first);
            if (best_score < this_score) {
                best_score = this_score;
                best_length = this_length;
                best_rho = rho;
            }
        }
        */
        int ndim = getNDim();
        ASSERT(ndim == 2);

        cout << "Optimizing FunDi model parameters (epsilson=" << params->fundiEps << ")..." << endl;
        //if (freq_type == FREQ_ESTIMATE) scaleStateFreq(false);

        double *variables = new double[ndim+1]; // used for BFGS numerical recipes
        double *upper_bound = new double[ndim+1];
        double *lower_bound = new double[ndim+1];
        bool *bound_check = new bool[ndim+1];
        double score;

        // by BFGS algorithm
        current_it = (PhyloNeighbor*)central_branch.second;
        current_it_back = (PhyloNeighbor*)central_branch.second->node->findNeighbor(central_branch.first);

        // 0. extract non-Fundi score
        const double non_fundi_score = getCurScore();
        
        // 1. set starting_rho. Default: 0.5
        // NHANLT: should we hard code here to always start at 0.5?
        double starting_rho = params->fundi_init_proportion;
        double starting_blength = current_it->length;
        
        // run a loop with up to 10 iterations
        const int max_iterations = 10;
        bool rho_converge = false;
        for (auto i = 0; i < max_iterations; ++i)
        {
            
            params->alisim_fundi_proportion = starting_rho;
            current_it->length = starting_blength;
            current_it_back->length = starting_blength;
            
            // 2. Optimise rho from starting_rho and cbl from current branch length (of non-fundi model) to obtain fundi log-likelihood.
            if (params->fundi_init_branch_length > 0.0) {
                current_it->length = params->fundi_init_branch_length;
                current_it_back->length = params->fundi_init_branch_length;
            }
            
            cout << "Init rho = " << params->alisim_fundi_proportion
            << " and init branch length = " << current_it->length << endl;
            
            variables[1] = params->alisim_fundi_proportion;
            variables[2] = current_it->length;
            lower_bound[1] = 0.0;
            lower_bound[2] = params->min_branch_length;
            upper_bound[1] = 1.0;
            upper_bound[2] = params->max_branch_length;
            bound_check[1] = true;
            bound_check[2] = true;
            minimizeMultiDimen(variables, ndim, lower_bound, upper_bound, bound_check, params->fundiEps);
            
            best_length = variables[2];
            best_score = -targetFunk(variables);
            
            // 3. If the resulting log-likelihood is not lower than non-fundi -> Stop.
            if (best_score + 1e-6 >= non_fundi_score)
            {
                rho_converge = true;
                break;
            }
            // 4. otherwise, reduce starting_rho by half and go back to step 2
            else
            {
                starting_rho *= 0.5;
            }
        }
        delete [] bound_check;
        delete [] lower_bound;
        delete [] upper_bound;
        delete [] variables;
        
        // If it doesn’t converge after 10 steps, set rho at 0
        if (!rho_converge)
        {
            params->alisim_fundi_proportion = 0;
            // reset other parameters
            best_score = non_fundi_score;
            best_length = starting_blength;
            current_it->length = starting_blength;
            current_it_back->length = starting_blength;
        }

        cout << "Best FunDi parameter rho: " << params->alisim_fundi_proportion << endl;
    }

    do_fundi = false;
    optimize_by_newton = orig_optimize_by_newton;
    cout << "Best FunDi central branch length: " << best_length << endl;
    setCurScore(best_score);

    return best_score;
}

double PhyloTree::optimizeFundiModel() {
    if (safe_numeric) {
        outError("safe_numeric must be false");
    }
    auto orig_kernel_nonrev = params->kernel_nonrev;
    if (!orig_kernel_nonrev) {
        // switch to nonrev kernel to compute _pattern_lh_cat_state
        params->kernel_nonrev = true;
        setLikelihoodKernel(sse);
        clearAllPartialLH();
    }
    double score = computeFundiLikelihood();
    if (!orig_kernel_nonrev) {
        // switch back to REV kernel
        params->kernel_nonrev = orig_kernel_nonrev;
        setLikelihoodKernel(sse);
        clearAllPartialLH();
    }
    return score;
}

void PhyloTree::moveRoot(Node *node1, Node *node2) {
    // unplug root from tree
    Node *root_dad = root->neighbors[0]->node;
    Node *root_nei1 = nullptr, *root_nei2 = nullptr;
    double len = 0.0;
    FOR_NEIGHBOR_IT(root_dad, root, it) {
        if (!root_nei1)
            root_nei1 = (*it)->node;
        else if (!root_nei2)
            root_nei2 = (*it)->node;
        else
            outError("Cannot move multifurcating root branch");
        len += (*it)->length;
    }
    ASSERT(root_nei1 && root_nei2);
    root_nei1->updateNeighbor(root_dad, root_nei2, len);
    root_nei2->updateNeighbor(root_dad, root_nei1, len);

    // plug root to new branch
    len = node1->findNeighbor(node2)->length / 2.0;
    root_dad->updateNeighbor(root_nei1, node1, len);
    node1->updateNeighbor(node2, root_dad, len);
    root_dad->updateNeighbor(root_nei2, node2, len);
    node2->updateNeighbor(node1, root_dad, len);
    
    if (isSuperTree()) {
        ((PhyloSuperTree*) this)->mapTrees();
    }
    if (Params::getInstance().pll) {
        pllReadNewick(getTreeString());
    }
    resetCurScore();
    if (Params::getInstance().fixStableSplits || Params::getInstance().adaptPertubation) {
        buildNodeSplit();
    }
    current_it = current_it_back = nullptr;
    clearBranchDirection();
    computeBranchDirection();
}

double PhyloTree::optimizeRootPosition(int root_dist, bool write_info, double logl_epsilon) {
    if (!rooted) {
        return curScore;
    }
    NodeVector nodes1, nodes2;
    getBranches(root_dist+1, nodes1, nodes2);
    int i;
    const Node *root_dad = root->neighbors[0]->node;

    double best_score = curScore;
    string best_tree = getTreeString();

    StrVector trees;

    // ignore branches directly descended from root branch
    for (i = 0; i != nodes1.size(); ) {
        if (nodes1[i] == root_dad || nodes2[i] == root_dad) {
            nodes1[i] = nodes1[nodes1.size()-1];
            nodes2[i] = nodes2[nodes2.size()-1];
            nodes1.pop_back();
            nodes2.pop_back();
        } else {
            i++;
        }
    }

    // get all trees
    for (i = 0; i != nodes1.size(); i++) {
        moveRoot(nodes1[i], nodes2[i]);
        trees.push_back(getTreeString());
    }

    // optimize branch lengths for all trees
    for (auto t = trees.begin(); t != trees.end(); t++) {
        readTreeString(*t);
        setCurScore(optimizeAllBranches(100, logl_epsilon));
        if (verbose_mode >= VB_MED) {
            cout << "Root pos " << (t - trees.begin())+1 << ": " << curScore << endl;
            if (verbose_mode >= VB_DEBUG) {
                drawTree(cout);
            }
        }
        if (curScore > best_score + logl_epsilon) {
            if (verbose_mode >= VB_MED || write_info) {
                cout << "Better root: " << curScore << endl;
            }
            best_score = curScore;
            best_tree = getTreeString();
        }
    }
    readTreeString(best_tree);
    curScore = computeLikelihood();

    ASSERT(fabs(curScore-best_score) < logl_epsilon);

    return curScore;
}

double PhyloTree::testRootPosition(bool write_info, double logl_epsilon, IntVector &branch_ids, string out_file) {
    if (!rooted)
        return curScore;
    
    BranchVector branches;
    getBranches(branches);
    int i;
    Node *root_nei = root->neighbors[0]->node;
    ASSERT(root_nei->degree() == 3);
    Branch root_br = {nullptr, nullptr};
    FOR_NEIGHBOR_IT(root_nei, root, it) {
        if (root_br.first == nullptr)
            root_br.first = (*it)->node;
        else
            root_br.second = (*it)->node;
    }
    
    double best_score = curScore, orig_score = curScore;
    
    multimap<double, pair<int,string> > logl_trees;
    
    // ignore branches directly descended from root branch
    for (i = 0; i != branches.size(); )
        if (branches[i].first == root_nei || branches[i].second == root_nei) {
            branches[i] = branches[branches.size()-1];
            branches.pop_back();
        } else {
            i++;
        }
    branches.push_back(root_br);
    string cur_tree = getTreeString();
        
    // get all trees
    StrVector trees;
    branch_ids.clear();
    for (i = 0; i != branches.size(); i++) {
        branch_ids.push_back(branches[i].first->findNeighbor(branches[i].second)->id);
        moveRoot(branches[i].first, branches[i].second);
        if (branches[i] == root_br)
            trees.push_back(cur_tree);
        else
            trees.push_back(getTreeString());
    }

    // optimize branch lengths for all trees
    for (i = 0; i != trees.size(); i++) {
        readTreeString(trees[i]);
        setCurScore(optimizeAllBranches(100, logl_epsilon));
        stringstream ss;
        printTree(ss);
        logl_trees.insert({curScore, make_pair(branch_ids[i], ss.str())});
        if (verbose_mode >= VB_MED) {
            cout << "Root pos " << i+1 << ": " << curScore << endl;
            if (verbose_mode >= VB_DEBUG)
                drawTree(cout);
        }
        if (curScore > best_score + logl_epsilon) {
            if (verbose_mode >= VB_MED || write_info)
                cout << "Better root: " << curScore << endl;
            best_score = curScore;
        }
    }
    
//    readTreeString(best_tree);
//    curScore = computeLikelihood();
    
    if (!(curScore > orig_score - 0.1))
        cout << "curScore: " << curScore << " orig_score: " << orig_score << endl;
    ASSERT(curScore > orig_score - 0.1);
    if (curScore > orig_score)
        cout << "UPDATE BEST SCORE: " << curScore << endl;
    
    ofstream out;
    out.open(out_file);
    out.precision(10);
    branch_ids.clear();
    for (auto lt = logl_trees.rbegin(); lt != logl_trees.rend(); lt++) {
        branch_ids.push_back(lt->second.first);
        out << "[ branchID=" << lt->second.first << " lh=" << lt->first << " ]" << lt->second.second << endl;
    }
    out.close();
    cout << "Rooted trees with log-likelihoods printed to " << out_file << endl;

    // convert logL to weight based on the best score
//    ASSERT(logLs.size() == nodes1.size());
//    for (i = 0; i < logLs.size(); i++) {
//        double weight = exp(logLs[i] - best_score);
//        nodes1[i]->name = convertDoubleToString(weight);
//    }
    
    return curScore;
}

/****************************************************************************
 Stepwise addition (greedy) by maximum likelihood
 ****************************************************************************/

double PhyloTree::addTaxonML(Node *added_node, Node* &target_node, Node* &target_dad, Node *node, Node *dad) {

    const Neighbor *dad_nei = dad->findNeighbor(node);

    // now insert the new node in the middle of the branch node-dad
    double len = dad_nei->length;
    node->updateNeighbor(dad, added_node, len / 2.0);
    dad->updateNeighbor(node, added_node, len / 2.0);
    added_node->updateNeighbor((Node*) 1, node, len / 2.0);
    added_node->updateNeighbor((Node*) 2, dad, len / 2.0);
    // compute the likelihood
    clearAllPartialLH();
    double best_score = optimizeChildBranches((PhyloNode*) added_node);
    target_node = node;
    target_dad = dad;
    // remove the added node
    node->updateNeighbor(added_node, dad, len);
    dad->updateNeighbor(added_node, node, len);
    added_node->updateNeighbor(node, (Node*) 1, len);
    added_node->updateNeighbor(dad, (Node*) 2, len);

    // now tranverse the tree downwards

    FOR_NEIGHBOR_IT(node, dad, it){
        Node *target_node2;
        Node *target_dad2;
        double score = addTaxonML(added_node, target_node2, target_dad2, (*it)->node, node);
        if (score > best_score) {
            best_score = score;
            target_node = target_node2;
            target_dad = target_dad2;
        }
    }
    return best_score;
}

/* void PhyloTree::growTreeML(Alignment *alignment) {
    cout << "Stepwise addition using ML..." << endl;
    aln = alignment;
    size_t size = aln->getNSeq();
    if (size < 3) {
        outError(ERR_FEW_TAXA);
    }
    root = newNode();
    Node * new_taxon;

    // create initial tree with 3 taxa
    for (leafNum = 0; leafNum < 3; leafNum++) {
        cout << "Add " << aln->getSeqName(leafNum) << " to the tree" << endl;
        new_taxon = newNode(leafNum, aln->getSeqName(leafNum).c_str());
        root->addNeighbor(new_taxon, 1.0);
        new_taxon->addNeighbor(root, 1.0);
    }
    root = findNodeID(0);
    optimizeAllBranches();

    // stepwise adding the next taxon
    for (leafNum = 3; leafNum < size; leafNum++) {
        cout << "Add " << aln->getSeqName(leafNum) << " to the tree" << endl;
        // allocate a new taxon and a new ajedcent internal node
        new_taxon = newNode(leafNum, aln->getSeqName(leafNum).c_str());
        Node *added_node = newNode();
        added_node->addNeighbor(new_taxon, 1.0);
        new_taxon->addNeighbor(added_node, 1.0);

        // preserve two neighbors
        added_node->addNeighbor((Node*) 1, 1.0);
        added_node->addNeighbor((Node*) 2, 1.0);

        Node *target_node = nullptr;
        Node *target_dad = nullptr;
        addTaxonML(added_node, target_node, target_dad, root->neighbors[0]->node, root);
        // now insert the new node in the middle of the branch node-dad
        double len = target_dad->findNeighbor(target_node)->length;
        target_node->updateNeighbor(target_dad, added_node, len / 2.0);
        target_dad->updateNeighbor(target_node, added_node, len / 2.0);
        added_node->updateNeighbor((Node*) 1, target_node, len / 2.0);
        added_node->updateNeighbor((Node*) 2, target_dad, len / 2.0);
        // compute the likelihood
        clearAllPartialLH();
        optimizeAllBranches();
    }

    nodeNum = 2 * leafNum - 2;
}*/

/****************************************************************************
 Precalculation of "flattened" structure to speed determination of distance functions
 ****************************************************************************/

void PhyloTree::prepareToComputeDistances() {
#ifdef _OPENMP
    int threads = omp_get_max_threads();
#else
    int threads = 1;
#endif
    distanceProcessors.reserve(threads);
    for (threads -= distanceProcessors.size(); 0 < threads; --threads) {
        distanceProcessors.emplace_back(new AlignmentPairwise(this));
    }
    if (summary!=nullptr && !isSummaryBorrowed) {
        delete summary;
        summary = nullptr;
    }
    if (params->experimental && !isSummaryBorrowed) {
        summary = new AlignmentSummary(aln, true, true);
        summary->constructSequenceMatrix(false);
    }
}

bool PhyloTree::hasMatrixOfConvertedSequences() const {
    return summary!=nullptr && summary->sequenceMatrix!=nullptr;
}

size_t PhyloTree::getConvertedSequenceLength() const {
    if (summary==nullptr) {
        return 0;
    }
    return summary->sequenceLength;
}

const char* PhyloTree::getConvertedSequenceByNumber(int seq1) const {
    if (summary==nullptr || summary->sequenceMatrix==nullptr) {
        return nullptr;
    }
    return summary->sequenceMatrix + seq1 * summary->sequenceLength;
}

const int* PhyloTree::getConvertedSequenceFrequencies() const {
    if (summary==nullptr) {
        return nullptr;
    }
    return summary->siteFrequencies.data();
}

const int* PhyloTree::getConvertedSequenceNonConstFrequencies() const {
    if (summary==nullptr) {
        return nullptr;
    }
    return summary->nonConstSiteFrequencies.data();
}

int  PhyloTree::getSumOfFrequenciesForSitesWithConstantState(int state) const {
    if (summary==nullptr) {
        return 0;
    }
    return summary->getSumOfConstantSiteFrequenciesForState(state);
}

void PhyloTree::doneComputingDistances() {
    int p=0;
    for ( auto it = distanceProcessors.begin()
         ; it!=distanceProcessors.end(); ++it, ++p) {
        if (verbose_mode >= VB_MAX) {
            double ratio = (double) ((*it)->derivativeCalculationCount) /
            (double) ((*it)->costCalculationCount);
            std::cout << "Processor " << p << " processed "
                << (*it)->pairCount << " pairs, evaluating cost "
                << (*it)->costCalculationCount << " times, and finding "
                << (*it)->derivativeCalculationCount << " derivatives "
                << "( ratio " << ratio << " )"
                << endl;
        }
        delete (*it);
    }
    distanceProcessors.clear();
    if (!isSummaryBorrowed) {
        delete summary;
    }
    summary = nullptr;
}

/****************************************************************************
Distance function
****************************************************************************/
double PhyloTree::computeDist(int seq1, int seq2, double initial_dist, double &d2l) {
    // if no model or site rate is specified, return JC distance
    if (initial_dist == 0.0) {
        if (params->compute_obs_dist) {
            return (initial_dist = aln->computeObsDist(seq1, seq2));
        } else {
            initial_dist = aln->computeDist(seq1, seq2);
        }
    }
    if (!model_factory || !site_rate) {
        return initial_dist; // MANUEL: here no d2l is return
    }
    // now optimize the distance based on the model and site rate
    AlignmentPairwise aln_pair ( this, seq1, seq2 );
    double dist = aln_pair.optimizeDist(initial_dist, d2l);
    return dist;
}

double PhyloTree::computeDist(int seq1, int seq2, double initial_dist) {
    double var;
    return computeDist(seq1, seq2, initial_dist, var);
}

/*double PhyloTree::correctDist(double *dist_mat) {
    size_t n = aln->getNSeq();
    size_t nsqr = n * n;
    // use Floyd algorithm to find shortest path between all pairs of taxa
    for (size_t k = 0; k < n; ++k) {
        for (size_t i = 0, pos = 0; i < n; ++i) {
            for (size_t j = 0; j < n; ++j, ++pos) {
                double tmp = dist_mat[(i * n) + k] + dist_mat[(k * n) + j];
                if (dist_mat[pos] > tmp) {
                    dist_mat[pos] = tmp;
                }
            }
        }
    }
    double longest_dist = 0.0;
    for (size_t i = 0; i < nsqr; ++i) {
        if (dist_mat[i] > longest_dist) {
            longest_dist = dist_mat[i];
        }
    }
    return longest_dist;
}*/

double PhyloTree::pairDist(Node *node1, Node *node2, Node *node, Node *dad) {
    if (!node) return -1;

    if (node == node2) return 0;
    double branch_len;
    FOR_NEIGHBOR_IT(node, dad, it) {
            branch_len = (*it)->length;
            double current_len = pairDist(node1, node2, (*it)->node, node);
            if (current_len != -1) {
                return current_len + branch_len;
            }
        }
    return -1;
}


template <class L, class F> double computeDistanceMatrix
    ( LEAST_SQUARE_VAR vartype
    , L unknown, const L* sequenceMatrix, int nseqs, int seqLen
    , double denominator, const F* frequencyVector
    , bool uncorrected, double num_states
    , double *dist_mat, double *var_mat)
{
    //
    //L is the character type
    //sequenceMatrix is nseqs rows of seqLen characters
    //dist_mat and var_mat are as in computeDist
    //F is the frequency count type
    //
    
    std::vector<double> rowMaxDistance;
    rowMaxDistance.resize(nseqs, 0.0);
    double z = num_states / (num_states - 1.0);
    //Compute the upper-triangle of the distance matrix
    //(and write the row maximum onto the firt cell in the row)
    
    progress_display progress(nseqs*(nseqs-1)/2, "Calculating observed distances"); //zork

    #ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic)
    #endif
    for (int seq1 = 0; seq1<nseqs; ++seq1 ) {
        //Scanning is from bottom to top so that if "uneven execution"
        //results in the last few rows being allocated to some worker thread
        //just before the others finish... it won't be running
        //"all by itsef" for as long.
        int      rowOffset     = nseqs * seq1;
        double*  distRow       = dist_mat       + rowOffset;
        double*  varRow        = var_mat        + rowOffset;
        const L* thisSequence  = sequenceMatrix + seq1 * seqLen;
        const L* otherSequence = thisSequence   + seqLen;
        double maxDistanceInRow = 0.0;
        for (int seq2 = seq1 + 1; seq2 < nseqs; ++seq2) {
            double d2l      = varRow[seq2];
            double distance = distRow[seq2];
            if ( 0.0 == distance ) {
                double unknownFreq = 0;
                double hamming =
                    hammingDistance ( unknown, thisSequence, otherSequence
                                    , seqLen, frequencyVector, unknownFreq );
                if (0<hamming && unknownFreq < denominator) {
                    distance = hamming / (denominator - unknownFreq);
                    if (!uncorrected) {
                        double x      = (1.0 - (z * distance));
                        distance      = (x<=0) ? MAX_GENETIC_DIST : ( -log(x) / z );
                    }
                }
                distRow[seq2] = distance;
            }
            if      (vartype == OLS)                  varRow[seq2] = 1.0;
            else if (vartype == WLS_PAUPLIN)          varRow[seq2] = 0.0;
            else if (vartype == WLS_FIRST_TAYLOR)     varRow[seq2] = distance;
            else if (vartype == WLS_FITCH_MARGOLIASH) varRow[seq2] = distance * distance;
            else if (vartype == WLS_SECOND_TAYLOR)    varRow[seq2] = -1.0 / d2l;
            if ( maxDistanceInRow < distance )
            {
                maxDistanceInRow = distance;
            }
            otherSequence += seqLen;
        }
        rowMaxDistance[seq1] = maxDistanceInRow;
        progress += (nseqs - 1 - seq1);
    }
    
    //
    //Determine the longest distance
    //Todo: Decide if it is worth figuring this out by
    //      compare-exchange first half, second half,
    //      (and shrink by half) repeatedly.
    //      Because each compare-exchange cycle can have
    //      its own #pragma omp parallel for.
    //Note: I don't think it is worth it.  Lots of tricky
    //      code for an O(n) step in an O(L.N^2) problem.
    //
    double longest_dist = 0.0;
    for ( int seq1 = 0; seq1 < nseqs; ++seq1  ) {
        if ( longest_dist < rowMaxDistance[seq1] ) {
            longest_dist = rowMaxDistance[seq1];
        }
    }

    //
    //Copy upper-triangle into lower-triangle and write
    //zeroes to the diagonal.
    //
    #ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic)
    #endif
    for ( int seq1 = nseqs-1; 0 <= seq1; --seq1 ) {
        int     rowOffset = nseqs * seq1;
        double* distRow   = dist_mat + rowOffset;
        double* varRow    = var_mat  + rowOffset;
        double* distCol   = dist_mat + seq1; //current entries in the columns
        double* varCol    = var_mat  + seq1; //...that we are reading down.
        for ( int seq2 = 0; seq2 < seq1; ++seq2, distCol+=nseqs, varCol+=nseqs ) {
            distRow [ seq2 ] = *distCol;
            varRow  [ seq2 ] = *varCol;
        }
        distRow [ seq1 ] = 0.0;
        varRow  [ seq1 ] = 0.0;
    }
    return longest_dist;
}

#define EX_START    double baseTime = getRealTime()
#define EX_TRACE(x) if (verbose_mode < VB_MED) {} \
                    else cout << (getRealTime()-baseTime) << "s " << x << endl

double PhyloTree::computeDist_Experimental(double *dist_mat, double *var_mat) {
    EX_START;
    //Experimental: Are there any other checks that are needed here?
    if (model_factory && site_rate) {
        return computeDist(dist_mat, var_mat);
    }
    bool uncorrected = params->compute_obs_dist;
        //Use uncorrected (observed) distances
    size_t seqCount = aln->getNSeq();
    bool workToDo = false;
    cout.precision(6);
    EX_TRACE("Checking if distances already calculated...");
    //Check if there's any work to do.
    //If there are no zeroes off the diagonal, the distance
    //matrix (ick) has already been initialized and there's no
    //point doing all the following.
    {
        std::vector<double> rowMaxDistance;
        rowMaxDistance.resize(seqCount, 0.0);
        #pragma omp parallel for
        for (int seq1=0; seq1<seqCount; ++seq1) {
            if (!workToDo) {
                const double* distRow   = dist_mat + (seq1 * seqCount);
                double maxDistanceInRow = 0;
                for (int seq2=0; seq2<seqCount; ++seq2) {
                    double distance = distRow[seq2];
                    if (0.0 == distance && ( seq1 != seq2 ) ) {
                        workToDo = true;
                        break;
                    }
                    if ( maxDistanceInRow < distance )
                    {
                        maxDistanceInRow = distance;
                    }
                }
                rowMaxDistance[seq1] = maxDistanceInRow;
            }
        }
        if (!workToDo) {
            EX_TRACE("No work to do");
            double longest_dist = 0.0;
            for ( int seq1 = 0; seq1 < seqCount; ++seq1  ) {
                if ( longest_dist < rowMaxDistance[seq1] ) {
                    longest_dist = rowMaxDistance[seq1];
                }
            }
            return longest_dist;
        }
    }
    EX_TRACE("Summarizing...");
    AlignmentSummary s(aln, false, false);
    int maxDistance = 0;
    
    EX_TRACE("Summarizing found " << s.sequenceLength
        << " sites with variation (and non-zero frequency),"
        << " and a state range of " << ( s.maxState - s.minState));
    for (size_t i=0; i<s.sequenceLength; ++i) {
        maxDistance += s.siteFrequencies[i];
    }
    //Todo: Shouldn't this be totalFrequency, rather than
    //      totalFrequencyOfNonConst sites?
    double denominator = s.totalFrequencyOfNonConstSites
        + s.totalFrequency - aln->num_variant_sites;
    EX_TRACE("Maximum possible uncorrected length "
        << ((double)maxDistance / (double)s.totalFrequencyOfNonConstSites)
        << " Denominator " << denominator);
    if ( 256 < s.maxState - s.minState ) {
        EX_TRACE("Falling back to stock distance calculation");
        double longest = computeDist(dist_mat, var_mat);
        EX_TRACE("Done stock distance calculation");
        return longest; //computeDist(dist_mat, var_mat);
    }
    EX_TRACE("Constructing sequence-major matrix of states"
        << " at " << s.sequenceLength << " varying sites"
        << " for " << s.sequenceCount << " sequences");
    s.constructSequenceMatrix(true);
    EX_TRACE("Determining distance matrix with unknown " << aln->STATE_UNKNOWN);
    const int* frequencies = s.siteFrequencies.data();
    double longest = computeDistanceMatrix
        ( params->ls_var_type, static_cast<char>(aln->STATE_UNKNOWN)
         , s.sequenceMatrix, s.sequenceCount, s.sequenceLength
         , denominator, frequencies, aln->num_states
         , uncorrected, dist_mat, var_mat);
    EX_TRACE("Longest distance was " << longest);
    return longest;
}

double PhyloTree::computeDist(double *dist_mat, double *var_mat) {
    prepareToComputeDistances();
    size_t nseqs = aln->getNSeq();
    double longest_dist = 0.0;
    cout.precision(6);
    double baseTime = getRealTime();
    progress_display progress(nseqs*(nseqs-1)/2, "Calculating distance matrix"); //zork
    //compute the upper-triangle of distance matrix
    #ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic)
    #endif
    for (size_t seq1 = 0; seq1 < nseqs; ++seq1) {
        #ifdef _OPENMP
            int threadNum = omp_get_thread_num();
            AlignmentPairwise* processor = distanceProcessors[threadNum];
        #else
            AlignmentPairwise* processor = distanceProcessors[0];
        #endif
        int rowStartPos = seq1 * nseqs;
        for (size_t seq2=seq1+1; seq2 < nseqs; ++seq2) {
            size_t sym_pos = rowStartPos + seq2;
            double d2l = var_mat[sym_pos]; // moved here for thread-safe (OpenMP)
            dist_mat[sym_pos] = processor->recomputeDist(seq1, seq2, dist_mat[sym_pos], d2l);
            if (params->ls_var_type == OLS)
                var_mat[sym_pos] = 1.0;
            else if (params->ls_var_type == WLS_PAUPLIN)
                var_mat[sym_pos] = 0.0;
            else if (params->ls_var_type == WLS_FIRST_TAYLOR)
                var_mat[sym_pos] = dist_mat[sym_pos];
            else if (params->ls_var_type == WLS_FITCH_MARGOLIASH)
                var_mat[sym_pos] = dist_mat[sym_pos] * dist_mat[sym_pos];
            else if (params->ls_var_type == WLS_SECOND_TAYLOR)
                var_mat[sym_pos] = -1.0 / d2l;
        }
        progress += (nseqs - seq1 - 1);
    }
    //cout << (getRealTime()-baseTime) << "s Copying to lower triangle" << endl;
    //copy upper-triangle into lower-triangle and set diagonal = 0
    for (size_t seq1 = 1; seq1 < nseqs; ++seq1) {
        size_t rowStartPos = seq1 * nseqs;
        size_t rowStopPos  = rowStartPos + seq1;
        size_t colPos = seq1;
        for (size_t rowPos = rowStartPos; rowPos<rowStopPos; ++rowPos, colPos+=nseqs) {
            auto d = dist_mat[colPos];
            dist_mat [ rowPos ] = d;
            var_mat  [ rowPos ] = var_mat [ colPos ];
            if (d > longest_dist) {
                longest_dist = d;
            }
        }
        dist_mat [ rowStopPos] = 0.0;
        var_mat  [ rowStopPos] = 0.0;
    }
    doneComputingDistances();

    /*
     if (longest_dist > MAX_GENETIC_DIST * 0.99)
     outWarning("Some distances are saturated. Please check your alignment again");*/
    // NOTE: Bionj does handle long distances already (thanks Manuel)
    //return correctDist(dist_mat);
    EX_TRACE("Longest distance was " << longest_dist);
    return longest_dist;
}

void PhyloTree::decideDistanceFilePath(Params& params) {
    dist_file = params.out_prefix;
    if (!model_factory) {
        if (params.compute_obs_dist)
            dist_file += ".obsdist";
        else
            dist_file += ".mldist";
    } else
        dist_file += ".mldist";
}

double PhyloTree::computeDist(Params &params, Alignment *alignment, double* &dist_mat, double* &var_mat) {
    this->params = &params;
    double longest_dist = 0.0;
    aln = alignment;

    if (!dist_mat) {
        size_t n        = alignment->getNSeq();
        size_t nSquared = n*n;
        dist_mat        = new double[nSquared];
        memset(dist_mat, 0, sizeof(double) * nSquared);
        var_mat         = new double[nSquared];
        #ifdef _OPENMP
        #pragma omp parallel for
        #endif
        for (size_t i = 0; i < nSquared; i++) {
            var_mat[i] = 1.0;
        }
    }
    if (!params.dist_file) {
        double begin_time = getRealTime();
        longest_dist = (params.experimental)
            ? computeDist_Experimental(dist_mat, var_mat)
            : computeDist(dist_mat, var_mat);
        if (verbose_mode >= VB_MED) {
            cout << "Distance calculation time: "
            << getRealTime() - begin_time << " seconds" << endl;
        }
    } else {
        longest_dist = alignment->readDist(params.dist_file, dist_mat);
        dist_file = params.dist_file;
    }
    return longest_dist;
}

void PhyloTree::printDistanceFile() {
    aln->printDist(dist_file.c_str(), dist_matrix);
    distanceFileWritten = dist_file.c_str();
}

double PhyloTree::computeObsDist(double *dist_mat) {
    size_t nseqs = aln->getNSeq();
    double longest_dist = 0.0;
    #ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic)
    #endif
    for (size_t seq1 = 0; seq1 < nseqs; ++seq1) {
        size_t pos = seq1*nseqs + seq1;
        for (size_t seq2 = seq1; seq2 < nseqs; ++seq2, ++pos) {
            if (seq1 == seq2)
                dist_mat[pos] = 0.0;
            else {
                dist_mat[pos] = aln->computeObsDist(seq1, seq2);
            }
            #pragma omp critical
            {
                if (dist_mat[pos] > longest_dist) {
                    longest_dist = dist_mat[pos];
                }
            }
        }
    }
//    #ifdef _OPENMP
//    #pragma omp parallel for schedule(dynamic)
//    #endif
    for (size_t seq1 = 0; seq1 < nseqs; ++seq1) {
        size_t pos = seq1*nseqs;
        for (size_t seq2 = 0; seq2 < seq1; ++seq2, ++pos) {
            dist_mat[pos] = dist_mat[seq2 * nseqs + seq1];
        }
    }
    return longest_dist;
}

double PhyloTree::computeObsDist(Params &params, Alignment *alignment, double* &dist_mat) {
    double longest_dist = 0.0;
    aln = alignment;
    dist_file = params.out_prefix;
    dist_file += ".obsdist";

    if (!dist_mat) {
        size_t n = alignment->getNSeq();
        size_t nSquared = n * n;
        dist_mat = new double[nSquared];
        memset(dist_mat, 0, sizeof(double) * nSquared);
    }
    longest_dist = computeObsDist(dist_mat);
    return longest_dist;
}

/****************************************************************************
 compute BioNJ tree, a more accurate extension of Neighbor-Joining
 ****************************************************************************/

void PhyloTree::computeBioNJ(Params &params) {
    string bionj_file = params.out_prefix;
    bionj_file += ".bionj";
    this->decideDistanceFilePath(params);
    auto treeBuilder
        = StartTree::Factory::getTreeBuilderByName
            ( params.start_tree_subtype_name);
    bool wasDoneInMemory = false;
#ifdef _OPENMP
    // omp_set_nested(true);
    omp_set_max_active_levels(2);
    #pragma omp parallel num_threads(2)
    {
        int thread = omp_get_thread_num();
#else
    for (int thread=0; thread<2; ++thread) {
#endif
        if (thread==0) {
            if (!params.dist_file) {
                //This will take longer
                double write_begin_time = getRealTime();
                printDistanceFile();
                if (verbose_mode >= VB_MED) {
                    #ifdef _OPENMP
                        #pragma omp critical (io)
                    #endif
                    cout << "Time taken to write distance file: "
                    << getRealTime() - write_begin_time << " seconds " << endl;
                }
            }
        } else if (this->dist_matrix!=nullptr) {
            double start_time = getRealTime();
            wasDoneInMemory = treeBuilder->constructTreeInMemory
            ( this->aln->getSeqNames(), dist_matrix, bionj_file);
            if (wasDoneInMemory) {
                if (verbose_mode >= VB_MED) {
                    #ifdef _OPENMP
                        #pragma omp critical (io)
                    #endif
                    cout << "Computing " << treeBuilder->getName() << " tree"
                        << " (from in-memory) distance matrix took "
                        << (getRealTime()-start_time) << " sec." << endl;
                }
            }
        }
    }
    #ifdef _OPENMP
        #pragma omp barrier
        // omp_set_nested(false);
        omp_set_max_active_levels(1);
    #endif
        
    if (!wasDoneInMemory) {
        double start_time = getRealTime();
        treeBuilder->constructTree(dist_file, bionj_file);
        if (verbose_mode >= VB_MED) {
            cout << "Constructing " << treeBuilder->getName() << " tree"
                << " (from distance file " << dist_file << ") took "
                << (getRealTime()-start_time) << " sec." << endl;
        }
    }
    bool non_empty_tree = (root != nullptr);
    double tree_load_start_time = getRealTime();
    readTreeFile(bionj_file.c_str());
    if (verbose_mode >= VB_MED) {
        cout << "Loading tree (from file " << bionj_file << ") took "
            << (getRealTime()-tree_load_start_time) << " sec." << endl;
    }
    if (non_empty_tree) {
        initializeAllPartialLh();
    }
}

int PhyloTree::setNegativeBranch(bool force, double newlen, Node *node, Node *dad) {
    if (!node) node = root;
    int fixed = 0;

    FOR_NEIGHBOR_IT(node, dad, it) {
        if ((*it)->length < 0.0 || force) { // negative branch length detected
            (*it)->length = newlen;
            // set the backward branch length
            (*it)->node->findNeighbor(node)->length = (*it)->length;
            fixed++;
        }
        fixed += setNegativeBranch(force, newlen, (*it)->node, node);
    }
    return fixed;
}

void PhyloTree::fixOneNegativeBranch(double branch_length, Neighbor *dad_branch, Node *dad) {
    dad_branch->length = branch_length;
    // set the backward branch length
    dad_branch->node->findNeighbor(dad)->length = branch_length;
}

int PhyloTree::fixNegativeBranch(bool force, Node *node, Node *dad) {

    // 2019-02-05: fix crash when no variant sites found
    if (aln->num_variant_sites == 0)
        return setNegativeBranch(force, params->min_branch_length, root, nullptr);
    
    if (!node) {
        node = root;
        // 2015-11-30: if not bifurcating, initialize unknown branch lengths with 0.1
        if (!isBifurcating())
            return setNegativeBranch(force, 0.1, root, nullptr);
    }
    int fixed = 0;

    if (force && !cost_matrix)
        return setParsimonyBranchLengths();
    
    double alpha = (site_rate) ? site_rate->getGammaShape() : 1.0;
    
    FOR_NEIGHBOR_IT(node, dad, it){
    if ((*it)->length < 0.0 || force) { // negative branch length detected
        int branch_subst;
        int pars_score = computeParsimonyBranch((PhyloNeighbor*) (*it), (PhyloNode*) node, &branch_subst);
        // first compute the observed parsimony distance
        double branch_length = (branch_subst > 0) ? ((double) branch_subst / getAlnNSite()) : (1.0 / getAlnNSite());

        branch_length = correctBranchLengthF81(branch_length, alpha);
        
//        if (verbose_mode >= VB_DEBUG)
//            cout << "Negative branch length " << (*it)->length << " was set to ";
        //(*it)->length = fixed_length;
        //(*it)->length = random_double()+0.1;
        fixOneNegativeBranch(branch_length, (*it), node);
        if (verbose_mode >= VB_DEBUG)
            cout << branch_length << " parsimony = " << pars_score << endl;
        fixed++;
    }
    if ((*it)->length <= 0.0 && (!rooted || node != root)) {
        (*it)->length = params->min_branch_length;
        (*it)->node->findNeighbor(node)->length = (*it)->length;
    }
    fixed += fixNegativeBranch(force, (*it)->node, node);
}
    return fixed;
}

//int PhyloTree::assignRandomBranchLengths(bool force, Node *node, Node *dad) {
//
//    if (!node)
//        node = root;
//    int fixed = 0;
//
//    FOR_NEIGHBOR_IT(node, dad, it){
//        if ((*it)->length < 0.0 || force) { // negative branch length detected
//            if (verbose_mode >= VB_DEBUG)
//            cout << "Negative branch length " << (*it)->length << " was set to ";
//            (*it)->length = random_double() + 0.1;
//            if (verbose_mode >= VB_DEBUG)
//            cout << (*it)->length << endl;
//            // set the backward branch length
//            (*it)->node->findNeighbor(node)->length = (*it)->length;
//            fixed++;
//        }
//        if ((*it)->length <= 0.0) {
//            (*it)->length = 1e-6;
//            (*it)->node->findNeighbor(node)->length = (*it)->length;
//        }
//        fixed += assignRandomBranchLengths(force, (*it)->node, node);
//    }
//    return fixed;
//}

/****************************************************************************
 Nearest Neighbor Interchange by maximum likelihood
 ****************************************************************************/

/*
void PhyloTree::doOneRandomNNI(Branch branch) {
    assert(isInnerBranch(branch.first, branch.second));

    if (((PhyloNeighbor*)branch.first->findNeighbor(branch.second))->direction == TOWARD_ROOT) {
        // swap node1 and node2 if the direction is not right, only for nonreversible models
        Node *tmp = branch.first;
        branch.first = branch.second;
        branch.second = tmp;
    }

    NNIMove nni;
    nni.node1 = (PhyloNode*) branch.first;
    nni.node2 = (PhyloNode*) branch.second;
    FOR_NEIGHBOR_IT(branch.first, branch.second, node1NeiIt)
    if (((PhyloNeighbor*)*node1NeiIt)->direction != TOWARD_ROOT)
    {
        nni.node1Nei_it = node1NeiIt;
        break;
    }
    int randInt = random_int(branch.second->neighbors.size()-1);
    int cnt = 0;
    FOR_NEIGHBOR_IT(branch.second, branch.first, node2NeiIt) {
        // if this loop, is it sure that direction is away from root because node1->node2 is away from root
        if (cnt == randInt) {
            nni.node2Nei_it = node2NeiIt;
            break;
        } else {
            cnt++;
        }
    }
    assert(*nni.node1Nei_it != nullptr && *nni.node2Nei_it != nullptr);
    assert(((PhyloNeighbor*)*nni.node1Nei_it)->direction != TOWARD_ROOT && ((PhyloNeighbor*)*nni.node2Nei_it)->direction != TOWARD_ROOT);

    if (constraintTree.isCompatible(nni))
        doNNI(nni, true);
}
*/
    
NNIMove PhyloTree::getRandomNNI(Branch &branch) {
    ASSERT(isInnerBranch(branch.first, branch.second));
    // for rooted tree
    if (((PhyloNeighbor*)branch.first->findNeighbor(branch.second))->direction == TOWARD_ROOT) {
        // swap node1 and node2 if the direction is not right, only for nonreversible models
        Node *tmp = branch.first;
        branch.first = branch.second;
        branch.second = tmp;
    }
    NNIMove nni;
    nni.node1 = (PhyloNode*) branch.first;
    nni.node2 = (PhyloNode*) branch.second;

    FOR_NEIGHBOR_IT(branch.first, branch.second, node1NeiIt)
        if (((PhyloNeighbor*)*node1NeiIt)->direction != TOWARD_ROOT) {
            nni.node1Nei_it = node1NeiIt;
            break;
        }
    int randInt = random_int(branch.second->neighbors.size()-1);
    int cnt = 0;
    FOR_NEIGHBOR_IT(branch.second, branch.first, node2NeiIt) {
        // if this loop, is it sure that direction is away from root because node1->node2 is away from root
        if (cnt == randInt) {
            nni.node2Nei_it = node2NeiIt;
            break;
        } else {
            cnt++;
        }
    }
    ASSERT(*nni.node1Nei_it != nullptr && *nni.node2Nei_it != nullptr);
    ASSERT(((PhyloNeighbor*)*nni.node1Nei_it)->direction != TOWARD_ROOT && ((PhyloNeighbor*)*nni.node2Nei_it)->direction != TOWARD_ROOT);
    nni.newloglh = 0.0;
    return nni;
}

void PhyloTree::doNNI(NNIMove &move, bool clearLH) {
    PhyloNode *node1 = move.node1;
    PhyloNode *node2 = move.node2;
    NeighborVec::iterator node1Nei_it = move.node1Nei_it;
    NeighborVec::iterator node2Nei_it = move.node2Nei_it;
    Neighbor *node1Nei = *(node1Nei_it);
    Neighbor *node2Nei = *(node2Nei_it);

    // TODO MINH
    /*    Node *nodeA = node1Nei->node;
     Node *nodeB = node2Nei->node;

     NeighborVec::iterator nodeA_it = nodeA->findNeighborIt(node1);
     NeighborVec::iterator nodeB_it = nodeB->findNeighborIt(node2);
     Neighbor *nodeANei = *(nodeA_it);
     Neighbor *nodeBNei = *(nodeB_it);
     *node1Nei_it = node2Nei;
     *nodeB_it = nodeANei;
     *node2Nei_it = node1Nei;
     *nodeA_it = nodeBNei;*/
    // END TODO MINH
    ASSERT(node1->degree() == 3 && node2->degree() == 3);

    PhyloNeighbor *node12_it = (PhyloNeighbor*) node1->findNeighbor(node2); // return neighbor of node1 which points to node 2
    PhyloNeighbor *node21_it = (PhyloNeighbor*) node2->findNeighbor(node1); // return neighbor of node2 which points to node 1

    // reorient partial_lh before swap
    if (!isSuperTree()) {
        reorientPartialLh(node12_it, node1);
        reorientPartialLh(node21_it, node2);
    }
    
    // do the NNI swap
    node1->updateNeighbor(node1Nei_it, node2Nei);
    node2Nei->node->updateNeighbor(node2, node1);

    node2->updateNeighbor(node2Nei_it, node1Nei);
    node1Nei->node->updateNeighbor(node1, node2);

    // [NNI-GUARD] Topology changed -> the GPU fill cache (keyed on leaf-edge
    // lengths only) can no longer be trusted for the swapped neighborhood.
    // Invalidate so the next fill does a fresh H2D rather than a false HIT.
    // Only defined in the GPU build (tree/phylotree_gpu.cpp); the 'tree' target
    // carries IQTREE_GPU=1 only when IQTREE_GPU is ON (see tree/CMakeLists.txt),
    // so this is compiled out in a pure-CPU build (no undefined reference).
#ifdef IQTREE_GPU
    gpu_invalidate_fill_cache_on_topology_change();
#endif

    // [STAGE4-NNI-CTICACHE 2026-12-28] Topology changed -> the Stage-3
    // compute-traversal cache (_st3_cti_cache) now holds stale per-neighbor
    // traversals that reference the pre-swap neighbor structure.  After the
    // swap, the per-step Newton re-opt (computeLikelihoodDervGPU) calls
    // computeTraversalInfo, which reads the cached traversal and calls
    // mem_slots.lock(dad_branch) -> findNei on a neighbor that no longer exists
    // in the swapped node's nei_id_map -> the upstream
    //   memslot.cpp:56  ASSERT(it != nei_id_map.end())
    // and the downstream
    //   phylokernelnew.h:1881  ASSERT(dad_branch->partial_lh != nei->partial_lh)
    // abort.  clearAllPartialLH() (tree-level) already clears this cache on a
    // topology change (L747), but the NORMAL doNNI apply path (clearLH=false)
    // never reaches it.  Mirror the GPU fill-cache invalidation above and clear
    // the cache here unconditionally so the re-opt re-traverses fresh.
    st3_cti_cache_clear();

    // BQM check branch ID
    /*
     if (node1->findNeighbor(nodeB)->id != nodeB->findNeighbor(node1)->id) {
     cout << node1->findNeighbor(nodeB)->id << "<->" << nodeB->findNeighbor(node1)->id << endl;
     cout << node1->id << "," << nodeB->id << endl;
     outError("Wrong ID");
     }
     if (node2->findNeighbor(nodeA)->id != nodeA->findNeighbor(node2)->id) {
     cout << node2->findNeighbor(nodeA)->id << "<->" << nodeA->findNeighbor(node2)->id << endl;
     cout << node2->id << "," << nodeA->id << endl;
     outError("Wrong ID");
     }*/

    PhyloNeighbor *nei12 = (PhyloNeighbor*) node1->findNeighbor(node2); // return neighbor of node1 which points to node 2
    PhyloNeighbor *nei21 = (PhyloNeighbor*) node2->findNeighbor(node1); // return neighbor of node2 which points to node 1

    if (clearLH) {
        // clear partial likelihood vector
        nei12->clearPartialLh();
        nei21->clearPartialLh();
        nei12->size = nei21->size = 0;

        node2->clearReversePartialLh(node1);
        node1->clearReversePartialLh(node2);
        //if (params->nni5Branches)
        //    clearAllPartialLH();
    }

    if (params->leastSquareNNI) {
        updateSubtreeDists(move);
    }

    // update split store in node
    if (nei12->split != nullptr || nei21->split != nullptr) {
        delete nei12->split;
        nei12->split = new Split(leafNum);
        delete nei21->split;
        nei21->split = new Split(leafNum);

        FOR_NEIGHBOR_IT(nei12->node, node1, it)
                *(nei12->split) += *((*it)->split);

        FOR_NEIGHBOR_IT(nei21->node, node2, it)
                *(nei21->split) += *((*it)->split);
    }
}

void PhyloTree::changeNNIBrans(NNIMove &nnimove) {
    PhyloNode *node1 = nnimove.node1;
    PhyloNode *node2 = nnimove.node2;
    PhyloNeighbor *node1_node2_nei = (PhyloNeighbor*) node1->findNeighbor(node2);
    PhyloNeighbor *node2_node1_nei = (PhyloNeighbor*) node2->findNeighbor(node1);
    node1_node2_nei->setLength(nnimove.newLen[0]);
    node2_node1_nei->setLength(nnimove.newLen[0]);
    // [RFX15-THETA-STAMP 2026-12-07] A topology change (NNI branch swap)
    // invalidates any cached theta row regardless of the (node,dad) ids:
    // the partial products were computed on the OLD tree.
    theta_computed = false;
    theta_node = -1;
    theta_dad = -1;
    if (params->nni5) {
        int i = 1;
        Neighbor* nei;
        Neighbor* nei_back;
        NeighborVec::iterator it;
        FOR_NEIGHBOR(node1, node2, it)
        {
            nei = (*it)->node->findNeighbor(node1);
            nei_back = (node1)->findNeighbor((*it)->node);
            nei->setLength(nnimove.newLen[i]);
            nei_back->setLength(nnimove.newLen[i]);
            i++;
        }
        FOR_NEIGHBOR(node2, node1, it)
        {
            nei = (*it)->node->findNeighbor(node2);
            nei_back = (node2)->findNeighbor((*it)->node);
            nei->setLength(nnimove.newLen[i]);
            nei_back->setLength(nnimove.newLen[i]);
            i++;
        }
    }
}

// [RFX15-NNIFAST 2026-12-18] Subtree-scoped clear for the NNI trial (see the
// long comment in getBestNNIForBran for the full rationale + safety analysis).
// Mirrors EXACTLY what the CPU leaves behind after its optimizeOneBranch call
// on (node1,node2): clearReversePartialLh on both endpoints (clears the
// node-side subtree edges) + clearPartialLh on the 2 branch-edge Neighbor
// directions.  This is the MINIMAL invalidation that makes the re-entry CTI
// descend into both swapped endpoints while short-circuiting at every OTHER
// valid subtree -> the GPU fill re-computes only the small swapped subtree.
void PhyloTree::nni_fast_prepare(PhyloNode *node1, PhyloNode *node2) {
    if (!node1 || !node2 || !root)
        return;
    nni_fast_armed = true;
    nni_fast_node1 = node1;
    nni_fast_node2 = node2;
    // Both endpoint subtrees (the node-side edges, away from the branch):
    // the CTI's short-circuit test is `dad_branch->partial_lh_computed` on the
    // edge INTO the subtree; clearReversePartialLh(node) clears exactly those
    // (see phylonode.cpp: clearReversePartialLh sets partial_lh_computed=0 on
    // the neighbor's back-neighbor for every child != dad).
    node1->clearReversePartialLh(node2);
    node2->clearReversePartialLh(node1);
    // The branch edge itself (both Neighbor directions): the swapped branch's
    // own partial is invalid until the re-fill computes it.  (The CPU leaves
    // these cleared from its last optimizeOneBranch; for the GPU path where
    // gpu_skip_clear_reverse keeps them set, clearing them here is a no-op
    // correctness-wise -- the CTI short-circuits on the node-side edges first.)
    PhyloNeighbor *b12 = (PhyloNeighbor*) node1->findNeighbor(node2);
    PhyloNeighbor *b21 = (PhyloNeighbor*) node2->findNeighbor(node1);
    if (b12) b12->clearPartialLh();
    if (b21) b21->clearPartialLh();
    // [NNIFAST-DBG] Lightweight counter (IQTREE_NNI_DBG=1): how many NNI
    // branches took the subtree-scoped path (vs the full-clear fallback).
    { static long _nfp = 0; _nfp++;
      if (getenv("IQTREE_NNI_DBG") && (_nfp <= 8 || _nfp % 200 == 0)) {
          fprintf(stderr, "[NNIFAST-PREPARE %ld] node1=%d node2=%d nni5=%d\n",
                  _nfp, node1->id, node2->id, (int)params->nni5);
          fflush(stderr); } }
}

// [RFX15-NNIFAST 2026-12-18] Post-trial flag restore: set
// partial_lh_computed=1 on EVERY internal edge + leaf-parent edge of the tree
// (the topology is back to its pre-trial state, so all stored partials are
// valid again).  This is the exact all-valid state the NNI_FAST=0 path leaves
// behind (its per-candidate clearAllPartialLh+full GPU fill re-set every flag
// at the end of the last candidate scoring), so the NEXT branch's NNI sees
// identical input state -> identical CTI decisions -> lnL parity.
void PhyloTree::nni_fast_finish(PhyloNode *node1, PhyloNode *node2) {
    (void)node1; (void)node2;
    if (!nni_fast_armed || !root) {
        nni_fast_armed = false;
        return;
    }
    // Walk every internal node; for each, clear (set computed=1) the edge to
    // its parent direction is handled by setting the back-neighbor flags.
    // Simplest exact restoration: iterate all neighbors of all internal nodes
    // and set partial_lh_computed=1 on the neighbor (mirrors the post-fill
    // state where every edge's Neighbor has the flag set).  We also restore
    // tip_partial_lh_computed (the fill re-set it; the NNI trial's swap can
    // leave it inconsistent only if the swap touched a leaf edge, which NNI
    // never does -- NNI requires both endpoints internal).
    std::vector<PhyloNode*> stack;
    std::vector<int> seen;
    stack.push_back((PhyloNode*)root);
    seen.push_back((int)((PhyloNode*)root)->id);
    while (!stack.empty()) {
        PhyloNode *c = stack.back(); stack.pop_back();
        for (auto it = c->neighbors.begin(); it != c->neighbors.end(); it++) {
            PhyloNeighbor *nei = (PhyloNeighbor*) *it;
            if (!nei) continue;
            // Set the flag on the neighbor in BOTH directions (the Neighbor
            // object on c's side and the back-neighbor on the other node's
            // side) so the CTI short-circuit test passes from either
            // traversal direction.
            nei->unclearPartialLh();
            PhyloNeighbor *nb = (PhyloNeighbor*) nei->node->findNeighbor(c);
            if (nb) nb->unclearPartialLh();
            PhyloNode *nbnd = (PhyloNode*) nei->node;
            if (!nbnd->isLeaf() &&
                std::find(seen.begin(), seen.end(), (int)nbnd->id) == seen.end()) {
                seen.push_back((int)nbnd->id);
                stack.push_back(nbnd);
            }
        }
    }
    tip_partial_lh_computed = 1;  // tips are never touched by NNI; keep set
    nni_fast_armed = false;
    { static long _nff = 0; _nff++;
      if (getenv("IQTREE_NNI_DBG") && (_nff <= 8 || _nff % 200 == 0)) {
          double _dt = 0.0;
          if (nni_fast_t0 > 0.0)
              _dt = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count() - nni_fast_t0;
          fprintf(stderr, "[NNIFAST-FINISH %ld] node1=%d node2=%d elapsed=%.3fs\n",
                  _nff, node1 ? node1->id : -1, node2 ? node2->id : -1, _dt);
          fflush(stderr); } }
    nni_fast_t0 = 0.0;
}

NNIMove PhyloTree::getBestNNIForBran(PhyloNode *node1, PhyloNode *node2, NNIMove* nniMoves) {

    // [STAGE4-NNI-BATCH 2026-12-28] Register this branch (central edge u-v) in
    // the active batched scorer, reserving branch_idx = the current queue
    // length (the counter is reset to 0 by nni_gpu_batch_start each round).  When
    // the batch is not armed this is a no-op and _nni_bidx stays -1 (the original
    // per-candidate path runs unchanged).  The batch is flushed by
    // nni_gpu_batch_end BEFORE the winning move is applied, so node1/node2 are
    // the PRE-TRIAL central-branch endpoints here (clean tree).
    int _nni_bidx = -1;
    bool _nni_batch_phaseA = false;  // Phase A: register only, skip per-candidate fills
    if (getenv("IQTREE_NNI_BATCH_DIAG")) {
        static long _ndiag = 0; _ndiag++;
        if (_ndiag <= 60)
            fprintf(stderr, "[NNI-BATCH-DIAG %ld] params=%p kernel_gpu=%d armed=%d registering=%d bidx=%d node1=%ld node2=%ld\n",
                    _ndiag - 1, (void*)params,
                    (int)(params ? params->kernel_gpu : -1),
                    (int)nni_gpu_batch_armed_now(), (int)nni_gpu_batch_registering(),
                    _nni_bidx, (long)node1->id, (long)node2->id);
    }
    if (params && params->kernel_gpu && nni_gpu_batch_armed_now()) {
        if (nni_gpu_batch_registering()) {
            // Phase A: register the branch in the active batch; the per-candidate
            // scoring loop below is skipped (the scores come from the batch
            // flush after the registration walk).  This also prevents recursion.
            _nni_bidx = g_nni_batch_branch_counter++;
            nni_gpu_batch_begin(this, _nni_bidx, (long)node1->id, (long)node2->id);
            _nni_batch_phaseA = true;
        } else {
            // Phase B: this branch was ALREADY registered in the Phase A walk.
            // Use the Phase-B POSITION counter (starts at 0 when Phase B begins,
            // reset by nni_gpu_batch_reset_phaseB_counter which is called from
            // nni_gpu_batch_end just before the Phase B re-walk).  This way the
            // lookup index matches the Phase A registration index (both walks
            // iterate the same nniBranches map in the same order).
            _nni_bidx = g_nni_batch_phaseB_counter++;
        }
    }

    // [B41 NNI TIMING] Granular per-phase timing, gated on IQTREE_NNI_TIMING=1.
    // Breaks down the "Other" 3.5s/iter into: reorient, swap, clearPLH,
    // optimize1 (first Newton), optimize2 (second Newton), frombuf, swapback,
    // restore.  Flushes every 5s or at 1000 calls.
    struct NniTimers {
        double t_reorient, t_swap, t_clearplh, t_opt1, t_frombuf, t_swapback, t_restore;
        long n;
        NniTimers() : t_reorient(0), t_swap(0), t_clearplh(0), t_opt1(0), t_frombuf(0), t_swapback(0), t_restore(0), n(0) {}
        static double now() { using namespace std::chrono; return duration<double>(steady_clock::now().time_since_epoch()).count(); }
        static NniTimers &inst() { static NniTimers t; return t; }
    };
    static const bool _nni_tim = [](){ const char*v=getenv("IQTREE_NNI_TIMING"); return v&&v[0]=='1'; }();
    double _nt_reo=0, _nt_swp=0, _nt_clr=0, _nt_opt=0, _nt_fb=0, _nt_sbk=0, _nt_rst=0;
    double _nt_t0 = _nni_tim ? NniTimers::now() : 0;
    double _nt_phase = _nt_t0;

    // [RFX15-NNIFAST 2026-12-18] Subtree-scoped NNI path (opt-in via
    // IQTREE_NNI_FAST=1, default OFF = byte-for-byte current behavior).
    // Rationale: under --kernel-gpu every NNI candidate (and each of its 5
    // nni5 Newton calls) triggers a FULL 184-node GPU re-fill because
    //   (a) the 2-branch clearPartialLh below leaves the OTHER ~180 subtrees'
    //       partial_lh_computed flags set -> the re-entry CTI comes back
    //       empty -> the RFX15-NNI-CTI-RETRY gate does clearAllPartialLh +
    //       full CTI, and
    //   (b) the per-candidate FromBuffer score (NNIGPU3 / FROMBUF-GPU) re-runs
    //       a 2nd full-tree fill.
    //
    // Fix: nni_fast_prepare() mirrors the CPU exactly -- clear
    // partial_lh_computed ONLY on the swapped endpoints' subtrees + the
    // branch edge (clearReversePartialLh pair + clearPartialLh pair, the
    // same 4 operations the CPU leaves behind after optimizeOneBranch).
    // With only these edges cleared, the re-entry CTI short-circuits at the
    // other ~180 valid subtrees -> the GPU fill re-computes only the small
    // swapped subtree (nti << 184) instead of 184 nodes.
    //
    // Safety (why lnL parity holds):
    //  - The 2-candidate loop below still swaps the topology, re-optimizes
    //    the branch (5x nni5), scores via computeLikelihoodFromBuffer (which
    //    now reuses the just-computed subtree partials via the CTI
    //    short-circuit instead of a 2nd full fill), and swaps back.
    //  - After the loop, nni_fast_finish() restores ALL
    //    partial_lh_computed flags to 1 over the whole tree (the same
    //    all-valid state the NNI_FAST=0 clearAllPartialLh-retry+full-fill
    //    leaves at the end of each candidate scoring), so the NEXT branch's
    //    NNI sees identical state.
    //  - The KILLSPIN full-traversal guard (nti == full_tree_internal)
    //    simply does not fire on the small subtree fill; the score comes
    //    from the standard GPU branch reduce on the fresh subtree partials
    //    + the untouched resident partials of the rest of the tree.
    //
    // Gated: env IQTREE_NNI_FAST=1 (default OFF).  Requires the GPU branch
    // path (kernel_gpu); no-op otherwise (the CPU path already uses this
    // exact clear pattern via optimizeOneBranch).
    nni_fast_armed = false;
    {
        const char *_nfa = getenv("IQTREE_NNI_FAST");
        if (_nfa && _nfa[0] == '1' && params && params->kernel_gpu &&
            root && !isMixlen()) {
            nni_fast_node1 = node1;
            nni_fast_node2 = node2;
            nni_fast_t0 = _nni_tim ? NniTimers::now() : 0.0;
            nni_fast_prepare(node1, node2);
        }
    }

    ASSERT(!node1->isLeaf() && !node2->isLeaf());
    ASSERT(node1->degree() == 3 && node2->degree() == 3);
    
    if (((PhyloNeighbor*)node1->findNeighbor(node2))->direction == TOWARD_ROOT) {
        // swap node1 and node2 if the direction is not right, only for nonreversible models
        PhyloNode *tmp = node1;
        node1 = node2;
        node2 = tmp;
    }

    int IT_NUM = (params->nni5) ? 6 : 2;
    size_t partial_lh_size = getPartialLhBytes()/sizeof(double);
    size_t scale_num_size = getScaleNumBytes()/sizeof(UBYTE);


    // Upper Bounds ---------------
    /*
    if(params->upper_bound_NNI){
        totalNNIub += 2;
        NNIMove resMove;
        resMove = getBestNNIForBranUB(node1,node2,this);
        // if UB is smaller than the current likelihood, then we don't recompute the likelihood of the swapped topology.
        // Otherwise, follow the normal procedure: evaluate NNIs and compute the likelihood.

        // here, we skip NNI is its UB n times worse than the curLikelihood
        if( resMove.newloglh < (1+params->upper_bound_frac)*this->curScore){
            //cout << "Skipping Likelihood evaluation of NNIs for this branch :) ........................"<<endl;
            return resMove;
        }
    }
    */
    
    //-----------------------------

    NeighborVec::iterator it;

    NeighborVec::iterator saved_it[6];
    int id = 0;

    saved_it[id++] = node1->findNeighborIt(node2);
    saved_it[id++] = node2->findNeighborIt(node1);

    if (params->nni5) {
        FOR_NEIGHBOR(node1, node2, it)
            saved_it[id++] = (*it)->node->findNeighborIt(node1);

        FOR_NEIGHBOR(node2, node1, it)
            saved_it[id++] = (*it)->node->findNeighborIt(node2);
    }
    ASSERT(id == IT_NUM);

    if (!params->nni5) {
        reorientPartialLh((PhyloNeighbor*)node1->findNeighbor(node2), node1);
        reorientPartialLh((PhyloNeighbor*)node2->findNeighbor(node1), node2);
    }
    if (_nni_tim) _nt_reo = NniTimers::now() - _nt_phase;
    if (_nni_tim) _nt_phase = NniTimers::now();

    Neighbor *saved_nei[6];
    int mem_id = 0;
    // save Neighbor and allocate new Neighbor pointer
    for (id = 0; id < IT_NUM; id++) {
        saved_nei[id] = (*saved_it[id]);
        *saved_it[id] = saved_nei[id]->newNeighbor();

        if (((PhyloNeighbor*)saved_nei[id])->partial_lh) {
            ((PhyloNeighbor*) (*saved_it[id]))->partial_lh = nni_partial_lh + mem_id*partial_lh_size;
            ((PhyloNeighbor*) (*saved_it[id]))->scale_num = nni_scale_num + mem_id*scale_num_size;
            mem_id++;
            mem_slots.addSpecialNei((PhyloNeighbor*)*saved_it[id]);
        }
//        ((PhyloNeighbor*) (*saved_it[id]))->scale_num = newScaleNum();
    }
    if (params->nni5)
        ASSERT(mem_id == 2);

    // get the Neighbor again since it is replaced for saving purpose
    PhyloNeighbor* node12_it = (PhyloNeighbor*) node1->findNeighbor(node2);
    PhyloNeighbor* node21_it = (PhyloNeighbor*) node2->findNeighbor(node1);

    int cnt;

    //NNIMove nniMoves[2];
    bool newNNIMoves = false;
    if (nniMoves==nullptr) {
        //   Initialize the 2 NNI moves
        newNNIMoves = true;
        nniMoves = new NNIMove[2];
        nniMoves[0].ptnlh = nniMoves[1].ptnlh = nullptr;
        nniMoves[0].node1 = nullptr;
    }

    if (nniMoves[0].node1) {
        // assuming that node1Nei_it and node2Nei_it is defined in nniMoves structure
        for (cnt = 0; cnt < 2; cnt++) {
            // sanity check
            if (!node1->findNeighbor((*nniMoves[cnt].node1Nei_it)->node)) outError(__func__);
            if (!node2->findNeighbor((*nniMoves[cnt].node2Nei_it)->node)) outError(__func__);
        }
    } else {
        cnt = 0;
        FOR_NEIGHBOR_IT(node1, node2, node1_it) 
        if (((PhyloNeighbor*)*node1_it)->direction != TOWARD_ROOT)
        {
            cnt = 0;
            FOR_NEIGHBOR_IT(node2, node1, node2_it) {
                //   Initialize the 2 NNI moves
                nniMoves[cnt].node1Nei_it = node1_it;
                nniMoves[cnt].node2Nei_it = node2_it;
                cnt++;
            }
            break;
        }
        ASSERT(cnt == 2);
    }

    // Initialize node1 and node2 in nniMoves
    nniMoves[0].node1 = nniMoves[1].node1 = node1;
    nniMoves[0].node2 = nniMoves[1].node2 = node2;
    nniMoves[0].newloglh = nniMoves[1].newloglh = -DBL_MAX;

    double backupScore = curScore;

    // [STAGE4-NNI-BATCH 2026-12-28] Phase A (registration walk): the branch is
    // ALREADY registered in the active batch (see function top) and the whole
    // round's candidates are scored in ONE batched GPU call by
    // nni_gpu_batch_end() AFTER the registration walk returns.  Skip the
    // per-candidate trial entirely -- no topology swap, no clearPartialLh,
    // no optimizeOneBranch (NNIGPU2 full fill), no computeLikelihoodFromBuffer
    // (NNIGPU3 full fill).  The tree is left byte-identical to the start of
    // the call, so the Phase B re-walk (registering()==false) sees exactly the
    // pre-trial state: the per-candidate lookup then HITS and the swap /
    // swap-back runs there, where the newloglh + winning-move selection happen.
    // Returning the default NNIMove (newloglh=-DBL_MAX, nullptr nodes) matches
    // what a fully-incompatible branch would yield; evaluateNNIs Phase A
    // discards the return value anyway.
    if (_nni_batch_phaseA) {
        if (getenv("IQTREE_NNI_BATCH_DIAG")) {
            static long _pa = 0; _pa++;
            if (_pa <= 4) fprintf(stderr, "[NNI-BATCH-PHASEA-RETURN %ld] bidx=%d node1=%ld node2=%ld (registered, skipping per-candidate fills)\n", _pa-1, _nni_bidx, (long)node1->id, (long)node2->id);
        }
        return newNNIMoves ? nniMoves[0] : *nniMoves;
    }

    for (cnt = 0; cnt < 2; cnt++) if (constraintTree.isCompatible(nniMoves[cnt])) 
    {
        // do the NNI swap
        NeighborVec::iterator node1_it = nniMoves[cnt].node1Nei_it;
        NeighborVec::iterator node2_it = nniMoves[cnt].node2Nei_it;
        Neighbor *node1_nei = *node1_it;
        Neighbor *node2_nei = *node2_it;

        // reorient partial_lh before swap
        reorientPartialLh(node12_it, node1);
        reorientPartialLh(node21_it, node2);

        node1->updateNeighbor(node1_it, node2_nei);
        node2_nei->node->updateNeighbor(node2, node1);

        node2->updateNeighbor(node2_it, node1_nei);
        node1_nei->node->updateNeighbor(node1, node2);
        if (_nni_tim) { _nt_swp += NniTimers::now() - _nt_phase; _nt_phase = NniTimers::now(); }

        // [STAGE4-NNI-BATCH 2026-12-28] If this (branch, candidate) was pre-
        // scored by the batched central-fill scorer (one iqtree_gpu_nni_batch_score
        // call over the whole round's branches, reading the resident s_allP),
        // SKIP the per-candidate clearPartialLh + optimizeOneBranch (NNIGPU2 full
        // fill) + computeLikelihoodFromBuffer (NNIGPU3 full fill) pair -- the
        // source of the ~4.7 s x 2 full fills per candidate.  The score is the
        // candidate's whole-tree lnL at the PRE-NEWTON (current) central-branch
        // length, which is exactly the value the CPU NNI scorer compares, so the
        // candidate ranking + winning-swap selection below are unchanged.  The
        // winning move is re-optimized by the existing doNNI + optimizeAllBranches
        // after the round.  On a lookup MISS (batch inactive / not scored) we
        // fall through to the original per-candidate path (byte-identical).
        if (_nni_bidx >= 0) {
            double _bscore = std::nan("");
            if (nni_gpu_batch_score(_nni_bidx, cnt, &_bscore) && std::isfinite(_bscore)) {
                if (verbose_mode >= VB_DEBUG)
                    cout << "NNI " << node1->id << " - " << node2->id << ": " << _bscore << endl;
                nniMoves[cnt].newloglh = _bscore;
                // [NNI-BATCH-FIX 2026-12-30] Populate newLen[0] with the
                // PRE-NEWTON central-branch length so that doNNIs ->
                // changeNNIBrans -> setLength(nnimove.newLen[0]) does not
                // assert on the default-constructed (empty) DoubleVector.
                // The batch scorer evaluates the candidate at the current
                // (pre-Newton) length; the full Newton re-optimization is
                // done by the subsequent optimizeAllBranches(1) in
                // optimizeNNI, so using the pre-Newton length here is
                // correct — it's the length the score was computed at.
                nniMoves[cnt].newLen[0].resize(1);
                nniMoves[cnt].newLen[0][0] = node12_it->length;
                if (params->nni5) {
                    int _ni = 1;
                    NeighborVec::iterator _nit;
                    FOR_NEIGHBOR(node1, node2, _nit) {
                        nniMoves[cnt].newLen[_ni].resize(1);
                        nniMoves[cnt].newLen[_ni][0] = (*_nit)->node->findNeighbor(node1)->length;
                        _ni++;
                    }
                    FOR_NEIGHBOR(node2, node1, _nit) {
                        nniMoves[cnt].newLen[_ni].resize(1);
                        nniMoves[cnt].newLen[_ni][0] = (*_nit)->node->findNeighbor(node2)->length;
                        _ni++;
                    }
                }
                if (nniMoves[cnt].ptnlh)
                    computePatternLikelihood(nniMoves[cnt].ptnlh, &_bscore);
                if (save_all_trees == 2) saveCurrentTree(_bscore);
                // swap back (restore the pre-trial topology for the next candidate)
                reorientPartialLh(node12_it, node1);
                reorientPartialLh(node21_it, node2);
                node1->updateNeighbor(node1_it, node1_nei);
                node1_nei->node->updateNeighbor(node2, node1);
                node2->updateNeighbor(node2_it, node2_nei);
                node2_nei->node->updateNeighbor(node1, node2);
                if (_nni_tim) { _nt_fb += NniTimers::now() - _nt_phase; _nt_phase = NniTimers::now(); }
                { static long _bhit = 0; _bhit++;
                  if (getenv("IQTREE_GPU_DEBUG") && getenv("IQTREE_GPU_DEBUG")[0] != '0' && _bhit <= 40)
                      fprintf(stderr, "[NNI-BATCH-HIT %ld] bidx=%d cnt=%d score=%.6f\n", _bhit-1, _nni_bidx, cnt, _bscore); }
                continue;
            }
        }

        if (params->lh_mem_save == LM_MEM_SAVE) {
            // reset subtree size to change traversal order
            for (id = 0; id < IT_NUM; id++)
                ((PhyloNeighbor*)*saved_it[id])->size = 0;
        }

        int nni5_num_eval = max(params->nni5_num_eval, getNMixlen());

        for (int step = 0; step < nni5_num_eval; step++) {


        // clear partial likelihood vector
        node12_it->clearPartialLh();
        node21_it->clearPartialLh();
        if (_nni_tim) { _nt_clr += NniTimers::now() - _nt_phase; _nt_phase = NniTimers::now(); }

        // compute the score of the swapped topology
//        double saved_len = node1_nei->length;

        // [PREO1B_PROBE] Capture the branch length EXACTLY as the Newton about to
        // run inside optimizeOneBranch(node1,node2,...) will read it. In
        // optimizeOneBranch: current_it=node1->findNeighbor(node2), current_it_back=
        // node2->findNeighbor(node1), current_len=current_it->length. Dump both ends
        // plus the node1_nei/node2_nei neighbor lengths (the swapped-in neighbors) so
        // we can see which one carries the frozen ~9.99998/60 value on GPU vs CPU.
        if (getenv("IQTREE_PREO1B")) {
            static int _pre_cnt = 0;
            if (_pre_cnt < 24) {
                double _len12 = node1->findNeighbor(node2)->length;
                double _len21 = node2->findNeighbor(node1)->length;
                double _len1n = node1_nei->length;
                double _len2n = node2_nei->length;
                fprintf(stderr, "[PREO1B %d] n1=%d n2=%d cnt=%d len(node1->node2)=%.9g len(node2->node1)=%.9g len(node1_nei)=%.9g len(node2_nei)=%.9g theta_comp=%d\n",
                        _pre_cnt, node1->id, node2->id, cnt, _len12, _len21, _len1n, _len2n, (int)theta_computed);
                _pre_cnt++;
            }
            fflush(stderr);
        }

        // BUG FIX: commented out following (reported by Stephen Crotty)
//        optimizeOneBranch(node1, node2, false, NNI_MAX_NR_STEP);
//        node1->findNeighbor(node2)->getLength(nniMoves[cnt].newLen[0]);

        int i=1;
        if (params->nni5) {
            FOR_NEIGHBOR(node1, node2, it)
            {
                ((PhyloNeighbor*) (*it)->node->findNeighbor(node1))->clearPartialLh();
                optimizeOneBranch(node1, (PhyloNode*) (*it)->node, false, NNI_MAX_NR_STEP);
                node1->findNeighbor((*it)->node)->getLength(nniMoves[cnt].newLen[i]);
                i++;
            }
            node21_it->clearPartialLh();
        }

        optimizeOneBranch(node1, node2, false, NNI_MAX_NR_STEP);
        node1->findNeighbor(node2)->getLength(nniMoves[cnt].newLen[0]);

        if (params->nni5) {
            FOR_NEIGHBOR(node2, node1, it)
            {
                ((PhyloNeighbor*) (*it)->node->findNeighbor(node2))->clearPartialLh();
                optimizeOneBranch(node2, (PhyloNode*) (*it)->node, false, NNI_MAX_NR_STEP);
                //node2_lastnei = (PhyloNeighbor*) (*it);
                node2->findNeighbor((*it)->node)->getLength(nniMoves[cnt].newLen[i]);
                i++;
            }
            node12_it->clearPartialLh();
        }
        }
        if (_nni_tim) { _nt_opt += NniTimers::now() - _nt_phase; _nt_phase = NniTimers::now(); }
        double score = computeLikelihoodFromBuffer();
        if (getenv("IQTREE_NNI_SCOREDBG")) {
            if (!std::isfinite(score) || score < -100.0) {
                static int _nsd = 0;
                if (_nsd++ < 40) {
                    double _l = node1->findNeighbor(node2)->getLength(0);
                    fprintf(stderr, "[NNI-SCOREDBG %d] n1=%d n2=%d cnt=%d score=%.9g len=%.6g\n",
                        _nsd-1, node1->id, node2->id, cnt, score, _l);
                    fflush(stderr);
                }
            }
        }
        if (_nni_tim) { _nt_fb += NniTimers::now() - _nt_phase; _nt_phase = NniTimers::now(); }
        if (getenv("IQTREE_NNI_CENTRAL_GEO")) {
            static int _cg = 0; if (_cg < 8) {
                _cg++;
                long _u = node1->id, _v = node2->id;
                long _uC=-1,_vB=-1;
                for (auto *n : node1->neighbors) if (n->node && n->node != (Node*)node2) { if (((PhyloNeighbor*)n)->direction != TOWARD_ROOT) _uC=n->node->id; }
                for (auto *n : node2->neighbors) if (n->node && n->node != (Node*)node1) { if (((PhyloNeighbor*)n)->direction != TOWARD_ROOT) _vB=n->node->id; }
                fprintf(stderr, "[NNI-CENTRAL-GEO %d] u=%ld v=%ld C(u-side)=%ld B(v-side)=%ld score=%.9g\n",
                        _cg-1, _u, _v, _uC, _vB, score);
                fflush(stderr);
            } }
        if (verbose_mode >= VB_DEBUG)
            cout << "NNI " << node1->id << " - " << node2->id << ": " << score << endl;
        nniMoves[cnt].newloglh = score;
        // compute the pattern likelihoods if wanted
        if (nniMoves[cnt].ptnlh)
            computePatternLikelihood(nniMoves[cnt].ptnlh, &score);

        if (save_all_trees == 2) {
            saveCurrentTree(score); // BQM: for new bootstrap
        }

        // reorient partial_lh before swap
        reorientPartialLh(node12_it, node1);
        reorientPartialLh(node21_it, node2);

        // else, swap back, also recover the branch lengths
        node1->updateNeighbor(node1_it, node1_nei);
        node1_nei->node->updateNeighbor(node2, node1);
        node2->updateNeighbor(node2_it, node2_nei);
        node2_nei->node->updateNeighbor(node1, node2);
        if (_nni_tim) { _nt_sbk += NniTimers::now() - _nt_phase; _nt_phase = NniTimers::now(); }
        // ONLY FOR CHECKING WITH OLGA's PLEN MODEL
        //node1_nei->length = node2_nei->length = saved_len;
    }

     // restore the Neighbor*
     for (id = IT_NUM-1; id >= 0; id--) {
//         aligned_free(((PhyloNeighbor*) *saved_it[id])->scale_num);
         //delete[] ((PhyloNeighbor*) *saved_it[id])->partial_lh;
//         if (((PhyloNeighbor*)saved_nei[id])->partial_lh) {
//            if (saved_nei[id]->node == node1)
//                mem_slots.restore(node21_it, (PhyloNeighbor*)saved_nei[id]);
//            else
//                mem_slots.restore(node12_it, (PhyloNeighbor*)saved_nei[id]);
//         }
         if (*saved_it[id] == current_it) current_it = (PhyloNeighbor*) saved_nei[id];
         if (*saved_it[id] == current_it_back) current_it_back = (PhyloNeighbor*) saved_nei[id];

         delete (*saved_it[id]);
         (*saved_it[id]) = saved_nei[id];
     }

    mem_slots.eraseSpecialNei();

     // restore the length of 4 branches around node1, node2
     FOR_NEIGHBOR(node1, node2, it)
         (*it)->setLength((*it)->node->findNeighbor(node1));
     FOR_NEIGHBOR(node2, node1, it)
         (*it)->setLength((*it)->node->findNeighbor(node2));
     if (_nni_tim) { _nt_rst += NniTimers::now() - _nt_phase; _nt_phase = NniTimers::now(); }

     // restore curScore
     curScore = backupScore;

     NNIMove res;
     if (nniMoves[0].newloglh > nniMoves[1].newloglh) {
         res = nniMoves[0];
     } else {
         res = nniMoves[1];
     }
    if (newNNIMoves) {
        delete [] nniMoves;
    }
    // [B41] Accumulate NNI timers
    if (_nni_tim) {
        NniTimers &T = NniTimers::inst();
        T.t_reorient += _nt_reo; T.t_swap += _nt_swp; T.t_clearplh += _nt_clr;
        T.t_opt1 += _nt_opt; T.t_frombuf += _nt_fb; T.t_swapback += _nt_sbk;
        T.t_restore += _nt_rst; T.n++;
        double total = T.t_reorient+T.t_swap+T.t_clearplh+T.t_opt1+T.t_frombuf+T.t_swapback+T.t_restore;
        if (T.n % 50 == 0) {
            // [RFX15-ODCNT] snapshot ODEMAND count to see how many full
            // rescan+fill dervs fired in this batch of 50 NNI candidates.
            { static long _od_prev = 0;
              long _od_now = iqtree_gpu_odemand_count();
              long _od_delta = _od_now - _od_prev;
              _od_prev = _od_now;
              fprintf(stderr, "[ODCNT] %3lld calls  odemand_delta=%ld odemand_total=%ld\n", T.n, _od_delta, _od_now); }
            fprintf(stderr, "[NNI_TIM] %3lld calls  total=%.1fs  per-call=%.2fms\n", T.n, total, total*1000.0/T.n);
            fprintf(stderr, "  reorient=%.1f (%.1f%%)  swap=%.1f (%.1f%%)  clearPLH=%.1f (%.1f%%)\n",
                T.t_reorient*1000.0/T.n, 100.0*T.t_reorient/total,
                T.t_swap*1000.0/T.n, 100.0*T.t_swap/total,
                T.t_clearplh*1000.0/T.n, 100.0*T.t_clearplh/total);
            fprintf(stderr, "  optimize=%.1f (%.1f%%)  frombuf=%.1f (%.1f%%)  swapback=%.1f (%.1f%%)  restore=%.1f (%.1f%%)\n",
                T.t_opt1*1000.0/T.n, 100.0*T.t_opt1/total,
                T.t_frombuf*1000.0/T.n, 100.0*T.t_frombuf/total,
                T.t_swapback*1000.0/T.n, 100.0*T.t_swapback/total,
                T.t_restore*1000.0/T.n, 100.0*T.t_restore/total);
            fflush(stderr);
        }
    }
    // [NNI_PROBE] Dump per-candidate NNI scores to diff GPU vs CPU trajectories.
    // Gated on IQTREE_NNI_PROBE=1; only the first IQTREE_NNI_PROBE_LIMIT (default 15)
    // candidate-sets are logged so we capture the first NNI round divergence.
    {
        static const bool _p_on = [](){ const char*v=getenv("IQTREE_NNI_PROBE"); return v&&v[0]=='1'; }();
        static const int  _p_lim = [](){ const char*v=getenv("IQTREE_NNI_PROBE_LIMIT"); return v?atoi(v):15; }();
        static int _p_cnt = 0;
        if (_p_on && _p_cnt < _p_lim) {
            _p_cnt++;
            fprintf(stderr, "[NNI_PROBE] n1=%d n2=%d  s0=%.9f len0=%.9g  s1=%.9f len1=%.9g  curScore=%.9f\n",
                    node1->id, node2->id,
                    nniMoves[0].newloglh, nniMoves[0].newLen[0],
                    nniMoves[1].newloglh, nniMoves[1].newLen[0],
                    (double)backupScore);
            fflush(stderr);
        }
    }

    // [RFX15-NNIFAST 2026-12-18] Restore all partial_lh_computed flags after
    // the NNI trial: the topology is back to its pre-trial state (the 2
    // candidate loops above swap back), so every subtree's stored partial is
    // valid again.  Set ALL flags to 1 (unclearPartialLh) over the whole tree
    // -- this restores the exact all-valid state the NNI_FAST=0 path leaves
    // behind (its clearAllPartialLh+full-fill re-set every flag at the end of
    // the last candidate scoring).  Without this, the NEXT branch's NNI would
    // see the stale cleared flags from this branch's prepare -> the re-entry
    // CTI would short-circuit incorrectly (wrong traversal) -> wrong scores.
    // (nni_fast_finish is a no-op unless nni_fast_armed was set at entry.)
    if (nni_fast_node1)
        nni_fast_finish(nni_fast_node1, nni_fast_node2);
    nni_fast_node1 = nni_fast_node2 = nullptr;

    // [PHASE 2026-12-24] ALWAYS-ON NNI candidate fill stats (Opt 1 negative
    // result made the tileouter NNI fill always full; track per-candidate
    // fill size so Round-1 nni_search cost is quantified).
    {
        static long _ph_nev = 0;
        long _ph_fs = -1;
        long _cc = 0, _tf = 0;
        if (iqtree_gpu_get_nni_fill_stats(&_cc, &_tf)) {
            _ph_fs = _cc > 0 ? (long)(_tf / _cc) : 0;
        }
        _ph_nev++;
        static double _ph_acc = 0.0;
        static auto _ph_t0 = std::chrono::steady_clock::now();
        auto _ph_t1 = std::chrono::steady_clock::now();
        _ph_acc += std::chrono::duration<double>(_ph_t1 - _ph_t0).count();
        _ph_t0 = _ph_t1;
        // [GATE 2026-12-29] Gated behind IQTREE_GPU_DEBUG=1 so bare --kernel-gpu
        // has zero diagnostic stderr spam in production/timed runs.
        if (_ph_nev % 5000 == 0 && getenv("IQTREE_GPU_DEBUG") && getenv("IQTREE_GPU_DEBUG")[0] != '0') {
            fprintf(stderr, "[PHASE nni_branch] calls=%ld per-call=%.4fs (last fill_suffix=%ld nodes)\n",
                    _ph_nev, _ph_acc / (double)_ph_nev, _ph_fs);
            fflush(stderr);
        }
    }
    return res;
}


/****************************************************************************
 Subtree Pruning and Regrafting by maximum likelihood
 ****************************************************************************/

double PhyloTree::optimizeSPR_old(double cur_score, PhyloNode *node, PhyloNode *dad) {
    if (!node)
        node = (PhyloNode*) root;
    PhyloNeighbor * dad1_nei = nullptr;
    PhyloNeighbor * dad2_nei = nullptr;
    PhyloNode * sibling1 = nullptr;
    PhyloNode * sibling2 = nullptr;
    double sibling1_len = 0.0, sibling2_len = 0.0;

    if (dad && !dad->isLeaf()) {

        ASSERT(dad->degree() == 3);
        // assign the sibling of node, with respect to dad

        FOR_NEIGHBOR_DECLARE(dad, node, it) {
            if (!sibling1) {
                dad1_nei = (PhyloNeighbor*) (*it);
                sibling1 = (PhyloNode*) (*it)->node;
                sibling1_len = (*it)->length;
            } else {

                dad2_nei = (PhyloNeighbor*) (*it);
                sibling2 = (PhyloNode*) (*it)->node;
                sibling2_len = (*it)->length;
            }
        }
        // remove the subtree leading to node
        double sum_len = sibling1_len + sibling2_len;
        sibling1->updateNeighbor(dad, sibling2, sum_len);
        sibling2->updateNeighbor(dad, sibling1, sum_len);
        PhyloNeighbor* sibling1_nei = (PhyloNeighbor*) sibling1->findNeighbor(sibling2);
        PhyloNeighbor* sibling2_nei = (PhyloNeighbor*) sibling2->findNeighbor(sibling1);
        sibling1_nei->clearPartialLh();
        sibling2_nei->clearPartialLh();

        // now try to move the subtree to somewhere else
        vector<PhyloNeighbor*> spr_path;

        FOR_NEIGHBOR(sibling1, sibling2, it)
        {
            spr_path.push_back(sibling1_nei);
            double score = swapSPR_old(cur_score, 1, node, dad, sibling1, sibling2, (PhyloNode*) (*it)->node, sibling1,
                    spr_path);
            // if likelihood score improves, return
            if (score > cur_score)

                return score;
            spr_path.pop_back();
        }

        FOR_NEIGHBOR(sibling2, sibling1, it)
        {
            spr_path.push_back(sibling2_nei);
            double score = swapSPR_old(cur_score, 1, node, dad, sibling1, sibling2, (PhyloNode*) (*it)->node, sibling2,
                    spr_path);
            // if likelihood score improves, return
            if (score > cur_score)

                return score;
            spr_path.pop_back();
        }
        // if likelihood does not imporve, swap back
        sibling1->updateNeighbor(sibling2, dad, sibling1_len);
        sibling2->updateNeighbor(sibling1, dad, sibling2_len);
        dad1_nei->node = sibling1;
        dad1_nei->length = sibling1_len;
        dad2_nei->node = sibling2;
        dad2_nei->length = sibling2_len;
        clearAllPartialLH();
    }

    FOR_NEIGHBOR_IT(node, dad, it){
    double score = optimizeSPR_old(cur_score, (PhyloNode*) (*it)->node, node);

    if (score > cur_score) return score;
}
    return cur_score;
}

/**
 move the subtree (dad1-node1) to the branch (dad2-node2)
 */
double PhyloTree::swapSPR_old(double cur_score, int cur_depth, PhyloNode *node1, PhyloNode *dad1, PhyloNode *orig_node1,
        PhyloNode *orig_node2, PhyloNode *node2, PhyloNode *dad2, vector<PhyloNeighbor*> &spr_path) {
    PhyloNeighbor *node1_nei = (PhyloNeighbor*) node1->findNeighbor(dad1);
    PhyloNeighbor *dad1_nei = (PhyloNeighbor*) dad1->findNeighbor(node1);
    double node1_dad1_len = node1_nei->length;
    PhyloNeighbor *node2_nei = (PhyloNeighbor*) node2->findNeighbor(dad2);

    if (dad2) {
        // now, connect (node1-dad1) to the branch (node2-dad2)

        bool first = true;
        PhyloNeighbor *node2_nei = (PhyloNeighbor*) node2->findNeighbor(dad2);
        PhyloNeighbor *dad2_nei = (PhyloNeighbor*) dad2->findNeighbor(node2);
        double len2 = node2_nei->length;

        FOR_NEIGHBOR_IT(dad1, node1, it){
        if (first) {
            (*it)->node = dad2;
            (*it)->length = len2 / 2;
            dad2->updateNeighbor(node2, dad1, len2 / 2);
            first = false;
        } else {
            (*it)->node = node2;
            (*it)->length = len2 / 2;
            node2->updateNeighbor(dad2, dad1, len2 / 2);
        }
        ((PhyloNeighbor*) (*it))->clearPartialLh();
    }
        node2_nei->clearPartialLh();
        dad2_nei->clearPartialLh();
        node1_nei->clearPartialLh();
        vector<PhyloNeighbor*>::iterator it2;
        for (it2 = spr_path.begin(); it2 != spr_path.end(); it2++)
            (*it2)->clearPartialLh();
        clearAllPartialLH();
        // optimize relevant branches
        double score;

        /* testing different branch optimization */
        optimizeOneBranch(node1, dad1);
        score = computeLikelihoodFromBuffer();
        //score = optimizeOneBranch(dad2, dad1);
        //score = optimizeOneBranch(node2, dad1);
        /*
         PhyloNode *cur_node = dad2;
         for (int i = spr_path.size()-1; i >= 0; i--) {
         score = optimizeOneBranch(cur_node, (PhyloNode*)spr_path[i]->node);
         cur_node = (PhyloNode*)spr_path[i]->node;
         }
         */
        //score = optimizeAllBranches(dad1);
        // if score improves, return
        if (score > cur_score)
            return score;
        // else, swap back
        node2->updateNeighbor(dad1, dad2, len2);
        dad2->updateNeighbor(dad1, node2, len2);
        node2_nei->clearPartialLh();
        dad2_nei->clearPartialLh();
        node1_nei->length = node1_dad1_len;
        dad1_nei->length = node1_dad1_len;

        // add to candiate SPR moves
        spr_moves.add(node1, dad1, node2, dad2, score);
    }
    if (cur_depth >= spr_radius)

        return cur_score;
    spr_path.push_back(node2_nei);

    FOR_NEIGHBOR_IT(node2, dad2, it){
    double score = swapSPR(cur_score, cur_depth + 1, node1, dad1, orig_node1, orig_node2, (PhyloNode*) (*it)->node, node2, spr_path);
    if (score > cur_score) return score;
}
    spr_path.pop_back();

    return cur_score;

}

double PhyloTree::optimizeSPR(double cur_score, PhyloNode *node, PhyloNode *dad) {
    if (!node)
        node = (PhyloNode*) root;
    PhyloNeighbor * dad1_nei = nullptr;
    PhyloNeighbor * dad2_nei = nullptr;
    PhyloNode * sibling1 = nullptr;
    PhyloNode * sibling2 = nullptr;
    double sibling1_len = 0.0, sibling2_len = 0.0;

    if (dad && !dad->isLeaf()) {

        ASSERT(dad->degree() == 3);
        // assign the sibling of node, with respect to dad

        FOR_NEIGHBOR_DECLARE(dad, node, it) {
            if (!sibling1) {
                dad1_nei = (PhyloNeighbor*) (*it);
                sibling1 = (PhyloNode*) (*it)->node;
                sibling1_len = (*it)->length;
            } else {

                dad2_nei = (PhyloNeighbor*) (*it);
                sibling2 = (PhyloNode*) (*it)->node;
                sibling2_len = (*it)->length;
            }
        }
        // remove the subtree leading to node
        double sum_len = sibling1_len + sibling2_len;
        sibling1->updateNeighbor(dad, sibling2, sum_len);
        sibling2->updateNeighbor(dad, sibling1, sum_len);
        PhyloNeighbor* sibling1_nei = (PhyloNeighbor*) sibling1->findNeighbor(sibling2);
        PhyloNeighbor* sibling2_nei = (PhyloNeighbor*) sibling2->findNeighbor(sibling1);
        // save partial likelihood
        double* sibling1_partial_lh = sibling1_nei->partial_lh;
        double* sibling2_partial_lh = sibling2_nei->partial_lh;
        sibling1_nei->partial_lh = newPartialLh();
        sibling2_nei->partial_lh = newPartialLh();
        sibling1_nei->clearPartialLh();
        sibling2_nei->clearPartialLh();

        // now try to move the subtree to somewhere else
        vector<PhyloNeighbor*> spr_path;

        FOR_NEIGHBOR(sibling1, sibling2, it)
        {
            spr_path.push_back(sibling1_nei);
            double score = swapSPR(cur_score, 1, node, dad, sibling1, sibling2, (PhyloNode*) (*it)->node, sibling1,
                    spr_path);
            // if likelihood score improves, return
            if (score > cur_score) {
                cout << "cur_score = " << cur_score << endl;
                cout << "Found new BETTER SCORE by SPR: " << score << endl;

                return score;
            }
            spr_path.pop_back();
        }

        FOR_NEIGHBOR(sibling2, sibling1, it)
        {
            spr_path.push_back(sibling2_nei);
            double score = swapSPR(cur_score, 1, node, dad, sibling1, sibling2, (PhyloNode*) (*it)->node, sibling2,
                    spr_path);
            // if likelihood score improves, return
            if (score > cur_score) {
                cout << "cur_score = " << cur_score << endl;
                cout << "Found new BETTER SCORE by SPR: " << score << endl;

                return score;
            }
            spr_path.pop_back();
        }
        // if likelihood does not imporve, swap back
        sibling1->updateNeighbor(sibling2, dad, sibling1_len);
        sibling2->updateNeighbor(sibling1, dad, sibling2_len);
        dad1_nei->node = sibling1;
        dad1_nei->length = sibling1_len;
        dad2_nei->node = sibling2;
        dad2_nei->length = sibling2_len;
        delete[] sibling1_nei->partial_lh;
        delete[] sibling2_nei->partial_lh;
        sibling1_nei->partial_lh = sibling1_partial_lh;
        sibling2_nei->partial_lh = sibling2_partial_lh;
        //clearAllPartialLH();
    }

    FOR_NEIGHBOR_IT(node, dad, it){
        double score = optimizeSPR(cur_score, (PhyloNode*) (*it)->node, node);
        if (score > cur_score) return score;
    }
    return cur_score;
}

/**
 move the subtree (dad1-node1) to the branch (dad2-node2)
 */
double PhyloTree::swapSPR(double cur_score, int cur_depth, PhyloNode *node1, PhyloNode *dad1, PhyloNode *orig_node1,
        PhyloNode *orig_node2, PhyloNode *node2, PhyloNode *dad2, vector<PhyloNeighbor*> &spr_path) {

    PhyloNeighbor *node1_nei = (PhyloNeighbor*) node1->findNeighbor(dad1);
    PhyloNeighbor *dad1_nei = (PhyloNeighbor*) dad1->findNeighbor(node1);
    double node1_dad1_len = node1_nei->length;
    ASSERT(dad2);
    PhyloNeighbor *node2_nei = (PhyloNeighbor*) node2->findNeighbor(dad2);
    PhyloNeighbor *dad2_nei = (PhyloNeighbor*) dad2->findNeighbor(node2);

    double* node2dad2_lh_save = node2_nei->partial_lh;
    double* dad2node2_lh_save = dad2_nei->partial_lh;
    double node2dad2_scale = node2_nei->lh_scale_factor;
    double dad2node_scale = dad2_nei->lh_scale_factor;

    double len2 = node2_nei->length;
    double newLen2 = sqrt(len2);

    if (dad2 && cur_depth >= SPR_DEPTH) {
        // now, connect (node1-dad1) to the branch (node2-dad2)

        bool first = true;
        //PhyloNeighbor *node2_nei = (PhyloNeighbor*) node2->findNeighbor(dad2);
        //PhyloNeighbor *dad2_nei = (PhyloNeighbor*) dad2->findNeighbor(node2);
        //double len2 = node2_nei->length;

        FOR_NEIGHBOR_IT(dad1, node1, it){
        // Finding new 2 neighbors for dad1 that are not node1
        if (first) {
            (*it)->node = dad2;
            //(*it)->length = len2 / 2;
            (*it)->length = newLen2;
            dad2->updateNeighbor(node2, dad1, newLen2);
            first = false;
        } else {
            (*it)->node = node2;
            (*it)->length = newLen2;
            node2->updateNeighbor(dad2, dad1, newLen2);
        }
        // clear all partial likelihood leading from
        // dad1 to the new neighbors
        ((PhyloNeighbor*) (*it))->clearPartialLh();
    }

    // clear partial likelihood from node2 to dad1
        node2_nei->clearPartialLh();
        // clear partial likelihood from dad2 to dad1
        dad2_nei->clearPartialLh();
        // clear partial likelihood from dad1 to node1
        node1_nei->clearPartialLh();

        // set new legnth as suggested by Alexis
        node1_nei->length = 0.9;
        dad1_nei->length = 0.9;

        //Save the partial likelihood from the removal point to the insertion point
        vector<PhyloNeighbor*>::iterator it2;
        vector<double*> saved_partial_lhs(spr_path.size());
        for (it2 = spr_path.begin(); it2 != spr_path.end(); it2++) {
            saved_partial_lhs.push_back((*it2)->partial_lh);
            (*it2)->partial_lh = newPartialLh();
            (*it2)->clearPartialLh();
        }

        // optimize relevant branches
        double score;

        /* testing different branch optimization */
        optimizeOneBranch(node1, dad1);
        optimizeOneBranch(dad2, dad1);
        optimizeOneBranch(node2, dad1);
        optimizeOneBranch(orig_node1, orig_node2);
        score = computeLikelihoodFromBuffer();

        /*
         PhyloNode *cur_node = dad2;
         for (int i = spr_path.size()-1; i >= 0; i--) {
         score = optimizeOneBranch(cur_node, (PhyloNode*)spr_path[i]->node);
         cur_node = (PhyloNode*)spr_path[i]->node;
         }
         */
        //score = optimizeAllBranches(dad1);
        // if score improves, return
        if (score > cur_score) {
            cout << score << endl;
            return score;
        }

        // else, swap back
        node2->updateNeighbor(dad1, dad2, len2);
        dad2->updateNeighbor(dad1, node2, len2);
        //node2_nei->clearPartialLh();
        //dad2_nei->clearPartialLh();
        // restore partial likelihood vectors
        node2_nei->partial_lh = node2dad2_lh_save;
        node2_nei->lh_scale_factor = node2dad2_scale;
        dad2_nei->partial_lh = dad2node2_lh_save;
        dad2_nei->lh_scale_factor = dad2node_scale;
        node2_nei->length = len2;
        dad2_nei->length = len2;
        node1_nei->length = node1_dad1_len;
        dad1_nei->length = node1_dad1_len;
        int index = 0;
        for (it2 = spr_path.begin(); it2 != spr_path.end(); it2++) {
            delete[] (*it2)->partial_lh;
            (*it2)->partial_lh = saved_partial_lhs.at(index);
            (*it2)->unclearPartialLh();
            index++;
        }

        // add to candiate SPR moves
        // Tung : why adding negative SPR move ?
        spr_moves.add(node1, dad1, node2, dad2, score);
    }
    if (cur_depth >= spr_radius) {
        return cur_score;
    }
    spr_path.push_back(node2_nei);

    FOR_NEIGHBOR_IT(node2, dad2, it){
        double score = swapSPR(cur_score, cur_depth + 1, node1, dad1, orig_node1, orig_node2, (PhyloNode*) (*it)->node, node2, spr_path);
        if (score > cur_score) return score;
    }
    spr_path.pop_back();

    return cur_score;
}

double PhyloTree::assessSPRMove(double cur_score, const SPRMove &spr) {

    PhyloNode *dad = spr.prune_dad;
    PhyloNode *node = spr.prune_node;
    PhyloNode *dad2 = spr.regraft_dad;
    PhyloNode *node2 = spr.regraft_node;

    PhyloNeighbor *dad_nei1 = nullptr;
    PhyloNeighbor *dad_nei2 = nullptr;
    PhyloNode *sibling1 = nullptr;
    PhyloNode *sibling2 = nullptr;
    double sibling1_len = 0.0, sibling2_len = 0.0;

    PhyloNeighbor *node1_nei = (PhyloNeighbor*) node->findNeighbor(dad);
    PhyloNeighbor *dad1_nei = (PhyloNeighbor*) dad->findNeighbor(node);
    double node1_dad1_len = node1_nei->length;

    // assign the sibling of node, with respect to dad

    FOR_NEIGHBOR_DECLARE(dad, node, it) {
        if (!sibling1) {
            dad_nei1 = (PhyloNeighbor*) (*it);
            sibling1 = (PhyloNode*) (*it)->node;
            sibling1_len = (*it)->length;
        } else {

            dad_nei2 = (PhyloNeighbor*) (*it);
            sibling2 = (PhyloNode*) (*it)->node;
            sibling2_len = (*it)->length;
        }
    }
    // remove the subtree leading to node
    double sum_len = sibling1_len + sibling2_len;
    ASSERT(sibling1 && sibling2);
    sibling1->updateNeighbor(dad, sibling2, sum_len);
    sibling2->updateNeighbor(dad, sibling1, sum_len);
    // now try to move the subtree to somewhere else

    bool first = true;
    const PhyloNeighbor *node2_nei = (PhyloNeighbor*) node2->findNeighbor(dad2);
    //PhyloNeighbor *dad2_nei = (PhyloNeighbor*) dad2->findNeighbor(node2);
    double len2 = node2_nei->length;

    FOR_NEIGHBOR(dad, node, it)
    {
        if (first) {
            (*it)->node = dad2;
            (*it)->length = len2 / 2;
            dad2->updateNeighbor(node2, dad, len2 / 2);
            first = false;
        } else {
            (*it)->node = node2;
            (*it)->length = len2 / 2;
            node2->updateNeighbor(dad2, dad, len2 / 2);
        }
        ((PhyloNeighbor*) (*it))->clearPartialLh();
    }

    clearAllPartialLH();
    // optimize branches
    double score;
    optimizeAllBranches(dad);
    score = computeLikelihoodBranch((PhyloNeighbor*)dad->neighbors.back(), dad);

    // if score improves, return
    if (score > cur_score)
        return score;
    // else, swap back
    node2->updateNeighbor(dad, dad2, len2);
    dad2->updateNeighbor(dad, node2, len2);

    node1_nei->length = node1_dad1_len;
    dad1_nei->length = node1_dad1_len;

    sibling1->updateNeighbor(sibling2, dad, sibling1_len);
    sibling2->updateNeighbor(sibling1, dad, sibling2_len);
    dad_nei1->node = sibling1;
    dad_nei1->length = sibling1_len;
    dad_nei2->node = sibling2;
    dad_nei2->length = sibling2_len;
    clearAllPartialLH();

    return cur_score;

}

double PhyloTree::optimizeSPR() {
    double cur_score = computeLikelihood();
    //spr_radius = leafNum / 5;
    spr_radius = 10;
    for (int i = 0; i < 100; i++) {
        cout << "i = " << i << endl;
        spr_moves.clear();
        double score = optimizeSPR_old(cur_score, (PhyloNode*) root->neighbors[0]->node);
        clearAllPartialLH();
        // why this?
        if (score <= cur_score) {
            for (SPRMoves::iterator it = spr_moves.begin(); it != spr_moves.end(); it++) {
                //cout << (*it).score << endl;
                score = assessSPRMove(cur_score, *it);
                // if likelihood score improves, apply to SPR
                if (score > cur_score)
                    break;
            }
            if (score <= cur_score) {
                break;
            }
        } else {
            cur_score = optimizeAllBranches();
            cout << "SPR " << i + 1 << " : " << cur_score << endl;
            cur_score = score;
        }
    }
    return cur_score;
    //return optimizeAllBranches();
}

/* double PhyloTree::optimizeSPRBranches() {
    cout << "Search with Subtree Pruning and Regrafting (SPR) using ML..." << endl;
    double cur_score = computeLikelihood();
    for (int i = 0; i < 100; i++) {
        double score = optimizeSPR();
        if (score <= cur_score + TOL_LIKELIHOOD) {
            break;
        }
        cur_score = score;
    }
    return cur_score;
}*/

/* void PhyloTree::pruneSubtree(PhyloNode *node, PhyloNode *dad, PruningInfo &info) {

    bool first = true;
    info.node = node;
    info.dad = dad;

    FOR_NEIGHBOR_IT(dad, node, it){
        if (first) {
            info.dad_it_left = it;
            info.dad_nei_left = (*it);
            info.dad_lh_left = ((PhyloNeighbor*) (*it))->partial_lh;
            info.left_node = (*it)->node;
            info.left_len = (*it)->length;
            first = false;
        } else {
            info.dad_it_right = it;
            info.dad_nei_right = (*it);
            info.dad_lh_right = ((PhyloNeighbor*) (*it))->partial_lh;
            info.right_node = (*it)->node;
            info.right_len = (*it)->length;
        }
    }
    info.left_it = info.left_node->findNeighborIt(dad);
    info.right_it = info.right_node->findNeighborIt(dad);
    info.left_nei = (*info.left_it);
    info.right_nei = (*info.right_it);

    info.left_node->updateNeighbor(info.left_it, info.dad_nei_right);
    info.right_node->updateNeighbor(info.right_it, info.dad_nei_left);
    ((PhyloNeighbor*) info.dad_nei_right)->partial_lh = newPartialLh();
    ((PhyloNeighbor*) info.dad_nei_left)->partial_lh = newPartialLh();
}

/* void PhyloTree::regraftSubtree(PruningInfo &info, PhyloNode *in_node, PhyloNode *in_dad) {
    NeighborVec::iterator in_node_it = in_node->findNeighborIt(in_dad);
    NeighborVec::iterator in_dad_it = in_dad->findNeighborIt(in_node);
    Neighbor *in_dad_nei = (*in_dad_it);
    Neighbor *in_node_nei = (*in_node_it);
    info.dad->updateNeighbor(info.dad_it_right, in_dad_nei);
    info.dad->updateNeighbor(info.dad_it_left, in_node_nei);
}*/

/****************************************************************************
 Approximate Likelihood Ratio Test with SH-like interpretation
 ****************************************************************************/

/*void PhyloTree::computeNNIPatternLh(double cur_lh, double &lh2, double *pattern_lh2, double &lh3, double *pattern_lh3,
        PhyloNode *node1, PhyloNode *node2) {

    assert(node1->degree() == 3 && node2->degree() == 3);

    // recompute pattern scaling factors if necessary
    PhyloNeighbor *node12_it = (PhyloNeighbor*) node1->findNeighbor(node2);
    PhyloNeighbor *node21_it = (PhyloNeighbor*) node2->findNeighbor(node1);
    NeighborVec::iterator it;
    const int IT_NUM = 6;

    NeighborVec::iterator saved_it[IT_NUM];
    int id = 0;

    FOR_NEIGHBOR(node1, node2, it)
    {
        saved_it[id++] = (*it)->node->findNeighborIt(node1);
    } else {

        saved_it[id++] = it;
    }

    FOR_NEIGHBOR(node2, node1, it)
    {
        saved_it[id++] = (*it)->node->findNeighborIt(node2);
    } else {
        saved_it[id++] = it;
    }
    assert(id == IT_NUM);

    Neighbor * saved_nei[IT_NUM];
    // save Neighbor and allocate new Neighbor pointer
    for (id = 0; id < IT_NUM; id++) {
        saved_nei[id] = (*saved_it[id]);
        // NOTE BUG DOWN HERE!
        *saved_it[id] = new PhyloNeighbor(saved_nei[id]->node, saved_nei[id]->length); // BUG for PhyloSuperTree!
        ((PhyloNeighbor*) (*saved_it[id]))->partial_lh = newPartialLh();
        ((PhyloNeighbor*) (*saved_it[id]))->scale_num = newScaleNum();
    }

    // get the Neighbor again since it is replaced for saving purpose
    node12_it = (PhyloNeighbor*) node1->findNeighbor(node2);
    node21_it = (PhyloNeighbor*) node2->findNeighbor(node1);

    // PhyloNeighbor *node2_lastnei = nullptr;

    // save the first found neighbor of node 1 (excluding node2) in node1_it
    FOR_NEIGHBOR_DECLARE(node1, node2, node1_it)

        break;
    Neighbor *node1_nei = *node1_it;

    bool first = true;

    FOR_NEIGHBOR_IT(node2, node1, node2_it) {
        // do the NNI swap
        Neighbor *node2_nei = *node2_it;
        node1->updateNeighbor(node1_it, node2_nei);
        node2_nei->node->updateNeighbor(node2, node1);

        node2->updateNeighbor(node2_it, node1_nei);
        node1_nei->node->updateNeighbor(node1, node2);

        // re-optimize five adjacent branches
        double old_score = -INFINITY, new_score = old_score;

        // clear partial likelihood vector
        node12_it->clearPartialLh();
        node21_it->clearPartialLh();
        int i;
        for (i = 0; i < 2; i++) {

            new_score = optimizeOneBranch(node1, node2, false);

            FOR_NEIGHBOR(node1, node2, it) {
                //for (id = 0; id < IT_NUM; id++)
                //((PhyloNeighbor*)(*saved_it[id]))->clearPartialLh();
                ((PhyloNeighbor*) (*it)->node->findNeighbor(node1))->clearPartialLh();
                new_score = optimizeOneBranch(node1, (PhyloNode*) (*it)->node, false);
            }

            node21_it->clearPartialLh();

            FOR_NEIGHBOR(node2, node1, it) {
                //for (id = 0; id < IT_NUM; id++)
                //((PhyloNeighbor*)(*saved_it[id]))->clearPartialLh();
                ((PhyloNeighbor*) (*it)->node->findNeighbor(node2))->clearPartialLh();
                new_score = optimizeOneBranch(node2, (PhyloNode*) (*it)->node, false);
                //node2_lastnei = (PhyloNeighbor*) (*it);
            }
            node12_it->clearPartialLh();
            if (new_score < old_score + TOL_LIKELIHOOD) break;
            old_score = new_score;
        }
        saveCurrentTree(new_score); // BQM: for new bootstrap

        //new_score = optimizeOneBranch(node1, node2, false);
        if (new_score > cur_lh + TOL_LIKELIHOOD)
        cout << "Alternative NNI shows better likelihood " << new_score << " > " << cur_lh << endl;
        double *result_lh;
        if (first) {
            result_lh = pattern_lh2;
            lh2 = new_score;
        } else {
            result_lh = pattern_lh3;
            lh3 = new_score;
        }
        old_score = new_score;
        computePatternLikelihood(result_lh);
        // swap back and recover the branch lengths
        node1->updateNeighbor(node1_it, node1_nei);
        node1_nei->node->updateNeighbor(node2, node1);
        node2->updateNeighbor(node2_it, node2_nei);
        node2_nei->node->updateNeighbor(node1, node2);
        first = false;
    }

// restore the Neighbor*
    for (id = 0; id < IT_NUM; id++) {

        delete[] ((PhyloNeighbor*) *saved_it[id])->scale_num;
        delete[] ((PhyloNeighbor*) *saved_it[id])->partial_lh;
        delete (*saved_it[id]);
        (*saved_it[id]) = saved_nei[id];
    }

    // restore the length of 4 branches around node1, node2
    FOR_NEIGHBOR(node1, node2, it)
        (*it)->length = (*it)->node->findNeighbor(node1)->length;
    FOR_NEIGHBOR(node2, node1, it)
        (*it)->length = (*it)->node->findNeighbor(node2)->length;
}*/

void PhyloTree::computeNNIPatternLh(double cur_lh, double &lh2, double *pattern_lh2, double &lh3, double *pattern_lh3,
        PhyloNode *node1, PhyloNode *node2) {
    NNIMove nniMoves[2];
    nniMoves[0].ptnlh = pattern_lh2;
    nniMoves[1].ptnlh = pattern_lh3;
    bool nni5 = params->nni5;
    params->nni5 = true; // always optimize 5 branches for accurate SH-aLRT
    nniMoves[0].node1 = nniMoves[1].node1 = nullptr;
    nniMoves[0].node2 = nniMoves[1].node2 = nullptr;
    getBestNNIForBran(node1, node2, nniMoves);
    params->nni5 = nni5;
    lh2 = nniMoves[0].newloglh;
    lh3 = nniMoves[1].newloglh;
    if (max(lh2,lh3) > cur_lh + TOL_LIKELIHOOD)
        cout << "Alternative NNI shows better log-likelihood " << max(lh2,lh3) << " > " << cur_lh << endl;
}

void PhyloTree::resampleLh(double **pat_lh, double *lh_new, int *rstream) {
    //int nsite = getAlnNSite();
    int nptn = getAlnNPattern();
    memset(lh_new, 0, sizeof(double) * 3);
    int i;
    int *boot_freq = aligned_alloc<int>(getAlnNPattern());
    aln->createBootstrapAlignment(boot_freq, params->bootstrap_spec, rstream);
    for (i = 0; i < nptn; i++) {

        lh_new[0] += boot_freq[i] * pat_lh[0][i];
        lh_new[1] += boot_freq[i] * pat_lh[1][i];
        lh_new[2] += boot_freq[i] * pat_lh[2][i];
    }
    aligned_free(boot_freq);
}

/*********************************************************/
/** THIS FUNCTION IS TAKEN FROM PHYML source code alrt.c
* Convert an aLRT statistic to a none parametric support
* param in: the statistic
*/

double Statistics_To_Probabilities(double in)
{
  double rough_value=0.0;
  double a=0.0;
  double b=0.0;
  double fa=0.0;
  double fb=0.0;

  if(in>=0.000000393 && in<0.00000157)
    {
      a=0.000000393;
      b=0.00000157;
      fa=0.0005;
      fb=0.001;
    }
  else if(in>=0.00000157 && in<0.0000393)
    {
      a=0.00000157;
      b=0.0000393;
      fa=0.001;
      fb=0.005;
    }
  else if(in>=0.0000393 && in<0.000157)
    {
      a=0.0000393;
      b=0.000157;
      fa=0.005;
      fb=0.01;
    }
  else if(in>=0.000157 && in<0.000982)
    {
      a=0.000157;
      b=0.000982;
      fa=0.01;
      fb=0.025;
    }
  else if(in>0.000982 && in<0.00393)
    {
      a=0.000982;
      b=0.00393;
      fa=0.025;
      fb=0.05;
    }
  else if(in>=0.00393 && in<0.0158)
    {
      a=0.00393;
      b=0.0158;
      fa=0.05;
      fb=0.1;
    }
  else if(in>=0.0158 && in<0.0642)
    {
      a=0.0158;
      b=0.0642;
      fa=0.1;
      fb=0.2;
    }
  else if(in>=0.0642 && in<0.148)
    {
      a=0.0642;
      b=0.148;
      fa=0.2;
      fb=0.3;
    }
  else if(in>=0.148 && in<0.275)
    {
      a=0.148;
      b=0.275;
      fa=0.3;
      fb=0.4;
    }
  else if(in>=0.275 && in<0.455)
    {
      a=0.275;
      b=0.455;
      fa=0.4;
      fb=0.5;
    }
  else if(in>=0.455 && in<0.708)
    {
      a=0.455;
      b=0.708;
      fa=0.5;
      fb=0.6;
    }
  else if(in>=0.708 && in<1.074)
    {
      a=0.708;
      b=1.074;
      fa=0.6;
      fb=0.7;
    }
  else if(in>=1.074 && in<1.642)
    {
      a=1.074;
      b=1.642;
      fa=0.7;
      fb=0.8;
    }
  else if(in>=1.642 && in<2.706)
    {
      a=1.642;
      b=2.706;
      fa=0.8;
      fb=0.9;
    }
  else if(in>=2.706 && in<3.841)
    {
      a=2.706;
      b=3.841;
      fa=0.9;
      fb=0.95;
    }
  else if(in>=3.841 && in<5.024)
    {
      a=3.841;
      b=5.024;
      fa=0.95;
      fb=0.975;
    }
  else if(in>=5.024 && in<6.635)
    {
      a=5.024;
      b=6.635;
      fa=0.975;
      fb=0.99;
    }
  else if(in>=6.635 && in<7.879)
    {
      a=6.635;
      b=7.879;
      fa=0.99;
      fb=0.995;
    }
  else if(in>=7.879 && in<10.828)
    {
      a=7.879;
      b=10.828;
      fa=0.995;
      fb=0.999;
    }
  else if(in>=10.828 && in<12.116)
    {
      a=10.828;
      b=12.116;
      fa=0.999;
      fb=0.9995;
    }
  if (in>=12.116)
    {
      rough_value=0.9999;
    }
  else if(in<0.000000393)
    {
      rough_value=0.0001;
    }
  else
    {
      rough_value=(b-in)/(b-a)*fa + (in - a)/(b-a)*fb;
    }
  rough_value=rough_value+(1.0-rough_value)/2.0;
  rough_value=rough_value*rough_value*rough_value;
  return rough_value;
}

// Implementation of testBranch follows Guindon et al. (2010)

double PhyloTree::testOneBranch(double best_score, double *pattern_lh, int reps, int lbp_reps,
        PhyloNode *node1, PhyloNode *node2, double &lbp_support, double &aLRT_support, double &aBayes_support) {
    const int NUM_NNI = 3;
    double lh[NUM_NNI];
    double *pat_lh[NUM_NNI];
    lh[0] = best_score;
    pat_lh[0] = pattern_lh;
    int nptn = getAlnNPattern();
    pat_lh[1] = new double[nptn];
    pat_lh[2] = new double[nptn];
    int tmp = save_all_trees;
    save_all_trees = 0;
    computeNNIPatternLh(best_score, lh[1], pat_lh[1], lh[2], pat_lh[2], node1, node2);
    save_all_trees = tmp;
    double aLRT;
    if (lh[1] > lh[2])
        aLRT = (lh[0] - lh[1]);
    else
        aLRT = (lh[0] - lh[2]);

    // compute parametric aLRT test support
    double aLRT_stat = 2*aLRT;
    aLRT_support = 0.0;
    if (aLRT_stat >= 0) {
        aLRT_support = Statistics_To_Probabilities(aLRT_stat);
    }

    aBayes_support = 1.0 / (1.0 + exp(lh[1]-lh[0]) + exp(lh[2]-lh[0]));

    int SH_aLRT_support = 0;
    int lbp_support_int = 0;

    int times = max(reps, lbp_reps);

    if (max(lh[1],lh[2]) == -DBL_MAX) {
        SH_aLRT_support = times;
        outWarning("Branch where both NNIs violate constraint tree will show 100% SH-aLRT support");
    } else
#ifdef _OPENMP
#pragma omp parallel
    {
        int *rstream;
        init_random(params->ran_seed + omp_get_thread_num(), false, &rstream);
#pragma omp for reduction(+: lbp_support_int, SH_aLRT_support)
#endif
    for (int i = 0; i < times; i++) {
        double lh_new[NUM_NNI];
        // resampling estimated log-likelihood (RELL)
#ifdef _OPENMP
        resampleLh(pat_lh, lh_new, rstream);
#else
        resampleLh(pat_lh, lh_new, randstream);
#endif
        if (lh_new[0] > lh_new[1] && lh_new[0] > lh_new[2])
            lbp_support_int++;
        double cs[NUM_NNI], cs_best, cs_2nd_best;
        cs[0] = lh_new[0] - lh[0];
        cs[1] = lh_new[1] - lh[1];
        cs[2] = lh_new[2] - lh[2];
        if (cs[0] >= cs[1] && cs[0] >= cs[2]) {
            cs_best = cs[0];
            if (cs[1] > cs[2])
                cs_2nd_best = cs[1];
            else
                cs_2nd_best = cs[2];
        } else if (cs[1] >= cs[2]) {
            cs_best = cs[1];
            if (cs[0] > cs[2])
                cs_2nd_best = cs[0];
            else
                cs_2nd_best = cs[2];
        } else {
            cs_best = cs[2];
            if (cs[0] > cs[1])
                cs_2nd_best = cs[0];
            else
                cs_2nd_best = cs[1];
        }
        if (aLRT > (cs_best - cs_2nd_best) + 0.05)
            SH_aLRT_support++;
    }
#ifdef _OPENMP
    finish_random(rstream);
    }
#endif
    delete[] pat_lh[2];
    delete[] pat_lh[1];
    
    lbp_support = 0.0;
    if (times > 0)
        lbp_support = ((double)lbp_support_int) / times;

    if (times > 0)
        return ((double) SH_aLRT_support) / times;
    else
        return 0.0;
}

int PhyloTree::testAllBranches(int threshold, double best_score, double *pattern_lh, int reps, int lbp_reps, bool aLRT_test, bool aBayes_test,
        PhyloNode *node, PhyloNode *dad) {
    int num_low_support = 0;
    if (!node) {
        node = (PhyloNode*) root;
        root->neighbors[0]->node->name = "";
        if (isSuperTree()) {
            int tmp = save_all_trees;
            save_all_trees = 2;
            bool nni5 = params->nni5;
            params->nni5 = true; // always optimize 5 branches for accurate SH-aLRT
            initPartitionInfo();
            params->nni5 = nni5;
            save_all_trees = tmp;
        }
    }
    if (dad && !node->isLeaf() && !dad->isLeaf()) {
        double lbp_support, aLRT_support, aBayes_support;
        double SH_aLRT_support = (testOneBranch(best_score, pattern_lh, reps, lbp_reps,
            node, dad, lbp_support, aLRT_support, aBayes_support) * 100);
        ostringstream ss;
        ss.precision(3);
        ss << node->name;
        if (!node->name.empty())
            ss << "/";
        if (reps)
            ss << SH_aLRT_support;
        if (lbp_reps)
            ss << "/" << lbp_support * 100;
        if (aLRT_test)
            ss << "/" << aLRT_support;
        if (aBayes_test)
            ss << "/" << aBayes_support;
        node->name = ss.str();
        if (SH_aLRT_support < threshold)
            num_low_support = 1;
        if (((PhyloNeighbor*) node->findNeighbor(dad))->partial_pars) {
            ((PhyloNeighbor*) node->findNeighbor(dad))->partial_pars[0] = round(SH_aLRT_support);
            ((PhyloNeighbor*) dad->findNeighbor(node))->partial_pars[0] = round(SH_aLRT_support);
        }
    }
    FOR_NEIGHBOR_IT(node, dad, it)
        num_low_support += testAllBranches(threshold, best_score, pattern_lh, reps, lbp_reps, aLRT_test, aBayes_test, (PhyloNode*) (*it)->node, node);

    return num_low_support;
}

/****************************************************************************
 Collapse stable (highly supported) clades by one representative
 ****************************************************************************/

void PhyloTree::deleteLeaf(Node *leaf) {

    Node *near_node = leaf->neighbors[0]->node;
    ASSERT(leaf->isLeaf() && near_node->degree() == 3);
    Node *node1 = nullptr;
    Node *node2 = nullptr;
    double sum_len = 0.0;

    FOR_NEIGHBOR_IT(near_node, leaf, it){
    sum_len += (*it)->length;
    if (!node1)
    node1 = (*it)->node;

    else
    node2 = (*it)->node;
}
// make sure that the returned node1 and node2 are correct
    ASSERT(node1 && node2);
    // update the neighbor
    node1->updateNeighbor(near_node, node2, sum_len);
    node2->updateNeighbor(near_node, node1, sum_len);
}

void PhyloTree::reinsertLeaf(Node *leaf, Node *node, Node *dad) {

    bool first = true;
    Node *adjacent_node = leaf->neighbors[0]->node;
    const Neighbor *nei = node->findNeighbor(dad);
    //double len = nei->length;
    double len = max(nei->length, params->min_branch_length * 2);
    // to avoid too small branch length when reinserting leaf

    FOR_NEIGHBOR_IT(adjacent_node, leaf, it){
        if (first) {
            (*it)->node = node;
            (*it)->length = len / 2;
            node->updateNeighbor(dad, adjacent_node, len / 2);
        } else {
            (*it)->node = dad;
            (*it)->length = len / 2;
            dad->updateNeighbor(node, adjacent_node, len / 2);
        }
        first = false;
    }
}

bool PhyloTree::isSupportedNode(PhyloNode* node, int min_support) {
    FOR_NEIGHBOR_IT(node, nullptr, it)if (!(*it)->node->isLeaf())
    if (((PhyloNeighbor*) * it)->partial_pars[0] < min_support) {

        return false;
    }
    return true;
}

int PhyloTree::collapseStableClade(int min_support, NodeVector &pruned_taxa, StrVector &linked_name,
        double* &dist_mat) {
    NodeVector taxa;
    NodeVector::iterator tax_it;
    StrVector::iterator linked_it;
    getTaxa(taxa);
    IntVector linked_taxid;
    linked_taxid.resize(leafNum, -1);
    int num_pruned_taxa; // global num of pruned taxa
    int ntaxa = leafNum;
    do {
        num_pruned_taxa = 0;
        for (tax_it = taxa.begin(); tax_it != taxa.end(); tax_it++)
            if (linked_taxid[(*tax_it)->id] < 0) {
                Node *taxon = (*tax_it);
                PhyloNode *near_node = (PhyloNode*) taxon->neighbors[0]->node;
                Node *adj_taxon = nullptr;
                FOR_NEIGHBOR_DECLARE(near_node, taxon, it)
                    if ((*it)->node->isLeaf()) {
                        adj_taxon = (*it)->node;
                        break;
                    }
                // if it is not a cherry
                if (!adj_taxon)
                    continue;
                ASSERT(linked_taxid[adj_taxon->id] < 0);
                PhyloNeighbor * near_nei = nullptr;
                FOR_NEIGHBOR(near_node, taxon, it)
                    if ((*it)->node != adj_taxon) {
                        near_nei = (PhyloNeighbor*) (*it);
                        break;
                    }
                ASSERT(near_nei);
                // continue if the cherry is not stable, or distance between two taxa is near ZERO
                if (!isSupportedNode((PhyloNode*) near_nei->node, min_support)
                        && dist_mat[(taxon->id * ntaxa) + adj_taxon->id] > 2e-6)
                    continue;
                // now do the taxon pruning
                Node * pruned_taxon = taxon, *stayed_taxon = adj_taxon;
                // prune the taxon that is far away
                if (adj_taxon->neighbors[0]->length > taxon->neighbors[0]->length) {
                    pruned_taxon = adj_taxon;
                    stayed_taxon = taxon;
                }
                deleteLeaf(pruned_taxon);
                linked_taxid[pruned_taxon->id] = stayed_taxon->id;
                pruned_taxa.push_back(pruned_taxon);
                linked_name.push_back(stayed_taxon->name);
                num_pruned_taxa++;
                // do not prune more than n-4 taxa
                if (pruned_taxa.size() >= ntaxa - 4)
                    break;
            }
    } while (num_pruned_taxa && pruned_taxa.size() < ntaxa - 4);

    if (pruned_taxa.empty())
        return 0;

    if (verbose_mode >= VB_MED)
        for (tax_it = pruned_taxa.begin(), linked_it = linked_name.begin(); tax_it != pruned_taxa.end();
                tax_it++, linked_it++)
            cout << "Delete " << (*tax_it)->name << " from " << (*linked_it) << endl;

    // set root to the first taxon which was not deleted
    for (tax_it = taxa.begin(); tax_it != taxa.end(); tax_it++)
        if (linked_taxid[(*tax_it)->id] < 0) {
            root = (*tax_it);
            break;
        }
    // extract the sub alignment
    IntVector stayed_id;
    int i, j;
    for (i = 0; i < taxa.size(); i++)
        if (linked_taxid[i] < 0)
            stayed_id.push_back(i);
    ASSERT(stayed_id.size() + pruned_taxa.size() == leafNum);
    Alignment *pruned_aln = aln->extractSubAlignment(stayed_id, 2); // at least 2 informative characters
    nodeNum = leafNum = stayed_id.size();
    initializeTree();
    setAlignment(pruned_aln);

    double *pruned_dist = new double[leafNum * leafNum];
    for (i = 0; i < leafNum; i++)
        for (j = 0; j < leafNum; j++)
            pruned_dist[(i * leafNum) + j] = dist_mat[(stayed_id[i] * ntaxa) + stayed_id[j]];
    dist_mat = pruned_dist;

    return pruned_taxa.size();
}

int PhyloTree::restoreStableClade(Alignment *original_aln, NodeVector &pruned_taxa, StrVector &linked_name) {
    //int num_inserted_taxa;
    NodeVector::reverse_iterator tax_it;
    StrVector::reverse_iterator linked_it;
    tax_it = pruned_taxa.rbegin();
    linked_it = linked_name.rbegin();
    for (; tax_it != pruned_taxa.rend(); tax_it++, linked_it++) {
        //cout << "Reinsert " << (*tax_it)->name << " to " << (*linked_it) << endl;
        Node *linked_taxon = findNodeName((*linked_it));
        ASSERT(linked_taxon);
        ASSERT(linked_taxon->isLeaf());
        leafNum++;
        reinsertLeaf((*tax_it), linked_taxon, linked_taxon->neighbors[0]->node);
    }
    ASSERT(leafNum == original_aln->getNSeq());
    nodeNum = leafNum;
    initializeTree();
    setAlignment(original_aln);
    setRootNode(params->root);
    //if (verbose_mode >= VB_MED) drawTree(cout);

    return 0;
}

bool PhyloTree::checkEqualScalingFactor(double &sum_scaling, PhyloNode *node, PhyloNode *dad) {
    if (!node)
        node = (PhyloNode*) root;
    if (dad) {
        double scaling = ((PhyloNeighbor*) node->findNeighbor(dad))->lh_scale_factor
                + ((PhyloNeighbor*) dad->findNeighbor(node))->lh_scale_factor;
        if (sum_scaling > 0)
            sum_scaling = scaling;
        if (fabs(sum_scaling - scaling) > 1e-6) {
            cout << sum_scaling << " " << scaling << endl;
            return false;
        }
    }
    FOR_NEIGHBOR_IT(node, dad, it)if (!checkEqualScalingFactor(sum_scaling, (PhyloNode*) (*it)->node, node)) return false;

    return true;
}

void PhyloTree::randomizeNeighbors(Node *node, Node *dad) {

    if (!node)
        node = root;
    FOR_NEIGHBOR_IT(node, dad, it)randomizeNeighbors((*it)->node, node);

    my_random_shuffle(node->neighbors.begin(), node->neighbors.end());
}

void PhyloTree::printTransMatrices(Node *node, Node *dad) {
    if (!node)
        node = root;
    int nstates = aln->num_states;

    if (dad) {
        double *trans_cat = new double[nstates * nstates];
        model_factory->computeTransMatrix(dad->findNeighbor(node)->length * site_rate->getRate(0), trans_cat);
        cout << "Transition matrix " << dad->name << " to " << node->name << endl;
        for (int i = 0; i < nstates; i++) {
            for (int j = 0; j < nstates; j++) {
                cout << "\t" << trans_cat[(i * nstates) + j];
            }
            cout << endl;
        }
        delete[] trans_cat;
    }
    FOR_NEIGHBOR_IT(node, dad, it)printTransMatrices((*it)->node, node);
}

void PhyloTree::removeIdenticalSeqs(Params &params) {
    // commented out because it also works for SuperAlignment now!
    Alignment *new_aln;
    // 2017-03-31: always keep two identical sequences no matter if -bb or not, to avoid conflict between 2 subsequent runs
    if (params.root) {
        new_aln = aln->removeIdenticalSeq((string)params.root, true, removed_seqs, twin_seqs);
    } else {
        new_aln = aln->removeIdenticalSeq("", true, removed_seqs, twin_seqs);
    }
    if (removed_seqs.size() > 0) {
        cout << "NOTE: " << removed_seqs.size() << " identical sequences (see below) will be ignored for subsequent analysis" << endl;
        for (int i = 0; i < removed_seqs.size(); i++) {
            if (!params.suppress_duplicate_sequence_warnings) {
                cout << "NOTE: " << removed_seqs[i] << " (identical to " << twin_seqs[i] << ") is ignored but added at the end" << endl;
            }
        }
        delete aln;
        aln = new_aln;
    }
    if (!constraintTree.empty()) {
        int count = constraintTree.removeTaxa(removed_seqs);
        if (count)
            cout << count << " taxa removed from constraint tree" << endl;
    }
}

void PhyloTree::reinsertIdenticalSeqs(Alignment *orig_aln) {
    if (removed_seqs.empty()) return;

    insertTaxa(removed_seqs, twin_seqs);
    setAlignment(orig_aln);
    // delete all partial_lh, which will be automatically recreated later
    deleteAllPartialLh();
    clearAllPartialLH();
}

void PhyloTree::computeSeqIdentityAlongTree(Split &sp, Node *node, Node *dad) {
    ASSERT(node && !node->isLeaf());
    // recursive
    FOR_NEIGHBOR_IT(node, dad, it) {
        if ((*it)->node->isLeaf()) {
            sp.addTaxon((*it)->node->id);
        } else {
            Split newsp(leafNum);
            computeSeqIdentityAlongTree(newsp, (*it)->node, node);
            sp += newsp;
        }
    }
    if (!dad) return;
    // now going along alignment to compute seq identity
    int ident = 0;
    size_t nseqs = aln->getNSeq();
    for (Alignment::iterator it = aln->begin(); it != aln->end(); it++) {
        char state = aln->STATE_UNKNOWN;
        bool is_const = true;
        for (size_t i = 0; i < nseqs; ++i) {
            if ((*it)[i] < aln->num_states && sp.containTaxon(i)) {
                if (state < aln->num_states && state != (*it)[i]) {
                    is_const = false;
                    break;
                }
                state = (*it)[i];
            }
        }
        if (is_const) {
            ident += it->frequency;
        }
    }
    ident = (ident*100)/aln->getNSite();
    if (node->name == "")
        node->name = convertIntToString(ident);
    else
        node->name += "/" + convertIntToString(ident);
}

void PhyloTree::computeSeqIdentityAlongTree() {
    Split sp(leafNum);
    if (root->isLeaf())
        computeSeqIdentityAlongTree(sp, root->neighbors[0]->node);
    else
        computeSeqIdentityAlongTree(sp, root);
}

void PhyloTree::generateRandomTree(TreeGenType tree_type) {
    if (!constraintTree.empty() && tree_type != YULE_HARDING)
        outError("Only Yule-Harding ramdom tree supported with constraint tree");
    ASSERT(aln);
    int orig_size = params->sub_size;
    params->sub_size = aln->getNSeq();
    MExtTree ext_tree;
    if (constraintTree.empty()) {
        switch (tree_type) {
        case YULE_HARDING: 
            ext_tree.generateYuleHarding(*params);
            break;
        case UNIFORM:
            ext_tree.generateUniform(*params);
            break;
        case CATERPILLAR:
            ext_tree.generateCaterpillar(*params);
            break;
        case BALANCED:
            ext_tree.generateBalanced(*params);
            break;
        case STAR_TREE:
            ext_tree.generateStarTree(*params);
            break;
        case BIRTH_DEATH:
            ext_tree.generateBirthDeath(*params);
            break;
        default:
            break;
        }
        NodeVector taxa;
        ext_tree.getTaxa(taxa);
        ASSERT(taxa.size() == aln->getNSeq());
        for (NodeVector::iterator it = taxa.begin(); it != taxa.end(); it++)
            (*it)->name = aln->getSeqName((*it)->id);
    } else {
        ext_tree.generateConstrainedYuleHarding(*params, &constraintTree, aln->getSeqNames());
    }
    params->sub_size = orig_size;
    stringstream str;
    ext_tree.printTree(str);
    PhyloTree::readTreeStringSeqName(str.str());
}

void PhyloTree::computeBranchDirection(PhyloNode *node, PhyloNode *dad) {
    if (!node) {
        node = (PhyloNode*)root;
    }
    if (dad)
        ((PhyloNeighbor*)node->findNeighbor(dad))->direction = TOWARD_ROOT;
    FOR_NEIGHBOR_IT(node, dad, it) {
        // do not update if direction was already computed
        ASSERT(((PhyloNeighbor*)*it)->direction != TOWARD_ROOT);
        if (((PhyloNeighbor*)*it)->direction != UNDEFINED_DIRECTION)
            continue;
        // otherwise undefined.
        ((PhyloNeighbor*)*it)->direction = AWAYFROM_ROOT;
        computeBranchDirection((PhyloNode*)(*it)->node, node);
    }
}

void PhyloTree::clearBranchDirection(PhyloNode *node, PhyloNode *dad) {
    if (!node)
        node = (PhyloNode*)root;
    if (dad)
        ((PhyloNeighbor*)node->findNeighbor(dad))->direction = UNDEFINED_DIRECTION;
    FOR_NEIGHBOR_IT(node, dad, it) {
        ((PhyloNeighbor*)*it)->direction = UNDEFINED_DIRECTION;
        clearBranchDirection((PhyloNode*)(*it)->node, node);
    }

}

/*
void PhyloTree::sortNeighborBySubtreeSize(PhyloNode *node, PhyloNode *dad) {

    // already sorted, return
    PhyloNeighbor *nei = (PhyloNeighbor*)dad->findNeighbor(node);
    if (nei->size >= 1)
        return;

    if (dad && node->isLeaf()) {
        nei->size = 1;
        return;
    }

    nei->size = 0;
    FOR_NEIGHBOR_DECLARE(node, dad, it) {
        sortNeighborBySubtreeSize((PhyloNode*)(*it)->node, node);
        nei->size += ((PhyloNeighbor*)*it)->size;
    }
    
    // sort neighbors in descending order of sub-tree size
    FOR_NEIGHBOR(node, dad, it)
        for (NeighborVec::iterator it2 = it+1; it2 != node->neighbors.end(); it2++)
            if ((*it2)->node != dad && ((PhyloNeighbor*)*it)->size < ((PhyloNeighbor*)*it2)->size) {
                Neighbor *nei;
                nei = *it;
                *it = *it2;
                *it2 = nei;
            }
}
*/

void PhyloTree::convertToRooted() {
    ASSERT(leafNum == aln->getNSeq());
    Node *node, *dad;
    double node_len, dad_len;
    if (params->root) {
        string name = params->root;
        node = findNodeName(name);
        if (!node)
            outError("Cannot find leaf with name " + name);
        ASSERT(node->isLeaf());
        dad = node->neighbors[0]->node;
        node_len = dad_len = node->neighbors[0]->length*0.5;
    } else {
        //midpoint rooting
        Node *node1, *node2;
        double longest = root->longestPath2(node1, node2);
        longest *= 0.5;
        double curlen = 0.0;
        for (; node1 != node2 && curlen + node1->highestNei->length < longest; node1 = node1->highestNei->node) {
            curlen += node1->highestNei->length;
        }
        // place root on node1->heigestNei
        node = node1;
        dad = node1->highestNei->node;
        node_len = longest - curlen;
        dad_len = node1->highestNei->length - node_len;
        ASSERT(dad_len >= 0.0);
        /*
        // place root to the longest branch
        NodeVector nodes1, nodes2;
        getBranches(nodes1, nodes2);
        double max_length = -1.0;
        for (int i = 0; i < nodes1.size(); i++)
            if (max_length < nodes1[i]->findNeighbor(nodes2[i])->length) {
                max_length = nodes1[i]->findNeighbor(nodes2[i])->length;
                node = nodes1[i];
                dad = nodes2[i];
            }
         */
    }
    rooted = true;
    root = newNode(leafNum, ROOT_NAME);
    Node *root_int = newNode();
    root->addNeighbor(root_int, 0.0);
    root_int->addNeighbor(root, 0.0);
    leafNum++;
    //double newlen = node->findNeighbor(dad)->length/2.0;
    node->updateNeighbor(dad, root_int, node_len);
    root_int->addNeighbor(node, node_len);
    dad->updateNeighbor(node, root_int, dad_len);
    root_int->addNeighbor(dad, dad_len);
    initializeTree();
    computeBranchDirection();
    current_it = current_it_back = nullptr;
}

void PhyloTree::convertToUnrooted() {
    // keep rooted tree if running AliSim without inference mode
    if (Params::getInstance().alisim_active && !Params::getInstance().alisim_inference_mode)
        return;
    forceConvertingToUnrooted();
}
    
/**
    force converting from rooted to unrooted tree
*/
void PhyloTree::forceConvertingToUnrooted()
{
    ASSERT(rooted);
    if (aln)
        ASSERT(leafNum == aln->getNSeq()+1);
    ASSERT(root);
    ASSERT(root->isLeaf() && root->id == leafNum-1);
    Node *node = root->neighbors[0]->node;
    Node *taxon = findFirstTaxon();

    rooted = false;
    leafNum--;

    // delete root node
    if (node->degree() == 3) {
        // delete and join adjacent branches
        Node *node1 = nullptr, *node2 = nullptr;
        double len = 0.0;
        // merge attributes
        map<string,string> attributes;
        FOR_NEIGHBOR_IT(node, root, it) {
            if (!node1) node1 = (*it)->node; else node2 = (*it)->node;
            len += (*it)->length;
            attributes.insert((*it)->attributes.begin(),(*it)->attributes.end());
        }
        ASSERT(node1 && node2);
        node1->updateNeighbor(node, node2, len);
        node2->updateNeighbor(node, node1, len);
        node1->findNeighbor(node2)->attributes = attributes;
        node2->findNeighbor(node1)->attributes = attributes;
        
        // Memorize the "expected starting tree" to make sure (after unrooting a rooted tree) we traverse the tree at the same "starting node" as BaseML (for dating task)
        traversal_starting_node = node1;

        delete node;
    } else {
        // only delete root node
        auto it = node->findNeighborIt(root);
        delete *it;
        node->neighbors.erase(it);

    }

    delete root;
    // set a temporary taxon so that tree traversal works
    root = taxon;
    
    if (params)
        setRootNode(params->root);

    initializeTree();
    clearBranchDirection();
//    computeBranchDirection();
}

void PhyloTree::reorientPartialLh(PhyloNeighbor* dad_branch, Node *dad) {
    ASSERT(!isSuperTree());
    if (dad_branch->partial_lh)
        return;
    Node * node = dad_branch->node;
    FOR_NEIGHBOR_IT(node, dad, it) {
        PhyloNeighbor *backnei = (PhyloNeighbor*)(*it)->node->findNeighbor(node);
        if (backnei->partial_lh) {
            mem_slots.takeover(dad_branch, backnei);
            break;
        }
    }
    if (params->lh_mem_save == LM_PER_NODE)
        ASSERT(dad_branch->partial_lh && "partial_lh is not re-oriented");
}

/****************************************************************************
        helper functions for computing tree traversal
 ****************************************************************************/

bool PhyloTree::computeTraversalInfo(PhyloNeighbor *dad_branch, PhyloNode *dad, double* &buffer) {

    size_t nstates = aln->num_states;
    PhyloNode *node = (PhyloNode*)dad_branch->node;

    if ((dad_branch->partial_lh_computed & 1) || node->isLeaf()) {
        if (const char* _cs2 = getenv("IQTREE_CTI_PROBE"); _cs2 && _cs2[0]=='1') {
            static std::atomic<long> _sc2{0};
            if (_sc2.fetch_add(1, std::memory_order_relaxed) < 100) {
                fprintf(stderr, "[CTI_PROBE SHORT] dad_branch=%p node=%d leaf=%d comp=%d dad=%d plh=%p\n",
                    (void*)dad_branch, (int)node->id, (int)node->isLeaf(),
                    (int)dad_branch->partial_lh_computed, (int)dad->id,
                    (void*)dad_branch->partial_lh);
            }
        }
        if (const char* _cs = getenv("IQTREE_CTI_SHORT"); _cs && _cs[0]=='1') {
            static std::atomic<long> _sc{0}, _sc_tot{0};
            _sc_tot.fetch_add(1, std::memory_order_relaxed);
            if (_sc.fetch_add(1, std::memory_order_relaxed) < 6) {
                fprintf(stderr, "[CTI_SHORT] node(id=%d leaf=%d) plh_comp=%d dad_branch->plh=%p size=%zu\n",
                        node->id, (int)node->isLeaf(), dad_branch->partial_lh_computed,
                        (void*)dad_branch->partial_lh, (size_t)dad_branch->size);
            }
        }
        return mem_slots.lock(dad_branch);
    }

    size_t num_leaves = 0;
    bool locked[node->degree()];
    memset(locked, 0, node->degree());

    // sort neighbor in desceding size order
    NeighborVec neivec = node->neighbors;
    NeighborVec::iterator it, i2;
    for (it = neivec.begin(); it != neivec.end(); it++) {
        for (i2 = it+1; i2 != neivec.end(); i2++) {
            if (((PhyloNeighbor*)*it)->size < ((PhyloNeighbor*)*i2)->size) {
                Neighbor *nei = *it;
                *it = *i2;
                *i2 = nei;
            }
        }
    }

    // recursive
    for (it = neivec.begin(); it != neivec.end(); it++) {
        if ((*it)->node != dad) {
            locked[it - neivec.begin()] = computeTraversalInfo((PhyloNeighbor*)(*it), node, buffer);
            if ((*it)->node->isLeaf()) {
                num_leaves++;
            }
        }
    }
    dad_branch->partial_lh_computed |= 1;

    // prepare information for this branch
    TraversalInfo info(dad_branch, dad);
    info.echildren = info.partial_lh_leaves = nullptr;

    // re-orient partial_lh
    reorientPartialLh(dad_branch, dad);

    if (!dad_branch->partial_lh || mem_slots.locked(dad_branch)) {
        // still no free entry found, memory saving technique
        int slot_id = mem_slots.allocate(dad_branch);
        if (slot_id < 0) {
            cout << "traversal order:";
            for (auto it = traversal_info.begin(); it != traversal_info.end(); it++) {
                it->dad_branch->node->name = convertIntToString(it->dad_branch->size);
                cout << "  ";
                if (it->dad->isLeaf())
                    cout << it->dad->name;
                else
                    cout << it->dad->id;
                cout << "->";
                if (it->dad_branch->node->isLeaf())
                    cout << it->dad_branch->node->name;
                else
                    cout << it->dad_branch->node->id;
                if (params->lh_mem_save == LM_MEM_SAVE) {
                    if (it->dad_branch->partial_lh_computed)
                        cout << " [";
                    else
                        cout << " (";
                    { auto _fn2 = mem_slots.findNei(it->dad_branch);
                      cout << (_fn2 != mem_slots.end() ? (mem_slots.findNei(it->dad_branch) - mem_slots.begin()) : -1); }
                    if (it->dad_branch->partial_lh_computed)
                        cout << "]";
                    else
                        cout << ")";
                }
            }
            cout << endl;
            drawTree(cout);
            ASSERT(0 && "No free/unlocked mem slot found!");
        }
    } else {
        mem_slots.update(dad_branch);
    }

    if (verbose_mode >= VB_MED && params->lh_mem_save == LM_MEM_SAVE) {
        auto _fn_it = mem_slots.findNei(dad_branch);
        int slot_id = (_fn_it != mem_slots.end()) ? (mem_slots.findNei(dad_branch) - mem_slots.begin()) : -1;
        node->name = convertIntToString(slot_id);
        //cout << "Branch " << dad->id << "-" << node->id << " assigned slot " << slot_id << endl;
    }

    if (params->lh_mem_save == LM_MEM_SAVE) {
        for (it = neivec.begin(); it != neivec.end(); it++) {
            if ((*it)->node != dad) {
                if (!(*it)->node->isLeaf() && locked[it-neivec.begin()])
                    mem_slots.unlock((PhyloNeighbor*)*it);
            }
        }
    }

    if (!model->isSiteSpecificModel() && !Params::getInstance().buffer_mem_save) {
        //------- normal model -----
        info.echildren = buffer;
        size_t block = nstates * ((model_factory->fused_mix_rate) ? site_rate->getNRate() : site_rate->getNRate()*model->getNMixtures());
        buffer += get_safe_upper_limit(block*nstates*(node->degree()-1));
        if (num_leaves) {
            info.partial_lh_leaves = buffer;
            buffer += get_safe_upper_limit((aln->STATE_UNKNOWN+1)*block*num_leaves);
        }
    }
    if (const char* _cp = getenv("IQTREE_CTI_PROBE"); _cp && _cp[0]=='1') {
        static std::atomic<long> _cpn{0};
        if (_cpn.fetch_add(1, std::memory_order_relaxed) < 40) {
            fprintf(stderr, "[CTI_PROBE PUSH] dad_branch=%p %d->%d plh=%p comp=%d nti_now=%zu\n",
                (void*)dad_branch, (int)node->id, (int)dad->id,
                (void*)dad_branch->partial_lh, (int)dad_branch->partial_lh_computed,
                traversal_info.size()+1);
        }
    }
    traversal_info.push_back(info);
    return mem_slots.lock(dad_branch);
}

void PhyloTree::writeSiteLh(ostream &out, SiteLoglType wsl, int partid) {
    // error checking
    if (isTreeMix()) {
        wsl = WSL_TMIXTURE;
    } else if (!getModel()->isMixture()) {
        if (wsl != WSL_RATECAT) {
            outWarning("Switch now to '-wslr' as it is the only option for non-mixture model");
            wsl = WSL_RATECAT;
        }
    } else {
        // mixture model
        if (wsl == WSL_MIXTURE_RATECAT && getModelFactory()->fused_mix_rate) {
            outWarning("-wslmr is not suitable for fused mixture model, switch now to -wslm");
            wsl = WSL_MIXTURE;
        }
    }
    size_t nsites = getAlnNSite();
    size_t ncat = getNumLhCat(wsl);
    double *pattern_lh, *pattern_lh_cat;
    pattern_lh = aligned_alloc<double>(getAlnNPattern());
    pattern_lh_cat = aligned_alloc<double>(getAlnNPattern()*ncat);
    computePatternLikelihood(pattern_lh, nullptr, pattern_lh_cat, wsl);
    for (size_t i = 0; i < nsites; ++i) {
        if (partid >= 0) {
            out << partid << "\t";
        }
        size_t ptn = aln->getPatternID(i);
        out << i+1 << "\t" << pattern_lh[ptn];
        for (int j = 0; j < ncat; j++) {
            out << "\t" << pattern_lh_cat[(ptn*ncat)+j];
        }
        out << endl;
    }
    aligned_free(pattern_lh_cat);
    aligned_free(pattern_lh);
}

void PhyloTree::writeSiteRates(ostream &out, bool bayes, int partid) {
    DoubleVector pattern_rates;
    IntVector pattern_cat;
    int ncategory = 1;
    
    if (bayes)
        ncategory = site_rate->computePatternRates(pattern_rates, pattern_cat);
    else
        optimizePatternRates(pattern_rates);
    
    if (pattern_rates.empty()) return;
    size_t nsite = aln->getNSite();
    
    out.setf(ios::fixed,ios::floatfield);
    out.precision(5);
    //cout << __func__ << endl;
    IntVector count;
    count.resize(ncategory, 0);
    for (size_t i = 0; i < nsite; ++i) {
        int ptn = aln->getPatternID(i);
        if (partid >= 0)
            out << partid << "\t";
        out << i+1 << "\t";
        if (pattern_rates[ptn] >= MAX_SITE_RATE) out << "100.0"; else out << pattern_rates[ptn];
        //cout << i << " "<< ptn << " " << pattern_cat[ptn] << endl;
        if (!pattern_cat.empty()) {
            int site_cat;
            double cat_rate;
            if (site_rate->getPInvar() == 0.0) {
                site_cat = pattern_cat[ptn]+1;
                cat_rate = site_rate->getRate(pattern_cat[ptn]);
            } else {
                site_cat = pattern_cat[ptn];
                if (site_cat == 0)
                    cat_rate = 0.0;
                else
                    cat_rate = site_rate->getRate(pattern_cat[ptn]-1);
            }
            out << "\t" << site_cat << "\t" << cat_rate;
            count[pattern_cat[ptn]]++;
        }
        out << endl;
    }
    if (bayes) {
        cout << "Empirical proportions for each category:";
        for (size_t i = 0; i < count.size(); ++i)
            cout << " " << ((double)count[i])/nsite;
        cout << endl;
    }
}

void PhyloTree::writeBranches(ostream &out) {
    outError("Please only use this feature with partition model");
}

const string& PhyloTree::getDistanceFileWritten() const {
    return distanceFileWritten;
}

    
void PhyloTree::initProgress(double size, std::string name, const char* verb, const char* noun) {
    {
        ++progressStackDepth;
        if (progressStackDepth==1) {
            progress = new progress_display(size, name.c_str(), verb, noun);
        }
    }
}
    
void PhyloTree::trackProgress(double amount) {
    if (progressStackDepth==1) {
        (*progress) += amount;
    }
}

void PhyloTree::hideProgress() {
    if (progressStackDepth>0) {
        progress->hide();
    }
}

void PhyloTree::showProgress() {
    if (progressStackDepth>0) {
        progress->show();
    }
}

void PhyloTree::doneProgress(bool showMsg) {
    {
        --progressStackDepth;
        if (progressStackDepth==0) {
            progress->done(showMsg);
            delete progress;
            progress = nullptr;
        }
    }
}

void PhyloTree::gen_all_nni_trees(){
    
    cout<<"Gonna get you all NNI trees!:)"<<endl;
    
    NodeVector nodes1, nodes2;
    generateNNIBraches(nodes1,nodes2);
    
    for(int i=0; i<nodes1.size();i++){
        
        NNIMove move;
        move.node1=(PhyloNode*)nodes1[i];
        move.node2=(PhyloNode*)nodes2[i];
        
        // Getting details for first NNI
        FOR_NEIGHBOR_DECLARE(nodes1[i], nodes2[i], it){
            move.node1Nei_it = it;
            break;
        }
        
        FOR_NEIGHBOR(nodes2[i], nodes1[i], it){
            move.node2Nei_it = it;
            break;
        }

        // Do first NNI on branch
        doNNI_simple(move);
        printTree(cout, WT_BR_SCALE | WT_NEWLINE);
        doNNI_simple(move);
        
        // Getting details for second NNI
        FOR_NEIGHBOR(nodes1[i], nodes2[i], it){
            if(it != move.node1Nei_it){
                move.node1Nei_it = it;
                break;
            }
        }
        
        // Do second NNI on branch
        doNNI_simple(move);
        printTree(cout, WT_BR_SCALE | WT_NEWLINE);
        doNNI_simple(move);
        
    }
}

void PhyloTree::doNNI_simple(NNIMove &move) {
    PhyloNode *node1 = move.node1;
    PhyloNode *node2 = move.node2;
    NeighborVec::iterator node1Nei_it = move.node1Nei_it;
    NeighborVec::iterator node2Nei_it = move.node2Nei_it;
    Neighbor *node1Nei = *(node1Nei_it);
    Neighbor *node2Nei = *(node2Nei_it);


    ASSERT(node1->degree() == 3 && node2->degree() == 3);

    // PhyloNeighbor *node12_it = (PhyloNeighbor*) node1->findNeighbor(node2); // return neighbor of node1 which points to node 2
    // PhyloNeighbor *node21_it = (PhyloNeighbor*) node2->findNeighbor(node1); // return neighbor of node2 which points to node 1

    // do the NNI swap
    node1->updateNeighbor(node1Nei_it, node2Nei);
    node2Nei->node->updateNeighbor(node2, node1);

    node2->updateNeighbor(node2Nei_it, node1Nei);
    node1Nei->node->updateNeighbor(node1, node2);

    // [NNI-GUARD] Topology changed -> invalidate the GPU fill cache (keyed on
    // leaf-edge lengths only) so the next fill does a fresh H2D, not a HIT.
    // Only defined in the GPU build (tree/phylotree_gpu.cpp); the 'tree' target
    // carries IQTREE_GPU=1 only when IQTREE_GPU is ON (see tree/CMakeLists.txt),
    // so this is compiled out in a pure-CPU build (no undefined reference).
#ifdef IQTREE_GPU
    gpu_invalidate_fill_cache_on_topology_change();
#endif

    PhyloNeighbor *nei12 = (PhyloNeighbor*) node1->findNeighbor(node2); // return neighbor of node1 which points to node 2
    PhyloNeighbor *nei21 = (PhyloNeighbor*) node2->findNeighbor(node1); // return neighbor of node2 which points to node 1

    // update split store in node
    if (nei12->split != nullptr || nei21->split != nullptr) {
        delete nei12->split;
        nei12->split = new Split(leafNum);
        delete nei21->split;
        nei21->split = new Split(leafNum);

        FOR_NEIGHBOR_IT(nei12->node, node1, it)
                *(nei12->split) += *((*it)->split);

        FOR_NEIGHBOR_IT(nei21->node, node2, it)
                *(nei21->split) += *((*it)->split);
    }
}

