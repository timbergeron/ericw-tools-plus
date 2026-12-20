#pragma once

#include <common/polylib.hh>
#include <common/bspfile.hh>

#include <optional>
#include <vector>
#include <iosfwd>

struct mbsp_t;
struct bsp2_dnode_t;

struct decomp_options
{
    /**
     * If true, use a simplified algorithm that just dumps the planes bounding each leaf,
     * without attempting to reconstruct faces or discard redundant planes.
     *
     * For debugging (there's not much that can go wrong).
     */
    bool geometryOnly = false;
    /**
     * If true, decompile leaves instead of using Q2 or BSPX brushes.
     * Intended for visualizing leafs.
     */
    bool ignoreBrushes = false;

    int hullnum = 0;
};

void DecompileBSP(const mbsp_t *bsp, const decomp_options &options, std::ofstream &file,
    const bspxentries_t &bspx = {});

struct leaf_visualization_t
{
    std::vector<polylib::winding_t> windings;
    contentflags_t contents;

    /**
     * Index of this leaf in bsp.dleafs. Only valid for hull0 leafs, not for clipnodes.
     */
    std::optional<int> leafnum;
};

std::vector<leaf_visualization_t> VisualizeLeafs(const mbsp_t &bsp, int modelnum, int hullnum);
