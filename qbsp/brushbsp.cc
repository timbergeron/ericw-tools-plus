/*
    Copyright (C) 1996-1997  Id Software, Inc.
    Copyright (C) 1997       Greg Lewis

    This program is free software; you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation; either version 2 of the License, or
    (at your option) any later version.

    This program is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with this program; if not, write to the Free Software
    Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA 02111-1307 USA

    See file, 'COPYING', for details.
*/

#include <qbsp/brushbsp.hh>

#include <climits>

#include <common/log.hh>
#include <qbsp/brush.hh>
#include <qbsp/map.hh>
#include <qbsp/portals.hh>
#include <qbsp/qbsp.hh>
#include <qbsp/tree.hh>

#include <list>
#include <atomic>
#include <algorithm>
#include <unordered_map>

#include "tbb/task_group.h"
#include "tbb/parallel_for.h"
#include "tbb/enumerable_thread_specific.h"

// if a brush just barely pokes onto the other side,
// let it slide by without chopping
constexpr double PLANESIDE_EPSILON = 0.001;
// 0.1

constexpr int PSIDE_FRONT = 1;
constexpr int PSIDE_BACK = 2;
constexpr int PSIDE_BOTH = (PSIDE_FRONT | PSIDE_BACK);
// this gets OR'ed in in the return value of QuickTestBrushToPlanenum if one of the brush sides is on the input plane
constexpr int PSIDE_FACING = 4;

#define CHECK_PLANE_AGAINST_VOLUME 1

struct bspstats_t : logging::stat_tracker_t
{
    content_stats_t leafstats;
    // total number of nodes, includes c_nonvis
    stat &c_nodes = register_stat("nodes");
    // number of nodes created by splitting on a side_t which had !visible
    stat &c_nonvis = register_stat("non-visible nodes");
    // total number of nodes created by qbsp3 method
    stat &c_qbsp3 = register_stat("expensive split nodes");
    // total number of nodes created by midsplit
    stat &c_midsplit = register_stat("mid-split nodes");
    // total number of leafs
    stat &c_leafs = register_stat("leaves");
    // number of bogus brushes (beyond world extents)
    stat &c_bogus = register_stat("bogus brushes");
    // number of brushes entirely removed from a split
    stat &c_brushesremoved = register_stat("brushes removed from a split");
    // number of brushes half-removed from a split
    stat &c_brushesonesided = register_stat("brushes split only on one side");
    // tiny volumes after clipping
    stat &c_tinyvolumes = register_stat("tiny volumes removed after splits");
};

struct local_bsp_stats_t
{
    size_t c_nodes = 0;
    size_t c_nonvis = 0;
    size_t c_qbsp3 = 0;
    size_t c_midsplit = 0;
    size_t c_leafs = 0;
    size_t c_bogus = 0;
    size_t c_brushesremoved = 0;
    size_t c_brushesonesided = 0;
    size_t c_tinyvolumes = 0;
    size_t leaf_total = 0;
    std::unordered_map<contents_t, size_t> leaf_contents;
    tbb::concurrent_vector<node_t>::iterator node_cursor;
    size_t node_remaining = 0;
};

using bsp_stats_ets_t = tbb::enumerable_thread_specific<local_bsp_stats_t>;
using stack_winding_storage_t = polylib::winding_storage_hybrid_t<double, polylib::STACK_POINTS_ON_WINDING>;
using stack_winding_t = polylib::winding_base_t<stack_winding_storage_t>;

/*
==================
BrushFromBounds

Creates a new axial brush
==================
*/
bspbrush_t::ptr BrushFromBounds(const aabb3d &bounds)
{
    auto b = bspbrush_t::make_ptr();

    b->sides.resize(6);
    for (int i = 0; i < 3; i++) {
        {
            qplane3d plane{};
            plane.normal[i] = 1;
            plane.dist = bounds.maxs()[i];

            side_t &side = b->sides[i];
            side.planenum = map.add_or_find_plane(plane);
        }

        {
            qplane3d plane{};
            plane.normal[i] = -1;
            plane.dist = -bounds.mins()[i];

            side_t &side = b->sides[3 + i];
            side.planenum = map.add_or_find_plane(plane);
        }
    }

    CreateBrushWindings(*b.get());

    return b;
}

/*
==================
BrushVolume

==================
*/
template<typename T>
static double BrushVolume(T begin, T end)
{
    // grab the first valid point as the corner

    bool found = false;
    qvec3d corner;
    for (auto it = begin; it != end; it++) {
        auto &face = *it;

        if (face.w.size() > 0) {
            corner = face.w[0];
            found = true;
        }
    }
    if (!found) {
        return 0;
    }

    // make tetrahedrons to all other faces

    double volume = 0;
    for (auto it = begin; it != end; it++) {
        auto &face = *it;

        const size_t n = face.w.size();
        if (n < 3) {
            continue;
        }

        auto &plane = face.get_plane();
        const qvec3d &pn = plane.get_normal();
        double d = -(qv::dot(corner, pn) - plane.get_dist());
        if (d == 0.0) {
            continue;
        }
        // Convex planar polygon area without per-triangle sqrt:
        // sum of triangle cross products is collinear with plane normal.
        const qvec3d &v0 = face.w[0];
        qvec3d cross_sum{0.0, 0.0, 0.0};
        for (size_t i = 2; i < n; i++) {
            cross_sum += qv::cross(face.w[i - 1] - v0, face.w[i] - v0);
        }
        double area = 0.5 * std::fabs(qv::dot(cross_sum, pn));
        volume += d * area;
    }

    volume /= 3;
    return volume;
}

double BrushVolume(const bspbrush_t &brush)
{
    return BrushVolume(brush.sides.begin(), brush.sides.end());
}

//========================================================

/*
==============
BoxOnPlaneSide

Returns PSIDE_FRONT, PSIDE_BACK, or PSIDE_BOTH
==============
*/
static int BoxOnPlaneSide(const aabb3d &bounds, const qbsp_plane_t &plane)
{
    // axial planes are easy
    if (plane.get_type() < plane_type_t::PLANE_ANYX) {
        int side = 0;
        if (bounds.maxs()[static_cast<int>(plane.get_type())] > plane.get_dist() + PLANESIDE_EPSILON)
            side |= PSIDE_FRONT;
        if (bounds.mins()[static_cast<int>(plane.get_type())] < plane.get_dist() - PLANESIDE_EPSILON)
            side |= PSIDE_BACK;
        return side;
    }

    // create the proper leading and trailing verts for the box
    std::array<qvec3d, 2> corners;
    for (int i = 0; i < 3; i++) {
        if (plane.get_normal()[i] < 0) {
            corners[0][i] = bounds.mins()[i];
            corners[1][i] = bounds.maxs()[i];
        } else {
            corners[1][i] = bounds.mins()[i];
            corners[0][i] = bounds.maxs()[i];
        }
    }

    double dist1 = qv::dot(plane.get_normal(), corners[0]) - plane.get_dist();
    double dist2 = qv::dot(plane.get_normal(), corners[1]) - plane.get_dist();
    int side = 0;
    if (dist1 >= PLANESIDE_EPSILON)
        side = PSIDE_FRONT;
    if (dist2 < PLANESIDE_EPSILON)
        side |= PSIDE_BACK;

    return side;
}

#if 0
static int SphereOnPlaneSide(const qvec3d &sphere_origin, double sphere_radius, const qplane3d &plane)
{
    const double sphere_dist = plane.distance_to(sphere_origin);
    if (sphere_dist > sphere_radius) {
        return PSIDE_FRONT;
    }
    if (sphere_dist < -sphere_radius) {
        return PSIDE_BACK;
    }
    return PSIDE_BOTH;
}
#endif

#if 0
/*
============
QuickTestBrushToPlanenum

Returns PSIDE_BACK, PSIDE_FRONT, PSIDE_BOTH depending on how the brush is split by planenum
============
*/
static int QuickTestBrushToPlanenum(const bspbrush_t &brush, int planenum, int *numsplits)
{
    *numsplits = 0;

    // if the brush actually uses the planenum,
    // we can tell the side for sure
    for (auto& side : brush.sides) {
        int num = FindPlane(side.plane, nullptr);
        if (num == planenum) {
            if (side.plane_flipped == SIDE_FRONT) {
                return PSIDE_BACK|PSIDE_FACING;
            } else {
                return PSIDE_FRONT|PSIDE_FACING;
            }
        }
    }

    // box on plane side
    auto plane = map.get_plane(planenum);
    int s = BoxOnPlaneSide(brush.bounds, plane);

    // if both sides, count the visible faces split
    if (s == PSIDE_BOTH) {
        *numsplits += 3;
    }

    return s;
}
#endif

/*
============
TestBrushToPlanenum

============
*/
static int TestBrushToPlanenum(
    const bspbrush_t &brush, size_t planenum, int *numsplits, bool *hintsplit, int *epsilonbrush)
{
    if (numsplits) {
        *numsplits = 0;
    }
    if (hintsplit) {
        *hintsplit = false;
    }

    // Fast AABB reject: if the brush bounds lie strictly on one side of the plane
    // (outside PLANESIDE_EPSILON), none of its sides can lie on `planenum`.
    const qbsp_plane_t &plane = map.get_plane(planenum);
    int box_side;
    if (plane.get_type() < plane_type_t::PLANE_ANYX) {
        const int axis = static_cast<int>(plane.get_type());
        const double dist = plane.get_dist();
        const double bmin = brush.bounds.mins()[axis];
        const double bmax = brush.bounds.maxs()[axis];
        if (bmin > dist + PLANESIDE_EPSILON) {
            return PSIDE_FRONT;
        }
        if (bmax < dist - PLANESIDE_EPSILON) {
            return PSIDE_BACK;
        }
        box_side = 0;
        if (bmax > dist + PLANESIDE_EPSILON)
            box_side |= PSIDE_FRONT;
        if (bmin < dist - PLANESIDE_EPSILON)
            box_side |= PSIDE_BACK;
    } else {
        const qvec3d &n = plane.get_normal();
        const double d = plane.get_dist();
        double dist1 = -d;
        double dist2 = -d;
        for (int i = 0; i < 3; i++) {
            if (n[i] < 0) {
                dist1 += n[i] * brush.bounds.mins()[i];
                dist2 += n[i] * brush.bounds.maxs()[i];
            } else {
                dist1 += n[i] * brush.bounds.maxs()[i];
                dist2 += n[i] * brush.bounds.mins()[i];
            }
        }
        if (dist2 > PLANESIDE_EPSILON) {
            return PSIDE_FRONT;
        }
        if (dist1 < -PLANESIDE_EPSILON) {
            return PSIDE_BACK;
        }
        box_side = 0;
        if (dist1 >= PLANESIDE_EPSILON)
            box_side = PSIDE_FRONT;
        if (dist2 < PLANESIDE_EPSILON)
            box_side |= PSIDE_BACK;
    }

    // if the brush actually uses the planenum,
    // we can tell the side for sure
    for (auto &side : brush.sides) {
        if (side.planenum == planenum) {
            return PSIDE_BACK | PSIDE_FACING;
        } else if (side.planenum == (planenum ^ 1)) {
            return PSIDE_FRONT | PSIDE_FACING;
        }
    }

    int s = box_side;
    if (s != PSIDE_BOTH)
        return s;

    if (numsplits && hintsplit && epsilonbrush) {
        // if both sides, count the visible faces split
        double d_front = 0;
        double d_back = 0;

        for (const side_t &side : brush.sides) {
            if (side.onnode)
                continue; // on node, don't worry about splits
            if (!side.is_visible())
                continue; // we don't care about non-visible
            auto &w = side.w;
            if (!w)
                continue;
            int front = 0;
            int back = 0;
            for (auto &point : w) {
                const double d = qv::dot(point, plane.get_normal()) - plane.get_dist();
                if (d > d_front)
                    d_front = d;
                if (d < d_back)
                    d_back = d;

                if (d > 0.1) // PLANESIDE_EPSILON)
                    front = 1;
                if (d < -0.1) // PLANESIDE_EPSILON)
                    back = 1;
            }
            if (front && back) {
                if (!(side.get_texinfo().flags.is_hintskip())) {
                    (*numsplits)++;
                    if (side.get_texinfo().flags.is_hint()) {
                        *hintsplit = true;
                    }
                }
            }
        }

        if ((d_front > 0.0 && d_front < 1.0) || (d_back < 0.0 && d_back > -1.0)) {
            (*epsilonbrush)++;
        }
    }

    return s;
}

//========================================================

//============================================================================

/*
==================
LeafNode

Creates a leaf node.

Called in parallel.
==================
*/
static void LeafNode(node_t *leafnode, bspbrush_t::container brushes, local_bsp_stats_t &stats)
{
    leafnode->make_leaf();

    auto *leafdata = leafnode->get_leafdata();

    leafdata->contents = contentflags_t::make(EWT_VISCONTENTS_EMPTY);
    for (auto &brush : brushes) {
        leafdata->contents = contentflags_t::combine_contents(leafdata->contents, brush->contents);
    }
    leafdata->original_brushes.reserve(brushes.size());
    for (auto &brush : brushes) {
        leafdata->original_brushes.push_back(brush->original_brush());
    }

    stats.leaf_contents[leafdata->contents.flags]++;
    stats.leaf_total++;

    if (qbsp_options.debugleak.value() || qbsp_options.debugbspbrushes.value()) {
        leafdata->bsp_brushes = brushes;
    } else {
        leafnode->volume.reset();
    }
}

//============================================================

/*
==================
BrushMostlyOnSide

==================
*/
planeside_t BrushMostlyOnSide(const bspbrush_t &brush, const qplane3d &plane)
{
    double max = 0;
    planeside_t side = SIDE_FRONT;
    for (auto &face : brush.sides) {
        for (size_t j = 0; j < face.w.size(); j++) {
            double d = qv::dot(face.w[j], plane.normal) - plane.dist;
            if (d > max) {
                max = d;
                side = SIDE_FRONT;
            }
            if (-d > max) {
                max = -d;
                side = SIDE_BACK;
            }
        }
    }
    return side;
}

/*
================
SplitBrush

Note, it's useful to take/return std::unique_ptr so it can quickly return the
input.

https://github.com/id-Software/Quake-2-Tools/blob/master/bsp/qbsp3/brushbsp.c#L935
================
*/
static inline winding_t MakeAxialBoxFaceQuad(const qvec3d &lo, const qvec3d &hi, int dir)
{
    winding_t w(4);
    switch (dir) {
        case 0: // +X
            w[0] = {hi[0], lo[1], lo[2]};
            w[1] = {hi[0], lo[1], hi[2]};
            w[2] = {hi[0], hi[1], hi[2]};
            w[3] = {hi[0], hi[1], lo[2]};
            break;
        case 1: // +Y
            w[0] = {lo[0], hi[1], lo[2]};
            w[1] = {hi[0], hi[1], lo[2]};
            w[2] = {hi[0], hi[1], hi[2]};
            w[3] = {lo[0], hi[1], hi[2]};
            break;
        case 2: // +Z
            w[0] = {lo[0], lo[1], hi[2]};
            w[1] = {lo[0], hi[1], hi[2]};
            w[2] = {hi[0], hi[1], hi[2]};
            w[3] = {hi[0], lo[1], hi[2]};
            break;
        case 3: // -X
            w[0] = {lo[0], lo[1], lo[2]};
            w[1] = {lo[0], hi[1], lo[2]};
            w[2] = {lo[0], hi[1], hi[2]};
            w[3] = {lo[0], lo[1], hi[2]};
            break;
        case 4: // -Y
            w[0] = {lo[0], lo[1], lo[2]};
            w[1] = {lo[0], lo[1], hi[2]};
            w[2] = {hi[0], lo[1], hi[2]};
            w[3] = {hi[0], lo[1], lo[2]};
            break;
        default: // -Z (dir == 5)
            w[0] = {lo[0], lo[1], lo[2]};
            w[1] = {hi[0], lo[1], lo[2]};
            w[2] = {hi[0], hi[1], lo[2]};
            w[3] = {lo[0], hi[1], lo[2]};
            break;
    }
    return w;
}

static twosided<bspbrush_t::ptr> SplitBrush(
    bspbrush_t::ptr brush, size_t planenum, local_bsp_stats_t *stats)
{
    const qbsp_plane_t &split_plane = map.planes[planenum];
    const qplane3d &split = split_plane;
    twosided<bspbrush_t::ptr> result;

    // Fast O(1) bounds reject before scanning all brush vertices
    if (split_plane.get_type() < plane_type_t::PLANE_ANYX) {
        const int axis = static_cast<int>(split_plane.get_type());
        const double dist = split_plane.get_dist();
        const qvec3d &lo = brush->bounds.mins();
        const qvec3d &hi = brush->bounds.maxs();
        const bool pos = (split_plane.get_normal()[axis] > 0.0);
        const double d_front = pos ? (hi[axis] - dist) : (-lo[axis] - dist);
        const double d_back = pos ? (lo[axis] - dist) : (-hi[axis] - dist);

        if (d_front < 0.1) {
            result.back = std::move(brush);
            return result;
        }
        if (d_back > -0.1) {
            result.front = std::move(brush);
            return result;
        }

        // Exact O(1) fast path for splitting a 6-sided axis-aligned cuboid by a positive axial plane:
        // skips BaseWindingForPlane, 6x clip_back_in_place, 6x clip_move, 2x update_bounds, 2x BrushVolume.
        if (pos && brush->sides.size() == 6) {
            int dir_of_side[6];
            uint32_t dir_mask = 0;
            bool is_axial_box = true;
            for (int k = 0; k < 6; ++k) {
                const auto &s = brush->sides[k];
                if (s.w.size() < 3) {
                    is_axial_box = false;
                    break;
                }
                const qbsp_plane_t &sp = s.get_plane();
                if (sp.get_type() >= plane_type_t::PLANE_ANYX) {
                    is_axial_box = false;
                    break;
                }
                const int a = static_cast<int>(sp.get_type());
                const int dir = (sp.get_normal()[a] > 0.0) ? a : (3 + a);
                dir_of_side[k] = dir;
                dir_mask |= (1u << dir);
            }

            if (is_axial_box && dir_mask == 0x3Fu) {
                const int a1 = (axis + 1) % 3;
                const int a2 = (axis + 2) % 3;
                const double dx1 = hi[a1] - lo[a1];
                const double dx2 = hi[a2] - lo[a2];
                const double we = qbsp_options.worldextent.value();
                if (dx1 >= 0.02 && dx2 >= 0.02 && lo[0] > -we && hi[0] < we && lo[1] > -we && hi[1] < we &&
                    lo[2] > -we && hi[2] < we) {
                    const double area = dx1 * dx2;
                    const double microvol = qbsp_options.microvolume.value();
                    const bool keep_front = (area * d_front >= microvol);
                    const bool keep_back = (area * (-d_back) >= microvol);
                    const bool can_steal = (brush->original_ptr != nullptr && brush.use_count() == 1);

                    if (!keep_front && stats) {
                        stats->c_tinyvolumes++;
                    }
                    if (!keep_back && stats) {
                        stats->c_tinyvolumes++;
                    }

                    if (keep_front) {
                        qvec3d lo0 = lo;
                        lo0[axis] = dist;
                        result[0] = bspbrush_t::make_ptr();
                        result[0]->original_ptr = brush->original_ptr ? brush->original_ptr : brush;
                        result[0]->mapbrush = brush->mapbrush;
                        result[0]->contents = brush->contents;
                        result[0]->bounds = aabb3d(lo0, hi);
                        result[0]->sides.reserve(6);
                        for (int k = 0; k < 6; ++k) {
                            const int dir = dir_of_side[k];
                            if (dir == 3 + axis) {
                                continue; // -axis face is strictly on back
                            }
                            side_t &fc = result[0]->sides.emplace_back(brush->sides[k].clone_non_winding_data());
                            fc.tested = false;
                            if (dir == axis) {
                                fc.w = can_steal ? std::move(brush->sides[k].w) : brush->sides[k].w.clone();
                            } else {
                                fc.w = MakeAxialBoxFaceQuad(lo0, hi, dir);
                            }
                        }
                        side_t &cs = result[0]->sides.emplace_back();
                        cs.planenum = planenum ^ 1;
                        cs.texinfo = map.skip_texinfo;
                        cs.tested = false;
                        cs.onnode = true;
                        cs.w = MakeAxialBoxFaceQuad(lo0, hi, 3 + axis);
                    }

                    if (keep_back) {
                        qvec3d hi1 = hi;
                        hi1[axis] = dist;
                        result[1] = bspbrush_t::make_ptr();
                        result[1]->original_ptr = brush->original_ptr ? brush->original_ptr : brush;
                        result[1]->mapbrush = brush->mapbrush;
                        result[1]->contents = brush->contents;
                        result[1]->bounds = aabb3d(lo, hi1);
                        result[1]->sides.reserve(6);
                        for (int k = 0; k < 6; ++k) {
                            const int dir = dir_of_side[k];
                            if (dir == axis) {
                                continue; // +axis face is strictly on front
                            }
                            side_t &fc = result[1]->sides.emplace_back(brush->sides[k].clone_non_winding_data());
                            fc.tested = false;
                            if (dir == 3 + axis) {
                                fc.w = can_steal ? std::move(brush->sides[k].w) : brush->sides[k].w.clone();
                            } else {
                                fc.w = MakeAxialBoxFaceQuad(lo, hi1, dir);
                            }
                        }
                        side_t &cs = result[1]->sides.emplace_back();
                        cs.planenum = planenum;
                        cs.texinfo = map.skip_texinfo;
                        cs.tested = false;
                        cs.onnode = true;
                        cs.w = MakeAxialBoxFaceQuad(lo, hi1, axis);
                    }

                    return result;
                }
            }
        }
    } else {
        // Non-axial plane: O(1) AABB support-point reject first
        const qvec3d &lo = brush->bounds.mins();
        const qvec3d &hi = brush->bounds.maxs();
        double bd_front = -split.dist;
        double bd_back = -split.dist;
        for (int i = 0; i < 3; ++i) {
            if (split.normal[i] >= 0.0) {
                bd_front += split.normal[i] * hi[i];
                bd_back += split.normal[i] * lo[i];
            } else {
                bd_front += split.normal[i] * lo[i];
                bd_back += split.normal[i] * hi[i];
            }
        }
        if (bd_front < 0.1) {
            result.back = std::move(brush);
            return result;
        }
        if (bd_back > -0.1) {
            result.front = std::move(brush);
            return result;
        }

        // Exact check over all brush vertices
        double d_front = 0;
        double d_back = 0;
        for (auto &face : brush->sides) {
            for (const qvec3d &p : face.w) {
                double d = split.distance_to(p);
                if (d > 0 && d > d_front)
                    d_front = d;
                if (d < 0 && d < d_back)
                    d_back = d;
            }
        }
        if (d_front < 0.1) {
            result.back = std::move(brush);
            return result;
        }
        if (d_back > -0.1) {
            result.front = std::move(brush);
            return result;
        }
    }

    // create a new winding from the split plane using stack storage to avoid heap churn
    stack_winding_t midwinding = BaseWindingForPlane<stack_winding_t>(split);
    bool mid_alive = true;

    for (auto &face : brush->sides) {
        if (!midwinding.clip_back_in_place(face.get_plane())) {
            mid_alive = false;
            break;
        }
    }

    if (!mid_alive || WindingIsTiny(midwinding, 0.02)) { // the brush isn't really split
        planeside_t side = BrushMostlyOnSide(*brush, split);
        if (side == SIDE_FRONT)
            result.front = std::move(brush);
        else
            result.back = std::move(brush);
        return result;
    }

    if (WindingIsHuge(midwinding)) {
        logging::print("WARNING: huge winding\n");
    }

    // split it for real

    // start with 2 empty brushes

    for (int i = 0; i < 2; i++) {
        result[i] = bspbrush_t::make_ptr();
        result[i]->original_ptr = brush->original_ptr ? brush->original_ptr : brush;
        result[i]->mapbrush = brush->mapbrush;
        // fixme-brushbsp: add a bspbrush_t copy constructor to make sure we get all fields
        result[i]->contents = brush->contents;
        result[i]->sides.reserve(brush->sides.size() + 1);
    }

    // split all the current windings.
    // If `brush` is already a split child (original_ptr != nullptr) and uniquely owned,
    // steal unsplit face windings via move instead of cloning, tracking stolen slots so
    // the rare bogus-side fallback can restore `brush` bit-for-bit identically.
    const bool can_steal = (brush->original_ptr != nullptr && brush.use_count() == 1);
    int8_t stolen_side[64];
    int16_t stolen_idx[64];
    const size_t num_in_sides = brush->sides.size();
    const size_t steal_limit = can_steal ? std::min<size_t>(num_in_sides, 64) : 0;

    for (size_t k = 0; k < num_in_sides; ++k) {
        auto &face = brush->sides[k];
        if (k < steal_limit) {
            stolen_side[k] = -1;
            auto cw = face.w.clip_move(split, 0 /*PLANESIDE_EPSILON*/);
            if (cw[0] && !cw[1]) {
                stolen_side[k] = 0;
                stolen_idx[k] = static_cast<int16_t>(result[0]->sides.size());
                side_t &faceCopy = result[0]->sides.emplace_back(face.clone_non_winding_data());
                faceCopy.w = std::move(*cw[0]);
                faceCopy.tested = false;
            } else if (!cw[0] && cw[1]) {
                stolen_side[k] = 1;
                stolen_idx[k] = static_cast<int16_t>(result[1]->sides.size());
                side_t &faceCopy = result[1]->sides.emplace_back(face.clone_non_winding_data());
                faceCopy.w = std::move(*cw[1]);
                faceCopy.tested = false;
            } else {
                for (size_t j = 0; j < 2; j++) {
                    if (!cw[j]) {
                        continue;
                    }
                    side_t &faceCopy = result[j]->sides.emplace_back(face.clone_non_winding_data());
                    faceCopy.w = std::move(*cw[j]);
                    faceCopy.tested = false;
                }
            }
        } else {
            auto cw = face.w.clip(split, 0 /*PLANESIDE_EPSILON*/);
            for (size_t j = 0; j < 2; j++) {
                if (!cw[j]) {
                    continue;
                }
                side_t &faceCopy = result[j]->sides.emplace_back(face.clone_non_winding_data());
                faceCopy.w = std::move(*cw[j]);
                faceCopy.tested = false;
            }
        }
    }

    // see if we have valid polygons on both sides
    bool side_bogus[2] = {false, false};

    for (int i = 0; i < 2; i++) {
        bool bogus = false;

        if (result[i]->sides.size() < 3) {
            bogus = true;
        } else if (!result[i]->update_bounds(false)) {
            if (stats) {
                stats->c_bogus++;
            }
            bogus = true;
        } else {
            for (int j = 0; j < 3; j++) {
                if (result[i]->bounds.mins()[j] < -qbsp_options.worldextent.value() ||
                    result[i]->bounds.maxs()[j] > qbsp_options.worldextent.value()) {
                    if (stats) {
                        stats->c_bogus++;
                    }
                    bogus = true;
                    break;
                }
            }
        }

        side_bogus[i] = bogus;
    }

    if (side_bogus[0] && side_bogus[1]) {
        if (stats) {
            stats->c_brushesremoved++;
        }
        result[0] = nullptr;
        result[1] = nullptr;
        return result;
    } else if (side_bogus[0] || side_bogus[1]) {
        // Restore any stolen windings into `brush` before releasing result[0]/result[1]
        for (size_t k = 0; k < steal_limit; ++k) {
            if (stolen_side[k] >= 0) {
                brush->sides[k].w = std::move(result[stolen_side[k]]->sides[stolen_idx[k]].w);
            }
        }
        if (stats) {
            stats->c_brushesonesided++;
        }

        if (!side_bogus[0]) {
            result.front = std::move(brush);
            result.back = nullptr;
        } else {
            result.front = nullptr;
            result.back = std::move(brush);
        }

        return result;
    }

    // add the midwinding to both sides
    winding_t heap_mid(midwinding.size());
    for (size_t k = 0; k < midwinding.size(); ++k) {
        heap_mid[k] = midwinding[k];
    }
    for (int i = 0; i < 2; i++) {
        side_t &cs = result[i]->sides.emplace_back();

        const bool brushOnFront = (i == 0);

        // for the brush on the front side of the plane, the `midwinding`
        // (the face that is touching the plane) should have a normal opposite the plane's normal
        cs.planenum = planenum ^ i ^ 1;
        cs.texinfo = map.skip_texinfo;
        cs.tested = false;
        cs.onnode = true;
        Q_assert(!cs.is_visible());

        if (brushOnFront) {
            cs.w = heap_mid.flip();
        } else {
            cs.w = std::move(heap_mid);
        }
    }

    for (int i = 0; i < 2; i++) {
        double v1 = BrushVolume(*result[i]);
        if (v1 < qbsp_options.microvolume.value()) {
            result[i] = nullptr;
            if (stats) {
                stats->c_tinyvolumes++;
            }
        }
    }

    return result;
}

inline void CheckPlaneAgainstParents(size_t planenum, node_t *node)
{
    for (node_t *p = node->parent; p; p = p->parent) {
        if (p->get_nodedata()->planenum == planenum) {
            Error("Tried parent");
        }
    }
}

struct stack_side_t
{
    stack_winding_t w;
    size_t planenum;

    inline const qbsp_plane_t &get_plane() const { return map.planes[planenum]; }
};

struct stack_brush_t
{
    aabb3d bounds;
    size_t num_sides;

    // stack allocated
    stack_side_t *sides;

    ~stack_brush_t()
    {
        for (size_t i = 0; i < num_sides; i++) {
            sides[i].~stack_side_t();
        }
    }

    inline bool update_bounds()
    {
        this->bounds = {};

        for (size_t i = 0; i < num_sides; i++) {
            if (sides[i].w) {
                this->bounds.unionWith_in_place(sides[i].w.bounds());
            }
        }

        for (size_t i = 0; i < 3; i++) {
            // todo: map_source_location in bspbrush_t
            if (this->bounds.mins()[0] <= -qbsp_options.worldextent.value() ||
                this->bounds.maxs()[0] >= qbsp_options.worldextent.value()) {
                return false;
            }
            if (this->bounds.mins()[0] >= qbsp_options.worldextent.value() ||
                this->bounds.maxs()[0] <= -qbsp_options.worldextent.value()) {
                return false;
            }
        }

        return true;
    }
};

/*
================
CheckSplitBrush

A special, low-allocation version of SplitBrush. Checks if a brush split
by the specified plane would result in two valid brushes.
================
*/
static bool CheckSplitBrush(const bspbrush_t::ptr &brush, size_t planenum)
{
    const qbsp_plane_t &split_plane = map.planes[planenum];
    const qplane3d &split = split_plane;

    if (split_plane.get_type() < plane_type_t::PLANE_ANYX) {
        const int axis = static_cast<int>(split_plane.get_type());
        const double dist = split_plane.get_dist();
        const bool pos = (split_plane.get_normal()[axis] > 0.0);
        const double d_front = pos ? (brush->bounds.maxs()[axis] - dist) : (-brush->bounds.mins()[axis] - dist);
        const double d_back = pos ? (brush->bounds.mins()[axis] - dist) : (-brush->bounds.maxs()[axis] - dist);
        if (d_front < 0.1 || d_back > -0.1) {
            return false;
        }
    } else {
        const qvec3d &lo = brush->bounds.mins();
        const qvec3d &hi = brush->bounds.maxs();
        double bd_front = -split.dist;
        double bd_back = -split.dist;
        for (int i = 0; i < 3; ++i) {
            if (split.normal[i] >= 0.0) {
                bd_front += split.normal[i] * hi[i];
                bd_back += split.normal[i] * lo[i];
            } else {
                bd_front += split.normal[i] * lo[i];
                bd_back += split.normal[i] * hi[i];
            }
        }
        if (bd_front < 0.1 || bd_back > -0.1) {
            return false;
        }

        // Exact check over all points
        double d_front = 0;
        double d_back = 0;

        for (auto &face : brush->sides) {
            for (int j = 0; j < face.w.size(); j++) {
                double d = qv::dot(face.w[j], split.normal) - split.dist;
                if (d > 0 && d > d_front)
                    d_front = d;
                if (d < 0 && d < d_back)
                    d_back = d;
            }
        }

        if (d_front < 0.1 || d_back > -0.1) {
            return false;
        }
    }

    // create a new winding from the split plane
    stack_winding_t midwinding = BaseWindingForPlane<stack_winding_t>(split);

    for (auto &face : brush->sides) {
        if (!midwinding.clip_back_in_place(face.get_plane())) {
            return false;
        }
    }

    if (WindingIsTiny(midwinding, 0.02)) { // the brush isn't really split
        return false;
    }

    // split it for real

    // start with 2 empty brushes
    twosided<stack_brush_t> temporary_brushes;

    for (int i = 0; i < 2; i++) {
        temporary_brushes[i].sides = (stack_side_t *)alloca(sizeof(stack_side_t) * (brush->sides.size() + 1));
        temporary_brushes[i].num_sides = 0;
    }

    // split all the current windings

    for (const auto &face : brush->sides) {
        auto cw = face.w.clip<stack_winding_storage_t>(split, 0 /*PLANESIDE_EPSILON*/);

        for (size_t j = 0; j < 2; j++) {
            if (!cw[j]) {
                continue;
            }

            // add the clipped face to result[j]
            stack_side_t &faceCopy = temporary_brushes[j].sides[temporary_brushes[j].num_sides++];
            new (&faceCopy) stack_side_t;
            faceCopy.planenum = face.planenum;
            faceCopy.w = std::move(*cw[j]);
        }
    }

    // see if we have valid polygons on both sides

    for (int i = 0; i < 2; i++) {
        if (temporary_brushes[i].num_sides < 3) {
            return false;
        }

        if (!temporary_brushes[i].update_bounds()) {
            return false;
        }

        for (int j = 0; j < 3; j++) {
            if (temporary_brushes[i].bounds.mins()[j] < -qbsp_options.worldextent.value() ||
                temporary_brushes[i].bounds.maxs()[j] > qbsp_options.worldextent.value()) {
                return false;
            }
        }
    }

    // add the midwinding to both sides
    // FIXME: check if we can remove this/if BrushVolume below
    // will have the same result either way
    for (int i = 0; i < 2; i++) {
        stack_side_t &cs = temporary_brushes[i].sides[temporary_brushes[i].num_sides++];
        new (&cs) stack_side_t;

        const bool brushOnFront = (i == 0);

        cs.planenum = planenum ^ i ^ 1;

        if (brushOnFront) {
            cs.w = midwinding.flip();
        } else {
            cs.w = std::move(midwinding);
        }
    }

    for (int i = 0; i < 2; i++) {
        double v1 =
            BrushVolume(temporary_brushes[i].sides, temporary_brushes[i].sides + temporary_brushes[i].num_sides);
        if (v1 < qbsp_options.microvolume.value()) {
            return false;
        }
    }

    return true;
}

static bspbrush_t::ptr MaterializeAxialBoxBrush(const aabb3d &bounds, const std::array<size_t, 6> &box_planes)
{
    auto b = bspbrush_t::make_ptr();
    b->bounds = bounds;
    b->sides.resize(6);
    const qvec3d &lo = bounds.mins();
    const qvec3d &hi = bounds.maxs();

    // Exact 4-vertex outward-facing rectangles for each axis-aligned box face
    // Matching BrushFromBounds: 0:+X, 1:+Y, 2:+Z, 3:-X, 4:-Y, 5:-Z (CW winding viewed from outside)
    auto make_quad = [](const qvec3d &a, const qvec3d &bpt, const qvec3d &c, const qvec3d &d) {
        winding_t w(4);
        w[0] = a;
        w[1] = bpt;
        w[2] = c;
        w[3] = d;
        return w;
    };

    // +X (normal +1,0,0): cross(v1-v0, v2-v0) points +X or -X? In Quake windings are CW when looking at front -> (p1-p0)x(p2-p0) points -normal.
    // Let's use BaseWinding + clip via CreateBrushWindings? Wait: direct quads are O(1), let's verify orientation:
    // For +X face (x=hi.x): (hi.x, lo.y, lo.z) -> (hi.x, lo.y, hi.z) -> (hi.x, hi.y, hi.z) -> (hi.x, hi.y, lo.z):
    // e1 = (0,0,dz), e2 = (0,dy,0), e1 x e2 = (-dy*dz, 0, 0) = -normal (+X)! Matches Quake CW winding!
    b->sides[0].planenum = box_planes[0];
    b->sides[0].w = make_quad({hi[0], lo[1], lo[2]}, {hi[0], lo[1], hi[2]}, {hi[0], hi[1], hi[2]}, {hi[0], hi[1], lo[2]});
    // +Y (y=hi.y): e1=(dx,0,0), e2=(0,0,dz), e1 x e2 = (0, -dx*dz, 0) = -normal (+Y)!
    b->sides[1].planenum = box_planes[1];
    b->sides[1].w = make_quad({lo[0], hi[1], lo[2]}, {hi[0], hi[1], lo[2]}, {hi[0], hi[1], hi[2]}, {lo[0], hi[1], hi[2]});
    // +Z (z=hi.z): e1=(0,dy,0), e2=(dx,0,0), e1 x e2 = (0, 0, -dx*dy) = -normal (+Z)!
    b->sides[2].planenum = box_planes[2];
    b->sides[2].w = make_quad({lo[0], lo[1], hi[2]}, {lo[0], hi[1], hi[2]}, {hi[0], hi[1], hi[2]}, {hi[0], lo[1], hi[2]});
    // -X (x=lo.x): e1=(0,dy,0), e2=(0,0,dz), e1 x e2 = (+dy*dz, 0, 0) = -normal (-X)!
    b->sides[3].planenum = box_planes[3];
    b->sides[3].w = make_quad({lo[0], lo[1], lo[2]}, {lo[0], hi[1], lo[2]}, {lo[0], hi[1], hi[2]}, {lo[0], lo[1], hi[2]});
    // -Y (y=lo.y): e1=(0,0,dz), e2=(dx,0,0), e1 x e2 = (0, +dx*dz, 0) = -normal (-Y)!
    b->sides[4].planenum = box_planes[4];
    b->sides[4].w = make_quad({lo[0], lo[1], lo[2]}, {lo[0], lo[1], hi[2]}, {hi[0], lo[1], hi[2]}, {hi[0], lo[1], lo[2]});
    // -Z (z=lo.z): e1=(dx,0,0), e2=(0,dy,0), e1 x e2 = (0, 0, +dx*dy) = -normal (-Z)!
    b->sides[5].planenum = box_planes[5];
    b->sides[5].w = make_quad({lo[0], lo[1], lo[2]}, {hi[0], lo[1], lo[2]}, {hi[0], hi[1], lo[2]}, {lo[0], hi[1], lo[2]});

    return b;
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
static bool CheckSplitAxialBoxNonAxial(
    const aabb3d &bounds, const std::array<size_t, 6> &box_planes, size_t planenum)
{
    const qplane3d &split = map.planes[planenum];
    const qvec3d &lo = bounds.mins();
    const qvec3d &hi = bounds.maxs();
    const double we = qbsp_options.worldextent.value();
    const double microvol = qbsp_options.microvolume.value();

    // Stack-only in-place clip of split plane against the 6 box planes
    stack_winding_t midwinding = BaseWindingForPlane<stack_winding_t>(split);
    for (int i = 0; i < 6; ++i) {
        if (!midwinding.clip_back_in_place(map.planes[box_planes[i]])) {
            return false;
        }
    }
    if (WindingIsTiny(midwinding, 0.02)) {
        return false;
    }

    stack_winding_t box_w[6];
    auto fill_quad = [](stack_winding_t &sw, const qvec3d &a, const qvec3d &bpt, const qvec3d &c, const qvec3d &d) {
        sw.resize(4);
        sw[0] = a;
        sw[1] = bpt;
        sw[2] = c;
        sw[3] = d;
    };
    fill_quad(box_w[0], {hi[0], lo[1], lo[2]}, {hi[0], lo[1], hi[2]}, {hi[0], hi[1], hi[2]}, {hi[0], hi[1], lo[2]});
    fill_quad(box_w[1], {lo[0], hi[1], lo[2]}, {hi[0], hi[1], lo[2]}, {hi[0], hi[1], hi[2]}, {lo[0], hi[1], hi[2]});
    fill_quad(box_w[2], {lo[0], lo[1], hi[2]}, {lo[0], hi[1], hi[2]}, {hi[0], hi[1], hi[2]}, {hi[0], lo[1], hi[2]});
    fill_quad(box_w[3], {lo[0], lo[1], lo[2]}, {lo[0], hi[1], lo[2]}, {lo[0], hi[1], hi[2]}, {lo[0], lo[1], hi[2]});
    fill_quad(box_w[4], {lo[0], lo[1], lo[2]}, {lo[0], lo[1], hi[2]}, {hi[0], lo[1], hi[2]}, {hi[0], lo[1], lo[2]});
    fill_quad(box_w[5], {lo[0], lo[1], lo[2]}, {hi[0], lo[1], lo[2]}, {hi[0], hi[1], lo[2]}, {lo[0], hi[1], lo[2]});

    stack_side_t sides_buf[2][7];
    twosided<stack_brush_t> temporary_brushes;
    for (int i = 0; i < 2; ++i) {
        temporary_brushes[i].sides = sides_buf[i];
        temporary_brushes[i].num_sides = 0;
    }

    for (int f = 0; f < 6; ++f) {
        auto cw = box_w[f].clip<stack_winding_storage_t>(split, 0);
        for (size_t j = 0; j < 2; ++j) {
            if (!cw[j]) {
                continue;
            }
            stack_side_t &fc = temporary_brushes[j].sides[temporary_brushes[j].num_sides++];
            fc.planenum = box_planes[f];
            fc.w = std::move(*cw[j]);
        }
    }

    for (int i = 0; i < 2; ++i) {
        if (temporary_brushes[i].num_sides < 3 || !temporary_brushes[i].update_bounds()) {
            temporary_brushes[0].num_sides = 0;
            temporary_brushes[1].num_sides = 0;
            return false;
        }
        for (int j = 0; j < 3; ++j) {
            if (temporary_brushes[i].bounds.mins()[j] < -we || temporary_brushes[i].bounds.maxs()[j] > we) {
                temporary_brushes[0].num_sides = 0;
                temporary_brushes[1].num_sides = 0;
                return false;
            }
        }
    }

    for (int i = 0; i < 2; ++i) {
        stack_side_t &cs = temporary_brushes[i].sides[temporary_brushes[i].num_sides++];
        cs.planenum = planenum ^ i ^ 1;
        cs.w = (i == 0) ? midwinding.flip() : std::move(midwinding);
    }

    bool ok = true;
    for (int i = 0; i < 2; ++i) {
        double v1 =
            BrushVolume(temporary_brushes[i].sides, temporary_brushes[i].sides + temporary_brushes[i].num_sides);
        if (v1 < microvol) {
            ok = false;
            break;
        }
    }
    temporary_brushes[0].num_sides = 0;
    temporary_brushes[1].num_sides = 0;
    return ok;
}

static bool CheckSplitAxialBox(const aabb3d &bounds, const std::array<size_t, 6> &box_planes, size_t planenum)
{
    const qbsp_plane_t &split_plane = map.planes[planenum];
    const qvec3d &lo = bounds.mins();
    const qvec3d &hi = bounds.maxs();
    const double we = qbsp_options.worldextent.value();
    const double microvol = qbsp_options.microvolume.value();

    // Fast O(1) exact path for axial split of an axial box (no stack frame probe)
    if (split_plane.get_type() < plane_type_t::PLANE_ANYX) {
        const int axis = static_cast<int>(split_plane.get_type());
        const double dist = split_plane.get_dist();
        const double d_front = hi[axis] - dist;
        const double d_back = lo[axis] - dist;
        if (d_front < 0.1 || d_back > -0.1) {
            return false;
        }
        const int a1 = (axis + 1) % 3;
        const int a2 = (axis + 2) % 3;
        const double dx1 = hi[a1] - lo[a1];
        const double dx2 = hi[a2] - lo[a2];
        if (dx1 <= 0.02 || dx2 <= 0.02) {
            return false;
        }
        if (lo[0] <= -we || hi[0] >= we || lo[1] <= -we || hi[1] >= we || lo[2] <= -we || hi[2] >= we) {
            return false;
        }
        const double area = dx1 * dx2;
        return (area * d_front >= microvol) && (area * (-d_back) >= microvol);
    }

    // Non-axial plane vs axial box: O(1) support-point reject first
    const qplane3d &split = split_plane;
    double d_front = -split.dist;
    double d_back = -split.dist;
    for (int i = 0; i < 3; ++i) {
        if (split.normal[i] >= 0.0) {
            d_front += split.normal[i] * hi[i];
            d_back += split.normal[i] * lo[i];
        } else {
            d_front += split.normal[i] * lo[i];
            d_back += split.normal[i] * hi[i];
        }
    }
    if (d_front < 0.1 || d_back > -0.1) {
        return false;
    }

    return CheckSplitAxialBoxNonAxial(bounds, box_planes, planenum);
}

inline bool CheckPlaneAgainstVolume(size_t planenum, const node_t *node)
{
    if (node->volume_is_axial_box) {
        return CheckSplitAxialBox(node->bounds, node->volume_box_planes, planenum);
    }
    if (!node->volume)
        return false;

    bool valid = CheckSplitBrush(node->volume, planenum);
#ifdef PARANOID
    auto [front, back] = SplitBrush(node->volume, planenum, nullptr);
    Q_assert(valid == (front && back));
#endif
    return valid;
}

/*
 * Split a bounding box by a plane; The front and back bounds returned
 * are such that they completely contain the portion of the input box
 * on that side of the plane. Therefore, if the split plane is
 * non-axial, then the returned bounds will overlap.
 */
inline void DivideBounds(const aabb3d &in_bounds, const qbsp_plane_t &split, aabb3d &front_bounds, aabb3d &back_bounds)
{
    int a, b, c, i, j;
    double dist1, dist2, mid, split_mins, split_maxs;
    qvec3d corner;

    front_bounds = back_bounds = in_bounds;

    if (split.get_type() < plane_type_t::PLANE_ANYX) {
        front_bounds[0][static_cast<size_t>(split.get_type())] = back_bounds[1][static_cast<size_t>(split.get_type())] =
            split.get_dist();
        return;
    }

    /* Make proper sloping cuts... */
    for (a = 0; a < 3; ++a) {
        /* Check for parallel case... no intersection */
        if (fabs(split.get_normal()[a]) < NORMAL_EPSILON)
            continue;

        b = (a + 1) % 3;
        c = (a + 2) % 3;

        split_mins = in_bounds.maxs()[a];
        split_maxs = in_bounds.mins()[a];
        for (i = 0; i < 2; ++i) {
            corner[b] = in_bounds[i][b];
            for (j = 0; j < 2; ++j) {
                corner[c] = in_bounds[j][c];

                corner[a] = in_bounds[0][a];
                dist1 = split.distance_to(corner);

                corner[a] = in_bounds[1][a];
                dist2 = split.distance_to(corner);

                mid = in_bounds[1][a] - in_bounds[0][a];
                mid *= (dist1 / (dist1 - dist2));
                mid += in_bounds[0][a];

                split_mins = std::max(std::min(mid, split_mins), in_bounds.mins()[a]);
                split_maxs = std::min(std::max(mid, split_maxs), in_bounds.maxs()[a]);
            }
        }
        if (split.get_normal()[a] > 0) {
            front_bounds[0][a] = split_mins;
            back_bounds[1][a] = split_maxs;
        } else {
            back_bounds[0][a] = split_mins;
            front_bounds[1][a] = split_maxs;
        }
    }
}

inline double SplitPlaneMetric(const qbsp_plane_t &p, const aabb3d &bounds)
{
    aabb3d f, b;

    DivideBounds(bounds, p, f, b);

    // i.e. a good split will have equal volumes on front and back.
    // a bad split will have all of the volume on one side.
    return fabs(f.volume() - b.volume());
}

/*
==================
ChooseMidPlaneFromList

The clipping hull BSP doesn't worry about avoiding splits
==================
*/
static side_t *ChooseMidPlaneFromList(const bspbrush_t::container &brushes, const node_t *node)
{
    double bestaxialmetric = VECT_MAX;
    side_t *bestaxialplane = nullptr;

    double bestanymetric = VECT_MAX;
    side_t *bestanyplane = nullptr;

    // Thread-local generation-stamped cache of planes that already failed CheckPlaneAgainstVolume
    // for this node, avoiding redundant 3D convex clips on shared planes.
    thread_local static std::vector<uint32_t> failed_gen;
    thread_local static uint32_t cur_gen = 0;
    if (++cur_gen == 0) {
        std::fill(failed_gen.begin(), failed_gen.end(), 0u);
        cur_gen = 1;
    }

    // the search order goes: (changed from q2 tools - see q2_detail_leak_test.map for the issue
    // with the vanilla q2 tools method):
    //
    //   0. visible-structural
    //   1. nonvisible-structural,
    //   2. visible-detail
    //   3. nonvisible-detail.
    //
    // If any valid plane is available in a pass, no further
    // passes will be tried.
    constexpr int numpasses = 4;
    for (int pass = 0; pass < numpasses; pass++) {
        for (auto &brush : brushes) {
            // FIXME: these conditions need to be kept in sync with SelectSplitPlane
            // ideally, should be deduplicated somehow
            if ((pass >= 2) != brush->contents.is_any_detail())
                continue;
            for (auto &side : brush->sides) {
                if (side.bevel)
                    continue; // never use a bevel as a spliter
                if (!side.w)
                    continue; // nothing visible, so it can't split
                if (side.onnode)
                    continue; // allready a node splitter
                if (side.get_texinfo().flags.is_hintskip())
                    continue; // skip surfaces are never chosen
                if (side.is_visible() != (pass == 0 || pass == 2))
                    continue; // only check visible faces on pass 0/2

                const qbsp_plane_t &plane = side.get_positive_plane();
                const bool is_axial = (plane.get_type() < plane_type_t::PLANE_ANYX);

                // Axial planes always beat non-axial planes at return time
                if (!is_axial && bestaxialplane != nullptr) {
                    continue;
                }

                // Compute cheap O(1) metric BEFORE expensive CheckPlaneAgainstVolume
                const double metric = SplitPlaneMetric(plane, node->bounds);
                if (is_axial) {
                    if (metric >= bestaxialmetric) {
                        continue;
                    }
                } else {
                    if (metric >= bestanymetric) {
                        continue;
                    }
                }

                const size_t positive_planenum = side.planenum & ~1;
                const size_t pslot = positive_planenum >> 1;

#if CHECK_PLANE_AGAINST_VOLUME
                if (pslot < failed_gen.size() && failed_gen[pslot] == cur_gen) {
                    continue;
                }
                if (!CheckPlaneAgainstVolume(positive_planenum, node)) {
                    if (pslot >= failed_gen.size()) {
                        failed_gen.resize(pslot + 1024, 0u);
                    }
                    failed_gen[pslot] = cur_gen;
                    continue; // would produce a tiny volume
                }
#endif

                if (metric < bestanymetric) {
                    bestanymetric = metric;
                    bestanyplane = &side;
                }

                if (is_axial && metric < bestaxialmetric) {
                    bestaxialmetric = metric;
                    bestaxialplane = &side;
                }
            }
        }

        // if we found a good plane, don't bother trying any
        // other passes
        if (bestaxialplane || bestanyplane)
            break;
    }

    // prefer the axial split
    return bestaxialplane ? bestaxialplane : bestanyplane;
}

/*
================
SelectSplitPlane

Using heuristics, chooses a plane to partition the brushes with.
Returns nullopt if there are no valid planes to split with.
================
*/
static side_t *SelectSplitPlane(
    const bspbrush_t::container &brushes, node_t *node, tree_split_t split_type, local_bsp_stats_t &stats)
{
    // no brushes left to split, so we can't use any plane.
    if (!brushes.size()) {
        return nullptr;
    }

    if (split_type != tree_split_t::PRECISE) {
        if (split_type == tree_split_t::AUTO) {

            // decide if we should switch to the midsplit method
            if (qbsp_options.midsplitbrushfraction.value() != 0.0) {
                // new way (opt-in)
                // how much of the map are we partitioning?
                double fractionOfMap = brushes.size() / (double)map.total_brushes;
                if (fractionOfMap > qbsp_options.midsplitbrushfraction.value()) {
                    split_type = tree_split_t::FAST;
                }
            } else {
                // old way (ericw-tools 0.15.2+)
                if (qbsp_options.maxnodesize.value() >= 64) {
                    const double maxnodesize = qbsp_options.maxnodesize.value() - qbsp_options.epsilon.value();

                    if ((node->bounds.maxs()[0] - node->bounds.mins()[0]) > maxnodesize ||
                        (node->bounds.maxs()[1] - node->bounds.mins()[1]) > maxnodesize ||
                        (node->bounds.maxs()[2] - node->bounds.mins()[2]) > maxnodesize) {
                        split_type = tree_split_t::FAST;
                    }
                }
            }
        }

        if (split_type == tree_split_t::FAST) {
            if (auto mid_plane = ChooseMidPlaneFromList(brushes, node)) {
                stats.c_midsplit++;

                for (auto &b : brushes) {
                    b->side = TestBrushToPlanenum(*b, mid_plane->planenum & ~1, nullptr, nullptr, nullptr);
                }

                return mid_plane;
            }
        }
    }

    side_t *bestside = nullptr;
    int bestvalue = -99999;

    thread_local static std::vector<uint32_t> seen_plane_gen;
    thread_local static uint32_t seen_cur_gen = 0;
    thread_local static std::vector<side_t *> candidates;

    // Pack brush bounds into flat SoA arrays for large brush sets so candidate
    // plane evaluation rejects ~98% of brushes in L1 cache without chasing shared_ptr<bspbrush_t>.
    const size_t nb = brushes.size();
    const bool use_soa = (nb >= 32);
    std::vector<double> soa_min_x, soa_max_x, soa_min_y, soa_max_y, soa_min_z, soa_max_z;
    if (use_soa) {
        soa_min_x.resize(nb);
        soa_max_x.resize(nb);
        soa_min_y.resize(nb);
        soa_max_y.resize(nb);
        soa_min_z.resize(nb);
        soa_max_z.resize(nb);
        for (size_t bi = 0; bi < nb; ++bi) {
            const aabb3d &bb = brushes[bi]->bounds;
            soa_min_x[bi] = bb.mins()[0];
            soa_max_x[bi] = bb.maxs()[0];
            soa_min_y[bi] = bb.mins()[1];
            soa_max_y[bi] = bb.maxs()[1];
            soa_min_z[bi] = bb.mins()[2];
            soa_max_z[bi] = bb.maxs()[2];
        }
    }
    const double *soa_mins[3] = {soa_min_x.data(), soa_min_y.data(), soa_min_z.data()};
    const double *soa_maxs[3] = {soa_max_x.data(), soa_max_y.data(), soa_max_z.data()};

    // the search order goes: (changed from q2 tools - see q2_detail_leak_test.map for the issue
    // with the vanilla q2 tools method):
    //
    //   0. visible-structural
    //   1. nonvisible-structural,
    //   2. visible-detail
    //   3. nonvisible-detail.
    //
    // If any valid plane is available in a pass, no further
    // passes will be tried.
    constexpr int numpasses = 4;
    for (int pass = 0; pass < numpasses; pass++) {
        if (++seen_cur_gen == 0) {
            std::fill(seen_plane_gen.begin(), seen_plane_gen.end(), 0u);
            seen_cur_gen = 1;
        }
        candidates.clear();

        for (auto &brush : brushes) {
            if ((pass >= 2) != brush->contents.is_any_detail())
                continue;
            for (auto &side : brush->sides) {
                if (side.bevel)
                    continue; // never use a bevel as a spliter
                if (!side.w)
                    continue; // nothing visible, so it can't split
                if (side.onnode)
                    continue; // allready a node splitter
                if (side.get_texinfo().flags.is_hintskip())
                    continue; // skip surfaces are never chosen
                if (side.is_visible() != (pass == 0 || pass == 2))
                    continue; // only check visible faces on pass 0/2

                const size_t pslot = side.planenum >> 1;
                if (pslot >= seen_plane_gen.size()) {
                    seen_plane_gen.resize(pslot + 1024, 0u);
                }
                if (seen_plane_gen[pslot] == seen_cur_gen) {
                    continue; // already queued this positive plane
                }
                seen_plane_gen[pslot] = seen_cur_gen;
                candidates.push_back(&side);
            }
        }

        if (candidates.empty()) {
            continue;
        }

        auto eval_candidate = [&](side_t *side_ptr) -> int {
            const size_t positive_planenum = side_ptr->planenum & ~1;
            const qbsp_plane_t &plane = side_ptr->get_positive_plane();

            CheckPlaneAgainstParents(positive_planenum, node);

#if CHECK_PLANE_AGAINST_VOLUME
            if (!CheckPlaneAgainstVolume(positive_planenum, node))
                return INT_MIN; // would produce a tiny volume
#endif

            int front = 0;
            int back = 0;
            int facing = 0;
            int splits = 0;
            int epsilonbrush = 0;
            bool hintsplit = false;

            if (use_soa) {
                if (plane.get_type() < plane_type_t::PLANE_ANYX) {
                    const int axis = static_cast<int>(plane.get_type());
                    const double dist_hi = plane.get_dist() + PLANESIDE_EPSILON;
                    const double dist_lo = plane.get_dist() - PLANESIDE_EPSILON;
                    const double *bmins = soa_mins[axis];
                    const double *bmaxs = soa_maxs[axis];
                    for (size_t bi = 0; bi < nb; ++bi) {
                        if (bmins[bi] > dist_hi) {
                            front++;
                            continue;
                        }
                        if (bmaxs[bi] < dist_lo) {
                            back++;
                            continue;
                        }
                        int bsplits;
                        int s = TestBrushToPlanenum(*brushes[bi], positive_planenum, &bsplits, &hintsplit, &epsilonbrush);
                        splits += bsplits;
                        if (bsplits && (s & PSIDE_FACING))
                            Error("PSIDE_FACING with splits");
                        if (s & PSIDE_FACING)
                            facing++;
                        if (s & PSIDE_FRONT)
                            front++;
                        if (s & PSIDE_BACK)
                            back++;
                    }
                } else {
                    const qvec3d &n = plane.get_normal();
                    const double d = plane.get_dist();
                    const double *lx0 = (n[0] < 0) ? soa_min_x.data() : soa_max_x.data();
                    const double *tx0 = (n[0] < 0) ? soa_max_x.data() : soa_min_x.data();
                    const double *lx1 = (n[1] < 0) ? soa_min_y.data() : soa_max_y.data();
                    const double *tx1 = (n[1] < 0) ? soa_max_y.data() : soa_min_y.data();
                    const double *lx2 = (n[2] < 0) ? soa_min_z.data() : soa_max_z.data();
                    const double *tx2 = (n[2] < 0) ? soa_max_z.data() : soa_min_z.data();
                    const double nx = n[0], ny = n[1], nz = n[2];
                    const double d_hi = d + PLANESIDE_EPSILON;
                    const double d_lo = d - PLANESIDE_EPSILON;
                    for (size_t bi = 0; bi < nb; ++bi) {
                        if (nx * tx0[bi] + ny * tx1[bi] + nz * tx2[bi] > d_hi) {
                            front++;
                            continue;
                        }
                        if (nx * lx0[bi] + ny * lx1[bi] + nz * lx2[bi] < d_lo) {
                            back++;
                            continue;
                        }
                        int bsplits;
                        int s = TestBrushToPlanenum(*brushes[bi], positive_planenum, &bsplits, &hintsplit, &epsilonbrush);
                        splits += bsplits;
                        if (bsplits && (s & PSIDE_FACING))
                            Error("PSIDE_FACING with splits");
                        if (s & PSIDE_FACING)
                            facing++;
                        if (s & PSIDE_FRONT)
                            front++;
                        if (s & PSIDE_BACK)
                            back++;
                    }
                }
            } else {
                for (const auto &test : brushes) {
                    int bsplits;
                    int s = TestBrushToPlanenum(*test, positive_planenum, &bsplits, &hintsplit, &epsilonbrush);

                    splits += bsplits;
                    if (bsplits && (s & PSIDE_FACING))
                        Error("PSIDE_FACING with splits");

                    if (s & PSIDE_FACING)
                        facing++;
                    if (s & PSIDE_FRONT)
                        front++;
                    if (s & PSIDE_BACK)
                        back++;
                }
            }

            int value = 5 * facing - 5 * splits - std::abs(front - back);
            if (plane.get_type() < plane_type_t::PLANE_ANYX)
                value += 5; // axial is better
            value -= epsilonbrush * 1000; // avoid!

            // never split a hint side except with another hint
            if (hintsplit && !(side_ptr->get_texinfo().flags.is_hint()))
                value = -9999999;

            return value;
        };

        const size_t ncand = candidates.size();
        if (ncand >= 16 && ncand * brushes.size() >= 16384) {
            std::vector<int> values(ncand, INT_MIN);
            std::vector<side_t *> local_cands(candidates.begin(), candidates.end());
            tbb::parallel_for(static_cast<size_t>(0), ncand, [&](size_t ci) {
                values[ci] = eval_candidate(local_cands[ci]);
            });
            for (size_t ci = 0; ci < ncand; ++ci) {
                if (values[ci] > bestvalue) {
                    bestvalue = values[ci];
                    bestside = local_cands[ci];
                }
            }
        } else {
            for (size_t ci = 0; ci < ncand; ++ci) {
                const int value = eval_candidate(candidates[ci]);
                if (value > bestvalue) {
                    bestvalue = value;
                    bestside = candidates[ci];
                }
            }
        }

        // if we found a good plane, don't bother trying any
        // other passes
        if (bestside) {
            if (pass >= 2)
                node->get_nodedata()->detail_separator = true; // not needed for vis
            break;
        }
    }

    if (!bestside) {
        return nullptr;
    }

    const size_t best_positive_plane = bestside->planenum & ~1;
    for (auto &test : brushes) {
        test->side = TestBrushToPlanenum(*test, best_positive_plane, nullptr, nullptr, nullptr);
    }

    if (!bestside->is_visible()) {
        stats.c_nonvis++;
    }

    stats.c_qbsp3++;

    return bestside;
}

/*
================
SplitBrushList
================
*/
static std::array<bspbrush_t::container, 2> SplitBrushList(
    bspbrush_t::container brushes, size_t planenum, local_bsp_stats_t &stats)
{
    std::array<bspbrush_t::container, 2> result;

    for (auto &brush : brushes) {
        int sides = brush->side;

        if (sides == PSIDE_BOTH) {
            // split into two brushes (destructively)
            auto [front, back] = SplitBrush(std::move(brush), planenum, &stats);

            if (front) {
                result[0].push_back(std::move(front));
            }

            if (back) {
                result[1].push_back(std::move(back));
            }
            continue;
        }

        // if the planenum is actually a part of the brush
        // find the plane and flag it as used so it won't be tried
        // as a splitter again
        if (sides & PSIDE_FACING) {
            for (auto &side : brush->sides) {
                if ((side.planenum & ~1) == planenum) {
                    side.onnode = true;
                }
            }
        }

        if (sides & PSIDE_FRONT) {
            result[0].push_back(std::move(brush));
            continue;
        }
        if (sides & PSIDE_BACK) {
            result[1].push_back(std::move(brush));
            continue;
        }
    }

    return result;
}

/*
==================
BuildTree_r

Called in parallel.
==================
*/
static void BuildTree_r(tree_t &tree, int level, node_t *node, bspbrush_t::container brushes, tree_split_t split_type,
    bsp_stats_ets_t &ets_stats, logging::percent_clock &clock)
{
    local_bsp_stats_t &stats = ets_stats.local();

    // find the best plane to use as a splitter
    auto *bestside = SelectSplitPlane(brushes, node, split_type, stats);

    if (!bestside) {
        // this is a leaf node
        clock();

        node->make_leaf();

        stats.c_leafs++;
        LeafNode(node, std::move(brushes), stats);

        return;
    }

    clock();

    // this is a splitplane node
    stats.c_nodes++;

    // make sure this was a positive-facing split
    size_t bestplane = bestside->planenum & ~1;
    Q_assert(!(bestplane & 1));

    nodedata_t *nodedata = node->get_nodedata();
    nodedata->planenum = bestplane;

    auto &plane = map.get_plane(bestplane);
    auto children = SplitBrushList(std::move(brushes), bestplane, stats);

    // allocate both children from a thread-local batch of 64 nodes to cut concurrent_vector atomic contention
    if (stats.node_remaining < 2) {
        stats.node_cursor = tree.nodes.grow_by(64);
        stats.node_remaining = 64;
    }
    auto child_it = stats.node_cursor;
    stats.node_cursor += 2;
    stats.node_remaining -= 2;
    for (int i = 0; i < 2; i++, ++child_it) {
        auto &newnode = nodedata->children[i] = &(*child_it);
        newnode->parent = node;
        newnode->bounds = node->bounds;
    }

    for (int i = 0; i < 3; i++) {
        if (plane.get_normal()[i] == 1.0) {
            nodedata->children[0]->bounds[0][i] = plane.get_dist();
            nodedata->children[1]->bounds[1][i] = plane.get_dist();
            break;
        }
    }

    // to save time/memory we can destroy node's volume at this point
    if (node->volume_is_axial_box) {
        const auto &bp = node->volume_box_planes;
        if (plane.get_type() < plane_type_t::PLANE_ANYX) {
            const int axis = static_cast<int>(plane.get_type());
            const double dist = plane.get_dist();
            const qvec3d &lo = node->bounds.mins();
            const qvec3d &hi = node->bounds.maxs();
            const double d_front = hi[axis] - dist;
            const double d_back = lo[axis] - dist;
            const int a1 = (axis + 1) % 3;
            const int a2 = (axis + 2) % 3;
            const double dx1 = hi[a1] - lo[a1];
            const double dx2 = hi[a2] - lo[a2];
            const double we = qbsp_options.worldextent.value();
            const bool inside_we =
                (lo[0] > -we && hi[0] < we && lo[1] > -we && hi[1] < we && lo[2] > -we && hi[2] < we);
            if (d_front >= 0.1 && d_back <= -0.1 && dx1 > 0.02 && dx2 > 0.02 && inside_we) {
                const double area = dx1 * dx2;
                const double microvol = qbsp_options.microvolume.value();
                if (area * d_front >= microvol) {
                    nodedata->children[0]->volume_is_axial_box = true;
                    nodedata->children[0]->volume_box_planes = bp;
                    nodedata->children[0]->volume_box_planes[3 + axis] = bestplane ^ 1;
                } else {
                    stats.c_tinyvolumes++;
                }
                if (area * (-d_back) >= microvol) {
                    nodedata->children[1]->volume_is_axial_box = true;
                    nodedata->children[1]->volume_box_planes = bp;
                    nodedata->children[1]->volume_box_planes[axis] = bestplane;
                } else {
                    stats.c_tinyvolumes++;
                }
            } else {
                auto vol = MaterializeAxialBoxBrush(node->bounds, bp);
                auto children_volumes = SplitBrush(std::move(vol), bestplane, &stats);
                nodedata->children[0]->volume = std::move(children_volumes[0]);
                nodedata->children[1]->volume = std::move(children_volumes[1]);
            }
        } else {
            auto vol = MaterializeAxialBoxBrush(node->bounds, bp);
            auto children_volumes = SplitBrush(std::move(vol), bestplane, &stats);
            nodedata->children[0]->volume = std::move(children_volumes[0]);
            nodedata->children[1]->volume = std::move(children_volumes[1]);
        }
        node->volume_is_axial_box = false;
    } else if (node->volume) {
        auto children_volumes = SplitBrush(std::move(node->volume), bestplane, &stats);
        node->volume = nullptr;
        nodedata->children[0]->volume = std::move(children_volumes[0]);
        nodedata->children[1]->volume = std::move(children_volumes[1]);
    }

    // recursively process children (avoid task_group overhead on tiny subtrees)
    if (level < 12 && (children[0].size() + children[1].size()) >= 24) {
        tbb::task_group g;
        g.run([&]() {
            BuildTree_r(tree, level + 1, nodedata->children[0], std::move(children[0]), split_type, ets_stats, clock);
        });
        g.run([&]() {
            BuildTree_r(tree, level + 1, nodedata->children[1], std::move(children[1]), split_type, ets_stats, clock);
        });
        g.wait();
    } else {
        BuildTree_r(tree, level + 1, nodedata->children[0], std::move(children[0]), split_type, ets_stats, clock);
        BuildTree_r(tree, level + 1, nodedata->children[1], std::move(children[1]), split_type, ets_stats, clock);
    }
}

struct brushbsp_input_stats_t : logging::stat_tracker_t
{
    stat &brushes = register_stat("brushes");
    stat &faces = register_stat("visible faces");
    stat &nonvis_faces = register_stat("non-visible faces");
    stat &clip_faces = register_stat("clip faces");
};

/*
==================
BrushBSP
==================
*/
void BrushBSP(tree_t &tree, mapentity_t &entity, const bspbrush_t::container &brushlist, tree_split_t split_type)
{
    logging::header(__func__);

    // NOTE: entity bounds may include brushes that were deleted
    // from the brush list (e.g. clip brushes in Q1 hull 0 still need to affect the model/node bounds)
    // so start with that.
    tree.bounds = entity.bounds;

    if (brushlist.empty()) {
        /*
         * We allow an entity to be constructed with no visible brushes
         * (i.e. all clip brushes), but need to construct a simple empty
         * collision hull for the engine. Probably could be done a little
         * smarter, but this works.
         */
        auto headnode = tree.create_node();
        headnode->bounds = entity.bounds;

        auto *nodedata = headnode->get_nodedata();

        // The choice of plane is mostly unimportant, but having it at (0, 0, 0) affects
        // the node bounds calculation.
        nodedata->planenum = 0;
        nodedata->children[0] = tree.create_node();
        nodedata->children[0]->make_leaf();
        nodedata->children[0]->get_leafdata()->contents = contentflags_t::make(EWT_VISCONTENTS_EMPTY);
        nodedata->children[0]->parent = headnode;
        nodedata->children[1] = tree.create_node();
        nodedata->children[1]->make_leaf();
        nodedata->children[1]->get_leafdata()->contents = contentflags_t::make(EWT_VISCONTENTS_EMPTY);
        nodedata->children[1]->parent = headnode;

        tree.headnode = headnode;

        return;
    }

    {
        brushbsp_input_stats_t stats;
        stats.brushes += brushlist.size();

        for (const auto &b : brushlist) {

#if 0
            // fixme-brushbsp: why does this just print and do nothing? should
            // the brush be removed?
            double volume = BrushVolume(*b);
            if (volume < qbsp_options.microvolume.value()) {
                logging::print("WARNING: {}: microbrush\n",
                    b->mapbrush->line);
            }
#endif

            for (side_t &side : b->sides) {
                // since we're reusing bspbrush_t's across passes, we need to clear any data from the previous pass

                // behaviour break from qbsp3 - they would sometimes set `onnode` as a way to indicate "don't split on
                // this side". we can't do this since we're reusing brushes, and need to add a separate flag for that.
                side.onnode = false;

                if (side.bevel)
                    continue;
                if (!side.w)
                    continue;
                if (side.is_visible()) {
                    stats.faces++;
                } else {
                    stats.nonvis_faces++;
                }
            }

            tree.bounds += b->bounds;
        }
    }

    auto node = tree.create_node();

    node->bounds = tree.bounds.grow(SIDESPACE);
    if (!qbsp_options.debugleak.value() && !qbsp_options.debugbspbrushes.value() &&
        !qbsp_options.debugleafvolumes.value()) {
        // Lazily represent axial node volumes via bounds + 6 plane indices until a non-axial split occurs
        for (int i = 0; i < 3; i++) {
            qplane3d p_hi{};
            p_hi.normal[i] = 1;
            p_hi.dist = node->bounds.maxs()[i];
            node->volume_box_planes[i] = map.add_or_find_plane(p_hi);

            qplane3d p_lo{};
            p_lo.normal[i] = -1;
            p_lo.dist = -node->bounds.mins()[i];
            node->volume_box_planes[3 + i] = map.add_or_find_plane(p_lo);
        }
        node->volume_is_axial_box = true;
    } else {
        node->volume = BrushFromBounds(node->bounds);
    }

    tree.headnode = node;

    bspstats_t stats{};
    bsp_stats_ets_t ets_stats;

    {
        logging::percent_clock clock;
        BuildTree_r(tree, 0, tree.headnode, brushlist, split_type, ets_stats, clock);
    }

    for (const auto &ls : ets_stats) {
        stats.c_nodes.count += ls.c_nodes;
        stats.c_nonvis.count += ls.c_nonvis;
        stats.c_qbsp3.count += ls.c_qbsp3;
        stats.c_midsplit.count += ls.c_midsplit;
        stats.c_leafs.count += ls.c_leafs;
        stats.c_bogus.count += ls.c_bogus;
        stats.c_brushesremoved.count += ls.c_brushesremoved;
        stats.c_brushesonesided.count += ls.c_brushesonesided;
        stats.c_tinyvolumes.count += ls.c_tinyvolumes;
        stats.leafstats.add_counts(ls.leaf_contents, ls.leaf_total);
    }

    stats.print_stats();

    CountLeafs(tree.headnode);
}

/*
==================
BrushGE

Returns true if b1 is allowed to bite b2
==================
*/
inline bool BrushGE(const bspbrush_t &b1, const bspbrush_t &b2)
{
    if (b1.mapbrush->sort_key() < b2.mapbrush->sort_key())
        return false;

    // detail brushes never bite structural brushes
    if ((b1.contents.is_any_detail()) && !(b2.contents.is_any_detail())) {
        return false;
    }
    return b1.contents.is_any_solid() && b2.contents.is_any_solid();
}

/*
===============
BrushesDisjoint

Returns true if the two brushes definately do not intersect.
There will be false negatives for some non-axial combinations.
===============
*/
inline bool BrushesDisjoint(const bspbrush_t &a, const bspbrush_t &b)
{
    if (a.bounds.disjoint_or_touching(b.bounds)) {
        // bounding boxes don't overlap
        return true;
    }

    // check for opposing planes
    for (auto &as : a.sides) {
        for (auto &bs : b.sides) {
            if (as.planenum == (bs.planenum ^ 1)) {
                // opposite planes, so not touching
                return true;
            }
        }
    }

    return false; // might intersect
}

/*
===============
SubtractBrush

Returns a list of brushes that remain after B is subtracted from A.
May by empty if A is contained inside B.

The originals are undisturbed.
===============
*/
inline bspbrush_t::list SubtractBrush(const bspbrush_t::ptr &a, const bspbrush_t::ptr &b)
{
    bspbrush_t::list out;
    bspbrush_t::ptr in = a;

    for (auto &side : b->sides) {
        auto [front, back] = SplitBrush(in, side.planenum, nullptr);

        if (front) {
            // add to list
            out.push_front(front);
        }

        in = back;

        if (!in) {
            // didn't really intersect
            return {a};
        }
    }

    return out;
}

struct chopstats_t : logging::stat_tracker_t
{
    stat &c_swallowed = register_stat("brushes swallowed");
    stat &c_from_split = register_stat("brushes created from the chompening");
};

/*
=================
ChopBrushes

Carves any intersecting solid brushes into the minimum number
of non-intersecting brushes.

Modifies the input list and may free destroyed brushes.
=================
*/
void ChopBrushes(bspbrush_t::container &brushes, bool allow_fragmentation)
{
    size_t original_count = brushes.size();
    logging::funcheader();

    if (brushes.empty()) {
        return;
    }

    // Dynamic spatial hash grid + order_key keeps exact upstream brush ordering while
    // reducing O(N^2..N^3) overlap scans to O(N) local neighborhood queries.
    struct chop_node_t
    {
        bspbrush_t::ptr brush;
        uint64_t order_key = 0;
        std::list<chop_node_t>::iterator self_it;
        int32_t gx0 = 0, gy0 = 0, gz0 = 0;
        int32_t gx1 = 0, gy1 = 0, gz1 = 0;
        uint32_t visit_stamp = 0;
        bool is_large = false;
    };

    constexpr double CHOP_CELL_INV = 1.0 / 128.0;
    constexpr int64_t MAX_CELLS_PER_BRUSH = 64;
    constexpr uint64_t ORDER_STEP = 1ULL << 32;

    auto pack_cell = [](int32_t gx, int32_t gy, int32_t gz) -> uint64_t {
        const uint64_t x = static_cast<uint64_t>(static_cast<int64_t>(gx) + 524288ll) & 0xFFFFFull;
        const uint64_t y = static_cast<uint64_t>(static_cast<int64_t>(gy) + 524288ll) & 0xFFFFFull;
        const uint64_t z = static_cast<uint64_t>(static_cast<int64_t>(gz) + 524288ll) & 0xFFFFFull;
        return (x << 40) | (y << 20) | z;
    };

    std::list<chop_node_t> list;
    std::unordered_map<uint64_t, std::vector<chop_node_t *>> grid;
    grid.reserve(brushes.size() * 4);
    std::vector<chop_node_t *> large_nodes;

    auto grid_insert = [&](chop_node_t *n) {
        const aabb3d &b = n->brush->bounds;
        n->gx0 = static_cast<int32_t>(std::floor(b.mins()[0] * CHOP_CELL_INV));
        n->gy0 = static_cast<int32_t>(std::floor(b.mins()[1] * CHOP_CELL_INV));
        n->gz0 = static_cast<int32_t>(std::floor(b.mins()[2] * CHOP_CELL_INV));
        n->gx1 = static_cast<int32_t>(std::floor(b.maxs()[0] * CHOP_CELL_INV));
        n->gy1 = static_cast<int32_t>(std::floor(b.maxs()[1] * CHOP_CELL_INV));
        n->gz1 = static_cast<int32_t>(std::floor(b.maxs()[2] * CHOP_CELL_INV));
        const int64_t nx = static_cast<int64_t>(n->gx1) - n->gx0 + 1;
        const int64_t ny = static_cast<int64_t>(n->gy1) - n->gy0 + 1;
        const int64_t nz = static_cast<int64_t>(n->gz1) - n->gz0 + 1;
        if (nx <= 0 || ny <= 0 || nz <= 0 || nx > MAX_CELLS_PER_BRUSH || ny > MAX_CELLS_PER_BRUSH ||
            nz > MAX_CELLS_PER_BRUSH || nx * ny * nz > MAX_CELLS_PER_BRUSH) {
            n->is_large = true;
            large_nodes.push_back(n);
        } else {
            n->is_large = false;
            for (int32_t gx = n->gx0; gx <= n->gx1; ++gx) {
                for (int32_t gy = n->gy0; gy <= n->gy1; ++gy) {
                    for (int32_t gz = n->gz0; gz <= n->gz1; ++gz) {
                        grid[pack_cell(gx, gy, gz)].push_back(n);
                    }
                }
            }
        }
    };

    auto grid_remove = [&](chop_node_t *n) {
        if (n->is_large) {
            for (size_t i = 0; i < large_nodes.size(); ++i) {
                if (large_nodes[i] == n) {
                    large_nodes[i] = large_nodes.back();
                    large_nodes.pop_back();
                    return;
                }
            }
            return;
        }
        for (int32_t gx = n->gx0; gx <= n->gx1; ++gx) {
            for (int32_t gy = n->gy0; gy <= n->gy1; ++gy) {
                for (int32_t gz = n->gz0; gz <= n->gz1; ++gz) {
                    auto it = grid.find(pack_cell(gx, gy, gz));
                    if (it != grid.end()) {
                        auto &vec = it->second;
                        for (size_t i = 0; i < vec.size(); ++i) {
                            if (vec[i] == n) {
                                vec[i] = vec.back();
                                vec.pop_back();
                                break;
                            }
                        }
                    }
                }
            }
        }
    };

    auto relabel_all = [&]() {
        uint64_t k = ORDER_STEP;
        for (auto &n : list) {
            n.order_key = k;
            k += ORDER_STEP;
        }
    };

    auto splice_brushes_before = [&](std::list<chop_node_t>::iterator pos, bspbrush_t::list &new_brushes) {
        const size_t cnt = new_brushes.size();
        if (cnt == 0) {
            return;
        }
        uint64_t lo = (pos == list.begin()) ? 0ULL : std::prev(pos)->order_key;
        uint64_t hi = (pos == list.end()) ? (lo + ORDER_STEP * (cnt + 1)) : pos->order_key;
        bool need_relabel = (hi <= lo || (hi - lo) <= cnt);
        uint64_t step = need_relabel ? 1ULL : (hi - lo) / (cnt + 1);
        uint64_t cur_k = lo;
        for (auto &bp : new_brushes) {
            cur_k += step;
            auto ins = list.emplace(pos);
            ins->brush = std::move(bp);
            ins->order_key = cur_k;
            ins->self_it = ins;
            grid_insert(&(*ins));
        }
        new_brushes.clear();
        if (need_relabel) {
            relabel_all();
        }
    };

    uint64_t init_key = ORDER_STEP;
    for (auto &bp : brushes) {
        auto it = list.emplace(list.end());
        it->brush = std::move(bp);
        it->order_key = init_key;
        it->self_it = it;
        grid_insert(&(*it));
        init_key += ORDER_STEP;
    }
    brushes.clear();

    logging::percent_clock clock(list.size());
    chopstats_t stats;

    std::vector<chop_node_t *> candidates;
    candidates.reserve(64);
    uint32_t cur_stamp = 0;

    auto b1_it = list.begin();

newlist:

    if (list.empty()) {
        brushes.clear();
        return;
    }

    std::list<chop_node_t>::iterator next;

    for (; b1_it != list.end(); b1_it = next) {
        clock.max = list.size();
        next = std::next(b1_it);

        chop_node_t &n1 = *b1_it;
        auto &b1 = n1.brush;

        candidates.clear();
        if (n1.is_large) {
            for (auto it = next; it != list.end(); ++it) {
                if (!b1->bounds.disjoint_or_touching(it->brush->bounds)) {
                    candidates.push_back(&(*it));
                }
            }
        } else {
            if (++cur_stamp == 0) {
                for (auto &n : list) {
                    n.visit_stamp = 0;
                }
                cur_stamp = 1;
            }
            const uint64_t k1 = n1.order_key;
            for (int32_t gx = n1.gx0; gx <= n1.gx1; ++gx) {
                for (int32_t gy = n1.gy0; gy <= n1.gy1; ++gy) {
                    for (int32_t gz = n1.gz0; gz <= n1.gz1; ++gz) {
                        auto git = grid.find(pack_cell(gx, gy, gz));
                        if (git == grid.end()) {
                            continue;
                        }
                        for (chop_node_t *cand : git->second) {
                            if (cand->order_key <= k1 || cand->visit_stamp == cur_stamp) {
                                continue;
                            }
                            cand->visit_stamp = cur_stamp;
                            if (!b1->bounds.disjoint_or_touching(cand->brush->bounds)) {
                                candidates.push_back(cand);
                            }
                        }
                    }
                }
            }
            for (chop_node_t *cand : large_nodes) {
                if (cand->order_key <= k1 || cand->visit_stamp == cur_stamp) {
                    continue;
                }
                cand->visit_stamp = cur_stamp;
                if (!b1->bounds.disjoint_or_touching(cand->brush->bounds)) {
                    candidates.push_back(cand);
                }
            }
            if (candidates.size() > 1) {
                std::sort(candidates.begin(), candidates.end(),
                    [](const chop_node_t *a, const chop_node_t *b) { return a->order_key < b->order_key; });
            }
        }

        for (chop_node_t *n2 : candidates) {
            auto b2_it = n2->self_it;
            auto &b2 = n2->brush;

            if (BrushesDisjoint(*b1, *b2)) {
                continue;
            }

            bspbrush_t::list sub, sub2;
            size_t c1 = std::numeric_limits<size_t>::max(), c2 = c1;

            if (BrushGE(*b2, *b1)) {
                sub = SubtractBrush(b1, b2);
                if (sub.size() == 1 && sub.front() == b1) {
                    continue; // didn't really intersect
                }

                if (sub.empty()) { // b1 is swallowed by b2
                    grid_remove(&n1);
                    b1_it = list.erase(b1_it);
                    stats.c_swallowed++;
                    goto newlist;
                }
                c1 = sub.size();
            }

            if (BrushGE(*b1, *b2)) {
                sub2 = SubtractBrush(b2, b1);
                if (sub2.size() == 1 && sub2.front() == b2) {
                    continue; // didn't really intersect
                }
                if (sub2.empty()) { // b2 is swallowed by b1
                    grid_remove(n2);
                    list.erase(b2_it);
                    stats.c_swallowed++;
                    goto newlist;
                }
                c2 = sub2.size();
            }

            if (sub.empty() && sub2.empty()) {
                continue; // neither one can bite
            }

            // only accept if it didn't fragment
            if (!allow_fragmentation && c1 > 1 && c2 > 1) {
                continue;
            }

            if (c1 < c2) {
                stats.c_from_split += sub.size();
                grid_remove(&n1);
                auto before = list.erase(b1_it);
                splice_brushes_before(before, sub);
                b1_it = before;
                goto newlist;
            } else {
                stats.c_from_split += sub2.size();
                grid_remove(n2);
                auto after_b2 = list.erase(b2_it);
                splice_brushes_before(after_b2, sub2);
                goto newlist;
            }
        }

        clock();
    }

    clock.max = list.size();
    clock.print();

    brushes.reserve(list.size());
    for (auto &n : list) {
        brushes.push_back(std::move(n.brush));
    }
    logging::print(logging::flag::STAT, "chopped {} brushes into {}\n", original_count, brushes.size());

    if (qbsp_options.debugchop.value()) {
        WriteBspBrushMap("chopped", brushes);
    }
}