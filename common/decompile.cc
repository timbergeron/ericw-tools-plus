/*
    Copyright (C) 2021       Eric Wasylishen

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

#include <common/decompile.hh>

#include <common/entdata.h>
#include <common/cmdlib.hh>
#include <common/bspfile.hh>
#include <common/bsputils.hh>
#include <common/mathlib.hh>
#include <common/polylib.hh>
#include <common/fs.hh>
#include <common/log.hh>
#include <common/ostream.hh>

#include <algorithm>
#include <charconv>
#include <fstream>
#include <functional>
#include <map>
#include <set>
#include <vector>
#include <cstdio>
#include <string>
#include <utility>
#include <tuple>

#include <fmt/base.h>

#include "tbb/parallel_for.h"

// texturing

struct texdef_valve_t
{
    qmat<double, 2, 3> axis{};
    qvec2d scale{1.0};
    qvec2d shift{};

    constexpr texdef_valve_t() = default;

    // create a base/default texdef
    inline texdef_valve_t(const qvec3d &normal)
    {
        const size_t normalAxis = qv::indexOfLargestMagnitudeComponent(normal);

        if (normalAxis == 2) {
            axis.set_row(0, qv::normalize(qv::cross(qvec3d{0, 1, 0}, normal)));
        } else {
            axis.set_row(0, qv::normalize(qv::cross(qvec3d{0, 0, 1}, normal)));
        }

        axis.set_row(1, qv::normalize(qv::cross(axis.row(0), normal)));
    }

    // FIXME: merge with map.cc copy
    inline texdef_valve_t(const texvecf &in_vecs)
    {
        // From the valve -> bsp code,
        //        out->vecs[n].xyz = axis[n].xyz / scale[n];
        // We'll generate axis vectors of length 1 and pick the necessary scale

        for (int i = 0; i < 2; i++) {
            qvec3d xyz = in_vecs.row(i).xyz();
            const double length = qv::normalizeInPlace(xyz);
            // avoid division by 0
            if (length != 0.0) {
                scale[i] = 1.0 / length;
            } else {
                scale[i] = 0.0;
            }
            shift[i] = in_vecs.at(i, 3);
            axis.set_row(i, xyz);
        }
    }
};

struct compiled_brush_side_t
{
    qplane3d plane;
    std::string texture_name;
    bool missing_texture = false;
    int32_t texinfo = -1;
    texdef_valve_t valve;
    std::optional<polylib::winding_t> winding;

    // only for Q2
    surfflags_t flags;
    int32_t value = 0;

    const mbrushside_t *source = nullptr;
};

struct planepoints : std::array<qvec3d, 3>
{
    qplane3d plane() const
    {
        /* calculate the normal/dist plane equation */
        qvec3d ab = at(0) - at(1);
        qvec3d cb = at(2) - at(1);
        qvec3d normal = qv::normalize(qv::cross(ab, cb));
        return {normal, qv::dot(at(1), normal)};
    }
};

template<typename T>
static planepoints NormalDistanceToThreePoints(const qplane3<T> &plane)
{
    std::tuple<qvec3d, qvec3d> tanBitan = qv::MakeTangentAndBitangentUnnormalized(plane.normal);

    qvec3d point0 = plane.normal * plane.dist;

    return {point0, point0 + std::get<1>(tanBitan), point0 + std::get<0>(tanBitan)};
}

static planepoints WindingToThreePoints(const polylib::winding_t &winding, const qplane3d &plane)
{
    // Use a long baseline and a point far from it. The first three vertices
    // can be almost collinear, even on a large face.
    const auto &a = winding[0];
    const auto &b = *std::ranges::max_element(winding, {}, [&](const auto &v) { return qv::distance2(a, v); });
    const auto &c = *std::ranges::max_element(
        winding, {}, [&](const auto &v) { return qv::length2(qv::cross(b - a, v - a)); });
    planepoints points{a, b, c};
    if (qv::dot(points.plane().normal, plane.normal) < 0) {
        std::swap(points[1], points[2]);
    }

    // Recover editor grid coordinates only if they reproduce the exact stored
    // float plane. In particular, don't round off intentional fractional slopes.
    auto snapped = points;
    for (auto &point : snapped) {
        for (auto &coord : point) {
            coord = std::round(coord);
        }
    }
    if (qplane3f(snapped.plane()) == qplane3f(plane)) {
        return snapped;
    }
    if (!qv::epsilonEqual(points.plane(), plane, NORMAL_EPSILON, DIST_EPSILON)) {
        return NormalDistanceToThreePoints(plane);
    }
    return points;
}

struct wal_metadata_t
{
    int32_t flags, contents, value;

    auto stream_data() { return std::tie(flags, contents, value); }
};

static std::unordered_map<std::string, wal_metadata_t> wals;

struct compiled_brush_t
{
    const dbrush_t *source = nullptr;
    std::vector<compiled_brush_side_t> sides;
    std::optional<qvec3d> brush_offset;
    contentflags_t contents;

    inline void write(const mbsp_t *bsp, std::ofstream &stream) const
    {
        if (!sides.size()) {
            return;
        }

        if (source) {
            ewt::print(stream, "// generated from brush #{}\n", static_cast<ptrdiff_t>(source - bsp->dbrushes.data()));
        }

        ewt::print(stream, "{{\n");

        for (auto &side : sides) {
            planepoints p;
            // Tiny windings make unreliable plane definitions.
            if (side.winding && side.winding->size() >= 3 && side.winding->area() > 1) {
                p = WindingToThreePoints(*side.winding, side.plane);
            } else {
                p = NormalDistanceToThreePoints(side.plane);
            }

            auto shift = side.valve.shift;
            if (brush_offset.has_value()) {
                for (auto &v : p) {
                    v += brush_offset.value();
                }

                // Undo qbsp's translation using the full BSP texture vectors.
                for (int i = 0; i < 2; ++i) {
                    if (side.valve.scale[i] != 0) {
                        shift[i] -= qv::dot(*brush_offset, side.valve.axis.row(i)) / side.valve.scale[i];
                    }
                }
            }

#if 0
            ewt::print(stream, "// side #{}: {} {}\n", static_cast<ptrdiff_t>(side.source -
                bsp->dbrushsides.data()), side.plane.normal, side.plane.dist);
#endif

            ewt::print(stream, "( {} ) ( {} ) ( {} ) {} [ {} {} {} {} ] [ {} {} {} {} ] {} {} {}", p[0], p[1], p[2],
                side.texture_name, side.valve.axis.at(0, 0), side.valve.axis.at(0, 1), side.valve.axis.at(0, 2),
                shift[0], side.valve.axis.at(1, 0), side.valve.axis.at(1, 1), side.valve.axis.at(1, 2),
                shift[1], 0.0, side.valve.scale[0], side.valve.scale[1]);

            int native = bsp->loadversion->game->contents_to_native(contents);

            if (bsp->loadversion->game->id == GAME_QUAKE_II && (native || side.flags.native_q2 || side.value)) {
                wal_metadata_t *meta = nullptr;

                auto it = wals.find(side.texture_name);

                if (it != wals.end()) {
                    meta = &it->second;
                } else {
                    auto wal = fs::load((fs::path("textures") / side.texture_name) += ".wal");

                    if (wal) {
                        imemstream stream(wal->data(), wal->size(), std::ios_base::in | std::ios_base::binary);
                        stream >> endianness<std::endian::little>;
                        stream.seekg(88);

                        meta = &wals.emplace(side.texture_name, wal_metadata_t{}).first->second;
                        stream >= *meta;
                    }
                }

                if (!meta || !((meta->contents & ~(Q2_CONTENTS_SOLID | Q2_CONTENTS_WINDOW)) ==
                                     (native & ~(Q2_CONTENTS_SOLID | Q2_CONTENTS_WINDOW)) &&
                                 meta->flags == side.flags.native_q2 && meta->value == side.value)) {
                    ewt::print(stream, " {} {} {}", native, static_cast<int32_t>(side.flags.native_q2), side.value);
                }
            }

            ewt::print(stream, "\n");
        }

        ewt::print(stream, "}}\n");
    }
};

// this should be an outward-facing plane
struct decomp_plane_t : qplane3d
{
    const bsp2_dnode_t *node = nullptr; // can be nullptr
    const mbrushside_t *source = nullptr;
    const bsp2_dclipnode_t *clipnode = nullptr; // can be nullptr
};

// brush creation

template<typename T, typename GetPlane = std::identity>
static void RemoveRedundantPlanes(std::vector<T> &sides, GetPlane getPlane = {},
    double epsilon = DIST_EPSILON, double probeOffset = 0)
{
    // Remove one at a time so a duplicate cannot cause both copies to be discarded.
    for (auto it = sides.begin(); it != sides.end();) {
        qplane3d probe = std::invoke(getPlane, *it);
        probe.dist += probeOffset;
        auto winding = std::make_optional(polylib::winding_t::from_plane(probe, 10e6));
        for (const auto &other : sides) {
            if (&other != &*it) {
                winding = winding->clip_front(-std::invoke(getPlane, other), epsilon);
                if (!winding) {
                    break;
                }
            }
        }
        if (winding) {
            ++it;
        } else {
            it = sides.erase(it);
        }
    }
}

// structures representing a brush

struct decomp_brush_face_t
{
    /**
     * The currently clipped section of the face.
     * May be nullopt to indicate it was clipped away.
     */
    std::optional<polylib::winding_t> winding;
    /**
     * The face we were originally derived from
     */
    const mface_t *original_face;

    std::vector<qvec4f> inwardFacingEdgePlanes;

private:
    void buildInwardFacingEdgePlanes()
    {
        if (!winding) {
            return;
        }
        inwardFacingEdgePlanes = MakeInwardFacingEdgePlanes(winding->glm_winding_points());
    }

public:
    decomp_brush_face_t()
        : winding(std::nullopt),
          original_face(nullptr)
    {
    }

    decomp_brush_face_t(const mbsp_t *bsp, const mface_t *face)
        : winding(polylib::winding_t::from_face(bsp, face)),
          original_face(face)
    {
        buildInwardFacingEdgePlanes();
    }

    decomp_brush_face_t(std::optional<polylib::winding_t> &&windingToTakeOwnership, const mface_t *face)
        : winding(std::move(windingToTakeOwnership)),
          original_face(face)
    {
        buildInwardFacingEdgePlanes();
    }

    // FIXME
    decomp_brush_face_t(const decomp_brush_face_t &face)
        : winding(face.winding ? decltype(winding)(face.winding->clone()) : std::nullopt),
          original_face(face.original_face),
          inwardFacingEdgePlanes(face.inwardFacingEdgePlanes)
    {
    }

    decomp_brush_face_t &operator=(const decomp_brush_face_t &copy)
    {
        winding = copy.winding ? decltype(winding)(copy.winding->clone()) : std::nullopt;
        original_face = copy.original_face;
        inwardFacingEdgePlanes = copy.inwardFacingEdgePlanes;
        return *this;
    }

public:
    /**
     * Returns the { front, back } after the clip.
     */
    std::pair<decomp_brush_face_t, decomp_brush_face_t> clipToPlane(const qplane3d &plane) const
    {
        auto clipped = winding->clip(plane);

        // front or back may be null (if fully clipped).
        // these constructors take ownership of the winding.
        return std::make_pair(decomp_brush_face_t(std::move(clipped[0]), original_face),
            decomp_brush_face_t(std::move(clipped[1]), original_face));
    }

    qvec3d normal() const { return winding->plane().normal; }
};

struct leaf_decompile_task
{
    std::vector<decomp_plane_t> allPlanes;
    const mleaf_t *leaf = nullptr;
    const dbrush_t *brush = nullptr;
    const dmodelh2_t *model = nullptr;
    std::optional<int32_t> contents = std::nullopt; // for clipnodes
};

/**
 * Builds the initial list of faces on the node
 */
static std::vector<decomp_brush_face_t> BuildDecompFacesOnPlane(
    const mbsp_t *bsp, const leaf_decompile_task &task, const decomp_plane_t &plane)
{
    if (plane.node == nullptr) {
        return {};
    }

    std::vector<decomp_brush_face_t> result;

    const bsp2_dnode_t *node = plane.node;

    result.reserve(static_cast<size_t>(node->numfaces));

    for (int i = 0; i < node->numfaces; i++) {
        const mface_t *face = BSP_GetFace(bsp, static_cast<int>(node->firstface) + i);

        // Mirrored liquid faces can lie on a solid leaf (and vice versa).
        // A mismatched texture would change the brush's collision on recompile.
        if (task.leaf && task.model == &bsp->dmodels.front() && bsp->loadversion->game->id == GAME_QUAKE &&
            !Face_TextureNameView(bsp, face).empty()) {
            const int contents = Face_ContentsOrSurfaceFlags(bsp, face);
            const bool liquid = ContentsOrSurfaceFlags_IsTranslucent(bsp, contents) ||
                                ContentsOrSurfaceFlags_IsTranslucent(bsp, task.leaf->contents);
            if (liquid && contents != task.leaf->contents) {
                continue;
            }
        }
        decomp_brush_face_t decompFace(bsp, face);

        const double dp = qv::dot(plane.normal, decompFace.normal());

        if (dp < 0.9) {
            continue;
        }

        result.emplace_back(bsp, face);
    }

    return result;
}

struct decomp_brush_side_t
{
    /**
     * During decompilation, we can have multiple faces on a single plane of the brush.
     * All vertices of these should lie on the plane.
     */
    std::vector<decomp_brush_face_t> faces;
    decomp_plane_t plane;
    // Polygon reconstructed from the brush planes.
    polylib::winding_t winding;

    decomp_brush_side_t(const mbsp_t *bsp, const leaf_decompile_task &model, const decomp_plane_t &planeIn)
        : faces(BuildDecompFacesOnPlane(bsp, model, planeIn)),
          plane(planeIn)
    {
    }

    decomp_brush_side_t(const std::vector<decomp_brush_face_t> &facesIn, const decomp_plane_t &planeIn)
        : faces(facesIn),
          plane(planeIn)
    {
    }

    // FIXME
    decomp_brush_side_t(const decomp_brush_side_t &copy)
        : faces(copy.faces),
          plane(copy.plane),
          winding(copy.winding.clone())
    {
    }

    decomp_brush_side_t &operator=(const decomp_brush_side_t &copy)
    {
        faces = copy.faces;
        plane = copy.plane;
        winding = copy.winding.clone();
        return *this;
    }

    /**
     * Construct a new side with no faces on it, with the given outward-facing plane
     */
    decomp_brush_side_t(const qvec3d &normal, double distance)
        : faces(),
          plane({{normal, distance}})
    {
    }

    /**
     * Returns the { front, back } after the clip.
     */
    std::tuple<decomp_brush_side_t, decomp_brush_side_t> clipToPlane(const qplane3d &plane) const
    {
        // FIXME: assert normal/distance are not our plane

        std::vector<decomp_brush_face_t> frontfaces, backfaces;

        for (auto &face : faces) {
            auto [faceFront, faceBack] = face.clipToPlane(plane);
            if (faceFront.winding) {
                frontfaces.push_back(std::move(faceFront));
            }
            if (faceBack.winding) {
                backfaces.push_back(std::move(faceBack));
            }
        }

        return {decomp_brush_side_t(std::move(frontfaces), this->plane),
            decomp_brush_side_t(std::move(backfaces), this->plane)};
    }
};

struct decomp_brush_t
{
    std::vector<decomp_brush_side_t> sides;

    decomp_brush_t(std::vector<decomp_brush_side_t> sidesIn)
        : sides(std::move(sidesIn))
    {
    }

    /**
     * Returns the front and back side after clipping to the given plane.
     */
    std::tuple<decomp_brush_t, decomp_brush_t> clipToPlane(const qplane3d &plane) const
    {
        // FIXME: this won't handle the case where the given plane is one of the brush planes

        std::vector<decomp_brush_side_t> frontSides, backSides;

        for (const auto &side : sides) {
            auto [frontSide, backSide] = side.clipToPlane(plane);
            frontSides.emplace_back(frontSide);
            backSides.emplace_back(backSide);
        }

        // Now we need to add the splitting plane itself to the sides vectors
        frontSides.emplace_back(-plane.normal, -plane.dist);
        backSides.emplace_back(plane.normal, plane.dist);

        return {decomp_brush_t(frontSides), decomp_brush_t(backSides)};
    }

    bool checkPoints() const
    {
        for (auto &side : sides) {
            for (auto &face : side.faces) {
                for (auto &point : face.winding.value()) {
                    // check against all planes
                    for (auto &otherSide : sides) {
                        float distance = DistAbovePlane(qvec4f(otherSide.plane.normal, otherSide.plane.dist), point);
                        if (distance > 0.1) {
                            return false;
                        }
                    }
                }
            }
        }
        return true;
    }
};

static const char *DefaultSkipTexture(const mbsp_t *bsp)
{
    if (bsp->loadversion->game->id == GAME_QUAKE_II) {
        return "e1u1/skip";
    } else {
        return "skip";
    }
}

static void DefaultSkipSide(compiled_brush_side_t &side, const mbsp_t *bsp)
{
    side.texture_name = DefaultSkipTexture(bsp);
    side.missing_texture = true;

    if (bsp->loadversion->game->id == GAME_QUAKE_II) {
        side.flags = {Q2_SURF_NODRAW};
    }
}

static const char *DefaultTriggerTexture(const mbsp_t *bsp)
{
    if (bsp->loadversion->game->id == GAME_QUAKE_II) {
        return "e1u1/trigger";
    } else {
        return "trigger";
    }
}

static void DefaultTriggerSide(compiled_brush_side_t &side, const mbsp_t *bsp)
{
    side.texture_name = DefaultTriggerTexture(bsp);
    side.missing_texture = false;

    if (bsp->loadversion->game->id == GAME_QUAKE_II) {
        side.flags = {Q2_SURF_NODRAW};
    }
}

static const char *DefaultOriginTexture(const mbsp_t *bsp)
{
    if (bsp->loadversion->game->id == GAME_QUAKE_II) {
        return "e1u1/origin";
    } else {
        return "origin";
    }
}

static const char *DefaultTextureForContents(const mbsp_t *bsp, contentflags_t contents)
{
    int native = bsp->loadversion->game->contents_to_native(contents);

    if (bsp->loadversion->game->id == GAME_QUAKE_II) {
        int visible = native & Q2_ALL_VISIBLE_CONTENTS;

        if (visible & Q2_CONTENTS_WATER) {
            return "e1u1/water4";
        } else if (visible & Q2_CONTENTS_SLIME) {
            return "e1u1/sewer1";
        } else if (visible & Q2_CONTENTS_LAVA) {
            return "e1u1/brlava";
        } else if (native & Q2_CONTENTS_PLAYERCLIP) {
            return "e1u1/clip";
        } else if (native & Q2_CONTENTS_MONSTERCLIP) {
            return "e1u1/clip_mon";
        } else if (native & Q2_CONTENTS_PROJECTILECLIP) {
            return "e1u1/clip_proj";
        } else if (native & Q2_CONTENTS_AREAPORTAL) {
            return "e1u1/trigger";
        }

        return "e1u1/skip";
    } else {
        switch (native) {
            case CONTENTS_WATER: return "*waterskip";
            case CONTENTS_SLIME: return "*slimeskip";
            case CONTENTS_LAVA: return "*lavaskip";
            case CONTENTS_SKY: return "skyskip";
            default: return "skip";
        }
    }
}

// some faces can be given an incorrect-but-matching texture if they
// don't actually have a rendered face to pull in, so we're gonna
// replace the texture here with something more appropriate.
static void OverrideTextureForContents(
    compiled_brush_side_t &side, const mbsp_t *bsp, const char *name, contentflags_t contents)
{
    if (bsp->loadversion->game->id == GAME_QUAKE_II) {
        int native = bsp->loadversion->game->contents_to_native(contents);

        if (native & (Q2_CONTENTS_PLAYERCLIP | Q2_CONTENTS_MONSTERCLIP | Q2_CONTENTS_PROJECTILECLIP)) {
            if ((native & Q2_CONTENTS_PLAYERCLIP) == Q2_CONTENTS_PLAYERCLIP) {
                side.texture_name = "e1u1/clip_player";
            } else if ((native & Q2_CONTENTS_MONSTERCLIP) == Q2_CONTENTS_MONSTERCLIP) {
                side.texture_name = "e1u1/clip_mon";
            } else if ((native & Q2_CONTENTS_PROJECTILECLIP) == Q2_CONTENTS_PROJECTILECLIP) {
                side.texture_name = "e1u1/clip_proj";
            } else {
                side.texture_name = "e1u1/clip";
            }

            side.flags = {Q2_SURF_NODRAW};
            return;
        }
    }

    side.texture_name = name;
}

/***
 * Preconditions: planes are exactly the planes that define the brush
 *
 * @returns a brush object which has the faces from the .bsp clipped to
 * the parts that lie on the brush.
 */
static decomp_brush_t BuildInitialBrush(
    const mbsp_t *bsp, const leaf_decompile_task &task, const std::vector<decomp_plane_t> &planes)
{
    std::vector<decomp_brush_side_t> sides;

    for (const decomp_plane_t &plane : planes) {
        decomp_brush_side_t side(bsp, task, plane);

        // clip `side` by all of the other planes, and keep the back portion
        for (const decomp_plane_t &plane2 : planes) {
            if (&plane2 == &plane)
                continue;

            auto [front, back] = side.clipToPlane(plane2);

            side = back;
        }

        // NOTE: side may have had all of its faces clipped away, but we still need to keep it
        // as it's one of the final boundaries of the brush

        sides.push_back(std::move(side));
    }

    return decomp_brush_t(sides);
}

static decomp_brush_t BuildBrushFromPlanes(
    const mbsp_t *bsp, const leaf_decompile_task &task, const std::vector<decomp_plane_t> &planes)
{
    std::vector<decomp_brush_side_t> sides;

    // flag for whether a given index in `planes` gets fully clipped away
    std::vector<bool> clipped_away;
    clipped_away.resize(planes.size(), false);

    for (size_t i = planes.size(); i-- > 0;) {
        const decomp_plane_t &plane = planes[i];

        // FIXME: use a better max
        auto winding = std::make_optional(polylib::winding_t::from_plane(plane, 10e6));

        // clip `winding` by all of the other planes, and keep the back portion
        for (size_t j = 0; j < planes.size(); ++j) {
            const decomp_plane_t &plane2 = planes[j];

            if (i == j)
                continue;

            if (clipped_away[j]) {
                // once a plane gets fully clipped away, don't use it for further clips.
                // this ensures that e.g. if a brush contains 2 +X faces, the second one "wins",
                // and we output a properly formed brush (not an "open" brush).
                continue;
            }

            if (!winding)
                break;

            winding = winding->clip_front(-plane2);
        }

        if (!winding) {
            // this shouldn't normally happen, means the brush contains redundant planes
            clipped_away[i] = true;
            continue;
        }

        winding->remove_colinear();

        if (winding->size() < 3)
            continue;

        auto side = decomp_brush_side_t(bsp, task, plane);
        side.winding = std::move(*winding);
        sides.push_back(std::move(side));
    }

    return decomp_brush_t(sides);
}

static bool SideNeedsSplitting(const mbsp_t *bsp, const decomp_brush_side_t &side)
{
    if (side.faces.size() <= 1) {
        return false;
    }

    const auto &firstFace = side.faces[0];
    for (size_t i = 1; i < side.faces.size(); ++i) {
        const auto &thisFace = side.faces[i];

        if (firstFace.original_face->texinfo != thisFace.original_face->texinfo) {
            return true;
        }
    }

    return false;
}

static std::optional<qplane3d> SuggestSplit(const mbsp_t *bsp, const decomp_brush_side_t &side)
{
    assert(SideNeedsSplitting(bsp, side));

    std::pair<size_t, size_t> bestScore{SIZE_MAX, SIZE_MAX};
    std::optional<qplane3d> bestPlane;

    // for all possible splits:
    for (const auto &face : side.faces) {
        for (const qvec4f &split : face.inwardFacingEdgePlanes) {
            // Float edge planes may have tiny off-axis components. Test the
            // same normalized cut that will become a new collision plane.
            qplane3d cut(split.xyz(), split[3]);
            const double length = qv::normalizeInPlace(cut.normal);
            if (!(length > 0)) {
                continue;
            }
            cut.dist /= length;
            const auto axis = qv::indexOfLargestMagnitudeComponent(cut.normal);
            qvec3d axial{};
            axial[axis] = std::copysign(1.0, cut.normal[axis]);
            if (qv::epsilonEqual(axial, cut.normal, NORMAL_EPSILON)) {
                cut.normal = axial;
                if (std::abs(cut.dist - std::round(cut.dist)) < CONTINUOUS_EPSILON) {
                    cut.dist = std::round(cut.dist);
                }
            }
            auto [front, back] = side.clipToPlane(cut);

            if (front.faces.empty() || back.faces.empty()) {
                continue;
            }

            // Prefer a cut along a material boundary over a BSP subdivision edge.
            // For equally clean cuts, minimize the number of new face fragments.
            const size_t mixed = SideNeedsSplitting(bsp, front) + SideNeedsSplitting(bsp, back);
            const std::pair score{mixed, front.faces.size() + back.faces.size()};
            if (score < bestScore) {
                bestScore = score;
                bestPlane = cut;
            }
        }
    }

    return bestPlane;
}

static void SplitDifferentTexturedPartsOfBrush_R(
    const mbsp_t *bsp, const decomp_brush_t &brush, std::vector<decomp_brush_t> &out)
{
    for (auto &side : brush.sides) {
        if (SideNeedsSplitting(bsp, side)) {
            const auto split = SuggestSplit(bsp, side);
            if (!split) {
                // Coincident faces may have no separating edge. Keep the solid.
                continue;
            }

            auto [front, back] = brush.clipToPlane(*split);
            SplitDifferentTexturedPartsOfBrush_R(bsp, front, out);
            SplitDifferentTexturedPartsOfBrush_R(bsp, back, out);
            return;
        }
    }

    // nothing needed splitting
    out.push_back(brush);
}

static std::vector<decomp_brush_t> SplitDifferentTexturedPartsOfBrush(const mbsp_t *bsp, const decomp_brush_t &brush)
{
    // Quake II maps include brushes, so we shouldn't ever run into
    // a case where a brush has faces split up beyond the brush bounds.
    if (bsp->loadversion->game->id == GAME_QUAKE_II) {
        return {brush};
    }

    std::vector<decomp_brush_t> result;
    SplitDifferentTexturedPartsOfBrush_R(bsp, brush, result);

    //    printf("SplitDifferentTexturedPartsOfBrush: %d sides in. split into %d brushes\n",
    //           (int)brush.sides.size(),
    //           (int)result.size());

    return result;
}

/**
 * Preconditions:
 *  - The existing path of plane side choices have been pushed onto `planestack`
 *  - We've arrived at a leaf
 */
static void DecompileLeaf(const std::vector<decomp_plane_t> &planestack, const mbsp_t *bsp, const mleaf_t *leaf,
    std::vector<leaf_decompile_task> &result)
{
    if (leaf->contents == CONTENTS_EMPTY) {
        return;
    }

    // NOTE: copies the whole plane stack
    result.push_back({planestack, leaf});
}

static std::vector<compiled_brush_t> DecompileLeafTaskGeometryOnly(
    const mbsp_t *bsp, const leaf_decompile_task &task, const std::optional<qvec3d> &brush_offset)
{
    compiled_brush_t brush;
    brush.source = task.brush;
    brush.brush_offset = brush_offset;
    brush.contents = bsp->loadversion->game->create_contents_from_native(task.brush  ? task.brush->contents
                                                                         : task.leaf ? task.leaf->contents
                                                                                     : task.contents.value());

    brush.sides.reserve(task.allPlanes.size());

    for (const auto &plane : task.allPlanes) {
        compiled_brush_side_t &side = brush.sides.emplace_back();
        side.source = plane.source;
        side.plane = plane;
        DefaultSkipSide(side, bsp);
        side.valve = plane.normal;
    }

    std::vector<compiled_brush_t> result;
    result.push_back(std::move(brush));
    return result;
}

// An exterior solid leaf can lie wholly in the padding outside the model.
// Resolve parallel constraints before pruning so a collapsed cell cannot lose
// one of its two caps and turn into an unbounded brush.
static bool ReduceLeafPlanes(std::vector<decomp_plane_t> &planes)
{
    std::map<qvec3d, size_t> tightest;
    for (size_t i = 0; i < planes.size(); ++i) {
        auto &plane = planes[i];
        // A float normal can have a component rounded to exactly one even
        // on a slope. Normalize before clipping to avoid accidental axial snaps.
        const double length = qv::normalizeInPlace(plane.normal);
        if (!length) {
            return false;
        }
        plane.dist /= length;
        auto [it, inserted] = tightest.emplace(plane.normal, i);
        if (!inserted && plane.dist <= planes[it->second].dist) {
            it->second = i; // prefer a textured node over an identical model bound
        }
    }
    for (const auto &[normal, i] : tightest) {
        const auto opposite = tightest.find(-normal);
        if (opposite != tightest.end() && planes[i].dist + planes[opposite->second].dist <= DIST_EPSILON) {
            return false;
        }
    }
    size_t count = 0;
    for (size_t i = 0; i < planes.size(); ++i) {
        if (tightest.at(planes[i].normal) == i) {
            planes[count++] = planes[i];
        }
    }
    planes.resize(count);
    RemoveRedundantPlanes(planes);
    return planes.size() >= 4;
}

// Validate the actual clipped polygons, including sides that have no rendered
// face. Four or more planes alone do not guarantee a closed solid.
template<typename Brush>
static bool BuildLeafWindings(Brush &brush, const aabb3d &bounds)
{
    if (brush.sides.size() < 4) {
        return false;
    }
    for (auto &side : brush.sides) {
        auto winding = std::make_optional(polylib::winding_t::from_plane(side.plane, 10e6));
        for (const auto &other : brush.sides) {
            if (&other != &side) {
                winding = winding->clip_front(-other.plane, DIST_EPSILON);
                if (!winding) {
                    return false;
                }
            }
        }
        if (winding->size() < 3 || !bounds.contains(winding->bounds())) {
            return false;
        }
        side.winding = std::move(*winding);
    }
    return true;
}

static std::vector<compiled_brush_t> DecompileLeafTask(const mbsp_t *bsp, const decomp_options &options,
    leaf_decompile_task &task, const std::optional<qvec3d> &brush_offset)
{
    std::vector<decomp_brush_t> finalBrushes;
    if (bsp->loadversion->game->id == GAME_QUAKE_II && !options.ignoreBrushes) {
        // Q2 doesn't need this - we assume each brush in the brush lump corresponds to exactly one .map file brush
        // and so each side of the brush can only have 1 texture at this point.
        finalBrushes = {BuildBrushFromPlanes(bsp, task, task.allPlanes)};
    } else {
        // Q1 (or Q2, with options.ignoreBrushes)
        if (options.ignoreBrushes) {
            RemoveRedundantPlanes(task.allPlanes, std::identity{}, DEFAULT_ON_EPSILON);
        } else if (!ReduceLeafPlanes(task.allPlanes)) {
            return {};
        }

        // Clip the rendered faces to this leaf before looking for texture seams.
        auto initialBrush = BuildInitialBrush(bsp, task, task.allPlanes);
        if (!options.ignoreBrushes) {
            const auto &root = bsp->dnodes.at(task.model->headnode[0]);
            const auto bounds = aabb3d(root.mins, root.maxs).grow(DEFAULT_ON_EPSILON);
            finalBrushes = SplitDifferentTexturedPartsOfBrush(bsp, initialBrush);
            const bool valid = std::ranges::all_of(finalBrushes, [&](auto &part) {
                if (part.sides.size() > task.allPlanes.size()) {
                    RemoveRedundantPlanes(part.sides, &decomp_brush_side_t::plane);
                }
                return BuildLeafWindings(part, bounds);
            });
            if (!valid) {
                // A texture edge may cut only a numerical sliver. Retain
                // the original solid if the fragments would be open.
                if (!BuildLeafWindings(initialBrush, bounds)) {
                    return {};
                }
                finalBrushes = {initialBrush};
            }
        } else {
            finalBrushes = {initialBrush};
        }
    }

    std::vector<compiled_brush_t> finalCompiledBrushes;
    for (decomp_brush_t &finalBrush : finalBrushes) {
        compiled_brush_t brush;
        brush.source = task.brush;
        brush.brush_offset = brush_offset;
        brush.contents = bsp->loadversion->game->create_contents_from_native(task.brush  ? task.brush->contents
                                                                             : task.leaf ? task.leaf->contents
                                                                                         : task.contents.value());

        for (auto &finalSide : finalBrush.sides) {
            compiled_brush_side_t &side = brush.sides.emplace_back();
            side.plane = finalSide.plane;
            side.winding = std::move(finalSide.winding);
            side.source = finalSide.plane.source;

            if (bsp->loadversion->game->contents_to_native(brush.contents) == 0) {
                // hint brush
                side.texture_name = "e1u1/hint";

                if (bsp->loadversion->game->id == GAME_QUAKE_II) {
                    side.flags = {Q2_SURF_HINT};
                }

                side.valve = finalSide.plane.normal;
                continue;
            }

            // see if we have a face
            if (!finalSide.plane.source && finalSide.faces.empty()) {
                // print a default face
                side.valve = finalSide.plane.normal;
                DefaultSkipSide(side, bsp);
            } else {
                const char *name = nullptr;
                const mtexinfo_t *ti = nullptr;

                auto &faces = finalSide.faces;
                if (!faces.empty()) {
                    auto largest = std::ranges::max_element(faces, {}, [](const auto &f) { return f.winding->area(); });
                    const mface_t *face = largest->original_face;
                    side.texinfo = face->texinfo;
                    // Rendered polygons also give us candidate grid points on sloped leaf sides.
                    const auto axis = qv::indexOfLargestMagnitudeComponent(side.plane.normal);
                    if (options.ignoreBrushes && std::abs(side.plane.normal[axis]) != 1.0) {
                        side.winding = std::move(largest->winding);
                    }
                    name = Face_TextureName(bsp, face);
                    ti = Face_Texinfo(bsp, face);
                } else if (finalSide.plane.source) {
                    ti = BSP_GetTexinfo(bsp, finalSide.plane.source->texinfo);
                    if (ti) {
                        name = ti->texturename.c_str();
                    }
                }

                if ((!name || !name[0]) && ti && !faces.empty() && !options.ignoreBrushes) {
                    // Missing WAD data can leave a valid rendered surface with no
                    // texture name. Keep its projection and miptex grouping visible.
                    const char *prefix = "missing";
                    switch (task.leaf->contents) {
                        case CONTENTS_SKY: prefix = "skymiss"; break;
                        case CONTENTS_WATER: prefix = "*water"; break;
                        case CONTENTS_LAVA: prefix = "*lava"; break;
                        case CONTENTS_SLIME: prefix = "*slime"; break;
                    }
                    side.texture_name = fmt::format("{}{}", prefix, ti->miptex);
                } else if (!name || !name[0]) {
                    DefaultSkipSide(side, bsp);
                } else {
                    OverrideTextureForContents(side, bsp, name, brush.contents);
                }

                if (ti) {
                    side.valve = ti->vecs;

                    if (bsp->loadversion->game->id == GAME_QUAKE_II) {
                        side.flags = ti->flags;
                        side.value = ti->value;
                    }
                } else {
                    side.valve = finalSide.plane.normal;
                }
            }
        }

        finalCompiledBrushes.push_back(std::move(brush));
    }

    return finalCompiledBrushes;
}

static std::vector<compiled_brush_t> DecompileLeafTaskLeafVisualization(
    const mbsp_t *bsp, leaf_decompile_task &task, const std::optional<qvec3d> &brush_offset)
{
    std::vector<decomp_brush_t> finalBrushes;

    RemoveRedundantPlanes(task.allPlanes, std::identity{}, DEFAULT_ON_EPSILON);

    if (task.allPlanes.empty()) {
        printf("warning, skipping empty brush\n");
        return {};
    }

    // fmt::print("before: {} after {}\n", task.allPlanes.size(), reducedPlanes.size());

    auto initialBrush = BuildBrushFromPlanes(bsp, task, task.allPlanes);
    // assert(initialBrush.checkPoints());

    finalBrushes = {initialBrush};

    std::vector<compiled_brush_t> finalCompiledBrushes;
    for (decomp_brush_t &finalBrush : finalBrushes) {
        compiled_brush_t brush;
        brush.source = task.brush;
        brush.brush_offset = brush_offset;
        brush.contents = bsp->loadversion->game->create_contents_from_native(
            task.leaf ? task.leaf->contents : task.contents.value());

        for (auto &finalSide : finalBrush.sides) {
            compiled_brush_side_t &side = brush.sides.emplace_back();
            side.plane = finalSide.plane;
            side.winding = std::move(finalSide.winding);
            side.source = finalSide.plane.source;
        }

        finalCompiledBrushes.push_back(std::move(brush));
    }

    return finalCompiledBrushes;
}

/**
 * @param front whether we are visiting the front side of the node plane
 */
decomp_plane_t MakeDecompPlane(const mbsp_t *bsp, const bsp2_dnode_t *node, const bool front)
{
    const dplane_t &dplane = *BSP_GetPlane(bsp, node->planenum);

    return {// flip the plane if we went down the front side, since we want the outward-facing plane
        qplane3d(front ? -dplane : dplane), node};
}

decomp_plane_t MakeClipDecompPlane(const mbsp_t *bsp, const bsp2_dclipnode_t *clipnode, const bool front)
{
    const dplane_t &dplane = *BSP_GetPlane(bsp, clipnode->planenum);

    return {// flip the plane if we went down the front side, since we want the outward-facing plane
        qplane3d(front ? -dplane : dplane), nullptr, nullptr, clipnode};
}

/**
 * Preconditions:
 *  - The existing path of plane side choices have been pushed onto `planestack` (but not `node`)
 *  - We're presented with a new plane, `node`
 */
static void DecompileNode(std::vector<decomp_plane_t> &planestack, const mbsp_t *bsp, const bsp2_dnode_t *node,
    std::vector<leaf_decompile_task> &result)
{
    auto handleSide = [&](const bool front) {
        planestack.push_back(MakeDecompPlane(bsp, node, front));

        const int32_t child = node->children[front ? 0 : 1];

        if (child < 0) {
            // it's a leaf on this side
            DecompileLeaf(planestack, bsp, BSP_GetLeafFromNodeNum(bsp, child), result);
        } else {
            // it's another node - process it recursively
            DecompileNode(planestack, bsp, BSP_GetNode(bsp, child), result);
        }

        planestack.pop_back();
    };

    // handle the front and back
    handleSide(true);
    handleSide(false);
}

static void DecompileClipLeaf(const std::vector<decomp_plane_t> &planestack, const mbsp_t *bsp, const int32_t contents,
    std::vector<leaf_decompile_task> &result)
{
    if (contents == CONTENTS_EMPTY) {
        return;
    }

    // NOTE: copies the whole plane stack
    result.push_back({planestack, nullptr, nullptr, nullptr, contents});
}

static void DecompileClipNode(std::vector<decomp_plane_t> &planestack, const mbsp_t *bsp, const bsp2_dclipnode_t *node,
    std::vector<leaf_decompile_task> &result)
{
    auto handleSide = [&](const bool front) {
        planestack.push_back(MakeClipDecompPlane(bsp, node, front));

        const int32_t child = node->children[front ? 0 : 1];

        if (child < 0) {
            // it's a leaf on this side
            DecompileClipLeaf(planestack, bsp, child, result);
        } else {
            // it's another node - process it recursively
            DecompileClipNode(planestack, bsp, &bsp->dclipnodes[child], result);
        }

        planestack.pop_back();
    };

    // handle the front and back
    handleSide(true);
    handleSide(false);
}

static void AddMapBoundsToStack(std::vector<decomp_plane_t> &planestack, const mbsp_t *bsp, const aabb3d &bounds)
{
    for (int i = 0; i < 3; ++i) {
        for (int sign = 0; sign < 2; ++sign) {

            qvec3d normal{};
            normal[i] = (sign == 0) ? 1 : -1;

            double dist;
            if (sign == 0) {
                // positive
                dist = bounds.maxs()[i];
            } else {
                dist = -bounds.mins()[i];
            }

            // we want outward-facing planes
            planestack.push_back(decomp_plane_t{{normal, dist}});
        }
    }
}

static std::vector<compiled_brush_t> DecompileBrushTask(const mbsp_t *bsp, const decomp_options &options,
    leaf_decompile_task &task, const std::optional<qvec3d> &brush_offset)
{
    for (size_t i = 0; i < task.brush->numsides; i++) {
        const mbrushside_t *side = &bsp->dbrushsides[task.brush->firstside + i];
        decomp_plane_t &plane = task.allPlanes.emplace_back(decomp_plane_t{qplane3d{bsp->dplanes[side->planenum]}});
        plane.source = side;
    }

    if (options.geometryOnly) {
        return DecompileLeafTaskGeometryOnly(bsp, task, brush_offset);
    } else {
        return DecompileLeafTask(bsp, options, task, brush_offset);
    }
}

static decomp_brush_t BuildBrushListGeometry(const mbsp_t *bsp, const bspxbrushes_perbrush &src)
{
    // Axial planes are implicit. Clipping removes any box planes that only touch
    // a corner or edge of the original brush.
    std::vector<decomp_plane_t> planes;
    for (const auto &plane : aabb_planes(src.bounds)) {
        if (!std::isfinite(plane.dist)) {
            return decomp_brush_t({});
        }
        planes.push_back({qplane3d(plane)});
    }
    for (const auto &plane : src.faces) {
        if (!std::isfinite(plane.dist) || !qv::epsilonEqual(qv::length(plane.normal), 1.0f, 0.0001f)) {
            return decomp_brush_t({});
        }
        planes.push_back({qplane3d(plane)});
    }

    // Collision bevels and implicit box planes can just touch an edge. Test
    // slightly outside the brush to reject slivers caused by float rounding.
    if (!src.faces.empty()) {
        RemoveRedundantPlanes(planes, std::identity{}, DIST_EPSILON, 0.01);
    }

    return BuildBrushFromPlanes(bsp, {}, planes);
}

// BRUSHLIST stores collision geometry but no texture references. Index the model's rendered
// faces by signed plane distance, then measure actual overlap to distinguish coplanar brushes.
static std::vector<compiled_brush_t> DecompileBrushList(const mbsp_t *bsp, const bspxbrushes_permodel &source,
    const std::optional<qvec3d> &brush_offset)
{
    const auto &model = bsp->dmodels.at(source.modelnum);
    struct candidate_t
    {
        const mface_t *face;
        qplane3d plane;
        polylib::winding_t winding;
        aabb3d bounds;
        double covered = 0;
    };
    std::multimap<double, candidate_t> faces;
    for (int i = 0; i < model.numfaces; ++i) {
        const auto *face = BSP_GetFace(bsp, model.firstface + i);
        const qplane3d plane(Face_Plane(bsp, face));
        auto winding = polylib::winding_t::from_face(bsp, face);
        const auto bounds = winding.bounds();
        faces.emplace(plane.dist, candidate_t{face, plane, std::move(winding), bounds});
    }

    std::vector<compiled_brush_t> result;
    result.reserve(source.brushes.size());
    std::set<int64_t> matchedPlanes;
    for (const auto &src : source.brushes) {
        const bool clip = src.contents == BSPXBRUSHES_CONTENTS_CLIP;
        if (!clip && (src.contents < CONTENTS_SKY || src.contents > CONTENTS_SOLID)) {
            return {};
        }

        auto geometry = BuildBrushListGeometry(bsp, src);
        if (geometry.sides.size() < 4) {
            return {};
        }
        auto &brush = result.emplace_back();
        brush.brush_offset = brush_offset;
        brush.contents = clip ? contentflags_t::make(EWT_INVISCONTENTS_PLAYERCLIP)
                              : bsp->loadversion->game->create_contents_from_native(src.contents);
        for (auto &side : geometry.sides) {
            auto &out = brush.sides.emplace_back();
            out.plane = side.plane;
            out.winding = std::move(side.winding);
            out.valve = out.plane.normal;
            if (clip) {
                out.texture_name = "clip";
                continue;
            }

            std::map<int, double> areas;
            double bestArea = 0;
            const auto end = faces.upper_bound(out.plane.dist + DIST_EPSILON);
            for (auto it = faces.lower_bound(out.plane.dist - DIST_EPSILON); it != end; ++it) {
                auto &candidate = it->second;
                if (!qv::epsilonEqual(candidate.plane, out.plane) ||
                    src.bounds.disjoint(candidate.bounds, DEFAULT_ON_EPSILON)) {
                    continue;
                }

                auto overlap = std::make_optional(candidate.winding.clone());
                for (const auto &other : geometry.sides) {
                    if (&other != &side) {
                        overlap = overlap->clip_back(other.plane, DIST_EPSILON);
                        if (!overlap) {
                            break;
                        }
                    }
                }
                if (!overlap) {
                    continue;
                }

                // A single surface can be subdivided into many BSP faces.
                const double area = overlap->area();
                candidate.covered += area;
                const auto *face = candidate.face;
                if (area > 0) {
                    matchedPlanes.insert(face->planenum);
                }
                const double total = areas[face->texinfo] += area;
                if (total > bestArea && !Face_TextureNameView(bsp, face).empty()) {
                    bestArea = total;
                    out.texture_name = Face_TextureName(bsp, face);
                    out.valve = Face_Texinfo(bsp, face)->vecs;
                }
            }
            if (out.texture_name.empty()) {
                DefaultSkipSide(out, bsp);
            }
        }
    }

    // Non-colliding detail can be absent from BRUSHLIST. Require every render
    // plane to be represented, allowing small clipping errors across subdivisions
    // and the duplicate inward faces that qbsp emits on liquids.
    double totalArea = 0;
    double missingArea = 0;
    for (const auto &[dist, candidate] : faces) {
        const double area = candidate.winding.area();
        if (area > ZERO_TRI_AREA_EPSILON && !matchedPlanes.contains(candidate.face->planenum)) {
            return {};
        }
        if (!Face_TextureNameView(bsp, candidate.face).starts_with('*')) {
            totalArea += area;
            missingArea += std::max(0.0, area - candidate.covered);
        }
    }
    constexpr double maxMissingFraction = 0.0001;
    if (missingArea > totalArea * maxMissingFraction) {
        return {};
    }
    return result;
}

// Remove a partition only if every other half-space of each brush contains
// the entire opposite brush. With opposite seam planes this proves the union
// is convex and that removing the seam cannot fill a gap or cut off a corner.
static bool CanJoinLeafBrushes(const compiled_brush_t &a, const compiled_brush_t &b, const qplane3d &seam)
{
    for (const auto &side : a.sides) {
        if (side.plane == seam) {
            continue;
        }
        const auto match = std::ranges::find(b.sides, side.plane, &compiled_brush_side_t::plane);
        if (match != b.sides.end()) {
            if (!side.missing_texture && !match->missing_texture && side.texinfo != match->texinfo) {
                return false;
            }
            continue;
        }
        for (const auto &other : b.sides) {
            for (const auto &v : *other.winding) {
                if (side.plane.distance_to(v) > DIST_EPSILON) {
                    return false;
                }
            }
        }
    }
    return true;
}

static bool JoinLeafBrushes(compiled_brush_t &a, const compiled_brush_t &b, const qplane3d &seam, const aabb3d &bounds)
{
    if (a.contents != b.contents || !CanJoinLeafBrushes(a, b, seam) || !CanJoinLeafBrushes(b, a, -seam)) {
        return false;
    }

    // Keep the textured side when the other half of the plane was hidden.
    compiled_brush_t combined;
    combined.contents = a.contents;
    combined.brush_offset = a.brush_offset;
    for (const auto *brush : {&std::as_const(a), &b}) {
        for (const auto &side : brush->sides) {
            if (side.plane == seam || side.plane == -seam) {
                continue;
            }
            auto &sides = combined.sides;
            const auto match = std::ranges::find(sides, side.plane, &compiled_brush_side_t::plane);
            if (match != sides.end() && !match->missing_texture) {
                continue;
            }
            auto &dest = match == sides.end() ? sides.emplace_back() : *match;
            dest.plane = side.plane;
            dest.texture_name = side.texture_name;
            dest.missing_texture = side.missing_texture;
            dest.texinfo = side.texinfo;
            dest.valve = side.valve;
        }
    }
    if (!BuildLeafWindings(combined, bounds)) {
        return false;
    }
    a = std::move(combined);
    return true;
}

static void MergeLeafBrushes(std::vector<compiled_brush_t> &brushes, const aabb3d &bounds)
{
    // Pair each brush at most once per pass. Re-index changed polygons on the
    // next pass, in BSP order, so the result is independent of thread scheduling.
    bool changed;
    do {
        changed = false;
        std::multimap<qplane3d, size_t> available;
        std::vector<bool> used(brushes.size());
        for (size_t i = 0; i < brushes.size(); ++i) {
            auto &brush = brushes[i];
            for (const auto &side : brush.sides) {
                if (!side.missing_texture) {
                    continue;
                }
                const auto [first, last] = available.equal_range(-side.plane);
                for (auto it = first; it != last; ++it) {
                    const auto j = it->second;
                    if (!used[j] && JoinLeafBrushes(brushes[j], brush, it->first, bounds)) {
                        used[i] = used[j] = true;
                        changed = true;
                        break;
                    }
                }
                if (used[i]) {
                    break;
                }
            }
            if (used[i]) {
                brush.sides.clear();
                continue;
            }
            for (const auto &side : brush.sides) {
                if (side.missing_texture) {
                    available.emplace(side.plane, i);
                }
            }
        }
        std::erase_if(brushes, [](const auto &brush) { return brush.sides.empty(); });
    } while (changed);
}

static aabb3d ModelBrushBounds(const mbsp_t *bsp, const dmodelh2_t &model)
{
    // Reverse the one-unit inset applied by ExportDrawNodes before constructing
    // the box. A thin brush can have crossed mins/maxs in the model lump.
    const double inset = bsp->loadversion->game->uses_shrunk_model_bounds ? 1 : 0;
    return {qvec3d(model.mins) - qvec3d(inset), qvec3d(model.maxs) + qvec3d(inset)};
}

// Bound the part of a box in front of a plane. Axial cuts are exact. For a
// slope, move each face only as far as the most favorable corner permits.
static std::optional<aabb3d> FrontBounds(aabb3d box, const qplane3d &plane)
{
    const auto &n = plane.normal;
    qvec3d corner;
    for (int i = 0; i < 3; ++i) {
        corner[i] = n[i] < 0 ? box.mins()[i] : box.maxs()[i];
    }
    const double distance = plane.distance_to(corner);
    if (distance <= 0) {
        return {};
    }
    for (int i = 0; i < 3; ++i) {
        if (!n[i]) {
            continue;
        }
        const int j = (i + 1) % 3, k = (i + 2) % 3;
        const double intercept = (plane.dist - corner[j] * n[j] - corner[k] * n[k]) / n[i];
        if (n[i] > 0) {
            box[0][i] = std::max(box.mins()[i], intercept);
        } else {
            box[1][i] = std::min(box.maxs()[i], intercept);
        }
    }
    return box;
}

// Visit only leaves intersecting the query. A conservative bound on a
// non-solid clip leaf can exclude a candidate, but cannot invent a blocker.
template<typename Nodes, typename Visitor>
static bool VisitHullRegions(const mbsp_t *bsp, const Nodes &nodes, int root, const aabb3d &query, Visitor visit)
{
    std::vector<std::pair<int, aabb3d>> pending{{root, query}};
    size_t visited = 0;
    while (!pending.empty()) {
        auto [node, region] = pending.back();
        pending.pop_back();
        if (node < 0) {
            if (!visit(node, region)) {
                return false;
            }
            continue;
        }
        // Decline inference on cyclic or excessively shared trees.
        if (static_cast<size_t>(node) >= nodes.size() || ++visited > nodes.size()) {
            return false;
        }
        const auto &split = nodes[node];
        if (static_cast<size_t>(split.planenum) >= bsp->dplanes.size()) {
            return false;
        }
        const qplane3d plane(bsp->dplanes[split.planenum]);
        const double length2 = qv::length2(plane.normal);
        if (!std::isfinite(plane.dist) || !std::isfinite(length2) || !length2) {
            return false;
        }
        for (int i : {0, 1}) {
            if (auto part = FrontBounds(region, i ? -plane : plane)) {
                pending.emplace_back(split.children[i], *part);
            }
        }
    }
    return true;
}

static aabb3d ExpandForHull(const aabb3d &brush, const aabb3d &hull)
{
    return {brush.mins() + hull.mins(), brush.maxs() + hull.maxs()};
}

// Brush points that could block any center in this region. Quake player
// hulls are asymmetric in Z, so simply growing by half the size is incorrect.
static aabb3d BrushFootprint(const aabb3d &region, const aabb3d &hull)
{
    return {region.mins() - hull.maxs(), region.maxs() - hull.mins()};
}

static bool UsableClipBox(const aabb3d &box)
{
    const auto size = box.size();
    return std::min({size[0], size[1], size[2]}) > DEFAULT_ON_EPSILON;
}

// Subtract the overlap as up to six disjoint slabs. Drop numerical slivers
// and abandon a query if complex geometry would fragment it excessively.
static bool SubtractBox(std::vector<aabb3d> &parts, const aabb3d &cut)
{
    constexpr size_t maxFragments = 256;
    auto append = [&](const aabb3d &box) {
        if (UsableClipBox(box)) {
            parts.push_back(box);
        }
    };
    for (size_t i = parts.size(); i-- > 0;) {
        auto box = parts[i];
        if (box.disjoint_or_touching(cut)) {
            continue;
        }
        parts[i] = parts.back();
        parts.pop_back();
        for (int axis = 0; axis < 3; ++axis) {
            if (box.mins()[axis] < cut.mins()[axis]) {
                auto slab = box;
                slab[1][axis] = box[0][axis] = cut.mins()[axis];
                append(slab);
            }
            if (box.maxs()[axis] > cut.maxs()[axis]) {
                auto slab = box;
                slab[0][axis] = box[1][axis] = cut.maxs()[axis];
                append(slab);
            }
        }
        if (parts.size() > maxFragments) {
            return false;
        }
    }
    return !parts.empty();
}

// Find collision that cannot be explained by expanding the visible solids
// or by any of the clip brushes already recovered for this model.
static std::vector<aabb3d> UnexplainedCollision(const mbsp_t *bsp, const dmodelh2_t &model,
    const aabb3d &region, const aabb3d &hull, const std::vector<aabb3d> &clips)
{
    std::vector<aabb3d> parts{region};
    if (model.headnode[0] >= 0 && !VisitHullRegions(bsp, bsp->dnodes, model.headnode[0], BrushFootprint(region, hull),
            [&](int node, const aabb3d &box) {
                const int contents = BSP_GetLeafFromNodeNum(bsp, node)->contents;
                return (contents != CONTENTS_SOLID && contents != CONTENTS_SKY) ||
                       SubtractBox(parts, ExpandForHull(box, hull));
            })) {
        return {};
    }
    for (const auto &clip : clips) {
        if (!SubtractBox(parts, ExpandForHull(clip, hull))) {
            return {};
        }
    }
    return parts;
}

// Remove every location where the new brush would obstruct an open
// clip leaf, including gaps inside the proposed box and in other hulls.
static std::vector<aabb3d> ClipToSolidHulls(const mbsp_t *bsp, const dmodelh2_t &model, const aabb3d &seed)
{
    const auto hulls = bsp->loadversion->game->get_hull_sizes();
    std::vector<aabb3d> parts{seed};
    for (size_t h = 1; h < hulls.size(); ++h) {
        if (!VisitHullRegions(bsp, bsp->dclipnodes, model.headnode[h], ExpandForHull(seed, hulls[h]),
                [&](int contents, const aabb3d &box) {
                    return contents == CONTENTS_SOLID || SubtractBox(parts, BrushFootprint(box, hulls[h]));
                })) {
            return {};
        }
    }
    return parts;
}

// A single clip brush surrounding a submodel can be recovered exactly,
// even if a smaller visible solid obscures some of its collision.
static bool HasClipBox(const mbsp_t *bsp, const dmodelh2_t &model, const aabb3d &box)
{
    const auto hulls = bsp->loadversion->game->get_hull_sizes();
    const qvec3d limit(std::numeric_limits<float>::max());
    for (size_t h = 1; h < hulls.size(); ++h) {
        const auto expanded = ExpandForHull(box, hulls[h]);
        if (!VisitHullRegions(bsp, bsp->dclipnodes, model.headnode[h], {-limit, limit},
                [&](int type, const aabb3d &region) {
                    return (type == CONTENTS_SOLID && expanded.contains(region)) ||
                           (type == CONTENTS_EMPTY && region.disjoint_or_touching(expanded));
                })) {
            return false;
        }
    }
    return true;
}

static void RecoverClipRegion(const mbsp_t *bsp, const dmodelh2_t &model, const aabb3d &bounds,
    const aabb3d &region, const aabb3d &hull, std::vector<aabb3d> &clips)
{
    for (const auto &missing : UnexplainedCollision(bsp, model, region, hull, clips)) {
        const auto seed = BrushFootprint(missing, hull).intersectWith(bounds);
        if (!seed || !UsableClipBox(seed.bbox)) {
            continue;
        }
        for (auto box : ClipToSolidHulls(bsp, model, seed.bbox)) {
            const auto overlap = ExpandForHull(box, hull).intersectWith(missing);
            if (!overlap || !UsableClipBox(overlap.bbox) ||
                UnexplainedCollision(bsp, model, overlap.bbox, hull, clips).empty()) {
                continue;
            }
            // Undo expansion on exposed sides. A narrow strip can be all
            // that remains next to a solid wall, so keep the safe extent there.
            for (int axis = 0; axis < 3; ++axis) {
                const double lo = overlap.bbox.mins()[axis] - hull.mins()[axis];
                const double hi = overlap.bbox.maxs()[axis] - hull.maxs()[axis];
                if (hi - lo > DEFAULT_ON_EPSILON) {
                    box[0][axis] = std::max(box.mins()[axis], lo);
                    box[1][axis] = std::min(box.maxs()[axis], hi);
                }
            }
            // BSP partitions can split a single barrier into several pieces.
            // Only bridge those seams if the entire joined box is safe.
            for (size_t i = clips.size(); i-- > 0;) {
                if (box.disjoint(clips[i])) {
                    continue;
                }
                const auto joined = box.unionWith(clips[i]);
                const auto safe = ClipToSolidHulls(bsp, model, joined);
                if (safe.size() == 1 && safe.front() == joined) {
                    box = joined;
                    clips.erase(clips.begin() + i);
                    i = clips.size();
                }
            }
            clips.push_back(box);
        }
    }
}

static std::vector<aabb3d> RecoverClipBoxes(
    const mbsp_t *bsp, const dmodelh2_t &model, const aabb3d &bounds, const aabb3d &drawBounds)
{
    const auto hulls = bsp->loadversion->game->get_hull_sizes();
    if (hulls.size() < 3 || !UsableClipBox(bounds) || model.headnode[1] == model.headnode[2]) {
        return {};
    }
    for (size_t h = 1; h < hulls.size(); ++h) {
        if (static_cast<size_t>(model.headnode[h]) >= bsp->dclipnodes.size()) {
            return {};
        }
    }
    const bool world = &model == &bsp->dmodels.front();
    if (!world && !drawBounds.grow(DEFAULT_ON_EPSILON).contains(bounds) && HasClipBox(bsp, model, bounds)) {
        return {bounds};
    }

    // When only the draw hull leaks, the compiler's outside fill looks
    // like an enormous invisible brush. Do not try to reconstruct it.
    if (world) {
        const auto outside = bounds.maxs() + qvec3d(1);
        if (model.headnode[0] < 0) {
            return {};
        }
        const bool filled = BSP_FindContentsAtPoint(bsp, 0, &model, outside) == CONTENTS_SOLID;
        for (size_t h = 1; h < hulls.size(); ++h) {
            const auto point = outside + hulls[h].maxs();
            if (!VisitHullRegions(bsp, bsp->dclipnodes, model.headnode[h], {point, point + qvec3d(1)},
                    [&](int type, const aabb3d &) { return (type == CONTENTS_SOLID) == filled; })) {
                return {};
            }
        }
    }

    std::vector<aabb3d> clips;
    for (size_t h = 1; h < hulls.size(); ++h) {
        const auto &hull = hulls[h];
        bool hasAir = false;
        const bool valid = VisitHullRegions(bsp, bsp->dclipnodes, model.headnode[h], ExpandForHull(bounds, hull),
            [&](int contents, const aabb3d &region) {
                if (contents != CONTENTS_SOLID) {
                    hasAir = true;
                    return true;
                }
                RecoverClipRegion(bsp, model, bounds, region, hull, clips);
                return true;
            });
        if (!valid || (!hasAir && world)) {
            return {};
        }
    }
    return clips;
}

static std::vector<std::vector<compiled_brush_t>> DecompileModelLeaves(const mbsp_t *bsp,
    const decomp_options &options, const dmodelh2_t &model, const std::optional<qvec3d> &brush_offset)
{
    const bool reconstruct = !options.geometryOnly && !options.ignoreBrushes;
    const auto bounds = ModelBrushBounds(bsp, model);
    std::vector<std::vector<compiled_brush_t>> groups;
    std::vector<compiled_brush_t> leaves;
    aabb3d drawBounds;
    if (model.headnode[0] >= 0) {
        const auto *root = BSP_GetNode(bsp, model.headnode[0]);
        const aabb3d nodeBounds(root->mins, root->maxs);
        std::vector<decomp_plane_t> stack;
        std::vector<leaf_decompile_task> tasks;
        // The root node includes compiler padding. Only the model bounds
        // describe the outer extent of the original solid brushes.
        AddMapBoundsToStack(stack, bsp,
            reconstruct && bounds.volume() > 0 && nodeBounds.contains(bounds) ? bounds : nodeBounds);
        DecompileNode(stack, bsp, root, tasks);

        groups.resize(tasks.size());
        tbb::parallel_for(static_cast<size_t>(0), tasks.size(), [&](size_t i) {
            tasks[i].model = options.ignoreBrushes ? nullptr : &model;
            groups[i] = options.geometryOnly ? DecompileLeafTaskGeometryOnly(bsp, tasks[i], brush_offset)
                                             : DecompileLeafTask(bsp, options, tasks[i], brush_offset);
        });
        if (!reconstruct) {
            return groups;
        }

        for (auto &group : groups) {
            for (auto &brush : group) {
                for (const auto &side : brush.sides) {
                    drawBounds += side.winding->bounds();
                }
                leaves.push_back(std::move(brush));
            }
        }
        groups.clear();
        MergeLeafBrushes(leaves, nodeBounds.grow(DEFAULT_ON_EPSILON));
    }

    // A clip-only brush entity may have no draw nodes at all.
    if (reconstruct) {
        for (const auto &box : RecoverClipBoxes(bsp, model, bounds, drawBounds)) {
            auto &brush = leaves.emplace_back();
            brush.contents = contentflags_t::make(EWT_INVISCONTENTS_PLAYERCLIP);
            brush.brush_offset = brush_offset;
            for (const auto &plane : aabb_planes(box)) {
                auto &side = brush.sides.emplace_back();
                side.plane = plane;
                side.texture_name = "clip";
                side.valve = plane.normal;
            }
        }
    }
    groups.push_back(std::move(leaves));
    return groups;
}

static void DecompileEntity(const mbsp_t *bsp, const decomp_options &options, std::ofstream &file,
    const entdict_t &dict, bool isWorld, const bspxbrushes &brushList)
{
    // Resolve the model before writing any keys. Compilers often append "model" after "origin".
    int modelNum = isWorld ? 0 : -1;
    const auto &modelKey = dict.get("model");
    if (!isWorld && modelKey.starts_with('*')) {
        int index;
        const auto end = modelKey.data() + modelKey.size();
        const auto parsed = std::from_chars(modelKey.data() + 1, end, index);
        if (parsed.ec == std::errc{} && parsed.ptr == end && index > 0 &&
            static_cast<size_t>(index) < bsp->dmodels.size()) {
            modelNum = index;
        }
    }

    const dbrush_t *areaportal_brush = nullptr;
    std::optional<qvec3d> brush_offset;
    if (modelNum > 0) {
        const auto origin = dict.get_vec3f("origin");
        if (!qv::emptyExact(origin)) {
            brush_offset = origin;
        }
    }

    // Handle func_areaportal; they don't have their own model, the
    // brushes were moved to the world, so we have to "reconstruct"
    // the model. We're also assuming that the areaportal brushes are
    // emitted in the same order as the func_areaportal entities.
    if (dict.get("classname") == "func_areaportal") {

        if (dict.has("style")) {
            size_t brush_offset = std::stoull(dict.find("style")->second);

            for (auto &brush : bsp->dbrushes) {
                if (brush.contents & Q2_CONTENTS_AREAPORTAL) {
                    if (brush_offset == 1) {
                        // we'll use this one
                        areaportal_brush = &brush;
                        break;
                    }

                    brush_offset--;
                }
            }
        }
    } else if (dict.get("classname") == "func_group") {
        // Some older Q2 maps included func_group in the entity list.
        return;
    }

    // First, print the key/values for this entity
    ewt::print(file, "{{\n");
    for (const auto &keyValue : dict) {
        if ((modelNum > 0 && keyValue.first == "model") || (brush_offset && keyValue.first == "origin") ||
            (areaportal_brush && keyValue.first == "style")) {
            continue;
        }

        ewt::print(file, "\"{}\" \"{}\"\n", keyValue.first, keyValue.second);
    }

    std::vector<std::vector<compiled_brush_t>> compiledBrushes;

    // Print brushes if any
    if (modelNum >= 0) {
        const dmodelh2_t *model = &bsp->dmodels[modelNum];

        for (const auto &entry : brushList.models) {
            if (entry.ver == 1 && entry.modelnum == modelNum) {
                auto brushes = DecompileBrushList(bsp, entry, brush_offset);
                if (!brushes.empty()) {
                    compiledBrushes.push_back(std::move(brushes));
                }
                break;
            }
        }

        if (options.hullnum > 0) {
            // recursively visit the clipnodes to gather up a list of clipnode leafs to decompile

            std::vector<decomp_plane_t> stack;
            std::vector<leaf_decompile_task> tasks;
            AddMapBoundsToStack(stack, bsp, aabb3d(qvec3d(model->mins), qvec3d(model->maxs)));

            DecompileClipNode(stack, bsp, &bsp->dclipnodes[model->headnode[options.hullnum]], tasks);

            // decompile the leafs in parallel
            compiledBrushes.resize(tasks.size());
            tbb::parallel_for(static_cast<size_t>(0), tasks.size(),
                [&](size_t i) { compiledBrushes[i] = DecompileLeafTaskGeometryOnly(bsp, tasks[i], brush_offset); });
        } else if (bsp->loadversion->game->id == GAME_QUAKE_II && !options.ignoreBrushes) {
            // Emit brushes in their original lump order, independent of traversal and thread scheduling.
            std::map<const dbrush_t *, leaf_decompile_task> brushes;

            auto handle_leaf = [&brushes, bsp, model](const mleaf_t *leaf) {
                for (size_t i = 0; i < leaf->numleafbrushes; i++) {
                    auto brush = &bsp->dbrushes[bsp->dleafbrushes[leaf->firstleafbrush + i]];
                    auto existing = brushes.find(brush);

                    // Don't ever pull out areaportal brushes, since we handle
                    // them in a super special way
                    if (brush->contents & Q2_CONTENTS_AREAPORTAL) {
                        continue;
                    }

                    if (existing == brushes.end()) {
                        auto &task = brushes[brush] = {};
                        task.model = model;
                        task.brush = brush;
                        task.leaf = leaf;
                    }
                }
            };

            std::function<void(const bsp2_dnode_t *)> handle_node = [bsp, &handle_leaf, &handle_node](
                                                                        const bsp2_dnode_t *node) {
                for (auto &c : node->children) {
                    if (c < 0) {
                        handle_leaf(BSP_GetLeafFromNodeNum(bsp, c));
                    } else {
                        handle_node(&bsp->dnodes[c]);
                    }
                }
            };

            if (model->headnode[0] < 0) {
                handle_leaf(BSP_GetLeafFromNodeNum(bsp, model->headnode[0]));
            } else {
                handle_node(BSP_GetNode(bsp, model->headnode[0]));
            }

            std::vector<leaf_decompile_task> brushesVector;
            brushesVector.reserve(brushes.size());
            std::transform(
                brushes.begin(), brushes.end(), std::back_inserter(brushesVector), [](auto &v) { return v.second; });

            compiledBrushes.resize(brushes.size());
            tbb::parallel_for(static_cast<size_t>(0), brushes.size(), [&](size_t i) {
                compiledBrushes[i] = DecompileBrushTask(bsp, options, brushesVector[i], brush_offset);
            });
        } else if (compiledBrushes.empty()) {
            compiledBrushes = DecompileModelLeaves(bsp, options, *model, brush_offset);
        }
    } else if (areaportal_brush) {
        leaf_decompile_task task;
        task.brush = areaportal_brush;
        compiledBrushes.push_back(DecompileBrushTask(bsp, options, task, brush_offset));
    }

    // If we run into a trigger brush, replace all of its faces with trigger texture.
    if (modelNum > 0 && dict.get("classname").starts_with("trigger_")) {
        for (auto &brushlist : compiledBrushes) {
            for (auto &brush : brushlist) {
                if (brush.contents.is_clip()) {
                    continue;
                }
                for (auto &side : brush.sides) {
                    DefaultTriggerSide(side, bsp);
                }
            }
        }
    }

    // Infer hidden sides only from actual BSP textures. Never overwrite an explicit
    // skip surface or use a previous guess as evidence for the next one.
    for (auto &brushlist : compiledBrushes) {
        for (auto &brush : brushlist) {
            for (auto &side : brush.sides) {
                if (!side.missing_texture) {
                    continue;
                }

                // check all of the other sides, find the one with the nearest opposite plane
                qvec3d normal_to_check = -side.plane.normal;
                double closest_dot = -DBL_MAX;
                compiled_brush_side_t *closest = nullptr;

                for (auto &side2 : brush.sides) {
                    if (&side2 == &side) {
                        continue;
                    }

                    if (side2.missing_texture || side2.texture_name == DefaultSkipTexture(bsp)) {
                        continue;
                    }

                    double d = qv::dot(normal_to_check, side2.plane.normal);

                    if (!closest || d > closest_dot) {
                        closest_dot = d;
                        closest = &side2;
                    }
                }

                if (closest) {
                    side.texture_name = closest->texture_name;
                    if (qv::epsilonEqual(normal_to_check, closest->plane.normal, NORMAL_EPSILON)) {
                        side.valve = closest->valve;
                    }
                } else {
                    side.texture_name = DefaultTextureForContents(bsp, brush.contents);
                }
            }
        }
    }

    // add the origin brush, if we have one
    if (brush_offset.has_value()) {
        std::vector<compiled_brush_t> &brushlist = compiledBrushes.emplace_back();
        compiled_brush_t &brush = brushlist.emplace_back();
        brush.brush_offset = brush_offset;
        brush.contents = contentflags_t::make(EWT_INVISCONTENTS_ORIGIN);

        constexpr qplane3d planes[] = {
            {{-1, 0, 0}, 8},
            {{0, -1, 0}, 8},
            {{0, 0, -1}, 8},
            {{0, 0, 1}, 8},
            {{0, 1, 0}, 8},
            {{1, 0, 0}, 8},
        };

        for (auto &plane : planes) {
            auto &side = brush.sides.emplace_back();
            side.plane = plane;
            side.texture_name = DefaultOriginTexture(bsp);
            side.valve = plane.normal;
        }
    }

    for (auto &brushlist : compiledBrushes) {
        for (auto &brush : brushlist) {
            brush.write(bsp, file);
        }
    }

    ewt::print(file, "}}\n");
}

void DecompileBSP(const mbsp_t *bsp, const decomp_options &options, std::ofstream &file,
    const bspxentries_t &bspx)
{
    bspxbrushes brushList;
    if (options.hullnum == 0 && !options.ignoreBrushes && !options.geometryOnly &&
        bsp->loadversion->game->id != GAME_QUAKE_II) {
        if (const auto it = bspx.find("BRUSHLIST"); it != bspx.end()) {
            brushList = deserialize<bspxbrushes>(it->second);
        }
    }

    auto entdicts = EntData_Parse(*bsp);

    for (size_t i = 0; i < entdicts.size(); ++i) {
        // entity 0 is implicitly worldspawn (model 0)
        DecompileEntity(bsp, options, file, entdicts[i], i == 0, brushList);
    }
}

// MARK: - leaf visualization

static std::vector<leaf_visualization_t> CompiledBrushesToLeafVisualization(
    std::vector<std::vector<compiled_brush_t>> in)
{
    std::vector<leaf_visualization_t> result;

    for (auto &brush_list : in) {
        for (auto &brush : brush_list) {
            leaf_visualization_t output_leaf;

            // move over windings
            for (auto &in_side : brush.sides) {
                if (in_side.winding) {
                    output_leaf.windings.push_back(std::move(*in_side.winding));
                }
            }
            output_leaf.contents = brush.contents;
            // FIXME: copy over source leafnum

            result.push_back(std::move(output_leaf));
        }
    }

    return result;
}

std::vector<leaf_visualization_t> VisualizeLeafs(const mbsp_t &bsp, int modelnum, int hullnum)
{
    const dmodelh2_t *model = &bsp.dmodels[modelnum];

    std::vector<std::vector<compiled_brush_t>> compiledBrushes;
    std::vector<decomp_plane_t> stack;
    std::vector<leaf_decompile_task> tasks;

    if (hullnum > 0) {
        // recursively visit the clipnodes to gather up a list of clipnode leafs to decompile

        AddMapBoundsToStack(stack, &bsp, aabb3d(qvec3d(model->mins), qvec3d(model->maxs)));

        DecompileClipNode(stack, &bsp, &bsp.dclipnodes[model->headnode[hullnum]], tasks);
    } else {
        // recursively visit the nodes to gather up a list of leafs to decompile
        auto headnode = BSP_GetNode(&bsp, model->headnode[0]);

        AddMapBoundsToStack(stack, &bsp, aabb3d(qvec3d(headnode->mins), qvec3d(headnode->maxs)));

        DecompileNode(stack, &bsp, headnode, tasks);
    }

    // decompile the leafs in parallel
    compiledBrushes.resize(tasks.size());
    tbb::parallel_for(static_cast<size_t>(0), tasks.size(),
        [&](size_t i) { compiledBrushes[i] = DecompileLeafTaskLeafVisualization(&bsp, tasks[i], std::nullopt); });

    return CompiledBrushesToLeafVisualization(std::move(compiledBrushes));
}
