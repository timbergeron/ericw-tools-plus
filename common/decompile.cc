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
#include <string_view>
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

// qbsp adds the brushes of these entities to the world. The BSP doesn't name them,
// but some leave traces, and they need separate entities to survive a recompile.
struct detail_t
{
    std::string_view classname; // empty for ordinary brushes
    std::optional<bool> mirrorinside;
    bool noclipfaces = false;

    explicit operator bool() const { return !classname.empty(); }
    auto operator<=>(const detail_t &other) const = default;
};

static constexpr std::string_view DETAIL_WALL = "func_detail_wall";
static constexpr std::string_view DETAIL_FENCE = "func_detail_fence";
static constexpr std::string_view DETAIL_ILLUSIONARY = "func_detail_illusionary";
static constexpr std::string_view ILLUSIONARY_VISBLOCKER = "func_illusionary_visblocker";
static constexpr std::string_view GROUP = "func_group"; // for brushes that only need a key

struct compiled_brush_t
{
    const dbrush_t *source = nullptr;
    detail_t detail;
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
    detail_t detail;

    bool illusionary() const
    {
        return detail.classname == DETAIL_ILLUSIONARY || detail.classname == ILLUSIONARY_VISBLOCKER;
    }

    int32_t nativeContents() const
    {
        // Illusionary detail is stored as whatever surrounds it.
        return illusionary() ? CONTENTS_EMPTY : brush ? brush->contents : leaf ? leaf->contents : contents.value();
    }
};

// How far to look past a face to see which leaf is there.
constexpr double leafOffset = 0.25;

// The contents qbsp would give a brush with this texture.
static int TextureContents(const mbsp_t *bsp, std::string_view name)
{
    const auto *game = bsp->loadversion->game;
    return game->contents_to_native(game->face_get_contents(std::string(name), {}, {}, false));
}

static bool IsCurrent(const mbsp_t *bsp, int native)
{
    return bsp->loadversion->game->allows_hl_contents && native <= HL_CONTENTS_CURRENT_0 &&
           native >= HL_CONTENTS_CURRENT_DOWN;
}

static bool IsLiquid(const mbsp_t *bsp, int native)
{
    return (native <= CONTENTS_WATER && native >= CONTENTS_LAVA) || IsCurrent(bsp, native);
}

// Whether a texture would turn a liquid into something else, or the other way around.
static bool IsLiquidMismatch(const mbsp_t *bsp, int textureContents, int native)
{
    return textureContents != native && (IsLiquid(bsp, textureContents) || IsLiquid(bsp, native));
}

// Whether it is safe to look up leaves and faces. The brushes can be good even if these are damaged.
static bool HasValidTree(const mbsp_t *bsp, const dmodelh2_t &model)
{
    const auto within = [](auto index, size_t count, const auto &container) {
        return index >= 0 && static_cast<size_t>(index) <= container.size() &&
               count <= container.size() - static_cast<size_t>(index);
    };
    if (!within(model.firstface, model.numfaces, bsp->dfaces) || !within(model.headnode[0], 1, bsp->dnodes)) {
        return false;
    }
    std::vector<bool> visited(bsp->dnodes.size());
    std::vector<int> pending{model.headnode[0]};
    while (!pending.empty()) {
        const int number = pending.back();
        pending.pop_back();
        if (number < 0) {
            if (!within(-(number + 1), 1, bsp->dleafs)) {
                return false;
            }
            const auto &leaf = bsp->dleafs[-(number + 1)];
            if (!within(leaf.firstleafbrush, leaf.numleafbrushes, bsp->dleafbrushes)) {
                return false;
            }
            continue;
        }
        if (!within(number, 1, bsp->dnodes) || visited[number] ||
            !within(bsp->dnodes[number].planenum, 1, bsp->dplanes) ||
            !within(bsp->dnodes[number].firstface, bsp->dnodes[number].numfaces, bsp->dfaces)) {
            return false;
        }
        visited[number] = true;
        pending.insert(pending.end(), bsp->dnodes[number].children.begin(), bsp->dnodes[number].children.end());
    }
    for (int i = 0; i < model.numfaces; ++i) {
        const auto &face = bsp->dfaces[model.firstface + i];
        if (!within(face.planenum, 1, bsp->dplanes) || !within(face.firstedge, face.numedges, bsp->dsurfedges)) {
            return false;
        }
        for (int j = 0; j < face.numedges; ++j) {
            const int64_t edge = bsp->dsurfedges[face.firstedge + j];
            if (!within(std::abs(edge), 1, bsp->dedges) ||
                !std::ranges::all_of(bsp->dedges[std::abs(edge)],
                    [&](auto vertex) { return within(vertex, 1, bsp->dvertexes); })) {
                return false;
            }
        }
    }
    return std::ranges::all_of(bsp->dleafbrushes,
               [&](auto brush) { return within(brush, 1, bsp->dbrushes); }) &&
           std::ranges::all_of(bsp->dbrushes,
               [&](const auto &brush) {
                   return brush.numsides >= 0 && within(brush.firstside, brush.numsides, bsp->dbrushsides);
               }) &&
           std::ranges::all_of(
               bsp->dbrushsides, [&](const auto &side) { return within(side.planenum, 1, bsp->dplanes); });
}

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

        // Mirrored liquid faces can lie on a solid leaf (and vice versa). Their textures don't
        // belong to this leaf, unless the space behind the face shows that the brush mixed both.
        if (task.leaf && task.model == &bsp->dmodels.front() && bsp->loadversion->game->id != GAME_QUAKE_II &&
            !Face_TextureNameView(bsp, face).empty()) {
            const int contents = TextureContents(bsp, Face_TextureNameView(bsp, face));
            // Only a vis blocker keeps its own contents when it has a liquid texture.
            if (IsLiquidMismatch(bsp, contents, task.nativeContents()) &&
                task.detail.classname != ILLUSIONARY_VISBLOCKER) {
                const auto contentsAt = [&](double offset) {
                    const auto point = Face_Centroid(bsp, face) + qvec3d(Face_Normal(bsp, face)) * offset;
                    return BSP_FindLeafAtPoint(bsp, task.model, point)->contents;
                };
                if (task.detail || contentsAt(-leafOffset) != task.nativeContents() ||
                    contentsAt(leafOffset) == task.nativeContents()) {
                    continue;
                }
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

// Half-Life only recognizes these by name.
static const char *CurrentTexture(int native)
{
    switch (native) {
        case HL_CONTENTS_CURRENT_0: return "!cur_0";
        case HL_CONTENTS_CURRENT_90: return "!cur_90";
        case HL_CONTENTS_CURRENT_180: return "!cur_180";
        case HL_CONTENTS_CURRENT_270: return "!cur_270";
        case HL_CONTENTS_CURRENT_UP: return "!cur_up";
        default: return "!cur_dwn";
    }
}

static std::string DefaultTextureForContents(const mbsp_t *bsp, contentflags_t contents)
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
        if (IsCurrent(bsp, native)) {
            // There is no invisible texture for these, so prefer one that the map has.
            for (const auto &texture : bsp->dtex.textures) {
                if (!texture.name.empty() && TextureContents(bsp, texture.name) == native) {
                    return texture.name;
                }
            }
            return CurrentTexture(native);
        }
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

static decomp_brush_t BuildBrushFromPlanes(const mbsp_t *bsp, const leaf_decompile_task &task,
    const std::vector<decomp_plane_t> &planes, double epsilon = DEFAULT_ON_EPSILON)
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

            winding = winding->clip_front(-plane2, epsilon);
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
    std::vector<leaf_decompile_task> &result, bool includeEmpty)
{
    if (leaf->contents == CONTENTS_EMPTY && !includeEmpty) {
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
        // The planes are exact, so only drop the bevels, which touch the brush at an edge or corner.
        constexpr double bevelEpsilon = 0.001;
        finalBrushes = {BuildBrushFromPlanes(bsp, task, task.allPlanes, bevelEpsilon)};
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
        brush.contents = bsp->loadversion->game->create_contents_from_native(task.nativeContents());
        brush.detail = task.detail;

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
                    if (IsCurrent(bsp, task.nativeContents())) {
                        prefix = CurrentTexture(task.nativeContents());
                    }
                    switch (task.nativeContents()) {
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
    std::vector<leaf_decompile_task> &result, bool includeEmpty = false)
{
    auto handleSide = [&](const bool front) {
        planestack.push_back(MakeDecompPlane(bsp, node, front));

        const int32_t child = node->children[front ? 0 : 1];

        if (child < 0) {
            // it's a leaf on this side
            DecompileLeaf(planestack, bsp, BSP_GetLeafFromNodeNum(bsp, child), result, includeEmpty);
        } else {
            // it's another node - process it recursively
            DecompileNode(planestack, bsp, BSP_GetNode(bsp, child), result, includeEmpty);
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

// Identifies one side of a node. Unlike a leaf number, this
// distinguishes the solid regions which all share leaf 0.
static int CellNumber(const mbsp_t *bsp, const bsp2_dnode_t *node, bool front)
{
    return static_cast<int>(node - bsp->dnodes.data()) * 2 + (front ? 0 : 1);
}

static int CellNumber(const mbsp_t *bsp, const leaf_decompile_task &task)
{
    // The last plane on the stack always came from the parent node.
    const auto &plane = task.allPlanes.back();
    return CellNumber(bsp, plane.node, qv::dot(plane.normal, bsp->dplanes[plane.node->planenum].normal) < 0);
}

static bool IsSliver(const polylib::winding_t &winding, double width)
{
    const auto size = winding.bounds().size();
    return winding.area() <= std::max({size[0], size[1], size[2]}) * width;
}

// Push a polygon down one side of a node, and visit the part in each leaf.
template<typename Visitor>
static void VisitCells(
    const mbsp_t *bsp, const bsp2_dnode_t *node, bool front, const polylib::winding_t &winding, Visitor &&visit)
{
    const int child = node->children[front ? 0 : 1];
    if (child < 0) {
        visit(CellNumber(bsp, node, front), BSP_GetLeafFromNodeNum(bsp, child), winding);
        return;
    }
    const auto *next = BSP_GetNode(bsp, child);
    const qplane3d plane(bsp->dplanes[next->planenum]);
    if (std::ranges::all_of(
            winding, [&](const auto &point) { return std::abs(plane.distance_to(point)) <= DEFAULT_ON_EPSILON; })) {
        return; // almost coplanar, so qbsp could have put it on either side
    }
    const auto parts = winding.clip(plane);
    for (int i : {0, 1}) {
        if (parts[i]) {
            VisitCells(bsp, next, i == 0, *parts[i], visit);
        }
    }
}

static bool LeafSees(const mbsp_t *bsp, const mleaf_t *from, const mleaf_t *to)
{
    const auto &bits = bsp->dvis.bits;
    if (from->visofs < 0 || static_cast<size_t>(from->visofs) >= bits.size()) {
        return true;
    }
    std::vector<uint8_t> pvs(DecompressedVisSize(bsp));
    DecompressVis(bits.data() + from->visofs, bits.data() + bits.size(), pvs.data(), pvs.data() + pvs.size());
    return Pvs_LeafVisible(bsp, pvs, to);
}

constexpr double coveredOffset = 0.125;

struct detail_solid_t
{
    detail_t detail;
    qvec3d center;
    double volume;
    std::vector<polylib::winding_t> covered; // the space right in front of each covered face
};

struct detail_info_t
{
    // Solid leaves, by cell number.
    std::map<int, detail_t> cells;
    std::vector<detail_solid_t> solids; // to recognize whole brushes
    // Leaves that look empty (or like liquid) but were inside an illusionary brush.
    std::vector<leaf_decompile_task> illusionary;
    std::set<const mface_t *> illusionaryFaces;
};

/**
 * Finds the detail brushes that Quake's contents can't describe.
 *
 *  - Ordinary solid is never in front of a face. It can only be there because the
 *    face belongs to something which func_detail_wall or func_detail_fence covers.
 *    Fences also have solid leaves of their own, where other solids share leaf 0.
 *  - Ordinary open space is never behind a face, unless that face is a liquid
 *    surface. If it is, the space must be the inside of an illusionary brush.
 */
static detail_info_t FindDetail(const mbsp_t *bsp, const dmodelh2_t &model)
{
    detail_info_t result;
    if (&model != &bsp->dmodels.front() || !bsp->loadversion->game->has_shared_solid_leaf || model.headnode[0] < 0) {
        return result;
    }

    // Rounding can leave slivers between brushes, and faces that graze them.
    constexpr double minArea = 1.0;
    constexpr double minThickness = 0.25;
    const auto open = [](const mleaf_t *leaf) {
        return leaf->contents <= CONTENTS_EMPTY && leaf->contents != CONTENTS_SOLID &&
               leaf->contents >= CONTENTS_LAVA;
    };
    // Separate solid leaves are meaningful only if the compiler shares leaf 0.
    const mleaf_t *solidLeaf = &bsp->dleafs.front();
    const bool sharesSolid = std::ranges::any_of(
        bsp->dnodes, [](const auto &node) { return node.children[0] == -1 || node.children[1] == -1; });

    struct boundary_t
    {
        double area = 0;
        const mleaf_t *back = nullptr;
        const mleaf_t *front = nullptr;
        bool liquid = false;
        std::vector<const mface_t *> faces;
    };
    std::map<std::pair<int, int>, boundary_t> boundaries; // {back, front}
    std::map<int, double> wallArea;
    std::map<int, std::vector<polylib::winding_t>> wallPieces;
    std::map<int, std::vector<std::pair<int, const mface_t *>>> insideSolid; // {back, face}

    std::vector<leaf_decompile_task> tasks;
    std::vector<decomp_plane_t> stack;
    const auto &root = bsp->dnodes.at(model.headnode[0]);
    const aabb3d bounds(root.mins, root.maxs);
    AddMapBoundsToStack(stack, bsp, bounds);
    DecompileNode(stack, bsp, &root, tasks, true);

    std::set<const bsp2_dnode_t *> nodes;
    for (const auto &task : tasks) {
        for (const auto &plane : task.allPlanes) {
            if (plane.node) {
                nodes.insert(plane.node);
            }
        }
    }
    for (const auto *node : nodes) {
        const qplane3d nodePlane(bsp->dplanes[node->planenum]);
        for (int i = 0; i < node->numfaces; ++i) {
            const auto *face = BSP_GetFace(bsp, static_cast<int>(node->firstface) + i);
            const auto winding = polylib::winding_t::from_face(bsp, face);
            if (winding.size() < 3 || winding.area() < minArea) {
                continue;
            }
            const bool forward = qv::dot(Face_Normal(bsp, face), nodePlane.normal) > 0;
            const auto name = Face_TextureNameView(bsp, face);
            const auto *texinfo = Face_Texinfo(bsp, face);
            const bool liquid = name.empty() ? texinfo && (texinfo->flags.native_q1 & TEX_SPECIAL)
                                             : Face_IsTranslucent(bsp, face);

            VisitCells(bsp, node, forward, winding, [&](int front, const mleaf_t *frontLeaf, const auto &part) {
                if (!open(frontLeaf) && frontLeaf->contents != CONTENTS_SOLID) {
                    return;
                }
                VisitCells(bsp, node, !forward, part, [&](int back, const mleaf_t *backLeaf, const auto &piece) {
                    const double area = piece.area();
                    if (IsSliver(piece, minThickness)) {
                        return;
                    }
                    if (frontLeaf->contents == CONTENTS_SOLID) {
                        // Leaf 0 may touch a liquid's inside faces
                        // and numerical slivers, but not a solid texture.
                        if (!liquid) {
                            wallArea[front] += area;
                            wallPieces[front].push_back(piece.translate(Face_Normal(bsp, face) * coveredOffset));
                            if (open(backLeaf)) {
                                insideSolid[front].emplace_back(back, face);
                            }
                        }
                    } else if (open(backLeaf) && (!liquid || frontLeaf->contents == backLeaf->contents)) {
                        auto &boundary = boundaries[{back, front}];
                        boundary.area += area;
                        boundary.back = backLeaf;
                        boundary.front = frontLeaf;
                        boundary.liquid |= liquid;
                        boundary.faces.push_back(face);
                    }
                });
            });
        }
    }
    std::erase_if(boundaries, [](const auto &entry) { return entry.second.area < minArea; });

    const auto buildCell = [&](const leaf_decompile_task &task) {
        auto planes = task.allPlanes;
        std::vector<decomp_brush_side_t> sides;
        if (ReduceLeafPlanes(planes)) {
            for (const auto &plane : planes) {
                sides.emplace_back(std::vector<decomp_brush_face_t>{}, plane);
            }
        }
        decomp_brush_t brush(std::move(sides));
        if (!BuildLeafWindings(brush, bounds.grow(DEFAULT_ON_EPSILON))) {
            brush.sides.clear();
        }
        return brush;
    };
    const auto volume = [&](const decomp_brush_t &brush, const qvec3d &middle) {
        double sum = 0, largest = 0;
        for (const auto &side : brush.sides) {
            const double area = side.winding.area();
            sum -= area * side.plane.distance_to(middle) / 3;
            largest = std::max(largest, area);
        }
        return sum < largest * minThickness ? 0 : sum;
    };
    const auto center = [](const decomp_brush_t &brush) {
        qvec3d sum{};
        for (const auto &side : brush.sides) {
            sum += side.winding.center();
        }
        return sum / static_cast<double>(brush.sides.size());
    };

    std::map<int, std::pair<qvec3d, double>> centers; // and volumes
    for (const auto &task : tasks) {
        if (task.leaf->contents != CONTENTS_SOLID) {
            continue;
        }
        const int cell = CellNumber(bsp, task);
        const auto covered = wallArea.find(cell);
        std::string_view classname;
        if (sharesSolid && task.leaf != solidLeaf) {
            classname = DETAIL_FENCE;
        } else if (sharesSolid && covered != wallArea.end() && covered->second >= minArea) {
            classname = DETAIL_WALL;
        } else {
            continue;
        }
        const auto brush = buildCell(task);
        if (brush.sides.empty()) {
            continue;
        }
        const auto middle = center(brush);
        if (const double size = volume(brush, middle); size > 0) {
            result.cells.emplace(cell, detail_t{classname});
            centers.emplace(cell, std::pair{middle, size});
        }
    }
    // A face that looks into solid from the open is on the inside of that
    // solid, or else on the outside of something illusionary next to it.
    const auto finishSolids = [&](const auto &detailOf) {
        for (auto &[cell, detail] : result.cells) {
            for (const auto &[back, face] : insideSolid[cell]) {
                if (detailOf(back)) {
                    result.illusionaryFaces.insert(face);
                } else {
                    detail.mirrorinside = true;
                }
            }
            const auto &[middle, size] = centers.at(cell);
            result.solids.push_back({detail, middle, size, std::move(wallPieces[cell])});
        }
    };
    if (boundaries.empty()) {
        finishSolids([](int) { return detail_t{}; });
        return result;
    }

    // Join open leaves where nothing is drawn between them. The
    // interior of each illusionary brush becomes an isolated region.
    std::map<int, int> parents;
    std::map<int, double> volumes;
    const auto find = [&](int cell) {
        while (parents.at(cell) != cell) {
            cell = parents[cell] = parents.at(parents.at(cell));
        }
        return cell;
    };
    std::erase_if(tasks, [&](const auto &task) { return !open(task.leaf); });
    for (const auto &task : tasks) {
        parents.emplace(CellNumber(bsp, task), CellNumber(bsp, task));
    }
    std::vector<std::map<int, double>> portals(tasks.size());
    std::vector<double> cellVolumes(tasks.size());
    tbb::parallel_for(static_cast<size_t>(0), tasks.size(), [&](size_t i) {
        const auto &task = tasks[i];
        const auto brush = buildCell(task);
        if (brush.sides.empty()) {
            return;
        }
        cellVolumes[i] = volume(brush, center(brush));
        for (const auto &side : brush.sides) {
            // Look at each portal once, from its front side.
            const auto *node = side.plane.node;
            if (node && qv::dot(side.plane.normal, qvec3d(bsp->dplanes[node->planenum].normal)) < 0) {
                VisitCells(bsp, node, false, side.winding, [&](int cell, const mleaf_t *leaf, const auto &part) {
                    if (leaf->contents == task.leaf->contents) {
                        portals[i][cell] += part.area();
                    }
                });
            }
        }
    });
    const auto drawnArea = [&](int back, int front) {
        const auto it = boundaries.find({back, front});
        return it == boundaries.end() ? 0.0 : it->second.area;
    };
    for (size_t i = 0; i < tasks.size(); ++i) {
        const int front = CellNumber(bsp, tasks[i]);
        for (const auto &[back, area] : portals[i]) {
            const double drawn = std::max(drawnArea(back, front), drawnArea(front, back));
            if (area >= minArea && drawn < area / 2) {
                parents[find(back)] = find(front);
            }
        }
    }
    std::set<int> slivers;
    for (size_t i = 0; i < tasks.size(); ++i) {
        const int cell = CellNumber(bsp, tasks[i]);
        volumes[find(cell)] += cellVolumes[i];
        if (!cellVolumes[i]) {
            slivers.insert(cell);
        }
    }
    std::erase_if(boundaries, [&](const auto &entry) {
        return slivers.contains(entry.first.first) || slivers.contains(entry.first.second);
    });

    // A side with a skip texture leaves no faces, so the brush runs into its
    // surroundings. The whole region is a brush only if it never touches itself.
    std::set<int> inside, leaks;
    std::map<int, std::set<int>> mirrors;
    for (const auto &[pair, boundary] : boundaries) {
        const int back = find(pair.first), front = find(pair.second);
        if (back == front) {
            leaks.insert(back);
        } else if (boundaries.contains({pair.second, pair.first})) {
            mirrors[back].insert(front);
        } else if (volumes[back] > volumes[front]) {
            leaks.insert(back);
        } else {
            inside.insert(back);
        }
    }
    std::erase_if(inside, [&](int region) { return leaks.contains(region); });

    // Mirrored faces don't say which side the brush is on. Start in the largest open
    // region. Each neighbor is a brush, and anything larger beyond that is open again.
    std::vector<int> order;
    for (const auto &[region, neighbors] : mirrors) {
        order.push_back(region);
    }
    std::ranges::stable_sort(order, std::ranges::greater{}, [&](int region) { return volumes[region]; });
    std::set<int> visited;
    for (int start : order) {
        std::vector<int> pending;
        if (visited.insert(start).second) {
            pending.push_back(start);
        }
        while (!pending.empty()) {
            const int region = pending.back();
            pending.pop_back();
            for (int next : mirrors[region]) {
                if (visited.insert(next).second) {
                    if (!leaks.contains(next) && (!inside.contains(region) || volumes[next] <= volumes[region])) {
                        inside.insert(next);
                    }
                    pending.push_back(next);
                }
            }
        }
    }

    std::map<int, detail_t> regions, cells;
    for (const auto &[pair, boundary] : boundaries) {
        const int back = find(pair.first);
        const bool mirrored = boundaries.contains({pair.second, pair.first});
        const bool enclosed = inside.contains(back);
        if (!enclosed && mirrored) {
            continue;
        }
        // Without a mirrored face, the leaf behind this one must be inside
        // the brush, even if the rest of its region is not.
        auto &detail = enclosed ? regions[back] : cells[pair.first];
        if (detail.classname.empty()) {
            detail.classname = DETAIL_ILLUSIONARY;
        }
        if (mirrored) {
            detail.mirrorinside = true;
        }
        // A liquid texture would have changed the contents of any other brush. Detail
        // never blocks vis, so adjacent leaves would see each other.
        if (boundary.liquid || (mirrored && !LeafSees(bsp, boundary.back, boundary.front))) {
            detail.classname = ILLUSIONARY_VISBLOCKER;
        }
    }
    const auto detailOf = [&](int cell) {
        const auto region = regions.find(find(cell));
        if (region != regions.end()) {
            return region->second;
        }
        const auto it = cells.find(cell);
        return it == cells.end() ? detail_t{} : it->second;
    };
    for (const auto &[pair, boundary] : boundaries) {
        if (detailOf(pair.first) || detailOf(pair.second)) {
            result.illusionaryFaces.insert(boundary.faces.begin(), boundary.faces.end());
        }
    }
    finishSolids(detailOf);
    for (auto &task : tasks) {
        if (auto detail = detailOf(CellNumber(bsp, task))) {
            if (detail.classname == ILLUSIONARY_VISBLOCKER) {
                detail.mirrorinside.reset(); // always two-sided
            }
            task.detail = detail;
            task.model = &model;
            result.illusionary.push_back(std::move(task));
        }
    }
    return result;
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

    return BuildBrushFromPlanes(bsp, {}, planes, DIST_EPSILON);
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
    if (a.contents != b.contents || a.detail != b.detail || !CanJoinLeafBrushes(a, b, seam) || !CanJoinLeafBrushes(b, a, -seam)) {
        return false;
    }

    // Keep the textured side when the other half of the plane was hidden.
    compiled_brush_t combined;
    combined.contents = a.contents;
    combined.detail = a.detail;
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

// BRUSHLIST stores collision geometry but no texture references. Index the model's rendered
// faces by signed plane distance, then measure actual overlap to distinguish coplanar brushes.
/**
 * Structural solid replaces any detail it overlaps, so a trace of detail inside
 * a brush identifies the whole brush.
 */
static detail_t FindBrushListDetail(
    const decomp_brush_t &geometry, const aabb3d &bounds, const detail_info_t &detail)
{
    // A leaf can extend from a detail wall into structural brushes. Only
    // the brush right in front of a covered face must be the wall.
    constexpr double minArea = 1.0;
    for (const auto &solid : detail.solids) {
        for (const auto &face : solid.covered) {
            if (bounds.disjoint(face.bounds())) {
                continue;
            }
            auto overlap = std::make_optional(face.clone());
            for (const auto &side : geometry.sides) {
                overlap = overlap->clip_back(side.plane, DIST_EPSILON);
                if (!overlap) {
                    break;
                }
            }
            if (overlap && overlap->area() >= minArea && !IsSliver(*overlap, coveredOffset * 2)) {
                return solid.detail;
            }
        }
    }

    // The other kinds have their own leaves. Ignore slivers from rounding.
    constexpr double minVolumeFraction = 0.01;
    double volume = 0;
    const auto middle = bounds.centroid();
    for (const auto &side : geometry.sides) {
        volume -= side.winding.area() * side.plane.distance_to(middle) / 3;
    }
    for (const auto &solid : detail.solids) {
        if (solid.detail.classname != DETAIL_WALL && solid.volume >= volume * minVolumeFraction &&
            std::ranges::all_of(
                geometry.sides, [&](const auto &side) { return side.plane.distance_to(solid.center) < 0; })) {
            return solid.detail;
        }
    }
    return {};
}


/**
 * Finds the leaves that must hold a brush which isn't in the list, because
 * a face was drawn on their boundary. Returns nothing if too much is missing.
 */
static std::optional<std::vector<leaf_decompile_task>> FindBrushListGaps(const mbsp_t *bsp, const dmodelh2_t &model,
    const std::vector<compiled_brush_t> &brushes, const detail_info_t &detail)
{
    if (model.headnode[0] < 0) {
        return std::vector<leaf_decompile_task>{};
    }
    const bool world = &model == &bsp->dmodels.front();
    std::vector<aabb3d> brushBounds;
    for (const auto &brush : brushes) {
        auto &bounds = brushBounds.emplace_back();
        for (const auto &side : brush.sides) {
            bounds += side.winding->bounds();
        }
    }
    const auto covered = [&](const qvec3d &point, int contents) {
        for (size_t i = 0; i < brushes.size(); ++i) {
            const auto &brush = brushes[i];
            if (!brushBounds[i].containsPoint(point) || brush.contents.is_clip()) {
                continue;
            }
            // The contents of brush entities are always stored as solid.
            if (world && bsp->loadversion->game->contents_to_native(brush.contents) != contents) {
                continue;
            }
            if (std::ranges::all_of(brush.sides,
                    [&](const auto &side) { return side.plane.distance_to(point) <= DEFAULT_ON_EPSILON; })) {
                return true;
            }
        }
        return false;
    };

    std::vector<leaf_decompile_task> tasks;
    std::vector<decomp_plane_t> stack;
    const auto &root = bsp->dnodes.at(model.headnode[0]);
    AddMapBoundsToStack(stack, bsp, aabb3d(root.mins, root.maxs));
    DecompileNode(stack, bsp, &root, tasks);
    std::map<int, const leaf_decompile_task *> cells;
    std::set<const bsp2_dnode_t *> nodes;
    for (const auto &task : tasks) {
        cells.emplace(CellNumber(bsp, task), &task);
        for (const auto &plane : task.allPlanes) {
            if (plane.node) {
                nodes.insert(plane.node);
            }
        }
    }

    // Stay close to the face, as sharp wedges are thin. No brush with
    // the same contents can touch the front, or there would be no face.
    constexpr double offset = 0.05;
    std::map<int, const leaf_decompile_task *> missing;
    double totalArea = 0, missingArea = 0;
    for (const auto *node : nodes) {
        const auto &nodeNormal = bsp->dplanes.at(node->planenum).normal;
        for (int i = 0; i < node->numfaces; ++i) {
            const auto *face = BSP_GetFace(bsp, static_cast<int>(node->firstface) + i);
            const auto winding = polylib::winding_t::from_face(bsp, face);
            if (detail.illusionaryFaces.contains(face) || winding.size() < 3 || IsSliver(winding, DEFAULT_ON_EPSILON)) {
                continue;
            }
            const auto normal = Face_Normal(bsp, face);
            const bool front = qv::dot(normal, qvec3d(nodeNormal)) < 0; // the side behind the face
            VisitCells(bsp, node, front, winding, [&](int cell, const mleaf_t *leaf, const polylib::winding_t &part) {
                const double area = part.area();
                const auto it = cells.find(cell);
                if (it == cells.end() || IsSliver(part, 1)) {
                    return; // open space, as behind the inside faces of liquids
                }
                totalArea += area;
                if (!covered(part.center() - normal * offset, leaf->contents)) {
                    missingArea += area;
                    missing.emplace(cell, it->second);
                }
            });
        }
    }
    // The list doesn't belong to this map if most of it needs patching.
    constexpr double maxMissingFraction = 0.25;
    if (missingArea > totalArea * maxMissingFraction) {
        return {};
    }
    std::vector<leaf_decompile_task> result;
    for (const auto &[cell, task] : missing) {
        result.push_back(*task);
        result.back().model = &model;
        if (const auto it = detail.cells.find(cell); it != detail.cells.end()) {
            result.back().detail = it->second;
        }
    }
    return result;
}

static std::vector<compiled_brush_t> DecompileBrushList(const mbsp_t *bsp, const decomp_options &options,
    const bspxbrushes_permodel &source, const std::optional<qvec3d> &brush_offset)
{
    const auto &model = bsp->dmodels.at(source.modelnum);
    const bool world = &model == &bsp->dmodels.front();
    const bool validTree = HasValidTree(bsp, model);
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

    auto detail = FindDetail(bsp, model);
    std::vector<compiled_brush_t> result;
    result.reserve(source.brushes.size());
    // Faces with a texture that doesn't suit the contents of the brush.
    struct mismatch_t
    {
        size_t brush, side;
        candidate_t *candidate;
        double area;
    };
    std::vector<mismatch_t> mismatches;
    for (const auto &src : source.brushes) {
        const bool clip = src.contents == BSPXBRUSHES_CONTENTS_CLIP;
        int contents = src.contents;
        if (!clip && (contents < CONTENTS_SKY || contents > CONTENTS_SOLID)) {
            return {};
        }

        auto geometry = BuildBrushListGeometry(bsp, src);
        if (geometry.sides.size() < 4) {
            return {};
        }
        if (world && validTree && !clip && bsp->loadversion->game->allows_hl_contents) {
            // The list has no contents for currents. Older versions of qbsp made them solid.
            qvec3d center{};
            for (const auto &side : geometry.sides) {
                center += side.winding.center() / static_cast<double>(geometry.sides.size());
            }
            const int actual = BSP_FindLeafAtPoint(bsp, &model, center)->contents;
            if (IsCurrent(bsp, actual)) {
                contents = actual;
            }
        }
        auto &brush = result.emplace_back();
        brush.brush_offset = brush_offset;
        brush.contents = clip ? contentflags_t::make(EWT_INVISCONTENTS_PLAYERCLIP)
                              : bsp->loadversion->game->create_contents_from_native(contents);
        if (contents == CONTENTS_SOLID) {
            brush.detail = FindBrushListDetail(geometry, src.bounds, detail);
        }
        for (auto &side : geometry.sides) {
            auto &out = brush.sides.emplace_back();
            out.plane = side.plane;
            out.winding = std::move(side.winding);
            out.valve = out.plane.normal;
            if (clip) {
                out.texture_name = "clip";
                continue;
            }

            // qbsp merges planes that are almost equal, so a face can be stored with the
            // plane of another brush. Compare points, as a slight tilt changes the distance.
            const auto onSide = [&](const candidate_t &candidate) {
                return std::abs(qv::dot(candidate.plane.normal, out.plane.normal)) > 0.9999 &&
                       !src.bounds.disjoint(candidate.bounds, DEFAULT_ON_EPSILON) &&
                       std::ranges::all_of(candidate.winding, [&](const auto &point) {
                           return std::abs(out.plane.distance_to(point)) <= DEFAULT_ON_EPSILON;
                       });
            };
            const auto overlapArea = [&](const candidate_t &candidate) {
                auto overlap = std::make_optional(candidate.winding.clone());
                for (const auto &other : geometry.sides) {
                    if (&other != &side) {
                        overlap = overlap->clip_back(other.plane, DIST_EPSILON);
                        if (!overlap) {
                            return 0.0;
                        }
                    }
                }
                return overlap->area();
            };
            if (!world || brush.detail.mirrorinside.value_or(false)) {
                // The inside faces only repeat what is on the outside.
                const auto end = faces.upper_bound(1 - out.plane.dist);
                for (auto it = faces.lower_bound(-1 - out.plane.dist); it != end; ++it) {
                    auto &candidate = it->second;
                    if (qv::dot(candidate.plane.normal, out.plane.normal) < 0 && onSide(candidate)) {
                        candidate.covered += overlapArea(candidate);
                    }
                }
            }

            std::map<int, double> areas;
            double bestArea = 0;
            const auto end = faces.upper_bound(out.plane.dist + 1);
            for (auto it = faces.lower_bound(out.plane.dist - 1); it != end; ++it) {
                auto &candidate = it->second;
                if (qv::dot(candidate.plane.normal, out.plane.normal) < 0 || !onSide(candidate)) {
                    continue;
                }
                // A single surface can be subdivided into many BSP faces.
                const double area = overlapArea(candidate);
                if (!area) {
                    continue;
                }
                // Overlapping brushes can share a plane. The wrong kind of texture
                // probably belongs to the other one, so come back to it later.
                const auto name = Face_TextureNameView(bsp, candidate.face);
                const int textureContents = TextureContents(bsp, name);
                if (world && !name.empty() && IsLiquidMismatch(bsp, textureContents, contents)) {
                    mismatches.push_back({result.size() - 1, brush.sides.size() - 1, &candidate, area});
                    continue;
                }
                candidate.covered += area;
                const auto *face = candidate.face;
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

    // Some brushes really do mix solid and liquid textures. If no other brush
    // accounts for a face, then it can only come from one of these.
    std::ranges::stable_sort(mismatches, std::ranges::greater{}, &mismatch_t::area);
    for (const auto &[brush, side, candidate, area] : mismatches) {
        auto &out = result[brush].sides[side];
        const double missing = candidate->winding.area() - candidate->covered;
        if (!validTree || missing < 1 || missing < area * 0.5 || !out.missing_texture) {
            continue;
        }
        // Ignore the inside face of a liquid that touches this brush.
        const auto behind = candidate->winding.center() - candidate->plane.normal * leafOffset;
        const int native = bsp->loadversion->game->contents_to_native(result[brush].contents);
        if (BSP_FindLeafAtPoint(bsp, &model, behind)->contents != native) {
            continue;
        }
        out.texture_name = Face_TextureName(bsp, candidate->face);
        out.valve = Face_Texinfo(bsp, candidate->face)->vecs;
        out.missing_texture = false;
        candidate->covered += area;
    }

    // Fill holes in the list with leaves, so that one mistake doesn't cost us every exact brush.
    std::vector<leaf_decompile_task> extra;
    if (validTree) {
        auto patches = FindBrushListGaps(bsp, model, result, detail);
        if (!patches) {
            return {};
        }
        extra = std::move(*patches);
    }

    // Illusionary detail is absent from BRUSHLIST as well.
    std::ranges::copy(detail.illusionary, std::back_inserter(extra));
    if (!extra.empty()) {
        std::vector<compiled_brush_t> leaves;
        for (auto &task : extra) {
            std::ranges::move(DecompileLeafTask(bsp, options, task, brush_offset), std::back_inserter(leaves));
        }
        const auto &root = bsp->dnodes.at(model.headnode[0]);
        MergeLeafBrushes(leaves, aabb3d(root.mins, root.maxs).grow(DEFAULT_ON_EPSILON));
        std::ranges::move(leaves, std::back_inserter(result));
    }
    return result;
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

struct clip_side_t
{
    qplane3d plane;
    polylib::winding_t winding;
};

// A convex solid. Unlike a list of planes, this can be cut without rebuilding every side.
struct clip_volume_t
{
    std::vector<clip_side_t> sides;
    aabb3d bounds;

    clip_volume_t clone() const
    {
        clip_volume_t copy;
        copy.bounds = bounds;
        copy.sides.reserve(sides.size());
        for (const auto &side : sides) {
            copy.sides.push_back({side.plane, side.winding.clone()});
        }
        return copy;
    }

    // How far the solid reaches in a direction.
    double extent(const qvec3d &normal) const
    {
        double result = -std::numeric_limits<double>::infinity();
        for (const auto &side : sides) {
            for (const auto &point : side.winding) {
                result = std::max(result, qv::dot(normal, point));
            }
        }
        return result;
    }

    qvec3d center() const
    {
        qvec3d sum{};
        for (const auto &side : sides) {
            sum += side.winding.center();
        }
        return sum / static_cast<double>(sides.size());
    }

    // Volume, or zero if this is only a numerical sliver.
    double volume(double minThickness = DEFAULT_ON_EPSILON) const
    {
        const auto middle = center();
        double sum = 0, largest = 0;
        for (const auto &side : sides) {
            const double area = side.winding.area();
            sum -= area * side.plane.distance_to(middle) / 3;
            largest = std::max(largest, area);
        }
        return sum < largest * minThickness ? 0 : sum;
    }
};

static clip_volume_t ClipVolumeFromBox(const aabb3d &box)
{
    clip_volume_t result;
    result.bounds = box;
    const auto planes = aabb_planes(box);
    for (const auto &plane : planes) {
        auto winding = std::make_optional(polylib::winding_t::from_plane(plane, 10e6));
        for (const auto &other : planes) {
            if (&other != &plane) {
                winding = winding->clip_back(other, 0);
            }
        }
        result.sides.push_back({plane, std::move(*winding)});
    }
    return result;
}

constexpr double CLIP_EPSILON = 0.01;

// Keep the part of the solid behind an outward-facing plane.
static std::optional<clip_volume_t> CutVolume(const clip_volume_t &source, const qplane3d &plane)
{
    if (-source.extent(-plane.normal) >= plane.dist - CLIP_EPSILON) {
        return {};
    }
    if (source.extent(plane.normal) <= plane.dist + CLIP_EPSILON) {
        return source.clone();
    }

    clip_volume_t result;
    auto cap = std::make_optional(polylib::winding_t::from_plane(plane, 10e6));
    for (const auto &side : source.sides) {
        if (cap) {
            cap = cap->clip_back(side.plane, 0);
        }
        if (auto winding = side.winding.clone().clip_back(plane, CLIP_EPSILON)) {
            if (winding->size() >= 3) {
                result.sides.push_back({side.plane, std::move(*winding)});
            }
        }
    }
    if (cap && cap->size() >= 3) {
        result.sides.push_back({plane, std::move(*cap)});
    }
    if (result.sides.size() < 4) {
        return {};
    }
    for (const auto &side : result.sides) {
        result.bounds += side.winding.bounds();
    }
    return result;
}

// How far qbsp moves a plane when it expands a brush for this hull.
static double HullExtent(const aabb3d &hull, const qvec3d &normal)
{
    double result = 0;
    for (int i = 0; i < 3; ++i) {
        result += normal[i] * (normal[i] > 0 ? hull.maxs()[i] : hull.mins()[i]);
    }
    return result;
}

// Expand a brush like qbsp does, including the bevels along sloped edges.
static std::optional<clip_volume_t> ExpandVolume(const clip_volume_t &brush, const aabb3d &hull)
{
    std::vector<qvec3d> normals;
    const auto add = [&](qvec3d normal) {
        for (int sign : {-1, 1}) {
            const auto facing = normal * sign;
            if (std::ranges::none_of(
                    normals, [&](const auto &other) { return qv::epsilonEqual(other, facing, ANGLEEPSILON); })) {
                normals.push_back(facing);
            }
        }
    };
    std::optional<clip_volume_t> result = ClipVolumeFromBox(ExpandForHull(brush.bounds, hull));
    for (int i = 0; i < 3; ++i) {
        qvec3d axis{};
        axis[i] = 1;
        add(axis);
    }
    const size_t axial = normals.size();
    for (const auto &side : brush.sides) {
        if (std::ranges::none_of(normals,
                [&](const auto &other) { return qv::epsilonEqual(other, side.plane.normal, ANGLEEPSILON); })) {
            normals.push_back(side.plane.normal);
        }
    }
    if (normals.size() == axial) {
        return result; // a box has no bevels
    }
    for (const auto &side : brush.sides) {
        for (size_t i = 0; i < side.winding.size(); ++i) {
            const auto edge = qv::normalize(side.winding[(i + 1) % side.winding.size()] - side.winding[i]);
            for (int j = 0; j < 3; ++j) {
                qvec3d axis{};
                axis[j] = 1;
                auto normal = qv::cross(axis, edge);
                if (qv::normalizeInPlace(normal) > ANGLEEPSILON) {
                    add(normal);
                }
            }
        }
    }
    for (size_t i = axial; i < normals.size() && result; ++i) {
        result = CutVolume(*result, {normals[i], brush.extent(normals[i]) + HullExtent(hull, normals[i])});
    }
    return result;
}

// Visit the leaves of a clipping hull that a solid touches. The
// path has every plane passed on the way, facing out of the leaf.
template<typename Visitor>
static bool VisitClipLeaves(const mbsp_t *bsp, int node, const clip_volume_t &volume, std::vector<qplane3d> &path,
    Visitor &&visit, size_t depth = 0)
{
    if (node < 0) {
        return visit(node, volume, path);
    }
    if (static_cast<size_t>(node) >= bsp->dclipnodes.size() || depth > bsp->dclipnodes.size()) {
        return false;
    }
    const auto &split = bsp->dclipnodes[node];
    if (static_cast<size_t>(split.planenum) >= bsp->dplanes.size()) {
        return false;
    }
    qplane3d plane(bsp->dplanes[split.planenum]);
    const double length = qv::normalizeInPlace(plane.normal);
    if (!std::isfinite(length) || !length || !std::isfinite(plane.dist)) {
        return false;
    }
    plane.dist /= length;
    for (int i : {0, 1}) {
        const auto outward = i ? plane : -plane;
        if (const auto part = CutVolume(volume, outward)) {
            path.push_back(outward);
            const bool proceed = VisitClipLeaves(bsp, split.children[i], *part, path, visit, depth + 1);
            path.pop_back();
            if (!proceed) {
                return false;
            }
        }
    }
    return true;
}

// Collision that the other brushes don't account for.
struct clip_fragment_t
{
    size_t hull;
    clip_volume_t volume;
    std::vector<qplane3d> path;
};

struct clip_brush_t
{
    clip_volume_t volume;
    std::vector<const clip_fragment_t *> fragments;
};

/**
 * Recovers the brushes that exist only in the clipping hulls.
 *
 * The hulls contain every solid brush, expanded by a known amount that depends
 * only on the direction of each plane. So a plane of the original brush can be
 * found by moving a plane from the hull back by that amount. The planes of a
 * clip brush are the ones that separate it from the open leaves around it, and
 * it has to stay out of the open leaves of every hull.
 */
class clip_recovery_t
{
    const mbsp_t *bsp;
    const dmodelh2_t &model;
    aabb3d bounds;
    std::span<const aabb3d> hulls;

    // Give up on collision that is too complex, and ignore pieces thinner than this.
    static constexpr size_t maxFragments = 512;
    static constexpr size_t maxCuts = 64;
    static constexpr double minThickness = 0.5;

    // Remove the part covered by an expanded brush. The rest is convex pieces.
    static void subtract(std::vector<clip_volume_t> &parts, const clip_volume_t &brush)
    {
        std::vector<clip_volume_t> result;
        for (auto &part : parts) {
            if (part.bounds.disjoint_or_touching(brush.bounds)) {
                result.push_back(std::move(part));
                continue;
            }
            std::vector<clip_volume_t> outside;
            std::optional<clip_volume_t> inside = part.clone();
            for (const auto &side : brush.sides) {
                if (auto piece = CutVolume(*inside, -side.plane); piece && piece->volume() > 0) {
                    outside.push_back(std::move(*piece));
                }
                inside = CutVolume(*inside, side.plane);
                if (!inside) {
                    break;
                }
            }
            if (!inside || !(inside->volume() > 0)) {
                result.push_back(std::move(part)); // only the bounds overlap
            } else {
                std::ranges::move(outside, std::back_inserter(result));
            }
        }
        parts = std::move(result);
    }

    bool covers(const clip_volume_t &brush, const clip_fragment_t &fragment) const
    {
        const auto expanded = ExpandVolume(brush, hulls[fragment.hull]);
        return expanded && std::ranges::all_of(expanded->sides, [&](const auto &side) {
            return fragment.volume.extent(side.plane.normal) <= side.plane.dist + DEFAULT_ON_EPSILON;
        });
    }

    // The brush can only reach this far and still be responsible for the fragment.
    aabb3d reach(const std::vector<const clip_fragment_t *> &fragments) const
    {
        aabb3d result;
        for (const auto *fragment : fragments) {
            result += BrushFootprint(fragment->volume.bounds, hulls[fragment->hull]);
        }
        return result.intersectWith(bounds).bbox;
    }

    struct obstacle_t
    {
        clip_volume_t volume;
        std::vector<qplane3d> path;
    };

    // Find an open leaf that a brush would block. Take the
    // largest, as its planes are the most likely to be real sides.
    std::optional<obstacle_t> findObstacle(const clip_volume_t &brush, size_t hull, bool &valid) const
    {
        std::optional<obstacle_t> result;
        const auto expanded = ExpandVolume(brush, hulls[hull]);
        if (!expanded) {
            valid = false;
            return result;
        }
        double largest = 0;
        std::vector<qplane3d> path;
        valid = VisitClipLeaves(
            bsp, model.headnode[hull], *expanded, path, [&](int contents, const auto &volume, const auto &planes) {
                const double size = contents == CONTENTS_SOLID ? 0 : volume.volume();
                if (size > largest) {
                    largest = size;
                    result = obstacle_t{volume.clone(), planes};
                }
                return true;
            });
        return result;
    }

    // Start with everything in reach, and cut it back until it blocks nothing in any hull.
    std::optional<clip_volume_t> carve(const std::vector<const clip_fragment_t *> &fragments) const
    {
        const auto start = reach(fragments);
        if (!start.valid() || !UsableClipBox(start)) {
            return {};
        }
        std::optional<clip_volume_t> brush = ClipVolumeFromBox(start);
        size_t cuts = 0;
        for (size_t checked = 0, hull = 1; checked + 1 < hulls.size();) {
            bool valid = false;
            const auto obstacle = findObstacle(*brush, hull, valid);
            if (!valid) {
                return {};
            }
            if (!obstacle) {
                ++checked;
                hull = hull + 1 < hulls.size() ? hull + 1 : 1;
                continue;
            }
            checked = 0;
            if (++cuts > maxCuts) {
                return {};
            }

            // Any plane with the obstacle on one side and the fragments on the
            // other could be a side of the brush. Keep as much as possible.
            std::optional<clip_volume_t> best;
            double largest = 0;
            const auto consider = [&](const qplane3d &plane) {
                const qplane3d side(plane.normal, plane.dist - HullExtent(hulls[hull], plane.normal));
                double lost = 0;
                for (const auto *fragment : fragments) {
                    lost = std::max(lost, fragment->volume.extent(plane.normal) - side.dist -
                                              HullExtent(hulls[fragment->hull], plane.normal));
                }
                if (lost > DEFAULT_ON_EPSILON) {
                    return;
                }
                auto part = CutVolume(*brush, side);
                if (const double size = part ? part->volume() : 0; size > largest) {
                    best = std::move(part);
                    largest = size;
                }
            };
            for (const auto &plane : obstacle->path) {
                consider(-plane);
            }
            for (const auto *fragment : fragments) {
                if (fragment->hull != hull) {
                    continue;
                }
                for (const auto &plane : fragment->path) {
                    if (-obstacle->volume.extent(-plane.normal) >= plane.dist - DEFAULT_ON_EPSILON) {
                        consider(plane);
                    }
                }
            }
            if (!best) {
                return {};
            }
            brush = std::move(best);
        }
        for (const auto *fragment : fragments) {
            if (!covers(*brush, *fragment)) {
                return {};
            }
        }
        return brush;
    }

    // The search leaves sides that touch nothing as far out as they could be. Bring in the
    // ones buried in other brushes, preferably to the surface where they became hidden.
    void trim(clip_brush_t &brush, const std::vector<clip_volume_t> &solids) const
    {
        const auto loose = reach(brush.fragments);
        for (const auto &plane : aabb_planes(loose)) {
            const double current = brush.volume.extent(plane.normal);
            if (current < plane.dist - DEFAULT_ON_EPSILON) {
                continue; // found an actual side in this direction
            }
            double needed = -std::numeric_limits<double>::infinity();
            for (const auto *fragment : brush.fragments) {
                needed = std::max(needed,
                    fragment->volume.extent(plane.normal) - HullExtent(hulls[fragment->hull], plane.normal));
            }
            // Prefer the nearest surface that hides this whole end of the
            // brush. If there is only trim that hides part of it, look past that.
            const auto &extents = brush.volume.bounds;
            std::vector<double> covering, partial;
            for (const auto &solid : solids) {
                if (solid.bounds.disjoint(extents)) {
                    continue;
                }
                for (const auto &side : solid.sides) {
                    if (!qv::epsilonEqual(side.plane.normal, -plane.normal, NORMAL_EPSILON) ||
                        -side.plane.dist < needed - CLIP_EPSILON) {
                        continue;
                    }
                    const auto surface = side.winding.bounds();
                    bool contains = true, overlaps = true;
                    for (int i = 0; i < 3; ++i) {
                        if (!plane.normal[i]) {
                            contains &= surface.mins()[i] <= extents.mins()[i] + DEFAULT_ON_EPSILON &&
                                        surface.maxs()[i] >= extents.maxs()[i] - DEFAULT_ON_EPSILON;
                            overlaps &= surface.mins()[i] < extents.maxs()[i] - DEFAULT_ON_EPSILON &&
                                        surface.maxs()[i] > extents.mins()[i] + DEFAULT_ON_EPSILON;
                        }
                    }
                    if (overlaps) {
                        (contains ? covering : partial).push_back(-side.plane.dist);
                    }
                }
            }
            std::ranges::sort(covering);
            std::ranges::sort(partial, std::ranges::greater{});
            auto choices = std::move(covering);
            choices.insert(choices.end(), partial.begin(), partial.end());
            choices.push_back(std::ceil(needed - CLIP_EPSILON));
            for (double dist : choices) {
                if (std::abs(dist - current) <= CLIP_EPSILON) {
                    break; // already there
                }
                if (dist > current) {
                    continue;
                }
                auto part = CutVolume(brush.volume, {plane.normal, dist});
                if (part && part->volume(1) > 0 && std::ranges::all_of(brush.fragments, [&](const auto *fragment) {
                        return covers(*part, *fragment);
                    })) {
                    brush.volume = std::move(*part);
                    break;
                }
            }
        }
    }

    // Undo the rounding of the planes in the hulls if the corners were on the grid.
    static void snap(clip_volume_t &brush)
    {
        const auto snapped = [](const qvec3d &point) {
            return qvec3d(std::round(point[0]), std::round(point[1]), std::round(point[2]));
        };
        for (const auto &side : brush.sides) {
            for (const auto &point : side.winding) {
                if (!qv::epsilonEqual(point, snapped(point), 0.02)) {
                    return;
                }
            }
        }
        for (auto &side : brush.sides) {
            for (auto &point : side.winding) {
                point = snapped(point);
            }
            const auto plane = WindingToThreePoints(side.winding, side.plane).plane();
            if (std::isfinite(plane.dist) && qv::dot(plane.normal, side.plane.normal) > 0.9999) {
                side.plane = plane;
            }
        }
    }

public:
    clip_recovery_t(const mbsp_t *bsp, const dmodelh2_t &model, const aabb3d &bounds)
        : bsp(bsp),
          model(model),
          bounds(bounds),
          hulls(bsp->loadversion->game->get_hull_sizes())
    {
    }

    // Returns nothing if the hulls are malformed or too complex to explain.
    std::vector<clip_volume_t> recover(const std::vector<compiled_brush_t> &brushes) const
    {
        std::vector<clip_volume_t> solids;
        for (const auto &brush : brushes) {
            const int contents = bsp->loadversion->game->contents_to_native(brush.contents);
            if (contents != CONTENTS_SOLID && contents != CONTENTS_SKY) {
                continue;
            }
            auto &solid = solids.emplace_back();
            for (const auto &side : brush.sides) {
                solid.sides.push_back({side.plane, side.winding->clone()});
                solid.bounds += side.winding->bounds();
            }
        }

        std::vector<clip_fragment_t> fragments;
        for (size_t hull = 1; hull < hulls.size(); ++hull) {
            std::vector<std::optional<clip_volume_t>> expanded(solids.size());
            tbb::parallel_for(static_cast<size_t>(0), solids.size(),
                [&](size_t i) { expanded[i] = ExpandVolume(solids[i], hulls[hull]); });

            std::vector<clip_fragment_t> leaves;
            std::vector<qplane3d> path;
            const bool valid = VisitClipLeaves(bsp, model.headnode[hull],
                ClipVolumeFromBox(ExpandForHull(bounds, hulls[hull])), path,
                [&](int contents, const auto &volume, const auto &planes) {
                    if (contents == CONTENTS_SOLID) {
                        leaves.push_back({hull, volume.clone(), planes});
                    }
                    return true;
                });
            if (!valid) {
                return {};
            }

            std::vector<std::vector<clip_volume_t>> remaining(leaves.size());
            tbb::parallel_for(static_cast<size_t>(0), leaves.size(), [&](size_t i) {
                auto &parts = remaining[i];
                parts.push_back(leaves[i].volume.clone());
                for (const auto &solid : expanded) {
                    if (solid && !solid->bounds.disjoint_or_touching(leaves[i].volume.bounds)) {
                        subtract(parts, *solid);
                        if (parts.empty()) {
                            break;
                        }
                        if (parts.size() > maxFragments) {
                            parts.clear();
                            break;
                        }
                    }
                }
            });
            for (size_t i = 0; i < leaves.size(); ++i) {
                for (auto &part : remaining[i]) {
                    if (part.volume(minThickness) > 0) {
                        fragments.push_back({hull, std::move(part), leaves[i].path});
                    }
                }
            }
        }

        // Explain the largest fragments first, as they have the most useful planes.
        std::vector<const clip_fragment_t *> pending;
        for (const auto &fragment : fragments) {
            pending.push_back(&fragment);
        }
        std::ranges::stable_sort(
            pending, std::ranges::greater{}, [](const auto *fragment) { return fragment->volume.volume(); });

        std::vector<clip_volume_t> result;
        while (!pending.empty()) {
            const auto *seed = pending.front();
            pending.erase(pending.begin());
            auto volume = carve({seed});
            if (!volume) {
                continue;
            }
            clip_brush_t brush{std::move(*volume), {seed}};
            // Other brushes, and the BSP itself, divide a clip brush into many
            // fragments. Add the neighbors which one brush can explain as well.
            bool changed;
            do {
                changed = false;
                std::erase_if(pending, [&](const auto *fragment) {
                    if (covers(brush.volume, *fragment)) {
                        brush.fragments.push_back(fragment);
                        return changed = true;
                    }
                    const auto expanded = ExpandForHull(brush.volume.bounds, hulls[fragment->hull]);
                    if (expanded.disjoint(fragment->volume.bounds, DEFAULT_ON_EPSILON)) {
                        return false;
                    }
                    auto group = brush.fragments;
                    group.push_back(fragment);
                    auto joined = carve(group);
                    if (!joined) {
                        return false;
                    }
                    brush.volume = std::move(*joined);
                    brush.fragments = std::move(group);
                    return changed = true;
                });
            } while (changed);
            trim(brush, solids);
            snap(brush.volume);
            result.push_back(std::move(brush.volume));
        }
        return result;
    }
};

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

static std::vector<clip_volume_t> RecoverClipBrushes(const mbsp_t *bsp, const dmodelh2_t &model,
    const aabb3d &bounds, const aabb3d &drawBounds, const std::vector<compiled_brush_t> &brushes)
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
        std::vector<clip_volume_t> result;
        result.push_back(ClipVolumeFromBox(bounds));
        return result;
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

    // Without any open space, there is nothing to tell a clip brush from a sealed void.
    for (size_t h = 1; h < hulls.size() && world; ++h) {
        bool hasAir = false;
        const bool valid = VisitHullRegions(bsp, bsp->dclipnodes, model.headnode[h], ExpandForHull(bounds, hulls[h]),
            [&](int contents, const aabb3d &) {
                hasAir |= contents != CONTENTS_SOLID;
                return true;
            });
        if (!valid || !hasAir) {
            return {};
        }
    }
    return clip_recovery_t(bsp, model, bounds).recover(brushes);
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
        if (reconstruct) {
            // Label solid leaves in place, then add the leaves which look empty.
            auto detail = FindDetail(bsp, model);
            for (auto &task : tasks) {
                if (const auto it = detail.cells.find(CellNumber(bsp, task)); it != detail.cells.end()) {
                    task.detail = it->second;
                }
            }
            std::ranges::move(detail.illusionary, std::back_inserter(tasks));
        }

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
        for (auto &volume : RecoverClipBrushes(bsp, model, bounds, drawBounds, leaves)) {
            auto &brush = leaves.emplace_back();
            brush.contents = contentflags_t::make(EWT_INVISCONTENTS_PLAYERCLIP);
            brush.brush_offset = brush_offset;
            for (auto &[plane, winding] : volume.sides) {
                auto &side = brush.sides.emplace_back();
                side.plane = plane;
                side.winding = std::move(winding);
                side.texture_name = "clip";
                side.valve = plane.normal;
            }
        }
    }
    groups.push_back(std::move(leaves));
    return groups;
}

// Quake II stores the final contents of each brush, but some of them can't be written
// to the map file. Arrange the brushes so that qbsp comes to the same result.
class q2_contents_recovery_t
{
    const mbsp_t *bsp;
    std::map<const dbrush_t *, detail_t> details;

    static constexpr int translucentSurface = Q2_SURF_TRANS33 | Q2_SURF_TRANS66 | Q2_SURF_ALPHATEST;

    std::vector<const dbrush_t *> brushesAt(const mleaf_t *leaf, const qvec3d &point) const
    {
        std::vector<const dbrush_t *> result;
        for (size_t i = 0; i < leaf->numleafbrushes; ++i) {
            const auto &brush = bsp->dbrushes.at(bsp->dleafbrushes.at(leaf->firstleafbrush + i));
            bool inside = true;
            for (int j = 0; j < brush.numsides && inside; ++j) {
                const auto &side = bsp->dbrushsides.at(brush.firstside + j);
                inside = qplane3d(bsp->dplanes.at(side.planenum)).distance_to(point) < 0;
            }
            if (inside) {
                result.push_back(&brush);
            }
        }
        return result;
    }

    // Whether the side of the brush at this point is drawn with this texture.
    bool ownsFace(const dbrush_t &brush, const qvec3d &normal, const qvec3d &point, const mtexinfo_t &texinfo) const
    {
        for (int i = 0; i < brush.numsides; ++i) {
            const auto &side = bsp->dbrushsides.at(brush.firstside + i);
            const qplane3d plane(bsp->dplanes.at(side.planenum));
            const auto *other = BSP_GetTexinfo(bsp, side.texinfo);
            if (other && other->texturename == texinfo.texturename && qv::dot(plane.normal, normal) > 0.999 &&
                std::abs(plane.distance_to(point)) <= DEFAULT_ON_EPSILON) {
                return true;
            }
        }
        return false;
    }

    // Look at what is on each side of a face to see why it was drawn.
    void inspectFace(const mface_t *face, std::map<const dbrush_t *, std::array<bool, 2>> &mirrors)
    {
        const auto *texinfo = Face_Texinfo(bsp, face);
        const auto winding = polylib::winding_t::from_face(bsp, face);
        if (!texinfo || winding.size() < 3 || winding.area() < 1) {
            return;
        }
        const auto &model = bsp->dmodels.front();
        const auto normal = Face_Normal(bsp, face);
        const auto center = winding.center();
        constexpr double offset = 0.25;
        for (const auto &corner : winding) {
            const auto point = center + (corner - center) * 0.5;
            const auto front = point + normal * offset, back = point - normal * offset;
            const auto *frontLeaf = BSP_FindLeafAtPoint(bsp, &model, front);
            const auto *backLeaf = BSP_FindLeafAtPoint(bsp, &model, back);
            const int frontContents = frontLeaf->contents & Q2_ALL_VISIBLE_CONTENTS;
            const int backContents = backLeaf->contents & Q2_ALL_VISIBLE_CONTENTS;

            if (frontContents & Q2_CONTENTS_SOLID) {
                // Only func_detail_wall leaves the faces that it covers.
                const auto brushes = brushesAt(frontLeaf, front);
                if (std::ranges::all_of(brushes, [](const auto *brush) {
                        return !(brush->contents & Q2_CONTENTS_SOLID) || (brush->contents & Q2_CONTENTS_DETAIL);
                    })) {
                    for (const auto *brush : brushes) {
                        if (brush->contents & Q2_CONTENTS_SOLID) {
                            details[brush].classname = DETAIL_WALL;
                        }
                    }
                }
                continue;
            }

            // The lowest bit that differs decides which brush the face belongs to.
            const int change = frontContents ^ backContents;
            const int strongest = change & -change;
            if (!change) {
                // qbsp would remove a face between equal contents.
                for (const auto *brush : brushesAt(backLeaf, back)) {
                    if (ownsFace(*brush, normal, point, *texinfo)) {
                        details[brush].noclipfaces = true;
                    }
                }
            } else if (strongest & frontContents) {
                for (const auto *brush : brushesAt(frontLeaf, front)) {
                    if ((brush->contents & strongest) && ownsFace(*brush, -normal, point, *texinfo)) {
                        mirrors[brush][1] = true;
                    }
                }
            } else if (!BSP_FindFaceAtPoint(bsp, &model, point, -normal)) {
                for (const auto *brush : brushesAt(backLeaf, back)) {
                    if ((brush->contents & strongest) && ownsFace(*brush, normal, point, *texinfo)) {
                        mirrors[brush][0] = true;
                    }
                }
            }
        }
    }

public:
    q2_contents_recovery_t(const mbsp_t *bsp, bool world)
        : bsp(bsp)
    {
        if (!world || !HasValidTree(bsp, bsp->dmodels.front())) {
            return; // a brush entity still has its keys
        }
        const auto &model = bsp->dmodels.front();
        std::map<const dbrush_t *, std::array<bool, 2>> mirrors; // {only the outside was drawn, inside was drawn}
        for (int i = 0; i < model.numfaces; ++i) {
            inspectFace(BSP_GetFace(bsp, model.firstface + i), mirrors);
        }
        for (const auto &[brush, seen] : mirrors) {
            const int visible = brush->contents & Q2_ALL_VISIBLE_CONTENTS;
            const bool usual = !((visible & -visible) & (Q2_CONTENTS_SOLID | Q2_CONTENTS_WINDOW | Q2_CONTENTS_AUX));
            if (seen[1] != usual && !(visible & Q2_CONTENTS_SOLID)) {
                details[brush].mirrorinside = seen[1];
            }
        }
    }

    void apply(compiled_brush_t &brush, bool world) const
    {
        if (!brush.source || brush.sides.empty()) {
            return;
        }
        const int contents = brush.source->contents;
        if (const auto it = details.find(brush.source); it != details.end()) {
            brush.detail = it->second;
        }
        if (world && (contents & Q2_CONTENTS_MIST) && !(contents & Q2_CONTENTS_DETAIL)) {
            // Otherwise, mist is always detail.
            brush.detail.classname = ILLUSIONARY_VISBLOCKER;
            brush.detail.mirrorinside.reset();
        }

        // Only the compiler can set TRANSLUCENT. It looks at the first side that has contents.
        const auto promote = [&](auto &&predicate) {
            const auto it = std::ranges::find_if(brush.sides, [&](const auto &side) {
                return !(side.flags.native_q2 & (Q2_SURF_HINT | Q2_SURF_SKIP)) && predicate(side.flags.native_q2);
            });
            if (it == brush.sides.end()) {
                return false;
            }
            std::rotate(brush.sides.begin(), it, std::next(it));
            return true;
        };
        if (!(contents & Q2_ALL_VISIBLE_CONTENTS)) {
            // no faces to be translucent
        } else if (!(contents & Q2_CONTENTS_TRANSLUCENT)) {
            promote([](int flags) { return !(flags & translucentSurface); });
        } else if (!promote([](int flags) { return (flags & translucentSurface) != 0; })) {
            if (promote([](int flags) { return (flags & Q2_SURF_NODRAW) != 0; })) {
                // The BSP doesn't keep the other flags of an invisible side.
                auto &flags = brush.sides.front().flags.native_q2;
                flags = static_cast<q2_surf_flags_t>(flags | Q2_SURF_TRANS33);
            } else if (world && (contents & Q2_CONTENTS_WINDOW)) {
                // qbsp only applies this to solid brushes.
                brush.detail.classname = DETAIL_FENCE;
                brush.contents = bsp->loadversion->game->create_contents_from_native(
                    (contents & ~(Q2_CONTENTS_WINDOW | Q2_CONTENTS_DETAIL | Q2_CONTENTS_TRANSLUCENT)) |
                    Q2_CONTENTS_SOLID);
            }
        }
        if (brush.detail.classname.empty() && (brush.detail.mirrorinside || brush.detail.noclipfaces)) {
            brush.detail.classname = GROUP;
        }
    }
};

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
                auto brushes = DecompileBrushList(bsp, options, entry, brush_offset);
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
            if (!options.geometryOnly) {
                const q2_contents_recovery_t recovery(bsp, modelNum == 0);
                for (auto &brushes : compiledBrushes) {
                    for (auto &brush : brushes) {
                        recovery.apply(brush, modelNum == 0);
                    }
                }
            }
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
            if (brush.detail.classname == DETAIL_ILLUSIONARY || brush.detail.classname == ILLUSIONARY_VISBLOCKER) {
                // Nothing hides these sides, except where they touch
                // another brush. Guessing would draw faces that weren't there.
                continue;
            }
            const int native = bsp->loadversion->game->contents_to_native(brush.contents);
            // Illusionary brushes have solid textures, whatever the leaf contains.
            const bool checkContents = modelNum == 0 && bsp->loadversion->game->id != GAME_QUAKE_II &&
                                       !brush.contents.is_clip() && native != CONTENTS_EMPTY &&
                                       (!brush.detail || native == CONTENTS_SOLID);
            const auto suitsContents = [&](const compiled_brush_side_t &other) {
                return !checkContents || !IsLiquidMismatch(bsp, TextureContents(bsp, other.texture_name), native);
            };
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
                    if (!suitsContents(side2)) {
                        continue; // would change the brush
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
            if (checkContents) {
                // qbsp takes the contents of the first side, if a brush has several kinds of texture.
                const auto first = std::ranges::find_if(brush.sides,
                    [&](const auto &other) { return TextureContents(bsp, other.texture_name) == native; });
                if (first != brush.sides.end()) {
                    std::rotate(brush.sides.begin(), first, std::next(first));
                } else if (!suitsContents(brush.sides.front())) {
                    brush.sides.front().texture_name = DefaultTextureForContents(bsp, brush.contents);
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

    std::set<detail_t> details;
    for (auto &brushlist : compiledBrushes) {
        for (auto &brush : brushlist) {
            if (brush.detail) {
                details.insert(brush.detail);
            } else {
                brush.write(bsp, file);
            }
        }
    }

    ewt::print(file, "}}\n");

    // qbsp returns these brushes to the world, so they need entities of their own.
    for (const auto &detail : details) {
        ewt::print(file, "{{\n\"classname\" \"{}\"\n", detail.classname);
        if (detail.mirrorinside) {
            ewt::print(file, "\"_mirrorinside\" \"{}\"\n", *detail.mirrorinside ? 1 : 0);
        }
        if (detail.noclipfaces) {
            ewt::print(file, "\"_noclipfaces\" \"1\"\n");
        }
        for (auto &brushlist : compiledBrushes) {
            for (auto &brush : brushlist) {
                if (brush.detail == detail) {
                    brush.write(bsp, file);
                }
            }
        }
        ewt::print(file, "}}\n");
    }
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
