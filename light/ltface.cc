/*  Copyright (C) 1996-1997  Id Software, Inc.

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

#include <light/ltface.hh>

#include <light/light.hh>
#include <light/trace_embree.hh>
#include <light/trace_metal.hh>
#include <light/phong.hh>
#include <light/surflight.hh> //mxd
#include <light/entities.hh>
#include <light/lightgrid.hh>
#include <light/trace.hh>
#include <light/write.hh> // for facesup_t

#include <common/imglib.hh>
#include <common/log.hh>
#include <common/bsputils.hh>
#include <common/qvec.hh>
#include <common/ostream.hh>
#include <common/bspxfile.hh>
#include <common/parallel.hh>

#include <atomic>
#include <cassert>
#include <cmath>
#include <algorithm>
#include <fstream>

#if 0
std::atomic<uint32_t> total_light_rays, total_light_ray_hits, total_samplepoints;
std::atomic<uint32_t> total_bounce_rays, total_bounce_ray_hits;
std::atomic<uint32_t> total_surflight_rays, total_surflight_ray_hits; // mxd
#endif

thread_local static raystream_occlusion_t occlusion_stream;
thread_local static raystream_intersection_t intersection_stream;

/* Debug helper - move elsewhere? */
void PrintFaceInfo(const mface_t *face, const mbsp_t *bsp)
{
    const mtexinfo_t *tex = &bsp->texinfo[face->texinfo];
    const char *texname = Face_TextureName(bsp, face);

    logging::print("face {}, texture {}, {} edges; vectors:\n"
                   "{}\n",
        Face_GetNum(bsp, face), texname, face->numedges, tex->vecs);

    for (int i = 0; i < face->numedges; i++) {
        int edge = bsp->dsurfedges[face->firstedge + i];
        int vert = Face_VertexAtIndex(bsp, face, i);
        const qvec3f &point = GetSurfaceVertexPoint(bsp, face, i);
        const qvec3f norm = GetSurfaceVertexNormal(bsp, face, i).normal;
        logging::print("{} {:3} ({:3.3}, {:3.3}, {:3.3}) :: normal ({:3.3}, {:3.3}, {:3.3}) :: edge {}\n",
            i ? "          " : "    verts ", vert, point[0], point[1], point[2], norm[0], norm[1], norm[2], edge);
    }
}

class position_t
{
public:
    bool m_unoccluded;
    const mface_t *m_actualFace;
    qvec3f m_position;
    qvec3f m_interpolatedNormal;

    position_t(qvec3f position)
        : m_unoccluded(false),
          m_actualFace(nullptr),
          m_position(position),
          m_interpolatedNormal({})
    {
    }

    position_t(const mface_t *actualFace, const qvec3f &position, const qvec3f &interpolatedNormal)
        : m_unoccluded(true),
          m_actualFace(actualFace),
          m_position(position),
          m_interpolatedNormal(interpolatedNormal) { };
};

static constexpr float sampleOffPlaneDist = 1.0f;

/*

 Why this is so complicated:

 - vanilla tools just did a trace from the face centroid to the desired location of the sample point.
   This doesn't work because we want to allow pillars blocking parts of the face. (func_detail_wall).

 - must avoid solutions that leak light through walls (e.g. having an interior wall
   pick up light from outside), and avoid light leaks e.g. in V-shaped sconces
   that have a light inside the "V".

 - it's critical to allow sample points to extend onto neighbouring faces,
   both for phong shading to look good, as well as general light quality

 */
static position_t PositionSamplePointOnFace(
    const mbsp_t *bsp, const mface_t *face, const bool phongShaded, const qvec3f &point, const qvec3f &modelOffset);

std::vector<const mface_t *> NeighbouringFaces_old(const mbsp_t *bsp, const mface_t *face)
{
    std::vector<const mface_t *> result;
    for (int i = 0; i < face->numedges; i++) {
        const mface_t *smoothed = Face_EdgeIndexSmoothed(bsp, face, i);
        if (smoothed != nullptr && smoothed != face) {
            result.push_back(smoothed);
        }
    }
    return result;
}

position_t CalcPointNormal(const mbsp_t *bsp, const mface_t *face, const qvec3f &origPoint, bool phongShaded,
    const faceextents_t &faceextents, int recursiondepth, const qvec3f &modelOffset)
{
    const auto &facecache = FaceCacheForFNum(Face_GetNum(bsp, face));
    const qvec4f &surfplane = facecache.plane();
    const auto &points = facecache.points();
    const auto &edgeplanes = facecache.edgePlanes();
    // const auto &neighbours = facecache.neighbours();

    // check for degenerate face
    if (points.empty() || edgeplanes.empty())
        return position_t(origPoint);

    // project `point` onto the surface plane, then lift it off again
    const qvec3f point = ProjectPointOntoPlane(surfplane, origPoint) + (qvec3f(surfplane) * sampleOffPlaneDist);

    // check if in face..
    if (EdgePlanes_PointInside(edgeplanes, point)) {
        return PositionSamplePointOnFace(bsp, face, phongShaded, point, modelOffset);
    }

#if 0
    // fixme: handle "not possible to compute"
    const qvec3f centroid = Face_Centroid(bsp, face);

    for (const neighbour_t &n : neighbours) {
        /*
         
         check if in XXX area:
         
   "in1"     "in2"
        \XXXX|
         \XXX|
          |--|----|
          |\ |    |
          |  *    |  * = centroid
          |------/
         
         */
        
        const qvec3f in1_normal = qv::cross(qv::normalize(n.p0 - centroid), facecache.normal());
        const qvec3f in2_normal = qv::cross(facecache.normal(), qv::normalize(n.p1 - centroid));
        const qvec4f in1 = MakePlane(in1_normal, n.p0);
        const qvec4f in2 = MakePlane(in2_normal, n.p1);
        
        const float in1_dist = DistAbovePlane(in1, point);
        const float in2_dist = DistAbovePlane(in2, point);
        if (in1_dist >= 0 && in2_dist >= 0) {
            const auto &n_facecache = FaceCacheForFNum(Face_GetNum(bsp, n.face));
            const qvec4f &n_surfplane = n_facecache.plane();
            const auto &n_edgeplanes = n_facecache.edgePlanes();
            
            // project `point` onto the surface plane, then lift it off again
            const qvec3f n_point = ProjectPointOntoPlane(n_surfplane, origPoint) + (qvec3f(n_surfplane) * sampleOffPlaneDist);
            
            // check if in face..
            if (EdgePlanes_PointInside(n_edgeplanes, n_point)) {
                return PositionSamplePointOnFace(bsp, n.face, phongShaded, n_point, modelOffset);
            }
        }
    }
#endif

    // not in any triangle. among the edges this point is _behind_,
    // search for the one that the point is least past the endpoints of the edge
    {
        int bestplane = -1;
        float bestdist = FLT_MAX;

        for (int i = 0; i < face->numedges; i++) {
            const qvec3f &v0 = points.at(i);
            const qvec3f &v1 = points.at((i + 1) % points.size());

            const auto edgeplane = MakeInwardFacingEdgePlane(v0, v1, surfplane);
            if (!edgeplane.first)
                continue; // degenerate edge

            const float planedist = DistAbovePlane(edgeplane.second, point);
            if (planedist < POINT_EQUAL_EPSILON) {
                // behind this plane. check whether we're between the endpoints.

                const qvec3f v0v1 = v1 - v0;
                const float v0v1dist = qv::length(v0v1);

                const float t = FractionOfLine(v0, v1, point); // t=0 for point=v0, t=1 for point=v1

                float edgedist;
                if (t < 0)
                    edgedist = fabs(t) * v0v1dist;
                else if (t > 1)
                    edgedist = t * v0v1dist;
                else
                    edgedist = 0;

                if (edgedist < bestdist) {
                    bestplane = i;
                    bestdist = edgedist;
                }
            }
        }

        if (bestplane != -1) {
            // FIXME: Also need to handle non-smoothed but same plane
            const mface_t *smoothed = Face_EdgeIndexSmoothed(bsp, face, bestplane);
            if (smoothed) {
                // try recursive search
                if (recursiondepth < 3) {
                    // call recursively to look up normal in the adjacent face
                    return CalcPointNormal(
                        bsp, smoothed, point, phongShaded, faceextents, recursiondepth + 1, modelOffset);
                }
            }
        }
    }

    // 2. Try snapping to poly

    const std::pair<int, qvec3f> closest = ClosestPointOnPolyBoundary(points, point);
    float luxelSpaceDist;
    {
        auto desired_point_in_lmspace = faceextents.worldToLMCoord(point);
        auto closest_point_on_face_in_lmspace = faceextents.worldToLMCoord(closest.second);

        luxelSpaceDist = qv::distance(desired_point_in_lmspace, closest_point_on_face_in_lmspace);
    }

    if (luxelSpaceDist <= 1) {
        // Snap it to the face edge. Add the 1 unit off plane.
        const qvec3f snapped = closest.second + (qvec3f(surfplane) * sampleOffPlaneDist);
        return PositionSamplePointOnFace(bsp, face, phongShaded, snapped, modelOffset);
    }

    // This point is too far from the polygon to be visible in game, so don't bother calculating lighting for it.
    // Dont contribute to interpolating.
    // We could safely colour it in pink for debugging.
    return position_t(point);
}

// Dump points to a .map file
static void CalcPoints_Debug(const lightsurf_t *surf, const mbsp_t *bsp)
{
    std::ofstream f("calcpoints.map");

    for (int t = 0; t < surf->height; t++) {
        for (int s = 0; s < surf->width; s++) {
            const int i = t * surf->width + s;
            const auto &sample = surf->samples[i];
            const qvec3f &point = sample.point;
            const qvec3f mangle = qv::mangle_from_vec(sample.normal);

            f << "{\n";
            f << "\"classname\" \"light\"\n";
            ewt::print(f, "\"origin\" \"{}\"\n", point);
            ewt::print(f, "\"mangle\" \"{}\"\n", mangle);
            ewt::print(f, "\"face\" \"{}\"\n", sample.realfacenum);
            ewt::print(f, "\"occluded\" \"{}\"\n", sample.occluded);
            ewt::print(f, "\"s\" \"{}\"\n", s);
            ewt::print(f, "\"t\" \"{}\"\n", t);
            f << "}\n";
        }
    }

    logging::print("wrote face {}'s sample points ({}x{}) to calcpoints.map\n", Face_GetNum(bsp, surf->face),
        surf->width, surf->height);

    PrintFaceInfo(surf->face, bsp);
}

/// Checks if the point is in any solid (solid or sky leaf)
/// 1. the world
/// 2. any shadow-casting bmodel
/// 3. the `self` model (regardless of whether it's selfshadowing)
///
/// This is used for marking sample points as occluded.
static bool Light_PointInAnySolid(const mbsp_t *bsp, const dmodelh2_t *self, const qvec3f &point)
{
    if (Light_PointInSolid(bsp, self, extended_content_flags, point))
        return true;

    const bool self_is_world = (self == &bsp->dmodels[0]);
    auto *self_modelinfo = ModelInfoForModel(bsp, self - bsp->dmodels.data());
    const int self_channel = self_modelinfo->object_channel_mask.value();
    bool tested_world = self_is_world;
    if (!tested_world && self_channel == CHANNEL_MASK_DEFAULT) {
        tested_world = true;
        if (Light_PointInWorld(bsp, extended_content_flags, point))
            return true;
    }

    for (const auto &modelinfo : tracelist) {
        if (modelinfo->model == self)
            continue;
        if (tested_world && modelinfo->isWorld())
            continue;
        if (modelinfo->alpha.value() != 1.0f)
            continue;
        if (modelinfo->object_channel_mask.value() != self_channel)
            continue;

        const qvec3f local_pt = point - modelinfo->offset;
        const dmodelh2_t *m = modelinfo->model;
        if (!modelinfo->isWorld() && m->mins[0] <= m->maxs[0]) {
            if (local_pt[0] < m->mins[0] - 2.0f || local_pt[0] > m->maxs[0] + 2.0f ||
                local_pt[1] < m->mins[1] - 2.0f || local_pt[1] > m->maxs[1] + 2.0f ||
                local_pt[2] < m->mins[2] - 2.0f || local_pt[2] > m->maxs[2] + 2.0f) {
                continue;
            }
        }

        if (Light_PointInSolid(bsp, m, extended_content_flags, local_pt)) {
            return true;
        }
    }

    return false;
}

// precondition: `point` is on the same plane as `face` and within the bounds.
static position_t PositionSamplePointOnFace(
    const mbsp_t *bsp, const mface_t *face, const bool phongShaded, const qvec3f &point, const qvec3f &modelOffset)
{
    const auto &facecache = FaceCacheForFNum(Face_GetNum(bsp, face));
    const auto &points = facecache.points();
    const auto &normals = facecache.normals();
    const auto &edgeplanes = facecache.edgePlanes();
    const auto &plane = facecache.plane();

    if (edgeplanes.empty()) {
        // degenerate polygon
        return position_t(point);
    }

    const float planedist = DistAbovePlane(plane, point);
    if (!(fabs(planedist - sampleOffPlaneDist) <= 0.1)) {
        // something is wrong?
        return position_t(point);
    }

    const float insideDist = EdgePlanes_PointInsideDist(edgeplanes, point);
    if (insideDist < -POINT_EQUAL_EPSILON) {
        // Non-convex polygon
        return position_t(point);
    }

    const modelinfo_t *mi = ModelInfoForFace(bsp, Face_GetNum(bsp, face));
    if (mi == nullptr) {
        // missing model ("skip" faces) don't get lighting
        return position_t(point);
    }

    // Get the point normal
    qvec3f pointNormal;
    if (phongShaded) {
        const auto interpNormal = InterpolateNormal(points, normals, point);
        // We already know the point is in the face, so this should always succeed
        if (!interpNormal.first)
            return position_t(point);
        pointNormal = interpNormal.second;
    } else {
        pointNormal = plane;
    }

    const bool inSolid = Light_PointInAnySolid(bsp, mi->model, point + modelOffset);
    if (inSolid) {
#if 1
        // try +/- 0.5 units in X/Y/Z (8 tests)

        for (int x = -1; x <= 1; x += 2) {
            for (int y = -1; y <= 1; y += 2) {
                for (int z = -1; z <= 1; z += 2) {
                    const qvec3f jitter = qvec3f(x, y, z) * 0.5;
                    const qvec3f new_point = point + jitter;

                    if (!Light_PointInAnySolid(bsp, mi->model, new_point + modelOffset)) {
                        return position_t(face, new_point, pointNormal);
                    }
                }
            }
        }
#else
        // this has issues with narrow sliver-shaped faces moving the sample points a lot into vastly different lighting

        // Check distance to border
        const float distanceInside = EdgePlanes_PointInsideDist(edgeplanes, point);
        if (distanceInside < 1.0f) {
            // Point is too close to the border. Try nudging it inside.
            const auto &shrunk = facecache.pointsShrunkBy1Unit();
            if (!shrunk.empty()) {
                const pair<int, qvec3f> closest = ClosestPointOnPolyBoundary(shrunk, point);
                const qvec3f newPoint = closest.second + (qvec3f(plane) * sampleOffPlaneDist);
                if (!Light_PointInAnySolid(bsp, mi->model, newPoint + modelOffset))
                    return position_t(face, newPoint, pointNormal);
            }
        }
#endif
        return position_t(point);
    }

    return position_t(face, point, pointNormal);
}

/*
 * =================
 * CalcPoints
 * For each texture aligned grid point, back project onto the plane
 * to get the world xyz value of the sample point
 * =================
 */
static void CalcPoints(
    const modelinfo_t *modelinfo, const qvec3f &offset, lightsurf_t *surf, const mbsp_t *bsp, const mface_t *face)
{
    const settings::worldspawn_keys &cfg = *surf->cfg;

    surf->width = surf->extents.width() * light_options.extra.value();
    surf->height = surf->extents.height() * light_options.extra.value();

    const float starts = -0.5 + (0.5 / light_options.extra.value());
    const float startt = -0.5 + (0.5 / light_options.extra.value());
    const float st_step = 1.0f / light_options.extra.value();

    /* Allocate surf->points */
    size_t num_points = surf->width * surf->height;
    surf->samples.resize(num_points);

    const int this_facenum = Face_GetNum(bsp, face);
    aabb3f sbounds;
    size_t unocc = 0;
    bool unif_norm = true;
    qvec3f first_norm{};

    for (int t = 0; t < surf->height; t++) {
        for (int s = 0; s < surf->width; s++) {
            const int i = t * surf->width + s;
            auto &sample = surf->samples[i];

            const float us = starts + s * st_step;
            const float ut = startt + t * st_step;

            sample.point =
                surf->extents.LMCoordToWorld(qvec2f(us, ut)) + surf->plane.normal; // one unit in front of face

            // do this before correcting the point, so we can wrap around the inside of pipes
            const bool phongshaded = (surf->curved && cfg.phongallowed.value());
            const auto res = CalcPointNormal(bsp, face, sample.point, phongshaded, surf->extents, 0, offset);

            sample.occluded = !res.m_unoccluded;
            sample.realfacenum = res.m_actualFace != nullptr ? Face_GetNum(bsp, res.m_actualFace) : -1;
            sample.point = res.m_position + offset;
            sample.normal = res.m_interpolatedNormal;

            if (!sample.occluded) {
                sbounds += sample.point;
                if (unocc == 0) {
                    first_norm = sample.normal;
                } else if (unif_norm && sample.normal != first_norm) {
                    unif_norm = false;
                }
                unocc++;
            }
        }
    }

    surf->sample_bounds = sbounds;
    surf->unoccluded_count = unocc;
    surf->uniform_normal = (unocc > 0 && unif_norm);
    surf->first_unoccluded_normal = first_norm;

    if (dump_facenum == this_facenum) {
        CalcPoints_Debug(surf, bsp);
    }
}

static bool Mod_LeafPvs(const mbsp_t *bsp, const mleaf_t *leaf, uint8_t *out)
{
    const size_t num_pvsclusterbytes = DecompressedVisSize(bsp);

    // init to all visible
    memset(out, 0xFF, num_pvsclusterbytes);

    if (bsp->loadversion->game->has_cluster_support) {
        auto it = UncompressedVis().find(leaf->cluster);
        if (it == UncompressedVis().end()) {
            return false;
        }

        memcpy(out, it->second.data(), num_pvsclusterbytes);
    } else {
        auto it = UncompressedVis().find(leaf->visofs);
        if (it == UncompressedVis().end()) {
            return false;
        }

        memcpy(out, it->second.data(), num_pvsclusterbytes);
    }

    return true;
}

static const std::vector<uint8_t> *Mod_LeafPvs(const mbsp_t *bsp, const mleaf_t *leaf)
{
    if (bsp->loadversion->game->create_contents_from_native(leaf->contents).is_liquid()) {
        // the liquid case is because leaf->contents might be in an opaque liquid,
        // which we typically want light to pass through, but visdata would report that
        // there's no visibility across the opaque liquid. so, skip culling and do the raytracing.
        return nullptr;
    }

    const int key = (bsp->loadversion->game->has_cluster_support) ? leaf->cluster : leaf->visofs;
    if (auto it = UncompressedVis().find(key); it != UncompressedVis().end()) {
        return &it->second;
    }
    return nullptr;
}

static void CalcPvs(const mbsp_t *bsp, lightsurf_t *lightsurf)
{
    if (!bsp->dvis.bits.size()) {
        lightsurf->pvs_ptr = nullptr;
        lightsurf->pvs_all_visible = false;
        return;
    }

    const size_t pvssize = DecompressedVisSize(bsp);

    if (lightsurf->modelinfo->isWorld()) {
        const size_t face_index = lightsurf->face - bsp->dfaces.data();
        const auto leaves = FaceToLeaves(face_index);
        lightsurf->leaves.assign(leaves.begin(), leaves.end());
    } else {
        for (auto &sample : lightsurf->samples) {
            const mleaf_t *leaf = Light_PointInLeaf(bsp, sample.point);

            if (std::find(lightsurf->leaves.begin(), lightsurf->leaves.end(), leaf) == lightsurf->leaves.end()) {
                lightsurf->leaves.push_back(leaf);
            }
        }
        lightsurf->leaves.shrink_to_fit();
    }

    // Precompute cullable vis bits for this surface's leaves (for fast SurfaceLight_VisCull)
    lightsurf->leaf_vis_bits.clear();
    lightsurf->leaf_vis_bits.reserve(lightsurf->leaves.size());
    for (const mleaf_t *leaf : lightsurf->leaves) {
        const int32_t vb = LeafVisBit(bsp, leaf);
        if (vb != VIS_BIT_NEVER_CULL) {
            lightsurf->leaf_vis_bits.push_back(vb);
        }
    }

    const auto &uncompressed = UncompressedVis();
    const bool has_clusters = bsp->loadversion->game->has_cluster_support;

    // Collect distinct PVS buffers without copying when possible
    const uint8_t *first_pvs = nullptr;
    bool all_visible = false;
    bool need_merge = false;

    for (const mleaf_t *leaf : lightsurf->leaves) {
        if (LeafIsLiquid(bsp, leaf)) {
            all_visible = true;
            break;
        }
        const int key = has_clusters ? leaf->cluster : leaf->visofs;
        auto it = uncompressed.find(key);
        if (it == uncompressed.end()) {
            // Mod_LeafPvs returned all 0xFF when not found
            all_visible = true;
            break;
        }
        const uint8_t *ptr = it->second.data();
        if (first_pvs == nullptr) {
            first_pvs = ptr;
        } else if (ptr != first_pvs) {
            need_merge = true;
        }
    }

    if (all_visible) {
        lightsurf->pvs_all_visible = true;
        lightsurf->pvs_ptr = nullptr;
    } else if (!first_pvs) {
        // No leaves at all -> all-zero PVS (exact match to original behavior)
        lightsurf->pvs.assign(pvssize, 0);
        lightsurf->pvs_ptr = lightsurf->pvs.data();
        lightsurf->pvs_all_visible = false;
    } else if (!need_merge) {
        // Zero-copy shared pointer into UncompressedVis()!
        lightsurf->pvs_ptr = first_pvs;
        lightsurf->pvs_all_visible = false;
    } else {
        lightsurf->pvs.assign(first_pvs, first_pvs + pvssize);
        uint8_t *dst = lightsurf->pvs.data();
        for (const mleaf_t *leaf : lightsurf->leaves) {
            const int key = has_clusters ? leaf->cluster : leaf->visofs;
            auto it = uncompressed.find(key);
            const uint8_t *src = it->second.data();
            if (src == first_pvs) {
                continue;
            }
            size_t j = 0;
            for (; j + 8 <= pvssize; j += 8) {
                uint64_t a, b;
                memcpy(&a, dst + j, 8);
                memcpy(&b, src + j, 8);
                a |= b;
                memcpy(dst + j, &a, 8);
            }
            for (; j < pvssize; j++) {
                dst[j] |= src[j];
            }
        }
        lightsurf->pvs_ptr = lightsurf->pvs.data();
        lightsurf->pvs_all_visible = false;
    }
}

static lightsurf_t Lightsurf_Init(const modelinfo_t *modelinfo, const settings::worldspawn_keys &cfg,
    const mface_t *face, const mbsp_t *bsp, const facesup_t *facesup,
    const bspx_decoupled_lm_perface *facesup_decoupled)
{
    auto spaceToWorld = TexSpaceToWorld(bsp, face);

    /* Check for invalid texture axes */
    if (std::isnan(spaceToWorld.at(0, 0))) {
        logging::print("Bad texture axes on face:\n");
        PrintFaceInfo(face, bsp);
        return {};
    }

    lightsurf_t lightsurf;
    lightsurf.cfg = &cfg;
    lightsurf.modelinfo = modelinfo;
    lightsurf.bsp = bsp;
    lightsurf.face = face;

    if (Face_IsLightmapped(bsp, face)) {
        /* if liquid doesn't have the TEX_SPECIAL flag set, the map was qbsp'ed with
         * lit water in mind. In that case receive light from both top and bottom.
         * (lit will only be rendered in compatible engines, but degrades gracefully.)
         */
        lightsurf.twosided = Face_IsTranslucent(bsp, face);

        // pick the larger of the two scales
        lightsurf.lightmapscale =
            (facesup && facesup->lmscale < modelinfo->lightmapscale) ? facesup->lmscale : modelinfo->lightmapscale;

        const surfflags_t &extended_flags = extended_texinfo_flags[face->texinfo];
        lightsurf.curved = extended_flags.phong_angle != 0 || Q2_FacePhongValue(bsp, face);

        // override the autodetected twosided setting?
        if (extended_flags.light_twosided) {
            lightsurf.twosided = *extended_flags.light_twosided;
        }

        // nodirt
        if (modelinfo->dirt.is_changed()) {
            lightsurf.nodirt = (modelinfo->dirt.value() == -1);
        } else {
            lightsurf.nodirt = extended_flags.no_dirt;
        }

        // minlight
        if (modelinfo->minlight.is_changed()) {
            lightsurf.minlight = modelinfo->minlight.value();
        } else if (extended_flags.minlight) {
            lightsurf.minlight = *extended_flags.minlight;
        } else {
            lightsurf.minlight = light_options.minlight.value();
        }

        // minlightMottle
        if (modelinfo->minlightMottle.is_changed()) {
            lightsurf.minlightMottle = modelinfo->minlightMottle.value();
        } else if (light_options.minlightMottle.is_changed()) {
            lightsurf.minlightMottle = light_options.minlightMottle.value();
        } else {
            lightsurf.minlightMottle = false;
        }

        // Q2 uses a 0-1 range for minlight
        if (bsp->loadversion->game->id == GAME_QUAKE_II) {
            lightsurf.minlight *= 128.f;
        }

        // maxlight
        if (modelinfo->maxlight.is_changed()) {
            lightsurf.maxlight = modelinfo->maxlight.value();
        } else {
            lightsurf.maxlight = extended_flags.maxlight;
        }

        // lightcolorscale
        if (modelinfo->lightcolorscale.is_changed()) {
            lightsurf.lightcolorscale = modelinfo->lightcolorscale.value();
        } else {
            lightsurf.lightcolorscale = extended_flags.lightcolorscale;
        }

        // Q2 uses a 0-1 range for minlight
        if (bsp->loadversion->game->id == GAME_QUAKE_II) {
            lightsurf.maxlight *= 128.f;
        }

        // minlight_color
        if (modelinfo->minlight_color.is_changed()) {
            lightsurf.minlight_color = modelinfo->minlight_color.value();
        } else if (!qv::emptyExact(extended_flags.minlight_color)) {
            lightsurf.minlight_color = extended_flags.minlight_color;
        } else {
            lightsurf.minlight_color = light_options.minlight_color.value();
        }

        /* never receive dirtmapping on lit liquids */
        if (Face_IsTranslucent(bsp, face)) {
            lightsurf.nodirt = true;
        }

        /* handle glass alpha */
        if (modelinfo->alpha.value() < 1) {
            /* skip culling of rays coming from the back side of the face */
            lightsurf.twosided = true;
        }

        /* object channel mask */
        if (extended_flags.object_channel_mask) {
            lightsurf.object_channel_mask = *extended_flags.object_channel_mask;
        } else {
            lightsurf.object_channel_mask = modelinfo->object_channel_mask.value();
        }

        if (extended_flags.surflight_minlight_scale) {
            lightsurf.surflight_minlight_scale = *extended_flags.surflight_minlight_scale;
        } else {
            lightsurf.surflight_minlight_scale = 1.0f;
        }

        /* Set up the plane, not including model offset */
        qplane3f &plane = lightsurf.plane;
        if (face->side) {
            plane = -bsp->dplanes[face->planenum];
        } else {
            plane = bsp->dplanes[face->planenum];
        }

        const mtexinfo_t *tex = &bsp->texinfo[face->texinfo];
        lightsurf.snormal = qv::normalize(tex->vecs.row(0).xyz());
        lightsurf.tnormal = -qv::normalize(tex->vecs.row(1).xyz());

        /* Set up the surface points */
        if (light_options.world_units_per_luxel.is_changed()) {
            if (bsp->loadversion->game->id == GAME_QUAKE_II &&
                (Face_Texinfo(bsp, face)->flags.native_q2 & Q2_SURF_SKY)) {
                lightsurf.extents = faceextents_t(*face, *bsp, world_units_per_luxel_t{}, 512.f);
            } else if (extended_flags.world_units_per_luxel) {
                lightsurf.extents =
                    faceextents_t(*face, *bsp, world_units_per_luxel_t{}, *extended_flags.world_units_per_luxel);
            } else {
                lightsurf.extents =
                    faceextents_t(*face, *bsp, world_units_per_luxel_t{}, light_options.world_units_per_luxel.value());
            }
        } else {
            lightsurf.extents = faceextents_t(*face, *bsp, lightsurf.lightmapscale);
        }
        lightsurf.vanilla_extents = faceextents_t(*face, *bsp, LMSCALE_DEFAULT);

        CalcPoints(modelinfo, modelinfo->offset, &lightsurf, bsp, face);

        /* Correct the plane for the model offset (must be done last,
           calculation of face extents / points needs the uncorrected plane) */
        qvec3f planepoint = (plane.normal * plane.dist) + modelinfo->offset;
        plane.dist = qv::dot(plane.normal, planepoint);

        /* Correct bounding sphere */
        lightsurf.extents.origin += modelinfo->offset;
        lightsurf.extents.bounds = lightsurf.extents.bounds.translate(modelinfo->offset);

        intersection_stream.resize(lightsurf.samples.size());
        occlusion_stream.resize(lightsurf.samples.size());

        /* Setup vis data */
        CalcPvs(bsp, &lightsurf);
    }

    // emissiveness is handled later and allocated only if necessary

    return lightsurf;
}

static void Lightmap_AllocOrClear(lightmap_t *lightmap, const lightsurf_t *lightsurf)
{
    if (!lightmap->samples.size()) {
        /* first use of this lightmap, allocate the storage for it. */
        lightmap->samples.resize(lightsurf->samples.size());
    } else if (lightmap->style != INVALID_LIGHTSTYLE) {
        /* clear only the data that is going to be merged to it. there's no point clearing more */
        std::fill_n(lightmap->samples.begin(), lightsurf->samples.size(), lightsample_t{});
        lightmap->bounce_color = {};
    }
}

#if 0
static const lightmap_t *Lightmap_ForStyle_ReadOnly(const lightsurf_t *lightsurf, const int style)
{
    for (const auto &lm : lightsurf->lightmapsByStyle) {
        if (lm.style == style)
            return &lm;
    }
    return nullptr;
}
#endif

/*
 * Lightmap_ForStyle
 *
 * If lightmap with given style has already been allocated, return it.
 * Otherwise, return the next available map.  A new map is not marked as
 * allocated since it may not be kept if no lights hit.
 */
lightmap_t *Lightmap_ForStyle(lightmapdict_t *lightmaps, const int style, const lightsurf_t *lightsurf)
{
    for (auto &lm : *lightmaps) {
        if (lm.style == style)
            return &lm;
    }

    // no exact match, check for an unsaved one
    for (auto &lm : *lightmaps) {
        if (lm.style == INVALID_LIGHTSTYLE) {
            Lightmap_AllocOrClear(&lm, lightsurf);
            return &lm;
        }
    }

    // add a new one to the vector (invalidates existing lightmap_t pointers)
    lightmap_t &newLightmap = lightmaps->emplace_back();
    newLightmap.style = INVALID_LIGHTSTYLE;
    Lightmap_AllocOrClear(&newLightmap, lightsurf);
    return &newLightmap;
}

/*
 * Lightmap_Save
 *
 * As long as we have space for the style, mark as allocated,
 * otherwise emit a warning.
 */
static void Lightmap_Save(
    const mbsp_t *bsp, lightmapdict_t *lightmaps, const lightsurf_t *lightsurf, lightmap_t *lightmap, const int style)
{
    Q_assert(Face_IsLightmapped(bsp, lightsurf->face));

    if (lightmap->style == INVALID_LIGHTSTYLE) {
        lightmap->style = style;
    }
}

/*
 * ============================================================================
 * FACE LIGHTING
 * ============================================================================
 */

// returns the light contribution at a given distance, without regard for angle
static float GetLightValue(const settings::worldspawn_keys &cfg, const light_formula_t formula, const float light,
    const float falloff, const float atten, const float dist, const float hotspot_clamp)
{
    if (formula == LF_INFINITE || formula == LF_LOCALMIN)
        return light;

    // mxd. Apply falloff?
    if (falloff > 0.0f) {
        if (formula == LF_LINEAR) {
            // Light can affect surface?
            if (falloff > dist)
                return light * (1.0f - (dist / falloff));
            else
                return 0.0f; // Surface is unaffected
        }
    }

    float value = cfg.scaledist.value() * atten * dist;

    switch (formula) {
        case LF_INVERSE: return light / (value / hotspot_clamp);
        case LF_INVERSE2A:
            value += hotspot_clamp;
            /* Fall through */
        case LF_INVERSE2: return light / ((value * value) / (hotspot_clamp * hotspot_clamp));
        case LF_LINEAR:
            if (light > 0)
                return (light - value > 0) ? light - value : 0;
            else
                return (light + value < 0) ? light + value : 0;
        case LF_QRAD3: {
            const float d = std::max(value, hotspot_clamp); // Clamp away hotspots, also avoid division by 0...
            return light / (d * d);
        }
        default: Error("Internal error: unknown light formula");
    }
}

// mxd. Surface light falloff. Returns color in [0,255]
inline qvec3f SurfaceLight_ColorAtDist(const settings::worldspawn_keys &cfg, float surf_scale, float intensity,
    const qvec3f &color, float dist, float atten, float hotspot_clamp)
{
    const float v = GetLightValue(cfg, LF_QRAD3, intensity, 0.0f, atten, dist, hotspot_clamp) * surf_scale;
    return color * v;
}

static float GetLightValueWithAngle(const settings::worldspawn_keys &cfg, const light_formula_t formula,
    const float light, const float falloff, const float atten, const bool bleed, const float anglescale,
    const qvec3f &surfnorm, bool use_surfnorm, const qvec3f &surfpointToLightDir, const float dist, bool twosided,
    const float hotspot_clamp)
{
    float angle;

    if (use_surfnorm) {
        angle = qv::dot(surfpointToLightDir, surfnorm);
    } else {
        angle = 1.0f;
    }

    if (bleed || twosided) {
        if (angle < 0) {
            angle = -angle; // ericw -- support "_bleed" option
        }
    }

    /* Light behind sample point? Zero contribution, period.
       see: https://github.com/ericwa/ericw-tools/issues/181 */
    if (angle < 0) {
        return 0;
    }

    /* Apply anglescale */
    angle = (1.0 - anglescale) + (anglescale * angle);

    return GetLightValue(cfg, formula, light, falloff, atten, dist, hotspot_clamp) * angle;
}

// returns the light contribution at a given distance, without regard for angle
static float GetLightValue(const settings::worldspawn_keys &cfg, const light_t *entity, const float dist)
{
    return GetLightValue(cfg, entity->getFormula(), entity->light.value(), entity->falloff.value(),
        entity->atten.value(), dist, LF_SCALE);
}

static float GetLightValueWithAngle(const settings::worldspawn_keys &cfg, const light_t *entity, const qvec3f &surfnorm,
    bool use_surfnorm, const qvec3f &surfpointToLightDir, float dist, bool twosided)
{
    float value = GetLightValueWithAngle(cfg, entity->formula.value(), entity->light.value(), entity->falloff.value(),
        entity->atten.value(), entity->bleed.value(), entity->anglescale.value(), surfnorm, use_surfnorm,
        surfpointToLightDir, dist, twosided, LF_SCALE);

    /* Check spotlight cone */
    float spotscale = 1;

    if (entity->spotlight) {
        const float falloff = qv::dot(entity->spotvec, surfpointToLightDir);
        if (falloff > entity->spotfalloff) {
            return 0;
        }
        if (falloff > entity->spotfalloff2) {
            /* Interpolate between the two spotlight falloffs */
            spotscale = falloff - entity->spotfalloff2;
            spotscale /= entity->spotfalloff - entity->spotfalloff2;
            spotscale = 1.0 - spotscale;
        }
    }

    return value * spotscale;
}

template<typename T>
static void Matrix4x4_CM_Transform4(const std::array<T, 16> &matrix, const qvec<T, 4> &vector, qvec<T, 4> &product)
{
    product[0] = matrix[0] * vector[0] + matrix[4] * vector[1] + matrix[8] * vector[2] + matrix[12] * vector[3];
    product[1] = matrix[1] * vector[0] + matrix[5] * vector[1] + matrix[9] * vector[2] + matrix[13] * vector[3];
    product[2] = matrix[2] * vector[0] + matrix[6] * vector[1] + matrix[10] * vector[2] + matrix[14] * vector[3];
    product[3] = matrix[3] * vector[0] + matrix[7] * vector[1] + matrix[11] * vector[2] + matrix[15] * vector[3];
}

template<typename T>
static bool Matrix4x4_CM_Project(const qvec<T, 3> &in, qvec<T, 3> &out, const std::array<T, 16> &modelviewproj)
{
    bool result = true;

    qvec<T, 4> v;
    Matrix4x4_CM_Transform4(modelviewproj, {in, 1}, v);

    v[0] /= v[3];
    v[1] /= v[3];
    if (v[2] < 0)
        result = false; // too close to the view
    v[2] /= v[3];

    out[0] = (1 + v[0]) / 2;
    out[1] = (1 + v[1]) / 2;
    out[2] = (1 + v[2]) / 2;
    if (out[2] > 1)
        result = false; // beyond far clip plane
    return result;
}

static bool LightFace_SampleMipTex(
    const img::texture *tex, const std::array<float, 16> &projectionmatrix, const qvec3f &point, qvec3f &result)
{
    // okay, yes, this is weird, yes we're using a vec3_t for a coord...
    // this is because we're treating it like a cubemap. why? no idea.
    float weight[4];
    qvec4b pi[4];

    qvec3f coord;
    if (!Matrix4x4_CM_Project(point, coord, projectionmatrix) || coord[0] <= 0 || coord[0] >= 1 || coord[1] <= 0 ||
        coord[1] >= 1) {
        result = {};
        return false; // mxd
    }

    float sfrac = (coord[0]) * (tex->meta.width - 1); // mxd. We are sampling sbase+1 pixels, so multiplying by
                                                      // tex->width will result in an 1px overdraw, same for tbase
    const int sbase = sfrac;
    sfrac -= sbase;
    float tfrac = (1 - coord[1]) * (tex->meta.height - 1);
    const int tbase = tfrac;
    tfrac -= tbase;

    pi[0] = tex->pixels[((sbase + 0) % tex->meta.width) + (tex->meta.width * ((tbase + 0) % tex->meta.height))];
    weight[0] = (1 - sfrac) * (1 - tfrac);
    pi[1] = tex->pixels[((sbase + 1) % tex->meta.width) + (tex->meta.width * ((tbase + 0) % tex->meta.height))];
    weight[1] = (sfrac) * (1 - tfrac);
    pi[2] = tex->pixels[((sbase + 0) % tex->meta.width) + (tex->meta.width * ((tbase + 1) % tex->meta.height))];
    weight[2] = (1 - sfrac) * (tfrac);
    pi[3] = tex->pixels[((sbase + 1) % tex->meta.width) + (tex->meta.width * ((tbase + 1) % tex->meta.height))];
    weight[3] = (sfrac) * (tfrac);
    result = pi[0].xyz() * weight[0] + pi[1].xyz() * weight[1] + pi[2].xyz() * weight[2] + pi[3].xyz() * weight[3];
    result *= 2;

    return true;
}

static void GetLightContrib(const settings::worldspawn_keys &cfg, const light_t *entity, const qvec3f &surfnorm,
    bool use_surfnorm, const qvec3f &surfpoint, bool twosided, qvec3f &color_out, qvec3f &surfpointToLightDir_out,
    qvec3f &normalmap_addition_out, float *dist_out)
{
    float dist = GetDir(surfpoint, entity->origin.value(), surfpointToLightDir_out);
    if (dist < 0.1) {
        // Catch 0 distance between sample point and light (produces infinite brightness / nan's) and causes
        // problems later
        dist = 0.1f;
        surfpointToLightDir_out = {0, 0, 1};
    }
    const float add =
        GetLightValueWithAngle(cfg, entity, surfnorm, use_surfnorm, surfpointToLightDir_out, dist, twosided);

    /* write out the final color */
    if (entity->projectedmip) {
        qvec3f col;
        if (LightFace_SampleMipTex(entity->projectedmip, entity->projectionmatrix, surfpoint, col)) {
            // mxd. Modulate by light color...
            const auto &entcol = entity->color.value();
            for (int i = 0; i < 3; i++)
                col[i] *= entcol[i] * (1.0f / 255.0f);
        }

        color_out = col * add * (1.0f / 255.0f);
    } else {
        color_out = entity->color.value() * add * (1.0f / 255.0f);
    }

    // write normalmap contrib
    normalmap_addition_out = surfpointToLightDir_out * add;

    *dist_out = dist;
}

constexpr float SQR(float x)
{
    return x * x;
}

// CHECK: naming? why clamp*min*?
constexpr bool Light_ClampMin(lightsample_t &sample, const float light, const qvec3f &color)
{
    bool changed = false;

    for (int i = 0; i < 3; i++) {
        float c = (float)(color[i] * (light / 255.0f));

        if (c > sample.color[i]) {
            sample.color[i] = c;
            changed = true;
        }
    }

    return changed;
}

constexpr float fraction(float min, float val, float max)
{
    if (val >= max)
        return 1.0;
    if (val <= min)
        return 0.0;

    return (val - min) / (max - min);
}

/*
 * ============
 * Dirt_GetScaleFactor
 *
 * returns scale factor for dirt/ambient occlusion
 * ============
 */
inline float Dirt_GetScaleFactor(const settings::worldspawn_keys &cfg, float occlusion, const light_t *entity,
    const float entitydist, const lightsurf_t *surf)
{
    float light_dirtgain = cfg.dirtgain.value();
    float light_dirtscale = cfg.dirtscale.value();
    bool usedirt;

    /* is dirt processing disabled entirely? */
    if (!dirt_in_use)
        return 1.0f;
    if (surf && surf->nodirt)
        return 1.0f;

    /* should this light be affected by dirt? */
    if (entity) {
        if (entity->dirt.value() == -1) {
            usedirt = false;
        } else if (entity->dirt.value() == 1) {
            usedirt = true;
        } else {
            usedirt = cfg.dirt.value();
        }
    } else {
        /* no entity is provided, assume the caller wants dirt */
        usedirt = true;
    }

    /* if not, quit */
    if (!usedirt)
        return 1.0;

    /* override the global scale and gain values with the light-specific
       values, if present */
    if (entity) {
        if (entity->dirtgain.value())
            light_dirtgain = entity->dirtgain.value();
        if (entity->dirtscale.value())
            light_dirtscale = entity->dirtscale.value();
    }

    /* early out */
    if (occlusion <= 0.0f) {
        return 1.0f;
    }

    /* apply gain (does this even do much? heh) */
    float outDirt = (light_dirtgain == 1.0f) ? occlusion : powf(occlusion, light_dirtgain);
    if (outDirt > 1.0f) {
        outDirt = 1.0f;
    }

    /* apply scale */
    outDirt *= light_dirtscale;
    if (outDirt > 1.0f) {
        outDirt = 1.0f;
    }

    /* lerp based on distance to light */
    if (entity) {
        // From 0 to _dirt_off_radius units, no dirt.
        // From _dirt_off_radius to _dirt_on_radius, the dirt linearly ramps from 0 to full, and after _dirt_on_radius,
        // it's full dirt.

        if (entity->dirt_on_radius.is_changed() && entity->dirt_off_radius.is_changed()) {

            const float onRadius = entity->dirt_on_radius.value();
            const float offRadius = entity->dirt_off_radius.value();

            if (entitydist < offRadius) {
                outDirt = 0.0;
            } else if (entitydist >= offRadius && entitydist < onRadius) {
                const float frac = fraction(offRadius, entitydist, onRadius);
                outDirt = frac * outDirt;
            }
        }
    }

    /* return to sender */
    return 1.0f - outDirt;
}

/*
 * ================
 * CullLight
 *
 * Returns true if the given light doesn't reach lightsurf.
 * ================
 */
inline bool CullLight(const light_t *entity, const lightsurf_t *lightsurf)
{
    const settings::worldspawn_keys &cfg = *lightsurf->cfg;

    if (light_options.visapprox.value() == visapprox_t::RAYS &&
        entity->bounds.disjoint(lightsurf->extents.bounds, 0.001f) &&
        entity->light_channel_mask.value() == CHANNEL_MASK_DEFAULT &&
        entity->shadow_channel_mask.value() == CHANNEL_MASK_DEFAULT) {
        // EstimateVisibleBoundsAtPoint uses CHANNEL_MASK_DEFAULT
        // for its rays, so only cull lights that are also going to be using
        // CHANNEL_MASK_DEFAULT for rendering
        return true;
    }

    qvec3f distvec = entity->origin.value() - lightsurf->extents.origin;
    const float dist = qv::length(distvec) - lightsurf->extents.radius;

    /* light is inside surface bounding sphere => can't cull */
    if (dist < 0) {
        return false;
    }

    /* return true if the light level at the closest point on the
     surface bounding sphere to the light source is <= fadegate.
     need fabs to handle antilights. */
    return fabs(GetLightValue(cfg, entity, dist)) <= light_options.gate.value();
}

static inline bool VisCullBit(const lightsurf_t *lightsurf, int32_t vis_bit)
{
    if (vis_bit == VIS_BIT_NEVER_CULL) {
        return false;
    }
    if (lightsurf->pvs_all_visible) {
        return vis_bit == VIS_BIT_ALWAYS_CULL;
    }
    if (lightsurf->pvs_ptr == nullptr) {
        return false;
    }
    if (vis_bit == VIS_BIT_ALWAYS_CULL) {
        return true;
    }
    return !(lightsurf->pvs_ptr[vis_bit >> 3] & (1 << (vis_bit & 7)));
}

static inline bool VisCullBitPtr(const uint8_t *pvs_ptr, int32_t vis_bit)
{
    if (pvs_ptr == nullptr || vis_bit == VIS_BIT_NEVER_CULL) {
        return false;
    }
    if (vis_bit == VIS_BIT_ALWAYS_CULL) {
        return true;
    }
    return !(pvs_ptr[vis_bit >> 3] & (1 << (vis_bit & 7)));
}

static bool VisCullEntity(const mbsp_t *bsp, const std::vector<uint8_t> &pvs, const mleaf_t *entleaf)
{
    if (pvs.empty()) {
        return false;
    }
    return VisCullBitPtr(pvs.data(), LeafVisBit(bsp, entleaf));
}

/*
 * ================
 * LightFace_Entity
 * ================
 */
static void LightFace_FlushEntityBatch(const mbsp_t *bsp, lightsurf_t *lightsurf, lightmapdict_t *lightmaps,
    raystream_occlusion_t &rs, int entity_style, int shadow_mask)
{
    const size_t N = rs.numPushedRays();
    if (N == 0) {
        return;
    }

    rs.tracePushedRaysOcclusion(lightsurf->modelinfo, shadow_mask);
#if 0
    total_light_rays += N;
#endif

    int cached_style = INVALID_LIGHTSTYLE;
    lightmap_t *cached_lightmap = nullptr;

    for (size_t j = 0; j < N; j++) {
        if (rs.getPushedRayOccluded(j)) {
            continue;
        }

#if 0
        total_light_ray_hits++;
#endif

        const ray_io &ray = rs.getRay(j);
        const int i = ray.index;

        // check if we hit a dynamic shadow caster (only applies to style 0 lights)
        int desired_style = entity_style;
        if (desired_style == 0) {
            desired_style = ray.dynamic_style;
        }

        // if necessary, switch which lightmap we are writing to.
        if (desired_style != cached_style) {
            cached_style = desired_style;
            cached_lightmap = Lightmap_ForStyle(lightmaps, cached_style, lightsurf);
        }

        lightsample_t &sample = cached_lightmap->samples[i];

        sample.color += rs.getPushedRayColor(j);
        cached_lightmap->bounce_color += rs.getPushedRayColor(j);
        sample.direction += ray.normalcontrib;

        Lightmap_Save(bsp, lightmaps, lightsurf, cached_lightmap, cached_style);
    }

    rs.clearPushedRays();
}

/*
 * ================
 * LightFace_EntityPush
 * ================
 */
static void LightFace_EntityPush(const mbsp_t *bsp, const light_t *entity, lightsurf_t *lightsurf,
    lightmapdict_t *lightmaps, raystream_occlusion_t &rs, int &batched_style, int &batched_shadowmask,
    bool already_prefiltered)
{
    const settings::worldspawn_keys &cfg = *lightsurf->cfg;
    const qplane3f &plane = lightsurf->plane;

    if (!already_prefiltered) {
        /* vis cull */
        if (light_options.visapprox.value() == visapprox_t::VIS &&
            entity->default_channels &&
            VisCullBit(lightsurf, entity->vis_bit)) {
            return;
        }

        const float planedist = plane.distance_to(entity->origin.value());
        if (planedist < 0 && !entity->bleed.value() && !lightsurf->curved && !lightsurf->twosided) {
            return;
        }

        // check lighting channels
        if (!(entity->light_channel_mask.value() & lightsurf->object_channel_mask)) {
            return;
        }
    }

    /* sphere cull surface and light */
    if (CullLight(entity, lightsurf)) {
        return;
    }

    const int entity_style = entity->style.value();
    const int entity_shadowmask = entity->shadow_channel_mask.value();
    const bool batch_small = (lightsurf->unoccluded_count < 4);
    if (rs.numPushedRays() > 0 && (!batch_small || entity_style != batched_style || entity_shadowmask != batched_shadowmask)) {
        LightFace_FlushEntityBatch(bsp, lightsurf, lightmaps, rs, batched_style, batched_shadowmask);
    }
    batched_style = entity_style;
    batched_shadowmask = entity_shadowmask;

    const qvec3f entity_origin = entity->origin.value();
    const light_formula_t formula = entity->formula.value();
    const float light_val = entity->light.value();
    const float falloff = entity->falloff.value();
    const float atten = entity->atten.value();
    const bool bleed = entity->bleed.value();
    const float anglescale = entity->anglescale.value();
    const qvec3f color_scaled = entity->color.value() * (1.0f / 255.0f);
    const bool is_spotlight = entity->spotlight;
    const qvec3f spotvec = entity->spotvec;
    const float spotfalloff = entity->spotfalloff;
    const float spotfalloff2 = entity->spotfalloff2;
    const float inv_spot_range = is_spotlight ? (1.0f / (spotfalloff - spotfalloff2)) : 0.0f;
    const bool has_projectedmip = (entity->projectedmip != nullptr);
    const bool twosided = lightsurf->twosided;
    const bool bleed_or_twosided = (bleed || twosided);
    const float gate = light_options.gate.value();
    const float scale_atten = cfg.scaledist.value() * atten;

    // 0 = no dirt (always 1.0), 1 = use precomputed sample.dirtscale_default, 2 = custom per-entity dirt
    int dirt_mode = 0;
    if (dirt_in_use && !lightsurf->nodirt) {
        const int ent_dirt = entity->dirt.value();
        const bool use_dirt = (ent_dirt == 1) || (ent_dirt == 0 && cfg.dirt.value());
        if (use_dirt) {
            if (entity->dirtgain.value() == 0.0f && entity->dirtscale.value() == 0.0f &&
                !(entity->dirt_on_radius.is_changed() && entity->dirt_off_radius.is_changed())) {
                dirt_mode = 1;
            } else {
                dirt_mode = 2;
            }
        }
    }

    const size_t num_samples = lightsurf->samples.size();
    for (size_t i = 0; i < num_samples; i++) {
        const auto &sample = lightsurf->samples[i];

        if (sample.occluded)
            continue;

        const qvec3f &surfpoint = sample.point;
        const qvec3f &surfnorm = sample.normal;

        qvec3f surfpointToLightDir = entity_origin - surfpoint;
        const float dist_sq = qv::length2(surfpointToLightDir);
        float surfpointToLightDist;
        if (dist_sq < 0.01f) {
            surfpointToLightDist = 0.1f;
            surfpointToLightDir = {0, 0, 1};
        } else {
            surfpointToLightDist = std::sqrt(dist_sq);
            surfpointToLightDir /= surfpointToLightDist;
        }

        float angle = qv::dot(surfpointToLightDir, surfnorm);
        if (bleed_or_twosided && angle < 0.0f) {
            angle = -angle;
        }
        if (angle < 0.0f) {
            continue;
        }
        angle = (1.0f - anglescale) + (anglescale * angle);

        float spotscale = 1.0f;
        if (is_spotlight) {
            const float sfalloff = qv::dot(spotvec, surfpointToLightDir);
            if (sfalloff > spotfalloff) {
                continue;
            }
            if (sfalloff > spotfalloff2) {
                spotscale = 1.0f - (sfalloff - spotfalloff2) * inv_spot_range;
            }
        }

        float base_val;
        if (formula == LF_INFINITE || formula == LF_LOCALMIN) {
            base_val = light_val;
        } else if (formula == LF_LINEAR && falloff > 0.0f) {
            if (falloff > surfpointToLightDist)
                base_val = light_val * (1.0f - (surfpointToLightDist / falloff));
            else
                continue;
        } else {
            float value = scale_atten * surfpointToLightDist;
            switch (formula) {
                case LF_INVERSE: base_val = light_val / (value / LF_SCALE); break;
                case LF_INVERSE2A: value += LF_SCALE; [[fallthrough]];
                case LF_INVERSE2: base_val = light_val / ((value * value) / (LF_SCALE * LF_SCALE)); break;
                case LF_LINEAR:
                    if (light_val > 0.0f)
                        base_val = (light_val - value > 0.0f) ? (light_val - value) : 0.0f;
                    else
                        base_val = (light_val + value < 0.0f) ? (light_val + value) : 0.0f;
                    break;
                case LF_QRAD3: {
                    const float d = std::max(value, LF_SCALE);
                    base_val = light_val / (d * d);
                    break;
                }
                default: base_val = GetLightValue(cfg, formula, light_val, falloff, atten, surfpointToLightDist, LF_SCALE); break;
            }
        }

        const float add = base_val * angle * spotscale;

        qvec3f color;
        if (has_projectedmip) {
            qvec3f col{};
            if (LightFace_SampleMipTex(entity->projectedmip, entity->projectionmatrix, surfpoint, col)) {
                col *= color_scaled;
            }
            color = col * (add * (1.0f / 255.0f));
        } else {
            color = color_scaled * add;
        }

        if (dirt_mode == 1) {
            color *= sample.dirtscale_default;
        } else if (dirt_mode == 2) {
            color *= Dirt_GetScaleFactor(cfg, sample.occlusion, entity, surfpointToLightDist, lightsurf);
        }

        /* Quick distance check first */
        if (fabsf(LightSample_Brightness(color)) <= gate) {
            continue;
        }

        const qvec3f normalcontrib = surfpointToLightDir * add;
        rs.pushRay(static_cast<int>(i), surfpoint, surfpointToLightDir, surfpointToLightDist, &color, &normalcontrib);
    }

    if (lightsurf->unoccluded_count >= 4 || rs.numPushedRays() >= 64) {
        LightFace_FlushEntityBatch(bsp, lightsurf, lightmaps, rs, batched_style, batched_shadowmask);
    }
}

/**
 * Calculates light at a given point from an entity
 */
static void LightPoint_Entity(const mbsp_t *bsp, raystream_occlusion_t &rs, const light_t *entity,
    const qvec3f &surfpoint, lightgrid_samples_t &result)
{
    // check lighting channels
    if (entity->light_channel_mask.value() != CHANNEL_MASK_DEFAULT) {
        return;
    }

    rs.clearPushedRays();

    qvec3f surfpointToLightDir;
    float surfpointToLightDist;
    qvec3f color;

    qvec3f normalcontrib_unused;

    GetLightContrib(light_options, entity, qvec3f(0, 0, 0), false, surfpoint, false, color, surfpointToLightDir,
        normalcontrib_unused, &surfpointToLightDist);

    const float anglescale = entity->anglescale.value();

    /* Quick distance check first */
    if (fabs(LightSample_Brightness(color)) <= light_options.gate.value()) {
        return;
    }

    rs.pushRay(0, surfpoint, surfpointToLightDir, surfpointToLightDist, &color);

    rs.tracePushedRaysOcclusion(nullptr, CHANNEL_MASK_DEFAULT);

    // add result
    const int N = rs.numPushedRays();
    for (int j = 0; j < N; j++) {
        if (rs.getPushedRayOccluded(j)) {
            continue;
        }

        result.add(rs.getPushedRayColor(j), entity->style.value(), surfpointToLightDir, anglescale);
    }
}

static inline bool SampleBoundsCanReachSkyBounds(const aabb3f &sb, const aabb3f &sky, const qvec3f &dir)
{
    float tmin = 0.0f;
    float tmax = MAX_SKY_DIST;
    const qvec3f &smin = sb.mins();
    const qvec3f &smax = sb.maxs();
    const qvec3f &kmin = sky.mins();
    const qvec3f &kmax = sky.maxs();

    for (int a = 0; a < 3; ++a) {
        const float d = dir[a];
        if (d > 1e-8f) {
            const float inv = 1.0f / d;
            tmin = std::max(tmin, (kmin[a] - smax[a]) * inv);
            tmax = std::min(tmax, (kmax[a] - smin[a]) * inv);
        } else if (d < -1e-8f) {
            const float inv = 1.0f / d;
            tmin = std::max(tmin, (kmax[a] - smin[a]) * inv);
            tmax = std::min(tmax, (kmin[a] - smax[a]) * inv);
        } else {
            if (smax[a] < kmin[a] || smin[a] > kmax[a]) {
                return false;
            }
        }
        if (tmin > tmax) {
            return false;
        }
    }
    return true;
}

/*
 * =============
 * LightFace_SkyList
 * =============
 */
static void LightFace_SkyList(
    const mbsp_t *bsp, const std::vector<const sun_t *> &suns, lightsurf_t *lightsurf, lightmapdict_t *lightmaps)
{
    if (suns.empty() || lightsurf->unoccluded_count == 0 || !Embree_HasSkyFaces()) {
        return;
    }

    // check lighting channels (currently sunlight is always on CHANNEL_MASK_DEFAULT)
    if (!(lightsurf->object_channel_mask & CHANNEL_MASK_DEFAULT)) {
        return;
    }

    const modelinfo_t *modelinfo = lightsurf->modelinfo;
    const qplane3f &plane = lightsurf->plane;
    const aabb3f &sb = lightsurf->sample_bounds;
    const aabb3f &sky_bounds = Embree_SkyBounds();
    const bool check_plane = (!lightsurf->curved && !lightsurf->twosided);
    const bool twosided = lightsurf->twosided;
    const bool uniform_normal = lightsurf->uniform_normal;
    const qvec3f &unif_norm = lightsurf->first_unoccluded_normal;
    const float gate = light_options.gate.value();
    const size_t num_samples = lightsurf->samples.size();
    const bool batch_small_face = (lightsurf->unoccluded_count < 8);

    raystream_intersection_t &rs = intersection_stream;
    rs.clearPushedRays();

    int batched_style = INVALID_LIGHTSTYLE;
    const img::texture *batched_suntexture = nullptr;

    auto flush_batch = [&]() {
        const size_t N = rs.numPushedRays();
        if (N == 0) {
            return;
        }

        rs.tracePushedRaysIntersection(modelinfo, CHANNEL_MASK_DEFAULT);

        int cached_style = INVALID_LIGHTSTYLE;
        lightmap_t *cached_lightmap = nullptr;

        for (size_t j = 0; j < N; j++) {
            if (rs.getPushedRayHitType(j) != hittype_t::SKY) {
                continue;
            }

            if (batched_suntexture) {
                const triinfo *face = rs.getPushedRayHitFaceInfo(j);
                if (batched_suntexture != face->texture) {
                    continue;
                }
            }

            const ray_io &ray = rs.getRay(j);
            const int i = ray.index;

            int desired_style = batched_style;
            if (desired_style == 0) {
                desired_style = ray.dynamic_style;
            }

            if (desired_style != cached_style) {
                cached_style = desired_style;
                cached_lightmap = Lightmap_ForStyle(lightmaps, cached_style, lightsurf);
            }

            lightsample_t &sample = cached_lightmap->samples[i];

            sample.color += rs.getPushedRayColor(j);
            cached_lightmap->bounce_color += rs.getPushedRayColor(j);
            sample.direction += ray.normalcontrib;

            Lightmap_Save(bsp, lightmaps, lightsurf, cached_lightmap, cached_style);
        }

        rs.clearPushedRays();
    };

    for (const sun_t *sun : suns) {
        const qvec3f &incoming = sun->sunvec_normalized;

        /* Don't bother if surface facing away from sun */
        if (check_plane && qv::dot(incoming, plane.normal) < -LIGHT_ANGLE_EPSILON) {
            continue;
        }

        /* Exact ray-AABB reject against all sky geometry */
        if (!SampleBoundsCanReachSkyBounds(sb, sky_bounds, incoming)) {
            continue;
        }

        if (rs.numPushedRays() > 0 &&
            (!batch_small_face || sun->style != batched_style || sun->suntexture_value != batched_suntexture)) {
            flush_batch();
        }
        batched_style = sun->style;
        batched_suntexture = sun->suntexture_value;

        const float anglescale = sun->anglescale;
        const float sunlight = sun->sunlight;
        const qvec3f sun_color_scaled = sun->sunlight_color * (1.0f / 255.0f);
        const bool use_dirt = sun->dirt;

        if (uniform_normal) {
            float angle = qv::dot(incoming, unif_norm);
            if (twosided && angle < 0.0f) {
                angle = -angle;
            }
            angle = std::max(0.0f, angle);
            angle = (1.0f - anglescale) + anglescale * angle;
            const float base_value = angle * sunlight;

            if (!use_dirt) {
                const qvec3f color = sun_color_scaled * base_value;
                if (fabsf(LightSample_Brightness(color)) <= gate) {
                    continue;
                }
                const qvec3f normalcontrib = incoming * base_value;
                for (size_t i = 0; i < num_samples; i++) {
                    const auto &sample = lightsurf->samples[i];
                    if (sample.occluded)
                        continue;
                    rs.pushRay(static_cast<int>(i), sample.point, incoming, MAX_SKY_DIST, &color, &normalcontrib);
                }
            } else {
                for (size_t i = 0; i < num_samples; i++) {
                    const auto &sample = lightsurf->samples[i];
                    if (sample.occluded)
                        continue;
                    const float value = base_value * sample.dirtscale_default;
                    const qvec3f color = sun_color_scaled * value;
                    if (fabsf(LightSample_Brightness(color)) <= gate) {
                        continue;
                    }
                    const qvec3f normalcontrib = incoming * value;
                    rs.pushRay(static_cast<int>(i), sample.point, incoming, MAX_SKY_DIST, &color, &normalcontrib);
                }
            }
        } else {
            for (size_t i = 0; i < num_samples; i++) {
                const auto &sample = lightsurf->samples[i];
                if (sample.occluded)
                    continue;

                float angle = qv::dot(incoming, sample.normal);
                if (twosided && angle < 0.0f) {
                    angle = -angle;
                }
                angle = std::max(0.0f, angle);
                angle = (1.0f - anglescale) + anglescale * angle;
                float value = angle * sunlight;
                if (use_dirt) {
                    value *= sample.dirtscale_default;
                }

                const qvec3f color = sun_color_scaled * value;
                if (fabsf(LightSample_Brightness(color)) <= gate) {
                    continue;
                }

                const qvec3f normalcontrib = incoming * value;
                rs.pushRay(static_cast<int>(i), sample.point, incoming, MAX_SKY_DIST, &color, &normalcontrib);
            }
        }

        if (!batch_small_face || rs.numPushedRays() >= 64) {
            flush_batch();
        }
    }

    flush_batch();
}

static void LightPoint_Sky(const mbsp_t *bsp, raystream_intersection_t &rs, const sun_t *sun, const qvec3f &surfpoint,
    lightgrid_samples_t &result)
{
    const qvec3f &incoming = sun->sunvec_normalized;

    rs.clearPushedRays();

    // only 1 ray
    {
        qvec3f color = sun->sunlight_color * (sun->sunlight / 255.0f);

        /* Quick distance check first */
        if (fabs(LightSample_Brightness(color)) <= light_options.gate.value()) {
            return;
        }

        qvec3f normalcontrib{}; // unused

        rs.pushRay(0, surfpoint, incoming, MAX_SKY_DIST, &color, &normalcontrib);
    }

    // We need to check if the first hit face is a sky face, so we need
    // to test intersection (not occlusion)
    rs.tracePushedRaysIntersection(nullptr, CHANNEL_MASK_DEFAULT);

    // add result
    const int N = rs.numPushedRays();
    for (int j = 0; j < N; j++) {
        if (rs.getPushedRayHitType(j) != hittype_t::SKY) {
            continue;
        }

        result.add(rs.getPushedRayColor(j), sun->style, incoming, sun->anglescale);
    }
}

// Mottle

static constexpr int mod_round_to_neg_inf(int x, int y)
{
    assert(y > 0);
    if (x >= 0) {
        return x % y;
    }
    // e.g. with mod_round_to_neg_inf(-7, 3) we want +2
    const int temp = (-x) % y;

    // mod_round_to_neg_inf(-X, X) should return 0
    if (temp == 0)
        return 0;

    return y - temp;
}

// some quick checks
static_assert(mod_round_to_neg_inf(-4, 3) == 2);
static_assert(mod_round_to_neg_inf(-3, 3) == 0);
static_assert(mod_round_to_neg_inf(-2, 3) == 1);
static_assert(mod_round_to_neg_inf(-1, 3) == 2);
static_assert(mod_round_to_neg_inf(+0, 3) == 0);
static_assert(mod_round_to_neg_inf(+1, 3) == 1);
static_assert(mod_round_to_neg_inf(+2, 3) == 2);
static_assert(mod_round_to_neg_inf(+3, 3) == 0);
static_assert(mod_round_to_neg_inf(+4, 3) == 1);

constexpr int mottle_texsize = 256;

/**
 * integers 0 through 255 shuffled with Python:
 *
 * import random
 * a = list(range(0, 256))
 * random.shuffle(a)
 */
static constexpr uint8_t MottlePermutation256[] = {11, 255, 250, 82, 217, 9, 144, 93, 136, 153, 55, 71, 73, 204, 96,
    180, 126, 8, 50, 46, 113, 91, 238, 143, 30, 215, 191, 243, 65, 58, 208, 33, 86, 1, 182, 118, 83, 115, 207, 52, 94,
    112, 205, 48, 99, 254, 117, 101, 157, 140, 72, 242, 244, 154, 10, 135, 155, 168, 125, 183, 148, 116, 187, 166, 25,
    156, 177, 231, 165, 57, 221, 105, 28, 211, 127, 41, 142, 253, 146, 87, 122, 229, 162, 137, 194, 174, 167, 15, 220,
    26, 235, 3, 39, 80, 88, 42, 202, 12, 97, 53, 70, 123, 170, 110, 214, 192, 173, 84, 169, 188, 64, 102, 147, 158, 100,
    69, 213, 193, 43, 20, 13, 237, 171, 103, 32, 190, 223, 150, 131, 206, 85, 124, 163, 18, 139, 132, 79, 29, 216, 232,
    178, 74, 24, 141, 201, 181, 152, 4, 7, 159, 134, 212, 226, 245, 164, 239, 47, 66, 27, 40, 197, 81, 78, 219, 228,
    241, 121, 23, 120, 230, 76, 252, 199, 184, 45, 203, 161, 89, 16, 21, 119, 5, 209, 196, 68, 130, 195, 176, 225, 233,
    128, 22, 248, 179, 249, 61, 108, 138, 145, 31, 49, 107, 56, 172, 224, 210, 6, 160, 189, 104, 200, 44, 175, 133, 77,
    62, 106, 92, 186, 227, 14, 38, 247, 37, 17, 222, 36, 75, 129, 185, 251, 240, 54, 151, 2, 98, 149, 0, 63, 218, 60,
    198, 19, 59, 90, 246, 234, 67, 51, 109, 95, 236, 35, 34, 114, 111};

/**
 * Return a noise texture value from 0-47.
 *
 * Vanilla Q2 tools just called (rand() % 48) per-luxel, which generates seams
 * and scales in size with lightmap scale.
 *
 * Replacement code uses "value noise", generating a tiling 3D texture
 * in world space.
 */
static float Mottle(const qvec3f &position)
{
#if 0
    return rand() % 48;
#else
    const float world_to_tex = 1 / 16.0f;

    qvec3f texspace_pos = position * world_to_tex;

    int coord_floor_x = static_cast<int>(floor(texspace_pos[0]));
    int coord_floor_y = static_cast<int>(floor(texspace_pos[1]));
    int coord_floor_z = static_cast<int>(floor(texspace_pos[2]));

    float coord_frac_x = static_cast<float>(texspace_pos[0] - coord_floor_x);
    float coord_frac_y = static_cast<float>(texspace_pos[1] - coord_floor_y);
    float coord_frac_z = static_cast<float>(texspace_pos[2] - coord_floor_z);

    assert(coord_frac_x >= 0 && coord_frac_x <= 1);
    assert(coord_frac_y >= 0 && coord_frac_y <= 1);
    assert(coord_frac_z >= 0 && coord_frac_z <= 1);

    coord_floor_x = mod_round_to_neg_inf(coord_floor_x, mottle_texsize);
    coord_floor_y = mod_round_to_neg_inf(coord_floor_y, mottle_texsize);
    coord_floor_z = mod_round_to_neg_inf(coord_floor_z, mottle_texsize);

    assert(coord_floor_x >= 0 && coord_floor_x < mottle_texsize);
    assert(coord_floor_y >= 0 && coord_floor_y < mottle_texsize);
    assert(coord_floor_z >= 0 && coord_floor_z < mottle_texsize);

    // look up sample in the 3d texture at an integer coordinate
    auto tex = [](int x, int y, int z) -> uint8_t {
        int v;
        v = MottlePermutation256[x % 256];
        v = MottlePermutation256[(v + y) % 256];
        v = MottlePermutation256[(v + z) % 256];
        return v;
    };

    // 3D bilinear interpolation
    float res = mix(mix(mix(tex(coord_floor_x, coord_floor_y, coord_floor_z),
                            tex(coord_floor_x + 1, coord_floor_y, coord_floor_z), coord_frac_x),
                        mix(tex(coord_floor_x, coord_floor_y + 1, coord_floor_z),
                            tex(coord_floor_x + 1, coord_floor_y + 1, coord_floor_z), coord_frac_x),
                        coord_frac_y),
        mix(mix(tex(coord_floor_x, coord_floor_y, coord_floor_z + 1),
                tex(coord_floor_x + 1, coord_floor_y, coord_floor_z + 1), coord_frac_x),
            mix(tex(coord_floor_x, coord_floor_y + 1, coord_floor_z + 1),
                tex(coord_floor_x + 1, coord_floor_y + 1, coord_floor_z + 1), coord_frac_x),
            coord_frac_y),
        coord_frac_z);

    return (res / 255.0f) * 48.0f;
#endif
}

/*
 * ============
 * LightFace_Min
 * ============
 */
static void LightFace_Min(const mbsp_t *bsp, const mface_t *face, const qvec3f &color, float light,
    lightsurf_t *lightsurf, lightmapdict_t *lightmaps, int32_t style)
{
    const settings::worldspawn_keys &cfg = *lightsurf->cfg;

    const surfflags_t &extended_flags = extended_texinfo_flags[face->texinfo];
    if (extended_flags.no_minlight) {
        return; /* this face is excluded from minlight */
    }

    /* Find the lightmap */
    lightmap_t *lightmap = Lightmap_ForStyle(lightmaps, style, lightsurf);

    bool hit = false;
    for (int i = 0; i < lightsurf->samples.size(); i++) {
        const auto &surf_sample = lightsurf->samples[i];
        lightsample_t &sample = lightmap->samples[i];

        float value = light;
        if (cfg.minlight_dirt.value()) {
            value *= surf_sample.dirtscale_default;
        }
        if (cfg.addminlight.value()) {
            sample.color += color * (value / 255.0f);
            hit = true;
        } else {
            if (lightsurf->minlightMottle) {
                value += Mottle(surf_sample.point);
            }
            hit = Light_ClampMin(sample, value, color) || hit;
        }
    }

    if (hit) {
        Lightmap_Save(bsp, lightmaps, lightsurf, lightmap, style);
    }
}

static void LightFace_LocalMin(
    const mbsp_t *bsp, const mface_t *face, lightsurf_t *lightsurf, lightmapdict_t *lightmaps)
{
    const settings::worldspawn_keys &cfg = *lightsurf->cfg;
    const modelinfo_t *modelinfo = lightsurf->modelinfo;

    const surfflags_t &extended_flags = extended_texinfo_flags[face->texinfo];
    if (extended_flags.no_minlight) {
        return; /* this face is excluded from minlight */
    }

    // FIXME: Refactor this?
    if (lightsurf->modelinfo->lightignore.value() || extended_flags.light_ignore)
        return;

    /* Cast rays for local minlight entities */
    for (const light_t *entity : GetLocalMinLights()) {
        if (CullLight(entity, lightsurf)) {
            continue;
        }

        // check lighting channels
        if (!(entity->light_channel_mask.value() & lightsurf->object_channel_mask)) {
            return;
        }

        raystream_occlusion_t &rs = occlusion_stream;
        rs.clearPushedRays();

        lightmap_t *lightmap = Lightmap_ForStyle(lightmaps, entity->style.value(), lightsurf);

        bool hit = false;
        for (int i = 0; i < lightsurf->samples.size(); i++) {
            const auto &surf_sample = lightsurf->samples[i];

            if (surf_sample.occluded)
                continue;

            const lightsample_t &sample = lightmap->samples[i];
            const qvec3f &surfpoint = surf_sample.point;
            if (cfg.addminlight.value() || LightSample_Brightness(sample.color) < entity->light.value()) {
                qvec3f surfpointToLightDir;
                const float surfpointToLightDist = GetDir(surfpoint, entity->origin.value(), surfpointToLightDir);

                rs.pushRay(i, surfpoint, surfpointToLightDir, surfpointToLightDist);
            }
        }

        // local minlight just needs occlusion, not closest hit
        rs.tracePushedRaysOcclusion(modelinfo, entity->shadow_channel_mask.value());
#if 0
        total_light_rays += rs.numPushedRays();
#endif

        const int N = rs.numPushedRays();
        for (int j = 0; j < N; j++) {
            if (rs.getPushedRayOccluded(j)) {
                continue;
            }

            const ray_io &ray = rs.getRay(j);
            int i = ray.index;
            float value = entity->light.value();
            lightsample_t &sample = lightmap->samples[i];

            value *= Dirt_GetScaleFactor(
                cfg, lightsurf->samples[i].occlusion, entity, 0.0 /* TODO: pass distance */, lightsurf);
            if (cfg.addminlight.value()) {
                sample.color += entity->color.value() * (value / 255.0f);
                hit = true;
            } else {
                hit = Light_ClampMin(sample, value, entity->color.value()) || hit;
            }

#if 0
            total_light_ray_hits++;
#endif
        }

        if (hit) {
            Lightmap_Save(bsp, lightmaps, lightsurf, lightmap, entity->style.value());
        }
    }
}

static std::mutex automin_cache_mutex;
static std::unordered_map<const modelinfo_t *, lightgrid_samples_t> automin_cache;

static lightgrid_samples_t GetCachedAutoMinSamples(const mbsp_t *bsp, const modelinfo_t *modelinfo)
{
    {
        std::lock_guard<std::mutex> lock(automin_cache_mutex);
        auto it = automin_cache.find(modelinfo);
        if (it != automin_cache.end()) {
            return it->second;
        }
    }

    qvec3f center = (modelinfo->model->mins + modelinfo->model->maxs) / 2;
    if (!modelinfo->autominlight_target.value().empty()) {
        for (auto &entity : GetEntdicts()) {
            if (entity.get("targetname") == modelinfo->autominlight_target.value()) {
                qvec3f point{};
                entity.get_vector("origin", point);
                center = point;
                break;
            }
        }
    }

    auto grid_samples = FixPointAndCalcLightgrid(bsp, center);

    {
        std::lock_guard<std::mutex> lock(automin_cache_mutex);
        automin_cache.emplace(modelinfo, grid_samples);
    }
    return grid_samples;
}

static void LightFace_AutoMin(const mbsp_t *bsp, const mface_t *face, lightsurf_t *lightsurf, lightmapdict_t *lightmaps)
{
    const modelinfo_t *modelinfo = lightsurf->modelinfo;

    if (!modelinfo)
        return;

    /**
     * if true, apply to all luxels, not just occluded ones
     */
    bool apply_to_all = false;

    const bool any_occluded = std::any_of(lightsurf->samples.begin(), lightsurf->samples.end(),
        [](const lightsurf_t::sample_data_t &v) { return v.occluded; });

    if (!modelinfo->autominlight.is_changed()) {
        // default: apply autominlight to occluded luxels only
        if (!any_occluded)
            return;
    } else if (!modelinfo->autominlight.value()) {
        // force off
        return;
    } else {
        // force on
        apply_to_all = true;
    }

    // we are going to apply at least some
    auto grid_samples = GetCachedAutoMinSamples(bsp, modelinfo);

    if (!grid_samples.occluded) {
        // process each of the captured styles
        for (const auto &grid_sample : grid_samples.samples_by_style) {
            if (!grid_sample.used)
                break;

            lightmap_t *lightmap = Lightmap_ForStyle(lightmaps, grid_sample.style, lightsurf);

            // for each luxel (or only occluded luxels, depending on the setting),
            // apply the minlight
            for (int i = 0; i < lightsurf->samples.size(); i++) {
                if (apply_to_all || lightsurf->samples[i].occluded) {
                    lightmap->samples[i].color = qv::max(grid_sample.undirectional_color, lightmap->samples[i].color);
                }
            }

            Lightmap_Save(bsp, lightmaps, lightsurf, lightmap, grid_sample.style);
        }

        // clear occluded state, since we filled in all occluded samples with a color
        for (int i = 0; i < lightsurf->samples.size(); i++) {
            lightsurf->samples[i].occluded = false;
        }
    }
}

/*
 * =============
 * LightFace_DirtDebug
 * =============
 */
static void LightFace_DirtDebug(const mbsp_t *bsp, const lightsurf_t *lightsurf, lightmapdict_t *lightmaps)
{
    const settings::worldspawn_keys &cfg = *lightsurf->cfg;
    /* use a style 0 light map */
    lightmap_t *lightmap = Lightmap_ForStyle(lightmaps, 0, lightsurf);

    /* Overwrite each point with the dirt value for that sample... */
    for (int i = 0; i < lightsurf->samples.size(); i++) {
        lightsample_t &sample = lightmap->samples[i];
        const float light = 255 * lightsurf->samples[i].dirtscale_default;
        sample.color = {light};
    }

    Lightmap_Save(bsp, lightmaps, lightsurf, lightmap, 0);
}

/*
 * =============
 * LightFace_PhongDebug
 * =============
 */
static void LightFace_PhongDebug(const mbsp_t *bsp, const lightsurf_t *lightsurf, lightmapdict_t *lightmaps)
{
    /* use a style 0 light map */
    lightmap_t *lightmap = Lightmap_ForStyle(lightmaps, 0, lightsurf);

    /* Overwrite each point with the normal for that sample... */
    for (int i = 0; i < lightsurf->samples.size(); i++) {
        lightsample_t &sample = lightmap->samples[i];
        // scale from [-1..1] to [0..1], then multiply by 255
        sample.color = lightsurf->samples[i].normal;

        for (auto &v : sample.color) {
            v = std::abs(v) * 255;
        }
    }

    Lightmap_Save(bsp, lightmaps, lightsurf, lightmap, 0);
}

static void LightFace_DebugMottle(const mbsp_t *bsp, const lightsurf_t *lightsurf, lightmapdict_t *lightmaps)
{
    /* use a style 0 light map */
    lightmap_t *lightmap = Lightmap_ForStyle(lightmaps, 0, lightsurf);

    /* Overwrite each point with the mottle noise for that sample... */
    for (int i = 0; i < lightsurf->samples.size(); i++) {
        lightsample_t &sample = lightmap->samples[i];
        // mottle is meant to be applied on top of minlight, so add some here
        // for preview purposes.
        const float minlight = 20.0f;
        sample.color = qvec3f(minlight + Mottle(lightsurf->samples[i].point));
    }

    Lightmap_Save(bsp, lightmaps, lightsurf, lightmap, 0);
}

// dir: vpl -> sample point direction
// mxd. returns color in [0,255]
inline qvec3f GetSurfaceLighting(const settings::worldspawn_keys &cfg, const surfacelight_t &vpl,
    const surfacelight_t::per_style_t &vpl_settings, const qvec3f &dir, float dist, const qvec3f &normal,
    bool use_normal, float standard_scale, float sky_scale, float hotspot_clamp)
{
    float dotProductFactor = 1.0f;

    float dp1 = qv::dot(vpl.surfnormal, dir);
    const qvec3f sp_vpl = dir * -1.0f;
    float dp2 = use_normal ? qv::dot(sp_vpl, normal) : 1.0f;

    if (!vpl_settings.omnidirectional) {
        if (dp1 < -LIGHT_ANGLE_EPSILON)
            return {0}; // sample point behind vpl
        if (dp2 < -LIGHT_ANGLE_EPSILON)
            return {0}; // vpl behind sample face

        // Rescale a bit to brighten the faces nearly-perpendicular to the surface light plane...
        if (vpl_settings.rescale) {
            dp1 = 0.5f + dp1 * 0.5f;
            dp2 = 0.5f + dp2 * 0.5f;
        }

        dotProductFactor = dp1 * dp2;
    } else {
        // used for sky face surface lights
        dotProductFactor = dp2 * 0.5f;
    }

    dotProductFactor = std::max(0.0f, dotProductFactor);

    // quick exit
    if (!dotProductFactor) {
        return {0};
    }

    if (vpl_settings.omnidirectional) {
        dist += cfg.surflightskydist.value();
    }

    // Get light contribution
    return SurfaceLight_ColorAtDist(cfg, (vpl_settings.omnidirectional ? sky_scale : standard_scale) * dotProductFactor,
        vpl_settings.intensity, vpl_settings.color, dist, vpl_settings.atten, hotspot_clamp);
}

static bool // mxd
SurfaceLight_SphereCull(const surfacelight_t *vpl, const lightsurf_t *lightsurf,
    const surfacelight_t::per_style_t &vpl_settings, float bouncelight_gate, float hotspot_clamp)
{
    if (light_options.visapprox.value() == visapprox_t::RAYS &&
        vpl->bounds.disjoint(lightsurf->extents.bounds, 0.001f)) {
        return true;
    } else if (!bouncelight_gate) {
        return false;
    }

    const settings::worldspawn_keys &cfg = *lightsurf->cfg;
    const qvec3f dir = qvec3f(lightsurf->extents.origin) - qvec3f(vpl->pos); // vpl -> sample point
    const float dist = qv::length(dir) + lightsurf->extents.radius;

    // Get light contribution
    const qvec3f color = SurfaceLight_ColorAtDist(cfg,
        vpl_settings.omnidirectional ? cfg.surflightskyscale.value() : cfg.surflightscale.value(),
        vpl_settings.totalintensity, vpl_settings.color, dist, vpl_settings.atten, hotspot_clamp);

    return qv::gate(color, (float)bouncelight_gate);
}

static inline bool SurfaceLight_VisCull(const lightsurf_t *lightsurf_a, const lightsurf_t *lightsurf_b)
{
    if (light_options.visapprox.value() == visapprox_t::VIS) {
        if (lightsurf_a->pvs_ptr == nullptr && !lightsurf_a->pvs_all_visible) {
            return false;
        }
        for (int32_t vb : lightsurf_b->leaf_vis_bits) {
            if (VisCullBit(lightsurf_a, vb)) {
                return true;
            }
        }
    }

    return false;
}

static inline bool SurfaceLight_VisCull(const std::vector<uint8_t> *pvs, const lightsurf_t *lightsurf_b)
{
    if (pvs && !pvs->empty() && light_options.visapprox.value() == visapprox_t::VIS) {
        const uint8_t *ptr = pvs->data();
        for (int32_t vb : lightsurf_b->leaf_vis_bits) {
            if (VisCullBitPtr(ptr, vb)) {
                return true;
            }
        }
    }

    return false;
}

// ============================================================================
// Flat Cache-Friendly Binary BVH for Entity Lights and Surface/Bounce VPLs
// ============================================================================

struct flat_bvh_node_t
{
    qvec3f mins;
    uint32_t left_or_first; // if count == 0: left child index (right = left + 1); else first item index
    qvec3f maxs;
    uint32_t count; // 0 = internal node, >0 = leaf count
};

template<typename Item>
class flat_aabb_bvh_t
{
public:
    std::vector<flat_bvh_node_t> nodes;
    std::vector<Item> items;

    void clear()
    {
        nodes.clear();
        items.clear();
    }

    bool empty() const { return nodes.empty(); }

    void build(std::vector<Item> &&input_items)
    {
        nodes.clear();
        items = std::move(input_items);
        if (items.empty()) {
            return;
        }
        nodes.reserve(items.size() / 3 + 4);
        nodes.emplace_back();
        build_node(0, 0, static_cast<uint32_t>(items.size()));
    }

    template<typename Visitor>
    void query_box(const aabb3f &qbox, Visitor &&visit) const
    {
        if (nodes.empty()) {
            return;
        }
        const qvec3f &qmin = qbox.mins();
        const qvec3f &qmax = qbox.maxs();

        uint32_t stack[64];
        int sp = 0;
        stack[sp++] = 0;

        while (sp > 0) {
            const flat_bvh_node_t &node = nodes[stack[--sp]];
            if (node.maxs[0] < qmin[0] || node.mins[0] > qmax[0] || node.maxs[1] < qmin[1] || node.mins[1] > qmax[1] ||
                node.maxs[2] < qmin[2] || node.mins[2] > qmax[2]) {
                continue;
            }
            if (node.count > 0) {
                const uint32_t end = node.left_or_first + node.count;
                for (uint32_t i = node.left_or_first; i < end; ++i) {
                    visit(items[i]);
                }
            } else {
                const uint32_t left = node.left_or_first;
                stack[sp++] = left + 1;
                stack[sp++] = left;
            }
        }
    }

    template<typename Visitor>
    void query_point(const qvec3f &pt, Visitor &&visit) const
    {
        if (nodes.empty()) {
            return;
        }
        uint32_t stack[64];
        int sp = 0;
        stack[sp++] = 0;

        while (sp > 0) {
            const flat_bvh_node_t &node = nodes[stack[--sp]];
            if (pt[0] < node.mins[0] || pt[0] > node.maxs[0] || pt[1] < node.mins[1] || pt[1] > node.maxs[1] ||
                pt[2] < node.mins[2] || pt[2] > node.maxs[2]) {
                continue;
            }
            if (node.count > 0) {
                const uint32_t end = node.left_or_first + node.count;
                for (uint32_t i = node.left_or_first; i < end; ++i) {
                    visit(items[i]);
                }
            } else {
                const uint32_t left = node.left_or_first;
                stack[sp++] = left + 1;
                stack[sp++] = left;
            }
        }
    }

private:
    static constexpr uint32_t LEAF_SIZE = 8;

    void build_node(uint32_t node_idx, uint32_t start, uint32_t end)
    {
        qvec3f bmin{FLT_MAX, FLT_MAX, FLT_MAX};
        qvec3f bmax{-FLT_MAX, -FLT_MAX, -FLT_MAX};
        qvec3f cmin{FLT_MAX, FLT_MAX, FLT_MAX};
        qvec3f cmax{-FLT_MAX, -FLT_MAX, -FLT_MAX};

        for (uint32_t i = start; i < end; ++i) {
            const aabb3f &b = items[i].query_bounds;
            bmin = qv::min(bmin, b.mins());
            bmax = qv::max(bmax, b.maxs());
            const qvec3f c = (b.mins() + b.maxs()) * 0.5f;
            cmin = qv::min(cmin, c);
            cmax = qv::max(cmax, c);
        }

        nodes[node_idx].mins = bmin;
        nodes[node_idx].maxs = bmax;

        const uint32_t count = end - start;
        if (count <= LEAF_SIZE) {
            nodes[node_idx].left_or_first = start;
            nodes[node_idx].count = count;
            return;
        }

        const qvec3f extent = cmax - cmin;
        int axis = 0;
        if (extent[1] > extent[axis])
            axis = 1;
        if (extent[2] > extent[axis])
            axis = 2;

        if (extent[axis] <= 1e-4f) {
            nodes[node_idx].left_or_first = start;
            nodes[node_idx].count = count;
            return;
        }

        const uint32_t mid = start + count / 2;
        std::nth_element(items.begin() + start, items.begin() + mid, items.begin() + end,
            [axis](const Item &a, const Item &b) {
                return (a.query_bounds.mins()[axis] + a.query_bounds.maxs()[axis]) <
                       (b.query_bounds.mins()[axis] + b.query_bounds.maxs()[axis]);
            });

        const uint32_t left_idx = static_cast<uint32_t>(nodes.size());
        nodes.emplace_back();
        nodes.emplace_back();
        nodes[node_idx].left_or_first = left_idx;
        nodes[node_idx].count = 0;

        build_node(left_idx, start, mid);
        build_node(left_idx + 1, mid, end);
    }
};

struct compact_entity_light_t
{
    aabb3f query_bounds;
    qvec3f origin;
    int32_t vis_bit;
    int32_t light_channel_mask;
    uint32_t orig_index;
    bool default_channels;
    bool bleed;
    const light_t *entity;
};

struct entity_light_accel_t
{
    flat_aabb_bvh_t<compact_entity_light_t> bvh;
    std::vector<const light_t *> unbounded;
    bool built = false;

    void clear()
    {
        bvh.clear();
        unbounded.clear();
        built = false;
    }
};

static entity_light_accel_t pos_light_accel;
static entity_light_accel_t neg_light_accel;

static float ComputeEntityLightMaxRadius(const settings::worldspawn_keys &cfg, const light_t *entity)
{
    const light_formula_t formula = entity->getFormula();
    if (formula == LF_INFINITE || formula == LF_LOCALMIN) {
        return std::numeric_limits<float>::infinity();
    }

    const float L_raw = fabsf(entity->light.value());
    const float color_scale =
        std::max(1.0f, fabsf(LightSample_Brightness(entity->color.value())) * (1.0f / 255.0f) *
                           (entity->projectedmip ? 2.0f : 1.0f));
    const float L = L_raw * color_scale;
    const float g = light_options.gate.value();
    const float falloff = entity->falloff.value();
    const float scale = cfg.scaledist.value() * entity->atten.value();

    if (L == 0.0f) {
        return 0.0f;
    }

    float r = std::numeric_limits<float>::infinity();
    switch (formula) {
        case LF_LINEAR:
            if (falloff > 0.0f) {
                r = (g > 0.0f && L > g) ? falloff * (1.0f - (g / L)) : (L <= g ? 0.0f : falloff);
            } else if (scale > 0.0f) {
                r = std::max(0.0f, (L - std::max(0.0f, g)) / scale);
            }
            break;
        case LF_INVERSE:
            if (scale > 0.0f && g > 0.0f) {
                r = (L * LF_SCALE) / (g * scale);
            }
            break;
        case LF_INVERSE2:
            if (scale > 0.0f && g > 0.0f) {
                r = (LF_SCALE / scale) * std::sqrt(L / g);
            }
            break;
        case LF_INVERSE2A:
            if (scale > 0.0f && g > 0.0f) {
                r = std::max(0.0f, (LF_SCALE * std::sqrt(L / g) - LF_SCALE) / scale);
            }
            break;
        case LF_QRAD3:
            if (scale > 0.0f && g > 0.0f) {
                if (L <= g * LF_SCALE * LF_SCALE) {
                    r = 0.0f;
                } else {
                    r = std::sqrt(L / g) / scale;
                }
            }
            break;
        default: break;
    }

    if (std::isfinite(r)) {
        r = r * 1.001f + 2.0f;
    }
    return r;
}

static void BuildOneEntityLightAccel(
    const settings::worldspawn_keys &cfg, const std::vector<const light_t *> &lights, entity_light_accel_t &accel)
{
    accel.clear();
    std::vector<compact_entity_light_t> bounded;
    bounded.reserve(lights.size());

    const bool use_rays_bounds = (light_options.visapprox.value() == visapprox_t::RAYS);

    for (uint32_t idx = 0; idx < lights.size(); ++idx) {
        const light_t *entity = lights[idx];
        const float max_r = ComputeEntityLightMaxRadius(cfg, entity);

        aabb3f qbounds;
        bool has_bounds = false;
        if (std::isfinite(max_r)) {
            const qvec3f &org = entity->origin.value();
            const qvec3f ext{max_r, max_r, max_r};
            qbounds = aabb3f(org - ext, org + ext);
            has_bounds = true;
        }
        if (use_rays_bounds && entity->default_channels) {
            if (has_bounds) {
                qvec3f mn = qv::max(qbounds.mins(), entity->bounds.mins() - qvec3f{0.01f});
                qvec3f mx = qv::min(qbounds.maxs(), entity->bounds.maxs() + qvec3f{0.01f});
                if (mn[0] > mx[0] || mn[1] > mx[1] || mn[2] > mx[2]) {
                    continue; // empty intersection
                }
                qbounds = aabb3f(mn, mx);
            } else {
                qbounds = aabb3f(entity->bounds.mins() - qvec3f{0.01f}, entity->bounds.maxs() + qvec3f{0.01f});
                has_bounds = true;
            }
        }

        if (!has_bounds) {
            accel.unbounded.push_back(entity);
        } else {
            bounded.push_back(compact_entity_light_t{
                .query_bounds = qbounds,
                .origin = entity->origin.value(),
                .vis_bit = entity->vis_bit,
                .light_channel_mask = entity->light_channel_mask.value(),
                .orig_index = idx,
                .default_channels = entity->default_channels,
                .bleed = entity->bleed.value(),
                .entity = entity,
            });
        }
    }

    accel.bvh.build(std::move(bounded));
    accel.built = true;
}

void BuildEntityLightAccel(const settings::worldspawn_keys &cfg)
{
    BuildOneEntityLightAccel(cfg, GetPositiveLights(), pos_light_accel);
    BuildOneEntityLightAccel(cfg, GetNegativeLights(), neg_light_accel);
}

struct compact_vpl_t
{
    aabb3f query_bounds;
    aabb3f points_bounds;
    qvec3f pos;
    qvec3f surfnormal;
    float max_cull_dist;
    float point_max_dist;
    const lightsurf_t *surf;
    const surfacelight_t::per_style_t *style;
    uint32_t orig_index;
    bool omnidirectional;
};

struct vpl_accel_t
{
    flat_aabb_bvh_t<compact_vpl_t> bvh;
    std::vector<compact_vpl_t> unbounded;
    std::optional<size_t> bounce_depth;
    float standard_scale = 0.0f;
    float sky_scale = 0.0f;
    float hotspot_clamp = 0.0f;
    bool query_uses_rays_bounds = false;
    bool built = false;

    void clear()
    {
        bvh.clear();
        unbounded.clear();
        built = false;
    }
};

static vpl_accel_t active_vpl_accel;

void BuildVplAccel(const settings::worldspawn_keys &cfg, std::optional<size_t> bounce_depth, float standard_scale,
    float sky_scale, float hotspot_clamp)
{
    active_vpl_accel.clear();
    active_vpl_accel.bounce_depth = bounce_depth;
    active_vpl_accel.standard_scale = standard_scale;
    active_vpl_accel.sky_scale = sky_scale;
    active_vpl_accel.hotspot_clamp = hotspot_clamp;

    const float surflight_gate = light_options.emissivequality.value() == emissivequality_t::HIGH ? 0.0f : 0.01f;
    const bool use_rays_bounds = (light_options.visapprox.value() == visapprox_t::RAYS);
    active_vpl_accel.query_uses_rays_bounds = use_rays_bounds;

    std::vector<compact_vpl_t> bounded;
    bounded.reserve(EmissiveLightSurfaces().size());

    uint32_t orig_idx = 0;
    const float scaledist = cfg.scaledist.value();
    const float surf_scale_std = cfg.surflightscale.value();
    const float surf_scale_sky = cfg.surflightskyscale.value();
    const float skydist = cfg.surflightskydist.value();

    for (const lightsurf_t *surf_ptr : EmissiveLightSurfaces()) {
        const surfacelight_t &vpl = *surf_ptr->vpl;
        if (vpl.points.empty()) {
            continue;
        }

        aabb3f pbounds;
        for (const qvec3f &pt : vpl.points) {
            pbounds += pt;
        }

        for (const auto &vpl_setting : vpl.styles) {
            if (vpl_setting.bounce_level != bounce_depth) {
                continue;
            }

            float max_cull_dist = std::numeric_limits<float>::infinity();
            float point_max_dist = std::numeric_limits<float>::infinity();
            if (surflight_gate > 0.0f) {
                const float max_c =
                    std::max({fabsf(vpl_setting.color[0]), fabsf(vpl_setting.color[1]), fabsf(vpl_setting.color[2])});
                const float scale_atten = scaledist * vpl_setting.atten;

                // 1) Exact SurfaceLight_SphereCull bound (uses totalintensity and cfg.surflightscale)
                const float s_sphere = vpl_setting.omnidirectional ? surf_scale_sky : surf_scale_std;
                const float num_sphere = max_c * fabsf(vpl_setting.totalintensity) * fabsf(s_sphere);
                if (num_sphere <= surflight_gate * hotspot_clamp * hotspot_clamp) {
                    continue; // Always culled by SurfaceLight_SphereCull even at dist == 0
                }
                if (scale_atten > 0.0f) {
                    max_cull_dist = std::sqrt(num_sphere / surflight_gate) / scale_atten;
                    max_cull_dist = max_cull_dist * 1.001f + 1.0f;
                }

                // 2) Exact per-VPL-point ray gate bound (uses per-point intensity and actual standard_scale/sky_scale)
                const float s_pt = vpl_setting.omnidirectional ? sky_scale : standard_scale;
                const float max_dp = vpl_setting.omnidirectional ? 0.5f : 1.0f;
                const float num_pt = max_c * fabsf(vpl_setting.intensity) * fabsf(s_pt) * max_dp;
                if (num_pt <= surflight_gate * hotspot_clamp * hotspot_clamp) {
                    continue; // No individual VPL point can ever pass !qv::gate(indirect, surflight_gate)
                }
                if (scale_atten > 0.0f) {
                    float r = std::sqrt(num_pt / surflight_gate) / scale_atten;
                    if (vpl_setting.omnidirectional) {
                        r = std::max(0.0f, r - skydist);
                    }
                    point_max_dist = r * 1.001f + 1.0f;
                }
            }

            compact_vpl_t entry;
            entry.points_bounds = pbounds;
            entry.pos = vpl.pos;
            entry.surfnormal = vpl.surfnormal;
            entry.max_cull_dist = max_cull_dist;
            entry.point_max_dist = point_max_dist;
            entry.surf = surf_ptr;
            entry.style = &vpl_setting;
            entry.orig_index = orig_idx++;
            entry.omnidirectional = vpl_setting.omnidirectional;

            aabb3f qb;
            bool has_qb = false;
            if (std::isfinite(point_max_dist)) {
                const qvec3f ext{point_max_dist, point_max_dist, point_max_dist};
                qb = aabb3f(pbounds.mins() - ext, pbounds.maxs() + ext);
                has_qb = true;
            }
            if (use_rays_bounds) {
                const aabb3f rb(vpl.bounds.mins() - qvec3f{0.01f}, vpl.bounds.maxs() + qvec3f{0.01f});
                if (has_qb) {
                    const qvec3f mn = qv::max(qb.mins(), rb.mins());
                    const qvec3f mx = qv::min(qb.maxs(), rb.maxs());
                    if (mn[0] > mx[0] || mn[1] > mx[1] || mn[2] > mx[2]) {
                        continue;
                    }
                    qb = aabb3f(mn, mx);
                } else {
                    qb = rb;
                    has_qb = true;
                }
            }

            if (has_qb) {
                entry.query_bounds = qb;
                bounded.push_back(entry);
            } else {
                active_vpl_accel.unbounded.push_back(entry);
            }
        }
    }

    active_vpl_accel.bvh.build(std::move(bounded));
    active_vpl_accel.built = true;
}

static inline float AabbMinDistSq(const aabb3f &b, const qvec3f &pt)
{
    float d2 = 0.0f;
    for (int a = 0; a < 3; ++a) {
        if (pt[a] < b.mins()[a]) {
            const float d = b.mins()[a] - pt[a];
            d2 += d * d;
        } else if (pt[a] > b.maxs()[a]) {
            const float d = pt[a] - b.maxs()[a];
            d2 += d * d;
        }
    }
    return d2;
}

static inline float AabbSupportMax(const aabb3f &b, const qvec3f &dir)
{
    return (dir[0] >= 0.0f ? b.maxs()[0] : b.mins()[0]) * dir[0] +
           (dir[1] >= 0.0f ? b.maxs()[1] : b.mins()[1]) * dir[1] +
           (dir[2] >= 0.0f ? b.maxs()[2] : b.mins()[2]) * dir[2];
}

static inline float AabbSupportMin(const aabb3f &b, const qvec3f &dir)
{
    return (dir[0] >= 0.0f ? b.mins()[0] : b.maxs()[0]) * dir[0] +
           (dir[1] >= 0.0f ? b.mins()[1] : b.maxs()[1]) * dir[1] +
           (dir[2] >= 0.0f ? b.mins()[2] : b.maxs()[2]) * dir[2];
}

static void // mxd
LightFace_SurfaceLight(const mbsp_t *bsp, lightsurf_t *lightsurf, lightmapdict_t *lightmaps,
    std::optional<size_t> bounce_depth, float standard_scale, float sky_scale, float hotspot_clamp)
{
    if (lightsurf->unoccluded_count == 0) {
        return;
    }

    const settings::worldspawn_keys &cfg = *lightsurf->cfg;
    const float surflight_gate = light_options.emissivequality.value() == emissivequality_t::HIGH ? 0.0f : 0.01f;

    // check lighting channels (currently surface lights are always on CHANNEL_MASK_DEFAULT)
    if (!(lightsurf->object_channel_mask & CHANNEL_MASK_DEFAULT)) {
        return;
    }

    const aabb3f &sb = lightsurf->sample_bounds;
    const qvec3f sb_center = (sb.mins() + sb.maxs()) * 0.5f;
    const float sb_half_diag = qv::length(sb.maxs() - sb.mins()) * 0.5f;
    const bool use_vis_cull = (light_options.visapprox.value() == visapprox_t::VIS);
    const bool check_surf_plane = (lightsurf->uniform_normal && !lightsurf->twosided);
    const qvec3f &sn = lightsurf->first_unoccluded_normal;
    const float min_s_along_sn = check_surf_plane ? AabbSupportMin(sb, sn) : 0.0f;
    const float scaledist = cfg.scaledist.value();
    const float skydist = cfg.surflightskydist.value();

    // Compact unoccluded samples into L1-friendly AoS array once for all VPLs
    struct compact_sample_t
    {
        qvec3f point;
        qvec3f normal;
        int index;
    };
    thread_local static std::vector<compact_sample_t> unocc_samples;
    unocc_samples.clear();
    unocc_samples.reserve(lightsurf->unoccluded_count);
    for (size_t i = 0; i < lightsurf->samples.size(); ++i) {
        const auto &s = lightsurf->samples[i];
        if (!s.occluded) {
            unocc_samples.push_back(compact_sample_t{s.point, s.normal, static_cast<int>(i)});
        }
    }
    const compact_sample_t *cs_ptr = unocc_samples.data();
    const size_t cs_count = unocc_samples.size();
    const bool use_normal = !lightsurf->twosided;
    const bool batch_small_vpl = (cs_count < 8);

    raystream_occlusion_t &rs = occlusion_stream;
    int batched_style = INVALID_LIGHTSTYLE;
    rs.clearPushedRays();

    auto flush_batch = [&]() {
        const size_t numrays = rs.numPushedRays();
        if (!numrays) {
            return;
        }

        rs.tracePushedRaysOcclusion(lightsurf->modelinfo, CHANNEL_MASK_DEFAULT);

        lightmap_t *lightmap = nullptr;
        for (size_t j = 0; j < numrays; j++) {
            if (rs.getPushedRayOccluded(j))
                continue;

            if (!lightmap) {
                lightmap = Lightmap_ForStyle(lightmaps, batched_style, lightsurf);
            }

            const ray_io &ray = rs.getRay(j);
            const int i = ray.index;
            qvec3f indirect = rs.getPushedRayColor(j);

            // Use dirt scaling on the surface lighting.
            indirect *= lightsurf->samples[i].dirtscale_default;

            lightsample_t &sample = lightmap->samples[i];
            sample.color += indirect;
            lightmap->bounce_color += indirect;
        }

        if (lightmap) {
            Lightmap_Save(bsp, lightmaps, lightsurf, lightmap, batched_style);
        }
        rs.clearPushedRays();
    };

    auto process_vpl = [&](const lightsurf_t *surf_ptr, const surfacelight_t &vpl,
                           const surfacelight_t::per_style_t &vpl_setting, const aabb3f &pb, float max_cull_dist,
                           float point_max_dist) {
        // Fast squared-distance reject before PVS / exact sphere cull
        if (std::isfinite(max_cull_dist)) {
            const float thresh = max_cull_dist - lightsurf->extents.radius;
            if (thresh <= 0.0f) {
                return;
            }
            const qvec3f d = qvec3f(lightsurf->extents.origin) - vpl.pos;
            if (qv::length2(d) >= thresh * thresh) {
                return;
            }
        }

        const bool has_pt_dist = std::isfinite(point_max_dist);
        const float point_max_dist_sq = has_pt_dist ? (point_max_dist * point_max_dist) : FLT_MAX;

        if (use_vis_cull && SurfaceLight_VisCull(lightsurf, surf_ptr)) {
            return;
        }

        // Exact conservative half-space plane culling for directional VPLs
        const bool omni = vpl_setting.omnidirectional;
        float eps_thresh = 0.0f;
        float max_s_along_vn = 0.0f;
        if (!omni) {
            const qvec3f pb_center = (pb.mins() + pb.maxs()) * 0.5f;
            const float pb_half_diag = qv::length(pb.maxs() - pb.mins()) * 0.5f;
            const float max_dist = std::max(0.01f, qv::length(sb_center - pb_center) + sb_half_diag + pb_half_diag);
            eps_thresh = -LIGHT_ANGLE_EPSILON * max_dist - 1e-4f;

            // Check if all samples on lightsurf are strictly behind the VPL's emitting plane (dp1 < -eps)
            max_s_along_vn = AabbSupportMax(sb, vpl.surfnormal);
            const float min_p = AabbSupportMin(pb, vpl.surfnormal);
            if (max_s_along_vn - min_p < eps_thresh) {
                return;
            }

            // Check if all VPL points are strictly behind lightsurf's receiving plane (dp2 < -eps)
            if (check_surf_plane) {
                const float max_p_sn = AabbSupportMax(pb, sn);
                if (max_p_sn - min_s_along_sn < eps_thresh) {
                    return;
                }
            }
        }

        if (SurfaceLight_SphereCull(&vpl, lightsurf, vpl_setting, surflight_gate, hotspot_clamp)) {
            return;
        }

        const int style = vpl_setting.style;
        if (rs.numPushedRays() > 0 && (!batch_small_vpl || style != batched_style)) {
            flush_batch();
        }
        batched_style = style;

        const bool rescale = vpl_setting.rescale;
        const float scale_atten = scaledist * vpl_setting.atten;
        const float base_scale = (omni ? sky_scale : standard_scale);
        const qvec3f color_intensity = vpl_setting.color * (vpl_setting.intensity * base_scale);
        const qvec3f &vpl_norm = vpl.surfnormal;

        for (size_t c = 0; c < vpl.points.size(); c++) {
            const qvec3f &pos = vpl.points[c];

            if (has_pt_dist && AabbMinDistSq(sb, pos) >= point_max_dist_sq) {
                continue;
            }
            if (!omni) {
                if (max_s_along_vn - qv::dot(pos, vpl_norm) < eps_thresh) {
                    continue;
                }
                if (check_surf_plane && (qv::dot(pos, sn) - min_s_along_sn) < eps_thresh) {
                    continue;
                }
            }

            for (size_t k = 0; k < cs_count; k++) {
                const compact_sample_t &sample = cs_ptr[k];

                qvec3f dir = sample.point - pos;
                const float raw_len_sq = qv::length2(dir);
                if (raw_len_sq >= point_max_dist_sq) {
                    continue;
                }
                const float dist = std::max(0.01f, std::sqrt(raw_len_sq));
                dir /= dist;

                float dotProductFactor;
                const float dp2_raw = use_normal ? -qv::dot(dir, sample.normal) : 1.0f;

                if (!omni) {
                    float dp1 = qv::dot(vpl_norm, dir);
                    if (dp1 < -LIGHT_ANGLE_EPSILON || dp2_raw < -LIGHT_ANGLE_EPSILON)
                        continue;

                    float dp2 = dp2_raw;
                    if (rescale) {
                        dp1 = 0.5f + dp1 * 0.5f;
                        dp2 = 0.5f + dp2 * 0.5f;
                    }
                    dotProductFactor = dp1 * dp2;
                } else {
                    dotProductFactor = dp2_raw * 0.5f;
                }

                if (dotProductFactor <= 0.0f) {
                    continue;
                }

                const float eval_dist = omni ? (dist + skydist) : dist;
                const float d_clamped = std::max(scale_atten * eval_dist, hotspot_clamp);
                const float inv_d2 = dotProductFactor / (d_clamped * d_clamped);
                const qvec3f indirect = color_intensity * inv_d2;

                if (!qv::gate(indirect, surflight_gate)) {
                    rs.pushRay(sample.index, pos, dir, dist, &indirect);
                }
            }

            if (!batch_small_vpl || rs.numPushedRays() >= 64) {
                flush_batch();
            }
        }
        // Flush per-VPL unless face is tiny (< 4 samples), preserving Embree packet origin coherence
        if (cs_count >= 4 && rs.numPushedRays() > 0) {
            flush_batch();
        }
    };

    if (active_vpl_accel.built && active_vpl_accel.bounce_depth == bounce_depth &&
        active_vpl_accel.standard_scale == standard_scale && active_vpl_accel.sky_scale == sky_scale &&
        active_vpl_accel.hotspot_clamp == hotspot_clamp) {
        const aabb3f qbox = active_vpl_accel.query_uses_rays_bounds ? (sb + lightsurf->extents.bounds) : sb;
        active_vpl_accel.bvh.query_box(qbox, [&](const compact_vpl_t &cv) {
            if (cv.query_bounds.disjoint(qbox)) {
                return;
            }
            process_vpl(cv.surf, *cv.surf->vpl, *cv.style, cv.points_bounds, cv.max_cull_dist, cv.point_max_dist);
        });
        for (const compact_vpl_t &cv : active_vpl_accel.unbounded) {
            process_vpl(cv.surf, *cv.surf->vpl, *cv.style, cv.points_bounds, cv.max_cull_dist, cv.point_max_dist);
        }
    } else {
        for (const auto &surf_ptr : EmissiveLightSurfaces()) {
            const auto &vpl = *surf_ptr->vpl;
            aabb3f pb;
            for (const qvec3f &pt : vpl.points) {
                pb += pt;
            }
            for (const auto &vpl_setting : vpl.styles) {
                if (vpl_setting.bounce_level != bounce_depth)
                    continue;
                process_vpl(surf_ptr, vpl, vpl_setting, pb, std::numeric_limits<float>::infinity(),
                    std::numeric_limits<float>::infinity());
            }
        }
    }

    flush_batch();
}

static void // mxd
LightPoint_SurfaceLight(const mbsp_t *bsp, const std::vector<uint8_t> *pvs, raystream_occlusion_t &rs, bool bounce,
    float standard_scale, float sky_scale, float hotspot_clamp, const qvec3f &surfpoint, lightgrid_samples_t &result)
{
    const settings::worldspawn_keys &cfg = light_options;
    const float surflight_gate = light_options.emissivequality.value() == emissivequality_t::HIGH ? 0 : 0.01f;

    for (const auto &surf : EmissiveLightSurfaces()) {
        const surfacelight_t &vpl = *surf->vpl;

        if (SurfaceLight_VisCull(pvs, surf)) {
            continue;
        }

        for (int c = 0; c < vpl.points.size(); c++) {
            // 1 ray
            for (auto &vpl_settings : vpl.styles) {
                if (vpl_settings.bounce_level.has_value() != bounce)
                    continue;

                qvec3f pos = vpl.points[c];
                qvec3f dir = surfpoint - pos;
                float dist = qv::length(dir);

                if (dist == 0.0f)
                    dir = {0, 0, 1};
                else
                    dir /= dist;

                qvec3f indirect{};

                rs.clearPushedRays();

                indirect = GetSurfaceLighting(
                    cfg, vpl, vpl_settings, dir, dist, qvec3f(), false, standard_scale, sky_scale, hotspot_clamp);

                if (!qv::gate(indirect, surflight_gate)) { // Each point contributes very little to the final result
                    rs.pushRay(0, pos, dir, dist, &indirect);
                }

                if (!rs.numPushedRays())
                    continue;

                rs.tracePushedRaysOcclusion(nullptr, CHANNEL_MASK_DEFAULT);

                const int numrays = rs.numPushedRays();
                for (int j = 0; j < numrays; j++) {
                    if (rs.getPushedRayOccluded(j))
                        continue;

                    qvec3f indirect = rs.getPushedRayColor(j);

                    // Q_assert(!std::isnan(indirect[0]));

                    result.add(indirect, vpl_settings.style, -dir, 1.0f);
                }
            }
        }
    }
}

static void LightFace_OccludedDebug(const mbsp_t *bsp, lightsurf_t *lightsurf, lightmapdict_t *lightmaps)
{
    Q_assert(light_options.debugmode == debugmodes::debugoccluded);

    /* use a style 0 light map */
    lightmap_t *lightmap = Lightmap_ForStyle(lightmaps, 0, lightsurf);

    /* Overwrite each point, red=occluded, green=ok */
    for (int i = 0; i < lightsurf->samples.size(); i++) {
        auto &surf_sample = lightsurf->samples[i];
        lightsample_t &sample = lightmap->samples[i];
        if (surf_sample.occluded) {
            sample.color = {255, 0, 0};
        } else {
            sample.color = {0, 255, 0};
        }
        // N.B.: Mark it as un-occluded now, to disable special handling later in the -extra/-extra4 downscaling code
        surf_sample.occluded = false;
    }

    Lightmap_Save(bsp, lightmaps, lightsurf, lightmap, 0);
}

static void LightFace_DebugNeighbours(const mbsp_t *bsp, lightsurf_t *lightsurf, lightmapdict_t *lightmaps)
{
    Q_assert(light_options.debugmode == debugmodes::debugneighbours);

    /* use a style 0 light map */
    lightmap_t *lightmap = Lightmap_ForStyle(lightmaps, 0, lightsurf);

    //    std::vector<neighbour_t> neighbours = NeighbouringFaces_new(lightsurf->bsp, BSP_GetFace(lightsurf->bsp,
    //    dump_facenum)); bool found = false; for (auto &f : neighbours) {
    //        if (f.face == lightsurf->face)
    //            found = true;
    //    }

    bool has_sample_on_dumpface = false;
    for (int i = 0; i < lightsurf->samples.size(); i++) {
        if (lightsurf->samples[i].realfacenum == dump_facenum) {
            has_sample_on_dumpface = true;
            break;
        }
    }

    /* Overwrite each point */
    for (int i = 0; i < lightsurf->samples.size(); i++) {
        lightsample_t &sample = lightmap->samples[i];
        const int sample_face = lightsurf->samples[i].realfacenum;

        if (sample_face == dump_facenum) {
            /* Red - the sample is on the selected face */
            sample.color = {255, 0, 0};
        } else if (has_sample_on_dumpface) {
            /* Green - the face has some samples on the selected face */
            sample.color = {0, 255, 0};
        } else {
            sample.color = {};
        }
        // N.B.: Mark it as un-occluded now, to disable special handling later in the -extra/-extra4 downscaling code
        lightsurf->samples[i].occluded = false;
    }

    Lightmap_Save(bsp, lightmaps, lightsurf, lightmap, 0);
}

/* Dirtmapping borrowed from q3map2, originally by RaP7oR */

constexpr size_t DIRT_NUM_ANGLE_STEPS = 16;
constexpr size_t DIRT_NUM_ELEVATION_STEPS = 3;
constexpr size_t DIRT_NUM_VECTORS = (DIRT_NUM_ANGLE_STEPS * DIRT_NUM_ELEVATION_STEPS);

static qvec3f dirtVectors[DIRT_NUM_VECTORS];
int numDirtVectors = 0;

/*
 * ============
 * SetupDirt
 *
 * sets up dirtmap (ambient occlusion)
 * ============
 */
void SetupDirt(settings::worldspawn_keys &cfg)
{
    // check if needed

    if (!cfg.dirt.value() && cfg.dirt.get_source() == settings::source::COMMANDLINE) {
        // HACK: "-dirt 0" disables all dirtmapping even if we would otherwise use it.
        dirt_in_use = false;
        return;
    }

    if (cfg.dirt.value() || cfg.minlight_dirt.value() || cfg.sunlight_dirt.boolValue() ||
        cfg.sunlight2_dirt.boolValue()) {
        dirt_in_use = true;
    }

    if (!dirt_in_use) {
        // check entities, maybe only a few lights use it
        for (const auto &light : GetLights()) {
            if (light->dirt.boolValue()) {
                dirt_in_use = true;
                break;
            }
        }
    }

    if (!dirt_in_use) {
        // dirtmapping is not used by this map.
        return;
    }

    /* note it */
    logging::funcheader();

    /* calculate angular steps */
    constexpr float angleStep = (float)DEG2RAD(360.0f / DIRT_NUM_ANGLE_STEPS);
    const float elevationStep = (float)DEG2RAD(cfg.dirtangle.value() / DIRT_NUM_ELEVATION_STEPS);

    /* iterate angle */
    float angle = 0.0f;
    numDirtVectors = 0;
    for (int i = 0; i < DIRT_NUM_ANGLE_STEPS; i++, angle += angleStep) {
        /* iterate elevation */
        float elevation = elevationStep * 0.5f;
        for (int j = 0; j < DIRT_NUM_ELEVATION_STEPS; j++, elevation += elevationStep) {
            dirtVectors[numDirtVectors][0] = sin(elevation) * cos(angle);
            dirtVectors[numDirtVectors][1] = sin(elevation) * sin(angle);
            dirtVectors[numDirtVectors][2] = cos(elevation);
            numDirtVectors++;
        }
    }

    /* emit some statistics */
    logging::print("{:9} dirtmap vectors\n", numDirtVectors);
}

// from q3map2
inline qvec3f TransformToTangentSpace(
    const qvec3f &normal, const qvec3f &myUp, const qvec3f &myRt, const qvec3f &inputvec)
{
    return myRt * inputvec[0] + myUp * inputvec[1] + normal * inputvec[2];
}

// from q3map2
inline qvec3f GetDirtVector(const settings::worldspawn_keys &cfg, int i)
{
    Q_assert(i < numDirtVectors);

    if (cfg.dirtmode.value() == 1) {
        /* get random vector */
        float angle = Random() * DEG2RAD(360.0f);
        float elevation = Random() * DEG2RAD(cfg.dirtangle.value());
        return {cos(angle) * sin(elevation), sin(angle) * sin(elevation), cos(elevation)};
    }

    return dirtVectors[i];
}

/*
 * ============
 * LightFace_CalculateDirt
 * ============
 */
static void LightFace_CalculateDirt(lightsurf_t *lightsurf)
{
    const settings::worldspawn_keys &cfg = *lightsurf->cfg;

    Q_assert(dirt_in_use);

    const size_t num_samples = lightsurf->samples.size();

    if (lightsurf->nodirt) {
        for (size_t i = 0; i < num_samples; i++) {
            lightsurf->samples[i].occlusion = 0.0f;
            lightsurf->samples[i].dirtscale_default = 1.0f;
        }
        return;
    }

    size_t unoccluded_count = 0;
    qvec3f first_normal{};
    bool uniform_normal = true;
    for (size_t i = 0; i < num_samples; i++) {
        lightsurf->samples[i].occlusion = 0.0f;
        lightsurf->samples[i].dirtscale_default = 1.0f;
        if (!lightsurf->samples[i].occluded) {
            if (unoccluded_count == 0) {
                first_normal = lightsurf->samples[i].normal;
            } else if (uniform_normal && lightsurf->samples[i].normal != first_normal) {
                uniform_normal = false;
            }
            unoccluded_count++;
        }
    }

    if (unoccluded_count == 0) {
        const float occ_dirt = Dirt_GetScaleFactor(cfg, 1.0f, nullptr, 0.0f, lightsurf);
        for (size_t i = 0; i < num_samples; i++) {
            lightsurf->samples[i].occlusion = 1.0f;
            lightsurf->samples[i].dirtscale_default = occ_dirt;
        }
        return;
    }

    const float dirtdepth = cfg.dirtdepth.value();
    const bool random_mode = (cfg.dirtmode.value() == 1);

    qvec3f uniform_up{}, uniform_rt{};
    thread_local static std::vector<qvec3f> myUps, myRts;

    if (uniform_normal) {
        const auto [tangent, bitangent] = qv::MakeTangentAndBitangentUnnormalized(first_normal);
        uniform_up = qv::normalize(tangent);
        uniform_rt = qv::normalize(bitangent);
    } else {
        myUps.resize(num_samples);
        myRts.resize(num_samples);
        for (size_t i = 0; i < num_samples; i++) {
            if (lightsurf->samples[i].occluded)
                continue;
            const auto [tangent, bitangent] = qv::MakeTangentAndBitangentUnnormalized(lightsurf->samples[i].normal);
            myUps[i] = qv::normalize(tangent);
            myRts[i] = qv::normalize(bitangent);
        }
    }

    raystream_intersection_t &rs = intersection_stream;

    auto accumulate_results = [&]() {
        const size_t n = rs.numPushedRays();
        for (size_t k = 0; k < n; k++) {
            const ray_io &ray = rs.getRay(k);
            const int i = ray.index;
            if (rs.getPushedRayHitType(k) == hittype_t::SOLID) {
                const float dist = rs.getPushedRayHitDist(k);
                lightsurf->samples[i].occlusion += std::min(dirtdepth, dist);
            } else {
                lightsurf->samples[i].occlusion += dirtdepth;
            }
        }
    };

    if (unoccluded_count < 8) {
        // Batch dirt vectors for small faces so they fill 8-wide Embree SIMD packets
        rs.clearPushedRays();
        for (int j = 0; j < numDirtVectors; j++) {
            if (uniform_normal && !random_mode) {
                const qvec3f dir = TransformToTangentSpace(first_normal, uniform_up, uniform_rt, dirtVectors[j]);
                for (size_t i = 0; i < num_samples; i++) {
                    const auto &sample = lightsurf->samples[i];
                    if (sample.occluded)
                        continue;
                    rs.pushRay(static_cast<int>(i), sample.point, dir, dirtdepth);
                }
            } else {
                for (size_t i = 0; i < num_samples; i++) {
                    const auto &sample = lightsurf->samples[i];
                    if (sample.occluded)
                        continue;
                    const qvec3f dirtvec = GetDirtVector(cfg, j);
                    const qvec3f dir = uniform_normal
                                           ? TransformToTangentSpace(first_normal, uniform_up, uniform_rt, dirtvec)
                                           : TransformToTangentSpace(sample.normal, myUps[i], myRts[i], dirtvec);
                    rs.pushRay(static_cast<int>(i), sample.point, dir, dirtdepth);
                }
            }
            if (rs.numPushedRays() >= 64) {
                rs.tracePushedRaysIntersection(lightsurf->modelinfo, lightsurf->object_channel_mask);
                accumulate_results();
                rs.clearPushedRays();
            }
        }
        if (rs.numPushedRays() > 0) {
            rs.tracePushedRaysIntersection(lightsurf->modelinfo, lightsurf->object_channel_mask);
            accumulate_results();
        }
    } else {
        // Larger faces already fill 8-wide packets with 100% parallel rays per dirt vector
        for (int j = 0; j < numDirtVectors; j++) {
            rs.clearPushedRays();
            if (uniform_normal && !random_mode) {
                const qvec3f dir = TransformToTangentSpace(first_normal, uniform_up, uniform_rt, dirtVectors[j]);
                for (size_t i = 0; i < num_samples; i++) {
                    const auto &sample = lightsurf->samples[i];
                    if (sample.occluded)
                        continue;
                    rs.pushRay(static_cast<int>(i), sample.point, dir, dirtdepth);
                }
            } else {
                for (size_t i = 0; i < num_samples; i++) {
                    const auto &sample = lightsurf->samples[i];
                    if (sample.occluded)
                        continue;
                    const qvec3f dirtvec = GetDirtVector(cfg, j);
                    const qvec3f dir = uniform_normal
                                           ? TransformToTangentSpace(first_normal, uniform_up, uniform_rt, dirtvec)
                                           : TransformToTangentSpace(sample.normal, myUps[i], myRts[i], dirtvec);
                    rs.pushRay(static_cast<int>(i), sample.point, dir, dirtdepth);
                }
            }
            rs.tracePushedRaysIntersection(lightsurf->modelinfo, lightsurf->object_channel_mask);
            accumulate_results();
        }
    }

    // process the results.
    const float inv_count_depth = 1.0f / (static_cast<float>(numDirtVectors) * dirtdepth);
    for (size_t i = 0; i < num_samples; i++) {
        if (lightsurf->samples[i].occluded) {
            lightsurf->samples[i].occlusion = 1.0f;
        } else {
            lightsurf->samples[i].occlusion = 1.0f - (lightsurf->samples[i].occlusion * inv_count_depth);
        }
        lightsurf->samples[i].dirtscale_default =
            Dirt_GetScaleFactor(cfg, lightsurf->samples[i].occlusion, nullptr, 0.0f, lightsurf);
    }
}

/**
 * Same as above LightFace_ScaleAndClamp, but for lightgrid
 * TODO: share code with above
 */
static void LightPoint_ScaleAndClamp(qvec3f &color)
{
    const settings::worldspawn_keys &cfg = light_options;

    /* Fix any negative values */
    color = qv::max(color, {0});

    // before any other scaling, apply maxlight
    if (cfg.maxlight.value()) {
        float maxcolor = qv::max(color);
        // FIXME: for colored lighting, this doesn't seem to generate the right values...
        float maxval = cfg.maxlight.value() * 2.0f;

        if (maxcolor > maxval) {
            color *= (maxval / maxcolor);
        }
    }

    /* Scale and handle gamma adjustment */
    color *= cfg.rangescale.value();

    if (cfg.lightmapgamma.value() != 1.0f) {
        for (auto &c : color) {
            c = pow(c / 255.0f, 1.0f / cfg.lightmapgamma.value()) * 255.0f;
        }
    }
}

static void LightPoint_ScaleAndClamp(lightgrid_samples_t &result)
{
    for (auto &sample : result.samples_by_style) {
        if (sample.used) {
            for (qvec3f &color : sample.colors) {
                LightPoint_ScaleAndClamp(color);
            }
            LightPoint_ScaleAndClamp(sample.undirectional_color);
        }
    }
}

#if 0
static void WritePPM(const fs::path &fname, int width, int height, const uint8_t *rgbdata)
{
    qfile_t file = SafeOpenWrite(fname);

    // see: http://netpbm.sourceforge.net/doc/ppm.html
    ewt::print(file.get(), "P6 {} {} 255 ", width, height);
    int bytes = width * height * 3;
    Q_assert(bytes == SafeWrite(file, rgbdata, bytes));
}

static void DumpFullSizeLightmap(const mbsp_t *bsp, const lightsurf_t *lightsurf)
{
    const lightmap_t *lm = Lightmap_ForStyle_ReadOnly(lightsurf, 0);
    if (lm != nullptr) {
        int fnum = Face_GetNum(bsp, lightsurf->face);

        std::vector<uint8_t> rgbdata;
        for (int i = 0; i < lightsurf->numpoints; i++) {
            const qvec3f &color = lm->samples[i].color;
            for (int j = 0; j < 3; j++) {
                int intval = static_cast<int>(clamp(color[j], 0.0, 255.0));
                rgbdata.push_back(static_cast<uint8_t>(intval));
            }
        }

        const int oversampled_width = (lightsurf->texsize[0] + 1) * settings::extra.value();
        const int oversampled_height = (lightsurf->texsize[1] + 1) * settings::extra.value();

        Q_assert(lightsurf->numpoints == (oversampled_height * oversampled_width));

        WritePPM(fmt::format("face{:04}.ppm", fnum), oversampled_width, oversampled_height, rgbdata.data());
    }
}

static void DumpGLMVector(std::string fname, std::vector<qvec3f> vec, int width, int height)
{
    std::vector<uint8_t> rgbdata;
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            const qvec3f &sample = vec.at((y * width) + x);
            for (int j = 0; j < 3; j++) {
                int intval = static_cast<int>(clamp(sample[j], 0.0f, 255.0f));
                rgbdata.push_back(static_cast<uint8_t>(intval));
            }
        }
    }
    Q_assert(rgbdata.size() == (width * height * 3));
    WritePPM(fname, width, height, rgbdata.data());
}

static void DumpDownscaledLightmap(const mbsp_t *bsp, const mface_t *face, int w, int h, const qvec3f *colors)
{
    int fnum = Face_GetNum(bsp, face);

    std::vector<uint8_t> rgbdata;
    for (int i = 0; i < (w * h); i++) {
        for (int j = 0; j < 3; j++) {
            int intval = static_cast<int>(clamp(colors[i][j], 0.0, 255.0));
            rgbdata.push_back(static_cast<uint8_t>(intval));
        }
    }

    WritePPM(fmt::format("face-small{:04}.ppm", fnum), w, h, rgbdata.data());
}
#endif

// check if the given face can actually store luxel data
bool Face_IsLightmapped(const mbsp_t *bsp, const mface_t *face)
{
    const mtexinfo_t *texinfo = Face_Texinfo(bsp, face);

    if (texinfo == nullptr) {
        return false;
    }

    const char *texname = Face_TextureName(bsp, face);

    return bsp->loadversion->game->surf_is_lightmapped(texinfo->flags, texname,
        light_options.q2rtx.value() &&
            bsp->loadversion->game->id == GAME_QUAKE_II, // FIXME: move to own config option. -light_nodraw?
        light_options.lightgrid.value());
}

// check if the given face can actually emit light
bool Face_IsEmissive(const mbsp_t *bsp, const mface_t *face)
{
    const mtexinfo_t *texinfo = Face_Texinfo(bsp, face);

    if (texinfo == nullptr) {
        return false;
    }

    const char *texname = Face_TextureName(bsp, face);

    return bsp->loadversion->game->surf_is_emissive(texinfo->flags, texname);
}

lightsurf_t CreateLightmapSurface(const mbsp_t *bsp, const mface_t *face, const facesup_t *facesup,
    const bspx_decoupled_lm_perface *facesup_decoupled, const settings::worldspawn_keys &cfg)
{
    /* Find the correct model offset */
    const modelinfo_t *modelinfo = ModelInfoForFace(bsp, Face_GetNum(bsp, face));
    if (modelinfo == nullptr) {
        return {};
    }

    /* don't bother with degenerate faces */
    if (face->numedges < 3)
        return {};

    // if we don't have a lightmap or emissive, we're done
    if (!Face_IsEmissive(bsp, face) && !Face_IsLightmapped(bsp, face)) {
        return {};
    }

    return Lightsurf_Init(modelinfo, cfg, face, bsp, facesup, facesup_decoupled);
}

static void LightFace_EntityList(const mbsp_t *bsp, const entity_light_accel_t &accel,
    const std::vector<const light_t *> &fallback_lights, lightsurf_t *lightsurf, lightmapdict_t *lightmaps)
{
    if (lightsurf->unoccluded_count == 0) {
        return;
    }

    raystream_occlusion_t &rs = occlusion_stream;
    rs.clearPushedRays();
    int batched_style = INVALID_LIGHTSTYLE;
    int batched_shadowmask = CHANNEL_MASK_DEFAULT;

    if (!accel.built) {
        for (const light_t *entity : fallback_lights) {
            LightFace_EntityPush(bsp, entity, lightsurf, lightmaps, rs, batched_style, batched_shadowmask, false);
        }
        LightFace_FlushEntityBatch(bsp, lightsurf, lightmaps, rs, batched_style, batched_shadowmask);
        return;
    }

    const bool use_vis_cull = (light_options.visapprox.value() == visapprox_t::VIS);
    const bool check_plane = (!lightsurf->curved && !lightsurf->twosided);
    const qplane3f &plane = lightsurf->plane;
    const int32_t obj_mask = lightsurf->object_channel_mask;

    if (!accel.bvh.empty()) {
        accel.bvh.query_box(lightsurf->sample_bounds, [&](const compact_entity_light_t &cl) {
            if (!(cl.light_channel_mask & obj_mask)) {
                return;
            }
            if (use_vis_cull && cl.default_channels && VisCullBit(lightsurf, cl.vis_bit)) {
                return;
            }
            if (check_plane && !cl.bleed && plane.distance_to(cl.origin) < 0.0f) {
                return;
            }
            if (cl.query_bounds.disjoint(lightsurf->sample_bounds)) {
                return;
            }
            LightFace_EntityPush(bsp, cl.entity, lightsurf, lightmaps, rs, batched_style, batched_shadowmask, true);
        });
    }

    for (const light_t *entity : accel.unbounded) {
        LightFace_EntityPush(bsp, entity, lightsurf, lightmaps, rs, batched_style, batched_shadowmask, false);
    }

    LightFace_FlushEntityBatch(bsp, lightsurf, lightmaps, rs, batched_style, batched_shadowmask);
}

/*
 * ============
 * LightFace
 * ============
 */
void DirectLightFace(const mbsp_t *bsp, lightsurf_t &lightsurf, const settings::worldspawn_keys &cfg)
{
    auto face = lightsurf.face;
    const modelinfo_t *modelinfo = lightsurf.modelinfo;

    lightmapdict_t *lightmaps = &lightsurf.lightmapsByStyle;

    /* calculate dirt (ambient occlusion) but don't use it yet */
    if (dirt_in_use && (light_options.debugmode != debugmodes::phong))
        LightFace_CalculateDirt(&lightsurf);

    /*
     * The lighting procedure is: cast all positive lights, fix
     * minlight levels, then cast all negative lights. Finally, we
     * clamp any values that may have gone negative.
     */

    if (light_options.debugmode == debugmodes::none && lightsurf.unoccluded_count > 0) {
#if 0
        total_samplepoints += lightsurf.samples.size();
#endif

        const surfflags_t &extended_flags = extended_texinfo_flags[face->texinfo];

        /* positive lights */
        if (!(modelinfo->lightignore.value() || extended_flags.light_ignore)) {
            LightFace_EntityList(bsp, pos_light_accel, GetPositiveLights(), &lightsurf, lightmaps);
            LightFace_SkyList(bsp, GetPositiveSuns(), &lightsurf, lightmaps);

            // mxd. Add surface lights...
            // FIXME: negative surface lights
            if (!EmissiveLightSurfaces().empty()) {
                LightFace_SurfaceLight(bsp, &lightsurf, lightmaps, std::nullopt, cfg.surflightscale.value(),
                    cfg.surflightskyscale.value(), 16.0f);
            }
        }

        if (!GetLocalMinLights().empty()) {
            LightFace_LocalMin(bsp, face, &lightsurf, lightmaps);
        }
    }

    /* replace lightmaps with AO for debugging */
    if (light_options.debugmode == debugmodes::dirt)
        LightFace_DirtDebug(bsp, &lightsurf, lightmaps);

    if (light_options.debugmode == debugmodes::phong)
        LightFace_PhongDebug(bsp, &lightsurf, lightmaps);

    if (light_options.debugmode == debugmodes::debugoccluded)
        LightFace_OccludedDebug(bsp, &lightsurf, lightmaps);

    if (light_options.debugmode == debugmodes::debugneighbours)
        LightFace_DebugNeighbours(bsp, &lightsurf, lightmaps);
}

/*
 * ============
 * IndirectLightFace
 * ============
 */
void IndirectLightFace(
    const mbsp_t *bsp, lightsurf_t &lightsurf, const settings::worldspawn_keys &cfg, size_t bounce_depth)
{
    auto face = lightsurf.face;
    const modelinfo_t *modelinfo = lightsurf.modelinfo;
    lightmapdict_t *lightmaps = &lightsurf.lightmapsByStyle;

    if (light_options.debugmode == debugmodes::none) {
        const surfflags_t &extended_flags = extended_texinfo_flags[face->texinfo];

        /* positive lights */
        if (!(modelinfo->lightignore.value() || extended_flags.light_ignore)) {

            /* add bounce lighting */
            // note: scale here is just to keep it close-ish to the old code
            LightFace_SurfaceLight(bsp, &lightsurf, lightmaps, bounce_depth, cfg.bouncescale.value() * 0.5,
                cfg.bouncescale.value(), 128.0f);
        }
    }
}

/*
 * ============
 * PostProcessLightFace
 * ============
 */
void PostProcessLightFace(const mbsp_t *bsp, lightsurf_t &lightsurf, const settings::worldspawn_keys &cfg)
{
    auto face = lightsurf.face;
    const modelinfo_t *modelinfo = lightsurf.modelinfo;

    lightmapdict_t *lightmaps = &lightsurf.lightmapsByStyle;

    if (light_options.debugmode == debugmodes::none) {
#if 0
        total_samplepoints += lightsurf.samples.size();
#endif

        const surfflags_t &extended_flags = extended_texinfo_flags[face->texinfo];

        float minlight = 0;
        qvec3f minlight_color;

        // first, check for global minlight; this only affects style 0
        if (lightsurf.minlight > cfg.minlight.value()) {
            minlight = lightsurf.minlight;
            minlight_color = lightsurf.minlight_color;
        } else {
            minlight = cfg.minlight.value();
            minlight_color = cfg.minlight_color.value();
        }

        if (minlight) {
            LightFace_Min(bsp, face, minlight_color, minlight, &lightsurf, lightmaps, 0);
        }

        if (lightsurf.vpl) {
            if (auto value = IsSurfaceLitFace(bsp, face)) {
                auto *entity = std::get<3>(value.value());
                float surface_minlight_scale = entity ? entity->surflight_minlight_scale.value() : 1.f;
                surface_minlight_scale *= lightsurf.surflight_minlight_scale;

                if (surface_minlight_scale > 0) {
                    minlight = std::get<0>(value.value()) * surface_minlight_scale;
                    minlight_color = std::get<2>(value.value());
                    LightFace_Min(
                        bsp, face, minlight_color, minlight, &lightsurf, lightmaps, std::get<1>(value.value()));
                }
            }
        }

        if (!modelinfo->isWorld()) {
            LightFace_AutoMin(bsp, face, &lightsurf, lightmaps);
        }

        /* negative lights */
        if (!(modelinfo->lightignore.value() || extended_flags.light_ignore) && lightsurf.unoccluded_count > 0) {
            LightFace_EntityList(bsp, neg_light_accel, GetNegativeLights(), &lightsurf, lightmaps);
            LightFace_SkyList(bsp, GetNegativeSuns(), &lightsurf, lightmaps);
        }
    }

    if (light_options.debugmode == debugmodes::mottle)
        LightFace_DebugMottle(bsp, &lightsurf, lightmaps);
}
// lightgrid

void lightgrid_samples_t::add(const qvec3f &color, int style, const qvec3f &grid_to_light_dir, float anglescale)
{
    for (auto &sample : samples_by_style) {
        if (!sample.used) {
            // allocate new style
            sample.used = true;
            sample.style = style;

            sample.add(color, grid_to_light_dir, anglescale);
            return;
        }

        if (sample.style == style) {
            // found matching style
            sample.add(color, grid_to_light_dir, anglescale);
            return;
        }
    }

    // uncommon case: all slots are used, but we didn't find a matching style
    // drop the style with the lowest brightness

    int min_brightness_index = 0;
    float min_brightness = FLT_MAX;

    for (int i = 0; i < samples_by_style.size(); ++i) {
        float i_brightness = samples_by_style[i].brightness();
        if (i_brightness < min_brightness) {
            min_brightness_index = i;
            min_brightness = i_brightness;
        }
    }

    // overwrite the sample at min_brightness_index
    auto &target = samples_by_style[min_brightness_index];
    target = lightgrid_sample_t(); // clear it
    target.used = true;
    target.style = style;

    target.add(color, grid_to_light_dir, anglescale);
}

qvec3b lightgrid_sample_t::round_to_int() const
{
    return ::round_to_int(undirectional_color);
}

qvec3b lightgrid_sample_t::round_to_int(int side) const
{
    return ::round_to_int(colors[side]);
}

qvec3b round_to_int(const qvec3f &color)
{
    return qvec3b{std::clamp((int)round(color[0]), 0, 255), std::clamp((int)round(color[1]), 0, 255),
        std::clamp((int)round(color[2]), 0, 255)};
}

float lightgrid_sample_t::brightness() const
{
    float total = 0.0f;
    for (const qvec3f &c : colors)
        for (int i = 0; i < 3; ++i)
            total += c[i];
    return total / 18.0f; // 3 components * 6 cube sides
}

void lightgrid_sample_t::add(const qvec3f &color, const qvec3f &grid_to_light_dir, float anglescale)
{
    float max_angle_coefficient = 0.0f;

    for (int i = 0; i < 6; ++i) {
        const qvec3f &cube_normal = BSPX_LIGHTGRIDS_NORMAL_ORDER[i];

        float dp = qv::dot(cube_normal, grid_to_light_dir);
        if (dp < 0)
            continue;

        float angle_coefficient = mix(1.0f, dp, anglescale);
        colors[i] += color * angle_coefficient;

        max_angle_coefficient = std::max(max_angle_coefficient, angle_coefficient);
    }

    // for backwards compat, update undirectional_color
    undirectional_color += color * max_angle_coefficient;
}

int lightgrid_samples_t::used_styles() const
{
    int used = 0;
    for (auto &sample : samples_by_style) {
        if (sample.used) {
            used++;
        } else {
            break;
        }
    }
    return used;
}

bspx_lightgrid_samples_t lightgrid_samples_t::to_bspx_lightgrid_samples() const
{
    bspx_lightgrid_samples_t sample_out;

    if (occluded) {
        sample_out.occluded = true;
        return sample_out;
    }

    for (int i = 0; i < used_styles(); ++i) {
        sample_out.insert(bspx_lightgrid_sample_t{
            .color = samples_by_style[i].round_to_int(),
            .style = static_cast<uint8_t>(samples_by_style[i].style),
        });
    }

    return sample_out;
}

lightgrids_sampleset_t lightgrid_samples_t::to_lightgrids_sampleset_t() const
{
    lightgrids_sampleset_t sample_out;

    if (occluded) {
        sample_out.occluded = true;
        return sample_out;
    }

    for (int i = 0; i < used_styles(); ++i) {
        lightgrids_sample_t samp;

        for (int j = 0; j < 6; ++j) {
            samp.colors[j] = samples_by_style[i].round_to_int(j);
        }
        samp.style = static_cast<uint8_t>(samples_by_style[i].style);

        sample_out.insert(samp);
    }

    return sample_out;
}

lightgrid_samples_t CalcLightgridAtPoint(const mbsp_t *bsp, const qvec3f &world_point)
{
    // TODO: use more than 1 ray for better performance
    raystream_occlusion_t rs(1);
    raystream_intersection_t rsi(1);

    const auto *pvs = Mod_LeafPvs(bsp, BSP_FindLeafAtPoint(bsp, &bsp->dmodels[0], world_point));

    auto &cfg = light_options;

    lightgrid_samples_t result;

    // from DirectLightFace

    /*
     * The lighting procedure is: cast all positive lights, fix
     * minlight levels, then cast all negative lights. Finally, we
     * clamp any values that may have gone negative.
     */

    /* positive lights */
    for (const light_t *entity : GetPositiveLights()) {
        LightPoint_Entity(bsp, rs, entity, world_point, result);
    }

    for (const sun_t *sun : GetPositiveSuns()) {
        LightPoint_Sky(bsp, rsi, sun, world_point, result);
    }

    // mxd. Add surface lights...
    // FIXME: negative surface lights
    LightPoint_SurfaceLight(
        bsp, pvs, rs, false, cfg.surflightscale.value(), cfg.surflightskyscale.value(), 16.0f, world_point, result);

#if 0
    // FIXME: port to lightgrid
    float minlight = cfg.minlight.value();
    qvec3f minlight_color = cfg.minlight_color.value();

    if (minlight) {
        LightFace_Min(bsp, face, minlight_color, minlight, &lightsurf, lightmaps, 0);
    }

    LightFace_LocalMin(bsp, face, &lightsurf, lightmaps);
#endif

    /* negative lights */
    for (const light_t *entity : GetNegativeLights()) {
        LightPoint_Entity(bsp, rs, entity, world_point, result);
    }
    for (const sun_t *sun : GetNegativeSuns()) {
        LightPoint_Sky(bsp, rsi, sun, world_point, result);
    }

    // from IndirectLightFace

    /* add bounce lighting */
    // note: scale here is just to keep it close-ish to the old code
    LightPoint_SurfaceLight(
        bsp, pvs, rs, true, cfg.bouncescale.value() * 0.5, cfg.bouncescale.value(), 128.0f, world_point, result);

    LightPoint_ScaleAndClamp(result);

    return result;
}

void ResetLtFace()
{
    {
        std::lock_guard<std::mutex> lock(automin_cache_mutex);
        automin_cache.clear();
    }
    pos_light_accel.clear();
    neg_light_accel.clear();
    active_vpl_accel.clear();
#if 0
    total_light_rays = 0;
    total_light_ray_hits = 0;
    total_samplepoints = 0;

    total_bounce_rays = 0;
    total_bounce_ray_hits = 0;
    total_surflight_rays = 0;
    total_surflight_ray_hits = 0;
#endif
}

// ============================================================================
// Metal GPU Double-Buffered Wavefront Batcher (-gpu)
// ============================================================================

namespace
{

constexpr size_t GPU_WAVEFRONT_SHARDS = 32;
constexpr size_t GPU_TARGET_BATCH_RAYS = 1048576; // ~1M rays per GPU dispatch

inline qvec3f ApplyGlassTint(const qvec3f &color, uint8_t r, uint8_t g, uint8_t b, float opacity)
{
    const qvec3f glasscolor{r * (1.0f / 255.0f), g * (1.0f / 255.0f), b * (1.0f / 255.0f)};
    const qvec3f tinted = color * glasscolor;
    return mix(color, tinted, opacity);
}

inline uint32_t FaceModelIdx(const mbsp_t *bsp, const lightsurf_t &ls)
{
    if (!ls.modelinfo || !ls.modelinfo->model) {
        return METAL_MODEL_NONE;
    }
    return static_cast<uint32_t>(ls.modelinfo->model - bsp->dmodels.data());
}

template<typename Payload>
struct gpu_wavefront_shard_t
{
    std::vector<metal_ray_input_t> rays;
    std::vector<Payload> payloads;
    std::vector<uint32_t> faces;
    size_t gpu_offset = 0;
};

template<typename Payload>
struct gpu_wavefront_slot_t
{
    gpu_wavefront_shard_t<Payload> shards[GPU_WAVEFRONT_SHARDS];
    size_t total_rays = 0;
    void *gpu_results = nullptr;
    bool active = false;
};

static bool GpuProfileEnabled()
{
    static bool val = (std::getenv("LIGHT_GPU_PROFILE") != nullptr);
    return val;
}

template<typename Payload, typename GenFaceFn, typename ScatterShardFn>
static void RunGpuWavefront(const char *pass_name, const std::vector<uint32_t> &active_faces, metal_batch_kind_t kind,
    size_t initial_chunk, GenFaceFn &&gen_face_fn, ScatterShardFn &&scatter_shard_fn)
{
    if (active_faces.empty()) {
        return;
    }

    const bool prof = GpuProfileEnabled();
    using clk = std::chrono::steady_clock;
    double t_gen = 0.0, t_copy = 0.0, t_wait = 0.0, t_scatter = 0.0;
    size_t prof_total_rays = 0, prof_batches = 0;

    gpu_wavefront_slot_t<Payload> slots[2];
    int cur_idx = 0;
    size_t chunk_faces = std::clamp<size_t>(initial_chunk, 32, active_faces.size());
    double smoothed_rays_per_face = 0.0;

    auto harvest_slot = [&](int sidx) {
        auto &slot = slots[sidx];
        if (!slot.active) {
            return;
        }
        auto tw0 = clk::now();
        Metal_WaitSlot(sidx);
        auto tw1 = clk::now();
        void *res_ptr = slot.gpu_results;
        tbb::parallel_for(static_cast<size_t>(0), GPU_WAVEFRONT_SHARDS, [&](size_t s) {
            auto &sh = slot.shards[s];
            if (!sh.payloads.empty() || !sh.faces.empty()) {
                scatter_shard_fn(sh, res_ptr);
            }
        });
        auto tw2 = clk::now();
        if (prof) {
            t_wait += std::chrono::duration<double>(tw1 - tw0).count();
            t_scatter += std::chrono::duration<double>(tw2 - tw1).count();
        }
        slot.active = false;
    };

    size_t pos = 0;
    const size_t total_faces = active_faces.size();

    while (pos < total_faces) {
        const size_t end = std::min(total_faces, pos + chunk_faces);
        const size_t batch_face_count = end - pos;
        auto &cur_slot = slots[cur_idx];
        const int prev_idx = cur_idx ^ 1;

        // 1) CPU worker threads generate rays for cur_slot while GPU traces prev_slot in parallel
        auto tg0 = clk::now();
        tbb::parallel_for(static_cast<size_t>(0), GPU_WAVEFRONT_SHARDS, [&](size_t s) {
            auto &sh = cur_slot.shards[s];
            sh.rays.clear();
            sh.payloads.clear();
            sh.faces.clear();
            const size_t f0 = pos + (batch_face_count * s) / GPU_WAVEFRONT_SHARDS;
            const size_t f1 = pos + (batch_face_count * (s + 1)) / GPU_WAVEFRONT_SHARDS;
            for (size_t idx = f0; idx < f1; ++idx) {
                gen_face_fn(active_faces[idx], sh);
            }
        });
        auto tg1 = clk::now();

        // 2) Prefix sum shard offsets
        size_t total_rays = 0;
        for (size_t s = 0; s < GPU_WAVEFRONT_SHARDS; ++s) {
            cur_slot.shards[s].gpu_offset = total_rays;
            total_rays += cur_slot.shards[s].rays.size();
        }
        cur_slot.total_rays = total_rays;

        // 3) Copy ray inputs to unified-memory Metal buffer and submit async GPU dispatch
        auto tc0 = clk::now();
        if (total_rays > 0) {
            metal_batch_slot_t gpu_slot = Metal_AcquireSlot(cur_idx, total_rays, kind);
            tbb::parallel_for(static_cast<size_t>(0), GPU_WAVEFRONT_SHARDS, [&](size_t s) {
                const auto &sh = cur_slot.shards[s];
                if (!sh.rays.empty()) {
                    memcpy(gpu_slot.rays + sh.gpu_offset, sh.rays.data(), sh.rays.size() * sizeof(metal_ray_input_t));
                }
            });
            Metal_SubmitSlot(cur_idx, total_rays, kind, CHANNEL_MASK_DEFAULT);
            cur_slot.gpu_results = gpu_slot.results;
            cur_slot.active = true;
            prof_total_rays += total_rays;
            prof_batches++;
        } else {
            // Even if 0 rays, some shards may have faces to finalize (no GPU wait needed)
            cur_slot.gpu_results = nullptr;
            cur_slot.active = false;
            tbb::parallel_for(static_cast<size_t>(0), GPU_WAVEFRONT_SHARDS, [&](size_t s) {
                auto &sh = cur_slot.shards[s];
                if (!sh.faces.empty()) {
                    scatter_shard_fn(sh, nullptr);
                }
            });
        }
        auto tc1 = clk::now();
        if (prof) {
            t_gen += std::chrono::duration<double>(tg1 - tg0).count();
            t_copy += std::chrono::duration<double>(tc1 - tc0).count();
        }

        // 4) Harvest previous slot (overlapped with cur_slot now running on GPU!)
        harvest_slot(prev_idx);

        // 5) Adapt chunk size to keep GPU batches near GPU_TARGET_BATCH_RAYS
        if (total_rays > 0 && batch_face_count > 0) {
            const double rpf = static_cast<double>(total_rays) / static_cast<double>(batch_face_count);
            smoothed_rays_per_face = (smoothed_rays_per_face <= 0.0) ? rpf : (0.5 * smoothed_rays_per_face + 0.5 * rpf);
            const size_t desired =
                static_cast<size_t>(static_cast<double>(GPU_TARGET_BATCH_RAYS) / std::max(1.0, smoothed_rays_per_face));
            chunk_faces = std::clamp<size_t>(desired, 32, 16384);
        } else {
            chunk_faces = std::min<size_t>(chunk_faces * 2, 16384);
        }

        pos = end;
        cur_idx = prev_idx;
    }

    // Drain final in-flight GPU slot
    harvest_slot(cur_idx ^ 1);

    if (prof) {
        logging::print("  [GPU {}] rays={} ({:.2f}M) batches={} gen={:.3f}s copy={:.3f}s wait={:.3f}s scatter={:.3f}s\n",
            pass_name, prof_total_rays, prof_total_rays * 1e-6, prof_batches, t_gen, t_copy, t_wait, t_scatter);
    }
}

struct gpu_dirt_payload_t
{
    uint32_t face_idx;
    uint32_t sample_idx;
};

static void RunGpuDirtPass(
    const mbsp_t *bsp, std::span<lightsurf_t> light_surfaces, const settings::worldspawn_keys &cfg)
{
    const float dirtdepth = cfg.dirtdepth.value();
    const bool random_mode = (cfg.dirtmode.value() == 1);
    const float inv_count_depth = 1.0f / (static_cast<float>(numDirtVectors) * dirtdepth);

    std::vector<uint32_t> gpu_faces;
    gpu_faces.reserve(light_surfaces.size());

    // Handle trivial/custom-channel faces up front and collect GPU-eligible faces
    for (size_t i = 0; i < light_surfaces.size(); ++i) {
        if (!Face_IsLightmapped(bsp, &bsp->dfaces[i])) {
            continue;
        }
        lightsurf_t &ls = light_surfaces[i];
        if (ls.nodirt) {
            for (auto &s : ls.samples) {
                s.occlusion = 0.0f;
                s.dirtscale_default = 1.0f;
            }
            continue;
        }
        if (ls.unoccluded_count == 0) {
            const float occ_dirt = Dirt_GetScaleFactor(cfg, 1.0f, nullptr, 0.0f, &ls);
            for (auto &s : ls.samples) {
                s.occlusion = 1.0f;
                s.dirtscale_default = occ_dirt;
            }
            continue;
        }
        if (ls.object_channel_mask != CHANNEL_MASK_DEFAULT) {
            // Custom channel mask AO: rare, handle cleanly on CPU Embree
            LightFace_CalculateDirt(&ls);
            continue;
        }
        gpu_faces.push_back(static_cast<uint32_t>(i));
    }

    if (gpu_faces.empty()) {
        return;
    }

    if (!random_mode) {
        const bool prof = GpuProfileEnabled();
        using clk = std::chrono::steady_clock;
        const auto t_start = clk::now();

        Metal_UploadDirtVectors(dirtVectors, static_cast<size_t>(numDirtVectors));

        // Precompute face chunks targeting ~262k samples per GPU batch (~12M rays at 48 vectors)
        constexpr size_t TARGET_DIRT_SAMPLES = 262144;
        struct dirt_batch_t
        {
            std::vector<uint32_t> faces;
            std::vector<uint32_t> face_offsets; // unoccluded sample offset per face
            size_t total_samples = 0;
            metal_dirt_slot_t gpu_slot{};
            bool active = false;
        };
        dirt_batch_t slots[2];
        int cur_idx = 0;
        double t_fill = 0.0, t_wait = 0.0, t_scatter = 0.0;
        size_t total_samples_all = 0, total_batches = 0;

        auto harvest = [&](int sidx) {
            auto &b = slots[sidx];
            if (!b.active) {
                return;
            }
            const auto tw0 = clk::now();
            Metal_WaitDirtSlot(sidx);
            const auto tw1 = clk::now();
            const float *out_occ = b.gpu_slot.out_occlusion;
            tbb::parallel_for(static_cast<size_t>(0), b.faces.size(), [&](size_t idx) {
                lightsurf_t &ls = light_surfaces[b.faces[idx]];
                uint32_t off = b.face_offsets[idx];
                for (auto &sample : ls.samples) {
                    if (sample.occluded) {
                        sample.occlusion = 1.0f;
                    } else {
                        sample.occlusion = out_occ[off++];
                    }
                    sample.dirtscale_default = Dirt_GetScaleFactor(cfg, sample.occlusion, nullptr, 0.0f, &ls);
                }
            });
            const auto tw2 = clk::now();
            if (prof) {
                t_wait += std::chrono::duration<double>(tw1 - tw0).count();
                t_scatter += std::chrono::duration<double>(tw2 - tw1).count();
            }
            b.active = false;
        };

        size_t fpos = 0;
        while (fpos < gpu_faces.size()) {
            auto &b = slots[cur_idx];
            const int prev_idx = cur_idx ^ 1;
            const auto tf0 = clk::now();

            b.faces.clear();
            b.face_offsets.clear();
            b.total_samples = 0;
            while (fpos < gpu_faces.size()) {
                const uint32_t fi = gpu_faces[fpos];
                const size_t cnt = light_surfaces[fi].unoccluded_count;
                if (!b.faces.empty() && b.total_samples + cnt > TARGET_DIRT_SAMPLES) {
                    break;
                }
                b.faces.push_back(fi);
                b.face_offsets.push_back(static_cast<uint32_t>(b.total_samples));
                b.total_samples += cnt;
                ++fpos;
            }

            if (b.total_samples > 0) {
                b.gpu_slot = Metal_AcquireDirtSlot(cur_idx, b.total_samples);
                metal_dirt_sample_t *dst = b.gpu_slot.samples;
                tbb::parallel_for(static_cast<size_t>(0), b.faces.size(), [&](size_t idx) {
                    const uint32_t fi = b.faces[idx];
                    const lightsurf_t &ls = light_surfaces[fi];
                    const uint32_t self_mid = FaceModelIdx(bsp, ls);
                    uint32_t off = b.face_offsets[idx];
                    for (const auto &s : ls.samples) {
                        if (!s.occluded) {
                            dst[off++] = metal_dirt_sample_t{
                                s.point[0], s.point[1], s.point[2], self_mid,
                                s.normal[0], s.normal[1], s.normal[2], 0.0f};
                        }
                    }
                });
                const auto tf1 = clk::now();
                if (prof) {
                    t_fill += std::chrono::duration<double>(tf1 - tf0).count();
                }

                Metal_SubmitDirtSlot(cur_idx, b.total_samples, static_cast<uint32_t>(numDirtVectors), dirtdepth);
                b.active = true;
                total_samples_all += b.total_samples;
                total_batches++;

                harvest(prev_idx);
                cur_idx = prev_idx;
            }
        }
        harvest(cur_idx ^ 1);

        if (prof) {
            const double t_tot = std::chrono::duration<double>(clk::now() - t_start).count();
            logging::print(
                "[GPU dirt native] samples={:.2f}M rays={:.2f}M batches={} fill={:.3f}s wait={:.3f}s scatter={:.3f}s total={:.3f}s\n",
                total_samples_all / 1e6, (total_samples_all * static_cast<size_t>(numDirtVectors)) / 1e6,
                total_batches, t_fill, t_wait, t_scatter, t_tot);
        }
        return;
    }

    RunGpuWavefront<gpu_dirt_payload_t>(
        "dirt", gpu_faces, metal_batch_kind_t::DIRT, 2048,
        [&](uint32_t fi, gpu_wavefront_shard_t<gpu_dirt_payload_t> &sh) {
            lightsurf_t &ls = light_surfaces[fi];
            const size_t num_samples = ls.samples.size();
            const uint32_t self_mid = FaceModelIdx(bsp, ls);

            for (size_t i = 0; i < num_samples; ++i) {
                ls.samples[i].occlusion = 0.0f;
                ls.samples[i].dirtscale_default = 1.0f;
            }

            sh.faces.push_back(fi);

            if (ls.uniform_normal) {
                const qvec3f &n = ls.first_unoccluded_normal;
                const auto [tangent, bitangent] = qv::MakeTangentAndBitangentUnnormalized(n);
                const qvec3f up = qv::normalize(tangent);
                const qvec3f rt = qv::normalize(bitangent);

                for (int j = 0; j < numDirtVectors; ++j) {
                    for (size_t i = 0; i < num_samples; ++i) {
                        const auto &sample = ls.samples[i];
                        if (sample.occluded)
                            continue;
                        const qvec3f dir = TransformToTangentSpace(n, up, rt, GetDirtVector(cfg, j));
                        sh.rays.push_back(metal_ray_input_t{sample.point[0], sample.point[1], sample.point[2],
                            dirtdepth, dir[0], dir[1], dir[2], self_mid});
                        sh.payloads.push_back(gpu_dirt_payload_t{fi, static_cast<uint32_t>(i)});
                    }
                }
            } else {
                thread_local static std::vector<qvec3f> ups, rts;
                ups.resize(num_samples);
                rts.resize(num_samples);
                for (size_t i = 0; i < num_samples; ++i) {
                    if (ls.samples[i].occluded)
                        continue;
                    const auto [tangent, bitangent] = qv::MakeTangentAndBitangentUnnormalized(ls.samples[i].normal);
                    ups[i] = qv::normalize(tangent);
                    rts[i] = qv::normalize(bitangent);
                }
                for (int j = 0; j < numDirtVectors; ++j) {
                    for (size_t i = 0; i < num_samples; ++i) {
                        const auto &sample = ls.samples[i];
                        if (sample.occluded)
                            continue;
                        const qvec3f dir = TransformToTangentSpace(sample.normal, ups[i], rts[i], GetDirtVector(cfg, j));
                        sh.rays.push_back(metal_ray_input_t{sample.point[0], sample.point[1], sample.point[2],
                            dirtdepth, dir[0], dir[1], dir[2], self_mid});
                        sh.payloads.push_back(gpu_dirt_payload_t{fi, static_cast<uint32_t>(i)});
                    }
                }
            }
        },
        [&](const gpu_wavefront_shard_t<gpu_dirt_payload_t> &sh, const void *res_ptr) {
            if (res_ptr && !sh.payloads.empty()) {
                const float *dists = static_cast<const float *>(res_ptr) + sh.gpu_offset;
                const size_t n = sh.payloads.size();
                for (size_t k = 0; k < n; ++k) {
                    const auto &pl = sh.payloads[k];
                    light_surfaces[pl.face_idx].samples[pl.sample_idx].occlusion += dists[k];
                }
            }
            for (uint32_t fi : sh.faces) {
                lightsurf_t &ls = light_surfaces[fi];
                for (auto &sample : ls.samples) {
                    if (sample.occluded) {
                        sample.occlusion = 1.0f;
                    } else {
                        sample.occlusion = 1.0f - (sample.occlusion * inv_count_depth);
                    }
                    sample.dirtscale_default = Dirt_GetScaleFactor(cfg, sample.occlusion, nullptr, 0.0f, &ls);
                }
            }
        });
}

static metal_entity_light_t PackEntityLightForMetal(const light_t *entity, const settings::worldspawn_keys &cfg)
{
    const qvec3f orig = entity->origin.value();
    const qvec3f col_scaled = entity->color.value() * (1.0f / 255.0f);
    const bool is_spot = entity->spotlight;
    const float inv_spot_range = is_spot ? (1.0f / (entity->spotfalloff - entity->spotfalloff2)) : 0.0f;
    const float scale_atten = cfg.scaledist.value() * entity->atten.value();

    uint32_t flags = 0;
    if (is_spot)
        flags |= 1u;
    if (entity->bleed.value())
        flags |= 2u;
    if (entity->style.value() == 0)
        flags |= 32u;

    float d_scale = cfg.dirtscale.value();
    float d_gain = cfg.dirtgain.value();
    float d_on_r = 0.0f;
    float d_off_r = 0.0f;
    if (dirt_in_use) {
        const int ent_dirt = entity->dirt.value();
        const bool use_dirt = (ent_dirt == 1) || (ent_dirt == 0 && cfg.dirt.value());
        if (use_dirt) {
            const bool has_rad = (entity->dirt_on_radius.is_changed() && entity->dirt_off_radius.is_changed());
            if (entity->dirtgain.value() == 0.0f && entity->dirtscale.value() == 0.0f && !has_rad) {
                flags |= 4u; // dirt_mode 1
            } else {
                flags |= 8u; // dirt_mode 2
                if (entity->dirtscale.value() != 0.0f)
                    d_scale = entity->dirtscale.value();
                if (entity->dirtgain.value() != 0.0f)
                    d_gain = entity->dirtgain.value();
                if (has_rad) {
                    flags |= 16u;
                    d_on_r = entity->dirt_on_radius.value();
                    d_off_r = entity->dirt_off_radius.value();
                }
            }
        }
    }

    metal_entity_light_t out{};
    out.ox = orig[0];
    out.oy = orig[1];
    out.oz = orig[2];
    out.light_val = entity->light.value();
    out.falloff = entity->falloff.value();
    out.scale_atten = scale_atten;
    out.anglescale = entity->anglescale.value();
    out.inv_spot_range = inv_spot_range;
    out.col_r = col_scaled[0];
    out.col_g = col_scaled[1];
    out.col_b = col_scaled[2];
    out.spotfalloff = entity->spotfalloff;
    out.spot_x = entity->spotvec[0];
    out.spot_y = entity->spotvec[1];
    out.spot_z = entity->spotvec[2];
    out.spotfalloff2 = entity->spotfalloff2;
    out.dirt_scale = d_scale;
    out.dirt_gain = d_gain;
    out.dirt_on_r = d_on_r;
    out.dirt_off_r = d_off_r;
    out.formula = static_cast<uint32_t>(entity->formula.value());
    out.flags = flags;
    out.style = entity->style.value();
    return out;
}

static metal_sun_t PackSunForMetal(const sun_t *sun)
{
    const qvec3f &inc = sun->sunvec_normalized;
    const qvec3f col_scaled = sun->sunlight_color * (1.0f / 255.0f);
    uint32_t flags = 0;
    if (sun->dirt)
        flags |= 1u;
    if (sun->style == 0)
        flags |= 2u;

    metal_sun_t out{};
    out.dx = inc[0];
    out.dy = inc[1];
    out.dz = inc[2];
    out.sunlight = sun->sunlight;
    out.col_r = col_scaled[0];
    out.col_g = col_scaled[1];
    out.col_b = col_scaled[2];
    out.anglescale = sun->anglescale;
    out.expected_sky_tex_id = Metal_SkyTextureId(sun->suntexture_value);
    out.flags = flags;
    out.style = sun->style;
    return out;
}

struct gpu_direct_task_meta_t
{
    uint32_t face_idx;
    uint32_t orig_idx_offset;
    uint32_t out_offset;
    uint32_t sample_count;
    int32_t style;
};

struct gpu_direct_shard_t
{
    std::vector<metal_direct_sample_t> samples;
    std::vector<uint32_t> orig_sample_indices;
    std::vector<uint32_t> light_refs;
    std::vector<metal_vpl_warp_task_t> tasks;
    std::vector<gpu_direct_task_meta_t> task_metas;
    size_t out_count = 0;
    size_t candidate_rays = 0;

    size_t gpu_sample_base = 0;
    size_t gpu_ref_base = 0;
    size_t gpu_task_base = 0;
    size_t gpu_out_base = 0;
};

struct gpu_direct_slot_state_t
{
    gpu_direct_shard_t shards[GPU_WAVEFRONT_SHARDS];
    metal_direct_slot_t gpu_slot{};
    bool active = false;
};

static void HarvestDirectSlot(const mbsp_t *bsp, std::span<lightsurf_t> light_surfaces,
    gpu_direct_slot_state_t &slot, int sidx, bool has_filter, double &t_wait, double &t_scatter, bool prof)
{
    if (!slot.active) {
        return;
    }
    using clk = std::chrono::steady_clock;
    const auto tw0 = clk::now();
    Metal_WaitDirectSlot(sidx);
    const auto tw1 = clk::now();

    const metal_direct_out_t *all_out = slot.gpu_slot.out_direct;
    tbb::parallel_for(static_cast<size_t>(0), GPU_WAVEFRONT_SHARDS, [&](size_t s) {
        const auto &sh = slot.shards[s];
        if (sh.task_metas.empty()) {
            return;
        }
        const metal_direct_out_t *sh_out = all_out + sh.gpu_out_base;
        uint32_t cached_face = UINT32_MAX;
        int32_t cached_style = INVALID_LIGHTSTYLE;
        lightmap_t *cached_lm = nullptr;

        for (const auto &tm : sh.task_metas) {
            const metal_direct_out_t *res = sh_out + tm.out_offset;
            bool any_hit = false;
            for (uint32_t j = 0; j < tm.sample_count; ++j) {
                if (res[j].hit_flag > 0.0f) {
                    any_hit = true;
                    break;
                }
            }
            if (!any_hit) {
                continue;
            }
            lightsurf_t &ls = light_surfaces[tm.face_idx];
            if (tm.face_idx != cached_face || tm.style != cached_style) {
                cached_face = tm.face_idx;
                cached_style = tm.style;
                cached_lm = Lightmap_ForStyle(&ls.lightmapsByStyle, cached_style, &ls);
            }
            const uint32_t *orig_ids = sh.orig_sample_indices.data() + tm.orig_idx_offset;
            for (uint32_t j = 0; j < tm.sample_count; ++j) {
                if (res[j].hit_flag <= 0.0f) {
                    continue;
                }
                const uint32_t si = orig_ids[j];
                const qvec3f col{res[j].r, res[j].g, res[j].b};
                const qvec3f dir{res[j].dx, res[j].dy, res[j].dz};
                cached_lm->samples[si].color += col;
                cached_lm->bounce_color += col;
                cached_lm->samples[si].direction += dir;
            }
            Lightmap_Save(bsp, &ls.lightmapsByStyle, &ls, cached_lm, cached_style);
        }
    });

    // Apply sparse switchable-shadow dynamic_style contributions (rare)
    if (has_filter && slot.gpu_slot.dyn_count != nullptr) {
        const uint32_t raw_dyn = *slot.gpu_slot.dyn_count;
        const uint32_t n_dyn = std::min(raw_dyn, slot.gpu_slot.dyn_capacity);
        if (n_dyn > 0) {
            const metal_dynstyle_record_t *recs = slot.gpu_slot.dyn_records;
            for (uint32_t k = 0; k < n_dyn; ++k) {
                const auto &rec = recs[k];
                // Find shard owning rec.task_idx (GPU_WAVEFRONT_SHARDS == 32)
                size_t lo = 0, hi = GPU_WAVEFRONT_SHARDS;
                while (lo + 1 < hi) {
                    const size_t mid = (lo + hi) >> 1;
                    if (slot.shards[mid].gpu_task_base <= rec.task_idx) {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                const auto &sh = slot.shards[lo];
                const size_t local_t = rec.task_idx - sh.gpu_task_base;
                if (local_t >= sh.task_metas.size()) {
                    continue;
                }
                const auto &tm = sh.task_metas[local_t];
                if (rec.lane >= tm.sample_count) {
                    continue;
                }
                const uint32_t si = sh.orig_sample_indices[tm.orig_idx_offset + rec.lane];
                lightsurf_t &ls = light_surfaces[tm.face_idx];
                lightmap_t *lm = Lightmap_ForStyle(&ls.lightmapsByStyle, rec.dynamic_style, &ls);
                const qvec3f col{rec.r, rec.g, rec.b};
                const qvec3f dir{rec.dx, rec.dy, rec.dz};
                lm->samples[si].color += col;
                lm->bounce_color += col;
                lm->samples[si].direction += dir;
                Lightmap_Save(bsp, &ls.lightmapsByStyle, &ls, lm, rec.dynamic_style);
            }
        }
    }

    const auto tw2 = clk::now();
    if (prof) {
        t_wait += std::chrono::duration<double>(tw1 - tw0).count();
        t_scatter += std::chrono::duration<double>(tw2 - tw1).count();
    }
    slot.active = false;
}

static inline float AabbPointMinDistSq(const aabb3f &b, const qvec3f &p)
{
    float d2 = 0.0f;
    for (int i = 0; i < 3; ++i) {
        if (p[i] < b.mins()[i]) {
            const float d = b.mins()[i] - p[i];
            d2 += d * d;
        } else if (p[i] > b.maxs()[i]) {
            const float d = p[i] - b.maxs()[i];
            d2 += d * d;
        }
    }
    return d2;
}

static inline bool CullEntityByAabb(const settings::worldspawn_keys &cfg, const light_t *entity, const aabb3f &sb,
    float gate)
{
    const qvec3f orig = entity->origin.value();
    const float min_d2 = AabbPointMinDistSq(sb, orig);
    if (min_d2 > 0.0f) {
        const float min_dist = std::sqrt(min_d2);
        // Tight AABB distance attenuation cull (exact conservative vs bounding sphere)
        if (fabsf(GetLightValue(cfg, entity, min_dist)) <= gate) {
            return true;
        }
        // Tight conservative spotlight cone cull for cones < 180 deg (spotfalloff < 0)
        if (entity->spotlight && entity->spotfalloff < 0.0f) {
            const float min_dot = qv::dot(entity->spotvec, orig) - AabbSupportMax(sb, entity->spotvec);
            if (min_dot > 0.0f || min_dot > entity->spotfalloff * min_dist) {
                return true;
            }
        }
    }
    return false;
}

struct sky_pvs_mask_t
{
    struct word_entry_t
    {
        size_t byte_offset;
        uint64_t mask;
    };
    std::vector<word_entry_t> words;
    std::vector<std::pair<size_t, uint8_t>> tail_bytes;
    bool valid = false;
};

static sky_pvs_mask_t BuildSkyPvsMask(const mbsp_t *bsp)
{
    sky_pvs_mask_t res;
    if (std::getenv("LIGHT_GPU_NO_SKY_PVS") != nullptr) {
        return res;
    }
    if (light_options.visapprox.value() != visapprox_t::VIS || bsp->dvis.bits.empty()) {
        return res;
    }
    const size_t pvssize = DecompressedVisSize(bsp);
    if (pvssize == 0) {
        return res;
    }

    std::vector<uint8_t> bits(pvssize, 0);
    const auto *game = bsp->loadversion->game;
    const bool is_q2 = (game->id == GAME_QUAKE_II);
    const bool has_clusters = game->has_cluster_support;
    bool any_sky = false;

    auto add_leaf_bit = [&](const mleaf_t *leaf) -> bool {
        if (!leaf) {
            return false;
        }
        const auto contents = game->create_contents_from_native(leaf->contents);
        if (contents.is_solid()) {
            return true; // Solid leaf cannot be seen from open space
        }
        if (contents.is_liquid()) {
            return false; // Conservative bailout when sky borders liquid (watervis may be off)
        }
        int32_t vb = VIS_BIT_ALWAYS_CULL;
        if (has_clusters) {
            if (leaf->cluster >= 0 && leaf->cluster < static_cast<int>(bsp->dvis.bit_offsets.size()) &&
                bsp->dvis.get_bit_offset(VIS_PVS, leaf->cluster) < bsp->dvis.bits.size()) {
                vb = leaf->cluster;
            }
        } else {
            const size_t leafnum = static_cast<size_t>(leaf - bsp->dleafs.data());
            const int visleaf = LeafnumToVisleaf(static_cast<int>(leafnum));
            if (leafnum > 0 && visleaf >= 0 && visleaf < bsp->dmodels[0].visleafs) {
                vb = visleaf;
            }
        }
        if (vb >= 0) {
            const size_t byte_idx = static_cast<size_t>(vb) >> 3;
            if (byte_idx < pvssize) {
                bits[byte_idx] |= static_cast<uint8_t>(1u << (vb & 7));
            }
        }
        return true;
    };

    for (size_t fi = 0; fi < bsp->dfaces.size(); ++fi) {
        const mface_t *face = &bsp->dfaces[fi];
        bool is_sky = false;
        if (is_q2) {
            const int flags = Face_ContentsOrSurfaceFlags(bsp, face);
            is_sky = (flags & Q2_SURF_SKY) != 0;
        } else {
            const char *texname = Face_TextureName(bsp, face);
            is_sky = (texname && !Q_strncasecmp("sky", texname, 3));
        }
        if (!is_sky) {
            continue;
        }
        any_sky = true;
        const modelinfo_t *mi = ModelInfoForFace(bsp, static_cast<int>(fi));
        if (!mi || !mi->isWorld()) {
            return res; // Non-world sky face: stay conservative and disable PVS sky cull
        }
        const auto leaves = FaceToLeaves(fi);
        bool saw_non_sky_leaf = false;
        for (const mleaf_t *leaf : leaves) {
            if (!add_leaf_bit(leaf)) {
                return res;
            }
            if (!game->create_contents_from_native(leaf->contents).is_sky()) {
                saw_non_sky_leaf = true;
            }
        }
        if (!saw_non_sky_leaf) {
            // Sky face was only listed in CONTENTS_SKY (or unmapped): probe both sides of centroid
            // and slightly-inset vertices so any bordering empty leaf is included.
            const qvec3f c = Face_Centroid(bsp, face);
            const qvec3f n = qvec3f(Face_Normal(bsp, face));
            auto probe_point = [&](const qvec3f &pt) -> bool {
                const mleaf_t *lf = Light_PointInLeaf(bsp, pt);
                return !lf || add_leaf_bit(lf);
            };
            if (!probe_point(c + n) || !probe_point(c - n)) {
                return res;
            }
            for (int v = 0; v < face->numedges; ++v) {
                const qvec3f vp = Face_PointAtIndex(bsp, face, v) * 0.95f + c * 0.05f;
                if (!probe_point(vp + n) || !probe_point(vp - n)) {
                    return res;
                }
            }
        }
    }

    if (!any_sky) {
        return res;
    }

    size_t j = 0;
    for (; j + 8 <= pvssize; j += 8) {
        uint64_t w = 0;
        std::memcpy(&w, bits.data() + j, 8);
        if (w != 0) {
            res.words.push_back({j, w});
        }
    }
    for (; j < pvssize; ++j) {
        if (bits[j] != 0) {
            res.tail_bytes.push_back({j, bits[j]});
        }
    }
    res.valid = true;
    return res;
}

static inline bool CanPvsSeeSky(const sky_pvs_mask_t &mask, const uint8_t *pvs_ptr, bool pvs_all_visible)
{
    if (!mask.valid || pvs_all_visible || pvs_ptr == nullptr) {
        return true;
    }
    for (const auto &e : mask.words) {
        uint64_t w = 0;
        std::memcpy(&w, pvs_ptr + e.byte_offset, 8);
        if (w & e.mask) {
            return true;
        }
    }
    for (const auto &tb : mask.tail_bytes) {
        if (pvs_ptr[tb.first] & tb.second) {
            return true;
        }
    }
    return false;
}

static void RunGpuEntityPass(const mbsp_t *bsp, std::span<lightsurf_t> light_surfaces,
    const std::vector<uint32_t> &active_faces, const entity_light_accel_t &accel,
    const std::vector<const light_t *> &fallback_lights, const settings::worldspawn_keys &cfg)
{
    if (active_faces.empty() || fallback_lights.empty()) {
        return;
    }

    const bool prof = GpuProfileEnabled();
    using clk = std::chrono::steady_clock;
    const auto t_pass_start = clk::now();

    const bool has_filter = Metal_HasFilterGeom();
    const bool use_vis_cull = (light_options.visapprox.value() == visapprox_t::VIS);
    const float gate = light_options.gate.value();

    // 1) Pack and upload all GPU-eligible entity lights once for this pass
    std::vector<metal_entity_light_t> gpu_lights;
    gpu_lights.reserve(fallback_lights.size());
    std::unordered_map<const light_t *, uint32_t> light_to_gpu_idx;
    light_to_gpu_idx.reserve(fallback_lights.size() * 2);

    for (const light_t *entity : fallback_lights) {
        if (entity->shadow_channel_mask.value() != CHANNEL_MASK_DEFAULT || entity->projectedmip != nullptr) {
            continue;
        }
        const uint32_t idx = static_cast<uint32_t>(gpu_lights.size());
        gpu_lights.push_back(PackEntityLightForMetal(entity, cfg));
        light_to_gpu_idx.emplace(entity, idx);
    }

    if (!gpu_lights.empty()) {
        Metal_UploadEntities(gpu_lights.data(), gpu_lights.size());
    }

    // 2) Double-buffered SIMD-coherent GPU-native entity shading loop
    constexpr size_t MAX_ENTITY_SLICE = 64;
    constexpr size_t TARGET_BATCH_CANDIDATES = 48ull * 1024ull * 1024ull;

    gpu_direct_slot_state_t slots[2];
    int cur_idx = 0;
    size_t chunk_faces = std::clamp<size_t>(1024, 64, active_faces.size());
    double smoothed_cand_per_face = 0.0;

    double t_cull = 0.0, t_copy = 0.0, t_wait = 0.0, t_scatter = 0.0;
    size_t prof_candidates = 0, prof_tasks = 0, prof_batches = 0;

    size_t pos = 0;
    const size_t total_faces = active_faces.size();

    while (pos < total_faces) {
        const size_t end = std::min(total_faces, pos + chunk_faces);
        const size_t batch_face_count = end - pos;
        auto &cur_slot = slots[cur_idx];
        const int prev_idx = cur_idx ^ 1;

        const auto tcull0 = clk::now();
        tbb::parallel_for(static_cast<size_t>(0), GPU_WAVEFRONT_SHARDS, [&](size_t s) {
            auto &sh = cur_slot.shards[s];
            sh.samples.clear();
            sh.orig_sample_indices.clear();
            sh.light_refs.clear();
            sh.tasks.clear();
            sh.task_metas.clear();
            sh.out_count = 0;
            sh.candidate_rays = 0;

            struct style_light_t
            {
                int32_t style;
                uint32_t gpu_idx;
            };
            thread_local static std::vector<style_light_t> surviving;

            const size_t f0 = pos + (batch_face_count * s) / GPU_WAVEFRONT_SHARDS;
            const size_t f1 = pos + (batch_face_count * (s + 1)) / GPU_WAVEFRONT_SHARDS;

            for (size_t idx = f0; idx < f1; ++idx) {
                const uint32_t fi = active_faces[idx];
                lightsurf_t &ls = light_surfaces[fi];
                const bool check_plane = (!ls.curved && !ls.twosided);
                const qplane3f &plane = ls.plane;
                const int32_t obj_mask = ls.object_channel_mask;

                surviving.clear();

                auto emit_entity = [&](const light_t *entity, bool prefiltered) {
                    if (!prefiltered) {
                        if (use_vis_cull && entity->default_channels && VisCullBit(&ls, entity->vis_bit)) {
                            return;
                        }
                        if (check_plane && !entity->bleed.value() && plane.distance_to(entity->origin.value()) < 0.0f) {
                            return;
                        }
                        if (!(entity->light_channel_mask.value() & obj_mask)) {
                            return;
                        }
                    }
                    if (CullLight(entity, &ls) || CullEntityByAabb(cfg, entity, ls.sample_bounds, gate)) {
                        return;
                    }

                    auto it = light_to_gpu_idx.find(entity);
                    if (it == light_to_gpu_idx.end()) {
                        // Rare custom shadow_channel_mask or projectedmip: trace on CPU Embree (lock-free per face!)
                        raystream_occlusion_t &rs = occlusion_stream;
                        rs.clearPushedRays();
                        int bs = INVALID_LIGHTSTYLE;
                        int bsm = CHANNEL_MASK_DEFAULT;
                        LightFace_EntityPush(bsp, entity, &ls, &ls.lightmapsByStyle, rs, bs, bsm, true);
                        LightFace_FlushEntityBatch(bsp, &ls, &ls.lightmapsByStyle, rs, bs, bsm);
                        return;
                    }
                    surviving.push_back(style_light_t{entity->style.value(), it->second});
                };

                if (accel.built) {
                    if (!accel.bvh.empty()) {
                        accel.bvh.query_box(ls.sample_bounds, [&](const compact_entity_light_t &cl) {
                            if (!(cl.light_channel_mask & obj_mask)) {
                                return;
                            }
                            if (use_vis_cull && cl.default_channels && VisCullBit(&ls, cl.vis_bit)) {
                                return;
                            }
                            if (check_plane && !cl.bleed && plane.distance_to(cl.origin) < 0.0f) {
                                return;
                            }
                            if (cl.query_bounds.disjoint(ls.sample_bounds)) {
                                return;
                            }
                            emit_entity(cl.entity, true);
                        });
                    }
                    for (const light_t *entity : accel.unbounded) {
                        emit_entity(entity, false);
                    }
                } else {
                    for (const light_t *entity : fallback_lights) {
                        emit_entity(entity, false);
                    }
                }

                if (surviving.empty()) {
                    continue;
                }

                const uint32_t face_sample_base = static_cast<uint32_t>(sh.samples.size());
                const uint32_t face_orig_base = static_cast<uint32_t>(sh.orig_sample_indices.size());
                const uint32_t self_mid = FaceModelIdx(bsp, ls) & 0x3FFFFFFFu;
                const uint32_t meta_bits =
                    self_mid | (ls.twosided ? 0x40000000u : 0u) | (ls.nodirt ? 0x80000000u : 0u);
                for (size_t i = 0; i < ls.samples.size(); ++i) {
                    const auto &smp = ls.samples[i];
                    if (!smp.occluded) {
                        sh.samples.push_back(metal_direct_sample_t{
                            smp.point[0], smp.point[1], smp.point[2], meta_bits,
                            smp.normal[0], smp.normal[1], smp.normal[2], smp.dirtscale_default,
                            smp.occlusion, 0.0f, 0.0f, 0.0f});
                        sh.orig_sample_indices.push_back(static_cast<uint32_t>(i));
                    }
                }
                const uint32_t cs_count = static_cast<uint32_t>(sh.samples.size()) - face_sample_base;
                if (cs_count == 0) {
                    continue;
                }

                bool multi_style = false;
                const int32_t first_style = surviving[0].style;
                for (size_t k = 1; k < surviving.size(); ++k) {
                    if (surviving[k].style != first_style) {
                        multi_style = true;
                        break;
                    }
                }
                if (multi_style) {
                    std::sort(surviving.begin(), surviving.end(),
                        [](const style_light_t &a, const style_light_t &b) { return a.style < b.style; });
                }

                size_t run_start = 0;
                while (run_start < surviving.size()) {
                    const int32_t run_style = surviving[run_start].style;
                    size_t run_end = run_start + 1;
                    while (run_end < surviving.size() && surviving[run_end].style == run_style) {
                        ++run_end;
                    }

                    for (size_t cur = run_start; cur < run_end; cur += MAX_ENTITY_SLICE) {
                        const size_t slice_end = std::min(run_end, cur + MAX_ENTITY_SLICE);
                        const uint32_t ref_base = static_cast<uint32_t>(sh.light_refs.size());
                        const uint32_t ref_cnt = static_cast<uint32_t>(slice_end - cur);
                        for (size_t k = cur; k < slice_end; ++k) {
                            sh.light_refs.push_back(surviving[k].gpu_idx);
                        }
                        for (uint32_t s0 = 0; s0 < cs_count; s0 += 32u) {
                            const uint32_t sc = std::min<uint32_t>(32u, cs_count - s0);
                            const uint32_t out_off = static_cast<uint32_t>(sh.out_count);
                            sh.tasks.push_back(metal_vpl_warp_task_t{
                                face_sample_base + s0, ref_base, out_off, sc | (ref_cnt << 8)});
                            sh.task_metas.push_back(gpu_direct_task_meta_t{
                                fi, face_orig_base + s0, out_off, sc, run_style});
                            sh.out_count += sc;
                            sh.candidate_rays += static_cast<size_t>(sc) * ref_cnt;
                        }
                    }

                    run_start = run_end;
                }
            }
        });
        const auto tcull1 = clk::now();

        size_t total_samples = 0, total_refs = 0, total_tasks = 0, total_out = 0, total_cands = 0;
        for (size_t s = 0; s < GPU_WAVEFRONT_SHARDS; ++s) {
            auto &sh = cur_slot.shards[s];
            sh.gpu_sample_base = total_samples;
            sh.gpu_ref_base = total_refs;
            sh.gpu_task_base = total_tasks;
            sh.gpu_out_base = total_out;
            total_samples += sh.samples.size();
            total_refs += sh.light_refs.size();
            total_tasks += sh.tasks.size();
            total_out += sh.out_count;
            total_cands += sh.candidate_rays;
        }

        if (prof) {
            t_cull += std::chrono::duration<double>(tcull1 - tcull0).count();
        }

        if (total_tasks > 0) {
            const auto tcopy0 = clk::now();
            cur_slot.gpu_slot = Metal_AcquireDirectSlot(cur_idx, total_samples, total_refs, total_tasks, total_out);
            tbb::parallel_for(static_cast<size_t>(0), GPU_WAVEFRONT_SHARDS, [&](size_t s) {
                const auto &sh = cur_slot.shards[s];
                if (!sh.samples.empty()) {
                    std::memcpy(cur_slot.gpu_slot.samples + sh.gpu_sample_base, sh.samples.data(),
                        sh.samples.size() * sizeof(metal_direct_sample_t));
                }
                if (!sh.light_refs.empty()) {
                    std::memcpy(cur_slot.gpu_slot.light_refs + sh.gpu_ref_base, sh.light_refs.data(),
                        sh.light_refs.size() * sizeof(uint32_t));
                }
                if (!sh.tasks.empty()) {
                    metal_vpl_warp_task_t *dst = cur_slot.gpu_slot.tasks + sh.gpu_task_base;
                    const uint32_t sb = static_cast<uint32_t>(sh.gpu_sample_base);
                    const uint32_t rb = static_cast<uint32_t>(sh.gpu_ref_base);
                    const uint32_t ob = static_cast<uint32_t>(sh.gpu_out_base);
                    for (size_t t = 0; t < sh.tasks.size(); ++t) {
                        const auto &src = sh.tasks[t];
                        dst[t] = metal_vpl_warp_task_t{
                            src.sample_base + sb, src.vpl_ref_base + rb, src.out_base + ob, src.counts_packed};
                    }
                }
            });
            const auto tcopy1 = clk::now();
            if (prof) {
                t_copy += std::chrono::duration<double>(tcopy1 - tcopy0).count();
                prof_candidates += total_cands;
                prof_tasks += total_tasks;
                prof_batches++;
            }

            Metal_SubmitEntitySlot(cur_idx, total_tasks, gate);
            cur_slot.active = true;

            HarvestDirectSlot(bsp, light_surfaces, slots[prev_idx], prev_idx, has_filter, t_wait, t_scatter, prof);
            cur_idx = prev_idx;
        }

        if (batch_face_count > 0) {
            const double bpf = static_cast<double>(std::max<size_t>(total_cands, 1)) / batch_face_count;
            smoothed_cand_per_face = (smoothed_cand_per_face == 0.0) ? bpf : (0.5 * smoothed_cand_per_face + 0.5 * bpf);
            if (smoothed_cand_per_face > 0.0) {
                const size_t desired = static_cast<size_t>(TARGET_BATCH_CANDIDATES / smoothed_cand_per_face);
                chunk_faces = std::clamp<size_t>(desired, 64, 16384);
            }
        }

        pos = end;
    }

    HarvestDirectSlot(bsp, light_surfaces, slots[cur_idx ^ 1], cur_idx ^ 1, has_filter, t_wait, t_scatter, prof);

    if (prof) {
        const double t_tot = std::chrono::duration<double>(clk::now() - t_pass_start).count();
        logging::print(
            "[GPU entity native] lights={} cands={:.2f}M warps={} batches={} cull={:.3f}s copy={:.3f}s wait={:.3f}s scatter={:.3f}s total={:.3f}s\n",
            gpu_lights.size(), prof_candidates / 1e6, prof_tasks, prof_batches, t_cull, t_copy, t_wait, t_scatter,
            t_tot);
    }
}

static void RunGpuSkyPass(const mbsp_t *bsp, std::span<lightsurf_t> light_surfaces,
    const std::vector<uint32_t> &active_faces, const std::vector<const sun_t *> &suns)
{
    if (active_faces.empty() || suns.empty() || !Embree_HasSkyFaces()) {
        return;
    }

    const bool prof = GpuProfileEnabled();
    using clk = std::chrono::steady_clock;
    const auto t_pass_start = clk::now();

    const bool has_filter = Metal_HasFilterGeom();
    const aabb3f &sky_bounds = Embree_SkyBounds();
    const float gate = light_options.gate.value();
    const sky_pvs_mask_t sky_pvs = BuildSkyPvsMask(bsp);

    std::vector<metal_sun_t> gpu_suns;
    gpu_suns.reserve(suns.size());
    std::vector<uint32_t> valid_sun_indices;
    valid_sun_indices.reserve(suns.size());
    for (size_t i = 0; i < suns.size(); ++i) {
        metal_sun_t ms = PackSunForMetal(suns[i]);
        if (ms.expected_sky_tex_id == METAL_SKY_TEX_NOT_FOUND) {
            continue;
        }
        valid_sun_indices.push_back(static_cast<uint32_t>(i));
        gpu_suns.push_back(ms);
    }
    if (gpu_suns.empty()) {
        return;
    }

    Metal_UploadSuns(gpu_suns.data(), gpu_suns.size());

    constexpr size_t MAX_SUN_SLICE = 64;
    constexpr size_t TARGET_BATCH_CANDIDATES = 48ull * 1024ull * 1024ull;

    gpu_direct_slot_state_t slots[2];
    int cur_idx = 0;
    size_t chunk_faces = std::clamp<size_t>(1024, 64, active_faces.size());
    double smoothed_cand_per_face = 0.0;

    double t_cull = 0.0, t_copy = 0.0, t_wait = 0.0, t_scatter = 0.0;
    size_t prof_candidates = 0, prof_tasks = 0, prof_batches = 0;

    size_t pos = 0;
    const size_t total_faces = active_faces.size();

    while (pos < total_faces) {
        const size_t end = std::min(total_faces, pos + chunk_faces);
        const size_t batch_face_count = end - pos;
        auto &cur_slot = slots[cur_idx];
        const int prev_idx = cur_idx ^ 1;

        const auto tcull0 = clk::now();
        tbb::parallel_for(static_cast<size_t>(0), GPU_WAVEFRONT_SHARDS, [&](size_t s) {
            auto &sh = cur_slot.shards[s];
            sh.samples.clear();
            sh.orig_sample_indices.clear();
            sh.light_refs.clear();
            sh.tasks.clear();
            sh.task_metas.clear();
            sh.out_count = 0;
            sh.candidate_rays = 0;

            struct style_sun_t
            {
                int32_t style;
                uint32_t gpu_idx;
            };
            thread_local static std::vector<style_sun_t> surviving;

            const size_t f0 = pos + (batch_face_count * s) / GPU_WAVEFRONT_SHARDS;
            const size_t f1 = pos + (batch_face_count * (s + 1)) / GPU_WAVEFRONT_SHARDS;

            for (size_t idx = f0; idx < f1; ++idx) {
                const uint32_t fi = active_faces[idx];
                lightsurf_t &ls = light_surfaces[fi];
                if (!(ls.object_channel_mask & CHANNEL_MASK_DEFAULT)) {
                    continue;
                }
                if (!CanPvsSeeSky(sky_pvs, ls.pvs_ptr, ls.pvs_all_visible)) {
                    continue;
                }

                const qplane3f &plane = ls.plane;
                const aabb3f &sb = ls.sample_bounds;
                const bool check_plane = (!ls.curved && !ls.twosided);
                const bool twosided = ls.twosided;
                const bool uniform_normal = ls.uniform_normal;
                const qvec3f &unif_norm = ls.first_unoccluded_normal;

                surviving.clear();
                for (uint32_t gi = 0; gi < static_cast<uint32_t>(gpu_suns.size()); ++gi) {
                    const sun_t *sun = suns[valid_sun_indices[gi]];
                    const qvec3f &incoming = sun->sunvec_normalized;
                    if (check_plane && qv::dot(incoming, plane.normal) < -LIGHT_ANGLE_EPSILON) {
                        continue;
                    }
                    if (!SampleBoundsCanReachSkyBounds(sb, sky_bounds, incoming)) {
                        continue;
                    }
                    if (uniform_normal) {
                        float angle = qv::dot(incoming, unif_norm);
                        if (twosided && angle < 0.0f) {
                            angle = -angle;
                        }
                        angle = std::max(0.0f, angle);
                        angle = (1.0f - sun->anglescale) + sun->anglescale * angle;
                        const qvec3f max_col = sun->sunlight_color * ((angle * sun->sunlight) * (1.0f / 255.0f));
                        if (fabsf(LightSample_Brightness(max_col)) <= gate) {
                            continue;
                        }
                    }
                    surviving.push_back(style_sun_t{sun->style, gi});
                }

                if (surviving.empty()) {
                    continue;
                }

                const uint32_t face_sample_base = static_cast<uint32_t>(sh.samples.size());
                const uint32_t face_orig_base = static_cast<uint32_t>(sh.orig_sample_indices.size());
                const uint32_t self_mid = FaceModelIdx(bsp, ls) & 0x3FFFFFFFu;
                const uint32_t meta_bits =
                    self_mid | (ls.twosided ? 0x40000000u : 0u) | (ls.nodirt ? 0x80000000u : 0u);
                for (size_t i = 0; i < ls.samples.size(); ++i) {
                    const auto &smp = ls.samples[i];
                    if (!smp.occluded) {
                        sh.samples.push_back(metal_direct_sample_t{
                            smp.point[0], smp.point[1], smp.point[2], meta_bits,
                            smp.normal[0], smp.normal[1], smp.normal[2], smp.dirtscale_default,
                            smp.occlusion, 0.0f, 0.0f, 0.0f});
                        sh.orig_sample_indices.push_back(static_cast<uint32_t>(i));
                    }
                }
                const uint32_t cs_count = static_cast<uint32_t>(sh.samples.size()) - face_sample_base;
                if (cs_count == 0) {
                    continue;
                }

                bool multi_style = false;
                const int32_t first_style = surviving[0].style;
                for (size_t k = 1; k < surviving.size(); ++k) {
                    if (surviving[k].style != first_style) {
                        multi_style = true;
                        break;
                    }
                }
                if (multi_style) {
                    std::sort(surviving.begin(), surviving.end(),
                        [](const style_sun_t &a, const style_sun_t &b) { return a.style < b.style; });
                }

                size_t run_start = 0;
                while (run_start < surviving.size()) {
                    const int32_t run_style = surviving[run_start].style;
                    size_t run_end = run_start + 1;
                    while (run_end < surviving.size() && surviving[run_end].style == run_style) {
                        ++run_end;
                    }

                    for (size_t cur = run_start; cur < run_end; cur += MAX_SUN_SLICE) {
                        const size_t slice_end = std::min(run_end, cur + MAX_SUN_SLICE);
                        const uint32_t ref_base = static_cast<uint32_t>(sh.light_refs.size());
                        const uint32_t ref_cnt = static_cast<uint32_t>(slice_end - cur);
                        for (size_t k = cur; k < slice_end; ++k) {
                            sh.light_refs.push_back(surviving[k].gpu_idx);
                        }
                        for (uint32_t s0 = 0; s0 < cs_count; s0 += 32u) {
                            const uint32_t sc = std::min<uint32_t>(32u, cs_count - s0);
                            const uint32_t out_off = static_cast<uint32_t>(sh.out_count);
                            sh.tasks.push_back(metal_vpl_warp_task_t{
                                face_sample_base + s0, ref_base, out_off, sc | (ref_cnt << 8)});
                            sh.task_metas.push_back(gpu_direct_task_meta_t{
                                fi, face_orig_base + s0, out_off, sc, run_style});
                            sh.out_count += sc;
                            sh.candidate_rays += static_cast<size_t>(sc) * ref_cnt;
                        }
                    }

                    run_start = run_end;
                }
            }
        });
        const auto tcull1 = clk::now();

        size_t total_samples = 0, total_refs = 0, total_tasks = 0, total_out = 0, total_cands = 0;
        for (size_t s = 0; s < GPU_WAVEFRONT_SHARDS; ++s) {
            auto &sh = cur_slot.shards[s];
            sh.gpu_sample_base = total_samples;
            sh.gpu_ref_base = total_refs;
            sh.gpu_task_base = total_tasks;
            sh.gpu_out_base = total_out;
            total_samples += sh.samples.size();
            total_refs += sh.light_refs.size();
            total_tasks += sh.tasks.size();
            total_out += sh.out_count;
            total_cands += sh.candidate_rays;
        }

        if (prof) {
            t_cull += std::chrono::duration<double>(tcull1 - tcull0).count();
        }

        if (total_tasks > 0) {
            const auto tcopy0 = clk::now();
            cur_slot.gpu_slot = Metal_AcquireDirectSlot(cur_idx, total_samples, total_refs, total_tasks, total_out);
            tbb::parallel_for(static_cast<size_t>(0), GPU_WAVEFRONT_SHARDS, [&](size_t s) {
                const auto &sh = cur_slot.shards[s];
                if (!sh.samples.empty()) {
                    std::memcpy(cur_slot.gpu_slot.samples + sh.gpu_sample_base, sh.samples.data(),
                        sh.samples.size() * sizeof(metal_direct_sample_t));
                }
                if (!sh.light_refs.empty()) {
                    std::memcpy(cur_slot.gpu_slot.light_refs + sh.gpu_ref_base, sh.light_refs.data(),
                        sh.light_refs.size() * sizeof(uint32_t));
                }
                if (!sh.tasks.empty()) {
                    metal_vpl_warp_task_t *dst = cur_slot.gpu_slot.tasks + sh.gpu_task_base;
                    const uint32_t sb = static_cast<uint32_t>(sh.gpu_sample_base);
                    const uint32_t rb = static_cast<uint32_t>(sh.gpu_ref_base);
                    const uint32_t ob = static_cast<uint32_t>(sh.gpu_out_base);
                    for (size_t t = 0; t < sh.tasks.size(); ++t) {
                        const auto &src = sh.tasks[t];
                        dst[t] = metal_vpl_warp_task_t{
                            src.sample_base + sb, src.vpl_ref_base + rb, src.out_base + ob, src.counts_packed};
                    }
                }
            });
            const auto tcopy1 = clk::now();
            if (prof) {
                t_copy += std::chrono::duration<double>(tcopy1 - tcopy0).count();
                prof_candidates += total_cands;
                prof_tasks += total_tasks;
                prof_batches++;
            }

            Metal_SubmitSkySlot(cur_idx, total_tasks, gate);
            cur_slot.active = true;

            HarvestDirectSlot(bsp, light_surfaces, slots[prev_idx], prev_idx, has_filter, t_wait, t_scatter, prof);
            cur_idx = prev_idx;
        }

        if (batch_face_count > 0) {
            const double bpf = static_cast<double>(std::max<size_t>(total_cands, 1)) / batch_face_count;
            smoothed_cand_per_face = (smoothed_cand_per_face == 0.0) ? bpf : (0.5 * smoothed_cand_per_face + 0.5 * bpf);
            if (smoothed_cand_per_face > 0.0) {
                const size_t desired = static_cast<size_t>(TARGET_BATCH_CANDIDATES / smoothed_cand_per_face);
                chunk_faces = std::clamp<size_t>(desired, 64, 16384);
            }
        }

        pos = end;
    }

    HarvestDirectSlot(bsp, light_surfaces, slots[cur_idx ^ 1], cur_idx ^ 1, has_filter, t_wait, t_scatter, prof);

    if (prof) {
        const double t_tot = std::chrono::duration<double>(clk::now() - t_pass_start).count();
        logging::print(
            "[GPU sky native] suns={} cands={:.2f}M warps={} batches={} cull={:.3f}s copy={:.3f}s wait={:.3f}s scatter={:.3f}s total={:.3f}s\n",
            gpu_suns.size(), prof_candidates / 1e6, prof_tasks, prof_batches, t_cull, t_copy, t_wait, t_scatter, t_tot);
    }
}

static inline float AabbBoxMinDistSq(const aabb3f &a, const aabb3f &b)
{
    float d2 = 0.0f;
    for (int i = 0; i < 3; ++i) {
        if (a.maxs()[i] < b.mins()[i]) {
            const float d = b.mins()[i] - a.maxs()[i];
            d2 += d * d;
        } else if (b.maxs()[i] < a.mins()[i]) {
            const float d = a.mins()[i] - b.maxs()[i];
            d2 += d * d;
        }
    }
    return d2;
}

struct gpu_vpl_task_meta_t
{
    uint32_t face_idx;
    uint32_t orig_idx_offset;
    uint32_t out_offset;
    uint32_t sample_count;
    int32_t style;
};

struct gpu_vpl_shard_t
{
    std::vector<metal_vpl_sample_t> samples;
    std::vector<uint32_t> orig_sample_indices;
    std::vector<uint32_t> orig_face_indices;
    std::vector<uint32_t> vpl_refs;
    std::vector<metal_vpl_warp_task_t> tasks;
    std::vector<gpu_vpl_task_meta_t> task_metas;
    size_t out_count = 0;
    size_t candidate_rays = 0;

    size_t gpu_sample_base = 0;
    size_t gpu_vpl_ref_base = 0;
    size_t gpu_task_base = 0;
    size_t gpu_out_base = 0;
};

static inline uint64_t PackSpatialCellKey(const qvec3f &c, float inv_cell, uint32_t extra_bits)
{
    const uint64_t cx = static_cast<uint64_t>(static_cast<int64_t>(std::floor(c[0] * inv_cell)) + 524288ll) & 0xFFFFFull;
    const uint64_t cy = static_cast<uint64_t>(static_cast<int64_t>(std::floor(c[1] * inv_cell)) + 524288ll) & 0xFFFFFull;
    const uint64_t cz = static_cast<uint64_t>(static_cast<int64_t>(std::floor(c[2] * inv_cell)) + 524288ll) & 0xFFFFFull;
    return (cx << 44) | (cy << 24) | (cz << 4) | (extra_bits & 0xFu);
}

static inline uint32_t DominantNormalBucket6(const qvec3f &n)
{
    const float ax = fabsf(n[0]);
    const float ay = fabsf(n[1]);
    const float az = fabsf(n[2]);
    if (ax >= ay && ax >= az) {
        return n[0] >= 0.0f ? 0u : 1u;
    }
    if (ay >= az) {
        return n[1] >= 0.0f ? 2u : 3u;
    }
    return n[2] >= 0.0f ? 4u : 5u;
}

static inline const uint8_t *ResolveClusterPvs(
    const uint8_t *const *ptrs, uint32_t count, size_t pvssize, std::vector<uint8_t> &scratch)
{
    if (count == 0) {
        return nullptr;
    }
    if (count == 1) {
        return ptrs[0];
    }
    scratch.resize(pvssize);
    std::memcpy(scratch.data(), ptrs[0], pvssize);
    const size_t n64 = pvssize >> 3;
    for (uint32_t p = 1; p < count; ++p) {
        const uint8_t *src = ptrs[p];
        uint64_t *dst64 = reinterpret_cast<uint64_t *>(scratch.data());
        const uint64_t *src64 = reinterpret_cast<const uint64_t *>(src);
        for (size_t i = 0; i < n64; ++i) {
            dst64[i] |= src64[i];
        }
        for (size_t i = n64 << 3; i < pvssize; ++i) {
            scratch[i] |= src[i];
        }
    }
    return scratch.data();
}

static inline bool SurfaceLight_VisCullPtr(
    const uint8_t *pvs_ptr, bool pvs_all_visible, const lightsurf_t *lightsurf_b)
{
    if (light_options.visapprox.value() == visapprox_t::VIS) {
        if (pvs_ptr == nullptr && !pvs_all_visible) {
            return false;
        }
        for (int32_t vb : lightsurf_b->leaf_vis_bits) {
            if (vb == VIS_BIT_NEVER_CULL) {
                continue;
            }
            if (pvs_all_visible) {
                if (vb == VIS_BIT_ALWAYS_CULL) {
                    return true;
                }
                continue;
            }
            if (vb == VIS_BIT_ALWAYS_CULL || !(pvs_ptr[vb >> 3] & (1 << (vb & 7)))) {
                return true;
            }
        }
    }
    return false;
}

struct gpu_vpl_slot_state_t
{
    gpu_vpl_shard_t shards[GPU_WAVEFRONT_SHARDS];
    metal_vpl_out_t *gpu_out_colors = nullptr;
    bool active = false;
};

static float GpuLightcutErrThreshold()
{
    static float val = []() {
        const char *env = std::getenv("LIGHT_GPU_LIGHTCUT_ERR");
        if (env && *env) {
            return std::max(0.0f, std::strtof(env, nullptr));
        }
        return 0.5f; // RGB units out of 255 (~0.002 in HDR)
    }();
    return val;
}

static bool GpuBounceFullSupersample()
{
    static bool val = (std::getenv("LIGHT_GPU_BOUNCE_FULL") != nullptr);
    return val;
}

struct vpl_tree_leaf_t
{
    uint32_t gpu_vpl_idx;
    uint32_t point_count;
    aabb3f bounds;
    qvec3f centroid;
    qvec3f normal;
    qvec3f total_col_int;
    float total_power;
    float max_dist_sq;
    qvec3f rep_pos;
    int32_t vis_bit;
    const lightsurf_t *surf;
};

struct vpl_tree_node_t
{
    aabb3f bounds;
    qvec3f norm_min;
    qvec3f norm_max;
    qvec3f avg_normal;
    qvec3f weighted_centroid;
    qvec3f rep_pos;
    qvec3f total_col_int;
    float total_power;
    float min_normal_dot;
    float max_dist_sq;
    float radius;
    uint32_t rep_vpl_idx;
    uint32_t left;  // if count == 0: left child (right = left + 1); else first leaf index
    uint32_t count; // 0 = internal, >0 = leaf count
    int32_t rep_vis_bit;
    int32_t vis_bits[8];
    uint8_t vis_count; // 0..8 exact unique vis_bits, 9 = >8 (vis_bits[0..7] holds 8 samples)
};

struct vpl_tree_group_t
{
    int32_t style = 0;
    uint32_t flags = 0; // bit0=omni, bit1=rescale
    float scale_atten = 1.0f;
    std::vector<vpl_tree_leaf_t> leaves;
    std::vector<vpl_tree_node_t> nodes;
};

struct gpu_vpl_light_tree_t
{
    std::vector<metal_vpl_t> gpu_vpls;
    std::vector<metal_vpl_point_t> gpu_points;
    std::vector<uint32_t> chunk_point_counts;
    std::vector<aabb3f> chunk_bounds;
    std::vector<vpl_tree_group_t> groups;
    size_t orig_vpl_chunks = 0;
    size_t orig_points = 0;
    size_t rep_nodes_created = 0;
};

static inline void MergeNodeVisBits(vpl_tree_node_t &dst, const int32_t *src_bits, uint8_t src_cnt)
{
    if (dst.vis_count == 1 && dst.vis_bits[0] == VIS_BIT_NEVER_CULL) {
        return;
    }
    const uint8_t n = std::min<uint8_t>(src_cnt, 8);
    for (uint8_t i = 0; i < n; ++i) {
        const int32_t vb = src_bits[i];
        if (vb == VIS_BIT_ALWAYS_CULL) {
            continue;
        }
        if (vb == VIS_BIT_NEVER_CULL) {
            dst.vis_bits[0] = VIS_BIT_NEVER_CULL;
            dst.vis_count = 1;
            return;
        }
        bool found = false;
        const uint8_t cur_n = std::min<uint8_t>(dst.vis_count, 8);
        for (uint8_t j = 0; j < cur_n; ++j) {
            if (dst.vis_bits[j] == vb) {
                found = true;
                break;
            }
        }
        if (!found) {
            if (dst.vis_count < 8) {
                dst.vis_bits[dst.vis_count++] = vb;
            } else {
                dst.vis_count = 9;
            }
        }
    }
    if (src_cnt == 9 && dst.vis_count <= 8) {
        dst.vis_count = 9;
    }
}

static void BuildVplTreeNode(vpl_tree_group_t &grp, uint32_t node_idx, uint32_t first, uint32_t count,
    std::vector<metal_vpl_t> &gpu_vpls, std::vector<metal_vpl_point_t> &gpu_points,
    std::vector<uint32_t> &chunk_point_counts, size_t &rep_nodes_created)
{
    const bool omni = (grp.flags & 1u) != 0u;

    if (count <= 4) {
        vpl_tree_node_t node{};
        node.left = first;
        node.count = count;
        node.rep_vpl_idx = UINT32_MAX;
        node.norm_min = {1.0f, 1.0f, 1.0f};
        node.norm_max = {-1.0f, -1.0f, -1.0f};
        node.max_dist_sq = 0.0f;
        node.vis_count = 0;

        qvec3f nsum{0, 0, 0};
        qvec3f wc_sum{0, 0, 0};
        float psum = 0.0f;
        for (uint32_t i = first; i < first + count; ++i) {
            const auto &lf = grp.leaves[i];
            node.bounds += lf.bounds;
            node.total_col_int += lf.total_col_int;
            node.max_dist_sq = std::max(node.max_dist_sq, lf.max_dist_sq);
            const float w = std::max(lf.total_power, 1e-6f);
            wc_sum += lf.centroid * w;
            psum += w;
            if (!omni) {
                for (int a = 0; a < 3; ++a) {
                    node.norm_min[a] = std::min(node.norm_min[a], lf.normal[a]);
                    node.norm_max[a] = std::max(node.norm_max[a], lf.normal[a]);
                }
                nsum += lf.normal * w;
            }
            int32_t vb = lf.vis_bit;
            MergeNodeVisBits(node, &vb, 1);
        }
        node.total_power = std::max({node.total_col_int[0], node.total_col_int[1], node.total_col_int[2]});
        node.weighted_centroid = (psum > 0.0f) ? (wc_sum / psum) : grp.leaves[first].centroid;
        node.radius = 0.5f * qv::length(node.bounds.maxs() - node.bounds.mins());

        float best_d2 = FLT_MAX;
        node.rep_pos = grp.leaves[first].rep_pos;
        node.rep_vis_bit = grp.leaves[first].vis_bit;
        for (uint32_t i = first; i < first + count; ++i) {
            const float d2 = qv::length2(grp.leaves[i].rep_pos - node.weighted_centroid);
            if (d2 < best_d2) {
                best_d2 = d2;
                node.rep_pos = grp.leaves[i].rep_pos;
                node.rep_vis_bit = grp.leaves[i].vis_bit;
            }
        }

        if (omni) {
            node.avg_normal = {0, 0, 0};
            node.min_normal_dot = 1.0f;
        } else {
            const float nlen = qv::length(nsum);
            node.avg_normal = (nlen > 1e-6f) ? (nsum / nlen) : grp.leaves[first].normal;
            float md = 1.0f;
            for (uint32_t i = first; i < first + count; ++i) {
                md = std::min(md, qv::dot(node.avg_normal, grp.leaves[i].normal));
            }
            node.min_normal_dot = md;
        }

        if (count > 1 && (omni || node.min_normal_dot >= 0.55f) && node.total_power > 0.0f) {
            const uint32_t pt_idx = static_cast<uint32_t>(gpu_points.size());
            gpu_points.push_back(metal_vpl_point_t{node.rep_pos[0], node.rep_pos[1], node.rep_pos[2], 0.0f});
            node.rep_vpl_idx = static_cast<uint32_t>(gpu_vpls.size());
            gpu_vpls.push_back(metal_vpl_t{
                node.avg_normal[0], node.avg_normal[1], node.avg_normal[2], grp.scale_atten,
                node.total_col_int[0], node.total_col_int[1], node.total_col_int[2], node.max_dist_sq,
                pt_idx, 1u, grp.flags, 0u});
            chunk_point_counts.push_back(1u);
            rep_nodes_created++;
        }

        grp.nodes[node_idx] = node;
        return;
    }

    aabb3f cbounds;
    aabb3f nbounds;
    for (uint32_t i = first; i < first + count; ++i) {
        cbounds += grp.leaves[i].centroid;
        if (!omni) {
            nbounds += grp.leaves[i].normal;
        }
    }
    const qvec3f csize = cbounds.maxs() - cbounds.mins();
    int best_spatial_axis = 0;
    if (csize[1] > csize[best_spatial_axis])
        best_spatial_axis = 1;
    if (csize[2] > csize[best_spatial_axis])
        best_spatial_axis = 2;
    const float max_spatial = csize[best_spatial_axis];

    bool split_normal = false;
    int best_normal_axis = 0;
    if (!omni) {
        const qvec3f nsize = nbounds.maxs() - nbounds.mins();
        if (nsize[1] > nsize[best_normal_axis])
            best_normal_axis = 1;
        if (nsize[2] > nsize[best_normal_axis])
            best_normal_axis = 2;
        if (nsize[best_normal_axis] > 0.5f && nsize[best_normal_axis] * 192.0f > max_spatial) {
            split_normal = true;
        }
    }

    const uint32_t mid = first + count / 2;
    if (split_normal) {
        std::nth_element(grp.leaves.begin() + first, grp.leaves.begin() + mid, grp.leaves.begin() + first + count,
            [best_normal_axis](const vpl_tree_leaf_t &a, const vpl_tree_leaf_t &b) {
                return a.normal[best_normal_axis] < b.normal[best_normal_axis];
            });
    } else {
        std::nth_element(grp.leaves.begin() + first, grp.leaves.begin() + mid, grp.leaves.begin() + first + count,
            [best_spatial_axis](const vpl_tree_leaf_t &a, const vpl_tree_leaf_t &b) {
                return a.centroid[best_spatial_axis] < b.centroid[best_spatial_axis];
            });
    }

    const uint32_t left_idx = static_cast<uint32_t>(grp.nodes.size());
    grp.nodes.emplace_back();
    grp.nodes.emplace_back();

    BuildVplTreeNode(grp, left_idx, first, mid - first, gpu_vpls, gpu_points, chunk_point_counts, rep_nodes_created);
    BuildVplTreeNode(
        grp, left_idx + 1, mid, first + count - mid, gpu_vpls, gpu_points, chunk_point_counts, rep_nodes_created);

    const vpl_tree_node_t &L = grp.nodes[left_idx];
    const vpl_tree_node_t &R = grp.nodes[left_idx + 1];

    vpl_tree_node_t node{};
    node.left = left_idx;
    node.count = 0;
    node.rep_vpl_idx = UINT32_MAX;
    node.bounds = L.bounds + R.bounds;
    node.radius = 0.5f * qv::length(node.bounds.maxs() - node.bounds.mins());
    node.total_col_int = L.total_col_int + R.total_col_int;
    node.total_power = std::max({node.total_col_int[0], node.total_col_int[1], node.total_col_int[2]});
    node.max_dist_sq = std::max(L.max_dist_sq, R.max_dist_sq);

    const float wl = std::max(L.total_power, 1e-6f);
    const float wr = std::max(R.total_power, 1e-6f);
    node.weighted_centroid = (L.weighted_centroid * wl + R.weighted_centroid * wr) / (wl + wr);

    const float dl = qv::length2(L.rep_pos - node.weighted_centroid);
    const float dr = qv::length2(R.rep_pos - node.weighted_centroid);
    if (dl <= dr) {
        node.rep_pos = L.rep_pos;
        node.rep_vis_bit = L.rep_vis_bit;
    } else {
        node.rep_pos = R.rep_pos;
        node.rep_vis_bit = R.rep_vis_bit;
    }

    node.vis_count = 0;
    MergeNodeVisBits(node, L.vis_bits, L.vis_count);
    MergeNodeVisBits(node, R.vis_bits, R.vis_count);

    if (omni) {
        node.norm_min = {0, 0, 0};
        node.norm_max = {0, 0, 0};
        node.avg_normal = {0, 0, 0};
        node.min_normal_dot = 1.0f;
    } else {
        for (int a = 0; a < 3; ++a) {
            node.norm_min[a] = std::min(L.norm_min[a], R.norm_min[a]);
            node.norm_max[a] = std::max(L.norm_max[a], R.norm_max[a]);
        }
        const qvec3f nsum = L.avg_normal * wl + R.avg_normal * wr;
        const float nlen = qv::length(nsum);
        node.avg_normal = (nlen > 1e-6f) ? (nsum / nlen) : L.avg_normal;

        // Conservative lower bound on dot(avg_normal, n) for any n in [norm_min, norm_max]
        float md = 0.0f;
        for (int a = 0; a < 3; ++a) {
            md += std::min(node.avg_normal[a] * node.norm_min[a], node.avg_normal[a] * node.norm_max[a]);
        }
        node.min_normal_dot = md;
    }

    if ((omni || node.min_normal_dot >= 0.55f) && node.total_power > 0.0f) {
        const uint32_t pt_idx = static_cast<uint32_t>(gpu_points.size());
        gpu_points.push_back(metal_vpl_point_t{node.rep_pos[0], node.rep_pos[1], node.rep_pos[2], 0.0f});
        node.rep_vpl_idx = static_cast<uint32_t>(gpu_vpls.size());
        gpu_vpls.push_back(metal_vpl_t{
            node.avg_normal[0], node.avg_normal[1], node.avg_normal[2], grp.scale_atten,
            node.total_col_int[0], node.total_col_int[1], node.total_col_int[2], node.max_dist_sq,
            pt_idx, 1u, grp.flags, 0u});
        chunk_point_counts.push_back(1u);
        rep_nodes_created++;
    }

    grp.nodes[node_idx] = node;
}

static void BuildGpuVplLightTree(const vpl_accel_t &accel, const settings::worldspawn_keys &cfg, float standard_scale,
    float sky_scale, bool build_hierarchy, gpu_vpl_light_tree_t &tree)
{
    tree = {};
    const size_t total_compact_vpls = accel.bvh.items.size() + accel.unbounded.size();
    if (total_compact_vpls == 0) {
        return;
    }

    const float scaledist = cfg.scaledist.value();
    constexpr size_t MAX_VPL_CHUNK_POINTS = 32;

    tree.gpu_vpls.reserve(total_compact_vpls * 3);
    tree.gpu_points.reserve(total_compact_vpls * 8);
    tree.chunk_point_counts.reserve(total_compact_vpls * 3);
    tree.chunk_bounds.reserve(total_compact_vpls * 2);

    struct group_key_t
    {
        int32_t style;
        uint32_t flags;
        uint32_t atten_bits;
        uint8_t norm_bucket; // 0..5 cube-face orientation bucket for directional VPLs, 6 for omni
        bool operator==(const group_key_t &o) const
        {
            return style == o.style && flags == o.flags && atten_bits == o.atten_bits && norm_bucket == o.norm_bucket;
        }
    };
    struct group_key_hash_t
    {
        size_t operator()(const group_key_t &k) const
        {
            return (static_cast<size_t>(k.style) * 2654435761ull) ^ (static_cast<size_t>(k.flags) << 17) ^
                   (static_cast<size_t>(k.norm_bucket) << 25) ^ static_cast<size_t>(k.atten_bits);
        }
    };
    std::unordered_map<group_key_t, size_t, group_key_hash_t> group_map;

    auto normal_cube_bucket = [](const qvec3f &n, bool omni) -> uint8_t {
        if (omni)
            return 6;
        const float ax = std::fabs(n[0]), ay = std::fabs(n[1]), az = std::fabs(n[2]);
        if (ax >= ay && ax >= az)
            return (n[0] >= 0.0f) ? 0 : 1;
        if (ay >= az)
            return (n[1] >= 0.0f) ? 2 : 3;
        return (n[2] >= 0.0f) ? 4 : 5;
    };

    auto add_cv = [&](const compact_vpl_t &cv) {
        const surfacelight_t &vpl = *cv.surf->vpl;
        const auto &vs = *cv.style;
        const bool omni = vs.omnidirectional;
        const float scale_atten = scaledist * vs.atten;
        const float base_scale = omni ? sky_scale : standard_scale;
        const qvec3f color_intensity = vs.color * (vs.intensity * base_scale);
        const float point_max_dist_sq =
            std::isfinite(cv.point_max_dist) ? (cv.point_max_dist * cv.point_max_dist) : FLT_MAX;
        const uint32_t flags = (omni ? 1u : 0u) | (vs.rescale ? 2u : 0u);

        int32_t leaf_vb = VIS_BIT_NEVER_CULL;
        if (!cv.surf->leaf_vis_bits.empty()) {
            leaf_vb = cv.surf->leaf_vis_bits[0];
        }

        uint32_t atten_bits = 0;
        std::memcpy(&atten_bits, &scale_atten, sizeof(uint32_t));
        const group_key_t gkey{vs.style, flags, atten_bits, normal_cube_bucket(vpl.surfnormal, omni)};
        size_t gidx = 0;
        auto it = group_map.find(gkey);
        if (it == group_map.end()) {
            gidx = tree.groups.size();
            group_map.emplace(gkey, gidx);
            vpl_tree_group_t g;
            g.style = vs.style;
            g.flags = flags;
            g.scale_atten = scale_atten;
            tree.groups.push_back(std::move(g));
        } else {
            gidx = it->second;
        }
        auto &grp = tree.groups[gidx];

        const size_t npts = vpl.points.size();
        for (size_t p0 = 0; p0 < npts; p0 += MAX_VPL_CHUNK_POINTS) {
            const size_t p1 = std::min(npts, p0 + MAX_VPL_CHUNK_POINTS);
            const uint32_t gpu_pt_base = static_cast<uint32_t>(tree.gpu_points.size());
            aabb3f cb;
            qvec3f csum{0, 0, 0};
            for (size_t p = p0; p < p1; ++p) {
                const qvec3f &pt = vpl.points[p];
                tree.gpu_points.push_back(metal_vpl_point_t{pt[0], pt[1], pt[2], 0.0f});
                cb += pt;
                csum += pt;
            }
            const uint32_t cnt = static_cast<uint32_t>(p1 - p0);
            const qvec3f centroid = csum / static_cast<float>(cnt);
            qvec3f rep_pos = vpl.points[p0];
            float best_d2 = FLT_MAX;
            for (size_t p = p0; p < p1; ++p) {
                const float d2 = qv::length2(vpl.points[p] - centroid);
                if (d2 < best_d2) {
                    best_d2 = d2;
                    rep_pos = vpl.points[p];
                }
            }

            const uint32_t vpl_idx = static_cast<uint32_t>(tree.gpu_vpls.size());
            tree.gpu_vpls.push_back(metal_vpl_t{
                vpl.surfnormal[0], vpl.surfnormal[1], vpl.surfnormal[2], scale_atten,
                color_intensity[0], color_intensity[1], color_intensity[2], point_max_dist_sq,
                gpu_pt_base, cnt, flags, 0u});
            tree.chunk_point_counts.push_back(cnt);
            tree.chunk_bounds.push_back(cb);

            if (build_hierarchy) {
                const qvec3f tot_ci = color_intensity * static_cast<float>(cnt);
                const float tot_pow = std::max({tot_ci[0], tot_ci[1], tot_ci[2]});
                grp.leaves.push_back(vpl_tree_leaf_t{
                    vpl_idx, cnt, cb, centroid, omni ? qvec3f{0, 0, 0} : vpl.surfnormal,
                    tot_ci, tot_pow, point_max_dist_sq, rep_pos, leaf_vb, cv.surf});
            }
        }
    };

    for (const compact_vpl_t &cv : accel.bvh.items) {
        add_cv(cv);
    }
    for (const compact_vpl_t &cv : accel.unbounded) {
        add_cv(cv);
    }

    tree.orig_vpl_chunks = tree.gpu_vpls.size();
    tree.orig_points = tree.gpu_points.size();

    if (build_hierarchy) {
        for (auto &grp : tree.groups) {
            if (grp.leaves.empty()) {
                continue;
            }
            grp.nodes.reserve(grp.leaves.size() * 2);
            grp.nodes.emplace_back();
            BuildVplTreeNode(grp, 0, 0, static_cast<uint32_t>(grp.leaves.size()), tree.gpu_vpls, tree.gpu_points,
                tree.chunk_point_counts, tree.rep_nodes_created);
        }
    }
}

struct style_chunk_ref_t
{
    int32_t style;
    uint32_t chunk_idx;
};

static void QueryGpuVplLightTree(const gpu_vpl_light_tree_t &tree, const aabb3f &sb, const lightsurf_t *ls,
    const uint8_t *pvs_ptr, bool pvs_all_visible, bool check_surf_plane, const qvec3f &sn, float min_s_along_sn,
    bool use_vis_cull, float hotspot_clamp, float skydist, float lightcut_err,
    std::vector<style_chunk_ref_t> &out_surviving)
{
    const float sb_half_diag = qv::length(sb.maxs() - sb.mins()) * 0.5f;
    const bool has_pvs = use_vis_cull && (pvs_ptr != nullptr || pvs_all_visible);
    constexpr float MAX_ANG_RATIO = 0.50f;
    constexpr float MAX_DIM_ANG_RATIO = 0.70f;

    auto vis_cull_bit = [&](int32_t vb) -> bool {
        if (vb == VIS_BIT_NEVER_CULL)
            return false;
        if (pvs_all_visible)
            return vb == VIS_BIT_ALWAYS_CULL;
        if (pvs_ptr == nullptr)
            return false;
        if (vb == VIS_BIT_ALWAYS_CULL)
            return true;
        return !(pvs_ptr[vb >> 3] & (1 << (vb & 7)));
    };

    uint32_t stack[96];
    for (const auto &grp : tree.groups) {
        if (grp.nodes.empty()) {
            continue;
        }
        const bool omni = (grp.flags & 1u) != 0u;
        const bool rescale = (grp.flags & 2u) != 0u;
        const int32_t style = grp.style;
        const float scale_atten = grp.scale_atten;

        int sp = 0;
        stack[sp++] = 0;
        while (sp > 0) {
            const vpl_tree_node_t &N = grp.nodes[stack[--sp]];
            const float min_d2 = AabbBoxMinDistSq(sb, N.bounds);
            if (N.max_dist_sq < FLT_MAX && min_d2 >= N.max_dist_sq) {
                continue;
            }

            float max_emit_dot = 1.0f;
            float max_recv_dot = 1.0f;
            if (!omni) {
                const float max_dist = std::max(0.01f, std::sqrt(min_d2) + 2.0f * (sb_half_diag + N.radius));
                const float eps_thresh = -LIGHT_ANGLE_EPSILON * max_dist - 1e-4f;

                if (check_surf_plane) {
                    max_recv_dot = AabbSupportMax(N.bounds, sn) - min_s_along_sn;
                    if (max_recv_dot < eps_thresh) {
                        continue;
                    }
                }

                // Conservative upper bound on dot(vnorm, sp - vp) over N.norm_min..N.norm_max and sb - N.bounds
                const qvec3f dmin = sb.mins() - N.bounds.maxs();
                const qvec3f dmax = sb.maxs() - N.bounds.mins();
                float max_dot = 0.0f;
                for (int a = 0; a < 3; ++a) {
                    const float p0 = N.norm_min[a] * dmin[a];
                    const float p1 = N.norm_min[a] * dmax[a];
                    const float p2 = N.norm_max[a] * dmin[a];
                    const float p3 = N.norm_max[a] * dmax[a];
                    max_dot += std::max(std::max(p0, p1), std::max(p2, p3));
                }
                if (max_dot < eps_thresh) {
                    continue;
                }
                max_emit_dot = max_dot;
            }

            bool pvs_all_ok = true;
            uint8_t vis_ok = 0;
            uint8_t vn = 0;
            if (has_pvs && N.vis_count > 0) {
                vn = std::min<uint8_t>(N.vis_count, 8);
                for (uint8_t i = 0; i < vn; ++i) {
                    if (!vis_cull_bit(N.vis_bits[i])) {
                        vis_ok++;
                    }
                }
                if (N.vis_count <= 8 && vis_ok == 0) {
                    continue; // Entire subtree is PVS-invisible
                }
                pvs_all_ok = (vis_ok == vn);
            }

            // Lightcut acceptance check (exact conservative cosine + distance + angular error bound)
            if (lightcut_err > 0.0f && N.rep_vpl_idx != UINT32_MAX && min_d2 > 1.0f) {
                const float min_dist = std::sqrt(min_d2);
                const float ang_ratio = N.radius / min_dist;
                if (ang_ratio <= 1.25f) {
                    const float eval_d = omni ? (min_dist + skydist) : min_dist;
                    const float d_clamped = std::max(scale_atten * eval_d, hotspot_clamp);

                    float cos_bound = 0.5f;
                    if (!omni) {
                        float ce = std::clamp(max_emit_dot / min_dist, 0.0f, 1.0f);
                        if (rescale)
                            ce = 0.5f + 0.5f * ce;
                        float cr = 1.0f;
                        if (check_surf_plane) {
                            cr = std::clamp(max_recv_dot / min_dist, 0.0f, 1.0f);
                            if (rescale)
                                cr = 0.5f + 0.5f * cr;
                        }
                        cos_bound = ce * cr;
                    }
                    const float max_contrib = cos_bound * N.total_power / (d_clamped * d_clamped);
                    const float geom_err =
                        2.0f * ang_ratio + (omni ? 0.0f : std::max(0.0f, 1.0f - N.min_normal_dot));

                    if (!has_pvs || pvs_all_ok) {
                        if ((ang_ratio <= MAX_ANG_RATIO && max_contrib * geom_err <= lightcut_err) ||
                            (ang_ratio <= MAX_DIM_ANG_RATIO && max_contrib <= 0.5f * lightcut_err) ||
                            (max_contrib <= 0.1f * lightcut_err)) {
                            out_surviving.push_back(style_chunk_ref_t{style, N.rep_vpl_idx});
                            continue;
                        }
                    } else if (ang_ratio <= MAX_DIM_ANG_RATIO && vis_ok * 2 >= vn &&
                               max_contrib <= 0.35f * lightcut_err && !vis_cull_bit(N.rep_vis_bit)) {
                        // Mixed-PVS far cluster whose ENTIRE brightness is tiny and majority visible
                        out_surviving.push_back(style_chunk_ref_t{style, N.rep_vpl_idx});
                        continue;
                    }
                }
            }

            if (N.count > 0) {
                for (uint32_t k = N.left; k < N.left + N.count; ++k) {
                    const auto &lf = grp.leaves[k];
                    if (lf.max_dist_sq < FLT_MAX && AabbBoxMinDistSq(sb, lf.bounds) >= lf.max_dist_sq) {
                        continue;
                    }
                    if (has_pvs) {
                        if (lf.surf != nullptr) {
                            if (SurfaceLight_VisCullPtr(pvs_ptr, pvs_all_visible, lf.surf)) {
                                continue;
                            }
                        } else if (vis_cull_bit(lf.vis_bit)) {
                            continue;
                        }
                    }
                    if (!omni) {
                        const float lf_rad = 0.5f * qv::length(lf.bounds.maxs() - lf.bounds.mins());
                        const float max_dist = std::max(
                            0.01f, qv::length((sb.mins() + sb.maxs()) * 0.5f - lf.centroid) + sb_half_diag + lf_rad);
                        const float eps_thresh = -LIGHT_ANGLE_EPSILON * max_dist - 1e-4f;
                        if (AabbSupportMax(sb, lf.normal) - AabbSupportMin(lf.bounds, lf.normal) < eps_thresh) {
                            continue;
                        }
                        if (check_surf_plane && (AabbSupportMax(lf.bounds, sn) - min_s_along_sn) < eps_thresh) {
                            continue;
                        }
                    }
                    out_surviving.push_back(style_chunk_ref_t{style, lf.gpu_vpl_idx});
                }
            } else {
                stack[sp++] = N.left + 1;
                stack[sp++] = N.left;
            }
        }
    }
}

static void RunGpuSurfaceLightPass(const mbsp_t *bsp, std::span<lightsurf_t> light_surfaces,
    const std::vector<uint32_t> &active_faces, const settings::worldspawn_keys &cfg,
    std::optional<size_t> bounce_depth, float standard_scale, float sky_scale, float hotspot_clamp)
{
    if (active_faces.empty() || EmissiveLightSurfaces().empty()) {
        return;
    }

    // Ensure VPL acceleration BVH matches this pass
    if (!active_vpl_accel.built || active_vpl_accel.bounce_depth != bounce_depth ||
        active_vpl_accel.standard_scale != standard_scale || active_vpl_accel.sky_scale != sky_scale ||
        active_vpl_accel.hotspot_clamp != hotspot_clamp) {
        BuildVplAccel(cfg, bounce_depth, standard_scale, sky_scale, hotspot_clamp);
    }

    const size_t total_compact_vpls = active_vpl_accel.bvh.items.size() + active_vpl_accel.unbounded.size();
    if (total_compact_vpls == 0) {
        return;
    }

    const bool prof = GpuProfileEnabled();
    using clk = std::chrono::steady_clock;
    const auto t_pass_start = clk::now();

    const float surflight_gate = light_options.emissivequality.value() == emissivequality_t::HIGH ? 0.0f : 0.01f;
    const bool use_vis_cull = (light_options.visapprox.value() == visapprox_t::VIS);
    const float skydist = cfg.surflightskydist.value();
    const float lightcut_err = GpuLightcutErrThreshold();

    // Estimate total VPL points to decide whether to activate hierarchical Lightcuts
    size_t est_points = 0;
    for (const compact_vpl_t &cv : active_vpl_accel.bvh.items)
        est_points += cv.surf->vpl->points.size();
    for (const compact_vpl_t &cv : active_vpl_accel.unbounded)
        est_points += cv.surf->vpl->points.size();
    const bool use_lightcuts = (lightcut_err > 0.0f && est_points > 2048);

    gpu_vpl_light_tree_t vpl_tree;
    std::vector<std::pair<uint32_t, uint32_t>> vpl_chunks;
    const auto t_tree0 = clk::now();

    if (use_lightcuts) {
        BuildGpuVplLightTree(active_vpl_accel, cfg, standard_scale, sky_scale, true, vpl_tree);
    } else {
        // Exact non-hierarchical path for small scenes / unit tests / LIGHT_GPU_LIGHTCUT_ERR=0
        constexpr size_t MAX_VPL_CHUNK_POINTS = 32;
        const float scaledist = cfg.scaledist.value();
        vpl_chunks.assign(total_compact_vpls, {0, 0});
        vpl_tree.gpu_vpls.reserve(total_compact_vpls * 2);
        vpl_tree.gpu_points.reserve(total_compact_vpls * 8);
        vpl_tree.chunk_point_counts.reserve(total_compact_vpls * 2);
        vpl_tree.chunk_bounds.reserve(total_compact_vpls * 2);

        auto register_vpl = [&](const compact_vpl_t &cv) {
            const surfacelight_t &vpl = *cv.surf->vpl;
            const auto &vs = *cv.style;
            const bool omni = vs.omnidirectional;
            const float scale_atten = scaledist * vs.atten;
            const float base_scale = omni ? sky_scale : standard_scale;
            const qvec3f color_intensity = vs.color * (vs.intensity * base_scale);
            const float point_max_dist_sq =
                std::isfinite(cv.point_max_dist) ? (cv.point_max_dist * cv.point_max_dist) : FLT_MAX;
            const uint32_t flags = (omni ? 1u : 0u) | (vs.rescale ? 2u : 0u);

            const uint32_t first_chunk = static_cast<uint32_t>(vpl_tree.gpu_vpls.size());
            const size_t npts = vpl.points.size();
            for (size_t p0 = 0; p0 < npts; p0 += MAX_VPL_CHUNK_POINTS) {
                const size_t p1 = std::min(npts, p0 + MAX_VPL_CHUNK_POINTS);
                const uint32_t gpu_pt_base = static_cast<uint32_t>(vpl_tree.gpu_points.size());
                aabb3f cb;
                for (size_t p = p0; p < p1; ++p) {
                    const qvec3f &pt = vpl.points[p];
                    vpl_tree.gpu_points.push_back(metal_vpl_point_t{pt[0], pt[1], pt[2], 0.0f});
                    cb += pt;
                }
                const uint32_t cnt = static_cast<uint32_t>(p1 - p0);
                vpl_tree.gpu_vpls.push_back(metal_vpl_t{
                    vpl.surfnormal[0], vpl.surfnormal[1], vpl.surfnormal[2], scale_atten,
                    color_intensity[0], color_intensity[1], color_intensity[2], point_max_dist_sq,
                    gpu_pt_base, cnt, flags, 0u});
                vpl_tree.chunk_point_counts.push_back(cnt);
                vpl_tree.chunk_bounds.push_back(cb);
            }
            const uint32_t nchunks = static_cast<uint32_t>(vpl_tree.gpu_vpls.size()) - first_chunk;
            if (cv.orig_index < vpl_chunks.size()) {
                vpl_chunks[cv.orig_index] = {first_chunk, nchunks};
            }
        };
        for (const compact_vpl_t &cv : active_vpl_accel.bvh.items)
            register_vpl(cv);
        for (const compact_vpl_t &cv : active_vpl_accel.unbounded)
            register_vpl(cv);
        vpl_tree.orig_vpl_chunks = vpl_tree.gpu_vpls.size();
        vpl_tree.orig_points = vpl_tree.gpu_points.size();
    }
    const double t_tree = std::chrono::duration<double>(clk::now() - t_tree0).count();

    if (vpl_tree.gpu_vpls.empty()) {
        return;
    }

    Metal_UploadVpls(vpl_tree.gpu_vpls.data(), vpl_tree.gpu_vpls.size(), vpl_tree.gpu_points.data(),
        vpl_tree.gpu_points.size());

    // 2) Build spatial + normal-bucket face clusters for Lightcuts to keep 32-lane warps full
    //    and amortize CPU Lightcuts tree traversal across nearby co-oriented small faces.
    constexpr size_t MAX_SLICE_POINTS = 96;
    constexpr size_t TARGET_BATCH_CANDIDATES = 64ull * 1024ull * 1024ull;
    const int extra = light_options.extra.value();
    const bool decimate_bounce = bounce_depth.has_value() && (extra > 1) && !GpuBounceFullSupersample();
    const size_t pvssize = DecompressedVisSize(bsp);

    struct vpl_face_cluster_t
    {
        uint32_t face_start;
        uint32_t face_count;
        uint32_t pvs_start;
        uint8_t pvs_count;
        bool pvs_all_visible;
        bool check_surf_plane;
        aabb3f bounds;
        qvec3f normal;
    };

    std::vector<uint32_t> cluster_faces;
    cluster_faces.reserve(active_faces.size());
    std::vector<const uint8_t *> cluster_pvs_ptrs;
    cluster_pvs_ptrs.reserve(active_faces.size());
    std::vector<vpl_face_cluster_t> clusters;
    clusters.reserve(active_faces.size());

    auto push_single_face_cluster = [&](uint32_t fi) {
        const lightsurf_t &ls = light_surfaces[fi];
        const uint32_t fstart = static_cast<uint32_t>(cluster_faces.size());
        cluster_faces.push_back(fi);
        uint32_t pstart = static_cast<uint32_t>(cluster_pvs_ptrs.size());
        uint8_t pcnt = 0;
        if (!ls.pvs_all_visible && ls.pvs_ptr != nullptr) {
            cluster_pvs_ptrs.push_back(ls.pvs_ptr);
            pcnt = 1;
        }
        clusters.push_back(vpl_face_cluster_t{
            fstart, 1u, pstart, pcnt, ls.pvs_all_visible, (ls.uniform_normal && !ls.twosided),
            ls.sample_bounds, ls.first_unoccluded_normal});
    };

    if (use_lightcuts) {
        struct small_face_entry_t
        {
            uint64_t cell_key;
            uint32_t norm_key;
            uintptr_t pvs_addr;
            uint32_t fi;
            uint32_t est_n;
        };
        std::vector<small_face_entry_t> small_entries;
        small_entries.reserve(active_faces.size());
        constexpr float CELL_INV = 1.0f / 96.0f;
        constexpr uint32_t MERGE_THRESHOLD = 48u;
        constexpr uint32_t MAX_CLUSTER_EST = 128u;
        constexpr uint32_t MAX_CLUSTER_PVS = 4u;
        constexpr float MAX_CLUSTER_DIAG_SQ = 192.0f * 192.0f;

        auto quant_norm_key = [](const qvec3f &n) -> uint32_t {
            const uint32_t qx = static_cast<uint32_t>(static_cast<int>(std::lround(n[0] * 64.0f)) + 128) & 0xFFu;
            const uint32_t qy = static_cast<uint32_t>(static_cast<int>(std::lround(n[1] * 64.0f)) + 128) & 0xFFu;
            const uint32_t qz = static_cast<uint32_t>(static_cast<int>(std::lround(n[2] * 64.0f)) + 128) & 0xFFu;
            return (qx << 16) | (qy << 8) | qz;
        };

        for (uint32_t fi : active_faces) {
            const lightsurf_t &ls = light_surfaces[fi];
            if (!(ls.object_channel_mask & CHANNEL_MASK_DEFAULT)) {
                continue;
            }
            const uint32_t est_n = decimate_bounce
                ? static_cast<uint32_t>((ls.width / extra) * (ls.height / extra))
                : static_cast<uint32_t>(ls.unoccluded_count);
            if (est_n == 0) {
                continue;
            }
            if (est_n >= MERGE_THRESHOLD || ls.pvs_all_visible || ls.pvs_ptr == nullptr || pvssize == 0) {
                push_single_face_cluster(fi);
            } else {
                const qvec3f center = (ls.sample_bounds.mins() + ls.sample_bounds.maxs()) * 0.5f;
                const bool planar = (ls.uniform_normal && !ls.twosided);
                const uint32_t nb = planar ? DominantNormalBucket6(ls.first_unoccluded_normal) : 6u;
                const uint32_t nk = planar ? quant_norm_key(ls.first_unoccluded_normal) : 0xFFFFFFFFu;
                small_entries.push_back(small_face_entry_t{
                    PackSpatialCellKey(center, CELL_INV, nb), nk,
                    reinterpret_cast<uintptr_t>(ls.pvs_ptr), fi, est_n});
            }
        }

        std::sort(small_entries.begin(), small_entries.end(),
            [](const small_face_entry_t &a, const small_face_entry_t &b) {
                if (a.cell_key != b.cell_key)
                    return a.cell_key < b.cell_key;
                if (a.norm_key != b.norm_key)
                    return a.norm_key < b.norm_key;
                return a.pvs_addr < b.pvs_addr;
            });

        const uint8_t *uniq_pvs[MAX_CLUSTER_PVS];
        size_t i = 0;
        while (i < small_entries.size()) {
            const uint64_t ck = small_entries[i].cell_key;
            const uint32_t nk = small_entries[i].norm_key;
            size_t run_end = i + 1;
            while (run_end < small_entries.size() && small_entries[run_end].cell_key == ck &&
                   small_entries[run_end].norm_key == nk) {
                ++run_end;
            }

            size_t k = i;
            while (k < run_end) {
                const uint32_t fstart = static_cast<uint32_t>(cluster_faces.size());
                const lightsurf_t &ls0 = light_surfaces[small_entries[k].fi];
                aabb3f cb = ls0.sample_bounds;
                qvec3f ref_n = ls0.first_unoccluded_normal;
                const bool same_plane_norm = (ls0.uniform_normal && !ls0.twosided);
                uint32_t est_sum = small_entries[k].est_n;
                uint32_t n_pvs = 1;
                uniq_pvs[0] = ls0.pvs_ptr;
                cluster_faces.push_back(small_entries[k].fi);
                ++k;

                while (k < run_end) {
                    const auto &e = small_entries[k];
                    if (est_sum + e.est_n > MAX_CLUSTER_EST) {
                        break;
                    }
                    const lightsurf_t &ls = light_surfaces[e.fi];
                    if (same_plane_norm && qv::dot(ls.first_unoccluded_normal, ref_n) < 0.9999f) {
                        break;
                    }
                    const aabb3f next_b = cb + ls.sample_bounds;
                    if (qv::length2(next_b.maxs() - next_b.mins()) > MAX_CLUSTER_DIAG_SQ) {
                        break;
                    }
                    bool found_pvs = false;
                    for (uint32_t p = 0; p < n_pvs; ++p) {
                        if (uniq_pvs[p] == ls.pvs_ptr) {
                            found_pvs = true;
                            break;
                        }
                    }
                    if (!found_pvs) {
                        if (n_pvs >= MAX_CLUSTER_PVS) {
                            break;
                        }
                        uniq_pvs[n_pvs++] = ls.pvs_ptr;
                    }
                    cb = next_b;
                    est_sum += e.est_n;
                    cluster_faces.push_back(e.fi);
                    ++k;
                }

                const uint32_t pstart = static_cast<uint32_t>(cluster_pvs_ptrs.size());
                for (uint32_t p = 0; p < n_pvs; ++p) {
                    cluster_pvs_ptrs.push_back(uniq_pvs[p]);
                }
                clusters.push_back(vpl_face_cluster_t{
                    fstart, static_cast<uint32_t>(cluster_faces.size()) - fstart,
                    pstart, static_cast<uint8_t>(n_pvs), false, same_plane_norm, cb, ref_n});
            }
            i = run_end;
        }
    } else {
        for (uint32_t fi : active_faces) {
            const lightsurf_t &ls = light_surfaces[fi];
            if (!(ls.object_channel_mask & CHANNEL_MASK_DEFAULT)) {
                continue;
            }
            push_single_face_cluster(fi);
        }
    }

    if (clusters.empty()) {
        return;
    }

    gpu_vpl_slot_state_t slots[2];
    int cur_idx = 0;
    size_t chunk_clusters = std::clamp<size_t>(512, 32, clusters.size());
    double smoothed_cand_per_cluster = 0.0;

    double t_cull = 0.0, t_copy = 0.0, t_wait = 0.0, t_scatter = 0.0;
    size_t prof_candidates = 0, prof_tasks = 0, prof_batches = 0;

    auto harvest_slot = [&](int sidx) {
        auto &slot = slots[sidx];
        if (!slot.active) {
            return;
        }
        const auto tw0 = clk::now();
        Metal_WaitVplSlot(sidx);
        const auto tw1 = clk::now();
        const metal_vpl_out_t *all_out = slot.gpu_out_colors;

        tbb::parallel_for(static_cast<size_t>(0), GPU_WAVEFRONT_SHARDS, [&](size_t s) {
            const auto &sh = slot.shards[s];
            if (sh.task_metas.empty()) {
                return;
            }
            const metal_vpl_out_t *sh_out = all_out + sh.gpu_out_base;
            uint32_t cached_face = UINT32_MAX;
            int32_t cached_style = INVALID_LIGHTSTYLE;
            lightmap_t *cached_lm = nullptr;
            bool cached_dirty = false;

            auto flush_cached = [&]() {
                if (cached_dirty && cached_lm != nullptr) {
                    lightsurf_t &cls = light_surfaces[cached_face];
                    Lightmap_Save(bsp, &cls.lightmapsByStyle, &cls, cached_lm, cached_style);
                    cached_dirty = false;
                }
            };

            auto switch_face_style = [&](uint32_t fi, int32_t style) {
                if (fi != cached_face || style != cached_style) {
                    flush_cached();
                    cached_face = fi;
                    cached_style = style;
                    lightsurf_t &nls = light_surfaces[fi];
                    cached_lm = Lightmap_ForStyle(&nls.lightmapsByStyle, cached_style, &nls);
                }
            };

            for (const auto &tm : sh.task_metas) {
                const metal_vpl_out_t *res = sh_out + tm.out_offset;
                bool any_hit = false;
                for (uint32_t j = 0; j < tm.sample_count; ++j) {
                    if (res[j].hit_flag > 0.0f) {
                        any_hit = true;
                        break;
                    }
                }
                if (!any_hit) {
                    continue;
                }
                const uint32_t *orig_ids = sh.orig_sample_indices.data() + tm.orig_idx_offset;
                if (tm.face_idx != UINT32_MAX) {
                    switch_face_style(tm.face_idx, tm.style);
                    lightsurf_t &ls = light_surfaces[tm.face_idx];
                    if (decimate_bounce) {
                        const int lw = ls.width / extra;
                        for (uint32_t j = 0; j < tm.sample_count; ++j) {
                            if (res[j].hit_flag <= 0.0f) {
                                continue;
                            }
                            const uint32_t lux = orig_ids[j];
                            const int lu = static_cast<int>(lux % static_cast<uint32_t>(lw));
                            const int lv = static_cast<int>(lux / static_cast<uint32_t>(lw));
                            const qvec3f raw_col{res[j].r, res[j].g, res[j].b};
                            const int t0 = lv * extra;
                            const int s0 = lu * extra;
                            for (int dt = 0; dt < extra; ++dt) {
                                const int row = (t0 + dt) * ls.width + s0;
                                for (int ds = 0; ds < extra; ++ds) {
                                    const int si = row + ds;
                                    if (!ls.samples[si].occluded) {
                                        const qvec3f indirect = raw_col * ls.samples[si].dirtscale_default;
                                        cached_lm->samples[si].color += indirect;
                                        cached_lm->bounce_color += indirect;
                                    }
                                }
                            }
                        }
                    } else {
                        for (uint32_t j = 0; j < tm.sample_count; ++j) {
                            if (res[j].hit_flag <= 0.0f) {
                                continue;
                            }
                            const uint32_t si = orig_ids[j];
                            const qvec3f indirect =
                                qvec3f{res[j].r, res[j].g, res[j].b} * ls.samples[si].dirtscale_default;
                            cached_lm->samples[si].color += indirect;
                            cached_lm->bounce_color += indirect;
                        }
                    }
                    cached_dirty = true;
                } else {
                    const uint32_t *orig_faces = sh.orig_face_indices.data() + tm.orig_idx_offset;
                    for (uint32_t j = 0; j < tm.sample_count; ++j) {
                        if (res[j].hit_flag <= 0.0f) {
                            continue;
                        }
                        const uint32_t fi = orig_faces[j];
                        switch_face_style(fi, tm.style);
                        lightsurf_t &ls = light_surfaces[fi];
                        if (decimate_bounce) {
                            const int lw = ls.width / extra;
                            const uint32_t lux = orig_ids[j];
                            const int lu = static_cast<int>(lux % static_cast<uint32_t>(lw));
                            const int lv = static_cast<int>(lux / static_cast<uint32_t>(lw));
                            const qvec3f raw_col{res[j].r, res[j].g, res[j].b};
                            const int t0 = lv * extra;
                            const int s0 = lu * extra;
                            for (int dt = 0; dt < extra; ++dt) {
                                const int row = (t0 + dt) * ls.width + s0;
                                for (int ds = 0; ds < extra; ++ds) {
                                    const int si = row + ds;
                                    if (!ls.samples[si].occluded) {
                                        const qvec3f indirect = raw_col * ls.samples[si].dirtscale_default;
                                        cached_lm->samples[si].color += indirect;
                                        cached_lm->bounce_color += indirect;
                                    }
                                }
                            }
                        } else {
                            const uint32_t si = orig_ids[j];
                            const qvec3f indirect =
                                qvec3f{res[j].r, res[j].g, res[j].b} * ls.samples[si].dirtscale_default;
                            cached_lm->samples[si].color += indirect;
                            cached_lm->bounce_color += indirect;
                        }
                        cached_dirty = true;
                    }
                }
            }
            flush_cached();
        });

        const auto tw2 = clk::now();
        if (prof) {
            t_wait += std::chrono::duration<double>(tw1 - tw0).count();
            t_scatter += std::chrono::duration<double>(tw2 - tw1).count();
        }
        slot.active = false;
    };

    size_t pos = 0;
    const size_t total_clusters = clusters.size();

    while (pos < total_clusters) {
        const size_t end = std::min(total_clusters, pos + chunk_clusters);
        const size_t batch_cluster_count = end - pos;
        auto &cur_slot = slots[cur_idx];
        const int prev_idx = cur_idx ^ 1;

        const auto tcull0 = clk::now();
        tbb::parallel_for(static_cast<size_t>(0), GPU_WAVEFRONT_SHARDS, [&](size_t s) {
            auto &sh = cur_slot.shards[s];
            sh.samples.clear();
            sh.orig_sample_indices.clear();
            sh.orig_face_indices.clear();
            sh.vpl_refs.clear();
            sh.tasks.clear();
            sh.task_metas.clear();
            sh.out_count = 0;
            sh.candidate_rays = 0;

            thread_local static std::vector<style_chunk_ref_t> surviving;
            thread_local static std::vector<uint8_t> pvs_scratch;

            const size_t c0 = pos + (batch_cluster_count * s) / GPU_WAVEFRONT_SHARDS;
            const size_t c1 = pos + (batch_cluster_count * (s + 1)) / GPU_WAVEFRONT_SHARDS;

            for (size_t cidx = c0; cidx < c1; ++cidx) {
                const vpl_face_cluster_t &cl = clusters[cidx];
                const aabb3f &sb = cl.bounds;
                const bool check_surf_plane = cl.check_surf_plane;
                const qvec3f &sn = cl.normal;
                const float min_s_along_sn = check_surf_plane ? AabbSupportMin(sb, sn) : 0.0f;

                surviving.clear();

                if (use_lightcuts) {
                    const uint8_t *pvs_ptr = cl.pvs_all_visible
                        ? nullptr
                        : ResolveClusterPvs(cluster_pvs_ptrs.data() + cl.pvs_start, cl.pvs_count, pvssize, pvs_scratch);
                    QueryGpuVplLightTree(vpl_tree, sb, nullptr, pvs_ptr, cl.pvs_all_visible, check_surf_plane, sn,
                        min_s_along_sn, use_vis_cull, hotspot_clamp, skydist, lightcut_err, surviving);
                } else {
                    const lightsurf_t &ls = light_surfaces[cluster_faces[cl.face_start]];
                    const qvec3f sb_center = (sb.mins() + sb.maxs()) * 0.5f;
                    const float sb_half_diag = qv::length(sb.maxs() - sb.mins()) * 0.5f;

                    auto test_vpl = [&](const compact_vpl_t &cv) {
                        const lightsurf_t *surf_ptr = cv.surf;
                        const surfacelight_t &vpl = *surf_ptr->vpl;
                        const surfacelight_t::per_style_t &vpl_setting = *cv.style;

                        if (std::isfinite(cv.max_cull_dist)) {
                            const float thresh = cv.max_cull_dist - ls.extents.radius;
                            if (thresh <= 0.0f) {
                                return;
                            }
                            const qvec3f d = qvec3f(ls.extents.origin) - vpl.pos;
                            if (qv::length2(d) >= thresh * thresh) {
                                return;
                            }
                        }

                        if (use_vis_cull && SurfaceLight_VisCull(&ls, surf_ptr)) {
                            return;
                        }

                        const bool omni = vpl_setting.omnidirectional;
                        const aabb3f &pb = cv.points_bounds;
                        float eps_thresh = 0.0f;
                        float max_s_along_vn = 0.0f;
                        if (!omni) {
                            const qvec3f pb_center = (pb.mins() + pb.maxs()) * 0.5f;
                            const float pb_half_diag = qv::length(pb.maxs() - pb.mins()) * 0.5f;
                            const float max_dist =
                                std::max(0.01f, qv::length(sb_center - pb_center) + sb_half_diag + pb_half_diag);
                            eps_thresh = -LIGHT_ANGLE_EPSILON * max_dist - 1e-4f;

                            max_s_along_vn = AabbSupportMax(sb, vpl.surfnormal);
                            const float min_p = AabbSupportMin(pb, vpl.surfnormal);
                            if (max_s_along_vn - min_p < eps_thresh) {
                                return;
                            }
                            if (check_surf_plane) {
                                const float max_p_sn = AabbSupportMax(pb, sn);
                                if (max_p_sn - min_s_along_sn < eps_thresh) {
                                    return;
                                }
                            }
                        }

                        if (SurfaceLight_SphereCull(&vpl, &ls, vpl_setting, surflight_gate, hotspot_clamp)) {
                            return;
                        }

                        const bool has_pt_dist = std::isfinite(cv.point_max_dist);
                        const float point_max_dist_sq =
                            has_pt_dist ? (cv.point_max_dist * cv.point_max_dist) : FLT_MAX;
                        const auto range = vpl_chunks[cv.orig_index];
                        const int32_t style = vpl_setting.style;
                        for (uint32_t ci = range.first; ci < range.first + range.second; ++ci) {
                            const aabb3f &cb = vpl_tree.chunk_bounds[ci];
                            if (has_pt_dist && AabbBoxMinDistSq(sb, cb) >= point_max_dist_sq) {
                                continue;
                            }
                            if (!omni) {
                                if (max_s_along_vn - AabbSupportMin(cb, vpl.surfnormal) < eps_thresh) {
                                    continue;
                                }
                                if (check_surf_plane && (AabbSupportMax(cb, sn) - min_s_along_sn) < eps_thresh) {
                                    continue;
                                }
                            }
                            surviving.push_back(style_chunk_ref_t{style, ci});
                        }
                    };

                    const aabb3f qbox = active_vpl_accel.query_uses_rays_bounds ? (sb + ls.extents.bounds) : sb;
                    active_vpl_accel.bvh.query_box(qbox, [&](const compact_vpl_t &cv) {
                        if (cv.query_bounds.disjoint(qbox)) {
                            return;
                        }
                        test_vpl(cv);
                    });
                    for (const compact_vpl_t &cv : active_vpl_accel.unbounded) {
                        test_vpl(cv);
                    }
                }

                if (surviving.empty()) {
                    continue;
                }

                // Pack all unoccluded samples across every face in this cluster contiguously
                const uint32_t cl_sample_base = static_cast<uint32_t>(sh.samples.size());
                const uint32_t cl_orig_base = static_cast<uint32_t>(sh.orig_sample_indices.size());
                const bool single_face = (cl.face_count == 1u);
                const uint32_t meta_face_idx = single_face ? cluster_faces[cl.face_start] : UINT32_MAX;

                for (uint32_t fk = 0; fk < cl.face_count; ++fk) {
                    const uint32_t fi = cluster_faces[cl.face_start + fk];
                    const lightsurf_t &ls = light_surfaces[fi];
                    const uint32_t self_mid = FaceModelIdx(bsp, ls) & 0x7FFFFFFFu;
                    const uint32_t meta_bits = self_mid | (!ls.twosided ? 0x80000000u : 0u);
                    if (decimate_bounce) {
                        const int lw = ls.width / extra;
                        const int lh = ls.height / extra;
                        const float half_e = (static_cast<float>(extra) - 1.0f) * 0.5f;
                        for (int lv = 0; lv < lh; ++lv) {
                            const int t0 = lv * extra;
                            for (int lu = 0; lu < lw; ++lu) {
                                const int s0 = lu * extra;
                                int best_si = -1;
                                float best_d2 = FLT_MAX;
                                for (int dt = 0; dt < extra; ++dt) {
                                    const float dy = static_cast<float>(dt) - half_e;
                                    const int row = (t0 + dt) * ls.width + s0;
                                    for (int ds = 0; ds < extra; ++ds) {
                                        const int si = row + ds;
                                        if (!ls.samples[si].occluded) {
                                            const float dx = static_cast<float>(ds) - half_e;
                                            const float d2 = dx * dx + dy * dy;
                                            if (d2 < best_d2) {
                                                best_d2 = d2;
                                                best_si = si;
                                            }
                                        }
                                    }
                                }
                                if (best_si >= 0) {
                                    const auto &smp = ls.samples[best_si];
                                    sh.samples.push_back(metal_vpl_sample_t{
                                        smp.point[0], smp.point[1], smp.point[2], meta_bits,
                                        smp.normal[0], smp.normal[1], smp.normal[2], 0.0f});
                                    sh.orig_sample_indices.push_back(static_cast<uint32_t>(lv * lw + lu));
                                    sh.orig_face_indices.push_back(fi);
                                }
                            }
                        }
                    } else {
                        for (size_t i = 0; i < ls.samples.size(); ++i) {
                            const auto &smp = ls.samples[i];
                            if (!smp.occluded) {
                                sh.samples.push_back(metal_vpl_sample_t{
                                    smp.point[0], smp.point[1], smp.point[2], meta_bits,
                                    smp.normal[0], smp.normal[1], smp.normal[2], 0.0f});
                                sh.orig_sample_indices.push_back(static_cast<uint32_t>(i));
                                sh.orig_face_indices.push_back(fi);
                            }
                        }
                    }
                }
                const uint32_t cs_count = static_cast<uint32_t>(sh.samples.size()) - cl_sample_base;
                if (cs_count == 0) {
                    continue;
                }

                // Fast check if multiple styles exist; sort only if needed
                bool multi_style = false;
                const int32_t first_style = surviving[0].style;
                for (size_t k = 1; k < surviving.size(); ++k) {
                    if (surviving[k].style != first_style) {
                        multi_style = true;
                        break;
                    }
                }
                if (multi_style) {
                    std::sort(surviving.begin(), surviving.end(),
                        [](const style_chunk_ref_t &a, const style_chunk_ref_t &b) { return a.style < b.style; });
                }

                // Emit sliced SIMD-coherent warp tasks per style group
                size_t run_start = 0;
                while (run_start < surviving.size()) {
                    const int32_t run_style = surviving[run_start].style;
                    size_t run_end = run_start + 1;
                    while (run_end < surviving.size() && surviving[run_end].style == run_style) {
                        ++run_end;
                    }

                    size_t cur = run_start;
                    while (cur < run_end) {
                        const uint32_t ref_base = static_cast<uint32_t>(sh.vpl_refs.size());
                        size_t slice_pts = 0;
                        uint32_t ref_cnt = 0;
                        while (cur < run_end) {
                            const uint32_t ci = surviving[cur].chunk_idx;
                            const size_t pts = vpl_tree.chunk_point_counts[ci];
                            if (ref_cnt > 0 && (slice_pts + pts > MAX_SLICE_POINTS || ref_cnt >= 0xFFFFu)) {
                                break;
                            }
                            sh.vpl_refs.push_back(ci);
                            slice_pts += pts;
                            ref_cnt++;
                            cur++;
                        }

                        for (uint32_t s0 = 0; s0 < cs_count; s0 += 32u) {
                            const uint32_t sc = std::min<uint32_t>(32u, cs_count - s0);
                            const uint32_t out_off = static_cast<uint32_t>(sh.out_count);
                            sh.tasks.push_back(metal_vpl_warp_task_t{
                                cl_sample_base + s0, ref_base, out_off, sc | (ref_cnt << 8)});
                            sh.task_metas.push_back(gpu_vpl_task_meta_t{
                                meta_face_idx, cl_orig_base + s0, out_off, sc, run_style});
                            sh.out_count += sc;
                            sh.candidate_rays += static_cast<size_t>(sc) * slice_pts;
                        }
                    }

                    run_start = run_end;
                }
            }
        });
        const auto tcull1 = clk::now();

        // Prefix sum shard offsets
        size_t total_samples = 0, total_vpl_refs = 0, total_tasks = 0, total_out = 0, total_cands = 0;
        for (size_t s = 0; s < GPU_WAVEFRONT_SHARDS; ++s) {
            auto &sh = cur_slot.shards[s];
            sh.gpu_sample_base = total_samples;
            sh.gpu_vpl_ref_base = total_vpl_refs;
            sh.gpu_task_base = total_tasks;
            sh.gpu_out_base = total_out;
            total_samples += sh.samples.size();
            total_vpl_refs += sh.vpl_refs.size();
            total_tasks += sh.tasks.size();
            total_out += sh.out_count;
            total_cands += sh.candidate_rays;
        }

        const auto tcopy0 = clk::now();
        if (total_tasks > 0) {
            metal_vpl_slot_t gpu_slot =
                Metal_AcquireVplSlot(cur_idx, total_samples, total_vpl_refs, total_tasks, total_out);
            tbb::parallel_for(static_cast<size_t>(0), GPU_WAVEFRONT_SHARDS, [&](size_t s) {
                const auto &sh = cur_slot.shards[s];
                if (!sh.samples.empty()) {
                    memcpy(gpu_slot.samples + sh.gpu_sample_base, sh.samples.data(),
                        sh.samples.size() * sizeof(metal_vpl_sample_t));
                }
                if (!sh.vpl_refs.empty()) {
                    memcpy(gpu_slot.vpl_refs + sh.gpu_vpl_ref_base, sh.vpl_refs.data(),
                        sh.vpl_refs.size() * sizeof(uint32_t));
                }
                if (!sh.tasks.empty()) {
                    metal_vpl_warp_task_t *dst = gpu_slot.tasks + sh.gpu_task_base;
                    const uint32_t sb_off = static_cast<uint32_t>(sh.gpu_sample_base);
                    const uint32_t vr_off = static_cast<uint32_t>(sh.gpu_vpl_ref_base);
                    const uint32_t ob_off = static_cast<uint32_t>(sh.gpu_out_base);
                    for (size_t k = 0; k < sh.tasks.size(); ++k) {
                        const auto &src = sh.tasks[k];
                        dst[k] = metal_vpl_warp_task_t{
                            src.sample_base + sb_off, src.vpl_ref_base + vr_off, src.out_base + ob_off,
                            src.counts_packed};
                    }
                }
            });
            Metal_SubmitVplSlot(cur_idx, total_tasks, hotspot_clamp, surflight_gate, skydist);
            cur_slot.gpu_out_colors = gpu_slot.out_colors;
            cur_slot.active = true;
            prof_candidates += total_cands;
            prof_tasks += total_tasks;
            prof_batches++;
        } else {
            cur_slot.gpu_out_colors = nullptr;
            cur_slot.active = false;
        }
        const auto tcopy1 = clk::now();
        if (prof) {
            t_cull += std::chrono::duration<double>(tcull1 - tcull0).count();
            t_copy += std::chrono::duration<double>(tcopy1 - tcopy0).count();
        }

        // Harvest previous slot while GPU runs cur_slot
        harvest_slot(prev_idx);

        // Adapt batch cluster count to keep candidate work per dispatch near TARGET_BATCH_CANDIDATES
        if (total_cands > 0 && batch_cluster_count > 0) {
            const double cpc = static_cast<double>(total_cands) / static_cast<double>(batch_cluster_count);
            smoothed_cand_per_cluster =
                (smoothed_cand_per_cluster <= 0.0) ? cpc : (0.5 * smoothed_cand_per_cluster + 0.5 * cpc);
            const size_t desired = static_cast<size_t>(
                static_cast<double>(TARGET_BATCH_CANDIDATES) / std::max(1.0, smoothed_cand_per_cluster));
            chunk_clusters = std::clamp<size_t>(desired, 32, 8192);
        } else {
            chunk_clusters = std::min<size_t>(chunk_clusters * 2, 8192);
        }

        pos = end;
        cur_idx = prev_idx;
    }

    harvest_slot(cur_idx ^ 1);

    if (prof) {
        const double tot = std::chrono::duration<double>(clk::now() - t_pass_start).count();
        logging::print(
            "  [GPU {} native{}] clusters={} vpls={} pts={} reps={} tree={:.3f}s cands={:.2f}M warps={} batches={} cull={:.3f}s copy={:.3f}s wait={:.3f}s scatter={:.3f}s total={:.3f}s\n",
            bounce_depth.has_value() ? "bounce" : "surflight", use_lightcuts ? " lightcuts" : "",
            total_clusters, vpl_tree.orig_vpl_chunks, vpl_tree.orig_points, vpl_tree.rep_nodes_created, t_tree,
            prof_candidates * 1e-6, prof_tasks, prof_batches, t_cull, t_copy, t_wait, t_scatter, tot);
    }
}

static std::vector<uint32_t> CollectLitFaces(const mbsp_t *bsp, std::span<lightsurf_t> light_surfaces)
{
    std::vector<uint32_t> faces;
    faces.reserve(light_surfaces.size());
    for (size_t i = 0; i < light_surfaces.size(); ++i) {
        if (!Face_IsLightmapped(bsp, &bsp->dfaces[i])) {
            continue;
        }
        const lightsurf_t &ls = light_surfaces[i];
        if (ls.unoccluded_count == 0) {
            continue;
        }
        const surfflags_t &ext = extended_texinfo_flags[ls.face->texinfo];
        if (ls.modelinfo->lightignore.value() || ext.light_ignore) {
            continue;
        }
        faces.push_back(static_cast<uint32_t>(i));
    }
    return faces;
}

} // namespace

void DirectLightWorld_GPU(
    const mbsp_t *bsp, std::span<lightsurf_t> light_surfaces, const settings::worldspawn_keys &cfg)
{
    if (dirt_in_use && (light_options.debugmode != debugmodes::phong)) {
        RunGpuDirtPass(bsp, light_surfaces, cfg);
    }

    if (light_options.debugmode == debugmodes::none) {
        const std::vector<uint32_t> lit_faces = CollectLitFaces(bsp, light_surfaces);

        RunGpuEntityPass(bsp, light_surfaces, lit_faces, pos_light_accel, GetPositiveLights(), cfg);
        RunGpuSkyPass(bsp, light_surfaces, lit_faces, GetPositiveSuns());
        if (!EmissiveLightSurfaces().empty()) {
            RunGpuSurfaceLightPass(bsp, light_surfaces, lit_faces, cfg, std::nullopt, cfg.surflightscale.value(),
                cfg.surflightskyscale.value(), 16.0f);
        }

        if (!GetLocalMinLights().empty()) {
            tbb::parallel_for(static_cast<size_t>(0), light_surfaces.size(), [&](size_t i) {
                if (Face_IsLightmapped(bsp, &bsp->dfaces[i]) && light_surfaces[i].unoccluded_count > 0) {
                    LightFace_LocalMin(bsp, light_surfaces[i].face, &light_surfaces[i], &light_surfaces[i].lightmapsByStyle);
                }
            });
        }
        return;
    }

    // Debug modes (no extra raytracing needed)
    tbb::parallel_for(static_cast<size_t>(0), light_surfaces.size(), [&](size_t i) {
        if (!Face_IsLightmapped(bsp, &bsp->dfaces[i])) {
            return;
        }
        lightsurf_t &ls = light_surfaces[i];
        if (light_options.debugmode == debugmodes::dirt)
            LightFace_DirtDebug(bsp, &ls, &ls.lightmapsByStyle);
        else if (light_options.debugmode == debugmodes::phong)
            LightFace_PhongDebug(bsp, &ls, &ls.lightmapsByStyle);
        else if (light_options.debugmode == debugmodes::debugoccluded)
            LightFace_OccludedDebug(bsp, &ls, &ls.lightmapsByStyle);
        else if (light_options.debugmode == debugmodes::debugneighbours)
            LightFace_DebugNeighbours(bsp, &ls, &ls.lightmapsByStyle);
    });
}

void IndirectLightWorld_GPU(const mbsp_t *bsp, std::span<lightsurf_t> light_surfaces,
    const settings::worldspawn_keys &cfg, size_t bounce_depth)
{
    if (light_options.debugmode != debugmodes::none) {
        return;
    }
    const std::vector<uint32_t> lit_faces = CollectLitFaces(bsp, light_surfaces);
    RunGpuSurfaceLightPass(bsp, light_surfaces, lit_faces, cfg, bounce_depth, cfg.bouncescale.value() * 0.5f,
        cfg.bouncescale.value(), 128.0f);
}

void PostProcessLightWorld_GPU(
    const mbsp_t *bsp, std::span<lightsurf_t> light_surfaces, const settings::worldspawn_keys &cfg)
{
    if (light_options.debugmode == debugmodes::none) {
        // Minlight, surface minlight, and AutoMin (fast CPU passes)
        tbb::parallel_for(static_cast<size_t>(0), light_surfaces.size(), [&](size_t i) {
            if (!Face_IsLightmapped(bsp, &bsp->dfaces[i])) {
                return;
            }
            lightsurf_t &lightsurf = light_surfaces[i];
            auto face = lightsurf.face;
            const modelinfo_t *modelinfo = lightsurf.modelinfo;
            lightmapdict_t *lightmaps = &lightsurf.lightmapsByStyle;

            float minlight = 0;
            qvec3f minlight_color;
            if (lightsurf.minlight > cfg.minlight.value()) {
                minlight = lightsurf.minlight;
                minlight_color = lightsurf.minlight_color;
            } else {
                minlight = cfg.minlight.value();
                minlight_color = cfg.minlight_color.value();
            }
            if (minlight) {
                LightFace_Min(bsp, face, minlight_color, minlight, &lightsurf, lightmaps, 0);
            }
            if (lightsurf.vpl) {
                if (auto value = IsSurfaceLitFace(bsp, face)) {
                    auto *entity = std::get<3>(value.value());
                    float surface_minlight_scale = entity ? entity->surflight_minlight_scale.value() : 1.f;
                    surface_minlight_scale *= lightsurf.surflight_minlight_scale;
                    if (surface_minlight_scale > 0) {
                        minlight = std::get<0>(value.value()) * surface_minlight_scale;
                        minlight_color = std::get<2>(value.value());
                        LightFace_Min(
                            bsp, face, minlight_color, minlight, &lightsurf, lightmaps, std::get<1>(value.value()));
                    }
                }
            }
            if (!modelinfo->isWorld()) {
                LightFace_AutoMin(bsp, face, &lightsurf, lightmaps);
            }
        });

        // Negative lights & negative suns on GPU
        if (!GetNegativeLights().empty() || !GetNegativeSuns().empty()) {
            const std::vector<uint32_t> lit_faces = CollectLitFaces(bsp, light_surfaces);
            RunGpuEntityPass(bsp, light_surfaces, lit_faces, neg_light_accel, GetNegativeLights(), cfg);
            RunGpuSkyPass(bsp, light_surfaces, lit_faces, GetNegativeSuns());
        }
    } else if (light_options.debugmode == debugmodes::mottle) {
        tbb::parallel_for(static_cast<size_t>(0), light_surfaces.size(), [&](size_t i) {
            if (Face_IsLightmapped(bsp, &bsp->dfaces[i])) {
                LightFace_DebugMottle(bsp, &light_surfaces[i], &light_surfaces[i].lightmapsByStyle);
            }
        });
    }
}

namespace
{

static inline void AddLgOutToSamples(lightgrid_samples_t &dst, int style, const metal_lg_out_t &out)
{
    auto apply_to = [&](lightgrid_sample_t &slot) {
        for (int s = 0; s < 6; ++s) {
            slot.colors[s] += qvec3f{out.c[s][0], out.c[s][1], out.c[s][2]};
        }
        slot.undirectional_color += qvec3f{out.undir_r, out.undir_g, out.undir_b};
    };

    for (auto &sample : dst.samples_by_style) {
        if (!sample.used) {
            sample.used = true;
            sample.style = style;
            apply_to(sample);
            return;
        }
        if (sample.style == style) {
            apply_to(sample);
            return;
        }
    }

    int min_idx = 0;
    float min_b = FLT_MAX;
    for (int i = 0; i < static_cast<int>(dst.samples_by_style.size()); ++i) {
        const float b = dst.samples_by_style[i].brightness();
        if (b < min_b) {
            min_b = b;
            min_idx = i;
        }
    }
    auto &target = dst.samples_by_style[min_idx];
    target = lightgrid_sample_t();
    target.used = true;
    target.style = style;
    apply_to(target);
}

struct lg_cluster_t
{
    aabb3f bounds;
    uint32_t pvs_start = 0;
    uint8_t pvs_count = 0;
    uint32_t first_pt = 0;
    uint32_t count = 0;
};

struct lg_task_meta_t
{
    uint32_t orig_idx_offset;
    uint32_t out_offset;
    uint32_t sample_count;
    int32_t style;
};

struct lg_shard_t
{
    std::vector<metal_lg_sample_t> samples;
    std::vector<uint32_t> orig_grid_indices;
    std::vector<uint32_t> light_refs;
    std::vector<metal_vpl_warp_task_t> tasks;
    std::vector<lg_task_meta_t> task_metas;
    size_t out_count = 0;
    size_t candidate_rays = 0;

    size_t gpu_sample_base = 0;
    size_t gpu_ref_base = 0;
    size_t gpu_task_base = 0;
    size_t gpu_out_base = 0;
};

struct lg_slot_state_t
{
    lg_shard_t shards[GPU_WAVEFRONT_SHARDS];
    metal_lg_slot_t gpu_slot{};
    bool active = false;
};

template<typename BuildClusterRefsFn, typename SubmitFn>
static void RunGpuLgStage(const char *label, const std::vector<lg_cluster_t> &clusters,
    const std::vector<qvec3f> &sorted_pts, const std::vector<uint32_t> &sorted_grid_indices,
    std::vector<lightgrid_samples_t> &grid_result, size_t max_slice_cost,
    const std::vector<uint32_t> *ref_point_costs, BuildClusterRefsFn &&build_refs, SubmitFn &&submit_slot)
{
    if (clusters.empty()) {
        return;
    }

    const bool prof = GpuProfileEnabled();
    using clk = std::chrono::steady_clock;
    const auto t_start = clk::now();

    constexpr size_t TARGET_BATCH_CANDIDATES = 32ull * 1024ull * 1024ull;
    lg_slot_state_t slots[2];
    int cur_idx = 0;
    size_t chunk_clusters = std::clamp<size_t>(512, 32, clusters.size());
    double smoothed_cpc = 0.0;
    double t_cull = 0.0, t_copy = 0.0, t_wait = 0.0, t_scatter = 0.0;
    size_t prof_cands = 0, prof_tasks = 0, prof_batches = 0;

    auto harvest = [&](int sidx) {
        auto &slot = slots[sidx];
        if (!slot.active) {
            return;
        }
        const auto tw0 = clk::now();
        Metal_WaitLgSlot(sidx);
        const auto tw1 = clk::now();
        const metal_lg_out_t *all_out = slot.gpu_slot.out_lg;

        tbb::parallel_for(static_cast<size_t>(0), GPU_WAVEFRONT_SHARDS, [&](size_t s) {
            const auto &sh = slot.shards[s];
            if (sh.task_metas.empty()) {
                return;
            }
            const metal_lg_out_t *sh_out = all_out + sh.gpu_out_base;
            for (const auto &tm : sh.task_metas) {
                const metal_lg_out_t *res = sh_out + tm.out_offset;
                const uint32_t *gids = sh.orig_grid_indices.data() + tm.orig_idx_offset;
                for (uint32_t j = 0; j < tm.sample_count; ++j) {
                    if (res[j].hit_flag > 0.0f) {
                        AddLgOutToSamples(grid_result[gids[j]], tm.style, res[j]);
                    }
                }
            }
        });
        const auto tw2 = clk::now();
        if (prof) {
            t_wait += std::chrono::duration<double>(tw1 - tw0).count();
            t_scatter += std::chrono::duration<double>(tw2 - tw1).count();
        }
        slot.active = false;
    };

    size_t pos = 0;
    while (pos < clusters.size()) {
        const size_t end = std::min(clusters.size(), pos + chunk_clusters);
        const size_t batch_cnt = end - pos;
        auto &cur_slot = slots[cur_idx];
        const int prev_idx = cur_idx ^ 1;

        const auto tc0 = clk::now();
        tbb::parallel_for(static_cast<size_t>(0), GPU_WAVEFRONT_SHARDS, [&](size_t s) {
            auto &sh = cur_slot.shards[s];
            sh.samples.clear();
            sh.orig_grid_indices.clear();
            sh.light_refs.clear();
            sh.tasks.clear();
            sh.task_metas.clear();
            sh.out_count = 0;
            sh.candidate_rays = 0;

            thread_local static std::vector<style_chunk_ref_t> surviving;

            const size_t c0 = pos + (batch_cnt * s) / GPU_WAVEFRONT_SHARDS;
            const size_t c1 = pos + (batch_cnt * (s + 1)) / GPU_WAVEFRONT_SHARDS;

            for (size_t ci = c0; ci < c1; ++ci) {
                const auto &cl = clusters[ci];
                surviving.clear();
                build_refs(cl, surviving);
                if (surviving.empty()) {
                    continue;
                }

                const uint32_t sample_base = static_cast<uint32_t>(sh.samples.size());
                const uint32_t orig_base = static_cast<uint32_t>(sh.orig_grid_indices.size());
                for (uint32_t k = 0; k < cl.count; ++k) {
                    const qvec3f &pt = sorted_pts[cl.first_pt + k];
                    sh.samples.push_back(metal_lg_sample_t{pt[0], pt[1], pt[2], 0.0f});
                    sh.orig_grid_indices.push_back(sorted_grid_indices[cl.first_pt + k]);
                }

                bool multi_style = false;
                const int32_t first_style = surviving[0].style;
                for (size_t k = 1; k < surviving.size(); ++k) {
                    if (surviving[k].style != first_style) {
                        multi_style = true;
                        break;
                    }
                }
                if (multi_style) {
                    std::sort(surviving.begin(), surviving.end(),
                        [](const style_chunk_ref_t &a, const style_chunk_ref_t &b) { return a.style < b.style; });
                }

                size_t run_start = 0;
                while (run_start < surviving.size()) {
                    const int32_t run_style = surviving[run_start].style;
                    size_t run_end = run_start + 1;
                    while (run_end < surviving.size() && surviving[run_end].style == run_style) {
                        ++run_end;
                    }

                    size_t cur = run_start;
                    while (cur < run_end) {
                        const uint32_t ref_base = static_cast<uint32_t>(sh.light_refs.size());
                        size_t slice_cost = 0;
                        uint32_t ref_cnt = 0;
                        while (cur < run_end) {
                            const uint32_t idx = surviving[cur].chunk_idx;
                            const size_t cost = ref_point_costs ? (*ref_point_costs)[idx] : 1u;
                            if (ref_cnt > 0 && (slice_cost + cost > max_slice_cost || ref_cnt >= 0xFFFFu)) {
                                break;
                            }
                            sh.light_refs.push_back(idx);
                            slice_cost += cost;
                            ref_cnt++;
                            cur++;
                        }

                        for (uint32_t s0 = 0; s0 < cl.count; s0 += 32u) {
                            const uint32_t sc = std::min<uint32_t>(32u, cl.count - s0);
                            const uint32_t out_off = static_cast<uint32_t>(sh.out_count);
                            sh.tasks.push_back(metal_vpl_warp_task_t{
                                sample_base + s0, ref_base, out_off, sc | (ref_cnt << 8)});
                            sh.task_metas.push_back(lg_task_meta_t{orig_base + s0, out_off, sc, run_style});
                            sh.out_count += sc;
                            sh.candidate_rays += static_cast<size_t>(sc) * slice_cost;
                        }
                    }

                    run_start = run_end;
                }
            }
        });
        const auto tc1 = clk::now();

        size_t total_samples = 0, total_refs = 0, total_tasks = 0, total_out = 0, total_cands = 0;
        for (size_t s = 0; s < GPU_WAVEFRONT_SHARDS; ++s) {
            auto &sh = cur_slot.shards[s];
            sh.gpu_sample_base = total_samples;
            sh.gpu_ref_base = total_refs;
            sh.gpu_task_base = total_tasks;
            sh.gpu_out_base = total_out;
            total_samples += sh.samples.size();
            total_refs += sh.light_refs.size();
            total_tasks += sh.tasks.size();
            total_out += sh.out_count;
            total_cands += sh.candidate_rays;
        }
        if (prof) {
            t_cull += std::chrono::duration<double>(tc1 - tc0).count();
        }

        if (total_tasks > 0) {
            const auto tcopy0 = clk::now();
            cur_slot.gpu_slot = Metal_AcquireLgSlot(cur_idx, total_samples, total_refs, total_tasks, total_out);
            tbb::parallel_for(static_cast<size_t>(0), GPU_WAVEFRONT_SHARDS, [&](size_t s) {
                const auto &sh = cur_slot.shards[s];
                if (!sh.samples.empty()) {
                    std::memcpy(cur_slot.gpu_slot.samples + sh.gpu_sample_base, sh.samples.data(),
                        sh.samples.size() * sizeof(metal_lg_sample_t));
                }
                if (!sh.light_refs.empty()) {
                    std::memcpy(cur_slot.gpu_slot.light_refs + sh.gpu_ref_base, sh.light_refs.data(),
                        sh.light_refs.size() * sizeof(uint32_t));
                }
                if (!sh.tasks.empty()) {
                    metal_vpl_warp_task_t *dst = cur_slot.gpu_slot.tasks + sh.gpu_task_base;
                    const uint32_t sb = static_cast<uint32_t>(sh.gpu_sample_base);
                    const uint32_t rb = static_cast<uint32_t>(sh.gpu_ref_base);
                    const uint32_t ob = static_cast<uint32_t>(sh.gpu_out_base);
                    for (size_t t = 0; t < sh.tasks.size(); ++t) {
                        const auto &src = sh.tasks[t];
                        dst[t] = metal_vpl_warp_task_t{
                            src.sample_base + sb, src.vpl_ref_base + rb, src.out_base + ob, src.counts_packed};
                    }
                }
            });
            const auto tcopy1 = clk::now();
            if (prof) {
                t_copy += std::chrono::duration<double>(tcopy1 - tcopy0).count();
                prof_cands += total_cands;
                prof_tasks += total_tasks;
                prof_batches++;
            }

            submit_slot(cur_idx, total_tasks);
            cur_slot.active = true;
            harvest(prev_idx);
            cur_idx = prev_idx;
        }

        if (batch_cnt > 0) {
            const double cpc = static_cast<double>(std::max<size_t>(total_cands, 1)) / batch_cnt;
            smoothed_cpc = (smoothed_cpc == 0.0) ? cpc : (0.5 * smoothed_cpc + 0.5 * cpc);
            if (smoothed_cpc > 0.0) {
                chunk_clusters = std::clamp<size_t>(static_cast<size_t>(TARGET_BATCH_CANDIDATES / smoothed_cpc), 32, 4096);
            }
        }
        pos = end;
    }

    harvest(cur_idx ^ 1);

    if (prof) {
        const double tot = std::chrono::duration<double>(clk::now() - t_start).count();
        logging::print(
            "  [GPU lg {}] clusters={} cands={:.2f}M warps={} batches={} cull={:.3f}s copy={:.3f}s wait={:.3f}s scatter={:.3f}s total={:.3f}s\n",
            label, clusters.size(), prof_cands * 1e-6, prof_tasks, prof_batches, t_cull, t_copy, t_wait, t_scatter, tot);
    }
}

} // namespace

void CalcLightgrid_GPU(const mbsp_t *bsp, const std::vector<qvec3f> &points,
    const std::vector<uint32_t> &grid_indices, std::vector<lightgrid_samples_t> &grid_result)
{
    if (points.empty()) {
        return;
    }

    const bool prof = GpuProfileEnabled();
    using clk = std::chrono::steady_clock;
    const auto t_all_start = clk::now();

    const auto &cfg = light_options;
    if (!pos_light_accel.built) {
        BuildEntityLightAccel(cfg);
    }

    // 1) Group active grid points by BSP leaf, then merge tiny leaves (<32 pts) into
    //    spatial 160-unit clusters (up to 128 pts / 8 distinct leaves) for full 32-lane warps.
    const size_t pvssize = DecompressedVisSize(bsp);
    struct pt_leaf_t
    {
        int32_t leaf_num;
        uint32_t idx;
    };
    std::vector<pt_leaf_t> pt_leaves(points.size());
    tbb::parallel_for(static_cast<size_t>(0), points.size(), [&](size_t i) {
        const mleaf_t *leaf = BSP_FindLeafAtPoint(bsp, &bsp->dmodels[0], points[i]);
        const int32_t lnum = leaf ? static_cast<int32_t>(leaf - bsp->dleafs.data()) : -1;
        pt_leaves[i] = pt_leaf_t{lnum, static_cast<uint32_t>(i)};
    });
    std::sort(pt_leaves.begin(), pt_leaves.end(),
        [](const pt_leaf_t &a, const pt_leaf_t &b) { return a.leaf_num < b.leaf_num; });

    std::vector<qvec3f> sorted_pts;
    sorted_pts.reserve(points.size());
    std::vector<uint32_t> sorted_gids;
    sorted_gids.reserve(points.size());
    std::vector<const uint8_t *> lg_pvs_ptrs;
    lg_pvs_ptrs.reserve(points.size() / 8 + 1);
    std::vector<lg_cluster_t> clusters;
    clusters.reserve(points.size() / 32 + 1);

    struct small_leaf_run_t
    {
        uint64_t cell_key;
        uint32_t run_begin;
        uint32_t run_end;
        const uint8_t *pvs_ptr;
        aabb3f bounds;
    };
    std::vector<small_leaf_run_t> small_runs;

    constexpr uint32_t MAX_CLUSTER_PTS = 128u;
    constexpr uint32_t SMALL_LEAF_THRESH = 32u;
    constexpr uint32_t MAX_LG_CLUSTER_PVS = 8u;
    constexpr float LG_CELL_INV = 1.0f / 160.0f;
    constexpr float MAX_LG_DIAG_SQ = 320.0f * 320.0f;

    size_t i = 0;
    while (i < pt_leaves.size()) {
        const int32_t lnum = pt_leaves[i].leaf_num;
        size_t j = i + 1;
        while (j < pt_leaves.size() && pt_leaves[j].leaf_num == lnum) {
            ++j;
        }
        const uint8_t *pvs_ptr = nullptr;
        if (lnum >= 0) {
            const auto *pvs_vec = Mod_LeafPvs(bsp, &bsp->dleafs[lnum]);
            if (pvs_vec && !pvs_vec->empty()) {
                pvs_ptr = pvs_vec->data();
            }
        }
        const size_t run_len = j - i;
        if (run_len >= SMALL_LEAF_THRESH || pvs_ptr == nullptr || pvssize == 0) {
            for (size_t p0 = i; p0 < j; p0 += MAX_CLUSTER_PTS) {
                const size_t p1 = std::min(j, p0 + MAX_CLUSTER_PTS);
                lg_cluster_t cl;
                cl.first_pt = static_cast<uint32_t>(sorted_pts.size());
                cl.count = static_cast<uint32_t>(p1 - p0);
                cl.pvs_start = static_cast<uint32_t>(lg_pvs_ptrs.size());
                if (pvs_ptr != nullptr) {
                    lg_pvs_ptrs.push_back(pvs_ptr);
                    cl.pvs_count = 1;
                }
                for (size_t k = p0; k < p1; ++k) {
                    const uint32_t orig = pt_leaves[k].idx;
                    sorted_pts.push_back(points[orig]);
                    sorted_gids.push_back(grid_indices[orig]);
                    cl.bounds += points[orig];
                }
                clusters.push_back(cl);
            }
        } else {
            aabb3f rb;
            for (size_t k = i; k < j; ++k) {
                rb += points[pt_leaves[k].idx];
            }
            const qvec3f center = (rb.mins() + rb.maxs()) * 0.5f;
            small_runs.push_back(small_leaf_run_t{
                PackSpatialCellKey(center, LG_CELL_INV, 0u),
                static_cast<uint32_t>(i), static_cast<uint32_t>(j), pvs_ptr, rb});
        }
        i = j;
    }

    if (!small_runs.empty()) {
        std::sort(small_runs.begin(), small_runs.end(),
            [](const small_leaf_run_t &a, const small_leaf_run_t &b) { return a.cell_key < b.cell_key; });

        const uint8_t *uniq_pvs[MAX_LG_CLUSTER_PVS];
        size_t r = 0;
        while (r < small_runs.size()) {
            const uint64_t ck = small_runs[r].cell_key;
            size_t r_end = r + 1;
            while (r_end < small_runs.size() && small_runs[r_end].cell_key == ck) {
                ++r_end;
            }
            size_t k = r;
            while (k < r_end) {
                lg_cluster_t cl;
                cl.first_pt = static_cast<uint32_t>(sorted_pts.size());
                cl.bounds = small_runs[k].bounds;
                uint32_t n_pvs = 1;
                uniq_pvs[0] = small_runs[k].pvs_ptr;
                for (uint32_t p = small_runs[k].run_begin; p < small_runs[k].run_end; ++p) {
                    const uint32_t orig = pt_leaves[p].idx;
                    sorted_pts.push_back(points[orig]);
                    sorted_gids.push_back(grid_indices[orig]);
                }
                ++k;

                while (k < r_end) {
                    const auto &sr = small_runs[k];
                    const uint32_t sr_len = sr.run_end - sr.run_begin;
                    const uint32_t cur_cnt = static_cast<uint32_t>(sorted_pts.size()) - cl.first_pt;
                    if (cur_cnt + sr_len > MAX_CLUSTER_PTS) {
                        break;
                    }
                    const aabb3f next_b = cl.bounds + sr.bounds;
                    if (qv::length2(next_b.maxs() - next_b.mins()) > MAX_LG_DIAG_SQ) {
                        break;
                    }
                    bool found = false;
                    for (uint32_t u = 0; u < n_pvs; ++u) {
                        if (uniq_pvs[u] == sr.pvs_ptr) {
                            found = true;
                            break;
                        }
                    }
                    if (!found) {
                        if (n_pvs >= MAX_LG_CLUSTER_PVS) {
                            break;
                        }
                        uniq_pvs[n_pvs++] = sr.pvs_ptr;
                    }
                    cl.bounds = next_b;
                    for (uint32_t p = sr.run_begin; p < sr.run_end; ++p) {
                        const uint32_t orig = pt_leaves[p].idx;
                        sorted_pts.push_back(points[orig]);
                        sorted_gids.push_back(grid_indices[orig]);
                    }
                    ++k;
                }

                cl.count = static_cast<uint32_t>(sorted_pts.size()) - cl.first_pt;
                cl.pvs_start = static_cast<uint32_t>(lg_pvs_ptrs.size());
                cl.pvs_count = static_cast<uint8_t>(n_pvs);
                for (uint32_t u = 0; u < n_pvs; ++u) {
                    lg_pvs_ptrs.push_back(uniq_pvs[u]);
                }
                clusters.push_back(cl);
            }
            r = r_end;
        }
    }

    auto resolve_lg_pvs = [&](const lg_cluster_t &cl, std::vector<uint8_t> &scratch) -> const uint8_t * {
        return ResolveClusterPvs(lg_pvs_ptrs.data() + cl.pvs_start, cl.pvs_count, pvssize, scratch);
    };

    const float gate = cfg.gate.value();
    const float surflight_gate = cfg.emissivequality.value() == emissivequality_t::HIGH ? 0.0f : 0.01f;
    const bool use_vis_cull = (cfg.visapprox.value() == visapprox_t::VIS);
    const float skydist = cfg.surflightskydist.value();
    const float lightcut_err = GpuLightcutErrThreshold();
    const sky_pvs_mask_t sky_pvs = BuildSkyPvsMask(bsp);

    // Helper: run GPU entity pass (positive or negative)
    auto run_lg_entities = [&](const char *label, const entity_light_accel_t &accel,
                               const std::vector<const light_t *> &lights) {
        if (lights.empty()) {
            return;
        }
        std::vector<metal_entity_light_t> gpu_lights;
        gpu_lights.reserve(lights.size());
        std::unordered_map<const light_t *, uint32_t> light_map;
        light_map.reserve(lights.size() * 2);
        std::vector<const light_t *> cpu_fallback_lights;

        for (const light_t *entity : lights) {
            if (entity->light_channel_mask.value() != CHANNEL_MASK_DEFAULT) {
                continue;
            }
            if (entity->shadow_channel_mask.value() != CHANNEL_MASK_DEFAULT || entity->projectedmip != nullptr) {
                cpu_fallback_lights.push_back(entity);
                continue;
            }
            const uint32_t idx = static_cast<uint32_t>(gpu_lights.size());
            gpu_lights.push_back(PackEntityLightForMetal(entity, cfg));
            light_map.emplace(entity, idx);
        }

        if (!gpu_lights.empty()) {
            Metal_UploadEntities(gpu_lights.data(), gpu_lights.size());
            RunGpuLgStage(
                label, clusters, sorted_pts, sorted_gids, grid_result, 64, nullptr,
                [&](const lg_cluster_t &cl, std::vector<style_chunk_ref_t> &out) {
                    thread_local static std::vector<uint8_t> pvs_scratch;
                    const uint8_t *cl_pvs = resolve_lg_pvs(cl, pvs_scratch);
                    auto add_ent = [&](const light_t *entity) {
                        if (use_vis_cull && entity->default_channels && VisCullBitPtr(cl_pvs, entity->vis_bit)) {
                            return;
                        }
                        if (CullEntityByAabb(cfg, entity, cl.bounds, gate)) {
                            return;
                        }
                        auto it = light_map.find(entity);
                        if (it != light_map.end()) {
                            out.push_back(style_chunk_ref_t{entity->style.value(), it->second});
                        }
                    };
                    if (accel.built) {
                        if (!accel.bvh.empty()) {
                            accel.bvh.query_box(cl.bounds, [&](const compact_entity_light_t &cel) {
                                if (cel.light_channel_mask != CHANNEL_MASK_DEFAULT) {
                                    return;
                                }
                                if (use_vis_cull && cel.default_channels && VisCullBitPtr(cl_pvs, cel.vis_bit)) {
                                    return;
                                }
                                if (cel.query_bounds.disjoint(cl.bounds)) {
                                    return;
                                }
                                add_ent(cel.entity);
                            });
                        }
                        for (const light_t *entity : accel.unbounded) {
                            add_ent(entity);
                        }
                    } else {
                        for (const light_t *entity : lights) {
                            add_ent(entity);
                        }
                    }
                },
                [&](int sidx, size_t task_cnt) { Metal_SubmitLgEntitySlot(sidx, task_cnt, gate); });
        }

        if (!cpu_fallback_lights.empty()) {
            tbb::parallel_for(static_cast<size_t>(0), sorted_pts.size(), [&](size_t k) {
                raystream_occlusion_t rs(1);
                for (const light_t *entity : cpu_fallback_lights) {
                    LightPoint_Entity(bsp, rs, entity, sorted_pts[k], grid_result[sorted_gids[k]]);
                }
            });
        }
    };

    // Helper: run GPU sky pass (positive or negative)
    auto run_lg_suns = [&](const char *label, const std::vector<const sun_t *> &suns) {
        if (suns.empty() || !Embree_HasSkyFaces()) {
            return;
        }
        const aabb3f &sky_bounds = Embree_SkyBounds();
        std::vector<metal_sun_t> gpu_suns;
        gpu_suns.reserve(suns.size());
        for (const sun_t *sun : suns) {
            metal_sun_t ms = PackSunForMetal(sun);
            // LightPoint_Sky accepts any sky face hit
            ms.expected_sky_tex_id = METAL_SKY_TEX_ANY;
            gpu_suns.push_back(ms);
        }
        Metal_UploadSuns(gpu_suns.data(), gpu_suns.size());
        RunGpuLgStage(
            label, clusters, sorted_pts, sorted_gids, grid_result, 64, nullptr,
            [&](const lg_cluster_t &cl, std::vector<style_chunk_ref_t> &out) {
                thread_local static std::vector<uint8_t> pvs_scratch;
                const uint8_t *cl_pvs = resolve_lg_pvs(cl, pvs_scratch);
                if (!CanPvsSeeSky(sky_pvs, cl_pvs, false)) {
                    return;
                }
                for (uint32_t si = 0; si < static_cast<uint32_t>(gpu_suns.size()); ++si) {
                    if (!SampleBoundsCanReachSkyBounds(cl.bounds, sky_bounds, suns[si]->sunvec_normalized)) {
                        continue;
                    }
                    out.push_back(style_chunk_ref_t{suns[si]->style, si});
                }
            },
            [&](int sidx, size_t task_cnt) { Metal_SubmitLgSkySlot(sidx, task_cnt, gate); });
    };

    // Helper: run GPU VPL pass (surface lights if !is_bounce, all bounce levels if is_bounce)
    auto run_lg_vpls = [&](const char *label, bool is_bounce, float standard_scale, float sky_scale,
                           float hotspot_clamp) {
        if (EmissiveLightSurfaces().empty()) {
            return;
        }
        // Build temporary vpl_accel_t containing all VPL styles matching is_bounce
        vpl_accel_t lg_accel;
        lg_accel.standard_scale = standard_scale;
        lg_accel.sky_scale = sky_scale;
        lg_accel.hotspot_clamp = hotspot_clamp;
        std::vector<compact_vpl_t> bounded;
        const float scaledist = cfg.scaledist.value();
        uint32_t orig_idx = 0;

        for (const lightsurf_t *surf_ptr : EmissiveLightSurfaces()) {
            const surfacelight_t &vpl = *surf_ptr->vpl;
            if (vpl.points.empty()) {
                continue;
            }
            aabb3f pbounds;
            for (const qvec3f &pt : vpl.points) {
                pbounds += pt;
            }
            for (const auto &vs : vpl.styles) {
                if (vs.bounce_level.has_value() != is_bounce) {
                    continue;
                }
                float point_max_dist = std::numeric_limits<float>::infinity();
                if (surflight_gate > 0.0f) {
                    const float max_c =
                        std::max({fabsf(vs.color[0]), fabsf(vs.color[1]), fabsf(vs.color[2])});
                    const float scale_atten = scaledist * vs.atten;
                    const float base_s = vs.omnidirectional ? sky_scale : standard_scale;
                    const float num_pt = max_c * fabsf(vs.intensity) * fabsf(base_s);
                    if (num_pt <= surflight_gate * hotspot_clamp * hotspot_clamp) {
                        continue;
                    }
                    if (scale_atten > 0.0f) {
                        point_max_dist = std::sqrt(num_pt / surflight_gate) / scale_atten;
                        if (vs.omnidirectional) {
                            point_max_dist = std::max(0.0f, point_max_dist - skydist);
                        }
                    }
                }
                compact_vpl_t cv;
                cv.surf = surf_ptr;
                cv.style = &vs;
                cv.points_bounds = pbounds;
                cv.max_cull_dist = std::numeric_limits<float>::infinity();
                cv.point_max_dist = point_max_dist;
                cv.orig_index = orig_idx++;
                if (std::isfinite(point_max_dist)) {
                    cv.query_bounds = pbounds.grow(qvec3f(point_max_dist));
                    bounded.push_back(cv);
                } else {
                    cv.query_bounds = pbounds;
                    lg_accel.unbounded.push_back(cv);
                }
            }
        }
        if (bounded.empty() && lg_accel.unbounded.empty()) {
            return;
        }
        lg_accel.bvh.items = std::move(bounded);

        size_t est_pts = 0;
        for (const auto &cv : lg_accel.bvh.items)
            est_pts += cv.surf->vpl->points.size();
        for (const auto &cv : lg_accel.unbounded)
            est_pts += cv.surf->vpl->points.size();

        const bool use_lc = (lightcut_err > 0.0f && est_pts > 2048);
        gpu_vpl_light_tree_t tree;
        BuildGpuVplLightTree(lg_accel, cfg, standard_scale, sky_scale, true, tree);
        if (tree.gpu_vpls.empty()) {
            return;
        }
        Metal_UploadVpls(
            tree.gpu_vpls.data(), tree.gpu_vpls.size(), tree.gpu_points.data(), tree.gpu_points.size());

        const float eff_err = use_lc ? (is_bounce ? std::max(lightcut_err, 1.25f) : lightcut_err) : 0.0f;
        RunGpuLgStage(
            label, clusters, sorted_pts, sorted_gids, grid_result, 96, &tree.chunk_point_counts,
            [&](const lg_cluster_t &cl, std::vector<style_chunk_ref_t> &out) {
                thread_local static std::vector<uint8_t> pvs_scratch;
                const uint8_t *cl_pvs = resolve_lg_pvs(cl, pvs_scratch);
                QueryGpuVplLightTree(tree, cl.bounds, nullptr, cl_pvs, false, false, qvec3f{0, 0, 0}, 0.0f,
                    use_vis_cull, hotspot_clamp, skydist, eff_err, out);
            },
            [&](int sidx, size_t task_cnt) {
                Metal_SubmitLgVplSlot(sidx, task_cnt, hotspot_clamp, surflight_gate, skydist);
            });
    };

    // Execute the exact 6 passes matching CalcLightgridAtPoint
    run_lg_entities("pos_ent", pos_light_accel, GetPositiveLights());
    run_lg_suns("pos_sky", GetPositiveSuns());
    run_lg_vpls("surflight", false, cfg.surflightscale.value(), cfg.surflightskyscale.value(), 16.0f);
    run_lg_entities("neg_ent", neg_light_accel, GetNegativeLights());
    run_lg_suns("neg_sky", GetNegativeSuns());
    run_lg_vpls("bounce", true, cfg.bouncescale.value() * 0.5f, cfg.bouncescale.value(), 128.0f);

    // Final scale and clamp matching CalcLightgridAtPoint
    tbb::parallel_for(static_cast<size_t>(0), grid_indices.size(),
        [&](size_t k) { LightPoint_ScaleAndClamp(grid_result[grid_indices[k]]); });

    if (prof) {
        const double tot = std::chrono::duration<double>(clk::now() - t_all_start).count();
        logging::print("LightGrid (Metal GPU) elapsed: {:.3f}s ({} active pts, {} leaf clusters)\n", tot, points.size(),
            clusters.size());
    }
}
