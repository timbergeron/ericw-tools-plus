/*  Copyright (C) 2016 Eric Wasylishen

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

#include <light/trace_embree.hh>
#include <light/trace_metal.hh>

#include <light/light.hh>
#include <light/trace.hh> // for SampleTexture

#include <common/bsputils.hh>
#include <common/polylib.hh>
#include <vector>
#include <climits>
#include <set>

sceneinfo skygeom; // sky. always occludes.
sceneinfo solidgeom; // solids. always occludes.
sceneinfo filtergeom; // conditional occluders.. needs to run ray intersection filter

// set of faces in `solidgeom`,
std::set<const mface_t *> shadow_casting_solid_faces;
static aabb3f embree_sky_bounds;
static bool embree_has_sky_faces = false;

static RTCDevice device;
RTCScene scene;
int embree_native_packet_width = 1;
bool embree_has_filter_geom = false;

static const mbsp_t *bsp_static;

void ResetEmbree()
{
    skygeom = {};
    solidgeom = {};
    filtergeom = {};
    shadow_casting_solid_faces = {};
    embree_sky_bounds = {};
    embree_has_sky_faces = false;
    embree_native_packet_width = 1;
    embree_has_filter_geom = false;

    if (scene) {
        rtcReleaseScene(scene);
        scene = nullptr;
    }

    if (device) {
        rtcReleaseDevice(device);
        device = nullptr;
    }

    bsp_static = nullptr;
    ResetMetal();
}

const std::set<const mface_t *> &ShadowCastingSolidFacesSet()
{
    return shadow_casting_solid_faces;
}

const aabb3f &Embree_SkyBounds()
{
    return embree_sky_bounds;
}

bool Embree_HasSkyFaces()
{
    return embree_has_sky_faces;
}

/**
 * Returns 1.0 unless a custom alpha value is set.
 * The priority is: "_light_alpha" (read from extended_texinfo_flags), then "alpha", then Q2 surface flags
 */
static float Face_Alpha(const mbsp_t *bsp, const modelinfo_t *modelinfo, const mface_t *face)
{
    const surfflags_t &extended_flags = extended_texinfo_flags[face->texinfo];
    const int surf_flags = Face_ContentsOrSurfaceFlags(bsp, face);
    const bool is_q2 = bsp->loadversion->game->id == GAME_QUAKE_II;

    if (extended_flags.light_alpha) {
        return *extended_flags.light_alpha;
    }

    // next check "alpha" key (q1)
    if (modelinfo->alpha.is_changed()) {
        return modelinfo->alpha.value();
    }

    // next handle q2 surface flags
    if (is_q2) {
        if (surf_flags & Q2_SURF_TRANS33) {
            return 0.33f;
        }
        if (surf_flags & Q2_SURF_TRANS66) {
            return 0.66f;
        }
    }

    // no alpha requested
    return 1.0f;
}

sceneinfo CreateGeometry(
    const mbsp_t *bsp, RTCDevice g_device, RTCScene scene, const std::vector<const mface_t *> &faces)
{
    unsigned int geomID;
    RTCGeometry geom_0 = rtcNewGeometry(g_device, RTC_GEOMETRY_TYPE_TRIANGLE);
    // we're not using masks, but they need to be set to something or else all rays miss
    // if embree is compiled with them
    rtcSetGeometryMask(geom_0, 1);
    rtcSetGeometryBuildQuality(geom_0, RTC_BUILD_QUALITY_HIGH);
    rtcSetGeometryTimeStepCount(geom_0, 1);
    geomID = rtcAttachGeometry(scene, geom_0);
    rtcReleaseGeometry(geom_0);

    struct Vertex
    {
        float point[4];
    }; // 4th element is padding
    struct Triangle
    {
        int v0, v1, v2;
    };

    // temprary buffers used while gathering faces
    std::vector<Vertex> vertices_temp;
    std::vector<Triangle> tris_temp;

    sceneinfo s;
    s.geomID = geomID;

    auto add_vert = [&](const qvec3f &pos) { vertices_temp.push_back({.point{pos[0], pos[1], pos[2], 0.0f}}); };

    // FIXME: reuse vertices
    auto add_tri = [&](const mface_t *face, int bsp_vert0, int bsp_vert1, int bsp_vert2, const modelinfo_t *modelinfo) {
        const qvec3f final_pos0 = Vertex_GetPos(bsp, bsp_vert0) + modelinfo->offset;
        const qvec3f final_pos1 = Vertex_GetPos(bsp, bsp_vert1) + modelinfo->offset;
        const qvec3f final_pos2 = Vertex_GetPos(bsp, bsp_vert2) + modelinfo->offset;

        // push the 3 vertices
        int first_vert_index = vertices_temp.size();
        add_vert(final_pos0);
        add_vert(final_pos1);
        add_vert(final_pos2);

        tris_temp.push_back({first_vert_index, first_vert_index + 1, first_vert_index + 2});

        const surfflags_t &extended_flags = extended_texinfo_flags[face->texinfo];

        triinfo info;

        info.face = face;
        info.modelinfo = modelinfo;
        info.texinfo = &bsp->texinfo[face->texinfo];

        info.texture = Face_Texture(bsp, face);

        // FIXME: don't these need to check extended_flags?
        info.shadowworldonly = modelinfo->shadowworldonly.boolValue();
        info.shadowself = modelinfo->shadowself.boolValue();
        info.switchableshadow = modelinfo->switchableshadow.boolValue();
        info.switchshadstyle = modelinfo->switchshadstyle.value();

        info.channelmask = extended_flags.object_channel_mask.value_or(modelinfo->object_channel_mask.value());

        info.alpha = Face_Alpha(bsp, modelinfo, face);

        // mxd
        if (bsp->loadversion->game->id == GAME_QUAKE_II) {
            const int surf_flags = Face_ContentsOrSurfaceFlags(bsp, face);
            info.is_fence = surf_flags & Q2_SURF_ALPHATEST;
            info.is_glass = !info.is_fence && (surf_flags & (Q2_SURF_TRANS33 | Q2_SURF_TRANS66));
        } else {
            const char *name = Face_TextureName(bsp, face);
            info.is_fence = (name[0] == '{');
            info.is_glass = (info.alpha < 1.0f);
        }

        s.triInfo.push_back(info);
    };

    auto add_face = [&](const mface_t *face, const modelinfo_t *modelinfo) {
        if (face->numedges < 3)
            return;

        for (int j = 2; j < face->numedges; j++) {
            int bsp_vert0 = Face_VertexAtIndex(bsp, face, j - 1);
            int bsp_vert1 = Face_VertexAtIndex(bsp, face, j);
            int bsp_vert2 = Face_VertexAtIndex(bsp, face, 0);

            add_tri(face, bsp_vert0, bsp_vert1, bsp_vert2, modelinfo);
        }
    };

    for (const mface_t *face : faces) {
        // NOTE: can be null for "skip" faces
        const modelinfo_t *modelinfo = ModelInfoForFace(bsp, Face_GetNum(bsp, face));

        if (modelinfo) {
            add_face(face, modelinfo);
        }
    }

    // copy vertices, triangles from temporary buffers to embree-managed memory
    Vertex *vertices = (Vertex *)rtcSetNewGeometryBuffer(
        geom_0, RTC_BUFFER_TYPE_VERTEX, 0, RTC_FORMAT_FLOAT3, 4 * sizeof(float), vertices_temp.size());

    Triangle *triangles = (Triangle *)rtcSetNewGeometryBuffer(
        geom_0, RTC_BUFFER_TYPE_INDEX, 0, RTC_FORMAT_UINT3, 3 * sizeof(int), tris_temp.size());

    memcpy(vertices, vertices_temp.data(), sizeof(Vertex) * vertices_temp.size());
    memcpy(triangles, tris_temp.data(), sizeof(Triangle) * tris_temp.size());

    rtcCommitGeometry(geom_0);
    return s;
}

static void CreateGeometryFromWindings(
    RTCDevice g_device, RTCScene scene, const std::vector<polylib::winding3f_t> &windings)
{
    if (windings.empty())
        return;

    // count triangles
    int numtris = 0;
    int numverts = 0;
    for (const auto &winding : windings) {
        Q_assert(winding.size() >= 3);
        numtris += (winding.size() - 2);
        numverts += winding.size();
    }

    RTCGeometry geom_1 = rtcNewGeometry(g_device, RTC_GEOMETRY_TYPE_TRIANGLE);
    rtcSetGeometryBuildQuality(geom_1, RTC_BUILD_QUALITY_HIGH);
    rtcSetGeometryMask(geom_1, 1);
    rtcSetGeometryTimeStepCount(geom_1, 1);
    rtcAttachGeometry(scene, geom_1);
    rtcReleaseGeometry(geom_1);

    struct Vertex
    {
        float point[4];
    }; // 4th element is padding
    struct Triangle
    {
        int v0, v1, v2;
    };

    // fill in vertices
    Vertex *vertices = (Vertex *)rtcSetNewGeometryBuffer(
        geom_1, RTC_BUFFER_TYPE_VERTEX, 0, RTC_FORMAT_FLOAT3, 4 * sizeof(float), numverts);
    {
        int vert_index = 0;
        for (const auto &winding : windings) {
            for (int j = 0; j < winding.size(); j++) {
                for (int k = 0; k < 3; k++) {
                    vertices[vert_index + j].point[k] = winding.at(j)[k];
                }
            }
            vert_index += winding.size();
        }
    }

    // fill in triangles
    Triangle *triangles = (Triangle *)rtcSetNewGeometryBuffer(
        geom_1, RTC_BUFFER_TYPE_INDEX, 0, RTC_FORMAT_UINT3, 3 * sizeof(int), numtris);
    int tri_index = 0;
    int vert_index = 0;
    for (const auto &winding : windings) {
        for (int j = 2; j < winding.size(); j++) {
            Triangle *tri = &triangles[tri_index];
            tri->v0 = vert_index + (j - 1);
            tri->v1 = vert_index + j;
            tri->v2 = vert_index + 0;
            tri_index++;
        }
        vert_index += winding.size();
    }
    Q_assert(vert_index == numverts);
    Q_assert(tri_index == numtris);

    rtcCommitGeometry(geom_1);
}

void ErrorCallback(void *userptr, const RTCError code, const char *str)
{
    fmt::print("RTC Error {}: {}\n", static_cast<int>(code), str);
}

const triinfo &Embree_LookupTriangleInfo(unsigned int geomID, unsigned int primID)
{
    const sceneinfo &info = Embree_SceneinfoForGeomID(geomID);
    return info.triInfo.at(primID);
}

inline qvec3f Embree_RayEndpoint(RTCRayN *ray, const qvec3f &dir, size_t N, size_t i)
{
    qvec3f org{RTCRayN_org_x(ray, N, i), RTCRayN_org_y(ray, N, i), RTCRayN_org_z(ray, N, i)};
    float &tfar = RTCRayN_tfar(ray, N, i);

    return org + (dir * tfar);
}

static void AddGlassToRay(ray_source_info *context, unsigned rayIndex, float opacity, const qvec3f &glasscolor);
static void AddDynamicOccluderToRay(ray_source_info *context, unsigned rayIndex, int style);

// called to evaluate transparency
static void Embree_FilterFuncN(const struct RTCFilterFunctionNArguments *args)
{
    int *const valid = args->valid;
    struct RTCRayN *const ray = args->ray;
    struct RTCHitN *const potentialHit = args->hit;
    const unsigned int N = args->N;

    const int VALID = -1;
    const int INVALID = 0;

    ray_source_info *rsi = static_cast<ray_source_info *>(args->context);

    for (size_t i = 0; i < N; i++) {
        if (valid[i] != VALID) {
            // we only need to handle valid rays
            continue;
        }

        const unsigned &rayID = RTCRayN_id(ray, N, i);
        const unsigned &geomID = RTCHitN_geomID(potentialHit, N, i);
        const unsigned &primID = RTCHitN_primID(potentialHit, N, i);

        // unpack ray index
        const unsigned rayIndex = rayID;

        const modelinfo_t *source_modelinfo = rsi->self;
        const triinfo &hit_triinfo = Embree_LookupTriangleInfo(geomID, primID);

        if (!(hit_triinfo.channelmask & rsi->shadowmask)) {
            // reject hit
            valid[i] = INVALID;
            continue;
        }

        if (!hit_triinfo.modelinfo) {
            // we hit a "skip" face with no associated model
            // reject hit (???)
            valid[i] = INVALID;
            continue;
        }

        if (hit_triinfo.shadowworldonly) {
            // we hit "_shadowworldonly" "1" geometry. Ignore the hit unless we are from world.
            if (!source_modelinfo || !source_modelinfo->isWorld()) {
                // reject hit
                valid[i] = INVALID;
                continue;
            }
        }

        if (hit_triinfo.shadowself) {
            // only casts shadows on itself
            if (source_modelinfo != hit_triinfo.modelinfo) {
                // reject hit
                valid[i] = INVALID;
                continue;
            }
        }

        if (hit_triinfo.switchableshadow) {
            // we hit a dynamic shadow caster. reject the hit, but store the
            // info about what we hit.

            const int style = hit_triinfo.switchshadstyle;

            // only treat it as a switchable shadow on models that are part of a different style-group.
            // i.e. the switchable shadow caster should still self-shadow, when the shadow is "off"
            if (!source_modelinfo || source_modelinfo->switchshadstyle.value() != style) {
                AddDynamicOccluderToRay(rsi, rayIndex, style);

                // reject hit
                valid[i] = INVALID;
                continue;
            }
        }

        float alpha = hit_triinfo.alpha;

        // test fence textures and glass
        if (hit_triinfo.is_fence || hit_triinfo.is_glass) {
            qvec3f rayDir =
                qv::normalize(qvec3f{RTCRayN_dir_x(ray, N, i), RTCRayN_dir_y(ray, N, i), RTCRayN_dir_z(ray, N, i)});
            qvec3f hitpoint = Embree_RayEndpoint(ray, rayDir, N, i);
            const qvec4b sample = SampleTexture(hit_triinfo.face, hit_triinfo.texinfo, hit_triinfo.texture, bsp_static,
                hitpoint); // mxd. Palette index -> color_rgba

            if (hit_triinfo.is_glass) {
                // hit glass...

                // mxd. Adjust alpha by texture alpha?
                if (sample[3] < 255)
                    alpha = sample[3] / 255.0f;

                qvec3f potentialHitGeometryNormal = qv::normalize(qvec3f{RTCHitN_Ng_x(potentialHit, N, i),
                    RTCHitN_Ng_y(potentialHit, N, i), RTCHitN_Ng_z(potentialHit, N, i)});

                const float raySurfaceCosAngle = qv::dot(rayDir, potentialHitGeometryNormal);

                // only pick up the color of the glass on the _exiting_ side of the glass.
                // (we currently trace "backwards", from surface point --> light source)
                if (raySurfaceCosAngle < 0) {
                    AddGlassToRay(rsi, rayIndex, alpha, sample.xyz() * (1.0f / 255.0f));
                }

                // reject hit
                valid[i] = INVALID;
                continue;
            }

            if (hit_triinfo.is_fence) {
                if (sample[3] < 255) {
                    // reject hit
                    valid[i] = INVALID;
                    continue;
                }
            }
        }

        // accept hit
        // (just need to leave the `valid` value set to VALID)
    }
}

/**
 * For use with all rays coming from a model with non-default channel mask
 */
static void PerRay_FilterFuncN(const struct RTCFilterFunctionNArguments *args)
{
    int *const valid = args->valid;
    struct RTCHitN *const potentialHit = args->hit;
    const unsigned int N = args->N;

    const int VALID = -1;
    const int INVALID = 0;

    auto *rsi = static_cast<ray_source_info *>(args->context);

    for (size_t i = 0; i < N; i++) {
        if (valid[i] != VALID) {
            // we only need to handle valid rays
            continue;
        }

        const unsigned &geomID = RTCHitN_geomID(potentialHit, N, i);
        const unsigned &primID = RTCHitN_primID(potentialHit, N, i);

        // unpack ray index
        const triinfo &hit_triinfo = Embree_LookupTriangleInfo(geomID, primID);

        if (!(hit_triinfo.channelmask & rsi->shadowmask)) {
            // reject hit
            valid[i] = INVALID;
            continue;
        }

        // accept hit
        // (just need to leave the `valid` value set to VALID)
    }
}

// building faces for skip-textured bmodels

qplane3f Node_Plane(const mbsp_t *bsp, const bsp2_dnode_t *node, bool side)
{
    qplane3f plane = bsp->dplanes[node->planenum];

    if (side) {
        return -plane;
    }

    return plane;
}

/**
 * `planes` all of the node planes that bound this leaf, facing inward.
 */
static void Leaf_MakeFaces(const mbsp_t *bsp, const modelinfo_t *modelinfo, const mleaf_t *leaf,
    const std::vector<qplane3f> &planes, std::vector<polylib::winding3f_t> &result)
{
    for (const qplane3f &plane : planes) {
        // flip the inward-facing split plane to get the outward-facing plane of the face we're constructing
        qplane3f faceplane = -plane;

        std::optional<polylib::winding3f_t> winding = polylib::winding3f_t::from_plane(faceplane, 10e6);

        // clip `winding` by all of the other planes
        for (const qplane3f &plane2 : planes) {
            if (&plane2 == &plane)
                continue;

            // discard the back, continue clipping the front part
            winding = winding->clip_front(plane2);

            // check if everything was clipped away
            if (!winding)
                break;
        }

        if (!winding) {
            // logging::print("WARNING: winding clipped away\n");
        } else {
            result.push_back(winding->translate(modelinfo->offset));
        }
    }
}

void MakeFaces_r(const mbsp_t *bsp, const modelinfo_t *modelinfo, const int nodenum, std::vector<qplane3f> *planes,
    std::vector<polylib::winding3f_t> &result)
{
    if (nodenum < 0) {
        const int leafnum = -nodenum - 1;
        const mleaf_t *leaf = &bsp->dleafs[leafnum];

        if ((bsp->loadversion->game->id == GAME_QUAKE_II) ? (leaf->contents & Q2_CONTENTS_SOLID)
                                                          : leaf->contents == CONTENTS_SOLID) {
            Leaf_MakeFaces(bsp, modelinfo, leaf, *planes, result);
        }
        return;
    }

    const bsp2_dnode_t *node = &bsp->dnodes[nodenum];

    // go down the front side
    planes->push_back(Node_Plane(bsp, node, false));
    MakeFaces_r(bsp, modelinfo, node->children[0], planes, result);
    planes->pop_back();

    // go down the back side
    planes->push_back(Node_Plane(bsp, node, true));
    MakeFaces_r(bsp, modelinfo, node->children[1], planes, result);
    planes->pop_back();
}

static void MakeFaces(
    const mbsp_t *bsp, const modelinfo_t *modelinfo, const dmodelh2_t *model, std::vector<polylib::winding3f_t> &result)
{
    std::vector<qplane3f> planes;
    MakeFaces_r(bsp, modelinfo, model->headnode[0], &planes, result);
    Q_assert(planes.empty());
}

void Embree_TraceInit(const mbsp_t *bsp)
{
    bsp_static = bsp;
    Q_assert(device == nullptr);

    std::vector<const mface_t *> skyfaces, solidfaces, filterfaces;

    // check all modelinfos
    for (size_t mi = 0; mi < bsp->dmodels.size(); mi++) {
        const modelinfo_t *model = ModelInfoForModel(bsp, mi);

        // check reasons that a bmodel can be shadow casting
        const bool isWorld = model->isWorld();
        const bool shadow = model->shadow.boolValue();
        const bool shadowself = model->shadowself.boolValue();
        const bool shadowworldonly = model->shadowworldonly.boolValue();
        const bool switchableshadow = model->switchableshadow.boolValue();
        const bool has_custom_channel_mask = (model->object_channel_mask.value() != CHANNEL_MASK_DEFAULT);

        if (!(isWorld || shadow || shadowself || shadowworldonly || switchableshadow || has_custom_channel_mask))
            continue;

        for (int i = 0; i < model->model->numfaces; i++) {
            const mface_t *face = BSP_GetFace(bsp, model->model->firstface + i);

            // check for TEX_NOSHADOW
            const surfflags_t &extended_flags = extended_texinfo_flags[face->texinfo];
            if (extended_flags.no_shadow)
                continue;

            // handle switchableshadow
            if (switchableshadow) {
                filterfaces.push_back(face);
                continue;
            }

            // non-default channel mask
            if (model->object_channel_mask.value() != CHANNEL_MASK_DEFAULT ||
                extended_flags.object_channel_mask.value_or(CHANNEL_MASK_DEFAULT) != CHANNEL_MASK_DEFAULT) {
                filterfaces.push_back(face);
                continue;
            }

            const int contents_or_surf_flags = Face_ContentsOrSurfaceFlags(bsp, face); // mxd
            const mtexinfo_t *texinfo = Face_Texinfo(bsp, face);
            const bool is_q2 = bsp->loadversion->game->id == GAME_QUAKE_II;

            // mxd. Skip NODRAW faces, but not SKY ones (Q2's sky01.wal has both flags set)
            if (is_q2 && (contents_or_surf_flags & Q2_SURF_NODRAW) && !(contents_or_surf_flags & Q2_SURF_SKY))
                continue;

            // handle glass / water
            const float alpha = Face_Alpha(bsp, model, face);
            if (alpha < 1.0f ||
                (is_q2 && (contents_or_surf_flags & (Q2_SURF_ALPHATEST | Q2_SURF_TRANS33 | Q2_SURF_TRANS66)))) {
                filterfaces.push_back(face);
                continue;
            }

            // fence
            const char *texname = Face_TextureName(bsp, face);
            if (texname[0] == '{') {
                filterfaces.push_back(face);
                continue;
            }

            // handle sky
            if (is_q2) {
                // Q2: arghrad compat: sky faces only emit sunlight if:
                // sky flag set, light flag set, value nonzero
                if ((contents_or_surf_flags & Q2_SURF_SKY) != 0 &&
                    (!light_options.arghradcompat.value() ||
                        ((contents_or_surf_flags & Q2_SURF_LIGHT) != 0 && texinfo->value != 0))) {
                    skyfaces.push_back(face);
                    continue;
                }
            } else {
                // Q1
                if (!Q_strncasecmp("sky", texname, 3)) {
                    skyfaces.push_back(face);
                    continue;
                }
            }

            // liquids
            if (/* texname[0] == '*' */ ContentsOrSurfaceFlags_IsTranslucent(bsp, contents_or_surf_flags)) { // mxd
                if (!isWorld) {
                    // world liquids never cast shadows; shadow casting bmodel liquids do
                    solidfaces.push_back(face);
                }
                continue;
            }

            // solid faces

            if (isWorld || shadow) {
                solidfaces.push_back(face);
            } else {
                // shadowself or shadowworldonly
                Q_assert(shadowself || shadowworldonly);
                filterfaces.push_back(face);
            }
        }
    }

    /* Special handling of skip-textured bmodels */
    std::vector<polylib::winding3f_t> skipwindings;
    for (const modelinfo_t *modelinfo : tracelist) {
        if (modelinfo->model->numfaces == 0) {
            MakeFaces(bsp, modelinfo, modelinfo->model, skipwindings);
        }
    }

    device = rtcNewDevice(NULL);
    rtcSetDeviceErrorFunction(
        device, ErrorCallback, nullptr); // mxd. Changed from rtcDeviceSetErrorFunction to silence compiler warning...

    // log version
    const size_t ver_maj = rtcGetDeviceProperty(device, RTC_DEVICE_PROPERTY_VERSION_MAJOR);
    const size_t ver_min = rtcGetDeviceProperty(device, RTC_DEVICE_PROPERTY_VERSION_MINOR);
    const size_t ver_pat = rtcGetDeviceProperty(device, RTC_DEVICE_PROPERTY_VERSION_PATCH);

    if (rtcGetDeviceProperty(device, RTC_DEVICE_PROPERTY_NATIVE_RAY16_SUPPORTED)) {
        embree_native_packet_width = 16;
    } else if (rtcGetDeviceProperty(device, RTC_DEVICE_PROPERTY_NATIVE_RAY8_SUPPORTED)) {
        embree_native_packet_width = 8;
    } else if (rtcGetDeviceProperty(device, RTC_DEVICE_PROPERTY_NATIVE_RAY4_SUPPORTED)) {
        embree_native_packet_width = 4;
    } else {
        embree_native_packet_width = 1;
    }

    logging::funcprint("Embree version: {}.{}.{} (native packet width: {})\n", ver_maj, ver_min, ver_pat,
        embree_native_packet_width);

    scene = rtcNewScene(device);
    // necessary for RTCOccludedArguments::filter and RTCIntersectArguments::filter
    // to work, which we use (see: ray_source_info::setup_intersection_arguments() and
    // ray_source_info::setup_occluded_arguments())
    // necessary for RTCOccludedArguments::filter and RTCIntersectArguments::filter
    // to work, which we use (see: ray_source_info::setup_intersection_arguments() and
    // ray_source_info::setup_occluded_arguments())
    rtcSetSceneFlags(scene, RTC_SCENE_FLAG_FILTER_FUNCTION_IN_ARGUMENTS);

    rtcSetSceneBuildQuality(scene, RTC_BUILD_QUALITY_HIGH);
    skygeom = CreateGeometry(bsp, device, scene, skyfaces);
    solidgeom = CreateGeometry(bsp, device, scene, solidfaces);
    filtergeom = CreateGeometry(bsp, device, scene, filterfaces);
    CreateGeometryFromWindings(device, scene, skipwindings);

    embree_has_filter_geom = !filtergeom.triInfo.empty();
    if (embree_has_filter_geom) {
        rtcSetGeometryIntersectFilterFunction(rtcGetGeometry(scene, filtergeom.geomID), Embree_FilterFuncN);
        rtcSetGeometryOccludedFilterFunction(rtcGetGeometry(scene, filtergeom.geomID), Embree_FilterFuncN);
    }

    rtcCommitScene(scene);

    // keep a backup of solidfaces and compute exact world-space AABB of all sky faces
    for (const mface_t *face : solidfaces) {
        shadow_casting_solid_faces.insert(face);
    }
    embree_sky_bounds = {};
    embree_has_sky_faces = !skyfaces.empty();
    if (embree_has_sky_faces) {
        for (const mface_t *face : skyfaces) {
            const modelinfo_t *mi = ModelInfoForFace(bsp, Face_GetNum(bsp, face));
            if (!mi)
                continue;
            for (int j = 0; j < face->numedges; ++j) {
                embree_sky_bounds += (Vertex_GetPos(bsp, Face_VertexAtIndex(bsp, face, j)) + mi->offset);
            }
        }
        embree_sky_bounds = embree_sky_bounds.grow(qvec3f{1.0f, 1.0f, 1.0f});
    }

    logging::funcprint("\n");
    logging::print("\t{} sky faces\n", skyfaces.size());
    logging::print("\t{} solid faces\n", solidfaces.size());
    logging::print("\t{} filtered faces\n", filterfaces.size());
    logging::print("\t{} shadow-casting skip faces\n", skipwindings.size());

    if (light_options.gpu.value()) {
        Metal_TraceInit(bsp, skyfaces, solidfaces, filterfaces, skipwindings);
    }
}

static void AddGlassToRay(ray_source_info *ctx, unsigned rayIndex, float opacity, const qvec3f &glasscolor)
{
    raystream_embree_common_t *rs = ctx->raystream;

    if (rs == nullptr) {
        // FIXME: remove this.. once all ray casts use raystreams
        // happens for bounce lights, e.g. Embree_TestSky
        return;
    }

    // clamp opacity
    opacity = std::clamp(opacity, 0.0f, 1.0f);

    Q_assert(rayIndex < rs->numPushedRays());

    ray_io &ray = rs->getRay(rayIndex);

    ray.hit_glass = true;
    ray.glass_color = glasscolor;
    ray.glass_opacity = opacity;
}

static void AddDynamicOccluderToRay(ray_source_info *ctx, unsigned rayIndex, int style)
{
    raystream_embree_common_t *rs = ctx->raystream;

    if (rs != nullptr) {
        ray_io &ray = rs->getRay(rayIndex);
        ray.dynamic_style = style;
    }
}

ray_source_info::ray_source_info(raystream_embree_common_t *raystream_, const modelinfo_t *self_, int shadowmask_)
    : raystream(raystream_),
      self(self_),
      shadowmask(shadowmask_)
{
    rtcInitRayQueryContext(this);
}

RTCIntersectArguments ray_source_info::setup_intersection_arguments(bool coherent)
{
    RTCIntersectArguments result;

    rtcInitIntersectArguments(&result);
    unsigned int features = RTC_FEATURE_FLAG_TRIANGLE;
    if (embree_has_filter_geom) {
        features |= RTC_FEATURE_FLAG_FILTER_FUNCTION_IN_GEOMETRY;
    }
    if (shadowmask != CHANNEL_MASK_DEFAULT) {
        // non-default shadow mask means we have to use the slow path
        features |= RTC_FEATURE_FLAG_FILTER_FUNCTION_IN_ARGUMENTS;
        result.filter = PerRay_FilterFuncN;
        result.flags = static_cast<RTCRayQueryFlags>(result.flags | RTC_RAY_QUERY_FLAG_INVOKE_ARGUMENT_FILTER);
    }
    result.feature_mask = static_cast<RTCFeatureFlags>(features);
    if (coherent) {
        result.flags = static_cast<RTCRayQueryFlags>(
            (result.flags & ~RTC_RAY_QUERY_FLAG_INCOHERENT) | RTC_RAY_QUERY_FLAG_COHERENT);
    }

    result.context = this;

    return result;
}

RTCOccludedArguments ray_source_info::setup_occluded_arguments(bool coherent)
{
    RTCOccludedArguments result;

    rtcInitOccludedArguments(&result);
    unsigned int features = RTC_FEATURE_FLAG_TRIANGLE;
    if (embree_has_filter_geom) {
        features |= RTC_FEATURE_FLAG_FILTER_FUNCTION_IN_GEOMETRY;
    }
    if (shadowmask != CHANNEL_MASK_DEFAULT) {
        // non-default shadow mask means we have to use the slow path
        features |= RTC_FEATURE_FLAG_FILTER_FUNCTION_IN_ARGUMENTS;
        result.filter = PerRay_FilterFuncN;
        result.flags = static_cast<RTCRayQueryFlags>(result.flags | RTC_RAY_QUERY_FLAG_INVOKE_ARGUMENT_FILTER);
    }
    result.feature_mask = static_cast<RTCFeatureFlags>(features);
    if (coherent) {
        result.flags = static_cast<RTCRayQueryFlags>(
            (result.flags & ~RTC_RAY_QUERY_FLAG_INCOHERENT) | RTC_RAY_QUERY_FLAG_COHERENT);
    }

    result.context = this;

    return result;
}

template<size_t N, typename RayHitPacket, typename TraceFn>
static inline void TraceIntersectionPacket(
    aligned_vector<ray_io> &rays, size_t base, size_t count, RTCIntersectArguments *args, TraceFn trace_fn)
{
    alignas(64) int valid[N];
    RayHitPacket packet;

    for (size_t k = 0; k < N; ++k) {
        const size_t idx = (k < count) ? (base + k) : base;
        valid[k] = (k < count) ? -1 : 0;
        const RTCRay &src = rays[idx].ray.ray;
        packet.ray.org_x[k] = src.org_x;
        packet.ray.org_y[k] = src.org_y;
        packet.ray.org_z[k] = src.org_z;
        packet.ray.tnear[k] = src.tnear;
        packet.ray.dir_x[k] = src.dir_x;
        packet.ray.dir_y[k] = src.dir_y;
        packet.ray.dir_z[k] = src.dir_z;
        packet.ray.time[k] = src.time;
        packet.ray.tfar[k] = src.tfar;
        packet.ray.mask[k] = src.mask;
        packet.ray.id[k] = src.id;
        packet.ray.flags[k] = src.flags;

        packet.hit.geomID[k] = RTC_INVALID_GEOMETRY_ID;
        packet.hit.primID[k] = RTC_INVALID_GEOMETRY_ID;
        packet.hit.instID[0][k] = RTC_INVALID_GEOMETRY_ID;
    }

    trace_fn(valid, scene, &packet, args);

    for (size_t k = 0; k < count; ++k) {
        RTCRayHit &dst = rays[base + k].ray;
        if (packet.hit.geomID[k] == RTC_INVALID_GEOMETRY_ID && rays[base + k].maxdist >= 100000.0f) {
            // Rare fallback: long sky ray missed all geometry (possible crack between triangles in packet
            // Möller-Trumbore intersector). Re-trace with watertight single-ray Plücker intersector.
            rtcIntersect1(scene, &dst, args);
        } else {
            dst.ray.tfar = packet.ray.tfar[k];
            dst.hit.geomID = packet.hit.geomID[k];
            dst.hit.primID = packet.hit.primID[k];
        }
    }
}

template<size_t N, typename RayPacket, typename TraceFn>
static inline void TraceOcclusionPacket(
    aligned_vector<ray_io> &rays, size_t base, size_t count, RTCOccludedArguments *args, TraceFn trace_fn)
{
    alignas(64) int valid[N];
    RayPacket packet;

    for (size_t k = 0; k < N; ++k) {
        const size_t idx = (k < count) ? (base + k) : base;
        valid[k] = (k < count) ? -1 : 0;
        const RTCRay &src = rays[idx].ray.ray;
        packet.org_x[k] = src.org_x;
        packet.org_y[k] = src.org_y;
        packet.org_z[k] = src.org_z;
        packet.tnear[k] = src.tnear;
        packet.dir_x[k] = src.dir_x;
        packet.dir_y[k] = src.dir_y;
        packet.dir_z[k] = src.dir_z;
        packet.time[k] = src.time;
        packet.tfar[k] = src.tfar;
        packet.mask[k] = src.mask;
        packet.id[k] = src.id;
        packet.flags[k] = src.flags;
    }

    trace_fn(valid, scene, &packet, args);

    for (size_t k = 0; k < count; ++k) {
        rays[base + k].ray.ray.tfar = packet.tfar[k];
    }
}

void raystream_intersection_t::tracePushedRaysIntersection(const modelinfo_t *self, int shadowmask)
{
    const size_t n = _rays.size();
    if (!n)
        return;

    ray_source_info ctx2(this, self, shadowmask);

    if (n == 1 || embree_native_packet_width < 4) {
        RTCIntersectArguments args = ctx2.setup_intersection_arguments(false);
        for (auto &ray : _rays)
            rtcIntersect1(scene, &ray.ray, &args);
        return;
    }

    RTCIntersectArguments args = ctx2.setup_intersection_arguments(true);
    size_t base = 0;

    if (embree_native_packet_width >= 16) {
        while (base + 16 <= n) {
            TraceIntersectionPacket<16, RTCRayHit16>(_rays, base, 16, &args, rtcIntersect16);
            base += 16;
        }
    }
    if (embree_native_packet_width >= 8) {
        while (base + 8 <= n) {
            TraceIntersectionPacket<8, RTCRayHit8>(_rays, base, 8, &args, rtcIntersect8);
            base += 8;
        }
    }
    while (base + 4 <= n) {
        TraceIntersectionPacket<4, RTCRayHit4>(_rays, base, 4, &args, rtcIntersect4);
        base += 4;
    }
    const size_t rem = n - base;
    if (rem >= 2) {
        TraceIntersectionPacket<4, RTCRayHit4>(_rays, base, rem, &args, rtcIntersect4);
    } else if (rem == 1) {
        RTCIntersectArguments args1 = ctx2.setup_intersection_arguments(false);
        rtcIntersect1(scene, &_rays[base].ray, &args1);
    }
}

void raystream_occlusion_t::tracePushedRaysOcclusion(const modelinfo_t *self, int shadowmask)
{
    const size_t n = _rays.size();
    if (!n)
        return;

    ray_source_info ctx2(this, self, shadowmask);

    if (n == 1 || embree_native_packet_width < 4) {
        RTCOccludedArguments args = ctx2.setup_occluded_arguments(false);
        for (auto &ray : _rays)
            rtcOccluded1(scene, &ray.ray.ray, &args);
        return;
    }

    RTCOccludedArguments args = ctx2.setup_occluded_arguments(true);
    size_t base = 0;

    if (embree_native_packet_width >= 16) {
        while (base + 16 <= n) {
            TraceOcclusionPacket<16, RTCRay16>(_rays, base, 16, &args, rtcOccluded16);
            base += 16;
        }
    }
    if (embree_native_packet_width >= 8) {
        while (base + 8 <= n) {
            TraceOcclusionPacket<8, RTCRay8>(_rays, base, 8, &args, rtcOccluded8);
            base += 8;
        }
    }
    while (base + 4 <= n) {
        TraceOcclusionPacket<4, RTCRay4>(_rays, base, 4, &args, rtcOccluded4);
        base += 4;
    }
    const size_t rem = n - base;
    if (rem >= 2) {
        TraceOcclusionPacket<4, RTCRay4>(_rays, base, rem, &args, rtcOccluded4);
    } else if (rem == 1) {
        RTCOccludedArguments args1 = ctx2.setup_occluded_arguments(false);
        rtcOccluded1(scene, &_rays[base].ray.ray, &args1);
    }
}