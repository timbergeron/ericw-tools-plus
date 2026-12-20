/*  Copyright (C) 2026  ericw-tools contributors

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

#pragma once

#include <common/polylib.hh>
#include <common/qvec.hh>

#include <cstddef>
#include <cstdint>
#include <vector>

struct mbsp_t;
struct mface_t;
namespace img
{
struct texture;
}

constexpr uint32_t METAL_SKY_MISS = 0xFFFFFFFFu;
constexpr uint32_t METAL_SKY_TEX_ANY = 0xFFFFFFFEu;
constexpr uint32_t METAL_SKY_TEX_NOT_FOUND = 0xFFFFFFFDu;
constexpr uint32_t METAL_MODEL_NONE = 0xFFFFu;

struct alignas(16) metal_ray_input_t
{
    float ox, oy, oz, maxdist;
    float dx, dy, dz;
    uint32_t self_model_idx; // model index into bsp->dmodels (0 = world, METAL_MODEL_NONE = nullptr)
};
static_assert(sizeof(metal_ray_input_t) == 32);

struct alignas(16) metal_occ_filtered_out_t
{
    uint32_t flags; // bit 0 = occluded, bit 1 = hit_glass
    int32_t dynamic_style;
    uint8_t glass_r, glass_g, glass_b, _pad;
    float glass_opacity;
};
static_assert(sizeof(metal_occ_filtered_out_t) == 16);

struct alignas(16) metal_sky_filtered_out_t
{
    uint32_t sky_tex_id; // METAL_SKY_MISS if not sky, else sky texture ID
    int32_t dynamic_style;
    uint8_t glass_r, glass_g, glass_b, hit_glass;
    float glass_opacity;
};
static_assert(sizeof(metal_sky_filtered_out_t) == 16);

enum class metal_batch_kind_t : uint8_t
{
    OCCLUSION_OPAQUE = 0,
    OCCLUSION_FILTERED = 1,
    DIRT = 2,
    SKY_OPAQUE = 3,
    SKY_FILTERED = 4,
};

struct metal_batch_slot_t
{
    metal_ray_input_t *rays = nullptr;
    void *results = nullptr;
    size_t capacity = 0;
    size_t count = 0;
    metal_batch_kind_t kind = metal_batch_kind_t::OCCLUSION_OPAQUE;
};

// GPU-native VPL (bounce / surface light) shading structures
struct alignas(16) metal_vpl_t
{
    float norm_x, norm_y, norm_z, scale_atten;
    float col_r, col_g, col_b, point_max_dist_sq;
    uint32_t first_point;
    uint32_t point_count;
    uint32_t flags; // bit 0 = omnidirectional, bit 1 = rescale
    uint32_t _pad;
};
static_assert(sizeof(metal_vpl_t) == 48);

struct alignas(16) metal_vpl_point_t
{
    float x, y, z, _pad;
};
static_assert(sizeof(metal_vpl_point_t) == 16);

struct alignas(16) metal_vpl_sample_t
{
    float px, py, pz;
    uint32_t meta; // bit 31 = use_normal (1 = !twosided), bits 0..30 = self_model_idx
    float nx, ny, nz, _pad;
};
static_assert(sizeof(metal_vpl_sample_t) == 32);

struct alignas(16) metal_vpl_warp_task_t
{
    uint32_t sample_base;
    uint32_t vpl_ref_base;
    uint32_t out_base;
    uint32_t counts_packed; // bits 0..7 = sample_count (1..32), bits 8..31 = vpl_ref_count
};
static_assert(sizeof(metal_vpl_warp_task_t) == 16);

struct alignas(16) metal_vpl_out_t
{
    float r, g, b, hit_flag; // hit_flag > 0.0f if >= 1 unoccluded VPL ray hit
};
static_assert(sizeof(metal_vpl_out_t) == 16);

struct metal_vpl_slot_t
{
    metal_vpl_sample_t *samples = nullptr;
    uint32_t *vpl_refs = nullptr;
    metal_vpl_warp_task_t *tasks = nullptr;
    metal_vpl_out_t *out_colors = nullptr;
};

// GPU-native Dirt (ambient occlusion) structures
struct alignas(16) metal_dirt_sample_t
{
    float px, py, pz;
    uint32_t self_model_idx;
    float nx, ny, nz, _pad;
};
static_assert(sizeof(metal_dirt_sample_t) == 32);

struct metal_dirt_slot_t
{
    metal_dirt_sample_t *samples = nullptr;
    float *out_occlusion = nullptr;
};

// GPU-native Direct Lighting (Entity + Sky) structures
struct alignas(16) metal_entity_light_t
{
    float ox, oy, oz, light_val;
    float falloff, scale_atten, anglescale, inv_spot_range;
    float col_r, col_g, col_b, spotfalloff;
    float spot_x, spot_y, spot_z, spotfalloff2;
    float dirt_scale, dirt_gain, dirt_on_r, dirt_off_r;
    uint32_t formula;
    uint32_t flags; // bit0=spot, bit1=bleed, bit2=dirt1, bit3=dirt2, bit4=dirt_rad, bit5=is_style0
    int32_t style;
    uint32_t _pad;
};
static_assert(sizeof(metal_entity_light_t) == 96);

struct alignas(16) metal_sun_t
{
    float dx, dy, dz, sunlight;
    float col_r, col_g, col_b, anglescale;
    uint32_t expected_sky_tex_id;
    uint32_t flags; // bit0=use_dirt, bit1=is_style0
    int32_t style;
    uint32_t _pad;
};
static_assert(sizeof(metal_sun_t) == 48);

struct alignas(16) metal_direct_sample_t
{
    float px, py, pz;
    uint32_t meta; // bits 0..29 = self_model_idx, bit 30 = twosided, bit 31 = nodirt
    float nx, ny, nz, dirtscale_default;
    float occlusion, _p0, _p1, _p2;
};
static_assert(sizeof(metal_direct_sample_t) == 48);

struct alignas(16) metal_direct_out_t
{
    float r, g, b, hit_flag;
    float dx, dy, dz, _pad;
};
static_assert(sizeof(metal_direct_out_t) == 32);

struct alignas(16) metal_dynstyle_record_t
{
    uint32_t task_idx;
    uint32_t lane;
    int32_t dynamic_style;
    uint32_t _pad0;
    float r, g, b, _pad1;
    float dx, dy, dz, _pad2;
};
static_assert(sizeof(metal_dynstyle_record_t) == 48);

struct metal_direct_slot_t
{
    metal_direct_sample_t *samples = nullptr;
    uint32_t *light_refs = nullptr;
    metal_vpl_warp_task_t *tasks = nullptr;
    metal_direct_out_t *out_direct = nullptr;
    metal_dynstyle_record_t *dyn_records = nullptr;
    uint32_t *dyn_count = nullptr;
    uint32_t dyn_capacity = 0;
};

// GPU-native Directional LightGrid structures
struct alignas(16) metal_lg_sample_t
{
    float px, py, pz, _pad;
};
static_assert(sizeof(metal_lg_sample_t) == 16);

struct alignas(16) metal_lg_out_t
{
    float c[6][4]; // 6 cube sides (+X,-X,+Y,-Y,+Z,-Z) rgb + pad
    float undir_r, undir_g, undir_b, hit_flag;
};
static_assert(sizeof(metal_lg_out_t) == 112);

struct metal_lg_slot_t
{
    metal_lg_sample_t *samples = nullptr;
    uint32_t *light_refs = nullptr;
    metal_vpl_warp_task_t *tasks = nullptr;
    metal_lg_out_t *out_lg = nullptr;
};

#ifdef HAVE_METAL

bool Metal_IsAvailable();
bool Metal_HasFilterGeom();
bool Metal_TraceInit(const mbsp_t *bsp, const std::vector<const mface_t *> &skyfaces,
    const std::vector<const mface_t *> &solidfaces, const std::vector<const mface_t *> &filterfaces,
    const std::vector<polylib::winding3f_t> &skipwindings);
void ResetMetal();

uint32_t Metal_SkyTextureId(const img::texture *tex);

metal_batch_slot_t Metal_AcquireSlot(int slot_idx, size_t min_rays, metal_batch_kind_t kind);
void Metal_SubmitSlot(int slot_idx, size_t ray_count, metal_batch_kind_t kind, int32_t shadowmask = 1);
void Metal_WaitSlot(int slot_idx);

void Metal_UploadVpls(const metal_vpl_t *vpls, size_t vpl_count, const metal_vpl_point_t *points, size_t point_count);
metal_vpl_slot_t Metal_AcquireVplSlot(
    int slot_idx, size_t min_samples, size_t min_vpl_refs, size_t min_tasks, size_t min_outputs);
void Metal_SubmitVplSlot(
    int slot_idx, size_t task_count, float hotspot_clamp, float surflight_gate, float skydist);
void Metal_WaitVplSlot(int slot_idx);

void Metal_UploadDirtVectors(const qvec3f *vecs, size_t count);
metal_dirt_slot_t Metal_AcquireDirtSlot(int slot_idx, size_t min_samples);
void Metal_SubmitDirtSlot(int slot_idx, size_t sample_count, uint32_t num_vecs, float dirtdepth);
void Metal_WaitDirtSlot(int slot_idx);

void Metal_UploadEntities(const metal_entity_light_t *lights, size_t count);
void Metal_UploadSuns(const metal_sun_t *suns, size_t count);
metal_direct_slot_t Metal_AcquireDirectSlot(
    int slot_idx, size_t min_samples, size_t min_refs, size_t min_tasks, size_t min_outputs);
void Metal_SubmitEntitySlot(int slot_idx, size_t task_count, float gate);
void Metal_SubmitSkySlot(int slot_idx, size_t task_count, float gate);
void Metal_WaitDirectSlot(int slot_idx);

metal_lg_slot_t Metal_AcquireLgSlot(
    int slot_idx, size_t min_samples, size_t min_refs, size_t min_tasks, size_t min_outputs);
void Metal_SubmitLgEntitySlot(int slot_idx, size_t task_count, float gate);
void Metal_SubmitLgSkySlot(int slot_idx, size_t task_count, float gate);
void Metal_SubmitLgVplSlot(int slot_idx, size_t task_count, float hotspot_clamp, float surflight_gate, float skydist);
void Metal_WaitLgSlot(int slot_idx);

#else

inline bool Metal_IsAvailable() { return false; }
inline bool Metal_HasFilterGeom() { return false; }
inline bool Metal_TraceInit(const mbsp_t *, const std::vector<const mface_t *> &,
    const std::vector<const mface_t *> &, const std::vector<const mface_t *> &,
    const std::vector<polylib::winding3f_t> &)
{
    return false;
}
inline void ResetMetal() {}
inline uint32_t Metal_SkyTextureId(const img::texture *) { return METAL_SKY_TEX_NOT_FOUND; }
inline metal_batch_slot_t Metal_AcquireSlot(int, size_t, metal_batch_kind_t) { return {}; }
inline void Metal_SubmitSlot(int, size_t, metal_batch_kind_t, int32_t = 1) {}
inline void Metal_WaitSlot(int) {}
inline void Metal_UploadVpls(const metal_vpl_t *, size_t, const metal_vpl_point_t *, size_t) {}
inline metal_vpl_slot_t Metal_AcquireVplSlot(int, size_t, size_t, size_t, size_t) { return {}; }
inline void Metal_SubmitVplSlot(int, size_t, float, float, float) {}
inline void Metal_WaitVplSlot(int) {}
inline void Metal_UploadDirtVectors(const qvec3f *, size_t) {}
inline metal_dirt_slot_t Metal_AcquireDirtSlot(int, size_t) { return {}; }
inline void Metal_SubmitDirtSlot(int, size_t, uint32_t, float) {}
inline void Metal_WaitDirtSlot(int) {}
inline void Metal_UploadEntities(const metal_entity_light_t *, size_t) {}
inline void Metal_UploadSuns(const metal_sun_t *, size_t) {}
inline metal_direct_slot_t Metal_AcquireDirectSlot(int, size_t, size_t, size_t, size_t) { return {}; }
inline void Metal_SubmitEntitySlot(int, size_t, float) {}
inline void Metal_SubmitSkySlot(int, size_t, float) {}
inline void Metal_WaitDirectSlot(int) {}
inline metal_lg_slot_t Metal_AcquireLgSlot(int, size_t, size_t, size_t, size_t) { return {}; }
inline void Metal_SubmitLgEntitySlot(int, size_t, float) {}
inline void Metal_SubmitLgSkySlot(int, size_t, float) {}
inline void Metal_SubmitLgVplSlot(int, size_t, float, float, float) {}
inline void Metal_WaitLgSlot(int) {}

#endif
