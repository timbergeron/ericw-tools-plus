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

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <light/trace_metal.hh>
#include <light/light.hh>
#include <light/trace_embree.hh>

#include <common/bsputils.hh>
#include <common/imglib.hh>
#include <common/log.hh>

#include <algorithm>
#include <cstring>
#include <unordered_map>
#include <vector>

namespace
{

constexpr uint32_t FLAG_SHADOW_WORLD_ONLY = 1u << 0;
constexpr uint32_t FLAG_SHADOW_SELF = 1u << 1;
constexpr uint32_t FLAG_SWITCHABLE_SHADOW = 1u << 2;
constexpr uint32_t FLAG_IS_FENCE = 1u << 3;
constexpr uint32_t FLAG_IS_GLASS = 1u << 4;

struct alignas(16) gpu_filter_tri_t
{
    float tex_s[4];
    float tex_t[4];
    float geom_normal[3];
    float alpha;
    int32_t model_idx;
    int32_t channelmask;
    int32_t switchshadstyle;
    uint32_t flags;
    uint32_t tex_offset;
    uint32_t tex_width;
    uint32_t tex_height;
    float width_scale;
    float height_scale;
    uint32_t _pad[3];
};
static_assert(sizeof(gpu_filter_tri_t) == 96);

struct alignas(16) gpu_scene_params_t
{
    uint32_t sky_geom_id;
    uint32_t solid_geom_id;
    uint32_t filter_geom_id;
    uint32_t skip_geom_id;
    uint32_t num_models;
    uint32_t num_solid_tris;
    uint32_t num_filter_tris;
    uint32_t num_sky_tris;
};
static_assert(sizeof(gpu_scene_params_t) == 32);

struct alignas(16) gpu_dispatch_params_t
{
    uint32_t ray_count;
    int32_t shadowmask;
    uint32_t force_non_opaque;
    uint32_t _pad;
};
static_assert(sizeof(gpu_dispatch_params_t) == 16);

struct alignas(16) gpu_vpl_dispatch_params_t
{
    uint32_t task_count;
    float hotspot_clamp;
    float surflight_gate;
    float skydist;
};
static_assert(sizeof(gpu_vpl_dispatch_params_t) == 16);

struct alignas(16) gpu_dirt_native_params_t
{
    uint32_t sample_count;
    uint32_t num_vecs;
    float dirtdepth;
    float inv_count_depth;
};
static_assert(sizeof(gpu_dirt_native_params_t) == 16);

struct alignas(16) gpu_direct_dispatch_params_t
{
    uint32_t task_count;
    uint32_t dyn_capacity;
    float gate;
    float max_sky_dist;
};
static_assert(sizeof(gpu_direct_dispatch_params_t) == 16);

static NSString *const kMetalRaytraceSource = @R"(
#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
using namespace metal::raytracing;

constant uint FLAG_SHADOW_WORLD_ONLY = 1u << 0;
constant uint FLAG_SHADOW_SELF       = 1u << 1;
constant uint FLAG_SWITCHABLE_SHADOW = 1u << 2;
constant uint FLAG_IS_FENCE          = 1u << 3;
constant uint FLAG_IS_GLASS          = 1u << 4;

constant uint SKY_MISS   = 0xFFFFFFFFu;
constant uint MODEL_NONE = 0xFFFFu;

struct RayInput {
    float4 org_maxdist; // xyz = origin, w = maxdist
    float4 dir_meta;    // xyz = direction, w = as_type<float>(self_model_idx)
};

struct OccFilteredOut {
    uint flags; // bit 0 = occluded, bit 1 = hit_glass
    int dynamic_style;
    uchar4 glass_rgb_pad;
    float glass_opacity;
};

struct SkyFilteredOut {
    uint sky_tex_id; // SKY_MISS if not sky
    int dynamic_style;
    uchar4 glass_rgb_hit; // w = hit_glass (0 or 1)
    float glass_opacity;
};

struct FilterTri {
    float4 tex_s;
    float4 tex_t;
    packed_float3 geom_normal;
    float alpha;
    int model_idx;
    int channelmask;
    int switchshadstyle;
    uint flags;
    uint tex_offset;
    uint tex_width;
    uint tex_height;
    float width_scale;
    float height_scale;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct SceneParams {
    uint sky_geom_id;
    uint solid_geom_id;
    uint filter_geom_id;
    uint skip_geom_id;
    uint num_models;
    uint num_solid_tris;
    uint num_filter_tris;
    uint num_sky_tris;
};

struct DispatchParams {
    uint ray_count;
    int shadowmask;
    uint force_non_opaque;
    uint _pad;
};

struct FilterPayload {
    uint self_model_idx;
    int shadowmask;
    int dynamic_style;
    uchar4 glass_rgb_hit; // rgb = 0..255, w = hit_glass (0 or 1)
    float glass_opacity;
};

inline uint clamp_texcoord(float in_val, uint width)
{
    if (in_val >= 0.0f) {
        return uint(in_val) % width;
    } else {
        float in_abs = ceil(fabs(in_val));
        uint in_abs_mod = uint(in_abs) % width;
        return (width - in_abs_mod) % width;
    }
}

inline uchar4 sample_filter_texture(
    device const FilterTri &tri,
    device const uchar4 *pixels,
    float3 hitpoint)
{
    if (tri.tex_width == 0u || tri.tex_height == 0u) {
        return uchar4(0, 0, 0, 0);
    }
    float u = dot(hitpoint, tri.tex_s.xyz) + tri.tex_s.w;
    float v = dot(hitpoint, tri.tex_t.xyz) + tri.tex_t.w;
    uint x = clamp_texcoord(u * tri.width_scale, tri.tex_width);
    uint y = clamp_texcoord(v * tri.height_scale, tri.tex_height);
    return pixels[tri.tex_offset + (tri.tex_width * y) + x];
}

[[intersection(triangle, triangle_data)]]
bool accept_all_fn(
    uint geometry_id [[geometry_id]],
    uint primitive_id [[primitive_id]])
{
    return true;
}

[[intersection(triangle, triangle_data)]]
bool solid_channel_filter_fn(
    uint geometry_id [[geometry_id]],
    uint primitive_id [[primitive_id]],
    ray_data FilterPayload &payload [[payload]],
    device const int *solid_channelmasks [[buffer(3)]])
{
    int cmask = solid_channelmasks[primitive_id];
    return (cmask & payload.shadowmask) != 0;
}

[[intersection(triangle, triangle_data)]]
bool filter_tri_fn(
    uint geometry_id [[geometry_id]],
    uint primitive_id [[primitive_id]],
    float distance [[distance]],
    float3 origin [[origin]],
    float3 direction [[direction]],
    ray_data FilterPayload &payload [[payload]],
    device const FilterTri *filter_tris [[buffer(0)]],
    device const uchar4 *tex_pixels [[buffer(1)]],
    device const int *model_switchstyles [[buffer(2)]],
    constant SceneParams &scene_params [[buffer(4)]])
{
    device const FilterTri &tri = filter_tris[primitive_id];

    if ((tri.channelmask & payload.shadowmask) == 0) {
        return false;
    }

    if (tri.model_idx < 0) {
        return false;
    }

    if (tri.flags & FLAG_SHADOW_WORLD_ONLY) {
        if (payload.self_model_idx != 0u) {
            return false;
        }
    }

    if (tri.flags & FLAG_SHADOW_SELF) {
        if (payload.self_model_idx != uint(tri.model_idx)) {
            return false;
        }
    }

    if (tri.flags & FLAG_SWITCHABLE_SHADOW) {
        int style = tri.switchshadstyle;
        bool different_group = true;
        if (payload.self_model_idx < scene_params.num_models) {
            if (model_switchstyles[payload.self_model_idx] == style) {
                different_group = false;
            }
        }
        if (different_group) {
            payload.dynamic_style = style;
            return false;
        }
    }

    if (tri.flags & (FLAG_IS_FENCE | FLAG_IS_GLASS)) {
        float3 rayDir = normalize(direction);
        float3 hitpoint = origin + rayDir * distance;
        uchar4 samp = sample_filter_texture(tri, tex_pixels, hitpoint);

        if (tri.flags & FLAG_IS_GLASS) {
            float alpha = tri.alpha;
            if (samp.w < 255) {
                alpha = float(samp.w) * (1.0f / 255.0f);
            }
            float3 ng = float3(tri.geom_normal);
            if (dot(rayDir, ng) < 0.0f) {
                payload.glass_rgb_hit = uchar4(samp.x, samp.y, samp.z, 1);
                payload.glass_opacity = clamp(alpha, 0.0f, 1.0f);
            }
            return false;
        }

        if (tri.flags & FLAG_IS_FENCE) {
            if (samp.w < 255) {
                return false;
            }
        }
    }

    return true;
}

kernel void trace_occlusion_opaque(
    primitive_acceleration_structure accel [[buffer(0)]],
    device const RayInput *rays [[buffer(1)]],
    device uchar *out_occluded [[buffer(2)]],
    constant DispatchParams &dp [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= dp.ray_count) return;
    RayInput ri = rays[gid];
    ray r;
    r.origin = ri.org_maxdist.xyz;
    r.direction = ri.dir_meta.xyz;
    r.min_distance = 0.0f;
    r.max_distance = ri.org_maxdist.w;

    intersector<triangle_data> it;
    it.accept_any_intersection(true);
    auto res = it.intersect(r, accel);
    out_occluded[gid] = (res.type != intersection_type::none) ? 1 : 0;
}

kernel void trace_occlusion_filtered(
    primitive_acceleration_structure accel [[buffer(0)]],
    intersection_function_table<triangle_data> ift [[buffer(1)]],
    device const RayInput *rays [[buffer(2)]],
    device OccFilteredOut *out_res [[buffer(3)]],
    constant DispatchParams &dp [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= dp.ray_count) return;
    RayInput ri = rays[gid];
    ray r;
    r.origin = ri.org_maxdist.xyz;
    r.direction = ri.dir_meta.xyz;
    r.min_distance = 0.0f;
    r.max_distance = ri.org_maxdist.w;

    FilterPayload p;
    p.self_model_idx = as_type<uint>(ri.dir_meta.w);
    p.shadowmask = dp.shadowmask;
    p.dynamic_style = 0;
    p.glass_rgb_hit = uchar4(0, 0, 0, 0);
    p.glass_opacity = 0.0f;

    intersector<triangle_data> it;
    it.accept_any_intersection(true);
    if (dp.force_non_opaque != 0u) {
        it.force_opacity(forced_opacity::non_opaque);
    }
    auto res = it.intersect(r, accel, ift, p);

    OccFilteredOut o;
    uint occ = (res.type != intersection_type::none) ? 1u : 0u;
    uint hg = (p.glass_rgb_hit.w != 0) ? 2u : 0u;
    o.flags = occ | hg;
    o.dynamic_style = p.dynamic_style;
    o.glass_rgb_pad = uchar4(p.glass_rgb_hit.xyz, 0);
    o.glass_opacity = p.glass_opacity;
    out_res[gid] = o;
}

kernel void trace_dirt_opaque(
    primitive_acceleration_structure accel [[buffer(0)]],
    device const RayInput *rays [[buffer(1)]],
    device float *out_dist [[buffer(2)]],
    constant DispatchParams &dp [[buffer(3)]],
    constant SceneParams &sp [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= dp.ray_count) return;
    RayInput ri = rays[gid];
    ray r;
    r.origin = ri.org_maxdist.xyz;
    r.direction = ri.dir_meta.xyz;
    r.min_distance = 0.0f;
    r.max_distance = ri.org_maxdist.w;

    intersector<triangle_data> it;
    it.accept_any_intersection(false);
    auto res = it.intersect(r, accel);
    bool hit_solid = (res.type != intersection_type::none) && (res.geometry_id != sp.sky_geom_id);
    out_dist[gid] = hit_solid ? min(r.max_distance, res.distance) : r.max_distance;
}

kernel void trace_dirt_filtered(
    primitive_acceleration_structure accel [[buffer(0)]],
    intersection_function_table<triangle_data> ift [[buffer(1)]],
    device const RayInput *rays [[buffer(2)]],
    device float *out_dist [[buffer(3)]],
    constant DispatchParams &dp [[buffer(4)]],
    constant SceneParams &sp [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= dp.ray_count) return;
    RayInput ri = rays[gid];
    ray r;
    r.origin = ri.org_maxdist.xyz;
    r.direction = ri.dir_meta.xyz;
    r.min_distance = 0.0f;
    r.max_distance = ri.org_maxdist.w;

    FilterPayload p;
    p.self_model_idx = as_type<uint>(ri.dir_meta.w);
    p.shadowmask = dp.shadowmask;
    p.dynamic_style = 0;
    p.glass_rgb_hit = uchar4(0, 0, 0, 0);
    p.glass_opacity = 0.0f;

    intersector<triangle_data> it;
    it.accept_any_intersection(false);
    if (dp.force_non_opaque != 0u) {
        it.force_opacity(forced_opacity::non_opaque);
    }
    auto res = it.intersect(r, accel, ift, p);
    bool hit_solid = (res.type != intersection_type::none) && (res.geometry_id != sp.sky_geom_id);
    out_dist[gid] = hit_solid ? min(r.max_distance, res.distance) : r.max_distance;
}

kernel void trace_sky_opaque(
    primitive_acceleration_structure accel [[buffer(0)]],
    device const RayInput *rays [[buffer(1)]],
    device uint *out_sky_tex [[buffer(2)]],
    device const uint *sky_tex_ids [[buffer(3)]],
    constant DispatchParams &dp [[buffer(4)]],
    constant SceneParams &sp [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= dp.ray_count) return;
    RayInput ri = rays[gid];
    ray r;
    r.origin = ri.org_maxdist.xyz;
    r.direction = ri.dir_meta.xyz;
    r.min_distance = 0.0f;
    r.max_distance = ri.org_maxdist.w;

    intersector<triangle_data> it;
    it.accept_any_intersection(false);
    auto res = it.intersect(r, accel);
    if (res.type != intersection_type::none && res.geometry_id == sp.sky_geom_id) {
        out_sky_tex[gid] = sky_tex_ids[res.primitive_id];
    } else {
        out_sky_tex[gid] = SKY_MISS;
    }
}

kernel void trace_sky_filtered(
    primitive_acceleration_structure accel [[buffer(0)]],
    intersection_function_table<triangle_data> ift [[buffer(1)]],
    device const RayInput *rays [[buffer(2)]],
    device SkyFilteredOut *out_res [[buffer(3)]],
    device const uint *sky_tex_ids [[buffer(4)]],
    constant DispatchParams &dp [[buffer(5)]],
    constant SceneParams &sp [[buffer(6)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= dp.ray_count) return;
    RayInput ri = rays[gid];
    ray r;
    r.origin = ri.org_maxdist.xyz;
    r.direction = ri.dir_meta.xyz;
    r.min_distance = 0.0f;
    r.max_distance = ri.org_maxdist.w;

    FilterPayload p;
    p.self_model_idx = as_type<uint>(ri.dir_meta.w);
    p.shadowmask = dp.shadowmask;
    p.dynamic_style = 0;
    p.glass_rgb_hit = uchar4(0, 0, 0, 0);
    p.glass_opacity = 0.0f;

    intersector<triangle_data> it;
    it.accept_any_intersection(false);
    if (dp.force_non_opaque != 0u) {
        it.force_opacity(forced_opacity::non_opaque);
    }
    auto res = it.intersect(r, accel, ift, p);

    SkyFilteredOut o;
    if (res.type != intersection_type::none && res.geometry_id == sp.sky_geom_id) {
        o.sky_tex_id = sky_tex_ids[res.primitive_id];
    } else {
        o.sky_tex_id = SKY_MISS;
    }
    o.dynamic_style = p.dynamic_style;
    o.glass_rgb_hit = p.glass_rgb_hit;
    o.glass_opacity = p.glass_opacity;
    out_res[gid] = o;
}

// ============================================================================
// GPU-Native SIMD-Coherent In-Register VPL (Bounce / Surface Light) Kernels
// ============================================================================

struct GpuVpl {
    float4 norm_atten;   // xyz = surfnormal, w = scale_atten
    float4 col_maxdsq;   // xyz = color_intensity, w = point_max_dist_sq
    uint first_point;
    uint point_count;
    uint flags;          // bit 0 = omni, bit 1 = rescale
    uint _pad;
};

struct VplSample {
    float4 pos_meta;     // xyz = sample point, w = as_type<float>(meta)
    float4 norm_pad;     // xyz = sample normal
};

struct VplWarpTask {
    uint sample_base;
    uint vpl_ref_base;
    uint out_base;
    uint counts_packed;  // bits 0..7 = sample_count (1..32), bits 8..31 = vpl_ref_count
};

struct VplDispatchParams {
    uint task_count;
    float hotspot_clamp;
    float surflight_gate;
    float skydist;
};

constant float LIGHT_ANGLE_EPSILON = 0.01f;

kernel void trace_vpl_opaque(
    primitive_acceleration_structure accel [[buffer(0)]],
    device const GpuVpl *vpls [[buffer(1)]],
    device const float4 *vpl_points [[buffer(2)]],
    device const VplSample *samples [[buffer(3)]],
    device const uint *vpl_refs [[buffer(4)]],
    device const VplWarpTask *tasks [[buffer(5)]],
    device float4 *out_colors [[buffer(6)]],
    constant VplDispatchParams &vp [[buffer(7)]],
    uint gid [[thread_position_in_grid]])
{
    uint warp_id = gid >> 5;
    uint lane = gid & 31u;
    if (warp_id >= vp.task_count) return;

    VplWarpTask task = tasks[warp_id];
    uint sample_count = task.counts_packed & 0xFFu;
    if (lane >= sample_count) return;
    uint vpl_ref_count = task.counts_packed >> 8;

    VplSample samp = samples[task.sample_base + lane];
    float3 sp = samp.pos_meta.xyz;
    uint meta = as_type<uint>(samp.pos_meta.w);
    bool use_normal = (meta & 0x80000000u) != 0u;
    float3 sn = samp.norm_pad.xyz;

    float3 accum = float3(0.0f);
    bool any_hit = false;

    intersector<triangle_data> it;
    it.accept_any_intersection(true);

    for (uint vr = 0u; vr < vpl_ref_count; ++vr) {
        device const GpuVpl &vpl = vpls[vpl_refs[task.vpl_ref_base + vr]];
        float3 vnorm = vpl.norm_atten.xyz;
        float scale_atten = vpl.norm_atten.w;
        float3 col_int = vpl.col_maxdsq.xyz;
        float max_dsq = vpl.col_maxdsq.w;
        bool omni = (vpl.flags & 1u) != 0u;
        bool rescale = (vpl.flags & 2u) != 0u;
        uint p0 = vpl.first_point;
        uint p1 = p0 + vpl.point_count;

        for (uint pi = p0; pi < p1; ++pi) {
            float3 pos = vpl_points[pi].xyz;
            float3 dir = sp - pos;
            float raw_len_sq = dot(dir, dir);
            if (raw_len_sq >= max_dsq) continue;

            float inv_dist = rsqrt(max(raw_len_sq, 0.0001f));
            float dist = (raw_len_sq >= 0.0001f) ? (raw_len_sq * inv_dist) : 0.01f;
            dir *= inv_dist;

            float dp2_raw = use_normal ? -dot(dir, sn) : 1.0f;
            float dotProductFactor;
            if (!omni) {
                float dp1 = dot(vnorm, dir);
                if (dp1 < -LIGHT_ANGLE_EPSILON || dp2_raw < -LIGHT_ANGLE_EPSILON) continue;
                float dp2 = dp2_raw;
                if (rescale) {
                    dp1 = 0.5f + dp1 * 0.5f;
                    dp2 = 0.5f + dp2 * 0.5f;
                }
                dotProductFactor = dp1 * dp2;
            } else {
                dotProductFactor = dp2_raw * 0.5f;
            }
            if (dotProductFactor <= 0.0f) continue;

            float eval_dist = omni ? (dist + vp.skydist) : dist;
            float d_clamped = max(scale_atten * eval_dist, vp.hotspot_clamp);
            float inv_d2 = dotProductFactor / (d_clamped * d_clamped);
            float3 indirect = col_int * inv_d2;

            if (indirect.x <= vp.surflight_gate && indirect.y <= vp.surflight_gate && indirect.z <= vp.surflight_gate) {
                continue;
            }

            ray r;
            r.origin = pos;
            r.direction = dir;
            r.min_distance = 0.0f;
            r.max_distance = dist;

            auto res = it.intersect(r, accel);
            if (res.type == intersection_type::none) {
                accum += indirect;
                any_hit = true;
            }
        }
    }

    out_colors[task.out_base + lane] = float4(accum, any_hit ? 1.0f : 0.0f);
}

kernel void trace_vpl_filtered(
    primitive_acceleration_structure accel [[buffer(0)]],
    intersection_function_table<triangle_data> ift [[buffer(1)]],
    device const GpuVpl *vpls [[buffer(2)]],
    device const float4 *vpl_points [[buffer(3)]],
    device const VplSample *samples [[buffer(4)]],
    device const uint *vpl_refs [[buffer(5)]],
    device const VplWarpTask *tasks [[buffer(6)]],
    device float4 *out_colors [[buffer(7)]],
    constant VplDispatchParams &vp [[buffer(8)]],
    uint gid [[thread_position_in_grid]])
{
    uint warp_id = gid >> 5;
    uint lane = gid & 31u;
    if (warp_id >= vp.task_count) return;

    VplWarpTask task = tasks[warp_id];
    uint sample_count = task.counts_packed & 0xFFu;
    if (lane >= sample_count) return;
    uint vpl_ref_count = task.counts_packed >> 8;

    VplSample samp = samples[task.sample_base + lane];
    float3 sp = samp.pos_meta.xyz;
    uint meta = as_type<uint>(samp.pos_meta.w);
    bool use_normal = (meta & 0x80000000u) != 0u;
    uint self_mid = meta & 0x7FFFFFFFu;
    float3 sn = samp.norm_pad.xyz;

    float3 accum = float3(0.0f);
    bool any_hit = false;

    intersector<triangle_data> it;
    it.accept_any_intersection(true);

    for (uint vr = 0u; vr < vpl_ref_count; ++vr) {
        device const GpuVpl &vpl = vpls[vpl_refs[task.vpl_ref_base + vr]];
        float3 vnorm = vpl.norm_atten.xyz;
        float scale_atten = vpl.norm_atten.w;
        float3 col_int = vpl.col_maxdsq.xyz;
        float max_dsq = vpl.col_maxdsq.w;
        bool omni = (vpl.flags & 1u) != 0u;
        bool rescale = (vpl.flags & 2u) != 0u;
        uint p0 = vpl.first_point;
        uint p1 = p0 + vpl.point_count;

        for (uint pi = p0; pi < p1; ++pi) {
            float3 pos = vpl_points[pi].xyz;
            float3 dir = sp - pos;
            float raw_len_sq = dot(dir, dir);
            if (raw_len_sq >= max_dsq) continue;

            float inv_dist = rsqrt(max(raw_len_sq, 0.0001f));
            float dist = (raw_len_sq >= 0.0001f) ? (raw_len_sq * inv_dist) : 0.01f;
            dir *= inv_dist;

            float dp2_raw = use_normal ? -dot(dir, sn) : 1.0f;
            float dotProductFactor;
            if (!omni) {
                float dp1 = dot(vnorm, dir);
                if (dp1 < -LIGHT_ANGLE_EPSILON || dp2_raw < -LIGHT_ANGLE_EPSILON) continue;
                float dp2 = dp2_raw;
                if (rescale) {
                    dp1 = 0.5f + dp1 * 0.5f;
                    dp2 = 0.5f + dp2 * 0.5f;
                }
                dotProductFactor = dp1 * dp2;
            } else {
                dotProductFactor = dp2_raw * 0.5f;
            }
            if (dotProductFactor <= 0.0f) continue;

            float eval_dist = omni ? (dist + vp.skydist) : dist;
            float d_clamped = max(scale_atten * eval_dist, vp.hotspot_clamp);
            float inv_d2 = dotProductFactor / (d_clamped * d_clamped);
            float3 indirect = col_int * inv_d2;

            if (indirect.x <= vp.surflight_gate && indirect.y <= vp.surflight_gate && indirect.z <= vp.surflight_gate) {
                continue;
            }

            ray r;
            r.origin = pos;
            r.direction = dir;
            r.min_distance = 0.0f;
            r.max_distance = dist;

            FilterPayload p;
            p.self_model_idx = self_mid;
            p.shadowmask = 1;
            p.dynamic_style = 0;
            p.glass_rgb_hit = uchar4(0, 0, 0, 0);
            p.glass_opacity = 0.0f;

            auto res = it.intersect(r, accel, ift, p);
            if (res.type == intersection_type::none) {
                if (p.glass_rgb_hit.w != 0) {
                    float3 glasscol = float3(p.glass_rgb_hit.xyz) * (1.0f / 255.0f);
                    indirect = mix(indirect, indirect * glasscol, p.glass_opacity);
                }
                accum += indirect;
                any_hit = true;
            }
        }
    }

    out_colors[task.out_base + lane] = float4(accum, any_hit ? 1.0f : 0.0f);
}

// ============================================================================
// GPU-Native Dirt (Ambient Occlusion) Kernels
// ============================================================================

struct DirtSample {
    float4 pos_mid;  // xyz = point, w = as_type<float>(self_model_idx)
    float4 norm_pad; // xyz = normal
};

struct DirtNativeParams {
    uint sample_count;
    uint num_vecs;
    float dirtdepth;
    float inv_count_depth;
};

inline void make_dirt_basis(float3 n, thread float3 &up, thread float3 &rt)
{
    float3 an = fabs(n);
    int axis = (an.x >= an.y && an.x >= an.z) ? 0 : ((an.y >= an.z) ? 1 : 2);
    float3 vecA = (axis == 0) ? float3(0, 1, 0) : ((axis == 1) ? float3(0, 0, 1) : float3(1, 0, 0));
    float3 vecB = (axis == 0) ? float3(0, 0, 1) : ((axis == 1) ? float3(1, 0, 0) : float3(0, 1, 0));
    float3 tangent = cross(n, vecA);
    float3 bitangent = cross(n, vecB);
    if (dot(cross(tangent, bitangent), n) < 0.0f) {
        float3 tmp = tangent;
        tangent = bitangent;
        bitangent = tmp;
    }
    up = normalize(tangent);
    rt = normalize(bitangent);
}

kernel void trace_dirt_native_opaque(
    primitive_acceleration_structure accel [[buffer(0)]],
    device const DirtSample *samples [[buffer(1)]],
    device const float4 *dirt_vecs [[buffer(2)]],
    device float *out_occ [[buffer(3)]],
    constant DirtNativeParams &dp [[buffer(4)]],
    constant SceneParams &sp [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= dp.sample_count) return;
    DirtSample s = samples[gid];
    float3 orig = s.pos_mid.xyz;
    float3 n = s.norm_pad.xyz;
    float3 up, rt;
    make_dirt_basis(n, up, rt);

    intersector<triangle_data> it;
    it.accept_any_intersection(false);

    float sum = 0.0f;
    for (uint j = 0u; j < dp.num_vecs; ++j) {
        float3 dv = dirt_vecs[j].xyz;
        float3 dir = rt * dv.x + up * dv.y + n * dv.z;
        ray r;
        r.origin = orig;
        r.direction = dir;
        r.min_distance = 0.0f;
        r.max_distance = dp.dirtdepth;
        auto res = it.intersect(r, accel);
        bool hit_solid = (res.type != intersection_type::none) && (res.geometry_id != sp.sky_geom_id);
        sum += hit_solid ? min(dp.dirtdepth, res.distance) : dp.dirtdepth;
    }
    out_occ[gid] = 1.0f - (sum * dp.inv_count_depth);
}

kernel void trace_dirt_native_filtered(
    primitive_acceleration_structure accel [[buffer(0)]],
    intersection_function_table<triangle_data> ift [[buffer(1)]],
    device const DirtSample *samples [[buffer(2)]],
    device const float4 *dirt_vecs [[buffer(3)]],
    device float *out_occ [[buffer(4)]],
    constant DirtNativeParams &dp [[buffer(5)]],
    constant SceneParams &sp [[buffer(6)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= dp.sample_count) return;
    DirtSample s = samples[gid];
    float3 orig = s.pos_mid.xyz;
    uint self_mid = as_type<uint>(s.pos_mid.w);
    float3 n = s.norm_pad.xyz;
    float3 up, rt;
    make_dirt_basis(n, up, rt);

    intersector<triangle_data> it;
    it.accept_any_intersection(false);

    float sum = 0.0f;
    for (uint j = 0u; j < dp.num_vecs; ++j) {
        float3 dv = dirt_vecs[j].xyz;
        float3 dir = rt * dv.x + up * dv.y + n * dv.z;
        ray r;
        r.origin = orig;
        r.direction = dir;
        r.min_distance = 0.0f;
        r.max_distance = dp.dirtdepth;

        FilterPayload p;
        p.self_model_idx = self_mid;
        p.shadowmask = 1;
        p.dynamic_style = 0;
        p.glass_rgb_hit = uchar4(0, 0, 0, 0);
        p.glass_opacity = 0.0f;

        auto res = it.intersect(r, accel, ift, p);
        bool hit_solid = (res.type != intersection_type::none) && (res.geometry_id != sp.sky_geom_id);
        sum += hit_solid ? min(dp.dirtdepth, res.distance) : dp.dirtdepth;
    }
    out_occ[gid] = 1.0f - (sum * dp.inv_count_depth);
}

// ============================================================================
// GPU-Native Direct Lighting (Entity & Sky) + Directional LightGrid Kernels
// ============================================================================

struct GpuEntityLight {
    float4 org_val;      // xyz = origin, w = light_val
    float4 fall_att_ang; // x = falloff, y = scale_atten, z = anglescale, w = inv_spot_range
    float4 col_sfall;    // xyz = color_scaled, w = spotfalloff
    float4 spot_sfall2;  // xyz = spotvec, w = spotfalloff2
    float4 dirt_params;  // x = dirt_scale, y = dirt_gain, z = dirt_on_r, w = dirt_off_r
    uint formula;
    uint flags;
    int style;
    uint _pad;
};

struct GpuSun {
    float4 dir_light;    // xyz = incoming normalized dir, w = sunlight
    float4 col_ang;      // xyz = sun_color_scaled, w = anglescale
    uint expected_sky_tex_id;
    uint flags;
    int style;
    uint _pad;
};

struct DirectSample {
    float4 pos_meta;     // xyz = point, w = as_type<float>(meta)
    float4 norm_dirtdef; // xyz = normal, w = dirtscale_default
    float4 occ_pad;      // x = occlusion
};

struct DirectOut {
    float4 col_hit;      // xyz = color, w = hit_flag
    float4 dir_pad;      // xyz = normalcontrib
};

struct DynStyleRecord {
    uint task_idx;
    uint lane;
    int dynamic_style;
    uint _pad0;
    float4 col_pad;
    float4 dir_pad;
};

struct DirectDispatchParams {
    uint task_count;
    uint dyn_capacity;
    float gate;
    float max_sky_dist;
};

struct LgOut {
    float4 c[6];
    float4 undir_hit;
};

constant float LF_SCALE_F = 128.0f;

inline bool eval_entity_attenuation(
    device const GpuEntityLight &L,
    float3 sp,
    bool use_normal,
    float3 sn,
    bool twosided,
    bool nodirt,
    float dirtscale_default,
    float occlusion,
    float gate,
    thread float3 &out_dir,
    thread float &out_dist,
    thread float &out_add,
    thread float3 &out_color)
{
    float3 dir = L.org_val.xyz - sp;
    float dist_sq = dot(dir, dir);
    float dist;
    if (dist_sq < 0.01f) {
        dist = 0.1f;
        dir = float3(0.0f, 0.0f, 1.0f);
    } else {
        float inv_d = rsqrt(dist_sq);
        dist = dist_sq * inv_d;
        dir *= inv_d;
    }

    float angle = 1.0f;
    if (use_normal) {
        float a = dot(dir, sn);
        bool bleed = (L.flags & 2u) != 0u;
        if ((bleed || twosided) && a < 0.0f) {
            a = -a;
        }
        if (a < 0.0f) {
            return false;
        }
        float ascale = L.fall_att_ang.z;
        angle = (1.0f - ascale) + (ascale * a);
    }

    float spotscale = 1.0f;
    if ((L.flags & 1u) != 0u) {
        float sfall = dot(L.spot_sfall2.xyz, dir);
        if (sfall > L.col_sfall.w) {
            return false;
        }
        if (sfall > L.spot_sfall2.w) {
            spotscale = 1.0f - (sfall - L.spot_sfall2.w) * L.fall_att_ang.w;
        }
    }

    float light_val = L.org_val.w;
    float falloff = L.fall_att_ang.x;
    uint formula = L.formula;
    float base_val = 0.0f;

    if (formula == 3u || formula == 4u) {
        base_val = light_val;
    } else if (formula == 0u && falloff > 0.0f) {
        if (falloff > dist) {
            base_val = light_val * (1.0f - (dist / falloff));
        } else {
            return false;
        }
    } else {
        float value = L.fall_att_ang.y * dist;
        if (formula == 1u) {
            base_val = light_val / (value * (1.0f / LF_SCALE_F));
        } else if (formula == 5u) {
            value += LF_SCALE_F;
            base_val = light_val / ((value * value) * (1.0f / (LF_SCALE_F * LF_SCALE_F)));
        } else if (formula == 2u) {
            base_val = light_val / ((value * value) * (1.0f / (LF_SCALE_F * LF_SCALE_F)));
        } else if (formula == 0u) {
            base_val = (light_val > 0.0f) ? max(0.0f, light_val - value) : min(0.0f, light_val + value);
        } else if (formula == 6u) {
            float d = max(value, LF_SCALE_F);
            base_val = light_val / (d * d);
        }
    }

    float add = base_val * angle * spotscale;
    float3 col = L.col_sfall.xyz * add;

    if (use_normal && !nodirt) {
        if ((L.flags & 4u) != 0u) {
            col *= dirtscale_default;
        } else if ((L.flags & 8u) != 0u) {
            if (occlusion > 0.0f) {
                float dgain = L.dirt_params.y;
                float outDirt = (dgain == 1.0f) ? occlusion : pow(occlusion, dgain);
                outDirt = min(outDirt, 1.0f) * L.dirt_params.x;
                outDirt = min(outDirt, 1.0f);
                if ((L.flags & 16u) != 0u) {
                    float onR = L.dirt_params.z;
                    float offR = L.dirt_params.w;
                    if (dist < offR) {
                        outDirt = 0.0f;
                    } else if (dist < onR) {
                        float frac = (dist - offR) / max(onR - offR, 1e-6f);
                        outDirt *= frac;
                    }
                }
                col *= (1.0f - outDirt);
            }
        }
    }

    if (fabs((col.x + col.y + col.z) * (1.0f / 3.0f)) <= gate) {
        return false;
    }

    out_dir = dir;
    out_dist = dist;
    out_add = add;
    out_color = col;
    return true;
}

kernel void trace_entity_opaque(
    primitive_acceleration_structure accel [[buffer(0)]],
    device const GpuEntityLight *lights [[buffer(1)]],
    device const DirectSample *samples [[buffer(2)]],
    device const uint *light_refs [[buffer(3)]],
    device const VplWarpTask *tasks [[buffer(4)]],
    device DirectOut *out_direct [[buffer(5)]],
    constant DirectDispatchParams &dp [[buffer(6)]],
    uint gid [[thread_position_in_grid]])
{
    uint warp_id = gid >> 5;
    uint lane = gid & 31u;
    if (warp_id >= dp.task_count) return;

    VplWarpTask task = tasks[warp_id];
    uint sample_count = task.counts_packed & 0xFFu;
    if (lane >= sample_count) return;
    uint ref_count = task.counts_packed >> 8;

    DirectSample samp = samples[task.sample_base + lane];
    float3 sp = samp.pos_meta.xyz;
    uint meta = as_type<uint>(samp.pos_meta.w);
    bool twosided = (meta & 0x40000000u) != 0u;
    bool nodirt = (meta & 0x80000000u) != 0u;
    float3 sn = samp.norm_dirtdef.xyz;
    float dirtdef = samp.norm_dirtdef.w;
    float occ = samp.occ_pad.x;

    float3 accum_col = float3(0.0f);
    float3 accum_dir = float3(0.0f);
    bool any_hit = false;

    intersector<triangle_data> it;
    it.accept_any_intersection(true);

    for (uint lr = 0u; lr < ref_count; ++lr) {
        device const GpuEntityLight &L = lights[light_refs[task.vpl_ref_base + lr]];
        float3 dir, col;
        float dist, add;
        if (!eval_entity_attenuation(L, sp, true, sn, twosided, nodirt, dirtdef, occ, dp.gate, dir, dist, add, col)) {
            continue;
        }
        ray r;
        r.origin = sp;
        r.direction = dir;
        r.min_distance = 0.0f;
        r.max_distance = dist;
        auto res = it.intersect(r, accel);
        if (res.type == intersection_type::none) {
            accum_col += col;
            accum_dir += dir * add;
            any_hit = true;
        }
    }

    DirectOut o;
    o.col_hit = float4(accum_col, any_hit ? 1.0f : 0.0f);
    o.dir_pad = float4(accum_dir, 0.0f);
    out_direct[task.out_base + lane] = o;
}

kernel void trace_entity_filtered(
    primitive_acceleration_structure accel [[buffer(0)]],
    intersection_function_table<triangle_data> ift [[buffer(1)]],
    device const GpuEntityLight *lights [[buffer(2)]],
    device const DirectSample *samples [[buffer(3)]],
    device const uint *light_refs [[buffer(4)]],
    device const VplWarpTask *tasks [[buffer(5)]],
    device DirectOut *out_direct [[buffer(6)]],
    device DynStyleRecord *dyn_records [[buffer(7)]],
    device atomic_uint *dyn_count [[buffer(8)]],
    constant DirectDispatchParams &dp [[buffer(9)]],
    uint gid [[thread_position_in_grid]])
{
    uint warp_id = gid >> 5;
    uint lane = gid & 31u;
    if (warp_id >= dp.task_count) return;

    VplWarpTask task = tasks[warp_id];
    uint sample_count = task.counts_packed & 0xFFu;
    if (lane >= sample_count) return;
    uint ref_count = task.counts_packed >> 8;

    DirectSample samp = samples[task.sample_base + lane];
    float3 sp = samp.pos_meta.xyz;
    uint meta = as_type<uint>(samp.pos_meta.w);
    uint self_mid = meta & 0x3FFFFFFFu;
    bool twosided = (meta & 0x40000000u) != 0u;
    bool nodirt = (meta & 0x80000000u) != 0u;
    float3 sn = samp.norm_dirtdef.xyz;
    float dirtdef = samp.norm_dirtdef.w;
    float occ = samp.occ_pad.x;

    float3 accum_col = float3(0.0f);
    float3 accum_dir = float3(0.0f);
    bool any_hit = false;

    intersector<triangle_data> it;
    it.accept_any_intersection(true);

    for (uint lr = 0u; lr < ref_count; ++lr) {
        device const GpuEntityLight &L = lights[light_refs[task.vpl_ref_base + lr]];
        float3 dir, col;
        float dist, add;
        if (!eval_entity_attenuation(L, sp, true, sn, twosided, nodirt, dirtdef, occ, dp.gate, dir, dist, add, col)) {
            continue;
        }
        ray r;
        r.origin = sp;
        r.direction = dir;
        r.min_distance = 0.0f;
        r.max_distance = dist;

        FilterPayload p;
        p.self_model_idx = self_mid;
        p.shadowmask = 1;
        p.dynamic_style = 0;
        p.glass_rgb_hit = uchar4(0, 0, 0, 0);
        p.glass_opacity = 0.0f;

        auto res = it.intersect(r, accel, ift, p);
        if (res.type == intersection_type::none) {
            if (p.glass_rgb_hit.w != 0) {
                float3 glasscol = float3(p.glass_rgb_hit.xyz) * (1.0f / 255.0f);
                col = mix(col, col * glasscol, p.glass_opacity);
            }
            if (dp.dyn_capacity != 0u && ((L.flags & 32u) != 0u) && p.dynamic_style != 0) {
                uint idx = atomic_fetch_add_explicit(dyn_count, 1u, memory_order_relaxed);
                if (idx < dp.dyn_capacity) {
                    dyn_records[idx].task_idx = warp_id;
                    dyn_records[idx].lane = lane;
                    dyn_records[idx].dynamic_style = p.dynamic_style;
                    dyn_records[idx]._pad0 = 0u;
                    dyn_records[idx].col_pad = float4(col, 0.0f);
                    dyn_records[idx].dir_pad = float4(dir * add, 0.0f);
                }
            } else {
                accum_col += col;
                accum_dir += dir * add;
                any_hit = true;
            }
        }
    }

    DirectOut o;
    o.col_hit = float4(accum_col, any_hit ? 1.0f : 0.0f);
    o.dir_pad = float4(accum_dir, 0.0f);
    out_direct[task.out_base + lane] = o;
}

kernel void trace_sky_native_opaque(
    primitive_acceleration_structure accel [[buffer(0)]],
    device const GpuSun *suns [[buffer(1)]],
    device const DirectSample *samples [[buffer(2)]],
    device const uint *sun_refs [[buffer(3)]],
    device const VplWarpTask *tasks [[buffer(4)]],
    device DirectOut *out_direct [[buffer(5)]],
    device const uint *sky_tex_ids [[buffer(6)]],
    constant DirectDispatchParams &dp [[buffer(7)]],
    constant SceneParams &sp_scene [[buffer(8)]],
    uint gid [[thread_position_in_grid]])
{
    uint warp_id = gid >> 5;
    uint lane = gid & 31u;
    if (warp_id >= dp.task_count) return;

    VplWarpTask task = tasks[warp_id];
    uint sample_count = task.counts_packed & 0xFFu;
    if (lane >= sample_count) return;
    uint ref_count = task.counts_packed >> 8;

    DirectSample samp = samples[task.sample_base + lane];
    float3 sp = samp.pos_meta.xyz;
    uint meta = as_type<uint>(samp.pos_meta.w);
    bool twosided = (meta & 0x40000000u) != 0u;
    float3 sn = samp.norm_dirtdef.xyz;
    float dirtdef = samp.norm_dirtdef.w;

    float3 accum_col = float3(0.0f);
    float3 accum_dir = float3(0.0f);
    bool any_hit = false;

    intersector<triangle_data> it;
    it.accept_any_intersection(false);

    for (uint sr = 0u; sr < ref_count; ++sr) {
        device const GpuSun &sun = suns[sun_refs[task.vpl_ref_base + sr]];
        float3 incoming = sun.dir_light.xyz;
        float angle = dot(incoming, sn);
        if (twosided && angle < 0.0f) angle = -angle;
        angle = max(0.0f, angle);
        angle = (1.0f - sun.col_ang.w) + sun.col_ang.w * angle;
        float val = angle * sun.dir_light.w;
        if ((sun.flags & 1u) != 0u) val *= dirtdef;
        float3 col = sun.col_ang.xyz * val;
        if (fabs((col.x + col.y + col.z) * (1.0f / 3.0f)) <= dp.gate) continue;

        ray r;
        r.origin = sp;
        r.direction = incoming;
        r.min_distance = 0.0f;
        r.max_distance = dp.max_sky_dist;

        auto res = it.intersect(r, accel);
        if (res.type != intersection_type::none && res.geometry_id == sp_scene.sky_geom_id) {
            uint hit_tid = sky_tex_ids[res.primitive_id];
            if (sun.expected_sky_tex_id == 0xFFFFFFFEu || sun.expected_sky_tex_id == hit_tid) {
                accum_col += col;
                accum_dir += incoming * val;
                any_hit = true;
            }
        }
    }

    DirectOut o;
    o.col_hit = float4(accum_col, any_hit ? 1.0f : 0.0f);
    o.dir_pad = float4(accum_dir, 0.0f);
    out_direct[task.out_base + lane] = o;
}

kernel void trace_sky_native_filtered(
    primitive_acceleration_structure accel [[buffer(0)]],
    intersection_function_table<triangle_data> ift [[buffer(1)]],
    device const GpuSun *suns [[buffer(2)]],
    device const DirectSample *samples [[buffer(3)]],
    device const uint *sun_refs [[buffer(4)]],
    device const VplWarpTask *tasks [[buffer(5)]],
    device DirectOut *out_direct [[buffer(6)]],
    device DynStyleRecord *dyn_records [[buffer(7)]],
    device atomic_uint *dyn_count [[buffer(8)]],
    device const uint *sky_tex_ids [[buffer(9)]],
    constant DirectDispatchParams &dp [[buffer(10)]],
    constant SceneParams &sp_scene [[buffer(11)]],
    uint gid [[thread_position_in_grid]])
{
    uint warp_id = gid >> 5;
    uint lane = gid & 31u;
    if (warp_id >= dp.task_count) return;

    VplWarpTask task = tasks[warp_id];
    uint sample_count = task.counts_packed & 0xFFu;
    if (lane >= sample_count) return;
    uint ref_count = task.counts_packed >> 8;

    DirectSample samp = samples[task.sample_base + lane];
    float3 sp = samp.pos_meta.xyz;
    uint meta = as_type<uint>(samp.pos_meta.w);
    uint self_mid = meta & 0x3FFFFFFFu;
    bool twosided = (meta & 0x40000000u) != 0u;
    float3 sn = samp.norm_dirtdef.xyz;
    float dirtdef = samp.norm_dirtdef.w;

    float3 accum_col = float3(0.0f);
    float3 accum_dir = float3(0.0f);
    bool any_hit = false;

    intersector<triangle_data> it;
    it.accept_any_intersection(false);

    for (uint sr = 0u; sr < ref_count; ++sr) {
        device const GpuSun &sun = suns[sun_refs[task.vpl_ref_base + sr]];
        float3 incoming = sun.dir_light.xyz;
        float angle = dot(incoming, sn);
        if (twosided && angle < 0.0f) angle = -angle;
        angle = max(0.0f, angle);
        angle = (1.0f - sun.col_ang.w) + sun.col_ang.w * angle;
        float val = angle * sun.dir_light.w;
        if ((sun.flags & 1u) != 0u) val *= dirtdef;
        float3 col = sun.col_ang.xyz * val;
        if (fabs((col.x + col.y + col.z) * (1.0f / 3.0f)) <= dp.gate) continue;

        ray r;
        r.origin = sp;
        r.direction = incoming;
        r.min_distance = 0.0f;
        r.max_distance = dp.max_sky_dist;

        FilterPayload p;
        p.self_model_idx = self_mid;
        p.shadowmask = 1;
        p.dynamic_style = 0;
        p.glass_rgb_hit = uchar4(0, 0, 0, 0);
        p.glass_opacity = 0.0f;

        auto res = it.intersect(r, accel, ift, p);
        if (res.type != intersection_type::none && res.geometry_id == sp_scene.sky_geom_id) {
            uint hit_tid = sky_tex_ids[res.primitive_id];
            if (sun.expected_sky_tex_id == 0xFFFFFFFEu || sun.expected_sky_tex_id == hit_tid) {
                if (p.glass_rgb_hit.w != 0) {
                    float3 glasscol = float3(p.glass_rgb_hit.xyz) * (1.0f / 255.0f);
                    col = mix(col, col * glasscol, p.glass_opacity);
                }
                if (dp.dyn_capacity != 0u && ((sun.flags & 2u) != 0u) && p.dynamic_style != 0) {
                    uint idx = atomic_fetch_add_explicit(dyn_count, 1u, memory_order_relaxed);
                    if (idx < dp.dyn_capacity) {
                        dyn_records[idx].task_idx = warp_id;
                        dyn_records[idx].lane = lane;
                        dyn_records[idx].dynamic_style = p.dynamic_style;
                        dyn_records[idx]._pad0 = 0u;
                        dyn_records[idx].col_pad = float4(col, 0.0f);
                        dyn_records[idx].dir_pad = float4(incoming * val, 0.0f);
                    }
                } else {
                    accum_col += col;
                    accum_dir += incoming * val;
                    any_hit = true;
                }
            }
        }
    }

    DirectOut o;
    o.col_hit = float4(accum_col, any_hit ? 1.0f : 0.0f);
    o.dir_pad = float4(accum_dir, 0.0f);
    out_direct[task.out_base + lane] = o;
}

// Directional LightGrid 6-side accumulation helper (matches lightgrid_sample_t::add)
inline void lg_accum_add(thread float3 c[6], thread float3 &undir, float3 col, float3 dir, float anglescale)
{
    float mc = 0.0f;
    if (dir.x >= 0.0f) { float a = mix(1.0f,  dir.x, anglescale); c[0] += col * a; mc = max(mc, a); }
    if (dir.x <= 0.0f) { float a = mix(1.0f, -dir.x, anglescale); c[1] += col * a; mc = max(mc, a); }
    if (dir.y >= 0.0f) { float a = mix(1.0f,  dir.y, anglescale); c[2] += col * a; mc = max(mc, a); }
    if (dir.y <= 0.0f) { float a = mix(1.0f, -dir.y, anglescale); c[3] += col * a; mc = max(mc, a); }
    if (dir.z >= 0.0f) { float a = mix(1.0f,  dir.z, anglescale); c[4] += col * a; mc = max(mc, a); }
    if (dir.z <= 0.0f) { float a = mix(1.0f, -dir.z, anglescale); c[5] += col * a; mc = max(mc, a); }
    undir += col * mc;
}

inline void store_lg_out(device LgOut *out_lg, uint idx, thread const float3 c[6], float3 undir, bool any_hit)
{
    LgOut o;
    for (int i = 0; i < 6; ++i) o.c[i] = float4(c[i], 0.0f);
    o.undir_hit = float4(undir, any_hit ? 1.0f : 0.0f);
    out_lg[idx] = o;
}

kernel void trace_lg_entity_opaque(
    primitive_acceleration_structure accel [[buffer(0)]],
    device const GpuEntityLight *lights [[buffer(1)]],
    device const float4 *samples [[buffer(2)]],
    device const uint *light_refs [[buffer(3)]],
    device const VplWarpTask *tasks [[buffer(4)]],
    device LgOut *out_lg [[buffer(5)]],
    constant DirectDispatchParams &dp [[buffer(6)]],
    uint gid [[thread_position_in_grid]])
{
    uint warp_id = gid >> 5;
    uint lane = gid & 31u;
    if (warp_id >= dp.task_count) return;
    VplWarpTask task = tasks[warp_id];
    uint sample_count = task.counts_packed & 0xFFu;
    if (lane >= sample_count) return;
    uint ref_count = task.counts_packed >> 8;

    float3 sp = samples[task.sample_base + lane].xyz;
    float3 c[6] = {float3(0), float3(0), float3(0), float3(0), float3(0), float3(0)};
    float3 undir = float3(0.0f);
    bool any_hit = false;

    intersector<triangle_data> it;
    it.accept_any_intersection(true);

    for (uint lr = 0u; lr < ref_count; ++lr) {
        device const GpuEntityLight &L = lights[light_refs[task.vpl_ref_base + lr]];
        float3 dir, col;
        float dist, add;
        if (!eval_entity_attenuation(L, sp, false, float3(0), false, true, 1.0f, 0.0f, dp.gate, dir, dist, add, col)) {
            continue;
        }
        ray r;
        r.origin = sp;
        r.direction = dir;
        r.min_distance = 0.0f;
        r.max_distance = dist;
        if (it.intersect(r, accel).type == intersection_type::none) {
            lg_accum_add(c, undir, col, dir, L.fall_att_ang.z);
            any_hit = true;
        }
    }
    store_lg_out(out_lg, task.out_base + lane, c, undir, any_hit);
}

kernel void trace_lg_entity_filtered(
    primitive_acceleration_structure accel [[buffer(0)]],
    intersection_function_table<triangle_data> ift [[buffer(1)]],
    device const GpuEntityLight *lights [[buffer(2)]],
    device const float4 *samples [[buffer(3)]],
    device const uint *light_refs [[buffer(4)]],
    device const VplWarpTask *tasks [[buffer(5)]],
    device LgOut *out_lg [[buffer(6)]],
    constant DirectDispatchParams &dp [[buffer(7)]],
    uint gid [[thread_position_in_grid]])
{
    uint warp_id = gid >> 5;
    uint lane = gid & 31u;
    if (warp_id >= dp.task_count) return;
    VplWarpTask task = tasks[warp_id];
    uint sample_count = task.counts_packed & 0xFFu;
    if (lane >= sample_count) return;
    uint ref_count = task.counts_packed >> 8;

    float3 sp = samples[task.sample_base + lane].xyz;
    float3 c[6] = {float3(0), float3(0), float3(0), float3(0), float3(0), float3(0)};
    float3 undir = float3(0.0f);
    bool any_hit = false;

    intersector<triangle_data> it;
    it.accept_any_intersection(true);

    for (uint lr = 0u; lr < ref_count; ++lr) {
        device const GpuEntityLight &L = lights[light_refs[task.vpl_ref_base + lr]];
        float3 dir, col;
        float dist, add;
        if (!eval_entity_attenuation(L, sp, false, float3(0), false, true, 1.0f, 0.0f, dp.gate, dir, dist, add, col)) {
            continue;
        }
        ray r;
        r.origin = sp;
        r.direction = dir;
        r.min_distance = 0.0f;
        r.max_distance = dist;

        FilterPayload p;
        p.self_model_idx = MODEL_NONE;
        p.shadowmask = 1;
        p.dynamic_style = 0;
        p.glass_rgb_hit = uchar4(0, 0, 0, 0);
        p.glass_opacity = 0.0f;

        if (it.intersect(r, accel, ift, p).type == intersection_type::none) {
            if (p.glass_rgb_hit.w != 0) {
                float3 glasscol = float3(p.glass_rgb_hit.xyz) * (1.0f / 255.0f);
                col = mix(col, col * glasscol, p.glass_opacity);
            }
            lg_accum_add(c, undir, col, dir, L.fall_att_ang.z);
            any_hit = true;
        }
    }
    store_lg_out(out_lg, task.out_base + lane, c, undir, any_hit);
}

kernel void trace_lg_sky_opaque(
    primitive_acceleration_structure accel [[buffer(0)]],
    device const GpuSun *suns [[buffer(1)]],
    device const float4 *samples [[buffer(2)]],
    device const uint *sun_refs [[buffer(3)]],
    device const VplWarpTask *tasks [[buffer(4)]],
    device LgOut *out_lg [[buffer(5)]],
    device const uint *sky_tex_ids [[buffer(6)]],
    constant DirectDispatchParams &dp [[buffer(7)]],
    constant SceneParams &sp_scene [[buffer(8)]],
    uint gid [[thread_position_in_grid]])
{
    uint warp_id = gid >> 5;
    uint lane = gid & 31u;
    if (warp_id >= dp.task_count) return;
    VplWarpTask task = tasks[warp_id];
    uint sample_count = task.counts_packed & 0xFFu;
    if (lane >= sample_count) return;
    uint ref_count = task.counts_packed >> 8;

    float3 sp = samples[task.sample_base + lane].xyz;
    float3 c[6] = {float3(0), float3(0), float3(0), float3(0), float3(0), float3(0)};
    float3 undir = float3(0.0f);
    bool any_hit = false;

    intersector<triangle_data> it;
    it.accept_any_intersection(false);

    for (uint sr = 0u; sr < ref_count; ++sr) {
        device const GpuSun &sun = suns[sun_refs[task.vpl_ref_base + sr]];
        float3 incoming = sun.dir_light.xyz;
        float3 col = sun.col_ang.xyz * sun.dir_light.w;
        if (fabs((col.x + col.y + col.z) * (1.0f / 3.0f)) <= dp.gate) continue;

        ray r;
        r.origin = sp;
        r.direction = incoming;
        r.min_distance = 0.0f;
        r.max_distance = dp.max_sky_dist;

        auto res = it.intersect(r, accel);
        if (res.type != intersection_type::none && res.geometry_id == sp_scene.sky_geom_id) {
            uint hit_tid = sky_tex_ids[res.primitive_id];
            if (sun.expected_sky_tex_id == 0xFFFFFFFEu || sun.expected_sky_tex_id == hit_tid) {
                lg_accum_add(c, undir, col, incoming, sun.col_ang.w);
                any_hit = true;
            }
        }
    }
    store_lg_out(out_lg, task.out_base + lane, c, undir, any_hit);
}

kernel void trace_lg_sky_filtered(
    primitive_acceleration_structure accel [[buffer(0)]],
    intersection_function_table<triangle_data> ift [[buffer(1)]],
    device const GpuSun *suns [[buffer(2)]],
    device const float4 *samples [[buffer(3)]],
    device const uint *sun_refs [[buffer(4)]],
    device const VplWarpTask *tasks [[buffer(5)]],
    device LgOut *out_lg [[buffer(6)]],
    device const uint *sky_tex_ids [[buffer(7)]],
    constant DirectDispatchParams &dp [[buffer(8)]],
    constant SceneParams &sp_scene [[buffer(9)]],
    uint gid [[thread_position_in_grid]])
{
    uint warp_id = gid >> 5;
    uint lane = gid & 31u;
    if (warp_id >= dp.task_count) return;
    VplWarpTask task = tasks[warp_id];
    uint sample_count = task.counts_packed & 0xFFu;
    if (lane >= sample_count) return;
    uint ref_count = task.counts_packed >> 8;

    float3 sp = samples[task.sample_base + lane].xyz;
    float3 c[6] = {float3(0), float3(0), float3(0), float3(0), float3(0), float3(0)};
    float3 undir = float3(0.0f);
    bool any_hit = false;

    intersector<triangle_data> it;
    it.accept_any_intersection(false);

    for (uint sr = 0u; sr < ref_count; ++sr) {
        device const GpuSun &sun = suns[sun_refs[task.vpl_ref_base + sr]];
        float3 incoming = sun.dir_light.xyz;
        float3 col = sun.col_ang.xyz * sun.dir_light.w;
        if (fabs((col.x + col.y + col.z) * (1.0f / 3.0f)) <= dp.gate) continue;

        ray r;
        r.origin = sp;
        r.direction = incoming;
        r.min_distance = 0.0f;
        r.max_distance = dp.max_sky_dist;

        FilterPayload p;
        p.self_model_idx = MODEL_NONE;
        p.shadowmask = 1;
        p.dynamic_style = 0;
        p.glass_rgb_hit = uchar4(0, 0, 0, 0);
        p.glass_opacity = 0.0f;

        auto res = it.intersect(r, accel, ift, p);
        if (res.type != intersection_type::none && res.geometry_id == sp_scene.sky_geom_id) {
            uint hit_tid = sky_tex_ids[res.primitive_id];
            if (sun.expected_sky_tex_id == 0xFFFFFFFEu || sun.expected_sky_tex_id == hit_tid) {
                if (p.glass_rgb_hit.w != 0) {
                    float3 glasscol = float3(p.glass_rgb_hit.xyz) * (1.0f / 255.0f);
                    col = mix(col, col * glasscol, p.glass_opacity);
                }
                lg_accum_add(c, undir, col, incoming, sun.col_ang.w);
                any_hit = true;
            }
        }
    }
    store_lg_out(out_lg, task.out_base + lane, c, undir, any_hit);
}

kernel void trace_lg_vpl_opaque(
    primitive_acceleration_structure accel [[buffer(0)]],
    device const GpuVpl *vpls [[buffer(1)]],
    device const float4 *vpl_points [[buffer(2)]],
    device const float4 *samples [[buffer(3)]],
    device const uint *vpl_refs [[buffer(4)]],
    device const VplWarpTask *tasks [[buffer(5)]],
    device LgOut *out_lg [[buffer(6)]],
    constant VplDispatchParams &vp [[buffer(7)]],
    uint gid [[thread_position_in_grid]])
{
    uint warp_id = gid >> 5;
    uint lane = gid & 31u;
    if (warp_id >= vp.task_count) return;
    VplWarpTask task = tasks[warp_id];
    uint sample_count = task.counts_packed & 0xFFu;
    if (lane >= sample_count) return;
    uint vpl_ref_count = task.counts_packed >> 8;

    float3 sp = samples[task.sample_base + lane].xyz;
    float3 c[6] = {float3(0), float3(0), float3(0), float3(0), float3(0), float3(0)};
    float3 undir = float3(0.0f);
    bool any_hit = false;

    intersector<triangle_data> it;
    it.accept_any_intersection(true);

    for (uint vr = 0u; vr < vpl_ref_count; ++vr) {
        device const GpuVpl &vpl = vpls[vpl_refs[task.vpl_ref_base + vr]];
        float3 vnorm = vpl.norm_atten.xyz;
        float scale_atten = vpl.norm_atten.w;
        float3 col_int = vpl.col_maxdsq.xyz;
        float max_dsq = vpl.col_maxdsq.w;
        bool omni = (vpl.flags & 1u) != 0u;
        bool rescale = (vpl.flags & 2u) != 0u;
        uint p0 = vpl.first_point;
        uint p1 = p0 + vpl.point_count;

        for (uint pi = p0; pi < p1; ++pi) {
            float3 pos = vpl_points[pi].xyz;
            float3 dir = sp - pos;
            float raw_len_sq = dot(dir, dir);
            if (raw_len_sq >= max_dsq) continue;

            float inv_dist = rsqrt(max(raw_len_sq, 0.0001f));
            float dist = (raw_len_sq >= 0.0001f) ? (raw_len_sq * inv_dist) : 0.01f;
            dir *= inv_dist;

            float dotProductFactor;
            if (!omni) {
                float dp1 = dot(vnorm, dir);
                if (dp1 < -LIGHT_ANGLE_EPSILON) continue;
                dotProductFactor = rescale ? (0.5f + dp1 * 0.5f) : dp1;
            } else {
                dotProductFactor = 0.5f;
            }
            if (dotProductFactor <= 0.0f) continue;

            float eval_dist = omni ? (dist + vp.skydist) : dist;
            float d_clamped = max(scale_atten * eval_dist, vp.hotspot_clamp);
            float3 indirect = col_int * (dotProductFactor / (d_clamped * d_clamped));
            if (indirect.x <= vp.surflight_gate && indirect.y <= vp.surflight_gate && indirect.z <= vp.surflight_gate) {
                continue;
            }

            ray r;
            r.origin = pos;
            r.direction = dir;
            r.min_distance = 0.0f;
            r.max_distance = dist;
            if (it.intersect(r, accel).type == intersection_type::none) {
                lg_accum_add(c, undir, indirect, -dir, 1.0f);
                any_hit = true;
            }
        }
    }
    store_lg_out(out_lg, task.out_base + lane, c, undir, any_hit);
}

kernel void trace_lg_vpl_filtered(
    primitive_acceleration_structure accel [[buffer(0)]],
    intersection_function_table<triangle_data> ift [[buffer(1)]],
    device const GpuVpl *vpls [[buffer(2)]],
    device const float4 *vpl_points [[buffer(3)]],
    device const float4 *samples [[buffer(4)]],
    device const uint *vpl_refs [[buffer(5)]],
    device const VplWarpTask *tasks [[buffer(6)]],
    device LgOut *out_lg [[buffer(7)]],
    constant VplDispatchParams &vp [[buffer(8)]],
    uint gid [[thread_position_in_grid]])
{
    uint warp_id = gid >> 5;
    uint lane = gid & 31u;
    if (warp_id >= vp.task_count) return;
    VplWarpTask task = tasks[warp_id];
    uint sample_count = task.counts_packed & 0xFFu;
    if (lane >= sample_count) return;
    uint vpl_ref_count = task.counts_packed >> 8;

    float3 sp = samples[task.sample_base + lane].xyz;
    float3 c[6] = {float3(0), float3(0), float3(0), float3(0), float3(0), float3(0)};
    float3 undir = float3(0.0f);
    bool any_hit = false;

    intersector<triangle_data> it;
    it.accept_any_intersection(true);

    for (uint vr = 0u; vr < vpl_ref_count; ++vr) {
        device const GpuVpl &vpl = vpls[vpl_refs[task.vpl_ref_base + vr]];
        float3 vnorm = vpl.norm_atten.xyz;
        float scale_atten = vpl.norm_atten.w;
        float3 col_int = vpl.col_maxdsq.xyz;
        float max_dsq = vpl.col_maxdsq.w;
        bool omni = (vpl.flags & 1u) != 0u;
        bool rescale = (vpl.flags & 2u) != 0u;
        uint p0 = vpl.first_point;
        uint p1 = p0 + vpl.point_count;

        for (uint pi = p0; pi < p1; ++pi) {
            float3 pos = vpl_points[pi].xyz;
            float3 dir = sp - pos;
            float raw_len_sq = dot(dir, dir);
            if (raw_len_sq >= max_dsq) continue;

            float inv_dist = rsqrt(max(raw_len_sq, 0.0001f));
            float dist = (raw_len_sq >= 0.0001f) ? (raw_len_sq * inv_dist) : 0.01f;
            dir *= inv_dist;

            float dotProductFactor;
            if (!omni) {
                float dp1 = dot(vnorm, dir);
                if (dp1 < -LIGHT_ANGLE_EPSILON) continue;
                dotProductFactor = rescale ? (0.5f + dp1 * 0.5f) : dp1;
            } else {
                dotProductFactor = 0.5f;
            }
            if (dotProductFactor <= 0.0f) continue;

            float eval_dist = omni ? (dist + vp.skydist) : dist;
            float d_clamped = max(scale_atten * eval_dist, vp.hotspot_clamp);
            float3 indirect = col_int * (dotProductFactor / (d_clamped * d_clamped));
            if (indirect.x <= vp.surflight_gate && indirect.y <= vp.surflight_gate && indirect.z <= vp.surflight_gate) {
                continue;
            }

            ray r;
            r.origin = pos;
            r.direction = dir;
            r.min_distance = 0.0f;
            r.max_distance = dist;

            FilterPayload p;
            p.self_model_idx = MODEL_NONE;
            p.shadowmask = 1;
            p.dynamic_style = 0;
            p.glass_rgb_hit = uchar4(0, 0, 0, 0);
            p.glass_opacity = 0.0f;

            if (it.intersect(r, accel, ift, p).type == intersection_type::none) {
                if (p.glass_rgb_hit.w != 0) {
                    float3 glasscol = float3(p.glass_rgb_hit.xyz) * (1.0f / 255.0f);
                    indirect = mix(indirect, indirect * glasscol, p.glass_opacity);
                }
                lg_accum_add(c, undir, indirect, -dir, 1.0f);
                any_hit = true;
            }
        }
    }
    store_lg_out(out_lg, task.out_base + lane, c, undir, any_hit);
}
)";

struct MetalSlotState
{
    id<MTLBuffer> rayBuf = nil;
    id<MTLBuffer> resBuf = nil;
    size_t rayCapacity = 0;
    size_t resBytesCapacity = 0;
    id<MTLCommandBuffer> inFlight = nil;
};

struct MetalVplSlotState
{
    id<MTLBuffer> sampleBuf = nil;
    id<MTLBuffer> vplRefBuf = nil;
    id<MTLBuffer> taskBuf = nil;
    id<MTLBuffer> outBuf = nil;
    size_t sampleCap = 0;
    size_t vplRefCap = 0;
    size_t taskCap = 0;
    size_t outCap = 0;
    id<MTLCommandBuffer> inFlight = nil;
};

struct MetalDirtSlotState
{
    id<MTLBuffer> sampleBuf = nil;
    id<MTLBuffer> outBuf = nil;
    size_t sampleCap = 0;
    size_t outCap = 0;
    id<MTLCommandBuffer> inFlight = nil;
};

struct MetalDirectSlotState
{
    id<MTLBuffer> sampleBuf = nil;
    id<MTLBuffer> refBuf = nil;
    id<MTLBuffer> taskBuf = nil;
    id<MTLBuffer> outBuf = nil;
    id<MTLBuffer> dynRecBuf = nil;
    id<MTLBuffer> dynCountBuf = nil;
    size_t sampleCap = 0;
    size_t refCap = 0;
    size_t taskCap = 0;
    size_t outCap = 0;
    uint32_t dynCap = 0;
    id<MTLCommandBuffer> inFlight = nil;
};

struct MetalLgSlotState
{
    id<MTLBuffer> sampleBuf = nil;
    id<MTLBuffer> refBuf = nil;
    id<MTLBuffer> taskBuf = nil;
    id<MTLBuffer> outBuf = nil;
    size_t sampleCap = 0;
    size_t refCap = 0;
    size_t taskCap = 0;
    size_t outCap = 0;
    id<MTLCommandBuffer> inFlight = nil;
};

struct MetalContext
{
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> library = nil;

    id<MTLFunction> fnAcceptAll = nil;
    id<MTLFunction> fnSolidChan = nil;
    id<MTLFunction> fnFilterTri = nil;

    id<MTLComputePipelineState> psoOccOpaque = nil;
    id<MTLComputePipelineState> psoOccFiltered = nil;
    id<MTLComputePipelineState> psoDirtOpaque = nil;
    id<MTLComputePipelineState> psoDirtFiltered = nil;
    id<MTLComputePipelineState> psoSkyOpaque = nil;
    id<MTLComputePipelineState> psoSkyFiltered = nil;
    id<MTLComputePipelineState> psoVplOpaque = nil;
    id<MTLComputePipelineState> psoVplFiltered = nil;

    // Lazy-initialized native compute pipelines
    id<MTLComputePipelineState> psoDirtNativeOpaque = nil;
    id<MTLComputePipelineState> psoDirtNativeFiltered = nil;
    id<MTLComputePipelineState> psoEntityOpaque = nil;
    id<MTLComputePipelineState> psoEntityFiltered = nil;
    id<MTLComputePipelineState> psoSkyNativeOpaque = nil;
    id<MTLComputePipelineState> psoSkyNativeFiltered = nil;
    id<MTLComputePipelineState> psoLgEntityOpaque = nil;
    id<MTLComputePipelineState> psoLgEntityFiltered = nil;
    id<MTLComputePipelineState> psoLgSkyOpaque = nil;
    id<MTLComputePipelineState> psoLgSkyFiltered = nil;
    id<MTLComputePipelineState> psoLgVplOpaque = nil;
    id<MTLComputePipelineState> psoLgVplFiltered = nil;

    id<MTLIntersectionFunctionTable> iftOccFiltered = nil;
    id<MTLIntersectionFunctionTable> iftDirtFiltered = nil;
    id<MTLIntersectionFunctionTable> iftSkyFiltered = nil;
    id<MTLIntersectionFunctionTable> iftVplFiltered = nil;
    id<MTLIntersectionFunctionTable> iftDirtNativeFiltered = nil;
    id<MTLIntersectionFunctionTable> iftEntityFiltered = nil;
    id<MTLIntersectionFunctionTable> iftSkyNativeFiltered = nil;
    id<MTLIntersectionFunctionTable> iftLgEntityFiltered = nil;
    id<MTLIntersectionFunctionTable> iftLgSkyFiltered = nil;
    id<MTLIntersectionFunctionTable> iftLgVplFiltered = nil;

    id<MTLAccelerationStructure> accel = nil;
    // Keep vertex/index buffers alive for AS lifetime if needed
    std::vector<id<MTLBuffer>> geomBuffers;

    id<MTLBuffer> skyTexIdsBuf = nil;
    id<MTLBuffer> solidChannelMasksBuf = nil;
    id<MTLBuffer> filterTrisBuf = nil;
    id<MTLBuffer> filterTexPixelsBuf = nil;
    id<MTLBuffer> modelSwitchStylesBuf = nil;
    id<MTLBuffer> sceneParamsBuf = nil;

    id<MTLBuffer> vplBuf = nil;
    id<MTLBuffer> vplPointsBuf = nil;
    id<MTLBuffer> dirtVecsBuf = nil;
    id<MTLBuffer> entityLightsBuf = nil;
    id<MTLBuffer> sunsBuf = nil;

    gpu_scene_params_t sceneParams{};
    bool hasFilterGeom = false;
    bool hasSwitchableShadows = false;
    bool initialized = false;

    std::unordered_map<const img::texture *, uint32_t> skyTexMap;
    MetalSlotState slots[2];
    MetalVplSlotState vplSlots[2];
    MetalDirtSlotState dirtSlots[2];
    MetalDirectSlotState directSlots[2];
    MetalLgSlotState lgSlots[2];
};

static MetalContext g_metal;

static float FaceAlphaForMetal(const mbsp_t *bsp, const modelinfo_t *modelinfo, const mface_t *face)
{
    const surfflags_t &extended_flags = extended_texinfo_flags[face->texinfo];
    const int surf_flags = Face_ContentsOrSurfaceFlags(bsp, face);
    const bool is_q2 = bsp->loadversion->game->id == GAME_QUAKE_II;

    if (extended_flags.light_alpha) {
        return *extended_flags.light_alpha;
    }
    if (modelinfo->alpha.is_changed()) {
        return modelinfo->alpha.value();
    }
    if (is_q2) {
        if (surf_flags & Q2_SURF_TRANS33)
            return 0.33f;
        if (surf_flags & Q2_SURF_TRANS66)
            return 0.66f;
    }
    return 1.0f;
}

static size_t ResultStrideForKind(metal_batch_kind_t kind)
{
    switch (kind) {
        case metal_batch_kind_t::OCCLUSION_OPAQUE: return sizeof(uint8_t);
        case metal_batch_kind_t::OCCLUSION_FILTERED: return sizeof(metal_occ_filtered_out_t);
        case metal_batch_kind_t::DIRT: return sizeof(float);
        case metal_batch_kind_t::SKY_OPAQUE: return sizeof(uint32_t);
        case metal_batch_kind_t::SKY_FILTERED: return sizeof(metal_sky_filtered_out_t);
    }
    return 16;
}

static id<MTLIntersectionFunctionTable> BuildIFT(
    id<MTLComputePipelineState> pso, id<MTLFunction> acceptFn, id<MTLFunction> solidFn, id<MTLFunction> filterFn)
{
    MTLIntersectionFunctionTableDescriptor *iftd = [[MTLIntersectionFunctionTableDescriptor alloc] init];
    iftd.functionCount = 4;
    id<MTLIntersectionFunctionTable> ift = [pso newIntersectionFunctionTableWithDescriptor:iftd];
    [ift setFunction:[pso functionHandleWithFunction:acceptFn] atIndex:0];
    [ift setFunction:[pso functionHandleWithFunction:solidFn] atIndex:1];
    [ift setFunction:[pso functionHandleWithFunction:filterFn] atIndex:2];
    [ift setFunction:[pso functionHandleWithFunction:acceptFn] atIndex:3];

    if (g_metal.filterTrisBuf)
        [ift setBuffer:g_metal.filterTrisBuf offset:0 atIndex:0];
    if (g_metal.filterTexPixelsBuf)
        [ift setBuffer:g_metal.filterTexPixelsBuf offset:0 atIndex:1];
    if (g_metal.modelSwitchStylesBuf)
        [ift setBuffer:g_metal.modelSwitchStylesBuf offset:0 atIndex:2];
    if (g_metal.solidChannelMasksBuf)
        [ift setBuffer:g_metal.solidChannelMasksBuf offset:0 atIndex:3];
    if (g_metal.sceneParamsBuf)
        [ift setBuffer:g_metal.sceneParamsBuf offset:0 atIndex:4];
    return ift;
}

static id<MTLComputePipelineState> BuildLinkedPSO(
    id<MTLDevice> dev, id<MTLFunction> kernFn, NSArray<id<MTLFunction>> *linkedFns)
{
    MTLComputePipelineDescriptor *cpd = [[MTLComputePipelineDescriptor alloc] init];
    cpd.computeFunction = kernFn;
    if (linkedFns && linkedFns.count > 0) {
        MTLLinkedFunctions *lf = [[MTLLinkedFunctions alloc] init];
        lf.functions = linkedFns;
        cpd.linkedFunctions = lf;
    }
    NSError *err = nil;
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithDescriptor:cpd
                                                                         options:0
                                                                      reflection:nil
                                                                           error:&err];
    if (!pso) {
        logging::print("Metal_TraceInit: pipeline error for {}: {}\n", kernFn.name.UTF8String,
            err ? err.localizedDescription.UTF8String : "unknown");
    }
    return pso;
}

static id<MTLComputePipelineState> EnsureLazyPSO(
    __strong id<MTLComputePipelineState> &pso, __strong id<MTLIntersectionFunctionTable> *iftOut,
    NSString *fnName, bool filtered)
{
    if (pso) {
        return pso;
    }
    id<MTLFunction> kernFn = [g_metal.library newFunctionWithName:fnName];
    NSArray<id<MTLFunction>> *linked =
        filtered ? @[g_metal.fnAcceptAll, g_metal.fnSolidChan, g_metal.fnFilterTri] : nil;
    pso = BuildLinkedPSO(g_metal.device, kernFn, linked);
    if (pso && filtered && iftOut) {
        *iftOut = BuildIFT(pso, g_metal.fnAcceptAll, g_metal.fnSolidChan, g_metal.fnFilterTri);
    }
    return pso;
}

static void DeclareFilterResources(id<MTLComputeCommandEncoder> enc)
{
    [enc useResource:g_metal.filterTrisBuf usage:MTLResourceUsageRead];
    [enc useResource:g_metal.filterTexPixelsBuf usage:MTLResourceUsageRead];
    [enc useResource:g_metal.modelSwitchStylesBuf usage:MTLResourceUsageRead];
    [enc useResource:g_metal.solidChannelMasksBuf usage:MTLResourceUsageRead];
    [enc useResource:g_metal.sceneParamsBuf usage:MTLResourceUsageRead];
}

} // namespace

bool Metal_IsAvailable()
{
    return g_metal.initialized;
}

bool Metal_HasFilterGeom()
{
    return g_metal.hasFilterGeom;
}

uint32_t Metal_SkyTextureId(const img::texture *tex)
{
    if (tex == nullptr) {
        return METAL_SKY_TEX_ANY;
    }
    auto it = g_metal.skyTexMap.find(tex);
    if (it == g_metal.skyTexMap.end()) {
        return METAL_SKY_TEX_NOT_FOUND;
    }
    return it->second;
}

void ResetMetal()
{
    @autoreleasepool {
        for (int i = 0; i < 2; ++i) {
            if (g_metal.slots[i].inFlight) {
                [g_metal.slots[i].inFlight waitUntilCompleted];
                g_metal.slots[i].inFlight = nil;
            }
            g_metal.slots[i].rayBuf = nil;
            g_metal.slots[i].resBuf = nil;
            g_metal.slots[i].rayCapacity = 0;
            g_metal.slots[i].resBytesCapacity = 0;

            if (g_metal.vplSlots[i].inFlight) {
                [g_metal.vplSlots[i].inFlight waitUntilCompleted];
                g_metal.vplSlots[i].inFlight = nil;
            }
            g_metal.vplSlots[i].sampleBuf = nil;
            g_metal.vplSlots[i].vplRefBuf = nil;
            g_metal.vplSlots[i].taskBuf = nil;
            g_metal.vplSlots[i].outBuf = nil;
            g_metal.vplSlots[i].sampleCap = 0;
            g_metal.vplSlots[i].vplRefCap = 0;
            g_metal.vplSlots[i].taskCap = 0;
            g_metal.vplSlots[i].outCap = 0;

            if (g_metal.dirtSlots[i].inFlight) {
                [g_metal.dirtSlots[i].inFlight waitUntilCompleted];
                g_metal.dirtSlots[i].inFlight = nil;
            }
            g_metal.dirtSlots[i].sampleBuf = nil;
            g_metal.dirtSlots[i].outBuf = nil;
            g_metal.dirtSlots[i].sampleCap = 0;
            g_metal.dirtSlots[i].outCap = 0;

            if (g_metal.directSlots[i].inFlight) {
                [g_metal.directSlots[i].inFlight waitUntilCompleted];
                g_metal.directSlots[i].inFlight = nil;
            }
            g_metal.directSlots[i].sampleBuf = nil;
            g_metal.directSlots[i].refBuf = nil;
            g_metal.directSlots[i].taskBuf = nil;
            g_metal.directSlots[i].outBuf = nil;
            g_metal.directSlots[i].dynRecBuf = nil;
            g_metal.directSlots[i].dynCountBuf = nil;
            g_metal.directSlots[i].sampleCap = 0;
            g_metal.directSlots[i].refCap = 0;
            g_metal.directSlots[i].taskCap = 0;
            g_metal.directSlots[i].outCap = 0;
            g_metal.directSlots[i].dynCap = 0;

            if (g_metal.lgSlots[i].inFlight) {
                [g_metal.lgSlots[i].inFlight waitUntilCompleted];
                g_metal.lgSlots[i].inFlight = nil;
            }
            g_metal.lgSlots[i].sampleBuf = nil;
            g_metal.lgSlots[i].refBuf = nil;
            g_metal.lgSlots[i].taskBuf = nil;
            g_metal.lgSlots[i].outBuf = nil;
            g_metal.lgSlots[i].sampleCap = 0;
            g_metal.lgSlots[i].refCap = 0;
            g_metal.lgSlots[i].taskCap = 0;
            g_metal.lgSlots[i].outCap = 0;
        }
        g_metal.iftOccFiltered = nil;
        g_metal.iftDirtFiltered = nil;
        g_metal.iftSkyFiltered = nil;
        g_metal.iftVplFiltered = nil;
        g_metal.iftDirtNativeFiltered = nil;
        g_metal.iftEntityFiltered = nil;
        g_metal.iftSkyNativeFiltered = nil;
        g_metal.iftLgEntityFiltered = nil;
        g_metal.iftLgSkyFiltered = nil;
        g_metal.iftLgVplFiltered = nil;
        g_metal.psoOccOpaque = nil;
        g_metal.psoOccFiltered = nil;
        g_metal.psoDirtOpaque = nil;
        g_metal.psoDirtFiltered = nil;
        g_metal.psoSkyOpaque = nil;
        g_metal.psoSkyFiltered = nil;
        g_metal.psoVplOpaque = nil;
        g_metal.psoVplFiltered = nil;
        g_metal.psoDirtNativeOpaque = nil;
        g_metal.psoDirtNativeFiltered = nil;
        g_metal.psoEntityOpaque = nil;
        g_metal.psoEntityFiltered = nil;
        g_metal.psoSkyNativeOpaque = nil;
        g_metal.psoSkyNativeFiltered = nil;
        g_metal.psoLgEntityOpaque = nil;
        g_metal.psoLgEntityFiltered = nil;
        g_metal.psoLgSkyOpaque = nil;
        g_metal.psoLgSkyFiltered = nil;
        g_metal.psoLgVplOpaque = nil;
        g_metal.psoLgVplFiltered = nil;
        g_metal.fnAcceptAll = nil;
        g_metal.fnSolidChan = nil;
        g_metal.fnFilterTri = nil;
        g_metal.vplBuf = nil;
        g_metal.vplPointsBuf = nil;
        g_metal.dirtVecsBuf = nil;
        g_metal.entityLightsBuf = nil;
        g_metal.sunsBuf = nil;
        g_metal.accel = nil;
        g_metal.geomBuffers.clear();
        g_metal.skyTexIdsBuf = nil;
        g_metal.solidChannelMasksBuf = nil;
        g_metal.filterTrisBuf = nil;
        g_metal.filterTexPixelsBuf = nil;
        g_metal.modelSwitchStylesBuf = nil;
        g_metal.sceneParamsBuf = nil;
        g_metal.library = nil;
        g_metal.queue = nil;
        g_metal.device = nil;
        g_metal.skyTexMap.clear();
        g_metal.hasFilterGeom = false;
        g_metal.hasSwitchableShadows = false;
        g_metal.initialized = false;
    }
}

bool Metal_TraceInit(const mbsp_t *bsp, const std::vector<const mface_t *> &skyfaces,
    const std::vector<const mface_t *> &solidfaces, const std::vector<const mface_t *> &filterfaces,
    const std::vector<polylib::winding3f_t> &skipwindings)
{
    ResetMetal();

    @autoreleasepool {
        if (!@available(macOS 11.0, *)) {
            logging::print("Metal_TraceInit: macOS 11.0+ is required for Metal raytracing; falling back to Embree CPU.\n");
            return false;
        }
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            logging::print("Metal_TraceInit: no Metal GPU device available; falling back to Embree CPU.\n");
            return false;
        }
        if (!dev.supportsRaytracing) {
            logging::print("Metal_TraceInit: GPU '{}' does not support Metal raytracing; falling back to Embree CPU.\n",
                dev.name.UTF8String);
            return false;
        }

        id<MTLCommandQueue> queue = [dev newCommandQueue];
        if (!queue) {
            logging::print("Metal_TraceInit: failed to create Metal command queue.\n");
            return false;
        }

        // Compile MSL shader library
        NSError *err = nil;
        MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
        opts.languageVersion = MTLLanguageVersion2_4;
        id<MTLLibrary> lib = [dev newLibraryWithSource:kMetalRaytraceSource options:opts error:&err];
        if (!lib) {
            logging::print("Metal_TraceInit: shader compile error: {}\n",
                err ? err.localizedDescription.UTF8String : "unknown");
            return false;
        }

        g_metal.device = dev;
        g_metal.queue = queue;
        g_metal.library = lib;

        // Helper to triangulate a face list identically to Embree CreateGeometry
        struct PackedVertex
        {
            float x, y, z;
        };
        static_assert(sizeof(PackedVertex) == 12);

        auto build_faces_geom = [&](const std::vector<const mface_t *> &faces, std::vector<PackedVertex> &verts,
                                    std::vector<uint32_t> &indices,
                                    auto &&per_tri_cb) {
            for (const mface_t *face : faces) {
                if (face->numedges < 3)
                    continue;
                const modelinfo_t *mi = ModelInfoForFace(bsp, Face_GetNum(bsp, face));
                if (!mi)
                    continue;
                for (int j = 2; j < face->numedges; ++j) {
                    const int bsp_v0 = Face_VertexAtIndex(bsp, face, j - 1);
                    const int bsp_v1 = Face_VertexAtIndex(bsp, face, j);
                    const int bsp_v2 = Face_VertexAtIndex(bsp, face, 0);

                    const qvec3f p0 = Vertex_GetPos(bsp, bsp_v0) + mi->offset;
                    const qvec3f p1 = Vertex_GetPos(bsp, bsp_v1) + mi->offset;
                    const qvec3f p2 = Vertex_GetPos(bsp, bsp_v2) + mi->offset;

                    const uint32_t base = static_cast<uint32_t>(verts.size());
                    verts.push_back({p0[0], p0[1], p0[2]});
                    verts.push_back({p1[0], p1[1], p1[2]});
                    verts.push_back({p2[0], p2[1], p2[2]});
                    indices.push_back(base);
                    indices.push_back(base + 1);
                    indices.push_back(base + 2);

                    per_tri_cb(face, mi, p0, p1, p2);
                }
            }
        };

        // 1. Sky geometry
        std::vector<PackedVertex> skyVerts;
        std::vector<uint32_t> skyIndices;
        std::vector<uint32_t> skyTexIds;
        build_faces_geom(skyfaces, skyVerts, skyIndices,
            [&](const mface_t *face, const modelinfo_t *, const qvec3f &, const qvec3f &, const qvec3f &) {
                const img::texture *tex = Face_Texture(bsp, face);
                uint32_t tid = 0;
                auto it = g_metal.skyTexMap.find(tex);
                if (it == g_metal.skyTexMap.end()) {
                    tid = static_cast<uint32_t>(g_metal.skyTexMap.size());
                    g_metal.skyTexMap.emplace(tex, tid);
                } else {
                    tid = it->second;
                }
                skyTexIds.push_back(tid);
            });

        // 2. Solid geometry
        std::vector<PackedVertex> solidVerts;
        std::vector<uint32_t> solidIndices;
        std::vector<int32_t> solidChannelMasks;
        build_faces_geom(solidfaces, solidVerts, solidIndices,
            [&](const mface_t *face, const modelinfo_t *mi, const qvec3f &, const qvec3f &, const qvec3f &) {
                const surfflags_t &ext = extended_texinfo_flags[face->texinfo];
                solidChannelMasks.push_back(ext.object_channel_mask.value_or(mi->object_channel_mask.value()));
            });

        // 3. Filter geometry (fences, glass, switchableshadow, shadowself, shadowworldonly, custom channels)
        std::vector<PackedVertex> filterVerts;
        std::vector<uint32_t> filterIndices;
        std::vector<gpu_filter_tri_t> filterTris;
        std::vector<qvec4b> filterTexPixels;
        std::unordered_map<const img::texture *, uint32_t> filterTexOffsetMap;
        const bool is_q2 = (bsp->loadversion->game->id == GAME_QUAKE_II);

        build_faces_geom(filterfaces, filterVerts, filterIndices,
            [&](const mface_t *face, const modelinfo_t *mi, const qvec3f &p0, const qvec3f &p1, const qvec3f &p2) {
                const mtexinfo_t *texinfo = &bsp->texinfo[face->texinfo];
                const img::texture *texture = Face_Texture(bsp, face);
                const surfflags_t &ext = extended_texinfo_flags[face->texinfo];

                gpu_filter_tri_t ft{};
                ft.tex_s[0] = texinfo->vecs.at(0, 0);
                ft.tex_s[1] = texinfo->vecs.at(0, 1);
                ft.tex_s[2] = texinfo->vecs.at(0, 2);
                ft.tex_s[3] = texinfo->vecs.at(0, 3);
                ft.tex_t[0] = texinfo->vecs.at(1, 0);
                ft.tex_t[1] = texinfo->vecs.at(1, 1);
                ft.tex_t[2] = texinfo->vecs.at(1, 2);
                ft.tex_t[3] = texinfo->vecs.at(1, 3);

                // Embree Ng convention: cross(v1 - v0, v2 - v0)
                qvec3f ng = qv::cross(p1 - p0, p2 - p0);
                const float nglen = qv::length(ng);
                if (nglen > 0.0f) {
                    ng /= nglen;
                }
                ft.geom_normal[0] = ng[0];
                ft.geom_normal[1] = ng[1];
                ft.geom_normal[2] = ng[2];

                ft.alpha = FaceAlphaForMetal(bsp, mi, face);
                ft.model_idx = static_cast<int32_t>(mi->model - bsp->dmodels.data());
                ft.channelmask = ext.object_channel_mask.value_or(mi->object_channel_mask.value());
                ft.switchshadstyle = mi->switchshadstyle.value();

                uint32_t flags = 0;
                if (mi->shadowworldonly.boolValue())
                    flags |= FLAG_SHADOW_WORLD_ONLY;
                if (mi->shadowself.boolValue())
                    flags |= FLAG_SHADOW_SELF;
                if (mi->switchableshadow.boolValue())
                    flags |= FLAG_SWITCHABLE_SHADOW;

                bool is_fence = false;
                bool is_glass = false;
                if (is_q2) {
                    const int surf_flags = Face_ContentsOrSurfaceFlags(bsp, face);
                    is_fence = (surf_flags & Q2_SURF_ALPHATEST) != 0;
                    is_glass = !is_fence && ((surf_flags & (Q2_SURF_TRANS33 | Q2_SURF_TRANS66)) != 0);
                } else {
                    const char *name = Face_TextureName(bsp, face);
                    is_fence = (name[0] == '{');
                    is_glass = (ft.alpha < 1.0f);
                }
                if (is_fence)
                    flags |= FLAG_IS_FENCE;
                if (is_glass)
                    flags |= FLAG_IS_GLASS;
                ft.flags = flags;

                if ((is_fence || is_glass) && texture != nullptr && texture->width > 0 && texture->height > 0 &&
                    !texture->pixels.empty()) {
                    auto it = filterTexOffsetMap.find(texture);
                    uint32_t off = 0;
                    if (it == filterTexOffsetMap.end()) {
                        off = static_cast<uint32_t>(filterTexPixels.size());
                        filterTexOffsetMap.emplace(texture, off);
                        filterTexPixels.insert(filterTexPixels.end(), texture->pixels.begin(), texture->pixels.end());
                    } else {
                        off = it->second;
                    }
                    ft.tex_offset = off;
                    ft.tex_width = texture->width;
                    ft.tex_height = texture->height;
                    ft.width_scale = texture->width_scale;
                    ft.height_scale = texture->height_scale;
                }

                filterTris.push_back(ft);
            });

        // 4. Skip windings
        std::vector<PackedVertex> skipVerts;
        std::vector<uint32_t> skipIndices;
        for (const auto &winding : skipwindings) {
            if (winding.size() < 3)
                continue;
            const uint32_t base = static_cast<uint32_t>(skipVerts.size());
            for (const auto &pt : winding) {
                skipVerts.push_back({pt[0], pt[1], pt[2]});
            }
            for (size_t j = 2; j < winding.size(); ++j) {
                skipIndices.push_back(base + static_cast<uint32_t>(j - 1));
                skipIndices.push_back(base + static_cast<uint32_t>(j));
                skipIndices.push_back(base);
            }
        }

        // Build MTLPrimitiveAccelerationStructureDescriptor
        NSMutableArray<MTLAccelerationStructureGeometryDescriptor *> *geomDescs = [NSMutableArray array];
        g_metal.sceneParams = {};
        g_metal.sceneParams.sky_geom_id = METAL_SKY_MISS;
        g_metal.sceneParams.solid_geom_id = METAL_SKY_MISS;
        g_metal.sceneParams.filter_geom_id = METAL_SKY_MISS;
        g_metal.sceneParams.skip_geom_id = METAL_SKY_MISS;
        g_metal.sceneParams.num_models = static_cast<uint32_t>(bsp->dmodels.size());
        g_metal.sceneParams.num_sky_tris = static_cast<uint32_t>(skyTexIds.size());
        g_metal.sceneParams.num_solid_tris = static_cast<uint32_t>(solidChannelMasks.size());
        g_metal.sceneParams.num_filter_tris = static_cast<uint32_t>(filterTris.size());

        auto add_tri_desc = [&](const std::vector<PackedVertex> &verts, const std::vector<uint32_t> &idxs,
                                bool is_opaque, uint32_t ift_offset) -> uint32_t {
            if (idxs.empty()) {
                return METAL_SKY_MISS;
            }
            id<MTLBuffer> vbuf = [dev newBufferWithBytes:verts.data()
                                                  length:verts.size() * sizeof(PackedVertex)
                                                 options:MTLResourceStorageModeShared];
            id<MTLBuffer> ibuf = [dev newBufferWithBytes:idxs.data()
                                                  length:idxs.size() * sizeof(uint32_t)
                                                 options:MTLResourceStorageModeShared];
            g_metal.geomBuffers.push_back(vbuf);
            g_metal.geomBuffers.push_back(ibuf);

            MTLAccelerationStructureTriangleGeometryDescriptor *gd =
                [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
            gd.vertexBuffer = vbuf;
            gd.vertexStride = sizeof(PackedVertex);
            gd.vertexFormat = MTLAttributeFormatFloat3;
            gd.indexBuffer = ibuf;
            gd.indexType = MTLIndexTypeUInt32;
            gd.triangleCount = idxs.size() / 3;
            gd.opaque = is_opaque ? YES : NO;
            gd.intersectionFunctionTableOffset = ift_offset;

            const uint32_t geom_id = static_cast<uint32_t>(geomDescs.count);
            [geomDescs addObject:gd];
            return geom_id;
        };

        g_metal.sceneParams.sky_geom_id = add_tri_desc(skyVerts, skyIndices, true, 0);
        g_metal.sceneParams.solid_geom_id = add_tri_desc(solidVerts, solidIndices, true, 1);
        g_metal.sceneParams.filter_geom_id = add_tri_desc(filterVerts, filterIndices, false, 2);
        g_metal.sceneParams.skip_geom_id = add_tri_desc(skipVerts, skipIndices, true, 3);

        if (geomDescs.count == 0) {
            logging::print("Metal_TraceInit: scene has 0 triangles; falling back to Embree CPU.\n");
            ResetMetal();
            return false;
        }

        // Upload metadata buffers (ensure non-zero length so Metal buffers are always valid)
        auto make_buf = [&](const void *data, size_t bytes) -> id<MTLBuffer> {
            if (bytes == 0) {
                uint32_t dummy[4] = {0, 0, 0, 0};
                return [dev newBufferWithBytes:dummy length:sizeof(dummy) options:MTLResourceStorageModeShared];
            }
            return [dev newBufferWithBytes:data length:bytes options:MTLResourceStorageModeShared];
        };

        g_metal.skyTexIdsBuf = make_buf(skyTexIds.data(), skyTexIds.size() * sizeof(uint32_t));
        g_metal.solidChannelMasksBuf = make_buf(solidChannelMasks.data(), solidChannelMasks.size() * sizeof(int32_t));
        g_metal.filterTrisBuf = make_buf(filterTris.data(), filterTris.size() * sizeof(gpu_filter_tri_t));
        g_metal.filterTexPixelsBuf = make_buf(filterTexPixels.data(), filterTexPixels.size() * sizeof(qvec4b));

        std::vector<int32_t> modelSwitchStyles(bsp->dmodels.size(), 0);
        for (size_t i = 0; i < bsp->dmodels.size(); ++i) {
            const modelinfo_t *mi = ModelInfoForModel(bsp, static_cast<int>(i));
            if (mi) {
                modelSwitchStyles[i] = mi->switchshadstyle.value();
            }
        }
        g_metal.modelSwitchStylesBuf =
            make_buf(modelSwitchStyles.data(), modelSwitchStyles.size() * sizeof(int32_t));
        g_metal.sceneParamsBuf = make_buf(&g_metal.sceneParams, sizeof(gpu_scene_params_t));

        // Build acceleration structure on GPU
        MTLPrimitiveAccelerationStructureDescriptor *asDesc =
            [MTLPrimitiveAccelerationStructureDescriptor descriptor];
        asDesc.geometryDescriptors = geomDescs;
        MTLAccelerationStructureSizes sizes = [dev accelerationStructureSizesWithDescriptor:asDesc];

        id<MTLAccelerationStructure> accel = [dev newAccelerationStructureWithSize:sizes.accelerationStructureSize];
        id<MTLBuffer> scratchBuf = [dev newBufferWithLength:sizes.buildScratchBufferSize
                                                    options:MTLResourceStorageModePrivate];
        if (!accel || !scratchBuf) {
            logging::print("Metal_TraceInit: failed to allocate Metal acceleration structure.\n");
            ResetMetal();
            return false;
        }

        id<MTLCommandBuffer> buildCmd = [queue commandBuffer];
        id<MTLAccelerationStructureCommandEncoder> asEnc = [buildCmd accelerationStructureCommandEncoder];
        [asEnc buildAccelerationStructure:accel descriptor:asDesc scratchBuffer:scratchBuf scratchBufferOffset:0];
        [asEnc endEncoding];
        [buildCmd commit];
        [buildCmd waitUntilCompleted];

        if (buildCmd.status != MTLCommandBufferStatusCompleted) {
            logging::print("Metal_TraceInit: acceleration structure build failed.\n");
            ResetMetal();
            return false;
        }
        g_metal.accel = accel;

        // Build compute pipelines + IFTs
        id<MTLFunction> fnAcceptAll = [lib newFunctionWithName:@"accept_all_fn"];
        id<MTLFunction> fnSolidChan = [lib newFunctionWithName:@"solid_channel_filter_fn"];
        id<MTLFunction> fnFilterTri = [lib newFunctionWithName:@"filter_tri_fn"];
        g_metal.fnAcceptAll = fnAcceptAll;
        g_metal.fnSolidChan = fnSolidChan;
        g_metal.fnFilterTri = fnFilterTri;
        NSArray<id<MTLFunction>> *linked = @[fnAcceptAll, fnSolidChan, fnFilterTri];

        g_metal.psoOccOpaque = BuildLinkedPSO(dev, [lib newFunctionWithName:@"trace_occlusion_opaque"], nil);
        g_metal.psoOccFiltered = BuildLinkedPSO(dev, [lib newFunctionWithName:@"trace_occlusion_filtered"], linked);
        g_metal.psoDirtOpaque = BuildLinkedPSO(dev, [lib newFunctionWithName:@"trace_dirt_opaque"], nil);
        g_metal.psoDirtFiltered = BuildLinkedPSO(dev, [lib newFunctionWithName:@"trace_dirt_filtered"], linked);
        g_metal.psoSkyOpaque = BuildLinkedPSO(dev, [lib newFunctionWithName:@"trace_sky_opaque"], nil);
        g_metal.psoSkyFiltered = BuildLinkedPSO(dev, [lib newFunctionWithName:@"trace_sky_filtered"], linked);
        g_metal.psoVplOpaque = BuildLinkedPSO(dev, [lib newFunctionWithName:@"trace_vpl_opaque"], nil);
        g_metal.psoVplFiltered = BuildLinkedPSO(dev, [lib newFunctionWithName:@"trace_vpl_filtered"], linked);

        if (!g_metal.psoOccOpaque || !g_metal.psoOccFiltered || !g_metal.psoDirtOpaque || !g_metal.psoDirtFiltered ||
            !g_metal.psoSkyOpaque || !g_metal.psoSkyFiltered || !g_metal.psoVplOpaque || !g_metal.psoVplFiltered) {
            ResetMetal();
            return false;
        }

        g_metal.iftOccFiltered = BuildIFT(g_metal.psoOccFiltered, fnAcceptAll, fnSolidChan, fnFilterTri);
        g_metal.iftDirtFiltered = BuildIFT(g_metal.psoDirtFiltered, fnAcceptAll, fnSolidChan, fnFilterTri);
        g_metal.iftSkyFiltered = BuildIFT(g_metal.psoSkyFiltered, fnAcceptAll, fnSolidChan, fnFilterTri);
        g_metal.iftVplFiltered = BuildIFT(g_metal.psoVplFiltered, fnAcceptAll, fnSolidChan, fnFilterTri);

        g_metal.hasFilterGeom = !filterTris.empty();
        g_metal.hasSwitchableShadows = false;
        for (const auto &ft : filterTris) {
            if (ft.flags & FLAG_SWITCHABLE_SHADOW) {
                g_metal.hasSwitchableShadows = true;
                break;
            }
        }
        g_metal.initialized = true;

        logging::print("Metal_TraceInit: GPU '{}' ready ({} sky, {} solid, {} filter, {} skip tris; AS {:.2f} MB)\n",
            dev.name.UTF8String, skyTexIds.size(), solidChannelMasks.size(), filterTris.size(), skipIndices.size() / 3,
            static_cast<double>(sizes.accelerationStructureSize) / (1024.0 * 1024.0));
        return true;
    }
}

metal_batch_slot_t Metal_AcquireSlot(int slot_idx, size_t min_rays, metal_batch_kind_t kind)
{
    Q_assert(slot_idx == 0 || slot_idx == 1);
    Q_assert(g_metal.initialized);

    @autoreleasepool {
        MetalSlotState &slot = g_metal.slots[slot_idx];
        if (slot.inFlight) {
            [slot.inFlight waitUntilCompleted];
            slot.inFlight = nil;
        }

        if (min_rays > slot.rayCapacity) {
            size_t newCap = std::max<size_t>(262144, slot.rayCapacity * 2);
            while (newCap < min_rays) {
                newCap *= 2;
            }
            slot.rayBuf = [g_metal.device newBufferWithLength:newCap * sizeof(metal_ray_input_t)
                                                      options:MTLResourceStorageModeShared];
            slot.rayCapacity = newCap;
        }

        const size_t needResBytes = std::max<size_t>(min_rays, 1) * ResultStrideForKind(kind);
        if (needResBytes > slot.resBytesCapacity) {
            size_t newBytes = std::max<size_t>(4 * 1024 * 1024, slot.resBytesCapacity * 2);
            while (newBytes < needResBytes) {
                newBytes *= 2;
            }
            slot.resBuf = [g_metal.device newBufferWithLength:newBytes options:MTLResourceStorageModeShared];
            slot.resBytesCapacity = newBytes;
        }

        metal_batch_slot_t out;
        out.rays = static_cast<metal_ray_input_t *>(slot.rayBuf.contents);
        out.results = slot.resBuf.contents;
        out.capacity = slot.rayCapacity;
        out.count = 0;
        out.kind = kind;
        return out;
    }
}

void Metal_SubmitSlot(int slot_idx, size_t ray_count, metal_batch_kind_t kind, int32_t shadowmask)
{
    Q_assert(slot_idx == 0 || slot_idx == 1);
    Q_assert(g_metal.initialized);
    if (ray_count == 0) {
        return;
    }

    @autoreleasepool {
        MetalSlotState &slot = g_metal.slots[slot_idx];
        Q_assert(slot.inFlight == nil);

        id<MTLCommandBuffer> cmd = [g_metal.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

        const bool non_default_mask = (shadowmask != CHANNEL_MASK_DEFAULT);
        const bool use_filtered = g_metal.hasFilterGeom || non_default_mask;

        gpu_dispatch_params_t dp{};
        dp.ray_count = static_cast<uint32_t>(ray_count);
        dp.shadowmask = shadowmask;
        dp.force_non_opaque = non_default_mask ? 1u : 0u;

        auto declare_filter_resources = [&]() {
            [enc useResource:g_metal.filterTrisBuf usage:MTLResourceUsageRead];
            [enc useResource:g_metal.filterTexPixelsBuf usage:MTLResourceUsageRead];
            [enc useResource:g_metal.modelSwitchStylesBuf usage:MTLResourceUsageRead];
            [enc useResource:g_metal.solidChannelMasksBuf usage:MTLResourceUsageRead];
            [enc useResource:g_metal.sceneParamsBuf usage:MTLResourceUsageRead];
        };

        id<MTLComputePipelineState> pso = nil;

        switch (kind) {
            case metal_batch_kind_t::OCCLUSION_OPAQUE:
                pso = g_metal.psoOccOpaque;
                [enc setComputePipelineState:pso];
                [enc setAccelerationStructure:g_metal.accel atBufferIndex:0];
                [enc setBuffer:slot.rayBuf offset:0 atIndex:1];
                [enc setBuffer:slot.resBuf offset:0 atIndex:2];
                [enc setBytes:&dp length:sizeof(dp) atIndex:3];
                break;

            case metal_batch_kind_t::OCCLUSION_FILTERED:
                pso = g_metal.psoOccFiltered;
                [enc setComputePipelineState:pso];
                [enc setAccelerationStructure:g_metal.accel atBufferIndex:0];
                [enc setIntersectionFunctionTable:g_metal.iftOccFiltered atBufferIndex:1];
                [enc setBuffer:slot.rayBuf offset:0 atIndex:2];
                [enc setBuffer:slot.resBuf offset:0 atIndex:3];
                [enc setBytes:&dp length:sizeof(dp) atIndex:4];
                declare_filter_resources();
                break;

            case metal_batch_kind_t::DIRT:
                if (use_filtered) {
                    pso = g_metal.psoDirtFiltered;
                    [enc setComputePipelineState:pso];
                    [enc setAccelerationStructure:g_metal.accel atBufferIndex:0];
                    [enc setIntersectionFunctionTable:g_metal.iftDirtFiltered atBufferIndex:1];
                    [enc setBuffer:slot.rayBuf offset:0 atIndex:2];
                    [enc setBuffer:slot.resBuf offset:0 atIndex:3];
                    [enc setBytes:&dp length:sizeof(dp) atIndex:4];
                    [enc setBuffer:g_metal.sceneParamsBuf offset:0 atIndex:5];
                    declare_filter_resources();
                } else {
                    pso = g_metal.psoDirtOpaque;
                    [enc setComputePipelineState:pso];
                    [enc setAccelerationStructure:g_metal.accel atBufferIndex:0];
                    [enc setBuffer:slot.rayBuf offset:0 atIndex:1];
                    [enc setBuffer:slot.resBuf offset:0 atIndex:2];
                    [enc setBytes:&dp length:sizeof(dp) atIndex:3];
                    [enc setBuffer:g_metal.sceneParamsBuf offset:0 atIndex:4];
                }
                break;

            case metal_batch_kind_t::SKY_OPAQUE:
                pso = g_metal.psoSkyOpaque;
                [enc setComputePipelineState:pso];
                [enc setAccelerationStructure:g_metal.accel atBufferIndex:0];
                [enc setBuffer:slot.rayBuf offset:0 atIndex:1];
                [enc setBuffer:slot.resBuf offset:0 atIndex:2];
                [enc setBuffer:g_metal.skyTexIdsBuf offset:0 atIndex:3];
                [enc setBytes:&dp length:sizeof(dp) atIndex:4];
                [enc setBuffer:g_metal.sceneParamsBuf offset:0 atIndex:5];
                break;

            case metal_batch_kind_t::SKY_FILTERED:
                pso = g_metal.psoSkyFiltered;
                [enc setComputePipelineState:pso];
                [enc setAccelerationStructure:g_metal.accel atBufferIndex:0];
                [enc setIntersectionFunctionTable:g_metal.iftSkyFiltered atBufferIndex:1];
                [enc setBuffer:slot.rayBuf offset:0 atIndex:2];
                [enc setBuffer:slot.resBuf offset:0 atIndex:3];
                [enc setBuffer:g_metal.skyTexIdsBuf offset:0 atIndex:4];
                [enc setBytes:&dp length:sizeof(dp) atIndex:5];
                [enc setBuffer:g_metal.sceneParamsBuf offset:0 atIndex:6];
                declare_filter_resources();
                break;
        }

        const NSUInteger tgWidth = std::min<NSUInteger>(256, pso.maxTotalThreadsPerThreadgroup);
        [enc dispatchThreads:MTLSizeMake(ray_count, 1, 1) threadsPerThreadgroup:MTLSizeMake(tgWidth, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        slot.inFlight = cmd;
    }
}

void Metal_WaitSlot(int slot_idx)
{
    Q_assert(slot_idx == 0 || slot_idx == 1);
    @autoreleasepool {
        MetalSlotState &slot = g_metal.slots[slot_idx];
        if (slot.inFlight) {
            [slot.inFlight waitUntilCompleted];
            slot.inFlight = nil;
        }
    }
}

void Metal_UploadVpls(const metal_vpl_t *vpls, size_t vpl_count, const metal_vpl_point_t *points, size_t point_count)
{
    Q_assert(g_metal.initialized);
    @autoreleasepool {
        for (int i = 0; i < 2; ++i) {
            if (g_metal.vplSlots[i].inFlight) {
                [g_metal.vplSlots[i].inFlight waitUntilCompleted];
                g_metal.vplSlots[i].inFlight = nil;
            }
        }
        auto make_buf = [&](const void *data, size_t bytes) -> id<MTLBuffer> {
            if (bytes == 0) {
                uint32_t dummy[16] = {};
                return [g_metal.device newBufferWithBytes:dummy
                                                   length:sizeof(dummy)
                                                  options:MTLResourceStorageModeShared];
            }
            return [g_metal.device newBufferWithBytes:data length:bytes options:MTLResourceStorageModeShared];
        };
        g_metal.vplBuf = make_buf(vpls, vpl_count * sizeof(metal_vpl_t));
        g_metal.vplPointsBuf = make_buf(points, point_count * sizeof(metal_vpl_point_t));
    }
}

static void EnsureBufCap(
    __strong id<MTLBuffer> &buf, size_t &cap, size_t min_elems, size_t elem_size, size_t initial_elems)
{
    if (min_elems <= cap && buf != nil) {
        return;
    }
    size_t newCap = std::max(initial_elems, cap * 2);
    while (newCap < min_elems) {
        newCap *= 2;
    }
    buf = [g_metal.device newBufferWithLength:newCap * elem_size options:MTLResourceStorageModeShared];
    cap = newCap;
}

metal_vpl_slot_t Metal_AcquireVplSlot(
    int slot_idx, size_t min_samples, size_t min_vpl_refs, size_t min_tasks, size_t min_outputs)
{
    Q_assert(slot_idx == 0 || slot_idx == 1);
    Q_assert(g_metal.initialized);
    @autoreleasepool {
        MetalVplSlotState &slot = g_metal.vplSlots[slot_idx];
        if (slot.inFlight) {
            [slot.inFlight waitUntilCompleted];
            slot.inFlight = nil;
        }
        EnsureBufCap(slot.sampleBuf, slot.sampleCap, std::max<size_t>(min_samples, 1), sizeof(metal_vpl_sample_t), 65536);
        EnsureBufCap(slot.vplRefBuf, slot.vplRefCap, std::max<size_t>(min_vpl_refs, 1), sizeof(uint32_t), 262144);
        EnsureBufCap(slot.taskBuf, slot.taskCap, std::max<size_t>(min_tasks, 1), sizeof(metal_vpl_warp_task_t), 32768);
        EnsureBufCap(slot.outBuf, slot.outCap, std::max<size_t>(min_outputs, 1), sizeof(metal_vpl_out_t), 262144);

        metal_vpl_slot_t out;
        out.samples = static_cast<metal_vpl_sample_t *>(slot.sampleBuf.contents);
        out.vpl_refs = static_cast<uint32_t *>(slot.vplRefBuf.contents);
        out.tasks = static_cast<metal_vpl_warp_task_t *>(slot.taskBuf.contents);
        out.out_colors = static_cast<metal_vpl_out_t *>(slot.outBuf.contents);
        return out;
    }
}

void Metal_SubmitVplSlot(int slot_idx, size_t task_count, float hotspot_clamp, float surflight_gate, float skydist)
{
    Q_assert(slot_idx == 0 || slot_idx == 1);
    Q_assert(g_metal.initialized);
    if (task_count == 0) {
        return;
    }

    @autoreleasepool {
        MetalVplSlotState &slot = g_metal.vplSlots[slot_idx];
        Q_assert(slot.inFlight == nil);

        id<MTLCommandBuffer> cmd = [g_metal.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

        gpu_vpl_dispatch_params_t vp{};
        vp.task_count = static_cast<uint32_t>(task_count);
        vp.hotspot_clamp = hotspot_clamp;
        vp.surflight_gate = surflight_gate;
        vp.skydist = skydist;

        id<MTLComputePipelineState> pso = nil;
        if (g_metal.hasFilterGeom) {
            pso = g_metal.psoVplFiltered;
            [enc setComputePipelineState:pso];
            [enc setAccelerationStructure:g_metal.accel atBufferIndex:0];
            [enc setIntersectionFunctionTable:g_metal.iftVplFiltered atBufferIndex:1];
            [enc setBuffer:g_metal.vplBuf offset:0 atIndex:2];
            [enc setBuffer:g_metal.vplPointsBuf offset:0 atIndex:3];
            [enc setBuffer:slot.sampleBuf offset:0 atIndex:4];
            [enc setBuffer:slot.vplRefBuf offset:0 atIndex:5];
            [enc setBuffer:slot.taskBuf offset:0 atIndex:6];
            [enc setBuffer:slot.outBuf offset:0 atIndex:7];
            [enc setBytes:&vp length:sizeof(vp) atIndex:8];
            [enc useResource:g_metal.filterTrisBuf usage:MTLResourceUsageRead];
            [enc useResource:g_metal.filterTexPixelsBuf usage:MTLResourceUsageRead];
            [enc useResource:g_metal.modelSwitchStylesBuf usage:MTLResourceUsageRead];
            [enc useResource:g_metal.solidChannelMasksBuf usage:MTLResourceUsageRead];
            [enc useResource:g_metal.sceneParamsBuf usage:MTLResourceUsageRead];
        } else {
            pso = g_metal.psoVplOpaque;
            [enc setComputePipelineState:pso];
            [enc setAccelerationStructure:g_metal.accel atBufferIndex:0];
            [enc setBuffer:g_metal.vplBuf offset:0 atIndex:1];
            [enc setBuffer:g_metal.vplPointsBuf offset:0 atIndex:2];
            [enc setBuffer:slot.sampleBuf offset:0 atIndex:3];
            [enc setBuffer:slot.vplRefBuf offset:0 atIndex:4];
            [enc setBuffer:slot.taskBuf offset:0 atIndex:5];
            [enc setBuffer:slot.outBuf offset:0 atIndex:6];
            [enc setBytes:&vp length:sizeof(vp) atIndex:7];
        }

        const NSUInteger tgWidth = std::min<NSUInteger>(128, pso.maxTotalThreadsPerThreadgroup);
        [enc dispatchThreads:MTLSizeMake(task_count * 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(tgWidth, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        slot.inFlight = cmd;
    }
}

void Metal_WaitVplSlot(int slot_idx)
{
    Q_assert(slot_idx == 0 || slot_idx == 1);
    @autoreleasepool {
        MetalVplSlotState &slot = g_metal.vplSlots[slot_idx];
        if (slot.inFlight) {
            [slot.inFlight waitUntilCompleted];
            slot.inFlight = nil;
        }
    }
}

void Metal_UploadDirtVectors(const qvec3f *vecs, size_t count)
{
    Q_assert(g_metal.initialized);
    @autoreleasepool {
        for (int i = 0; i < 2; ++i) {
            if (g_metal.dirtSlots[i].inFlight) {
                [g_metal.dirtSlots[i].inFlight waitUntilCompleted];
                g_metal.dirtSlots[i].inFlight = nil;
            }
        }
        std::vector<float> padded(std::max<size_t>(count, 1) * 4, 0.0f);
        for (size_t i = 0; i < count; ++i) {
            padded[i * 4 + 0] = vecs[i][0];
            padded[i * 4 + 1] = vecs[i][1];
            padded[i * 4 + 2] = vecs[i][2];
            padded[i * 4 + 3] = 0.0f;
        }
        g_metal.dirtVecsBuf = [g_metal.device newBufferWithBytes:padded.data()
                                                          length:padded.size() * sizeof(float)
                                                         options:MTLResourceStorageModeShared];
    }
}

metal_dirt_slot_t Metal_AcquireDirtSlot(int slot_idx, size_t min_samples)
{
    Q_assert(slot_idx == 0 || slot_idx == 1);
    Q_assert(g_metal.initialized);
    @autoreleasepool {
        MetalDirtSlotState &slot = g_metal.dirtSlots[slot_idx];
        if (slot.inFlight) {
            [slot.inFlight waitUntilCompleted];
            slot.inFlight = nil;
        }
        EnsureBufCap(slot.sampleBuf, slot.sampleCap, std::max<size_t>(min_samples, 1), sizeof(metal_dirt_sample_t), 65536);
        EnsureBufCap(slot.outBuf, slot.outCap, std::max<size_t>(min_samples, 1), sizeof(float), 65536);

        metal_dirt_slot_t out;
        out.samples = static_cast<metal_dirt_sample_t *>(slot.sampleBuf.contents);
        out.out_occlusion = static_cast<float *>(slot.outBuf.contents);
        return out;
    }
}

void Metal_SubmitDirtSlot(int slot_idx, size_t sample_count, uint32_t num_vecs, float dirtdepth)
{
    Q_assert(slot_idx == 0 || slot_idx == 1);
    Q_assert(g_metal.initialized);
    if (sample_count == 0 || num_vecs == 0) {
        return;
    }
    @autoreleasepool {
        MetalDirtSlotState &slot = g_metal.dirtSlots[slot_idx];
        Q_assert(slot.inFlight == nil);

        id<MTLCommandBuffer> cmd = [g_metal.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

        gpu_dirt_native_params_t dp{};
        dp.sample_count = static_cast<uint32_t>(sample_count);
        dp.num_vecs = num_vecs;
        dp.dirtdepth = dirtdepth;
        dp.inv_count_depth = 1.0f / (static_cast<float>(num_vecs) * dirtdepth);

        id<MTLComputePipelineState> pso = nil;
        if (g_metal.hasFilterGeom) {
            pso = EnsureLazyPSO(
                g_metal.psoDirtNativeFiltered, &g_metal.iftDirtNativeFiltered, @"trace_dirt_native_filtered", true);
            [enc setComputePipelineState:pso];
            [enc setAccelerationStructure:g_metal.accel atBufferIndex:0];
            [enc setIntersectionFunctionTable:g_metal.iftDirtNativeFiltered atBufferIndex:1];
            [enc setBuffer:slot.sampleBuf offset:0 atIndex:2];
            [enc setBuffer:g_metal.dirtVecsBuf offset:0 atIndex:3];
            [enc setBuffer:slot.outBuf offset:0 atIndex:4];
            [enc setBytes:&dp length:sizeof(dp) atIndex:5];
            [enc setBuffer:g_metal.sceneParamsBuf offset:0 atIndex:6];
            DeclareFilterResources(enc);
        } else {
            pso = EnsureLazyPSO(g_metal.psoDirtNativeOpaque, nullptr, @"trace_dirt_native_opaque", false);
            [enc setComputePipelineState:pso];
            [enc setAccelerationStructure:g_metal.accel atBufferIndex:0];
            [enc setBuffer:slot.sampleBuf offset:0 atIndex:1];
            [enc setBuffer:g_metal.dirtVecsBuf offset:0 atIndex:2];
            [enc setBuffer:slot.outBuf offset:0 atIndex:3];
            [enc setBytes:&dp length:sizeof(dp) atIndex:4];
            [enc setBuffer:g_metal.sceneParamsBuf offset:0 atIndex:5];
        }

        const NSUInteger tgWidth = std::min<NSUInteger>(128, pso.maxTotalThreadsPerThreadgroup);
        [enc dispatchThreads:MTLSizeMake(sample_count, 1, 1) threadsPerThreadgroup:MTLSizeMake(tgWidth, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        slot.inFlight = cmd;
    }
}

void Metal_WaitDirtSlot(int slot_idx)
{
    Q_assert(slot_idx == 0 || slot_idx == 1);
    @autoreleasepool {
        MetalDirtSlotState &slot = g_metal.dirtSlots[slot_idx];
        if (slot.inFlight) {
            [slot.inFlight waitUntilCompleted];
            slot.inFlight = nil;
        }
    }
}

void Metal_UploadEntities(const metal_entity_light_t *lights, size_t count)
{
    Q_assert(g_metal.initialized);
    @autoreleasepool {
        for (int i = 0; i < 2; ++i) {
            if (g_metal.directSlots[i].inFlight) {
                [g_metal.directSlots[i].inFlight waitUntilCompleted];
                g_metal.directSlots[i].inFlight = nil;
            }
            if (g_metal.lgSlots[i].inFlight) {
                [g_metal.lgSlots[i].inFlight waitUntilCompleted];
                g_metal.lgSlots[i].inFlight = nil;
            }
        }
        if (count == 0) {
            metal_entity_light_t dummy{};
            g_metal.entityLightsBuf = [g_metal.device newBufferWithBytes:&dummy
                                                                  length:sizeof(dummy)
                                                                 options:MTLResourceStorageModeShared];
        } else {
            g_metal.entityLightsBuf = [g_metal.device newBufferWithBytes:lights
                                                                  length:count * sizeof(metal_entity_light_t)
                                                                 options:MTLResourceStorageModeShared];
        }
    }
}

void Metal_UploadSuns(const metal_sun_t *suns, size_t count)
{
    Q_assert(g_metal.initialized);
    @autoreleasepool {
        for (int i = 0; i < 2; ++i) {
            if (g_metal.directSlots[i].inFlight) {
                [g_metal.directSlots[i].inFlight waitUntilCompleted];
                g_metal.directSlots[i].inFlight = nil;
            }
            if (g_metal.lgSlots[i].inFlight) {
                [g_metal.lgSlots[i].inFlight waitUntilCompleted];
                g_metal.lgSlots[i].inFlight = nil;
            }
        }
        if (count == 0) {
            metal_sun_t dummy{};
            g_metal.sunsBuf = [g_metal.device newBufferWithBytes:&dummy
                                                          length:sizeof(dummy)
                                                         options:MTLResourceStorageModeShared];
        } else {
            g_metal.sunsBuf = [g_metal.device newBufferWithBytes:suns
                                                          length:count * sizeof(metal_sun_t)
                                                         options:MTLResourceStorageModeShared];
        }
    }
}

metal_direct_slot_t Metal_AcquireDirectSlot(
    int slot_idx, size_t min_samples, size_t min_refs, size_t min_tasks, size_t min_outputs)
{
    Q_assert(slot_idx == 0 || slot_idx == 1);
    Q_assert(g_metal.initialized);
    @autoreleasepool {
        MetalDirectSlotState &slot = g_metal.directSlots[slot_idx];
        if (slot.inFlight) {
            [slot.inFlight waitUntilCompleted];
            slot.inFlight = nil;
        }
        EnsureBufCap(
            slot.sampleBuf, slot.sampleCap, std::max<size_t>(min_samples, 1), sizeof(metal_direct_sample_t), 65536);
        EnsureBufCap(slot.refBuf, slot.refCap, std::max<size_t>(min_refs, 1), sizeof(uint32_t), 262144);
        EnsureBufCap(slot.taskBuf, slot.taskCap, std::max<size_t>(min_tasks, 1), sizeof(metal_vpl_warp_task_t), 32768);
        EnsureBufCap(slot.outBuf, slot.outCap, std::max<size_t>(min_outputs, 1), sizeof(metal_direct_out_t), 262144);

        if (slot.dynRecBuf == nil) {
            slot.dynCap = 262144;
            slot.dynRecBuf = [g_metal.device newBufferWithLength:slot.dynCap * sizeof(metal_dynstyle_record_t)
                                                         options:MTLResourceStorageModeShared];
            slot.dynCountBuf = [g_metal.device newBufferWithLength:sizeof(uint32_t)
                                                           options:MTLResourceStorageModeShared];
        }
        uint32_t *dynCountPtr = static_cast<uint32_t *>(slot.dynCountBuf.contents);
        *dynCountPtr = 0;

        metal_direct_slot_t out;
        out.samples = static_cast<metal_direct_sample_t *>(slot.sampleBuf.contents);
        out.light_refs = static_cast<uint32_t *>(slot.refBuf.contents);
        out.tasks = static_cast<metal_vpl_warp_task_t *>(slot.taskBuf.contents);
        out.out_direct = static_cast<metal_direct_out_t *>(slot.outBuf.contents);
        out.dyn_records = static_cast<metal_dynstyle_record_t *>(slot.dynRecBuf.contents);
        out.dyn_count = dynCountPtr;
        out.dyn_capacity = slot.dynCap;
        return out;
    }
}

void Metal_SubmitEntitySlot(int slot_idx, size_t task_count, float gate)
{
    Q_assert(slot_idx == 0 || slot_idx == 1);
    Q_assert(g_metal.initialized);
    if (task_count == 0) {
        return;
    }
    @autoreleasepool {
        MetalDirectSlotState &slot = g_metal.directSlots[slot_idx];
        Q_assert(slot.inFlight == nil);
        *static_cast<uint32_t *>(slot.dynCountBuf.contents) = 0;

        id<MTLCommandBuffer> cmd = [g_metal.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

        gpu_direct_dispatch_params_t dp{};
        dp.task_count = static_cast<uint32_t>(task_count);
        dp.dyn_capacity = g_metal.hasSwitchableShadows ? slot.dynCap : 0u;
        dp.gate = gate;
        dp.max_sky_dist = MAX_SKY_DIST;

        id<MTLComputePipelineState> pso = nil;
        if (g_metal.hasFilterGeom) {
            pso = EnsureLazyPSO(
                g_metal.psoEntityFiltered, &g_metal.iftEntityFiltered, @"trace_entity_filtered", true);
            [enc setComputePipelineState:pso];
            [enc setAccelerationStructure:g_metal.accel atBufferIndex:0];
            [enc setIntersectionFunctionTable:g_metal.iftEntityFiltered atBufferIndex:1];
            [enc setBuffer:g_metal.entityLightsBuf offset:0 atIndex:2];
            [enc setBuffer:slot.sampleBuf offset:0 atIndex:3];
            [enc setBuffer:slot.refBuf offset:0 atIndex:4];
            [enc setBuffer:slot.taskBuf offset:0 atIndex:5];
            [enc setBuffer:slot.outBuf offset:0 atIndex:6];
            [enc setBuffer:slot.dynRecBuf offset:0 atIndex:7];
            [enc setBuffer:slot.dynCountBuf offset:0 atIndex:8];
            [enc setBytes:&dp length:sizeof(dp) atIndex:9];
            DeclareFilterResources(enc);
        } else {
            pso = EnsureLazyPSO(g_metal.psoEntityOpaque, nullptr, @"trace_entity_opaque", false);
            [enc setComputePipelineState:pso];
            [enc setAccelerationStructure:g_metal.accel atBufferIndex:0];
            [enc setBuffer:g_metal.entityLightsBuf offset:0 atIndex:1];
            [enc setBuffer:slot.sampleBuf offset:0 atIndex:2];
            [enc setBuffer:slot.refBuf offset:0 atIndex:3];
            [enc setBuffer:slot.taskBuf offset:0 atIndex:4];
            [enc setBuffer:slot.outBuf offset:0 atIndex:5];
            [enc setBytes:&dp length:sizeof(dp) atIndex:6];
        }

        const NSUInteger tgWidth = std::min<NSUInteger>(128, pso.maxTotalThreadsPerThreadgroup);
        [enc dispatchThreads:MTLSizeMake(task_count * 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(tgWidth, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        slot.inFlight = cmd;
    }
}

void Metal_SubmitSkySlot(int slot_idx, size_t task_count, float gate)
{
    Q_assert(slot_idx == 0 || slot_idx == 1);
    Q_assert(g_metal.initialized);
    if (task_count == 0) {
        return;
    }
    @autoreleasepool {
        MetalDirectSlotState &slot = g_metal.directSlots[slot_idx];
        Q_assert(slot.inFlight == nil);
        *static_cast<uint32_t *>(slot.dynCountBuf.contents) = 0;

        id<MTLCommandBuffer> cmd = [g_metal.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

        gpu_direct_dispatch_params_t dp{};
        dp.task_count = static_cast<uint32_t>(task_count);
        dp.dyn_capacity = g_metal.hasSwitchableShadows ? slot.dynCap : 0u;
        dp.gate = gate;
        dp.max_sky_dist = MAX_SKY_DIST;

        id<MTLComputePipelineState> pso = nil;
        if (g_metal.hasFilterGeom) {
            pso = EnsureLazyPSO(
                g_metal.psoSkyNativeFiltered, &g_metal.iftSkyNativeFiltered, @"trace_sky_native_filtered", true);
            [enc setComputePipelineState:pso];
            [enc setAccelerationStructure:g_metal.accel atBufferIndex:0];
            [enc setIntersectionFunctionTable:g_metal.iftSkyNativeFiltered atBufferIndex:1];
            [enc setBuffer:g_metal.sunsBuf offset:0 atIndex:2];
            [enc setBuffer:slot.sampleBuf offset:0 atIndex:3];
            [enc setBuffer:slot.refBuf offset:0 atIndex:4];
            [enc setBuffer:slot.taskBuf offset:0 atIndex:5];
            [enc setBuffer:slot.outBuf offset:0 atIndex:6];
            [enc setBuffer:slot.dynRecBuf offset:0 atIndex:7];
            [enc setBuffer:slot.dynCountBuf offset:0 atIndex:8];
            [enc setBuffer:g_metal.skyTexIdsBuf offset:0 atIndex:9];
            [enc setBytes:&dp length:sizeof(dp) atIndex:10];
            [enc setBuffer:g_metal.sceneParamsBuf offset:0 atIndex:11];
            DeclareFilterResources(enc);
        } else {
            pso = EnsureLazyPSO(g_metal.psoSkyNativeOpaque, nullptr, @"trace_sky_native_opaque", false);
            [enc setComputePipelineState:pso];
            [enc setAccelerationStructure:g_metal.accel atBufferIndex:0];
            [enc setBuffer:g_metal.sunsBuf offset:0 atIndex:1];
            [enc setBuffer:slot.sampleBuf offset:0 atIndex:2];
            [enc setBuffer:slot.refBuf offset:0 atIndex:3];
            [enc setBuffer:slot.taskBuf offset:0 atIndex:4];
            [enc setBuffer:slot.outBuf offset:0 atIndex:5];
            [enc setBuffer:g_metal.skyTexIdsBuf offset:0 atIndex:6];
            [enc setBytes:&dp length:sizeof(dp) atIndex:7];
            [enc setBuffer:g_metal.sceneParamsBuf offset:0 atIndex:8];
        }

        const NSUInteger tgWidth = std::min<NSUInteger>(128, pso.maxTotalThreadsPerThreadgroup);
        [enc dispatchThreads:MTLSizeMake(task_count * 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(tgWidth, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        slot.inFlight = cmd;
    }
}

void Metal_WaitDirectSlot(int slot_idx)
{
    Q_assert(slot_idx == 0 || slot_idx == 1);
    @autoreleasepool {
        MetalDirectSlotState &slot = g_metal.directSlots[slot_idx];
        if (slot.inFlight) {
            [slot.inFlight waitUntilCompleted];
            slot.inFlight = nil;
        }
    }
}

metal_lg_slot_t Metal_AcquireLgSlot(
    int slot_idx, size_t min_samples, size_t min_refs, size_t min_tasks, size_t min_outputs)
{
    Q_assert(slot_idx == 0 || slot_idx == 1);
    Q_assert(g_metal.initialized);
    @autoreleasepool {
        MetalLgSlotState &slot = g_metal.lgSlots[slot_idx];
        if (slot.inFlight) {
            [slot.inFlight waitUntilCompleted];
            slot.inFlight = nil;
        }
        EnsureBufCap(slot.sampleBuf, slot.sampleCap, std::max<size_t>(min_samples, 1), sizeof(metal_lg_sample_t), 65536);
        EnsureBufCap(slot.refBuf, slot.refCap, std::max<size_t>(min_refs, 1), sizeof(uint32_t), 262144);
        EnsureBufCap(slot.taskBuf, slot.taskCap, std::max<size_t>(min_tasks, 1), sizeof(metal_vpl_warp_task_t), 32768);
        EnsureBufCap(slot.outBuf, slot.outCap, std::max<size_t>(min_outputs, 1), sizeof(metal_lg_out_t), 65536);

        metal_lg_slot_t out;
        out.samples = static_cast<metal_lg_sample_t *>(slot.sampleBuf.contents);
        out.light_refs = static_cast<uint32_t *>(slot.refBuf.contents);
        out.tasks = static_cast<metal_vpl_warp_task_t *>(slot.taskBuf.contents);
        out.out_lg = static_cast<metal_lg_out_t *>(slot.outBuf.contents);
        return out;
    }
}

void Metal_SubmitLgEntitySlot(int slot_idx, size_t task_count, float gate)
{
    Q_assert(slot_idx == 0 || slot_idx == 1);
    Q_assert(g_metal.initialized);
    if (task_count == 0) {
        return;
    }
    @autoreleasepool {
        MetalLgSlotState &slot = g_metal.lgSlots[slot_idx];
        Q_assert(slot.inFlight == nil);

        id<MTLCommandBuffer> cmd = [g_metal.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

        gpu_direct_dispatch_params_t dp{};
        dp.task_count = static_cast<uint32_t>(task_count);
        dp.dyn_capacity = 0;
        dp.gate = gate;
        dp.max_sky_dist = MAX_SKY_DIST;

        id<MTLComputePipelineState> pso = nil;
        if (g_metal.hasFilterGeom) {
            pso = EnsureLazyPSO(
                g_metal.psoLgEntityFiltered, &g_metal.iftLgEntityFiltered, @"trace_lg_entity_filtered", true);
            [enc setComputePipelineState:pso];
            [enc setAccelerationStructure:g_metal.accel atBufferIndex:0];
            [enc setIntersectionFunctionTable:g_metal.iftLgEntityFiltered atBufferIndex:1];
            [enc setBuffer:g_metal.entityLightsBuf offset:0 atIndex:2];
            [enc setBuffer:slot.sampleBuf offset:0 atIndex:3];
            [enc setBuffer:slot.refBuf offset:0 atIndex:4];
            [enc setBuffer:slot.taskBuf offset:0 atIndex:5];
            [enc setBuffer:slot.outBuf offset:0 atIndex:6];
            [enc setBytes:&dp length:sizeof(dp) atIndex:7];
            DeclareFilterResources(enc);
        } else {
            pso = EnsureLazyPSO(g_metal.psoLgEntityOpaque, nullptr, @"trace_lg_entity_opaque", false);
            [enc setComputePipelineState:pso];
            [enc setAccelerationStructure:g_metal.accel atBufferIndex:0];
            [enc setBuffer:g_metal.entityLightsBuf offset:0 atIndex:1];
            [enc setBuffer:slot.sampleBuf offset:0 atIndex:2];
            [enc setBuffer:slot.refBuf offset:0 atIndex:3];
            [enc setBuffer:slot.taskBuf offset:0 atIndex:4];
            [enc setBuffer:slot.outBuf offset:0 atIndex:5];
            [enc setBytes:&dp length:sizeof(dp) atIndex:6];
        }

        const NSUInteger tgWidth = std::min<NSUInteger>(128, pso.maxTotalThreadsPerThreadgroup);
        [enc dispatchThreads:MTLSizeMake(task_count * 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(tgWidth, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        slot.inFlight = cmd;
    }
}

void Metal_SubmitLgSkySlot(int slot_idx, size_t task_count, float gate)
{
    Q_assert(slot_idx == 0 || slot_idx == 1);
    Q_assert(g_metal.initialized);
    if (task_count == 0) {
        return;
    }
    @autoreleasepool {
        MetalLgSlotState &slot = g_metal.lgSlots[slot_idx];
        Q_assert(slot.inFlight == nil);

        id<MTLCommandBuffer> cmd = [g_metal.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

        gpu_direct_dispatch_params_t dp{};
        dp.task_count = static_cast<uint32_t>(task_count);
        dp.dyn_capacity = 0;
        dp.gate = gate;
        dp.max_sky_dist = MAX_SKY_DIST;

        id<MTLComputePipelineState> pso = nil;
        if (g_metal.hasFilterGeom) {
            pso = EnsureLazyPSO(
                g_metal.psoLgSkyFiltered, &g_metal.iftLgSkyFiltered, @"trace_lg_sky_filtered", true);
            [enc setComputePipelineState:pso];
            [enc setAccelerationStructure:g_metal.accel atBufferIndex:0];
            [enc setIntersectionFunctionTable:g_metal.iftLgSkyFiltered atBufferIndex:1];
            [enc setBuffer:g_metal.sunsBuf offset:0 atIndex:2];
            [enc setBuffer:slot.sampleBuf offset:0 atIndex:3];
            [enc setBuffer:slot.refBuf offset:0 atIndex:4];
            [enc setBuffer:slot.taskBuf offset:0 atIndex:5];
            [enc setBuffer:slot.outBuf offset:0 atIndex:6];
            [enc setBuffer:g_metal.skyTexIdsBuf offset:0 atIndex:7];
            [enc setBytes:&dp length:sizeof(dp) atIndex:8];
            [enc setBuffer:g_metal.sceneParamsBuf offset:0 atIndex:9];
            DeclareFilterResources(enc);
        } else {
            pso = EnsureLazyPSO(g_metal.psoLgSkyOpaque, nullptr, @"trace_lg_sky_opaque", false);
            [enc setComputePipelineState:pso];
            [enc setAccelerationStructure:g_metal.accel atBufferIndex:0];
            [enc setBuffer:g_metal.sunsBuf offset:0 atIndex:1];
            [enc setBuffer:slot.sampleBuf offset:0 atIndex:2];
            [enc setBuffer:slot.refBuf offset:0 atIndex:3];
            [enc setBuffer:slot.taskBuf offset:0 atIndex:4];
            [enc setBuffer:slot.outBuf offset:0 atIndex:5];
            [enc setBuffer:g_metal.skyTexIdsBuf offset:0 atIndex:6];
            [enc setBytes:&dp length:sizeof(dp) atIndex:7];
            [enc setBuffer:g_metal.sceneParamsBuf offset:0 atIndex:8];
        }

        const NSUInteger tgWidth = std::min<NSUInteger>(128, pso.maxTotalThreadsPerThreadgroup);
        [enc dispatchThreads:MTLSizeMake(task_count * 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(tgWidth, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        slot.inFlight = cmd;
    }
}

void Metal_SubmitLgVplSlot(int slot_idx, size_t task_count, float hotspot_clamp, float surflight_gate, float skydist)
{
    Q_assert(slot_idx == 0 || slot_idx == 1);
    Q_assert(g_metal.initialized);
    if (task_count == 0) {
        return;
    }
    @autoreleasepool {
        MetalLgSlotState &slot = g_metal.lgSlots[slot_idx];
        Q_assert(slot.inFlight == nil);

        id<MTLCommandBuffer> cmd = [g_metal.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

        gpu_vpl_dispatch_params_t vp{};
        vp.task_count = static_cast<uint32_t>(task_count);
        vp.hotspot_clamp = hotspot_clamp;
        vp.surflight_gate = surflight_gate;
        vp.skydist = skydist;

        id<MTLComputePipelineState> pso = nil;
        if (g_metal.hasFilterGeom) {
            pso = EnsureLazyPSO(
                g_metal.psoLgVplFiltered, &g_metal.iftLgVplFiltered, @"trace_lg_vpl_filtered", true);
            [enc setComputePipelineState:pso];
            [enc setAccelerationStructure:g_metal.accel atBufferIndex:0];
            [enc setIntersectionFunctionTable:g_metal.iftLgVplFiltered atBufferIndex:1];
            [enc setBuffer:g_metal.vplBuf offset:0 atIndex:2];
            [enc setBuffer:g_metal.vplPointsBuf offset:0 atIndex:3];
            [enc setBuffer:slot.sampleBuf offset:0 atIndex:4];
            [enc setBuffer:slot.refBuf offset:0 atIndex:5];
            [enc setBuffer:slot.taskBuf offset:0 atIndex:6];
            [enc setBuffer:slot.outBuf offset:0 atIndex:7];
            [enc setBytes:&vp length:sizeof(vp) atIndex:8];
            DeclareFilterResources(enc);
        } else {
            pso = EnsureLazyPSO(g_metal.psoLgVplOpaque, nullptr, @"trace_lg_vpl_opaque", false);
            [enc setComputePipelineState:pso];
            [enc setAccelerationStructure:g_metal.accel atBufferIndex:0];
            [enc setBuffer:g_metal.vplBuf offset:0 atIndex:1];
            [enc setBuffer:g_metal.vplPointsBuf offset:0 atIndex:2];
            [enc setBuffer:slot.sampleBuf offset:0 atIndex:3];
            [enc setBuffer:slot.refBuf offset:0 atIndex:4];
            [enc setBuffer:slot.taskBuf offset:0 atIndex:5];
            [enc setBuffer:slot.outBuf offset:0 atIndex:6];
            [enc setBytes:&vp length:sizeof(vp) atIndex:7];
        }

        const NSUInteger tgWidth = std::min<NSUInteger>(128, pso.maxTotalThreadsPerThreadgroup);
        [enc dispatchThreads:MTLSizeMake(task_count * 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(tgWidth, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        slot.inFlight = cmd;
    }
}

void Metal_WaitLgSlot(int slot_idx)
{
    Q_assert(slot_idx == 0 || slot_idx == 1);
    @autoreleasepool {
        MetalLgSlotState &slot = g_metal.lgSlots[slot_idx];
        if (slot.inFlight) {
            [slot.inFlight waitUntilCompleted];
            slot.inFlight = nil;
        }
    }
}
