/*  Copyright (C) 2026  ericw-tools-plus contributors

    This program is free software; you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation; either version 2 of the License, or
    (at your option) any later version.
*/

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <simd/simd.h>

#include <vis/vis.hh>
#include <vis/vis_metal.hh>
#include <common/log.hh>
#include <tbb/parallel_for.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <memory>
#include <mutex>
#include <vector>

namespace
{

constexpr uint32_t MAX_GPU_FRUSTUM_PLANES = 24;
constexpr uint32_t PASS1_BATCH_SIZE = 16384;
constexpr uint32_t PASS2_BATCH_SIZE = 2048;
constexpr size_t MAX_PORTALSEE_BYTES = 1024ull * 1024ull * 1024ull; // 1 GB cap per portalsee matrix
constexpr size_t MAX_PASSAGE_SLAB_BYTES = 512ull * 1024ull * 1024ull; // 512 MB cap for per-passage mightsee table

struct GpuPortalGeom
{
    simd_float4 plane; // (nx, ny, nz, dist)
    simd_float4 sphere; // (ox, oy, oz, radius)
    uint32_t v_offset;
    uint32_t v_count;
    uint32_t leaf;
    uint32_t src_leaf;
};

struct GpuBaseParams
{
    uint32_t num_portals;
    uint32_t portal_words;
    float visdist;
    uint32_t _pad;
};

struct GpuPassageDesc
{
    uint32_t portal_a;
    uint32_t portal_b;
    uint32_t plane_offset;
    uint32_t plane_count;
};

struct GpuPassageParams
{
    uint32_t num_portals;
    uint32_t portal_words;
    uint32_t batch_count;
    uint32_t _pad;
};

static NSString *const kVisMetalShaderSource = @R"MSL(
#include <metal_stdlib>
using namespace metal;

struct GpuPortalGeom {
    float4 plane;
    float4 sphere;
    uint v_offset;
    uint v_count;
    uint leaf;
    uint src_leaf;
};

struct GpuBaseParams {
    uint num_portals;
    uint portal_words;
    float visdist;
    uint _pad;
};

struct GpuPassageDesc {
    uint portal_a;
    uint portal_b;
    uint plane_offset;
    uint plane_count;
};

struct GpuPassageParams {
    uint num_portals;
    uint portal_words;
    uint batch_count;
    uint _pad;
};

// Stage 1: Coalesced SIMD BasePortalVis (1 lane per target portal b; 32 lanes pack 1 uint32 word via simd_or).
// Grid: (portal_words * 32, num_portals, 1), threadgroup: (64, 4, 1) -> all 32 lanes in a simdgroup share portal a.
kernel void base_portal_vis_kernel(
    device const GpuPortalGeom* portals [[buffer(0)]],
    device const float4* verts          [[buffer(1)]],
    device uint* out_portalsee          [[buffer(2)]],
    constant GpuBaseParams& params      [[buffer(3)]],
    uint2 gid                           [[thread_position_in_grid]],
    uint lane                           [[thread_index_in_simdgroup]])
{
    const uint a = gid.y;
    const uint w = gid.x >> 5;
    if (a >= params.num_portals || w >= params.portal_words) {
        return;
    }

    const uint b = gid.x;
    bool passed = false;

    if (b < params.num_portals && b != a) {
        const GpuPortalGeom ap = portals[a];
        const GpuPortalGeom bp = portals[b];
        const float3 a_n = ap.plane.xyz;
        const float a_d = ap.plane.w;
        const float3 a_o = ap.sphere.xyz;
        const float a_r = ap.sphere.w;

        constexpr float EPS = 0.1f;
        constexpr float MARGIN = 0.05f;

        // Quick bounding-sphere rejects (strictly conservative with MARGIN)
        float d1 = dot(a_n, bp.sphere.xyz) - a_d;
        float d2 = dot(bp.plane.xyz, a_o) - bp.plane.w;
        if (d1 >= -(bp.sphere.w + MARGIN) && d2 <= (a_r + MARGIN)) {
            const uint b_cnt = bp.v_count;
            const uint b_off = bp.v_offset;
            int cctp = 0;
            uint j = 0u;
            for (; j < b_cnt; ++j) {
                float d = dot(a_n, verts[b_off + j].xyz) - a_d;
                cctp += (d > -(EPS + MARGIN)) ? 1 : 0;
                if (d > (EPS - MARGIN)) {
                    break;
                }
            }
            bool ok = true;
            if (j == b_cnt) {
                if (cctp != int(b_cnt)) {
                    ok = false;
                }
            } else {
                cctp = 0;
            }

            if (ok) {
                const uint a_cnt = ap.v_count;
                const uint a_off = ap.v_offset;
                int ccp = 0;
                for (j = 0u; j < a_cnt; ++j) {
                    float d = dot(bp.plane.xyz, verts[a_off + j].xyz) - bp.plane.w;
                    ccp += (d < (EPS + MARGIN)) ? 1 : 0;
                    if (d < -(EPS - MARGIN)) {
                        break;
                    }
                }
                if (j == a_cnt) {
                    if (ccp != int(a_cnt)) {
                        ok = false;
                    }
                } else {
                    ccp = 0;
                }

                if (ok && (cctp != 0 || ccp != 0)) {
                    if (dot(a_n, bp.plane.xyz) < -0.992f) {
                        ok = false;
                    }
                }

                if (ok && params.visdist > 0.0f) {
                    float mind1 = 1e20f;
                    for (j = 0u; j < b_cnt; ++j) {
                        mind1 = min(mind1, fabs(dot(a_n, verts[b_off + j].xyz) - a_d));
                    }
                    float mind2 = 1e20f;
                    for (j = 0u; j < a_cnt; ++j) {
                        mind2 = min(mind2, fabs(dot(bp.plane.xyz, verts[a_off + j].xyz) - bp.plane.w));
                    }
                    if (mind1 > params.visdist + 0.1f || mind2 > params.visdist + 0.1f) {
                        ok = false;
                    }
                }

                passed = ok;
            }
        }
    }

    const uint mask = simd_or(passed ? (1u << lane) : 0u);
    if (lane == 0u) {
        out_portalsee[a * params.portal_words + w] = mask;
    }
}

// Conservative frustum test of portal c against num_planes widened frustum planes pl[].
inline bool test_portal_against_frustum(
    const GpuPortalGeom cp,
    device const float4* verts,
    threadgroup const float4* pl,
    uint num_planes)
{
    constexpr float SPHERE_EPS = 0.15f;
    constexpr float CLIP_EPS = 0.15f;

    const float3 c_o = cp.sphere.xyz;
    const float c_r = cp.sphere.w + SPHERE_EPS;

    uint straddle_mask = 0u;
    for (uint k = 0u; k < num_planes; ++k) {
        const float d = dot(pl[k].xyz, c_o) - pl[k].w;
        if (d < -c_r) {
            return false;
        }
        if (d <= c_r) {
            straddle_mask |= (1u << k);
        }
    }

    if (straddle_mask == 0u || cp.v_count > 16u) {
        return true;
    }

    float3 poly[16];
    uint n = cp.v_count;
    for (uint i = 0u; i < n; ++i) {
        poly[i] = verts[cp.v_offset + i].xyz;
    }

    while (straddle_mask != 0u) {
        const uint k = ctz(straddle_mask);
        straddle_mask &= (straddle_mask - 1u);
        const float4 plane = pl[k];

        float dists[17];
        uchar sides[17];
        uint front_cnt = 0u;
        uint back_cnt = 0u;
        uint on_cnt = 0u;

        for (uint i = 0u; i < n; ++i) {
            const float d = dot(plane.xyz, poly[i]) - plane.w;
            dists[i] = d;
            if (d > CLIP_EPS) {
                sides[i] = 0u;
                ++front_cnt;
            } else if (d < -CLIP_EPS) {
                sides[i] = 1u;
                ++back_cnt;
            } else {
                sides[i] = 2u;
                ++on_cnt;
            }
        }
        if (on_cnt == n) {
            continue;
        }
        if (front_cnt == 0u) {
            return false;
        }
        if (back_cnt == 0u) {
            continue;
        }

        dists[n] = dists[0];
        sides[n] = sides[0];

        float3 next_poly[16];
        uint next_n = 0u;
        bool overflow = false;

        for (uint i = 0u; i < n; ++i) {
            const uchar si = sides[i];
            if (si == 2u) {
                if (next_n == 16u) { overflow = true; break; }
                next_poly[next_n++] = poly[i];
                continue;
            }
            if (si == 0u) {
                if (next_n == 16u) { overflow = true; break; }
                next_poly[next_n++] = poly[i];
            }
            const uchar snext = sides[i + 1u];
            if (snext == 2u || snext == si) {
                continue;
            }
            const uint inext = (i + 1u == n) ? 0u : (i + 1u);
            const float frac = dists[i] / (dists[i] - dists[i + 1u]);
            const float3 mid = poly[i] + frac * (poly[inext] - poly[i]);
            if (next_n == 16u) { overflow = true; break; }
            next_poly[next_n++] = mid;
        }

        if (overflow) {
            return true; // Conservative keep on register overflow
        }
        if (next_n < 3u) {
            return false;
        }
        for (uint i = 0u; i < next_n; ++i) {
            poly[i] = next_poly[i];
        }
        n = next_n;
    }

    return true;
}

// Stage 2 Pass 1: Threadgroup-cached 2-hop frustum culling accumulating into portalsee_2hop[A][w].
// 1 threadgroup (256 threads = 8 simdgroups) per passage: loads frustum planes ONCE into threadgroup memory,
// then strides across portal_words (eliminating billions of wasted empty-word thread launches).
kernel void passage_pass1_accum_kernel(
    device const GpuPortalGeom* portals [[buffer(0)]],
    device const float4* verts          [[buffer(1)]],
    device const uint* portalsee_in     [[buffer(2)]],
    device const GpuPassageDesc* descs  [[buffer(3)]],
    device const float4* frustum_planes [[buffer(4)]],
    device atomic_uint* portalsee_2hop  [[buffer(5)]],
    constant GpuPassageParams& params   [[buffer(6)]],
    uint tg_id                          [[threadgroup_position_in_grid]],
    uint tid                            [[thread_index_in_threadgroup]],
    uint lane                           [[thread_index_in_simdgroup]],
    uint simd_id                        [[simdgroup_index_in_threadgroup]])
{
    if (tg_id >= params.batch_count) {
        return;
    }

    const GpuPassageDesc desc = descs[tg_id];
    const uint num_planes = desc.plane_count;

    threadgroup float4 shared_pl[24];
    if (tid < num_planes) {
        shared_pl[tid] = frustum_planes[desc.plane_offset + tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint pw = params.portal_words;
    const uint row_a = desc.portal_a * pw;
    const uint row_b = desc.portal_b * pw;

    for (uint w = simd_id; w < pw; w += 8u) {
        const uint cand = portalsee_in[row_a + w] & portalsee_in[row_b + w];
        if (cand == 0u) {
            continue;
        }
        const uint c = (w << 5) + lane;
        bool passed = false;
        if (((cand >> lane) & 1u) != 0u && c < params.num_portals) {
            passed = test_portal_against_frustum(portals[c], verts, shared_pl, num_planes);
        }
        const uint out_mask = simd_or(passed ? (1u << lane) : 0u);
        if (lane == 0u && out_mask != 0u) {
            atomic_fetch_or_explicit(&portalsee_2hop[row_a + w], out_mask, memory_order_relaxed);
        }
    }
}

// Symmetrize portalsee_2hop: portalsee_sym[A][C] = portalsee_2hop[A][C] & portalsee_2hop[C^1][A^1].
// Grid: (portal_words, num_portals, 1)
kernel void symmetrize_portalsee_kernel(
    device const uint* portalsee_in [[buffer(0)]],
    device uint* portalsee_out      [[buffer(1)]],
    constant uint2& dims            [[buffer(2)]],
    uint2 gid                       [[thread_position_in_grid]])
{
    const uint w = gid.x;
    const uint a = gid.y;
    const uint N = dims.x;
    const uint pw = dims.y;
    if (w >= pw || a >= N) {
        return;
    }

    uint fwd = portalsee_in[a * pw + w];
    if (fwd == 0u) {
        portalsee_out[a * pw + w] = 0u;
        return;
    }

    const uint a_rev = a ^ 1u;
    const uint a_rev_w = a_rev >> 5;
    const uint a_rev_bit = 1u << (a_rev & 31u);
    const uint base_c = w << 5;
    uint out_mask = 0u;

    while (fwd != 0u) {
        const uint bit = ctz(fwd);
        fwd &= (fwd - 1u);
        const uint c = base_c + bit;
        if (c >= N) {
            break;
        }
        const uint c_rev = c ^ 1u;
        if ((portalsee_in[c_rev * pw + a_rev_w] & a_rev_bit) != 0u) {
            out_mask |= (1u << bit);
        }
    }

    portalsee_out[a * pw + w] = out_mask;
}

// Stage 2 Pass 2: Threadgroup-cached per-passage frustum culling using symmetrized portalsee_sym.
kernel void passage_pass2_out_kernel(
    device const GpuPortalGeom* portals [[buffer(0)]],
    device const float4* verts          [[buffer(1)]],
    device const uint* portalsee_sym    [[buffer(2)]],
    device const GpuPassageDesc* descs  [[buffer(3)]],
    device const float4* frustum_planes [[buffer(4)]],
    device uint* out_passage_see        [[buffer(5)]],
    constant GpuPassageParams& params   [[buffer(6)]],
    uint tg_id                          [[threadgroup_position_in_grid]],
    uint tid                            [[thread_index_in_threadgroup]],
    uint lane                           [[thread_index_in_simdgroup]],
    uint simd_id                        [[simdgroup_index_in_threadgroup]])
{
    if (tg_id >= params.batch_count) {
        return;
    }

    const GpuPassageDesc desc = descs[tg_id];
    const uint num_planes = desc.plane_count;

    threadgroup float4 shared_pl[24];
    if (tid < num_planes) {
        shared_pl[tid] = frustum_planes[desc.plane_offset + tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint pw = params.portal_words;
    const uint row_a = desc.portal_a * pw;
    const uint row_b = desc.portal_b * pw;
    const uint row_out = tg_id * pw;

    for (uint w = simd_id; w < pw; w += 8u) {
        const uint cand = portalsee_sym[row_a + w] & portalsee_sym[row_b + w];
        if (cand == 0u) {
            if (lane == 0u) {
                out_passage_see[row_out + w] = 0u;
            }
            continue;
        }
        const uint c = (w << 5) + lane;
        bool passed = false;
        if (((cand >> lane) & 1u) != 0u && c < params.num_portals) {
            passed = test_portal_against_frustum(portals[c], verts, shared_pl, num_planes);
        }
        const uint out_mask = simd_or(passed ? (1u << lane) : 0u);
        if (lane == 0u) {
            out_passage_see[row_out + w] = out_mask;
        }
    }
}
)MSL";

struct VisMetalContext
{
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLComputePipelineState> basePipe = nil;
    id<MTLComputePipelineState> pass1Pipe = nil;
    id<MTLComputePipelineState> symPipe = nil;
    id<MTLComputePipelineState> pass2Pipe = nil;
    bool initialized = false;
    bool available = false;
};

static VisMetalContext g_metal_ctx;
static std::mutex g_metal_init_mutex;

static bool EnsureMetalInitialized()
{
    std::lock_guard<std::mutex> lock(g_metal_init_mutex);
    if (g_metal_ctx.initialized) {
        return g_metal_ctx.available;
    }
    g_metal_ctx.initialized = true;

    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            logging::print("WARNING: VisMetal: no Metal device available, falling back to CPU\n");
            return false;
        }

        id<MTLCommandQueue> q = [dev newCommandQueue];
        if (!q) {
            logging::print("WARNING: VisMetal: failed to create command queue, falling back to CPU\n");
            return false;
        }

        NSError *err = nil;
        MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
        opts.fastMathEnabled = NO; // Preserve strict IEEE float32 rounding for conservative bounds
        id<MTLLibrary> lib = [dev newLibraryWithSource:kVisMetalShaderSource options:opts error:&err];
        if (!lib) {
            logging::print("WARNING: VisMetal: shader compilation failed: {}\n",
                err ? [[err localizedDescription] UTF8String] : "unknown error");
            return false;
        }

        auto make_pipe = [&](NSString *name) -> id<MTLComputePipelineState> {
            id<MTLFunction> fn = [lib newFunctionWithName:name];
            if (!fn) {
                logging::print("WARNING: VisMetal: missing kernel '{}'\n", [name UTF8String]);
                return nil;
            }
            NSError *perr = nil;
            id<MTLComputePipelineState> pipe = [dev newComputePipelineStateWithFunction:fn error:&perr];
            if (!pipe) {
                logging::print("WARNING: VisMetal: pipeline '{}' failed: {}\n", [name UTF8String],
                    perr ? [[perr localizedDescription] UTF8String] : "unknown error");
                return nil;
            }
            return pipe;
        };

        id<MTLComputePipelineState> basePipe = make_pipe(@"base_portal_vis_kernel");
        id<MTLComputePipelineState> pass1Pipe = make_pipe(@"passage_pass1_accum_kernel");
        id<MTLComputePipelineState> symPipe = make_pipe(@"symmetrize_portalsee_kernel");
        id<MTLComputePipelineState> pass2Pipe = make_pipe(@"passage_pass2_out_kernel");
        if (!basePipe || !pass1Pipe || !symPipe || !pass2Pipe) {
            return false;
        }

        g_metal_ctx.device = dev;
        g_metal_ctx.queue = q;
        g_metal_ctx.basePipe = basePipe;
        g_metal_ctx.pass1Pipe = pass1Pipe;
        g_metal_ctx.symPipe = symPipe;
        g_metal_ctx.pass2Pipe = pass2Pipe;
        g_metal_ctx.available = true;

        logging::print("VisMetal: using GPU '{}'\n", [[dev name] UTF8String]);
        return true;
    }
}

// Exact double polygon clip matching ClipStackWinding (for exact separator plane construction)
static bool ClipWindingDouble(const viswinding_t &in, const qplane3d &split, viswinding_t &out)
{
    double dot = split.distance_to(in.origin);
    if (dot < -in.radius) {
        return false;
    }
    if (dot > in.radius) {
        out.numpoints = in.numpoints;
        out.origin = in.origin;
        out.radius = in.radius;
        for (size_t i = 0; i < in.numpoints; ++i)
            out.points[i] = in.points[i];
        return true;
    }

    const size_t n = in.size();
    double dists[MAX_WINDING + 1];
    uint8_t sides[MAX_WINDING + 1];
    int counts[3] = {0, 0, 0};

    for (size_t i = 0; i < n; ++i) {
        dot = split.distance_to(in[i]);
        dists[i] = dot;
        uint8_t s;
        if (dot > VIS_ON_EPSILON)
            s = SIDE_FRONT;
        else if (dot < -VIS_ON_EPSILON)
            s = SIDE_BACK;
        else
            s = SIDE_ON;
        sides[i] = s;
        counts[s]++;
    }
    sides[n] = sides[0];
    dists[n] = dists[0];

    if (counts[SIDE_ON] == static_cast<int>(n) || !counts[SIDE_BACK]) {
        out.numpoints = n;
        out.origin = in.origin;
        out.radius = in.radius;
        for (size_t i = 0; i < n; ++i)
            out.points[i] = in.points[i];
        return true;
    }
    if (!counts[SIDE_FRONT]) {
        return false;
    }

    out.numpoints = 0;
    out.origin = in.origin;
    out.radius = in.radius;

    for (size_t i = 0; i < n; ++i) {
        const qvec3d &p1 = in[i];
        const uint8_t si = sides[i];

        if (si == SIDE_ON) {
            if (out.numpoints == MAX_WINDING_FIXED)
                goto noclip;
            out.push_back(p1);
            continue;
        }
        if (si == SIDE_FRONT) {
            if (out.numpoints == MAX_WINDING_FIXED)
                goto noclip;
            out.push_back(p1);
        }
        const uint8_t snext = sides[i + 1];
        if (snext == SIDE_ON || snext == si)
            continue;

        const qvec3d &p2 = in[(i + 1 == n) ? 0 : (i + 1)];
        const double frac = dists[i] / (dists[i] - dists[i + 1]);
        qvec3d mid;
        for (size_t j = 0; j < 3; ++j) {
            if (split.normal[j] == 1.0)
                mid[j] = split.dist;
            else if (split.normal[j] == -1.0)
                mid[j] = -split.dist;
            else
                mid[j] = p1[j] + frac * (p2[j] - p1[j]);
        }
        if (out.numpoints == MAX_WINDING_FIXED)
            goto noclip;
        out.push_back(mid);
    }
    return true;

noclip:
    out.numpoints = n;
    out.origin = in.origin;
    out.radius = in.radius;
    for (size_t i = 0; i < n; ++i)
        out.points[i] = in.points[i];
    return true;
}

// Compute exact double separating planes (identical to ClipToSeparators) and append
// conservative float4 planes (dist - 0.15) into `out_planes`.
static void AppendSeparators(const viswinding_t &source, const qplane3d &src_pl, const viswinding_t &pass,
    bool flip_back, simd_float4 *out_planes, uint32_t &plane_count)
{
    const size_t src_n = source.size();
    const size_t pass_n = pass.size();
    int8_t pass_side[MAX_WINDING];
    bool any_non_on = false;
    for (size_t j = 0; j < pass_n; ++j) {
        const double d = src_pl.distance_to(pass[j]);
        if (d < -VIS_ON_EPSILON) {
            pass_side[j] = -1;
            any_non_on = true;
        } else if (d > VIS_ON_EPSILON) {
            pass_side[j] = 1;
            any_non_on = true;
        } else {
            pass_side[j] = 0;
        }
    }
    if (!any_non_on) {
        return;
    }

    constexpr double EPS_SQ = VIS_ON_EPSILON * VIS_ON_EPSILON;
    constexpr double CONSERVATIVE_SHIFT = 0.15;

    for (size_t i = 0; i < src_n && plane_count < MAX_GPU_FRUSTUM_PLANES; ++i) {
        const size_t l = (i + 1 == src_n) ? 0 : (i + 1);
        const qvec3d &si = source[i];
        const qvec3d v1 = source[l] - si;

        for (size_t j = 0; j < pass_n; ++j) {
            const int8_t side = pass_side[j];
            if (side == 0)
                continue;

            const qvec3d &pj = pass[j];
            qvec3d n = qv::cross(v1, pj - si);
            const double len_sq = qv::length2(n);
            if (len_sq < VIS_ON_EPSILON)
                continue;

            if (side < 0)
                n = -n;

            const double ref_dot = qv::dot(pj, n);
            const double eps2_len = EPS_SQ * len_sq;

            int count = 0;
            size_t k = 0;
            for (; k < pass_n; ++k) {
                if (k == j)
                    continue;
                const double d = qv::dot(pass[k], n) - ref_dot;
                if (d < 0.0) {
                    if (d * d > eps2_len)
                        break;
                } else if (d * d > eps2_len) {
                    ++count;
                }
            }
            if (k != pass_n || !count)
                continue;

            const double inv_len = 1.0 / std::sqrt(len_sq);
            qvec3d sn = n * inv_len;
            double sd = ref_dot * inv_len;
            if (flip_back) {
                sn = -sn;
                sd = -sd;
            }
            out_planes[plane_count++] =
                simd_make_float4(static_cast<float>(sn[0]), static_cast<float>(sn[1]), static_cast<float>(sn[2]),
                    static_cast<float>(sd - CONSERVATIVE_SHIFT));
            break;
        }
    }
}

struct FastOutEdge
{
    uint32_t portal_idx;
    uint32_t dest_leaf;
};

// Iterative cache-friendly SimpleFlood using flat CSR leaf adjacency
static void FastSimpleFlood(uint32_t start_leaf, const uint32_t *portalsee_row, const uint32_t *leaf_edge_off,
    const FastOutEdge *leaf_edges, uint64_t *dst_leafbits, std::vector<uint32_t> &stack)
{
    stack.clear();
    dst_leafbits[start_leaf >> 6] |= (uint64_t(1) << (start_leaf & 63));
    stack.push_back(start_leaf);

    while (!stack.empty()) {
        const uint32_t cur = stack.back();
        stack.pop_back();
        const uint32_t beg = leaf_edge_off[cur];
        const uint32_t end = leaf_edge_off[cur + 1];
        for (uint32_t e = beg; e < end; ++e) {
            const uint32_t pidx = leaf_edges[e].portal_idx;
            if ((portalsee_row[pidx >> 5] & (1u << (pidx & 31))) == 0u) {
                continue;
            }
            const uint32_t nleaf = leaf_edges[e].dest_leaf;
            const uint64_t bit = uint64_t(1) << (nleaf & 63);
            uint64_t &word = dst_leafbits[nleaf >> 6];
            if ((word & bit) == 0u) {
                word |= bit;
                stack.push_back(nleaf);
            }
        }
    }
}

} // namespace

void VisMetal_Reset()
{
    g_passage_table.clear();
}

bool VisMetal_BaseAndPassageVis()
{
    g_passage_table.clear();

    const uint32_t total_portals = static_cast<uint32_t>(numportals) * 2u;
    if (total_portals == 0 || portalleafs <= 0) {
        return true;
    }

    if (!EnsureMetalInitialized()) {
        return false;
    }

    const uint32_t portal_words = (total_portals + 31u) >> 5;
    const size_t portalsee_bytes = static_cast<size_t>(total_portals) * portal_words * sizeof(uint32_t);
    if (portalsee_bytes > MAX_PORTALSEE_BYTES) {
        logging::print("WARNING: VisMetal: portalsee buffer ({} MB) exceeds limit, falling back to CPU\n",
            portalsee_bytes / (1024 * 1024));
        return false;
    }

    const auto t0 = I_FloatTime();

    // Build flat CSR outgoing-edge adjacency per leaf for fast SimpleFlood
    std::vector<uint32_t> leaf_edge_off(static_cast<size_t>(portalleafs) + 1, 0);
    std::vector<FastOutEdge> leaf_edges;
    leaf_edges.reserve(total_portals);
    const visportal_t *portals_base = portals.data();
    for (int l = 0; l < portalleafs; ++l) {
        leaf_edge_off[l] = static_cast<uint32_t>(leaf_edges.size());
        for (const visportal_t *p : leafs[l].portals) {
            leaf_edges.push_back({static_cast<uint32_t>(p - portals_base), static_cast<uint32_t>(p->leaf)});
        }
    }
    leaf_edge_off[portalleafs] = static_cast<uint32_t>(leaf_edges.size());

    // Count total vertices and prepare portal geometry
    size_t total_verts = 0;
    for (uint32_t i = 0; i < total_portals; ++i) {
        total_verts += portals[i].winding->size();
    }

    @autoreleasepool {
        id<MTLDevice> dev = g_metal_ctx.device;
        id<MTLCommandQueue> queue = g_metal_ctx.queue;

        id<MTLBuffer> portalBuf = [dev newBufferWithLength:static_cast<NSUInteger>(total_portals) * sizeof(GpuPortalGeom)
                                                   options:MTLResourceStorageModeShared];
        id<MTLBuffer> vertBuf = [dev newBufferWithLength:std::max<size_t>(1, total_verts) * sizeof(simd_float4)
                                                 options:MTLResourceStorageModeShared];
        id<MTLBuffer> portalseeBuf = [dev newBufferWithLength:portalsee_bytes
                                                      options:MTLResourceStorageModeShared];
        if (!portalBuf || !vertBuf || !portalseeBuf) {
            logging::print("WARNING: VisMetal: GPU buffer allocation failed, falling back to CPU\n");
            return false;
        }

        auto *gpuPortals = static_cast<GpuPortalGeom *>([portalBuf contents]);
        auto *gpuVerts = static_cast<simd_float4 *>([vertBuf contents]);
        uint32_t v_cursor = 0;
        for (uint32_t i = 0; i < total_portals; ++i) {
            const visportal_t &p = portals[i];
            const viswinding_t &w = *p.winding;
            const uint32_t vc = static_cast<uint32_t>(w.size());
            gpuPortals[i].plane = simd_make_float4(static_cast<float>(p.plane.normal[0]),
                static_cast<float>(p.plane.normal[1]), static_cast<float>(p.plane.normal[2]),
                static_cast<float>(p.plane.dist));
            gpuPortals[i].sphere = simd_make_float4(static_cast<float>(w.origin[0]), static_cast<float>(w.origin[1]),
                static_cast<float>(w.origin[2]), static_cast<float>(w.radius));
            gpuPortals[i].v_offset = v_cursor;
            gpuPortals[i].v_count = vc;
            gpuPortals[i].leaf = static_cast<uint32_t>(p.leaf);
            gpuPortals[i].src_leaf = static_cast<uint32_t>(portals[i ^ 1u].leaf);
            for (uint32_t j = 0; j < vc; ++j) {
                gpuVerts[v_cursor++] = simd_make_float4(
                    static_cast<float>(w[j][0]), static_cast<float>(w[j][1]), static_cast<float>(w[j][2]), 0.0f);
            }
        }

        // ---- Stage 1: Coalesced SIMD GPU BasePortalVis ----
        {
            GpuBaseParams bp;
            bp.num_portals = total_portals;
            bp.portal_words = portal_words;
            bp.visdist = static_cast<float>(vis_options.visdist.value());
            bp._pad = 0;

            id<MTLCommandBuffer> cmd = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setComputePipelineState:g_metal_ctx.basePipe];
            [enc setBuffer:portalBuf offset:0 atIndex:0];
            [enc setBuffer:vertBuf offset:0 atIndex:1];
            [enc setBuffer:portalseeBuf offset:0 atIndex:2];
            [enc setBytes:&bp length:sizeof(bp) atIndex:3];

            const NSUInteger gridX = static_cast<NSUInteger>(portal_words) * 32u;
            const NSUInteger tgX = (gridX >= 64) ? 64 : 32;
            const NSUInteger tgY = std::min<NSUInteger>(4, total_portals);
            [enc dispatchThreads:MTLSizeMake(gridX, total_portals, 1)
                threadsPerThreadgroup:MTLSizeMake(tgX, tgY, 1)];
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            if ([cmd status] == MTLCommandBufferStatusError) {
                logging::print("WARNING: VisMetal: BasePortalVis GPU command failed, falling back to CPU\n");
                return false;
            }
        }

        const auto *portalsee_1hop = static_cast<const uint32_t *>([portalseeBuf contents]);
        const auto t1 = I_FloatTime();

        // Resize all portal mightsee bitsets
        for (uint32_t i = 0; i < total_portals; ++i) {
            portals[i].mightsee.resize(portalleafs);
        }

        // If -fast mode, just run 1-hop SimpleFlood from GPU portalsee and skip 2-hop PassageVis
        if (vis_options.fast.value()) {
            tbb::parallel_for(tbb::blocked_range<uint32_t>(0u, total_portals), [&](const tbb::blocked_range<uint32_t> &r) {
                thread_local std::vector<uint32_t> flood_stack;
                for (uint32_t a = r.begin(); a < r.end(); ++a) {
                    visportal_t &p = portals[a];
                    FastSimpleFlood(static_cast<uint32_t>(p.leaf),
                        portalsee_1hop + static_cast<size_t>(a) * portal_words, leaf_edge_off.data(), leaf_edges.data(),
                        p.mightsee.data(), flood_stack);
                    uint32_t cnt = 0;
                    const size_t nb = p.mightsee.num_blocks();
                    for (size_t w = 0; w < nb; ++w) {
                        cnt += static_cast<uint32_t>(std::popcount(p.mightsee.data()[w]));
                    }
                    p.nummightsee = static_cast<int>(cnt);
                }
            });
            logging::print("VisMetal: BaseVis {:.3f}s\n", duration_cast<duration>(I_FloatTime() - t0).count());
            return true;
        }

        // ---- Stage 2A: Build 2-hop Passages (A -> B) and Conservative Frustums (exact double on CPU) ----
        struct PassageBuild
        {
            uint32_t portal_a;
            uint32_t portal_b;
            uint32_t plane_count;
            simd_float4 planes[MAX_GPU_FRUSTUM_PLANES];
        };

        const int level = vis_options.level.value();
        std::vector<std::vector<PassageBuild>> per_portal_passages(total_portals);

        tbb::parallel_for(tbb::blocked_range<uint32_t>(0u, total_portals), [&](const tbb::blocked_range<uint32_t> &r) {
            viswinding_t pass_w;
            constexpr double CONSERVATIVE_SHIFT = 0.15;

            for (uint32_t a = r.begin(); a < r.end(); ++a) {
                const visportal_t &pa = portals[a];
                const uint32_t *ps_a = portalsee_1hop + static_cast<size_t>(a) * portal_words;
                const uint32_t beg = leaf_edge_off[pa.leaf];
                const uint32_t end = leaf_edge_off[pa.leaf + 1];
                auto &out = per_portal_passages[a];
                out.reserve(end - beg);

                for (uint32_t e = beg; e < end; ++e) {
                    const uint32_t b = leaf_edges[e].portal_idx;
                    if (b == (a ^ 1u)) {
                        continue;
                    }
                    if ((ps_a[b >> 5] & (1u << (b & 31))) == 0u) {
                        continue;
                    }
                    const visportal_t &pb = portals[b];
                    if (qv::epsilonEqual(pa.plane.normal, (-pb.plane).normal, VIS_EQUAL_EPSILON)) {
                        continue;
                    }
                    if (!ClipWindingDouble(*pb.winding, pa.plane, pass_w)) {
                        continue;
                    }

                    PassageBuild item;
                    item.portal_a = a;
                    item.portal_b = b;
                    uint32_t pcnt = 0;

                    item.planes[pcnt++] = simd_make_float4(static_cast<float>(pa.plane.normal[0]),
                        static_cast<float>(pa.plane.normal[1]), static_cast<float>(pa.plane.normal[2]),
                        static_cast<float>(pa.plane.dist - CONSERVATIVE_SHIFT));
                    item.planes[pcnt++] = simd_make_float4(static_cast<float>(pb.plane.normal[0]),
                        static_cast<float>(pb.plane.normal[1]), static_cast<float>(pb.plane.normal[2]),
                        static_cast<float>(pb.plane.dist - CONSERVATIVE_SHIFT));

                    if (level > 0) {
                        AppendSeparators(*pa.winding, pa.plane, pass_w, false, item.planes, pcnt);
                    }
                    if (level > 1) {
                        AppendSeparators(pass_w, pb.plane, *pa.winding, true, item.planes, pcnt);
                    }

                    item.plane_count = pcnt;
                    out.push_back(item);
                }
            }
        });

        // Flatten passages into CSR table aligned with g_passage_table
        g_passage_table.portal_offset.resize(static_cast<size_t>(total_portals) + 1);
        size_t num_passages = 0;
        for (uint32_t a = 0; a < total_portals; ++a) {
            g_passage_table.portal_offset[a] = static_cast<uint32_t>(num_passages);
            num_passages += per_portal_passages[a].size();
        }
        g_passage_table.portal_offset[total_portals] = static_cast<uint32_t>(num_passages);
        g_passage_table.passage_target.resize(num_passages);

        std::vector<PassageBuild> all_passages(num_passages);
        for (uint32_t a = 0; a < total_portals; ++a) {
            const uint32_t off = g_passage_table.portal_offset[a];
            const auto &vec = per_portal_passages[a];
            for (size_t k = 0; k < vec.size(); ++k) {
                all_passages[off + k] = vec[k];
                g_passage_table.passage_target[off + k] = vec[k].portal_b;
            }
        }
        per_portal_passages.clear();
        per_portal_passages.shrink_to_fit();

        const auto t2 = I_FloatTime();

        // ---- Stage 2B: GPU Pass 1 (2-hop union portalsee_2hop) + Symmetry (A->C iff C^1->A^1) ----
        id<MTLBuffer> portalsee2HopBuf = [dev newBufferWithLength:portalsee_bytes options:MTLResourceStorageModeShared];
        if (!portalsee2HopBuf) {
            logging::print("WARNING: VisMetal: portalsee2Hop buffer allocation failed, falling back to CPU\n");
            g_passage_table.clear();
            return false;
        }
        auto *ps2hop_u32 = static_cast<uint32_t *>([portalsee2HopBuf contents]);
        std::memset(ps2hop_u32, 0, portalsee_bytes);

        // Seed 1-hop neighbors (portals leaving A.leaf that passed BasePortalVis) into portalsee_2hop[A]
        for (uint32_t a = 0; a < total_portals; ++a) {
            const uint32_t *ps_a = portalsee_1hop + static_cast<size_t>(a) * portal_words;
            uint32_t *dst_a = ps2hop_u32 + static_cast<size_t>(a) * portal_words;
            const uint32_t beg = leaf_edge_off[portals[a].leaf];
            const uint32_t end = leaf_edge_off[portals[a].leaf + 1];
            for (uint32_t e = beg; e < end; ++e) {
                const uint32_t b = leaf_edges[e].portal_idx;
                if (b != (a ^ 1u) && (ps_a[b >> 5] & (1u << (b & 31u))) != 0u) {
                    dst_a[b >> 5] |= (1u << (b & 31u));
                }
            }
        }

        if (num_passages > 0) {
            const uint32_t p1_cap = std::min<uint32_t>(PASS1_BATCH_SIZE, static_cast<uint32_t>(num_passages));
            id<MTLBuffer> p1DescBuf[2];
            id<MTLBuffer> p1PlaneBuf[2];
            for (int s = 0; s < 2; ++s) {
                p1DescBuf[s] = [dev newBufferWithLength:static_cast<size_t>(p1_cap) * sizeof(GpuPassageDesc)
                                                options:MTLResourceStorageModeShared];
                p1PlaneBuf[s] =
                    [dev newBufferWithLength:static_cast<size_t>(p1_cap) * MAX_GPU_FRUSTUM_PLANES * sizeof(simd_float4)
                                     options:MTLResourceStorageModeShared];
                if (!p1DescBuf[s] || !p1PlaneBuf[s]) {
                    logging::print("WARNING: VisMetal: pass1 buffer allocation failed, falling back to CPU\n");
                    g_passage_table.clear();
                    return false;
                }
            }

            const size_t num_p1_batches = (num_passages + p1_cap - 1) / p1_cap;
            id<MTLCommandBuffer> inflight[2] = {nil, nil};

            for (size_t bi = 0; bi < num_p1_batches; ++bi) {
                const int slot = static_cast<int>(bi & 1);
                if (inflight[slot]) {
                    [inflight[slot] waitUntilCompleted];
                    if ([inflight[slot] status] == MTLCommandBufferStatusError) {
                        logging::print("WARNING: VisMetal: Pass 1 GPU command failed, falling back to CPU\n");
                        g_passage_table.clear();
                        return false;
                    }
                    inflight[slot] = nil;
                }

                const size_t start_idx = bi * p1_cap;
                const uint32_t count = static_cast<uint32_t>(std::min<size_t>(p1_cap, num_passages - start_idx));
                auto *descs = static_cast<GpuPassageDesc *>([p1DescBuf[slot] contents]);
                auto *planes = static_cast<simd_float4 *>([p1PlaneBuf[slot] contents]);
                uint32_t p_cursor = 0;
                for (uint32_t i = 0; i < count; ++i) {
                    const PassageBuild &pb = all_passages[start_idx + i];
                    descs[i].portal_a = pb.portal_a;
                    descs[i].portal_b = pb.portal_b;
                    descs[i].plane_offset = p_cursor;
                    descs[i].plane_count = pb.plane_count;
                    memcpy(planes + p_cursor, pb.planes, pb.plane_count * sizeof(simd_float4));
                    p_cursor += pb.plane_count;
                }

                GpuPassageParams pp{total_portals, portal_words, count, 0};
                id<MTLCommandBuffer> cmd = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                [enc setComputePipelineState:g_metal_ctx.pass1Pipe];
                [enc setBuffer:portalBuf offset:0 atIndex:0];
                [enc setBuffer:vertBuf offset:0 atIndex:1];
                [enc setBuffer:portalseeBuf offset:0 atIndex:2];
                [enc setBuffer:p1DescBuf[slot] offset:0 atIndex:3];
                [enc setBuffer:p1PlaneBuf[slot] offset:0 atIndex:4];
                [enc setBuffer:portalsee2HopBuf offset:0 atIndex:5];
                [enc setBytes:&pp length:sizeof(pp) atIndex:6];

                [enc dispatchThreadgroups:MTLSizeMake(count, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
                [cmd commit];
                inflight[slot] = cmd;
            }
            for (int s = 0; s < 2; ++s) {
                if (inflight[s]) {
                    [inflight[s] waitUntilCompleted];
                    if ([inflight[s] status] == MTLCommandBufferStatusError) {
                        logging::print("WARNING: VisMetal: Pass 1 GPU command failed, falling back to CPU\n");
                        g_passage_table.clear();
                        return false;
                    }
                    inflight[s] = nil;
                }
            }
        }

        // Symmetrize portalsee_2hop into portalseeBuf (reusing portalseeBuf as portalsee_sym!)
        {
            simd_uint2 dims = simd_make_uint2(total_portals, portal_words);
            id<MTLCommandBuffer> cmd = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setComputePipelineState:g_metal_ctx.symPipe];
            [enc setBuffer:portalsee2HopBuf offset:0 atIndex:0];
            [enc setBuffer:portalseeBuf offset:0 atIndex:1];
            [enc setBytes:&dims length:sizeof(dims) atIndex:2];
            const NSUInteger tgX = std::min<NSUInteger>(64, portal_words);
            const NSUInteger tgY = std::min<NSUInteger>(4, total_portals);
            [enc dispatchThreads:MTLSizeMake(portal_words, total_portals, 1)
                threadsPerThreadgroup:MTLSizeMake(tgX, tgY, 1)];
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            if ([cmd status] == MTLCommandBufferStatusError) {
                logging::print("WARNING: VisMetal: Symmetrize GPU command failed, falling back to CPU\n");
                g_passage_table.clear();
                return false;
            }
        }
        // Release portalsee2HopBuf early — portalseeBuf now holds portalsee_sym!
        portalsee2HopBuf = nil;

        const auto t2b = I_FloatTime();

        // Copy portalsee_sym into g_passage_table for instant 1-bit rejects in Full Vis & TargetChecks
        g_passage_table.portal_words_u32 = portal_words;
        g_passage_table.portalsee_sym.resize(static_cast<size_t>(total_portals) * portal_words);
        memcpy(g_passage_table.portalsee_sym.data(), [portalseeBuf contents], portalsee_bytes);
        g_passage_table.has_portalsee = true;

        // ---- Stage 2C: GPU Pass 2 (per-passage frustum culling on portalsee_sym) + Overlapped CPU SimpleFlood ----
        const uint32_t leaf_words = leafblocks_padded;
        const size_t slab_bytes = num_passages * static_cast<size_t>(leaf_words) * sizeof(uint64_t);
        const bool keep_passage_slab = (num_passages > 0 && slab_bytes <= MAX_PASSAGE_SLAB_BYTES);
        if (keep_passage_slab) {
            g_passage_table.allocate_slab(num_passages, leaf_words);
        }

        if (num_passages > 0) {
            const uint32_t batch_cap = std::min<uint32_t>(PASS2_BATCH_SIZE, static_cast<uint32_t>(num_passages));
            const size_t out_batch_bytes = static_cast<size_t>(batch_cap) * portal_words * sizeof(uint32_t);
            const size_t desc_batch_bytes = static_cast<size_t>(batch_cap) * sizeof(GpuPassageDesc);
            const size_t plane_batch_bytes =
                static_cast<size_t>(batch_cap) * MAX_GPU_FRUSTUM_PLANES * sizeof(simd_float4);

            id<MTLBuffer> outBuf[2];
            id<MTLBuffer> descBuf[2];
            id<MTLBuffer> planeBuf[2];
            for (int s = 0; s < 2; ++s) {
                outBuf[s] = [dev newBufferWithLength:out_batch_bytes options:MTLResourceStorageModeShared];
                descBuf[s] = [dev newBufferWithLength:desc_batch_bytes options:MTLResourceStorageModeShared];
                planeBuf[s] = [dev newBufferWithLength:plane_batch_bytes options:MTLResourceStorageModeShared];
                if (!outBuf[s] || !descBuf[s] || !planeBuf[s]) {
                    logging::print("WARNING: VisMetal: pass2 batch buffer allocation failed, falling back to CPU\n");
                    g_passage_table.clear();
                    return false;
                }
            }

            if (!keep_passage_slab) {
                for (uint32_t a = 0; a < total_portals; ++a) {
                    portals[a].mightsee[portals[a].leaf] = true;
                }
            }

            auto encode_batch = [&](size_t start_idx, uint32_t count, int slot) -> id<MTLCommandBuffer> {
                auto *descs = static_cast<GpuPassageDesc *>([descBuf[slot] contents]);
                auto *planes = static_cast<simd_float4 *>([planeBuf[slot] contents]);
                uint32_t p_cursor = 0;
                for (uint32_t i = 0; i < count; ++i) {
                    const PassageBuild &pb = all_passages[start_idx + i];
                    descs[i].portal_a = pb.portal_a;
                    descs[i].portal_b = pb.portal_b;
                    descs[i].plane_offset = p_cursor;
                    descs[i].plane_count = pb.plane_count;
                    memcpy(planes + p_cursor, pb.planes, pb.plane_count * sizeof(simd_float4));
                    p_cursor += pb.plane_count;
                }

                GpuPassageParams pp{total_portals, portal_words, count, 0};
                id<MTLCommandBuffer> cmd = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                [enc setComputePipelineState:g_metal_ctx.pass2Pipe];
                [enc setBuffer:portalBuf offset:0 atIndex:0];
                [enc setBuffer:vertBuf offset:0 atIndex:1];
                [enc setBuffer:portalseeBuf offset:0 atIndex:2];
                [enc setBuffer:descBuf[slot] offset:0 atIndex:3];
                [enc setBuffer:planeBuf[slot] offset:0 atIndex:4];
                [enc setBuffer:outBuf[slot] offset:0 atIndex:5];
                [enc setBytes:&pp length:sizeof(pp) atIndex:6];

                [enc dispatchThreadgroups:MTLSizeMake(count, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
                [cmd commit];
                return cmd;
            };

            const size_t num_batches = (num_passages + batch_cap - 1) / batch_cap;
            id<MTLCommandBuffer> inflight[2] = {nil, nil};

            const uint32_t count0 = static_cast<uint32_t>(std::min<size_t>(batch_cap, num_passages));
            inflight[0] = encode_batch(0, count0, 0);

            std::unique_ptr<std::mutex[]> portal_or_locks;
            if (!keep_passage_slab) {
                portal_or_locks = std::make_unique<std::mutex[]>(total_portals);
            }

            for (size_t bi = 0; bi < num_batches; ++bi) {
                const int cur_slot = static_cast<int>(bi & 1);
                const size_t start_idx = bi * batch_cap;
                const uint32_t count = static_cast<uint32_t>(std::min<size_t>(batch_cap, num_passages - start_idx));

                if (bi + 1 < num_batches) {
                    const int next_slot = static_cast<int>((bi + 1) & 1);
                    const size_t next_start = (bi + 1) * batch_cap;
                    const uint32_t next_count =
                        static_cast<uint32_t>(std::min<size_t>(batch_cap, num_passages - next_start));
                    inflight[next_slot] = encode_batch(next_start, next_count, next_slot);
                }

                [inflight[cur_slot] waitUntilCompleted];
                if ([inflight[cur_slot] status] == MTLCommandBufferStatusError) {
                    logging::print("WARNING: VisMetal: Pass 2 GPU command failed, falling back to CPU\n");
                    g_passage_table.clear();
                    return false;
                }
                inflight[cur_slot] = nil;

                const auto *batch_ps = static_cast<const uint32_t *>([outBuf[cur_slot] contents]);

                if (keep_passage_slab) {
                    tbb::parallel_for(tbb::blocked_range<uint32_t>(0u, count), [&](const tbb::blocked_range<uint32_t> &r) {
                        thread_local std::vector<uint32_t> flood_stack;
                        for (uint32_t lp = r.begin(); lp < r.end(); ++lp) {
                            const size_t global_p = start_idx + lp;
                            const uint32_t b = all_passages[global_p].portal_b;
                            uint64_t *dst = g_passage_table.mightsee_slab + global_p * leaf_words;
                            FastSimpleFlood(static_cast<uint32_t>(portals[b].leaf),
                                batch_ps + static_cast<size_t>(lp) * portal_words, leaf_edge_off.data(),
                                leaf_edges.data(), dst, flood_stack);
                        }
                    });
                } else {
                    tbb::parallel_for(tbb::blocked_range<uint32_t>(0u, count), [&](const tbb::blocked_range<uint32_t> &r) {
                        thread_local std::vector<uint32_t> flood_stack;
                        thread_local std::vector<uint64_t> tmp_bits;
                        if (tmp_bits.size() != leaf_words) {
                            tmp_bits.assign(leaf_words, 0);
                        }
                        for (uint32_t lp = r.begin(); lp < r.end(); ++lp) {
                            std::memset(tmp_bits.data(), 0, leaf_words * sizeof(uint64_t));
                            const size_t global_p = start_idx + lp;
                            const uint32_t a = all_passages[global_p].portal_a;
                            const uint32_t b = all_passages[global_p].portal_b;
                            FastSimpleFlood(static_cast<uint32_t>(portals[b].leaf),
                                batch_ps + static_cast<size_t>(lp) * portal_words, leaf_edge_off.data(),
                                leaf_edges.data(), tmp_bits.data(), flood_stack);
                            std::lock_guard<std::mutex> lk(portal_or_locks[a]);
                            uint64_t *dst = portals[a].mightsee.data();
                            for (uint32_t w = 0; w < leaf_words; ++w) {
                                dst[w] |= tmp_bits[w];
                            }
                        }
                    });
                }
            }
        }

        // Reduce per-passage mightsee into each portal A's mightsee
        const size_t num_blocks = (static_cast<size_t>(portalleafs) + leafbits_t::mask) >> leafbits_t::shift;
        if (keep_passage_slab) {
            tbb::parallel_for(tbb::blocked_range<uint32_t>(0u, total_portals), [&](const tbb::blocked_range<uint32_t> &r) {
                for (uint32_t a = r.begin(); a < r.end(); ++a) {
                    visportal_t &p = portals[a];
                    uint64_t *dst = p.mightsee.data();
                    p.mightsee[p.leaf] = true;
                    const uint32_t beg = g_passage_table.portal_offset[a];
                    const uint32_t end = g_passage_table.portal_offset[a + 1];
                    for (uint32_t pid = beg; pid < end; ++pid) {
                        const uint64_t *src = g_passage_table.mightsee_slab + static_cast<size_t>(pid) * leaf_words;
                        for (size_t w = 0; w < num_blocks; ++w) {
                            dst[w] |= src[w];
                        }
                    }
                }
            });
            g_passage_table.active = true;
        } else {
            for (uint32_t a = 0; a < total_portals; ++a) {
                portals[a].mightsee[portals[a].leaf] = true;
            }
            g_passage_table.clear_slab();
            g_passage_table.active = false;
        }

        // ---- Stage 2D: Leaf-level symmetry pruning (L1 sees L2 iff L2 sees L1) ----
        // Build union leaf_might[L] and its symmetric intersection sym_leaf[L].
        const size_t nl = static_cast<size_t>(portalleafs);
        std::vector<uint64_t> leaf_might(nl * num_blocks, 0);
        tbb::parallel_for(tbb::blocked_range<size_t>(0, nl), [&](const tbb::blocked_range<size_t> &r) {
            for (size_t l = r.begin(); l < r.end(); ++l) {
                uint64_t *dst = leaf_might.data() + l * num_blocks;
                dst[l >> 6] |= (uint64_t(1) << (l & 63));
                for (const visportal_t *p : leafs[l].portals) {
                    const uint64_t *src = p->mightsee.data();
                    for (size_t w = 0; w < num_blocks; ++w) {
                        dst[w] |= src[w];
                    }
                }
            }
        });

        std::vector<uint64_t> sym_leaf(nl * num_blocks, 0);
        tbb::parallel_for(tbb::blocked_range<size_t>(0, nl), [&](const tbb::blocked_range<size_t> &r) {
            for (size_t l = r.begin(); l < r.end(); ++l) {
                const uint64_t *row = leaf_might.data() + l * num_blocks;
                uint64_t *out = sym_leaf.data() + l * num_blocks;
                const size_t lw = l >> 6;
                const uint64_t lbit = uint64_t(1) << (l & 63);
                for (size_t w = 0; w < num_blocks; ++w) {
                    uint64_t bits = row[w];
                    uint64_t keep = 0;
                    while (bits) {
                        const int bit = std::countr_zero(bits);
                        bits &= (bits - 1);
                        const size_t m = (w << 6) + static_cast<size_t>(bit);
                        if (m < nl && (leaf_might[m * num_blocks + lw] & lbit) != 0) {
                            keep |= (uint64_t(1) << bit);
                        }
                    }
                    out[w] = keep;
                }
            }
        });

        // Apply symmetric leaf mask to every portal's mightsee AND every passage's mightsee_slab, then count nummightsee
        tbb::parallel_for(tbb::blocked_range<uint32_t>(0u, total_portals), [&](const tbb::blocked_range<uint32_t> &r) {
            for (uint32_t a = r.begin(); a < r.end(); ++a) {
                visportal_t &p = portals[a];
                const size_t src_leaf = static_cast<size_t>(portals[a ^ 1u].leaf);
                const uint64_t *smask = sym_leaf.data() + src_leaf * num_blocks;
                uint64_t *dst = p.mightsee.data();
                uint32_t cnt = 0;
                for (size_t w = 0; w < num_blocks; ++w) {
                    dst[w] &= smask[w];
                    cnt += static_cast<uint32_t>(std::popcount(dst[w]));
                }
                p.nummightsee = static_cast<int>(cnt);

                if (g_passage_table.active) {
                    const uint32_t beg = g_passage_table.portal_offset[a];
                    const uint32_t end = g_passage_table.portal_offset[a + 1];
                    for (uint32_t pid = beg; pid < end; ++pid) {
                        uint64_t *psrc = g_passage_table.mightsee_slab + static_cast<size_t>(pid) * leaf_words;
                        for (size_t w = 0; w < num_blocks; ++w) {
                            psrc[w] &= smask[w];
                        }
                    }
                }
            }
        });

        const auto t3 = I_FloatTime();
        uint64_t total_might = 0;
        for (uint32_t a = 0; a < total_portals; ++a) {
            total_might += static_cast<uint64_t>(portals[a].nummightsee);
        }
        logging::print(
            "VisMetal: BaseVis {:.3f}s, Frustums {:.3f}s, Pass1+Sym {:.3f}s, Pass2+Flood ({} passages) {:.3f}s (avg mightsee: {:.1f}, slab: {})\n",
            duration_cast<duration>(t1 - t0).count(), duration_cast<duration>(t2 - t1).count(),
            duration_cast<duration>(t2b - t2).count(), num_passages, duration_cast<duration>(t3 - t2b).count(),
            static_cast<double>(total_might) / static_cast<double>(total_portals),
            g_passage_table.active ? "active" : "disabled");
    }

    return true;
}
