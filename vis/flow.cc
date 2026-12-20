#include <vis/vis.hh>
#include <vis/vis_metal.hh>
#include <vis/leafbits.hh>
#include <common/log.hh>
#include <common/parallel.hh>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <vector>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define VIS_HAVE_NEON 1
#else
#define VIS_HAVE_NEON 0
#endif

vis_passage_table_t g_passage_table;

namespace
{

// Per-thread reusable scratch buffers (eliminates hundreds of millions of heap alloc/free calls)
struct vis_thread_scratch_t
{
    uint64_t *slab = nullptr;
    size_t slab_stride = 0; // padded qwords per depth level (always even for 128-bit NEON)
    size_t slab_depth_cap = 0;

    leafbits_t target_local;
    leafbits_t portalbits_a;
    leafbits_t portalbits_b;
    leafbits_t base_portalsee;

    ~vis_thread_scratch_t()
    {
        if (slab) {
            ::operator delete(slab, std::align_val_t{16});
        }
    }

    uint64_t *ensure_depth(size_t depth, size_t stride)
    {
        if (slab_stride != stride || depth >= slab_depth_cap) {
            size_t new_cap = std::max<size_t>(64, slab_depth_cap * 2);
            while (new_cap <= depth) {
                new_cap *= 2;
            }
            uint64_t *new_slab =
                static_cast<uint64_t *>(::operator new(new_cap * stride * sizeof(uint64_t), std::align_val_t{16}));
            if (slab && slab_stride == stride) {
                memcpy(new_slab, slab, slab_depth_cap * stride * sizeof(uint64_t));
            }
            if (slab) {
                ::operator delete(slab, std::align_val_t{16});
            }
            slab = new_slab;
            slab_stride = stride;
            slab_depth_cap = new_cap;
        }
        return slab + depth * stride;
    }
};

thread_local vis_thread_scratch_t tls_scratch;

inline bool BitTest(const uint64_t *bits, size_t idx)
{
    return (bits[idx >> leafbits_t::shift] & (uint64_t(1) << (idx & leafbits_t::mask))) != 0;
}

inline void BitSet(uint64_t *bits, size_t idx)
{
    bits[idx >> leafbits_t::shift] |= (uint64_t(1) << (idx & leafbits_t::mask));
}

// Compute active non-zero word range [first_word, end_word) aligned to even boundaries when using NEON
inline void ComputeActiveRange(const uint64_t *bits, uint32_t num_words, uint32_t &first_w, uint32_t &end_w)
{
    uint32_t f = 0;
    while (f < num_words && bits[f] == 0) {
        ++f;
    }
    uint32_t e = num_words;
    while (e > f && bits[e - 1] == 0) {
        --e;
    }
    first_w = f;
    end_w = e;
}

// Vectorized: might[j] = prev[j] & test[j]; returns true if any (might[j] & ~vis[j]) != 0,
// tracks tight active [out_first, out_end) non-zero word range of `might`,
// and sets `only_target` = true if the ONLY unseen bit in (might & ~vis) is `target_leaf`.
inline bool BitsetAndCheckNew(const uint64_t *__restrict prev, const uint64_t *__restrict test,
    const uint64_t *__restrict vis, uint64_t *__restrict might, uint32_t first_w, uint32_t end_w,
    uint32_t target_word, uint64_t target_bit, uint32_t &out_first, uint32_t &out_end, bool &only_target)
{
    uint64_t more = 0;
    uint32_t i = first_w;

#if VIS_HAVE_NEON
    if ((i & 1u) && i < end_w) {
        const uint64_t m = prev[i] & test[i];
        might[i] = m;
        more |= (m & ~vis[i]);
        ++i;
    }
    uint64x2_t vmore = vdupq_n_u64(0);
    for (; i + 1u < end_w; i += 2) {
        uint64x2_t vp = vld1q_u64(prev + i);
        uint64x2_t vt = vld1q_u64(test + i);
        uint64x2_t vv = vld1q_u64(vis + i);
        uint64x2_t vm = vandq_u64(vp, vt);
        vst1q_u64(might + i, vm);
        vmore = vorrq_u64(vmore, vbicq_u64(vm, vv));
    }
    more |= vgetq_lane_u64(vmore, 0) | vgetq_lane_u64(vmore, 1);
#endif
    for (; i < end_w; ++i) {
        const uint64_t m = prev[i] & test[i];
        might[i] = m;
        more |= (m & ~vis[i]);
    }

    if (!more) {
        return false;
    }

    // Fast check: is target_leaf the ONLY unseen bit? (If more has >1 bit set, or its single bit != target_bit, skip!)
    only_target = false;
    if (more == target_bit && target_word >= first_w && target_word < end_w &&
        ((might[target_word] & ~vis[target_word]) & target_bit) != 0) {
        // Verify no other word had target_bit set in (might[j] & ~vis[j])
        bool other = false;
        for (uint32_t j = first_w; j < end_w; ++j) {
            if (j != target_word && (might[j] & ~vis[j]) != 0) {
                other = true;
                break;
            }
        }
        if (!other) {
            only_target = true;
            out_first = target_word;
            out_end = target_word + 1u;
            return true;
        }
    }

    uint32_t f = first_w;
    while (f < end_w && might[f] == 0) {
        ++f;
    }
    uint32_t e = end_w;
    while (e > f && might[e - 1] == 0) {
        --e;
    }
    out_first = f;
    out_end = e;
    return true;
}

// Vectorized 3-way AND: might[j] = prev[j] & test[j] & passage[j]; checks (might[j] & ~vis[j]) != 0
inline bool BitsetAnd3CheckNew(const uint64_t *__restrict prev, const uint64_t *__restrict test,
    const uint64_t *__restrict passage, const uint64_t *__restrict vis, uint64_t *__restrict might, uint32_t first_w,
    uint32_t end_w, uint32_t target_word, uint64_t target_bit, uint32_t &out_first, uint32_t &out_end,
    bool &only_target)
{
    uint64_t more = 0;
    uint32_t i = first_w;

#if VIS_HAVE_NEON
    if ((i & 1u) && i < end_w) {
        const uint64_t m = prev[i] & test[i] & passage[i];
        might[i] = m;
        more |= (m & ~vis[i]);
        ++i;
    }
    uint64x2_t vmore = vdupq_n_u64(0);
    for (; i + 1u < end_w; i += 2) {
        uint64x2_t vp = vld1q_u64(prev + i);
        uint64x2_t vt = vld1q_u64(test + i);
        uint64x2_t vpm = vld1q_u64(passage + i);
        uint64x2_t vv = vld1q_u64(vis + i);
        uint64x2_t vm = vandq_u64(vandq_u64(vp, vt), vpm);
        vst1q_u64(might + i, vm);
        vmore = vorrq_u64(vmore, vbicq_u64(vm, vv));
    }
    more |= vgetq_lane_u64(vmore, 0) | vgetq_lane_u64(vmore, 1);
#endif
    for (; i < end_w; ++i) {
        const uint64_t m = prev[i] & test[i] & passage[i];
        might[i] = m;
        more |= (m & ~vis[i]);
    }

    if (!more) {
        return false;
    }

    only_target = false;
    if (more == target_bit && target_word >= first_w && target_word < end_w &&
        ((might[target_word] & ~vis[target_word]) & target_bit) != 0) {
        bool other = false;
        for (uint32_t j = first_w; j < end_w; ++j) {
            if (j != target_word && (might[j] & ~vis[j]) != 0) {
                other = true;
                break;
            }
        }
        if (!other) {
            only_target = true;
            out_first = target_word;
            out_end = target_word + 1u;
            return true;
        }
    }

    uint32_t f = first_w;
    while (f < end_w && might[f] == 0) {
        ++f;
    }
    uint32_t e = end_w;
    while (e > f && might[e - 1] == 0) {
        --e;
    }
    out_first = f;
    out_end = e;
    return true;
}

inline unsigned BitsetPopcountRange(const uint64_t *__restrict bits, uint32_t first_w, uint32_t end_w)
{
    unsigned count = 0;
    uint32_t i = first_w;
#if VIS_HAVE_NEON
    if ((i & 1u) && i < end_w) {
        count += static_cast<unsigned>(std::popcount(bits[i++]));
    }
    uint32_t pairs = (end_w - i) >> 1;
    while (pairs > 0) {
        // Accumulate up to 16 vector pairs (max 16 * 8 = 128 per byte lane, no overflow)
        const uint32_t chunk = std::min<uint32_t>(pairs, 16u);
        uint8x16_t acc = vdupq_n_u8(0);
        for (uint32_t c = 0; c < chunk; ++c, i += 2) {
            uint8x16_t v = vreinterpretq_u8_u64(vld1q_u64(bits + i));
            acc = vaddq_u8(acc, vcntq_u8(v));
        }
        count += static_cast<unsigned>(vaddlvq_u8(acc));
        pairs -= chunk;
    }
#endif
    for (; i < end_w; ++i) {
        count += static_cast<unsigned>(std::popcount(bits[i]));
    }
    return count;
}

} // namespace

/*
  ==============
  ClipToSeparators

  Source, pass, and target are an ordering of portals.

  Generates separating planes candidates by taking two points from source and
  one point from pass, and clips target by them.

  If target is totally clipped away, that portal can not be seen through.

  Normal clip keeps target on the same side as pass, which is correct
  if the order goes source, pass, target. If the order goes pass,
  source, target then we flip the clipping plane. Test levels 0 and 2
  use the 'normal', while 1 and 3 require the separating plane flip.
  ==============
*/
static void ClipToSeparators(visstats_t &stats, const viswinding_t *source, const qplane3d src_pl,
    const viswinding_t *pass, viswinding_t *&target, unsigned int test, pstack_t &stack)
{
    const size_t src_n = source->size();
    const size_t pass_n = pass->size();

    // Precompute which side of src_pl each pass vertex lies on ONCE (not src_n times)
    int8_t pass_side[MAX_WINDING];
    bool any_non_on = false;
    for (size_t j = 0; j < pass_n; ++j) {
        const double d = src_pl.distance_to(pass->at(j));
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

    // check all combinations
    for (size_t i = 0; i < src_n; i++) {
        const size_t l = (i + 1 == src_n) ? 0 : (i + 1);
        const qvec3d &si = source->at(i);
        const qvec3d v1 = source->at(l) - si;

        // find a vertex of pass that makes a plane that puts all of the
        // vertexes of pass on the front side and all of the vertexes of
        // source on the back side
        for (size_t j = 0; j < pass_n; j++) {
            const int8_t side = pass_side[j];
            if (side == 0) {
                continue; // Point lies in source plane
            }

            const qvec3d &pj = pass->at(j);
            const qvec3d v2 = pj - si;
            qvec3d n = qv::cross(v1, v2);
            const double len_sq = qv::length2(n);

            // If points don't make a valid plane, skip it.
            if (len_sq < VIS_ON_EPSILON)
                continue;

            // Flip the normal if the source portal is backwards
            if (side < 0) {
                n = -n;
            }

            // Defer sqrt(len_sq) until AFTER the pass-vertex half-space test succeeds!
            const double ref_dot = qv::dot(pj, n);
            const double eps2_len = EPS_SQ * len_sq;

            // Convex-polygon 2-neighbor fast path:
            // Because `pass` is convex, test j_next and j_prev FIRST:
            // - If either is < -eps -> reject in 1-2 dots!
            // - If BOTH are > +eps -> ALL vertices of the convex polygon are strictly > 0!
            //   (Skip the full k-loop completely!)
            const size_t j_next = (j + 1 == pass_n) ? 0 : (j + 1);
            const double d_next = qv::dot(pass->at(j_next), n) - ref_dot;
            if (d_next < 0.0 && d_next * d_next > eps2_len) {
                continue;
            }
            const size_t j_prev = (j == 0) ? (pass_n - 1) : (j - 1);
            const double d_prev = qv::dot(pass->at(j_prev), n) - ref_dot;
            if (d_prev < 0.0 && d_prev * d_prev > eps2_len) {
                continue;
            }

            if (!(d_next > 0.0 && d_next * d_next > eps2_len && d_prev > 0.0 && d_prev * d_prev > eps2_len)) {
                int count = 0;
                size_t k = 0;
                for (; k < pass_n; k++) {
                    if (k == j)
                        continue;
                    const double d = qv::dot(pass->at(k), n) - ref_dot;
                    if (d < 0.0) {
                        if (d * d > eps2_len)
                            break;
                    } else if (d * d > eps2_len) {
                        ++count;
                    }
                }
                if (k != pass_n)
                    continue; // points on negative side, not a separating plane
                if (!count)
                    continue; // planar with separating plane
            }

            // For non-cached tests (2 & 3), run unnormalized bounding-sphere check BEFORE sqrt+div!
            if (test >= 2) {
                double d_org = qv::dot(target->origin, n) - ref_dot;
                if (test & 1) {
                    d_org = -d_org;
                }
                const double r2_len = (target->radius * target->radius) * len_sq;
                if (d_org * d_org > r2_len) {
                    if (d_org < 0.0) {
                        FreeStackWinding(target, stack);
                        return; // target sphere completely behind separator
                    }
                    break; // target sphere completely in front -> no clip needed, skip sqrt+div!
                }
            }

            // Separating plane confirmed — normalize now
            const double inv_len = 1.0 / std::sqrt(len_sq);
            qplane3d sep;
            sep.normal = n * inv_len;
            sep.dist = ref_dot * inv_len;

            // flip the normal if we want the back side (tests 1 and 3)
            if (test & 1) {
                sep = -sep;
            }

            /* Cache separating planes for tests 0, 1 */
            if (test < 2) {
                if (stack.numseparators[test] == MAX_SEPARATORS)
                    FError("MAX_SEPARATORS");
                stack.separators[test][stack.numseparators[test]] = sep;
                stack.numseparators[test]++;
            }

            if (target) {
                target = ClipStackWinding(stats, target, stack, sep);
                if (!target && test >= 2)
                    return; // target is not visible
            }

            break;
        }
    }
}

static inline int CheckStack(leaf_t *leaf, threaddata_t *thread)
{
    for (pstack_t *p = thread->pstack_head.next; p; p = p->next)
        if (p->leaf == leaf)
            return 1;
    return 0;
}

enum class vistest_action
{
    action_continue,
    action_pass
};

// Tests 0 & 1 only clip stack.pass — run BEFORE clipping prevstack->source!
static inline vistest_action VisTestsPass(
    visstats_t &stats, pstack_t &stack, const pstack_t *const head, const pstack_t *const prevstack)
{
    const int level = vis_options.level.value();

    /* TEST 0 :: source -> pass -> target */
    if (level > 0) {
        if (stack.separators_cached[0]) {
            for (int j = 0; j < stack.numseparators[0]; j++) {
                stack.pass = ClipStackWinding(stats, stack.pass, stack, stack.separators[0][j]);
                if (!stack.pass)
                    return vistest_action::action_continue;
            }
        } else {
            /* Using prevstack source for separator cache correctness */
            ClipToSeparators(stats, prevstack->source, head->portalplane, prevstack->pass, stack.pass, 0, stack);
            stack.separators_cached[0] = true;
            if (!stack.pass)
                return vistest_action::action_continue;
        }
    }

    /* TEST 1 :: pass -> source -> target */
    if (level > 1) {
        if (stack.separators_cached[1]) {
            for (int j = 0; j < stack.numseparators[1]; j++) {
                stack.pass = ClipStackWinding(stats, stack.pass, stack, stack.separators[1][j]);
                if (!stack.pass)
                    return vistest_action::action_continue;
            }
        } else {
            /* Using prevstack source for separator cache correctness */
            ClipToSeparators(stats, prevstack->pass, prevstack->portalplane, prevstack->source, stack.pass, 1, stack);
            stack.separators_cached[1] = true;
            if (!stack.pass)
                return vistest_action::action_continue;
        }
    }

    return vistest_action::action_pass;
}

// Tests 2 & 3 clip stack.source (only run if stack.pass survived Tests 0 & 1 and stack.source survived backplane)
static inline vistest_action VisTestsSource(
    visstats_t &stats, pstack_t &stack, const pstack_t *const prevstack)
{
    const int level = vis_options.level.value();

    /* TEST 2 :: target -> pass -> source */
    if (level > 2) {
        ClipToSeparators(stats, stack.pass, stack.portalplane, prevstack->pass, stack.source, 2, stack);
        if (!stack.source) {
            FreeStackWinding(stack.pass, stack);
            return vistest_action::action_continue;
        }
    }

    /* TEST 3 :: pass -> target -> source */
    if (level > 3) {
        ClipToSeparators(stats, prevstack->pass, prevstack->portalplane, stack.pass, stack.source, 3, stack);
        if (!stack.source) {
            FreeStackWinding(stack.pass, stack);
            return vistest_action::action_continue;
        }
    }

    return vistest_action::action_pass;
}

/*
  ==================
  TargetChecks

  Filter mightsee by clipping against surviving candidate portals.
  Iterates sparsely over set bits of prevstack->mightsee via leaf.incoming_portals
  instead of scanning all 2*numportals.
  ==================
*/
static unsigned TargetChecks(visstats_t &stats, const pstack_t *const head, pstack_t *const prevstack,
    leafbits_t &prevportalbits, leafbits_t &portalbits)
{
    if (prevstack->pass == nullptr) {
        return 0;
    }

    pstack_t stack;
    unsigned numchecks = 0;

    stack.next = nullptr;
    stack.leaf = nullptr;
    stack.portal = nullptr;
    stack.numseparators[0] = 0;
    stack.numseparators[1] = 0;
    stack.separators_cached[0] = false;
    stack.separators_cached[1] = false;

    for (size_t i = 0; i < STACK_WINDINGS; i++)
        stack.windings_used[i] = false;

    auto &local = tls_scratch.target_local;
    if (local.size() != static_cast<size_t>(portalleafs)) {
        local.resize(portalleafs);
    } else {
        // Only clear the active word range that prevstack->mightsee could touch
        const uint32_t fw = prevstack->might_first_word;
        const uint32_t ew = prevstack->might_end_word;
        if (ew > fw) {
            memset(local.data() + fw, 0, (ew - fw) * sizeof(uint64_t));
        }
    }

    uint64_t *const local_bits = local.data();
    const uint64_t *const prev_might = prevstack->mightsee;
    const uint32_t first_w = prevstack->might_first_word;
    const uint32_t end_w = prevstack->might_end_word;
    visportal_t *const portals_base = portals.data();
    const bool use_portalsee = g_passage_table.has_portalsee;
    const uint32_t prev_portal_idx =
        (use_portalsee && prevstack->portal) ? static_cast<uint32_t>(prevstack->portal - portals_base) : 0u;
    const uint32_t head_portal_idx =
        (use_portalsee && head->portal) ? static_cast<uint32_t>(head->portal - portals_base) : 0u;

    // Iterate sparsely over ONLY the set leafs in prevstack->mightsee
    for (uint32_t w = first_w; w < end_w; ++w) {
        uint64_t word = prev_might[w];
        while (word) {
            const int bit = std::countr_zero(word);
            word &= (word - 1);
            const uint32_t leafnum = (w << leafbits_t::shift) + static_cast<uint32_t>(bit);
            const auto &incoming = leafs[leafnum].incoming_portals;
            const size_t inc_n = incoming.size();

            for (size_t idx = 0; idx < inc_n; ++idx) {
                const uint32_t i = incoming[idx];
                if (!prevportalbits[i])
                    continue;
                if (use_portalsee && i != prev_portal_idx && i != head_portal_idx &&
                    !g_passage_table.portal_can_see(prev_portal_idx, i))
                    continue;

                visportal_t *p = &portals_base[i];

                // get plane of portal, point normal into the neighbor leaf
                stack.portalplane = p->plane;
                const qplane3d backplane = -p->plane;

                if (qv::epsilonEqual(prevstack->portalplane.normal, backplane.normal, VIS_EQUAL_EPSILON))
                    continue; // can't go out a coplanar face

                numchecks++;
                stack.portal = p;

                /* Clip any part of the target portal behind the source portal */
                stack.pass = ClipStackWinding(stats, p->winding.get(), stack, head->portalplane);
                if (!stack.pass)
                    continue;

                /* Clip any part of the target portal behind the pass portal */
                stack.pass = ClipStackWinding(stats, stack.pass, stack, prevstack->portalplane);
                if (!stack.pass)
                    continue;

                /* Clip any part of the source portal in front of the target portal */
                stack.source = ClipStackWinding(stats, prevstack->source, stack, backplane);
                if (!stack.source) {
                    FreeStackWinding(stack.pass, stack);
                    continue;
                }

                if (VisTestsPass(stats, stack, head, prevstack) == vistest_action::action_continue) {
                    FreeStackWinding(stack.source, stack);
                    continue;
                }

                if (VisTestsSource(stats, stack, prevstack) == vistest_action::action_continue)
                    continue;

                // mark leaf visible
                BitSet(local_bits, leafnum);

                // mark portal visible and inherit remaining incoming portal visibilities for this leaf
                portalbits[i] = true;
                for (size_t rem = idx + 1; rem < inc_n; ++rem) {
                    const uint32_t j = incoming[rem];
                    if (prevportalbits[j]) {
                        portalbits[j] = true;
                    }
                }

                FreeStackWinding(stack.source, stack);
                FreeStackWinding(stack.pass, stack);
                break; // leafnum passed; move on to next set bit
            }
        }
    }

    // Copy filtered result back to prevstack->mightsee and tighten active word range
    if (end_w > first_w) {
        memcpy(prevstack->mightsee + first_w, local_bits + first_w, (end_w - first_w) * sizeof(uint64_t));
        uint32_t nf = first_w;
        while (nf < end_w && prevstack->mightsee[nf] == 0) {
            ++nf;
        }
        uint32_t ne = end_w;
        while (ne > nf && prevstack->mightsee[ne - 1] == 0) {
            --ne;
        }
        prevstack->might_first_word = nf;
        prevstack->might_end_word = ne;
    }

    return numchecks;
}

/*
  ==================
  IterativeTargetChecks

  Retrace the path and reduce mightsee by clipping the targets directly
  ==================
*/
static unsigned IterativeTargetChecks(visstats_t &stats, pstack_t *const head)
{
    unsigned numchecks = 0;
    const size_t total_portals = static_cast<size_t>(numportals) * 2;

    auto &portalbits = tls_scratch.portalbits_a;
    auto &nextportalbits = tls_scratch.portalbits_b;
    if (portalbits.size() != total_portals || nextportalbits.size() != total_portals) {
        portalbits.resize(total_portals);
        nextportalbits.resize(total_portals);
    }
    if (g_passage_table.has_portalsee && head->portal) {
        const uint32_t head_idx = static_cast<uint32_t>(head->portal - portals.data());
        portalbits.clear();
        memcpy(portalbits.data(), g_passage_table.portalsee_row(head_idx),
            static_cast<size_t>(g_passage_table.portal_words_u32) * sizeof(uint32_t));
        portalbits[head_idx] = true;
    } else {
        portalbits.setall();
    }

    for (pstack_t *stack = head; stack; stack = stack->next) {
        if (stack->did_targetchecks)
            continue;

        if (stack->pass != nullptr) {
            nextportalbits.clear();
            numchecks += TargetChecks(stats, head, stack, portalbits, nextportalbits);
            std::swap(portalbits, nextportalbits);
        }

        if (stack->next) {
            pstack_t *next = stack->next;
            uint64_t *nextsee = next->mightsee;
            const uint64_t *mightsee = stack->mightsee;
            const uint32_t nf = next->might_first_word;
            const uint32_t ne = next->might_end_word;
            const uint32_t sf = stack->might_first_word;
            const uint32_t se = stack->might_end_word;

            // Zero out any words outside [sf, se)
            for (uint32_t i = nf; i < std::min(ne, sf); ++i)
                nextsee[i] = 0;
            const uint32_t lo = std::max(nf, sf);
            const uint32_t hi = std::min(ne, se);
            for (uint32_t i = lo; i < hi; ++i)
                nextsee[i] &= mightsee[i];
            for (uint32_t i = std::max(nf, se); i < ne; ++i)
                nextsee[i] = 0;

            uint32_t new_f = lo;
            while (new_f < hi && nextsee[new_f] == 0)
                ++new_f;
            uint32_t new_e = hi;
            while (new_e > new_f && nextsee[new_e - 1] == 0)
                --new_e;
            next->might_first_word = new_f;
            next->might_end_word = new_e;
        }

        // mark done
        stack->did_targetchecks = true;
        stack->num_expected_targetchecks = 0;
    }

    return numchecks;
}

/*
  ==================
  RecursiveLeafFlow

  Flood fill through the leafs
  If src_portal is NULL, this is the originating leaf
  ==================
*/
static void RecursiveLeafFlow(int leafnum, threaddata_t *thread, pstack_t &prevstack, size_t depth)
{
    pstack_t stack;

    ++thread->stats.c_chains;

    leaf_t *leaf = &leafs[leafnum];

    /*
     * Check we haven't recursed into a leaf already on the stack
     */
    if (CheckStack(leaf, thread)) {
        logging::funcprint("WARNING: recursion on leaf {}\n", leafnum);
        return;
    }

    // mark the leaf as visible
    if (!thread->leafvis[leafnum]) {
        thread->leafvis[leafnum] = true;
        thread->base->numcansee++;
    }

    const double target_ratio = vis_options.targetratio.value();

    // check all target portals instead of just neighbor portals, if the time is right
    if (target_ratio > 0.0 && prevstack.num_expected_targetchecks > 0 &&
        thread->numsteps * target_ratio >= thread->numtargetchecks + prevstack.num_expected_targetchecks) {
        unsigned num_actual_targetchecks = IterativeTargetChecks(thread->stats, &thread->pstack_head);
        thread->stats.c_targetcheck += num_actual_targetchecks;
        thread->numtargetchecks += num_actual_targetchecks;
        // prevstack.num_expected_targetchecks is zero now
    }

    prevstack.next = &stack;

    stack.next = nullptr;
    stack.leaf = leaf;
    stack.portal = nullptr;
    stack.numseparators[0] = 0;
    stack.numseparators[1] = 0;
    stack.separators_cached[0] = false;
    stack.separators_cached[1] = false;

    for (size_t i = 0; i < STACK_WINDINGS; i++)
        stack.windings_used[i] = false;

    const size_t stride = leafblocks_padded;
    // Acquire zero-alloc scratch bitset from per-thread slab (note: if deeper recursion reallocates slab,
    // we refresh stack.mightsee via depth after recursive calls, or only use prevstack.mightsee while untouched;
    // since RecursiveLeafFlow never reads prevstack.mightsee after recursing when slab could grow, wait:
    // IterativeTargetChecks traverses the stack chain! So pre-reserve depth >= 256 or store offset!)
    // Actually, IterativeTargetChecks walks head->next->mightsee, so pointers must stay valid if slab grows!
    // Pre-sizing slab to `portalleafs`? No, max recursion depth <= min(portalleafs, 512) in practice;
    // if depth >= cap, we fix up pointers along thread->pstack_head chain in 5 lines!
    if (depth >= tls_scratch.slab_depth_cap || tls_scratch.slab_stride != stride) {
        tls_scratch.ensure_depth(depth, stride);
        // Rebase all stack.mightsee pointers on the active call stack (skip head which points to p->mightsee)
        size_t d = 0;
        for (pstack_t *s = thread->pstack_head.next; s && s != &stack; s = s->next, ++d) {
            s->mightsee = tls_scratch.slab + d * stride;
        }
    }
    stack.mightsee = tls_scratch.slab + depth * stride;

    const uint64_t *const vis = thread->leafvis.data();
    const bool use_passages = g_passage_table.active;
    const bool use_portalsee = g_passage_table.has_portalsee;
    const visportal_t *const portals_base = portals.data();
    const uint32_t head_portal_idx =
        (use_portalsee && thread->pstack_head.portal) ? static_cast<uint32_t>(thread->pstack_head.portal - portals_base)
                                                      : 0u;
    const uint32_t prev_portal_idx =
        ((use_passages || use_portalsee) && prevstack.portal) ? static_cast<uint32_t>(prevstack.portal - portals_base)
                                                              : 0u;

    // check all portals for flowing into other leafs
    for (visportal_t *p : leaf->portals) {
        const uint32_t prev_fw = prevstack.might_first_word;
        const uint32_t prev_ew = prevstack.might_end_word;
        const uint32_t target_leaf = static_cast<uint32_t>(p->leaf);
        const uint32_t target_word = target_leaf >> leafbits_t::shift;
        if (target_word < prev_fw || target_word >= prev_ew || !BitTest(prevstack.mightsee, target_leaf)) {
            thread->stats.c_leafskip++;
            continue; // can't possibly see it
        }

        const uint32_t cur_portal_idx =
            (use_passages || use_portalsee) ? static_cast<uint32_t>(p - portals_base) : 0u;
        if (use_portalsee) {
            if (!g_passage_table.portal_can_see(head_portal_idx, cur_portal_idx)) {
                thread->stats.c_portalskip++;
                continue;
            }
            if (prevstack.portal && prev_portal_idx != head_portal_idx &&
                !g_passage_table.portal_can_see(prev_portal_idx, cur_portal_idx)) {
                thread->stats.c_portalskip++;
                continue;
            }
        }

        const uint64_t *passage_might = nullptr;
        if (use_passages && prevstack.portal) {
            passage_might = g_passage_table.lookup(prev_portal_idx, cur_portal_idx);
            if (!passage_might) {
                thread->stats.c_portalskip++;
                continue;
            }
        }

        const uint64_t *test;

        // if the portal can't see anything we haven't already seen, skip it
        if (p->status == pstat_done) {
            thread->stats.c_vistest++;
            test = p->visbits.data();
        } else {
            thread->stats.c_mighttest++;
            test = p->mightsee.data();
        }

        uint32_t cur_fw = 0, cur_ew = 0;
        bool only_target = false;
        const uint64_t target_bit = uint64_t(1) << (target_leaf & leafbits_t::mask);
        const bool has_more =
            passage_might
                ? BitsetAnd3CheckNew(prevstack.mightsee, test, passage_might, vis, stack.mightsee, prev_fw, prev_ew,
                      target_word, target_bit, cur_fw, cur_ew, only_target)
                : BitsetAndCheckNew(prevstack.mightsee, test, vis, stack.mightsee, prev_fw, prev_ew, target_word,
                      target_bit, cur_fw, cur_ew, only_target);
        if (!has_more) {
            // can't see anything new
            thread->stats.c_portalskip++;
            continue;
        }
        stack.might_first_word = cur_fw;
        stack.might_end_word = cur_ew;

        stack.did_targetchecks = false;
        stack.num_expected_targetchecks = 0;

        // calculate num_expected_targetchecks only if we're using it and will recurse
        if (target_ratio > 0.0 && !only_target) {
            stack.num_expected_targetchecks =
                prevstack.num_expected_targetchecks + BitsetPopcountRange(stack.mightsee, cur_fw, cur_ew);
        }

        // get plane of portal, point normal into the neighbor leaf
        stack.portalplane = p->plane;
        const qplane3d backplane = -p->plane;

        if (qv::epsilonEqual(prevstack.portalplane.normal, backplane.normal, VIS_EQUAL_EPSILON))
            continue; // can't go out a coplanar face

        thread->numsteps++;
        thread->stats.c_portalcheck++;

        stack.portal = p;
        stack.next = nullptr;

        /*
         * Testing visibility of a target portal, from a source portal,
         * looking through a pass portal.
         *
         *    source portal  =>  pass portal      =>  target portal
         *    stack.source   =>  prevstack->pass  =>  stack.pass
         */

        /* Clip any part of the target portal behind the source portal */
        stack.pass = ClipStackWinding(thread->stats, p->winding.get(), stack, thread->pstack_head.portalplane);
        if (!stack.pass)
            continue;

        if (!prevstack.pass) {
            // the second leaf can only be blocked if coplanar
            if (only_target) {
                if (!thread->leafvis[target_leaf]) {
                    thread->leafvis[target_leaf] = true;
                    thread->base->numcansee++;
                }
            } else {
                stack.source = prevstack.source;
                RecursiveLeafFlow(p->leaf, thread, stack, depth + 1);
            }
            FreeStackWinding(stack.pass, stack);
            continue;
        }

        /* Clip any part of the target portal behind the pass portal */
        stack.pass = ClipStackWinding(thread->stats, stack.pass, stack, prevstack.portalplane);
        if (!stack.pass)
            continue;

        thread->stats.c_portaltest++;

        /* Clip any part of the source portal in front of the target portal */
        stack.source = ClipStackWinding(thread->stats, prevstack.source, stack, backplane);
        if (!stack.source) {
            FreeStackWinding(stack.pass, stack);
            continue;
        }

        if (VisTestsPass(thread->stats, stack, &thread->pstack_head, &prevstack) == vistest_action::action_continue) {
            FreeStackWinding(stack.source, stack);
            continue;
        }

        if (VisTestsSource(thread->stats, stack, &prevstack) == vistest_action::action_continue)
            continue;

        thread->stats.c_portalpass++;

        if (only_target) {
            // Only unseen leaf behind this portal is p->leaf itself: mark visible without recursing!
            if (!thread->leafvis[target_leaf]) {
                thread->leafvis[target_leaf] = true;
                thread->base->numcansee++;
            }
        } else {
            // flow through it for real
            RecursiveLeafFlow(p->leaf, thread, stack, depth + 1);
        }

        FreeStackWinding(stack.source, stack);
        FreeStackWinding(stack.pass, stack);
    }
}

/*
  ===============
  PortalFlow
  ===============
*/
visstats_t PortalFlow(visportal_t *p)
{
    threaddata_t data{p->visbits};

    if (p->status != pstat_working)
        FError("reflowed");

    data.leafvis.resize(portalleafs);

    data.base = p;

    data.pstack_head.next = nullptr;
    data.pstack_head.leaf = nullptr;
    data.pstack_head.portal = p;
    data.pstack_head.source = p->winding.get();
    data.pstack_head.pass = nullptr;
    data.pstack_head.portalplane = p->plane;
    data.pstack_head.mightsee = p->mightsee.data();
    ComputeActiveRange(p->mightsee.data(), static_cast<uint32_t>(p->mightsee.num_blocks()),
        data.pstack_head.might_first_word, data.pstack_head.might_end_word);
    data.pstack_head.did_targetchecks = false;
    data.pstack_head.num_expected_targetchecks = 0;
    data.numsteps = 0;
    data.numtargetchecks = 0;

    RecursiveLeafFlow(p->leaf, &data, data.pstack_head, 0);

    return data.stats;
}

/*
  ============================================================================
  This is a rough first-order approximation that is used to trivially reject
  some of the final calculations.
  ============================================================================
*/

static void SimpleFlood(visportal_t &srcportal, int leafnum, const leafbits_t &portalsee)
{
    if (srcportal.mightsee[leafnum])
        return;

    srcportal.mightsee[leafnum] = true;
    srcportal.nummightsee++;

    leaf_t &leaf = leafs[leafnum];
    for (const visportal_t *p : leaf.portals) {
        if (portalsee[p - portals.data()]) {
            SimpleFlood(srcportal, p->leaf, portalsee);
        }
    }
}

/*
  ==============
  BasePortalVis
  ==============
*/
static void BasePortalThread(size_t portalnum)
{
    const size_t total_portals = static_cast<size_t>(numportals) * 2;
    auto &portalsee = tls_scratch.base_portalsee;
    if (portalsee.size() != total_portals) {
        portalsee.resize(total_portals);
    } else {
        portalsee.clear();
    }

    visportal_t &p = portals[portalnum];
    viswinding_t &w = *p.winding;
    const size_t w_size = w.size();
    const double visdist = vis_options.visdist.value();

    p.mightsee.resize(portalleafs);

    for (size_t i = 0; i < total_portals; i++) {
        if (i == portalnum) {
            continue;
        }

        visportal_t &tp = portals[i];
        viswinding_t &tw = *tp.winding;

        // Quick test - completely at the back?
        double d = p.plane.distance_to(tw.origin);
        if (d < -tw.radius)
            continue;

        // Quick test - completely on front?
        d = tp.plane.distance_to(w.origin);
        if (d > w.radius)
            continue;

        const size_t tw_size = tw.size();
        int cctp = 0;
        size_t j;
        for (j = 0; j < tw_size; j++) {
            d = p.plane.distance_to(tw[j]);
            cctp += d > -VIS_ON_EPSILON;
            if (d > VIS_ON_EPSILON)
                break;
        }
        if (j == tw_size) {
            if (cctp != static_cast<int>(tw_size))
                continue; // no points on front
        } else
            cctp = 0;

        int ccp = 0;
        for (j = 0; j < w_size; j++) {
            d = tp.plane.distance_to(w[j]);
            ccp += d < VIS_ON_EPSILON;
            if (d < -VIS_ON_EPSILON)
                break;
        }
        if (j == w_size) {
            if (ccp != static_cast<int>(w_size))
                continue; // no points on back
        } else
            ccp = 0;

        // coplanarity check
        if (cctp != 0 || ccp != 0)
            if (qv::dot(p.plane.normal, tp.plane.normal) < -0.99)
                continue;

        if (visdist > 0) {
            if (tp.winding->distFromPortal(p) > visdist || p.winding->distFromPortal(tp) > visdist)
                continue;
        }

        portalsee[i] = true;
    }

    p.nummightsee = 0;
    SimpleFlood(p, p.leaf, portalsee);
}

/*
  ==============
  BasePortalVis
  ==============
*/
void BasePortalVis()
{
    logging::parallel_for(0, numportals * 2, BasePortalThread);
}
