/*  Copyright (C) 2026  ericw-tools-plus contributors

    This program is free software; you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation; either version 2 of the License, or
    (at your option) any later version.
*/

#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <new>
#include <vector>

struct vis_passage_table_t
{
    bool active = false; // true when per-passage mightsee_slab is populated
    bool has_portalsee = false; // true when symmetrized 2-hop portalsee_sym is populated
    uint32_t leaf_words = 0; // padded qwords per leaf bitset (even for 128-bit NEON)
    uint32_t portal_words_u32 = 0; // uint32 words per portal row in portalsee_sym
    std::vector<uint32_t> portal_offset; // size = 2*numportals + 1
    std::vector<uint32_t> passage_target; // size = num_passages (target portal index B)
    uint64_t *mightsee_slab = nullptr; // num_passages * leaf_words uint64_t (16-byte aligned)
    size_t slab_qwords = 0;
    std::vector<uint32_t> portalsee_sym; // 2*numportals * portal_words_u32

    inline void allocate_slab(size_t num_passages, uint32_t words_per_leaf)
    {
        clear_slab();
        leaf_words = words_per_leaf;
        slab_qwords = num_passages * static_cast<size_t>(words_per_leaf);
        if (slab_qwords > 0) {
            mightsee_slab =
                static_cast<uint64_t *>(::operator new(slab_qwords * sizeof(uint64_t), std::align_val_t{16}));
            std::memset(mightsee_slab, 0, slab_qwords * sizeof(uint64_t));
        }
    }

    inline void clear_slab() noexcept
    {
        if (mightsee_slab) {
            ::operator delete(mightsee_slab, std::align_val_t{16});
            mightsee_slab = nullptr;
        }
        slab_qwords = 0;
    }

    inline void clear() noexcept
    {
        active = false;
        has_portalsee = false;
        leaf_words = 0;
        portal_words_u32 = 0;
        portal_offset.clear();
        passage_target.clear();
        portalsee_sym.clear();
        portalsee_sym.shrink_to_fit();
        clear_slab();
    }

    ~vis_passage_table_t() { clear_slab(); }

    // Look up the conservative 2-hop passage mightsee bitset for (prev_portal -> cur_portal).
    // Returns nullptr if inactive or if this passage has no entry.
    inline const uint64_t *lookup(uint32_t prev_portal_idx, uint32_t cur_portal_idx) const noexcept
    {
        if (!active || !mightsee_slab) {
            return nullptr;
        }
        const uint32_t beg = portal_offset[prev_portal_idx];
        const uint32_t end = portal_offset[prev_portal_idx + 1];
        for (uint32_t i = beg; i < end; ++i) {
            if (passage_target[i] == cur_portal_idx) {
                return mightsee_slab + static_cast<size_t>(i) * leaf_words;
            }
        }
        return nullptr;
    }

    // Fast 1-bit test: can portal `a` possibly see portal `b` under symmetrized 2-hop frustums?
    inline bool portal_can_see(uint32_t a, uint32_t b) const noexcept
    {
        const uint32_t *row = portalsee_sym.data() + static_cast<size_t>(a) * portal_words_u32;
        return (row[b >> 5] & (1u << (b & 31u))) != 0u;
    }

    inline const uint32_t *portalsee_row(uint32_t a) const noexcept
    {
        return portalsee_sym.data() + static_cast<size_t>(a) * portal_words_u32;
    }
};

extern vis_passage_table_t g_passage_table;

#ifdef HAVE_METAL
bool VisMetal_BaseAndPassageVis();
void VisMetal_Reset();
#else
inline bool VisMetal_BaseAndPassageVis() { return false; }
inline void VisMetal_Reset() { g_passage_table.clear(); }
#endif
