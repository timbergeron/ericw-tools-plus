/*  Copyright (C) 2012-2013 Kevin Shanahan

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

#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <common/cmdlib.hh>
#include <common/bitflags.hh>

class leafbits_t
{
    size_t _size = 0;
    size_t _blocks = 0; // padded to even count (128-bit aligned for NEON/SIMD)
    uint64_t *bits = nullptr;

    static constexpr size_t padded_blocks(size_t n)
    {
        const size_t raw = (n + mask) >> shift;
        return (raw + 1u) & ~size_t(1u); // always even for safe 128-bit SIMD loads
    }

    static inline uint64_t *allocate_blocks(size_t blocks)
    {
        if (blocks == 0) {
            return nullptr;
        }
        void *p = ::operator new(blocks * sizeof(uint64_t), std::align_val_t{16});
        memset(p, 0, blocks * sizeof(uint64_t));
        return static_cast<uint64_t *>(p);
    }

    static inline void free_blocks(uint64_t *p) noexcept
    {
        if (p) {
            ::operator delete(p, std::align_val_t{16});
        }
    }

    constexpr size_t byte_size() const { return _blocks * sizeof(uint64_t); }

public:
    static constexpr size_t shift = 6;
    static constexpr size_t mask = (sizeof(uint64_t) << 3) - 1UL;

    leafbits_t() = default;

    inline leafbits_t(size_t size)
        : _size(size),
          _blocks(padded_blocks(size)),
          bits(allocate_blocks(_blocks))
    {
    }

    inline ~leafbits_t() { free_blocks(bits); }

    inline leafbits_t(const leafbits_t &copy)
        : _size(copy._size),
          _blocks(copy._blocks),
          bits(allocate_blocks(copy._blocks))
    {
        if (bits && copy.bits) {
            memcpy(bits, copy.bits, byte_size());
        }
    }

    inline leafbits_t(leafbits_t &&move) noexcept
        : _size(move._size),
          _blocks(move._blocks),
          bits(move.bits)
    {
        move._size = 0;
        move._blocks = 0;
        move.bits = nullptr;
    }

    inline leafbits_t &operator=(leafbits_t &&move) noexcept
    {
        if (this != &move) {
            free_blocks(bits);
            _size = move._size;
            _blocks = move._blocks;
            bits = move.bits;
            move._size = 0;
            move._blocks = 0;
            move.bits = nullptr;
        }
        return *this;
    }

    inline leafbits_t &operator=(const leafbits_t &copy)
    {
        if (this == &copy) {
            return *this;
        }
        if (_blocks != copy._blocks) {
            free_blocks(bits);
            _blocks = copy._blocks;
            bits = allocate_blocks(_blocks);
        }
        _size = copy._size;
        if (bits && copy.bits) {
            memcpy(bits, copy.bits, byte_size());
        }
        return *this;
    }

    constexpr size_t size() const { return _size; }
    constexpr size_t num_blocks() const { return (_size + mask) >> shift; }
    constexpr size_t padded_num_blocks() const { return _blocks; }

    // this clears existing bit data!
    inline void resize(size_t new_size)
    {
        const size_t nb = padded_blocks(new_size);
        if (nb == _blocks && bits) {
            _size = new_size;
            clear();
        } else {
            free_blocks(bits);
            _size = new_size;
            _blocks = nb;
            bits = allocate_blocks(nb);
        }
    }

    inline void clear()
    {
        if (bits) {
            memset(bits, 0, byte_size());
        }
    }

    inline void setall()
    {
        if (bits) {
            memset(bits, 0xff, byte_size());
        }
    }

    inline uint64_t *data() { return bits; }
    inline const uint64_t *data() const { return bits; }

    inline bool operator[](size_t index) const { return (bits[index >> shift] & (uint64_t(1) << (index & mask))) != 0; }

    struct reference
    {
        uint64_t *bits;
        size_t block_index;
        uint64_t bit_mask;

        inline explicit operator bool() const { return (bits[block_index] & bit_mask) != 0; }

        inline reference &operator=(bool value)
        {
            if (value)
                bits[block_index] |= bit_mask;
            else
                bits[block_index] &= ~bit_mask;

            return *this;
        }
    };

    inline reference operator[](size_t index) { return {bits, index >> shift, uint64_t(1) << (index & mask)}; }
};
