#pragma once

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <cstdio>

namespace indextts_s2mel {

static constexpr size_t kArenaAlign = 256;
static constexpr size_t kCublasWorkspaceBytes = 8ULL * 1024ULL * 1024ULL; /* 8 MiB */

inline size_t align_up(size_t n, size_t align = kArenaAlign) {
    return (n + align - 1) & ~(align - 1);
}

/* 256-byte-aligned bump-pointer allocator over a pre-allocated device slice.
 * Performs ZERO cudaMalloc/cudaFree during runtime; fails loudly on overflow. */
struct SubArena {
    uint8_t* base = nullptr;
    size_t capacity = 0;
    size_t offset = 0;
    size_t high_water = 0;
    const char* name = "unnamed";

    void init(uint8_t* ptr, size_t cap, const char* label) {
        base = ptr;
        capacity = cap;
        offset = 0;
        high_water = 0;
        name = label;
    }

    void reset() { offset = 0; }
    size_t mark() const { return offset; }
    void rewind(size_t m) {
        if (m <= offset) offset = m;
    }
    size_t remaining() const { return (offset <= capacity) ? (capacity - offset) : 0; }

    void* alloc_bytes(size_t bytes) {
        size_t sz = align_up(bytes, kArenaAlign);
        if (offset + sz > capacity) {
            std::fprintf(
                stderr,
                "[s2mel_engine] OVERFLOW in sub-arena '%s': requested %zu B (aligned %zu B), "
                "used %zu / %zu B\n",
                name, bytes, sz, offset, capacity);
            return nullptr;
        }
        void* p = static_cast<void*>(base + offset);
        offset += sz;
        if (offset > high_water) high_water = offset;
        return p;
    }

    template <typename T>
    T* alloc(size_t count) {
        return static_cast<T*>(alloc_bytes(count * sizeof(T)));
    }
};

/* Dual-slab arena: static weights+cuBLAS slab + independently growable runtime scratch slab. */
struct StaticS2MelArena {
    uint8_t* slab = nullptr;          /* weights + cuBLAS workspace */
    uint8_t* scratch_slab = nullptr;  /* runtime scratch (reallocated cleanly on auto-grow) */
    size_t weights_alloc_bytes = 0;
    size_t scratch_alloc_bytes = 0;
    size_t total_bytes = 0;

    SubArena weights;
    SubArena scratch;

    void* cublas_workspace = nullptr;
    size_t cublas_ws_bytes = 0;

    cudaError_t allocate(
        size_t weights_bytes,
        size_t scratch_bytes,
        size_t ws_bytes = kCublasWorkspaceBytes
    ) {
        release();
        size_t w_sz = align_up(weights_bytes);
        size_t s_sz = align_up(scratch_bytes);
        size_t b_sz = align_up(ws_bytes);

        size_t wb_tot = w_sz + b_sz;
        if (wb_tot == 0) wb_tot = kArenaAlign;
        if (s_sz == 0) s_sz = kArenaAlign;

        cudaError_t err = cudaMalloc(&slab, wb_tot);
        if (err != cudaSuccess) {
            release();
            return err;
        }
        err = cudaMemset(slab, 0, wb_tot);
        if (err != cudaSuccess) {
            release();
            return err;
        }

        err = cudaMalloc(&scratch_slab, s_sz);
        if (err != cudaSuccess) {
            release();
            return err;
        }
        err = cudaMemset(scratch_slab, 0, s_sz);
        if (err != cudaSuccess) {
            release();
            return err;
        }

        weights_alloc_bytes = wb_tot;
        scratch_alloc_bytes = s_sz;
        total_bytes = wb_tot + s_sz;

        weights.init(slab, w_sz, "s2mel_weights");
        cublas_workspace = static_cast<void*>(slab + w_sz);
        cublas_ws_bytes = b_sz;
        scratch.init(scratch_slab, s_sz, "s2mel_scratch");
        return cudaSuccess;
    }

    cudaError_t reallocate_scratch(size_t new_scratch_bytes) {
        size_t s_sz = align_up(new_scratch_bytes);
        if (s_sz == 0) s_sz = kArenaAlign;

        uint8_t* new_ptr = nullptr;
        cudaError_t err = cudaMalloc(&new_ptr, s_sz);
        if (err != cudaSuccess) {
            return err;
        }
        err = cudaMemset(new_ptr, 0, s_sz);
        if (err != cudaSuccess) {
            cudaFree(new_ptr);
            return err;
        }
        if (scratch_slab != nullptr) {
            cudaFree(scratch_slab);
        }
        scratch_slab = new_ptr;
        scratch_alloc_bytes = s_sz;
        total_bytes = weights_alloc_bytes + scratch_alloc_bytes;
        scratch.init(scratch_slab, s_sz, "s2mel_scratch");
        return cudaSuccess;
    }

    void release() {
        if (scratch_slab != nullptr) {
            cudaFree(scratch_slab);
            scratch_slab = nullptr;
        }
        if (slab != nullptr) {
            cudaFree(slab);
            slab = nullptr;
        }
        weights_alloc_bytes = 0;
        scratch_alloc_bytes = 0;
        total_bytes = 0;
        weights = SubArena{};
        scratch = SubArena{};
        cublas_workspace = nullptr;
        cublas_ws_bytes = 0;
    }

    ~StaticS2MelArena() { release(); }
};

/* Dry-run byte counter matching SubArena::alloc alignment */
struct SizeCounter {
    size_t bytes = 0;
    void add_bytes(size_t n) { bytes += align_up(n, kArenaAlign); }
    template <typename T>
    void add(size_t count) {
        add_bytes(count * sizeof(T));
    }
};

} /* namespace indextts_s2mel */
