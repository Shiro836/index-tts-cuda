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

/* Single cudaMalloc slab partitioned into weights, runtime scratch, and cuBLAS workspace. */
struct StaticS2MelArena {
    uint8_t* slab = nullptr;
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

        size_t tot = w_sz + s_sz + b_sz;
        if (tot == 0) tot = kArenaAlign;

        cudaError_t err = cudaMalloc(&slab, tot);
        if (err != cudaSuccess) {
            slab = nullptr;
            total_bytes = 0;
            return err;
        }
        err = cudaMemset(slab, 0, tot);
        if (err != cudaSuccess) {
            cudaFree(slab);
            slab = nullptr;
            total_bytes = 0;
            return err;
        }

        total_bytes = tot;
        uint8_t* cur = slab;

        weights.init(cur, w_sz, "s2mel_weights");
        cur += w_sz;

        scratch.init(cur, s_sz, "s2mel_scratch");
        cur += s_sz;

        cublas_workspace = static_cast<void*>(cur);
        cublas_ws_bytes = b_sz;
        return cudaSuccess;
    }

    void release() {
        if (slab != nullptr) {
            cudaFree(slab);
            slab = nullptr;
        }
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
