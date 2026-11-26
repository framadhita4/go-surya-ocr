# Memory Package (`pkg/engine/memory`)

The `memory` package provides zero-copy memory management and allocation primitives designed to completely eliminate Go runtime garbage collection pauses during model inference.

---

## Architecture & Subsystems

1. **Zero-Copy File Loader ([`MmapFile`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/engine/memory/mmap.go#L21)):**
   * Maps multi-gigabyte GGUF model files into virtual memory using read-only POSIX `mmap`.
   * Tensors slice directly into the OS page cache without allocating heap buffers.
2. **Off-Heap Linear Bump Allocator ([`Arena`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/engine/memory/arena.go#L25)):**
   * Allocates anonymous virtual memory pages outside the Go garbage collector via `unix.Mmap(MAP_ANON)`.
   * Enforces strict 64-byte boundary alignment (`(offset + 63) &^ 63`) to satisfy AVX2/AVX-512 SIMD requirements.
   * Provides $O(1)$ reset mechanics (`Reset()`) and mark/rewind (`Mark()`, `RewindTo()`) for temporary allocations.
3. **Double-Buffering Scratch Allocator ([`Workspace`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/engine/memory/workspace.go#L18)):**
   * Manages ping-pong static buffers (`BufferA` and `BufferB`) for alternating decoder layer activations.
4. **Attention Key-Value Cache ([`KVCache`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/engine/memory/kvcache.go#L47)):**
   * Pre-allocates contiguous 4D storage `[NumLayers, MaxSeqLen, NumKVHeads, HeadDim]` for autoregressive decoding with 0 GC overhead.

---

## File Breakdown

| File | Purpose | Key Symbols / APIs |
| :--- | :--- | :--- |
| [`arena.go`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/engine/memory/arena.go) | Off-heap linear bump allocator with 64-byte alignment and instant reset. | [`Arena`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/engine/memory/arena.go#L25), [`NewArena`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/engine/memory/arena.go#L35), [`Alloc`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/engine/memory/arena.go#L61), [`AllocTensor`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/engine/memory/arena.go#L90), [`Reset`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/engine/memory/arena.go#L106), [`Mark`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/engine/memory/arena.go#L122) |
| [`mmap.go`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/engine/memory/mmap.go) | Read-only POSIX memory-mapped file wrapper for zero-copy weight slicing. | [`MmapFile`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/engine/memory/mmap.go#L21), [`OpenMmapFile`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/engine/memory/mmap.go#L30), [`Slice`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/engine/memory/mmap.go#L77), [`TensorAt`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/engine/memory/mmap.go#L99), [`Madvise`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/engine/memory/mmap.go#L116) |
| [`workspace.go`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/engine/memory/workspace.go) | Ping-pong double-buffering manager for intermediate layer activations. | [`Workspace`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/engine/memory/workspace.go#L18), [`NewWorkspace`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/engine/memory/workspace.go#L31), [`InputBuffer`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/engine/memory/workspace.go#L84), [`OutputBuffer`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/engine/memory/workspace.go#L96), [`Swap`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/engine/memory/workspace.go#L108) |
| [`kvcache.go`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/engine/memory/kvcache.go) | Pre-allocated 4D Key-Value attention cache storage for LLM generation. | [`KVCache`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/engine/memory/kvcache.go#L47), [`KVCacheConfig`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/engine/memory/kvcache.go#L19), [`NewKVCache`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/engine/memory/kvcache.go#L62), [`Append`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/engine/memory/kvcache.go#L192), [`Keys`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/engine/memory/kvcache.go#L261), [`Values`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/engine/memory/kvcache.go#L280) |
| [`arena_test.go`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/engine/memory/arena_test.go) | Unit tests verifying 64-byte pointer alignment, out-of-memory errors, and mark/rewind mechanics. | `TestArenaAllocationAndAlignment`, `TestArenaAllocTensor`, `TestArenaResetAndReuse` |
| [`mmap_test.go`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/engine/memory/mmap_test.go) | Tests validating zero-copy file mapping, boundary checking, and double-close protection. | `TestMmapFileBasic`, `TestMmapOutOfBounds`, `TestMmapCloseAndDoubleClose` |
| [`workspace_test.go`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/engine/memory/workspace_test.go) | Tests verifying ping-pong buffer role swapping and capacity management. | `TestWorkspacePingPong`, `TestWorkspaceTensorFlow`, `TestWorkspaceBufferOverflow` |
| [`kvcache_test.go`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/engine/memory/kvcache_test.go) | Tests validating multi-token prompt prefill, single-token step appends, and slice view bounds. | `TestKVCacheBasicOperations`, `TestKVCachePrefillMultiToken`, `TestKVCacheCapacityExceeded` |

