# GPU Pipelined Image Processing System

CUDA / C++17 implementation of a 4-stage, GPU-accelerated, pipelined image
processing system: **Load → Gaussian Filter → Laplacian Edge Detection →
Threshold & Visualize**, with per-object centroid extraction.

> **A note on this deliverable:** this code was written and logic-tested in
> an environment with **no CUDA toolkit / GPU available** (only `g++`). The
> pure-C++ pieces (BMP I/O, connected-component labeling) were compiled and
> unit-tested here (see `tests/`) and pass. The `.cu` kernel and stream-
> orchestration code is written to standard CUDA Runtime API patterns and
> should compile as-is with `nvcc` on a CUDA-capable machine, but **it has
> not been compiled or run on real hardware** — please build it first thing
> and let me know if `nvcc` surfaces anything, since I couldn't catch
> device-side issues (e.g. occupancy, register pressure) without a GPU.

## 1. Build & Run

Requires: CUDA Toolkit ≥ 11.0, CMake ≥ 3.18, a C++17 host compiler.

```bash
mkdir build && cd build
cmake .. -DCMAKE_CUDA_ARCHITECTURES=86   # set to your GPU's compute capability
make -j
./image_pipeline --input ../data/input --output ../data/output --slots 4 --threshold 40
```

CLI flags:
| Flag | Meaning | Default |
|---|---|---|
| `--input` | folder of `*.bmp` files (mixed resolutions OK) | `data/input` |
| `--output` | folder for overlay BMPs + reports | `data/output` |
| `--slots` | pipeline depth = number of images in flight concurrently = number of CUDA streams | `4` |
| `--threshold` | edge-magnitude cutoff for binarization | `40.0` |

Outputs per run:
- `<output>/<name>.bmp` — original image with detected edges overlaid in green
- `<output>/performance_report.csv` — per-image, per-stage timings
- `<output>/centroids.csv` — per-object centroid coordinates + pixel count

The CPU-only logic (BMP codec, connected components) has a standalone test:
```bash
cd tests
g++ -std=c++17 -I../include test_cpu_stages.cpp ../src/bmp_image.cpp \
    ../src/connected_components.cpp -o test_cpu_stages && ./test_cpu_stages
```

## 2. Architecture

```
                per-image pipeline (one CUDA stream per in-flight image)
 disk ──► [CPU decode BMP] ──► [H2D async copy] ──► [Gaussian kernel] ──►
          [Laplacian kernel] ──► [Threshold/Overlay kernel] ──► [D2H async copy]
          ──► [CPU: connected components + write BMP]

 N images in flight simultaneously, each on its own stream:
   stream 0: Image 1 [Load|Gauss|Edge|Viz]
   stream 1:          Image 2 [Load|Gauss|Edge|Viz]
   stream 2:                   Image 3 [Load|Gauss|Edge|Viz]
   stream 3:                            Image 4 [Load|Gauss|Edge|Viz]
   stream 0 (reused):                            Image 5 [Load|Gauss|Edge|Viz]
   ...
```

This mirrors the diagram in the assignment: while image *i* is in the
filter/edge/visualize stages, image *i+1*'s load (disk read + H2D transfer)
is already underway on a different stream, and the GPU's concurrent-kernel /
concurrent-copy engines overlap the compute and transfer of *different*
images. `--slots` controls the pipeline depth (how many images can be
in flight at once); it is also the number of CUDA streams created.

### Pipeline mechanics (`Pipeline` class, `src/pipeline.cu`)

- A fixed pool of `numSlots` **slots** is created at startup. Each slot owns:
  one `cudaStream_t`, five `cudaEvent_t` markers (start / load-done /
  gaussian-done / edge-done / viz-done), one pinned (page-locked) input
  buffer, two pinned output buffers (overlay + mask), and five device
  buffers sized to the largest image that slot has processed so far.
- Images are dispatched round-robin: image `i` uses slot `i % numSlots`.
  Before reusing a slot, the pipeline waits only on **that slot's**
  "viz done" event — every other slot/stream keeps running on the GPU
  concurrently, so waiting on one slot never serializes the others.
- Pinned memory (`cudaHostAlloc`) is required for true asynchronous
  `cudaMemcpyAsync` — pageable host memory silently falls back to a
  synchronous copy and would defeat the whole pipelining scheme.
- CUDA events double as the profiling mechanism: `elapsedTime()` between
  consecutive events on the same stream gives an accurate, GPU-clock-based
  duration for each stage without needing `cudaDeviceSynchronize()` (which
  would stall the whole pipeline, not just one slot).

### Kernel design (`src/cuda_kernels.cu`)

- **Gaussian stage** fuses RGB→grayscale conversion and the 3×3 Gaussian
  blur (σ=1, weights matching the assignment's worked example exactly:
  0.0625/0.125/0.25 corner/edge/center) into a single kernel to avoid an
  extra full-image round trip through global memory.
- **Edge Detection stage** applies a 3×3 discrete Laplacian
  (`[0,-1,0; -1,4,-1; 0,-1,0]`) and outputs the absolute magnitude.
- Both convolution kernels use **16×16 thread blocks** with a
  **shared-memory tile** (18×18, i.e. block + 1-pixel halo on each side).
  Each thread loads its interior pixel plus cooperatively loads the halo,
  then all 256 threads convolve entirely from shared memory — this cuts
  global memory traffic roughly 9× versus a naive kernel that re-reads the
  3×3 neighborhood per pixel independently.
- Both convolution kernels use `__constant__` memory for the 3×3 filter
  weights (broadcast to all threads in a warp at L1-cache speed).
- **Threshold/Visualize stage** is a simple 1-thread-per-pixel kernel
  (no neighborhood access needed): thresholds the edge magnitude, writes a
  binary mask, and overlays a colored (green) pixel onto the original RGB
  image wherever an edge was detected — all in one pass, one kernel.
- Border handling: all convolutions **clamp to edge** (replicate the
  border pixel) rather than zero-padding, so real image edges near the
  frame boundary aren't artificially darkened — a common accuracy issue
  with zero-padding in edge detection.

### Centroid / object counting

Connected-component labeling (8-connectivity, two-pass, union-find with
path compression) runs on the **CPU**, on the binary mask *after* it's
copied back from the GPU. This was a deliberate design tradeoff, not an
oversight — see "Design Decisions" below.

## 3. Design Decisions & Tradeoffs

- **Why CPU-side connected components?** Fully parallel GPU connected-
  component labeling (e.g. GPU union-find with label propagation, or
  Hawick/Komura-style equivalence resolution) is a substantial project in
  its own right and dominated by irregular, data-dependent memory access —
  a poor match for the SIMT model. Given the pipeline's per-image compute
  is already GPU-resident and the binary mask is a small fraction of the
  original image's data volume, doing this one step on the CPU keeps GPU
  kernels simple and auditable without materially hurting throughput,
  since it overlaps with the *next* image's GPU work rather than blocking
  the pipeline. **Documented as future work** (see §5) if per-stage GPU
  utilization profiling shows the CPU CCL pass becoming the bottleneck at
  scale.
- **Why events instead of `cudaDeviceSynchronize()` for profiling?**
  `cudaDeviceSynchronize()` blocks the *entire* GPU context, which would
  force every in-flight stream to complete before the next image is issued
  — defeating the pipelining requirement. Per-stream `cudaEvent_t` markers
  give equally precise timings (GPU-clock resolution, sub-microsecond)
  while only ever synchronizing the one slot being retired.
- **Why fixed-size slot pool instead of unbounded streams?** An unbounded
  number of concurrent streams for very large datasets would exhaust GPU
  memory (each slot allocates 5 device buffers sized to its image). Capping
  concurrency to `--slots` bounds memory usage predictably and is also the
  natural knob for tuning "how many images in flight" against GPU
  occupancy — few enough slots under-utilizes the SMs, too many thrashes
  memory bandwidth. `--slots` is exposed on the CLI specifically so this
  can be swept during benchmarking (see §4).
- **Why per-slot dynamic buffer sizing?** The spec allows images of
  different resolutions in the same run. Rather than pre-allocating for a
  worst-case resolution, each slot grows its buffers (`ensureSlotCapacity`)
  only when it meets a larger image than it's seen before, and reuses them
  otherwise — avoiding both under-allocation crashes and worst-case memory
  waste for datasets with mostly-small images.
- **Why a hand-rolled BMP codec instead of `stb_image` / OpenCV?** Zero
  third-party dependencies keeps the build reproducible on a bare CUDA
  toolkit install, and BMP's uncompressed format is simple enough that a
  ~150-line reader/writer is a lower-risk dependency than pinning an
  external library version. It supports the common 24-bpp and 8-bpp
  (palette) cases; extending to other bit depths is a contained, well-
  isolated change (`src/bmp_image.cpp`) if the test dataset needs it.

## 4. Performance Considerations (how to validate the spec's requirements)

The spec calls out several performance requirements — here's how this
implementation addresses each, and what to check once you have hardware:

- **"Processing times should remain consistent across stages"** — the
  `performance_report.csv` breaks out `gaussian_ms` / `edge_ms` /
  `threshold_viz_ms` per image. Because Gaussian and Edge Detection use the
  *same* tiling/block strategy and kernel complexity (both single 3×3
  convolutions), they should already land close to each other; the
  Threshold/Visualize kernel does less per-pixel work (no neighborhood
  access) so it should be the fastest of the three GPU stages. If profiling
  shows a large imbalance, the usual fix is adjusting block size (`TILE` in
  `cuda_kernels.cu`) per-kernel independently rather than sharing one
  constant.
- **"Minimal kernel idle time / effective GPU utilization"** — use
  `nsys profile ./image_pipeline --input ... --output ...` (NVIDIA Nsight
  Systems) to visualize stream overlap directly; you should see stage N of
  image *i* running concurrently with stage N-1 of image *i+1* on the
  timeline. `--slots` is the primary lever to sweep here: run the same
  dataset with `--slots 1, 2, 4, 8` and compare `Throughput` in the console
  summary — depth 1 gives you the non-pipelined baseline to quantify the
  speedup.
- **"Minimize CPU↔GPU memory transfers"** — each image does exactly one
  H2D copy (input RGB) and two D2H copies (overlay + mask) per image; all
  intermediate buffers (blurred grayscale, edge magnitude) stay
  device-resident between kernels and are never copied back.
- **Profiling hook for GPU occupancy**: `cudaOccupancyMaxActiveBlocksPerMultiprocessor`
  isn't wired into the current CLI output but is the natural next step —
  call it once per kernel at startup (block size is fixed at compile time)
  and print alongside the device info banner; left as a small, contained
  addition once you can validate actual occupancy numbers on your card.

## 5. Modularity & Scalability Notes

- **Stages are independent translation units** (`cuda_kernels.cu` for GPU
  math, `bmp_image.cpp` for I/O, `connected_components.cpp` for the CPU
  post-process, `pipeline.cu` for orchestration). Swapping the edge
  detector (e.g. Sobel instead of Laplacian) or adding a 5th stage means
  touching `cuda_kernels.cu`/`.cuh` and one call site in `pipeline.cu` —
  the stream/event/buffer-pool machinery doesn't change.
- **Multi-GPU scaling**: the slot pool is currently bound to the default
  CUDA device. Extending to multiple GPUs is a matter of adding a
  `deviceId` field to `Slot`, round-robin-assigning slots across
  `cudaSetDevice()` calls at construction, and switching centroid/report
  aggregation to merge results from all devices — the per-slot isolation
  already in place (each slot owns all its own buffers/streams/events)
  makes this a scoping change rather than a redesign.
- **Larger images / tiled processing**: current kernels assume an image
  fits comfortably in GPU memory as a handful of full-resolution buffers.
  For very large images (e.g. satellite imagery), the same tiled
  shared-memory kernel structure extends naturally to a tile-streaming
  scheme (process the image in overlapping chunks) without changing the
  per-tile math.
- **Video / continuous streams**: the pipeline already treats the BMP
  folder as a generic ordered image stream; pointing the same
  `Slot`/stream/event machinery at frames pulled from a video decoder
  instead of `bmp::listBmpFiles` is a swap of the input source, not a
  pipeline redesign.
