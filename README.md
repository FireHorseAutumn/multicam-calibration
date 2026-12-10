# multicam-calibration

Multi-camera geometry only works if the cameras agree about where they are and how they project the world. Calibration estimates each camera's lens and sensor parameters, called intrinsics, and its position and orientation relative to the rig, called extrinsics.

This repository implements that calibration path without a camera-vendor SDK. It includes a ChArUco board detector, Zhang initialization for intrinsics, Levenberg-Marquardt bundle adjustment, and COLMAP export. A ChArUco board combines chessboard corners with coded markers so correspondences remain identifiable in images.

## Implemented and tested

- Corner and marker detection on synthetic frontal, tilted, close, and steep views.
- Camera intrinsics initialization and multi-camera bundle adjustment.
- Dense reduced-camera-system solves with Eigen, plus an optional CUDA path for the small board blocks.
- Input-adapter interfaces and COLMAP export.

On the synthetic detector suite, the detector recovered all **27/27 markers and 40/40 corners**, with maximum corner error near **0.9 pixels** against ground truth. Blank, noisy, occluded, garbled, and frame-clipped rejection cases are included separately.

The zero-noise analytic projection test recovers known extrinsics to approximately `1e-14 m` and intrinsics to approximately `1e-11 px`. Those numbers validate the numerical pipeline on synthetic data; they are not expected accuracy on real cameras.

## The GPU board solve is a measured loss

The optional CUDA path reuses 6x6 Cholesky kernels from `batched-tiny-linalg`. It lost to Eigen LDLT at every tested number of independent board systems:

| Systems | Eigen LDLT | CUDA path | CUDA slowdown |
|--:|--:|--:|--:|
| 14 | 11.1 us | 54.0 us | 4.85x |
| 128 | 103.3 us | 335.5 us | 3.25x |
| 1,024 | 848.5 us | 1,722.8 us | 2.03x |

Transfer and host-side packing dominate at this matrix size. **Eigen remains the default.** Both backends follow the same iteration counts, and final RMS agrees to better than `2e-15 px`.

The full end-to-end timings, including `20.17 ms` for Eigen versus `23.69 ms` for the CUDA path on four cameras and 120 frames, are in [docs/RUNGS.md](docs/RUNGS.md).

## Build and test

Requires CMake, a CUDA toolchain, and Eigen3. The reused Cholesky header is vendored, so no sibling checkout or vendor SDK is needed.

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

CTest covers the synthetic end-to-end pipeline, detector, COLMAP export, and CUDA board solve. The vendored header's source commit and hash are in [VENDORING.md](VENDORING.md).

## Scope and deeper documentation

The end-to-end accuracy claim is synthetic. ICP registration, plane-sweep multi-view stereo, and hand-eye calibration are not implemented. The repository does not read proprietary camera formats or manage device serial numbers.

[docs/RUNGS.md](docs/RUNGS.md) preserves the full A/B tables, implementation history, and component boundaries. [NOTES.md](NOTES.md) records detector defects and fixes.
