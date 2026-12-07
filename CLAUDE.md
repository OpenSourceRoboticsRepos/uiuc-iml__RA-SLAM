# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Perception code for the IROS 2022 paper "Real-time Semantic 3D Reconstruction for High-Touch Surface Recognition for Robotic Disinfection" (Qiu, Sun, Marques, Hauser; UIUC). The core is a CUDA voxel-hashing TSDF (`utils/tsdf/`) that fuses RGB-D frames plus per-pixel high-touch (ht) / low-touch (lt) segmentation probabilities into a semantic 3D map, with camera poses from a forked OpenVSLAM (`modules/slam_module`) and segmentation from a TorchScript network run through libtorch (`segmentation/inference.cc`). C++14/CUDA 14, CMake >= 3.18. Python in `python_utils/` covers camera calibration/capture and ScanNet evaluation helpers.

Things that are not released: the segmentation weights (`ht_lt.pt`; examples hard-code `/home/roger/disinfect-slam/segmentation/ht_lt.pt`) and the paper's high-touch dataset. ScanNet `.sens` files need the ScanNet license.

## Build (INSTALL.md, .github/workflows/ubuntu.yml)

Dependencies: CUDA >= 11, Eigen 3.3.7+, OpenCV 4, yaml-cpp, gflags/glog, GLEW, GLFW3, GLUT, librealsense2 (REQUIRED, `cameras/`), g2o, Pangolin (`ad8b5f8`), DBoW2 (shinsumicco), and the OpenVSLAM fork `alvinsunyixiao/openvslam@system_inherit` (it exposes private members; INSTALL.md also offers it as a Google Drive zip). libtorch is optional (`find_package(Torch QUIET HINTS third_party/libtorch)`): without it, `segmentation`, `disinfect_slam`, `main/` (`offline_eval`, `live_camera`) and the ScanNet/segmentation examples are skipped. ZED SDK is optional.

```bash
mkdir build && cd build && cmake .. && make -j3
```
`CMAKE_CUDA_ARCHITECTURES` is hard-coded to `61 72 75 80` (the sm_80 cubin runs on sm_86 RTX 30xx). `-march=native` is set globally. The CMake `check-format` target uses clang-format via `run-clang-format.py`.

## Run

- `main/offline_eval --model <ht_lt.pt> --sens <file.sens | folder> [--render] [--download]`: offline semantic reconstruction from a ScanNet `.sens` file or a folder (`folder_reader`: `camera_config.yaml` with `Camera.fx/fy/cx/cy`, `depthmap_factor`, optional 4x4 `Extrinsics`; `trajectory.txt` lines `id` + row-major 3x4 **world->camera** pose; `{id}_rgb.png`, `{id}_depth.png`). It always opens a GLFW/ImGui window (`ImageRenderer`) and calls `cv::imshow`, so it is not headless. `--download` dumps `mesh_vertices.bin`, `mesh_indices.bin`, `mesh_vertices_prob.bin`.
- `main/live_camera`: ZED + L515 live system (`DISINFSystem`, `disinfect_slam/`). Needs hardware.
- `examples/tsdf/offline` reads precomputed `{id}_ht.png` / `{id}_no_ht.png` (16-bit) probability maps.
- `examples/visual_slam/*`: OpenVSLAM with SR300/ZED/L515 cameras.
- Tests: `build/utils/tests/voxel_hash_test`, `voxel_mem_test` (gtest, need a GPU).

## Architecture

- `utils/tsdf/voxel_hash.cu{,h}`, `voxel_mem.cu{,h}`: GPU hash table of 8^3 voxel blocks (`BLOCK_LEN`), with a GPU memory pool. `voxel_tsdf.cu`: `TSDFGrid::Integrate` = allocate blocks along depth rays -> gather visible blocks -> update TSDF/RGB/weight and semantic probability -> space carving. The probability is a weight-averaged log-odds fusion of `img_ht` and `img_lt` (lines ~240-248), so pass `lt = 1 - ht`. Also `RayCast` (into CUDA-GL interop `GLImage8UC4`) and `GatherValidMesh` (marching cubes, `mcube_table.cuh`) with per-vertex probabilities.
- `modules/tsdf_module.cc` (`TSDFSystem`): thread with an input queue around `TSDFGrid`. `terminate()` stops even if frames are still queued. `renderer_module.cc`: ImGui viewer. `slam_module.cc`: OpenVSLAM wrapper.
- `utils/offline_data_provider/`: `scannet_sens_reader`, `folder_reader`. `utils/rotation_math/pose_manager`: pose interpolation. `utils/gl/`: GLFW/GLEW/ImGui base renderer (GL 4.3 core) and CUDA-GL images.
- `third_party/`: popl, imgui 1.77, googletest 1.10, scannet sens reader, spdlog 1.6.1 (headers only; not added in CMake), lcm.

## Docker (replication)

`Dockerfile` (usage in its header): CUDA 11.3 devel, Ubuntu 20.04, the dependency stack above built from pinned commits, no libtorch. The image build appends `add_subdirectory(docker/demo)` to its own copy of `CMakeLists.txt` to compile `docker/demo/headless_eval.cc`, a headless `offline_eval`: same `folder_reader` input, synchronous `TSDFGrid::Integrate` with per-frame timing, mesh dump. Because there are no released weights, ht maps come from a synthetic oracle (p_ht = 0.9 on one side of a world plane, else 0.1). That checks the semantic fusion, not the network.

```bash
docker build --progress=plain -t osrr/uiuc-iml__ra-slam:demo .
docker run --rm --gpus all --cpus=3 --name osrr_raslam -v <data>:/data osrr/uiuc-iml__ra-slam:demo
docker run --rm --gpus all --cpus=3 osrr/uiuc-iml__ra-slam:demo run_tests.sh   # gtest only
```
`docker/demo/run_demo.sh`: gtest, then it downloads TUM RGB-D `freiburg1_desk` into `/data` if missing, converts it with `prepare_tum.py` (GT poses inverted to world->camera), integrates `NFRAMES` (150) frames at `VOXEL` (0.01 m), and runs `evaluate.py` (mesh accuracy and completeness against the depth back-projected with GT poses, and agreement of the semantic labels). It prints `[demo] RESULT: PASS|FAIL`.
