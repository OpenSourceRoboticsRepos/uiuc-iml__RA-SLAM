---
venue: IROS
year: 2022
repo: uiuc-iml__RA-SLAM
url: https://github.com/uiuc-iml/RA-SLAM
commit: 33e8bd6
paper: Real-time Semantic 3D Reconstruction for High-Touch Surface Recognition for Robotic Disinfection
languages: C++, CUDA, Python
ros: none
upstream_docker: none
replication_files: CLAUDE.md, Dockerfile, docker/demo/CMakeLists.txt, docker/demo/headless_eval.cc, docker/demo/prepare_tum.py, docker/demo/evaluate.py, docker/demo/run_demo.sh, docker/demo/run_tests.sh
base_image: nvidia/cuda:11.3.1-devel-ubuntu20.04
gpu_required: "yes"
data: downloaded TUM RGB-D freiburg1_desk (~330 MB, first 150 frames used)
demo: GPU gtests of the voxel hash table, then headless semantic TSDF fusion (repo's TSDFGrid via folder_reader) of 150 TUM frames with GT poses and synthetic oracle ht maps, mesh checked against the depth
run_command: docker build --progress=plain -t osrr/uiuc-iml__ra-slam:demo . && docker run --rm --gpus all --cpus=3 --name osrr_raslam -v <data>:/data osrr/uiuc-iml__ra-slam:demo
result: partial
result_detail: "gtest 4/4 passed; TUM fr1_desk 150 frames: semantic TSDF integration 2.02 ms mean / 1.72 ms median per frame on an RTX 3090 (paper 1.91±0.43 ms), mesh 236k vertices, median error 6.7 mm, 97.1% completeness, 99.9% semantic label agreement; segmentation net (no released weights), ScanNet IoU/AUC and SemanticFusion comparison not reproduced"
fixes: Intel librealsense apt repo no longer resolves, so librealsense v2.50.0 is built from source; Eigen 3.4.0 from source (with Ubuntu's 3.3.7 the GPU hash table silently allocates nothing); CMake 3.22 from pip; OpenVSLAM fork, DBoW2, g2o and Pangolin pinned to commits; libtorch omitted (no weights); headless driver replaces offline_eval, which needs a GLFW window and CUDA-GL interop
image_size: 6.7 GB
build_minutes: 30
work_minutes: 60
date: "2026-12-07"
---

## Summary

RA-SLAM is the perception stack of the UIUC disinfection robot: a CUDA voxel-hashing TSDF that fuses RGB-D frames and per-pixel high-touch (ht) probabilities into a semantic mesh, with an OpenVSLAM fork for poses and a TorchScript ResNet-18 segmentation network. The whole C++/CUDA project builds in Docker (CUDA 11.3, Ubuntu 20.04, dependencies from pinned sources). The repo's GPU unit tests pass. The semantic TSDF integration runs on a TUM RGB-D subsequence with ground-truth poses: it reconstructs an accurate mesh, and its per-frame latency (about 2 ms) matches the paper's 1.91±0.43 ms. The segmentation weights (`ht_lt.pt`) and the authors' training setup were never released, so the 2D network and the paper's ScanNet ht accuracy (AUC 0.73, IoU 54.0) and SemanticFusion comparison (Table II) cannot be reproduced. The semantic fusion is therefore exercised with synthetic oracle ht maps. Result: **partial**.

## Repository

- C++14/CUDA (`utils/tsdf/` voxel hash + TSDF + marching cubes, `modules/` TSDF/renderer/SLAM threads, `cameras/` RealSense/ZED drivers, `segmentation/` libtorch inference, `main/offline_eval`, `main/live_camera`), Python helpers (`python_utils/`).
- Dependencies: CUDA, Eigen, OpenCV, Pangolin, g2o, DBoW2, OpenVSLAM fork `alvinsunyixiao/openvslam@system_inherit`, librealsense2 (REQUIRED), optional libtorch and ZED SDK.
- No Dockerfile. There is a GitHub Actions CI (Ubuntu 18.04, CUDA 11.0) that only builds.
- Not released: the segmentation weights (examples hard-code `/home/roger/disinfect-slam/segmentation/ht_lt.pt`). ScanNet needs a license.

## Steps

1. Read README/INSTALL/CI/CMake. libtorch is optional (`find_package(Torch QUIET)`). Without it, `segmentation`, `disinfect_slam`, `main/` and the ScanNet examples are skipped. Since there are no weights, I left libtorch out. `main/offline_eval` always creates a GLFW window with CUDA-GL interop and calls `cv::imshow`, so it is not headless. `TSDFSystem::terminate()` can also drop queued frames.
2. Wrote `docker/demo/headless_eval.cc`, which reproduces offline_eval's data path (`folder_reader`, the same voxel 0.01 m, truncation 6x voxel, max depth 6 m) and calls `TSDFGrid::Integrate` synchronously (the call `TSDFSystem::Run` makes), timing each frame and dumping the mesh. The Dockerfile appends `add_subdirectory(docker/demo)` to the image's copy of `CMakeLists.txt`; tracked files are untouched. ht maps: p_ht = 0.9 if the back-projected world point has x > median x of frame 0, else 0.1 (lt = 1 - p_ht).
3. `prepare_tum.py` converts TUM fr1_desk to folder_reader format (GT camera->world poses inverted to world->camera, fr1 intrinsics, depth factor 5000). `evaluate.py` computes accuracy (mesh vertex -> depth cloud back-projected with GT poses), completeness, and semantic agreement (vertex p_ht > 0.5 vs side of the plane, excluding a 3-voxel band).
4. Build 1: `curl: (6) Could not resolve host: librealsense.intel.com`. The Intel apt repo is gone, so I build librealsense v2.50.0 from source (library only, RSUSB backend).
5. Build 2 succeeded (OpenVSLAM fork, DBoW2, g2o 9b41a4e, Pangolin ad8b5f8 all built). But at runtime `voxel_hash_test` failed (`NumActiveBlock() Which is: 0`, expected 1), and the TSDF produced 0 voxels / 1 vertex. A probe kernel showed that sm_80 cubins do run on the sm_86 card. The last upstream commit (33e8bd6, "boost CUDA and Eigen version to fix silent eigen == operator fail") points to Eigen: with Ubuntu's Eigen 3.3.7, `==` on `Eigen::Matrix<short,3,1>` silently fails in device code.
6. Build 3: added Eigen 3.4.0 from source (as in INSTALL.md) before the other dependencies. All gtests pass and the reconstruction is correct.

## Result

Host load during the run: load average 5.8 (other replications). The GPU was shared with another process (6.4 GB, ~147 W at start). GPU temperature was 50 C before and 41 C after. The demo takes about 9 s.

```
[demo] 1/3 gtest (GPU voxel hashing)
[       OK ] VoxelHashTest.Single (152 ms)
[       OK ] VoxelHashTest.Multiple (27 ms)
[       OK ] VoxelHashTest.Collision (29 ms)
[  PASSED  ] 3 tests.
[       OK ] VoxelMemTest.Test1 (134 ms)
[  PASSED  ] 1 test.
[demo] 2/3 data: TUM rgbd_dataset_freiburg1_desk (first 150 frames)
[prepare] 150 frames from /data/rgbd_dataset_freiburg1_desk (freiburg1, stride 1) -> /tmp/raslam_out/folder
[demo] 3/3 GPU semantic TSDF integration (headless offline_eval)
[info] [demo] frames=150 size=640x480 voxel=0.01 trunc=0.06 max_depth=6
[info] [demo] integrated 150 frames: mean 2.02 ms (steady 2.02), median 1.72 ms, max 5.08 ms
[info] [demo] valid voxels 3642368, mesh vertices 236407, triangles 349766, ht threshold axis 0 = 0.901
[eval] mesh vertices 236407, depth reference points 831554
[eval] accuracy: median vertex->depth distance 6.7 mm, 91.5% < 20 mm
[eval] completeness: 97.1% of depth points within 50 mm of the mesh
[eval] semantic fusion: 99.91% of 231456 vertices (>3 voxels from the plane) have p_ht>0.5 iff on the ht side; mean p_ht ht side 0.888, lt side 0.107
[demo] RESULT: PASS
```

Comparison with the paper (Sec. V-C.1): semantic TSDF integration latency is 1.91±0.43 ms in the paper (consumer-grade GPU, ScanNet 640x480 depth). Here it is 2.02 ms mean / 1.72 ms median (RTX 3090, shared, TUM 640x480, including host-to-device copies). The integration speed matches. The paper's total throughput (53.1 Hz) is bounded by its 16.9 ms segmentation network, which could not be run.

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/uiuc-iml__RA-SLAM.git
cd uiuc-iml__RA-SLAM
docker build --progress=plain -t osrr/uiuc-iml__ra-slam:demo .
# downloads TUM fr1_desk (~330 MB) into <data> on the first run
docker run --rm --gpus all --cpus=3 --name osrr_raslam -v <data>:/data osrr/uiuc-iml__ra-slam:demo
# options: -e NFRAMES=150 -e VOXEL=0.01 -e SEQ=rgbd_dataset_freiburg1_desk
docker run --rm --gpus all --cpus=3 osrr/uiuc-iml__ra-slam:demo run_tests.sh   # gtests only
```
Outputs (`mesh_vertices.bin`, `mesh_indices.bin`, `mesh_vertices_prob.bin`, `mesh.ply` coloured by p_ht, `meta.txt`) are in `/tmp/raslam_out` inside the container (set `-e OUT=/data/out` to keep them).

## Limitations / notes

- Not reproduced: the 2D high-touch segmentation (ResNet-18 trained on ADE20K; weights not released, and training is out of scope), the ScanNet ht accuracy (AUC 0.73, IoU 54.0 at cutoff 0.4; needs the weights and ScanNet's licensed data), and the SemanticFusion comparison (Table II), which uses the same unavailable model. The ht maps are a synthetic oracle, so the demo validates the probability-fusion and mesh-extraction code, not the semantic quality.
- `main/offline_eval`, `main/live_camera` and `disinfect_slam` are not built (they need libtorch). The ImGui/GLFW renderer is built but not run headless. OpenVSLAM SLAM and the RealSense/ZED camera examples are built but need live cameras.
- Eigen >= 3.4 is required: with 3.3.7 everything builds but the GPU hash table silently does nothing (all tests fail and the mesh is empty).
- `CMAKE_CUDA_ARCHITECTURES` is hard-coded to 61/72/75/80. The sm_80 cubin runs on the RTX 3090 (sm_86). `-march=native` means the image is tuned to the build host's CPU.
- No CPU-only path: the TSDF is CUDA-only.
