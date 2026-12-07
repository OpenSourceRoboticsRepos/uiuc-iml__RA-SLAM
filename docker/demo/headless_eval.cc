// Headless version of main/offline_eval.cc for the replication demo.
// Same data path (folder_reader) and the same GPU TSDF integration (TSDFGrid::Integrate, which is
// what TSDFSystem::Run calls), but without the OpenGL renderer / cv::imshow and run synchronously
// so per-frame integration time can be measured and no queued frame is dropped at shutdown.
//
// The released code has no segmentation weights, so the high-touch (ht) probability maps are
// produced by a synthetic "oracle": a pixel gets p_ht = 0.9 if its back-projected world point has
// coordinate[axis] > threshold, else 0.1 (lt = 1 - ht). After fusion, mesh vertices on the ht side
// of the plane should have probability > 0.5, which checks the semantic (log-odds weighted) fusion.
#include <spdlog/spdlog.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include <cuda_runtime.h>
#include <opencv2/opencv.hpp>

#include "utils/offline_data_provider/folder_reader.h"
#include "utils/tsdf/voxel_tsdf.cuh"

int main(int argc, char* argv[]) {
  if (argc < 3) {
    std::cerr << "usage: headless_eval <folder> <out_dir> [nframes] [voxel_size] [axis] [thresh]\n";
    return 1;
  }
  const std::string folder = argv[1], out = argv[2];
  folder_reader reader(folder);
  int n = reader.get_size();
  if (argc > 3) n = std::min(n, std::atoi(argv[3]));
  const float voxel = argc > 4 ? std::atof(argv[4]) : 0.01f;
  const int axis = argc > 5 ? std::atoi(argv[5]) : 0;
  const bool thresh_given = argc > 6;
  float thresh = thresh_given ? std::atof(argv[6]) : 0.f;
  const float max_depth = 6.f;  // as in offline_eval
  const auto K = reader.get_camera_intrinsics();
  const SE3<float> extr = reader.get_camera_extrinsics();

  spdlog::info("[demo] frames={} size={}x{} voxel={} trunc={} max_depth={}", n, reader.get_width(),
               reader.get_height(), voxel, voxel * 6, max_depth);
  TSDFGrid tsdf(voxel, voxel * 6);

  cv::Mat rgb, depth_raw, depth;
  std::vector<double> times;
  for (int i = 0; i < n; ++i) {
    const SE3<float> cam_T_world = extr * reader.get_camera_pose_by_id(i);
    reader.get_color_frame_by_id(&rgb, i);
    reader.get_depth_frame_by_id(&depth_raw, i);
    depth_raw.convertTo(depth, CV_32FC1, 1. / reader.get_depth_map_factor());

    const SE3<float> world_T_cam = cam_T_world.Inverse();
    if (i == 0 && !thresh_given) {  // median of the first frame's world coordinate
      std::vector<float> vals;
      for (int v = 0; v < depth.rows; v += 4)
        for (int u = 0; u < depth.cols; u += 4) {
          const float z = depth.at<float>(v, u);
          if (z <= 0 || z > max_depth) continue;
          Eigen::Vector3f pc((u - K.cx) * z / K.fx, (v - K.cy) * z / K.fy, z);
          vals.push_back(world_T_cam.Apply(pc)[axis]);
        }
      std::nth_element(vals.begin(), vals.begin() + vals.size() / 2, vals.end());
      thresh = vals[vals.size() / 2];
    }
    cv::Mat ht(depth.rows, depth.cols, CV_32FC1, cv::Scalar(0.5f));
    for (int v = 0; v < depth.rows; ++v)
      for (int u = 0; u < depth.cols; ++u) {
        const float z = depth.at<float>(v, u);
        if (z <= 0) continue;
        Eigen::Vector3f pc((u - K.cx) * z / K.fx, (v - K.cy) * z / K.fy, z);
        ht.at<float>(v, u) = world_T_cam.Apply(pc)[axis] > thresh ? 0.9f : 0.1f;
      }
    cv::Mat lt = 1.0f - ht;

    const auto t0 = std::chrono::steady_clock::now();
    tsdf.Integrate(rgb, depth, ht, lt, max_depth, K, cam_T_world);
    cudaDeviceSynchronize();
    const auto t1 = std::chrono::steady_clock::now();
    times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
  }

  std::vector<Eigen::Vector3f> verts;
  std::vector<Eigen::Vector3i> idx;
  std::vector<float> prob;
  tsdf.GatherValidMesh(&verts, &idx, &prob);
  const auto voxels = tsdf.GatherValidSemantic();

  std::ofstream(out + "/mesh_vertices.bin", std::ios::binary)
      .write((char*)verts.data(), verts.size() * sizeof(Eigen::Vector3f));
  std::ofstream(out + "/mesh_indices.bin", std::ios::binary)
      .write((char*)idx.data(), idx.size() * sizeof(Eigen::Vector3i));
  std::ofstream(out + "/mesh_vertices_prob.bin", std::ios::binary)
      .write((char*)prob.data(), prob.size() * sizeof(float));

  std::vector<double> s = times;
  std::sort(s.begin(), s.end());
  double mean = 0;
  for (double t : times) mean += t;
  mean /= std::max<size_t>(1, times.size());
  // skip first frame (CUDA warm-up) for the steady-state mean
  double mean_ss = 0;
  for (size_t i = 1; i < times.size(); ++i) mean_ss += times[i];
  mean_ss /= std::max<size_t>(1, times.size() - 1);
  std::ofstream meta(out + "/meta.txt");
  meta << "frames " << n << "\nvoxel " << voxel << "\naxis " << axis << "\nthresh " << thresh
       << "\nvertices " << verts.size() << "\ntriangles " << idx.size() << "\nvoxels "
       << voxels.size() << "\nint_ms_mean " << mean << "\nint_ms_mean_steady " << mean_ss
       << "\nint_ms_median " << s[s.size() / 2] << "\nint_ms_max " << s.back() << "\n";
  spdlog::info("[demo] integrated {} frames: mean {:.2f} ms (steady {:.2f}), median {:.2f} ms, max {:.2f} ms",
               n, mean, mean_ss, s[s.size() / 2], s.back());
  spdlog::info("[demo] valid voxels {}, mesh vertices {}, triangles {}, ht threshold axis {} = {:.3f}",
               voxels.size(), verts.size(), idx.size(), axis, thresh);
  return verts.empty() ? 2 : 0;
}
