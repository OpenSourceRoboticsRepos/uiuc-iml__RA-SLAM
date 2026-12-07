#!/usr/bin/env python3
"""Convert a TUM RGB-D sequence into RA-SLAM's folder_reader format.

Writes <out>/{i}_rgb.png, {i}_depth.png, trajectory.txt ("i" + row-major 3x4 cam_T_world, i.e. the
world->camera transform, inverse of the TUM ground-truth camera pose) and camera_config.yaml.
usage: prepare_tum.py <tum_seq_dir> <out_dir> <nframes> [stride]
"""
import os
import shutil
import sys

import numpy as np

FR_INTR = {  # TUM ROS-default calibration (also in configs/TUM_RGBD_rgbd_1.yaml style)
    "freiburg1": (517.306408, 516.469215, 318.643040, 255.313989),
    "freiburg2": (520.908620, 521.007327, 325.141442, 249.701764),
    "freiburg3": (535.4, 539.2, 320.1, 247.6),
}


def read_list(path):
    out = []
    for line in open(path):
        if line.startswith("#") or not line.strip():
            continue
        p = line.split()
        out.append((float(p[0]), p[1:]))
    return out


def nearest(ts, items, max_dt=0.02):
    arr = np.array([t for t, _ in items])
    j = int(np.argmin(np.abs(arr - ts)))
    return items[j] if abs(arr[j] - ts) < max_dt else None


def quat_to_R(qx, qy, qz, qw):
    x, y, z, w = qx, qy, qz, qw
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def main():
    seq, out, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
    stride = int(sys.argv[4]) if len(sys.argv) > 4 else 1
    os.makedirs(out, exist_ok=True)
    rgb = read_list(os.path.join(seq, "rgb.txt"))
    depth = read_list(os.path.join(seq, "depth.txt"))
    gt = read_list(os.path.join(seq, "groundtruth.txt"))
    fr = next(k for k in FR_INTR if k in os.path.basename(os.path.normpath(seq)))
    fx, fy, cx, cy = FR_INTR[fr]
    lines, k = [], 0
    for ts, (rgb_file,) in rgb[::stride]:
        d = nearest(ts, depth)
        g = nearest(ts, gt)
        if d is None or g is None:
            continue
        t = np.array(list(map(float, g[1][:3])))
        R = quat_to_R(*map(float, g[1][3:7]))
        Rinv, tinv = R.T, -R.T @ t  # world->camera
        M = np.hstack([Rinv, tinv[:, None]])
        shutil.copy(os.path.join(seq, rgb_file), os.path.join(out, f"{k}_rgb.png"))
        shutil.copy(os.path.join(seq, d[1][0]), os.path.join(out, f"{k}_depth.png"))
        lines.append(f"{k} " + " ".join(f"{v:.8f}" for v in M.reshape(-1)))
        k += 1
        if k >= n:
            break
    open(os.path.join(out, "trajectory.txt"), "w").write("\n".join(lines) + "\n")
    with open(os.path.join(out, "camera_config.yaml"), "w") as f:
        f.write(f"Camera.fx: {fx}\nCamera.fy: {fy}\nCamera.cx: {cx}\nCamera.cy: {cy}\n"
                f"depthmap_factor: 5000.0\n")
    print(f"[prepare] {k} frames from {seq} ({fr}, stride {stride}) -> {out}")


if __name__ == "__main__":
    main()
