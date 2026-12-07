#!/usr/bin/env python3
"""Evaluate the reconstructed mesh against the input depth (GT poses) and the synthetic ht labels.

usage: evaluate.py <folder> <out_dir>
"""
import os
import sys

import cv2
import numpy as np
from scipy.spatial import cKDTree


def main():
    folder, out = sys.argv[1], sys.argv[2]
    meta = dict(l.split() for l in open(os.path.join(out, "meta.txt")))
    n, axis, thresh, voxel = int(meta["frames"]), int(meta["axis"]), float(meta["thresh"]), float(meta["voxel"])
    V = np.fromfile(os.path.join(out, "mesh_vertices.bin"), dtype=np.float32).reshape(-1, 3)
    P = np.fromfile(os.path.join(out, "mesh_vertices_prob.bin"), dtype=np.float32)
    cfg = dict(l.split(": ") for l in open(os.path.join(folder, "camera_config.yaml")).read().splitlines())
    fx, fy, cx, cy = (float(cfg[k]) for k in ("Camera.fx", "Camera.fy", "Camera.cx", "Camera.cy"))
    fac = float(cfg["depthmap_factor"])
    traj = {int(r[0]): r[1:].reshape(3, 4) for r in np.loadtxt(os.path.join(folder, "trajectory.txt"))}

    pts = []
    for i in range(0, n, 5):
        d = cv2.imread(os.path.join(folder, f"{i}_depth.png"), cv2.IMREAD_UNCHANGED).astype(np.float32) / fac
        v, u = np.mgrid[0:d.shape[0]:2, 0:d.shape[1]:2]
        z = d[v, u]
        m = (z > 0) & (z < 6.0)
        pc = np.stack([(u[m] - cx) * z[m] / fx, (v[m] - cy) * z[m] / fy, z[m]], 1)
        R, t = traj[i][:, :3], traj[i][:, 3]
        pts.append((pc - t) @ R)  # camera->world: R^T (p - t)
    G = np.concatenate(pts)
    G = G[np.unique(np.floor(G / 0.005).astype(np.int64), axis=0, return_index=True)[1]]

    dv, _ = cKDTree(G).query(V)
    dg, _ = cKDTree(V).query(G)
    acc_med, acc2 = float(np.median(dv)), float(np.mean(dv < 0.02))
    comp5 = float(np.mean(dg < 0.05))
    far = np.abs(V[:, axis] - thresh) > 3 * voxel
    sem = float(np.mean((P[far] > 0.5) == (V[far, axis] > thresh)))
    print(f"[eval] mesh vertices {len(V)}, depth reference points {len(G)}")
    print(f"[eval] accuracy: median vertex->depth distance {acc_med*1000:.1f} mm, {acc2*100:.1f}% < 20 mm")
    print(f"[eval] completeness: {comp5*100:.1f}% of depth points within 50 mm of the mesh")
    print(f"[eval] semantic fusion: {sem*100:.2f}% of {int(far.sum())} vertices (>3 voxels from the plane) "
          f"have p_ht>0.5 iff on the ht side; mean p_ht ht side {P[far & (V[:,axis]>thresh)].mean():.3f}, "
          f"lt side {P[far & (V[:,axis]<=thresh)].mean():.3f}")
    ok = acc_med < 0.015 and acc2 > 0.9 and comp5 > 0.8 and sem > 0.95
    with open(os.path.join(out, "mesh.ply"), "w") as f:  # coloured by p_ht, for inspection
        f.write(f"ply\nformat ascii 1.0\nelement vertex {len(V)}\nproperty float x\nproperty float y\n"
                f"property float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
        for p, q in zip(V, P):
            f.write(f"{p[0]:.4f} {p[1]:.4f} {p[2]:.4f} {int(255*q)} 0 {int(255*(1-q))}\n")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
