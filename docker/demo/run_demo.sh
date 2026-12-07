#!/bin/bash
# RA-SLAM replication demo: GPU unit tests + semantic TSDF fusion of a TUM RGB-D subsequence.
set -o pipefail
SEQ=${SEQ:-rgbd_dataset_freiburg1_desk}
NFRAMES=${NFRAMES:-150}
VOXEL=${VOXEL:-0.01}
DATA=${DATA:-/data}
OUT=${OUT:-/tmp/raslam_out}
mkdir -p "$DATA" "$OUT"
fail() { echo "[demo] $*"; echo "[demo] RESULT: FAIL"; exit 1; }

echo "[demo] 1/3 gtest (GPU voxel hashing)"
run_tests.sh 2>&1 | grep -E "^\[( +OK| +PASSED|  FAILED| +FAILED)|RUN" ; [ ${PIPESTATUS[0]} -eq 0 ] || fail "unit tests failed"

echo "[demo] 2/3 data: TUM $SEQ (first $NFRAMES frames)"
if [ ! -f "$DATA/$SEQ/groundtruth.txt" ]; then
  fr=$(echo "$SEQ" | sed -E 's/rgbd_dataset_(freiburg[0-9]).*/\1/')
  wget -q -O "$DATA/$SEQ.tgz" "https://cvg.cit.tum.de/rgbd/dataset/$fr/$SEQ.tgz" || fail "download failed"
  tar -xzf "$DATA/$SEQ.tgz" -C "$DATA" && rm -f "$DATA/$SEQ.tgz"
fi
rm -rf "$OUT/folder" && python3 -I /ws/RA-SLAM/docker/demo/prepare_tum.py "$DATA/$SEQ" "$OUT/folder" "$NFRAMES" || fail "prepare failed"

echo "[demo] 3/3 GPU semantic TSDF integration (headless offline_eval)"
/ws/RA-SLAM/build/docker/demo/headless_eval "$OUT/folder" "$OUT" "$NFRAMES" "$VOXEL" || fail "integration failed"
python3 -I /ws/RA-SLAM/docker/demo/evaluate.py "$OUT/folder" "$OUT" || fail "evaluation thresholds not met"
echo "[demo] RESULT: PASS"
