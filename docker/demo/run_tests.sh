#!/bin/bash
# Run the repo's GPU unit tests (gtest: voxel hash table / voxel memory pool).
set -o pipefail
cd /ws/RA-SLAM/build/utils/tests || exit 1
./voxel_hash_test && ./voxel_mem_test
