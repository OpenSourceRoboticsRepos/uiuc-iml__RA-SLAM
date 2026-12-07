# RA-SLAM (IROS 2022, "Real-time Semantic 3D Reconstruction for High-Touch Surface
# Recognition for Robotic Disinfection") -- replication image.
#
# Builds the full C++/CUDA project (GPU voxel hashing TSDF with semantic integration,
# OpenVSLAM wrapper, camera drivers, gtest unit tests) on CUDA 11.3 / Ubuntu 20.04 with
# the dependency stack from INSTALL.md / .github/workflows/ubuntu.yml (Eigen 3.3.7,
# OpenCV 4.2, g2o, Pangolin, DBoW2, OpenVSLAM fork alvinsunyixiao/openvslam@system_inherit,
# librealsense2). libtorch is NOT installed: the segmentation network weights (ht_lt.pt)
# were never released, so the CMake TORCH_FOUND targets (segmentation, offline_eval,
# disinfect_slam) are skipped; docker/demo/headless_eval.cc replaces main/offline_eval
# without the OpenGL window (it uses the same TSDFSystem / folder_reader code).
#
# Build:
#   docker build --progress=plain -t osrr/uiuc-iml__ra-slam:demo .
# Demo (GPU required; downloads TUM RGB-D fr1/desk ~330 MB into the volume on first run):
#   docker run --rm --gpus all --cpus=3 --name osrr_raslam -v raslam_data:/data \
#       osrr/uiuc-iml__ra-slam:demo
#   env: NFRAMES (default 150) number of frames integrated, VOXEL (default 0.01 m)
# Unit tests only:
#   docker run --rm --gpus all --cpus=3 osrr/uiuc-iml__ra-slam:demo run_tests.sh
FROM nvidia/cuda:11.3.1-devel-ubuntu20.04
SHELL ["/bin/bash", "-o", "pipefail", "-c"]

ENV DEBIAN_FRONTEND=noninteractive TZ=Etc/UTC
ARG JOBS=3

RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential pkg-config git wget curl unzip ca-certificates gnupg software-properties-common \
      python3 python3-pip python3-numpy python3-opencv \
      libatlas-base-dev libsuitesparse-dev libgtk-3-dev \
      libeigen3-dev libopencv-dev libyaml-cpp-dev libgflags-dev libgoogle-glog-dev \
      libglew-dev libglfw3-dev freeglut3-dev libgl1-mesa-dev libegl1-mesa-dev \
      binutils-dev lsb-release python3-scipy \
    && rm -rf /var/lib/apt/lists/* \
    && pip3 install --no-cache-dir cmake==3.22.6

WORKDIR /deps
# Eigen 3.4.0 (INSTALL.md). Ubuntu's 3.3.7 builds but the voxel hash table silently fails on the
# GPU (upstream commit 33e8bd6: "boost CUDA and Eigen version to fix silent eigen == operator fail")
RUN wget -q https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.tar.gz \
    && tar xzf eigen-3.4.0.tar.gz && cd eigen-3.4.0 && mkdir build && cd build \
    && cmake -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF .. && make install \
    && cd /deps && rm -rf eigen-3.4.0*
# librealsense2: the Intel apt repo (librealsense.intel.com) no longer resolves, so build v2.50.0
# from source (library only, RSUSB backend, no examples/viewer)
RUN apt-get update && apt-get install -y --no-install-recommends libusb-1.0-0-dev libssl-dev \
    && rm -rf /var/lib/apt/lists/* \
    && git clone --depth 1 -b v2.50.0 https://github.com/IntelRealSense/librealsense.git && cd librealsense \
    && mkdir build && cd build \
    && cmake -DCMAKE_BUILD_TYPE=Release -DBUILD_EXAMPLES=OFF -DBUILD_GRAPHICAL_EXAMPLES=OFF \
         -DBUILD_UNIT_TESTS=OFF -DBUILD_TOOLS=OFF -DFORCE_RSUSB_BACKEND=ON -DBUILD_WITH_TM2=OFF \
         -DCHECK_FOR_UPDATES=OFF -DBUILD_WITH_CUDA=OFF .. \
    && make -j${JOBS} && make install && cd /deps && rm -rf librealsense

# g2o (commit pinned in INSTALL.md)
RUN git clone https://github.com/RainerKuemmerle/g2o.git && cd g2o \
    && git checkout 9b41a4ea5ade8e1250b9c1b279f3a9c098811b5a && mkdir build && cd build \
    && cmake -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS=-std=c++11 -DBUILD_SHARED_LIBS=ON \
         -DBUILD_UNITTESTS=OFF -DG2O_USE_CHOLMOD=OFF -DG2O_USE_CSPARSE=ON -DG2O_USE_OPENGL=OFF \
         -DG2O_USE_OPENMP=ON -DG2O_BUILD_APPS=OFF -DG2O_BUILD_EXAMPLES=OFF .. \
    && make -j${JOBS} && make install && cd /deps && rm -rf g2o
# Pangolin (commit pinned in INSTALL.md)
RUN git clone https://github.com/stevenlovegrove/Pangolin.git && cd Pangolin \
    && git checkout ad8b5f83222291c51b4800d5a5873b0e90a0cf81 && mkdir build && cd build \
    && cmake -DCMAKE_BUILD_TYPE=Release -DBUILD_EXAMPLES=OFF -DBUILD_TESTS=OFF \
         -DBUILD_PANGOLIN_FFMPEG=OFF -DBUILD_PANGOLIN_PYTHON=OFF .. \
    && make -j${JOBS} && make install && cd /deps && rm -rf Pangolin
# DBoW2 (fork used by OpenVSLAM, as in the CI workflow)
RUN git clone https://github.com/shinsumicco/DBoW2.git && cd DBoW2 \
    && git checkout e8cc74d24705d0ad61b68df4e1086d1deff67136 && mkdir build && cd build \
    && cmake -DCMAKE_BUILD_TYPE=Release .. && make -j${JOBS} && make install && cd /deps && rm -rf DBoW2
# OpenVSLAM custom fork (exposes private members); branch system_inherit
RUN git clone https://github.com/alvinsunyixiao/openvslam.git && cd openvslam \
    && git checkout a9bab6da4f90229aa5dfbf73f32e0fca160b66de && mkdir build && cd build \
    && cmake -DCMAKE_BUILD_TYPE=Release -DUSE_PANGOLIN_VIEWER=ON -DINSTALL_PANGOLIN_VIEWER=ON \
         -DUSE_SOCKET_PUBLISHER=OFF -DUSE_STACK_TRACE_LOGGER=OFF -DBOW_FRAMEWORK=DBoW2 \
         -DBUILD_TESTS=OFF -DBUILD_EXAMPLES=OFF .. \
    && make -j${JOBS} && make install && cd /deps && rm -rf openvslam && ldconfig

# RA-SLAM itself
COPY . /ws/RA-SLAM
WORKDIR /ws/RA-SLAM
# hook the headless demo driver into the build (image copy only; tracked files untouched)
RUN echo 'add_subdirectory(docker/demo)' >> CMakeLists.txt \
    && mkdir build && cd build \
    && cmake -DCMAKE_BUILD_TYPE=Release .. \
    && make -j${JOBS} 2>&1 | tail -n 40 && test -x docker/demo/headless_eval

RUN cp docker/demo/run_demo.sh docker/demo/run_tests.sh /usr/local/bin/ && chmod +x /usr/local/bin/run_*.sh
ENV PYTHONDONTWRITEBYTECODE=1
CMD ["run_demo.sh"]
