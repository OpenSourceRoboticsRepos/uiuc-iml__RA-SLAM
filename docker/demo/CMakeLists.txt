# Headless replacement of main/offline_eval (no GLFW window, no libtorch); added to the
# build inside the Docker image only (see Dockerfile).
add_executable(headless_eval headless_eval.cc)
target_link_libraries(headless_eval PRIVATE tsdf_utils folder_reader cuda_util yaml-cpp ${OpenCV_LIBS})
target_include_directories(headless_eval PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
