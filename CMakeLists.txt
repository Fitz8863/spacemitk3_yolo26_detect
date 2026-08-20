cmake_minimum_required(VERSION 3.16)
project(yolo26_k3_opencv_rvv LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type")

# On K3, explicitly select the SpacemiT RVV OpenCV package:
#   cmake -S . -B build -DOpenCV_DIR=/opt/opencv-spacemit/lib/cmake/opencv4
# If OpenCV_DIR is omitted, CMake uses its normal package search path.
find_package(OpenCV REQUIRED COMPONENTS core imgproc highgui)
find_path(DRM_INCLUDE_DIR drm/drm_fourcc.h
    PATHS /usr/include /usr/include/riscv64-linux-gnu /usr/local/include)
find_package(Threads REQUIRED)

find_path(FFMPEG_INCLUDE_DIR libavcodec/avcodec.h
    PATHS /usr/include /usr/include/riscv64-linux-gnu /usr/local/include)
find_library(AVCODEC_LIBRARY avcodec)
find_library(AVFORMAT_LIBRARY avformat)
find_library(AVUTIL_LIBRARY avutil)
find_file(AVDEVICE_LIBRARY NAMES libavdevice.so.62 libavdevice.so
    PATHS /usr/lib/riscv64-linux-gnu /usr/lib /usr/local/lib)
find_library(SWSCALE_LIBRARY swscale)
if(NOT FFMPEG_INCLUDE_DIR OR NOT AVCODEC_LIBRARY OR NOT AVFORMAT_LIBRARY OR
   NOT AVUTIL_LIBRARY OR NOT AVDEVICE_LIBRARY)
    message(FATAL_ERROR "FFmpeg development headers/libraries are required (libavcodec, libavformat, libavutil, libavdevice)")
endif()

add_executable(yolo26_camera
    src/main.cpp
    src/ffmpeg_camera.cpp
    src/opencv_rvv_preprocess.cpp
    src/yolo26_detector.cpp
)

target_include_directories(yolo26_camera PRIVATE
    ${OpenCV_INCLUDE_DIRS}
    /usr/include
    ${FFMPEG_INCLUDE_DIR}
    ${DRM_INCLUDE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(yolo26_camera PRIVATE
    ${OpenCV_LIBS}
    onnxruntime
    ${AVCODEC_LIBRARY}
    ${AVFORMAT_LIBRARY}
    ${AVUTIL_LIBRARY}
    ${AVDEVICE_LIBRARY}
    spacemit_ep
    Threads::Threads
    dl
)

target_compile_options(yolo26_camera PRIVATE -O3 -ffast-math -Wall -Wextra -Wpedantic)

message(STATUS "OpenCV version: ${OpenCV_VERSION}")
message(STATUS "OpenCV include dirs: ${OpenCV_INCLUDE_DIRS}")
message(STATUS "OpenCV libraries: ${OpenCV_LIBS}")
message(STATUS "OpenCV library dirs: ${OpenCV_LIBRARY_DIRS}")
message(STATUS "OpenCV RVV project: OpenCL dependency disabled")
