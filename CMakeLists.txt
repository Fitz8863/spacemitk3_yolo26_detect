cmake_minimum_required(VERSION 3.16)
project(yolo26_k3 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type")

find_package(OpenCV REQUIRED COMPONENTS core imgproc highgui videoio)
find_package(OpenCL REQUIRED)
find_package(Threads REQUIRED)

add_executable(yolo26_camera
    src/main.cpp
    src/gstreamer_camera.cpp
    src/opencl_preprocess.cpp
    src/yolo26_detector.cpp
)

target_include_directories(yolo26_camera PRIVATE
    ${OpenCV_INCLUDE_DIRS}
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(yolo26_camera PRIVATE
    ${OpenCV_LIBS}
    OpenCL::OpenCL
    onnxruntime
    spacemit_ep
    Threads::Threads
    dl
)

target_compile_options(yolo26_camera PRIVATE -O3 -ffast-math -Wall -Wextra -Wpedantic)
