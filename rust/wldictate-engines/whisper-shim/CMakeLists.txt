# libwlwhisper.so for wl-dictate's Whisper add-on: whisper.cpp + wl_whisper.c.
# Build with utils/build_whisper_addon.sh (flags, arch list, packaging); manual:
#   cmake -S . -B build -DWHISPER_SRC=/path/to/whisper.cpp -DGGML_CUDA=ON \
#         -DCMAKE_CUDA_ARCHITECTURES="75;86;89" -DCMAKE_BUILD_TYPE=Release
cmake_minimum_required(VERSION 3.18)
project(wl_whisper C CXX)
set(WHISPER_SRC "" CACHE PATH "whisper.cpp checkout")
set(BUILD_SHARED_LIBS OFF)
set(WHISPER_BUILD_EXAMPLES OFF)
set(WHISPER_BUILD_TESTS OFF)
set(WHISPER_BUILD_SERVER OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
add_subdirectory(${WHISPER_SRC} whisper EXCLUDE_FROM_ALL)
add_library(wlwhisper SHARED wl_whisper.c)
target_link_libraries(wlwhisper PRIVATE whisper)
target_include_directories(wlwhisper PRIVATE ${WHISPER_SRC}/include)
