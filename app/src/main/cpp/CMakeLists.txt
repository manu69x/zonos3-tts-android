# The app's native library: the JNI bridge, linked against the ZONOS3-Mini core cross-compiled
# for Android by scripts/build.sh. That script also passes the dependency locations:
#
#   ZONOS3_SERVER_DIR   ZONOS3-Mini/servers/ggml        sources, vendor headers, ggml headers
#   ZONOS3_CORE_BUILD   CMake build directory holding   libzonos3*.a, textnorm/, ggml/src/*.so
#   ORT_DIR             ONNX Runtime                    include/onnxruntime_c_api.h, libonnxruntime.so
#
# Example:
#   cmake -S app/src/main/cpp -B build/jni -G Ninja \
#         -DCMAKE_TOOLCHAIN_FILE=$NDK/build/cmake/android.toolchain.cmake \
#         -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-28 -DCMAKE_BUILD_TYPE=Release \
#         -DZONOS3_SERVER_DIR=build/upstream/servers/ggml -DZONOS3_CORE_BUILD=build/core -DORT_DIR=build/ort
cmake_minimum_required(VERSION 3.22)
project(zonos3tts C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(ZONOS3_SERVER_DIR "" CACHE PATH "ZONOS3-Mini/servers/ggml")
set(ZONOS3_CORE_BUILD "" CACHE PATH "build directory of the ZONOS3-Mini core for Android")
set(ORT_DIR "" CACHE PATH "ONNX Runtime headers and arm64 library (from the onnxruntime-android AAR)")
if (NOT ZONOS3_SERVER_DIR OR NOT ZONOS3_CORE_BUILD OR NOT ORT_DIR)
    message(FATAL_ERROR "Pass -DZONOS3_SERVER_DIR, -DZONOS3_CORE_BUILD and -DORT_DIR (see the comment at the top).")
endif()

add_library(zonos3tts SHARED zonos3_jni.cpp qnn_rt.cpp)

# The QAIRT (QNN) headers of the bundled runtime libraries.
target_include_directories(zonos3tts PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/qnn-include/QNN)

target_include_directories(zonos3tts PRIVATE
    ${ZONOS3_SERVER_DIR}/src
    ${ZONOS3_SERVER_DIR}/vendor
    ${ZONOS3_SERVER_DIR}/ggml/include
    ${ZONOS3_SERVER_DIR}/../../third_party/zyphra-textnorm/include
    ${ORT_DIR}/include)

target_link_libraries(zonos3tts
    ${ZONOS3_CORE_BUILD}/libzonos3.a
    ${ZONOS3_CORE_BUILD}/libzonos3-text.a
    ${ZONOS3_CORE_BUILD}/libzonos3-audio.a
    ${ZONOS3_CORE_BUILD}/libzonos3-lmdb.a
    ${ZONOS3_CORE_BUILD}/libzonos3-json-schema.a
    ${ZONOS3_CORE_BUILD}/textnorm/aarch64-linux-android/release/libzyphra_textnorm.a
    ${ZONOS3_CORE_BUILD}/ggml/src/libggml.so
    ${ZONOS3_CORE_BUILD}/ggml/src/libggml-base.so
    ${ZONOS3_CORE_BUILD}/ggml/src/libggml-cpu.so
    ${ORT_DIR}/libonnxruntime.so
    log)
