#!/usr/bin/env bash
# Builds the release APK on Linux (tested on x86_64 Ubuntu; macOS should work too).
#
# Everything that is not in this repository is fetched into build/ and pinned:
#   - ZONOS3-Mini at the commit this app was developed against, with the ggml and
#     zyphra-textnorm submodules (patches/ is applied on top);
#   - ONNX Runtime for Android (AAR) from Maven Central.
#
# Prerequisites (see README.md, "Building from source"): JDK 17, Gradle 8.10+, the Android
# SDK with the NDK and CMake listed below, CMake >= 3.22, Ninja, a C++ toolchain, Rust with
# the aarch64-linux-android target.
#
# Environment:
#   ANDROID_HOME     SDK location (default: $HOME/android-sdk)
#   NDK_VERSION      default: 27.2.12479018
#   SDK_CMAKE        CMake inside the SDK (default: 3.31.1)
#   GRADLE           gradle executable (default: gradle on PATH, else ./gradlew)
#   JOBS             parallel build jobs (default: nproc)
#   SKIP_FETCH=1     reuse build/ as it is (no clone, no patch, no download)
#
# Output: app/build/outputs/apk/release/app-release.apk
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
WORK=$ROOT/build
APP=$ROOT/app

UPSTREAM=https://github.com/Zyphra/ZONOS3-Mini.git
# The commit the app was developed and tested against (2026-11-17).
UPSTREAM_COMMIT=a50e14117d99181ba7f28047b451ba03ba1a09a9
ORT_VERSION=1.23.0
ORT_AAR_URL=https://repo1.maven.org/maven2/com/microsoft/onnxruntime/onnxruntime-android/$ORT_VERSION/onnxruntime-android-$ORT_VERSION.aar

export ANDROID_HOME=${ANDROID_HOME:-$HOME/android-sdk}
NDK_VERSION=${NDK_VERSION:-27.2.12479018}
SDK_CMAKE=${SDK_CMAKE:-3.31.1}
JOBS=${JOBS:-$(nproc)}
NDK=$ANDROID_HOME/ndk/$NDK_VERSION
export CARGO_BUILD_TARGET=aarch64-linux-android
TOOLCHAIN=$NDK/toolchains/llvm/prebuilt/linux-x86_64
[ -d "$TOOLCHAIN" ] || TOOLCHAIN=$NDK/toolchains/llvm/prebuilt/darwin-x86_64
export CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER=$TOOLCHAIN/bin/aarch64-linux-android28-clang
export CC_aarch64_linux_android=$TOOLCHAIN/bin/aarch64-linux-android28-clang
export AR_aarch64_linux_android=$TOOLCHAIN/bin/llvm-ar
export PATH=$ANDROID_HOME/cmake/$SDK_CMAKE/bin:$HOME/.cargo/bin:$PATH

log() { printf '\n== %s\n' "$*"; }

# ---------------------------------------------------------------- checks
for tool in git cmake ninja cargo rustc java unzip; do
    command -v "$tool" >/dev/null || { echo "missing tool: $tool (see the header of this script)"; exit 1; }
done
if ! rustup target list --installed 2>/dev/null | grep -qx aarch64-linux-android; then
    echo "Rust target missing: rustup target add aarch64-linux-android"; exit 1
fi
for dir in "platforms/android-36" "build-tools" "cmake/$SDK_CMAKE" "ndk/$NDK_VERSION"; do
    [ -d "$ANDROID_HOME/$dir" ] || {
        echo "SDK component missing: $ANDROID_HOME/$dir -- install it with:"
        echo "  sdkmanager \"platforms;android-36\" \"build-tools;34.0.0\" \"cmake;$SDK_CMAKE\" \"ndk;$NDK_VERSION\""
        exit 1
    }
done

# ---------------------------------------------------------------- sources and dependencies
if [ "${SKIP_FETCH:-0}" != 1 ]; then
    log "ZONOS3-Mini @ $UPSTREAM_COMMIT"
    rm -rf "$WORK/upstream"
    mkdir -p "$WORK"
    git clone "$UPSTREAM" "$WORK/upstream"
    git -C "$WORK/upstream" checkout "$UPSTREAM_COMMIT"
    git -C "$WORK/upstream" submodule update --init servers/ggml/ggml third_party/zyphra-textnorm
    log "applying patches/"
    git -C "$WORK/upstream" apply "$ROOT"/patches/*.patch

    log "ONNX Runtime $ORT_VERSION (AAR)"
    rm -rf "$WORK/ort" && mkdir -p "$WORK/ort"
    curl -fL --retry 3 -o "$WORK/ort.aar" "$ORT_AAR_URL"
    unzip -q -o "$WORK/ort.aar" 'jni/arm64-v8a/libonnxruntime.so' 'headers/*' -d "$WORK/ort"
    mv "$WORK/ort/headers" "$WORK/ort/include"
    mv "$WORK/ort/jni/arm64-v8a/libonnxruntime.so" "$WORK/ort/libonnxruntime.so"
fi
SERVER=$WORK/upstream/servers/ggml

# ---------------------------------------------------------------- patches (idempotent)
# git apply --reverse --check succeeds exactly when the patch is already in the tree,
# which makes this step safe to re-run after a SKIP_FETCH=1 iteration.
log "applying patches/"
for patch in "$ROOT"/patches/*.patch; do
    if git -C "$WORK/upstream" apply --reverse --check "$patch" 2>/dev/null; then
        echo "already applied: $(basename "$patch")"
    else
        git -C "$WORK/upstream" apply "$patch"
        echo "applied: $(basename "$patch")"
    fi
done

# ---------------------------------------------------------------- core (ZONOS3-Mini for arm64)
# CPU only: no Vulkan backend, so no shader compiler or Vulkan headers are needed.
# The text normalizer is a Rust library with fat link-time optimization: its build alone
# takes about half an hour.
log "core build (this is the long step)"
cmake -S "$SERVER" -B "$WORK/core" -G Ninja \
    -DCMAKE_TOOLCHAIN_FILE="$NDK/build/cmake/android.toolchain.cmake" \
    -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-28 \
    -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=OFF -DGGML_OPENMP=OFF
cmake --build "$WORK/core" -j "$JOBS" --target zonos3-cli

# ---------------------------------------------------------------- JNI bridge
log "JNI library"
cmake -S "$APP/src/main/cpp" -B "$WORK/jni" -G Ninja \
    -DCMAKE_TOOLCHAIN_FILE="$NDK/build/cmake/android.toolchain.cmake" \
    -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-28 \
    -DCMAKE_BUILD_TYPE=Release \
    -DZONOS3_SERVER_DIR="$SERVER" -DZONOS3_CORE_BUILD="$WORK/core" -DORT_DIR="$WORK/ort"
cmake --build "$WORK/jni" -j "$JOBS" --target zonos3tts

# ---------------------------------------------------------------- stage and package
log "staging native libraries"
STAGE=$APP/src/main/jniLibs/arm64-v8a
rm -rf "$APP/src/main/jniLibs" && mkdir -p "$STAGE"
cp "$WORK/jni/libzonos3tts.so" \
   "$WORK/core/ggml/src/libggml.so" "$WORK/core/ggml/src/libggml-base.so" "$WORK/core/ggml/src/libggml-cpu.so" \
   "$WORK/ort/libonnxruntime.so" "$STAGE/"

# Optional Qualcomm QNN runtime for NPU (DSP) acceleration: the ARM-side libraries go into
# jniLibs and the Hexagon skeleton into assets (the app extracts it on first NPU use).
# qnn-runtime/ is not committed to the repository (Qualcomm license) — see its README.
if [ -d "$ROOT/qnn-runtime/arm64-v8a" ]; then
    cp "$ROOT"/qnn-runtime/arm64-v8a/*.so "$STAGE/"
    echo "QNN runtime libraries staged"
fi
if [ -d "$ROOT/qnn-runtime/dsp" ]; then
    mkdir -p "$APP/src/main/assets/qnn"
    cp "$ROOT"/qnn-runtime/dsp/*.so "$APP/src/main/assets/qnn/"
    echo "QNN DSP skeleton staged"
fi

log "APK"
cd "$ROOT"
if [ -z "${GRADLE:-}" ]; then
    if command -v gradle >/dev/null; then GRADLE=gradle; else GRADLE=./gradlew; fi
fi
# a stale build dir kept old native libraries from being re-packaged in earlier builds
rm -rf "$APP/build"
"$GRADLE" --no-daemon assembleRelease

APK=$APP/build/outputs/apk/release/app-release.apk
log "done: $APK"
ls -l "$APK"
sha256sum "$APK"
