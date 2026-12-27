#!/usr/bin/env bash
# build-modellib.sh <name> -- compile <name>_model.cpp + <name>_model.bin (written by
# qnn_convert.py) into an arm64 Android model library with ndk-build and the QAIRT converter
# support sources (share/QNN/converter/jni).
#
# Environment:
#   QNN_SDK_ROOT       QAIRT SDK root (include/QNN + share/QNN/converter)   default: $HOME/qaIRT
#   ANDROID_NDK_HOME   NDK root                                             default: $HOME/android-sdk/ndk
#   SRC_DIR            folder holding <name>_model.cpp/.bin                 default: current dir
#   BUILD_DIR          output folder                                        default: build/npu/<name>
#   JOBS               parallel jobs                                        default: nproc
#
# Output: $BUILD_DIR/libs/arm64-v8a/lib<name>.so
set -euo pipefail

NAME=${1:?usage: build-modellib.sh <name>}
SRC_DIR=${SRC_DIR:-$PWD}
QNN_SDK_ROOT=${QNN_SDK_ROOT:-$HOME/qaIRT}
NDK_VERSION=${NDK_VERSION:-27.2.12479018}
NDK=${ANDROID_NDK_HOME:-$HOME/android-sdk/ndk}/$NDK_VERSION
JOBS=${JOBS:-$(nproc)}
B=${BUILD_DIR:-build/npu}/$NAME
SHARE=$QNN_SDK_ROOT/share/QNN/converter

rm -rf "$B"
mkdir -p "$B/jni"
cp "$SHARE"/jni/Android.mk "$SHARE"/jni/Application.mk "$SHARE"/jni/QnnModel.cpp "$SHARE"/jni/QnnModel.hpp \
   "$SHARE"/jni/QnnModelPal.hpp "$SHARE"/jni/QnnTypeMacros.hpp "$SHARE"/jni/QnnWrapperUtils.hpp \
   "$SHARE"/jni/QnnWrapperUtils.cpp "$SHARE"/jni/linux/QnnModelPal.cpp "$B/jni/" \
   || { echo "missing QAIRT converter sources under $SHARE/jni" >&2; exit 1; }
ls -la "$SRC_DIR/${NAME}_model.cpp" "$SRC_DIR/${NAME}_model.bin" >/dev/null \
   || { echo "missing ${NAME}_model.cpp/.bin in $SRC_DIR" >&2; exit 1; }
cp "$SRC_DIR/${NAME}_model.cpp" "$SRC_DIR/${NAME}_model.bin" "$B/jni/"

export QNN_SDK_ROOT
export QNN_MODEL_LIB_NAME=lib${NAME}.so
export QNN_ANDROID_APP_ABIS=arm64-v8a
cd "$B"
"$NDK/ndk-build" -j"$JOBS" NDK_PROJECT_PATH=. APP_BUILD_SCRIPT="$B/jni/Android.mk" \
    NDK_APPLICATION_MK="$B/jni/Application.mk" 2>&1 | tail -4
ls -la "$B/libs/arm64-v8a/lib${NAME}.so" || { echo "build failed" >&2; exit 1; }
echo "BUILD_OK $B/libs/arm64-v8a/lib${NAME}.so"
