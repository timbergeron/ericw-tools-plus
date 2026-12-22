#!/bin/bash

# architecture to build for: arm64 or x86_64 (defaults to the host's)
ARCH="${ARCH:-$(uname -m)}"

BUILD_DIR=build-osx
EMBREE_ZIP="https://github.com/RenderKit/embree/releases/download/v4.4.0/embree-4.4.0.${ARCH}.macosx.zip"
EMBREE_ZIP_NAME=$(basename "$EMBREE_ZIP")
EMBREE_DIR_NAME="embree4"

TBB_VERSION="2021.11.0"
TBB_DIR_NAME="oneapi-tbb-${TBB_VERSION}"

if [ -d "$BUILD_DIR" ]; then
  echo "$BUILD_DIR already exists, remove it first"
  exit 1
fi

mkdir "$BUILD_DIR"
cd "$BUILD_DIR"

# install sphinx (for building our documentation) in a virtual environment,
# because homebrew's python doesn't allow installing packages globally
python3 -m venv ericwtools-env || exit 1
source ericwtools-env/bin/activate
python3 -m pip install -q -r ../docs/requirements.txt || exit 1

# extract embree into EMBREE_DIR_NAME
curl -fsSLO "$EMBREE_ZIP" || exit 1
unzip -q "$EMBREE_ZIP_NAME" -d "$EMBREE_DIR_NAME" || exit 1

if [ "$ARCH" == "x86_64" ]; then
  # extract TBB into .
  curl -fsSL "https://github.com/uxlfoundation/oneTBB/releases/download/v${TBB_VERSION}/oneapi-tbb-${TBB_VERSION}-mac.tgz" -o tbb.tgz || exit 1
  tar xf tbb.tgz || exit 1
else
  # the official TBB macOS packages are x86_64 only, so build it from source
  curl -fsSL "https://github.com/uxlfoundation/oneTBB/archive/refs/tags/v${TBB_VERSION}.tar.gz" -o tbb-src.tgz || exit 1
  tar xf tbb-src.tgz || exit 1
  # CMAKE_POLICY_VERSION_MINIMUM: this TBB version predates CMake 4
  cmake -S "oneTBB-${TBB_VERSION}" -B tbb-build -DCMAKE_BUILD_TYPE=Release -DCMAKE_OSX_ARCHITECTURES="$ARCH" \
    -DCMAKE_OSX_DEPLOYMENT_TARGET=11.0 -DCMAKE_INSTALL_PREFIX="$(pwd)/${TBB_DIR_NAME}" -DCMAKE_INSTALL_LIBDIR=lib \
    -DCMAKE_POLICY_VERSION_MINIMUM=3.5 -DTBB_TEST=OFF -DTBB_STRICT=OFF || exit 1
  cmake --build tbb-build -j8 --target install || exit 1
fi

EMBREE_CMAKE_DIR="$(pwd)/${EMBREE_DIR_NAME}/lib/cmake/embree-4.4.0"
TBB_CMAKE_DIR="$(pwd)/${TBB_DIR_NAME}/lib/cmake/tbb"
if [ ! -d "$TBB_CMAKE_DIR" ]; then
  # location when installed from source
  TBB_CMAKE_DIR="$(pwd)/${TBB_DIR_NAME}/lib/cmake/TBB"
fi

# check USE_ASAN environment variable (see cmake.yml)
if [ "$USE_ASAN" == "YES" ]; then
  cmake .. -DCMAKE_BUILD_TYPE=RelWithDebInfo -DTBB_DIR="$TBB_CMAKE_DIR" -Dembree_DIR="$EMBREE_CMAKE_DIR" -DCMAKE_OSX_ARCHITECTURES="$ARCH" -DENABLE_LIGHTPREVIEW=YES -DERICWTOOLS_ASAN=YES || exit 1
else
  cmake .. -DCMAKE_BUILD_TYPE=Release -DTBB_DIR="$TBB_CMAKE_DIR" -Dembree_DIR="$EMBREE_CMAKE_DIR" -DCMAKE_OSX_ARCHITECTURES="$ARCH" || exit 1
fi
make -j8 package || exit 1

# print shared libraries used
otool -L ./light/light
otool -L ./qbsp/qbsp
otool -L ./vis/vis
otool -L ./bspinfo/bspinfo
otool -L ./bsputil/bsputil

# check that the packaged tools can find their shared libraries
# (not for ASan builds, as they depend on a compiler library that we don't package)
if [ "$USE_ASAN" != "YES" ]; then
  unzip -q ericw-tools-*-Darwin.zip -d package-test || exit 1
  for tool in bspinfo bsputil light maputil qbsp vis; do
    otool -L "package-test/$tool" | awk '/@rpath/ {print $1}' | while read -r lib; do
      if [ ! -e "package-test/$(basename "$lib")" ]; then
        echo "$tool needs $lib, which is missing from the package"
        exit 1
      fi
    done || exit 1
  done
  # (--help exits with a nonzero status, so check the output)
  ./package-test/light --help | grep -q "usage: light" || exit 1
fi

# run tests
./tests/tests || exit 1
