## ericw-tools-plus
 - Fork Repository: https://github.com/timbergeron/ericw-tools-plus
 - Upstream:        http://ericwa.github.io/ericw-tools (https://github.com/ericwa/ericw-tools)
 - Documentation:
   - 2.0.0-alpha: https://ericw-tools.readthedocs.io
   - 0.18: [qbsp](https://ericwa.github.io/ericw-tools/doc/qbsp.html), [vis](https://ericwa.github.io/ericw-tools/doc/vis.html), [light](https://ericwa.github.io/ericw-tools/doc/light.html), [bspinfo](https://ericwa.github.io/ericw-tools/doc/bspinfo.html), [bsputil](https://ericwa.github.io/ericw-tools/doc/bsputil.html)
 - Upstream Maintainer: Eric Wasylishen (AKA ericw) — ewasylishen@gmail.com

### Original tyurtils:

 - Website: http://disenchant.net
 - Author:  Kevin Shanahan (AKA Tyrann)
 - Email:   tyrann@disenchant.net

## About

ericw-tools is a branch of Tyrann's quake 1 tools, focused on
adding lighting features, mostly borrowed from q3map2. There are a few
bugfixes for qbsp as well. Original readme follows:

A collection of command line utilities for building Quake levels and working
with various Quake file formats. I need to work on the documentation a bit
more, but below are some brief descriptions of the tools.

Included utilities:

 - qbsp    - Used for turning a .map file into a playable .bsp file.

 - light   - Used for lighting a level after the bsp stage. This util was previously known as TyrLite

 - vis     - Creates the potentially visible set (PVS) for a bsp.

 - bspinfo - Print stats about the data contained in a bsp file.

 - bsputil - Simple tool for manipulation of bsp file data

See the doc/ directory for more detailed descriptions of the various
tools capabilities.  See changelog.md for a brief overview of recent
changes or https://github.com/ericwa/ericw-tools for the full changelog and
source code.

## Changes & Optimizations in this fork

[ericw-tools-plus](https://github.com/timbergeron/ericw-tools-plus) builds on
[ericw-tools](https://github.com/ericwa/ericw-tools) with compile-time optimizations across
`light`, `vis`, and `qbsp` (including optional Metal GPU acceleration on macOS / Apple Silicon)
and higher-fidelity `bsputil --decompile`. Embree / CPU paths remain the default everywhere;
to build without Metal on macOS, pass `-DENABLE_METAL=OFF` to CMake.

### `light`: CPU optimizations & Metal GPU wavefront backend (`-gpu`)

- **Metal GPU raytracing (`-gpu` or `LIGHT_FORCE_GPU=1`, macOS / Apple Silicon)**:
  - Hardware-accelerated `MTLAccelerationStructure` wavefront raytracing for direct entity lights, sky/sun, ambient occlusion (`-dirt`), surface/emissive lights (`-emissivequality`), multi-bounce indirect lighting (`-bounce`), and lightgrids (`-lightgrid`, `-lightgrid_format lightgrids`).
  - Indirect bounce decimation, spatial clustering, and backface/range culling on the GPU pipeline.
- **CPU Embree optimizations**:
  - BVH/spatial light culling, Embree packet ray batching, and reduced per-sample overhead in `ltface` and `trace_embree`.
- **Measured benchmark (Apple M1 Pro)**:
  - Full production compile of `ad_sepulcher.bsp` (`-gpu -extra4 -bounce 2 -emissivequality high -soft 4 -lightgrid -lightgrid_format lightgrids`): **`100.89s`** (down from `426.8s` on the initial Metal backend; upstream CPU takes ~2 hours on a 32-core Ryzen 7950X).
  - Verified against `47/47` `light` unit tests under `LIGHT_FORCE_GPU=1`.

```bash
# Example: high-quality Metal GPU light compile on macOS
./light/light -gpu -extra4 -bounce 2 -emissivequality high -soft 4 -lightgrid -lightgrid_format lightgrids mymap.bsp
```

### `vis`: CPU optimizations & Metal GPU acceleration (`-gpu`)

- **CPU optimizations**: Faster bitset operations (`leafbits.hh`), portal flow/clipping hot-path tuning, and reduced synchronization overhead in `flow.cc` and `vis.cc`.
- **Metal GPU backend (`-gpu`, macOS)**: Optional Metal compute acceleration (`vis_metal.mm`) for early visibility passes.

```bash
# Example: Metal GPU vis compile on macOS
./vis/vis -gpu mymap.bsp
```

### `qbsp`: algorithmic, allocation & parallelism optimizations

- **`BrushBSP` & `SplitBrush`**:
  - O(1) axial-box fast path in `SplitBrush` (skipping `BaseWindingForPlane`, per-face clipping, `update_bounds`, and `BrushVolume` for axis-aligned cuboids split by axial planes).
  - Zero-copy unsplit face-winding stealing in `SplitBrush` (with exact restoration on degenerate fallback) and sqrt-free planar convex `BrushVolume`.
  - Lazy axial-box `node->volume` (materialized only on non-axial splits), cheap `SplitPlaneMetric` filtering before `CheckPlaneAgainstVolume`, generation-stamped seen/failed plane caches, and flat SoA bounds arrays + `tbb::parallel_for` in `SelectSplitPlane`.
  - Thread-local BSP stats (eliminating millions of global mutex locks), batched `tree.nodes.grow_by(64)` allocation, and subtree task-spawning cutoffs.
- **`ChopBrushes`**: Dynamic 128-unit spatial hash grid with `uint64_t` midpoint ordering, reducing brush chopping from `O(N^2)` to `O(N)` while preserving exact brush order.
- **Portals, `FillOutside`, `CountLeafs`, & `polylib`**:
  - Direct emission into thread-local `std::deque<portal_t>` slabs with lock-free atomic node-portal linking, zero-allocation single-portal tree descent (`ClipSinglePortalToTree_r`), parallel portal/node destruction in `tree_t::clear()` / `FreeTreePortals`, and skipped unused `CalcTreeBounds` on collision hulls (Hull 1 & 2).
  - Branchless contiguous-storage `clip_front_in_place`, `clip_back_in_place`, and `clip_move` in `polylib.hh`.
  - Parallel `ClearOccupied`, `OutLeafsToSolid`, `MarkVisibleBrushSides` (with atomic already-visible skip + O(1) `planenum` fast match), flat-vector BFS queues, direct occupied-leaf collection (removing full-tree `FindOccupiedLeafs` walks), single-pass parallel `CountLeafs`, and throttled `percent_clock` updates.
- **Bugfix**: Fixed an infinite loop / hang in `GetBrushExtents` (`qbsp/map.cc`) caused by unsigned `faces.size() - 2` underflow on degenerate brushes with fewer than 3 unique planes, plus guarded `CalculateWorldExtent` against `-inf` when all brushes are degenerate.
- **Measured benchmarks (Apple M1 Pro)**:

| Map / Workload | Upstream `qbsp` | `ericw-tools-plus` | Speedup |
|---|---:|---:|---:|
| `base1-test.map` (`-bsp2 -v -loghulls`, 1,661 brushes) | `4.63s` | `2.40s–2.59s` | **1.8×–1.9×** |
| `base1-test.map` (`-bsp2` default) | `3.90s` | `2.81s` | **1.4×** |
| `base1_2x2.map` (`-bsp2 -v -loghulls`, 6,632 brushes) | `34.24s` | **`14.54s`** | **2.35×** |
| `base1_2x2.map` (`-bsp2` default) | `36.40s` | **`14.74s`** | **2.47×** |
| `base1_3x3.map` (`-bsp2 -v -loghulls`, 14,949 brushes) | — | **`23.62s`** (`ChopBrushes` `0.53s`/`0.74s`, 9.07M portals in `0.98s`) | linear scaling |
| `qbsp` + `polylib` test suite (127 tests) | `2.39s` | **`0.96s`** | **2.48×** |

### `bsputil`: more faithful `--decompile`

For Quake maps, `bsputil --decompile mymap.bsp` writes `mymap.decompile.map` and now:

- Restores texture names and alignment, using Valve 220 texture axes.
- Uses the exact brushes, including `clip`, if the map was built with `qbsp -wrbrushes`.
- Otherwise rebuilds brushes from the BSP leaves, joining the fragments that the compiler split apart.
- Recovers invisible `clip` brushes from the collision hulls, including ramps, wedges, and other sloped shapes (`0.00%` collision mismatch on E1M1, sloped-clip test maps, and randomized odd-clip benchmarks; fuzz-tested across 60 corrupted BSPs).
- Restores `func_detail_wall`, `func_detail_fence`, `func_detail_illusionary`, and `func_illusionary_visblocker` brushes where they left traces in the BSP.

Compiling discards some information for good, such as brush grouping, plain `func_detail`, and the parts of `clip` brushes buried in other brushes. See the [bsputil documentation](docs/bsputil.rst) for details and limitations.

## Compiling

Required dependencies:
- [Embree 4](https://github.com/RenderKit/embree)
- [oneTBB](https://github.com/uxlfoundation/oneTBB)

Optional dependencies:
- Python, Sphinx (for building manuals)
- Qt 6 (for `lightpreview` GUI)

Bundled dependencies:
- [fmt](https://github.com/fmtlib/fmt)
- [jsoncpp](https://github.com/open-source-parsers/jsoncpp)
- [nanobench](https://github.com/martinus/nanobench)
- [pareto](https://github.com/alandefreitas/pareto)
- [GoogleTest](https://github.com/google/googletest)
- [stb_image](https://github.com/nothings/stb/blob/master/stb_image.h)
- [stb_image_write](https://github.com/nothings/stb/blob/master/stb_image_write.h)

### Ubuntu 24.04

NOTE: Builds using Ubuntu's embree packages produce a significantly slower `light` (i.e. over twice as slow) than ones released on Embree's GitHub. See `build-linux-64.sh` for a better method. 

```bash
sudo apt update
sudo apt install libembree-dev libtbb-dev cmake build-essential g++ qt6-base-dev
git clone --recursive https://github.com/timbergeron/ericw-tools-plus
cd ericw-tools-plus
mkdir build
cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j 8

# run tests
./tests/tests

# print qbsp help
./qbsp/qbsp --help

# launch lightpreview gui
./lightpreview/lightpreview
```

### Windows, obtaining required dependencies via vcpkg

Open a `cmd` window. First, obtain vcpkg and build the dependencies:

```bat
git clone https://github.com/microsoft/vcpkg
cd vcpkg
.\bootstrap-vcpkg.bat
.\vcpkg.exe install embree tbb
cd ..
```

Next, clone the ericw-tools-plus git repository + submodules:

```bat
git clone --recursive https://github.com/timbergeron/ericw-tools-plus
```

Open the `ericw-tools-plus` folder in VS2022 (or higher) as a CMake project.

Go to "Project -> CMake Settings". Under "CMake Toolchain File", press the "..." button and browse to `vcpkg\scripts\buildsystems\vcpkg.cmake`. Then press "Save" to save your CMakeSettings.json.

Once CMake finishes, you should be able to select e.g. `qbsp.exe (qbsp\qbsp.exe)` in the "Select Startup Item" dropdown in the toolbar. (I had to restart VS).

#### IDE Tips - CLion

- Modify the "Google Test" run/debug configuration template to have `--gtest_catch_exceptions=0`, otherwise the  
  debugger doesn't stop on exceptions (segfaults etc.)

  (see: https://youtrack.jetbrains.com/issue/CPP-29559/Clion-LLDB-does-not-break-on-SEH-exceptions-within-GTest)

### macOS 10.15+ (with Metal GPU support for `light -gpu` and `vis -gpu`)

```bash
brew install embree tbb qt@6 cmake
python3 -m pip install sphinx_rtd_theme
git clone --recursive https://github.com/timbergeron/ericw-tools-plus
cd ericw-tools-plus
mkdir build
cd build
cmake .. -DCMAKE_PREFIX_PATH="$(brew --prefix embree);$(brew --prefix tbb)" -DCMAKE_BUILD_TYPE=Release
cmake --build . -j8
```

## Credits

- Kevin Shanahan (AKA Tyrann) for the original [tyrutils](http://disenchant.net/utils)
- id Software (original release of these tools is at https://github.com/id-Software/quake-tools) 
- rebb (ambient occlusion, qbsp improvements)
- q3map2 authors (AO, sunlight2, penumbra, deviance are from [q3map2](https://github.com/TTimo/GtkRadiant/tree/master/tools/quake3/q3map2))
- Spike (hexen 2 support, phong shading, various features)
- MH (surface lights based on MHColour)
- mfx, sock, Lunaran (testing)
- Thanks to users at [func_msgboard](http://www.celephais.net/board/forum.php) for feedback and testing

## License

    This program is free software; you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation; either version 2 of the License, or
    (at your option) any later version.

    This program is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with this program; if not, write to the Free Software
    Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA  02111-1307  USA

Builds using Embree are licensed under GPLv3+ for compatibility with the
Apache license.
