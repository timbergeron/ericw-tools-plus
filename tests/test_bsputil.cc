#include <gtest/gtest.h>

#include <common/fs.hh>
#include <common/entdata.h>
#include <common/decompile.hh>
#include <common/bsputils.hh>
#include <qbsp/map.hh>
#include <bsputil/bsputil.hh>

#include <algorithm>
#include <fstream>
#include <set>

#include "testmaps.hh"
#include "test_qbsp.hh"

TEST(bsputil, q1DecompilerTest)
{
    const auto [bsp, bspx, prt] = LoadTestmapQ1("q1_decompiler_test.map");

    auto path = std::filesystem::path(testmaps_dir) / "q1_decompiler_test-decompile.map";
    std::ofstream f(path);

    decomp_options options;
    DecompileBSP(&bsp, options, f);

    f.close();

    // checks on the .map file
    auto &entity = LoadMapPath(path);
    EXPECT_EQ(entity.mapbrushes.size(), 7); // two floor brushes

    for (const auto &brush : entity.mapbrushes) {
        EXPECT_EQ(brush.faces.size(), 6); // no redundant plane left over from the floor split
    }

    // qbsp the decompiled map
    const auto [bsp2, bspx2, prt2] = LoadTestmapQ1("q1_decompiler_test-decompile.map");

    EXPECT_EQ(bsp2.dmodels.size(), bsp.dmodels.size());
    EXPECT_EQ(bsp2.dmodels[0].mins, bsp.dmodels[0].mins);
    EXPECT_EQ(bsp2.dmodels[0].maxs, bsp.dmodels[0].maxs);
    ASSERT_TRUE(prt2);
    CheckFilled(bsp2);
    EXPECT_EQ(bsp2.dleafs.size(), bsp.dleafs.size());
    EXPECT_EQ(bsp2.dnodes.size(), bsp.dnodes.size());

    for (int i = 0; i < bsp.dmodels[0].numfaces; ++i) {
        auto *face = &bsp.dfaces[bsp.dmodels[0].firstface + i];
        auto *face_texinfo = Face_Texinfo(&bsp, face);
        const qvec3d face_centroid = Face_Centroid(&bsp, face);
        const qvec3d face_normal = Face_Normal(&bsp, face);

        auto *face2 = BSP_FindFaceAtPoint(&bsp2, &bsp2.dmodels[0], face_centroid, face_normal);
        ASSERT_TRUE(face2);

        auto *face2_texinfo = Face_Texinfo(&bsp2, face2);
        EXPECT_EQ(face2_texinfo->vecs, face_texinfo->vecs);
    }
}

static void CheckModelFaces(const mbsp_t &bsp, const mbsp_t &rebuilt, size_t modelnum)
{
    const auto &model = bsp.dmodels.at(modelnum);
    ASSERT_GT(model.numfaces, 0);
    for (int i = 0; i < model.numfaces; ++i) {
        const auto *face = &bsp.dfaces.at(model.firstface + i);
        const auto *other = BSP_FindFaceAtPoint(
            &rebuilt, &rebuilt.dmodels.at(modelnum), Face_Centroid(&bsp, face), Face_Normal(&bsp, face));
        ASSERT_TRUE(other) << "face " << i;
        EXPECT_EQ(Face_TextureNameView(&bsp, face), Face_TextureNameView(&rebuilt, other));
        for (int row = 0; row < 2; ++row) {
            EXPECT_TRUE(qv::epsilonEqual(Face_Texinfo(&bsp, face)->vecs.row(row),
                Face_Texinfo(&rebuilt, other)->vecs.row(row), 0.0001f));
        }
    }
}

TEST(bsputil, decompileLeafBrushes)
{
    for (const auto &[stem, count] : {std::pair{"q1_detail_touching_water", 16u}, {"q1_hull_expansion", 7},
             {"q1_missing_texture", 6}}) {
        SCOPED_TRACE(stem);
        const auto [bsp, bspx, prt] = LoadTestmapQ1(std::string(stem) + ".map");
        ASSERT_FALSE(bspx.contains("BRUSHLIST"));
        const auto name = std::string(stem) + "-decompile-leaves.map";
        const auto path = fs::path(testmaps_dir) / name;
        std::ofstream file(path);
        DecompileBSP(&bsp, {}, file, bspx);
        file.close();

        // Only the recompile writes BRUSHLIST so we can count the recovered brushes.
        const auto [rebuilt, entries, portals] = LoadTestmapQ1(name, {"-wrbrushes"});
        ASSERT_TRUE(portals);
        CheckFilled(rebuilt);
        const auto result = deserialize<bspxbrushes>(entries.at("BRUSHLIST"));
        ASSERT_EQ(result.models.size(), bsp.dmodels.size());
        size_t brushes = 0;
        for (size_t i = 0; i < result.models.size(); ++i) {
            brushes += result.models[i].brushes.size();
            CheckModelFaces(bsp, rebuilt, i);
        }
        EXPECT_EQ(brushes, count);
    }
}

TEST(bsputil, decompileWorldCollision)
{
    auto check = [](const std::string &stem, const std::vector<qvec3d> &points) {
        SCOPED_TRACE(stem);
        const auto [bsp, bspx, prt] = LoadTestmapQ1(stem + ".map");
        ASSERT_FALSE(bspx.contains("BRUSHLIST"));
        const auto name = stem + "-decompile-collision.map";
        std::ofstream file(fs::path(testmaps_dir) / name);
        DecompileBSP(&bsp, {}, file, bspx);
        file.close();

        const auto [rebuilt, entries, portals] = LoadTestmapQ1(name);
        ASSERT_TRUE(portals);
        CheckFilled(rebuilt);
        for (int hull : {0, 1, 2}) {
            SCOPED_TRACE(hull);
            for (const auto &point : points) {
                EXPECT_EQ(BSP_FindContentsAtPoint(&bsp, hull, &bsp.dmodels[0], point),
                    BSP_FindContentsAtPoint(&rebuilt, hull, &rebuilt.dmodels[0], point))
                    << point;
            }
        }
    };

    // A world clip brush touches the floor and shares a hull boundary with
    // a visible column. Probe both sides of each expanded edge.
    std::vector<qvec3d> points;
    for (double x : {543.5, 544.5, 576., 607.5, 608.5, 623.5, 624.5}) {
        for (double y : {-48.5, -47.5, -32.5, -31.5, 0., 31.5, 32.5, 47.5, 48.5}) {
            for (double z : {-56.5, -55.5, -24., 0., 39.5, 40.5}) {
                points.emplace_back(x, y, z);
            }
        }
    }
    check("q1_hull1_content_types", points);

    // Clip rails in water, the open channel between them, and a slime pool
    // with solid detail. Mirrored liquid surfaces must not change collision.
    check("qbspfeatures", {{-17, -84, 58}, {160, -60, 50}, {138, -142, 110}, {140, -120, 56},
                              {64, -130, 48}, {253, 28, 78}, {-30, 1, 36}, {275, 62, 69}});
}

TEST(bsputil, decompileSlopedClip)
{
    // A ramp over stairs, a corner cut, a floating pyramid, an octagonal column,
    // a ceiling wedge, a box, and a func_wall with a wedge on its side.
    auto [bsp, bspx, prt] = LoadTestmapQ1("q1_clip_slopes.map");
    ASSERT_FALSE(bspx.contains("BRUSHLIST"));
    const std::string name = "q1_clip_slopes-decompile-clip.map";
    const auto path = fs::path(testmaps_dir) / name;
    auto countClips = [&]() {
        std::ofstream file(path);
        DecompileBSP(&bsp, {}, file, bspx);
        file.close();
        std::ifstream input(path);
        size_t count = 0;
        bool clip = false;
        for (std::string line; std::getline(input, line);) {
            clip |= line.find(" clip ") != std::string::npos;
            if (line.starts_with('}')) {
                count += clip;
                clip = false;
            }
        }
        return count;
    };
    EXPECT_EQ(countClips(), 7);

    const auto [rebuilt, entries, portals] = LoadTestmapQ1(name);
    ASSERT_TRUE(portals);
    CheckFilled(rebuilt);
    ASSERT_EQ(rebuilt.dmodels.size(), 2u);
    for (size_t model : {0, 1}) {
        CheckModelFaces(bsp, rebuilt, model);
        for (int hull : {0, 1, 2}) {
            size_t samples = 0, different = 0;
            for (double x = 4.3; x < 768; x += 9) {
                for (double y = 4.6; y < 768; y += 9) {
                    for (double z = 3.4; z < 256; z += 9) {
                        const qvec3d point{x, y, z};
                        ++samples;
                        different += BSP_FindContentsAtPoint(&bsp, hull, &bsp.dmodels[model], point) !=
                                     BSP_FindContentsAtPoint(&rebuilt, hull, &rebuilt.dmodels[model], point);
                    }
                }
            }
            EXPECT_EQ(different, 0) << "model " << model << " hull " << hull << " of " << samples;
        }
    }

    // Nothing is safe to restore if one of the hulls lets the player through.
    bsp.dmodels[1].headnode[2] = CONTENTS_EMPTY;
    EXPECT_EQ(countClips(), 6);
}

TEST(bsputil, decompileLeafClipBox)
{
    for (const auto *stem : {"q1_clip_func_wall", "q1_clip_and_solid_func_wall"}) {
        SCOPED_TRACE(stem);
        auto [bsp, bspx, prt] = LoadTestmapQ1(std::string(stem) + ".map");
        ASSERT_FALSE(bspx.contains("BRUSHLIST"));
        const auto name = std::string(stem) + "-decompile-leaves.map";
        const auto path = fs::path(testmaps_dir) / name;
        std::ofstream file(path);
        DecompileBSP(&bsp, {}, file, bspx);
        file.close();

        const auto [rebuilt, entries, portals] = LoadTestmapQ1(name);
        ASSERT_EQ(rebuilt.dmodels.size(), 2u);
        const auto &model = bsp.dmodels.at(1);
        const auto &other = rebuilt.dmodels.at(1);
        EXPECT_EQ(other.mins, model.mins);
        EXPECT_EQ(other.maxs, model.maxs);
        if (model.numfaces) {
            CheckModelFaces(bsp, rebuilt, 1);
        }
        // Sample the visible solid, the invisible shell, and both expanded hull boundaries.
        for (int hull : {0, 1, 2}) {
            for (double x : {31., 33., 47., 49., 70., 80., 130., 145., 161.}) {
                const qvec3d point{x, 100, 70};
                EXPECT_EQ(BSP_FindContentsAtPoint(&bsp, {hull}, &model, point),
                    BSP_FindContentsAtPoint(&rebuilt, {hull}, &other, point));
            }
        }

        auto emitsClip = [&]() {
            file.open(path);
            DecompileBSP(&bsp, {}, file, bspx);
            file.close();
            std::ifstream input(path);
            const std::string result(std::istreambuf_iterator<char>(input), {});
            return result.find(" clip ") != std::string::npos;
        };
        if (!model.numfaces) {
            bsp.dmodels[1].headnode[0] = -1;
            EXPECT_TRUE(emitsClip());

            // A slot in the middle of hull 2 leaves all eight corners solid.
            // No brush in the original bounds can expand without blocking it.
            auto split = [&](float x, int front, int back) {
                auto &node = bsp.dclipnodes.emplace_back();
                node.planenum = bsp.dplanes.size();
                node.children[0] = front;
                node.children[1] = back;
                bsp.dplanes.push_back({{{1, 0, 0}, x}, static_cast<int>(plane_type_t::PLANE_X)});
                return static_cast<int>(bsp.dclipnodes.size() - 1);
            };
            const int root = model.headnode[2];
            bsp.dmodels[1].headnode[2] = split(97, root, split(95, CONTENTS_EMPTY, root));
            EXPECT_FALSE(emitsClip());
        }
        // With conflicting player hulls there is no safe box to restore.
        bsp.dmodels[1].headnode[2] = CONTENTS_EMPTY;
        EXPECT_FALSE(emitsClip());
    }
}

TEST(bsputil, decompileScaledOrigin)
{
    auto [bsp, bspx, prt] = LoadTestmapQ1("qbsp_origin.map");
    const auto &model = bsp.dmodels.at(1);
    // Give the rotating model independent, non-unit U and V scales.
    for (int i = 0; i < model.numfaces; ++i) {
        auto &face = bsp.dfaces.at(model.firstface + i);
        auto ti = *Face_Texinfo(&bsp, &face);
        for (int axis = 0; axis < 3; ++axis) {
            ti.vecs.at(0, axis) *= 0.5f;
            ti.vecs.at(1, axis) *= 2.0f;
        }
        face.texinfo = bsp.texinfo.size();
        bsp.texinfo.push_back(ti);
    }

    auto entities = EntData_Parse(bsp);
    auto &fan = entities.at(3);
    ASSERT_EQ(fan.get("model"), "*1");
    ASSERT_EQ(fan.get("origin"), "216 -216 340");
    for (const auto *lastKey : {"model", "origin"}) {
        SCOPED_TRACE(lastKey);
        const auto value = fan.get(lastKey);
        fan.remove(lastKey);
        fan.set(lastKey, value);
        bsp.dentdata = EntData_Write(entities);

        const auto name = "qbsp_origin-decompile.map";
        std::ofstream file(fs::path(testmaps_dir) / name);
        DecompileBSP(&bsp, {}, file);
        file.close();

        const auto [rebuilt, entries, portals] = LoadTestmapQ1(name);
        EXPECT_EQ(EntData_Parse(rebuilt).at(3).get_vec3f("origin"), qvec3f(216, -216, 340));
        CheckModelFaces(bsp, rebuilt, 1);
    }
}

TEST(bsputil, decompileBrushList)
{
    for (const auto *stem : {"q1_decompiler_test", "q1_clip_and_solid_func_wall", "q1_hull_expansion",
             "q1_water_subdivision", "qbsp_origin"}) {
        SCOPED_TRACE(stem);
        const auto [bsp, bspx, prt] = LoadTestmapQ1(std::string(stem) + ".map", {"-wrbrushes"});
        const auto name = std::string(stem) + "-decompile-brushes.map";
        std::ofstream file(fs::path(testmaps_dir) / name);
        DecompileBSP(&bsp, {}, file, bspx);
        file.close();

        const auto [rebuilt, entries, portals] = LoadTestmapQ1(name, {"-wrbrushes"});
        const auto original = deserialize<bspxbrushes>(bspx.at("BRUSHLIST"));
        const auto result = deserialize<bspxbrushes>(entries.at("BRUSHLIST"));
        ASSERT_EQ(result.models.size(), original.models.size());
        for (size_t i = 0; i < original.models.size(); ++i) {
            SCOPED_TRACE(i);
            const auto &before = original.models[i].brushes;
            const auto &after = result.models[i].brushes;
            ASSERT_EQ(after.size(), before.size());
            for (size_t j = 0; j < before.size(); ++j) {
                EXPECT_EQ(after[j].contents, before[j].contents);
                EXPECT_TRUE(qv::epsilonEqual(after[j].bounds.mins(), before[j].bounds.mins(), 0.001f));
                EXPECT_TRUE(qv::epsilonEqual(after[j].bounds.maxs(), before[j].bounds.maxs(), 0.001f));
                EXPECT_EQ(after[j].faces.size(), before[j].faces.size());
            }
            CheckModelFaces(bsp, rebuilt, i);
        }
    }
}

TEST(bsputil, decompileDetail)
{
    // These entities are merged into the world, and Quake has no contents to describe them.
    const std::vector<std::pair<std::string, std::vector<std::string>>> tests{
        {"q1_detail_wall", {"func_detail_wall"}},
        {"q1_detail_fence2", {"func_detail_fence", "func_detail_illusionary"}},
        {"q1_csg_detail_fence_detail_wall", {"func_detail_fence"}},
        {"qbsp_simple_worldspawn_detail_illusionary", {"func_detail_illusionary"}},
        {"qbsp_water_detail_illusionary", {"func_detail_illusionary"}},
        {"qbsp_water_detail_illusionary_mirrorinside", {"func_detail_illusionary", "_mirrorinside"}},
        // The curtain is mirrored. Neither of the rooms it separates is a brush.
        {"q1_func_illusionary_visblocker", {"func_illusionary_visblocker"}},
        {"q1_decompiler_test", {}},
        {"q1_water_subdivision", {}},
    };
    for (const auto &[stem, expected] : tests) {
        for (const bool brushList : {false, true}) {
            SCOPED_TRACE(fmt::format("{} {}", stem, brushList));
            const auto [bsp, bspx, prt] = LoadTestmapQ1(
                stem + ".map", brushList ? std::vector<std::string>{"-wrbrushes"} : std::vector<std::string>{});
            ASSERT_EQ(bspx.contains("BRUSHLIST"), brushList);
            const auto name = stem + "-decompile-detail.map";
            const auto path = fs::path(testmaps_dir) / name;
            std::ofstream file(path);
            DecompileBSP(&bsp, {}, file, bspx);
            file.close();

            std::ifstream input(path);
            const std::string map(std::istreambuf_iterator<char>(input), {});
            for (const auto *key : {"func_detail_wall", "func_detail_fence", "func_detail_illusionary",
                     "func_illusionary_visblocker", "_mirrorinside"}) {
                EXPECT_EQ(map.find(fmt::format("\"{}\"", key)) != std::string::npos,
                    std::ranges::find(expected, key) != expected.end())
                    << key;
            }

            const auto [rebuilt, entries, portals] = LoadTestmapQ1(name);
            CheckModelFaces(bsp, rebuilt, 0);
        }
    }
}

TEST(bsputil, decompileBrushListFallback)
{
    auto [bsp, bspx, prt] = LoadTestmapQ1("q1_decompiler_test.map", {"-wrbrushes"});
    auto decompile = [&](const bspxentries_t &entries, decomp_options options = {}) {
        const auto path = fs::path(testmaps_dir) / "q1_decompiler_test-decompile-fallback.map";
        std::ofstream file(path);
        DecompileBSP(&bsp, options, file, entries);
        file.close();
        std::ifstream input(path);
        return std::string(std::istreambuf_iterator<char>(input), {});
    };

    const auto fromLeaves = decompile({});
    EXPECT_NE(fromLeaves, decompile(bspx));
    EXPECT_EQ(decompile({}, {.ignoreBrushes = true}), decompile(bspx, {.ignoreBrushes = true}));
    EXPECT_EQ(decompile({}, {.geometryOnly = true}), decompile(bspx, {.geometryOnly = true}));

    // qbsp merges planes that are almost equal, so faces can be slightly off the
    // brushes they came from. The list still has the exact shape of every brush.
    const auto fromBrushes = decompile(bspx);
    const auto planes = bsp.dplanes;
    for (auto &plane : bsp.dplanes) {
        plane.normal[(plane.type + 1) % 3] += 0.000008f;
        plane.dist += 0.01f;
    }
    EXPECT_EQ(fromBrushes, decompile(bspx));
    bsp.dplanes = planes;

    // If the list is missing one of the floor brushes, keep the others and fill the hole.
    auto &bytes = bspx.at("BRUSHLIST");
    auto list = deserialize<bspxbrushes>(bytes);
    const auto store = [&] {
        std::ostringstream stream;
        stream << endianness<std::endian::little>;
        stream <= list;
        bytes = StringToVector(stream.str());
    };
    auto &brushes = list.models.at(0).brushes;
    brushes.pop_back();
    store();
    const auto patched = decompile(bspx);
    EXPECT_NE(fromLeaves, patched);
    {
        const auto [rebuilt, entries, portals] =
            LoadTestmapQ1("q1_decompiler_test-decompile-fallback.map", {"-wrbrushes"});
        ASSERT_TRUE(portals); // no leak
        CheckFilled(rebuilt);
        CheckModelFaces(bsp, rebuilt, 0);
        const auto result = deserialize<bspxbrushes>(entries.at("BRUSHLIST"));
        for (const auto &brush : brushes) {
            EXPECT_TRUE(std::ranges::any_of(result.models.at(0).brushes, [&](const auto &other) {
                return other.contents == brush.contents && other.bounds.mins() == brush.bounds.mins() &&
                       other.bounds.maxs() == brush.bounds.maxs();
            })) << brush.bounds;
        }
    }

    // If it is missing most of the map, it can't be trusted.
    brushes.resize(2);
    store();
    EXPECT_EQ(fromLeaves, decompile(bspx));

    bytes.resize(10); // truncated model header
    EXPECT_EQ(fromLeaves, decompile(bspx));
}

TEST(bsputil, decompileMixedContents)
{
    const std::string stem = "q1_decompiler_mixed_contents";
    for (const bool brushList : {false, true}) {
        SCOPED_TRACE(brushList);
        const std::vector<std::string> args =
            brushList ? std::vector<std::string>{"-wrbrushes"} : std::vector<std::string>{};
        const auto [bsp, bspx, prt] = LoadTestmapQ1(stem + ".map", args);
        const auto name = stem + "-decompile.map";
        const auto path = fs::path(testmaps_dir) / name;
        std::ofstream file(path);
        DecompileBSP(&bsp, {}, file, bspx);
        file.close();

        const auto [rebuilt, entries, portals] = LoadTestmapQ1(name, args);
        ASSERT_TRUE(portals);
        CheckFilled(rebuilt);
        CheckModelFaces(bsp, rebuilt, 0);
        // qbsp takes the contents of the first side of each brush.
        for (const auto &[point, contents] : {std::pair{qvec3d(32, 32, 112), CONTENTS_SOLID},
                 {qvec3d(128, -288, 112), CONTENTS_WATER}, {qvec3d(-144, 136, 224), CONTENTS_SOLID}}) {
            EXPECT_EQ(BSP_FindContentsAtPoint(&bsp, 0, &bsp.dmodels[0], point), contents);
            EXPECT_EQ(BSP_FindContentsAtPoint(&rebuilt, 0, &rebuilt.dmodels[0], point), contents);
        }

        if (brushList) {
            const auto before = deserialize<bspxbrushes>(bspx.at("BRUSHLIST"));
            const auto after = deserialize<bspxbrushes>(entries.at("BRUSHLIST"));
            EXPECT_EQ(before.models.at(0).brushes.size(), after.models.at(0).brushes.size());

            // The room is structural, even where it shares a leaf with the detail wall.
            std::ifstream input(path);
            const std::string map(std::istreambuf_iterator<char>(input), {});
            const auto wall = map.find("func_detail_wall");
            ASSERT_NE(wall, std::string::npos);
            const auto end = map.find("\n}\n}", wall);
            EXPECT_EQ(std::ranges::count(map.substr(wall, end - wall), '{'), 1);
        }
    }
}

TEST(bsputil, decompileCurrents)
{
    for (const bool brushList : {false, true}) {
        SCOPED_TRACE(brushList);
        std::vector<std::string> args{"-hlbsp"};
        if (brushList) {
            args.push_back("-wrbrushes");
        }
        const auto [bsp, bspx, prt] = LoadTestmap("hl_currents.map", args);
        if (brushList) {
            // The list can't store currents, so they become water instead of solid.
            const auto list = deserialize<bspxbrushes>(bspx.at("BRUSHLIST"));
            EXPECT_EQ(std::ranges::count(list.models.at(0).brushes, CONTENTS_WATER, &bspxbrushes_perbrush::contents),
                std::ranges::count_if(list.models.at(0).brushes, [&](const auto &brush) {
                    const int contents =
                        BSP_FindContentsAtPoint(&bsp, 0, &bsp.dmodels[0], qvec3d(brush.bounds.centroid()));
                    return contents == CONTENTS_WATER ||
                           (contents <= HL_CONTENTS_CURRENT_0 && contents >= HL_CONTENTS_CURRENT_DOWN);
                }));
        }
        const std::string name = "hl_currents-decompile.map";
        std::ofstream file(fs::path(testmaps_dir) / name);
        DecompileBSP(&bsp, {}, file, bspx);
        file.close();

        const auto [rebuilt, entries, portals] = LoadTestmap(name, {"-hlbsp"});
        ASSERT_TRUE(portals);
        std::set<int> currents;
        const auto &model = bsp.dmodels[0];
        for (double x = model.mins[0] + 4; x < model.maxs[0]; x += 8) {
            for (double y = model.mins[1] + 4; y < model.maxs[1]; y += 8) {
                for (double z = model.mins[2] + 4; z < model.maxs[2]; z += 8) {
                    const qvec3d point(x, y, z);
                    const int contents = BSP_FindContentsAtPoint(&bsp, 0, &model, point);
                    ASSERT_EQ(contents, BSP_FindContentsAtPoint(&rebuilt, 0, &rebuilt.dmodels[0], point)) << point;
                    if (contents <= HL_CONTENTS_CURRENT_0) {
                        currents.insert(contents);
                    }
                }
            }
        }
        EXPECT_GE(currents.size(), 3);
    }
}

TEST(bsputil, decompileBrushListGrid)
{
    const auto [bsp, bspx, prt] = LoadTestmapQ1("q1_rocks_structural.map", {"-wrbrushes"});
    const auto path = fs::path(testmaps_dir) / "q1_rocks_structural-decompile.map";
    std::ofstream file(path);
    DecompileBSP(&bsp, {}, file, bspx);
    file.close();

    const auto &world = LoadMapPath(path);
    ASSERT_EQ(world.mapbrushes.size(), 18);
    for (size_t i = 0; i < world.mapbrushes.size(); ++i) {
        // Six room walls and twelve tetrahedra. Collision bevels are not map faces.
        const auto &brush = world.mapbrushes[i];
        EXPECT_EQ(brush.faces.size(), i < 6 ? 6 : 4);
        for (const auto &face : brush.faces) {
            for (const auto &point : face.planepts) {
                EXPECT_EQ(point, qv::floor(point));
            }
        }
    }
}

TEST(bsputil, decompileQ2Skip)
{
    const auto [bsp, bspx, prt] = LoadTestmapQ2("q2_light_flush.map");
    const auto name = "q2_light_flush-decompile.map";
    std::ofstream file(fs::path(testmaps_dir) / name);
    DecompileBSP(&bsp, {}, file, bspx);
    file.close();

    const auto [rebuilt, entries, portals] = LoadTestmapQ2(name);
    auto countSkip = [](const mbsp_t &map) {
        return std::ranges::count_if(map.dbrushsides, [&](const auto &side) {
            const auto *ti = BSP_GetTexinfo(&map, side.texinfo);
            return ti && ti->texturename == "e1u1/skip";
        });
    };
    ASSERT_GT(countSkip(bsp), 0);
    EXPECT_EQ(countSkip(rebuilt), countSkip(bsp));
}

TEST(bsputil, decompileQ2Brushes)
{
    for (const std::string stem :
        {// a brush thinner than the usual epsilon
            "q2_missing_faces3",
            // contents and faces that depend on entity keys
            "q2_noclipfaces_junction", "q2_noclipfaces_nodraw", "q2_mirrorinside", "q2_detail_fence",
            "q2_light_translucency", "q2_detail_wall", "q2_func_illusionary_visblocker"}) {
        SCOPED_TRACE(stem);
        const auto [bsp, bspx, prt] = LoadTestmapQ2(stem + ".map");
        const auto name = stem + "-decompile.map";
        std::ofstream file(fs::path(testmaps_dir) / name);
        DecompileBSP(&bsp, {}, file, bspx);
        file.close();

        const auto [rebuilt, entries, portals] = LoadTestmapQ2(name);
        const auto brushes = [](const mbsp_t &map) {
            std::multiset<std::pair<int, int>> result;
            for (const auto &brush : map.dbrushes) {
                result.emplace(brush.contents, brush.numsides);
            }
            return result;
        };
        EXPECT_EQ(brushes(bsp), brushes(rebuilt));
        CheckModelFaces(bsp, rebuilt, 0);
    }
}

TEST(bsputil, extractTextures)
{
    const auto [bsp, bspx, prt] = LoadTestmapQ1("q1_extract_textures.map");

    // extract .bsp textures to test.wad
    std::ofstream wadfile("test.wad", std::ios::binary);
    ExportWad(wadfile, &bsp);

    // reload .wad
    fs::clear();
    img::clear();
    img::init_palette(bspver_q1.game);

    auto ar = fs::addArchive("test.wad");
    ASSERT_TRUE(ar);

    for (std::string texname : {"*swater4", "bolt14", "sky3", "brownlight"}) {
        fs::data data = ar->load(texname);
        ASSERT_TRUE(data);
        auto loaded_tex = img::load_mip(texname, data, false, bspver_q1.game);
        EXPECT_TRUE(loaded_tex);
    }
}

TEST(bsputil, parseExtractTextures)
{
    bsputil_settings settings;

    const char *arguments[] = {"bsputil.exe", "--extract-textures", "test.bsp"};
    token_parser_t p{std::size(arguments) - 1, arguments + 1, {}};
    auto remainder = settings.parse(p);

    ASSERT_EQ(1, remainder.size());
    ASSERT_EQ("test.bsp", remainder[0]);
}

TEST(bsputil, parseExtractEntities)
{
    bsputil_settings settings;

    const char *arguments[] = {"bsputil.exe", "--extract-entities", "test.bsp"};
    token_parser_t p{std::size(arguments) - 1, arguments + 1, {}};
    auto remainder = settings.parse(p);

    ASSERT_EQ(1, remainder.size());
    ASSERT_EQ("test.bsp", remainder[0]);
}

TEST(bsputil, parseSvg)
{
    bsputil_settings settings;

    const char *arguments[] = {"bsputil.exe", "--svg", "test.bsp"};
    token_parser_t p{std::size(arguments) - 1, arguments + 1, {}};
    auto remainder = settings.parse(p);

    ASSERT_EQ(1, remainder.size());
    ASSERT_EQ("test.bsp", remainder[0]);

    ASSERT_EQ(1, settings.operations.size());

    settings::setting_base *svg_setting_base = settings.operations[0].get();
    ASSERT_EQ(svg_setting_base->primary_name(), "svg");

    settings::setting_bool *svg_bool = dynamic_cast<settings::setting_bool *>(svg_setting_base);
    ASSERT_TRUE(svg_bool);
    ASSERT_TRUE(svg_bool->value());
}

TEST(bsputil, svg)
{
    fs::path path = std::filesystem::path(testmaps_dir) / "compiled" / "q1_cube.bsp";
    std::string path_str = path.generic_string();
    const char *path_cstr = path_str.c_str();

    std::vector<const char *> args;
    args.push_back("bsputil.exe");
    args.push_back("--svg");
    args.push_back(path_cstr);

    ASSERT_EQ(0, bsputil_main(args.size(), args.data()));

    fs::path svg_path = path;
    svg_path.replace_extension(".svg");

    // read into a string
    std::ifstream svg_istream(svg_path);
    std::stringstream svg_sstream;
    svg_sstream << svg_istream.rdbuf();

    // TODO: the -nan
    EXPECT_EQ(svg_sstream.str(), R"-(<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE svg PUBLIC "-//W3C//DTD SVG 1.1//EN" "http://www.w3.org/Graphics/SVG/1.1/DTD/svg11.dtd">
<svg xmlns="http://www.w3.org/2000/svg" version="1.1" width="112" height="160">
<defs><g id="bsp">
<polygon points="32,128 32,32 80,32 80,128 " fill="rgb(-nan, -nan, -nan)" />
</g></defs>
<use href="#bsp" fill="none" stroke="black" stroke-width="15" stroke-miterlimit="0" />
<use href="#bsp" fill="white" stroke="black" stroke-width="1" />
</svg>
)-");
}
