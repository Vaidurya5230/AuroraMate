"""配方模块回归测试：序列化、兼容性与文件操作。"""

import json
import os
import tempfile
import unittest

from engine.presets import (
    FORMAT,
    VERSION,
    default_presets_dir,
    delete_preset,
    list_presets,
    load_preset,
    make_preset,
    normalize_payload,
    safe_filename,
    save_preset,
)


class PresetRoundTripTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()

    def test_all_fields_survive_roundtrip(self):
        p = make_preset(
            "暖调人像",
            [30, -20, 15, 25, 10],
            [10, -5, 0, 8, -12],
            [0, 20, 5, 0, -10],
            filter_value=["Portra400", 35],
            raw={"white_balance": "cloudy", "exposure": 0.7,
                 "highlight_recover": 0.4, "tone_strength": 0.8},
            hsl=[15 if i % 3 == 0 else -10 if i % 3 == 1 else 5 for i in range(24)],
            wb_gains=(0.88, 1.0, 1.12),
            effects=[45, 70, 30, 25, 3, 60],
        )
        path = save_preset(p, self.dir)
        loaded = load_preset(path)
        self.assertEqual(loaded, p)
        self.assertEqual(loaded["format"], FORMAT)
        self.assertEqual(loaded["version"], VERSION)

    def test_raw_params_dataclass_is_supported(self):
        from engine.raw import RawParams
        p = make_preset("RAW 配方", [0] * 5, [0] * 3, [0] * 5,
                        raw=RawParams("tungsten", -0.5, 0.25, 0.9))
        self.assertEqual(p["raw"]["white_balance"], "tungsten")
        self.assertAlmostEqual(p["raw"]["exposure"], -0.5)

    def test_filter_none_survives(self):
        p = make_preset("无滤镜", [0] * 5, [0] * 3, [0] * 5)
        self.assertIsNone(load_preset(save_preset(p, self.dir))["filter"])

    def test_unicode_name_kept(self):
        p = make_preset("胶片 · 暖阳 01", [0] * 5, [0] * 3, [0] * 5)
        path = save_preset(p, self.dir)
        self.assertIn("胶片", os.path.basename(path))
        self.assertEqual(load_preset(path)["name"], "胶片 · 暖阳 01")


class EffectsFieldTest(unittest.TestCase):
    def test_effects_are_clamped_per_field(self):
        p = normalize_payload({"effects": [999, -5, "bad", 50, 99, 0]})
        self.assertEqual(p["effects"], [100, 0, 50, 50, 4, 0])

    def test_short_effects_list_falls_back_to_defaults(self):
        p = normalize_payload({"effects": [30, 40]})
        self.assertEqual(p["effects"], [0, 50, 50, 0, 2, 0])


class NormalizeTest(unittest.TestCase):
    def test_missing_fields_use_defaults(self):
        p = normalize_payload({"name": "简版配方"})
        self.assertEqual(p["adjust"], [0] * 5)
        self.assertEqual(p["tones"], [0] * 5)
        self.assertEqual(p["hsl"], [0] * 24)
        self.assertIsNone(p["wb_gains"])
        self.assertEqual(p["local"], [0] * 5)
        self.assertIsNone(p["filter"])
        self.assertEqual(p["effects"], [0, 50, 50, 0, 2, 0])
        self.assertIsNone(p["raw"])

    def test_out_of_range_values_clamped(self):
        p = normalize_payload({
            "adjust": [999, -999, "bad", 42, None],
            "tones": [500, 0, -500, 20, -20],
            "hsl": [999, -999] + [0] * 22,
            "wb_gains": [0.1, 0.5, 9],
            "local": [1000, 0, 0, 0, 0],
        })
        self.assertEqual(p["adjust"], [255, -100, 0, 42, 0])
        self.assertEqual(p["tones"], [100, 0, -100, 20, -20])
        # 旧版 3 段影调（阴影/中间调/高光）自动迁移到五段中间三项
        legacy = normalize_payload({"tones": [12, -8, 25]})
        self.assertEqual(legacy["tones"], [0, 12, -8, 25, 0])
        self.assertEqual(p["hsl"][:2], [100, -100])
        self.assertEqual(p["wb_gains"], [0.5, 1.0, 2.0])
        self.assertEqual(p["local"], [255, 0, 0, 0, 0])

    def test_bad_wb_falls_back(self):
        p = normalize_payload({"raw": {"white_balance": "unknown", "exposure": 99}})
        self.assertEqual(p["raw"]["white_balance"], "as_shot")
        self.assertEqual(p["raw"]["exposure"], 3.0)

    def test_invalid_filter_becomes_none(self):
        self.assertIsNone(normalize_payload({"filter": ["", 50]})["filter"])
        self.assertIsNone(normalize_payload({"filter": "Portra400"})["filter"])
        self.assertEqual(normalize_payload({"filter": ["Portra400", 999]})["filter"],
                         ["Portra400", 100])

    def test_non_dict_raises(self):
        with self.assertRaises(ValueError):
            normalize_payload([1, 2, 3])


class FileOperationTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()

    def test_broken_json_raises(self):
        path = os.path.join(self.dir, "bad.json")
        with open(path, "w", encoding="utf-8") as f:
            f.write("{not json")
        with self.assertRaises(ValueError):
            load_preset(path)

    def test_list_sorts_and_skips_broken(self):
        for name in ["乙配方", "甲配方"]:
            save_preset(make_preset(name, [0] * 5, [0] * 3, [0] * 5), self.dir)
        with open(os.path.join(self.dir, "坏文件.json"), "w", encoding="utf-8") as f:
            f.write("???")
        items = list_presets(self.dir)
        self.assertEqual([n for n, _ in items], ["乙配方", "甲配方"])

    def test_delete_by_name_and_path(self):
        p = make_preset("待删除", [0] * 5, [0] * 3, [0] * 5)
        path = save_preset(p, self.dir)
        self.assertTrue(delete_preset("待删除", self.dir))
        self.assertFalse(os.path.exists(path))
        self.assertFalse(delete_preset("待删除", self.dir))

    def test_safe_filename_strips_illegal_chars(self):
        self.assertEqual(safe_filename('a/b:c*d'), 'a_b_c_d')
        self.assertEqual(safe_filename('   '), '未命名配方')

    def test_default_dir_under_documents(self):
        self.assertIn("Presets", default_presets_dir())
        self.assertIn("AuroraMate", default_presets_dir())


if __name__ == "__main__":
    unittest.main()
