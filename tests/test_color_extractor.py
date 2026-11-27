import unittest
import numpy as np

from common.color_extractor import (
    ciede2000_rgb,
    extract_diffuse_color_with_diagnostics,
    extract_ours_lite,
)


class TestColorExtractor(unittest.TestCase):
    def test_uniform_patch_exact_recovery(self):
        rgb = np.full((64, 64, 3), [180, 72, 48], dtype=np.uint8)
        mask = np.ones((64, 64), dtype=bool)
        res = extract_ours_lite(rgb, mask)
        self.assertEqual(res["rgb"], [180, 72, 48])
        self.assertEqual(res["hex"], "#B44830")
        self.assertLess(res["de_band"], 0.01)

    def test_specular_and_shadow_robustness(self):
        # 60% diffuse red (190, 50, 50), 20% deep shadow (15, 5, 5), 20% white specular (252, 250, 250)
        rgb = np.zeros((100, 100, 3), dtype=np.uint8)
        rgb[:70, :] = [190, 50, 50]
        rgb[70:90, :] = [15, 5, 5]
        rgb[90:, :] = [252, 250, 250]
        mask = np.ones((100, 100), dtype=bool)

        ours = extract_ours_lite(rgb, mask)
        self.assertLess(ciede2000_rgb(tuple(ours["rgb"]), (190, 50, 50)), 3.0)
        self.assertGreater(ours["specular_dropped"], 0)
        self.assertIs(extract_diffuse_color_with_diagnostics, extract_ours_lite)

    def test_achromatic_gray_fallback(self):
        rgb = np.full((64, 64, 3), [128, 128, 128], dtype=np.uint8)
        rgb[:10, :] = [250, 250, 250]
        rgb[54:, :] = [10, 10, 10]
        mask = np.ones((64, 64), dtype=bool)
        res = extract_ours_lite(rgb, mask)
        self.assertLess(ciede2000_rgb(tuple(res["rgb"]), (128, 128, 128)), 2.0)
        self.assertLess(res["de_band"], 1.0)

    def test_empty_mask_raises(self):
        rgb = np.full((16, 16, 3), [100, 150, 200], dtype=np.uint8)
        mask = np.zeros((16, 16), dtype=bool)
        with self.assertRaises(ValueError):
            extract_ours_lite(rgb, mask)


if __name__ == "__main__":
    unittest.main()
