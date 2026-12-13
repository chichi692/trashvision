"""Unit tests for the taxonomy / mapping layer (no model required).

Run:  .venv\\Scripts\\python.exe -m unittest discover -s tests -v
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "app"))

from taxonomy import (  # noqa: E402
    CATEGORIES,
    CATEGORY_ORDER,
    CLASS_MAP,
    KNOWLEDGE,
    KNOWLEDGE_BY_CATEGORY,
    MODEL_CLASSES,
    category_of,
    meta_payload,
)


class TaxonomyTest(unittest.TestCase):
    def test_model_classes_are_mapped(self):
        self.assertEqual(set(MODEL_CLASSES), set(CLASS_MAP))
        for name in MODEL_CLASSES:
            self.assertIn(CLASS_MAP[name]["category"], CATEGORY_ORDER)
            self.assertTrue(CLASS_MAP[name]["cn"])
            self.assertTrue(CLASS_MAP[name]["hint"])

    def test_category_of_unknown_class_falls_back_to_other(self):
        self.assertEqual(category_of("not-a-class"), "other")

    def test_every_category_is_complete(self):
        for key in CATEGORY_ORDER:
            entry = CATEGORIES[key]
            for field in ("cn", "en", "color", "soft", "desc"):
                self.assertTrue(entry[field], f"{key} missing {field}")
            self.assertRegex(entry["color"], r"^#[0-9a-fA-F]{6}$")

    def test_knowledge_base_is_sane(self):
        self.assertGreaterEqual(len(KNOWLEDGE), 50)
        names = [item["name"] for item in KNOWLEDGE]
        self.assertEqual(len(names), len(set(names)), "duplicated item names")
        for item in KNOWLEDGE:
            self.assertIn(item["category"], CATEGORY_ORDER)
            self.assertTrue(item["tip"])
        covered = {item["category"] for item in KNOWLEDGE}
        self.assertEqual(covered, set(CATEGORY_ORDER), "each category needs examples")

    def test_knowledge_grouping_matches_source(self):
        total = sum(len(v) for v in KNOWLEDGE_BY_CATEGORY.values())
        self.assertEqual(total, len(KNOWLEDGE))

    def test_meta_payload_shape(self):
        payload = meta_payload()
        self.assertEqual([c["key"] for c in payload["categories"]], CATEGORY_ORDER)
        self.assertEqual(len(payload["classes"]), len(MODEL_CLASSES))
        for cls in payload["classes"]:
            self.assertIn(cls["category"], CATEGORY_ORDER)
            self.assertEqual(cls["color"], CATEGORIES[cls["category"]]["color"])
        self.assertEqual(len(payload["knowledge"]), len(KNOWLEDGE))

    def test_detected_classes_cover_recyclable_and_kitchen(self):
        cats = {category_of(name) for name in MODEL_CLASSES}
        self.assertIn("recyclable", cats)
        self.assertIn("kitchen", cats)


if __name__ == "__main__":
    unittest.main()
