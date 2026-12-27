"""Offline tests for the Maritaca ENEM 2023/2024 datasets.

Run from the repository root with: python -m unittest discover -s tests
"""

import json
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT / "code"))
sys.path.insert(0, str(REPO_ROOT / "dataset" / "enem"))

from convert_maritaca import area_for_number, convert, render_row  # noqa: E402
from evaluator import DATASET_NAMES, get_dataset  # noqa: E402


def row(number, label="B", question="Pergunta?", alternatives=None, description=None):
    return {
        "id": f"questao_{number:02d}",
        "exam": 2024,
        "IU": False,
        "ledor": True,
        "question": question,
        "alternatives": alternatives or ["a", "b", "c", "d", "e"],
        "label": label,
        "figures": [],
        "description": description or [],
    }


class ConvertTest(unittest.TestCase):
    def test_area_ranges(self):
        self.assertEqual(area_for_number(1), "languages")
        self.assertEqual(area_for_number(45), "languages")
        self.assertEqual(area_for_number(46), "human-sciences")
        self.assertEqual(area_for_number(90), "human-sciences")
        self.assertEqual(area_for_number(91), "natural-sciences")
        self.assertEqual(area_for_number(135), "natural-sciences")
        self.assertEqual(area_for_number(136), "mathematics")
        self.assertEqual(area_for_number(180), "mathematics")

    def test_annulled_excluded_and_schema(self):
        converted = convert([row(1), row(124, label="Anulado")], 2024)
        for items in converted.values():
            self.assertEqual(len(items), 1)
            item = items[0]
            self.assertEqual(item["id"], "ENEM_2024_1")
            self.assertEqual(item["gold"], 1)
            self.assertEqual(item["area"], "languages")
            self.assertIn("Alternativas:", item["prompt"])

    def test_figure_placeholders_in_question_and_alternatives(self):
        question, alternatives = render_row(
            "Veja a figura.\n[[placeholder]]\nQual?",
            ["[[placeholder]]"] * 5,
            ["descricao geral"] + [f"descricao {letter}" for letter in "ABCDE"],
        )
        self.assertIn("descricao geral", question)
        self.assertEqual(alternatives, [f"descricao {letter}" for letter in "ABCDE"])
        self.assertNotIn("[[placeholder]]", question + "".join(alternatives))

    def test_missing_description_becomes_figura_marker(self):
        question, _ = render_row("[[placeholder]]", ["a"] * 5, [])
        self.assertEqual(question, "[Figura]")


class GeneratedDatasetsTest(unittest.TestCase):
    def test_all_years_load_with_expected_counts(self):
        expected = {"2022": 118, "2023": 179, "2024": 179}
        for name in DATASET_NAMES:
            dataset = get_dataset(name)
            total = sum(len(questions) for questions in dataset.values())
            self.assertEqual(total, expected[name.split()[0]], name)

    def test_no_placeholders_left_in_prompts(self):
        for year in (2023, 2024):
            path = REPO_ROOT / "dataset" / "enem" / f"enem_{year}_0_shot.json"
            items = json.loads(path.read_text(encoding="utf-8"))
            self.assertFalse(any("[[placeholder]]" in item["prompt"] for item in items))


if __name__ == "__main__":
    unittest.main()
