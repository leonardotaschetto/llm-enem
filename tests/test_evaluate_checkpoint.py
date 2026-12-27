"""Offline tests for evaluate() checkpoint/resume (no API calls)."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "code"))

import evaluator


def _question(qid, gold=1):
    return {
        "id": qid,
        "area": "languages",
        "gold": gold,
        "prompt": f"prompt {qid}",
    }


DATASET = {
    "Languages and Codes": {
        "ENEM_2022_6": _question("ENEM_2022_6"),
        "ENEM_2022_7": _question("ENEM_2022_7"),
        "ENEM_2022_8": _question("ENEM_2022_8"),
    }
}


class FakeLlm:
    """Answers 'B.'; optionally dies on the Nth call, like a timeout would."""

    def __init__(self, fail_on_call=None):
        self.calls = []
        self.fail_on_call = fail_on_call
        self.last_usage = {"prompt_tokens": 10, "completion_tokens": 5}
        self.last_finish_reason = "stop"
        self.last_model = "fake-served-model"

    def new_session(self):
        pass

    def __call__(self, prompt):
        self.calls.append(prompt)
        if self.fail_on_call == len(self.calls):
            raise RuntimeError("simulated timeout")
        return "B."


class EvaluateCheckpointTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        patcher = mock.patch.object(evaluator, "REPORTS_DIR", Path(self.tmp.name))
        patcher.start()
        self.addCleanup(patcher.stop)
        patcher = mock.patch.object(evaluator, "get_dataset", return_value=DATASET)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _run(self, llm, **kwargs):
        with mock.patch.object(evaluator, "get_llm", return_value=llm):
            evaluator.evaluate(
                models=["deepseek-flash"], dataset_names=["Zero-shot"], **kwargs
            )

    def _report_path(self):
        return Path(self.tmp.name) / evaluator.report_filename(
            "deepseek-flash", "Zero-shot"
        )

    def test_crash_keeps_paid_answers_and_resume_skips_them(self):
        with self.assertRaises(RuntimeError):
            self._run(FakeLlm(fail_on_call=2))
        checkpoint = evaluator._checkpoint_path("deepseek-flash", "Zero-shot")
        saved = json.loads(checkpoint.read_text(encoding="utf-8"))
        self.assertEqual([item["id"] for item in saved["report"]], ["ENEM_2022_6"])
        self.assertFalse(self._report_path().exists())

        llm = FakeLlm()
        self._run(llm)
        # Only the two unanswered questions are paid for again.
        self.assertEqual(llm.calls, ["prompt ENEM_2022_7", "prompt ENEM_2022_8"])
        report = json.loads(self._report_path().read_text(encoding="utf-8"))
        self.assertEqual(
            [item["id"] for item in report],
            ["ENEM_2022_6", "ENEM_2022_7", "ENEM_2022_8"],
        )
        self.assertFalse(checkpoint.exists())

    def test_report_items_carry_usage_and_provenance(self):
        self._run(FakeLlm())
        report = json.loads(self._report_path().read_text(encoding="utf-8"))
        for item in report:
            self.assertEqual(item["pred"], "B.")
            self.assertEqual(item["usage"]["prompt_tokens"], 10)
            self.assertEqual(item["finish_reason"], "stop")
            self.assertEqual(item["model_served"], "fake-served-model")
            self.assertIn("elapsed_s", item)

    def test_resume_with_different_effort_is_an_error(self):
        with self.assertRaises(RuntimeError):
            self._run(FakeLlm(fail_on_call=2))
        with self.assertRaises(ValueError):
            self._run(FakeLlm(), reasoning_effort="low")

    def test_resume_false_discards_checkpoint(self):
        with self.assertRaises(RuntimeError):
            self._run(FakeLlm(fail_on_call=2))
        llm = FakeLlm()
        self._run(llm, resume=False)
        self.assertEqual(len(llm.calls), 3)


if __name__ == "__main__":
    unittest.main()
