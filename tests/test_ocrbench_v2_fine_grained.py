"""Tests for OCRBench v2 fine-grained text recognition and the wordnet requirement of METEOR."""

import unittest
from unittest import mock
from zipfile import BadZipFile

from datbench.datasets_scoring import ocrbench_v2


def _sample(answer: str) -> dict:
    return {"type": "fine-grained text recognition en", "answers": [answer], "bbox": None}


class FineGrainedTest(unittest.TestCase):
    def test_preserves_multiline_reads(self) -> None:
        text = "Meeting Point\nTheatre Entrance"
        for output in (text, "Answer:\n\\boxed{" + text + "}", f"<|begin_of_box|>{text}<|end_of_box|>"):
            with self.subTest(output=output):
                result = ocrbench_v2.score_sample(_sample(text), output)
                self.assertEqual(result["pred_answer"], text)
                self.assertGreater(result["score"], 0.99)

    def test_whole_page_keeps_all_boxes_and_unboxed_lines(self) -> None:
        text = "Top {floor}\nEntrance\nExit"
        output = "\\boxed{Top {floor}}\nEntrance\n<|begin_of_box|>Exit<|end_of_box|>"
        for task in ("full-page OCR en", "full-page OCR cn"):
            sample = dict(_sample(text), type=task)
            self.assertEqual(ocrbench_v2.score_sample(sample, output)["pred_answer"], text)
            self.assertEqual(ocrbench_v2.score_sample(sample, text)["pred_answer"], text)

    def test_scored_with_page_ocr_metric(self) -> None:
        # Multi-line golds carry a literal backslash-n, as in the official data. The
        # VQA substring match scored this correct read 0; the page OCR metric gives
        # the official partial credit.
        result = ocrbench_v2.score_sample(_sample("Meeting Point\\nTheatre"), "Meeting Point Theatre")
        self.assertEqual(result["scoring_method"], "full_page_ocr")
        self.assertAlmostEqual(
            result["score"],
            ocrbench_v2._full_page_ocr_evaluation("Meeting Point Theatre", ["Meeting Point\\nTheatre"]),
        )
        self.assertGreater(result["score"], 0.0)

    def test_exact_read_scores_one(self) -> None:
        result = ocrbench_v2.score_sample(_sample("Now a major motion picture"), "Now a major motion picture")
        self.assertGreater(result["score"], 0.99)


class WordnetTest(unittest.TestCase):
    def test_missing_or_corrupt_wordnet_never_falls_back_to_anls(self) -> None:
        ocrbench_v2._require_wordnet.cache_clear()
        self.addCleanup(ocrbench_v2._require_wordnet.cache_clear)
        with mock.patch("nltk.corpus.wordnet") as corpus:
            for error in (LookupError("missing"), BadZipFile("truncated")):
                corpus.ensure_loaded.side_effect = error
                with self.subTest(error=error), self.assertRaisesRegex(LookupError, "wordnet"):
                    ocrbench_v2._full_page_ocr_evaluation("some page text", ["some page text"])


if __name__ == "__main__":
    unittest.main()
