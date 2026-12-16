"""Tests for OCRBench v2 fine-grained text recognition and the wordnet requirement of METEOR."""

import unittest
from unittest import mock

import nltk

from datbench.datasets_scoring import ocrbench_v2


def _sample(answer: str) -> dict:
    return {"type": "fine-grained text recognition en", "answers": [answer], "bbox": None}


class FineGrainedTest(unittest.TestCase):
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
    def test_missing_wordnet_raises(self) -> None:
        def not_found(path, *args, **kwargs):
            raise LookupError(path)

        ocrbench_v2._require_wordnet.cache_clear()
        try:
            with mock.patch.object(nltk.data, "find", side_effect=not_found):
                with self.assertRaises(LookupError):
                    ocrbench_v2._full_page_ocr_evaluation("some page text", ["some page text"])
        finally:
            ocrbench_v2._require_wordnet.cache_clear()


if __name__ == "__main__":
    unittest.main()
