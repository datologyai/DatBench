"""Backend selection and MathVision parser regression checks."""

import os
import unittest
from unittest.mock import patch

from datbench.datasets_scoring.evaluation_utils import mathvision_utils as mathvision


class MathVisionParserTests(unittest.TestCase):
    def test_selected_backend(self):
        backend = os.getenv("DATBENCH_LATEX_PARSER", "original")
        module = "latex2sympy2_extended" if backend == "extended" else "latex2sympy2"
        self.assertEqual(mathvision.latex2sympy.__module__.split(".")[0], module)
        self.assertTrue(mathvision.is_equal(r"\frac{1}{2}", "0.5"))

    def test_percent_syntax(self):
        self.assertTrue(mathvision.is_equal(r"50\%", "0.5"))
        extended = os.getenv("DATBENCH_LATEX_PARSER") == "extended"
        self.assertEqual(mathvision.is_equal("50%", "0.5"), extended)

    @patch.dict(os.environ, {"DATBENCH_LATEX_PARSER": "invalid"})
    def test_invalid_backend(self):
        with self.assertRaisesRegex(ValueError, "DATBENCH_LATEX_PARSER"):
            mathvision._load_latex_parser()
