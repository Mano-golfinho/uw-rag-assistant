"""Structural checks for the versioned catalog benchmark fixture."""

from collections import Counter
import unittest

from tests.evaluation.benchmark_constraints import evaluate_constraint_case
from tests.evaluation.eval_benchmark import DEFAULT_BENCHMARK, load_cases


class BenchmarkFixtureTests(unittest.TestCase):
    def test_benchmark_has_factual_query_groups_and_sixty_other_valid_cases(self):
        benchmark = load_cases(DEFAULT_BENCHMARK)
        cases = benchmark["cases"]
        self.assertEqual(Counter(case["category"] for case in cases),
                         {"factual": 140, "discovery": 30, "constraints": 30})
        self.assertEqual(benchmark["metadata"]["case_counts"],
                         dict(Counter(case["category"] for case in cases)))
        factual = [case for case in cases if case["category"] == "factual"]
        self.assertEqual(Counter(case["query_type"] for case in factual),
                         {"course_code": 100, "natural_language": 40})
        self.assertEqual(benchmark["metadata"]["factual_query_type_counts"],
                         dict(Counter(case["query_type"] for case in factual)))
        natural_ids = [case["course_id"] for case in factual
                       if case["query_type"] == "natural_language"]
        self.assertEqual(len(set(natural_ids)), 40,
                         "Natural-language cases must cover distinct courses")
        named = {case["course_id"]: case["reference"] for case in factual
                 if case["query_type"] == "course_code"}
        self.assertEqual(len(named), 100, "Course-code cases must cover distinct courses")
        for case in cases:
            with self.subTest(case=case["id"]):
                self.assertTrue(case["query"].strip())
                if case["category"] == "factual":
                    self.assertTrue(case["course_id"].strip())
                    self.assertTrue(case["reference"].strip())
                    self.assertIn(case["course_id"], case["reference"])
                    if case["query_type"] == "course_code":
                        self.assertIn(case["course_id"], case["query"])
                    else:
                        # These queries contain no numeric course identifiers and
                        # use the exact same catalog reference as the named case.
                        self.assertFalse(any(char.isdigit() for char in case["query"]))
                        self.assertEqual(case["reference"], named[case["course_id"]])
                elif case["category"] == "discovery":
                    self.assertTrue(case["known_course_ids"])
                    self.assertTrue(all(isinstance(code, str) and code.strip()
                                        for code in case["known_course_ids"]))
                else:
                    self.assertTrue(case["constraints"])
                    evaluate_constraint_case(case, [], [])


if __name__ == "__main__":
    unittest.main()
