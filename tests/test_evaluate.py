import unittest

from src.evaluate import score


class EvaluationScoringTests(unittest.TestCase):
    def test_structured_exact_match_is_case_sensitive_but_order_independent(self):
        gold = '{"available":true,"sku":"SE   a"}'
        assert score(gold, '{"sku":"SE   a", "available":true}') == {
            "exact_match": 1.0, "token_f1": 1.0, "valid_json": 1.0, "json_exact_match": 1.0,
        }
        for bad_value in ('{"sku":"se a","available":true}', '{"sku":"SE   a","available":1}'):
            metrics = score(gold, bad_value)
            assert metrics["valid_json"] == 1.0
            assert metrics["exact_match"] == metrics["json_exact_match"] == 0.0


    def test_natural_language_exact_match_still_normalizes_whitespace_and_case(self):
        assert score("Order   delayed", "order delayed") == {"exact_match": 1.0, "token_f1": 1.0}
