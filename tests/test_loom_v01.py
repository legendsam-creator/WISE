from __future__ import annotations

import unittest

from wise_n.loom_v01_checks import CHECKS


class LoomV01Tests(unittest.TestCase):
    def _check(self, name: str) -> None:
        result = CHECKS[name]()
        self.assertTrue(result["pass"], f"{name} failed: {result['details']}")
        self.assertFalse(result["break"], f"{name} hit a break condition: {result['details']}")

    def test_flat_memory_growth(self) -> None:
        self._check("flat_memory_growth")

    def test_invention(self) -> None:
        self._check("invention")

    def test_forgetting(self) -> None:
        self._check("forgetting")

    def test_surprise_only(self) -> None:
        self._check("surprise_only")

    def test_exact_fuzzy_guard(self) -> None:
        self._check("exact_fuzzy_guard")

    def test_self_rewrite_regression(self) -> None:
        self._check("self_rewrite_regression")

    def test_transfer(self) -> None:
        self._check("transfer")

    def test_language_as_code(self) -> None:
        self._check("language_as_code")

    def test_isolation(self) -> None:
        self._check("isolation")


if __name__ == "__main__":
    unittest.main()
