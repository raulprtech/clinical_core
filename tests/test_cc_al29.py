import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code/tools"))
from cc_al29 import audit_batch


class TestAudit29(unittest.TestCase):
    base = {"a": "PASS", "b": "BLOCK", "c": "PASS"}
    quotas = {"PASS": 1, "BLOCK": 1}

    def test_budget(self):
        for ids in (["a", "a"], ["a", "c"], ["b"], ["a", "x"]):
            with self.assertRaises(ValueError):
                audit_batch(self.base, ids, self.quotas, self.fail)

    def test_missing(self):
        got = audit_batch(self.base, ["a", "b"], self.quotas, lambda uid: (["1"], ["2"], None))
        self.assertEqual(got, {"a": "REVIEW", "b": "REVIEW", "c": "PASS"})

    def test_no_automatic_release(self):
        calls = []

        def read(uid):
            calls.append(uid)
            return ["1"], ["2"], dict(version=uid, holders={"1": "A", "2": "A" if uid == "a" else "B"})

        got = audit_batch(self.base, ["a", "b"], self.quotas, read)
        self.assertEqual(got, {"a": "BLOCK", "b": "REVIEW", "c": "PASS"})
        self.assertEqual(calls, ["a", "b"])
