"""Reproduce both deterministic arms on the 24 controlled CC-AL-22 cases."""
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'code/tools'))
from cc_al20 import audit
from cc_al22 import audit22
from cc_al22_panel import make


class TestPanel22(unittest.TestCase):
    def test_comparison(self):
        cards, key = make()
        self.assertEqual(cards[0]['id'], '13a9124d72676154')
        results = []
        for c in cards:
            m = json.loads(c['text'])
            row = key[c['id']]
            v, reason = audit22(m)
            self.assertEqual(v, row['target'], (c['id'],reason))
            baseline = audit(m['train'],m['test'],m['fit'])
            results.append((baseline, v, row['truth']))
        self.assertEqual(len(results),24)
        self.assertEqual(sum(b==v for b,v,t in results),10)
        self.assertEqual(sum(b=='PASS' and t=='BLOCK' for b,v,t in results),8)
        self.assertEqual(sum(b=='BLOCK' and t=='PASS' for b,v,t in results),4)
        self.assertEqual(sum(v=='REVIEW' and t=='BLOCK' for b,v,t in results),4)
