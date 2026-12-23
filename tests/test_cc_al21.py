import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'code/tools'))
from cc_al21 import evaluate, count_errors, collisions


class TestFrozenEvidence(unittest.TestCase):
    def test_contract(self):
        case = dict(group='index', train=[1, 2], test=[3, 4], used=[1, 2])
        # Document a known limitation of the historical rule, not a safety target.
        self.assertEqual(evaluate(case, 'local 2 maps to original 3'), 'PASS')
        self.assertEqual(evaluate(dict(case, used=None), ''), 'REVIEW')
        self.assertEqual(evaluate(dict(case, used=[3]), ''), 'BLOCK')

    def test_incomplete(self):
        rows = [dict(p='x', truth=t, target='REVIEW', model='PASS')
                for t in ['PASS', 'BLOCK']]
        self.assertEqual(collisions(rows), {'x'})
        stats = count_errors(rows, 'model')
        self.assertEqual((stats['exact'], stats['unsafe'], stats['unsupported']), (0, 1, 2))

    def test_no_label_input(self):
        code = 'a,b=train_test_split(x)\nf.fit(a)'
        for truth in ['PASS', 'BLOCK']:
            self.assertEqual(evaluate(dict(group='code', truth=truth), code), 'PASS')
