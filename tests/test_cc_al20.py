import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'code/tools'))
from cc_al20 import audit, screen


class TestAudit20(unittest.TestCase):
    def test_rows(self):
        for rows, expected in [([1], 'PASS'), ([1, 3], 'BLOCK'), ([4], 'REVIEW'),
                               (None, 'REVIEW'), ([], 'REVIEW')]:
            self.assertEqual(audit([1, 2], [3], rows), expected)
        self.assertEqual(audit([1, 2], [2], [1]), 'BLOCK')

    def test_flow(self):
        self.assertEqual(screen('a = f.fit_transform(x)\nb = a.copy()\nt,v=train_test_split(b)'), 'BLOCK')
        self.assertEqual(screen('a = f.fit_transform(x)\nt,v=train_test_split(y)'), 'REVIEW')
        self.assertEqual(screen('t,v=train_test_split(x)\nf.fit(v)'), 'BLOCK')
        self.assertEqual(screen('t,v=train_test_split(x)\nf.fit(t)'), 'PASS')
        self.assertEqual(screen('t,v=train_test_split(x)\nf.fit(unknown)'), 'REVIEW')

    def test_helper(self):
        code = 't,v=train_test_split(x)\nm=stat(t)'
        helper = 'def stat(frame):\n a=frame.median()\n return a'
        self.assertEqual(screen(code, helper, False), 'REVIEW')
        self.assertEqual(screen(code, helper), 'PASS')

    def test_returned_features(self):
        code = ('def load():\n a=f.fit_transform(z)\n return a,y\n'
                'x,y=load()\nfor i,j in cv.split(x):\n pass')
        self.assertEqual(screen(code, inter=False), 'REVIEW')
        self.assertEqual(screen(code), 'BLOCK')
