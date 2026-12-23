import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"code/tools"))
from cc_al31 import Series


class SeriesTest(unittest.TestCase):
    def test_sequence(self):
        a=Series('PASS')
        with self.assertRaises(ValueError):
            a.begin(1,[],None)
        a.begin(0,range(1,26),lambda i: (['x'],['y'],None))
        with self.assertRaises(ValueError):
            a.close()
        with self.assertRaises(ValueError):
            a.begin(1,[],None)
        for i in range(1,25):
            self.assertEqual(a.check(i),'REVIEW')
        with self.assertRaises(ValueError):
            a.check(25)
        a.close()
        with self.assertRaises(ValueError):
            a.check(1)

    def test_no_stale_evidence(self):
        a=Series('BLOCK')
        for t in (0,1):
            a.begin(t,range(1,9),lambda i: (['x'],['y'],dict(version=i,holders={'x':'p','y':'p' if t else 'q'})))
            for i in range(1,9):
                self.assertEqual(a.check(i),'BLOCK' if t else 'REVIEW')
            a.close()
