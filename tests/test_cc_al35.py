import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'code/tools'))
from cc_al35 import Queue,group_audit


class Audit35(unittest.TestCase):
    def test_group_vs_rows(self):
        self.assertEqual(group_audit(['a','a','b'],['c','a','a']),(1,2))
        self.assertEqual(group_audit(['a'],['b']),(0,0))

    def test_incomplete(self):
        for test in [[],[None],['  ']]:
            with self.assertRaises(ValueError):
                group_audit(['a'],test)

    def test_fifo(self):
        q=Queue(2)
        self.assertEqual(q.intake([1,2,3]),[1,2])
        self.assertEqual(q.intake([4,5]),[3,4])
        self.assertEqual(list(q.waiting),[5])
