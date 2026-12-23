import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'code/tools'))
from cc_al32 import audit


class EvidenceTest(unittest.TestCase):
    def test_missing(self):
        for status in ('PASS','BLOCK'):
            for packet in (None,{},dict(version=1,holders={'a':'A'})):
                self.assertEqual(audit(status,1,['a'],['b'],packet),('REVIEW',None))

    def test_contradiction(self):
        diff=dict(version=1,holders={'a':'A','b':'B'})
        same=dict(version=1,holders={'a':'A','b':'A'})
        self.assertEqual(audit('BLOCK',1,['a'],['b'],diff),('REVIEW',True))
        self.assertEqual(audit('PASS',1,['a'],['b'],same),('BLOCK',True))
        self.assertEqual(audit('PASS',1,['a'],['b'],diff),('PASS',False))

    def test_hard_block(self):
        self.assertEqual(audit('PASS',1,['a'],['a'],None),('BLOCK',None))
