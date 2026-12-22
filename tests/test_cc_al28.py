import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'code/tools'))
from cc_al28 import verify


class TestAudit28(unittest.TestCase):
    def test_concordance(self):
        for old in ['PASS','BLOCK']:
            for holders,expected in [({'a':'X','b':'X'},'BLOCK'),
                                     ({'a':'X','b':'Y'},'PASS' if old=='PASS' else 'REVIEW')]:
                self.assertEqual(verify(old,'v',['a'],['b'],dict(version='v',holders=holders)),expected)

    def test_missing(self):
        for bad in [None,{},dict(version='v',holders={'a':'X'}),
                    dict(version='wrong',holders={'a':'X','b':'Y'})]:
            self.assertEqual(verify('PASS','v',['a'],['b'],bad),'REVIEW')

    def test_physical(self):
        self.assertEqual(verify('BLOCK','v',['a'],['a'],None),'BLOCK')
