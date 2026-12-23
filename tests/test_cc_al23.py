from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'code/tools'))
from cc_al23 import audit23


class TestAudit23(unittest.TestCase):
    def setUp(self):
        self.p={'a':'A','b':'B','c':'C'}
        self.m=dict(train=['a','b'],test=['c'],fit=['a','a','b'],
                    patient_by_row=self.p,log_complete=True,expected_fit_count=3)

    def test_multiset(self):
        for stream,expected in [(['a','b','a'],'PASS'),(['a','b','b'],'REVIEW'),
                                (['a','b','c'],'BLOCK'),(None,'REVIEW')]:
            self.assertEqual(audit23(self.m,stream,self.p,{})[0],expected)

    def test_authority(self):
        self.assertEqual(audit23(self.m,None,dict(self.p,c='A'),{})[0],'BLOCK')
        for reg in [None,{'a':'A'},dict(self.p,c='D')]:
            self.assertEqual(audit23(self.m,self.m['fit'],reg,{})[0],'REVIEW')

    def test_ancestry(self):
        m=dict(self.m,fit=['s'],expected_fit_count=1)
        for edge,expected in [([2,['a','b']],'PASS'),([2,['a','c']],'BLOCK'),
                              ([2,['a']],'REVIEW'),([1,['s']],'REVIEW')]:
            graph={'s':[2,['x','a']],'x':edge}
            self.assertEqual(audit23(m,['s'],self.p,graph)[0],expected)
        self.assertEqual(audit23(m,['s'],self.p,None)[0],'REVIEW')
        self.assertEqual(audit23(m,['s'],self.p,{'s':[2,['c','s']]})[0],'BLOCK')

    def test_depth(self):
        graph={str(i):[1,[str(i+1)]] for i in range(2000)}
        graph['2000']=[1,['c']]
        self.assertEqual(audit23(self.m,['0'],self.p,graph)[0],'BLOCK')
