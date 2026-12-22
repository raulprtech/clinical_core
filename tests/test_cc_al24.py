import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'code/tools'))
from cc_al24 import audit24


class Test24(unittest.TestCase):
    def setUp(self):
        p={'a':'A','b':'B','c':'C'}
        split=dict(train=['a','b'],test=['c'])
        m=dict(**split,patient_by_row=p,fit=['a'],log_complete=True,expected_fit_count=1)
        self.x=dict(m=m,observed=['a'],registry=p,graph={})
        self.w=dict(source=dict(**split,patients=p.copy(),rows={'a':'1','b':'2','c':'3'}),
                    mixes=[],boundary=[['a','1']])

    def test_alias_and_relabel(self):
        self.assertEqual(audit24(self.x,self.w)[0],'PASS')
        self.w['boundary']=[['a','3']]
        self.assertEqual(audit24(self.x,self.w),('BLOCK','source_row'))
        self.w['source']['patients']['c']='B'
        self.assertEqual(audit24(self.x,self.w),('BLOCK','source_patient'))

    def test_nested(self):
        self.w.update(mixes=[['x',['b','c'],'4'],['y',['a','x'],'5']],boundary=[['a','5']])
        self.assertEqual(audit24(self.x,self.w),('BLOCK','source_parent'))

    def test_ambiguous(self):
        self.w['source']['rows']['c']='1'
        self.assertEqual(audit24(self.x,self.w),('REVIEW','ambiguous_content'))

    def test_missing(self):
        for key in self.w:
            self.assertEqual(audit24(self.x,dict(self.w,**{key:None}))[0],'REVIEW')
        self.w['mixes']=[['x',['a','missing'],'5']]
        self.assertEqual(audit24(self.x,self.w)[0],'REVIEW')
