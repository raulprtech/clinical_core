import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'code/tools'))
from cc_al27 import authorize,required


class TestGate27(unittest.TestCase):
    def setUp(self):
        p={'a':'1','b':'2','t':'3'}
        split=dict(train=['a','b'],test=['t'])
        m=dict(**split,fit=['a'],log_complete=True,expected_fit_count=1,patient_by_row=p)
        src=dict(**split,patients=p,rows={'a':'X','b':'Y','t':'Z'})
        e=dict(m=m,observed=['a'],registry=p,graph={})
        w=dict(source=src,mixes=[],boundary=[['a','X']])
        links={x:'id'+x for x in p}
        self.entries={links[x]:dict(person=p[x],local=x,digest=src['rows'][x],
                      role='test' if x=='t' else 'train') for x in p}
        self.entries['idt']['person']='1'
        self.x=dict(evidence=e,witness=w,directory=dict(entries=self.entries,version='v'),
                    links=links,stream=['ida'],version='v')
        self.c=dict(version='v',holders={'ida':'x','idb':'y','idt':'z'})
        self.r=dict(version='v',kind='FETCH_ISSUANCE',payload=self.c['holders'])

    def test_proposal_cannot_authorize(self):
        for action in ['PASS','BLOCK','DEFER',None,'FETCH_LINKS']:
            self.assertEqual(authorize(self.x,self.c,action,self.r)[0],'REVIEW')
        for r in [None,dict(self.r,version='old'),dict(self.r,payload={'ida':'x'}),
                  dict(self.r,payload=dict(self.c['holders'],idt='x'))]:
            self.assertEqual(authorize(self.x,self.c,'FETCH_ISSUANCE',r)[0],'REVIEW')

    def test_bound_evidence(self):
        self.assertEqual(authorize(self.x,self.c,'FETCH_ISSUANCE',self.r)[0],'PASS')
        self.c['holders']['idt']='x'
        self.assertEqual(authorize(self.x,self.c,'FETCH_ISSUANCE',self.r)[0],'BLOCK')

    def test_physical_block(self):
        self.x['stream']=['idt']
        self.x['witness']['boundary']=[['a','Z']]
        self.entries['idt']['person']='3'
        self.assertEqual(authorize(self.x,None,'FETCH_ISSUANCE',self.r)[0],'BLOCK')
