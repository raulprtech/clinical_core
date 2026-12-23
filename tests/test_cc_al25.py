import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'code/tools'))
from cc_al25 import audit25


class TestDual25(unittest.TestCase):
    def setUp(self):
        split=dict(train=['a','b'],test=['t'])
        p={'a':'1','b':'2','t':'3'}
        m=dict(**split,fit=['a'],log_complete=True,expected_fit_count=1,patient_by_row=p)
        src=dict(**split,patients=p,rows={'a':'X','b':'Y','t':'X'})
        e=dict(m=m,observed=['a'],registry=p,graph={})
        w=dict(source=src,mixes=[],boundary=[['a','X']])
        links={x:'id'+x for x in p}
        self.entries={links[x]:dict(person=p[x],local=x,digest=src['rows'][x],
                      role='test' if x=='t' else 'train') for x in p}
        self.args=dict(evidence=e,witness=w,directory=dict(entries=self.entries,version='v'),
                       links=links,stream=['ida'],version='v')

    def test_equal_content(self):
        self.assertEqual(audit25(**self.args),('PASS','distinct_accessions'))
        self.args['stream']=['idt']
        self.assertEqual(audit25(**self.args),('BLOCK','external_test_row'))

    def test_missing(self):
        for field in ['links','directory','stream','version']:
            self.assertEqual(audit25(**dict(self.args,**{field:None}))[0],'REVIEW')
        self.assertEqual(audit25(**dict(self.args,version='old'))[0],'REVIEW')

    def test_identity_precedence(self):
        self.entries['idt']['person']='1'
        self.assertEqual(audit25(**self.args),('BLOCK','external_patient'))

    def test_integrity(self):
        self.args['stream']=['idb']
        self.assertEqual(audit25(**self.args)[0],'REVIEW')
        self.args['stream']=['ida']
        self.args['links']['t']='ida'
        self.assertEqual(audit25(**self.args)[0],'REVIEW')
