import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'code/tools'))
from cc_al26 import compare,pairs,crossing


class TestArbitration26(unittest.TestCase):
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
        self.x=dict(evidence=e,witness=w,directory=dict(entries=self.entries,version='v'),
                    links=links,stream=['ida'],version='v')
        self.c=dict(version='v',holders={'ida':'x','idb':'y','idt':'z'})

    def test_dispute(self):
        self.entries['idt']['person']='1'
        d,i=compare(self.x,self.c)
        self.assertTrue(i['ab'])
        self.assertEqual(d,dict(priority='BLOCK',consensus='REVIEW',review='REVIEW',third='PASS'))
        for c in [None,dict(self.c,version='stale'),dict(self.c,holders={})]:
            self.assertEqual(compare(self.x,c)[0]['third'],'REVIEW')

    def test_shared(self):
        self.c['holders']['idt']='x'
        result,info=compare(self.x,self.c)
        self.assertEqual(result['third'],'REVIEW')
        self.assertTrue(info['abc'] and not info['ab'])

    def test_internal(self):
        self.entries['idb']['person']='1'
        result,info=compare(self.x,self.c)
        self.assertEqual(result['consensus'],'REVIEW')
        self.assertEqual(result['review'],'PASS')
        self.assertFalse(info['ab'])

    def test_protected(self):
        self.x['directory']=None
        d,i=compare(self.x,self.c)
        self.assertIsNone(i)
        self.assertEqual(set(d.values()),{'REVIEW'})
