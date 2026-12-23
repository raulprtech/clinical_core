from pathlib import Path
import sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'code/tools'))
from cc_al34 import decide,bridge


class IdentityTest(unittest.TestCase):
    a=(1,'canonical','A',{'x':'p','y':'p'})
    b=(1,'local','B',{'x':'L1','y':'L1'})

    def test_crosswalk(self):
        self.assertEqual(bridge(self.b,[1,1])[-1],self.a[-1])
        self.assertIsNone(bridge(self.b,[0,1]))
        self.assertEqual(decide('PASS',1,self.a,self.b,[1,1],.9,4),('BLOCK',True))

    def test_abstain(self):
        for b,votes,p in [(None,[0,0],.9),(self.b,[1,1],.1),(self.b,[1,0],.9),
                          (self.b,[0,0],.9),((1,'canonical','B',{'x':'p'}),[0,0],.9)]:
            self.assertEqual(decide('PASS',1,self.a,b,votes,p,4),('REVIEW',None))

    def test_no_release(self):
        a=(1,'canonical','A',{'x':'p','y':'q'})
        b=(1,'canonical','B',a[-1])
        self.assertEqual(decide('BLOCK',1,a,b,[0,0],.9,4),('REVIEW',True))
