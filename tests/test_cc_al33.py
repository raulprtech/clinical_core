import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'code/tools'))
from cc_al33 import resolve


def packet(src,links):
    return (1,'canonical',src,links)


class ProvenanceTest(unittest.TestCase):
    def test_merge(self):
        x=packet('A',{'x':'p'})
        self.assertEqual(resolve('PASS',1,[x,packet('B',{'y':'p'})]),('BLOCK',True))
        self.assertEqual(resolve('BLOCK',1,[x,packet('B',{'y':'q'})]),('REVIEW',True))

    def test_conflict(self):
        x=packet('A',{'x':'p'})
        for bad in [x,packet('A',{'y':'p'}),packet('B',{'x':'z','y':'p'}),
                    (1,'local','B',{'y':'p'}),(2,'canonical','B',{'y':'p'})]:
            self.assertEqual(resolve('PASS',1,[x,bad]),('REVIEW',None))

    def test_never_release_block(self):
        self.assertEqual(resolve('BLOCK',1,[packet('A',{'x':'p','y':'q'})]),('REVIEW',True))
