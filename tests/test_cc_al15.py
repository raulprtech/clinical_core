import sys
import tempfile
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'code/tools'))
from cc_al15 import audit


class TestPanel(unittest.TestCase):
    def check(self, last):
        with tempfile.TemporaryDirectory() as root:
            f=Path(root)/'cases.csv'
            f.write_text("patient_id,lesion_id,img,split\nA,1,X,train\nB,2,Y,val\nA,1,X,excluded\n"+last+"\n")
            return audit(f,"img")

    def test_missing(self):
        self.assertEqual(self.check("NA,,Z,test")['neither'],1)

    def test_repeated_patient(self):
        self.assertEqual(self.check("A,3,Z,test")['status'],'BLOCK')

    def test_repeated_image(self):
        self.assertEqual(self.check("C,3,X,test")['status'],'BLOCK')

    def test_collision(self):
        result=self.check("C,1,Z,test")
        self.assertEqual(result['overlaps']['patient_lesion'],0)
        self.assertEqual(result['status'],'REVIEW')

    def test_clean(self):
        self.assertEqual(self.check("C,3,Z,test")['status'],'NO_OBSERVED_CROSSING')

    def test_unknown_partition(self):
        with self.assertRaises(ValueError):
            self.check("C,3,Z,other")
