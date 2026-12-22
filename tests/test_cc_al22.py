import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'code/tools'))
from cc_al22 import audit22


class TestManifest22(unittest.TestCase):
    def setUp(self):
        self.m = dict(train=['a','b'], test=['t'], fit=['t'],
                      local_to_original_steps=[{'t':'x'}, {'x':'b'}],
                      patient_by_row={'a':'A','b':'B','t':'C'},
                      expected_fit_count=1, log_complete=True)

    def test_local_index(self):
        self.assertEqual(audit22(self.m)[0], 'PASS')
        self.m['local_to_original_steps'][1]['x'] = 't'
        self.assertEqual(audit22(self.m)[0], 'BLOCK')

    def test_missing(self):
        for k in self.m:
            self.assertEqual(audit22({x:y for x,y in self.m.items() if x != k})[0],
                             'REVIEW', k)

    def test_alias(self):
        self.m['patient_by_row']['t'] = 'A'
        self.m['local_to_original_steps'] = None
        self.assertEqual(audit22(self.m), ('BLOCK','shared_patient'))

    def test_coverage(self):
        for change in [dict(log_complete=False), dict(expected_fit_count=2),
                       dict(local_to_original_steps=[{}]), dict(fit=['unknown']),
                       dict(patient_by_row={'a':'A','b':'B'})]:
            self.assertEqual(audit22(dict(self.m, **change))[0], 'REVIEW')
        self.assertEqual(audit22(dict(self.m, log_complete=False,
                                      local_to_original_steps=[]))[0], 'BLOCK')
