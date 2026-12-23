import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'code' / 'tools'))
from cc_al14 import evidence, preflight
from tempfile import TemporaryDirectory


class TestAudit(unittest.TestCase):
    def setUp(self):
        self.ids = ['A', 'B']
        self.manifest = dict(identity_complete=True, features_complete=True,
            links=[['A', 'alias'], ['alias', 'image']],
            times=[dict(case_id=p, modality=m, prediction_at='2026-01-01T10:00:00Z',
                        available_at='2026-01-01T04:00:00-06:00')
                   for p in self.ids for m in ['vision', 'text', 'tabular']])

    def status(self):
        return evidence(self.ids, 'fusion', self.manifest)['status']

    def test_equal_time(self):
        self.assertEqual(self.status(), 'PASS')

    def test_transitive_identity(self):
        self.manifest['links'].append(['image','B'])
        self.assertEqual(self.status(), 'BLOCK')

    def test_missing(self):
        self.manifest['times'].pop()
        self.assertEqual(self.status(), 'REVIEW')

    def test_late(self):
        self.manifest['times'][1]['available_at']='2026-01-01T10:00:01Z'
        self.assertEqual(self.status(), 'BLOCK')

    def test_incomplete(self):
        for key in ('identity_complete','features_complete'):
            self.manifest[key]='true'
            self.assertEqual(self.status(), 'REVIEW')
            self.manifest[key]=True

    def test_naive(self):
        self.manifest['times'][1]['available_at']='2026-01-01'
        self.assertEqual(self.status(), 'REVIEW')

    def test_conflicting(self):
        self.manifest['times'][1]['prediction_at']='2026-01-01T11:00:00Z'
        self.assertEqual(self.status(), 'REVIEW')

    def test_duplicate(self):
        self.manifest['times'].append(self.manifest['times'][0])
        self.assertEqual(self.status(), 'REVIEW')

    def test_preflight(self):
        with TemporaryDirectory() as d:
            p=Path(d)/'input.json'
            p.write_text(json.dumps(self.manifest))
            self.assertEqual(preflight(self.ids, 'fusion', p)['status'], 'PASS')
            p.write_text('{}')
            with self.assertRaisesRegex(ValueError,'REVIEW'):
                preflight(self.ids,'fusion',p)

    def test_barcode(self):
        with self.assertRaises(ValueError):
            evidence(['TCGA-AA-0001-01', 'TCGA-AA-0001-02'], 'vision')
