from pathlib import Path
import sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'code'/'tools'))
from cc_al19 import inspect_rows,card
from cc_al19_checks import check_windows,identity_check


class Checks(unittest.TestCase):
    def setUp(self):
        self.r=dict(persona='A',modalidad='imagen',predicción='2026-01-01T12:00:00Z',
                    disponible='2026-01-01T06:00:00-06:00',inicio='2025-12-01T00:00:00Z',
                    fin='2026-12-01T00:00:00Z',salida='2026-03-01T01:00:00Z',
                    observación_hasta='2026-01-01T12:00:00Z')
        self.t=dict(self.r,modalidad='texto')
        self.a=dict(id_paciente='A',uid_estudio='1',partición='entrenamiento')
        self.b=dict(patient_id='B',study_uid='2',split='test')

    def check(self, **kw):
        return check_windows([self.r,dict(self.t,**kw)],['image','text'])

    def test_boundary(self):
        self.assertEqual(self.check(),'CHECKS_PASSED')

    def test_future(self):
        self.assertEqual(self.check(disponible='2026-01-01T12:00:01Z'),'BLOCK')

    def test_person(self):
        self.assertEqual(identity_check([self.a,dict(self.b,patient_id='A')]),'BLOCK')

    def test_transitive(self):
        link=dict(patient_id='C',study_uid='1',split='train',sha256='abcd')
        self.assertEqual(identity_check([self.a,link,dict(self.b,sha256='abcd')]),'BLOCK')

    def test_unknown(self):
        self.assertEqual(identity_check([self.a,dict(self.b,patient_id=None)]),'REVIEW')

    def test_window(self):
        self.assertEqual(self.check(observación_hasta='2026-01-03T12:00:00Z'),'BLOCK')

    def test_event(self):
        self.assertEqual(self.check(salida=self.t['predicción']),'BLOCK')

    def test_bad_zone(self):
        self.assertEqual(self.check(disponible='2026-01-01'),'REVIEW')

    def test_absent(self):
        self.assertEqual(check_windows([self.r],['image','text']),'REVIEW')

    def test_bad_schema(self):
        self.assertEqual(self.check(patient_id='B'),'REVIEW')

    def test_valid_holdout(self):
        self.assertEqual(identity_check([self.a,self.b]),'NO_OBSERVED_CROSSING')

    def test_heldout(self):
        code='a,b=train_test_split(data)\nother=b\nscaler.fit(other)'
        self.assertEqual(inspect_rows(code)[-1][2],'held')
        self.assertIn('reservadas',card(code,'es'))

    def test_alias(self):
        code='train,hold=train_test_split(frame)\nother=train.copy()\nscaler.fit(other)'
        self.assertEqual(inspect_rows(code)[-1][2],'train')

    def test_no_exec(self):
        self.assertEqual(inspect_rows('raise RuntimeError()'),[])

    def test_partial_with_known_event(self):
        self.assertEqual(self.check(disponible=None,salida=self.r['predicción']),'BLOCK')
