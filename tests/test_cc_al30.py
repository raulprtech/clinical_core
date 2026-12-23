import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code/tools"))
from cc_al30 import AuditSession


class SessionTest(unittest.TestCase):
    def test_once(self):
        calls = []
        def read(uid):
            calls.append(uid)
            return ['x'], ['y'], dict(version=uid, holders={'x':'p','y':'p'})
        s = AuditSession('PASS', [1,2], 1, read)
        self.assertEqual([s.check(1),s.check(1)], ['BLOCK','BLOCK'])
        for uid in (2,3):
            with self.assertRaises(ValueError):
                s.check(uid)
        self.assertEqual(calls,[1])

    def test_block(self):
        s = AuditSession('BLOCK',[1],1,lambda i: (['x'],['y'],dict(version=i,holders={'x':'a','y':'b'})))
        self.assertEqual(s.check(1),'REVIEW')

    def test_missing(self):
        s = AuditSession('PASS',[1],1,lambda i: (['x'],['y'],None))
        self.assertEqual(s.check(1),'REVIEW')
