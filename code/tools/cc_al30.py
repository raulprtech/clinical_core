"""Per-stratum receipt cache. Pilot requests consume the same quota as follow-up."""
from cc_al28 import verify


class AuditSession:
    def __init__(self, original, ids, budget, source):
        if original not in ('PASS', 'BLOCK') or type(budget) is not int or budget < 1:
            raise ValueError("bad stratum")
        self.original, self.ids = original, frozenset(ids)
        self.budget, self.source, self.results = budget, source, {}

    def check(self, uid):
        if uid not in self.ids:
            raise ValueError("wrong stratum")
        if uid not in self.results:
            if len(self.results) >= self.budget:
                raise ValueError("budget exhausted")
            self.results[uid] = 'REVIEW'
            self.results[uid] = verify(self.original, uid, *self.source(uid))
        return self.results[uid]
