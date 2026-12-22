"""A fresh audit budget for each period, separate from policy memory."""
from cc_al30 import AuditSession


class Series:
    def __init__(self, status):
        self.status = status
        self.limit = {'PASS':24, 'BLOCK':8}[status]
        self.period = -1
        self.active = None

    def begin(self, period, ids, source):
        if period != self.period + 1 or self.active is not None:
            raise ValueError("nonsequential period or pending audit")
        self.active = AuditSession(self.status, ids, self.limit, source)
        self.period = period

    def check(self, uid):
        if self.active is None:
            raise ValueError("no open period")
        return self.active.check(uid)

    def close(self):
        if self.active is None or len(self.active.results) != self.limit:
            raise ValueError("incomplete audit")
        self.active = None
