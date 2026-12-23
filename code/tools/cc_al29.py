"""Bind each audit to its original stratum. Only CC-AL-28 issues decisions."""
from cc_al28 import verify


def audit_batch(original, selected, quotas, receipts):
    if set(quotas) != {"PASS", "BLOCK"} or any(type(n) is not int or n < 0 for n in quotas.values()):
        raise ValueError("invalid quotas")
    if len(set(selected)) != len(selected) or len(selected) != sum(quotas.values()):
        raise ValueError("duplicate or wrong budget")
    for status, n in quotas.items():
        if sum(original.get(uid) == status for uid in selected) != n:
            raise ValueError("invalid allocation")
    result = dict(original)
    for uid in selected:
        train, test, receipt = receipts(uid)
        result[uid] = verify(original[uid], uid, train, test, receipt)
    return result
