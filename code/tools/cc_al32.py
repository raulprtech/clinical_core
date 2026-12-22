"""Separate unresolved receipts from observed identity disagreements."""
from cc_al28 import verify


def audit(status, uid, train, test, receipt):
    decision = verify(status, uid, train, test, receipt)
    if status not in ('PASS', 'BLOCK') or not train or not test or set(train) & set(test):
        return decision, None
    # A previous block can go to review either for missing data or a genuine contradiction.
    evidence = verify('PASS', uid, train, test, receipt)
    if evidence == 'REVIEW':
        return decision, None
    return decision, evidence != status
