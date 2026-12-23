"""External audit of concordant identity decisions only."""


def verify(original, version, train, test, receipt):
    if original not in ('PASS','BLOCK') or not version or not train or not test:
        return 'REVIEW'
    if set(train) & set(test):
        return 'BLOCK'
    if not receipt or receipt.get('version')!=version:
        return 'REVIEW'
    ids=receipt.get('holders') or {}
    if set(ids)!=set(train)|set(test) or any(not isinstance(p,str) or not p for p in ids.values()):
        return 'REVIEW'
    if {ids[i] for i in train} & {ids[i] for i in test}:
        return 'BLOCK'
    return 'PASS' if original=='PASS' else 'REVIEW'
