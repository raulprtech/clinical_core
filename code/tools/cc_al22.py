"""CC-AL-22: assess a declared row manifest. No inference from local ID equality."""


def audit22(m):
    """Return (action, reason). Sources and stage order must be authenticated upstream."""
    train, test = m.get('train'), m.get('test')
    if not train or not test or not all(isinstance(x, str) and x for x in train + test):
        return 'REVIEW', 'invalid_split'
    a, b = set(train), set(test)
    if a & b:
        return 'BLOCK', 'shared_row'
    if len(train) != len(a) or len(test) != len(b):
        return 'REVIEW', 'ambiguous_rows'
    patients = m.get('patient_by_row') or {}
    left = {patients[x] for x in a if isinstance(patients.get(x), str) and patients[x]}
    right = {patients[x] for x in b if isinstance(patients.get(x), str) and patients[x]}
    if left & right:
        return 'BLOCK', 'shared_patient'
    events = m.get('fit') or []
    reasons = []
    if any(not isinstance(patients.get(x), str) or not patients[x] for x in a | b):
        reasons.append('missing_identity')
    maps = m.get('local_to_original_steps')
    if not isinstance(maps, list):
        return 'REVIEW', 'missing_lineage'
    for row in events:
        for step in maps:
            if not isinstance(row, str) or not isinstance(step, dict):
                row = None
                break
            row = step.get(row)
        if isinstance(row, str) and row in b:
            return 'BLOCK', 'test_in_fit'
        if not isinstance(row, str) or row not in a:
            reasons.append('unresolved_row')
    expected = m.get('expected_fit_count')
    if (not events or type(expected) is not int or expected != len(events)
            or m.get('log_complete') is not True):
        reasons.append('incomplete_log')
    return ('REVIEW', reasons[0]) if reasons else ('PASS', 'verified')
