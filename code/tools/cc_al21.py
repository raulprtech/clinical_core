"""CC-AL-21. Evaluate the frozen CC-AL-20 interface without repairing input data."""
from cc_al20 import audit, screen


def evaluate(case, text):
    if case['group'] == 'code':
        return screen(text)
    return audit(case['train'], case['test'], case['used'])


def collisions(cases):
    """Find identical evidence with conflicting latent status, independently of scores."""
    labels = {}
    for case in cases:
        labels.setdefault(case['p'], set()).add(case['truth'])
    return {key for key, values in labels.items() if len(values) > 1}


def count_errors(rows, method):
    """Separate epistemic correctness from latent leakage, including unsafe permits."""
    return dict(
        n=len(rows),
        exact=sum(r[method] == r['target'] for r in rows),
        leaks=sum(r['truth'] == 'BLOCK' for r in rows),
        hit=sum(r['truth'] == 'BLOCK' and r[method] == 'BLOCK' for r in rows),
        unsafe=sum(r['truth'] == 'BLOCK' and r[method] == 'PASS' for r in rows),
        false_block=sum(r['truth'] == 'PASS' and r[method] == 'BLOCK' for r in rows),
        reviews=sum(r[method] == 'REVIEW' for r in rows),
        unsupported=sum(r['target'] == 'REVIEW' and r[method] != 'REVIEW' for r in rows),
    )
