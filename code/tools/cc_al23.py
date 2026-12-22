"""Check independent fit records, canonical identities and multi-input ancestry."""
from collections import Counter


def audit23(m, observed, registry, graph):
    """Accept the flat CC-AL-22 projection and three separately supplied witnesses.

    Graph edges are [expected parent count, list of input IDs]. Roots are
    original split rows. A positive finding overrides a coverage defect.
    """
    train, test = m.get('train'), m.get('test')
    if not train or not test or not all(isinstance(i, str) and i for i in train + test):
        return 'REVIEW', 'split'
    a, b = set(train), set(test)
    if a & b:
        return 'BLOCK', 'shared_row'
    issues = []
    if len(a) != len(train) or len(b) != len(test):
        issues.append('duplicate_split_id')
    reg = registry or {}
    left, right = [{reg[i] for i in side if isinstance(reg.get(i), str) and reg[i]}
                   for side in (a, b)]
    if left & right:
        return 'BLOCK', 'shared_patient'
    declared = m.get('patient_by_row') or {}
    if any(not isinstance(reg.get(i), str) or not reg[i] or reg[i] != declared.get(i)
           for i in a | b):
        issues.append('identity')
    if not observed:
        return 'REVIEW', 'missing_observation'
    if (m.get('log_complete') is not True or m.get('expected_fit_count') != len(observed)
            or Counter(m.get('fit') or []) != Counter(observed)):
        issues.append('event_mismatch')
    # Only materialized nodes need a graph entry. A missing node cannot pass.
    edges = graph or {}
    seen, active = set(), set()
    stack = [(i, False) for i in observed]
    while stack:
        node, done = stack.pop()
        if done:
            active.remove(node)
            seen.add(node)
        elif node in b:
            return 'BLOCK', 'held_out_ancestor'
        elif node in a:
            if node in edges:
                issues.append('ambiguous_root')
        elif node in active:
            issues.append('cycle')
        elif node not in seen:
            edge = edges.get(node)
            if not isinstance(edge, (list, tuple)) or len(edge) != 2:
                issues.append('unresolved_node')
                continue
            n, parents = edge
            if not isinstance(parents, list) or not all(isinstance(p, str) and p for p in parents):
                issues.append('invalid_parents')
                continue
            if type(n) is not int or n <= 0 or n != len(parents):
                issues.append('arity')
            active.add(node)
            stack.append((node, True))
            stack.extend((p, False) for p in parents)
    return ('REVIEW', issues[0]) if issues else ('PASS', 'verified')
