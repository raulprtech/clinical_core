"""CC-AL-24: cross-check the frozen auditor against pre-transform provenance."""
from collections import Counter, defaultdict
from cc_al23 import audit23


def audit24(evidence, witness):
    old, reason = audit23(**evidence)
    if old == 'BLOCK':
        return old, reason
    if not witness or not witness.get('source'):
        return 'REVIEW', 'no_source'
    src = witness['source']
    split = {k: set(src.get(k, [])) for k in ('train','test')}
    a,b = split['train'],split['test']
    if not a or not b:
        return 'REVIEW', 'invalid_source'
    patients = src.get('patients') or {}
    if a & b:
        return 'BLOCK', 'shared_source_row'
    if ({patients.get(i) for i in a} & {patients.get(i) for i in b}) - {None,''}:
        return 'BLOCK', 'source_patient'
    issues = []
    if any(not patients.get(i) or patients[i] != (evidence['registry'] or {}).get(i)
           for i in a | b):
        issues.append('registry_conflict')
    if any(set(evidence['m'][k]) != split[k] for k in split):
        issues.append('split_conflict')
    # A matching fingerprint is usable only when it identifies one unique source.
    names = defaultdict(set)
    roots = src.get('rows', {})
    if set(roots) != a | b:
        return 'REVIEW', 'source_coverage'
    ancestors = {}
    for name, digest in roots.items():
        if not digest:
            return 'REVIEW', 'unbound_source'
        names[digest].add(name)
        ancestors[name] = {name}
    if witness.get('mixes') is None:
        return 'REVIEW', 'no_graph'
    graph = {}
    for item in witness['mixes']:
        name, parents, digest = item
        if (name in ancestors or len(parents)!=2 or not digest
                or any(p not in ancestors for p in parents)):
            return 'REVIEW', 'invalid_lineage'
        names[digest].add(name)
        ancestors[name] = set().union(*(ancestors[p] for p in parents))
        graph[name] = [len(parents),parents]
    if graph != evidence['graph']:
        issues.append('graph_conflict')
    boundary = witness.get('boundary')
    if not boundary:
        return 'REVIEW', 'no_boundary'
    used = []
    for reported,digest in boundary:
        if len(names[digest])!=1:
            issues.append('ambiguous_content')
            continue
        node = next(iter(names[digest]))
        if ancestors[node] & b:
            return 'BLOCK', 'source_row' if node in b else 'source_parent'
        if node != reported:
            issues.append('renamed_input')
        used.append(node)
    if Counter(used) != Counter(evidence['m']['fit']):
        issues.append('event_conflict')
    if old == 'REVIEW':
        return old, reason
    return ('REVIEW',issues[0]) if issues else ('PASS','corroborated')
