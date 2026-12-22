"""Audit original samples using a second, versioned registration source."""
from collections import Counter
from cc_al24 import audit24
from cc_al23 import audit23


def audit25(evidence, witness, directory, links, stream, version):
    """links maps local root IDs to acquisition IDs. stream is ordered like fit.
    Each externally issued acquisition ID binds exactly one original sample.
    The caller is responsible for authenticating both channels.
    """
    old, reason = audit24(evidence, witness)
    if old == 'BLOCK' and reason not in ('shared_patient', 'source_patient'):
        return old, reason
    if not directory or not version or directory.get('version') != version:
        return 'REVIEW', 'unavailable_directory'
    records = directory.get('entries') or {}
    src = (witness or {}).get('source') or {}
    m = evidence['m']
    a,b = set(m['train']),set(m['test'])
    if not a or not b or a & b or not links or set(links)!=a|b:
        return 'REVIEW', 'missing_links'
    if len(set(links.values()))!=len(links):
        return 'REVIEW', 'nonunique_link'
    groups = {'train':set(),'test':set()}
    conflict = False
    for row, token in links.items():
        record = records.get(token)
        if not record or not record.get('person') or record.get('role') not in groups:
            return 'REVIEW', 'incomplete_directory'
        role = 'train' if row in a else 'test'
        if role != record['role'] or record.get('local')!=row:
            return 'REVIEW', 'binding_conflict'
        groups[role].add(record['person'])
        if not record.get('digest') or record['digest']!=src.get('rows',{}).get(row):
            conflict = True
    if groups['train'] & groups['test']:
        return 'BLOCK', 'external_patient'
    boundary = witness.get('boundary') or []
    if not stream or len(stream)!=len(boundary):
        return 'REVIEW','incomplete_stream'
    for token,(reported,value) in zip(stream,boundary):
        item = records.get(token)
        if not item or not item.get('digest') or value!=item['digest']:
            conflict = True
        elif item.get('role')=='test' and token in links.values():
            return 'BLOCK','external_test_row'
        elif token!=links.get(reported) or item.get('role')!='train':
            conflict = True
    if old=='BLOCK' or conflict:
        return 'REVIEW','source_disagreement'
    if old=='PASS':
        return old,reason
    if reason!='ambiguous_content' or witness.get('mixes')!=[] or evidence['graph']!={}:
        return old,reason
    # Recheck all conditions masked by the first reported issue.
    if audit23(**evidence)[0]!='PASS' or Counter(stream)!=Counter(links.get(x) for x in m['fit']):
        return 'REVIEW','uncorroborated_tie'
    return 'PASS','distinct_accessions'
