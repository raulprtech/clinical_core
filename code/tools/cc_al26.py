"""Identity arbitration for the original-row contract of CC-AL-25."""
from itertools import combinations
from collections import Counter
from cc_al25 import audit25


def pairs(table, rows):
    return {(a,b) for a,b in combinations(rows,2) if table[a]==table[b]}


def crossing(edges, train):
    return any((a in train)!=(b in train) for a,b in edges)


def compare(x, credential):
    baseline,reason=audit25(**x)
    result=dict(priority=baseline, consensus=baseline, review=baseline, third=baseline)
    # Do not delegate missing integrity evidence or physical test-row detections.
    if reason not in ('external_patient','source_disagreement','corroborated','distinct_accessions'):
        return result,None
    m=x['evidence']['m']
    train=m['train']
    rows=train+m['test']
    links=x['links']
    entries=x['directory']['entries']
    observed=x['witness']['boundary']
    stream=x['stream']
    valid=(not x['witness']['mixes'] and len(stream)==len(observed)
           and Counter(stream)==Counter(links.get(i) for i in m['fit'])
           and m['log_complete'] is True and len(stream)==m['expected_fit_count']
           and all(row in train and links.get(row)==t and entries[t]['digest']==d
                   for t,(row,d) in zip(stream,observed)))
    a=x['evidence']['registry']
    b={i:entries[links[i]]['person'] for i in rows}
    if not valid or not a or not all(a.get(i) for i in rows):
        for k in ('consensus','review','third'):
            result[k]='REVIEW'
        return result,None
    c=None
    if credential and credential.get('version')==x['version']:
        candidate={i:credential.get('holders',{}).get(links[i]) for i in rows}
        if all(candidate.values()):
            c=candidate
    p,q=pairs(a,rows),pairs(b,rows)
    sa,sb=crossing(p,train),crossing(q,train)
    sc=crossing(pairs(c,rows),train) if c else None
    choice='BLOCK' if sa else 'PASS'
    result['consensus']=choice if p==q else 'REVIEW'
    result['review']=choice if sa==sb else 'REVIEW'
    if sa!=sb:
        result['third']='REVIEW' if sc is None else ('BLOCK' if sc else 'PASS')
    elif sc is not None and sc!=sa:
        result['third']='REVIEW'
    else:
        result['third']=choice
    return result,dict(A=a,B=b,C=c,ab=sa!=sb,abc=sa!=sb or (sc is not None and sc!=sa))
