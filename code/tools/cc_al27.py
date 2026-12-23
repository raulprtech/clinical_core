"""Deterministic authorization, independent from the evidence selector."""
from cc_al25 import audit25
from cc_al26 import compare,pairs,crossing


def required(reason,info):
    if reason in ('unavailable_directory','incomplete_directory'):
        return 'REFRESH_DIRECTORY'
    if reason in ('nonunique_link','missing_links'):
        return 'FETCH_LINKS'
    if info and info['abc']:
        return 'FETCH_ISSUANCE'
    return None


def authorize(x,c,request,receipt):
    base,info=compare(x,c)
    reason=audit25(**x)[1]
    need=required(reason,info)
    if need is None:
        return base['third'],'unchanged'
    if request!=need or not receipt:
        return 'REVIEW','insufficient'
    if receipt.get('version')!=x['version'] or receipt.get('kind')!=need:
        return 'REVIEW','bad_receipt'
    data=receipt.get('payload')
    if not isinstance(data,dict) or not data:
        return 'REVIEW','empty'
    if need in ('FETCH_LINKS','REFRESH_DIRECTORY'):
        corrected=dict(x,**{('links' if need=='FETCH_LINKS' else 'directory'):data})
        d,signal=compare(corrected,c)
        if signal and signal['abc']:
            return 'REVIEW','unresolved_after_repair'
        return d['third'],'rechecked'
    tokens=x['links']
    if set(data)!=set(tokens.values()) or not all(isinstance(i,str) and i for i in data.values()):
        return 'REVIEW','incomplete_issuance'
    if c is not None and (c.get('version')!=x['version'] or c.get('holders')!=data):
        return 'REVIEW','issuance_mismatch'
    m=x['evidence']['m']
    holders={r:data[t] for r,t in tokens.items()}
    shared=crossing(pairs(holders,m['train']+m['test']),m['train'])
    return ('BLOCK' if shared else 'PASS'),'verified_issuance'
