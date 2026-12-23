"""Conservative identity graph. Only the frozen gate issues a new block."""
from cc_al33 import resolve


def bridge(packet, votes):
    uid, namespace, origin, edges = packet
    if namespace == 'canonical':
        return packet
    if (namespace != 'local' or len(votes)!=2 or any(v not in (0,1) for v in votes)
            or any(x not in ('L0','L1') for x in edges.values())):
        return None
    odds = 9 ** (2*sum(votes)-2)
    prob = odds/(1+odds)
    if max(prob,1-prob) < .95:
        return None
    links = {r:('p','q')[int(x[-1]) ^ int(prob>.5)] for r,x in edges.items()}
    return uid,'canonical',origin,links


def decide(status,uid,first,second,votes,independence,step):
    review=('REVIEW',None)
    if step==0:
        return resolve(status,uid,[first,second] if second else [first])
    one=resolve(status,uid,[first])
    changed=one[1] is True
    if not second:
        return review if step>=2 and changed else one
    if step>=3 and independence<.80:
        return review
    b=bridge(second,votes)
    if b is None:
        return review
    # Separate registries may be copies. Keep the reported source IDs distinct.
    result=resolve(status,uid,[first,b])
    if step>=2 and changed and resolve(status,uid,[b])[1] is not True:
        return review
    return result
