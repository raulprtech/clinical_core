"""Merge row-to-holder edges scoped to one audit, preserving source lineage."""
from cc_al32 import audit


def resolve(status, uid, packets):
    edges = {}
    by_origin = {}
    for version, namespace, origin, links in packets:
        if (version != uid or namespace != 'canonical' or not origin
                or not isinstance(links,dict) or not set(links) <= {'x','y'}):
            return 'REVIEW', None
        if origin in by_origin and by_origin[origin] != links:
            return 'REVIEW', None
        by_origin[origin] = links
        for row,holder in links.items():
            if row in edges and edges[row][0] != holder:
                return 'REVIEW', None
            edges.setdefault(row,(holder,set()))[1].add(origin)
    receipt = dict(version=uid,holders={r:v[0] for r,v in edges.items()})
    return audit(status,uid,['x'],['y'],receipt)
