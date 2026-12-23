"""Group-disjoint partition check and bounded review intake."""
from collections import deque


def group_audit(train,test):
    if not train or not test or any(not x or not str(x).strip() for rows in (train,test) for x in rows):
        raise ValueError('missing group or empty partition')
    shared=set(train).intersection(test)
    return len(shared),sum(x in shared for x in test)


class Queue:
    def __init__(self,limit):
        if type(limit) is not int or limit<1:
            raise ValueError('bad capacity')
        self.limit=limit
        self.waiting=deque()

    def intake(self,items):
        self.waiting.extend(items)
        # Transfer to a reviewer, never issue permission.
        return [self.waiting.popleft() for _ in range(min(self.limit,len(self.waiting)))]
