"""Replay ID linkage from local split files. No identifiers in outputs."""
from collections import Counter
from pathlib import Path
import csv,json,hashlib,sys
from cc_al19_checks import identity_check,check_windows

def replay(root):
    summary={}
    for key in ['pad','isic','history0','history1']:
        f=root/(key+'.csv')
        with f.open(encoding='utf-8-sig') as stream:
            rows=list(csv.DictReader(stream))
        out=dict(sha256=hashlib.sha256(f.read_bytes()).hexdigest(),rows=len(rows))
        if key in ('pad','isic'):
            active=[r for r in rows if r['split']!='excluded']
            out.update(active=len(active),status=identity_check(active))
        else:
            n=Counter()
            for seed in sorted({r['seed'] for r in rows}):
                group=[r for r in rows if r['seed']==seed]
                items=[dict(patient_id=r['case_id'],split=r['partition']) for r in group]
                n[identity_check(items)]+=1
                # No availability/landmark fields in historical splits.
                n['time_'+check_windows(group,['image'])]+=1
                for field in ('study_uid','image_uid','sha256'):
                    a=next(r for r in items if r['split']=='train')
                    b=next(r for r in items if r['split']=='heldout')
                    extra=[dict(a,**{field:'shared'}),dict(b,**{field:'shared'})]
                    n['injected_'+identity_check(items+extra)]+=1
            out.update(checks=dict(n))
        summary[key]=out
    return summary

if __name__=='__main__':
    print(json.dumps(replay(Path(sys.argv[1])),indent=2))
