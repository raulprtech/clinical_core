"""Independent manifest checks. No authentication or clinical approval."""
from collections import defaultdict
if __package__:
    from .cc_al19 import identities, normalize, timepoint
else:
    from cc_al19 import identities, normalize, timepoint

FIELDS={'persona':'patient_id','id_paciente':'patient_id','prediccion':'prediction',
        'disponible':'available','inicio':'start','fin':'end','salida':'exit',
        'modalidad':'modality','particion':'split','img_id':'image_uid',
        'isic_id':'image_uid','paciente':'patient_id','uid_estudio':'study_uid',
        'participant_id':'patient_id','observacion_hasta':'observed_until'}
MODES={'imagen':'image','texto':'text','tabla':'table'}


def canonical(row):
    out={}
    for key,value in row.items():
        k=normalize(key)
        k=FIELDS.get(k,k)
        if k in out and out[k]!=value:
            raise ValueError('ambiguous fields')
        out[k]=value
    return out


def identity_check(rows):
    try:
        return identities([canonical(row) for row in rows])
    except (TypeError,AttributeError,ValueError):
        return 'REVIEW'


def check_windows(rows, expected, survival=True):
    """One landmark per subject. start=entry, end=horizon, exit=event or censoring."""
    observed=defaultdict(set)
    landmarks={}
    missing=False
    if not rows or not expected:
        return 'REVIEW'
    for item in rows:
        try:
            r=canonical(item)
            t=timepoint(r['prediction'])
            for field in (['available','observed_until','exit','start','end'] if survival else ['available']):
                try:
                    value=timepoint(r[field])
                except (KeyError,TypeError,ValueError,OverflowError,AttributeError):
                    missing=True
                    continue
                if ((field in ('available','observed_until') and value>t)
                        or (field=='exit' and value<=t)):
                    return 'BLOCK'
                if (field=='start' and value>t) or (field=='end' and value<=t):
                    missing=True
            pid=str(r['patient_id']).strip()
            mode=normalize(r['modality'])
            mode=MODES.get(mode,mode)
            if pid.lower() in ('','unknown','none','na','nan','null') or mode in observed[pid]:
                missing=True
            if landmarks.setdefault(pid,t)!=t:
                missing=True
            observed[pid].add(mode)
        except (ValueError,TypeError,KeyError,AttributeError,OverflowError):
            missing=True
    if missing or not observed or any(s!=set(expected) for s in observed.values()):
        return 'REVIEW'
    return 'CHECKS_PASSED'
