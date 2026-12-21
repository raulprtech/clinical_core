"""Aggregate audit of published partition files. Do not log row identifiers."""
import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

MISSING = {"", "na", "n/a", "null", "none", "nan"}


def audit(path, image_key):
    path = Path(path)
    groups = {key: defaultdict(set) for key in
              ("patient", "lesion", "patient_lesion", "image")}
    owners = defaultdict(set)
    roles = {"train", "val", "test"}
    counts = {k: 0 for k in sorted(roles)}
    omitted = unknown = both = 0
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            role = row["split"].strip()
            if role == "excluded":
                omitted += 1
                continue
            if role not in roles:
                raise ValueError("unknown partition")
            counts[role] += 1
            p, l, img = (row[key].strip() for key in ("patient_id","lesion_id",image_key))
            if img.lower() in MISSING:
                raise ValueError("missing image ID")
            groups["image"][img].add(role)
            has_person = p.lower() not in MISSING
            has_lesion = l.lower() not in MISSING
            if has_person:
                groups["patient"][p].add(role)
            else:
                unknown += 1
            if has_lesion:
                groups["lesion"][l].add(role)
            if has_person and has_lesion:
                groups["patient_lesion"][p, l].add(role)
                owners[l].add(p)
            if not (has_person or has_lesion):
                both += 1
    if not all(counts.values()):
        raise ValueError("empty partition")
    overlap = {key: sum(len(v)>1 for v in data.values()) for key,data in groups.items()}
    # Raw lesion IDs need a dataset-specific namespace.
    status = ("BLOCK" if overlap["patient"] or overlap["image"] else
              "REVIEW" if unknown or overlap["lesion"] else "NO_OBSERVED_CROSSING")
    return dict(status=status, counts=counts, excluded=omitted,
                unknown_patient=unknown, neither=both,
                unique={k:len(v) for k,v in groups.items()}, overlaps=overlap,
                lesions_multiple_owners=sum(len(v)>1 for v in owners.values()),
                sha256=hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
    print(json.dumps(audit(sys.argv[1],sys.argv[2]),indent=2))
