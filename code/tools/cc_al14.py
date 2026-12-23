"""Local, aggregate-only leakage checks for one-row KIRC protocols."""
import argparse
import json
from datetime import datetime
from pathlib import Path

if __package__:
    from .cc_al13 import pid, records, verify_run
else:
    from cc_al13 import pid, records, verify_run

MODES = {"vision": {"vision"}, "fusion": {"vision", "text", "tabular"}}


def instant(value):
    stamp = datetime.fromisoformat(value)
    if stamp.utcoffset() is None:
        raise ValueError("timezone required")
    return stamp


def evidence(ids, kind, manifest=None):
    """Each available_at is the latest availability over the modality's inputs."""
    manifest = {} if manifest is None else manifest
    if not isinstance(manifest, dict):
        raise ValueError("invalid evidence")
    cases = [pid(x) for x in ids]
    if not cases or len(set(cases)) != len(cases):
        raise ValueError("empty cohort or duplicate participant")
    cohort = set(cases)
    parent = {}

    def root(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for edge in manifest.get("links", []):
        if not isinstance(edge, list) or len(edge) != 2 or not all(
                isinstance(s, str) and s.strip() for s in edge):
            raise ValueError("invalid identity link")
        a, b = map(pid, edge)
        parent[root(a)] = root(b)
    duplicate = len(cases) - len({root(x) for x in cases})
    expected = {(p, m) for p in cohort for m in MODES[kind]}
    seen, cutoffs = set(), {}
    late = invalid = 0
    for row in manifest.get("times", []):
        try:
            person = pid(row["case_id"])
            key = person, row["modality"]
            if key not in expected or key in seen:
                raise ValueError("unknown or repeated modality")
            cutoff = instant(row["prediction_at"])
            available = instant(row["available_at"])
            if cutoffs.setdefault(person, cutoff) != cutoff:
                raise ValueError("inconsistent prediction time")
            seen.add(key)
            late += int(available > cutoff)
        except (KeyError, TypeError, ValueError, AttributeError, OverflowError):
            invalid += 1
    complete = (manifest.get("identity_complete") is True
                and manifest.get("features_complete") is True
                and seen == expected and not invalid)
    status = "BLOCK" if duplicate or late else "PASS" if complete else "REVIEW"
    return dict(status=status, people=len(cases), duplicate_people=duplicate,
                expected=len(expected), observed=len(seen), late=late, invalid=invalid)


def preflight(ids, kind, path):
    result = evidence(ids, kind, json.loads(Path(path).read_text(encoding="utf8")))
    if result["status"] != "PASS":
        raise ValueError("CC-AL-14 " + json.dumps(result))
    return result


def replay(folder, kind, manifest=None):
    cohort, splits, _, _ = records(folder)
    seeds = [42, 123, 456, 789, 1024]
    checks = verify_run(folder, kind, seeds)
    result = evidence([r["case_id"] for r in cohort], kind, manifest)
    result.update(assignments=len(splits), predictions=checks["predictions"],
                  scores=sum(r["scores"] for r in checks["seeds"]))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("kind", choices=MODES)
    parser.add_argument("--manifest", type=Path)
    args = parser.parse_args()
    data = json.loads(args.manifest.read_text()) if args.manifest else None
    result = replay(args.folder, args.kind, data)
    print(json.dumps(result, indent=2))
    raise SystemExit({"PASS": 0, "REVIEW": 2, "BLOCK": 3}[result["status"]])
