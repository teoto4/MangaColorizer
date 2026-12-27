"""Paired panel scores, clustered by page and work. No dependencies or image access."""
import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path


def decode(raw):
    """Reject ambiguous JSON records before scoring or sealing."""
    def pairs(items):
        data = dict(items)
        if len(data) != len(items):
            raise ValueError("Duplicate JSON property")
        return data

    def reject_constant(_):
        raise ValueError("Non-finite number in JSON")

    return json.loads(raw.decode("utf-8-sig"), object_pairs_hook=pairs, parse_constant=reject_constant)


def validate(rows, plan=None):
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected a non-empty list of panel scores")

    def index(records):
        result = {}
        for r in records:
            if not isinstance(r, dict) or any(
                type(r.get(k)) is not str or not r[k].strip() or r[k] != r[k].strip()
                for k in ("key", "series", "page")
            ):
                raise ValueError("Require non-empty string key, series, page")
            if r["key"] in result:
                raise ValueError("Duplicate key: " + r["key"])
            result[r["key"]] = (r["series"], r["page"])
        return result

    keys = index(rows)
    if plan is not None and (not isinstance(plan, list) or keys != index(plan)):
        raise ValueError("Panel key, page or series does not match the complete plan")
    pages = {}
    for r in rows:
        if pages.setdefault(r["page"], r["series"]) != r["series"]:
            raise ValueError("A page occurs in different series")
        for k in ("precise", "candidate"):
            if type(r.get(k)) is not int or not 0 <= r[k] <= 6:
                raise ValueError("Expected integer 0..6 for " + k)
    return set(keys)


def tally(rows):
    diffs = [r["candidate"] - r["precise"] for r in rows]
    w, t, l = sum(d > 0 for d in diffs), diffs.count(0), sum(d < 0 for d in diffs)
    return dict(n=len(diffs), wins=w, ties=t, losses=l, score_delta=sum(diffs),
                net=w-l, net_per_panel=(w-l)/len(diffs),
                win_given_decision=w/(w+l) if w+l else None)


def flip(blocks):
    """Exact conditional tails of total net, independently reversing entire blocks."""
    values = [b["net"] for b in blocks if b["net"]]
    dist = Counter({0: 1})
    for v in values:
        step = Counter()
        for d, m in dist.items():
            step[d+v] += m
            step[d-v] += m
        dist = step
    obs, count = sum(values), dist.total()
    return dict(blocks=len(blocks), informative=len(values), orientations=count,
                min_one_sided=1/count,
                p_win=sum(m for d, m in dist.items() if d >= obs)/count,
                p_two_sided=sum(m for d, m in dist.items() if abs(d) >= abs(obs))/count)


def page_bootstrap(strata):
    """Enumerate all ordered draws of pages, keeping each series' page count."""
    dist = Counter({(0, 0, 0): 1})
    for pages in strata:
        freq = Counter((b["wins"], b["ties"], b["losses"]) for b in pages)
        for _ in pages:
            step = Counter()
            for (w, t, l), m in dist.items():
                for (a, b, c), f in freq.items():
                    step[w+a, t+b, l+c] += m*f
            dist = step

    def central(project):
        counts = Counter()
        for triple, m in dist.items():
            value = project(*triple)
            if value is not None:
                counts[value] += m
        if not counts:
            return None

        def quantile(p):
            cumulative = 0
            for value, n in sorted(counts.items()):
                cumulative += n
                if 40*cumulative >= p*counts.total():
                    return value
        return [quantile(1), quantile(39)]

    undefined = sum(m for (w, t, l), m in dist.items() if w+l == 0)
    return dict(draws=dist.total(), no_decision_draws=undefined,
                no_decision_fraction=undefined/dist.total(),
                wins=central(lambda w, t, l: w), ties=central(lambda w, t, l: t),
                losses=central(lambda w, t, l: l),
                win_given_decision=central(lambda w, t, l: w/(w+l) if w+l else None),
                net_per_panel=central(lambda w, t, l: (w-l)/(w+t+l)))


def summary(rows):
    if not rows:
        return None
    grouped = defaultdict(lambda: defaultdict(list))
    for r in rows:
        grouped[r["series"]][r["page"]].append(r)
    series = {}
    for name, pages in sorted(grouped.items()):
        group = tally([r for part in pages.values() for r in part])
        group["pages"] = {p: tally(part) for p, part in sorted(pages.items())}
        series[name] = group
    strata = [list(s["pages"].values()) for s in series.values()]
    all_rows = tally(rows)
    w, l = all_rows["wins"], all_rows["losses"]
    return dict(overall=all_rows, series=series,
                score_rule_only=all(s["net"] > 0 for s in series.values()) and 5*w >= 3*(w+l),
                flip_series=flip(list(series.values())),
                flip_pages_if_independent=flip([p for pages in strata for p in pages]),
                page_bootstrap_within_series_p025_p975=page_bootstrap(strata))


def analyze(rows, *, plan=None, seen=None, return_to_precise=None):
    keys = validate(rows, plan)
    if seen is not None and (not isinstance(seen, list) or set(seen) - {r["series"] for r in rows}):
        raise ValueError("Unknown previously used series")

    def report(items):
        data = {"all": summary(items)}
        if seen is not None:
            data["unseen_only"] = summary([r for r in items if r["series"] not in seen])
        return data

    result = dict(plan_checked=plan is not None, previously_used=sorted(seen) if seen is not None else None,
                  as_scored=report(rows))
    if return_to_precise is not None:
        if not isinstance(return_to_precise, list) or not all(type(k) is str for k in return_to_precise):
            raise ValueError("Expected a list of panel keys for the fixed policy")
        back = set(return_to_precise)
        if back - keys or len(back) != len(return_to_precise):
            raise ValueError("Unknown or duplicate panel for the fixed policy")
        actual = [dict(r, candidate=r["precise"]) if r["key"] in back else r for r in rows]
        result.update(return_to_precise_keys=sorted(back), fixed_policy=report(actual))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("rows", type=Path)
    p.add_argument("--plan", type=Path, help="Frozen plan list or object with plan")
    p.add_argument("--seen", action="append", help="Previously used series, repeat as needed")
    p.add_argument("--return-to-precise", type=Path, help="Predeclared JSON list of keys")
    args = p.parse_args()
    digests = {}

    def read(label, path):
        if path is not None:
            raw = path.read_bytes()
            digests[label] = hashlib.sha256(raw).hexdigest()
            return decode(raw)

    plan = read("plan", args.plan)
    if isinstance(plan, dict):
        plan = plan.get("plan")
    if args.plan and not isinstance(plan, list):
        p.error("Expected a list of plan entries")
    policy = read("return_to_precise", args.return_to_precise)
    if args.return_to_precise and not isinstance(policy, list):
        p.error("Expected a list of panel keys")
    result = analyze(read("rows", args.rows), plan=plan, seen=args.seen, return_to_precise=policy)
    result["sha256"] = digests
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
