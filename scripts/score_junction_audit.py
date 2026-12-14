"""Score the blind audit of the junction labels (protocol: docs/EXPERIMENT_LOG.md, "Junction oracle and label audit").

Inputs: the pool key and the stratum populations written by ``scripts/make_junction_pool.py`` (copied to
``annotations/`` with the answers once labelling is done), and the annotator's exported answers.
"not_vehicle_signal" counts as N (it does not govern the ego approach); "unclear" is left out of every rate.

Output (``results/junction_audit.json``):
- per stratum: sampled, answered, unclear, share of labels the annotator confirms, Wilson 95% CI;
- per dataset (DTLD test, A val, B val): stratum-weighted precision of the J and N labels and recall of J
  (``dtsu.junction.audit_estimates``);
- R against the annotator on the same lights: per stratum, share of R's junction calls the annotator confirms
  (lights R detects), next to the label's share, and stratum-weighted per dataset;
- ``R_unlabelled_J``: share of R's junction detections without a label that the annotator calls J;
- self-agreement on the repeated items (agreement and Cohen's kappa).

    python scripts/score_junction_audit.py
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dtsu.jsonio import read_json  # noqa: E402
from dtsu.junction import audit_estimates, self_agreement, stratum_rates, wilson  # noqa: E402

DATASETS = {"DTLD_test": ("DTLD_J_route", "DTLD_J_size", "DTLD_N", "DTLD_N_noroute"), "A_val": ("A_J", "A_N"),
            "B_val": ("B_J", "B_N")}
AS_N = {"not_vehicle_signal": "N"}


def r_rates(items, answers):
    """Per stratum: lights R detects with a J / N answer, and how many of R's calls the annotator confirms."""
    out = {}
    for it in items:
        if it.get("qc_of") or it["stratum"] == "R_unlabelled_J":
            continue
        s = out.setdefault(it["stratum"], {"detected": 0, "agree": 0})
        a = answers.get(it["id"])
        if a in ("J", "N") and it["r_call"] in ("J", "N"):
            s["detected"] += 1
            s["agree"] += int(a == it["r_call"])
    for s in out.values():
        s["rate"] = s["agree"] / s["detected"] if s["detected"] else None
        s["ci95"] = wilson(s["agree"], s["detected"])
    return out


def weighted(rates, population, strata):
    """Stratum-weighted mean of the rates (strata without a rate left out), or None."""
    use = [s for s in strata if rates.get(s, {}).get("rate") is not None]
    if not use:
        return None
    return sum(population[s] * rates[s]["rate"] for s in use) / sum(population[s] for s in use)


def score(items, population, raw_answers):
    answers = {k: AS_N.get(v, v) for k, v in raw_answers.items()}
    strata = stratum_rates(items, answers)
    r = r_rates(items, answers)
    out = {"answered": sum(it["id"] in answers for it in items), "items": len(items), "strata": strata,
           "not_vehicle_signal": {s: sum(raw_answers.get(it["id"]) == "not_vehicle_signal" for it in items
                                         if it["stratum"] == s and not it.get("qc_of")) for s in strata},
           "datasets": {}, "R_vs_annotator": r, "self_agreement": self_agreement(items, raw_answers)}
    for name, ss in DATASETS.items():
        sub = {s: strata[s] for s in ss if s in strata and strata[s]["answered"] > strata[s]["unclear"]}
        if not sub:
            continue
        out["datasets"][name] = {**audit_estimates(sub, population),
                                 "label_accuracy_weighted": weighted(strata, population, ss),
                                 "R_accuracy_weighted": weighted(r, population, ss)}
    u = strata.get("R_unlabelled_J")
    if u:
        n = u["answered"] - u["unclear"]
        j = n - u["confirmed"]  # the stratum's "label" is N: a confirmation means the annotator said N
        out["R_unlabelled_J"] = {"answered": n, "annotator_J": j, "share_J": j / n if n else None, "ci95": wilson(j, n)}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--key", default="annotations/junction_audit_v1_key.jsonl")
    ap.add_argument("--population", default="annotations/junction_audit_v1_population.json")
    ap.add_argument("--answers", default="annotations/junction_audit_v1.json")
    ap.add_argument("--out", default="results/junction_audit.json")
    args = ap.parse_args()
    items = [json.loads(line) for line in open(args.key)]
    population = read_json(args.population)
    answers = read_json(args.answers)["answers"]
    out = {"key": args.key, "answers": args.answers, **score(items, population, answers)}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    for s, v in out["strata"].items():
        rr = out["R_vs_annotator"].get(s, {})
        print(f"{s:16s} label confirmed {v['confirmed']}/{v['answered'] - v['unclear']} (unclear {v['unclear']})"
              + (f"  R confirmed {rr['agree']}/{rr['detected']}" if rr.get("detected") else ""))
    for d, v in out["datasets"].items():
        print(d, {k: v[k] for k in v if k not in ("labelled_J", "labelled_N")})
    print("self agreement", out["self_agreement"])
    print("wrote", args.out)


if __name__ == "__main__":
    main()
