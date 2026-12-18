#!/usr/bin/env python3
"""E1c: OntoCheck assessment of ontology/xrdsim.ttl (https://github.com/cwru-sdle/OntoCheck).

    pip install "git+https://github.com/cwru-sdle/OntoCheck"
    python evaluation/e1_ontology/run_ontocheck.py --xrdsim /path/to/xrdsim [--network]

Runs three OntoCheck passes on xrdsim.ttl:
  1. agnostic:  structural, naming, label/definition, and MDS design metrics
  2. framework: OOPS! pitfalls, FOOPS! FAIR checks, and OQuaRE metrics
  3. task:      competency-question recall/precision, conceptual and structural fitness
                using the E2 CQs exported to OntoCheck's JSON schema

Pass --network to enable HTTP IRI resolution checks (e.g., FOOPS! accessibility);
otherwise they are skipped with --no-network. Outputs go to results/e1/ontocheck/.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
EVAL = os.path.dirname(HERE)
sys.path.insert(0, EVAL)
sys.path.insert(0, os.path.join(EVAL, "e2_cq"))
from common import NS, OLD_NS, out_dir, xrdsim_root  # noqa: E402
import competency_questions as Q  # noqa: E402


def export_questions(ns, path):
    """Export E2 competency questions into OntoCheck's question JSON format."""
    qs = [
        {
            "qid": 2000000 + i,
            "question": cq["question"],
            "answer": [],
            "function": "none",
            "commonness": None,
            "group": cq["group"],
            "cq_id": cq["id"],
            "sparql_query": Q.PREFIXES.format(ns=ns) + cq["sparql"],
        }
        for i, cq in enumerate(Q.CQS)
    ]
    json.dump(qs, open(path, "w"), indent=1)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xrdsim")
    ap.add_argument("--network", action="store_true", help="run the metrics that resolve IRIs over HTTP")
    ap.add_argument("--out")
    a = ap.parse_args()
    root = xrdsim_root(a.xrdsim)
    ttl = os.path.join(root, "ontology", "xrdsim.ttl")
    text = open(ttl).read()
    ns = NS if f"<{NS}>" in text else OLD_NS
    out = out_dir(os.path.join(a.out, "ontocheck") if a.out else None, os.path.join("e1", "ontocheck"))
    qfile = export_questions(ns, os.path.join(out, "cqs_ontocheck.json"))
    exe = shutil.which("ontocheck") or sys.exit(
        "ontocheck not installed (pip install git+https://github.com/cwru-sdle/OntoCheck)"
    )
    net = [] if a.network else ["--no-network"]
    runs = {
        "agnostic": [
            ttl,
            "--metrics",
            "altLabelCheck",
            "classConnections",
            "leafNodeCheck",
            "semanticConnection",
            "classCapitalCheck",
            "classSpaceCheck",
            "spellCheck",
            "checkLabel",
            "definitionCheck",
            "duplicateLabels",
            "missingDomainRange",
            "isolatedElements",
            "humanLicense",
            "mdsDesignCheck",
        ] + (["externalLinks", "rdfDump", "sparqlEndpoint"] if a.network else []),
        "framework": [
            ttl,
            "--framework-metrics",
            "--questions",
            qfile,
            "--domain-prefixes",
            "xrdsim",
            "--framework-csv",
            os.path.join(out, "framework.csv"),
        ] + net,
        "task": [
            ttl,
            "--questions",
            qfile,
            "--domain-prefixes",
            "xrdsim",
            "--domain-ns-fragments",
            ns.split("//")[1],
            "--conceptual-fitness",
            "--structural-fitness",
        ] + net,
    }
    summary = {}
    for name, args in runs.items():
        log, csv = os.path.join(out, f"{name}.log"), os.path.join(out, f"{name}.csv")
        cmd = [exe] + args + ["--log-file", log, "--csv-file", csv]
        r = subprocess.run(cmd, capture_output=True, text=True)
        open(os.path.join(out, f"{name}.stdout.txt"), "w").write(r.stdout + "\n" + r.stderr)
        summary[name] = {
            "exit": r.returncode,
            "cmd": " ".join(cmd[1:]),
            "tail": (r.stdout + r.stderr).strip().splitlines()[-15:],
        }
        print(f"== {name}: exit {r.returncode}\n" + "\n".join(summary[name]["tail"]))
    json.dump(summary, open(os.path.join(out, "summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
