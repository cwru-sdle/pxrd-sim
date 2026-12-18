#!/usr/bin/env bash
# Run the full XRDSim evaluation suite (E1-E5) in paper order.
#
#   export GSASII_PATH=/path/to/GSAS-II          # corpus build (5775), needed by E4b, E5, and E4a --tables gsas
#   export XRDSIM_ROOT=/path/to/xrdsim           # repository root containing xrdkg/ and ontology/
#   export RELEASE=/path/to/corpus_mp/release    # corpus release directory
#   bash evaluation/run_all.sh [quick]           # "quick" runs small samples to verify the environment
#
# Each step writes into evaluation/results/<step>/; a failure in one step does not abort the rest.
set -uo pipefail
cd "$(dirname "$0")/.."

: "${XRDSIM_ROOT:?set XRDSIM_ROOT to the xrdsim repository root}"
: "${RELEASE:?set RELEASE to the corpus release directory}"

W=${WORKERS:-$(nproc)}
Q=${1:-full}
if [ "$Q" = quick ]; then
  S_VAL="--sample 50"
  S_CQ=20
  S_MUT=3
  S_INT=3
else
  S_VAL=""
  S_CQ=1000
  S_MUT=30
  S_INT=200
fi

# Use the repository's local MDS-Onto X-ray module if present and not overridden.
if [ -z "${MDS_XRAY:-}" ] && [ -f "$XRDSIM_ROOT/ontology/mds_xray.ttl" ]; then
  export MDS_XRAY="$XRDSIM_ROOT/ontology/mds_xray.ttl"
fi

mkdir -p evaluation/results
run () { echo; echo "=== $1 ($(date))"; shift; "$@" || echo "!!! step failed: $*"; }

run "E1 reasoner (HermiT via ROBOT)"   bash evaluation/e1_ontology/run_reasoner.sh "$XRDSIM_ROOT" "$RELEASE/../samples/kgs"
run "E1 ontology metrics"              python evaluation/e1_ontology/ontology_metrics.py --xrdsim "$XRDSIM_ROOT"
run "E1 OntoCheck"                     python evaluation/e1_ontology/run_ontocheck.py --xrdsim "$XRDSIM_ROOT" ${NETWORK:+--network}
run "E2 competency questions"          python evaluation/e2_cq/run_cq.py --release "$RELEASE" --sample $S_CQ --workers $W
run "E3 validation (all KGs)"          python evaluation/e3_shacl/validate_corpus.py --release "$RELEASE" --xrdsim "$XRDSIM_ROOT" $S_VAL --workers $W --pyshacl-check 5
run "E3 mutation testing"              python evaluation/e3_shacl/mutate.py --release "$RELEASE" --xrdsim "$XRDSIM_ROOT" --sample $S_MUT --workers $W
run "E4 independent reflections"       python evaluation/e4_physics/independent_reflections.py --release "$RELEASE" --xrdsim "$XRDSIM_ROOT" --tables both $S_VAL --workers $W
run "E4 profile closure"               python evaluation/e4_physics/profile_closure.py --release "$RELEASE" --xrdsim "$XRDSIM_ROOT" $S_VAL --workers $W
run "E5 interventions"                 python evaluation/e5_causal/interventions.py --release "$RELEASE" --xrdsim "$XRDSIM_ROOT" --sample $S_INT --with-simulator --workers $W
run "E5 worked examples"               python evaluation/e5_causal/worked_examples.py --release "$RELEASE" --only "${EXAMPLES:-mp-149}"

echo; echo "done: evaluation/results/"
