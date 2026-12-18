#!/usr/bin/env bash
# E1a: OWL 2 DL reasoning over the XRDSim TBox, upper-ontology imports, type signatures, and sample KGs.
#
#   bash evaluation/e1_ontology/run_reasoner.sh /path/to/xrdsim [/path/to/samples/kgs] [--abox-only]
#
# TBox runs invoke `robot reason` with HermiT (full consistency + class classification to detect
# unsatisfiable classes). The signature proof and individual KG ABox runs use ConsistencyCheck.java
# (HermiT isConsistent() only), because the TBox runs already classify every class and an ABox adds
# no new classes. Pass --abox-only to skip TBox runs and append ABox results to summary.jsonl.
#
# Prerequisites: Java 11+ (with javac), curl, git, python3 + rdflib.
# External imports (ROBOT, BFO 2020, CCO, and MDS-Onto X-ray module if not bundled in $XRDSIM/ontology/)
# are cached in evaluation/e1_ontology/imports/ and checksummed in versions.sha256.
#
# Outputs in evaluation/results/e1/:
#   tbox_<module>.txt     HermiT log per module combination or ABox run
#   robot_report.tsv      ROBOT quality report on xrdsim.ttl
#   metrics.tsv           ROBOT extended ontology metrics
#   summary.json          per-run consistency, unsatisfiable count, and wall time
set -euo pipefail

XRDSIM=${1:?usage: run_reasoner.sh /path/to/xrdsim [kgs_dir] [--abox-only]}
KGS=${2:-}
ABOX_ONLY=0
for a in "$@"; do [ "$a" = "--abox-only" ] && ABOX_ONLY=1; done
[ "$KGS" = "--abox-only" ] && KGS=""

HERE=$(cd "$(dirname "$0")" && pwd)
OUT=$(cd "$HERE/.." && pwd)/results/e1
IMP=$HERE/imports
mkdir -p "$OUT" "$IMP"
ROBOT_VERSION=${ROBOT_VERSION:-1.9.8}

# ------------------------------------------------------------------ cached external imports
[ -f "$IMP/robot.jar" ] || curl -sSL -o "$IMP/robot.jar" \
  "https://github.com/ontodev/robot/releases/download/v$ROBOT_VERSION/robot.jar"
if [ ! -f "$IMP/bfo-core.owl" ]; then
  git clone -q --depth 1 https://github.com/BFO-ontology/BFO-2020 "$IMP/bfo2020"
  cp "$IMP/bfo2020/21838-2/owl/bfo-core.owl" "$IMP/bfo-core.owl"
fi
[ -f "$IMP/cco.ttl" ] || curl -sSL -o "$IMP/cco.ttl" \
  "https://raw.githubusercontent.com/CommonCoreOntology/CommonCoreOntologies/develop/src/cco-merged/CommonCoreOntologiesMerged.ttl"

# MDS-Onto X-ray module: prefer explicit $MDS_XRAY, then $XRDSIM/ontology/mds_xray.ttl, then cached $IMP/mds_xray.ttl
if [ -z "${MDS_XRAY:-}" ]; then
  if [ -f "$XRDSIM/ontology/mds_xray.ttl" ]; then
    MDS_XRAY="$XRDSIM/ontology/mds_xray.ttl"
  else
    MDS_XRAY="$IMP/mds_xray.ttl"
  fi
fi
[ -f "$MDS_XRAY" ] || curl -sSL -o "$MDS_XRAY" "${MDS_XRAY_URL:-https://cwrusdle.bitbucket.io/files/MDS_Onto/XRay.ttl}" || true
( cd "$IMP" && sha256sum robot.jar bfo-core.owl cco.ttl $(basename "$MDS_XRAY") 2>/dev/null > versions.sha256 ) || true

# Local XML catalog so ROBOT and ConsistencyCheck resolve owl:imports offline
ONT_DIR=$(cd "$XRDSIM/ontology" && pwd)
cat > "$IMP/catalog-v001.xml" <<EOF
<?xml version="1.0" encoding="UTF-8" standalone="no"?>
<catalog prefer="public" xmlns="urn:oasis:names:tc:entity:xmlns:xml:catalog">
  <uri name="http://purl.obolibrary.org/obo/bfo.owl" uri="$IMP/bfo-core.owl"/>
  <uri name="http://purl.obolibrary.org/obo/bfo/2020/bfo-core.owl" uri="$IMP/bfo-core.owl"/>
  <uri name="https://www.commoncoreontologies.org/CommonCoreOntologiesMerged" uri="$IMP/cco.ttl"/>
  <uri name="https://w3id.org/mds/sim/pxrd/" uri="$ONT_DIR/xrdsim.ttl"/>
</catalog>
EOF

ROBOT="java -Xmx${ROBOT_HEAP:-16g} -jar $IMP/robot.jar --catalog $IMP/catalog-v001.xml"
ONT=$XRDSIM/ontology
SUMMARY=$OUT/summary.jsonl
[ "$ABOX_ONLY" = 1 ] || : > "$SUMMARY"

# Compile the consistency-only HermiT runner against ROBOT's bundled OWL API + HermiT
if [ ! -f "$IMP/ConsistencyCheck.class" ] || [ "$HERE/ConsistencyCheck.java" -nt "$IMP/ConsistencyCheck.class" ]; then
  javac -cp "$IMP/robot.jar" -d "$IMP" "$HERE/ConsistencyCheck.java"
fi

consistent () {
  local name=$1; shift
  local t0=$(date +%s)
  set +e
  java -Xmx${ROBOT_HEAP:-16g} -cp "$IMP/robot.jar:$IMP" ConsistencyCheck "$IMP/catalog-v001.xml" "$@" \
    > "$OUT/tbox_$name.txt" 2>&1
  local rc=$?
  set -e
  local t1=$(date +%s)
  local consistent=unknown
  grep -q "^CONSISTENT" "$OUT/tbox_$name.txt" && consistent=true
  grep -q "^INCONSISTENT" "$OUT/tbox_$name.txt" && consistent=false
  echo "{\"run\": \"$name\", \"check\": \"consistency\", \"exit\": $rc, \"consistent\": \"$consistent\", \"seconds\": $((t1 - t0))}" | tee -a "$SUMMARY"
}

reason () {
  local name=$1; shift
  local args=()
  for f in "$@"; do args+=(--input "$f"); done
  local t0=$(date +%s)
  set +e
  $ROBOT merge "${args[@]}" \
    reason --reasoner HermiT --equivalent-classes-allowed all --exclude-tautologies structural \
           --dump-unsatisfiable "$OUT/unsat_$name.ofn" --output "$OUT/reasoned_$name.owl" \
    > "$OUT/tbox_$name.txt" 2>&1
  local rc=$?
  set -e
  local t1=$(date +%s)
  # Parse the unsatisfiable class count from ROBOT's log (the dumped module includes
  # referenced classes in its declarations, so counting declarations there over-counts).
  local nunsat
  nunsat=$(grep -o "There are [0-9]* unsatisfiable" "$OUT/tbox_$name.txt" | grep -o "[0-9]*" | head -1 || true)
  nunsat=${nunsat:-0}
  grep "unsatisfiable: " "$OUT/tbox_$name.txt" | sed 's/.*unsatisfiable: //' > "$OUT/unsat_$name.txt" || true
  local consistent=true
  grep -qi "inconsistent" "$OUT/tbox_$name.txt" && consistent=false
  [ $rc -ne 0 ] && [ "$nunsat" = "0" ] && [ "$consistent" = true ] && consistent=unknown
  echo "{\"run\": \"$name\", \"exit\": $rc, \"consistent\": \"$consistent\", \"n_unsatisfiable\": $nunsat, \"seconds\": $((t1 - t0))}" | tee -a "$SUMMARY"
}

# ------------------------------------------------------------------ TBox classification runs
if [ "$ABOX_ONLY" = 0 ]; then
  reason core              "$ONT/xrdsim.ttl"
  reason core_sg           "$ONT/xrdsim.ttl" "$ONT/xrdsim_spacegroups.ttl"
  reason core_sg_cif       "$ONT/xrdsim.ttl" "$ONT/xrdsim_spacegroups.ttl" "$ONT/xrdsim_cif_mapping.ttl"
  if [ -s "$MDS_XRAY" ]; then
    reason core_sg_mds     "$ONT/xrdsim.ttl" "$ONT/xrdsim_spacegroups.ttl" "$ONT/xrdsim_mds_alignment.ttl" "$MDS_XRAY"
  else
    echo '{"run": "core_sg_mds", "skipped": "MDS-Onto X-ray module not available (set MDS_XRAY)"}' | tee -a "$SUMMARY"
  fi
fi

# Prove all corpus type signatures (from ontology/type_signatures.json + optional --kgs) against the TBox
python3 "$HERE/prove_signatures.py" --xrdsim "$XRDSIM" ${KGS:+--kgs "$KGS"} --out "$OUT"
consistent signatures    "$ONT/xrdsim.ttl" "$ONT/xrdsim_spacegroups.ttl" "$OUT/signatures_abox.ttl"

# ROBOT quality report and extended TBox metrics
[ "$ABOX_ONLY" = 1 ] || $ROBOT merge --input "$ONT/xrdsim.ttl" report --fail-on none --output "$OUT/robot_report.tsv" > /dev/null 2>&1 || true
[ "$ABOX_ONLY" = 1 ] || $ROBOT merge --input "$ONT/xrdsim.ttl" remove --select imports measure --metrics extended --output "$OUT/metrics.tsv" > /dev/null 2>&1 || true

# ------------------------------------------------------------------ ABox consistency on sample KGs
if [ -n "$KGS" ]; then
  for kg in "$KGS"/*.jsonld.gz; do
    id=$(basename "$kg" .jsonld.gz)
    python3 "$HERE/kg_to_turtle.py" "$kg" "$OUT/abox_$id.ttl"
    consistent "abox_$id" "$ONT/xrdsim.ttl" "$ONT/xrdsim_spacegroups.ttl" "$OUT/abox_$id.ttl"
  done
fi

python3 - "$SUMMARY" "$OUT/summary.json" <<'EOF'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
json.dump(rows, open(sys.argv[2], "w"), indent=1)
print(f"{sum(r.get('consistent') == 'true' for r in rows)}/{len(rows)} runs consistent -> {sys.argv[2]}")
EOF
