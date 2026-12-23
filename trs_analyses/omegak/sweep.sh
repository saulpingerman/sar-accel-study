#!/usr/bin/env bash
# Runs the probes of specs/order.txt (or the names given) one after another.
here=$(cd "$(dirname "$0")" && pwd)
names=${*:-$(cat "$here/specs/order.txt")}
for n in $names; do
  if [ -f "$STUDY/results/trs_analyses/omegak/probes/$n.json" ]; then echo "== $n done"; continue; fi
  echo "== $n $(date -u +%H:%M:%S)"
  MEM=${MEM:-16G} "$here/run_probe.sh" "$here/specs/$n.json" 2>&1 | grep -v -i 'warning\|utcnow'
done
