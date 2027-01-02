#!/bin/bash
# Everything of stage 3 from the corrected runs, in order. Needs results/r126 and results/r128 (python3 tools/stage3_runs.py new lists what is missing). Logs in results/stage3_new.
# usage: bash tools/stage3_all.sh [pairs1.jsonl,pairs2.jsonl]   the pair files that the learned chooser is fitted on
set -eo pipefail; export STAGE3=new; O=results/stage3_new; mkdir -p $O
python3 tools/stage3_runs.py new | tee $O/files.txt
grep -q "^complete" $O/files.txt || { echo "STOP: outputs are missing"; exit 1; }
python3 tools/analyze_r126.py > $O/analyze_r126.txt; python3 tools/analyze_r128.py > $O/analyze_r128.txt
python3 tools/master_table.py --write > $O/master_table.txt; python3 tools/sealed_table.py > $O/sealed_table.txt
for t in r118_steps r123_rule r117_search_lines r126_artifact r126_search_diff r126_error_kinds; do python3 tools/$t.py > $O/$t.txt & P="$P $!"; done; for p in $P; do wait $p; done      # a bare wait hides a failure
python3 tools/cl660_types.py --write > $O/cl660_types.txt
if [ -n "$1" ]; then python3 tools/r123_reference.py "$1" > $O/r123_reference.txt; fi
python3 tools/make_figs.py > $O/make_figs.txt; grep -h "^{'H-126\|^H-128\|^reading (5)" $O/*.txt
