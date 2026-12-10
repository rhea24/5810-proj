#!/bin/bash
# GPU queue: after the v5h192 chain, the staff-grouping measurements, then the 128-px control.
#   powershell -File scripts/detach.ps1 -Script "$(pwd)/scripts/run_after_v5h192.sh"
cd "$(dirname "$0")/.."
LOG=runs/after_v5h192.log
echo "$(date) queue armed; waiting for the v5h192 chain" >> $LOG
until grep -q "V5H192_CHAIN_DONE\|V5H192_CHAIN_FAILED" runs/v5h192_chain.log; do sleep 60; done
echo "$(date) chain finished: $(tail -1 runs/v5h192_chain.log)" >> $LOG
bash scripts/run_iter5_eval.sh
echo "$(date) iteration-5 measurements finished" >> $LOG
bash scripts/run_v5c_control.sh
echo "$(date) control finished; QUEUE_DONE" >> $LOG
