#!/bin/bash
cd "$(dirname "$0")/.."
for s in 00_sources 01_omission 02_shadow 03_blocks 04_leafhabit 05_s2blocks 06_reference 07_height 08_transfer 10_crosscheck 09_sensitivity 11_products 12_streetview 13_union 14_attribution 15_vif 17_trunks; do
  echo "== $s $(date +%T)"; python3 verify/verify_$s.py > verify/verify_${s%%_*}.log 2>&1 || echo "FAIL $s"
done
# stage 16: sampling and label sheets are re-run only on purpose (sample | sheets | sheets2); the analysis of the fixed labels runs after stage 17
echo "== 16_presence analyze $(date +%T)"; python3 verify/verify_16_presence.py analyze > verify/verify_16.log 2>&1 || echo "FAIL 16_presence"
python3 verify/make_register.py > verify/make_register.log 2>&1 || echo "FAIL register"
# stage 18 reads stages 1 and 7 from the register, so it runs after the first merge and the register is merged again (v20)
echo "== 18_heightmix $(date +%T)"; python3 verify/verify_18_heightmix.py > verify/verify_18.log 2>&1 || echo "FAIL 18_heightmix"
python3 verify/make_register.py > verify/make_register.log 2>&1 || echo "FAIL register"
echo ALLDONE
