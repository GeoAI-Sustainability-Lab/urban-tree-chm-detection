#!/bin/bash
# v37: rerun, in the main tree, every stage whose input is the per-tree tables, on the tables rebuilt with Overture 2026-11-18.0
# (data_v37 = data_root with cities/ and trees_canyon.csv.gz taken from cities_v34 and trees_canyon_v34.csv.gz).
# Stages whose inputs are not in this workspace and that use no building variable (00, 06, 09A, 12, 16*, 17, 19, 20, 22) keep
# their registered facts; stage 5 reads its Sentinel-2 block statistics from outputs/stage05_phenology_v36.json.
# usage: bash scripts_v34/run_main_v37.sh <python with shap>
PYS=${1:-python3}; V=${WORKSPACE:-.}; M=$V/ms6; L=$V/logs_v37
export MS6_DATA_ROOT=$V/data_v37 DATA_ROOT=$V/data_v37 MS_ROOT=$M
# (certificate settings of the analysis environment removed)
mkdir -p $L; cd $M
python3 verify/freeze_stage05.py outputs_backup_v36/verified_facts.json outputs/stage05_phenology_v36.json > $L/freeze05.log 2>&1
for n in verify_00b_barcelona verify_01_omission verify_02_shadow verify_03_blocks verify_04_leafhabit verify_05_s2blocks verify_07_height \
         verify_08_transfer verify_10_crosscheck verify_11_products verify_13_union verify_14_attribution verify_15_vif verify_16b_author \
         verify_18_heightmix verify_21_composition verify_23_baselines verify_24_v22 verify_25_v24 verify_26_species verify_26b_names \
         verify_27_cases verify_29_height_class verify_30_review verify_31_overture; do
  t0=$(date +%s); P=python3; [ $n = verify_14_attribution ] && P=$PYS
  timeout 5400 $P code/run_stage.py verify/$n.py > $L/$n.log 2>&1
  rc=$?; echo "$n rc=$rc $(( $(date +%s) - t0 ))s" >> $L/STATUS
  [ $rc -eq 0 ] && python3 verify/make_register.py >> $L/STATUS 2>&1
done
echo ALLDONE >> $L/STATUS
