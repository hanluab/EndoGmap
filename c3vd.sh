export OUTPUT_NAME=endogmap_c3vd_base
export POSE_STAGE=guarded
export DATA_ROOT=/root/workspace/endo/EndoGSLAM/data/C3VD

for i in {0..9}
do
    echo $i
    export SCENE_NUM=$i
    python scripts/main.py configs/c3vd/c3vd_feature.py
    python scripts/calc_metrics.py --gt "${DATA_ROOT}" --render "experiments/${OUTPUT_NAME}" --test_single
done

python utils/merge.py "experiments/${OUTPUT_NAME}"
