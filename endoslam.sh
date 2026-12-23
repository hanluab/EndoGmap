export OUTPUT_NAME=EndoSLAM_base
export DATA_ROOT=/root/workspace/Endo-2DTAM/data/EndoSLAM_split
export POSE_STAGE=guarded
for i in {0..20}
do
    echo $i
    export SCENE_NUM=$i
    python scripts/main.py configs/endoslam/endoslam_feature.py
    python scripts/calc_metrics_endoslam.py --gt /root/workspace/Endo-2DTAM/data/EndoSLAM_split --render experiments/${OUTPUT_NAME} --test_single
done
python /root/workspace/endo/EndoGSLAM/merge.py "experiments/${OUTPUT_NAME}"