export OUTPUT_NAME=endogmap_c3vd

for i in {0..9}
do
    echo $i
    export SCENE_NUM=$i
    python scripts/main.py configs/c3vd/c3vd_base.py
    python scripts/calc_metrics.py --gt /root/workspace/endo/EndoGSLAM/data/C3VD --render experiments/${OUTPUT_NAME} --test_single
done
python /root/workspace/EndoGMap/utils/merge.py "experiments/${OUTPUT_NAME}"

