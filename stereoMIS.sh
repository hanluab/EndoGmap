export OUTPUT_NAME=endogmap_stereo

for i in {0..28}
do
    echo $i
    export SCENE_NUM=$i
    python scripts/main.py configs/c3vd/stereomis_base.py
    python scripts/calc_metrics_stereo.py --gt /root/workspace/endo/EndoGSLAM/data/StereoMIS64 --render experiments/${OUTPUT_NAME} --test_single
done
python /root/workspace/EndoGMap/utils/merge.py "experiments/${OUTPUT_NAME}"

