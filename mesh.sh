export OUTPUT_NAME=endogmap_c3vd_feature_guardedre

for i in {0..9}
do
    echo $i
    export SCENE_NUM=$i
    python scripts/extract_mesh.py  --render experiments/${OUTPUT_NAME} --data_config configs/data/c3vd.yaml
done