# If unlabeled class number is known
# MVTec AD dataset
gpu=0
categories=("bottle" "cable" "capsule" "carpet" "grid" "hazelnut" "leather" "metal_nut" "pill" "screw" "tile" "toothbrush" "transistor" "wood" "zipper")
# input data
novel_data_path="data/mvtec_musc_anomaly_maps"
base_data_path="data/AeBAD_crop"
# experiment name
run_exp="MVTec_MuSc_known_test"
checkpoint_dir="./outputs/MVTec_MuSc_known/log"
for category in "${categories[@]}"
do
    find "$checkpoint_dir" -type d -name "*${category}*" | while read -r checkpoint_path;
    do
        CUDA_VISIBLE_DEVICES=$gpu python examples/maco_main.py \
            --runner_name "$run_exp" \
            --dataset "mvtec" \
            --category "$category" \
            --novel_data_path "$novel_data_path" \
            --base_data_path "$base_data_path" \
            --config "configs/MACO.yaml" \
            --only_test True \
            --checkpoint_path "$checkpoint_path"
    done
done

# MTD dataset 
gpu=0
categories=("MTD")
# input data
novel_data_path="data/mtd_musc_anomaly_maps"
base_data_path="data/AeBAD_crop"
# experiment name
run_exp="MTD_MuSc_known_test"
checkpoint_dir="./outputs/MTD_MuSc_known/log"
for category in "${categories[@]}"
do
    find "$checkpoint_dir" -type d -name "*${category}*" | while read -r checkpoint_path;
    do
        CUDA_VISIBLE_DEVICES=$gpu python examples/maco_main.py \
            --runner_name "$run_exp" \
            --dataset "mtd" \
            --category "$category" \
            --novel_data_path "$novel_data_path" \
            --base_data_path "$base_data_path" \
            --config "configs/MACO.yaml" \
            --only_test True \
            --checkpoint_path "$checkpoint_path"
    done
done

# If unlabeled class number is unknown
# MVTec AD dataset
gpu=0
categories=("bottle" "cable" "capsule" "carpet" "grid" "hazelnut" "leather" "metal_nut" "pill" "screw" "tile" "toothbrush" "transistor" "wood" "zipper")
# input data
novel_data_path="data/mvtec_musc_anomaly_maps"
base_data_path="data/AeBAD_crop"
# experiment name
run_exp="MVTec_MuSc_unknown_test"
checkpoint_dir="./outputs/MVTec_MuSc_unknown/log"
for category in "${categories[@]}"
do
    find "$checkpoint_dir" -type d -name "*${category}*" | while read -r checkpoint_path;
    do
        CUDA_VISIBLE_DEVICES=$gpu python examples/maco_main.py \
            --runner_name "$run_exp" \
            --dataset "mvtec" \
            --category "$category" \
            --novel_data_path "$novel_data_path" \
            --base_data_path "$base_data_path" \
            --config "configs/MACO.yaml" \
            --only_test True \
            --checkpoint_path "$checkpoint_path" \
            --unknown_tag
    done
done

# MTD dataset 
gpu=0
categories=("MTD")
# input data
novel_data_path="data/mtd_musc_anomaly_maps"
base_data_path="data/AeBAD_crop"
# experiment name
run_exp="MTD_MuSc_unknown_test"
checkpoint_dir="./outputs/MTD_MuSc_unknown/log"
for category in "${categories[@]}"
do
    find "$checkpoint_dir" -type d -name "*${category}*" | while read -r checkpoint_path;
    do
        CUDA_VISIBLE_DEVICES=$gpu python examples/maco_main.py \
            --runner_name "$run_exp" \
            --dataset "mtd" \
            --category "$category" \
            --novel_data_path "$novel_data_path" \
            --base_data_path "$base_data_path" \
            --config "configs/MACO.yaml" \
            --only_test True \
            --checkpoint_path "$checkpoint_path" \
            --unknown_tag
    done
done
