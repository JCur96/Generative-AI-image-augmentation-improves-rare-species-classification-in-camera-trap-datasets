#!/bin/sh
##################
# CCT20 real only #
##################
# echo "1k replacement"
# echo "Inception Resnet V2 train..."
# # python updated_CNN_train_script.py \
# #   -tnd ../data/train/deer_fox_replace_1k/ \
# #   -vs 0.2 \
# #   -sp ../data/model_output/ \
# #   -m INCRESV2
# python updated_CNN_train_script.py \
#   -tnd ../data/train/deer_fox_replace_1k/ \
#   -vs 0.2 \
#   -sp ../data/model_output/ \
#   -m INCRESV2
# echo "network eval"
# python3 updated_evaluate_network.py \
#   -m ../data/model_output/INCRESV2_deer_fox_replace_1k/final/model.keras \
#   -d ../data/final_test_ct_images/sorted_images_trans_test_fox_deer/ \
#   -td ../data/train/deer_fox_replace_1k/
# echo "Resnet 152 V2 train"
# python updated_CNN_train_script.py \
#   -tnd ../data/train/deer_fox_replace_1k/ \
#   -vs 0.2 \
#   -sp ../data/model_output/ \
#   -m RN152V2
# echo "network eval"
# python3 updated_evaluate_network.py \
#   -m ../data/model_output/RN152V2_deer_fox_replace_1k/final/model.keras \
#   -d ../data/final_test_ct_images/sorted_images_trans_test_fox_deer/ \
#   -td ../data/train/deer_fox_replace_1k/
# echo "Inception V3 train"
# python updated_CNN_train_script.py \
#   -tnd ../data/train/deer_fox_replace_1k/ \
#   -vs 0.2 \
#   -sp ../data/model_output/ \
#   -m INCV3
# echo "network eval"
# python3 updated_evaluate_network.py \
#   -m ../data/model_output/INCV3_deer_fox_replace_1k/final/model.keras \
#   -d ../data/final_test_ct_images/sorted_images_trans_test_fox_deer/ \
#   -td ../data/train/deer_fox_replace_1k/ \

# echo "2k replacement"
# echo "Inception Resnet V2 train..."
# python updated_CNN_train_script.py \
#   -tnd ../data/train/deer_fox_replace_2k/ \
#   -vs 0.2 \
#   -sp ../data/model_output/ \
#   -m INCRESV2
# echo "network eval"
# python3 updated_evaluate_network.py \
#   -m ../data/model_output/INCRESV2_deer_fox_replace_2k/final/model.keras \
#   -d ../data/final_test_ct_images/sorted_images_trans_test_fox_deer/ \
#   -td ../data/train/deer_fox_replace_2k/
# echo "Resnet 152 V2 train"
# python updated_CNN_train_script.py \
#   -tnd ../data/train/deer_fox_replace_2k/ \
#   -vs 0.2 \
#   -sp ../data/model_output/ \
#   -m RN152V2
# echo "network eval"
# python3 updated_evaluate_network.py \
#   -m ../data/model_output/RN152V2_deer_fox_replace_2k/final/model.keras \
#   -d ../data/final_test_ct_images/sorted_images_trans_test_fox_deer/ \
#   -td ../data/train/deer_fox_replace_2k/
# echo "Inception V3 train"
# python updated_CNN_train_script.py \
#   -tnd ../data/train/deer_fox_replace_2k/ \
#   -vs 0.2 \
#   -sp ../data/model_output/ \
#   -m INCV3
# echo "network eval"
# python3 updated_evaluate_network.py \
#   -m ../data/model_output/INCV3_deer_fox_replace_2k/final/model.keras \
#   -d ../data/final_test_ct_images/sorted_images_trans_test_fox_deer/ \
#   -td ../data/train/deer_fox_replace_2k/

# ##### iNat testing #####
# python3 updated_evaluate_network.py \
#   -m ../data/model_output/INCRESV2_deer_fox_replace_1k/final/model.keras \
#   -d ../data/inat/test_data_trans_location_fox_deer/ \
#   -td ../data/train/deer_fox_replace_1k/
# python3 updated_evaluate_network.py \
#   -m ../data/model_output/RN152V2_deer_fox_replace_1k/final/model.keras \
#   -d ../data/inat/test_data_trans_location_fox_deer/ \
#   -td ../data/train/deer_fox_replace_1k/
# python3 updated_evaluate_network.py \
#   -m ../data/model_output/INCV3_deer_fox_replace_1k/final/model.keras \
#   -d ../data/inat/test_data_trans_location_fox_deer/ \
#   -td ../data/train/deer_fox_replace_1k/
# python3 updated_evaluate_network.py \
#   -m ../data/model_output/INCRESV2_deer_fox_replace_2k/final/model.keras \
#   -d ../data/inat/test_data_trans_location_fox_deer/ \
#   -td ../data/train/deer_fox_replace_2k/
# python3 updated_evaluate_network.py \
#   -m ../data/model_output/RN152V2_deer_fox_replace_2k/final/model.keras \
#   -d ../data/inat/test_data_trans_location_fox_deer/ \
#   -td ../data/train/deer_fox_replace_2k/
# python3 updated_evaluate_network.py \
#   -m ../data/model_output/INCV3_deer_fox_replace_2k/final/model.keras \
#   -d ../data/inat/test_data_trans_location_fox_deer/ \
#   -td ../data/train/deer_fox_replace_2k/

