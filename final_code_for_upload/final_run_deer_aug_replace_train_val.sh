#!/bin/sh
###################
# CCT20 real only #
###################
# echo "CCT20 baseline real only training"
# echo "Inception Resnet V2 train..."
# python updated_CNN_train_script.py \
#   -tnd ../data/train/real_only/ \
#   -ttd ../data/test_val_images/sorted_images_trans_val/ \
#   -sp ../data/model_output/ \
#   -m INCRESV2
# echo "network eval"
# python3 updated_evaluate_network.py \
#   -m ../data/model_output/INCRESV2_real_only/final/model.keras \
#   -d ../data/final_test_ct_images/sorted_images_trans_test/ \
#   -td ../data/train/real_only/
# echo "Resnet 152 V2 train"
# python updated_CNN_train_script.py \
#   -tnd ../data/train/real_only/ \
#   -ttd ../data/test_val_images/sorted_images_trans_val/ \
#   -sp ../data/model_output/ \
#   -m RN152V2
# echo "network eval"
# python3 updated_evaluate_network.py \
#   -m ../data/model_output/RN152V2_real_only/final/model.keras \
#   -d ../data/final_test_ct_images/sorted_images_trans_test/ \
#   -td ../data/train/real_only/
# echo "Inception V3 train" 
# python updated_CNN_train_script.py \
#   -tnd ../data/train/real_only/ \
#   -ttd ../data/test_val_images/sorted_images_trans_val/ \
#   -sp ../data/model_output/ \
#   -m INCV3
# echo "network eval"
# python3 updated_evaluate_network.py \
#   -m ../data/model_output/INCV3_real_only/final/model.keras \
#   -d ../data/final_test_ct_images/sorted_images_trans_test/ \
#   -td ../data/train/real_only/ 
# ##########
# # 1k aug #
# ##########
# echo "CCT20 aug 1k training"
# echo "Inception Resnet V2 train..."
# python updated_CNN_train_script.py \
#   -tnd ../data/train/deer_aug_1k/ \
#   -ttd ../data/test_val_images/sorted_images_trans_val/ \
#   -sp ../data/model_output/ \
#   -m INCRESV2
# echo "network eval"
# python3 updated_evaluate_network.py \
#   -m ../data/model_output/INCRESV2_deer_aug_1k/final/model.keras \
#   -d ../data/final_test_ct_images/sorted_images_trans_test/ \
#   -td ../data/train/deer_aug_1k/
# echo "Resnet 152 V2 train"
# python updated_CNN_train_script.py \
#   -tnd ../data/train/deer_aug_1k/ \
#   -ttd ../data/test_val_images/sorted_images_trans_val/ \
#   -sp ../data/model_output/ \
#   -m RN152V2
# echo "network eval"
# python3 updated_evaluate_network.py \
#   -m ../data/model_output/RN152V2_deer_aug_1k/final/model.keras \
#   -d ../data/final_test_ct_images/sorted_images_trans_test/ \
#   -td ../data/train/deer_aug_1k/
# echo "Inception V3 train" 
# python updated_CNN_train_script.py \
#   -tnd ../data/train/deer_aug_1k/ \
#   -ttd ../data/test_val_images/sorted_images_trans_val/ \
#   -sp ../data/model_output/ \
#   -m INCV3
# echo "network eval"
# python3 updated_evaluate_network.py \
#   -m ../data/model_output/INCV3_deer_aug_1k/final/model.keras \
#   -d ../data/final_test_ct_images/sorted_images_trans_test/ \
#   -td ../data/train/deer_aug_1k/ 
##############
# 1k replace #
##############
# echo "CCT20 1k replace training"
# echo "Inception Resnet V2 train..."
# python updated_CNN_train_script.py \
#   -tnd ../data/train/deer_replace_1k/ \
#   -ttd ../data/test_val_images/sorted_images_trans_val/ \
#   -sp ../data/model_output/ \
#   -m INCRESV2
# echo "network eval"
# python3 updated_evaluate_network.py \
#   -m ../data/model_output/INCRESV2_deer_replace_1k/final/model.keras \
#   -d ../data/final_test_ct_images/sorted_images_trans_test/ \
#   -td ../data/train/deer_replace_1k/ \

# echo "Resnet 152 V2 train"
# python updated_CNN_train_script.py \
#   -tnd ../data/train/deer_replace_1k/ \
#   -ttd ../data/test_val_images/sorted_images_trans_val/ \
#   -sp ../data/model_output/ \
#   -m RN152V2
# echo "network eval"
# python3 updated_evaluate_network.py \
#   -m ../data/model_output/RN152V2_deer_replace_1k/final/model.keras \
#   -d ../data/final_test_ct_images/sorted_images_trans_test/ \
#   -td ../data/train/deer_replace_1k/
# echo "Inception V3 train" 
# python updated_CNN_train_script.py \
#   -tnd ../data/train/deer_replace_1k/ \
#   -ttd ../data/test_val_images/sorted_images_trans_val/ \
#   -sp ../data/model_output/ \
#   -m INCV3
# echo "network eval"
# python3 updated_evaluate_network.py \
#   -m ../data/model_output/INCV3_deer_replace_1k/final/model.keras \
#   -d ../data/final_test_ct_images/sorted_images_trans_test/ \
#   -td ../data/train/deer_replace_1k/
##########
# 2k aug #
##########
# echo "CCT20 aug 2k training"
# echo "Inception Resnet V2 train..."
# python updated_CNN_train_script.py \
#   -tnd ../data/train/deer_aug_2k/ \
#   -ttd ../data/test_val_images/sorted_images_trans_val/ \
#   -sp ../data/model_output/ \
#   -m INCRESV2
# echo "network eval"
# python3 updated_evaluate_network.py \
#   -m ../data/model_output/INCRESV2_deer_aug_2k/final/model.keras \
#   -d ../data/final_test_ct_images/sorted_images_trans_test/ \
#   -td ../data/train/deer_aug_2k/ 
# echo "Resnet 152 V2 train"
# python updated_CNN_train_script.py \
#   -tnd ../data/train/deer_aug_2k/ \
#   -ttd ../data/test_val_images/sorted_images_trans_val/ \
#   -sp ../data/model_output/ \
#   -m RN152V2
# echo "network eval"
# python3 updated_evaluate_network.py \
#   -m ../data/model_output/RN152V2_deer_aug_2k/final/model.keras \
#   -d ../data/final_test_ct_images/sorted_images_trans_test/ \
#   -td ../data/train/deer_aug_2k/ 
# echo "Inception V3 train" 
# python updated_CNN_train_script.py \
#   -tnd ../data/train/deer_aug_2k/ \
#   -ttd ../data/test_val_images/sorted_images_trans_val/ \
#   -sp ../data/model_output/ \
#   -m INCV3
# echo "network eval"
# python3 updated_evaluate_network.py \
#   -m ../data/model_output/INCV3_deer_aug_2k/final/model.keras \
#   -d ../data/final_test_ct_images/sorted_images_trans_test/ \
#   -td ../data/train/deer_aug_2k/ 
# ##############
# # 2k replace #
# ##############
# echo "CCT20 2k replace training"
# echo "Inception Resnet V2 train..."
# python updated_CNN_train_script.py \
#   -tnd ../data/train/deer_replace_2k/ \
#   -ttd ../data/test_val_images/sorted_images_trans_val/ \
#   -sp ../data/model_output/ \
#   -m INCRESV2
# echo "network eval"
# python3 updated_evaluate_network.py \
#   -m ../data/model_output/INCRESV2_deer_replace_2k/final/model.keras \
#   -d ../data/final_test_ct_images/sorted_images_trans_test/ \
#   -td ../data/train/deer_replace_2k/ 

# echo "Resnet 152 V2 train"
# python updated_CNN_train_script.py \
#   -tnd ../data/train/deer_replace_2k/ \
#   -ttd ../data/test_val_images/sorted_images_trans_val/ \
#   -sp ../data/model_output/ \
#   -m RN152V2
# echo "network eval"
# python3 updated_evaluate_network.py \
#   -m ../data/model_output/RN152V2_deer_replace_2k/final/model.keras \
#   -d ../data/final_test_ct_images/sorted_images_trans_test/ \
#   -td ../data/train/deer_replace_2k/ 

# echo "Inception V3 train" 
# python updated_CNN_train_script.py \
#   -tnd ../data/train/deer_replace_2k/ \
#   -ttd ../data/test_val_images/sorted_images_trans_val/ \
#   -sp ../data/model_output/ \
#   -m INCV3
# echo "network eval"
# python3 updated_evaluate_network.py \
#   -m ../data/model_output/INCV3_deer_replace_2k/final/model.keras \
#   -d ../data/final_test_ct_images/sorted_images_trans_test/ \
#   -td ../data/train/deer_replace_2k/ 
# ###########
# # 10k aug #
# ###########
# echo "CCT20 aug 10k training"
# echo "Inception Resnet V2 train..."
# python updated_CNN_train_script.py \
#   -tnd ../data/train/deer_aug_10k/ \
#   -ttd ../data/test_val_images/sorted_images_trans_val/ \
#   -sp ../data/model_output/ \
#   -m INCRESV2
# echo "network eval"
# python3 updated_evaluate_network.py \
#   -m ../data/model_output/INCRESV2_deer_aug_10k/final/model.keras \
#   -d ../data/final_test_ct_images/sorted_images_trans_test/ \
#   -td ../data/train/deer_aug_10k/ 
# echo "Resnet 152 V2 train"
# python updated_CNN_train_script.py \
#   -tnd ../data/train/deer_aug_10k/ \
#   -ttd ../data/test_val_images/sorted_images_trans_val/ \
#   -sp ../data/model_output/ \
#   -m RN152V2
# echo "network eval"
# python3 updated_evaluate_network.py \
#   -m ../data/model_output/RN152V2_deer_aug_10k/final/model.keras \
#   -d ../data/final_test_ct_images/sorted_images_trans_test/ \
#   -td ../data/train/deer_aug_10k/ 
# echo "Inception V3 train" 
# python updated_CNN_train_script.py \
#   -tnd ../data/train/deer_aug_10k/ \
#   -ttd ../data/test_val_images/sorted_images_trans_val/ \
#   -sp ../data/model_output/ \
#   -m INCV3
# echo "network eval"
# python3 updated_evaluate_network.py \
#   -m ../data/model_output/INCV3_deer_aug_10k/final/model.keras \
#   -d ../data/final_test_ct_images/sorted_images_trans_test/ \
#   -td ../data/train/deer_aug_10k/ 
# ###############
# # 10k replace #
# ###############
# echo "CCT20 10k replace training"
# echo "Inception Resnet V2 train..."
# python updated_CNN_train_script.py \
#   -tnd ../data/train/deer_replace_10k/ \
#   -ttd ../data/test_val_images/sorted_images_trans_val/ \
#   -sp ../data/model_output/ \
#   -m INCRESV2
# echo "network eval"
# python3 updated_evaluate_network.py \
#   -m ../data/model_output/INCRESV2_deer_replace_10k/final/model.keras \
#   -d ../data/final_test_ct_images/sorted_images_trans_test/ \
#   -td ../data/train/deer_replace_10k/ 

# echo "Resnet 152 V2 train"
# python updated_CNN_train_script.py \
#   -tnd ../data/train/deer_replace_10k/ \
#   -ttd ../data/test_val_images/sorted_images_trans_val/ \
#   -sp ../data/model_output/ \
#   -m RN152V2
# echo "network eval"
# python3 updated_evaluate_network.py \
#   -m ../data/model_output/RN152V2_deer_replace_10k/final/model.keras \
#   -d ../data/final_test_ct_images/sorted_images_trans_test/ \
#   -td ../data/train/deer_replace_10k/ \

# echo "Inception V3 train" 
# python updated_CNN_train_script.py \
#   -tnd ../data/train/deer_replace_10k/ \
#   -ttd ../data/test_val_images/sorted_images_trans_val/ \
#   -sp ../data/model_output/ \
#   -m INCV3
# echo "network eval"
# python3 updated_evaluate_network.py \
#   -m ../data/model_output/INCV3_deer_replace_10k/final/model.keras \
#   -d ../data/final_test_ct_images/sorted_images_trans_test/ \
#   -td ../data/train/deer_replace_10k/ \

# echo "\n\n\n"
# echo "CCT full data train"

# echo "Inception Resnet V2 train..."
# python updated_CNN_train_script.py \
#   -tnd ../data/train/baseline/ \
#   -vs 0.2 \
#   -sp ../data/model_output/ \
#   -m INCRESV2
# echo "network eval"
# python3 updated_evaluate_network.py \
#   -m ../data/model_output/INCRESV2_baseline/final/model.keras \
#   -d ../data/final_test_ct_images/sorted_images_trans_test_fox_deer/ \
#   -td ../data/train/baseline/ 

# echo "Resnet 152 V2 train"
# python updated_CNN_train_script.py \
#   -tnd ../data/train/baseline/ \
#   -vs 0.2 \
#   -sp ../data/model_output/ \
#   -m RN152V2
# echo "network eval"
# python3 updated_evaluate_network.py \
#   -m ../data/model_output/RN152V2_baseline/final/model.keras \
#   -d ../data/final_test_ct_images/sorted_images_trans_test_fox_deer/ \
#   -td ../data/train/baseline/ \

# echo "Inception V3 train" 
# python updated_CNN_train_script.py \
#   -tnd ../data/train/baseline/ \
#   -vs 0.2 \
#   -sp ../data/model_output/ \
#   -m INCV3
# echo "network eval"
# python3 updated_evaluate_network.py \
#   -m ../data/model_output/INCV3_baseline/final/model.keras \
#   -d ../data/final_test_ct_images/sorted_images_trans_test_fox_deer/ \
#   -td ../data/train/baseline/ \

# echo "CCT aug 1k training"
# echo "Inception Resnet V2 train..."
# python updated_CNN_train_script.py \
#   -tnd ../data/train/baseline_aug_1k/ \
#   -vs 0.2 \
#   -sp ../data/model_output/ \
#   -m INCRESV2
# echo "network eval"
# python3 updated_evaluate_network.py \
#   -m ../data/model_output/INCRESV2_baseline_aug_1k/final/model.keras \
#   -d ../data/final_test_ct_images/sorted_images_trans_test_fox_deer/ \
#   -td ../data/train/baseline_aug_1k/ 

# echo "Resnet 152 V2 train"
# python updated_CNN_train_script.py \
#   -tnd ../data/train/baseline_aug_1k/ \
#   -vs 0.2 \
#   -sp ../data/model_output/ \
#   -m RN152V2
# echo "network eval"
# python3 updated_evaluate_network.py \
#   -m ../data/model_output/RN152V2_baseline_aug_1k/final/model.keras \
#   -d ../data/final_test_ct_images/sorted_images_trans_test_fox_deer/ \
#   -td ../data/train/baseline_aug_1k/ 

# echo "Inception V3 train" 
# python updated_CNN_train_script.py \
#   -tnd ../data/train/baseline_aug_1k/ \
#   -vs 0.2\
#   -sp ../data/model_output/ \
#   -m INCV3
# echo "network eval"
# python3 updated_evaluate_network.py \
#   -m ../data/model_output/INCV3_baseline_aug_1k/final/model.keras \
#   -d ../data/final_test_ct_images/sorted_images_trans_test_fox_deer/ \
#   -td ../data/train/baseline_aug_1k/ 


# echo "CCT aug 2k training"
# echo "Inception Resnet V2 train..."
# python updated_CNN_train_script.py \
#   -tnd ../data/train/baseline_aug_2k/ \
#   -vs 0.2\
#   -sp ../data/model_output/ \
#   -m INCRESV2
# echo "network eval"
# python3 updated_evaluate_network.py \
#   -m ../data/model_output/INCRESV2_baseline_aug_2k/final/model.keras \
#   -d ../data/final_test_ct_images/sorted_images_trans_test_fox_deer/ \
#   -td ../data/train/baseline_aug_2k/ 

# echo "Resnet 152 V2 train"
# python updated_CNN_train_script.py \
#   -tnd ../data/train/baseline_aug_2k/ \
#   -vs 0.2 \
#   -sp ../data/model_output/ \
#   -m RN152V2
# echo "network eval"
# python3 updated_evaluate_network.py \
#   -m ../data/model_output/RN152V2_baseline_aug_2k/final/model.keras \
#   -d ../data/final_test_ct_images/sorted_images_trans_test_fox_deer/ \
#   -td ../data/train/baseline_aug_2k/ 

# echo "Inception V3 train" 
# python updated_CNN_train_script.py \
#   -tnd ../data/train/baseline_aug_2k/ \
#   -vs 0.2 \
#   -sp ../data/model_output/ \
#   -m INCV3
# echo "network eval"
# python3 updated_evaluate_network.py \
#   -m ../data/model_output/INCV3_baseline_aug_2k/final/model.keras \
#   -d ../data/final_test_ct_images/sorted_images_trans_test_fox_deer/ \
#   -td ../data/train/baseline_aug_2k/ 


# echo "CCT aug 10k training"
# echo "Inception Resnet V2 train..."
# python updated_CNN_train_script.py \
#   -tnd ../data/train/baseline_aug_10k/ \
#   -vs 0.2 \
#   -sp ../data/model_output/ \
#   -m INCRESV2
# echo "network eval"
# python3 updated_evaluate_network.py \
#   -m ../data/model_output/INCRESV2_baseline_aug_10k/final/model.keras \
#   -d ../data/final_test_ct_images/sorted_images_trans_test_fox_deer/ \
#   -td ../data/train/baseline_aug_10k/ 

# echo "Resnet 152 V2 train"
# python updated_CNN_train_script.py \
#   -tnd ../data/train/baseline_aug_10k/ \
#   -vs 0.2 \
#   -sp ../data/model_output/ \
#   -m RN152V2
# echo "network eval"
# python3 updated_evaluate_network.py \
#   -m ../data/model_output/RN152V2_baseline_aug_10k/final/model.keras \
#   -d ../data/final_test_ct_images/sorted_images_trans_test_fox_deer/ \
#   -td ../data/train/baseline_aug_10k/ 

# echo "Inception V3 train" 
# python updated_CNN_train_script.py \
#   -tnd ../data/train/baseline_aug_10k/ \
#   -vs 0.2 \
#   -sp ../data/model_output/ \
#   -m INCV3
# echo "network eval"
# python3 updated_evaluate_network.py \
#   -m ../data/model_output/INCV3_baseline_aug_10k/final/model.keras \
#   -d ../data/final_test_ct_images/sorted_images_trans_test_fox_deer/ \
#   -td ../data/train/baseline_aug_10k/ 

##### INaturalist evaluation for best performing networks  #####
# ../data/inat/test_data_trans_location/crops
# python3 updated_evaluate_network.py \
#   -m ../data/model_output/RN152V2_deer_aug_1k/final/model.keras \
#   -d ../data/inat/test_data_trans_location/crops \
#   -td ../data/train/deer_aug_1k/ 
# python3 updated_evaluate_network.py \
#   -m ../data/model_output/RN152V2_deer_replace_2k/final/model.keras \
#   -d ../data/inat/test_data_trans_location/crops \
#   -td ../data/train/deer_replace_2k/ 
# python3 updated_evaluate_network.py \
#   -m ../data/model_output/RN152V2_deer_aug_2k/final/model.keras \
#   -d ../data/inat/test_data_trans_location/crops \
#   -td ../data/train/deer_aug_2k/ 
# python3 updated_evaluate_network.py \
#   -m ../data/model_output/RN152V2_real_only/final/model.keras \
#   -d ../data/inat/test_data_trans_location/crops \
#   -td ../data/train/real_only/ 
# python3 updated_evaluate_network.py \
#   -m ../data/model_output/INCV3_deer_aug_2k/final/model.keras \
#   -d ../data/inat/test_data_trans_location/crops \
#   -td ../data/train/deer_aug_2k/ 
# python3 updated_evaluate_network.py \
#   -m ../data/model_output/INCRESV2_deer_aug_2k/final/model.keras \
#   -d ../data/inat/test_data_trans_location/crops \
#   -td ../data/train/deer_aug_2k/ 
# python3 updated_evaluate_network.py \
#   -m ../data/model_output/RN152V2_deer_replace_1k/final/model.keras \
#   -d ../data/inat/test_data_trans_location/crops \
#   -td ../data/train/deer_replace_1k/ 
# python3 updated_evaluate_network.py \
#   -m ../data/model_output/INCV3_deer_replace_1k/final/model.keras \
#   -d ../data/inat/test_data_trans_location/crops \
#   -td ../data/train/deer_replace_1k/ 
# python3 updated_evaluate_network.py \
#   -m ../data/model_output/INCRESV2_deer_replace_1k/final/model.keras \
#   -d ../data/inat/test_data_trans_location/crops \
#   -td ../data/train/deer_replace_1k/ 

python3 analysis_cnn_accuracy_metrics_csv_creation.py -o "inat_cnn_eval_results_deer.csv" -r inat -s deer
python3 analysis_cnn_accuracy_metrics_csv_creation.py -o "inat_cnn_eval_results_fox.csv" -r inat -s fox
python3 analysis_cnn_accuracy_metrics_csv_creation.py -o "cct_cnn_eval_results_deer.csv" -r cct_data -s deer
python3 analysis_cnn_accuracy_metrics_csv_creation.py -o "cct_cnn_eval_results_fox.csv" -r cct_data -s fox
python3 analysis_cnn_accuracy_metrics_csv_creation.py -o "ood_cnn_eval_results_deer.csv" -r ood_ct_data -s deer
python3 analysis_cnn_accuracy_metrics_csv_creation.py -o "ood_cnn_eval_results_fox.csv" -r ood_ct_data -s fox
python3 merge_plotting_csvs.py ../data/model_output/


# python3 updated_evaluate_network.py \
#   -m ../data/model_output/RN152V2_real_only/final/model.keras \
#   -d ../data/ood_ct_data_test/ood_ct_data/crops \
#   -td ../data/train/real_only/ 
# python3 updated_evaluate_network.py \
#   -m ../data/model_output/RN152V2_deer_aug_1k/final/model.keras \
#   -d ../data/ood_ct_data_test/ood_ct_data/crops \
#   -td ../data/train/deer_aug_1k/ 
# python3 updated_evaluate_network.py \
#   -m ../data/model_output/RN152V2_deer_replace_2k/final/model.keras \
#   -d ../data/ood_ct_data_test/ood_ct_data/crops \
#   -td ../data/train/deer_replace_2k/ 
# python3 updated_evaluate_network.py \
#   -m ../data/model_output/RN152V2_deer_aug_2k/final/model.keras \
#   -d ../data/ood_ct_data_test/ood_ct_data/crops \
#   -td ../data/train/deer_aug_2k/ 
# python3 updated_evaluate_network.py \
#   -m ../data/model_output/RN152V2_deer_replace_1k/final/model.keras \
#   -d ../data/ood_ct_data_test/ood_ct_data/crops \
#   -td ../data/train/deer_replace_1k/ 
# python3 updated_evaluate_network.py \
#   -m ../data/model_output/RN152V2_deer_fox_replace_2k/final/model.keras \
#   -d ../data/ood_ct_data_test/ood_ct_data/crops_fox \
#   -td ../data/train/deer_fox_replace_2k/
# python3 updated_evaluate_network.py \
#   -m ../data/model_output/RN152V2_deer_fox_replace_1k/final/model.keras \
#   -d ../data/ood_ct_data_test/ood_ct_data/crops_fox \
#   -td ../data/train/deer_fox_replace_1k/



# echo "ResNet 152V2 train" 
# python updated_CNN_train_script.py \
#   -tnd ../data/train/balanced_classes_only_assess_on_ood/ \
#   -vs 0.2 \
#   -sp ../data/model_output/ \
#   -m RN152V2
# echo "network eval"
# python3 updated_evaluate_network.py \
#   -m ../data/model_output/RN152V2_balanced_classes_only_assess_on_ood/final/model.keras \
#   -d ../data/ood_ct_data_test/ood_ct_data/crops_fox \
#   -td ../data/train/balanced_classes_only_assess_on_ood/ 

# python updated_CNN_train_script.py \
#   -tnd ../data/train/real_only_fox/ \
#   -vs 0.2 \
#   -sp ../data/model_output/ \
#   -m RN152V2
# python3 updated_evaluate_network.py \
#   -m ../data/model_output/RN152V2_real_only_fox/final/model.keras \
#   -d ../data/inat/test_data_trans_location_fox_deer/crops \
#   -td ../data/train/real_only_fox/ 
# python3 updated_evaluate_network.py \
#   -m ../data/model_output/RN152V2_real_only_fox/final/model.keras \
#   -d ../data/final_test_ct_images/sorted_images_trans_test_fox_deer \
#   -td ../data/train/real_only_fox/ 
# python3 updated_evaluate_network.py \
#   -m ../data/model_output/RN152V2_real_only_fox/final/model.keras \
#   -d ../data/ood_ct_data_test/ood_ct_data/crops_fox \
#   -td ../data/train/real_only_fox/ 

python updated_CNN_train_script.py \
  -tnd ../data/train/deer_fox_aug_1k/ \
  -vs 0.2 \
  -sp ../data/model_output/ \
  -m RN152V2
python3 updated_evaluate_network.py \
  -m ../data/model_output/RN152V2_deer_fox_aug_1k/final/model.keras \
  -d ../data/inat/test_data_trans_location_fox_deer/crops \
  -td ../data/train/deer_fox_aug_1k/ 
python3 updated_evaluate_network.py \
  -m ../data/model_output/RN152V2_deer_fox_aug_1k/final/model.keras \
  -d ../data/final_test_ct_images/sorted_images_trans_test_fox_deer \
  -td ../data/train/deer_fox_aug_1k/ 
python3 updated_evaluate_network.py \
  -m ../data/model_output/RN152V2_deer_fox_aug_1k/final/model.keras \
  -d ../data/ood_ct_data_test/ood_ct_data/crops_fox \
  -td ../data/train/deer_fox_aug_1k/ 

python updated_CNN_train_script.py \
  -tnd ../data/train/deer_fox_aug_2k/ \
  -vs 0.2 \
  -sp ../data/model_output/ \
  -m RN152V2
python3 updated_evaluate_network.py \
  -m ../data/model_output/RN152V2_deer_fox_aug_2k/final/model.keras \
  -d ../data/inat/test_data_trans_location_fox_deer/crops \
  -td ../data/train/deer_fox_aug_2k/ 
python3 updated_evaluate_network.py \
  -m ../data/model_output/RN152V2_deer_fox_aug_2k/final/model.keras \
  -d ../data/final_test_ct_images/sorted_images_trans_test_fox_deer \
  -td ../data/train/deer_fox_aug_2k/ 
python3 updated_evaluate_network.py \
  -m ../data/model_output/RN152V2_deer_fox_aug_2k/final/model.keras \
  -d ../data/ood_ct_data_test/ood_ct_data/crops_fox \
  -td ../data/train/deer_fox_aug_2k/ 