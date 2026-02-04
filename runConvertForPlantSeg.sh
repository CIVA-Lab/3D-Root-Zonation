##########################################################################################
######### Conversion of Raw Tiff file to H5 data format for PlantSeg #############
##########################################################################################

####### CONFIGURATION: change these only! #######
GPU_ID=1

# base paths
INPUT_PATH="/usr/mvl5/Images2/BIO2/Baskin_root-confocal/umass_data/Epidermal images/25C/Columbia/Round 1/Oct_11_15C_Col_rd1_rt1/pwr 7"
OUTPUT_PATH="h5-gani-test"

CUDA_VISIBLE_DEVICES="$GPU_ID" python convert_tif_to_h5.py \
    --input_path  "$INPUT_PATH" \
    --output_path "$OUTPUT_PATH" 
   

