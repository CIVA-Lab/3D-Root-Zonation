# CoTrackerv3 and SAM
This repo will describe the workflow for the file analysis part of the pipeline for the 3D confocal root file cell boundary analysis. The method employs a CoTrackerv3 to track center points within the file. Followed by incorporating SAM to extract cell boundaries from the center points detected by CoTrackerv3.

Below is explaining how to run each step separately one-by-one, you can also skip those steps if you want to run all steps by looking at this section [“Running All Steps For A File In A Stack Sequentially”](#running-all-steps-for-a-file-in-a-stack-sequentially) instead. 

**This steps will be run for each STACK and each file separately. You need to manually specify x and y center location of each file in that STACK**

</br>

## Install The Environment
Use the Anaconda

```
conda create -n rootCoSAM python=3.8

conda activate rootCoSAM

pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

pip install -r requirements.txt

pip install -e .
```

</br>

## Pre-trained weights of CoTrackerv3 and SAM
Donwload pre-trained weights of ```CoTrackerv3``` into **checkpoints/** folder.

Donwload pre-trained weights of ```SAM``` into **sam_weights/** folder.

</br>

## How to run CoTrackerv3 and SAM

1. Change the properties accordingly in ```runDemoRoot__________.sh``` file. Select the right ```.sh``` file according to your task.

2. Specify the input path in this config: ```--input_path __________```, where the Enhanced stack and files are located.

3. Specify the output path in this config: ```--output_path __________```, where all output with intemediate steps will be stored.

4. Specify the stack number in this config: ```--stack_name Enh-11``` in this case the stack number is 11.

5. Specify the file number in this config: ```--file_name file4``` in this case the file number is 4.

6. Specify the frame numbers to be ignored in this config: ```---number_of_ignore_frames 0``` in this case the frame number to be ignored is 0.

7. Specify x location of the center points of a file you want to track in this config: ```--x_location 260``` in this case the x location is 260.

8. Specify y location of the center points of a file you want to track in this config: ```--y_location 160``` in this case the y location is 160.

9. To use SAM or MicroSAM set this config: ```--use_sam 1``` in this case the SAM will be used, change it to 0 if you want to use MicroSAM.

10. To save visualization set this config: ```--save_vis 1``` in this case the visualizations are saved and change to 0 if do not want to save vis.

11. To traverse the files in reverse order set this config: ```--reverse 1``` in this case the files would be traversed in reverse order (from last to first frame, usefull for edipermal in the initial stacks) and change to 0 if you want to traverse from first to last frame. 

```
CUDA_VISIBLE_DEVICES=1 python demoRoot.py \
    --input_path /usr/mvl5/Images2/BIO2/Baskin_root-confocal/deniz/processed_roots_062023/02-15C_Columbia_Round1_Root1_pw7 \
    --output_path /usr/mvl5/Images2/BIO2/Baskin_root-confocal/deniz/vis/02-15C_Columbia_Round1_Root1_pw7_CoTracker3 \
    --stack_name Enh \
    --file_name file1 \
    --number_of_ignore_frames 400 \
    --x_location 161 \
    --y_location 273 \
    --use_sam 1 \
    --save_vis 1 \
    --backward_tracking \
    --offline
```

12. Run ```runDemoRoot__________.sh``` file. Select the right ```.sh``` file according to your task.

</br>

## Using MicroSAM instead of SAM

1. Download the ```MicroSAM``` model and put it inside **micro_sam_weights/** folder. 

2. Follow the readme in ```micro_sam_weights/``` folder to download the model.

3. Read this repo to understand MicroSAM:

```
https://github.com/computational-cell-analytics/micro-sam
```
4. Change the properties accordingly in ```runDemoRoot__________.sh``` file.

5. To use SAM or MicroSAM set this config: ```--use_sam 0``` in this case the MicroSAM will be used, change it to 1 if you want to use SAM.

```
CUDA_VISIBLE_DEVICES=1 python demoRoot.py \
    --input_path /usr/mvl5/Images2/BIO2/Baskin_root-confocal/deniz/processed_roots_062023/02-15C_Columbia_Round1_Root1_pw7 \
    --output_path /usr/mvl5/Images2/BIO2/Baskin_root-confocal/deniz/vis/02-15C_Columbia_Round1_Root1_pw7_CoTracker3_MicroSAM \
    --stack_name Enh \
    --file_name file1 \
    --number_of_ignore_frames 400 \
    --x_location 161 \
    --y_location 273 \
    --use_sam 0 \
    --save_vis 1 \
    --backward_tracking \
    --offline
```

6. Run ```runDemoRoot__________.sh``` file. Select the right ```.sh``` file according to your task.

</br>

## How to get Mean Intensity Values under SAM Cell Mask

1. Change the properties accordingly in ```runGetSAMIntensityMean__________.sh``` file. Select the right ```.sh``` file according to your task.

2. Specify the input path in this config: ```--input_path __________```, where the Enhanced stack and files are located.

3. Specify the sam path in this config: ```--sam_path __________```, where the SAM masks are stored.

4. Specify the output path in this config: ```--output_path __________```, where all output with intemediate steps will be stored.

5. Specify the stack number in this config: ```--stack_number -2``` in this case the stack number is 2.

6. Specify the file number in this config: ```--file_name file4``` in this case the file number is 4.

7. Specify the threshold to remove small detections in this config: ```---remove_small_threshold 200``` in this case if the detection area is less than 200 px it will be removed.

8. To use post-processing set this config: ```--post_processing 1``` in this case post-processing will be applied, set to 0 to not use post-processing.

9. To save visualization set this config: ```--save_vis 1``` in this case the visualizations are saved and change to 0 if do not want to save vis.

```
CUDA_VISIBLE_DEVICES=1 python getSAMIntensityMean.py \
    --input_path /usr/mvl5/Images2/BIO2/Baskin_root-confocal/deniz/processed_roots_062023/02-15C_Columbia_Round1_Root1_pw7 \
    --sam_path /usr/mvl5/Images2/BIO2/Baskin_root-confocal/deniz/vis/02-15C_Columbia_Round1_Root1_pw7_CoTracker3_MicroSAM/SAMMasks \
    --output_path /usr/mvl5/Images2/BIO2/Baskin_root-confocal/deniz/vis/02-15C_Columbia_Round1_Root1_pw7_CoTracker3_MicroSAM \
    --stack_number '' \
    --file_name file1 \
    --remove_small_threshold 200 \
    --post_processing 0 \
    --save_vis 1
```

10. Run ```runGetSAMIntensityMean__________.sh``` file. Select the right ```.sh``` file according to your task.

</br>

## How to get peak and location from SAM Mean Intensity Values

1. Change the properties accordingly in ```runGetStatistics.sh``` file.

2. Specify the input path in this config: ```--input_path __________```, where the SAM Intensity Mean is located. Change it according to cell type.

3. To use post-processed result of SAM Intensity Mean set this config: ```--post_processing 1``` in this case post-processed result will be applied, set to 0 to not use post-processed result.

4. To save animated histogram set this config: ```--animated_histogram 1``` in this case the animated histogram will be saved, set to 0 to not save it.

```
CUDA_VISIBLE_DEVICES=1 python getStatisticsForAllStacksAndFile.py \
    --input_path /usr/mvl5/Images2/BIO2/Baskin_root-confocal/deniz/vis/02-15C_Columbia_Round1_Root1_pw7_CoTracker3_MicroSAM_Epidermis \
    --post_processing 1 \
    --animated_histogram 1
```

5. Run ```runGetStatistics.sh``` file.

6. The following code provided will loop though all stacks and files to generate results from the input path given step 2: 
```
  # Loop over all Enh folders
  for enh_folder in sorted(os.listdir(base_input_root)):
      enh_folder_path = os.path.join(base_input_root, enh_folder)
        
      if os.path.isdir(enh_folder_path) and enh_folder.startswith('Enh'):
        # Now loop over file2, file3, etc inside each Enh
        for file_folder in sorted(os.listdir(enh_folder_path)):
              file_folder_path = os.path.join(enh_folder_path, file_folder)
                
              if os.path.isdir(file_folder_path):
                print(f"Running for: Enh folder = {enh_folder}, File folder = {file_folder}")
                print(f"With: Post-processing = {args.post_processing}, animated histogram = {args.animated_histogram}")
                get_peak_and_location_from_sam_mean(args.input_path, enh_folder, file_folder, isPostProcessing = args.post_processing, 
                                                    isAnimatedHistogram = args.animated_histogram)
```

7. You can uncomment the following line to run it for a file in a stack (in this case file-1 in Stack-2):
```
CUDA_VISIBLE_DEVICES=1 python getStatistics.py \
    --input_path /usr/mvl5/Images2/BIO2/Baskin_root-confocal/deniz/vis/02-15C_Columbia_Round1_Root1_pw7_CoTracker3_MicroSAM_Epidermis \
    --stack_name Enh-2 \
    --file_name file1 \
    --post_processing 1 \
    --animated_histogram 1
```

</br>

## Running All Steps For A File In A Stack Sequentially

1. Change the properties accordingly in ```runAllStepsSequentian.sh``` file.

2. Change the parameters in the CONFIGURATION part accoring to your need here (the example is for STACK-2 File 1):
```
####### CONFIGURATION: change these only! #######
GPU_ID=0

# base paths
OUTPUT_BASE="/usr/mvl5/Images2/BIO2/Baskin_root-confocal/deniz/vis/02-15C_Columbia_Round1_Root1_pw7_All_Steps"

# common parameters
STACK_NAME="Enh-2"
FILE_NAME="file1"

# demoRoot.py params
IGNORE_FRAMES=0
X_LOC=150
Y_LOC=700
USE_SAM=0  # 1 to use SAM and 0 to use MicroSAM
SAVE_VIS=1

# getSAMIntensityMean.py params
STACK_NUMBER="-2" # without Enh prefix
REMOVE_SMALL_THRESHOLD=200
POST_PROC=1

# getStatistics.py params
ANIM_HIST=1

###############################################
```

3. Run ```runAllStepsSequentian.sh``` file.

4. It will output results of each step in sequential order:
```
echo "▶ 1) Running CoTrackerv3 + SAM"
CUDA_VISIBLE_DEVICES=$GPU_ID python demoRoot.py \
      --input_path  "$OUTPUT_BASE" \
      --output_path "$OUTPUT_BASE" \
      --stack_name  "$STACK_NAME" \
      --file_name   "$FILE_NAME" \
      --number_of_ignore_frames $IGNORE_FRAMES \
      --x_location  $X_LOC \
      --y_location  $Y_LOC \
      --use_sam     $USE_SAM \
      --save_vis    $SAVE_VIS \
      --backward_tracking \
      --offline

echo "▶ 2) Running SAM Intensity Mean + Post-Processing"
CUDA_VISIBLE_DEVICES=$GPU_ID python getSAMIntensityMean.py \
      --input_path             "$OUTPUT_BASE" \
      --sam_path               "$OUTPUT_BASE/SAMMasks" \
      --output_path            "$OUTPUT_BASE" \
      --stack_number           "$STACK_NUMBER" \
      --file_name              "$FILE_NAME" \
      --remove_small_threshold $REMOVE_SMALL_THRESHOLD \
      --post_processing        $POST_PROC \
      --save_vis               $SAVE_VIS

echo "▶ 3) Running Get Statistics"
CUDA_VISIBLE_DEVICES=$GPU_ID python getStatistics.py \
      --input_path         "$OUTPUT_BASE" \
      --stack_name         "$STACK_NAME" \
      --file_name          "$FILE_NAME" \
      --post_processing    $POST_PROC \
      --animated_histogram $ANIM_HIST

echo "✅ All steps completed."
```

</br>