##########################################################################################
######### Running all steps in sequentian order ##########
##########################################################################################

##########################################################################################
######### For STACK-2 ##########
##########################################################################################


#!/usr/bin/env bash
set -Eeuo pipefail

##########################################################################################
######### Running all steps in sequential order (with full logging & timing) #############
##########################################################################################

####### CONFIGURATION: change these only! #######
GPU_ID=1

# common parameters
STACK_NUMBER="2"

BASE_DIR="/usr/mvl5/Images2/BIO2/Baskin_root-confocal/umass_data/Epidermal images/15C/Columbia/Round 1/Oct_11_15C_Col_rd1_rt1/pwr 7/h5"

RAW_DATASET="${BASE_DIR}/Oct_11_15C_Col_rt1-${STACK_NUMBER} pwr 7.h5"
PRED_DATASET="${BASE_DIR}/generic_confocal_3D_unet/Oct_11_15C_Col_rt1-${STACK_NUMBER} pwr 7_predictions.h5"

# output path
OUTPUT_BASE="/usr/mvl5/Images2/BIO2/Baskin_root-confocal/deniz/vis/02-15C_Columbia_Round1_Root1_pw7_New_Pipeline_TT"

##### getRootTransverseSlices.py params #####
# Remove small blobs below the given threshold
MIN_BLOB_AREA=5000
# Size of the disk used for closing morphology
DISK_SIZE=40
# Ratio to save slices in percentage
RATIO_TO_SAVE_SLICE=60  # FOR PS-1, PS-2, PS-3, PS-8, PS-9 = 60, PS-4 = 70, PS-5, PS-6, PS-7, PS-10, PS-11 = 80
# 1 to crop slice and 0 to ignore cropping
CROP_SLICE=0
# crop height to crop slice from center
CROP_HEIGHT=750
#1 to save vis and 0 to ignore visuals
SLICE_SAVE_VIS=1

##### getEnhancedSlice.py params #####
# The limit to look to remove the noise in the slice
LIMIT=5
###############################################

# ---------- Logging setup ----------
SCRIPT_START=$(date +%s)
RUN_STAMP=$(date +"%Y-%m-%d_%H-%M-%S")
LOG_DIR="$OUTPUT_BASE/_logs"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/${RUN_STAMP}_stack${STACK_NUMBER}.log"

# Stream everything to both terminal and log file
exec > >(tee -a "$LOG_FILE") 2>&1

# Make Python flush immediately so logs appear in real time
export PYTHONUNBUFFERED=1

# Error trap for unexpected failures outside run_step
on_error() {
  echo ""
  echo "[${RUN_STAMP}] ❌ Aborted on line $1 while running: $BASH_COMMAND"
}
trap 'on_error $LINENO' ERR

# Duration pretty-printer
format_duration () {
  local SECS=$1
  printf "%02d:%02d:%02d" $((SECS/3600)) $(((SECS%3600)/60)) $((SECS%60))
}

# Step wrapper: runs a command, times it, and logs a status line
declare -a STEP_TIMES=()
run_step () {
  local NAME="$1"; shift
  echo ""
  echo "──────────────────────────────────────────────────────────────────────────────"
  echo "▶ ${NAME}"
  echo "Started at: $(date '+%Y-%m-%d %H:%M:%S %Z')"
  local START=$(date +%s)

  set +e
  "$@"
  local STATUS=$?
  set -e

  local END=$(date +%s)
  local DURATION=$((END - START))
  if (( STATUS == 0 )); then
    echo "⏱ ${NAME} completed in $(format_duration ${DURATION})"
    STEP_TIMES+=("${NAME}|${DURATION}")
  else
    echo "✖ ${NAME} failed after $(format_duration ${DURATION}) (exit ${STATUS})"
    exit ${STATUS}
  fi
}

# ---------- Header: record run context & parameters ----------
echo "=============================================================================="
echo "RUN START  : $(date '+%Y-%m-%d %H:%M:%S %Z')"
echo "HOST       : $(hostname)"
echo "CWD        : $(pwd)"
echo "BASH       : $BASH_VERSION"
if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  echo "GIT REPO   : $(git rev-parse --show-toplevel)"
  echo "GIT COMMIT : $(git rev-parse --short HEAD)"
fi
echo "LOG FILE   : $LOG_FILE"
echo "=============================================================================="
echo "Parameters:"
cat <<EOF
GPU_ID                : $GPU_ID
RAW_DATASET           : $RAW_DATASET
PRED_DATASET          : $PRED_DATASET
OUTPUT_BASE           : $OUTPUT_BASE
STACK_NUMBER          : $STACK_NUMBER

[getRootTransverseSlices.py]
  MIN_BLOB_AREA       : $MIN_BLOB_AREA
  DISK_SIZE           : $DISK_SIZE
  RATIO_TO_SAVE_SLICE : $RATIO_TO_SAVE_SLICE
  CROP_SLICE          : $CROP_SLICE
  CROP_HEIGHT         : $CROP_HEIGHT
  SLICE_SAVE_VIS      : $SLICE_SAVE_VIS

[getEnhancedSlice.py]
  LIMIT               : $LIMIT
EOF
echo "=============================================================================="
echo "# Steps 1 and 2 only need to run once per stack."
echo "# When processing additional files in the same stack, comment out those steps."
echo "=============================================================================="

##########################################################################################
######### For STACK-2 ##########
##########################################################################################

# 1) Get Root Transverse Slices
run_step "1) Get Root Transverse Slices" \
  env CUDA_VISIBLE_DEVICES="$GPU_ID" python getRootTransverseSlices.py \
    --raw_input_path  "$RAW_DATASET" \
    --pred_input_path  "$PRED_DATASET" \
    --output_path "$OUTPUT_BASE" \
    --stack_number "$STACK_NUMBER" \
    --min_blob_area $MIN_BLOB_AREA \
    --disk_size $DISK_SIZE \
    --ratio_to_save_slice $RATIO_TO_SAVE_SLICE \
    --crop_slice $CROP_SLICE \
    --crop_height $CROP_HEIGHT \
    --save_vis $SLICE_SAVE_VIS

# 2) Get Enhanced Slice
run_step "2) Get Enhanced Slice" \
  env CUDA_VISIBLE_DEVICES="$GPU_ID" python getEnhancedSlice.py \
    --input_path  "$OUTPUT_BASE" \
    --output_path "$OUTPUT_BASE" \
    --stack_number "$STACK_NUMBER" \
    --limit $LIMIT

# ---------- Summary ----------
TOTAL=$(( $(date +%s) - SCRIPT_START ))
echo ""
echo "=============================================================================="
echo "Summary (hh:mm:ss):"
printf "  %-30s %s\n" "Step" "Duration"
printf "  %-30s %s\n" "----" "--------"
for item in "${STEP_TIMES[@]}"; do
  NAME="${item%%|*}"; SECS="${item##*|}"
  printf "  %-30s %s\n" "$NAME" "$(format_duration "$SECS")"
done
echo "------------------------------------------------------------------------------"
echo "  TOTAL RUN TIME                  $(format_duration "$TOTAL")"
echo "=============================================================================="
echo "✅ All steps completed."
