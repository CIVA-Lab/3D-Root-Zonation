##########################################################################################
######### Running all steps in sequentian order ##########
##########################################################################################

##########################################################################################
######### For STACK-2  ##########
##########################################################################################

#!/usr/bin/env bash
set -Eeuo pipefail

##########################################################################################
######### Running steps 4–6 in sequential order (with full logging & timing) #############
##########################################################################################

####### CONFIGURATION: change these only! #######
GPU_ID=1

STACK="2"
FILE_NUMBER="1"

# base paths
FILE_TYPE="Cortex"
INPUT_BASE="/usr/mvl5/Images2/BIO2/Baskin_root-confocal/deniz/vis/02-15C_Columbia_Round1_Root1_pw7_New_Pipeline"
OUTPUT_PATH="${INPUT_BASE}/${FILE_TYPE}/"
TXT_PATH_MAIN="${INPUT_BASE}/${FILE_TYPE}/CenterPoints"

# derived/common parameters
STACK_NAME="Enh-$STACK"
FILE_NAME="file-$FILE_NUMBER"
# center points of a file which is the output of CoTracker3
TXT_PATH="${TXT_PATH_MAIN}/${STACK_NAME}/${FILE_NAME}-center-points.txt"

#### Step 4: rootSAM.py params
# number of frames to ignore
IGNORE_FRAMES=350 # For stack-1 ignore_frames = 350
# 1 to use SAM and 0 to use MicroSAM model
USE_SAM=1            # 1 = SAM, 0 = MicroSAM
# 1 to save vis and 0 to ignore visuals
SAVE_VIS=0
# 1 to start from last to first and 0 to start from first to last 
REVERSE=0

##### Step 5: getSAMIntensityMean.py params
STACK_NUMBER="-$STACK"   # without Enh prefix
# Remove small blobs below the given threshold
REMOVE_SMALL_THRESHOLD=200
# 1 to do post processing and 0 to not do post processing
POST_PROC=1
# For post-processing if the mean of current is lower than this ratio ignore the frame and replace it with previous
LOW_RATIO=70
# For post-processing if the mean of current is higher than this ratio ignore the frame and replace it with previous
HIGH_RATIO=130 # deafult 130 , stack-5=200, stack-6=150, hair-stack-1, 10=200
# 1 to save vis and 0 to ignore visuals
SAVE_VIS_PP=1

#### Step 6: getStatistics.py params
# 1 to save animated histogram and 0 to ignore
ANIM_HIST=1
###############################################

# ---------- Logging setup ----------
SCRIPT_START=$(date +%s)
RUN_STAMP=$(date +"%Y-%m-%d_%H-%M-%S")
LOG_DIR="$INPUT_BASE/_logs/$FILE_TYPE"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/${RUN_STAMP}_${STACK_NAME}_${FILE_NAME}.log"

# Stream everything to both terminal and log file
exec > >(tee -a "$LOG_FILE") 2>&1

# Make Python flush immediately so logs appear in real time
export PYTHONUNBUFFERED=1

# Error trap for unexpected failures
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

git_info_for () {
  local DIR="$1"
  if [ -d "$DIR" ]; then
    if git -C "$DIR" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
      echo "GIT REPO    ($DIR): $(git -C "$DIR" rev-parse --show-toplevel)"
      echo "GIT BRANCH  ($DIR): $(git -C "$DIR" rev-parse --abbrev-ref HEAD)"
      echo "GIT COMMIT  ($DIR): $(git -C "$DIR" rev-parse --short HEAD)"
      echo "GIT CHANGES ($DIR): $(git -C "$DIR" status --porcelain | wc -l) unstaged/staged change(s)"
    fi
  fi
}

# ---------- Header: record run context & parameters ----------
echo "=============================================================================="
echo "RUN START  : $(date '+%Y-%m-%d %H:%M:%S %Z')"
echo "HOST       : $(hostname)"
echo "CWD        : $(pwd)"
echo "BASH       : $BASH_VERSION"
git_info_for "."
git_info_for "CoTrackerv3-SAM"
echo "LOG FILE   : $LOG_FILE"
echo "=============================================================================="
echo "Parameters:"
cat <<EOF
GPU_ID                   : $GPU_ID
INPUT_BASE              : $INPUT_BASE
STACK                    : $STACK
FILE_NUMBER              : $FILE_NUMBER
STACK_NAME               : $STACK_NAME
FILE_NAME                : $FILE_NAME
TXT_PATH                 : $TXT_PATH

[Step 4: rootSAM.py]
  IGNORE_FRAMES          : $IGNORE_FRAMES
  USE_SAM                : $USE_SAM
  SAVE_VIS               : $SAVE_VIS
  REVERSE                : $REVERSE

[Step 5: getSAMIntensityMean.py]
  STACK_NUMBER           : $STACK_NUMBER
  REMOVE_SMALL_THRESHOLD : $REMOVE_SMALL_THRESHOLD
  POST_PROC              : $POST_PROC
  LOW_RATIO              : $LOW_RATIO
  HIGH_RATIO             : $HIGH_RATIO
  SAVE_VIS_PP            : $SAVE_VIS_PP

[Step 6: getStatistics.py]
  ANIM_HIST              : $ANIM_HIST
EOF
echo "=============================================================================="
echo "# Steps 4-6 will run inside: CoTrackerv3-SAM"
echo "=============================================================================="

# ---------- Preflight checks ----------
if [ ! -d "CoTrackerv3-SAM" ]; then
  echo "❌ Repo directory 'CoTrackerv3-SAM' not found"; exit 2
fi

if [ ! -f "$TXT_PATH" ]; then
  echo "❌ Center-points TXT not found: $TXT_PATH"; exit 3
fi

# Helpful directories existence (don’t hard-fail, just warn)
for d in "$INPUT_BASE/TransverseSlice-Enh" "$INPUT_BASE/TransverseSlice-PS" "$INPUT_BASE/SAMMasks"; do
  if [ ! -d "$d" ]; then
    echo "⚠️  Warning: expected directory missing (may be created during run): $d"
  fi
done

# ---------- Steps 4–6 ----------
pushd "CoTrackerv3-SAM" >/dev/null

run_step "4) SAM (rootSAM.py)" \
  env CUDA_VISIBLE_DEVICES="$GPU_ID" python rootSAM.py \
      --input_path              "$INPUT_BASE/TransverseSlice-Enh" \
      --center_points_path      "$TXT_PATH" \
      --output_path             "$OUTPUT_PATH" \
      --stack_name              "$STACK_NAME" \
      --file_name               "$FILE_NAME" \
      --number_of_ignore_frames $IGNORE_FRAMES \
      --use_sam                 $USE_SAM \
      --save_vis                $SAVE_VIS \
      --reverse                 $REVERSE

run_step "5) SAM Intensity Mean + Post-Processing (getSAMIntensityMean.py)" \
  env CUDA_VISIBLE_DEVICES="$GPU_ID" python getSAMIntensityMean.py \
      --input_path              "$INPUT_BASE/TransverseSlice-PS" \
      --sam_path                "$OUTPUT_PATH/SAMMasks" \
      --output_path             "$OUTPUT_PATH" \
      --stack_number            "$STACK_NUMBER" \
      --file_name               "$FILE_NAME" \
      --remove_small_threshold  $REMOVE_SMALL_THRESHOLD \
      --post_processing         $POST_PROC \
      --low_ratio               $LOW_RATIO \
      --high_ratio              $HIGH_RATIO \
      --save_vis                $SAVE_VIS_PP

run_step "6) Get Statistics (getStatistics.py)" \
  env CUDA_VISIBLE_DEVICES="$GPU_ID" python getStatistics.py \
      --input_path              "$OUTPUT_PATH" \
      --stack_name              "$STACK_NAME" \
      --file_name               "$FILE_NAME" \
      --post_processing         $POST_PROC \
      --animated_histogram      $ANIM_HIST

popd >/dev/null

# ---------- Summary ----------
TOTAL=$(( $(date +%s) - SCRIPT_START ))
echo ""
echo "=============================================================================="
echo "Summary (hh:mm:ss):"
printf "  %-45s %s\n" "Step" "Duration"
printf "  %-45s %s\n" "----" "--------"
for item in "${STEP_TIMES[@]}"; do
  NAME="${item%%|*}"; SECS="${item##*|}"
  printf "  %-45s %s\n" "$NAME" "$(format_duration "$SECS")"
done
echo "------------------------------------------------------------------------------"
echo "  TOTAL RUN TIME                               $(format_duration "$TOTAL")"
echo "=============================================================================="
echo "✅ All steps completed."
