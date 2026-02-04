##########################################################################################
######### For STACK-2 — RUN ONLY STEP 3 (with full logging & timing) #############
##########################################################################################

#!/usr/bin/env bash
set -Eeuo pipefail

####### CONFIGURATION: change these only! #######
GPU_ID=1

# Stack Number
STACK_NUMBER="2" 

# base paths
# type of the file, can be cortex, hair or no-hair
FILE_TYPE="Cortex"
lower_file_type=$(printf '%s' "$FILE_TYPE" | tr '[:upper:]' '[:lower:]')
INPUT_BASE="/usr/mvl5/Images2/BIO2/Baskin_root-confocal/deniz/vis/02-15C_Columbia_Round1_Root1_pw7_New_Pipeline_TT"
CSV_FILE="${INPUT_BASE}/Manual-Initial-Center-Points/Stack-${STACK_NUMBER}-file-${lower_file_type}-center-points.csv"
OUTPUT_PATH="${INPUT_BASE}/${FILE_TYPE}/"

# common parameters
STACK_NAME="Enh-${STACK_NUMBER}"
# number of frames to ignore, usually used for the stack-1
IGNORE_FRAMES=0  # For stack-1 ignore_frames = 350
# 1 to save vis and 0 to ignore visuals
SAVE_VIS=1
# 1 to start from last to first and 0 to start from first to last
# To traverse the files in reverse order set this config: ```REVERSE=1``` in this case the files would be traversed
#  in reverse order (from last to first frame, usefull for edipermal in the initial stacks) and change to 0 if you 
# want to traverse from first to last frame. 
REVERSE=0
###############################################

# ---------- Logging setup ----------
SCRIPT_START=$(date +%s)
RUN_STAMP=$(date +"%Y-%m-%d_%H-%M-%S")
LOG_DIR="$INPUT_BASE/_logs/$FILE_TYPE"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/${RUN_STAMP}_${STACK_NAME}_CoTracker.log"

# Stream everything to both terminal and log file
exec > >(tee -a "$LOG_FILE") 2>&1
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
      echo "GIT REPO ($DIR): $(git -C "$DIR" rev-parse --show-toplevel)"
      echo "GIT COMMIT ($DIR): $(git -C "$DIR" rev-parse --short HEAD)"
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
git_info_for "CoTrackerv3"
echo "LOG FILE   : $LOG_FILE"
echo "=============================================================================="
echo "Parameters:"
cat <<EOF
GPU_ID                : $GPU_ID
FILE_TYPE             : $FILE_TYPE
INPUT_BASE           : $INPUT_BASE
OUTPUT_PATH           : $OUTPUT_PATH
STACK_NAME            : $STACK_NAME
CSV_FILE              : $CSV_FILE

[rootCoTracker.py / STEP 3]
  IGNORE_FRAMES       : $IGNORE_FRAMES
  SAVE_VIS            : $SAVE_VIS
  REVERSE             : $REVERSE
EOF
echo "=============================================================================="
echo "# Steps 3 will run inside: CoTrackerv3-SAM"
echo "=============================================================================="

# ---------- Steps 3 ----------
pushd "CoTrackerv3-SAM" >/dev/null

run_step "3) CoTrackerv3" \
  env CUDA_VISIBLE_DEVICES="$GPU_ID" python rootCoTracker.py \
      --input_path  "$INPUT_BASE/TransverseSlice-Enh" \
      --csv_path  "$CSV_FILE" \
      --output_path "$OUTPUT_PATH" \
      --stack_name  "$STACK_NAME" \
      --number_of_ignore_frames $IGNORE_FRAMES \
      --save_vis    $SAVE_VIS \
      --reverse $REVERSE \
      --backward_tracking \
      --offline

popd >/dev/null

# ---------- Summary ----------
TOTAL=$(( $(date +%s) - SCRIPT_START ))
echo ""
echo "=============================================================================="
echo "Summary (hh:mm:ss):"
printf "  %-35s %s\n" "Step" "Duration"
printf "  %-35s %s\n" "----" "--------"
for item in "${STEP_TIMES[@]}"; do
  NAME="${item%%|*}"; SECS="${item##*|}"
  printf "  %-35s %s\n" "$NAME" "$(format_duration "$SECS")"
done
echo "------------------------------------------------------------------------------"
echo "  TOTAL RUN TIME                     $(format_duration "$TOTAL")"
echo "=============================================================================="
echo "✅ Step 3 completed."
