import argparse
import os
import cv2
import numpy as np
import re

from scipy.ndimage import binary_erosion, binary_fill_holes
from collections import deque
from scipy import ndimage as ndi


def getSAMMean(inputPath, samPath, outputPath, stackNumber, fileNumber, removeSmallObjectThreshold, isPostProcessing, low_ratio, high_ratio, saveVis):
    # Define the stackNumber, folderName, fileNumber, and isAnimatedHistogram
    folderName = 'Enh' + stackNumber + '/'
    
    # Get mean of SAM mask by overlaying it on PlantSeg (PS) result
    image_path = os.path.join(inputPath, 'PS' + stackNumber)
    sam_path   = os.path.join(samPath, folderName, fileNumber)

    output_main_folder = outputPath + '/'
    # Create the folder if it doesn't exist
    os.makedirs(output_main_folder, exist_ok=True)

    pp = 'PP' if isPostProcessing else ''

    # side-by-side comparison folder (left: no-PP, right: PP)
    output_compare_folder = os.path.join(
        output_main_folder, f'SAMMasksPSVisCompare{pp}', folderName, fileNumber
    )
    if saveVis:
        os.makedirs(output_compare_folder, exist_ok=True)

    flist = sorted([f for f in os.listdir(sam_path) if f.endswith('.png')])
    no_frame = len(flist)
    print(no_frame)

   # --- knobs ---
    warmup = 10                 # first N frames to build baseline (like your "first 10 frames")
    num_re = re.compile(r'\d+')

    # --- state ---
    prevImgRegion = None                # last non-empty mask after erosion+remove_small_objects
    prevSAM = None                      # previous accepted mask used by post-processing checks
    area_hist = deque(maxlen=10)        # rolling window of last 10 mean component areas
    fileMean = []

    def make_overlay(img_bgr, m_bool, alpha=0.5):
        # m_bool can be bool or uint8; convert to 0/255 without mutating original
        m_u8 = (m_bool.astype(np.uint8) * 255) if m_bool.dtype == np.bool_ else m_bool.astype(np.uint8)
        color = np.zeros_like(img_bgr)
        color[:, :, 2] = m_u8  # red channel
        return cv2.addWeighted(color, alpha, img_bgr, 1.0, 0.0)


    for i in range(no_frame):
        # --- read inputs ---
        samImg = cv2.imread(os.path.join(sam_path, flist[i]), cv2.IMREAD_GRAYSCALE)
        number = int(num_re.search(flist[i]).group())
        new_filename = f"PS{number:05}.png"
        img = cv2.imread(os.path.join(image_path, new_filename))
        img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # --- pre-filtering (ALWAYS) ---
        mask = (samImg > 0)
        mask = binary_erosion(mask, structure=np.ones((3, 3), dtype=np.uint8)).astype(bool)
        # mask = remove_small_objects(mask, min_size=removeSmallObjectThreshold, connectivity=2)

        # fallback to last non-empty region (ALWAYS)
        if not mask.any() and prevImgRegion is not None:
            mask = prevImgRegion.copy()
        elif mask.any():
            prevImgRegion = mask.copy()

        # snapshot BEFORE post-processing for left panel
        mask_no_pp = mask.copy()

        # --- POST-PROCESSING (guarded) ---
        if isPostProcessing:
            labeled, nfeat = ndi.label(mask, structure=np.ones((3,3), dtype=np.uint8))

            if nfeat > 0:
                # sizes[k] = number of pixels for label k; sizes[0] is background
                sizes = np.bincount(labeled.ravel())
                sizes[0] = 0  # ignore background
                keep_label = sizes.argmax()            # label with largest area
                mask = (labeled == keep_label)         # keep only the largest component (boolean mask)
                mean_area_current = float(sizes[keep_label])
            else:
                mean_area_current = 0.0

            if i < warmup:
                if mean_area_current > 0:
                    area_hist.append(mean_area_current)
                if 5 < i < warmup:  # i in [6..9]
                    prevSAM = mask.copy()
            else:
                generalSAMAreaMean = float(np.mean(area_hist)) if len(area_hist) else 0.0
                too_small = mean_area_current < low_ratio/100  * generalSAMAreaMean
                too_big   = mean_area_current > high_ratio/100 * generalSAMAreaMean
                outlier   = too_small or too_big or (mean_area_current == 0.0)

                if outlier and prevSAM is not None:
                    mask = prevSAM.copy()
                else:
                    prevSAM = mask.copy()
                    if mean_area_current > 0:
                        area_hist.append(mean_area_current)

            # (optional) hole fill after selecting the largest blob
            mask = binary_fill_holes(mask).astype(bool)

        # --- intensity mean ---
        mean_value = float(img_gray[mask].mean()) if mask.any() else 0.0
        fileMean.append(mean_value)

        # --- visualization: side-by-side (left=no-PP, right=PP) ---
        if saveVis:
            left_overlay  = make_overlay(img, mask_no_pp)
            right_overlay = make_overlay(img, mask)

            # optional labels
            cv2.putText(left_overlay,  "No PP", (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2, cv2.LINE_AA)
            cv2.putText(right_overlay, "PP",    (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2, cv2.LINE_AA)

            panel = np.concatenate([left_overlay, right_overlay], axis=1)
            # optional separator line
            h = panel.shape[0]; w_left = left_overlay.shape[1]
            cv2.line(panel, (w_left, 0), (w_left, h), (128,128,128), 1)

            out_path = os.path.join(output_compare_folder, new_filename)
            cv2.imwrite(out_path, panel)

    # save means
    output_means_folder = os.path.join(output_main_folder, f'SAMIntensityMean{pp}', folderName, fileNumber)
    os.makedirs(output_means_folder, exist_ok=True)
    textFileName = os.path.join(output_means_folder, fileNumber + '_means.txt')
    with open(textFileName, 'w') as f:
        for mv in fileMean:
            f.write(f"{mv}\n")
    print(textFileName)



if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input_path",
        default="./assets/input.mp4",
        help="path to input folder",
    )

    parser.add_argument(
        "--sam_path",
        default="./assets/input.mp4",
        help="path to input SAM folder",
    )

    parser.add_argument(
        "--output_path",
        default="./assets/output.mp4",
        help="path to output folder",
    )

    parser.add_argument(
        "--stack_number",
        default="-11/",
        help="number of stack without using Enh",
    )

    parser.add_argument(
        "--file_name",
        default="file1",
        help="name of a file",
    )

    parser.add_argument(
        "--remove_small_threshold",
        type=int,
        default=200,
        help="Remove small blobs below the given threshold",
    )

    parser.add_argument(
        "--post_processing",
        type=int,
        default=1,
        help="1 to do post processing and 0 to not do post processing",
    )

    parser.add_argument(
        "--low_ratio",
        type=int,
        default=70,
        help="For post-processing if the mean of current is lower than this ratio ignore the frame and replace it with previous",
    )

    parser.add_argument(
        "--high_ratio",
        type=int,
        default=130,
        help="For post-processing if the mean of current is higher than this ratio ignore the frame and replace it with previous",
    )

    parser.add_argument(
        "--save_vis",
        type=int,
        default=1,
        help="1 to save vis and 0 to ignore visuals ",
    )

    args = parser.parse_args()

    getSAMMean(args.input_path, args.sam_path, args.output_path, args.stack_number, args.file_name, 
               args.remove_small_threshold, args.post_processing, args.low_ratio, args.high_ratio, args.save_vis)
