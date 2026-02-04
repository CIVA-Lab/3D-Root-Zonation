import os
import cv2
import torch
import argparse
import numpy as np
import re
from pathlib import Path

from segment_anything import SamPredictor, sam_model_registry
from tqdm import tqdm

DEFAULT_DEVICE = (
    "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
)

def read_frames_from_directory(directory_path, skip_frames=0):
    frames = []
    fileName =[]
    frame_count = 0  # Counter for the total number of frames processed

    # Step 1: Get the list of image files in the directory
    for filename in sorted(os.listdir(directory_path)):
        file_path = os.path.join(directory_path, filename)

        # Step 2: Check if the file is an image
        if filename.endswith(('.png', '.jpg', '.jpeg')):  # Adjust as needed
            # Read the image frame
            frame = cv2.imread(file_path)
            if frame is not None:
                # Convert frame from BGR to RGB
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                # Step 3: Skip the first 'skip_frames' frames
                if frame_count >= skip_frames:
                    frames.append(rgb_frame)
                    fileName.append(filename)
                frame_count += 1  # Increment the frame counter
            else:
                print(f"Error reading {file_path}")

    # Step 4: Convert list of frames to a NumPy array
    if frames:
        return np.stack(frames), frames, fileName
    else:
        print("No frames found in the specified directory after skipping.")
        return None, None


def read_frames_from_directory_reverse(directory_path, skip_frames=0):
    # 1) get all image files sorted ascending
    all_files = sorted(os.listdir(directory_path))
    image_files = [
        f for f in all_files
        if f.lower().endswith(('.png', '.jpg', '.jpeg'))
    ]

    # 2) drop the first skip_frames
    image_files = image_files[skip_frames:]

    # 3) reverse the rest
    image_files = image_files[::-1]

    frames = []
    fileNames = []

    # 4) read in that reversed order
    for filename in image_files:
        path = os.path.join(directory_path, filename)
        img = cv2.imread(path)
        if img is None:
            print(f"Error reading {path}")
            continue

        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        frames.append(rgb)
        fileNames.append(filename)

    if not frames:
        print("No frames found after skipping.")
        return None, None, None

    return np.stack(frames), frames, fileNames

def load_frame_points(txt_path):
    """
    Returns:
      frames      : np.ndarray[int]  shape (N,)
      xs_int      : np.ndarray[int]  shape (N,)
      ys_int      : np.ndarray[int]  shape (N,)
      sam_points  : dict[int -> np.ndarray[int32,(1,2)]], e.g. {193: [[147, 698]], ...}
    """
    # load 3 columns: frame, x, y (whitespace-delimited)
    data = np.loadtxt(txt_path, dtype=float)              # shape (N,3)
    if data.ndim == 1:                                    # edge case: single row
        data = data[None, :]

    frame_numbers = data[:, 0].round().astype(int)               # frame index as int
    xs_int = np.rint(data[:, 1]).astype(int)              # round to nearest int
    ys_int = np.rint(data[:, 2]).astype(int)

    # Build a dict for convenient SAM usage per frame:
    # For SAM, point_coords is [[x, y]] in pixel coords.
    sam_points = {
        f: np.array([[x, y]], dtype=np.int32)
        for f, x, y in zip(frame_numbers, xs_int, ys_int)
    }

    return frame_numbers, xs_int, ys_int, sam_points

def extract_frame_number(fname: str) -> int:
    """
    Robustly extract the trailing number before extension.
    e.g. 'img00078.png' -> 78, 'frame_00123.jpg' -> 123
    """
    m = re.search(r'(\d+)(?=\.[^.]+$)', fname)
    if not m:
        raise ValueError(f"Could not parse frame number from filename: {fname}")
    return int(m.group(1))


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    
    parser.add_argument(
        "--input_path",
        default="./assets/input.mp4",
        help="path to input folder",
    )

    parser.add_argument(
        "--center_points_path",
        default="./assets/input.mp4",
        help="path to center points txt file",
    )

    parser.add_argument(
        "--output_path",
        default="./assets/output.mp4",
        help="path to output folder",
    )
    
    parser.add_argument(
        "--stack_name",
        default="./assets/stack.mp4",
        help="stack name",
    )

    parser.add_argument(
        "--file_name",
        default="./assets/file.png",
        help="file name",
    )

    parser.add_argument(
        "--number_of_ignore_frames", 
        type=int, 
        default=0, 
        help="number of frames to ignore",
    )

    parser.add_argument(
        "--use_sam",
        type=int,
        default=1,
        help="1 to use SAM and 0 to use MicroSAM model ",
    )

    parser.add_argument(
        "--save_vis",
        type=int,
        default=1,
        help="1 to save vis and 0 to ignore visuals ",
    )

    parser.add_argument(
        "--reverse",
        type=int,
        default=0,
        help="1 to start from last to first and 0 to start from first to last ",
    )

    args = parser.parse_args()

    image_path_all = args.input_path + '/' + args.stack_name + '/'

    if args.reverse:
        [video, frames, fileNames] = read_frames_from_directory_reverse(image_path_all, args.number_of_ignore_frames)
    else: 
        [video, frames, fileNames] = read_frames_from_directory(image_path_all, args.number_of_ignore_frames)

    print("PyTorch version:", torch.__version__)
    print("CUDA is available:", torch.cuda.is_available())
    print("Save visualization:", args.save_vis)

    # setup sam model
    sam_model = 'vit_l'

    # use SAM or MicroSAM model
    if args.use_sam:
        sam_checkpoint = os.path.join('./sam_weights', 'sam_vit_l_0b3195.pth')
    else:
        sam_checkpoint = os.path.join('./micro_sam_weights', 'vit_l.pt')

    sam = sam_model_registry[sam_model](checkpoint=sam_checkpoint).cuda()
    sam_predictor = SamPredictor(sam)

    frame_numbers, xs_int, ys_int, sam_points = load_frame_points(args.center_points_path)

    output_main_folder = args.output_path + '/'
    # Create the folder if it doesn't exist
    os.makedirs(output_main_folder, exist_ok=True)

    # Specify the folder path where you want to save the binary mask
    output_sam_mask_folder =  output_main_folder  +  'SAMMasks/' + args.stack_name + '/' + args.file_name + '/'
    # Create the folder if it doesn't exist
    os.makedirs(output_sam_mask_folder, exist_ok=True)

    if args.save_vis:
        # Specify the folder path where you want to save the binary mask
        output_sam_mask_vis_folder =  output_main_folder  +  'SAMMasksVis/' + args.stack_name + '/' + args.file_name + '/'
        # Create the folder if it doesn't exist
        os.makedirs(output_sam_mask_vis_folder, exist_ok=True)

    prev_pt = None

    for i, frame in tqdm(enumerate(frames), total=len(frames), desc="Processing center points"):
        fileName = fileNames[i]

        # get numeric frame index from filename
        numeric_part = extract_frame_number(fileName)

        # fetch point for this frame: shape should be (1,2) like [[x,y]]
        pt = sam_points.get(numeric_part)  # None if missing

        if pt is None:
            if prev_pt is None:
                # No previous point to fall back to — safest is to skip
                print(f"No point for frame {numeric_part} and no previous point; skipping.")
                continue
            else:
                # fallback to previous point
                print(f"No point for frame {numeric_part}; using previous point {prev_pt.tolist()}.")
                pt = prev_pt
        else:
            # got a valid point; remember it
            prev_pt = pt

        # print(f"Frame {numeric_part}: point {pt.tolist()}")

        input_point = np.array(pt)
        input_label = np.array([1])

        if sam_predictor is not None:
            sam_predictor.set_image(frames[i])

            masks, scores, logits = sam_predictor.predict(
                point_coords=input_point,
                point_labels=input_label,
                multimask_output=False,
            )

            # get max mask
            mask = masks[0].astype(np.uint8)
            mask *= 255

            sam_mask_file_path = os.path.join(output_sam_mask_folder, fileNames[i])  # Adjust as needed
            # Save the binary mask as a PNG image
            cv2.imwrite(sam_mask_file_path, mask)

            if args.save_vis:
                #save vis of dilated mask
                # Convert binary mask to 3 channels (for coloring)
                colored_sam_mask = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)

                # Apply a color to the mask (e.g., red). The color is in BGR format.
                colored_sam_mask[:, :, 0] = 0  # Zero out the blue channel
                colored_sam_mask[:, :, 1] = 0  # Zero out the green channel
                colored_sam_mask[:, :, 2] = mask  # Set red channel to 255

                # Overlay the colored mask on the image
                alpha = 0.5  # Transparency factor. 0 is fully transparent, 1 is fully opaque.
                overlay_sam = cv2.addWeighted(colored_sam_mask, alpha, frames[i], 1, 0)
                sam_mask_file_vis_path = os.path.join(output_sam_mask_vis_folder, fileNames[i])  # Adjust as needed
                cv2.imwrite(sam_mask_file_vis_path, overlay_sam)
        