# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import os
import cv2
import torch
import argparse
import numpy as np
import pandas as pd
import re

from PIL import Image
from cotracker.utils.visualizer import Visualizer, read_video_from_path
from cotracker.predictor import CoTrackerPredictor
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

# --- Build frame IDs from file names (last number in each name) ---
def extract_frame_id(name: str):
    # Use the last numeric run in the filename; fallback to None if none found
    m = re.findall(r'\d+', os.path.basename(name))
    return int(m[-1]) if m else None


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    
    parser.add_argument(
        "--input_path",
        default="./assets/input.mp4",
        help="path to input folder",
    )

    parser.add_argument(
        "--csv_path",
        default="./assets/input.mp4",
        help="path to center points",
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
        "--number_of_ignore_frames", 
        type=int, 
        default=0, 
        help="number of frames to ignore",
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

    parser.add_argument(
        "--checkpoint",
        default="./checkpoints/scaled_offline.pth",
        help="CoTracker model parameters",
    )

    parser.add_argument(
        "--backward_tracking",
        action="store_true",
        help="Compute tracks in both directions, not only forward",
    )

    parser.add_argument(
        "--use_v2_model",
        action="store_true",
        help="Pass it if you wish to use CoTracker2, CoTracker++ is the default now",
    )

    parser.add_argument(
        "--offline",
        action="store_true",
        help="Pass it if you would like to use the offline model, in case of online don't pass it",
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

    height, width = video[0].shape[:2]
    video = torch.from_numpy(video).permute(0, 3, 1, 2)[None].float()

    if args.checkpoint is not None:
        if args.use_v2_model:
            model = CoTrackerPredictor(checkpoint=args.checkpoint, v2=args.use_v2_model)
        else:
            if args.offline:
                window_len = 60
            else:
                window_len = 16
            model = CoTrackerPredictor(
                checkpoint=args.checkpoint,
                v2=args.use_v2_model,
                offline=args.offline,
                window_len=window_len,
            )
    else:
        model = torch.hub.load("facebookresearch/co-tracker", "cotracker3_offline")

    
    # --- Load CSV robustly (works whether there is a header or not) ---
    try:
        df = pd.read_csv(args.csv_path)  # try with header
        cols = {c.lower().strip(): c for c in df.columns}
        # Map expected names; fall back if different header names are used
        x_col = cols.get('x_loc') or cols.get('x') or list(df.columns)[1]
        y_col = cols.get('y_loc') or cols.get('y') or list(df.columns)[2]
    except Exception:
        # No header case: first col = file id, second = x, third = y
        df = pd.read_csv(args.csv_path, header=None, names=['file','x_loc','y_loc'])
        x_col, y_col = 'x_loc', 'y_loc'

    # --- Force x/y to integers (round then cast) ---
    df[x_col] = pd.to_numeric(df[x_col], errors='coerce').round().fillna(0).astype(np.int32)
    df[y_col] = pd.to_numeric(df[y_col], errors='coerce').round().fillna(0).astype(np.int32)

    # --- Build queries: [0., x, y] for each row ---
    xy_int = df[[x_col, y_col]].to_numpy(dtype=np.int32)      # (N, 2) integers
    zeros  = np.zeros((xy_int.shape[0], 1), dtype=np.float32) # keep tensor float for model
    q_np   = np.concatenate([zeros, xy_int.astype(np.float32)], axis=1)  # (N, 3)

    queries = torch.from_numpy(q_np).to(DEFAULT_DEVICE)  # float32 tensor on device

    # Optional CUDA guard (to(DEFAULT_DEVICE) already handles this if it's 'cuda')
    if torch.cuda.is_available():
        queries = queries.cuda()

    # Your existing code
    model = model.to(DEFAULT_DEVICE)
    video = video.to(DEFAULT_DEVICE)

    print("Queries to CoTracker:", queries)

    pred_tracks, pred_visibility = model(video, queries=queries[None], backward_tracking=args.backward_tracking)

    # Convert the tensor to a NumPy array
    pred_tracks_np = pred_tracks.detach().cpu().numpy()

    # # Flatten the 4D array to a 2D array
    flattened_array = pred_tracks_np.reshape(-1, 2)

    print("Length of flattened array:", len(flattened_array))

    num_rows = queries.shape[0]   # e.g., 11

    output_main_folder = args.output_path + '/'
    # Create the folder if it doesn't exist
    os.makedirs(output_main_folder, exist_ok=True)

    center_point_out_dir = output_main_folder + "/CenterPoints/" + args.stack_name + "/"
    os.makedirs(center_point_out_dir, exist_ok=True)

    total = flattened_array.shape[0]
    assert total % num_rows == 0, f"Length {total} not divisible by num_rows={num_rows}"
    num_frames = total // num_rows

    # Ensure fileNames length matches frames (trim or pad sequentially if needed)
    if len(fileNames) != num_frames:
        # Keep aligned length; you can choose to raise an error instead
        print(f"Warning: len(fileNames)={len(fileNames)} != num_frames={num_frames}. "
            f"Using first {min(len(fileNames), num_frames)} entries and filling the rest sequentially.")
    names = list(fileNames)[:num_frames]
    # pad if needed
    if len(names) < num_frames:
        names += [f"frame_{i:06d}" for i in range(len(names), num_frames)]

    frame_ids = [extract_frame_id(n) for n in names]
    frame_ids = [fid if fid is not None else i for i, fid in enumerate(frame_ids)]
    frame_ids = np.asarray(frame_ids, dtype=np.int32)  # shape: (num_frames,)

    # --- Save flattened_array with frame numbers ---
    # Order in flattened_array is: [frame0 rows 0..Q-1, frame1 rows 0..Q-1, ...]
    frame_col_repeated = np.repeat(frame_ids, num_rows)              # (num_frames * num_rows,)
    flat_with_frame = np.column_stack([frame_col_repeated, flattened_array])  # (T*Q, 3)

    np.savetxt(
        os.path.join(center_point_out_dir, "flattened-center-points.txt"),
        flat_with_frame,
        fmt=["%d", "%.6f", "%.6f"],  # set to ["%d","%d","%d"] if you want integers
        delimiter="\t",
    )  # no header

    # --- Save one file per row (row 1..num_rows), each across all frames ---
    for q in range(num_rows):
        xy_q = flattened_array[q::num_rows]                 # (num_frames, 2) for row q
        out_q = np.column_stack([frame_ids, xy_q])          # (num_frames, 3): [frame, x, y]
        np.savetxt(
            os.path.join(center_point_out_dir, f"file-{q+1}-center-points.txt"),
            out_q,
            fmt=["%d", "%.6f", "%.6f"],  # change to ints if needed
            delimiter="\t",
        )  # no header

    print(f"Saved:\n- {os.path.join(center_point_out_dir, 'flattened-center-points.txt')}\n"
        f"- {num_rows} per-row files (file-1-center-points.txt ... file-{num_rows}-center-points.txt)")

    if args.save_vis:
        # Specify the folder path where you want to save the binary mask
        output_vis_video_folder =  output_main_folder  +  'CoTrackerVideo/' + args.stack_name + '/'
        # Create the folder if it doesn't exist
        os.makedirs(output_vis_video_folder, exist_ok=True)

        vis = Visualizer(
                save_dir=output_vis_video_folder,
                linewidth=3,
                mode='cool',
                fps=10,
                tracks_leave_trace=-1
            )
        vis.visualize(
                video=video,
                tracks=pred_tracks,
                visibility=pred_visibility,
                filename='Root_' + args.stack_name);
