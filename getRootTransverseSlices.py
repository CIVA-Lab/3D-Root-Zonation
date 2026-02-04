import cv2
import numpy as np
import os
from skimage.morphology import disk, closing, remove_small_objects
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from scipy import ndimage
import argparse
import h5py

def _find_first_dataset(h5file: h5py.File):
    """Return the path of the first dataset found (depth-first)."""
    def walk(group, prefix=""):
        for k, v in group.items():
            if isinstance(v, h5py.Dataset):
                return prefix + k
        for k, v in group.items():
            if isinstance(v, h5py.Group):
                out = walk(v, prefix + k + "/")
                if out is not None:
                    return out
        return None
    return walk(h5file)

def load_h5_volume(h5_path, dataset_name=None):
    with h5py.File(h5_path, "r") as f:
        if dataset_name is None or dataset_name == "":
            dataset_name = _find_first_dataset(f)
            if dataset_name is None:
                raise ValueError(f"No dataset found in {h5_path}")
        vol = f[dataset_name][...]  # numpy array
    return vol, dataset_name

def volume_to_hwz(vol):
    """
    Convert common H5 volume layouts to (H, W, Z).
    Handles your case: (1, Z, H, W) -> (H, W, Z)
    Also handles: (Z,H,W), (H,W,Z), and some channel cases.
    """
    vol = np.asarray(vol)

    # 1) Drop singleton dims safely (your pred has leading 1)
    vol = np.squeeze(vol)

    # If squeeze made it 2D (single slice), promote to (H,W,1)
    if vol.ndim == 2:
        return vol[:, :, None]

    # 2) If still 4D, try to remove channels
    if vol.ndim == 4:
        # channels last: (Z,H,W,C) or (H,W,Z,C)
        if vol.shape[-1] in (1, 3, 4):
            vol = vol[..., 0]
        # channels second: (Z,C,H,W)
        elif vol.shape[1] in (1, 3, 4):
            vol = vol[:, 0, :, :]
        else:
            # fallback: take first along last axis
            vol = vol[..., 0]

    if vol.ndim != 3:
        raise ValueError(f"Expected 3D volume after cleanup, got shape {vol.shape}")

    # 3) Decide whether it is (Z,H,W) or (H,W,Z)
    # Heuristic: the Z dimension is usually the smallest
    if vol.shape[0] < vol.shape[1] and vol.shape[0] < vol.shape[2]:
        # (Z,H,W) -> (H,W,Z)
        vol = np.transpose(vol, (1, 2, 0))
    # else assume already (H,W,Z)

    return vol

def fit_to_shape(img, target_hw):
    """Center pad/crop img to exactly (target_h, target_w)."""
    th, tw = target_hw
    h, w = img.shape[:2]

    # pad if smaller
    pad_y = max(0, th - h)
    pad_x = max(0, tw - w)
    if pad_y > 0 or pad_x > 0:
        top = pad_y // 2
        bottom = pad_y - top
        left = pad_x // 2
        right = pad_x - left
        img = np.pad(img, ((top, bottom), (left, right)), mode="constant", constant_values=0)
        h, w = img.shape[:2]

    # crop if larger
    if h > th:
        sy = (h - th) // 2
        img = img[sy:sy + th, :]
    if w > tw:
        sx = (w - tw) // 2
        img = img[:, sx:sx + tw]

    return img

def to_uint8(img2d):
    """Make a 2D image safe for cv2.threshold/findContours."""
    img = img2d
    if img.dtype == np.uint8:
        return img
    img = img.astype(np.float32)
    mx = float(np.max(img))
    if mx > 0:
        img = (img / mx) * 255.0
    else:
        img = np.zeros_like(img, dtype=np.float32)
    return img.astype(np.uint8)

def crop_center(img, crop_w, crop_h):
    h, w = img.shape[:2]
    # compute top‑left corner so crop is centered
    start_x = max(0, w//2 - crop_w//2)
    start_y = max(0, h//2 - crop_h//2)
    # make sure we don't run off the edges
    end_x = min(w, start_x + crop_w)
    end_y = min(h, start_y + crop_h)
    return img[start_y:end_y, start_x:end_x]

def normalize_slice(slice, image, crop_slice, crop_height):
    # assume slice_i is a 2D float array
    max_val = slice.max()

    # normalize to 0–255
    if max_val > 0:
        # safe to normalize
        slice_norm = (slice / max_val) * 255.0
    else:
        # everything is zero, so keep a zero image
        slice_norm = np.zeros_like(slice)

    # now convert to uint8 without worry
    slice_u8 = slice_norm.astype(np.uint8)

    if crop_slice:
        height, width = image.shape[:2]
        desired_w, desired_h = width, crop_height
        cropped = crop_center(slice_u8, desired_w, desired_h)
    else:
        cropped = slice_u8

    # crop [y:y+h, x:x+w]
    # cropped = slice_u8[y : y + h, x : x + w]

    return cropped

def get_transverse_slice(raw_img_path, pred_img_path, out_path, stack_number_given, min_blob_area, disk_size, ratio_to_save_slice, crop_slice, crop_height, save_vis):

    stack_number = ""

    if stack_number_given == "" or stack_number_given =="1":
        stack_number = "-1" 
    else:
        stack_number = "-" + stack_number_given

    out_dir     = os.path.join(out_path, "TransverseSlice-PS/",     f'PS{stack_number}')
    # Make sure output directory exists
    os.makedirs(out_dir, exist_ok=True)

    # # Make sure output directory exists
    # os.makedirs(out_raw_dir, exist_ok=True)

    if save_vis:
        out_vis = os.path.join(out_path, "Rotation-VIS/", f'VIS{stack_number}')
        os.makedirs(out_vis, exist_ok=True)

    
    # Load volumes
    vol_pred, pred_dset = load_h5_volume(pred_img_path, dataset_name=None)  # or pass dataset name
    vol_raw,  raw_dset  = load_h5_volume(raw_img_path,  dataset_name=None)

    # print("Pred vol name:", pred_dset)
    # print("Pred vol shape:", vol_pred.shape, "dtype:", vol_pred.dtype)

    # print("Raw vol name:", raw_dset)
    # print("Raw vol shape:", vol_raw.shape, "dtype:", vol_raw.dtype)

    # Convert to (H,W,Z)
    vol_pred_hwz = volume_to_hwz(vol_pred)
    vol_raw_hwz  = volume_to_hwz(vol_raw)

    no_frame = vol_pred_hwz.shape[2]
    print("Frames: ", no_frame)

    mid_idx = no_frame // 2 - 1
    print("Mid Index: ", mid_idx)

    # "image" used only for size/vis; use the mid prediction slice (grayscale)
    gray = to_uint8(vol_pred_hwz[:, :, mid_idx])
    image = gray  # keep variable name the same to minimize edits

    # Apply thresholding
    _, thresh = cv2.threshold(gray, 100, 255, cv2.THRESH_BINARY)

    selem    = disk(disk_size)
    closed   = closing(thresh, selem)
    clean_bw = remove_small_objects(closed, min_blob_area)

    # plt.imshow(clean_bw)

    # Find contours
    contours, _ = cv2.findContours(clean_bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        raise ValueError("No object found in the image.")

    # 2) Get the largest contour and its min-area rectangle
    # ----------------------------------------------------------------------------
    largest = max(contours, key=cv2.contourArea)
    rect    = cv2.minAreaRect(largest)  # ((cx,cy),(w,h),angle)
    box     = cv2.boxPoints(rect)       # 4×2 float array of corner points
    box     = np.int32(box)             # convert to integer coords

    # (w_rect, h_rect) = rect[1]
    # print(f"Rectangle width = {w_rect:.1f} pixels, height = {h_rect:.1f} pixels")

    # 3) Compute a more intuitive angle if you like
    # ----------------------------------------------------------------------------
    angle = rect[2]

    print(f"A) Orientation angle: {angle:.2f}°")

    if angle > 45:
        angle = angle - 90

    print(f"B) Orientation angle: {angle:.2f}°")

    if save_vis:
        # 4) Plot with matplotlib
        # ----------------------------------------------------------------------------
        # If your image is BGR, convert to RGB for plt
        if image.ndim == 3:
            disp_img = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        else:
            disp_img = image

        fig, ax = plt.subplots(figsize=(8,8))
        ax.imshow(disp_img, cmap='gray')

        # overlay the contour (optional)
        cnt = largest.reshape(-1, 2)
        ax.plot(cnt[:,0], cnt[:,1], linewidth=1, color='cyan', label='contour')

        # overlay the rotated rectangle
        poly = Polygon(box, closed=True, fill=False, edgecolor='lime', linewidth=2, label='minAreaRect')
        ax.add_patch(poly)

        # annotate the angle
        cx, cy = rect[0]
        ax.text(cx, cy, f"{angle:.1f}°",
                color='yellow', fontsize=12, ha='center', va='center',
                bbox=dict(facecolor='black', alpha=0.5, boxstyle='round,pad=0.3'))

        ax.set_axis_off()
        ax.set_title("Detection & Orientation via Matplotlib")
        plt.legend(loc='upper right')
        plt.tight_layout()
        # plt.show()

        # save it instead of (or in addition to) showing it:
        fig_path1 = os.path.join(out_vis, f"orientation_stack{stack_number}.png")
        fig.savefig(fig_path1, dpi=150, bbox_inches='tight')
        plt.close(fig)    # free memory

    # angle in degrees, reshape=True expands output to fit entire rotated image
    im_rotated = ndimage.rotate(image, angle, reshape=True, order=1, mode='constant', cval=0)

    if save_vis:
        # display
        fig2, axes = plt.subplots(1,3,figsize=(12,4))
        for ax, (img,title) in zip(axes, [
                (image,   'Image'),
                (clean_bw, 'Cleaned Binary Mask'),
                (im_rotated,   f'Rotated by {angle:.2f}°')
            ]):
            ax.imshow(img, cmap='gray')
            ax.set_title(title)
            ax.axis('off')
        plt.tight_layout()
        # plt.show()

        fig_path2 = os.path.join(out_vis, f"comparison_stack{stack_number}.png")
        fig2.savefig(fig_path2, dpi=150, bbox_inches='tight')
        plt.close(fig2)


        im_rot_path = os.path.join(out_vis, f"rotated_middle_stack{stack_number}.png")
        cv2.imwrite(im_rot_path, im_rotated)

    # 6) Build a 3D volume of rotated frames
    h_rot, w_rot = im_rotated.shape[:2]
    h_img, w_img = image.shape[:2]

    vol_pred_rot = np.zeros((h_rot, w_rot, no_frame), dtype=np.uint8)
    vol_raw_rot  = np.zeros((h_rot, w_rot, no_frame), dtype=np.uint8)

    for i in range(no_frame):
        pred_slice = to_uint8(vol_pred_hwz[:, :, i])
        pred_rot = ndimage.rotate(pred_slice, angle, reshape=True, order=1, mode='constant', cval=0)
        pred_rot = fit_to_shape(pred_rot, (h_rot, w_rot))
        vol_pred_rot[:, :, i] = pred_rot

        raw_slice = to_uint8(vol_raw_hwz[:, :, i])
        raw_rot = ndimage.rotate(raw_slice, angle, reshape=True, order=1, mode='constant', cval=0)
        raw_rot = fit_to_shape(raw_rot, (h_rot, w_rot))
        vol_raw_rot[:, :, i] = raw_rot

    # 7) Extract transverse (axial) slices: transpose axes 1 and 2
    vol_axial = vol_pred_rot.swapaxes(1, 2)  # shape = (h_rot, no_frame, w_rot)
    vol_raw_axial = vol_raw_rot.swapaxes(1, 2)

    # 8) Crop and save each slice
    # height, width = image.shape[:2]
    # crop_rect = (0, 320,  width, 700)
    # x, y, w, h = crop_rect

    for i in range(vol_axial.shape[2]):
        # get raw slice
        slice_r = vol_raw_axial[:, :, i].astype(float)
        slice_raw = normalize_slice(slice_r, image, crop_slice, crop_height)
        _, slice_raw_binary = cv2.threshold(slice_raw, 0, 255, cv2.THRESH_BINARY)
        # slice_raw_binary is your 2D uint8 array of 0s and 255s
        total_pixels = slice_raw_binary.size
        white_pixels = np.count_nonzero(slice_raw_binary == 255)
        white_ratio = white_pixels / total_pixels
        # out_path_raw = os.path.join(out_raw_dir, f"RS{i+1:05d}.png")

        # check raw slice if it has more than ratio_to_save_slice percent foreground than background save the PS slice
        # this will remove unwanted initial an last frames where root slice is not fully visible

        ratio_thresh = ratio_to_save_slice / 100

        if white_ratio > ratio_thresh:     
            # cv2.imwrite(out_path_raw, slice_raw)
            slice_i = vol_axial[:, :, i].astype(float)
            slice_axial = normalize_slice(slice_i, image, crop_slice, crop_height)
            out_path_axial = os.path.join(out_dir, f"PS{i+1:05d}.png")
            cv2.imwrite(out_path_axial, slice_axial)
            h_slice, w_slice = slice_axial.shape[:2]
            # print("Saved: ", out_path_axial)
            
    # ——————————————
    # SAVE METADATA
    info_dir = os.path.join(out_path, "Info/")
    os.makedirs(info_dir, exist_ok=True)
    info_path = os.path.join(info_dir, f"info_stack{stack_number}.txt")
    
    with open(info_path, 'w') as info_file:
        info_file.write(f"Total number of frames: {no_frame}\n")
        info_file.write(f"frame index to get rotation: {mid_idx}\n")
        info_file.write(f"pred_h5_dataset: {pred_dset}\n")
        info_file.write(f"raw_h5_dataset: {raw_dset}\n")
        info_file.write(f"image_size: {w_img}x{h_img}\n")
        info_file.write(f"orientation_angle: {angle:.2f}\n")
        info_file.write(f"rotated_image_size: {w_rot}x{h_rot}\n")
        info_file.write(f"rotated_volume_size: {w_rot}×{h_rot}×{no_frame}\n")
        if crop_slice:
            info_file.write(f"crop_size: {w_slice}x{h_slice}\n")
    # ——————————————

if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    
    parser.add_argument(
        "--raw_input_path",
        default="./assets/input.mp4",
        help="path to input folder",
    )

    parser.add_argument(
        "--pred_input_path",
        default="./assets/input.mp4",
        help="path to input folder",
    )

    parser.add_argument(
        "--output_path",
        default="./assets/input.mp4",
        help="path to input folder",
    )

    parser.add_argument(
        "--stack_number",
        default="-2/",
        help="number of stack without using predictions",
    )

    parser.add_argument(
        "--min_blob_area",
        type=int,
        default=5000,
        help="Remove small blobs below the given threshold",
    )

    parser.add_argument(
        "--disk_size",
        type=int,
        default=20,
        help="Size of the disk used for closing morphology",
    )

    parser.add_argument(
        "--ratio_to_save_slice",
        type=int,
        default=60,
        help="Ratio to save slices in percentage, if not using crop recommended is 60, if using crop recommended is 90",
    )

    parser.add_argument(
        "--crop_slice",
        type=int,
        default=0,
        help="1 to crop slice and 0 to ignore cropping ",
    )

    parser.add_argument(
        "--crop_height",
        type=int,
        default=750,
        help="crop height to crop slice from center",
    )

    parser.add_argument(
        "--save_vis",
        type=int,
        default=0,
        help="1 to save vis and 0 to ignore visuals ",
    )

    args = parser.parse_args()

    get_transverse_slice(args.raw_input_path, args.pred_input_path, args.output_path, args.stack_number, min_blob_area = args.min_blob_area, 
                         disk_size = args.disk_size, ratio_to_save_slice = args.ratio_to_save_slice, crop_slice = args.crop_slice, 
                         crop_height = args.crop_height, save_vis = args.save_vis)
                    
