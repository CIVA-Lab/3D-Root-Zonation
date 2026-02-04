import h5py
import os
import glob
from skimage import io
import argparse

def convert_tif_to_h5(img_path, out_path):

    list_of_files = glob.glob(img_path + '/*.tif')
    out_folder = img_path + '/' + out_path + '/'
    # Make sure output directory exists
    os.makedirs(out_folder, exist_ok=True)

    if not list_of_files:
        raise FileNotFoundError(f"No .tif/.tiff files found in: {img_path}")

    for path in list_of_files:
        umass_tif = io.imread(path)
        h5_name = out_folder + '.'.join(path.split('/')[-1].split('.')[:-1]) + '.h5'
        with h5py.File(h5_name, "w") as f:
            dset = f.create_dataset("raw" , data=umass_tif)
        print(f"Saved: {h5_name}")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    
    parser.add_argument(
        "--input_path",
        default="/usr/mvl5/Images2/BIO2/Baskin_root-confocal/umass_data/Epidermal images/25C/Columbia/Round 1/Sept_11_25C_Col_rd1_rt4/pwr 7/",
        help="path to input folder",
    )

    parser.add_argument(
        "--output_path",
        default="h5/",
        help="path to output folder",
    )

    args = parser.parse_args()
    convert_tif_to_h5(args.input_path, args.output_path)