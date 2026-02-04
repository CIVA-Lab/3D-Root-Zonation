import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
import cv2
import argparse

def get_peak_and_location_from_sam_mean(mainFolderName, folderN, fileNumber, isPostProcessing, isAnimatedHistogram):

    # Set main folders based on whether post-processing was used
    if isPostProcessing == 0:
        folderMainName = mainFolderName + '/SAMIntensityMean/'
        folderOutPutName = mainFolderName + '/Statistics/'
    else:
        print('With post-processing')
        folderMainName = mainFolderName + '/SAMIntensityMeanPP/'
        folderOutPutName = mainFolderName + '/StatisticsPP/'

    folderCenterPointsName = mainFolderName + '/CenterPoints/'

    # Output folder
    folderOutput = os.path.join(folderOutPutName, folderN, fileNumber)
    os.makedirs(folderOutput, exist_ok=True)

    # Load data
    folderSam = os.path.join(folderMainName, folderN)
    filenameSam = os.path.join(folderSam, fileNumber, f"{fileNumber}_means.txt")
    fileMeanSam = np.loadtxt(filenameSam)

    folderCenterPoints = os.path.join(folderCenterPointsName, folderN)
    filenameCP = os.path.join(folderCenterPoints, f"{fileNumber}-center-points.txt")
    fileCenterPoints = np.loadtxt(filenameCP)

    # argsort on column 0 (the frame index)
    order = np.argsort(fileCenterPoints[:,0])

    # reorder the rows
    fileCenterPoints = fileCenterPoints[order]

    startFrame = int(fileCenterPoints[0, 0])
    print(f'Start frame: {startFrame}')

    # Find peaks
    peakProminenceThreshold = 50
    peaks, peak_properties = find_peaks(fileMeanSam, prominence=peakProminenceThreshold)

    if (len(peaks) < 1) and (isPostProcessing == 1):
        print('No peak found. Peak threshold decreased by 10.')
        peakProminenceThreshold -= 10
        peaks, peak_properties = find_peaks(fileMeanSam, prominence=peakProminenceThreshold)

        if len(peaks) < 1:
            print('No peak found. Peak threshold decreased by 10 again.')
            peakProminenceThreshold -= 10
            peaks, peak_properties = find_peaks(fileMeanSam, prominence=peakProminenceThreshold)

    isMoreThanTwoPeaks = True

    if len(peaks) < 2:
        print('Less than two peaks found.')
        isMoreThanTwoPeaks = False

        if len(peaks) > 0:
            print('Only one peak found.')
            constantToAdd = startFrame
            peakPositionsShifted = peaks + constantToAdd

            currentValue = peakPositionsShifted[0]
            matchingRows = fileCenterPoints[fileCenterPoints[:, 0] == currentValue]

            textPeakLocFileName = os.path.join(folderOutput, f"{fileNumber}_peak_loc.txt")
            np.savetxt(textPeakLocFileName, matchingRows, fmt='%d %f %f')
            print(f'Matching rows saved as text file: {textPeakLocFileName}')
        else:
            print('No peak found.')

    if isMoreThanTwoPeaks:
        constantToAdd = startFrame
        peakPositionsShifted = peaks + constantToAdd

        peakToPeakWidths = np.diff(peakPositionsShifted)
        averagePeakToPeakWidth = np.mean(peakToPeakWidths)
        print(f'Average peak-to-peak width: {averagePeakToPeakWidth}')

        peakIDs = np.arange(1, len(peakToPeakWidths) + 1)

        peakTable = pd.DataFrame({
            'Cell #': peakIDs,
            'Start Fr': peakPositionsShifted[:-1],
            'End Fr': peakPositionsShifted[1:],
            'Cell Size': peakToPeakWidths
        })

        textFileName = os.path.join(folderOutput, f"{fileNumber}_stats.txt")
        peakTable.to_csv(textFileName, sep=' ', index=False)
        print(f'Table saved as text file: {textFileName}')

        excelFileName = os.path.join(folderOutput, f"{fileNumber}_stats.xlsx")
        peakTable.to_excel(excelFileName, index=False)
        print(f'Table saved as Excel file: {excelFileName}')

        peakFr = peakPositionsShifted[:]

        matchingRows = []
        for start in peakFr:
            match = fileCenterPoints[fileCenterPoints[:, 0] == start]
            if match.size > 0:
                matchingRows.append(match)

        if matchingRows:
            matchingRows = np.vstack(matchingRows)
            textPeakLocFileName = os.path.join(folderOutput, f"{fileNumber}_peak_loc.txt")
            np.savetxt(textPeakLocFileName, matchingRows, fmt='%d %f %f')
            print(f'Matching rows saved as text file: {textPeakLocFileName}')

    # Plot histogram (static image)
    samplingRate = 1
    timeVector = np.arange(len(fileMeanSam)) / samplingRate
    fileMeanSam = np.clip(fileMeanSam, 0, 255)

    plt.figure()
    plt.plot(timeVector, fileMeanSam, color='gray', alpha=0.7)
    plt.plot(peaks, fileMeanSam[peaks], 'x')
    plt.xlabel('Frame', fontsize=14)
    plt.ylabel('Intensity', fontsize=14)
    plt.title('Intensity Plot against Frame', fontsize=16)
    plt.ylim([0, 255])
    plt.xlim([0, 1100])
    plt.grid(True)

    pngFile = os.path.join(folderOutput, f"{fileNumber}_intensity_plot.png")
    plt.savefig(pngFile)
    plt.close()
    print(f'Plot saved as: {pngFile}')

    # Animated histogram
    if isAnimatedHistogram == 1:
        videoFile = os.path.join(folderOutput, f"{fileNumber}_plot_vid_sam.mp4")
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        fps = 10
        writer = cv2.VideoWriter(videoFile, fourcc, fps, (640, 480))

        fig, ax = plt.subplots(figsize=(6, 4))
        # Draw the full gray intensity curve once
        ax.plot(timeVector, fileMeanSam, color='gray', alpha=0.7)
        
        # Mark the peaks once with 'x'
        ax.plot(timeVector[peaks], fileMeanSam[peaks], 'x')

        # Initialize the moving red dot
        dot, = ax.plot([], [], 'ro', markersize=8)

        ax.set_xlim([0, 1100])
        ax.set_ylim([0, 255])
        ax.set_xlabel('Frame')
        ax.set_ylabel('Intensity')
        ax.set_title('Intensity Animation')
        plt.tight_layout()

        for i in range(len(timeVector)):
            dot.set_data(timeVector[i], fileMeanSam[i])
            fig.canvas.draw()

            img = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
            img = img.reshape(fig.canvas.get_width_height()[::-1] + (3,))
            img = cv2.resize(img, (640, 480))
            writer.write(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

        writer.release()
        plt.close()
        print(f'Animation saved as {videoFile}')


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    
    parser.add_argument(
        "--input_path",
        default="./assets/input.mp4",
        help="path to input folder",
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
        "--post_processing",
        type=int,
        default=1,
        help="1 to get post processing statistics and 0 to get statistics without post processing",
    )

    parser.add_argument(
        "--animated_histogram",
        type=int,
        default=1,
        help="1 to save vis and 0 to ignore visuals ",
    )

    args = parser.parse_args()

    get_peak_and_location_from_sam_mean(args.input_path, args.stack_name, args.file_name, isPostProcessing = args.post_processing, isAnimatedHistogram = args.animated_histogram)
                    
