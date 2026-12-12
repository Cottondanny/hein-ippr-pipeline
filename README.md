# Liver CT segmentation pipeline

This project takes 2D CT slices, compares ways to enhance them, and predicts the outline of the whole liver. The reference mask includes tumor wherever it appears inside the liver. The tumor flag in `labels.csv` records which slices contain tumor.

```mermaid
flowchart LR
    A["3D scans and masks"] --> B["Save matching 2D slices"]
    B --> C["Export PNG pairs"]
    C --> D["Phase 1<br/>Rank enhancers"]
    C --> E["Phase 2<br/>Segment and score"]
    D -->|Enhancer choice| E
```

**Extract and export.** `extract_ct_and_mask_slices()` opens a patient's 3D scan and its matching 3D mask. It takes the same slice number from both and saves them as two `.npy` files, keeping the values stored in the source files. The `export` command picks slices for the project and turns the scan values into shades of gray from 0 to 255. It then flips each slice so the spine is at the bottom and saves the images and masks as PNGs.

**Phase 1.** Compare six enhancement methods on the same images. Rank them using equally weighted PSNR and contrast-to-noise scores after scaling each metric to the range 0 to 1. Phase 1 also saves `phase1_spectrum.png`, which shows the log-magnitude spectrum and the two frequency-domain filters.

**Phase 2.** Segmentation uses no ground-truth masks. Each image's liver brightness is measured from the image itself: the most common brightness in the left half of the body, after dark pixels such as air and fat are removed. The left half is used because the radiology view puts the liver on the image's left. Two methods then run independently on the same enhanced image. Multi-Otsu groups pixels by brightness and keeps the group closest to that liver brightness. Marker-controlled Watershed does not use the Multi-Otsu mask. It places a liver marker on the largest liver-bright area in the left half of the body, marks other organs and non-liver tissue as background, and floods the Sobel edge map from those markers. The masks are used only to score the results. A method passes if its mean Dice over the training images reaches the target, and the test images are scored the same way. Images under the target are listed as failure cases. The default split uses Patients 1 and 2 as training images and ten Patient 7 slices as test images. The outputs include Dice and IoU scores, predicted masks, and overlays showing the predicted and reference outlines.

## Words used in the code

| Term | What it means here |
| --- | --- |
| Window | The range of scan values used to make a grayscale image. For a window of 100 to 200, values at or below 100 become black, values at or above 200 become white, and values in between become shades of gray. |
| Unwindowed | The slice still has the values stored in the source scan. Extraction keeps those values so export can choose a brightness range for each slice. |
| Mask | A second image that labels which pixels belong to the liver. It matches the scan slice pixel for pixel. |
| Training | The slices used to choose the fixed settings and to check the 75% average Dice target. In this project, these are the slices from Patients 1 and 2. The code calls them development slices. |
| Holdout | A patient set aside while the settings are chosen. Here, all of Patient 7 is held out. |
| Test | The slices used to measure how well the chosen settings work on an unseen patient. The pipeline scores the last ten exported slices from Patient 7. The pipeline marks the rest as `unused_holdout` in `split.csv`. |

## Settings

All settings are constants at the top of [ippr_pipeline.py](Source%20Code/ippr_pipeline.py), under `Settings`. The folders are found from where the code file sits, so the code runs on any computer that keeps the layout below.

## Run with the PNG dataset

From the `Hein Pipeline` folder, run the following commands.

```bash
python3 -m pip install numpy opencv-python scipy scikit-image matplotlib
python3 "Source Code/ippr_pipeline.py" phase1
python3 "Source Code/ippr_pipeline.py" phase2
```

If you have the original volumes and want to rebuild the PNGs, install `nibabel` and run `extract` and then `export` through the same script before Phase 1. The extraction command creates a new `ct_and_mask_slices` folder, so move or delete the old one first.

## Image folders

```text
Hein Pipeline/
  Source Code/                Pipeline code and settings
  Images/
    source/
      volume/                 Original 3D CT scans
      segmentation/           Original 3D masks
      2D_OUTPUT/              Supplied 2D slices
    output/
      ct_and_mask_slices/      Matching .npy files made by extract
      dataset_percentile/     PNG images, PNG masks, labels, and results
```

## Project files

| File | What it does |
| --- | --- |
| [ippr_pipeline.py](Source%20Code/ippr_pipeline.py) | Holds the settings and runs extraction, PNG export, enhancement, and segmentation. A prototype can call `predict_liver_slice(image)` for one image. |

The results folder contains `split.csv` with the patient and slice assignments, `phase1_results.csv` with the enhancer ranking, and `phase2_results.csv` and `phase2_means.csv` with the segmentation scores for the training and test images.
