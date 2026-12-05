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

**Extract and export.** `extract_ct_and_mask_slices()` opens a patient's 3D scan and its matching 3D mask. It takes the same slice number from both and saves them as two `.npy` files, keeping the values stored in the source files. The `export` command picks slices for the project, turns the scan values into shades of gray from 0 to 255, and saves the images and masks as PNGs.

**Phase 1.** Compare six enhancement methods on the same images. Rank them using equally weighted PSNR and contrast-to-noise scores after scaling each metric to 0–1.

**Phase 2.** Multi-Otsu groups pixels by brightness to produce a rough liver mask. Marker-controlled Watershed uses that rough mask to refine the boundary. The default split uses Patients 1 and 2 to choose settings and ten Patient 7 slices for evaluation. The outputs include Dice and IoU scores, predicted masks, and overlays showing the predicted and reference outlines.

## Words used in the code

| Term | What it means here |
| --- | --- |
| Window | The range of scan values used to make a grayscale image. For a window of 100 to 200, values at or below 100 become black, values at or above 200 become white, and values in between become shades of gray. |
| Unwindowed | The slice still has the values stored in the source scan. Extraction keeps those values so export can choose a brightness range for each slice. |
| Mask | A second image that labels which pixels belong to the liver. It matches the scan slice pixel for pixel. |
| Development | The slices we use to learn typical liver brightness and location and try different settings. In this project, these are the slices from Patients 1 and 2. |
| Holdout | A patient set aside while the pipeline learns and chooses settings. Here, all of Patient 7 is held out. |
| Evaluation | The slices used to measure how well the chosen settings work. The pipeline scores the last ten exported slices from Patient 7. The rest are marked `unused_holdout` in `split.csv`. |

## Set your file paths

Open [pipeline.ini](Source%20Code/pipeline.ini) and edit the `[paths]` section. If your files follow the layout below, the default paths already work. If your PNGs are somewhere else, add the following lines under the existing `[paths]` heading and replace the example paths with yours.

```ini
dataset_dir = /path/to/my-dataset
results_dir = /path/to/my-results
```

Set `dataset_dir` to the folder containing **all three** of `images/`, `masks/`, and `labels.csv`. If your paths are relative, such as `results_dir = my-results`, Python starts from the `Hein Pipeline` folder. If you use different patients, update `patient_ids` and `holdout_patient` under `[split]` to match the data you have.

| Setting | When to change it |
| --- | --- |
| `data_root` | Your entire `Images` folder is somewhere else. It should contain `source/` and `output/`. |
| `source_dir` | Your original CT and mask volumes are elsewhere. Point this to the folder containing `volume/` and `segmentation/`. |
| `output_dir` | You want a different parent folder for generated slices and the PNG dataset. |
| `npy_root` | Your extracted `.npy` pairs live elsewhere, or you want to extract to a new folder. |

## Run with the PNG dataset

From the `Hein Pipeline` folder, run the following commands. On macOS or Linux, you can also set `IPPR_DATASET` and `IPPR_RESULTS` in your terminal to override the corresponding INI paths.

```bash
python3 -m pip install numpy opencv-python scipy scikit-image matplotlib
python3 "Source Code/ippr_pipeline.py" phase1
python3 "Source Code/ippr_pipeline.py" phase2
```

If you have the original volumes and want to rebuild the PNGs, install `nibabel` and run `extract` and then `export` through the same script before Phase 1. The extraction command creates a new folder, so set `IPPR_NPY` to a fresh path if you already have extracted slices.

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
| [ippr_pipeline.py](Source%20Code/ippr_pipeline.py) | Runs extraction, PNG export, enhancement, and segmentation. |
| [pipeline.ini](Source%20Code/pipeline.ini) | Holds the shared paths, patient IDs, and settings. |
| [ippr_settings.py](Source%20Code/ippr_settings.py) | Reads the settings and applies personal overrides from `IPPR_CONFIG` and the path variables. |

The results folder contains `split.csv` with the patient and slice assignments, `phase1_results.csv` with the enhancer ranking, and `phase2_results.csv` and `phase2_means.csv` with the segmentation scores.
