"""Whole-liver CT pipeline.

main() handles the terminal commands. run_phase1() compares the enhancers.
run_phase2() segments and scores the liver. A prototype can call
predict_liver_slice() with one grayscale image and the chosen settings.
"""
import os
import re
import sys
import csv
from typing import NamedTuple

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")                # save figures to files instead of opening windows
import matplotlib.pyplot as plt
from scipy import ndimage as ndi
from skimage.filters import sobel, threshold_multiotsu, threshold_otsu
from skimage.segmentation import watershed
from skimage.measure import label, regionprops

# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------
# Folders, found from where this file sits, so the code runs on any computer.
PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))   # the Hein Pipeline folder
SOURCE_IMAGES_DIR = os.path.join(PROJECT_DIR, "Images", "source")
OUTPUT_IMAGES_DIR = os.path.join(PROJECT_DIR, "Images", "output")
VOLUME_TEMPLATE = os.path.join(SOURCE_IMAGES_DIR, "volume", "volume-{pid}.nii")
SEGMENTATION_TEMPLATE = os.path.join(SOURCE_IMAGES_DIR, "segmentation", "segmentation-{pid}.nii")
NPY_ROOT = os.path.join(OUTPUT_IMAGES_DIR, "ct_and_mask_slices")
DATASET_DIR = os.path.join(OUTPUT_IMAGES_DIR, "dataset_percentile")
IMG_DIR = os.path.join(DATASET_DIR, "images")
MASK_DIR = os.path.join(DATASET_DIR, "masks")
RESULT_DIR = os.path.join(DATASET_DIR, "results_enhancement")

# Patients and split. Patients 1 and 2 are the training images. Patient 7 is held out,
# and its last N_TEST exported slices are the test images.
PATIENT_IDS = (1, 2, 7)
HOLDOUT_PATIENT = 7
N_TEST = 10

# Export: slices picked per patient, and the body percentiles that become black and white.
NORMAL_PER_PATIENT = 14
TUMOR_PER_PATIENT = 6
BODY_PCT = (5, 95)

# Segmentation. The pass mark is the mean Dice over the training images.
DICE_TARGET = 0.75
SEG_SIGMA = 2.0               # Gaussian smoothing before segmentation
LIVER_SEARCH_FRACTION = 0.5   # look for the liver in the left half of the body's width
# OTSU_CLASSES and WATERSHED_SETTINGS were chosen by mean Dice on the training images,
# with the HE and Bilateral enhancers. The masks were used only to score each try.
# The search tried 3, 4 and 5 classes, and every combination of band width 1.0, 1.5, 2.0, 2.5,
# core radius 3, 5, 7, 10 and background width 2.5, 3.5.
OTSU_CLASSES = 5
OTSU_CLEANUP_RADII = (7, 7)           # opening and closing radius
WATERSHED_SETTINGS = (2.5, 5, 3.5)    # band width, core radius, background width
WATERSHED_CLEANUP_RADII = (5, 5)      # opening and closing radius

# ----------------------------------------------------------------------------
# Step 0: save CT and mask slices, then export matching PNGs
# ----------------------------------------------------------------------------
def extract_ct_and_mask_slices():
    """Save each CT slice and its matching mask as separate .npy files."""
    import nibabel as nib

    # The supplied 2D_OUTPUT CT arrays already have a limited brightness range.
    # Start from the original scan values and save the slices in a separate folder.
    # Swap rows and columns in both files to match the project's slice orientation.
    os.makedirs(NPY_ROOT, exist_ok=False)
    for patient_id in PATIENT_IDS:
        volume = nib.load(VOLUME_TEMPLATE.format(pid=patient_id)).dataobj.get_unscaled()
        segmentation = nib.load(SEGMENTATION_TEMPLATE.format(pid=patient_id)).dataobj.get_unscaled()
        if volume.ndim != 3 or volume.shape != segmentation.shape:
            raise ValueError(f"Patient {patient_id}: source volumes must have matching 3D shapes")
        ct_dir = os.path.join(NPY_ROOT, "CT_Slices", f"Patient_{patient_id}")
        seg_dir = os.path.join(NPY_ROOT, "Segmentation_Slices", f"Patient_{patient_id}")
        os.makedirs(ct_dir)
        os.makedirs(seg_dir)
        for index in range(volume.shape[2]):
            filename = f"slice_{index:03d}.npy"
            np.save(os.path.join(ct_dir, filename), volume[:, :, index].T)
            np.save(os.path.join(seg_dir, filename), segmentation[:, :, index].T)
        print(f"Patient {patient_id}: saved {volume.shape[2]} CT slices with matching masks")


def to_uint8(ct_slice):
    """Scale by the configured percentiles of pixels above the slice's Otsu threshold."""
    body = ct_slice > threshold_otsu(ct_slice)
    if not body.any():
        return np.zeros(ct_slice.shape, dtype=np.uint8)
    # On scans with a uniform frame, the first Otsu split can isolate only
    # padding. Re-estimate the body threshold using the remaining scan pixels.
    corner = ct_slice[0, 0]
    if (ct_slice[0, -1] == ct_slice[-1, 0] == ct_slice[-1, -1] == corner
            and np.all(ct_slice[~body] == corner)):
        scan = ct_slice[body]
        if scan.min() != scan.max():
            body = ct_slice > threshold_otsu(scan)
    low, high = np.percentile(ct_slice[body], BODY_PCT)
    if low == high:
        return (ct_slice >= high).astype(np.uint8) * 255
    scaled = (np.clip(ct_slice, low, high) - low) / (high - low) * 255
    return scaled.astype(np.uint8)


def evenly(items, n):
    """n evenly spaced items from a list."""
    if not items:
        return []
    positions = np.linspace(0, len(items) - 1, min(n, len(items))).astype(int)
    selected = []
    for index in positions:
        selected.append(items[index])
    return selected


def npy_filenames(folder):
    filenames = set()
    for filename in os.listdir(folder):
        if filename.endswith(".npy"):
            filenames.add(filename)
    return filenames


def export_dataset():
    """Pick slices for each patient and save them as 8-bit PNG images, PNG masks and labels.csv."""
    patient_files = {}
    for patient_id in PATIENT_IDS:
        ct_dir = os.path.join(NPY_ROOT, "CT_Slices", f"Patient_{patient_id}")
        seg_dir = os.path.join(NPY_ROOT, "Segmentation_Slices", f"Patient_{patient_id}")
        if not os.path.isdir(ct_dir) or not os.path.isdir(seg_dir):
            sys.exit(f"Patient {patient_id}: missing paired .npy folders under {NPY_ROOT}. Run extract first.")
        ct_files = npy_filenames(ct_dir)
        seg_files = npy_filenames(seg_dir)
        if not ct_files or ct_files != seg_files:
            raise ValueError(f"Patient {patient_id}: CT and segmentation filenames must form matching pairs")
        patient_files[patient_id] = ct_dir, seg_dir, sorted(ct_files, key=sort_key)

    os.makedirs(IMG_DIR, exist_ok=True)
    os.makedirs(MASK_DIR, exist_ok=True)
    labels = []
    for patient_id, (ct_dir, seg_dir, files) in patient_files.items():
        # Keep only the filenames, not the arrays, so long scans fit in memory.
        liver, tumor = [], []
        for filename in files:
            mask = np.load(os.path.join(seg_dir, filename))
            if (mask >= 1).any():
                liver.append(filename)
            if (mask == 2).any():
                tumor.append(filename)
        tumor_set = set(tumor)
        # Skip the first and last 10% of liver slices, where the liver is very small.
        lo, hi = int(len(liver) * 0.1), int(len(liver) * 0.9)
        central = []
        for filename in liver[lo:hi]:
            if filename not in tumor_set:
                central.append(filename)
        normal_slices = evenly(central, NORMAL_PER_PATIENT)
        tumor_slices = evenly(tumor, TUMOR_PER_PATIENT)
        picks = sorted(set(normal_slices + tumor_slices), key=sort_key)
        for filename in picks:
            name = f"p{patient_id}_{filename[:-4]}.png"  # for example p1_slice_045.png
            ct = np.load(os.path.join(ct_dir, filename)).astype(np.float64)
            mask = np.load(os.path.join(seg_dir, filename))
            if ct.ndim != 2 or ct.shape != mask.shape:
                raise ValueError(f"{name}: expected matching 2D CT and segmentation arrays")
            # The .npy slices come out upside down (spine at the top). Flip both
            # arrays the same way so the PNGs use the usual radiology view:
            # spine at the bottom, liver on the image's left.
            ct = np.flipud(ct)
            mask = np.flipud(mask)
            if not cv2.imwrite(os.path.join(IMG_DIR, name), to_uint8(ct)):
                raise OSError(f"Could not save image {name}")
            if not cv2.imwrite(os.path.join(MASK_DIR, name), (mask >= 1).astype(np.uint8) * 255):
                raise OSError(f"Could not save mask {name}")
            labels.append([name, 1, int(filename in tumor_set)])  # liver is always 1, tumor is 1 if present
        print(f"patient {patient_id}: {len(files)} slices, exported {len(picks)}")
    with open(os.path.join(DATASET_DIR, "labels.csv"), "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["image", "liver", "tumor"])
        writer.writerows(labels)
    print(f"Done: {len(labels)} images.")


# ----------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------
def sort_key(path):
    numbers = []
    for digits in re.findall(r"\d+", os.path.basename(path)):
        numbers.append(int(digits))
    return tuple(numbers)


def load_dataset(patient_ids=None):
    """Returns list of (name, image uint8, liver mask bool), sorted by patient then slice."""
    labels_path = os.path.join(DATASET_DIR, "labels.csv")
    if not os.path.isfile(labels_path):
        sys.exit("No labels.csv found. Run: python3 ippr_pipeline.py export")
    with open(labels_path, newline="") as fh:
        names = []
        for row in csv.DictReader(fh):
            names.append(row["image"])
    if len(names) != len(set(names)):
        raise ValueError("Duplicate image names in labels.csv")

    data = []
    for name in sorted(names, key=sort_key):
        if patient_ids is not None and sort_key(name)[0] not in patient_ids:
            continue
        image = cv2.imread(os.path.join(IMG_DIR, name), cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(os.path.join(MASK_DIR, name), cv2.IMREAD_GRAYSCALE)
        if image is None or mask is None or image.shape != mask.shape:
            raise ValueError(f"{name}: expected a readable PNG image and mask of the same shape")
        data.append((name, image, mask > 0))
    if not data:
        sys.exit("No images found. Run:  python3 ippr_pipeline.py export")
    return data


def entry_sort_key(entry):
    filename = entry[0]
    return sort_key(filename)


def split_dataset(dataset):
    """Hold out one patient entirely and score the requested number of its last exports."""
    by_patient = {}
    for patient in PATIENT_IDS:
        by_patient[patient] = []
    # Sort by numeric slice ID even if filenames were supplied out of order.
    entries = sorted(dataset, key=entry_sort_key)
    for entry in entries:
        patient = sort_key(entry[0])[0]
        if patient not in by_patient:
            raise ValueError(f"Unexpected patient in {entry[0]}; expected {PATIENT_IDS}")
        by_patient[patient].append(entry)

    development = []
    for patient in PATIENT_IDS:
        if patient != HOLDOUT_PATIENT:
            if not by_patient[patient]:
                raise ValueError(f"No development slices for patient {patient}")
            development.extend(by_patient[patient])
    held_out = by_patient[HOLDOUT_PATIENT]
    if len(held_out) < N_TEST:
        raise ValueError(f"Need at least {N_TEST} slices from patient {HOLDOUT_PATIENT}")
    return development, held_out[-N_TEST:], held_out[:-N_TEST]


def write_split_manifest(split):
    os.makedirs(RESULT_DIR, exist_ok=True)
    with open(os.path.join(RESULT_DIR, "split.csv"), "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["image", "patient", "slice", "split"])
        for role, entries in zip(("development", "evaluation", "unused_holdout"), split):
            for name, _, _ in entries:
                writer.writerow([name, *sort_key(name), role])


def body_mask(image):
    """Everything inside the patient's body outline."""
    rough = cv2.morphologyEx((image > 0).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    return ndi.binary_fill_holes(rough)


# ----------------------------------------------------------------------------
# Phase 1: six enhancers, each applied to the original image
# ----------------------------------------------------------------------------
def f_bilateral(image):        # spatial 1: smoothing that keeps edges
    return cv2.bilateralFilter(image, d=9, sigmaColor=25, sigmaSpace=75)


def f_median(image):           # spatial 2: standard smoothing
    return cv2.medianBlur(image, 5)


def f_he(image):               # histogram 1: global histogram equalization
    return cv2.equalizeHist(image)


def f_clahe(image):            # histogram 2: local (tile-based) equalization with a clip limit
    return cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8)).apply(image)


def distance_from_center(shape):
    rows, cols = shape
    r, c = np.ogrid[:rows, :cols]
    return np.sqrt((r - rows // 2) ** 2 + (c - cols // 2) ** 2)


def log_magnitude_spectrum(image):
    """2D-DFT of the slice, zero frequency moved to the centre, shown as log(1 + |F(u, v)|).
    The log is needed because the centre (overall brightness) is millions of times
    larger than the fine-detail frequencies, so a plain magnitude plot looks like one dot."""
    spectrum = np.fft.fftshift(np.fft.fft2(image.astype(np.float64)))
    return np.log1p(np.abs(spectrum))


def butterworth_transfer(shape, cutoff=60, order=2):
    """H(u, v) = 1 / (1 + (D / D0)^(2n)): close to 1 near the centre, falls towards 0 far out."""
    return 1 / (1 + (distance_from_center(shape) / cutoff) ** (2 * order))


def homomorphic_transfer(shape, d0=30, gamma_low=0.8, gamma_high=1.2, c=1.0):
    """H(u, v) = (gH - gL)(1 - exp(-c D^2 / D0^2)) + gL: below 1 at low frequencies, above 1 at high ones."""
    distance_squared = distance_from_center(shape) ** 2
    return (gamma_high - gamma_low) * (1 - np.exp(-c * distance_squared / d0 ** 2)) + gamma_low


def f_butterworth(image, cutoff=60, order=2):   # frequency 1: low-pass, keeps slow changes and removes fine noise
    frequencies = np.fft.fft2(image)
    spectrum = np.fft.fftshift(frequencies)
    mask = butterworth_transfer(image.shape, cutoff, order)
    filtered_frequencies = np.fft.ifftshift(spectrum * mask)
    result = np.fft.ifft2(filtered_frequencies).real
    return np.clip(result, 0, 255).astype(np.uint8)


def f_homomorphic(image, d0=30, gamma_low=0.8, gamma_high=1.2, c=1.0):
    """Frequency 2: homomorphic filter. Brightness is lighting times tissue. The log turns that product
    into a sum, so slow lighting changes can be reduced (gamma_low) and detail boosted (gamma_high)."""
    log_image = np.log1p(image.astype(np.float64))
    frequencies = np.fft.fft2(log_image)
    spectrum = np.fft.fftshift(frequencies)
    gain = homomorphic_transfer(image.shape, d0, gamma_low, gamma_high, c)
    filtered_frequencies = np.fft.ifftshift(spectrum * gain)
    filtered_log_image = np.fft.ifft2(filtered_frequencies).real
    result = np.expm1(filtered_log_image)
    low, high = np.percentile(result, (1, 99))
    if low == high:
        return np.clip(result, 0, 255).astype(np.uint8)
    return (np.clip((result - low) / (high - low), 0, 1) * 255).astype(np.uint8)


ENHANCERS = {
    "Bilateral": f_bilateral, "Median": f_median,
    "HE": f_he, "CLAHE": f_clahe,
    "Butterworth": f_butterworth, "Homomorphic": f_homomorphic,
}


def psnr(reference, test):
    mse = np.mean((reference.astype(float) - test.astype(float)) ** 2)
    return 100.0 if mse == 0 else 10 * np.log10(255 ** 2 / mse)


def cnr(image, liver_mask, body):
    """|liver mean - background mean| / background std. Every method uses the same background."""
    background = image[body & ~liver_mask]
    if background.size < 2 or not liver_mask.any():
        return np.nan
    background_std = background.std()
    if background_std == 0:
        return np.nan
    return abs(image[liver_mask].mean() - background.mean()) / background_std


def enhancement_scores(means):
    """Scale PSNR and CNR to 0-1 across the methods, then average them with equal weight.

    If every method has the same value in a column, each gets 0.5 for it.
    Missing or infinite values raise an error instead of being ranked.
    """
    means = np.asarray(means, dtype=float)
    if not np.isfinite(means).all():
        raise ValueError("Cannot rank enhancement methods with non-finite PSNR or CNR")
    scaled = np.zeros_like(means)
    for column in range(2):  # Column 0 is PSNR. Column 1 is CNR.
        values = means[:, column]
        lowest = values.min()
        highest = values.max()
        if highest == lowest:
            scaled[:, column] = 0.5
        else:
            scaled[:, column] = (values - lowest) / (highest - lowest)
    combined = (scaled[:, 0] + scaled[:, 1]) / 2
    return scaled, combined


def enhancement_rank_order(row):
    # Higher score comes first. CNR and method name break ties.
    return (-row["combined_score"], -row["avg_cnr"], row["method"])


def run_phase1(dataset):
    os.makedirs(RESULT_DIR, exist_ok=True)
    scores = {}
    for name in ENHANCERS:
        scores[name] = []
    for filename, image, mask in dataset:
        body = body_mask(image)
        for name, enhance_image in ENHANCERS.items():
            enhanced_image = enhance_image(image)
            fidelity = psnr(image, enhanced_image)
            contrast = cnr(enhanced_image, mask, body)
            if not np.isfinite([fidelity, contrast]).all():
                raise ValueError(f"{filename}, {name}: invalid PSNR or CNR; check liver and body background")
            # The liver's gray-level spread is reported only. It is not part of the score.
            scores[name].append((fidelity, contrast, enhanced_image[mask].std()))

    names = list(scores)
    method_averages = []
    for name in names:
        method_averages.append(np.mean(scores[name], axis=0))
    averages = np.array(method_averages)
    scaled, combined = enhancement_scores(averages[:, :2])
    rows = []
    for index, name in enumerate(names):
        fidelity, contrast, variability = averages[index]
        norm_psnr, norm_cnr = scaled[index]
        rows.append({"method": name, "avg_psnr": fidelity, "avg_cnr": contrast, "avg_liver_gray_std": variability,
                     "normalized_psnr": norm_psnr, "normalized_cnr": norm_cnr, "combined_score": combined[index]})
    rows.sort(key=enhancement_rank_order)
    best = rows[0]["method"]
    for row in rows:
        row["selected"] = row["method"] == best

    print(f"Averages over {len(dataset)} development images")
    print(f"{'method':>12} | {'PSNR (dB)':>9} | {'CNR':>7} | {'Liver std':>9} | {'PSNR 0–1':>8} | {'CNR 0–1':>8} | score")
    for row in rows:
        print(f"{row['method']:>12} | {row['avg_psnr']:9.3f} | {row['avg_cnr']:7.3f} | "
              f"{row['avg_liver_gray_std']:9.3f} | {row['normalized_psnr']:8.4f} | "
              f"{row['normalized_cnr']:8.4f} | {row['combined_score']:.4f}")
    print(f"\nBEST: {best}")

    with open(os.path.join(RESULT_DIR, "phase1_results.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with open(os.path.join(RESULT_DIR, "best_enhancer.txt"), "w") as f:
        f.write(best)

    # Report figure: the middle image and its six enhanced versions.
    filename, image, _ = dataset[len(dataset) // 2]
    fig, panels = plt.subplots(2, 4, figsize=(16, 8))
    panels = panels.ravel()
    fig.suptitle(filename)
    panels[0].imshow(image, cmap="gray", vmin=0, vmax=255)
    panels[0].set_title("Original")
    for panel, (name, enhance_image) in zip(panels[1:], ENHANCERS.items()):
        panel.imshow(enhance_image(image), cmap="gray", vmin=0, vmax=255)
        panel.set_title(name)
    for panel in panels:
        panel.axis("off")
    fig.savefig(os.path.join(RESULT_DIR, "phase1_comparison.png"), dpi=120, bbox_inches="tight")
    plt.close(fig)
    save_spectrum_figure(filename, image)
    return best


def save_spectrum_figure(filename, image):
    """Report figure for the frequency-domain filters: the slice's log-magnitude spectrum,
    each filter's transfer function, the filtered spectrum, and the image after filtering."""
    spectrum = log_magnitude_spectrum(image)
    butterworth = butterworth_transfer(image.shape)
    homomorphic = homomorphic_transfer(image.shape)
    log_image_spectrum = log_magnitude_spectrum(np.log1p(image.astype(np.float64)))
    panels_data = [
        ("Original", image, "gray"),
        ("Log-magnitude spectrum", spectrum, "gray"),
        ("Butterworth H(u,v), D0=60, n=2", butterworth, "viridis"),
        ("Spectrum x Butterworth", np.log1p(np.expm1(spectrum) * butterworth), "gray"),
        ("Butterworth output", f_butterworth(image), "gray"),
        ("Spectrum of log(1 + image)", log_image_spectrum, "gray"),
        ("Homomorphic H(u,v), D0=30", homomorphic, "viridis"),
        ("Homomorphic output", f_homomorphic(image), "gray"),
    ]
    fig, panels = plt.subplots(2, 4, figsize=(18, 9))
    fig.suptitle(f"Frequency domain, {filename}")
    for panel, (title, values, cmap) in zip(panels.ravel(), panels_data):
        shown = panel.imshow(values, cmap=cmap)
        panel.set_title(title)
        panel.axis("off")
        if cmap == "viridis":
            fig.colorbar(shown, ax=panel, fraction=0.046)
    fig.savefig(os.path.join(RESULT_DIR, "phase1_spectrum.png"), dpi=120, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------------
# Phase 2: segmentation of the enhanced image
# ----------------------------------------------------------------------------
def disk(radius):
    """Custom structuring element: filled circle."""
    y, x = np.ogrid[-radius:radius + 1, -radius:radius + 1]
    return (x ** 2 + y ** 2 <= radius ** 2).astype(np.uint8)


def clean_mask(raw, open_r=OTSU_CLEANUP_RADII[0], close_r=OTSU_CLEANUP_RADII[1]):
    """Opening removes specks and thin bridges, closing fills gaps, and hole filling fills voids."""
    mask = cv2.morphologyEx(raw.astype(np.uint8), cv2.MORPH_OPEN, disk(open_r))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, disk(close_r))
    return ndi.binary_fill_holes(mask).astype(np.uint8)


def keep_liver_component(mask):
    """Biggest blob whose centre is on the liver's side of the image (a fixed rule, see LIVER_SIDE)."""
    labeled = label(mask)
    width = mask.shape[1]
    regions = regionprops(labeled)
    good = []
    for region in regions:
        on_left = region.centroid[1] < width / 2
        if on_left == (LIVER_SIDE == "left"):
            good.append(region)
    pool = good if good else regions
    if not pool:
        return np.zeros(mask.shape, dtype=np.uint8)
    largest = pool[0]
    for region in pool:
        if region.area > largest.area:
            largest = region
    return (labeled == largest.label).astype(np.uint8)


def smooth_for_segmentation(image):
    """Gaussian smoothing before segmentation. Without it, noisy images such as CLAHE output break
    into scattered dots after thresholding, and the opening step removes them all."""
    return cv2.GaussianBlur(image, (0, 0), SEG_SIGMA)


def prepare_image(image, enhancer):
    return smooth_for_segmentation(enhancer(image)), body_mask(image)


def body_box(body):
    """First and last row and column of the body outline."""
    rows = np.flatnonzero(body.any(axis=1))
    cols = np.flatnonzero(body.any(axis=0))
    return rows[0], rows[-1], cols[0], cols[-1]


# ----------------------------------------------------------------------------
# Finding the liver from the image alone
# ----------------------------------------------------------------------------
# Segmentation never uses a ground-truth mask, not even from the training patients.
# It relies on two pieces of general anatomy and on measurements of the image itself:
#   1. The export step flips every slice into the radiology view, where the liver is on the image's left.
#   2. In the left part of the body, the liver is the largest soft organ, so its brightness is the most
#      common one there.
# Ground-truth masks are used only afterwards, to score the result (Dice, IoU, green outline).
LIVER_SIDE = "left"


class LiverBrightness(NamedTuple):
    """This image's liver brightness, measured from the image itself."""
    mean: float          # most common brightness in the liver search area
    std: float           # spread of that brightness


def liver_search_area(body):
    """The left part of the body, where the liver sits in the radiology view.
    LIVER_SEARCH_FRACTION sets how much of the body's width counts, from its left edge."""
    top, bottom, left, right = body_box(body)
    columns = np.arange(body.shape[1])[None, :]
    return body & (columns <= left + LIVER_SEARCH_FRACTION * (right - left))


def estimate_liver_brightness(enh, body):
    """Estimate the liver's brightness in this image without any mask.

    1. Keep the pixels in the liver search area.
    2. Drop the dark ones (air, lung, fat) with Otsu's threshold over the whole body.
    3. Count how many pixels have each brightness (the histogram) and smooth the counts a little.
    4. The highest peak is the liver, because it is the largest soft organ in that area.
    5. The spread comes from the width of that peak at half its height. For a bell-shaped peak,
       width at half height = 2.355 x standard deviation.
    Returns None when the body is empty or nothing is left after step 2.
    """
    if not body.any():
        return None
    pixels = enh[liver_search_area(body)]
    pixels = pixels[pixels > threshold_otsu(enh[body])]
    if pixels.size == 0:
        return None
    counts = ndi.gaussian_filter1d(np.bincount(pixels, minlength=256).astype(np.float64), 3)
    peak = int(np.argmax(counts))
    half_height = counts[peak] / 2
    low = peak
    while low > 0 and counts[low - 1] >= half_height:
        low -= 1
    high = peak
    while high < len(counts) - 1 and counts[high + 1] >= half_height:
        high += 1
    return LiverBrightness(float(peak), max((high - low) / 2.355, 1.0))


def multi_otsu_classes(enh, body, classes):
    thresholds = threshold_multiotsu(enh[body], classes=classes)
    class_map = np.digitize(enh, bins=thresholds)
    class_means = []
    for group in range(classes):
        pixels = enh[body & (class_map == group)]
        if pixels.size > 0:
            class_means.append(pixels.mean())
        else:
            class_means.append(-1e9)  # Keep an empty group far from liver brightness.
    return class_map, class_means


def multi_otsu_mask(class_map, class_means, body, liver_mean):
    liver_class = int(np.argmin(np.abs(np.array(class_means) - liver_mean)))
    raw = (class_map == liver_class) & body
    return keep_liver_component(clean_mask(raw))


def seg_multi_otsu(enh, body, classes=OTSU_CLASSES):
    """Method A, thresholding: split the body into brightness classes with Multi-Otsu and keep
    the class closest to this image's liver brightness."""
    liver = estimate_liver_brightness(enh, body)
    if liver is None:
        return np.zeros(enh.shape, dtype=np.uint8)
    class_map, class_means = multi_otsu_classes(enh, body, classes)
    return multi_otsu_mask(class_map, class_means, body, liver.mean)


def seg_watershed(enh, body, band_width=WATERSHED_SETTINGS[0], core_radius=WATERSHED_SETTINGS[1],
                  background_width=WATERSHED_SETTINGS[2]):
    """Method B, region-based: marker-controlled watershed on the Sobel edge map.

    It does not use the Multi-Otsu result. The edge map works like a landscape: flat areas are
    valleys and strong edges are ridges. Floods start from a liver marker and from background
    markers, and the liver's border ends up where they meet, on the strongest edges.

    1. Candidate tissue: pixels within band_width spreads of this image's liver brightness.
    2. Erode the candidates with a disk of core_radius so only solid interiors remain (thin bridges
       between the liver and touching organs such as the stomach break here).
    3. The liver marker is the largest interior whose centre lies in the liver search area
       (the left part of the body). Every other interior marks a different organ of similar
       brightness, so it becomes a background marker and competes with the liver flood.
    4. Outside the body, and tissue far from liver brightness (fat, air, bone), are also background markers.
    """
    liver = estimate_liver_brightness(enh, body)
    if liver is None:
        return np.zeros(enh.shape, dtype=np.uint8)
    search_area = liver_search_area(body)
    distance_from_liver = np.abs(enh.astype(np.float64) - liver.mean)

    candidates = body & (distance_from_liver <= band_width * liver.std)
    interiors = cv2.erode(candidates.astype(np.uint8), disk(core_radius))
    labeled = label(interiors)
    best_label, best_area = 0, 0
    for region in regionprops(labeled):
        centre_row, centre_col = (int(round(value)) for value in region.centroid)
        if search_area[centre_row, centre_col] and region.area > best_area:
            best_label, best_area = region.label, region.area
    if best_label == 0:
        return np.zeros(enh.shape, dtype=np.uint8)

    markers = np.zeros(enh.shape, dtype=np.int32)
    markers[~body] = 1
    clearly_not_liver = body & (distance_from_liver > background_width * liver.std)
    markers[cv2.erode(clearly_not_liver.astype(np.uint8), disk(2)) > 0] = 1
    markers[(labeled > 0) & (labeled != best_label)] = 1
    markers[labeled == best_label] = 2
    landscape = sobel(enh.astype(np.float64))  # edge strength
    flooded = watershed(landscape, markers)
    return keep_liver_component(clean_mask(flooded == 2, *WATERSHED_CLEANUP_RADII))


def dice_score(pred, truth):
    total = pred.sum() + truth.sum()
    return 2 * np.logical_and(pred, truth).sum() / total if total else 1.0


def iou_score(pred, truth):
    union = np.logical_or(pred, truth).sum()
    return np.logical_and(pred, truth).sum() / union if union else 1.0


def overlay(image, pred, truth):
    """Green = ground truth, red = our result (drawn in BGR, returned as RGB for saving/plotting)."""
    color = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    for mask, bgr in [(truth, (0, 255, 0)), (pred, (0, 0, 255))]:
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(color, contours, -1, bgr, 1)
    return cv2.cvtColor(color, cv2.COLOR_BGR2RGB)


def predict_liver_slice(image, enhancer_name="Bilateral", classes=OTSU_CLASSES, watershed_settings=WATERSHED_SETTINGS):
    """Predict both whole-liver masks for one normalized grayscale PNG image. No mask is needed.
    The two methods run independently on the same enhanced image."""
    enhancer = ENHANCERS[enhancer_name]
    enhanced, body = prepare_image(image, enhancer)
    otsu_mask = seg_multi_otsu(enhanced, body, classes)
    watershed_mask = seg_watershed(enhanced, body, *watershed_settings)
    return {"MultiOtsu": otsu_mask, "Watershed": watershed_mask}


# Prefix for each method's columns in the phase 2 CSV files.
METHOD_COLUMN_PREFIX = {"MultiOtsu": "otsu", "Watershed": "watershed"}


def evaluate_segmentation(images, image_set, enhancer_name, classes, watershed_settings):
    """Segment and score every image in one set ("training" or "test").
    Returns the image names and, for each method, one (Dice, IoU) pair per image."""
    out_dir = os.path.join(RESULT_DIR, "overlays", enhancer_name)
    os.makedirs(out_dir, exist_ok=True)
    print(f"\n{enhancer_name}, {image_set} images ({len(images)})")

    image_names = []
    scores = {}
    for name, image, truth in images:
        image_names.append(name)
        predictions = predict_liver_slice(image, enhancer_name, classes, watershed_settings)
        for method_name, pred in predictions.items():
            scores.setdefault(method_name, []).append((dice_score(pred, truth), iou_score(pred, truth)))
            cv2.imwrite(os.path.join(out_dir, f"{name[:-4]}_{method_name}_mask.png"), pred * 255)
            cv2.imwrite(os.path.join(out_dir, f"{name[:-4]}_{method_name}_overlay.png"),
                        cv2.cvtColor(overlay(image, pred, truth), cv2.COLOR_RGB2BGR))

    methods = list(scores)
    means = {}
    for method in methods:
        means[method] = np.mean(scores[method], axis=0)

    print(f"{'image':>16} | " + " | ".join(f"{method + ' Dice':>14} {'IoU':>6}" for method in methods))
    for index, name in enumerate(image_names):
        cells = [f"{scores[method][index][0]:>14.3f} {scores[method][index][1]:>6.3f}" for method in methods]
        print(f"{name:>16} | " + " | ".join(cells))
    cells = [f"{means[method][0]:>14.3f} {means[method][1]:>6.3f}" for method in methods]
    print(f"{'MEAN':>16} | " + " | ".join(cells))

    target = f"{100 * DICE_TARGET:g}%"
    # The target is applied to the mean Dice. Slices under the target are still listed
    # so they can be discussed as failure cases.
    for method in methods:
        dice_values = [dice for dice, _ in scores[method]]
        under_target = [name for name, dice in zip(image_names, dice_values) if dice < DICE_TARGET]
        verdict = "PASS" if means[method][0] >= DICE_TARGET else "FAIL"
        print(f"{method}: mean Dice {means[method][0]:.3f} -> {verdict} (target {target}). "
              f"Lowest {min(dice_values):.3f}. {len(under_target)} image(s) under {target}: {under_target}")

    return image_names, scores, means


def run_phase2(dataset, enhancer_names):
    split = split_dataset(dataset)
    development, test, _ = split
    write_split_manifest(split)
    print(f"Training images: {len(development)} (Patients other than {HOLDOUT_PATIENT}). "
          f"Test images: {len(test)} (Patient {HOLDOUT_PATIENT}).")
    classes, radii = OTSU_CLASSES, WATERSHED_SETTINGS
    print(f"Settings: Multi-Otsu classes={classes}, "
          f"Watershed (band width, core radius, background width)={radii}, Gaussian sigma={SEG_SIGMA}, "
          f"liver search area=left {LIVER_SEARCH_FRACTION:g} of the body")

    per_image, averages, settings = [], [], []
    for name in enhancer_names:
        for image_set, images in (("training", development), ("test", test)):
            image_names, scores, means = evaluate_segmentation(images, image_set, name, classes, radii)
            methods = list(scores)
            for index, image_name in enumerate(image_names):
                row = [name, image_set, image_name]
                for method in methods:
                    row += scores[method][index]
                per_image.append(row)
            average_row = [name, image_set, len(image_names)]
            for method in methods:
                average_row += list(means[method])
            averages.append(average_row)
        settings.append([name, classes, *radii, SEG_SIGMA, LIVER_SEARCH_FRACTION])

    metrics = []
    for method in methods:
        prefix = METHOD_COLUMN_PREFIX[method]
        metrics += [f"{prefix}_dice", f"{prefix}_iou"]
    for filename, columns, rows in (
        ("phase2_results.csv", ["enhancer", "image_set", "image", *metrics], per_image),
        ("phase2_means.csv", ["enhancer", "image_set", "images", *metrics], averages),
        ("phase2_settings.csv", ["enhancer", "otsu_classes", "watershed_band_width", "watershed_core_radius",
                                "watershed_background_width", "gaussian_sigma", "liver_search_fraction"], settings),
    ):
        with open(os.path.join(RESULT_DIR, filename), "w", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(columns)
            writer.writerows(rows)


def main():
    step = ""
    if len(sys.argv) > 1:
        step = sys.argv[1]
    if step == "extract":
        extract_ct_and_mask_slices()
    elif step == "export":
        export_dataset()
    elif step == "phase1":
        split = split_dataset(load_dataset(PATIENT_IDS))
        write_split_manifest(split)
        run_phase1(split[0])
    elif step == "phase2":
        if len(sys.argv) > 2:
            names = [sys.argv[2]]
        else:
            best_file = os.path.join(RESULT_DIR, "best_enhancer.txt")
            if not os.path.isfile(best_file):
                sys.exit("Run phase1 first, or supply an enhancer override.")
            with open(best_file) as fh:
                winner = fh.read().strip()
            names = ["HE", "Bilateral"]
            if winner not in names:
                names.append(winner)
        for name in names:
            if name not in ENHANCERS:
                sys.exit(f"Unknown enhancer. Choose from: {', '.join(ENHANCERS)}")
        run_phase2(load_dataset(PATIENT_IDS), names)
    else:
        sys.exit("Usage: python3 ippr_pipeline.py {extract|export|phase1|phase2 [enhancer]}")


if __name__ == "__main__":
    main()
