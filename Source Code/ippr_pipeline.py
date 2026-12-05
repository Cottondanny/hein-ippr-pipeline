"""Whole-liver CT pipeline.

main() handles the terminal commands. run_phase1() compares enhancers.
run_phase2() calibrates and evaluates the segmenters. A prototype can call
predict_liver_slice() directly with one normalized image and the learned settings.
"""
import os
import re
import sys
import csv
 
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")                # save figures to files instead of opening windows
import matplotlib.pyplot as plt
from scipy import ndimage as ndi
from skimage.filters import sobel, threshold_multiotsu, threshold_otsu
from skimage.segmentation import watershed
from skimage.measure import label, regionprops

from ippr_settings import (
    BODY_PCT, DATASET_DIR, DICE_TARGET, HOLDOUT_PATIENT, IMG_DIR, MASK_DIR,
    NORMAL_PER_PATIENT, NPY_ROOT, N_TEST, OTSU_CLASS_COUNTS, OTSU_CLEANUP_RADII,
    PATIENT_IDS, RESULT_DIR, SEG_SIGMA, SEGMENTATION_TEMPLATE, TUMOR_PER_PATIENT,
    VOLUME_TEMPLATE, WATERSHED_CLEANUP_RADII, WATERSHED_DILATE_RADII,
    WATERSHED_ERODE_RADII,
)

# ----------------------------------------------------------------------------
# STEP 0: save CT and mask slices, then export matching PNGs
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
    """.npy slices -> 8-bit PNG images + masks + labels.csv (picks a balanced set of slices per patient)."""
    patient_files = {}
    for patient_id in PATIENT_IDS:
        ct_dir = os.path.join(NPY_ROOT, "CT_Slices", f"Patient_{patient_id}")
        seg_dir = os.path.join(NPY_ROOT, "Segmentation_Slices", f"Patient_{patient_id}")
        if not os.path.isdir(ct_dir) or not os.path.isdir(seg_dir):
            sys.exit(f"Patient {patient_id}: missing paired .npy folders under {NPY_ROOT}. Run extract or set IPPR_NPY.")
        ct_files = npy_filenames(ct_dir)
        seg_files = npy_filenames(seg_dir)
        if not ct_files or ct_files != seg_files:
            raise ValueError(f"Patient {patient_id}: CT and segmentation filenames must form matching pairs")
        patient_files[patient_id] = ct_dir, seg_dir, sorted(ct_files, key=sort_key)

    os.makedirs(IMG_DIR, exist_ok=True)
    os.makedirs(MASK_DIR, exist_ok=True)
    labels = []
    for patient_id, (ct_dir, seg_dir, files) in patient_files.items():
        liver, tumor = [], []
        for filename in files:                         # keep only yes/no flags so 400-slice patients don't eat memory
            mask = np.load(os.path.join(seg_dir, filename))
            if (mask >= 1).any():
                liver.append(filename)
            if (mask == 2).any():
                tumor.append(filename)
        tumor_set = set(tumor)
        lo, hi = int(len(liver) * 0.1), int(len(liver) * 0.9)          # skip the tiny slices at both ends
        central = []
        for filename in liver[lo:hi]:
            if filename not in tumor_set:
                central.append(filename)
        normal_slices = evenly(central, NORMAL_PER_PATIENT)
        tumor_slices = evenly(tumor, TUMOR_PER_PATIENT)
        picks = sorted(set(normal_slices + tumor_slices), key=sort_key)
        for filename in picks:
            name = f"p{patient_id}_{filename[:-4]}.png"                              # e.g. p1_slice_045.png
            ct = np.load(os.path.join(ct_dir, filename)).astype(np.float64)
            mask = np.load(os.path.join(seg_dir, filename))
            if ct.ndim != 2 or ct.shape != mask.shape:
                raise ValueError(f"{name}: expected matching 2D CT and segmentation arrays")
            if not cv2.imwrite(os.path.join(IMG_DIR, name), to_uint8(ct)):
                raise OSError(f"Could not save image {name}")
            if not cv2.imwrite(os.path.join(MASK_DIR, name), (mask >= 1).astype(np.uint8) * 255):
                raise OSError(f"Could not save mask {name}")
            labels.append([name, 1, int(filename in tumor_set)])              # liver=1 always, tumor=1 if present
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
        patient, slice_number = sort_key(entry[0])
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
    """Everything inside the patient's body outline (used as 'background + organs' region)."""
    rough = cv2.morphologyEx((image > 0).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    return ndi.binary_fill_holes(rough)
 
 
# ----------------------------------------------------------------------------
# PHASE 1: six enhancers, ALL applied to the original image
# ----------------------------------------------------------------------------
def f_bilateral(image):        # spatial 1: edge-preserving smoothing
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
 
 
def f_butterworth(image, cutoff=60, order=2):   # frequency 1: lowpass (keeps smooth stuff, drops fast noise)
    frequencies = np.fft.fft2(image)
    spectrum = np.fft.fftshift(frequencies)
    mask = 1 / (1 + (distance_from_center(image.shape) / cutoff) ** (2 * order))
    filtered_frequencies = np.fft.ifftshift(spectrum * mask)
    result = np.fft.ifft2(filtered_frequencies).real
    return np.clip(result, 0, 255).astype(np.uint8)
 
 
def f_homomorphic(image, d0=30, gamma_low=0.8, gamma_high=1.2, c=1.0):
    """frequency 2: homomorphic. Brightness = lighting x tissue, log turns the multiplication into addition,
    so we can calm the slow lighting changes (gamma_low) and boost the detail (gamma_high)."""
    log_image = np.log1p(image.astype(np.float64))
    frequencies = np.fft.fft2(log_image)
    spectrum = np.fft.fftshift(frequencies)
    distance_squared = distance_from_center(image.shape) ** 2
    gain = (gamma_high - gamma_low) * (1 - np.exp(-c * distance_squared / d0 ** 2)) + gamma_low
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
    """|liver mean - background mean| / background std. Same background for every method, so it's fair."""
    background = image[body & ~liver_mask]
    if background.size < 2 or not liver_mask.any():
        return np.nan
    background_std = background.std()
    if background_std == 0:
        return np.nan
    return abs(image[liver_mask].mean() - background.mean()) / background_std


def enhancement_scores(means):
    """Min-max PSNR and CNR across methods, then give each column half the weight.

    A constant column contributes 0.5 for every method. Invalid values stop
    ranking so every method is compared on the same slices and both metrics.
    Exact score ties prefer higher raw CNR, then alphabetical method name.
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
    name, fidelity, contrast, variability, norm_psnr, norm_cnr, score, selected = row
    # Higher score comes first. CNR and method name break ties.
    return (-score, -contrast, name)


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
            # Grayscale variability reflects both grain and genuine tissue differences.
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
        rows.append([name, fidelity, contrast, variability, norm_psnr, norm_cnr, combined[index], False])
    rows.sort(key=enhancement_rank_order)
    rows[0][-1] = True
    best = rows[0][0]

    print(f"Averages over {len(dataset)} development images")
    print(f"{'method':>12} | {'PSNR (dB)':>9} | {'CNR':>7} | {'Liver std':>9} | {'PSNR 0–1':>8} | {'CNR 0–1':>8} | score")
    for name, fidelity, contrast, variability, norm_psnr, norm_cnr, score, _ in rows:
        print(f"{name:>12} | {fidelity:9.3f} | {contrast:7.3f} | {variability:9.3f} | "
              f"{norm_psnr:8.4f} | {norm_cnr:8.4f} | {score:.4f}")
    print(f"\nBEST: {best}")
 
    with open(os.path.join(RESULT_DIR, "phase1_results.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["method", "avg_psnr", "avg_cnr", "avg_liver_gray_std",
                         "normalized_psnr", "normalized_cnr", "combined_score", "selected"])
        writer.writerows(rows)
    with open(os.path.join(RESULT_DIR, "best_enhancer.txt"), "w") as f:
        f.write(best)
 
    # picture for the report: original + 6 enhanced, on the middle image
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
    return best
 
 
# ----------------------------------------------------------------------------
# PHASE 2: segmentation ON TOP OF the best enhanced image
# ----------------------------------------------------------------------------
def disk(radius):
    """Custom structuring element: filled circle."""
    y, x = np.ogrid[-radius:radius + 1, -radius:radius + 1]
    return (x ** 2 + y ** 2 <= radius ** 2).astype(np.uint8)
 
 
def clean_mask(raw, open_r=OTSU_CLEANUP_RADII[0], close_r=OTSU_CLEANUP_RADII[1]):
    """Opening removes specks/thin bridges, closing fills gaps, fill_holes fills voids."""
    mask = cv2.morphologyEx(raw.astype(np.uint8), cv2.MORPH_OPEN, disk(open_r))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, disk(close_r))
    return ndi.binary_fill_holes(mask).astype(np.uint8)
 
 
def keep_liver_component(mask, side):
    """Biggest blob whose centre is on the liver's side of the image (side is LEARNED from training masks)."""
    labeled = label(mask)
    width = mask.shape[1]
    regions = regionprops(labeled)
    good = []
    for region in regions:
        on_left = region.centroid[1] < width / 2
        if on_left == (side == "left"):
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
    """Gaussian smoothing as the first step of segmentation. Without it, noisy (especially CLAHE) images
    break into salt-and-pepper after thresholding and morphological opening deletes everything."""
    return cv2.GaussianBlur(image, (0, 0), SEG_SIGMA)
 
 
def prepare(entry, enhancer):
    name, image, truth = entry
    enhanced, body = prepare_image(image, enhancer)
    return name, image, enhanced, truth.astype(np.uint8), body


def prepare_image(image, enhancer):
    return smooth_for_segmentation(enhancer(image)), body_mask(image)
 
 
def learn_reference(prepared):
    """From TRAINING images only: typical liver brightness in the enhanced image + which side the liver is on."""
    liver_pixels = []
    columns = []
    for filename, original, enhanced, truth, body in prepared:
        liver_pixels.append(enhanced[truth > 0])
        center_row, center_column = ndi.center_of_mass(truth)
        columns.append(center_column)
    values = np.concatenate(liver_pixels)
    side = "left" if np.mean(columns) < prepared[0][1].shape[1] / 2 else "right"
    return values.mean(), values.std(), side
 
 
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


def multi_otsu_mask(class_map, class_means, body, ref_mean, side):
    liver_class = int(np.argmin(np.abs(np.array(class_means) - ref_mean)))
    raw = (class_map == liver_class) & body
    return keep_liver_component(clean_mask(raw), side)


# Method A (thresholding): Multi-Otsu, keep the brightness class closest to the typical liver brightness
def seg_multi_otsu(enh, body, ref_mean, side, classes=4):
    class_map, class_means = multi_otsu_classes(enh, body, classes)
    return multi_otsu_mask(class_map, class_means, body, ref_mean, side)
 
# Method B: marker-controlled watershed on the edge (gradient) map
def seg_watershed(enh, body, ref_mean, side, classes=4, erode_r=10, dilate_r=10):
    rough = seg_multi_otsu(enh, body, ref_mean, side, classes)
    return watershed_from_rough(enh, rough, side, erode_r, dilate_r)


def watershed_from_rough(enh, rough, side, erode_r, dilate_r):
    """Think of the Sobel edge map as a landscape: flat areas are valleys, strong edges are ridges.
    We plant a 'sure liver' marker and a 'sure not-liver' marker, then flood from both.
    The two floods meet on the ridge = the strongest edge between them, so the border snaps to a real edge."""
    if not rough.any():
        return rough
    sure_liver = cv2.erode(rough, disk(erode_r))                    # shrink: pixels we are certain about
    if not sure_liver.any():
        sure_liver = cv2.erode(rough, disk(max(1, erode_r // 3)))   # small liver: shrink less
    if not sure_liver.any():
        return rough
    sure_background = 1 - cv2.dilate(rough, disk(dilate_r))         # grow: everything clearly outside
    markers = np.zeros(enh.shape, dtype=np.int32)
    markers[sure_background > 0] = 1
    markers[sure_liver > 0] = 2
    landscape = sobel(enh.astype(np.float64))                       # edge strength
    flooded = watershed(landscape, markers)
    return keep_liver_component(clean_mask(flooded == 2, *WATERSHED_CLEANUP_RADII), side)
 
 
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
 
 
def tune_segmentation(development, enhancer_names):
    """Use pooled development Dice to choose one setting for the compared enhancers."""
    references = {}
    training_images = []
    for name in enhancer_names:
        prepared = []
        for entry in development:
            prepared.append(prepare(entry, ENHANCERS[name]))
        references[name] = learn_reference(prepared)
        brightness, _, side = references[name]
        for filename, original, enhanced, truth, body in prepared:
            training_images.append((enhanced, body, truth, brightness, side))

    # First choose the brightness class count with the highest mean Dice.
    best_score = -1
    for classes in OTSU_CLASS_COUNTS:
        scores = []
        for enhanced, body, truth, brightness, side in training_images:
            prediction = seg_multi_otsu(enhanced, body, brightness, side, classes)
            scores.append(dice_score(prediction, truth))
        average = np.mean(scores)
        if average > best_score:
            best_score = average
            best_classes = classes

    # The rough mask stays the same while we try different marker sizes.
    watershed_inputs = []
    for enhanced, body, truth, brightness, side in training_images:
        rough = seg_multi_otsu(enhanced, body, brightness, side, best_classes)
        watershed_inputs.append((enhanced, rough, truth, side))

    best_score = -1
    for erosion in WATERSHED_ERODE_RADII:
        for dilation in WATERSHED_DILATE_RADII:
            scores = []
            for enhanced, rough, truth, side in watershed_inputs:
                prediction = watershed_from_rough(enhanced, rough, side, erosion, dilation)
                scores.append(dice_score(prediction, truth))
            average = np.mean(scores)
            if average > best_score:
                best_score = average
                best_radii = (erosion, dilation)

    return references, best_classes, best_radii


def predict_liver_slice(image, enhancer_name, reference, classes, radii):
    """Predict both whole-liver masks for one normalized grayscale PNG image."""
    liver_brightness, _, liver_side = reference
    erosion_radius, dilation_radius = radii
    enhancer = ENHANCERS[enhancer_name]
    enhanced, body = prepare_image(image, enhancer)
    rough_mask = seg_multi_otsu(enhanced, body, liver_brightness, liver_side, classes)
    watershed_mask = watershed_from_rough(enhanced, rough_mask, liver_side, erosion_radius, dilation_radius)
    return {"MultiOtsu": rough_mask, "Watershed": watershed_mask}


def evaluate_segmentation(test, enhancer_name, reference, classes, radii):
    ref_mean, ref_std, side = reference
    out_dir = os.path.join(RESULT_DIR, "overlays", enhancer_name)
    os.makedirs(out_dir, exist_ok=True)
    print(f"\n{enhancer_name}: development liver brightness {ref_mean:.1f} +/- {ref_std:.1f}, side {side}")

    rows = []
    for name, image, truth in test:
        predictions = predict_liver_slice(image, enhancer_name, reference, classes, radii)
        row = [name]
        for method_name, pred in predictions.items():
            row += [dice_score(pred, truth), iou_score(pred, truth)]
            cv2.imwrite(os.path.join(out_dir, f"{name[:-4]}_{method_name}_mask.png"), pred * 255)
            cv2.imwrite(os.path.join(out_dir, f"{name[:-4]}_{method_name}_overlay.png"),
                        cv2.cvtColor(overlay(image, pred, truth), cv2.COLOR_RGB2BGR))
        rows.append(row)
 
    print(f"\n{'image':>16} | {'Otsu Dice':>9} {'IoU':>6} | {'Watershed Dice':>14} {'IoU':>6}")
    for r in rows:
        print(f"{r[0]:>16} | {r[1]:>9.3f} {r[2]:>6.3f} | {r[3]:>14.3f} {r[4]:>6.3f}")
    image_scores = []
    for row in rows:
        image_scores.append(row[1:])  # Skip the filename.
    means = np.mean(image_scores, axis=0)
    print(f"{'MEAN':>16} | {means[0]:>9.3f} {means[1]:>6.3f} | {means[2]:>14.3f} {means[3]:>6.3f}")
    target = f"{100 * DICE_TARGET:g}%"
    for label_name, col in [("MultiOtsu", 1), ("Watershed", 3)]:
        verdict = "PASS" if means[col - 1] >= DICE_TARGET else f"BELOW {target}"
        fails = []
        for row in rows:
            if row[col] < DICE_TARGET:
                fails.append(row[0])
        print(f"{label_name}: mean Dice {means[col - 1]:.3f} -> {verdict}; images under {target}: {fails}")
 
    return rows, means


def run_phase2(dataset, enhancer_names):
    split = split_dataset(dataset)
    development, test, _ = split
    write_split_manifest(split)
    print(f"Tuning on {len(development)} development images. Evaluating {len(test)} Patient {HOLDOUT_PATIENT} images.")
    references, classes, radii = tune_segmentation(development, enhancer_names)
    print(f"Shared settings: Multi-Otsu classes={classes}, Watershed (erode, dilate)={radii}, Gaussian sigma={SEG_SIGMA}")

    per_image, averages, settings = [], [], []
    for name in enhancer_names:
        rows, means = evaluate_segmentation(test, name, references[name], classes, radii)
        for row in rows:
            per_image.append([name] + row)
        averages.append([name, len(rows), *means])
        settings.append([name, classes, *radii, SEG_SIGMA, *references[name]])

    metrics = ["otsu_dice", "otsu_iou", "watershed_dice", "watershed_iou"]
    for filename, columns, rows in (
        ("phase2_results.csv", ["enhancer", "image", *metrics], per_image),
        ("phase2_means.csv", ["enhancer", "images", *metrics], averages),
        ("phase2_settings.csv", ["enhancer", "otsu_classes", "watershed_erode", "watershed_dilate",
                                "gaussian_sigma", "liver_mean", "liver_std", "liver_side"], settings),
    ):
        with open(os.path.join(RESULT_DIR, filename), "w", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(columns)
            writer.writerows(rows)
 
 
# ----------------------------------------------------------------------------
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
