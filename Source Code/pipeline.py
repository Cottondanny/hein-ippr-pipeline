"""Prototype pipeline: the winning method of each phase, chained together"""
import os
import csv
import sys
import math
from typing import NamedTuple

import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.figure import Figure   # a figure that is not tied to any window, so any interface can show it
from matplotlib.patches import Patch
from scipy import ndimage as ndi
from scipy import stats
from skimage.feature import graycomatrix, graycoprops
from skimage.filters import sobel, threshold_otsu
from skimage.measure import label, regionprops
from skimage.segmentation import watershed

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))   # the Hein Pipeline folder
DATASET_DIR = os.path.join(PROJECT_DIR, "Images", "output", "dataset_percentile")
IMG_DIR = os.path.join(DATASET_DIR, "images")
FEATURES_CSV = os.path.join(DATASET_DIR, "results_features", "phase3_features.csv")
MASK_DIR = os.path.join(DATASET_DIR, "masks")    # the doctor's ground-truth liver masks

WINDOW_WIDTH = 1400   # pixels: wider figures are shrunk to fit a laptop screen when shown

# Image for the 3-panel figure: a Patient 7 testing image, never used to tune the settings.
SHOWCASE_IMAGE = "p7_slice_390.png"

# Phase 2 settings, the same values ippr_pipeline.py chose on the training images.
SEG_SIGMA = 2.0                       # Gaussian smoothing before segmentation
LIVER_SEARCH_FRACTION = 0.5           # the liver is looked for in the left half of the body
WATERSHED_SETTINGS = (2.5, 5, 3.5)    # band width, core radius, background width
WATERSHED_CLEANUP_RADII = (5, 5)      # opening and closing radius

# Phase 3 settings.
LIVER_PRIOR_BAND = 2.5    # a pixel looks like liver if it is within this many liver spreads of the liver brightness
SURROUND_WIDTH = 5        # width in pixels of the ring used for "contrast to surroundings"
GLCM_LEVELS = 32          # gray levels used for the texture (GLCM) features
GLCM_ANGLES = (0, np.pi / 4, np.pi / 2, 3 * np.pi / 4)

# Labels: 0 = no liver, 1 = liver without tumor, 2 = liver with tumor.
NO_LIVER, LIVER, LIVER_AND_TUMOR = 0, 1, 2

FEATURE_NAMES = [
    "liver_prior_score", "perimeter_to_area", "relative_major_axis", "contrast_to_surroundings",
    "glcm_correlation", "mean_gray", "solidity", "boundary_edge_strength",
    "gray_variance", "skewness", "glcm_homogeneity", "area",
    "glcm_contrast", "glcm_energy", "kurtosis", "median_gray",
]

# The columns of the features CSV, in order. Every group member's CSV must match.
CSV_COLUMNS = ["image", *FEATURE_NAMES, "liver+tumor"]


def enhance(image):
    """Smoothing that keeps edges: each pixel becomes a weighted average of
    neighbours that are both close by and similar in brightness."""
    return cv2.bilateralFilter(image, d=9, sigmaColor=25, sigmaSpace=75)


class LiverBrightness(NamedTuple):
    """This image's liver brightness, measured from the image itself."""
    mean: float
    std: float


def disk(radius):
    """Filled circle used as a structuring element."""
    y, x = np.ogrid[-radius:radius + 1, -radius:radius + 1]
    return (x ** 2 + y ** 2 <= radius ** 2).astype(np.uint8)


def body_mask(image):
    """Everything inside the patient's body outline."""
    rough = cv2.morphologyEx((image > 0).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    return ndi.binary_fill_holes(rough)


def body_width(body):
    cols = np.flatnonzero(body.any(axis=0))
    return cols[-1] - cols[0] + 1


def liver_search_area(body):
    """The left part of the body, where the liver sits in the radiology view."""
    cols = np.flatnonzero(body.any(axis=0))
    columns = np.arange(body.shape[1])[None, :]
    return body & (columns <= cols[0] + LIVER_SEARCH_FRACTION * (cols[-1] - cols[0]))


def clean_mask(raw, open_r, close_r):
    """Opening removes specks, closing fills gaps, hole filling fills voids."""
    mask = cv2.morphologyEx(raw.astype(np.uint8), cv2.MORPH_OPEN, disk(open_r))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, disk(close_r))
    return ndi.binary_fill_holes(mask)


def keep_liver_component(mask):
    """The biggest blob whose centre is in the left half of the image."""
    labeled = label(mask)
    regions = regionprops(labeled)
    left = [region for region in regions if region.centroid[1] < mask.shape[1] / 2]
    pool = left or regions
    if not pool:
        return np.zeros(mask.shape, dtype=bool)
    largest = max(pool, key=lambda region: region.area)
    return labeled == largest.label


def estimate_liver_brightness(smoothed, body):
    """The most common brightness in the liver search area, after dark pixels
    (air, lung, fat) are removed with Otsu. The spread is the width of that
    histogram peak at half its height divided by 2.355."""
    if not body.any():
        return None
    pixels = smoothed[liver_search_area(body)]
    pixels = pixels[pixels > threshold_otsu(smoothed[body])]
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


def segment_liver(smoothed, body, liver):
    """Flood the Sobel edge map from a liver marker and background markers.
    The liver border ends up where the floods meet, on the strongest edges."""
    band_width, core_radius, background_width = WATERSHED_SETTINGS
    search_area = liver_search_area(body)
    distance_from_liver = np.abs(smoothed.astype(np.float64) - liver.mean)

    # Liver marker: the largest eroded liver-bright area whose centre is in the search area.
    candidates = body & (distance_from_liver <= band_width * liver.std)
    labeled = label(cv2.erode(candidates.astype(np.uint8), disk(core_radius)))
    best_label, best_area = 0, 0
    for region in regionprops(labeled):
        centre_row, centre_col = (int(round(value)) for value in region.centroid)
        if search_area[centre_row, centre_col] and region.area > best_area:
            best_label, best_area = region.label, region.area
    if best_label == 0:
        return np.zeros(smoothed.shape, dtype=bool)

    # Background markers: outside the body, clearly non-liver tissue, and other liver-bright organs.
    markers = np.zeros(smoothed.shape, dtype=np.int32)
    markers[~body] = 1
    clearly_not_liver = body & (distance_from_liver > background_width * liver.std)
    markers[cv2.erode(clearly_not_liver.astype(np.uint8), disk(2)) > 0] = 1
    markers[(labeled > 0) & (labeled != best_label)] = 1
    markers[labeled == best_label] = 2
    flooded = watershed(sobel(smoothed.astype(np.float64)), markers)
    return keep_liver_component(clean_mask(flooded == 2, *WATERSHED_CLEANUP_RADII))


def glcm_features(enhanced, region):
    """Texture from the gray-level co-occurrence matrix (GLCM) of the region only.
    Pixels outside the region get level 0, and that row and column are dropped,
    so only neighbour pairs that are both inside the region are counted."""
    rows, cols = np.nonzero(region)
    box = (slice(rows.min(), rows.max() + 1), slice(cols.min(), cols.max() + 1))
    levels = enhanced[box].astype(np.int32) * GLCM_LEVELS // 256 + 1
    levels[~region[box]] = 0
    matrix = graycomatrix(levels, distances=[1], angles=GLCM_ANGLES, levels=GLCM_LEVELS + 1, symmetric=True)
    matrix = matrix[1:, 1:]
    return {f"glcm_{prop}": graycoprops(matrix, prop).mean()
            for prop in ("contrast", "correlation", "energy", "homogeneity")}


def liver_features(enhanced, smoothed, body, liver_mask, liver):
    """The 16 features of the liver region. Every value is 0 when no liver was found."""
    if not liver_mask.any():
        return dict.fromkeys(FEATURE_NAMES, 0.0)

    shape = regionprops(liver_mask.astype(np.uint8))[0]
    values = enhanced[liver_mask].astype(np.float64)
    looks_like_liver = liver_search_area(body) & (np.abs(smoothed - liver.mean) <= LIVER_PRIOR_BAND * liver.std)
    ring = cv2.dilate(liver_mask.astype(np.uint8), disk(SURROUND_WIDTH)).astype(bool) & ~liver_mask & body
    boundary = liver_mask & ~cv2.erode(liver_mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    features = {
        "liver_prior_score": looks_like_liver[liver_mask].mean(),
        "perimeter_to_area": shape.perimeter / shape.area,
        "relative_major_axis": shape.axis_major_length / body_width(body),
        "contrast_to_surroundings": values.mean() - enhanced[ring].mean(),
        "mean_gray": values.mean(),
        "solidity": shape.solidity,
        "boundary_edge_strength": sobel(enhanced.astype(np.float64))[boundary].mean(),
        "gray_variance": values.var(),
        "skewness": stats.skew(values),
        "area": shape.area,
        "kurtosis": stats.kurtosis(values),
        "median_gray": np.median(values),
        **glcm_features(enhanced, liver_mask),
    }
    return {name: float(features[name]) for name in FEATURE_NAMES}


class SliceResult(NamedTuple):
    enhanced: np.ndarray
    liver_mask: np.ndarray
    features: dict     # FEATURE_NAMES -> value


def process_slice(image):
    """Run phases 1 to 3 on one grayscale uint8 slice in the radiology view. No mask is needed."""
    if image.ndim != 2 or image.dtype != np.uint8:
        raise ValueError(f"Expected a 2D grayscale uint8 image, got shape {image.shape} and type {image.dtype}. "
                         "Load PNGs with cv2.imread(path, cv2.IMREAD_GRAYSCALE).")
    enhanced = enhance(image)
    smoothed = cv2.GaussianBlur(enhanced, (0, 0), SEG_SIGMA)
    body = body_mask(image)
    liver = estimate_liver_brightness(smoothed, body)
    liver_mask = np.zeros(image.shape, dtype=bool) if liver is None else segment_liver(smoothed, body, liver)
    return SliceResult(enhanced, liver_mask, liver_features(enhanced, smoothed, body, liver_mask, liver))


def read_gray(folder, name):
    """One PNG as a grayscale uint8 image. cv2.imread returns None instead of failing, so check."""
    image = cv2.imread(os.path.join(folder, name), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Could not read {os.path.join(folder, name)}")
    return image


def testing_image_names():
    """The images marked "testing" in split.csv, in slice order."""
    split_path = os.path.join(DATASET_DIR, "results_enhancement", "split.csv")
    if not os.path.isfile(split_path):
        sys.exit(f"No {split_path}. Run phase1 in ippr_pipeline.py first.")
    with open(split_path, newline="") as fh:
        return sorted(row["image"] for row in csv.DictReader(fh) if row["split"] == "testing")


def image_label(row):
    """0 = no liver, 1 = liver without tumor, 2 = liver with tumor, from a labels.csv row."""
    if row["liver"] == "0":
        return NO_LIVER
    return LIVER_AND_TUMOR if row["tumor"] == "1" else LIVER


def run_on_dataset():
    """Extract the 16 features from every image in labels.csv and write one row per image."""
    labels_path = os.path.join(DATASET_DIR, "labels.csv")
    if not os.path.isfile(labels_path):
        sys.exit(f"No {labels_path}. Run export in ippr_pipeline.py first.")
    with open(labels_path, newline="") as fh:
        label_rows = list(csv.DictReader(fh))
    # The "testing" images in split.csv are kept out of this CSV, to test the prototype and classifier later.
    testing = set(testing_image_names())

    rows = []
    for label_row in label_rows:
        name = label_row["image"]
        if name in testing:
            continue
        result = process_slice(read_gray(IMG_DIR, name))
        features = [result.features[feature] for feature in FEATURE_NAMES]
        rows.append([name, *features, image_label(label_row)])

    os.makedirs(os.path.dirname(FEATURES_CSV), exist_ok=True)
    with open(FEATURES_CSV, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(CSV_COLUMNS)
        writer.writerows(rows)
    labels = [row[-1] for row in rows]
    print(f"{len(rows)} images ({len(testing)} testing images left out). Label 0 (no liver): {labels.count(NO_LIVER)}, "
          f"1 (liver, no tumor): {labels.count(LIVER)}, 2 (liver + tumor): {labels.count(LIVER_AND_TUMOR)}")
    print(f"Saved {FEATURES_CSV}")


RED, GREEN, YELLOW = (255, 0, 0), (0, 200, 0), (255, 220, 0)


def draw_border(color_image, mask, rgb):
    """Draw the outer border of a mask, 2 pixels thick, onto an RGB image."""
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(color_image, contours, -1, rgb, 2)


def tint(color_image, mask, rgb, strength=0.45):
    """Paint a see-through colour over the pixels inside a mask."""
    color_image[mask] = ((1 - strength) * color_image[mask] + strength * np.array(rgb)).astype(np.uint8)


def dice_and_iou(ours, truth):
    """Dice = 2 x overlap / (our size + doctor's size). IoU = overlap / everything either marked."""
    both = (ours & truth).sum()
    total = ours.sum() + truth.sum()
    union = (ours | truth).sum()
    dice = float(2 * both / total) if total else 1.0
    iou = float(both / union) if union else 1.0
    return dice, iou


def ours_picture(image, ours):
    """The CT slice with our liver in red."""
    picture = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    tint(picture, ours, RED)
    draw_border(picture, ours, RED)
    return picture


def truth_picture(image, truth):
    """The CT slice with the doctor's liver in green."""
    picture = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    tint(picture, truth, GREEN)
    draw_border(picture, truth, GREEN)
    return picture


def overlap_picture(image, ours, truth):
    """The CT slice with yellow = both agree, red = ours only, green = doctor only."""
    picture = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    tint(picture, ours & truth, YELLOW, 0.55)
    tint(picture, ours & ~truth, RED, 0.75)
    tint(picture, truth & ~ours, GREEN, 0.75)
    draw_border(picture, truth, GREEN)
    draw_border(picture, ours, RED)
    return picture


def colour_key():
    """The legend squares for the overlap picture."""
    return [Patch(color=np.array(YELLOW) / 255, label="Both agree"),
            Patch(color=np.array(RED) / 255, label="Ours only (extra)"),
            Patch(color=np.array(GREEN) / 255, label="Doctor only (missed)")]


def make_showcase(image, ours, truth=None, name=""):
    """The figure for one slice: our liver, the doctor's liver, and the overlap.
    Without a doctor's mask (a new scan) only our liver is shown."""
    left_title = f"Our segmentation result ({name})" if name else "Our segmentation result"
    if truth is None:
        figure = Figure(figsize=(6.5, 6.5), layout="constrained")
        panel = figure.subplots()
        panel.imshow(ours_picture(image, ours))
        panel.set_title(left_title, fontsize=14)
        panel.axis("off")
        return figure

    truth = np.asarray(truth) > 0
    if truth.shape != image.shape:
        raise ValueError(f"The doctor's mask is {truth.shape} but the image is {image.shape}.")
    dice, iou = dice_and_iou(ours, truth)
    figure = Figure(figsize=(18, 6.5), layout="constrained")
    panels = figure.subplots(1, 3)
    pictures = (ours_picture(image, ours), truth_picture(image, truth), overlap_picture(image, ours, truth))
    titles = (left_title, "Doctor's ground truth", f"Overlap (Dice {dice:.3f}, IoU {iou:.3f})")
    for panel, picture, title in zip(panels, pictures, titles):
        panel.imshow(picture)
        panel.set_title(title, fontsize=14)
        panel.axis("off")
    panels[2].legend(handles=colour_key(), loc="lower right", fontsize=10, framealpha=0.9)
    return figure


def show(windows):
    """Open each (window title, figure) pair in its own window, like a plot in R.
    The command waits until every window is closed."""
    for title, figure in windows:
        figure.set_dpi(min(figure.dpi, WINDOW_WIDTH / figure.get_figwidth()))
        plt.figure(figure).canvas.manager.set_window_title(title)
    plt.show()


def show_segmentation_showcase(name=SHOWCASE_IMAGE):
    """The "showcase" command: show the figure for one dataset image."""
    image = read_gray(IMG_DIR, name)
    truth = read_gray(MASK_DIR, name) > 0
    ours = process_slice(image).liver_mask   # the ground truth is NOT used to find the liver
    dice, iou = dice_and_iou(ours, truth)
    print(f"{name}: Dice {dice:.3f}, IoU {iou:.3f}")
    show([(name, make_showcase(image, ours, truth, name[:-4]))])


class TestedImage(NamedTuple):
    name: str                 # without ".png"
    image: np.ndarray
    truth: np.ndarray         # the doctor's mask
    result: SliceResult       # our liver mask and the 16 features, for the classifier
    dice: float
    iou: float

    def showcase(self):
        return make_showcase(self.image, self.result.liver_mask, self.truth, self.name)


class TestingRun(NamedTuple):
    images: list              # TestedImage per testing image, in the order given
    best: TestedImage         # highest Dice
    worst: TestedImage        # lowest Dice (the first one on a tie)
    mean_dice: float
    overview: Figure          # every testing image in one grid


def make_overview(images, best, worst):
    """One figure with the overlap picture of every image, at most 5 per row."""
    columns = min(5, len(images))
    rows = math.ceil(len(images) / columns)
    figure = Figure(figsize=(3.6 * columns, 3.9 * rows + 0.6), layout="constrained")
    panels = figure.subplots(rows, columns, squeeze=False).ravel()
    for panel in panels:
        panel.axis("off")
    for panel, tested in zip(panels, images):
        panel.imshow(overlap_picture(tested.image, tested.result.liver_mask, tested.truth))
        tag = "  (BEST)" if tested is best else "  (WORST)" if tested is worst else ""
        panel.set_title(f"{tested.name}\nDice {tested.dice:.3f}{tag}", fontsize=11)
    figure.legend(handles=colour_key(), loc="outside lower center", ncol=3, fontsize=10)
    return figure


def run_testing_images(image_dir, mask_dir, names=None):
    """Segment every image, score it against the doctor's mask (same file name in mask_dir), and pick
    the best and the worst by Dice. names defaults to every PNG in image_dir."""
    if names is None:
        names = sorted(name for name in os.listdir(image_dir) if name.endswith(".png"))
    images = []
    for name in names:
        image = read_gray(image_dir, name)
        truth = read_gray(mask_dir, name) > 0
        result = process_slice(image)
        images.append(TestedImage(name[:-4], image, truth, result, *dice_and_iou(result.liver_mask, truth)))
    best = max(images, key=lambda tested: tested.dice)
    worst = min(images, key=lambda tested: tested.dice)
    mean_dice = float(np.mean([tested.dice for tested in images]))
    return TestingRun(images, best, worst, mean_dice, make_overview(images, best, worst))


def show_testing_run(image_dir, mask_dir, names=None):
    """The "testing" command: print every score and show the overview, best and worst figures."""
    run = run_testing_images(image_dir, mask_dir, names)
    print(f"{'image':>16} | {'Dice':>6} | {'IoU':>6}")
    for tested in run.images:
        print(f"{tested.name + '.png':>16} | {tested.dice:6.3f} | {tested.iou:6.3f}")
    print(f"Mean Dice {run.mean_dice:.3f}. Best {run.best.name}.png ({run.best.dice:.3f}), "
          f"worst {run.worst.name}.png ({run.worst.dice:.3f}).")
    show([("All testing images", run.overview),
          (f"Best: {run.best.name}", run.best.showcase()),
          (f"Worst: {run.worst.name}", run.worst.showcase())])


def main():
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "showcase":
        show_segmentation_showcase(sys.argv[2] if len(sys.argv) > 2 else SHOWCASE_IMAGE)
    elif command == "testing" and len(sys.argv) > 3:
        show_testing_run(sys.argv[2], sys.argv[3])
    elif command == "testing":
        show_testing_run(IMG_DIR, MASK_DIR, testing_image_names())
    else:
        run_on_dataset()


if __name__ == "__main__":
    main()
