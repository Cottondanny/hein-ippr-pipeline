"""Load shared pipeline settings and optional teammate overrides."""

from configparser import ConfigParser
import os


SOURCE_DIR = os.path.dirname(os.path.realpath(__file__))
PROJECT_DIR = os.path.dirname(SOURCE_DIR)

config = ConfigParser(interpolation=None)
with open(os.path.join(SOURCE_DIR, "pipeline.ini"), encoding="utf-8") as shared:
    config.read_file(shared)
personal_config = os.environ.get("IPPR_CONFIG")
if personal_config:
    with open(os.path.expanduser(personal_config), encoding="utf-8") as personal:
        config.read_file(personal)


def configured_path(key, default, env_var=None):
    if env_var:
        override = os.environ.get(env_var)
        if override:
            return os.path.expanduser(override)
    value = config.get("paths", key, fallback=None)
    if value is None:
        return default
    return os.path.join(PROJECT_DIR, os.path.expanduser(value))


def integers(section, key):
    numbers = []
    for part in config.get(section, key).split(","):
        numbers.append(int(part.strip()))
    return tuple(numbers)


IMAGES_DIR = configured_path("data_root", os.path.join(PROJECT_DIR, "Images"))
SOURCE_IMAGES_DIR = configured_path("source_dir", os.path.join(IMAGES_DIR, "source"))
OUTPUT_IMAGES_DIR = configured_path("output_dir", os.path.join(IMAGES_DIR, "output"))
VOLUME_TEMPLATE = os.path.join(SOURCE_IMAGES_DIR, "volume", "volume-{pid}.nii")
SEGMENTATION_TEMPLATE = os.path.join(SOURCE_IMAGES_DIR, "segmentation", "segmentation-{pid}.nii")
NPY_ROOT = configured_path("npy_root", os.path.join(OUTPUT_IMAGES_DIR, "ct_and_mask_slices"), "IPPR_NPY")
DATASET_DIR = configured_path("dataset_dir", os.path.join(OUTPUT_IMAGES_DIR, "dataset_percentile"), "IPPR_DATASET")
RESULT_DIR = configured_path("results_dir", os.path.join(DATASET_DIR, "results_enhancement"), "IPPR_RESULTS")
EXPERIMENT_RESULT_DIR = configured_path(
    "experiment_results_dir", os.path.join(DATASET_DIR, "segmentation_development"), "IPPR_EXPERIMENT_RESULTS"
)
IMG_DIR = os.path.join(DATASET_DIR, "images")
MASK_DIR = os.path.join(DATASET_DIR, "masks")

PATIENT_IDS = integers("split", "patient_ids")
HOLDOUT_PATIENT = config.getint("split", "holdout_patient")
N_TEST = config.getint("split", "evaluation_slices")
NORMAL_PER_PATIENT = config.getint("export", "normal_per_patient")
TUMOR_PER_PATIENT = config.getint("export", "tumor_per_patient")
BODY_PCT = integers("export", "body_percentiles")
DICE_TARGET = config.getfloat("segmentation", "dice_target")
SEG_SIGMA = config.getfloat("segmentation", "gaussian_sigma")
OTSU_CLASS_COUNTS = integers("segmentation", "otsu_class_counts")
OTSU_CLEANUP_RADII = integers("segmentation", "otsu_cleanup_radii")
WATERSHED_ERODE_RADII = integers("segmentation", "watershed_erode_radii")
WATERSHED_DILATE_RADII = integers("segmentation", "watershed_dilate_radii")
WATERSHED_CLEANUP_RADII = integers("segmentation", "watershed_cleanup_radii")

if len(set(PATIENT_IDS)) != len(PATIENT_IDS) or len(PATIENT_IDS) < 2 or min(PATIENT_IDS) < 0:
    raise ValueError("[split] patient_ids needs at least two different nonnegative IDs")
if HOLDOUT_PATIENT not in PATIENT_IDS or N_TEST < 1:
    raise ValueError("[split] holdout_patient must be in patient_ids and evaluation_slices must be positive")
if min(NORMAL_PER_PATIENT, TUMOR_PER_PATIENT) < 0 or NORMAL_PER_PATIENT + TUMOR_PER_PATIENT < 1:
    raise ValueError("[export] slice counts must be nonnegative and at least one must be positive")
if len(BODY_PCT) != 2 or not 0 <= BODY_PCT[0] < BODY_PCT[1] <= 100:
    raise ValueError("[export] body_percentiles needs two increasing values between 0 and 100")
if not 0 <= DICE_TARGET <= 1 or not 0 < SEG_SIGMA < float("inf") or min(OTSU_CLASS_COUNTS) < 2:
    raise ValueError("[segmentation] use a Dice target from 0 to 1, a positive sigma and at least two Otsu classes")
if len(OTSU_CLEANUP_RADII) != 2 or len(WATERSHED_CLEANUP_RADII) != 2:
    raise ValueError("[segmentation] each cleanup setting needs an opening and a closing radius")
if min(*OTSU_CLEANUP_RADII, *WATERSHED_CLEANUP_RADII, *WATERSHED_ERODE_RADII, *WATERSHED_DILATE_RADII) < 0:
    raise ValueError("[segmentation] radii must be nonnegative")
