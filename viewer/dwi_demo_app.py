"""DWI breast MRI demo viewer.

Run:
    pip install streamlit pydicom numpy pillow streamlit-image-coordinates
    streamlit run dwi_demo_app.py

Expected layout (the data folder can be changed in the sidebar):
    <data folder>/EDRN_*_v*/          one folder per patient
        502005/  (6 digits)           DWI series; the b-value is read from the DICOM header
        502/     (3 digits)           ADC map, same number of slices as the DWI series
        MIPs/                         MIP image and MIP-with-heatmap image
    manifest.json                     the model's output: pictures, a box per breast, scores
                                      (found in or next to the data folder, or set in the sidebar)

Research prototype. Not for clinical use.
"""
from __future__ import annotations

import json
import re
import struct
from pathlib import Path

import numpy as np
import pydicom
import streamlit as st
from PIL import Image, ImageDraw, ImageFont

try:  # lets the viewer react to clicks on the MIP
    from streamlit_image_coordinates import streamlit_image_coordinates
except ImportError:
    streamlit_image_coordinates = None

# ----------------------------------------------------------------------------
# Settings you may want to change
# ----------------------------------------------------------------------------
PATIENT_GLOB = "EDRN_*_v*"
TARGET_HIGH_B = 800          # the high b-value to show; the closest available is used
B_TOLERANCE = 50             # b-values within this distance count as a match
EXPECTED_SLICES = 30         # a DWI series should hold about this many files
MAX_FILES_PER_FOLDER = 600   # skip very large folders (e.g. contrast series)
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
HEAT_WORDS = r"(heat[ _\-]?maps?|heat|overlay|fcdd|vgg|cam)"
MANIFEST_NAME = "manifest.json"
BBOX_KEYS = {"bbox", "bboxes", "box", "boxes", "bounding_box", "bounding_boxes",
             "boundingbox", "boundingboxes", "roi", "rois"}
BOX_FORMATS = ["Auto", "x1, y1, x2, y2", "x, y, width, height", "row1, col1, row2, col2"]
MIP_DISPLAY_WIDTH = 640      # width of the clickable MIP on screen, in pixels
ZOOM_WIDTH = 640             # width of the zoomed view, in pixels
SQUARE_MODES = ["Show the whole picture", "Crop to the top square", "Squash to a square"]
PICTURE_KEYS = ("b0", "b800", "heat")   # the three buttons above the MIP
SIDE_NAMES = {"R": "Right breast", "L": "Left breast"}
CALL_COLOURS = {"positive": (255, 82, 82), "negative": (64, 196, 255), "none": (255, 214, 0)}


# ----------------------------------------------------------------------------
# Finding the data
# ----------------------------------------------------------------------------
def default_root() -> Path:
    home = Path.home()
    options = [
        home / "Downloads" / "dicom" / "dicom",
        home / "Downloads" / "dicom",
        home / "download" / "dicom",
        Path("download") / "dicom",
    ]
    for p in options:
        if p.is_dir() and any(p.glob(PATIENT_GLOB)):
            return p
    for p in options:
        if p.is_dir():
            return p
    return options[1]


def find_patients(root: Path) -> list[Path]:
    if not root.is_dir():
        return []
    found = sorted(p for p in root.glob(PATIENT_GLOB) if p.is_dir())
    if not found:  # one level down, e.g. dicom/dicom/
        found = sorted(p for p in root.glob(f"*/{PATIENT_GLOB}") if p.is_dir())
    return found


def list_dicoms(folder: Path) -> list[Path]:
    return sorted(
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in ("", ".dcm", ".ima")
    )


# ----------------------------------------------------------------------------
# Reading DICOM headers
# ----------------------------------------------------------------------------
def _to_float(value):
    if value is None:
        return None
    if isinstance(value, bytes):
        try:
            return float(value.decode("ascii").strip("\x00 ").split("\\")[0])
        except (UnicodeDecodeError, ValueError):
            pass
        if len(value) == 4:
            return float(struct.unpack("<f", value)[0])
        if len(value) == 8:
            return float(struct.unpack("<d", value)[0])
        return None
    if not isinstance(value, (str, int, float)):
        try:
            value = value[0]
        except (TypeError, IndexError, KeyError):
            return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def read_b_value(ds) -> float | None:
    """b-value from the standard tag, then the Philips, Siemens and GE private tags."""
    for tag in [(0x0018, 0x9087), (0x2001, 0x1003), (0x0019, 0x100C), (0x0043, 0x1039)]:
        if tag in ds:
            b = _to_float(ds[tag].value)
            if b is None:
                continue
            if tag == (0x0043, 0x1039) and b > 1e5:  # GE packs extra digits in front
                b = b % 100000
            if 0 <= b <= 5000:
                return b
    return None


def slice_position(ds) -> float:
    try:
        pos = np.array(ds.ImagePositionPatient, dtype=float)
        ori = np.array(ds.ImageOrientationPatient, dtype=float)
        return float(np.dot(pos, np.cross(ori[:3], ori[3:])))
    except Exception:
        pass
    for name in ("SliceLocation", "InstanceNumber"):
        v = _to_float(getattr(ds, name, None))
        if v is not None:
            return v
    return 0.0


@st.cache_data(show_spinner=False)
def scan_folder(folder: str) -> list[dict]:
    """One record per readable DICOM file: path, b-value, slice position, description."""
    records = []
    files = list_dicoms(Path(folder))
    if not 1 <= len(files) <= MAX_FILES_PER_FOLDER:
        return records
    for f in files:
        try:
            ds = pydicom.dcmread(f, stop_before_pixels=True)
        except Exception:
            continue
        text = " ".join(
            str(getattr(ds, name, ""))
            for name in ("SeriesDescription", "ProtocolName", "ImageType")
        )
        records.append({
            "file": str(f),
            "b": read_b_value(ds),
            "z": slice_position(ds),
            "text": text.upper(),
            "desc": str(getattr(ds, "SeriesDescription", "")).strip(),
        })
    return records


@st.cache_data(show_spinner="Looking for the DWI and ADC series...")
def find_candidates(patient_dir: str) -> dict:
    """List every possible B0, high-b and ADC series, best guess first."""
    pdir = Path(patient_dir)
    subdirs = sorted(d for d in pdir.iterdir() if d.is_dir())

    # DWI: 6-digit folders, grouped by the b-value in each file's header
    dwi = []
    for d in subdirs:
        if not re.fullmatch(r"\d{6}", d.name):
            continue
        by_b: dict[float, list[dict]] = {}
        for r in scan_folder(str(d)):
            if r["b"] is not None:
                by_b.setdefault(round(r["b"]), []).append(r)
        for b, recs in by_b.items():
            recs = sorted(recs, key=lambda r: r["z"])
            dwi.append({"folder": d.name, "b": b, "n": len(recs),
                        "files": tuple(r["file"] for r in recs)})

    def slice_gap(c):
        return abs(c["n"] - EXPECTED_SLICES)

    high = sorted(
        (c for c in dwi if c["b"] > B_TOLERANCE),
        key=lambda c: (abs(c["b"] - TARGET_HIGH_B) > B_TOLERANCE, slice_gap(c),
                       abs(c["b"] - TARGET_HIGH_B), c["folder"]),
    )
    prefix = high[0]["folder"][:3] if high else ""
    n_ref = high[0]["n"] if high else EXPECTED_SLICES
    low = sorted(
        (c for c in dwi if c["b"] <= B_TOLERANCE),
        key=lambda c: (c["folder"][:3] != prefix, c["n"] != n_ref, c["b"], c["folder"]),
    )

    # ADC: 3-digit folders with the same number of files as the DWI series
    adc = []
    for d in subdirs:
        if not re.fullmatch(r"\d{3}", d.name):
            continue
        recs = sorted(scan_folder(str(d)), key=lambda r: r["z"])
        if not recs:
            continue
        named_adc = any("ADC" in r["text"] for r in recs)
        if len(recs) != n_ref and not named_adc:
            continue
        adc.append({"folder": d.name, "n": len(recs), "named_adc": named_adc,
                    "desc": recs[0]["desc"],
                    "files": tuple(r["file"] for r in recs)})
    adc.sort(key=lambda c: (not c["named_adc"], c["n"] != n_ref,
                            c["folder"] != prefix, c["folder"]))
    return {"low": low, "high": high, "adc": adc}


# ----------------------------------------------------------------------------
# Loading images
# ----------------------------------------------------------------------------
@st.cache_data(show_spinner="Loading images...")
def load_volume(files: tuple[str, ...]) -> np.ndarray:
    slices = []
    for f in files:
        ds = pydicom.dcmread(f)
        img = ds.pixel_array.astype(np.float32)
        slope = _to_float(getattr(ds, "RescaleSlope", None)) or 1.0
        intercept = _to_float(getattr(ds, "RescaleIntercept", None)) or 0.0
        slices.append(img * slope + intercept)
    shape = slices[0].shape
    return np.stack([s for s in slices if s.shape == shape])


@st.cache_data(show_spinner=False)
def compute_adc(low_files: tuple[str, ...], high_files: tuple[str, ...],
                b_low: float, b_high: float) -> np.ndarray:
    """Fallback when no ADC folder is found: ADC = ln(S_low / S_high) / (b_high - b_low)."""
    s0, s1 = load_volume(low_files), load_volume(high_files)
    n = min(len(s0), len(s1))
    s0, s1 = s0[:n], s1[:n]
    ok = (s0 > 0) & (s1 > 0)
    adc = np.zeros_like(s0)
    adc[ok] = np.log(s0[ok] / s1[ok]) / (b_high - b_low)
    return np.clip(adc, 0, None)


def display_window(vol: np.ndarray) -> tuple[float, float]:
    vals = vol[vol > 0]
    if vals.size == 0:
        return 0.0, 1.0
    lo, hi = np.percentile(vals, [1, 99.7])
    return float(lo), float(max(hi, lo + 1e-6))


def to_uint8(img: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return (np.clip((img - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)


def load_picture(path: str) -> np.ndarray:
    """A MIP or heatmap picture from PNG/JPG/TIFF, DICOM or .npy."""
    p = Path(path)
    ext = p.suffix.lower()
    if ext in IMAGE_EXTS:
        return np.array(Image.open(p).convert("RGB"))
    arr = np.load(p) if ext == ".npy" else pydicom.dcmread(p).pixel_array
    arr = np.asarray(arr)
    if arr.ndim == 3 and arr.shape[-1] not in (3, 4):  # a stack: project it
        arr = arr.max(axis=0)
    if arr.ndim == 2 or arr.dtype != np.uint8:
        arr = arr.astype(np.float32)
        arr = to_uint8(arr, *display_window(arr))
    return arr


def find_mips(patient_dir: str) -> dict[str, dict[str, str]]:
    """{view name: {'clean': path, 'heat': path}} from the MIPs folder."""
    pdir = Path(patient_dir)
    mip_dirs = [d for d in pdir.iterdir() if d.is_dir() and d.name.lower() in ("mips", "mip")]
    if not mip_dirs:
        mip_dirs = [d for d in pdir.rglob("*") if d.is_dir() and "mip" in d.name.lower()]
    views: dict[str, dict[str, str]] = {}
    for d in mip_dirs:
        for f in sorted(d.rglob("*")):
            if not f.is_file() or f.suffix.lower() not in IMAGE_EXTS | {".dcm", ".npy"}:
                continue
            stem = f.stem.lower()
            is_heat = re.search(HEAT_WORDS, stem) is not None
            key = re.sub(r"[ _\-]*" + HEAT_WORDS, "", stem).strip(" _-") or "mip"
            views.setdefault(key, {})["heat" if is_heat else "clean"] = str(f)
    return views


def show_image(img, caption=None):
    try:
        st.image(img, caption=caption, width="stretch")
    except Exception:  # older Streamlit versions
        st.image(img, caption=caption, use_container_width=True)


# ----------------------------------------------------------------------------
# Bounding boxes from manifest.json
# ----------------------------------------------------------------------------
def find_manifest(patient_dir: Path, root: Path, override: str = "") -> Path | None:
    """manifest.json: the given path, else the patient folder, else around the data folder."""
    if override.strip():
        p = Path(override.strip().strip('"')).expanduser()
        if p.is_dir():
            p = p / MANIFEST_NAME
        return p if p.is_file() else None
    places = [patient_dir / MANIFEST_NAME]
    places += sorted(patient_dir.rglob(MANIFEST_NAME))
    for base in (root, root.parent):
        places.append(base / MANIFEST_NAME)
        places += sorted(base.glob(f"*/{MANIFEST_NAME}"))
    for p in places:
        if p.is_file():
            return p
    return None


@st.cache_data(show_spinner=False)
def load_exam(manifest: str, patient_name: str, mtime: float):
    """(model settings, this patient's exam) from a manifest with an 'exams' list, else None."""
    try:
        data = json.loads(Path(manifest).read_text(encoding="utf-8"))
    except Exception:
        return None
    exams = data.get("exams") if isinstance(data, dict) else None
    if not isinstance(exams, list):
        return None
    for exam in exams:
        if isinstance(exam, dict) and str(exam.get("pid_visit", "")).lower() == patient_name.lower():
            meta = {k: v for k, v in data.items() if k != "exams"}
            return meta, exam
    return None


def resolve_picture(rel, manifest: Path, patient_dir: Path) -> str | None:
    """A picture named in the manifest: beside the manifest, else inside the patient folder."""
    if not rel:
        return None
    name = Path(str(rel)).name
    for p in (manifest.parent / str(rel), patient_dir / "MIPs" / name, patient_dir / name):
        if p.is_file():
            return str(p)
    for p in patient_dir.rglob(name):
        if p.is_file():
            return str(p)
    return None


def three_pictures(exam: dict | None, manifest: Path | None, patient_dir: Path) -> dict:
    """Paths for the three buttons: b0 (anatomy), b800 and the b800 heatmap. None if missing."""
    pics = {k: None for k in PICTURE_KEYS}
    if exam and manifest is not None:
        pics["b0"] = resolve_picture(exam.get("full_b0"), manifest, patient_dir)
        pics["b800"] = resolve_picture(exam.get("full_b800"), manifest, patient_dir)
        pics["heat"] = resolve_picture(exam.get("full_heatmap"), manifest, patient_dir)
    if all(pics.values()):
        return pics
    # Anything still missing: pick it by file name from the MIPs folder
    mip_dirs = [d for d in patient_dir.iterdir() if d.is_dir() and d.name.lower() in ("mips", "mip")]
    files = [f for d in mip_dirs for f in sorted(d.rglob("*"))
             if f.is_file() and f.suffix.lower() in IMAGE_EXTS | {".dcm", ".npy"}]

    def best(test):
        hits = [f for f in files if test(f.stem.lower())]
        hits.sort(key=lambda f: ("full" not in f.stem.lower(), len(f.stem), f.name))
        return str(hits[0]) if hits else None

    def is_heat(stem):
        return re.search(HEAT_WORDS, stem) is not None

    def is_b0(stem):
        return re.search(r"b[ _\-]?0(?!\d)", stem) is not None

    pics["heat"] = pics["heat"] or best(is_heat)
    pics["b0"] = pics["b0"] or best(lambda t: is_b0(t) and not is_heat(t))
    pics["b800"] = (pics["b800"]
                    or best(lambda t: re.search(r"b[ _\-]?800", t) is not None and not is_heat(t))
                    or best(lambda t: not is_b0(t) and not is_heat(t)))
    return pics


def wide_button(label: str, **kwargs):
    try:
        return st.button(label, width="stretch", **kwargs)
    except TypeError:  # older Streamlit versions
        return st.button(label, use_container_width=True, **kwargs)


def manifest_views(exam: dict, manifest: Path, patient_dir: Path) -> dict[str, dict[str, str]]:
    views: dict[str, dict[str, str]] = {}
    b800 = resolve_picture(exam.get("full_b800"), manifest, patient_dir)
    heat = resolve_picture(exam.get("full_heatmap"), manifest, patient_dir)
    b0 = resolve_picture(exam.get("full_b0"), manifest, patient_dir)
    if b800 or heat:
        views["b800"] = {k: v for k, v in (("clean", b800), ("heat", heat)) if v}
    if b0:
        views["b0"] = {"clean": b0}
    return views


def _patient_entry(obj, name: str):
    """In a manifest shared by several patients, the part that belongs to one patient."""
    name = name.lower()
    if isinstance(obj, dict):
        for k, v in obj.items():
            if name in str(k).lower():
                return v
        for v in obj.values():
            if isinstance(v, (dict, list)):
                hit = _patient_entry(v, name)
                if hit is not None:
                    return hit
        if any(isinstance(v, str) and name in v.lower() for v in obj.values()):
            return obj
    elif isinstance(obj, list):
        for item in obj:
            hit = _patient_entry(item, name)
            if hit is not None:
                return hit
    return None


def _as_boxes(v) -> list[tuple[list[float], str | None]]:
    """Read one box or a list of boxes. kind is 'xyxy', 'xywh' or None (not stated)."""
    if isinstance(v, dict):
        low = {str(k).lower(): val for k, val in v.items()}
        layouts = [
            (("x1", "y1", "x2", "y2"), "xyxy"), (("xmin", "ymin", "xmax", "ymax"), "xyxy"),
            (("x_min", "y_min", "x_max", "y_max"), "xyxy"),
            (("left", "top", "right", "bottom"), "xyxy"),
            (("x", "y", "w", "h"), "xywh"), (("x", "y", "width", "height"), "xywh"),
            (("left", "top", "width", "height"), "xywh"),
        ]
        for names, kind in layouts:
            vals = [_to_float(low.get(n)) for n in names]
            if all(x is not None for x in vals):
                return [(vals, kind)]
        return []
    if isinstance(v, (list, tuple)):
        if len(v) == 4 and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v):
            return [([float(x) for x in v], None)]
        out = []
        for item in v:
            out += _as_boxes(item)
        return out
    return []


def collect_boxes(obj) -> list[dict]:
    """Every bounding box anywhere in the manifest, with a label and score when given."""
    out = []
    if isinstance(obj, dict):
        info = {}
        for k in ("label", "name", "class", "finding"):
            if isinstance(obj.get(k), (str, int)):
                info["label"] = str(obj[k])
                break
        for k in ("score", "confidence", "probability", "prob"):
            if _to_float(obj.get(k)) is not None and not isinstance(obj.get(k), (list, dict)):
                info["score"] = _to_float(obj[k])
                break
        for k, v in obj.items():
            if str(k).lower() in BBOX_KEYS:
                found = _as_boxes(v)
                out += [{"vals": vals, "kind": kind, **info} for vals, kind in found]
                if not found:
                    out += collect_boxes(v)
            elif isinstance(v, (dict, list)):
                out += collect_boxes(v)
    elif isinstance(obj, list):
        for item in obj:
            out += collect_boxes(item)
    return out


@st.cache_data(show_spinner=False)
def load_boxes(manifest: str, patient_name: str, shared: bool, mtime: float) -> list[dict]:
    try:
        data = json.loads(Path(manifest).read_text(encoding="utf-8"))
    except Exception:
        return []
    if shared:  # a manifest outside the patient folder: keep only this patient's part
        data = _patient_entry(data, patient_name)
        if data is None:
            return []
    return collect_boxes(data)


def box_to_pixels(box: dict, fmt: str, width: int, height: int):
    """(x1, y1, x2, y2) in image pixels, or None when the box is empty."""
    a, b, c, d = box["vals"]
    kind = box["kind"]
    if kind is None:
        if fmt == "row1, col1, row2, col2":
            a, b, c, d, kind = b, a, d, c, "xyxy"
        elif fmt == "x, y, width, height":
            kind = "xywh"
        elif fmt == "x1, y1, x2, y2":
            kind = "xyxy"
        else:  # Auto: corners, unless the last two numbers cannot be a far corner
            kind = "xywh" if (c <= a or d <= b) else "xyxy"
    ref = box.get("ref")
    if ref and ref[0]:  # box given in the manifest's pixel grid: same scale across and down
        scale = width / ref[0]
        a, b, c, d = a * scale, b * scale, c * scale, d * scale
    elif max(a, b, c, d) <= 1.0:  # fractions of the image size
        a, c, b, d = a * width, c * width, b * height, d * height
    if kind == "xywh":
        c, d = a + c, b + d
    x1, x2 = sorted((int(round(a)), int(round(c))))
    y1, y2 = sorted((int(round(b)), int(round(d))))
    x1, x2 = max(0, x1), min(width, x2)
    y1, y2 = max(0, y1), min(height, y2)
    if x2 - x1 < 1 or y2 - y1 < 1:
        return None
    return x1, y1, x2, y2


def square_mode_for(img: np.ndarray, mode: str) -> str | None:
    """None when the picture is shown whole (the default) or is not taller than wide."""
    h, w = img.shape[:2]
    if h <= w or mode == SQUARE_MODES[0]:
        return None
    return mode


def to_square(img: np.ndarray, mode: str | None) -> np.ndarray:
    """A tall picture as a square whose side is the picture's width."""
    h, w = img.shape[:2]
    if mode is None or h <= w:
        return img
    if mode == SQUARE_MODES[1]:
        return img[:w]
    return np.array(Image.fromarray(img).resize((w, w), Image.LANCZOS))


def draw_boxes(img: np.ndarray, boxes: list[tuple], selected: int | None,
               tags: list[str], colours: list[tuple]) -> Image.Image:
    pil = Image.fromarray(img).convert("RGB")
    draw = ImageDraw.Draw(pil)
    line = max(1, pil.width // 250)
    try:
        font = ImageFont.load_default(size=max(12, pil.width // 22))
    except TypeError:  # older Pillow
        font = ImageFont.load_default()
    for i, (x1, y1, x2, y2) in enumerate(boxes):
        width = line * 3 if i == selected else line
        draw.rectangle([x1, y1, x2 - 1, y2 - 1], outline=colours[i], width=width)
        draw.text((x1 + width + 2, y1 + width), tags[i], fill=colours[i], font=font)
    return pil


def crop_zoom(img: np.ndarray, box: tuple) -> Image.Image:
    """The box itself, with no margin, enlarged to the zoom width."""
    x1, y1, x2, y2 = box
    crop = Image.fromarray(img).convert("RGB").crop((x1, y1, x2, y2))
    factor = max(1.0, ZOOM_WIDTH / crop.width)
    return crop.resize((int(crop.width * factor), int(crop.height * factor)), Image.LANCZOS)


# ----------------------------------------------------------------------------
# Page
# ----------------------------------------------------------------------------
st.set_page_config(page_title="DWI breast screening demo", layout="wide")

with st.sidebar:
    st.header("Data")
    root = Path(st.text_input("Data folder", value=str(default_root()))).expanduser()
    patients = find_patients(root)
    if not patients:
        st.error(f"No patient folders matching {PATIENT_GLOB} in {root}")
        st.stop()
    patient = st.radio("Patient", patients, format_func=lambda p: p.name)

st.title("DWI breast MRI screening demo")
st.caption("Research prototype. Not for clinical use.")
st.subheader(patient.name)

cands = find_candidates(str(patient))
if not cands["low"] or not cands["high"]:
    st.error(
        "Could not find both a b=0 series and a high-b series in the 6-digit folders "
        f"of {patient.name}. Check that the DICOM headers carry a b-value."
    )
    st.stop()


def dwi_label(c):
    return f"{c['folder']}  (b={c['b']:g}, {c['n']} files)"


with st.sidebar:
    with st.expander("Series folders (auto-detected)"):
        low = st.selectbox("b=0 series", cands["low"], format_func=dwi_label,
                           key=f"low_{patient.name}")
        high = st.selectbox("High-b series", cands["high"], format_func=dwi_label,
                            key=f"high_{patient.name}")
        adc_options = cands["adc"] + [None]
        adc = st.selectbox(
            "ADC series", adc_options,
            format_func=lambda c: "Calculate from the DWI series" if c is None
            else f"{c['folder']}  ({c['desc'] or 'no description'}, {c['n']} files)",
            key=f"adc_{patient.name}",
        )

vol_low = load_volume(low["files"])
vol_high = load_volume(high["files"])
if adc is not None:
    vol_adc = load_volume(adc["files"])
    adc_note = f"folder {adc['folder']}"
    if not adc["named_adc"]:
        st.warning(
            f"Folder {adc['folder']} ({adc['desc'] or 'no description'}) is shown as the ADC map "
            "because its file count matches, but its header does not say ADC. "
            "Check or change it under 'Series folders' in the sidebar."
        )
else:
    vol_adc = compute_adc(low["files"], high["files"], low["b"], high["b"])
    adc_note = "calculated from the two DWI series"

n_slices = min(len(vol_adc), len(vol_low), len(vol_high))
if len({len(vol_adc), len(vol_low), len(vol_high)}) > 1:
    st.warning("The three series have different slice counts; showing the slices they share.")

if n_slices > 1:
    k = st.slider("Slice", 1, n_slices, (n_slices + 1) // 2, key=f"slice_{patient.name}") - 1
else:
    k = 0

panels = [
    ("ADC map", vol_adc, adc_note),
    (f"b = {low['b']:g}", vol_low, f"folder {low['folder']}"),
    (f"b = {high['b']:g}", vol_high, f"folder {high['folder']}"),
]
for col, (title, vol, note) in zip(st.columns(3), panels):
    with col:
        st.markdown(f"**{title}**")
        show_image(to_uint8(vol[k], *display_window(vol)),
                   caption=f"Slice {k + 1} of {n_slices} · {note}")

st.divider()
st.subheader("Maximum intensity projection (MIP)")
with st.sidebar:
    manifest_text = st.text_input(
        f"{MANIFEST_NAME} (optional)", value="",
        help="Leave empty to search the patient folder and the data folder.")
manifest = find_manifest(patient, root, manifest_text)

# Boxes and pictures: from the model's manifest when this patient is in it
exam, meta, raw_boxes = None, {}, []
if manifest is not None:
    mtime = manifest.stat().st_mtime
    found = load_exam(str(manifest), patient.name, mtime)
    if found:
        meta, exam = found
        ref = (_to_float(exam.get("width")), _to_float(exam.get("height")))
        for side, info in (exam.get("sides") or {}).items():
            box = info.get("bbox") if isinstance(info, dict) else None
            if isinstance(box, list) and len(box) == 4:
                raw_boxes.append({
                    "vals": [float(v) for v in box], "kind": "xyxy", "ref": ref, "side": side,
                    "call": info.get("call"), "score": _to_float(info.get("anomaly_score")),
                    "truth": info.get("label"),
                })
    else:
        shared = patient not in manifest.parents
        raw_boxes = load_boxes(str(manifest), patient.name, shared, mtime)
pics = three_pictures(exam, manifest, patient)
button_labels = {
    "b0": "Anatomy (b0)",
    "b800": "b800",
    "heat": f"Heatmap ({meta['model']})" if meta.get("model") else "Heatmap",
}

if not any(pics.values()):
    st.info("No MIP images found. Expected the pictures named in manifest.json, "
            "or a folder named MIPs inside the patient folder.")
else:
    pic_key = f"pic_{patient.name}"
    current = st.session_state.get(pic_key)
    if not pics.get(current):
        current = next(k for k in ("b800", "b0", "heat") if pics[k])

    def set_picture(k):
        st.session_state[pic_key] = k

    zoom_key = f"zoom_{patient.name}"

    def set_zoom(i):
        st.session_state[zoom_key] = i

    controls, picture, zoom_col = st.columns([1, 2, 2])
    with controls:
        show_boxes, box_format, show_truth = False, "Auto", False
        if raw_boxes:
            show_boxes = st.toggle("Show boxes", value=True, key=f"boxes_{patient.name}")
            if any(b["kind"] is None for b in raw_boxes):
                box_format = st.selectbox("Box numbers mean", BOX_FORMATS, key="box_format")
        if exam:
            show_truth = st.toggle("Show ground truth", value=False, key=f"truth_{patient.name}")

    chosen = pics[current]
    # A picture taller than it is wide has black rows added below the real image. It is shown
    # whole, and the boxes are placed on the top square whose side is the picture's width.
    raw_img = load_picture(chosen)
    raw_h, raw_w = raw_img.shape[:2]
    square_mode = square_mode_for(load_picture(pics["b800"] or pics["b0"] or chosen),
                                  st.session_state.get("square_mode", SQUARE_MODES[0]))
    img = to_square(raw_img, square_mode)
    img_h, img_w = img.shape[:2]
    boxes, kept = [], []
    for raw in raw_boxes:
        px_box = box_to_pixels(raw, box_format, img_w, img_h)
        if px_box is not None:
            boxes.append(px_box)
            kept.append(raw)
    names = [SIDE_NAMES.get(str(k.get("side")), f"Box {i + 1}") for i, k in enumerate(kept)]
    tags = [str(k.get("side") or i + 1) for i, k in enumerate(kept)]
    colours = [CALL_COLOURS["positive"] if "positive" in str(k.get("call", "")).lower()
               else CALL_COLOURS["negative"] if "negative" in str(k.get("call", "")).lower()
               else CALL_COLOURS["none"] for k in kept]
    selected = st.session_state.get(zoom_key)
    if selected is not None and selected >= len(boxes):
        selected = None

    with picture:
        for col, k in zip(st.columns(3), PICTURE_KEYS):
            with col:
                wide_button(button_labels[k], key=f"picbtn_{patient.name}_{k}",
                            on_click=set_picture, args=(k,), disabled=not pics[k],
                            type="primary" if k == current else "secondary")
        shown = draw_boxes(img, boxes, selected, tags, colours) if show_boxes \
            else Image.fromarray(img).convert("RGB")
        caption = f"{button_labels[current]} · {Path(chosen).name}"
        if meta.get("orientation"):
            caption += f" · {meta['orientation']}"
        if boxes and streamlit_image_coordinates is not None:
            scale = MIP_DISPLAY_WIDTH / img_w
            shown = shown.resize((MIP_DISPLAY_WIDTH, max(1, int(img_h * scale))), Image.LANCZOS)
            click_key = f"click_{patient.name}_{Path(chosen).name}_{show_boxes}"
            click = streamlit_image_coordinates(shown, key=click_key)
            st.caption(caption + " · click inside a box to zoom in")
            if click and click != st.session_state.get(click_key + "_seen"):
                st.session_state[click_key + "_seen"] = click
                shown_w = click.get("width") or shown.width
                x = click["x"] * img_w / shown_w
                y = click["y"] * img_w / shown_w
                hits = [i for i, (x1, y1, x2, y2) in enumerate(boxes) if x1 <= x <= x2 and y1 <= y <= y2]
                hits.sort(key=lambda i: (boxes[i][2] - boxes[i][0]) * (boxes[i][3] - boxes[i][1]))
                set_zoom(hits[0] if hits else None)
                st.rerun()
        else:
            show_image(shown, caption=caption)

    with controls:
        if manifest is None:
            st.caption(f"No {MANIFEST_NAME} found, so there are no boxes to zoom into. "
                       "Give its path in the sidebar.")
        elif not boxes:
            st.caption(f"{patient.name} has no usable bounding box in {manifest.name}.")
        else:
            if streamlit_image_coordinates is None:
                st.caption("To click on the image itself: pip install streamlit-image-coordinates")
            for i, name in enumerate(names):
                st.button(f"Zoom to {name.lower()}", key=f"zoombtn_{patient.name}_{i}",
                          on_click=set_zoom, args=(i,))
            st.button("Reset zoom", key=f"zoomreset_{patient.name}", on_click=set_zoom,
                      args=(None,), disabled=selected is None)
        if raw_h > raw_w:
            st.selectbox("Tall picture", SQUARE_MODES, key="square_mode",
                         help="The picture has rows added below the real image. The boxes are "
                              "always placed on the top square, whichever display you pick.")
            st.caption(f"Picture is {raw_w} x {raw_h} pixels. Boxes are placed on the top "
                       f"{raw_w} x {raw_w} square.")
        if exam and any(c == CALL_COLOURS["positive"] for c in colours):
            st.caption("Red box: predicted positive. Blue box: predicted negative.")
        if meta.get("model"):
            line = f"Model: {meta['model']}"
            if _to_float(meta.get("threshold")) is not None:
                line += f" · threshold {_to_float(meta['threshold']):g}"
            st.caption(line)

    with st.expander("Files used"):
        st.write(f"Manifest: {manifest if manifest is not None else 'not found'}")
        if manifest is not None and exam is None:
            st.write(f"{patient.name} is not listed under 'exams' in this manifest.")
        for k in PICTURE_KEYS:
            if pics[k]:
                ph, pw = load_picture(pics[k]).shape[:2]
                st.write(f"{button_labels[k]}: {pics[k]} ({pw} x {ph} pixels)")
            else:
                st.write(f"{button_labels[k]}: not found, so its button is switched off")
        if exam:
            st.write(f"Manifest picture size: {exam.get('width')} x {exam.get('height')} pixels")
            for field in ("full_b800", "full_heatmap", "full_b0"):
                if exam.get(field) and not resolve_picture(exam[field], manifest, patient):
                    st.write(f"Not found: {exam[field]} (looked beside the manifest and in the patient folder)")
    if exam and ref[0] and ref[1] and img_h / img_w < ref[1] / ref[0] - 0.02:
        st.warning(
            f"{Path(chosen).name} is {img_w} x {img_h} pixels, shorter than the manifest's "
            f"{ref[0]:g} x {ref[1]:g} picture, so part of a box may fall outside it.")

    with zoom_col:
        if selected is not None:
            x1, y1, x2, y2 = boxes[selected]
            k = kept[selected]
            show_image(crop_zoom(img, boxes[selected]),
                       caption=f"{names[selected]} · x {x1} to {x2}, y {y1} to {y2}")
            st.markdown(f"**{names[selected]}**")
            if k.get("call"):
                line = str(k["call"])
                if k.get("score") is not None:
                    line += f" · anomaly score {k['score']:.2f}"
                    if _to_float(meta.get("threshold")) is not None:
                        line += f" (threshold {_to_float(meta['threshold']):g})"
                st.markdown(line)
            elif k.get("score") is not None:
                st.markdown(f"Score {k['score']:.2f}")
            if show_truth and (k.get("truth") or k.get("label")):
                st.markdown(f"Ground truth for this side: {k.get('truth') or k.get('label')}")
        elif boxes:
            st.info("Click inside a box on the MIP, or use the buttons, to zoom in here.")
        if show_truth and exam and exam.get("exam_gt"):
            detail = f" ({exam['stratum_description']})" if exam.get("stratum_description") else ""
            st.caption(f"Exam ground truth: {exam['exam_gt']}{detail}")
