"""
Slab MIPs from DWI NIfTI: b800 and its b0 partner, left/right breast crops.

Input, per visit (pid_visit, e.g. P0001_v1):
  {nifti_root}/{pid_visit}/scandata/{pid_visit}_{series}_*_DW_PhilMotCor.nii.gz      3D, one b-value
  {nifti_root}/{pid_visit}/scandata/{pid_visit}_{series}_*_DW_MS_PhilMotCor.nii.gz   4D multi-b (used only
                                                                                     when no single-b file
                                                                                     has the same series)
  each with a .bval sidecar (dcm2niix), and
  {nifti_root}/{pid_visit}/para/{pid_visit}_BreastBboxCoords.json                   breast bounding box,
                                                                                     ((x0, y0, z0), (x1, y1, z1)) mm

Output, per b800 series, in {nifti_root}/{pid_visit}/MIP_v2_slab/ with tag = slab{N}s{stride}:
  {pid_visit}_{series}_b800_{tag}_zcrop_{L,R}.tiff   multi-page float32 TIFF, page k = 224x224 crop of slab k
  {pid_visit}_{series0}_b0_{tag}_zcrop_{L,R}.tiff    b0, same slabs (projected independently of b800)
  {pid_visit}_{series}_b800_{tag}.json               source files and slab ranges (written last)

Settings used for the three models:
  MIP   --n-slab 99 --stride 99   one slab of all slices = the full MIP
  2.5D  --n-slab 4  --stride 2    4-slice slabs every 2 slices
  3D    --n-slab 1  --stride 1    one slice per page = the cropped volume

Series that already have every output are skipped, so the script resumes.
"""
import argparse
import glob
import json
import os
import traceback
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import SimpleITK as sitk

from mip_core import Create_Slab_MIPs, Crop_MIP_zoom, check_same_grid


def get_bval(file):
    """b-values from the .bval sidecar, or None."""
    bval_file = file.replace(".nii.gz", ".bval")
    if not os.path.exists(bval_file):
        return None
    with open(bval_file) as f:
        return [int(float(x)) for x in f.read().strip().split()]


def series_key(f, pid_visit):
    s = os.path.basename(f)[len(f"{pid_visit}_"):].split("_")[0][:4]
    return s[:-1] if s.endswith("0") else s


def file_prefix(f, pid_visit):
    """{pid_visit}_{series}"""
    return f"{pid_visit}_{os.path.basename(f)[len(pid_visit) + 1:].split('_')[0]}"


def select_dwi_files(pid_visit, scandata_path, target_bval):
    """Files holding target_bval: single-b files, plus multi-b files whose series has no single-b file."""
    single = glob.glob(os.path.join(scandata_path, f"{pid_visit}_*_DW_PhilMotCor.nii.gz"))
    multi = glob.glob(os.path.join(scandata_path, f"{pid_visit}_*_DW_MS_PhilMotCor.nii.gz"))

    single_keys = defaultdict(list)
    out = []
    for f in single:
        bvals = get_bval(f)
        if bvals and target_bval in bvals:
            single_keys[series_key(f, pid_visit)].append(f)
            out.append(f)
    for f in multi:
        bvals = get_bval(f)
        if bvals and target_bval in bvals and series_key(f, pid_visit) not in single_keys:
            out.append(f)
    return out


def read_bval_volume(file, bval):
    """3D volume for one b-value (picked out of the 4D image for multi-b files)."""
    if 'MS' in file:
        img = sitk.ReadImage(file)
        idx = int(np.where(np.array(get_bval(file)) == bval)[0][0])
        size = list(img.GetSize())
        size[3] = 0
        extractor = sitk.ExtractImageFilter()
        extractor.SetSize(size)
        extractor.SetIndex([0, 0, 0, idx])
        return extractor.Execute(img)
    return sitk.ReadImage(file)


def write_slab_crops(mips, out_base, coords):
    """L/R crops of every slab MIP, one multi-page TIFF per side (page k = slab k)."""
    crops = [Crop_MIP_zoom(m, coords) for m in mips]  # [(left, right), ...]
    for i, side in enumerate(('L', 'R')):
        sitk.WriteImage(sitk.JoinSeries([c[i] for c in crops]), f'{out_base}_zcrop_{side}.tiff',
                        useCompression=True)


def process_visit(pid_visit, nifti_root, n_slab, stride):
    """Returns a list of skip records for this visit (empty if every b800 series was written)."""
    tag = f'slab{n_slab}s{stride}'
    scandata_path = os.path.join(nifti_root, pid_visit, 'scandata')
    coords_file = os.path.join(nifti_root, pid_visit, 'para', f'{pid_visit}_BreastBboxCoords.json')
    out_dir = os.path.join(nifti_root, pid_visit, 'MIP_v2_slab')

    if not os.path.isdir(scandata_path):
        return [{'reason': 'no_scandata'}]
    if not os.path.isfile(coords_file):
        return [{'reason': 'no_bbox'}]
    with open(coords_file) as f:
        coords = json.load(f)

    b800_files = select_dwi_files(pid_visit, scandata_path, 800)
    if not b800_files:
        return [{'reason': 'no_b800'}]
    b0_files = select_dwi_files(pid_visit, scandata_path, 0)

    skips = []
    for f800 in b800_files:
        # b0 partner: same series; a single-b file must hold b0 only
        partners = [f for f in b0_files
                    if series_key(f, pid_visit) == series_key(f800, pid_visit)
                    and ('MS' in f or len(get_bval(f)) == 1)]
        if len(partners) != 1:
            skips.append({'b800': os.path.basename(f800), 'reason': f'b0_partner_count_{len(partners)}'})
            continue

        prefix800, prefix0 = file_prefix(f800, pid_visit), file_prefix(partners[0], pid_visit)
        base800 = os.path.join(out_dir, f'{prefix800}_b800_{tag}')
        base0 = os.path.join(out_dir, f'{prefix0}_b0_{tag}')
        outs = [base800 + '.json'] + [f'{b}_zcrop_{s}.tiff' for b in (base800, base0) for s in 'LR']
        if all(os.path.exists(o) for o in outs):
            continue

        b800 = read_bval_volume(f800, 800)
        b0 = read_bval_volume(partners[0], 0)
        ok, reason = check_same_grid(b800, b0)
        if not ok:
            skips.append({'b800': os.path.basename(f800), 'reason': f'grid_mismatch: {reason}'})
            continue

        mips800, ranges = Create_Slab_MIPs(b800, n_slab, stride)
        mips0, ranges0 = Create_Slab_MIPs(b0, n_slab, stride)
        assert ranges == ranges0, f"slab ranges differ: {ranges} vs {ranges0}"

        os.makedirs(out_dir, exist_ok=True)
        write_slab_crops(mips800, base800, coords)
        write_slab_crops(mips0, base0, coords)
        with open(base800 + '.json', 'w') as f:  # written last: marks the series complete
            json.dump({'b800_file': os.path.basename(f800), 'b0_file': os.path.basename(partners[0]),
                       'b0_prefix': prefix0, 'n_slab': n_slab, 'stride': stride,
                       'ranges': [list(r) for r in ranges]}, f, indent=1)
    return skips


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--nifti-root', required=True, help='folder holding one subfolder per pid_visit')
    p.add_argument('--visits', help='text file, one pid_visit per line (default: every subfolder)')
    p.add_argument('--n-slab', type=int, required=True)
    p.add_argument('--stride', type=int, required=True)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--log', default=None, help='skip/error log, JSON (default: skips_slab{N}s{stride}.json here)')
    args = p.parse_args()

    if args.visits:
        with open(args.visits) as f:
            visits = [v.strip() for v in f if v.strip()]
    else:
        visits = sorted(d for d in os.listdir(args.nifti_root) if os.path.isdir(os.path.join(args.nifti_root, d)))
    print(f"{len(visits)} visits")

    def run(v):
        try:
            return v, process_visit(v, args.nifti_root, args.n_slab, args.stride)
        except Exception:
            return v, [{'reason': 'error', 'traceback': traceback.format_exc()}]

    log = {}
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for k, (v, skips) in enumerate(ex.map(run, visits), 1):
            if skips:
                log[v] = skips
            if k % 50 == 0 or k == len(visits):
                print(f"  {k}/{len(visits)} visits, {len(log)} with skips or errors", flush=True)

    log_path = args.log or f'skips_slab{args.n_slab}s{args.stride}.json'
    with open(log_path, 'w') as f:
        json.dump(log, f, indent=2)
    print(f"skips/errors: {log_path}")


if __name__ == '__main__':
    main()
