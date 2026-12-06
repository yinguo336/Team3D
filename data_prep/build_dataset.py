"""
Assemble the training dataset from make_slab_mips.py output.

Input: a sides CSV with one row per breast:
  pid_visit   e.g. P0001_v1 (the patient id is pid_visit without the trailing _v<N>)
  laterality  L or R
  split       train or test
  class       normal or anomalous (benign / malignant breast)

Output, per side, files copied unchanged into
  {out_dir}/{split}/breast_img/{class}/
    {pid_visit}_{series}_b800_{tag}_zcrop_{side}.tiff
    {pid_visit}_{series0}_b0_{tag}_zcrop_{side}.tiff
    {pid_visit}_{series}_b800_{tag}.json

Visits need exactly one b800 series with slab output; others are dropped and listed in
{out_dir}/skipped_{tag}.csv. Existing files are not overwritten. Normalization happens in training.
"""
import argparse
import glob
import json
import os
import shutil

import pandas as pd


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--nifti-root', required=True)
    p.add_argument('--sides', required=True, help='sides CSV: pid_visit, laterality, split, class')
    p.add_argument('--out-dir', required=True)
    p.add_argument('--tag', required=True, help='slab{N}s{stride}, e.g. slab99s99, slab4s2, slab1s1')
    args = p.parse_args()

    sides = pd.read_csv(args.sides, dtype=str).rename(columns={'class': 'cls'})
    rows = []
    for r in sides.itertuples(index=False):
        slab_dir = os.path.join(args.nifti_root, r.pid_visit, 'MIP_v2_slab')
        metas = glob.glob(os.path.join(slab_dir, f'{r.pid_visit}_*_b800_{args.tag}.json'))
        row = {'pid_visit': r.pid_visit, 'laterality': r.laterality, 'split': r.split, 'cls': r.cls,
               'reason': None}
        if len(metas) != 1:
            row['reason'] = f'b800_series_with_output_{len(metas)}'
        else:
            meta = metas[0]
            with open(meta) as f:
                m = json.load(f)
            prefix800 = os.path.basename(meta)[:-len(f'_b800_{args.tag}.json')]
            row['files'] = [os.path.join(slab_dir, f'{prefix800}_b800_{args.tag}_zcrop_{r.laterality}.tiff'),
                            os.path.join(slab_dir, f"{m['b0_prefix']}_b0_{args.tag}_zcrop_{r.laterality}.tiff"),
                            meta]
            missing = [os.path.basename(f) for f in row['files'] if not os.path.exists(f)]
            if missing:
                row['reason'] = 'missing: ' + ', '.join(missing)
        rows.append(row)
    rows = pd.DataFrame(rows)

    complete, skipped = rows[rows['reason'].isna()], rows[rows['reason'].notna()]
    for r in complete.itertuples(index=False):
        dst_dir = os.path.join(args.out_dir, r.split, 'breast_img', r.cls)
        os.makedirs(dst_dir, exist_ok=True)
        for src in r.files:
            dst = os.path.join(dst_dir, os.path.basename(src))
            if not os.path.exists(dst):
                shutil.copy2(src, dst)

    os.makedirs(args.out_dir, exist_ok=True)
    skipped.drop(columns=['files'], errors='ignore').to_csv(
        os.path.join(args.out_dir, f'skipped_{args.tag}.csv'), index=False)
    print(f"{len(complete)} sides copied, {len(skipped)} skipped")
    print(complete.groupby(['split', 'cls']).size().to_string())


if __name__ == '__main__':
    main()
