"""
Grad-CAM for the MIP model (train_slab.py --model mil --slab-tag slab99s99).

Imports the dataset, normalization and model from train/train_slab.py, so the inputs are exactly
what the model saw at test time. The per-channel mean/std are not saved by training; they are
recomputed here the same way (normal train sides after the val split, test transform), which is
deterministic.

Grad-CAM target: the breast logit (pre-sigmoid). Tapped layer: ConvNeXt-Tiny features[tap]
  tap 7 -> (768, 7, 7), the last stage (default)
  tap 5 -> (384, 14, 14), tap 3 -> (192, 28, 28)
CAM = ReLU(sum_c alpha_c * A_c), alpha_c = spatial mean of d logit / d A_c; ReLU before the
bilinear upsample to 224x224.

Outputs in --output-dir:
  gradcam_{split}.npz     cam (N, 224, 224), cam_native (N, h, w), b800 (N, 224, 224) underlay
                          (windowed to [0, 1]), score, label, pid_visit, side
  gradcam_{split}.csv     pid_visit, side, label, score
  png/                    b800 | b800 + Grad-CAM for the --png highest-scoring sides
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'train'))
from train_slab import SlabBags, SlabMIL, auc, channel_stats, collate, find_sides  # noqa: E402


def load_split(datadir, val_split_dir, tag):
    """Sides with split train / val / test, as train_slab.main builds them."""
    sides = find_sides(datadir, tag)
    if sides.empty:
        raise FileNotFoundError(f"no *_b800_{tag}_zcrop_*.tiff under {datadir}")
    split_df = pd.read_csv(os.path.join(val_split_dir, 'val_patient_split.csv'), dtype=str)
    val_pids = set(split_df.loc[split_df['split'] == 'val', 'pid'])
    sides.loc[(sides['split'] == 'train') & sides['pid'].isin(val_pids), 'split'] = 'val'
    return sides


def run_gradcam(model, loader, tap, device):
    acts = {}
    handle = model.features[tap].register_forward_hook(lambda m, i, o: acts.__setitem__('a', o))
    cams, cams_native, under, scores, labels, rows = [], [], [], [], [], []
    try:
        for x, mask, y, idx in loader:
            if not bool(mask.all()) or x.shape[1] != 1:
                raise ValueError("Grad-CAM here is for the MIP model: every side must have exactly one slab")
            x, mask = x.to(device), mask.to(device)
            model.zero_grad(set_to_none=True)
            logit, _ = model(x, mask)                                  # (B,)
            a = acts['a']                                              # (B, C, h, w), slabs in batch order
            g, = torch.autograd.grad(logit.sum(), a)
            cam = F.relu((g.mean(dim=(2, 3), keepdim=True) * a).sum(1, keepdim=True)).detach()
            cams_native.append(cam[:, 0].cpu())
            cams.append(F.interpolate(cam, size=x.shape[-2:], mode='bilinear', align_corners=False)[:, 0].cpu())
            under.append(x[:, 0, 0].detach().cpu())                    # b800 channel, normalized
            scores.append(torch.sigmoid(logit.detach().float()).cpu())
            labels.append(y)
            rows.append(idx)
    finally:
        handle.remove()
    return (torch.cat(cams).numpy(), torch.cat(cams_native).numpy(), torch.cat(under).numpy(),
            torch.cat(scores).numpy(), torch.cat(labels).numpy(), torch.cat(rows).numpy())


def save_pngs(out_dir, cam, b800, score, label, names, n):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    os.makedirs(out_dir, exist_ok=True)
    for k in np.argsort(-score)[:n]:
        fig, ax = plt.subplots(1, 2, figsize=(6, 3.2))
        for a in ax:
            a.imshow(b800[k], cmap='gray', vmin=0, vmax=1)
            a.axis('off')
        h = cam[k] / cam[k].max() if cam[k].max() > 0 else cam[k]    # per-side scale, display only
        ax[1].imshow(np.ma.masked_less(h, 0.05), cmap='jet', alpha=0.5, vmin=0, vmax=1)
        ax[0].set_title('b800', fontsize=9)
        ax[1].set_title(f"Grad-CAM  score {score[k]:.3f}  label {int(label[k])}", fontsize=9)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f'{names[k]}.png'), dpi=120)
        plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--datadir', required=True, help='dataset root used for training')
    p.add_argument('--val-split-dir', required=True, help='folder holding val_patient_split.csv')
    p.add_argument('--checkpoint', required=True, help='snapshot_best_val_roc.pt from train_slab.py')
    p.add_argument('--output-dir', required=True)
    p.add_argument('--slab-tag', default='slab99s99')
    p.add_argument('--split', default='test', choices=['train', 'val', 'test'])
    p.add_argument('--tap', type=int, default=7, choices=[1, 3, 5, 7])
    p.add_argument('--attn-dim', type=int, default=128, help='must match training')
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--png', type=int, default=20, help='PNG overlays for this many highest-scoring sides')
    args = p.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(args.output_dir, exist_ok=True)

    sides = load_split(args.datadir, args.val_split_dir, args.slab_tag)
    train_df = sides[sides['split'] == 'train'].reset_index(drop=True)
    df = sides[sides['split'] == args.split].reset_index(drop=True)
    mean, std = channel_stats(train_df[train_df['label'] == 0], args.workers)
    print(f"channel mean {mean.tolist()}, std {std.tolist()}; {len(df)} {args.split} sides")

    loader = DataLoader(SlabBags(df, train=False, mean=mean, std=std), batch_size=args.batch_size,
                        shuffle=False, num_workers=args.workers, collate_fn=collate)
    model = SlabMIL(attn_dim=args.attn_dim).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device, weights_only=True))
    model.eval()

    cam, cam_native, b800, score, label, rows = run_gradcam(model, loader, args.tap, device)
    b800 = b800 * float(std[0]) + float(mean[0])                      # back to the [0, 1] window
    meta = df.iloc[rows].reset_index(drop=True)
    print(f"cam {cam_native.shape[1:]} -> {cam.shape[1:]}; {args.split} AUC this pass "
          f"{auc(label.tolist(), score.tolist()):.4f} (compare with metrics.json)")

    np.savez_compressed(os.path.join(args.output_dir, f'gradcam_{args.split}.npz'),
                        cam=cam.astype(np.float32), cam_native=cam_native.astype(np.float32),
                        b800=b800.astype(np.float32), score=score, label=label,
                        pid_visit=meta['pid_visit'].to_numpy(), side=meta['side'].to_numpy(), tap=args.tap)
    pd.DataFrame({'pid_visit': meta['pid_visit'], 'side': meta['side'], 'label': label, 'score': score}).to_csv(
        os.path.join(args.output_dir, f'gradcam_{args.split}.csv'), index=False)
    names = (meta['pid_visit'] + '_' + meta['side']).tolist()
    if args.png:
        save_pngs(os.path.join(args.output_dir, 'png'), cam, b800, score, label, names, args.png)
    print(f"written to {args.output_dir}")


if __name__ == '__main__':
    main()
