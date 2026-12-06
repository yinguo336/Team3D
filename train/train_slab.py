"""
Breast-level malignancy classifier (BCE) on slab MIPs. One script for all three models:

  MIP   --model mil --slab-tag slab99s99   one slab = the full MIP; attention is 1, so this is
                                           ConvNeXt-Tiny + BCE on the 2D MIP
  2.5D  --model mil --slab-tag slab4s2     4-slice slab MIPs, attention pooling over slabs
  3D    --model r3d --slab-tag slab1s1     one slice per page = the cropped volume, r3d_18

Data (data_prep/build_dataset.py), per side in {datadir}/{train,test}/breast_img/{normal,anomalous}/:
  {b800 prefix}_b800_{tag}_zcrop_{L,R}.tiff   multi-page float32, page k = slab k
  {b0 prefix}_b0_{tag}_zcrop_{L,R}.tiff       b0, same slabs
  {b800 prefix}_b800_{tag}.json               slab ranges and the b0 prefix

Model (mil): one ImageNet ConvNeXt-Tiny encodes every slab; input channels (b800, b0, b800).
Gated attention pooling (Ilse et al. 2018) over the slabs of a breast gives one logit. Bags
are zero-padded to the longest bag in the batch; padded slabs are not encoded and get zero
attention.
Model (r3d): torchvision r3d_18 (Kinetics-400) on the page stack as depth, one logit per breast.

Normalization: one p1/p99 window per breast, pooled over b800 and b0 and all slabs, then
per-channel mean/std over normal train sides.
Augmentation: resize 248, random crop 224, horizontal flip, the same for every slab of a breast.
Val/test: resize 248, centre crop 224.

Split: patient-level validation set from {val-split-dir}/val_patient_split.csv (columns pid,
split; pids with split == 'val' are moved from train to val). Anomalous train sides are redrawn
each epoch, with replacement, to the normal count.

Paths default to the SageMaker environment variables; pass them as arguments to run elsewhere.
Outputs: snapshot_best_val_roc.pt and snapshot.pt in --model-dir; metrics.json, history.csv and
per-side scores (scores_*.csv, with attention weights for mil) in --output-dir.
"""
import argparse
import glob
import json
import os
import random
import re
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from PIL import Image
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset, SubsetRandomSampler

RAW, CROP = 248, 224  # resize to 248, crop 224


# ============================================================================
# Data
# ============================================================================


def read_stack(path):
    """Multi-page float32 TIFF -> (n_pages, H, W)."""
    with Image.open(path) as im:
        pages = []
        for k in range(getattr(im, 'n_frames', 1)):
            im.seek(k)
            pages.append(np.array(im, dtype=np.float32))
    return np.stack(pages)


def find_sides(root, tag):
    """One row per side: paths, split, label, patient id, slab count."""
    rows = []
    for f800 in sorted(glob.glob(os.path.join(root, '**', f'*_b800_{tag}_zcrop_[LR].tiff'), recursive=True)):
        d = os.path.dirname(f800)
        name = os.path.basename(f800)
        prefix800 = name.split(f'_b800_{tag}_')[0]                 # {pid_visit}_{series}
        side = name.split('_zcrop_')[1][0]
        with open(os.path.join(d, f'{prefix800}_b800_{tag}.json')) as f:
            meta = json.load(f)
        parts = os.path.normpath(d).split(os.sep)
        cls = parts[-1]
        if cls not in ('normal', 'anomalous'):
            raise ValueError(f"unexpected class folder {cls!r}: {f800}")
        split = 'train' if 'train' in parts else 'test' if 'test' in parts else None
        if split is None:
            raise ValueError(f"no train/test folder in path: {f800}")
        pid_visit = prefix800.rsplit('_', 1)[0]
        rows.append({'pid_visit': pid_visit, 'pid': re.sub(r'_v\d+$', '', pid_visit), 'side': side,
                     'split': split, 'label': int(cls == 'anomalous'), 'n_slabs': len(meta['ranges']),
                     'b800': f800,
                     'b0': os.path.join(d, f"{meta['b0_prefix']}_b0_{tag}_zcrop_{side}.tiff")})
    return pd.DataFrame(rows)


class SlabBags(Dataset):
    """One breast -> (n_slabs, 3, 224, 224) float tensor, label, row index."""

    def __init__(self, df, train, mean=None, std=None):
        self.df = df.reset_index(drop=True)
        self.train = train
        self.mean, self.std = mean, std

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        b800, b0 = read_stack(r.b800), read_stack(r.b0)
        if b800.shape != b0.shape or b800.shape[0] != r.n_slabs:
            raise ValueError(f"{r.b800}: b800 {b800.shape}, b0 {b0.shape}, {r.n_slabs} slabs in the json")

        # one window per breast, pooled over both channels and all slabs
        lo, hi = np.percentile(np.concatenate([b800.ravel(), b0.ravel()]), [1, 99])
        x = np.clip((np.stack([b800, b0, b800], axis=1) - lo) / (hi - lo + 1e-8), 0, 1)
        x = F.interpolate(torch.from_numpy(x).float(), size=(RAW, RAW), mode='bilinear', align_corners=False)

        if self.train:  # same crop and flip for every slab
            i0, j0 = random.randint(0, RAW - CROP), random.randint(0, RAW - CROP)
            x = x[..., i0:i0 + CROP, j0:j0 + CROP]
            if random.random() < 0.5:
                x = x.flip(-1)
        else:
            o = (RAW - CROP) // 2
            x = x[..., o:o + CROP, o:o + CROP]

        if self.mean is not None:
            x = (x - self.mean.view(1, 3, 1, 1)) / self.std.view(1, 3, 1, 1)
        return x.contiguous(), int(r.label), i


def collate(batch):
    """Zero-pad bags to the longest in the batch. Returns (x, mask, labels, row indices)."""
    n = max(x.shape[0] for x, _, _ in batch)
    xs = torch.zeros(len(batch), n, *batch[0][0].shape[1:])
    mask = torch.zeros(len(batch), n, dtype=torch.bool)
    for k, (x, _, _) in enumerate(batch):
        xs[k, :x.shape[0]] = x
        mask[k, :x.shape[0]] = True
    return xs, mask, torch.tensor([y for _, y, _ in batch]), torch.tensor([i for _, _, i in batch])


def channel_stats(df, workers):
    """Per-channel mean/std over every real slab of these sides (test transform, before mean/std)."""
    loader = DataLoader(SlabBags(df, train=False), batch_size=4, num_workers=workers, collate_fn=collate)
    s = torch.zeros(3, dtype=torch.float64)
    s2 = torch.zeros(3, dtype=torch.float64)
    n = 0
    for x, mask, _, _ in loader:
        v = x[mask].double()                                      # (M, 3, H, W)
        s += v.sum((0, 2, 3))
        s2 += (v ** 2).sum((0, 2, 3))
        n += v.shape[0] * v.shape[2] * v.shape[3]
    mean = s / n
    return mean.float(), (s2 / n - mean ** 2).sqrt().float()


# ============================================================================
# Model
# ============================================================================


class SlabMIL(nn.Module):
    """Shared ConvNeXt-Tiny slab encoder + gated attention pooling -> one logit per breast."""

    def __init__(self, attn_dim=128, dropout=0.25):
        super().__init__()
        m = torchvision.models.convnext_tiny(weights='IMAGENET1K_V1')
        self.features, self.pool, self.norm = m.features, m.avgpool, m.classifier[0]
        d = m.classifier[2].in_features                           # 768
        self.attn_V = nn.Linear(d, attn_dim)
        self.attn_U = nn.Linear(d, attn_dim)
        self.attn_w = nn.Linear(attn_dim, 1)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(d, 1)

    def forward(self, x, mask):
        """x (B, N, 3, H, W), mask (B, N) True for real slabs -> logits (B,), attention (B, N)."""
        h_real = self.norm(self.pool(self.features(x[mask]))).flatten(1)   # real slabs only
        h = h_real.new_zeros(*mask.shape, h_real.shape[-1])
        h[mask] = h_real
        a = self.attn_w(torch.tanh(self.attn_V(h)) * torch.sigmoid(self.attn_U(h))).squeeze(-1)
        a = torch.softmax(a.float().masked_fill(~mask, float('-inf')), dim=1)
        z = (a.unsqueeze(-1) * h.float()).sum(1)
        return self.head(self.drop(z)).squeeze(-1), a


class R3D(nn.Module):
    """
    Toy 3D model (--model r3d): torchvision r3d_18 (Kinetics-400) on the stack of pages as
    depth, one logit per breast. Meant for --slab-tag slab1s1 (one slice per page, so the stack
    is the cropped volume). Bags shorter than the batch's longest stay zero-padded at the end;
    there is no mask and no attention.
    """

    def __init__(self, dropout=0.25, **_):
        super().__init__()
        self.net = torchvision.models.video.r3d_18(weights='KINETICS400_V1')
        self.net.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(self.net.fc.in_features, 1))

    def forward(self, x, mask):
        """x (B, N, 3, H, W) -> logits (B,), None."""
        return self.net(x.permute(0, 2, 1, 3, 4)).squeeze(-1), None   # r3d takes (B, C, D, H, W)


# ============================================================================
# Train / evaluate
# ============================================================================


def auc(labels, scores):
    return roc_auc_score(labels, scores) if len(set(labels)) == 2 else float('nan')


@torch.no_grad()
def predict(model, loader, device, df):
    """df rows with the breast score and the per-slab attention weights."""
    model.eval()
    out = []
    for x, mask, _, idx in loader:
        with torch.autocast('cuda', dtype=torch.float16, enabled=device.type == 'cuda'):
            logit, a = model(x.to(device, non_blocking=True), mask.to(device))
        p = torch.sigmoid(logit.float()).cpu()
        a = a.float().cpu() if a is not None else None
        for k in range(len(idx)):
            out.append({'i': int(idx[k]), 'score': float(p[k]),
                        'attention': json.dumps([round(float(v), 4) for v in a[k][mask[k]]]) if a is not None else ''})
    pred = pd.DataFrame(out).set_index('i').sort_index()
    res = df.reset_index(drop=True).join(pred)
    return res.drop(columns=['b800', 'b0'])


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--datadir', default=os.environ.get('SM_CHANNEL_TRAINING', '/opt/ml/input/data/training'))
    p.add_argument('--val-split-dir', default=os.environ.get('SM_CHANNEL_VAL_SPLIT', '/opt/ml/input/data/val_split'))
    p.add_argument('--model-dir', default=os.environ.get('SM_MODEL_DIR', '/opt/ml/model'))
    p.add_argument('--output-dir', default=os.environ.get('SM_OUTPUT_DATA_DIR', '/opt/ml/output/data'))
    p.add_argument('--model', default='mil', choices=['mil', 'r3d'],
                   help='mil: ConvNeXt-Tiny + gated attention (SlabMIL); r3d: toy 3D r3d_18 (R3D)')
    p.add_argument('--slab-tag', default='slab4s2')
    p.add_argument('--epochs', type=int, default=20)
    p.add_argument('--batch-size', type=int, default=4, help='breasts per batch')
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--weight-decay', type=float, default=0.05)
    p.add_argument('--attn-dim', type=int, default=128)
    p.add_argument('--dropout', type=float, default=0.25)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--seed', type=int, default=0)
    args = p.parse_args()
    print(vars(args))

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(args.model_dir, exist_ok=True)
    os.makedirs(args.output_dir, exist_ok=True)

    # ---- sides and split
    sides = find_sides(args.datadir, args.slab_tag)
    if sides.empty:
        raise FileNotFoundError(f"no *_b800_{args.slab_tag}_zcrop_*.tiff under {args.datadir}")
    split_df = pd.read_csv(os.path.join(args.val_split_dir, 'val_patient_split.csv'), dtype=str)
    val_pids = set(split_df.loc[split_df['split'] == 'val', 'pid'])
    sides.loc[(sides['split'] == 'train') & sides['pid'].isin(val_pids), 'split'] = 'val'
    print(sides.groupby(['split', 'label']).size().rename('sides').to_string())
    print('slabs per side:', sides['n_slabs'].value_counts().sort_index().to_dict())
    train_df, val_df, test_df = (sides[sides['split'] == s].reset_index(drop=True) for s in ('train', 'val', 'test'))
    for name, df in (('train', train_df), ('val', val_df), ('test', test_df)):
        if df.empty or df['label'].nunique() < 2:
            raise ValueError(f"{name} split needs both classes: {df['label'].value_counts().to_dict()}")

    t0 = time.time()
    mean, std = channel_stats(train_df[train_df['label'] == 0], args.workers)
    print(f"channel mean {mean.tolist()}, std {std.tolist()} ({time.time() - t0:.0f}s)")

    train_ds = SlabBags(train_df, train=True, mean=mean, std=std)
    eval_loader = lambda df: DataLoader(SlabBags(df, train=False, mean=mean, std=std), batch_size=args.batch_size,
                                        shuffle=False, num_workers=args.workers, collate_fn=collate)
    val_loader, test_loader = eval_loader(val_df), eval_loader(test_df)

    # ---- model
    model = {'mil': SlabMIL, 'r3d': R3D}[args.model](attn_dim=args.attn_dim, dropout=args.dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    scaler = torch.amp.GradScaler('cuda', enabled=device.type == 'cuda')
    best_path = os.path.join(args.model_dir, 'snapshot_best_val_roc.pt')

    # ---- train
    labels = train_df['label'].to_numpy()
    nominal, anomalous = np.flatnonzero(labels == 0), np.flatnonzero(labels == 1)
    history, best_auc, best_epoch = [], -1.0, None
    for epoch in range(args.epochs):
        t0 = time.time()
        # balance_dataset: every nominal side + as many anomalous sides drawn with replacement
        idx = np.concatenate([nominal, rng.choice(anomalous, len(nominal), replace=True)]).tolist()
        loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=SubsetRandomSampler(idx),
                            num_workers=args.workers, collate_fn=collate)
        model.train()
        losses = []
        for x, mask, y, _ in loader:
            x, mask, y = x.to(device, non_blocking=True), mask.to(device), y.to(device).float()
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.float16, enabled=device.type == 'cuda'):
                logit, _ = model(x, mask)
            loss = F.binary_cross_entropy_with_logits(logit.float(), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            losses.append(loss.item())
        sched.step()

        val_pred = predict(model, val_loader, device, val_df)
        val_auc = auc(val_pred['label'].tolist(), val_pred['score'].tolist())
        history.append({'epoch': epoch, 'train_loss': float(np.mean(losses)), 'val_auc': val_auc,
                        'lr': opt.param_groups[0]['lr'], 'seconds': time.time() - t0})
        print(f"epoch {epoch + 1}/{args.epochs}  train_loss {np.mean(losses):.4f}  val_auc {val_auc:.4f}  "
              f"({time.time() - t0:.0f}s)", flush=True)
        if val_auc > best_auc:
            best_auc, best_epoch = val_auc, epoch
            torch.save(model.state_dict(), best_path)
            val_pred.to_csv(os.path.join(args.output_dir, 'scores_val_best_val_roc.csv'), index=False)

    torch.save(model.state_dict(), os.path.join(args.model_dir, 'snapshot.pt'))
    pd.DataFrame(history).to_csv(os.path.join(args.output_dir, 'history.csv'), index=False)

    # ---- test: final weights, then best-val weights
    metrics = {'best_val_auc': best_auc, 'best_epoch': best_epoch,
               'n_sides': {k: int(v) for k, v in sides.groupby('split').size().items()},
               'n_malignant': {k: int(v) for k, v in sides[sides['label'] == 1].groupby('split').size().items()}}
    test_pred = predict(model, test_loader, device, test_df)
    test_pred.to_csv(os.path.join(args.output_dir, 'scores_test_final.csv'), index=False)
    metrics['test_auc_final'] = auc(test_pred['label'].tolist(), test_pred['score'].tolist())
    if os.path.exists(best_path):
        model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
        test_pred = predict(model, test_loader, device, test_df)
        test_pred.to_csv(os.path.join(args.output_dir, 'scores_test_best_val_roc.csv'), index=False)
        metrics['test_auc_best_val_roc'] = auc(test_pred['label'].tolist(), test_pred['score'].tolist())
    with open(os.path.join(args.output_dir, 'metrics.json'), 'w') as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))


if __name__ == '__main__':
    main()
