import os
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import auc, roc_curve
from sklearn.model_selection import train_test_split
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from tqdm import tqdm

MAFSA_ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(MAFSA_ROOT))

from config.get_args import get_parser
from datasets.dataset import MFDataset
from model.criterion.fusion_loss import FusionLoss
from model.fusion_model import Model_DWC

SEED = 42
PATIENCE = 12
PATIENT_ID = ""
CT_FEATURE_DIM = 256

DATA_ROOT = MAFSA_ROOT.parent / ""
PATIENT_FILE = MAFSA_ROOT.parent / ""
CT_FEATURE_FILE = DATA_ROOT / f""
WSI_ROOT = DATA_ROOT / ""
CHECKPOINT_DIR = Path("")


def set_seed(seed):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.enabled = True


def load_ct_features(feature_path):
    features = pd.read_csv(feature_path)
    features[PATIENT_ID] = features[PATIENT_ID].astype(str)
    return features


def build_dataloaders(args):
    """按 pCR 分层划分数据，保留混合、双模态和两种单模态验证集。"""
    patients = pd.read_csv(PATIENT_FILE)
    ct_features = load_ct_features(CT_FEATURE_FILE)
    train_info, val_info = train_test_split(
        patients, test_size=0.2, stratify=patients["pCR"], random_state=SEED
    )

    val_info = val_info.reset_index(drop=True)
    has_ct = val_info["ct_avail"] == 1
    has_wsi = val_info["wsi_path"].notna()

    # 单模态验证只屏蔽另一种模态，不修改原始患者信息。
    both = val_info.loc[has_ct & has_wsi]
    only_ct = val_info.loc[has_ct].assign(wsi_path=None).reset_index(drop=True)
    only_wsi = val_info.loc[has_wsi].assign(ct_avail=0).reset_index(drop=True)

    def make_loader(cohort, feature_info=None, *, training=False):
        dataset = MFDataset(
            args=args,
            pid=cohort[PATIENT_ID].values,
            feature_path_pd=cohort if feature_info is None else feature_info,
            ct_features=ct_features,
            wsi_feature_micro_root=WSI_ROOT / "",
            wsi_feature_1mm_root=WSI_ROOT / "",
            wsi_drop_rate=args.wsi_drop_rate if training else 0,
            ct_drop_rate=args.ct_drop_rate if training else 0,
        )
        return DataLoader(
            dataset,
            batch_size=args.batch_size if training else 1,
            shuffle=training,
        )

    train_loader = make_loader(train_info, patients, training=True)
    val_loaders = {
        "both": make_loader(both, patients),
        "mix": make_loader(val_info),
        "ct": make_loader(only_ct),
        "wsi": make_loader(only_wsi),
    }
    return train_loader, val_loaders


def get_optimizer(args, model):
    wsi_params, ct_params, other_params = [], [], []
    for name, param in model.named_parameters():
        if "ct_" in name:
            ct_params.append(param)
        elif "wsi_" in name:
            wsi_params.append(param)
        else:
            other_params.append(param)

    param_groups = [
        {"params": wsi_params, "lr": args.lr_wsi},
        {"params": ct_params, "lr": args.lr_ct},
        {"params": other_params, "lr": args.lr_other},
    ]
    return torch.optim.Adam(param_groups, lr=args.lr_wsi, weight_decay=args.weight_decay)


def get_cm(labels, scores, threshold_train=None):
    labels = np.asarray(labels)
    scores = np.asarray(scores)
    auc_score = 0.0
    best_threshold = 0.0

    if len(scores) > 10:
        fpr, tpr, thresholds = roc_curve(labels, scores, pos_label=1)
        auc_score = auc(fpr, tpr)
        youden_index = tpr - fpr
        best = np.argmax(youden_index)
        if youden_index[best] > 0:
            best_threshold = thresholds[best]

    threshold = best_threshold if threshold_train is None else threshold_train
    accuracy = np.mean((scores >= threshold) == labels)
    positives = labels.sum()
    negatives = len(labels) - positives

    return (
        auc_score,
        accuracy,
        threshold,
        0,
        0,
        len(labels),
        positives,
        negatives,
        best_threshold,
    )


def move_batch_to_device(batch, device):
    for key in ("wsi_feat_micro", "wsi_feat_1mm"):
        batch[key]["feature"] = batch[key]["feature"].to(device, dtype=torch.float32)
    for key in ("ct_feat", "label", "ct_flag", "wsi_flag"):
        batch[key] = batch[key].to(device, dtype=torch.float32)


def _run_epoch(
    dataloader,
    model,
    criterion,
    device,
    epoch,
    *,
    optimizer=None,
    mini_batch=1,
    threshold=None,
):
    training = optimizer is not None
    model.train(training)
    stage = "Train" if training else "Val"
    losses, labels, scores = [], [], []
    avg_loss = auc_score = 0.0
    current_threshold = threshold

    bar = tqdm(dataloader, file=sys.stderr if training else sys.stdout)
    with torch.set_grad_enabled(training):
        for step, batch in enumerate(bar, start=1):
            move_batch_to_device(batch, device)
            outputs = model(batch, use_attention_mask=training)
            loss = criterion(batch, outputs)

            if training:
                (loss / mini_batch).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=20)
                if step % mini_batch == 0 or step == len(dataloader):
                    optimizer.step()
                    optimizer.zero_grad()

            losses.append(loss.item())
            labels.extend(batch["label"].flatten().tolist())
            scores.extend(outputs["pred"].detach().flatten().tolist())
            avg_loss = np.mean(losses, dtype=np.float32)
            auc_score, accuracy, current_threshold, *_, best_threshold = get_cm(
                labels, scores, threshold
            )
            if not training and threshold is None:
                threshold = current_threshold

            bar.set_description(
                f"[{stage}] Epoch {epoch + 1} | Loss {avg_loss:.4f} | Acc {accuracy:.4f} "
                f"| AUC {auc_score:.4f} | ROC threshold {best_threshold:.4f}",
                refresh=False,
            )

    return avg_loss, auc_score, current_threshold


def train(dataloader, model, criterion, optimizer, device, epoch, *, mini_batch=1):
    return _run_epoch(
        dataloader, model, criterion, device, epoch, optimizer=optimizer, mini_batch=mini_batch
    )


def validate(dataloader, model, criterion, device, mode, epoch, key, threshold=None):
    print(f"{mode} cohort_{key}")
    return _run_epoch(dataloader, model, criterion, device, epoch, threshold=threshold)


def save_checkpoint(args, epoch, model, optimizer):
    CHECKPOINT_DIR.mkdir(exist_ok=True)
    filename = (
        f"ep{epoch}_Tm{args.Tmax}_wd{args.weight_decay}"
        f"_lrw{args.lr_wsi}_lrc{args.lr_ct}_lro{args.lr_other}"
        f"_mb{args.mini_batch}_wdp{args.wsi_drop_rate}_cdp{args.ct_drop_rate}.pth"
    )
    state = {
        "epoch": epoch + 1,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
    }
    torch.save(state, CHECKPOINT_DIR / filename)


def main():
    args = get_parser()
    args.ct_input_shape = CT_FEATURE_DIM
    device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available() else "cpu")
    print(f"Using {device} device")

    set_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = True
    train_loader, val_loaders = build_dataloaders(args)
    model = Model_DWC(args=args).to(device)
    criterion = FusionLoss()
    optimizer = get_optimizer(args, model)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.Tmax, eta_min=args.eta_min)

    best_auc = 0.0
    epochs_without_improvement = 0
    for epoch in range(args.epochs):
        if epochs_without_improvement >= PATIENCE:
            print(f"Early stopping after {PATIENCE} epochs without improvement.")
            break

        train(train_loader, model, criterion, optimizer, device, epoch, mini_batch=args.mini_batch)
        scheduler.step()
        print(f"Learning rates: {scheduler.get_last_lr()}")

        _, _, threshold = validate(
            train_loader, model, criterion, device, "train", epoch, ""
        )
        val_aucs = {}
        for name, loader in val_loaders.items():
            _, val_auc, _ = validate(
                loader, model, criterion, device, "val", epoch, f"_{name}", threshold
            )
            val_aucs[name] = val_auc

        save_checkpoint(args, epoch, model, optimizer)
        if val_aucs["both"] > best_auc:
            best_auc = val_aucs["both"]
            epochs_without_improvement = 0
            print(f"Best dual-modality validation AUC: {best_auc:.4f}")
        else:
            epochs_without_improvement += 1


if __name__ == "__main__":
    main()
