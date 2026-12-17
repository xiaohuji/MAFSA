import sys
from pathlib import Path

import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from tqdm import tqdm

MAFSA_ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(MAFSA_ROOT))

from _2_model_training.train import move_batch_to_device, set_seed
from config.get_args import get_parser
from datasets.dataset import MFDataset
from model.fusion_model import Model_DWC

SEED = 42
PATIENT_ID = ""
PATIENT_DIR = ""
CT_DIR = ""
WSI_DIR = ""
MODEL_DIR = ""
CHECKPOINT_DIR = ""


def read_table(path):
    table = pd.read_csv(path).rename(columns={PATIENT_ID: "pid"})
    table["pid"] = table["pid"].astype(str)
    return table


def make_loaders(args, cohort, ct_features, site, *, all_patients=None):
    has_ct = cohort["ct_avail"] == 1
    has_wsi = cohort["wsi_path"].notna()

    def loader(rows, *, training=False):
        dataset = MFDataset(
            args=args,
            pid=rows["pid"].values,
            feature_path_pd=all_patients if training else rows,
            ct_features=ct_features,
            wsi_feature_micro_root=WSI_DIR + f"{site}",
            wsi_feature_1mm_root=WSI_DIR + f"{site}",
        )
        dataset.ct_features = ct_features.rename(columns={"pid": PATIENT_ID}, copy=False)
        return DataLoader(dataset, batch_size=args.batch_size if training else 1, shuffle=training)

    if all_patients is not None:
        reference = loader(cohort, training=True)
        ct_rows = cohort
    else:
        reference = loader(cohort.loc[has_ct & has_wsi].reset_index(drop=True))
        ct_rows = cohort.loc[has_ct].reset_index(drop=True)

    wsi_rows = cohort.loc[has_wsi].reset_index(drop=True)
    return {
        "reference": reference,
        "ct": loader(ct_rows.assign(wsi_path=None)),
        "wsi": loader(wsi_rows.assign(ct_avail=0)),
    }


def build_dataloaders(args):
    patients = read_table(PATIENT_DIR)
    ct_features = pd.concat(
        [
            read_table(CT_DIR),
            read_table(CT_DIR),
        ]
    )
    train_info, val_info = train_test_split(
        patients, test_size=0.2, stratify=patients["pCR"], random_state=SEED
    )

    train_loaders = make_loaders(args, train_info, ct_features, "", all_patients=patients)
    val_loaders = make_loaders(args, val_info, ct_features, "")
    test_loaders = make_loaders(
        args,
        read_table(PATIENT_DIR),
        read_table(CT_DIR),
        "",
    )
    return train_loaders, val_loaders, test_loaders


def load_model(args, device):
    model = Model_DWC(args=args).to(device)
    checkpoint = torch.load(CHECKPOINT_DIR, map_location=device)
    model.load_state_dict(checkpoint["model"], strict=False)
    return model


@torch.no_grad()
def validate(dataloader, model, device, key):
    model.eval()
    patients = dataloader.dataset.feature_path_pd.rename(columns={"pid": PATIENT_ID})
    patients[PATIENT_ID] = patients[PATIENT_ID].astype(str)
    labels, logits = [], []
    scores_by_id = {}

    for batch in tqdm(dataloader, desc=key, file=sys.stdout, leave=False):
        move_batch_to_device(batch, device)
        outputs = model(batch, use_attention_mask=False)
        batch_scores = outputs["pred"].flatten().cpu().numpy()

        labels.extend(batch["label"].flatten().tolist())
        logits.extend(batch_scores)
        scores_by_id.update(zip(batch["pid"], batch_scores))

    auc_score = roc_auc_score(labels, logits) if len(set(labels)) > 1 else float("nan")
    patients["pred_score"] = patients[PATIENT_ID].map(scores_by_id)
    return auc_score, patients


def prediction_dir(checkpoint):
    run_name = checkpoint.stem.rsplit("_", 4)[0].partition("_")[2] or checkpoint.stem
    return MODEL_DIR / "visual/pred_score" / checkpoint.parent.name / run_name


def evaluate(args, model, device):
    train_loaders, val_loaders, test_loaders = build_dataloaders(args)
    output_dir = prediction_dir(CHECKPOINT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)
    auc_scores = {}

    def export(loader, key, filename):
        auc_score, patients = validate(loader, model, device, key)
        auc_scores[key] = auc_score
        patients.to_csv(
            output_dir / f"{filename}_pred_score.csv", index=False, encoding="utf_8_sig"
        )

    export(train_loaders["reference"], "train_val", "train")
    for modality in ("ct", "wsi"):
        export(train_loaders[modality], f"train_{modality}", f"train_{modality}")

    export(val_loaders["reference"], "val_both", "val_both")
    for modality in ("ct", "wsi"):
        export(val_loaders[modality], f"val_{modality}", f"val_both_{modality}")

    for modality, loader in test_loaders.items():
        key = "SCCH_both" if modality == "reference" else f"{modality}"
        export(loader, key, f"test_{key}")

    print(f"\n{'Cohort':<24} {'ROC AUC':>8}")
    for key, score in auc_scores.items():
        value = "N/A" if pd.isna(score) else f"{score:.4f}"
        print(f"{key:<24} {value:>8}")
    print(f"Prediction scores saved to {output_dir}")
    return auc_scores


def main():
    args = get_parser()
    device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available() else "cpu")
    print(f"Evaluating {CHECKPOINT_DIR} on {device}")

    set_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = True
    model = load_model(args, device)
    evaluate(args, model, device)


if __name__ == "__main__":
    main()
