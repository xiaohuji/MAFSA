"""Command-line arguments for MAFSA training and evaluation."""

import argparse


def get_parser():
    parser = argparse.ArgumentParser(
        description="MAFSA",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    training = parser.add_argument_group("training")
    training.add_argument("--device", type=int, default=0, help="GPU index")
    training.add_argument(
        "--epochs", type=int, default=50, help="Maximum number of training epochs"
    )
    training.add_argument("--batch_size", type=int, default=1, help="Samples per batch")
    training.add_argument("--mini_batch", type=int, default=1, help="Gradient accumulation steps")

    optim = parser.add_argument_group("optim")
    optim.add_argument(
        "--lr",
        type=float,
        default=1e-4,
        help="Base learning rate. Fusion training uses separate rates for each parameter group.",
    )
    optim.add_argument(
        "--lr_wsi", type=float, default=5e-6, help="Learning rate for the WSI branch"
    )
    optim.add_argument("--lr_ct", type=float, default=5e-3, help="Learning rate for the CT branch")
    optim.add_argument(
        "--lr_other", type=float, default=1e-4, help="Learning rate for all other parameters"
    )
    optim.add_argument("--momentum", type=float, default=0.7, help="Momentum coefficient")
    optim.add_argument("--weight_decay", type=float, default=0, help="Weight decay coefficient")
    optim.add_argument(
        "--Tmax", type=float, default=50, help="Maximum number of cosine annealing steps"
    )
    optim.add_argument(
        "--eta_min", type=float, default=0, help="Minimum learning rate for cosine annealing"
    )
    optim.add_argument("--warmup_epoch", type=int, default=1, help="Learning rate warmup epochs")

    masking = parser.add_argument_group("masking")
    masking.add_argument(
        "--wsi_drop_rate", type=float, default=0.5, help="WSI drop rate during training"
    )
    masking.add_argument(
        "--ct_drop_rate", type=float, default=0.2, help="CT drop rate during training"
    )

    model = parser.add_argument_group("model")
    model.add_argument("--n_channels", type=int, default=2, help="Number of input channels")
    model.add_argument("--n_class", type=int, default=1, help="Number of output classes")
    model.add_argument("--D_feat", type=int, default=1024, help="Input feature dimension")
    model.add_argument(
        "--D_feat_micro", type=float, default=1024, help="WSI micro-patch feature dimension"
    )
    model.add_argument(
        "--D_feat_1mm", type=int, default=192, help="WSI feature dimension at the 1 mm scale"
    )
    model.add_argument("--D_inner", type=int, default=512, help="Hidden layer dimension")
    model.add_argument("--ct_input_shape", type=float, default=256)
    model.add_argument(
        "--coatten_input_shape", type=int, default=512, help="Co-attention input dimension"
    )
    model.add_argument(
        "--fusion_input_shape", type=float, default=256, help="Fusion layer input dimension"
    )
    model.add_argument("--fusion_drop", type=float, default=0, help="Fusion layer dropout rate")

    return parser.parse_args()
