# MAFSA

We developed MAFSA (Multiscale Asymmetric Fusion with Simulated-modality Adaptation), a multimodal deep learning framework for predicting pathological complete response (pCR) to neoadjuvant chemoradiotherapy in patients with esophageal squamous cell carcinoma (ESCC) using pretreatment CT scans, biopsy whole-slide images (WSIs), or both.



<p align="center">
  <img src="image/model.png" width="760" alt="MAFSA study design and architecture. Panel A shows the three patient cohorts and evaluation workflow. Panel B shows the CT and multiscale pathology branches, cross-attention and asymmetric fusion.">
  <br>
</p>

## Repository structure

```text
MAFSA/
├── _1_img_processing_and_feature_extraction/
│   ├── _1_feature_extraction_WSI/    # Slide tiling, UNI and HIPT features
│   └── _2_feature_extraction_CT/     # Radiomic and deep CT feature
├── _2_model_training/train.py        # Training
├── _3_model_eval/eval.py             # evaluation
├── config/get_args.py                # Command-line arguments
├── datasets/dataset.py               
└── model
```

## Running MAFSA

### 1. Install

These examples use Windows PowerShell, Python 3.10 and [PyTorch for CUDA 11.8](https://pytorch.org/get-started/previous-versions/) on an NVIDIA GPU.

1. Clone the repository and open the project directory

```powershell
git clone https://github.com/xiaohuji/MAFSA.git
cd MAFSA
```

2. Create the environment and install dependencies

```powershell
conda create -n mafsa python=3.10 -y
conda activate mafsa
pip install -r _1_feature_extracting/DINO_main/requirements.txt
```

### 2. Extract radiology and pathology features

Set the data paths, GPU IDs and checkpoints in the extraction scripts. For WSI processing, configure the OpenSlide library path and download the [UNI](https://huggingface.co/MahmoodLab/UNI) and [HIPT](https://github.com/mahmoodlab/HIPT) weights.

```powershell
$env:PYTHONPATH = "$PWD;$PWD/model/HIPT_4K;$env:PYTHONPATH"
cd _1_img_processing_and_feature_extraction

# CT features (radiomics and 3D ResNet-50)
python _2_feature_extraction_CT/fusion_feat_extract.py

# WSI tiling at two scales
python _1_feature_extraction_WSI/_1_patching.py --px 224 --um 112
python _1_feature_extraction_WSI/_1_patching.py --px 2048 --um 1024

# WSI features (UNI and HIPT)
python _1_feature_extraction_WSI/_3_uni_feat_extracting/feature_extract.py
python _1_feature_extraction_WSI/_2_hipt_feat_extracting/feature_extract.py

cd ..
```

### 3. Train MAFSA

```powershell
# Train with the WSI and CT learning rates reported in the manuscript
python _2_model_training/train.py --device 0 --epochs 50 --batch_size 1 --lr_wsi 5e-3 --lr_ct 5e-4
```

### 4. Evaluate MAFSA

```powershell
# Evaluate paired CT and WSI, CT only, and WSI only
python _3_model_eval/eval.py --device 0 --batch_size 1
```

