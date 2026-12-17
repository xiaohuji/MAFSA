import os
import pandas as pd
import torch
from torch.utils.data import Dataset

class MFDataset(Dataset):
    def __init__(self, args, pid, feature_path_pd, ct_features, wsi_feature_micro_root, wsi_feature_1mm_root, wsi_drop_rate=0, ct_drop_rate=0):
        super().__init__()
        self.args = args
        self.pid = pid
        self.feature_path_pd = feature_path_pd
        self.feature_path_pd['pid'] = self.feature_path_pd['pid'].astype(str)

        self.ct_features = ct_features
        self.ct_features['pid'] = self.ct_features['pid'].astype(str)
        self.wsi_feature_micro_root = wsi_feature_micro_root
        self.wsi_feature_1mm_root = wsi_feature_1mm_root
        self.wsi_drop_rate = wsi_drop_rate
        self.ct_drop_rate = ct_drop_rate

    def __len__(self):
        return len(self.pid)

    def __getitem__(self, index):
        pid = self.pid[index]
        wsi_feature_path_micro_patch = self.feature_path_pd.loc[self.feature_path_pd['pid'] == str(pid)]['wsi_path'].values[0]
        wsi_feature_path_1mm = self.feature_path_pd.loc[self.feature_path_pd['pid'] == str(pid)]['wsi_path'].values[0]
        ct_feature_avail = self.feature_path_pd.loc[self.feature_path_pd['pid'] == str(pid)]['ct_avail'].values[0]
        label = self.feature_path_pd.loc[self.feature_path_pd['pid'] == str(pid)]['pCR'].values[0]
        wsi_flag = 0
        ct_flag = 0

        if not pd.isna(wsi_feature_path_micro_patch):
            wsi_feature_micro_patch = torch.load(os.path.join(self.wsi_feature_micro_root, wsi_feature_path_micro_patch.split('\\')[-1].rsplit('.', 1)[0] + '.pkl'))
            wsi_feature_1mm = torch.load(os.path.join(self.wsi_feature_1mm_root, wsi_feature_path_1mm.split('\\')[-1].rsplit('.', 1)[0] + '.pkl'))
            wsi_flag = 1
        else:
            wsi_feature_micro_patch = {
                'feature': torch.zeros(2560, self.args.D_feat_micro).float(),
                'patch_file_path': [],
                'pid': pid,
                'patch_dir_path': [],
                'slide_file_path': []
            }
            wsi_feature_1mm = {
                'feature': torch.zeros(40, self.args.D_feat_1mm).float(),
                'patch_file_path': [],
                'pid': pid,
                'patch_dir_path': [],
                'slide_file_path': []
            }

        if ct_feature_avail == 1:
            ct_feature = torch.tensor(
                self.ct_features.loc[self.ct_features['患者序号'] == str(pid)].drop(columns=['患者序号']).values[0]
            ).float()
            ct_flag = 1
        else:
            ct_feature = torch.zeros(self.args.ct_input_shape).float()

        if wsi_flag == 1 and ct_flag == 1:
            drop_wsi = torch.rand(1).item() < self.wsi_drop_rate
            drop_ct = torch.rand(1).item() < self.ct_drop_rate

            if drop_wsi and drop_ct:
                if torch.rand(1).item() < 0.5:
                    drop_wsi = False
                else:
                    drop_ct = False

            if drop_wsi:
                wsi_feature_micro_patch = {
                    'feature': torch.zeros(2560, self.args.D_feat_micro).float(),
                    'patch_file_path': [],
                    'pid': pid,
                    'patch_dir_path': [],
                    'slide_file_path': []
                }
                wsi_feature_1mm = {
                    'feature': torch.zeros(40, self.args.D_feat_1mm).float(),
                    'patch_file_path': [],
                    'pid': pid,
                    'patch_dir_path': [],
                    'slide_file_path': []
                }
                wsi_flag = 0
            if drop_ct:
                ct_feature = torch.zeros(self.args.ct_input_shape).float()
                ct_flag = 0

        return {
            'pid': pid,
            'wsi_feat_micro': wsi_feature_micro_patch,
            'wsi_feat_1mm': wsi_feature_1mm,
            'ct_feat': ct_feature,
            'label': label,
            'wsi_flag': wsi_flag,
            'ct_flag': ct_flag
        }


