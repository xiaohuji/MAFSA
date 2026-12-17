import sys
from model.dataSetFusion import MyDatasetFusion
import argparse
import pandas as pd
import numpy as np
from tqdm import tqdm
import torch
from torch.utils.data import Dataset
from model import tools
from model.feat_extractor import extractor
torch.backends.cuda.matmul.allow_tf32 = False


def validate(dataloader, model):
    model.eval()
    pids = np.array([])
    fusion_feats = np.empty(shape=[0, 64])
    bar = tqdm(dataloader, file=sys.stdout)
    with torch.no_grad():
        for step, data in enumerate(bar):

            batch_pids = np.array([])
            batch_feats = np.empty(shape=[0, 256])

            pid = data['pid']
            deep_f = data['deep_f']
            radio_f = data['radio_f']

            deep_f = deep_f.cuda(args.device).float()
            radio_f = radio_f.cuda(args.device).float()
            _, fusion_feat = model(radio_f, deep_f)  # 得到预测值

            batch_pids = np.append(batch_pids, pid)  # 统计每个batch的值
            batch_feats = np.concatenate((batch_feats, fusion_feat.detach().cpu().numpy()), axis=0)

            pids = np.append(pids, batch_pids)
            fusion_feats = np.concatenate((fusion_feats, batch_feats), axis=0)

    return pids,fusion_feats


def read_and_merge_data(label_file, patient_id_col='患者序号', label_col='pCR', img_path_col='img_path'):
    label_data = pd.read_csv(label_file)[[patient_id_col, label_col]]
    label_data[img_path_col] = label_data[patient_id_col].apply(lambda x: f"{file_path + str(x)}.nii.gz")
    return label_data

def feature_process(feature_path, pid_col_name):
    feature_ori = pd.read_csv(feature_path)
    return feature_ori

def get_pid_feature_pair(pids, feature, feature_num):
    # Reshape the feature from shape (196, 64) to (196, 64)
    feature_df = pd.DataFrame(feature)

    # Assign column names 'feature_0' to 'feature_63'
    feature_df.columns = [f'feature_{i}' for i in range(feature_num)]
    pre_df = pd.DataFrame({
        '患者序号': pids,
    })
    pre_df = pd.concat([pre_df, feature_df], axis=1)
    pre_df['患者序号'] = pre_df['患者序号'].astype(int)

    return pre_df


def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--dim_1', type=int, default=256)
    parser.add_argument('--dim_2', type=int, default=64)
    parser.add_argument('--n_channels', type=int, default=2)
    parser.add_argument('--checkpoint_dir', default='./checkpoint', type=str)
    parser.add_argument('--actf', default='LeakyReLU', type=str)
    return parser.parse_args()



if __name__ == '__main__':
    args = get_parser()
    device = "cuda:1" if torch.cuda.is_available() else "cpu"
    print(f"Using {device} device")
    label_path = ''
    datasets_val = ['']
    pid_col_name = ''
    img_path_col = ''

    cohort1 = read_and_merge_data(f'', pid_col_name)
    deep_feat_pd = pd.read_csv(r'')
    deep_feat_pd['患者序号'] = deep_feat_pd['CT_Name'].apply(lambda x: x.split('_')[-1].split('.')[0])
    radio_intra_features = feature_process(
        rf'', pid_col_name)
    radio_intra_features, scaler = tools.scale_on_min_max_train(radio_intra_features, pid_col_name)
    cohort1_dataset = MyDatasetFusion(pid=cohort1['pid'].values, deep_features=deep_feat_pd, radio_features=radio_intra_features)
    cohort1_dataloader = torch.utils.data.DataLoader(cohort1_dataset, batch_size=args.batch_size,
                                                     shuffle=False, drop_last=False)

    model = extractor(radio_f_dim=707, deep_f_dim=256, output_dim=128, head_hidden_1=args.dim_1,
                           head_hidden_2=args.dim_2, actf=args.actf).cuda(args.device)

    pretrained_dict = torch.load(
        rf'',
        map_location='cuda:'+str(args.device))['model']
    model_dict = model.state_dict()
    state_dict = {k: v for k, v in pretrained_dict.items() if k in model_dict.keys()}
    model_dict.update(state_dict)
    model.load_state_dict(model_dict)

    cohort1_pids, train_fusion_feats = validate(cohort1_dataloader, model)
    train_feature_df = get_pid_feature_pair(cohort1_pids, train_fusion_feats, feature_num=256)
    train_feature_df.to_csv('', index=False, encoding='utf_8_sig')


