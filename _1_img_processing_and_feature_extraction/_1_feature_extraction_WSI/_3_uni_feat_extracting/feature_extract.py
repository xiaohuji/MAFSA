import os
import torch
from torchvision import transforms
import timm
from PIL import Image
import pandas as pd
from tqdm import tqdm



def extract_feature(model, slide_pid_path_root, patch_root_path, transform, pid_tag='pid', path_tag='path', device=0, save_feature_path='./', save_size=0.0, start_index=0, end_index=None, control_file_path=None) :
    # 加载数据
    slide_pid_path_df = pd.read_csv(slide_pid_path_root)
    slide_pid_path_df[pid_tag] = slide_pid_path_df[pid_tag].astype(str)
    if end_index is not None:
        slide_pid_path_df = slide_pid_path_df.iloc[start_index: end_index]
    slide_pid_path_df = slide_pid_path_df.reset_index(drop=True)
    if control_file_path is not None:
        control_file_pd = pd.read_csv(control_file_path)
        slide_pid_path_df['pid'] = slide_pid_path_df['pid'].astype(int)
        slide_pid_path_df = slide_pid_path_df[slide_pid_path_df['pid'].isin(control_file_pd['pid'])]

    for i, row in slide_pid_path_df.iterrows():
        path = row[path_tag]
        slide_name = path.split('\\')[-1].split('.')[0]
        patch_names = os.listdir(os.path.join(patch_root_path, slide_name))
        pid = row[pid_tag]

        with tqdm(total=len(patch_names)) as _tqdm:
            _tqdm.set_description('epoch: {}/{}'.format(i, len(slide_pid_path_df)))
            features = []
            patches = []

            for image in patch_names:
                image_path = os.path.join(patch_root_path, slide_name, image)
                file_size = os.path.getsize(image_path) / 1024
                if file_size > save_size:
                    image = Image.open(image_path)

                    image = transform(image).unsqueeze(dim=0)  # Image (torch.Tensor) with shape [1, 3, 224, 224] following image resizing and normalization (ImageNet parameters)
                    inputs = image.to(device)
                    if inputs.shape[0] > 1:
                        outputs = model(inputs).squeeze()
                    else:
                        outputs = model(inputs).squeeze().unsqueeze(0)
                    features.extend(outputs.cpu())
                    patches.append(image_path)
                    _tqdm.update(1)
            features = torch.stack(features)


            pid = str(pid)
            slide_path = path
            patch_path = os.path.join(patch_root_path, slide_name)

            save_ = {'feature':features, 'patch_file_path':patches, 'pid':pid, 'patch_dir_path':patch_path, 'slide_file_path':slide_path}
            os.makedirs(save_feature_path, exist_ok=True)
            torch.save(save_, os.path.join(save_feature_path, slide_name +'.pkl'))






if __name__ == '__main__':

    local_dir = ""
    os.makedirs(local_dir, exist_ok=True)  # create directory if it does not exist
    # hf_hub_download("MahmoodLab/UNI", filename="pytorch_model.bin", local_dir=local_dir, force_download=True)
    model = timm.create_model(
        "vit_large_patch16_224", img_size=224, patch_size=16, init_values=1e-5, num_classes=0, dynamic_img_size=True
    )
    model.load_state_dict(torch.load(os.path.join(local_dir, "pytorch_model.bin"), map_location="cpu"), strict=True)
    transform = transforms.Compose(
        [
            transforms.Resize(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )
    
    device = 1
    model.cuda(device)

    with torch.inference_mode():
        slide_pid_path_root = r''
        patch_root_path = r''
        save_feature_path = r''
        extract_feature(model, slide_pid_path_root, patch_root_path, pid_tag='', path_tag='',
                        device=0, save_feature_path=save_feature_path, transform=transform, save_size=5, start_index=0, end_index=None)


