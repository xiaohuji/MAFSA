import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from model.nn_layers.transformer import *

class CrossGatedFusion(nn.Module):
    def __init__(self, feat_dim=256):
        super().__init__()
        # 交叉门控网络
        self.wsi_gate = nn.Sequential(
            nn.Linear(feat_dim * 2, feat_dim),
            nn.Sigmoid()
        )
        self.ct_gate = nn.Sequential(
            nn.Linear(feat_dim * 2, feat_dim),
            nn.Sigmoid()
        )

        # 动态特征增强
        self.dynamic_proj = nn.Sequential(
            nn.Linear(feat_dim * 3, feat_dim),
            nn.InstanceNorm1d(feat_dim),
            nn.ELU()
        )

        self.classifier = nn.Sequential(
            nn.Linear(feat_dim, feat_dim//2),
            # nn.LayerNorm(feat_dim//2),
            # nn.Softmax(dim=2),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(feat_dim//2, 1)
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, wsi, com, ct):
        # 生成交叉门控
        wsi_gate = self.wsi_gate(torch.cat([com, wsi], dim=1))  # 用com和ct共同控制wsi
        ct_gate = self.ct_gate(torch.cat([com, ct], dim=1))  # 用com和wsi共同控制ct

        # 门控融合
        gated_wsi = wsi * wsi_gate
        gated_ct = ct * ct_gate

        # 动态投影
        fused = self.dynamic_proj(torch.cat([gated_wsi, com, gated_ct], dim=1)

        )

        logits = self.classifier(fused)

        return logits  # 平衡新特征与共有特征


class Attn_Net_Gated(nn.Module):
    def __init__(self, L=1024, D=256, dropout=False, n_classes=1):
        r"""
        Attention Network with Sigmoid Gating (3 fc layers)

        args:
            L (int): input feature dimension
            D (int): hidden layer dimension
            dropout (bool): whether to apply dropout (p = 0.25)
            n_classes (int): number of classes
        """
        super(Attn_Net_Gated, self).__init__()
        self.attention_a = [
            nn.Linear(L, D),
            nn.Tanh()]

        self.attention_b = [nn.Linear(L, D), nn.Sigmoid()]
        if dropout:
            self.attention_a.append(nn.Dropout(0.25))
            self.attention_b.append(nn.Dropout(0.25))

        self.attention_a = nn.Sequential(*self.attention_a)
        self.attention_b = nn.Sequential(*self.attention_b)
        self.attention_c = nn.Linear(D, n_classes)

    def forward(self, x):
        a = self.attention_a(x)
        b = self.attention_b(x)
        A = a.mul(b)
        A = self.attention_c(A)  # N x n_classes
        return A, x


class Model_DWC(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.args = args

        path_encoder_layer = nn.TransformerEncoderLayer(d_model=args.coatten_input_shape, nhead=8, dim_feedforward=512, dropout=args.fusion_drop, activation='relu')
        self.wsi_path_transformer = nn.TransformerEncoder(path_encoder_layer, num_layers=2)
        self.wsi_micro_model = Attn_Net_Gated(L=args.coatten_input_shape, D=256, dropout=args.fusion_drop, n_classes=1)
        self.wsi_coattn = nn.MultiheadAttention(embed_dim=args.coatten_input_shape, num_heads=1)


        self.wsi_spe_fc = nn.Linear(args.fusion_input_shape, args.fusion_input_shape)
        self.ct_spe_fc = nn.Linear(args.fusion_input_shape, args.fusion_input_shape)

        self.wsi_com_fc = nn.Linear(args.fusion_input_shape, args.fusion_input_shape)
        self.ct_com_fc = nn.Linear(args.fusion_input_shape, args.fusion_input_shape)

        self.fusion_fc = nn.Linear(args.fusion_input_shape * 3, args.fusion_input_shape)

        self.classifier = CrossGatedFusion()

        self.ct_param = nn.Parameter(torch.rand(1, args.fusion_input_shape))
        self.wsi_learnable_feature = nn.Parameter(torch.rand(1, args.fusion_input_shape))

        self.wsi_micro_fc = nn.Linear(args.coatten_input_shape, args.fusion_input_shape)
        self.wsi_1mm_fc = nn.Linear(args.coatten_input_shape, args.fusion_input_shape)
        self.ct_fc = nn.Linear(args.ct_input_shape, args.fusion_input_shape)

        fc_micro_patch = [nn.Linear(args.D_feat_micro, args.coatten_input_shape)]
        fc_micro_patch.append(nn.Dropout(0.25))
        self.wsi_reduce_net_micro_patch = nn.Sequential(*fc_micro_patch)

        fc_1mm_patch = [nn.Linear(args.D_feat_1mm, args.coatten_input_shape)]
        fc_1mm_patch.append(nn.Dropout(0.25))
        self.wsi_reduce_net_1mm_patch = nn.Sequential(*fc_1mm_patch)


    def forward(self, batch, use_attention_mask=False):
        ct_feat = self.ct_fc(batch['ct_feat'])  # (B, C)
        wsi_feat_micro_patch = self.wsi_reduce_net_micro_patch(batch['wsi_feat_micro']['feature'])
        wsi_feat_micro_patch = self.wsi_path_transformer(wsi_feat_micro_patch)
        wsi_feat_1mm_patch = self.wsi_reduce_net_1mm_patch(batch['wsi_feat_1mm']['feature'])

        A_path, h_path = self.wsi_micro_model(wsi_feat_micro_patch.squeeze(0))
        A_path = torch.transpose(A_path, 1, 0)
        wsi_feat_micro_patch = torch.mm(F.softmax(A_path, dim=1), h_path).unsqueeze(0)
        wsi_feat_1mm_patch_trans = wsi_feat_1mm_patch.permute(1, 0, 2)
        wsi_results_1mm, A_coattn = self.wsi_coattn(wsi_feat_micro_patch, wsi_feat_1mm_patch_trans, wsi_feat_1mm_patch_trans)

        wsi_feat_micro_patch = self.wsi_micro_fc(wsi_feat_micro_patch.squeeze(0))  # (B, C)
        wsi_results_1mm = self.wsi_1mm_fc(wsi_results_1mm.squeeze(0))  # (B, C)

        ct_flag = batch["ct_flag"].unsqueeze(dim=1).float()  # (B, 1)
        ct_spe_feature = self.ct_spe_fc(ct_feat)  # (B, C)
        ct_syn_feat = self.ct_param.repeat(ct_feat.shape[0], 1)
        ct_spe_feature = ct_spe_feature * ct_flag + ct_syn_feat * (1.0 - ct_flag)  # (B, C)
        ct_com_feat = self.ct_com_fc(ct_feat)  # (B, C)

        wsi_flag = batch["wsi_flag"].unsqueeze(dim=1).float()  # (B, 1)
        wsi_spe_feature = self.wsi_spe_fc(wsi_feat_micro_patch)  # (B, C)
        wsi_syn_feat = self.wsi_learnable_feature.repeat(wsi_feat_micro_patch.shape[0], 1)
        wsi_spe_feature = wsi_spe_feature * wsi_flag + wsi_syn_feat * (1.0 - wsi_flag)  # (B, C)
        wsi_com_feat = self.wsi_com_fc(wsi_results_1mm)  # (B, C)


        fusion_flag = wsi_flag * ct_flag  # (B, 1)
        com_feat = (ct_com_feat + wsi_com_feat) / 2.0 * fusion_flag
        com_feat = com_feat * fusion_flag + wsi_com_feat * wsi_flag * (1.0 - fusion_flag)


        fusion_feature = torch.cat([wsi_spe_feature, com_feat, ct_spe_feature], dim=1)  # (B, 3C)
        fusion_feature = self.fusion_fc(fusion_feature)


        logits = self.classifier(wsi_spe_feature, com_feat, ct_spe_feature)

        return {
            "pred": logits,
            "fusion_feat": fusion_feature,
            "wsi_com_feat": wsi_com_feat,
            "ct_com_feat": ct_com_feat,
            "fusion_flag": fusion_flag,
            "pid": batch['pid']
        }




