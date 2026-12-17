import torch
import torch.nn as nn
import numpy as np

def sigmoid_rampup(current, rampup_length):
    if rampup_length == 0:
        return 1.0
    else:
        current = np.clip(current, 0.0, rampup_length)
        phase = 1.0 - current / rampup_length
        return float(np.exp(-5.0 * phase * phase))



def get_current_consistency_weight(epoch, consistency=1., consistency_rampup=40):
    return consistency * sigmoid_rampup(epoch, consistency_rampup)



class FusionLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.ce_criterion = torch.nn.BCEWithLogitsLoss()
        self.align_criterion = torch.nn.MSELoss()

    def forward(self, batch, output):
        loss = self.ce_criterion(output['pred'].squeeze(0), batch['label'].float())
        if output["fusion_flag"] == 1:
            wsi_com_feat = output["wsi_com_feat"] # (B', C)
            ct_com_feat = output["ct_com_feat"]  # (B', C)
            loss2 = self.align_criterion(wsi_com_feat, ct_com_feat)
            loss += loss2
        return loss



