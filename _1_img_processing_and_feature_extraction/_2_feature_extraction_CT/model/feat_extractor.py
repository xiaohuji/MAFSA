import torch
from torch.distributions import Normal
from torch.distributions.utils import broadcast_all
from torch import nn

class Normal(Normal):
    def __init__(
            self,
            loc,
            scale,
            scale_m=None,
            split_sizes=None,
            *args, **kwargs,
    ):
        super().__init__(loc, scale, *args, **kwargs)
        self.loc, self.scale_m = broadcast_all(loc, scale_m)


def compute_logvar(mu, log_alpha):
    return log_alpha + 2 * torch.log(torch.abs(mu) + 1e-8)

class extractor(nn.Module):
    def __init__(self, radio_f_dim=1580, deep_f_dim=256, output_dim=128, head_hidden_1=128, head_hidden_2=64,dropout=0.4, actf='ReLU'):
        super(extractor, self).__init__()

        self.act = None
        if actf == 'ReLU':
            self.act = nn.ReLU()
        elif actf == 'Tanh':
            self.act = nn.Tanh()
        elif actf == 'LeakyReLU':
            self.act1 = nn.LeakyReLU()
            self.act2 = nn.LeakyReLU()
        elif actf == 'GELU':
            self.act = nn.GELU()
        elif actf == 'SiLU':
            self.act = nn.SiLU()

        self.head_mut = nn.Sequential(nn.Linear(output_dim*2, head_hidden_1), self.act1, nn.Dropout(dropout), nn.BatchNorm1d(head_hidden_1),
                                          nn.Linear(head_hidden_1, head_hidden_2), self.act2, nn.Dropout(dropout), nn.BatchNorm1d(head_hidden_2),
                                          nn.Linear(head_hidden_2, 1))
        self.encoder_patho = nn.Sequential(nn.Linear(radio_f_dim, 4*output_dim), nn.LeakyReLU(), nn.Linear(4*output_dim, 2*output_dim), nn.LeakyReLU(), nn.Linear(2*output_dim, output_dim))
        self.encoder_pheno = nn.Sequential(nn.Linear(deep_f_dim, 4*output_dim), nn.LeakyReLU(), nn.Linear(4*output_dim, 2*output_dim), nn.LeakyReLU(), nn.Linear(2*output_dim, output_dim))
        self.log_alpha_patho = torch.nn.Parameter(torch.Tensor(1, output_dim))
        self.log_alpha_pheno = torch.nn.Parameter(torch.Tensor(1, output_dim))
        torch.nn.init.normal_(self.log_alpha_patho, 0.0, 0.01)
        torch.nn.init.normal_(self.log_alpha_pheno, 0.0, 0.01)
        for layer in self.head_mut:
            if type(layer) == torch.nn.modules.linear.Linear:
                nn.init.xavier_normal_(layer.weight)
        for layer in self.encoder_patho:
            if type(layer) == torch.nn.modules.linear.Linear:
                nn.init.xavier_normal_(layer.weight)
        for layer in self.encoder_pheno:
            if type(layer) == torch.nn.modules.linear.Linear:
                nn.init.xavier_normal_(layer.weight)

    def encode_patho(self, x):
        mu = self.encoder_patho(x)
        logvar = compute_logvar(mu, self.log_alpha_patho)
        return Normal(loc=mu, scale=logvar.exp().pow(0.5))


    def encode_pheno(self, x):
        mu = self.encoder_pheno(x)
        logvar = compute_logvar(mu, self.log_alpha_pheno)
        return Normal(loc=mu, scale=logvar.exp().pow(0.5))

    def forward(self, patho_feats,pheno_feats):
        q_patho = self.encode_patho(patho_feats)
        q_pheno = self.encode_pheno(pheno_feats)
        x = torch.concat([q_patho.loc, q_pheno.loc], dim=1)
        y = self.head_mut(x)
        heads_out = x
        for idx, layer in enumerate(self.head_mut):
            heads_out = layer(heads_out)
            if idx == 0:
                second_last_fc_out = heads_out
        return y.squeeze(1), second_last_fc_out
