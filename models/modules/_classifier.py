import torch
import torch.nn as nn
import torch.nn.functional as F

"""
The code is based on SimGCD and UNO, the source code is available at:
https://github.com/DonkeyShot21/UNO/blob/main/utils/nets.py (UNO)
https://github.com/CVMI-Lab/SimGCD/blob/main/model.py (SimGCD)
"""

def weights_sampling(W, thr):
    '''
    Correlation-based Number Estimation
    Selecting prototypes from all candidate prototypes
    '''
    N = W.size(0)
    selected = torch.zeros(N, dtype=torch.long, device=W.device)
    n_sel = 1
    min_dist_to_set = W[0].clone()
    while n_sel < N:
        valid = min_dist_to_set >= thr
        if valid.sum() == 0:
            break
        farthest = torch.argmax(min_dist_to_set * valid.float())
        selected[n_sel] = farthest
        n_sel += 1
        min_dist_to_set = torch.minimum(min_dist_to_set, W[farthest])
    return torch.unique(selected[:n_sel])


class MultiHead(nn.Module):
    def __init__(self, in_dim, out_dim, use_bn=False, norm_last_layer=True, 
                nlayers=3, hidden_dim=2048, bottleneck_dim=256, n_head=4, classifier_dim_list=None, base_num=0):
        super().__init__()
        self.num_head = n_head
        self.in_dim = in_dim
        self.base_num = base_num

        nlayers = max(nlayers, 1)
        if nlayers == 1:
            self.mlp = nn.Linear(in_dim, bottleneck_dim)
        elif nlayers != 0:
            layers = [nn.Linear(in_dim, hidden_dim)]
            if use_bn:
                layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.GELU())
            for _ in range(nlayers - 2):
                layers.append(nn.Linear(hidden_dim, hidden_dim))
                if use_bn:
                    layers.append(nn.BatchNorm1d(hidden_dim))
                layers.append(nn.GELU())
            layers.append(nn.Linear(hidden_dim, bottleneck_dim))
            self.mlp = nn.Sequential(*layers)
        self.apply(self._init_weights)

        # Initialize the classifier weights after pruning (testing when class number is unknown)
        if classifier_dim_list is None:
            self.last_layer = nn.ModuleList([nn.utils.weight_norm(nn.Linear(in_dim, out_dim, bias=False)) for _ in range(n_head)])
        else:
            self.last_layer = nn.ModuleList([nn.utils.weight_norm(nn.Linear(in_dim, classifier_dim_list[head_i], bias=False)) for head_i in range(n_head)])
        for i in range(n_head):
            self.last_layer[i].weight_g.data.fill_(1)
        if norm_last_layer:
            for i in range(n_head):
                self.last_layer[i].weight_g.requires_grad = False

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            torch.nn.init.trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def estimate_novel_number(self):
        # Correlation-based Number Estimation
        with torch.no_grad():
            base_weight_list = []
            candidate_weight_list = []
            selected_idx_list = []
            for i in range(self.num_head):
                # calculate a threshold from labeled prototypes
                base_weight = self.last_layer[i].weight_v[:self.base_num]
                base_weight_norm = F.normalize(base_weight, p=2, dim=1)
                W_base = torch.mm(base_weight_norm, base_weight_norm.t())
                thr_lambda = torch.mean(W_base - torch.eye(W_base.size(0)).to(W_base.device))
                # calculate correlation matrix of unlabeled prototypes
                candidate_weight = self.last_layer[i].weight_v[self.base_num:]
                candidate_weight_norm = F.normalize(candidate_weight, p=2, dim=1)
                W_novel = torch.mm(candidate_weight_norm, candidate_weight_norm.t())
                # selecting prototypes from all candidate prototypes
                selected_idxs = weights_sampling(1-W_novel, 1-thr_lambda)
                base_weight_list.append(base_weight)
                candidate_weight_list.append(candidate_weight)
                selected_idx_list.append(selected_idxs)
            length_min = min([selected_idxs.size(0) for selected_idxs in selected_idx_list])
            for i in range(self.num_head):
                base_weight = base_weight_list[i]
                # extract the selected prototypes
                candidate_weight = candidate_weight_list[i]
                selected_idxs = selected_idx_list[i]
                if selected_idxs.size(0) > length_min:
                    selected_idxs = selected_idxs[:length_min]
                novel_num = selected_idxs.size(0)
                # build the new classifier
                self.last_layer[i] = nn.utils.weight_norm(nn.Linear(self.in_dim, novel_num+self.base_num, bias=False)).to(W_base.device)
                self.last_layer[i].weight_g.data.fill_(1)
                self.last_layer[i].weight_g.requires_grad = False
                # load the selected prototypes
                self.last_layer[i].weight_v.data = torch.cat((base_weight, candidate_weight[selected_idxs, :]), dim=0)
                                            

    def orthogonal_weight(self, classifier_weight):
        # classifier_weight: [out_dim, feat_dim]
        I = torch.eye(classifier_weight.size(0)).to(classifier_weight.device)
        W_norm = F.normalize(classifier_weight, p=2, dim=1)
        cov = torch.mm(W_norm, W_norm.t())
        return torch.norm(cov - I, p='fro')


    def forward(self, x):
        x_proj = self.mlp(x)
        x = nn.functional.normalize(x, dim=-1, p=2)
        logits = [self.last_layer[i](x) for i in range(self.num_head)]
        # Orthogonal Weight Loss
        orthogonal_loss = [self.orthogonal_weight(self.last_layer[i].weight) for i in range(self.num_head)]
        orthogonal_loss = sum(orthogonal_loss) / self.num_head
        return x_proj, logits, orthogonal_loss


def get_params_groups(model):
    regularized = []
    not_regularized = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        # we do not regularize biases nor Norm parameters
        if name.endswith(".bias") or len(param.shape) == 1:
            not_regularized.append(param)
        else:
            regularized.append(param)
    return [{'params': regularized}, {'params': not_regularized, 'weight_decay': 0.}]