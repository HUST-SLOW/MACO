"""
Mostly copy-paste from timm library.
https://github.com/rwightman/pytorch-image-models/blob/master/timm/models/vision_transformer.py
"""
import math
import warnings
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms


def drop_path(x, drop_prob: float = 0., training: bool = False):
    if drop_prob == 0. or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)  # work with diff dim tensors, not just 2D ConvNets
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor.floor_()  # binarize
    output = x.div(keep_prob) * random_tensor
    return output


class DropPath(nn.Module):
    """
    Drop paths (Stochastic Depth) per sample  (when applied in main path of residual blocks).
    """
    def __init__(self, drop_prob=None):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training)


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x, attn


class SoftFocusedAttention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0., layer_idx=11):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.head_dim = head_dim
        self.scale = qk_scale or head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.layer_idx = layer_idx
        self.pool3x3 = nn.AvgPool2d(kernel_size=3, stride=1, padding=1)
        self.pool5x5 = nn.AvgPool2d(kernel_size=5, stride=1, padding=2)
        self.pool7x7 = nn.AvgPool2d(kernel_size=7, stride=1, padding=3)
        if self.layer_idx == 11:
            self.gating = nn.Linear(dim, num_heads)
            self.gating.bias.data.fill_(0.5)


    def acls_orthogonality_loss(self, attn, anomaly_map=None):
        B, H, N, C = attn.shape
        attn_norm = F.normalize(attn, p=2, dim=-1)  # (B, H, N, C)
        similarity_matrix = torch.matmul(attn_norm, attn_norm.transpose(-2, -1).detach())
        I = torch.eye(N, device=attn.device).unsqueeze(0).unsqueeze(0)  # (1, 1, N, N)
        loss = torch.norm(similarity_matrix - I, p='fro')
        return loss / (B * H)


    def forward(self, x, anomaly_map=None, acls_num=0):
        B, N, C = x.shape
        acls_half_num = acls_num//2
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) * self.scale

        # Apply soft-focus attention to direct ViT’s focus on the abnormal region.
        if anomaly_map is not None:
            # For the last layer, the selected [A-CLS] tokens should also be included in the soft-focus attention
            if self.layer_idx == 11:
                # normalization to align the mean and deviation
                attn_tmp = torch.cat((attn[:, :, 0:1, :], attn[:, :, acls_num+1-acls_half_num:acls_num+1, :]), dim=-2).detach()
                attn_mean = torch.mean(attn_tmp, dim=-1, keepdim=True)
                attn_std = torch.std(attn_tmp, dim=-1, keepdim=True)
                anomaly_map = anomaly_map.unsqueeze(-2).repeat(1, 1, acls_half_num+1, 1)
                amap_mean = anomaly_map.mean(dim=-1, keepdim=True)
                amap_std = anomaly_map.std(dim=-1, keepdim=True)
                anomaly_map = (anomaly_map - amap_mean) / (amap_std + 1e-6) * attn_std + attn_mean
                attn[:, :, 0:1, :] = attn[:, :, 0:1, :] + anomaly_map[:, :, 0:1, :]
                # only half of [A-CLS] tokens are guided by the anomaly map
                attn[:, :, acls_num+1-acls_half_num:acls_num+1, :] = attn[:, :, acls_num+1-acls_half_num:acls_num+1, :] + anomaly_map[:, :, 1:, :]
            else:
                attn_mean = torch.mean(attn[:, :, 0, :].detach(), dim=-1, keepdim=True)
                attn_std = torch.std(attn[:, :, 0, :].detach(), dim=-1, keepdim=True)
                amap_mean = anomaly_map.mean(dim=-1, keepdim=True)
                amap_std = anomaly_map.std(dim=-1, keepdim=True)
                anomaly_map = (anomaly_map - amap_mean) / (amap_std + 1e-6) * attn_std + attn_mean
                attn[:, :, 0, :] = attn[:, :, 0, :] + anomaly_map

        attn = attn.softmax(dim=-1) 
        attn = self.attn_drop(attn)
        x = (attn @ v).transpose(1, 2).reshape(B, N, C) 
        x = self.proj(x) 
        x = self.proj_drop(x)
        if self.layer_idx == 11:
            # the cosine similarity-based orthogonality loss for half of [A-CLS] tokens
            acls_loss = self.acls_orthogonality_loss(attn[:, :, 1:acls_num//2+1, acls_num+1:])
        else:
            acls_loss = 0.0
        return x, attn, acls_loss


class SoftFocusedBlock(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, qk_scale=None, drop=0., attn_drop=0.,
                 drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm, layer_idx=11):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = SoftFocusedAttention(dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop, layer_idx=layer_idx)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)
        self.layer_idx = layer_idx
        self.pool3x3 = nn.AvgPool2d(kernel_size=3, stride=1, padding=1)

    def forward(self, x, anomaly_map=None):
        if self.layer_idx == 11:
            acls_num = 8
            x_cls = x[:, 0:1, :]  # [B, 1, C]
            x_patch = x[:, 1:, :]  # [B, N, C]
            # select top-k patch tokens with the highest similarity as the [A-CLS] tokens
            similarity = torch.matmul(x_cls, x_patch.transpose(-2, -1)).squeeze(1)  # [B, N]
            acls_idx = torch.topk(similarity, k=acls_num, dim=-1)[1]  # [B, k]
            acls_tokens = torch.stack([x_patch[i, acls_idx[i]] for i in range(x.shape[0])], dim=0)  # [B, k, C]
            x = torch.cat([x_cls, acls_tokens, x_patch], dim=1)  # [B, 1+k+N, C]
            # align the anomaly map with all tokens
            amap_cls = anomaly_map[:, :, 0:1]
            amap_patch = anomaly_map[:, :, 1:]
            amap_acls = torch.stack([amap_patch[i, :, acls_idx[i]] for i in range(x.shape[0])], dim=0)
            anomaly_map = torch.cat([amap_cls, amap_acls, amap_patch], dim=2)
        else:
            acls_num = 0
        y, attn, acls_loss = self.attn(self.norm1(x), anomaly_map, acls_num)
        x = x + self.drop_path(y)
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x, acls_loss
    

class Block(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, qk_scale=None, drop=0., attn_drop=0.,
                    drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(
            dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

    def forward(self, x):
        y, attn = self.attn(self.norm1(x))
        x = x + self.drop_path(y)
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class PatchEmbed(nn.Module):
    """ 
    Image to Patch Embedding
    """
    def __init__(self, img_size=224, patch_size=16, in_chans=3, embed_dim=768):
        super().__init__()
        num_patches = (img_size // patch_size) * (img_size // patch_size)
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = num_patches
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        B, C, H, W = x.shape
        x = self.proj(x).flatten(2).transpose(1, 2)
        return x


class DualEnhancedVisionTransformer(nn.Module):
    """ Dual-Enhanced Vision Transformer """
    def __init__(self, img_size=[224], patch_size=16, in_chans=3, active_depth=1, num_classes=0, embed_dim=768, depth=12,
                 num_heads=12, mlp_ratio=4., qkv_bias=False, qk_scale=None, drop_rate=0., attn_drop_rate=0.,
                 drop_path_rate=0., norm_layer=nn.LayerNorm, **kwargs):
        super().__init__()
        self.num_features = self.embed_dim = embed_dim
        self.patch_size = patch_size
        self.num_heads = num_heads
        self.active_depth = active_depth

        self.patch_embed = PatchEmbed(
            img_size=img_size[0], patch_size=patch_size, in_chans=in_chans, embed_dim=embed_dim)
        num_patches = self.patch_embed.num_patches

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.pos_drop = nn.Dropout(p=drop_rate)

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]  # stochastic depth decay rule

        # Construct the initial Transformer blocks without anomaly maps for the first (depth - active_depth) layers. 
        blocks = [Block(dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, qk_scale=qk_scale,
                drop=drop_rate, attn_drop=attn_drop_rate, drop_path=dpr[i], norm_layer=norm_layer)  for i in range(depth-active_depth)]
        
        # Append Transformer blocks for the last active_depth layers to incorporate soft-focus attention.
        for i in range(depth-active_depth, depth):
            blocks.append(SoftFocusedBlock(dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, qk_scale=qk_scale,
                drop=drop_rate, attn_drop=attn_drop_rate, drop_path=dpr[i], norm_layer=norm_layer, layer_idx=i))
        
        self.blocks = nn.ModuleList(blocks)
        self.norm = norm_layer(embed_dim)

        self.amap_downscaling = nn.Sequential(
            nn.AvgPool2d(patch_size, stride=patch_size),
        )

        # Classifier head
        self.head = nn.Linear(embed_dim, num_classes) if num_classes > 0 else nn.Identity()
        trunc_normal_(self.pos_embed, std=.02)
        trunc_normal_(self.cls_token, std=.02)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def interpolate_pos_encoding(self, x, w, h):
        npatch = x.shape[1] - 1
        N = self.pos_embed.shape[1] - 1
        if npatch == N and w == h:
            return self.pos_embed
        class_pos_embed = self.pos_embed[:, 0]
        patch_pos_embed = self.pos_embed[:, 1:]
        dim = x.shape[-1]
        w0 = w // self.patch_embed.patch_size
        h0 = h // self.patch_embed.patch_size
        # we add a small number to avoid floating point error in the interpolation
        # see discussion at https://github.com/facebookresearch/dino/issues/8
        w0, h0 = w0 + 0.1, h0 + 0.1
        patch_pos_embed = nn.functional.interpolate(
            patch_pos_embed.reshape(1, int(math.sqrt(N)), int(math.sqrt(N)), dim).permute(0, 3, 1, 2),
            scale_factor=(w0 / math.sqrt(N), h0 / math.sqrt(N)),
            mode='bicubic',
        )
        assert int(w0) == patch_pos_embed.shape[-2] and int(h0) == patch_pos_embed.shape[-1]
        patch_pos_embed = patch_pos_embed.permute(0, 2, 3, 1).view(1, -1, dim)
        return torch.cat((class_pos_embed.unsqueeze(0), patch_pos_embed), dim=1)

    def prepare_tokens(self, x):
        B, nc, w, h = x.shape
        x = self.patch_embed(x)  # patch linear embedding

        # add the [CLS] token to the embed patch tokens
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)

        # add positional encoding to each token
        x = x + self.interpolate_pos_encoding(x, w, h)

        return self.pos_drop(x)
    
    def prepare_amap(self, anomaly_map):
        '''
            Align the anomaly map with the patch tokens
        '''
        amap_embedding = self.amap_downscaling(anomaly_map)
        B, nc, w, h = amap_embedding.shape
        amap_embedding = amap_embedding.view(B, -1, 1)
        cls_token_amap = torch.ones(B,1,1).cuda() 
        amap_patch = torch.cat((cls_token_amap, amap_embedding), dim=1) # [B, 1+H*W, 1]
        amap_patch = amap_patch.unsqueeze(1).repeat(1, self.num_heads, 1, 1).squeeze()
        if B == 1:
            amap_patch = amap_patch.unsqueeze(0)
        return amap_patch

    def forward(self, x, anomaly_map):
        x = self.prepare_tokens(x)
        amap_patch = self.prepare_amap(anomaly_map)
        acls_loss_all = 0.0
        for i, blk in enumerate(self.blocks):
            if i < len(self.blocks) - self.active_depth:
                # vanilla transformer blocks
                x = blk(x)
            else:
                # transformer blocks with soft-focused attention
                x, acls_loss = blk(x, amap_patch)
                acls_loss_all += acls_loss
        x = self.norm(x)
        # token fusion
        acls_num = 8
        feat_patch = x[:, 1+acls_num:, :]
        amap_ac = amap_patch[:, 0:1, 1:].permute(0, 2, 1) * 50
        feat_patch = torch.sum(feat_patch * amap_ac.softmax(dim=1), dim=1)
        feat_patch = F.normalize(feat_patch, p=2, dim=-1)
        feat_cls = x[:, 0]
        feat_acls = x[:, 1:1+acls_num].mean(1)
        feat_ano = (F.normalize((feat_acls + feat_cls) / 2, p=2, dim=-1) + feat_patch) / 2
        return feat_ano, acls_loss_all


def _no_grad_trunc_normal_(tensor, mean, std, a, b):
    # Cut & paste from PyTorch official master until it's in a few official releases - RW
    # Method based on https://people.sc.fsu.edu/~jburkardt/presentations/truncated_normal.pdf
    def norm_cdf(x):
        # Computes standard normal cumulative distribution function
        return (1. + math.erf(x / math.sqrt(2.))) / 2.

    if (mean < a - 2 * std) or (mean > b + 2 * std):
        warnings.warn("mean is more than 2 std from [a, b] in nn.init.trunc_normal_. "
                      "The distribution of values may be incorrect.",
                      stacklevel=2)

    with torch.no_grad():
        # Values are generated by using a truncated uniform distribution and
        # then using the inverse CDF for the normal distribution.
        # Get upper and lower cdf values
        l = norm_cdf((a - mean) / std)
        u = norm_cdf((b - mean) / std)

        # Uniformly fill tensor with values from [l, u], then translate to
        # [2l-1, 2u-1].
        tensor.uniform_(2 * l - 1, 2 * u - 1)

        # Use inverse cdf transform for normal distribution to get truncated
        # standard normal
        tensor.erfinv_()

        # Transform to proper mean, std
        tensor.mul_(std * math.sqrt(2.))
        tensor.add_(mean)

        # Clamp to ensure it's in the proper range
        tensor.clamp_(min=a, max=b)
        return tensor


def trunc_normal_(tensor, mean=0., std=1., a=-2., b=2.):
    # type: (Tensor, float, float, float, float) -> Tensor
    return _no_grad_trunc_normal_(tensor, mean, std, a, b)

