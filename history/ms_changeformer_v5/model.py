# [v5: skip-connection decoder, lesion-wise metrics, per-patient 3D Dice (NB07)]
# model.py: network definitions (ChangeFormerV6 encoder, difference modules, decoder, deep-supervision heads).
"""ChangeFormerV6 (Bandara & Patel 2022; github.com/wgcban/ChangeFormer), the model used in the paper.
Hyper-parameters and module structure mirror the official code. Trained from scratch (no external weights).

Encoder : 4-stage hierarchical transformer, shared weights (Siamese), 7x7 overlapping patch embeddings
          (stride 4/2/2/2, as in the official code), dims 64/128/320/512,
          heads 1/2/4/8, depths 3/3/4/3, sequence-reduction ratios 8/4/2/1, Mix-FFN (MLP + 3x3 DWConv)
Diff    : 4 difference modules  Conv3x3-ReLU-BN-Conv3x3-ReLU
Decoder : per-level MLP -> diff -> fuse (1x1 conv + BN) -> 2x (ConvTranspose + residual) -> classifier
Outputs : [p_c4, p_c3, p_c2, p_c1, final] (multi-scale deep supervision, as in the official code)
"""
from functools import partial
import torch
import torch.nn as nn
import torch.nn.functional as F

LN = partial(nn.LayerNorm, eps=1e-6)


# ----------------------------------------------------------------------------- encoder
class DropPath(nn.Module):
    def __init__(self, p=0.0):
        super().__init__(); self.p = p

    def forward(self, x):
        if self.p == 0.0 or not self.training:
            return x
        keep = 1 - self.p
        mask = x.new_empty(x.shape[0], *([1] * (x.ndim - 1))).bernoulli_(keep)
        return x * mask / keep


class OverlapPatchEmbed(nn.Module):  # "Downsampling" block in Fig. 2
    def __init__(self, patch_size, stride, in_chans, embed_dim):
        super().__init__()
        self.proj = nn.Conv2d(in_chans, embed_dim, patch_size, stride, patch_size // 2)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x):
        x = self.proj(x); H, W = x.shape[2:]
        return self.norm(x.flatten(2).transpose(1, 2)), H, W


class Attention(nn.Module):  # Eq. (1) with Sequence Reduction ratio R
    def __init__(self, dim, num_heads, qkv_bias=True, attn_drop=0.0, proj_drop=0.0, sr_ratio=1):
        super().__init__()
        self.num_heads = num_heads
        self.q = nn.Linear(dim, dim, bias=qkv_bias)
        self.kv = nn.Linear(dim, 2 * dim, bias=qkv_bias)
        self.attn_drop = attn_drop
        self.proj, self.proj_drop = nn.Linear(dim, dim), nn.Dropout(proj_drop)
        self.sr_ratio = sr_ratio
        if sr_ratio > 1:
            self.sr = nn.Conv2d(dim, dim, sr_ratio, sr_ratio)
            self.norm = nn.LayerNorm(dim)

    def forward(self, x, H, W):
        B, N, C = x.shape
        h = self.num_heads
        q = self.q(x).reshape(B, N, h, C // h).transpose(1, 2)
        if self.sr_ratio > 1:
            x = self.sr(x.transpose(1, 2).reshape(B, C, H, W)).flatten(2).transpose(1, 2)
            x = self.norm(x)
        k, v = self.kv(x).reshape(B, -1, 2, h, C // h).permute(2, 0, 3, 1, 4)
        x = F.scaled_dot_product_attention(q, k, v, dropout_p=self.attn_drop if self.training else 0.0)
        return self.proj_drop(self.proj(x.transpose(1, 2).reshape(B, N, C)))


class DWConv(nn.Module):
    def __init__(self, dim):
        super().__init__(); self.dwconv = nn.Conv2d(dim, dim, 3, 1, 1, groups=dim)

    def forward(self, x, H, W):
        B, N, C = x.shape
        return self.dwconv(x.transpose(1, 2).reshape(B, C, H, W)).flatten(2).transpose(1, 2)


class Mlp(nn.Module):  # Mix-FFN: 2 MLP layers + 3x3 depth-wise conv (positional encoding)
    def __init__(self, dim, hidden, drop=0.0):
        super().__init__()
        self.fc1, self.dwconv, self.act = nn.Linear(dim, hidden), DWConv(hidden), nn.GELU()
        self.fc2, self.drop = nn.Linear(hidden, dim), nn.Dropout(drop)

    def forward(self, x, H, W):
        x = self.drop(self.act(self.dwconv(self.fc1(x), H, W)))
        return self.drop(self.fc2(x))


class Block(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio, drop, attn_drop, drop_path, sr_ratio):
        super().__init__()
        self.norm1 = LN(dim)
        self.attn = Attention(dim, num_heads, True, attn_drop, drop, sr_ratio)
        self.drop_path = DropPath(drop_path)
        self.norm2 = LN(dim)
        self.mlp = Mlp(dim, dim * mlp_ratio, drop)

    def forward(self, x, H, W):
        x = x + self.drop_path(self.attn(self.norm1(x), H, W))
        return x + self.drop_path(self.mlp(self.norm2(x), H, W))


class EncoderTransformer_v3(nn.Module):
    def __init__(self, in_chans=3, embed_dims=(64, 128, 320, 512), num_heads=(1, 2, 4, 8),
                 mlp_ratios=(4, 4, 4, 4), drop_rate=0.1, attn_drop_rate=0.1, drop_path_rate=0.1,
                 depths=(3, 3, 4, 3), sr_ratios=(8, 4, 2, 1)):
        super().__init__()
        dpr = torch.linspace(0, drop_path_rate, sum(depths)).tolist()
        cur = 0
        for i in range(4):
            # official ChangeFormerV6 passes patch_size=7 to EncoderTransformer_v3, so stages 2-4 also use 7x7
            # (stride 2, padding 3) patch embeddings -> 41.0M params, matching the 41.03M reported for ChangeFormerV6
            setattr(self, f"patch_embed{i + 1}", OverlapPatchEmbed(
                7, 4 if i == 0 else 2, in_chans if i == 0 else embed_dims[i - 1], embed_dims[i]))
            setattr(self, f"block{i + 1}", nn.ModuleList([
                Block(embed_dims[i], num_heads[i], mlp_ratios[i], drop_rate, attn_drop_rate, dpr[cur + j], sr_ratios[i])
                for j in range(depths[i])]))
            setattr(self, f"norm{i + 1}", LN(embed_dims[i]))
            cur += depths[i]

    def forward(self, x):  # -> [H/4, H/8, H/16, H/32]
        B, outs = x.shape[0], []
        for i in range(1, 5):
            x, H, W = getattr(self, f"patch_embed{i}")(x)
            for blk in getattr(self, f"block{i}"):
                x = blk(x, H, W)
            x = getattr(self, f"norm{i}")(x).reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()
            outs.append(x)
        return outs


# ----------------------------------------------------------------------------- decoder
class MLP(nn.Module):  # per-pixel linear embedding
    def __init__(self, input_dim, embed_dim):
        super().__init__(); self.proj = nn.Linear(input_dim, embed_dim)

    def forward(self, x):
        n, _, h, w = x.shape
        return self.proj(x.flatten(2).transpose(1, 2)).permute(0, 2, 1).reshape(n, -1, h, w)


def conv_diff(in_ch, out_ch):  # Feature Difference Module
    return nn.Sequential(nn.Conv2d(in_ch, out_ch, 3, padding=1), nn.ReLU(), nn.BatchNorm2d(out_ch),
                         nn.Conv2d(out_ch, out_ch, 3, padding=1), nn.ReLU())


def make_prediction(in_ch, out_ch):  # intermediate (deep-supervision) heads
    return nn.Sequential(nn.Conv2d(in_ch, out_ch, 3, padding=1), nn.ReLU(), nn.BatchNorm2d(out_ch),
                         nn.Conv2d(out_ch, out_ch, 3, padding=1))


class ConvLayer(nn.Module):
    def __init__(self, i, o, k, stride, padding):
        super().__init__(); self.conv2d = nn.Conv2d(i, o, k, stride, padding)

    def forward(self, x):
        return self.conv2d(x)


class UpsampleConvLayer(nn.Module):  # 2D transposed convolution, x2
    def __init__(self, i, o, k, stride):
        super().__init__(); self.conv2d = nn.ConvTranspose2d(i, o, k, stride=stride, padding=1)

    def forward(self, x):
        return self.conv2d(x)


class ResidualBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv1, self.conv2, self.relu = ConvLayer(c, c, 3, 1, 1), ConvLayer(c, c, 3, 1, 1), nn.ReLU()

    def forward(self, x):
        return self.conv2(self.relu(self.conv1(x))) * 0.1 + x


class DecoderTransformer_v3(nn.Module):
    def __init__(self, in_channels=(64, 128, 320, 512), embedding_dim=256, output_nc=2):
        super().__init__()
        e = embedding_dim
        for i, c in enumerate(in_channels, 1):
            setattr(self, f"linear_c{i}", MLP(c, e))
            setattr(self, f"diff_c{i}", conv_diff(2 * e, e))
            setattr(self, f"make_pred_c{i}", make_prediction(e, output_nc))
        self.linear_fuse = nn.Sequential(nn.Conv2d(4 * e, e, 1), nn.BatchNorm2d(e))
        self.convd2x, self.dense_2x = UpsampleConvLayer(e, e, 4, 2), nn.Sequential(ResidualBlock(e))
        self.convd1x, self.dense_1x = UpsampleConvLayer(e, e, 4, 2), nn.Sequential(ResidualBlock(e))
        self.change_probability = ConvLayer(e, output_nc, 3, 1, 1)

    def forward(self, x1, x2):
        size = x1[0].shape[2:]
        up = lambda t: F.interpolate(t, size=size, mode="bilinear", align_corners=False)
        outputs, ups, prev = [], [], None
        for i in (4, 3, 2, 1):  # MLP -> concat -> difference module (+ upsampled deeper diff)
            lin = getattr(self, f"linear_c{i}")
            d = getattr(self, f"diff_c{i}")(torch.cat((lin(x1[i - 1]), lin(x2[i - 1])), 1))
            if prev is not None:
                d = d + F.interpolate(prev, scale_factor=2, mode="bilinear")
            outputs.append(getattr(self, f"make_pred_c{i}")(d))
            ups.append(d if i == 1 else up(d))
            prev = d
        x = self.linear_fuse(torch.cat(ups, 1))          # H/4  (order c4, c3, c2, c1)
        x = self.dense_2x(self.convd2x(x))               # H/2
        x = self.dense_1x(self.convd1x(x))               # H
        outputs.append(self.change_probability(x))       # Stable / New
        return outputs


class ChangeFormerV6(nn.Module):
    def __init__(self, input_nc=3, output_nc=2, embed_dim=256):
        super().__init__()
        self.Tenc_x2 = EncoderTransformer_v3(in_chans=input_nc)
        self.TDec_x2 = DecoderTransformer_v3(embedding_dim=embed_dim, output_nc=output_nc)
        self.apply(_init_normal)

    def forward(self, x1, x2):
        return self.TDec_x2(self.Tenc_x2(x1), self.Tenc_x2(x2))  # same encoder -> Siamese


# ----------------------------------------------------------------------------- v5: skip-connection decoder
# OUR MODIFICATION (not in the paper / official code). ChangeFormer's first encoder stage already works at H/4, so the
# decoder predicts at H/4 and only upsamples; lesions a few pixels wide can vanish. ChangeFormerV6Skip keeps the whole
# ChangeFormerV6 (same encoder, same 4 difference modules, same deep-supervision heads) and adds a small Siamese CNN
# stem that sees the slice at full and half resolution. Its features are differenced (same conv_diff module) and fed to
# the two upsampling steps of the decoder as U-Net-style skip connections.
def conv_bn_relu(i, o, stride=1):
    return nn.Sequential(nn.Conv2d(i, o, 3, stride, 1), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class StemCNN(nn.Module):  # shared between the two time points (Siamese)
    def __init__(self, in_ch=3, c_full=32, c_half=64):
        super().__init__()
        # (named *_res: 'half' would clash with nn.Module.half())
        self.full_res = nn.Sequential(conv_bn_relu(in_ch, c_full), conv_bn_relu(c_full, c_full))            # H
        self.half_res = nn.Sequential(conv_bn_relu(c_full, c_half, stride=2), conv_bn_relu(c_half, c_half))  # H/2

    def forward(self, x):
        f = self.full_res(x)
        return f, self.half_res(f)


class DecoderSkip(DecoderTransformer_v3):
    """Same as DecoderTransformer_v3 up to the fused H/4 map; each x2 upsampling step then concatenates the
    difference of the stem features at that resolution (skip connection) before its residual block."""
    def __init__(self, in_channels=(64, 128, 320, 512), embedding_dim=256, output_nc=2, c_full=32, c_half=64):
        super().__init__(in_channels, embedding_dim, output_nc)
        e = embedding_dim
        self.diff_half, self.diff_full = conv_diff(2 * c_half, c_half), conv_diff(2 * c_full, c_full)
        self.fuse_half, self.fuse_full = conv_bn_relu(e + c_half, e), conv_bn_relu(e + c_full, e)

    def forward(self, x1, x2, s1, s2):
        size = x1[0].shape[2:]
        up = lambda t: F.interpolate(t, size=size, mode="bilinear", align_corners=False)
        outputs, ups, prev = [], [], None
        for i in (4, 3, 2, 1):
            lin = getattr(self, f"linear_c{i}")
            d = getattr(self, f"diff_c{i}")(torch.cat((lin(x1[i - 1]), lin(x2[i - 1])), 1))
            if prev is not None:
                d = d + F.interpolate(prev, scale_factor=2, mode="bilinear")
            outputs.append(getattr(self, f"make_pred_c{i}")(d))
            ups.append(d if i == 1 else up(d))
            prev = d
        x = self.linear_fuse(torch.cat(ups, 1))                                        # H/4
        x = self.convd2x(x)                                                            # H/2
        x = self.dense_2x(self.fuse_half(torch.cat((x, self.diff_half(torch.cat((s1[1], s2[1]), 1))), 1)))
        x = self.convd1x(x)                                                            # H
        x = self.dense_1x(self.fuse_full(torch.cat((x, self.diff_full(torch.cat((s1[0], s2[0]), 1))), 1)))
        outputs.append(self.change_probability(x))
        return outputs


class ChangeFormerV6Skip(nn.Module):
    def __init__(self, input_nc=3, output_nc=2, embed_dim=256):
        super().__init__()
        self.Tenc_x2 = EncoderTransformer_v3(in_chans=input_nc)
        self.stem = StemCNN(input_nc)
        self.TDec_x2 = DecoderSkip(embedding_dim=embed_dim, output_nc=output_nc)
        self.apply(_init_normal)

    def forward(self, x1, x2):
        return self.TDec_x2(self.Tenc_x2(x1), self.Tenc_x2(x2), self.stem(x1), self.stem(x2))


ARCHS = {"changeformer": ChangeFormerV6, "changeformer_skip": ChangeFormerV6Skip}


def _init_normal(m):  # official init_net(init_type='normal', gain=0.02)
    cn = m.__class__.__name__
    if hasattr(m, "weight") and m.weight is not None and ("Conv" in cn or "Linear" in cn):
        nn.init.normal_(m.weight, 0.0, 0.02)
        if getattr(m, "bias", None) is not None:
            nn.init.zeros_(m.bias)
    elif "BatchNorm2d" in cn:
        nn.init.normal_(m.weight, 1.0, 0.02); nn.init.zeros_(m.bias)


if __name__ == "__main__":
    x = torch.randn(2, 3, 256, 256)
    for name, cls in ARCHS.items():
        m = cls()
        print(name, [tuple(o.shape) for o in m(x, x)], f"{sum(p.numel() for p in m.parameters()) / 1e6:.2f}M params")
