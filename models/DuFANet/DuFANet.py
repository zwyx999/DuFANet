import torch
import torch.nn as nn
from einops import rearrange
import torch.nn.functional as F

class Residual(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x, **kwargs):
        return self.fn(x, **kwargs) + x


class PreNorm(nn.Module):
    def __init__(self, dim, fn):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fn = fn

    def forward(self, x, **kwargs):
        return self.fn(self.norm(x), **kwargs)


class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, dropout=0.):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.net(x)


class Attention(nn.Module):
    def __init__(self, dim, heads, dim_head, dropout):
        super().__init__()
        inner_dim = dim_head * heads
        self.heads = heads
        self.scale = dim_head ** -0.5

        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)
        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout)
        )

    def forward(self, x, mask=None):
        # x:[b,n,dim]
        _, _, _, h = *x.shape, self.heads

        # get qkv tuple:([b,n,head_num*head_dim],[...],[...])
        # head_num*head_dim = dim
        qkv = self.to_qkv(x).chunk(3, dim=-1)  # split to_qkv(x) from [b, n, inner_dim*3] to [b, n, inner_dim]*3 tuple
        # split q,k,v from [b,n,head_num*head_dim] -> [b,head_num,n,head_dim]
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=h), qkv)

        # transpose(k) * q / sqrt(head_dim) -> [b,head_num,n,n]
        dots = torch.einsum('bhid,bhjd->bhij', q, k) * self.scale

        # softmax normalization -> attention matrix
        attn = dots.softmax(dim=-1)  # [b,head_num,n,n]
        # value * attention matrix -> output
        out = torch.einsum('bhij,bhjd->bhid', attn, v)  # [b,head_num,n,head_dim]
        # cat all output -> [b, n, head_num*head_dim]
        out = rearrange(out, 'b h n d -> b n (h d)')
        out = self.to_out(out)
        return out


class Transformer(nn.Module):
    def __init__(self, dim, depth, heads, dim_head, mlp_dim, dropout, mode):
        super().__init__()

        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(nn.ModuleList([
                Residual(PreNorm(dim, Attention(dim, heads=heads, dim_head=dim_head, dropout=dropout))),
                Residual(PreNorm(dim, FeedForward(dim, mlp_dim, dropout=dropout)))
            ]))

        self.mode = mode

    def forward(self, x, mask=None):
        if self.mode == 'MViT':
            for attn, ff in self.layers:
                x = attn(x, mask=mask)
                x = ff(x)
        return x


def get_activation(act=None, inpace: bool = True):
    '''get activation'''
    if act is None:
        return nn.Identity()

    if isinstance(act, nn.Module):
        return act

    act = act.lower()
    if act == 'silu':
        m = nn.SiLU()
    elif act == 'relu':
        m = nn.ReLU()
    elif act == 'leaky_relu':
        m = nn.LeakyReLU()
    elif act == 'prelu':
        m = nn.PReLU()
    elif act == 'rrelu':
        m = nn.RReLU()
    elif act == 'gelu':
        m = nn.GELU()
    elif act == 'identity':
        m = nn.Identity()
    else:
        raise RuntimeError(f"Unsupported activation: {act}")

    if hasattr(m, 'inplace'):
        m.inplace = inpace

    return m


class ConvNormLayer(nn.Module):
    def __init__(self, ch_in, ch_out, kernel_size, stride, padding=None, bias=False, act=None):
        super().__init__()
        self.conv = nn.Conv2d(
            ch_in,
            ch_out,
            kernel_size,
            stride,
            padding=(kernel_size - 1) // 2 if padding is None else padding,
            bias=bias)
        self.norm = nn.BatchNorm2d(ch_out)
        self.act = nn.Identity() if act is None else get_activation(act)

    def forward(self, x):
        return self.act(self.norm(self.conv(x)))


class RepVggBlock(nn.Module):
    def __init__(self, ch_in, ch_out, act='relu'):
        super().__init__()
        self.ch_in = ch_in
        self.ch_out = ch_out
        self.conv1 = ConvNormLayer(ch_in, ch_out, 3, 1, padding=1, act=None)
        self.conv2 = ConvNormLayer(ch_in, ch_out, 1, 1, padding=0, act=None)
        self.act = nn.Identity() if act is None else get_activation(act)

    def forward(self, x):
        if hasattr(self, 'conv'):
            y = self.conv(x)
        else:
            y = self.conv1(x) + self.conv2(x)

        return self.act(y)

    def convert_to_deploy(self):
        if not hasattr(self, 'conv'):
            self.conv = nn.Conv2d(self.ch_in, self.ch_out, 3, 1, padding=1)

        kernel, bias = self.get_equivalent_kernel_bias()
        self.conv.weight.data = kernel
        self.conv.bias.data = bias
        # self.__delattr__('conv1')
        # self.__delattr__('conv2')

    def get_equivalent_kernel_bias(self):
        kernel3x3, bias3x3 = self._fuse_bn_tensor(self.conv1)
        kernel1x1, bias1x1 = self._fuse_bn_tensor(self.conv2)

        return kernel3x3 + self._pad_1x1_to_3x3_tensor(kernel1x1), bias3x3 + bias1x1

    def _pad_1x1_to_3x3_tensor(self, kernel1x1):
        if kernel1x1 is None:
            return 0
        else:
            return F.pad(kernel1x1, [1, 1, 1, 1])

    def _fuse_bn_tensor(self, branch: ConvNormLayer):
        if branch is None:
            return 0, 0
        kernel = branch.conv.weight
        running_mean = branch.norm.running_mean
        running_var = branch.norm.running_var
        gamma = branch.norm.weight
        beta = branch.norm.bias
        eps = branch.norm.eps
        std = (running_var + eps).sqrt()
        t = (gamma / std).reshape(-1, 1, 1, 1)
        return kernel * t, beta - running_mean * gamma / std


class FreqAttnBlock(nn.Module):
    def __init__(self,
                 in_channels,
                 out_channels,
                 num_blocks=3,
                 expansion=1.0,
                 act="silu",
                 attn_type='channel',
                 keep_ratio=0.25):
        super().__init__()
        hidden_channels = int(out_channels * expansion)

        # 基础卷积
        self.conv1 = ConvNormLayer(in_channels, hidden_channels, 1, 1, act=act)
        self.conv2 = ConvNormLayer(in_channels, hidden_channels, 1, 1, act=act)
        self.bottlenecks = nn.Sequential(*[
            RepVggBlock(hidden_channels, hidden_channels, act=act) for _ in range(num_blocks)
        ])
        self.conv3 = ConvNormLayer(hidden_channels, out_channels, 1, 1, act=act) \
                     if hidden_channels != out_channels else nn.Identity()

        # 注意力类型
        self.attn_type = attn_type
        if attn_type == 'channel':
            self.attn = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(out_channels, max(out_channels // 4, 1), 1, bias=False),
                nn.ReLU(),
                nn.Conv2d(max(out_channels // 4, 1), out_channels, 1, bias=False),
                nn.Sigmoid()
            )
        elif attn_type == 'spatial':
            self.attn = nn.Sequential(
                nn.Conv2d(out_channels, 1, kernel_size=7, padding=3, bias=False),
                nn.Sigmoid()
            )
        else:
            self.attn = nn.Identity()


        self.keep_ratio = keep_ratio


        self.spatial_freq_weight = None

        self.freq_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),  # [B, C, 1, 1]
            nn.Conv2d(out_channels, out_channels // 4 if out_channels >= 4 else 1, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(out_channels // 4 if out_channels >= 4 else 1, out_channels, 1, bias=True),
            nn.Sigmoid()
        )

        self.spec_freq_weight = nn.Parameter(torch.ones(1, out_channels, 1, 1))
        self.spatial_freq_weight = nn.Parameter(torch.ones(1, out_channels, 1, 1))
    def forward(self, x):

        x1 = self.conv1(x)
        x2 = self.conv2(x)
        x2 = x2 + x1
        x3 = self.bottlenecks(x1)
        x = self.conv3(x3 + x2)  # [B, C, H, W]

        B, C, H, W = x.shape

        with torch.amp.autocast("cuda", enabled=False):
            x_spec = x.permute(0, 2, 3, 1)  # [B,H,W,C]
            x_fft_spec = torch.fft.fft(x_spec, dim=-1, norm='ortho')  # complex [B,H,W,C]

            keep_c = max(1, int(C * self.keep_ratio))

            mask_spec = torch.zeros_like(x_fft_spec)
            mask_spec[..., :keep_c] = 1.0

            spec_weight = self.spec_freq_weight.view(1, 1, 1, C)  # [1,1,1,C]
            x_fft_low = x_fft_spec * mask_spec * spec_weight
            x_fft_high = x_fft_spec * (1 - mask_spec)
            x_spec_low = torch.fft.ifft(x_fft_low, dim=-1, norm='ortho').real  # [B,H,W,C]
            x_spec_high = torch.fft.ifft(x_fft_high, dim=-1, norm='ortho').real
            # 回到 [B,C,H,W]
            x_spec_low = x_spec_low.permute(0, 3, 1, 2)
            x_spec_high = x_spec_high.permute(0, 3, 1, 2)


        with torch.amp.autocast("cuda", enabled=False):
            x_fft_spat = torch.fft.rfftn(x, dim=(-2, -1), norm='ortho')  # complex [B,C,H, W//2+1]

            keep_h, keep_w = max(1, int(H * self.keep_ratio)), max(1, int((W // 2 + 1) * self.keep_ratio))
            mask_spat = torch.zeros_like(x_fft_spat)
            mask_spat[..., :keep_h, :keep_w] = 1.0
            spat_weight = F.interpolate(self.spatial_freq_weight, size=(H, W // 2 + 1), mode='nearest') \
                .view(1, C, H, W // 2 + 1)
            x_fft_spat_low = x_fft_spat * mask_spat * spat_weight
            x_fft_spat_high = x_fft_spat * (1 - mask_spat)
            x_spat_low = torch.fft.irfftn(x_fft_spat_low, s=(H, W), dim=(-2, -1), norm='ortho').real
            x_spat_high = torch.fft.irfftn(x_fft_spat_high, s=(H, W), dim=(-2, -1), norm='ortho').real


        gate_out = self.freq_gate(x)  # [B, C, 1, 1],


        spec_mix = gate_out * x_spec_low + (1.0 - gate_out) * x_spec_high
        spat_mix = gate_out * x_spat_low + (1.0 - gate_out) * x_spat_high


        x = x + spec_mix + spat_mix


        if self.attn_type in ['channel', 'spatial']:
            attn_map = self.attn(x)
            x = x * attn_map

        return x



class DWConvCrossBlock(nn.Module):
    def __init__(self, in_channels, out_channels, expansion=6, heads=2):         #####调参原本 heads=4#########
        super().__init__()
        self.heads = heads


        hidden_dim = in_channels * expansion
        if hidden_dim % heads != 0:
            hidden_dim = ((hidden_dim + heads - 1) // heads) * heads

        self.hidden_dim = hidden_dim
        self.out_channels = out_channels


        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, 1, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.GELU()
        )

        self.conv2 = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.GELU()
        )

        self.conv3 = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.GELU()
        )

        self.conv4 = nn.Sequential(
            nn.Conv2d(hidden_dim, out_channels * 4, 1, bias=False),
            nn.BatchNorm2d(out_channels * 4)
        )


        self.cross_attn = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=heads, batch_first=True)

        self.attn_align = nn.Conv2d(hidden_dim, out_channels * 4, 1, bias=False)

    def forward(self, x):
        B, C, H, W = x.shape

        x1 = self.conv1(x)
        x2 = self.conv2(x1)  # K,V
        x3 = self.conv3(x2)  # Q
        x4 = self.conv4(x3)  #

        # --- Cross-Attention ---
        q = rearrange(x3, 'b c h w -> b (h w) c')
        k = rearrange(x2, 'b c h w -> b (h w) c')
        v = k

        attn_out, _ = self.cross_attn(q, k, v)
        attn_out = rearrange(attn_out, 'b (h w) c -> b c h w', h=H, w=W)

        attn_out = self.attn_align(attn_out)


        out = x4 + attn_out
        return out


class DuFuseAttention(nn.Module):
    def __init__(self, n_channels_extract=64):
        super().__init__()
        # --------- 通道注意力 cAttn ---------
        self.avg_pool_ch1 = nn.AdaptiveAvgPool2d(1)
        self.avg_pool_ch2 = nn.AdaptiveAvgPool2d(1)
        self.fc_comb_conv = nn.Conv2d(n_channels_extract * 2, n_channels_extract, 1)
        self.fc_ch1_conv = nn.Conv2d(n_channels_extract, n_channels_extract, 1)
        self.fc_ch2_conv = nn.Conv2d(n_channels_extract, n_channels_extract, 1)

        # --------- 空间注意力 sAttn ---------
        self.dw_conv_ch1 = nn.Conv2d(n_channels_extract, 1, kernel_size=3, padding=1, groups=1)
        self.dw_conv_ch2 = nn.Conv2d(n_channels_extract, 1, kernel_size=3, padding=1, groups=1)
        self.conv_comb = nn.Conv2d(2, 1, 1)
        self.bn_spatial = nn.BatchNorm2d(1)

        # --------- 融合 ---------
        self.conv_fuse_ch1 = nn.Conv2d(n_channels_extract, n_channels_extract, 3, padding=1)
        self.bn_fuse_ch1 = nn.BatchNorm2d(n_channels_extract)

        self.conv_fuse_ch2 = nn.Conv2d(n_channels_extract, n_channels_extract, 3, padding=1)
        self.bn_fuse_ch2 = nn.BatchNorm2d(n_channels_extract)

        # learnable fusion weights
        self.fuse_weight_ch1 = nn.Parameter(torch.ones(3))
        self.fuse_weight_ch2 = nn.Parameter(torch.ones(3))

    def forward(self, inp_ch1, inp_ch2):

        # --------- 通道注意力 scSE ---------
        squeeze_ch1 = self.avg_pool_ch1(inp_ch1)
        squeeze_ch2 = self.avg_pool_ch2(inp_ch2)
        fc_comb = torch.cat([squeeze_ch1, squeeze_ch2], dim=1)
        fc_comb = F.silu(self.fc_comb_conv(fc_comb))
        fc_ch1 = torch.sigmoid(self.fc_ch1_conv(fc_comb))
        fc_ch2 = torch.sigmoid(self.fc_ch2_conv(fc_comb))
        inp_ch1_scSE = inp_ch1 * fc_ch1
        inp_ch2_scSE = inp_ch2 * fc_ch2

        # --------- 空间注意力 csSE ---------
        squeeze_volume_ch1 = self.dw_conv_ch1(inp_ch1)
        squeeze_volume_ch2 = self.dw_conv_ch2(inp_ch2)
        conv_comb = self.conv_comb(torch.cat([squeeze_volume_ch1, squeeze_volume_ch2], dim=1))
        conv_comb = torch.sigmoid(self.bn_spatial(conv_comb))
        inp_ch1_csSE = inp_ch1 * conv_comb
        inp_ch2_csSE = inp_ch2 * conv_comb

        # --------- 融合 (learnable weight + 残差) ---------
        w1_ch1, w2_ch1, w3_ch1 = torch.softmax(self.fuse_weight_ch1, dim=0)
        fused_ch1 = w1_ch1 * inp_ch1 + w2_ch1 * inp_ch1_scSE + w3_ch1 * inp_ch1_csSE
        fused_ch1 = self.bn_fuse_ch1(self.conv_fuse_ch1(fused_ch1)) + inp_ch1

        w1_ch2, w2_ch2, w3_ch2 = torch.softmax(self.fuse_weight_ch2, dim=0)
        fused_ch2 = w1_ch2 * inp_ch2 + w2_ch2 * inp_ch2_scSE + w3_ch2 * inp_ch2_csSE
        fused_ch2 = self.bn_fuse_ch2(self.conv_fuse_ch2(fused_ch2)) + inp_ch2

        return fused_ch1, fused_ch2


# ---------- myvit 类 ----------
class DuFANet(nn.Module):
    def __init__(self, patch_size, num_patches, num_classes, dim=64,
                 depth=6, heads=4, mlp_dim=256, pool='cls',
                 channels=1, dim_head=16, dropout=0.1, emb_dropout=0.1, mode='MViT'):
        super().__init__()

        nout = 16

        # --- HSI 和 LiDAR 特征提取 ---   identity     relu    leaky_relu     gelu      silu       prelu    rrelu
        self.FAB = FreqAttnBlock(in_channels=num_patches[0], out_channels=dim, num_blocks=3, expansion=1.0, act="silu")
        self.DCCA = DWConvCrossBlock(num_patches[1], nout)

        vit_patches_hsi = patch_size ** 2
        vit_patches_lidar = patch_size ** 2  # 假设 patch_size 相同，可以不同

        self.to_patch_embedding_hsi = nn.Linear(dim, dim)
        self.to_patch_embedding_lidar = nn.Linear(nout*4, dim)

        # --- 独立位置编码 ---
        self.pos_embedding_hsi = nn.Parameter(torch.randn(1, vit_patches_hsi, dim))
        self.pos_embedding_lidar = nn.Parameter(torch.randn(1, vit_patches_lidar, dim))

        self.dropout = nn.Dropout(emb_dropout)

        # --- Transformer ---
        self.transformer1 = Transformer(dim, depth-1, heads, dim_head, mlp_dim, dropout, mode)
        self.transformer2 = Transformer(dim, depth-1, heads, dim_head, mlp_dim, dropout, mode)

        # --- 融合 ---
        self.duse_attention = DuFuseAttention(n_channels_extract=dim)

        # --- MLP Head ---
        # MLP Head 定义
        self.mlp_head0 = nn.Linear(dim, 1)  # attention 得分
        self.mlp_head1 = nn.Sequential(
            nn.LayerNorm(dim * 2),  # 输入是 GAP+Attn 拼接后的 2D
            nn.Linear(dim * 2, num_classes)
        )

    def forward(self, x1, x2, mask=None):
        # --- Patch embedding ---
        x1 = self.FAB(x1)
        B, C1, H, W = x1.shape
        x1 = rearrange(x1, 'b c h w -> b (h w) c')
        x1 = self.to_patch_embedding_hsi(x1)

        # HSI Pos Embedding
        x1 = x1 + self.pos_embedding_hsi[:, :H*W, :]
        x1 = self.dropout(x1)

        x2 = self.DCCA(x2)
        B, C2, H, W = x2.shape
        x2 = rearrange(x2, 'b c h w -> b (h w) c')
        x2 = self.to_patch_embedding_lidar(x2)

        # LiDAR Pos Embedding 插值对齐 HSI patch 数
        pos_lidar = self.pos_embedding_lidar.permute(0, 2, 1)          # [1, dim, N2]
        pos_lidar = F.interpolate(pos_lidar, size=H*W, mode='linear', align_corners=False)
        pos_lidar = pos_lidar.permute(0, 2, 1)                        # [1, N1, dim]
        x2 = x2 + pos_lidar
        x2 = self.dropout(x2)

        # --- Transformer ---
        x1 = self.transformer1(x1)
        x2 = self.transformer2(x2)

        # --- reshape to [B, C, H, W] for DuSEAttention2D ---
        x1_ = rearrange(x1, 'b (h w) c -> b c h w', h=H, w=W)
        x2_ = rearrange(x2, 'b (h w) c -> b c h w', h=H, w=W)

        # --- DuSE Attention Fusion ---
        x1_fuse, x2_fuse = self.duse_attention(x1_, x2_)

        # --- flatten back ---
        x = rearrange(x1_fuse + x2_fuse, 'b c h w -> b (h w) c')  # 直接相加融合

        # --- MLP head (GAP + Attention Pooling 融合) ---
        # x: [B, N, D]

        # 1. Global Average Pooling
        gap = x.mean(dim=1)  # [B, D]

        # 2. Attention Pooling (learnable weights)
        attn_weights = torch.softmax(self.mlp_head0(x), dim=1)  # [B, N, 1] 或 [B, N]
        attn = torch.einsum('bn,bnd->bd', attn_weights.squeeze(-1), x)  # [B, D]

        # 3. 融合 GAP 和 Attention
        fused = torch.cat([gap, attn], dim=-1)  # [B, 2D]

        # 4. 分类器
        x = self.mlp_head1(fused)
        return x


# ---------- 测试 ----------
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_classes = 16
    hsi_channels = 30
    lidar_channels = 1
    hsi_patch_size = 11
    batch_size = 144

    model = DuFANet(
        patch_size=hsi_patch_size,
        num_patches=[hsi_channels, lidar_channels],
        num_classes=num_classes
    ).to(device)

    x1 = torch.randn(batch_size, hsi_channels, hsi_patch_size, hsi_patch_size).to(device)
    x2 = torch.randn(batch_size, lidar_channels, hsi_patch_size, hsi_patch_size).to(device)

    out = model(x1, x2)
    print("input HSI:", x1.shape)
    print("input LiDAR:", x2.shape)
    print("output logits:", out.shape)  # [144, num_classes]
