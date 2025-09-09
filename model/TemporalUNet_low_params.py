import torch
from torch import nn
from torch.nn import functional as F


def normalize_per_channel_masked(x, mask=None, eps=1e-8):
    """
    normalization in axis=1 (mask=True)
    x: (T, W, N_R, N_C)
    mask: (T, W, N_R, N_C)
    """
    if mask is None:
        mask = (x != 0)

    # 只在有效值上计算均值与方差
    sum_val = (x * mask).sum(dim=(0, 2, 3), keepdim=True)
    count_val = mask.sum(dim=(0, 2, 3), keepdim=True).clamp(min=1)
    mean = sum_val / count_val

    var_val = (((x - mean) * mask) ** 2).sum(dim=(0, 2, 3), keepdim=True) / count_val
    std = torch.sqrt(var_val)

    x_norm = torch.where(mask, (x - mean) / (std + eps), torch.zeros_like(x))
    return x_norm, mean, std


# ---- Conv ----
class DoubleConv(nn.Module):
    """ double conv: Conv -> BN -> ReLU -> Conv -> BN -> ReLU """
    def __init__(self, in_channels, out_channels, mid_channels=None, padding=True):
        super().__init__()
        if not mid_channels:
            mid_channels = out_channels
        pad = 1 if padding else 0  # use padding or not
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=pad),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=pad),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)

# ---- Down Sample ----
class Down(nn.Module):
    """ Down Sample (MaxPool) + Double Conv """
    def __init__(self, in_channels, out_channels, padding=True):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels, padding=padding)
        )

    def forward(self, x):
        return self.maxpool_conv(x)


# ---- Up Sample ----
class Up(nn.Module):
    """ Up Sample (Upsample) + Double Conv """
    def __init__(self, in_channels, out_channels, bilinear=True, padding=True):
        super().__init__()
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            self.conv = DoubleConv(in_channels, out_channels, in_channels // 2, padding=padding)
        else:
            self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_channels, out_channels, padding=padding)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        # 调整尺寸确保可以拼接
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]
        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


# ---- Output Conv ----
class OutConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        return self.conv(x)


# -----------------------------------------
#                  UNetCell
# -----------------------------------------
class UNetCell(nn.Module):
    def __init__(self, n_channels=8, n_output=1, bilinear=True, padding=True):
        super().__init__()
        self.inc = DoubleConv(in_channels=n_channels, out_channels=32, padding=padding)
        self.down1 = Down(32, 64, padding=padding)
        self.down2 = Down(64, 128, padding=padding)
        self.down3 = Down(128, 256, padding=padding)
        factor = 2 if bilinear else 1  # TransConv or Upsample
        self.down4 = Down(256, 512 // factor, padding=padding)
        self.up1 = Up(512, 256 // factor, bilinear, padding=padding)
        self.up2 = Up(256, 128 // factor, bilinear, padding=padding)
        self.up3 = Up(128, 64 // factor, bilinear, padding=padding)
        self.up4 = Up(64, 32, bilinear, padding=padding)
        self.outc = OutConv(32, n_output)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        h = self.up1(x5, x4)
        h = self.up2(h, x3)
        h = self.up3(h, x2)
        h = self.up4(h, x1)
        o = self.outc(h)
        return o


# ----------- ConvGRU（2D） time cell ------------
class ConvGRUCell(nn.Module):
    def __init__(self, in_ch, hidden_ch, kernel_size=3):
        super().__init__()
        padding = kernel_size // 2
        self.hidden_ch = hidden_ch

        self.conv_zr = nn.Conv2d(in_ch + hidden_ch, 2 * hidden_ch, kernel_size, padding=padding)
        self.conv_h  = nn.Conv2d(in_ch + hidden_ch, hidden_ch,    kernel_size, padding=padding)

    def forward(self, x, h_prev=None):
        B, _, H, W = x.shape
        if h_prev is None:
            h_prev = x.new_zeros(B, self.hidden_ch, H, W)
        cat = torch.cat([x, h_prev], dim=1)  # [B, 2*hid, H, W]
        zr = self.conv_zr(cat)
        z, r = torch.chunk(torch.sigmoid(zr), chunks=2, dim=1)
        h_tilde = torch.tanh(self.conv_h(torch.cat([x, r * h_prev], dim=1)))
        h = (1 - z) * h_prev + z * h_tilde
        return h

# -----------------------------------------
#                TemporalUNet
# -----------------------------------------
class TemporalUNet_low_params(nn.Module):
    def __init__(self, n_channels=8, hid_channels=16, out_channels=1, bilinear=True, padding=True, norm=False):
        super().__init__()
        self.norm = norm
        self.out_channels = out_channels
        self.out_channels = out_channels
        
        self.uNetCell = UNetCell(n_channels=n_channels, n_output=hid_channels, bilinear=bilinear, padding=padding)
        self.convGRUCell = ConvGRUCell(in_ch=hid_channels, hidden_ch=hid_channels)
        
        self.conv = nn.Conv2d(in_channels=hid_channels, out_channels=out_channels, kernel_size=3, padding=1)

    def forward(self, xs):
        if self.norm is True:
            xs = normalize_per_channel_masked(xs)
        xs = self.uNetCell(xs)  # [T, W, N_R, N_C]

        T, _, N_R, N_C = xs.shape
        W = self.out_channels
        
        h = None  # None or [1, W, N_R, N_C]
        
        h_l = torch.zeros((T - 1, W, N_R, N_C))  # [T - 1, W, N_R, N_C]
        for i in range(xs.shape[0]):
            x = xs[[i], :, :, :]  # [1, W, N_R, N_C]
            h = self.convGRUCell(x, h)  # [1, W, N_R, N_C]
            if i != 0:
                h_l[i - 1] = self.conv(h)[0]  # [W, N_R, N_C]
        return h_l
