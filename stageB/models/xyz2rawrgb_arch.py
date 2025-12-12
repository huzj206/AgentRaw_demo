import torch
import torch.nn as nn
import torch.nn.functional as F


# =========================================================
# Registry: 方便按照字符串名称构建模型
# =========================================================
NETWORK_REGISTRY = {}


def register_model(name):
    """Decorator: 用于注册网络结构到 NETWORK_REGISTRY"""
    def wrapper(cls):
        NETWORK_REGISTRY[name] = cls
        return cls
    return wrapper


# =========================================================
# 1) Simple Network  —— 原始版本
# =========================================================
class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=True),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.conv(x)


@register_model("simple")
class XYZ2RawRGB_Simple(nn.Module):
    """
    最简单的版本：三层 ConvBlock + 输出卷积
    （保持不变）
    """
    def __init__(self, base_channels=32):
        super().__init__()
        self.enc1 = ConvBlock(3, base_channels)
        self.enc2 = ConvBlock(base_channels, base_channels)
        self.enc3 = ConvBlock(base_channels, base_channels)

        self.out_conv = nn.Conv2d(base_channels, 3, kernel_size=3, padding=1)

    def forward(self, x):
        x = self.enc1(x)
        x = self.enc2(x)
        x = self.enc3(x)
        y = self.out_conv(x)
        return y


# =========================================================
# 2) UNet-Lite —— 略复杂、效果更好的版本 + Level3 metadata 辅助任务
# =========================================================
class ResBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv1 = nn.Conv2d(ch, ch, kernel_size=3, padding=1, bias=True)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(ch, ch, kernel_size=3, padding=1, bias=True)

    def forward(self, x):
        identity = x
        out = self.conv1(x)
        out = self.relu(out)
        out = self.conv2(out)
        out = out + identity
        out = self.relu(out)
        return out


@register_model("unet_lite")
class XYZ2RawRGB_UNetLite(nn.Module):
    """
    U-Net Lite 结构：
        - Encoder / Decoder
        - 两次下采样
        - skip connection
        - ResBlock 加强表示能力

    支持 Level3 辅助任务（metadata 监督）：
        - use_aux_meta = False: 只做 XYZ -> RAW，forward(x) 返回 y
        - use_aux_meta = True : 同时预测 light / location，
                               forward(x) 返回 dict:
                               {
                                   "pred_raw": y,
                                   "logits_light": [B, num_light],
                                   "logits_location": [B, num_location],
                               }
    """

    def __init__(
        self,
        base_channels: int = 48,
        use_aux_meta: bool = False,
        num_light: int = 3,       # e.g. ["artificial", "mixed", "sun_sky"]
        num_location: int = 2,    # e.g. ["indoor", "outdoor"]
    ):
        super().__init__()

        ch1 = base_channels
        ch2 = base_channels * 2
        ch3 = base_channels * 4

        self.use_aux_meta = use_aux_meta
        self.num_light = num_light
        self.num_location = num_location

        # ---------------- Encoder ----------------
        self.enc1 = ConvBlock(3, ch1)
        self.res1 = ResBlock(ch1)

        self.down1 = nn.Conv2d(ch1, ch2, kernel_size=3, stride=2, padding=1)
        self.enc2 = ConvBlock(ch2, ch2)
        self.res2 = ResBlock(ch2)

        self.down2 = nn.Conv2d(ch2, ch3, kernel_size=3, stride=2, padding=1)
        self.enc3 = ConvBlock(ch3, ch3)
        self.res3 = ResBlock(ch3)

        # ---------------- Decoder ----------------
        self.up2 = nn.Conv2d(ch3, ch2, kernel_size=3, padding=1)
        self.dec2 = ConvBlock(ch2 + ch2, ch2)

        self.up1 = nn.Conv2d(ch2, ch1, kernel_size=3, padding=1)
        self.dec1 = ConvBlock(ch1 + ch1, ch1)

        # ---------------- Output ----------------
        self.out_conv = nn.Conv2d(ch1, 3, kernel_size=3, padding=1)

        # ---------------- Aux heads (Level3) ----------------
        # 在 bottleneck 特征 e3 上做全局池化 + 全连接分类
        if self.use_aux_meta:
            self.global_pool = nn.AdaptiveAvgPool2d(1)   # [B,C,H,W] -> [B,C,1,1]
            self.fc_light = nn.Linear(ch3, self.num_light)
            self.fc_location = nn.Linear(ch3, self.num_location)

    def forward(self, x):
        # ------------- Encoder -------------
        e1 = self.res1(self.enc1(x))

        x2 = self.down1(e1)
        e2 = self.res2(self.enc2(x2))

        x3 = self.down2(e2)
        e3 = self.res3(self.enc3(x3))   # bottleneck feature: [B, ch3, H/4, W/4]

        # ------------- Decoder -------------
        d2 = self.up2(e3)
        d2 = F.interpolate(d2, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = torch.cat([d2, e2], dim=1)
        d2 = self.dec2(d2)

        d1 = self.up1(d2)
        d1 = F.interpolate(d1, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = torch.cat([d1, e1], dim=1)
        d1 = self.dec1(d1)

        y = self.out_conv(d1)  # [B, 3, H, W]

        # ------------ 无辅助任务：与原来完全一致 ------------
        if not self.use_aux_meta:
            return y

        # ------------ 辅助任务：预测 light & location ------------
        # Global average pooling on bottleneck feature
        pooled = self.global_pool(e3)          # [B, ch3, 1, 1]
        pooled = pooled.view(pooled.size(0), -1)  # [B, ch3]

        logits_light = self.fc_light(pooled)       # [B, num_light]
        logits_location = self.fc_location(pooled) # [B, num_location]

        return {
            "pred_raw": y,
            "logits_light": logits_light,
            "logits_location": logits_location,
        }


# =========================================================
# 未来你可以继续注册更多：
# @register_model("unet_att")
# class XYZ2RawRGB_UNetAtt(...):
#     ...
# =========================================================
