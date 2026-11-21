"""ResNet-34 U-Net, the 'stronger segmenter' candidate of Objective 4, round 5 (results/objective4_strong/PREREGISTRATION.md).

The encoder is a ResNet-34 with the layer names of torchvision (conv1, bn1, layer1..layer4), so the torchvision/ImageNet checkpoint
`resnet34-b627a593.pth` loads into it without torchvision being installed. The decoder is a plain U-Net decoder (bilinear upsampling,
skip concatenation, two 3x3 conv-BN-ReLU per stage). The interface matches `models.downstream_task.SatelliteUNet`: forward(x,
return_aux) returns (logits, aux1, aux2) in training mode, the two auxiliary heads sit on the /8 and /4 decoder stages (deep
supervision with the same weights as the original recipe), and all normalisation is BatchNorm2d, so AdaBN applies unchanged.

Input: (B, 4, H, W) in [-1, 1] (R, G, B, NIR for the optical sensors). Inside the model the image is rescaled to [0, 1] and normalised
with the ImageNet mean/std (the NIR channel uses the mean of the three RGB values). The 4-channel stem is built from the pretrained
3-channel one: the fourth input channel starts as the mean of the RGB filters, and the whole filter bank is scaled by 3/4 so the
stem's activation scale is unchanged.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class BasicBlock(nn.Module):
    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(planes, planes, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.downsample = downsample

    def forward(self, x):
        idt = x if self.downsample is None else self.downsample(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + idt)


def _make_layer(inplanes, planes, blocks, stride):
    ds = None
    if stride != 1 or inplanes != planes:
        ds = nn.Sequential(nn.Conv2d(inplanes, planes, 1, stride, bias=False), nn.BatchNorm2d(planes))
    return nn.Sequential(BasicBlock(inplanes, planes, stride, ds), *[BasicBlock(planes, planes) for _ in range(blocks - 1)])


class _Dec(nn.Module):
    """Upsample to the skip's size, concatenate, two conv-BN-ReLU."""
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(in_ch + skip_ch, out_ch, 3, padding=1, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True))

    def forward(self, x, skip=None, size=None):
        size = skip.shape[-2:] if skip is not None else size
        x = F.interpolate(x, size=size, mode="bilinear", align_corners=False)
        return self.body(x if skip is None else torch.cat([x, skip], dim=1))


class ResNetUNet(nn.Module):
    def __init__(self, in_channels: int = 4, num_classes: int = 20, pretrained: str = None):
        super().__init__()
        self.in_channels, self.num_classes = in_channels, num_classes
        self.conv1 = nn.Conv2d(in_channels, 64, 7, 2, 3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(3, 2, 1)
        self.layer1 = _make_layer(64, 64, 3, 1)
        self.layer2 = _make_layer(64, 128, 4, 2)
        self.layer3 = _make_layer(128, 256, 6, 2)
        self.layer4 = _make_layer(256, 512, 3, 2)
        self.dec4 = _Dec(512, 256, 256)    # /32 -> /16
        self.dec3 = _Dec(256, 128, 128)    # /16 -> /8
        self.dec2 = _Dec(128, 64, 64)      # /8  -> /4
        self.dec1 = _Dec(64, 64, 32)       # /4  -> /2
        self.dec0 = _Dec(32, 0, 16)        # /2  -> /1
        self.outc = nn.Conv2d(16, num_classes, 1)
        self.aux_head1 = nn.Conv2d(128, num_classes, 1)    # /8
        self.aux_head2 = nn.Conv2d(64, num_classes, 1)     # /4
        mean = torch.tensor([0.485, 0.456, 0.406, (0.485 + 0.456 + 0.406) / 3]).view(1, 4, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225, (0.229 + 0.224 + 0.225) / 3]).view(1, 4, 1, 1)
        self.register_buffer("in_mean", mean[:, :in_channels].clone(), persistent=False)
        self.register_buffer("in_std", std[:, :in_channels].clone(), persistent=False)
        if pretrained is not None:
            self.load_imagenet(pretrained)

    def load_imagenet(self, path):
        sd = torch.load(path, map_location="cpu", weights_only=True)
        sd = {k: v for k, v in sd.items() if not k.startswith("fc.")}
        w = sd["conv1.weight"]                                            # (64, 3, 7, 7)
        if self.in_channels != 3:
            extra = w.mean(dim=1, keepdim=True).expand(-1, self.in_channels - 3, -1, -1)
            w = torch.cat([w, extra], dim=1) * (3.0 / self.in_channels)
        sd["conv1.weight"] = w
        missing, unexpected = self.load_state_dict(sd, strict=False)
        enc_missing = [k for k in missing if not k.startswith(("dec", "outc", "aux_head"))]
        assert not unexpected and not enc_missing, (unexpected, enc_missing)

    def forward(self, x: torch.Tensor, return_aux: bool = False):
        H, W = x.shape[-2:]
        x = ((x + 1.0) * 0.5 - self.in_mean) / self.in_std
        s0 = self.relu(self.bn1(self.conv1(x)))      # /2, 64
        s1 = self.layer1(self.maxpool(s0))           # /4, 64
        s2 = self.layer2(s1)                         # /8, 128
        s3 = self.layer3(s2)                         # /16, 256
        s4 = self.layer4(s3)                         # /32, 512
        d4 = self.dec4(s4, s3)
        d3 = self.dec3(d4, s2)
        d2 = self.dec2(d3, s1)
        d1 = self.dec1(d2, s0)
        d0 = self.dec0(d1, size=(H, W))
        logits = self.outc(d0)
        if return_aux and self.training:
            aux1 = F.interpolate(self.aux_head1(d3), size=(H, W), mode="bilinear", align_corners=False)
            aux2 = F.interpolate(self.aux_head2(d2), size=(H, W), mode="bilinear", align_corners=False)
            return logits, aux1, aux2
        return logits
