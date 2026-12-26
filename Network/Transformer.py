import torch
import torch.nn as nn
from torchvision.models import Swin_B_Weights, swin_b
from monai.networks.nets import SwinUNETR

class SwinTransformer(nn.Module):
    def __init__(
        self,
        outdim: int = 10,
        pretrained: bool = True,
        dropout: float = 0.0,
        reinit_conv: bool = False,
    ):
        super().__init__()
        weights = Swin_B_Weights.DEFAULT if pretrained else None
        self.net = swin_b(weights=weights)

        in_features = self.net.head.in_features  # swin_b 기준 1024
        layers = []
        if dropout > 0:
            layers.append(nn.Dropout(p=dropout))
        layers.append(nn.Linear(in_features, outdim))
        self.net.head = nn.Sequential(*layers)

        # 사전학습 가중치를 쓸 때는 Conv2d 재초기화를 끄는 것이 일반적입니다.
        if reinit_conv:
            for m in self.net.modules():
                if isinstance(m, nn.Conv2d):
                    nn.init.kaiming_uniform_(m.weight, nonlinearity="relu")
                    if m.bias is not None:
                        nn.init.constant_(m.bias, 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

class FedRefSwinClassifier(nn.Module):
    def __init__(self, outdim: int = 10, pretrained: bool = True):
        super().__init__()
        weights = Swin_B_Weights.DEFAULT if pretrained else None
        self.net = swin_b(weights=weights)
        self.net.head = nn.Linear(self.net.head.in_features, outdim)

    def forward(self, x: torch.Tensor):
        attn_maps = []
        hooks = []

        def _hook(_module, _inp, output):
            # torchvision ShiftedWindowAttention forward 반환 형식에 맞춰 안전하게 처리
            if isinstance(output, tuple) and len(output) > 1 and output[1] is not None:
                attn_maps.append(output[1].detach())

        for m in self.net.modules():
            if m.__class__.__name__ == "ShiftedWindowAttention":
                hooks.append(m.register_forward_hook(_hook))

        try:
            logits = self.net(x)
        finally:
            for h in hooks:
                h.remove()

        return logits, attn_maps


class FedRefSwinUNETR(nn.Module):
    """3D Swin UNETR wrapper for medical segmentation + optional attention extraction."""

    def __init__(
        self,
        in_channels: int = 4,          # FeTS2022 멀티모달 MRI (T1, T1ce, T2, FLAIR) 기준
        out_channels: int = 4,         # 배경 + 종양 서브영역 수에 맞게 조정
        img_size: tuple[int, int, int] = (128, 128, 128),
        feature_size: int = 48,        # 12의 배수 권장 (48이 기본값)
        use_checkpoint: bool = True,   # 3D 메모리 절약용 gradient checkpointing
    ):
        super().__init__()
        self.model = SwinUNETR(
            in_channels=in_channels,
            out_channels=out_channels,
            feature_size=feature_size,
            use_checkpoint=use_checkpoint,
            spatial_dims=3,
        )
        self.img_size = img_size

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Forward pass that also collects attention-related module outputs for A_{r,k} summary."""
        attn_outputs: list[torch.Tensor] = []
        hooks = []

        def _hook(_module, _inp, output):
            if isinstance(output, torch.Tensor):
                attn_outputs.append(output.detach())
            elif isinstance(output, (tuple, list)):
                for item in output:
                    if isinstance(item, torch.Tensor):
                        attn_outputs.append(item.detach())
                        break

        for name, module in self.model.named_modules():
            # MONAI 버전에 따라 WindowAttention / attn 모듈명이 다를 수 있어 방어적으로 매칭
            if "attn" in name.lower() and module.__class__.__name__.lower().endswith("attention"):
                hooks.append(module.register_forward_hook(_hook))

        try:
            logits = self.model(x)
        finally:
            for h in hooks:
                h.remove()

        return logits, attn_outputs