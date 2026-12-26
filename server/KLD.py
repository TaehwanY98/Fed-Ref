import torch
import torch.nn as nn
import torch.nn.functional as F


class KLDLoss(nn.Module):
    def __init__(self, num_classes: int | None = None, reduction: str = "batchmean"):
        super().__init__()
        self.num_classes = num_classes
        self.kl_fn = nn.KLDivLoss(reduction=reduction)

    def forward(self, predict: torch.Tensor, target: torch.Tensor, is_logits: bool = True) -> torch.Tensor:
        # predict: (B, C, ...), target: (B, C, ...) 확률분포 또는 (B, ...) 클래스 인덱스
        if is_logits:
            log_preds = F.log_softmax(predict, dim=1)
        else:
            log_preds = torch.log(torch.clamp(predict.float(), min=1e-8))

        if target.ndim != predict.ndim:
            if self.num_classes is None:
                raise ValueError("num_classes is required when target has no channel dimension.")
            target_dist = F.one_hot(target.long(), num_classes=self.num_classes)
            # (B, ..., C) -> (B, C, ...)
            perm = (0, target_dist.ndim - 1) + tuple(range(1, target_dist.ndim - 1))
            target_dist = target_dist.permute(*perm).float()
        else:
            target_dist = target.float()

        return self.kl_fn(log_preds, target_dist).sigmoid()