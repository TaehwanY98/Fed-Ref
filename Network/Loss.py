from torch import nn
import torch
import torch.nn.functional as F
from torch import int64
class FocalTverskyLoss(nn.Module):
    def __init__(self, weight=None, size_average=True):
        super(FocalTverskyLoss, self).__init__()

    def forward(self, inputs, targets, smooth=1, alpha=0.5, beta=0.5, gamma=1):
        
        #comment out if your model contains a sigmoid or equivalent activation layer
        # inputs = sigmoid(inputs)       
        
        #flatten label and prediction tensors
        inputs = inputs.view(-1)
        targets = targets.view(-1)
        
        #True Positives, False Positives & False Negatives
        TP = (inputs * targets).sum()    
        FP = ((1-targets) * inputs).sum()
        FN = (targets * (1-inputs)).sum()
        
        Tversky = (TP + smooth) / (TP + alpha*FP + beta*FN + smooth)  
        FocalTversky = (1 - Tversky)**gamma
                       
        return FocalTversky

class FocalLoss(nn.Module):
    def __init__(self, alpha=1, gamma=2, logits=False, reduce=True):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.logits = logits
        self.reduce = reduce

    def forward(self, inputs, targets):
        ce_loss = nn.BCEWithLogitsLoss()(inputs, targets)

        pt = torch.exp(-ce_loss)
        F_loss = self.alpha * (1-pt)**self.gamma * ce_loss

        if self.reduce:
            return torch.mean(F_loss)
        else:
            return F_loss
        
# class AsymmetricLoss(nn.Module):
#     def __init__(self, gamma_pos=0, gamma_neg=4, eps=1e-6):
#         super().__init__()
#         self.gamma_pos = gamma_pos
#         self.gamma_neg = gamma_neg
#         self.eps = eps

#     def forward(self, logits, target):
#         """
#         logits: (batch_size, num_classes)
#         target: (batch_size,) with class indices in [0, num_classes-1]
#         """
#         probs = F.softmax(logits, dim=1).clamp(min=self.eps, max=1 - self.eps)

#         # positive and negative focusing
#         pos_loss = torch.pow(1 - probs, self.gamma_pos) * torch.log(probs)
#         neg_loss = torch.pow(probs, self.gamma_neg) * torch.log(1 - probs)

#         loss = -target * pos_loss - (1 - target) * neg_loss
#         loss = loss.sum(dim=1).mean()
#         return loss
    
import torch
import torch.nn as nn
import torch.nn.functional as F


class AsymmetricLoss(nn.Module):
    def __init__(self, gamma_pos=0, gamma_neg=4, one_hot=True, eps=1e-6):
        super().__init__()
        self.gamma_pos = gamma_pos
        self.gamma_neg = gamma_neg
        self.eps = eps
        self.one_hot = one_hot

    def forward(self, logits, target):
        """
        logits: (batch_size, num_classes)
        target: (batch_size,) class indices if one_hot=True,
                or (batch_size, num_classes) soft/one-hot targets if one_hot=False
        """
        num_classes = logits.size(1)

        if self.one_hot:
            target = F.one_hot(target.long(), num_classes=num_classes).to(
                device=logits.device, dtype=logits.dtype
            )
        else:
            if target.ndim == 1 and num_classes == 1:
                target = target.unsqueeze(1)
            target = target.to(device=logits.device, dtype=logits.dtype)

        if target.shape != logits.shape:
            raise ValueError(
                f"target shape {tuple(target.shape)} does not match logits shape {tuple(logits.shape)}. "
                "Set one_hot=True if passing 1D class indices."
            )

        probs = F.softmax(logits, dim=1).clamp(min=self.eps, max=1 - self.eps)

        pos_loss = torch.pow(1 - probs, self.gamma_pos) * torch.log(probs)
        neg_loss = torch.pow(probs, self.gamma_neg) * torch.log(1 - probs)

        loss = -target * pos_loss - (1 - target) * neg_loss
        return loss.sum(dim=1).mean()