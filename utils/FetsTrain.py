import os
import segmentation_models_pytorch as smp
from torchmetrics.segmentation import MeanIoU
from Network.pytorch3dunet.unet3d.losses import DiceLoss
import numpy as np
import random
from tqdm import tqdm
import pandas as pd
from torch import nn, int64,float32, save
import torch
from torch.nn.functional import one_hot
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

diceLoss = smp.losses.DiceLoss(
   mode="multiclass",          # For multi-class segmentation
   classes=None,               # Compute the loss for all classes
   log_loss=False,             # Do not use log version of Dice loss
   from_logits=True,           # Model outputs are raw logits
   smooth=1e-5,                # A small smoothing factor for stability
   ignore_index=None,          # Don't ignore any classes
   eps=1e-7                    # Epsilon for numerical stability
)

focalLoss = smp.losses.FocalLoss(
   mode="multiclass",          # Multi-class segmentation
   alpha=0.1,                 # class weighting to deal with class imbalance
   gamma=4.5,                   # Focusing parameter for hard-to-classify examples
   normalized=True
)

class CustomHF95(nn.Module):
    def __init__(self, num_classes, *args, **kwargs):
        self.num_classes = num_classes
        super().__init__(*args, **kwargs)
    def forward(self, x, y):
        # x = torch.softmax(x, dim=0)
        result = 0.0
        for i in self.num_classes:
            result += Hausdorff95().to(DEVICE)(x.argmax(1).flatten(), y.flatten()).item()
        return  result/len(self.num_classes)
        
class CustomDice(nn.Module):
    def __init__(self, num_classes, *args, **kwargs):
        self.num_classes = num_classes
        super().__init__(*args, **kwargs)
    
    def forward(self, x, y):
        result = 0.0
        for i in self.num_classes:
            result += (1-DiceLoss().to(DEVICE)(x[i,...], y[i,...])).item()
        return  result/len(self.num_classes)

class CustomBCEDiceLoss(nn.Module):
    def __init__(self, num_classes, alpha=0.7, beta=0.3, *args, **kwargs):
        self.num_classes = num_classes
        self.alpha = alpha
        self.beta = beta
        super().__init__(*args, **kwargs)
    
    def forward(self, x, y):
        result = 0.0
        for i in self.num_classes:
            result += (self.beta*diceLoss.to(DEVICE)(x[i,...], y[i,...]) + self.alpha*torch.nn.BCEWithLogitsLoss().to(DEVICE)(x[i,...], y[i,...]))
        return  result
    
class CustomFocalDiceLoss(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
    def forward(self, x, y):
        return diceLoss.to(DEVICE)(x, y) + focalLoss.to(DEVICE)(x, y)

def make_model_folder(dir):
    if not os.path.exists(dir):
        os.makedirs(dir)
    else:
        pass

def _summarize_att(out_att):
    """out_att가 Tensor/list/tuple 어떤 형태든 1D 요약 텐서(CPU)로 통일."""
    if out_att is None:
        return None
    if isinstance(out_att, torch.Tensor):
        return out_att.detach().float().mean().reshape(1).cpu()
    if isinstance(out_att, (list, tuple)):
        vals = []
        for item in out_att:
            if isinstance(item, torch.Tensor) and item.numel() > 0:
                vals.append(item.detach().float().mean().reshape(1).cpu())
        if not vals:
            return None
        return torch.cat(vals, dim=0)
    return None


def train(net, train_loader, valid_loader, epoch, lossf, optimizer, DEVICE, save_path):
    history = {"loss": None, "attention": None}
    attn_summaries = []

    for e in range(epoch):
        net.train()
        for sample in tqdm(train_loader, desc=f"Epoch {e+1}/{epoch}"):
            x = sample[0]["x"]
            y = torch.stack([
                s["y"] if isinstance(s["y"], torch.Tensor) else torch.as_tensor(s["y"])
                for s in sample
            ])

            x_in = torch.as_tensor(x, dtype=torch.float32).unsqueeze(0).to(DEVICE)
            out_logit, out_att = net(x_in)

            summary = _summarize_att(out_att)
            if summary is not None:
                attn_summaries.append(summary)

            optimizer.zero_grad()
            loss = lossf(
                out_logit.to(torch.float32).to(DEVICE),
                y.to(torch.int64).to(DEVICE),
            )
            loss.backward()
            optimizer.step()

        if valid_loader is not None:
            with torch.no_grad():
                for key, value in valid(net, valid_loader, e, lossf, DEVICE, True).items():
                    if e == 0:
                        history[key] = []
                    history[key].append(value)

    if save_path is not None:
        out_dir = f"./Models/{save_path}"
        os.makedirs(out_dir, exist_ok=True)
        torch.save(net.state_dict(), os.path.join(out_dir, "net.pt"))

    if attn_summaries:
        # 레이어별 텐서 길이가 다를 수 있으므로 공통 길이로 맞춘 뒤 평균
        min_len = min(t.numel() for t in attn_summaries)
        aligned = [t[:min_len] for t in attn_summaries]
        history["attention"] = torch.stack(aligned, dim=0).mean(dim=0)
    else:
        history["attention"] = None

    return history
   

def valid(net, valid_loader, e, lossf, DEVICE, threshold=0.5):
    net.eval()
    Dicenary = {'Dice':0, 'HF95':0, "IoU":0}
    length = len(valid_loader) 
    losses = 0
    dicef= diceLoss.to(DEVICE)
    hf95f = CustomHF95([range(5)]).to(DEVICE)
    iou = MeanIoU(5, include_background=False, input_format="index").to(DEVICE)
    for sample in tqdm(valid_loader, desc="Validation: "):
    
        X= sample[0]['x']
        Y = torch.stack([s["y"] if isinstance(s["y"], torch.Tensor) else torch.as_tensor(s["y"])for s in sample])
    
        out_logit, out_att = net(X.type(float32).unsqueeze(0).to(DEVICE)) 

        
        losses += lossf(out_logit.type(float32).to(DEVICE), Y.type(int64).to(DEVICE)).item()
        
        out_logit = out_logit.sigmoid()
        Dicenary[f"HF95"] += hf95f(out_logit.type(float32).to(DEVICE), Y.type(int64).type(float32).to(DEVICE))
        Dicenary[f"Dice"] += (1-dicef(out_logit.type(float32).to(DEVICE), Y.type(int64).to(DEVICE))).item()
        Dicenary[f"IoU"] += iou(out_logit.argmax(1).type(int64).to(DEVICE), Y.type(int64).to(DEVICE)).item()

    return {"loss":losses/length, 'Dice': Dicenary["Dice"]/length,'HF95': Dicenary["HF95"]/length, "IoU": Dicenary["IoU"]/length}

def set_seeds(args):
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.enabled = True

def to_csv(history, file_name):
    pd.DataFrame(history, index=None).to_csv(f"./Csv/{file_name}.csv")

class Hausdorff95(nn.Module):
    def __init__(self):
        super(Hausdorff95, self).__init__()
        self.distancef = nn.PairwiseDistance()
    def distance(self, x, y):
        return self.distancef(x, y)
        
    def forward(self, x, y):
        maximum_d=torch.max(self.distance(x, y))
        return maximum_d