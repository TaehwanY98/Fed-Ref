from CustomDataset import *
import numpy as np
import random
import os
from tqdm import tqdm
import pandas as pd
from torch import nn, int32, int64, float32, save
import torch
# from torchmetrics.classification import Accuracy, F1Score
from sklearn.metrics import accuracy_score, f1_score, precision_score

from torch.nn.functional import one_hot
from PIL import Image
import io
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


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
        for sample in tqdm(train_loader):
            X= torch.stack([torch.Tensor(np.array(s.convert("RGB"))) for s in sample["image"]], 0)
            Y= torch.Tensor(sample["character"])
            
            out_logits, out_att = net(X.permute(0,3,1,2).to(DEVICE))
            summary = _summarize_att(out_att)
            if summary is not None:
                attn_summaries.append(summary)

            optimizer.zero_grad()
            loss = lossf(out_logits.type(float32).to(DEVICE), Y.type(float32).to(DEVICE)) 
            loss.backward()
            optimizer.step()          
            
        
        if valid_loader != None:
            # print("valid start")
            with torch.no_grad():
                for key, value in valid(net, valid_loader, e, lossf, DEVICE, True).items():
                    if e == 0:
                        history[key] = []
                    history[key].append(value)
    if save_path is not None:            
        save(net.state_dict(), f"./Models/{save_path}/net.pt")
    if attn_summaries:
        # 레이어별 텐서 길이가 다를 수 있으므로 공통 길이로 맞춘 뒤 평균
        min_len = min(t.numel() for t in attn_summaries)
        aligned = [t[:min_len] for t in attn_summaries]
        history["attention"] = torch.stack(aligned, dim=0).mean(dim=0)
    else:
        history["attention"] = None
                      
    return history
    

def valid(net, valid_loader, e, lossf, DEVICE, Central=False):
    net.eval()
    Dicenary = {'accuracy':0, 'f1score':0, 'precision':0}
    length = 0
    losses = 0

    for sample in tqdm(valid_loader, desc="Validation: "):
        
        X= torch.stack([torch.Tensor(np.array(s.convert("RGB"))) for s in sample["image"]], 0)
        Y= torch.Tensor(sample["character"])
        
        out_logits, out_att = net(X.permute(0,3,1,2).to(DEVICE)) 
        losses += lossf(out_logits.type(float32).to(DEVICE), Y.type(float32).to(DEVICE)).item()
        
          
        out_logits = out_logits.softmax(1).argmax(1)
        Dicenary[f"accuracy"] += accuracy_score(out_logits.cpu().detach().numpy(), Y.type(int64).cpu().detach().numpy())
        Dicenary[f"f1score"] += f1_score(out_logits.cpu().detach().numpy(), Y.type(int64).cpu().detach().numpy(), average="weighted")
        Dicenary[f"precision"] += precision_score(out_logits.cpu().detach().numpy(), Y.type(int64).cpu().detach().numpy(), average="weighted")
    
        length += 1
        
    return {"loss":losses/length, 'accuracy': Dicenary["accuracy"]/length , "f1score":Dicenary["f1score"]/length, "precision":Dicenary["precision"]/length}
    # return {"loss": losses/length}

def set_seeds(seed:int):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.enabled = True

def to_csv(history, file_name):
    pd.DataFrame(history, index=None).to_csv(f"./Csv/{file_name}.csv")
