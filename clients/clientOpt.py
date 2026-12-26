import flwr 
import torch
import numpy as np
import random

# from Network.pytorch3dunet.unet3d.losses import BCEDiceLoss
from flwr.common import (
    Code,
    Context,
    FitIns,
    FitRes,
    GetParametersIns,
    GetParametersRes,
    GetPropertiesIns,
    GetPropertiesRes,
    Parameters,
    Status,
    ndarrays_to_parameters,
    parameters_to_ndarrays,
)

class CustomNumpyClient(flwr.client.NumPyClient):
    context: Context
    def __init__(self, net, train_loader, length, epoch, lossf, optimizer, DEVICE, args, trainF=lambda x: x, validF=lambda x: x):
        super().__init__()
        self.net = net
        self.train_loader = train_loader
        self.epoch = epoch
        self.lossf = lossf
        self.optim = optimizer
        self.DEVICE=DEVICE
        self.train = trainF
        self.valid = validF
        self.args = args
        self.length = length
    def get_parameters(self, config):
        return [p.detach().cpu().numpy() for p in self.net.parameters()]

    def set_parameters(self, parameters):
        with torch.no_grad():
            for p, new in zip(self.net.parameters(), parameters):
                p.copy_(torch.as_tensor(new, dtype=p.dtype, device=self.device))
    def fit(self, parameters, config):
        self.set_parameters(parameters)
        if self.reset_optim_state:
            self.optim.state.clear()

        mu = float(config.get("proximal_mu", 0.0))
        global_params = [
            torch.as_tensor(g, dtype=p.dtype, device=self.device).detach()
            for p, g in zip(self.net.parameters(), parameters)
        ]
        trainable_pairs = [
            (p, g) for p, g in zip(self.net.parameters(), global_params) if p.requires_grad
        ]

        def proxy_lossf(outputs, targets):
            base_loss = self.lossf(outputs, targets)
            if mu <= 0.0:
                return base_loss
            prox = sum(((lp - gp) ** 2).sum() for lp, gp in trainable_pairs)
            return base_loss + 0.5 * mu * prox

        history = self.train_fn(
            self.net, self.train_loader, None, self.epoch, proxy_lossf, self.optim, self.device, None
        )
        metrics = {}
        if isinstance(history, dict) and history.get("loss"):
            metrics["train_loss"] = float(history["loss"][-1])

        return self.get_parameters(config), self.length, metrics

