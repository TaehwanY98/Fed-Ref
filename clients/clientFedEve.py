import torch
import flwr

GLOBAL_EVE_STATES = {}


class CustomNumpyClient(flwr.client.NumPyClient):
    def __init__(
        self,
        cid,
        net,
        train_loader,
        length,
        epoch,
        lossf,
        optimizer,
        DEVICE,
        args,
        trainF=lambda *args: None,
        validF=lambda *args: None,
        reset_optim_state: bool = False,
        v_clip_norm: float | None = None,
    ):
        super().__init__()
        self.cid = str(cid)
        self.net = net
        self.train_loader = train_loader
        self.length = length
        self.epoch = epoch
        self.lossf = lossf
        self.optim = optimizer
        self.DEVICE = DEVICE
        self.train = trainF
        self.valid = validF
        self.args = args
        self.reset_optim_state = reset_optim_state
        self.v_clip_norm = v_clip_norm

        if self.cid not in GLOBAL_EVE_STATES:
            GLOBAL_EVE_STATES[self.cid] = [
                torch.zeros_like(p, device=torch.device("cpu"))
                for p in self.net.parameters()
            ]
        self.v_local = GLOBAL_EVE_STATES[self.cid]

    def set_parameters(self, parameters):
        with torch.no_grad():
            for old, new in zip(self.net.parameters(), parameters):
                old.copy_(torch.as_tensor(new, dtype=old.dtype, device=self.DEVICE))

    def get_parameters(self, config={}):
        return [val.detach().cpu().numpy() for val in self.net.parameters()]

    def fit(self, parameters, config={}):
        self.set_parameters(parameters)
        if self.reset_optim_state:
            self.optim.state.clear()

        mu = float(config.get("mu", 0.0))
        rho = float(config.get("rho", 0.9))

        global_params = [
            torch.as_tensor(g, dtype=p.dtype, device=self.DEVICE).detach()
            for p, g in zip(self.net.parameters(), parameters)
        ]
        trainable = [
            (i, p, g)
            for i, (p, g) in enumerate(zip(self.net.parameters(), global_params))
            if p.requires_grad
        ]
        v_gpu = [self.v_local[i].to(self.DEVICE, dtype=p.dtype) for i, p, _ in trainable]

        last_stats = {"base": 0.0, "prox": 0.0, "corr": 0.0}

        def fedeve_lossf(outputs, targets):
            base_loss = self.lossf(outputs, targets)
            if mu <= 0.0:
                last_stats["base"] = float(base_loss.detach().item())
                return base_loss

            prox_term = sum(((lp - gp) ** 2).sum() for _, lp, gp in trainable)
            corr_term = sum(((lp - gp) * vp).sum() for (_, lp, gp), vp in zip(trainable, v_gpu))
            total = base_loss + 0.5 * mu * prox_term + corr_term

            last_stats["base"] = float(base_loss.detach().item())
            last_stats["prox"] = float((0.5 * mu * prox_term).detach().item())
            last_stats["corr"] = float(corr_term.detach().item())
            return total

        self.train(
            self.net,
            self.train_loader,
            None,
            self.epoch,
            fedeve_lossf,
            self.optim,
            self.DEVICE,
            None,
        )

        sq_sum = 0.0
        with torch.no_grad():
            for idx, (i, lp, gp) in enumerate(trainable):
                drift = (lp - gp).detach()
                v_new = rho * v_gpu[idx] + (1.0 - rho) * drift
                if self.v_clip_norm is not None:
                    norm = torch.linalg.vector_norm(v_new)
                    if norm > self.v_clip_norm:
                        v_new = v_new * (self.v_clip_norm / (norm + 1e-12))
                self.v_local[i] = v_new.cpu()
                sq_sum += float((v_new ** 2).sum().item())

        GLOBAL_EVE_STATES[self.cid] = self.v_local
        metrics = {
            "base_loss": last_stats["base"],
            "prox_loss": last_stats["prox"],
            "corr_loss": last_stats["corr"],
            "v_l2_norm": float(sq_sum ** 0.5),
        }
        return self.get_parameters(config={}), self.length, metrics