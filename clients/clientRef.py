import flwr 
import types  # 동적 메서드 바인딩을 위한 빌트인 모듈
import torch
# 사용자 정의 모듈 임포트
import client as avg
import clientProxy as prox
import clientOpt as opt
import clientFedEve as eve
import clientAdaBest as adabest
import clientAFedPD as afedpd
# 라운드가 바뀌어 클라이언트 인스턴스가 초기화되어도 상태를 기억하기 위한 저장소
GLOBAL_CLIENT_HISTORIES = {}
import flwr 
import types  # 동적 메서드 바인딩을 위한 빌트인 모듈
import torch
import numpy as np

# 사용자 정의 모듈 임포트
import client as avg
import clientProxy as prox
import clientOpt as opt
import clientFedEve as eve
import clientAdaBest as adabest

# 각 클라이언트 고유 히스토리 영속성을 위한 글로벌 딕셔너리
from typing import Dict, List, Optional, Tuple
import flwr
import numpy as np
import torch


class CustomNumpyClient(flwr.client.NumPyClient):
    """FedRef 클라이언트: 로컬 학습 및 경량 메트릭 보고만 수행 (클라이언트 측 캘리브레이션 오버헤드 0)."""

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
        trainF=lambda *args, **kwargs: None,
        validF=lambda *args, **kwargs: None,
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
        self.args = args
        self.train = trainF
        self.valid = validF

    def set_parameters(self, parameters: List[np.ndarray]) -> None:
        with torch.no_grad():
            for old, new in zip(self.net.parameters(), parameters):
                old.copy_(torch.as_tensor(new, dtype=old.dtype, device=self.DEVICE))

    def get_parameters(self, config: Dict = {}) -> List[np.ndarray]:
        return [val.detach().cpu().numpy() for val in self.net.parameters()]

    def _extract_metrics(self, history) -> Dict[str, float]:
        metrics: Dict[str, float] = {}
        if isinstance(history, dict):
            losses = history.get("loss")
            if isinstance(losses, (list, tuple)) and len(losses) > 0:
                last_loss = losses[-1]
                if isinstance(last_loss, torch.Tensor):
                    last_loss = last_loss.detach().item()
                metrics["train_loss"] = float(last_loss)

            att = history.get("attention")
            if isinstance(att, torch.Tensor) and att.numel() > 0:
                metrics["attn_mean"] = float(att.detach().float().mean().item())
        return metrics

    def fit(self, parameters: List[np.ndarray], config: Dict = {}):
        # 1. 서버(temporal anchor Bayesian fine-tuning 이후) 글로벌 파라미터 반영
        self.set_parameters(parameters)

        # 2. 선택적 라운드별 학습률/에폭 오버라이드 (없으면 기존 설정 유지)
        epochs = int(config.get("local_epochs", self.epoch))
        if "lr" in config:
            lr = float(config["lr"])
            for group in self.optim.param_groups:
                group["lr"] = lr

        # 3. 클라이언트 측 추가 정규화/보정 항 없이 순수 로컬 학습 수행
        history = self.train(
            self.net,
            self.train_loader,
            None,
            epochs,
            self.lossf,
            self.optim,
            self.DEVICE,
            None,
        )

        metrics = self._extract_metrics(history)
        return self.get_parameters(config), self.length, metrics