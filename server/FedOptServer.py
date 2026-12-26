from typing import Dict, List, Optional, Tuple
import flwr
import torch
from torch import save
from utils.FetsTrain import valid as fetsValid
from utils.Cinic10Train import valid as cinicValid
from utils.FEMNISTTrain import valid as FEMNISTValid
from torch import nn
import pandas as pd
import os
from pprint import pprint
from flwr.common import (
    MetricsAggregationFn,
    NDArrays,
    Parameters,
    Scalar,
    parameters_to_ndarrays,
    ndarrays_to_parameters,
    FitIns
)
import copy
from typing import Callable, Optional
from flwr.server.strategy.fedavg import aggregate
import random
import numpy as np
class FedOpt(flwr.server.strategy.FedOpt):
    def __init__(self, net, lossf, valid_loader, args, initial_parameters=None, **kwargs):
        init_params = (
            initial_parameters
            if isinstance(initial_parameters, Parameters)
            else ndarrays_to_parameters(initial_parameters)
            if initial_parameters is not None
            else None
        )
        super().__init__(initial_parameters=init_params, **kwargs)
        self.net = net
        self.lossf = lossf
        self.valid_loader = valid_loader
        self.args = args
        self.device = torch.device("cuda" if torch.cuda.is_available() and getattr(args, "gpu", False) else "cpu")
        self.current_weights: Optional[NDArrays] = (
            parameters_to_ndarrays(init_params) if init_params is not None else None
        )
        self.m_t: Optional[NDArrays] = None
        self.v_t: Optional[NDArrays] = None
        self.rng = random.Random(getattr(args, "seed", 42))

    def _fedopt_step(self, weights: NDArrays) -> NDArrays:
        if self.current_weights is None:
            self.current_weights = [w.copy() for w in weights]
            return weights
        if self.m_t is None:
            self.m_t = [np.zeros_like(w, dtype=np.float32) for w in weights]
            self.v_t = [np.zeros_like(w, dtype=np.float32) for w in weights]

        updated = []
        for prev, new, m, v in zip(self.current_weights, weights, self.m_t, self.v_t):
            delta = prev.astype(np.float32) - new.astype(np.float32)
            m[:] = self.beta_1 * m + (1.0 - self.beta_1) * delta
            v[:] = self.beta_2 * v + (1.0 - self.beta_2) * (delta ** 2)
            step = self.eta * m / (np.sqrt(v) + self.tau)
            updated.append((prev.astype(np.float32) - step).astype(prev.dtype))

        self.current_weights = [u.copy() for u in updated]
        return updated

    def aggregate_fit(self, server_round, results, failures):
        if not results or (not self.accept_failures and failures):
            return None, {}
        pprint(vars(self.args))

        fallback = self.current_weights or [p.detach().cpu().numpy() for p in self.net.parameters()]
        weighted = [
            (
                parameters_to_ndarrays(res.parameters)
                if self.rng.random() >= getattr(self.args, "degrade", 0.0)
                else fallback,
                res.num_examples,
            )
            for _, res in results
        ]
        agg = aggregate(weighted)
        opt_weights = self._fedopt_step(agg)

        metrics = {}
        if self.fit_metrics_aggregation_fn:
            metrics = self.fit_metrics_aggregation_fn([(r.num_examples, r.metrics) for _, r in results])
        return ndarrays_to_parameters(opt_weights), metrics
    
    def evaluate(self, server_round: int, parameters) -> Optional[Tuple[float, Dict[str, flwr.common.Scalar]]]:
            # 기존 evaluate 로직 유지 (타입별 밸리데이션 및 csv 저장)
            ndarrays = parameters_to_ndarrays(parameters)
            
            # 패키지 내 함수 세팅 (사용자 정의 함수 구현체 필수)
            if self.args.type =="fets":
                validF= fetsValid 
            elif self.args.type=="femnist":
                validF = FEMNISTValid
            elif self.args.type == "cinic10":
                validF = cinicValid
            
            
            self.set_parameters(self.net, ndarrays)
            history = validF(self.net, self.validLoader, 0, self.lossf.to(self.DEVICE), self.DEVICE, True)
            
            # 파일 저장 경로 처리
            os.makedirs(os.path.join(self.args.result_path, self.args.mode, f"degrade{self.args.degrade}", str(self.args.seed)), exist_ok=True)
            csv_path = os.path.join(self.args.result_path, self.args.mode, f"degrade{self.args.degrade}", str(self.args.seed), f'{self.args.mode}_{self.args.type}_lda{self.args.lda*10}_p{self.args.prime}.csv')
            
            historyframe = pd.DataFrame({k: [v] for k, v in history.items()})
            if server_round != 0 and os.path.exists(csv_path):
                old_historyframe = pd.read_csv(csv_path)
                newframe = pd.concat([old_historyframe, historyframe])
                newframe.to_csv(csv_path, index=False)
            else:
                historyframe.to_csv(csv_path, index=False)
                
            return history['loss'], {key: value for key, value in history.items() if key != "loss"}
    def configure_fit(
        self, server_round: int, parameters: Parameters, client_manager
    ):
        """Configure the next round of training.

        Sends the proximal factor mu to the clients
        """
        # Get the standard client/config pairs from the FedAvg super-class
        client_config_pairs = super().configure_fit(
            server_round, parameters, client_manager
        )

        # Return client/config pairs with the proximal factor mu added
        return [
            (
                client,
                FitIns(
                    fit_ins.parameters,
                    {**fit_ins.config, "tau": self.tau},
                ),
            )
            for client, fit_ins in client_config_pairs
        ]
    def set_parameters(self, net, parameters):
        """서버로부터 받은 가중치를 클라이언트 모델에 안전하게 적용합니다."""
        for old, new in zip(net.parameters(), parameters):
            # 1. torch.Tensor(new) 대신 소문자 torch.tensor(new) 사용 (타입 추론 및 안전성)
            # 2. old.data = ... 방식은 참조를 깨뜨리므로 .copy_()를 사용하여 인플레이스(In-place) 덮어쓰기 수행
            old.data.copy_(torch.tensor(new, dtype=old.dtype).to(self.DEVICE))

    def get_parameters(self, net, config={}):
            """현재 클라이언트 모델의 가중치를 NumPy 배열 리스트로 변환하여 반환합니다."""
            # 미분 그래프 추적을 끊고(detach), CPU로 이동 후, 안전하게 numpy 배열로 변환
            return [val.detach().cpu().numpy() for val in net.parameters()]
    def initial_global_update(self):
                self.initial_global_model = copy.deepcopy(self.net)
def make_dir(path):
    if os.path.exists(path):
        pass
    else:
        os.mkdir(path)
    