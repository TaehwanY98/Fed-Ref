from typing import Dict, List, Optional, Tuple
import flwr
import torch
from utils.FetsTrain import valid as fetsValid
from utils.Cinic10Train import valid as cinicValid
from utils.FEMNISTTrain import valid as FEMNISTValid
from torch import nn
import pandas as pd
import os
import numpy as np
import copy
from flwr.common import (
    parameters_to_ndarrays,
    ndarrays_to_parameters,
)
from pprint import pprint
import copy
from flwr.server.strategy.fedavg import aggregate
import random
def _model_to_ndarrays(net: nn.Module) -> List[np.ndarray]:
    return [p.detach().cpu().numpy() for p in net.parameters()]


class FedEve(flwr.server.strategy.FedAvg):
    def __init__(self, net, lossf, validLoader, args, initial_parameters=None, **kwargs):
        super().__init__(initial_parameters=initial_parameters, inplace=False, **kwargs)
        self.net = net
        self.args = args
        self.lossf = lossf
        self.validLoader = validLoader
        self.local_random = random.Random(self.args.seed)

        self.v_server: Optional[List[np.ndarray]] = None
        self.prev_global_parameters: Optional[List[np.ndarray]] = (
            parameters_to_ndarrays(initial_parameters)
            if initial_parameters is not None
            else _model_to_ndarrays(net)
        )

        self.server_lr = getattr(args, "server_lr", 1.0)
        self.momentum_beta = getattr(args, "momentum_beta", 0.9)
        self.rho_param = getattr(args, "rho_param", 0.9)
        self.mu_param = getattr(args, "mu_param", 0.01)
        self.DEVICE = torch.device("cuda" if torch.cuda.is_available() and args.gpu else "cpu")

    def warm_up(self, results):
        fallback = self.prev_global_parameters or _model_to_ndarrays(self.net)
        weights_results = [
            (
                parameters_to_ndarrays(fit_res.parameters)
                if self.local_random.random() >= self.args.degrade
                else [w.copy() for w in fallback],
                fit_res.num_examples,
            )
            for _, fit_res in results
        ]
        return aggregate(weights_results)

    def configure_fit(self, server_round, parameters, client_manager):
        config = self.on_fit_config_fn(server_round) if self.on_fit_config_fn else {}
        config = {**config, "mu": self.mu_param, "rho": self.rho_param}
        fit_ins = flwr.common.FitIns(parameters, config)
        sample_size, min_num_clients = self.num_fit_clients(client_manager.num_available())
        clients = client_manager.sample(num_clients=sample_size, min_num_clients=min_num_clients)
        return [(client, fit_ins) for client in clients]

    def aggregate_fit(self, server_round, results, failures):
        pprint(vars(self.args))
        if not results or (not self.accept_failures and failures):
            return None, {}

        # 1. 첫 라운드일 경우 기준 매개변수 및 예측 벡터 초기화
        if self.prev_global_parameters is None:
            first_client_param = parameters_to_ndarrays(results[0][1].parameters)
            self.prev_global_parameters = copy.deepcopy(first_client_param)
            self.v_server = [np.zeros_like(layer) for layer in first_client_param]

        # 2. 부모 클래스의 FedAvg 결합 알고리즘을 활용하여 1차 관찰 가중치(Observed Consensus) 계산
        aggregated_parameters = self.warm_up(results=results)

        self.initial_global_update()

        aggregated_parameters = ndarrays_to_parameters(aggregated_parameters)
        
        metrics_aggregated = {}
        if self.fit_metrics_aggregation_fn:
            fit_metrics = [(res.num_examples, res.metrics) for _, res in results]
            metrics_aggregated = self.fit_metrics_aggregation_fn(fit_metrics)

        if aggregated_parameters is not None:
            observed_ndarrays = parameters_to_ndarrays(aggregated_parameters)
            
            # 3. [FedEve 핵심: Predict-Observe Framework]
            # 이번 라운드 클라이언트 군집의 총 변화량(Observed Drift Vector) 계산
            # Delta_theta = Theta_observed - Theta_prev
            observed_drift = [obs - prev for obs, prev in zip(observed_ndarrays, self.prev_global_parameters)]
            
            corrected_ndarrays = []
            new_v_server = []
            
            for i in range(len(observed_ndarrays)):
                # 서버 측 예측 모멘텀 벡터 갱신: v^{t} = β * v^{t-1} + (1 - β) * observed_drift
                v_layer = self.momentum_beta * self.v_server[i] + (1 - self.momentum_beta) * observed_drift[i]
                new_v_server.append(v_layer)
                
                # 최종 전역 모델 갱신: Period Drift 보정을 위해 예측 벡터 성분을 조합하여 보정
                # Theta^{t} = Theta^{t-1} + η_s * v^{t}
                corrected_layer = self.prev_global_parameters[i] + self.server_lr * v_layer
                corrected_ndarrays.append(corrected_layer)
                
            # 4. 차기 라운드 추적용 변수 업데이트
            self.v_server = new_v_server
            self.prev_global_parameters = copy.deepcopy(corrected_ndarrays)
            
            # 최종 연산 결과를 Flower 파라미터 타입으로 재변환
            aggregated_parameters = ndarrays_to_parameters(corrected_ndarrays)

        return aggregated_parameters, metrics_aggregated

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

    def set_parameters(self, net, parameters):
        for old, new in zip(net.parameters(), parameters):
            old.data.copy_(torch.tensor(new, dtype=old.dtype).to(self.DEVICE))

    def get_parameters(self, net, config={}):
            """현재 클라이언트 모델의 가중치를 NumPy 배열 리스트로 변환하여 반환합니다."""
            # 미분 그래프 추적을 끊고(detach), CPU로 이동 후, 안전하게 numpy 배열로 변환
            return [val.detach().cpu().numpy() for val in net.parameters()]
    def initial_global_update(self):
                self.initial_global_model = copy.deepcopy(self.net)
def make_dir(path):
    if not os.path.exists(path):
        os.mkdir(path)