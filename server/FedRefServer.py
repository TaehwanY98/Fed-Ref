from typing import Dict, List, Optional, Tuple
import flwr
from flwr.common import (
    ndarrays_to_parameters,
    parameters_to_ndarrays,
)
from flwr.common.logger import log
from flwr.server.strategy.fedavg import aggregate
from torch import nn
import numpy as np
import torch
import copy
import os
import pandas as pd
from logging import WARNING
from utils.FetsTrain import valid as fetsValid
from utils.Cinic10Train import valid as cinicValid
from utils.FEMNISTTrain import valid as FEMNISTValid
from pprint import pprint
import copy
import random

from collections import deque


class FedRef(flwr.server.strategy.FedAvg):
    def __init__(self, ref_net: nn.Module, aggregated_net: nn.Module, lossf, validLoader, args, p: int = 2, **kwargs):
        kwargs["inplace"] = False
        super().__init__(**kwargs)
        self.ref_net = ref_net
        self.aggregated_net = aggregated_net
        self.lossf = lossf
        self.validLoader = validLoader
        self.args = args
        self.p = max(1, int(p))
        self.initial_global_model = copy.deepcopy(aggregated_net)
        self.global_history: deque[List[np.ndarray]] = deque(maxlen=self.p)
        self.prev_global_loss: Optional[float] = None
        self.local_random = random.Random(self.args.seed)
        self.theta0_ref: Optional[List[np.ndarray]] = None
        self.theta0_agg: Optional[List[np.ndarray]] = None
        self.DEVICE = torch.device("cuda" if torch.cuda.is_available() and args.gpu else "cpu")

    def calculate_temporal_anchor(self) -> List[np.ndarray]:
        """슬라이딩 윈도우(ρ) 기반 시간 가중 앵커(θ^ref 표기 유지) 산출."""
        history = list(self.global_history)
        rho = len(history)
        phi = rho * (rho + 1) / 2.0
        anchor = [np.zeros_like(layer, dtype=np.float32) for layer in history[0]]
        for idx, theta_g in enumerate(history):
            weight = (idx + 1) / phi  # 최신 라운드일수록 큰 가중치
            for l, layer in enumerate(theta_g):
                anchor[l] += weight * layer.astype(np.float32)
        return [a.astype(orig.dtype) for a, orig in zip(anchor, history[0])]

    def _collect_metrics(self, results) -> Dict[str, flwr.common.Scalar]:
        if not self.fit_metrics_aggregation_fn:
            return {}
        fit_metrics = [(res.num_examples, res.metrics) for _, res in results]
        return self.fit_metrics_aggregation_fn(fit_metrics)

    def _extract_weighted_loss(self, results, client_weights: List[float]) -> float:
        losses = []
        for _, res in results:
            m = res.metrics or {}
            if "loss" in m:
                losses.append(float(m["loss"]))
            elif "train_loss" in m:
                losses.append(float(m["train_loss"]))
            else:
                log(WARNING, "Client did not return 'loss'/'train_loss' in metrics.")
                return 0.0
        return float(sum(w * l for w, l in zip(client_weights, losses)))
    
    def initial_global_update(self):
        self.initial_global_model = copy.deepcopy(self.aggregated_net)

    def warm_up(self, results):
        """웜업 기간 또는 UDP 조건 미충족 시 수행되는 기본 FedAvg 구조"""
        weights_results = [
            (parameters_to_ndarrays(fit_res.parameters), fit_res.num_examples) if not self.local_random.random() < self.args.degrade else (self.get_parameters(self.initial_global_model), fit_res.num_examples)
            for _, fit_res in results 
        ]
        aggregated_ndarrays = aggregate(weights_results)
        return aggregated_ndarrays

    def _extract_attention_vector(self,metrics: Optional[Dict]) -> Optional[np.ndarray]:
        """
        클라이언트 metrics에서 attention 요약값(A_{r,k})을 1D float32 벡터로 추출.
        - 'attn_mean' / 'attention': 스칼라, 리스트, 쉼표 구분 문자열 모두 허용
        """
        if not metrics:
            return None

        for key in ("attention", "attn_vector", "attn_mean"):
            if key not in metrics:
                continue
            val = metrics[key]
            if isinstance(val, (int, float, np.floating, np.integer)):
                return np.array([float(val)], dtype=np.float32)
            if isinstance(val, (list, tuple, np.ndarray)):
                arr = np.asarray(val, dtype=np.float32).reshape(-1)
                return arr if arr.size > 0 else None
            if isinstance(val, str):
                try:
                    arr = np.fromstring(val.strip("[]"), sep=",", dtype=np.float32)
                    return arr if arr.size > 0 else None
                except ValueError:
                    continue
        return None


    def _compute_attention_fim(self,
        results,
        client_weights: List[float],
        target_layers: List[np.ndarray],
        eps: float = 1e-6,
        fim_min: float = 0.1,
        fim_max: float = 5.0,
    ) -> List[np.ndarray]:
        """
        클라이언트 attention 요약값 {A_{r,k}}을 가중 집계해 레이어별 대각 FIM 근사치 산출.
        - attention 길이가 레이어 수와 같으면 레이어별 가중치로 매핑
        - 스칼라(길이 1)면 전역 중요도 스케일로 사용
        - 그 외 길이면 평균 정규화 후 스칼라로 축약
        """
        attns = []
        valid_w = []
        for (_, res), w in zip(results, client_weights):
            vec = self._extract_attention_vector(res.metrics)
            if vec is not None:
                attns.append(vec)
                valid_w.append(w)

        num_layers = len(target_layers)
        # attention 보고가 없으면 표준 L2(등방성 FIM = 1.0)로 폴백
        if not attns:
            return [np.ones_like(layer, dtype=np.float32) for layer in target_layers]

        # 가중치 재정규화
        w_sum = sum(valid_w) + eps
        norm_w = [w / w_sum for w in valid_w]

        # 공통 길이로 정렬 후 가중 평균: A_bar = sum_k W_k * A_{r,k}
        min_len = min(a.size for a in attns)
        agg_attn = np.zeros(min_len, dtype=np.float32)
        for w, a in zip(norm_w, attns):
            agg_attn += w * a[:min_len]

        # 안정화를 위한 양수화 및 평균 1.0 정규화 (스케일 폭발 방지)
        agg_attn = np.abs(agg_attn) + eps
        agg_attn = agg_attn / (np.mean(agg_attn) + eps)
        agg_attn = np.clip(agg_attn, fim_min, fim_max)

        # 레이어별 FIM 근사 텐서 생성 (broadcast 가능한 스칼라 가중치 형태)
        fim_diag: List[np.ndarray] = []
        if agg_attn.size == num_layers:
            for i, layer in enumerate(target_layers):
                fim_diag.append(np.float32(agg_attn[i]))
        else:
            global_importance = float(np.mean(agg_attn))
            for _ in target_layers:
                fim_diag.append(np.float32(global_importance))

        return fim_diag


    def aggregate_fit(
        self,
        server_round: int,
        results: List[Tuple[flwr.server.client_proxy.ClientProxy, flwr.common.FitRes]],
        failures: List[BaseException],
    ) -> Tuple[Optional[flwr.common.Parameters], Dict[str, flwr.common.Scalar]]:
        pprint(vars(self.args))
        if not results or (not self.accept_failures and failures):
            return None, {}

        # 1. 클라이언트 가중치(W_k) 및 가중 평균 손실값(F^g) 계산
        agg_examples = [res.num_examples for _, res in results]
        total_examples = sum(agg_examples)
        client_weights = [n / total_examples for n in agg_examples]

        client_losses = []
        for _, res in results:
            m = res.metrics or {}
            if "loss" in m:
                client_losses.append(float(m["loss"]))
            elif "train_loss" in m:
                client_losses.append(float(m["train_loss"]))
            else:
                log(WARNING, "Client did not return 'loss'/'train_loss'. Defaulting to 0.0.")
                client_losses = []
                break
        current_global_loss = (
            float(sum(w * l for w, l in zip(client_weights, client_losses)))
            if client_losses
            else 0.0
        )

        # 공통 메트릭 집계
        metrics_aggregated: Dict[str, flwr.common.Scalar] = {}
        if self.fit_metrics_aggregation_fn:
            fit_metrics = [(res.num_examples, res.metrics) for _, res in results]
            metrics_aggregated = self.fit_metrics_aggregation_fn(fit_metrics)

        # 2. 기본 FedAvg 결합 수행 (θ_{r+1}^g)
        aggregated_ndarrays = self.warm_up(results)
        self.set_parameters(self.aggregated_net, aggregated_ndarrays)
        self.initial_global_update()

        # 3. 웜업 페이즈 처리 (슬라이딩 윈도우 ρ 채우기)
        if server_round <= self.p:
            self.global_history.append(copy.deepcopy(aggregated_ndarrays))
            self.prev_global_loss = current_global_loss
            self.theta0_agg = copy.deepcopy(aggregated_ndarrays)
            metrics_aggregated["fedref_triggered"] = 0.0
            return ndarrays_to_parameters(aggregated_ndarrays), metrics_aggregated

        # 4. UDP Detection (드리프트 감지 조건: ΔF^g > δ)
        delta_F = (
            current_global_loss - self.prev_global_loss
            if self.prev_global_loss is not None
            else 0.0
        )
        if delta_F <= self.args.delta:
            self.global_history.pop(0)
            self.global_history.append(copy.deepcopy(aggregated_ndarrays))
            self.prev_global_loss = current_global_loss
            self.theta0_agg = copy.deepcopy(aggregated_ndarrays)
            metrics_aggregated["fedref_triggered"] = 0.0
            metrics_aggregated["delta_F"] = float(delta_F)
            return ndarrays_to_parameters(aggregated_ndarrays), metrics_aggregated

        # 5. Temporal Anchor(θ^ref) 및 Attention-Guided FIM 근사 계산
        ref_ndarrays = self.calculate_temporal_anchor()
        if self.theta0_ref is None:
            self.theta0_ref = copy.deepcopy(ref_ndarrays)

        # 클라이언트 attention 기반 대각 FIM 근사치 F_hat_{r+1}
        fim_diag = self._compute_attention_fim(
            results=results,
            client_weights=client_weights,
            target_layers=aggregated_ndarrays,
            fim_min=getattr(self.args, "fim_min", 0.1),
            fim_max=getattr(self.args, "fim_max", 5.0),
        )

        # Δθ_r^g 및 Δθ_r^ref 계산
        delta_theta_g = [g - t0 for g, t0 in zip(aggregated_ndarrays, self.theta0_agg)]
        delta_theta_ref = [r - t0 for r, t0 in zip(ref_ndarrays, self.theta0_ref)]

        # 6. Attention-Guided FIM 가중 Bayesian Fine-Tuning
        # reg_gradient_l = 2 * λ * F_hat_l * (Δθ_r^g - Δθ_r^ref)
        max_drift_scale = getattr(self.args, "max_drift_scale", 1.0)
        drift_scale = float(np.clip(delta_F, 0.0, max_drift_scale))

        corrected_ndarrays = []
        for g, d_g, d_ref, fim_l in zip(aggregated_ndarrays, delta_theta_g, delta_theta_ref, fim_diag):
            reg_gradient = 2.0 * self.args.lda * fim_l * (d_g - d_ref)
            correction_tensor = self.args.lr * (drift_scale * reg_gradient)
            corrected_layer = (g - correction_tensor).astype(g.dtype)
            corrected_ndarrays.append(corrected_layer)

        # 7. 차기 라운드 상태 갱신
        self.global_history.pop(0)
        self.global_history.append(copy.deepcopy(corrected_ndarrays))
        self.prev_global_loss = current_global_loss
        self.theta0_agg = copy.deepcopy(corrected_ndarrays)
        self.theta0_ref = copy.deepcopy(ref_ndarrays)

        # 디버깅/논문 분석용 지표 기록
        metrics_aggregated["fedref_triggered"] = 1.0
        metrics_aggregated["delta_F"] = float(delta_F)
        metrics_aggregated["drift_scale"] = drift_scale
        metrics_aggregated["fim_mean"] = float(np.mean([float(np.mean(f)) for f in fim_diag]))

        return ndarrays_to_parameters(corrected_ndarrays), metrics_aggregated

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
        
        self.set_parameters(self.aggregated_net, ndarrays)
        history = validF(self.aggregated_net, self.validLoader, 0, self.lossf.to(self.DEVICE), self.DEVICE, True)
        
        # 파일 저장 경로 처리
        os.makedirs(os.path.join(self.args.result_path,self.args.mode, f"degrade{self.args.degrade}", self.args.clientMode, str(self.args.seed)), exist_ok=True)
        csv_path = os.path.join(self.args.result_path, self.args.mode, f"degrade{self.args.degrade}", self.args.clientMode, str(self.args.seed), f'{self.args.mode}_{self.args.type}_lda{self.args.lda*10}_p{self.args.prime}.csv')
        
        historyframe = pd.DataFrame({k: [v] for k, v in history.items()})
        if server_round != 0 and os.path.exists(csv_path):
            old_historyframe = pd.read_csv(csv_path)
            newframe = pd.concat([old_historyframe, historyframe])
            newframe.to_csv(csv_path, index=False)
        else:
            historyframe.to_csv(csv_path, index=False)
            
        return history['loss'], {key: value for key, value in history.items() if key != "loss"}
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