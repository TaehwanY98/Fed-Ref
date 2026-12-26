## FedRef: Effective Drift Control in Heterogeneous Federated Learning via Reference Model Bayesian Fine-Tuning

### Abstract
Federated learning (FL) enables collaborative model training across distributed clients while preserving data privacy. However, data and system heterogeneity often induce unbounded drift in model updates due to uneven local steps, partial participation, and volatile update dynamics. These challenges degrade predictive performance, exacerbate catastrophic forgetting, and pull global optimization away from optimal updates. Although prior dual-drift methods (AdaBest, FedEVE, and A-FedPD) introduce client-side regularization terms, they primarily reflect only the most recent round's drift during local optimization, discarding historical drift patterns from earlier rounds. To mitigate this temporal forgetting, FedRef constructs a temporal reference anchor by computing a temporally weighted average of historical global checkpoints over a sliding window to regularize a server-side Bayesian fine-tuning prior, while leveraging client-uploaded self-attention scores to approximate curvature for MAP calibration. Through, these mechanisms mitigate catastrophic forgetting and mitigate cumulative drift over time while incurring zero client-side calibration overhead. Experiments across image classification (FEMNIST, CINIC-10) and medical image segmentation (FeTS2022) show that FedRef consistently outperforms competing baselines in accuracy, F1-score, and segmentation overlap under severe non-IID and stale-update regimes, achieving stable, high-fidelity generalization in heterogeneous FL.

### Overview of our proposed FedRef system 
<img src="./res/FedRef.png" alt="overview-fedref" width="auto"/>

### Bayesian Fine-Tuning
<img src="./res/bayesian_fine_tuning_mechanism.png" alt="overview-fedref" width="auto"/>

### Settings
| Environment set  | Settings for detail                             |
|------------------|-------------------------------------------------|
| FL framework     | Flower: a friendly federated learning framework |
| Language         | Python: 3.9.21                                  |
| Operation System | Linux 24.04 LTS                                 |
| GPU              | Nvidia RTX 4090                                 |
| Tools            | Visual studio code                              |


### Result

#### FEMNIST:
will be updated

#### CINIC-10:
will be updated

#### FeTS2022:
will be updated

### Run

Available Dataset
1. cinic10
2. femnist
3. fets * need custom data settings following: 


        ├── Folder (parameter: -cd ./Folder)
            ├── client1
            ├── client2
            ├── client3
            ├── client4
            ├── client5
            ├── client6
            ├── client7
            ├── client8
            ├── client9
            ├── client10
            ├── client11
            ├── client12
            ├── client13
            ├── client14
            ├── client15
            ├── client16
            ├── client17
            └── test1 (parameter: --data-dir ./Folder/test1)
    

Available FL Strategies
1. FedAvg (fedavg)
2. FedProx (fedprox)
3. FedOpt (fedopt)
4. FedRef (our proposed work.)
5. Adabest (adabest)
6. FedEve (fedeve)
7. A-FedPD (afedpd)

For example:

    #FedAvg
    python3 main.py -r 50 -e 3 -bs 256 -l 1e-5 -udp -1 -t femnist -m fedavg -NON 10 -g --degrade 0.0 

    #FedProx
    python3 main.py -r 50 -e 3 -bs 256 -l 1e-5 -udp -1 -t femnist -m fedprox -NON 10 -g --degrade 0.0 

    #FedRef
    python3 main.py -r 50 -e 3 -bs 256 -l 1e-5 -udp -1 -t femnist -m fedref -NON 10 -g --degrade 0.0 --lda 1e-3 --prime 5