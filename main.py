from flwr.common import Context
import server.FedAvgServer as avg
import server.FedRefServer as ref
import server.FedProxServer as prox
import server.FedOptServer as opt
import server.FedEveServer as eve
import server.AdaBestSever as adabest
import server.AFedPDServer as afedpd
from server.KLD import KLDLoss
import flwr as fl
import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets
from torchvision.transforms import ToTensor, GaussianBlur, RandomApply, ToPILImage
from torchvision.transforms.v2 import GaussianNoise

# from torchvision.transforms import Compose, ToTensor, 
from utils import parser
import utils.FetsTrain as fets
import utils.Cinic10Train as cinic
import utils.FEMNISTTrain as femnist
from utils.CustomDataset import *
from Network.CNN import *
from Network.Resnet import *
from Network.Unet import *
from Network.Loss import *
from Network.Mobilenet import *
from Network.Transformer import *
from clients import client, clientProxy, clientOpt, clientRef, clientAdaBest, clientFedEve, clientAFedPD
import os
from torch.optim import SGD
import segmentation_models_pytorch as smp
import warnings
import datasets
import copy

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
torch.set_num_threads(1)

args = parser.Simulationparser()
fets.set_seeds(args)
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

class CustomFocalDiceLoss(nn.Module):
    def __init__(self, dice_ratio:float, focal_ratio:float, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.dice_ratio=dice_ratio
        self.focal_ratio=focal_ratio
    def forward(self, x, y):
        return self.dice_ratio*diceLoss.to(DEVICE)(x, y) + self.focal_ratio*focalLoss.to(DEVICE)(x, y)
    
if args.mode !="fedref":
    if args.type == "fets":
        net = FedRefSwinUNETR(4, 5, img_size=(64,64,64))
    if args.type == "femnist":
        net = FedRefSwinClassifier(outdim=62, pretrained=False)
    if args.type == "cinic10":
        net = FedRefSwinClassifier(outdim=10, pretrained=False)
    net.to(DEVICE)
    
elif args.mode =="fedref":
    if args.type == "fets":
        aggregated_net = FedRefSwinUNETR(4, 5, img_size=(64,64,64))
        aggregated_net.to(DEVICE)
        ref_net = FedRefSwinUNETR(4, 5, img_size=(64,64,64))
        ref_net.to(DEVICE)
    elif args.type == "cinic10":
        aggregated_net = FedRefSwinClassifier(outdim=10, pretrained=False)
        aggregated_net.to(DEVICE)
        ref_net = FedRefSwinClassifier(outdim=10, pretrained=False)
        ref_net.to(DEVICE)
    elif args.type == "femnist":
        aggregated_net = FedRefSwinClassifier(outdim=62, pretrained=False)
        aggregated_net.to(DEVICE)
        ref_net = FedRefSwinClassifier(outdim=62, pretrained=False)
        ref_net.to(DEVICE)
 

if args.type == "fets":
    lossf = CustomFocalDiceLoss(dice_ratio=0.6, focal_ratio=0.4).to(DEVICE)
elif args.type == "femnist":
    lossf = AsymmetricLoss(gamma_pos=1, gamma_neg=4).to(DEVICE)
elif args.type == "cinic10":
    lossf = AsymmetricLoss(gamma_pos=1, gamma_neg=4).to(DEVICE)


if args.type == "fets":
    if args.data_dir is None:
        pass
    else:
        valid_set = Fets2022(args.data_dir, args.degrade)
        validLoader = DataLoader(valid_set, args.batch_size, shuffle=False, collate_fn = lambda x: x)

elif args.type == "femnist":
    Femnist = datasets.load_dataset("flwrlabs/femnist")
    data_set = Femnist["train"]
    data_set = data_set.train_test_split(test_size=0.1, seed=args.seed)
    validLoader = data_set["test"].shuffle(args.seed).to_iterable_dataset().batch(args.batch_size)
    data_set = data_set["train"]
    info = {"num_samples": data_set.to_pandas()["hsf_id"].value_counts().sort_index()}

elif args.type == "cinic10":
    CINIC10 = datasets.load_dataset("flwrlabs/cinic10")
    # data_set = CINIC10["train"].map(CustomTransform, batched=True, batch_size=args.batch_size, num_proc=1, with_rank=True)
    data_set = CINIC10["train"]
    validLoader = CINIC10["test"].shuffle(args.seed).to_iterable_dataset().batch(args.batch_size)
    info = {"num_samples": [9000]*10}


if args.type == "fets":
    client_dirs = [os.path.join(args.client_dir, f"client{num}") for num in range(1, 17)]
elif args.type == "femnist":
    dataset_partions = [data_set.skip(sum(info["num_samples"].values[:idx])).take(id).to_iterable_dataset() if idx!=0 else data_set.take(id).to_iterable_dataset() for idx, id in enumerate(info["num_samples"].values)]
elif args.type == "cinic10":
    dataset_partions = [data_set.shuffle(args.seed).skip(sum(info["num_samples"][:idx])).take(id).to_iterable_dataset() if idx!=0 else data_set.shuffle(args.seed).take(id).to_iterable_dataset() for idx, id in enumerate(info["num_samples"])]

global_random = random.Random(args.seed)

def client_fn(cid: str):
    if global_random.random() < args.degrade:
        learning_rates = [1e-4, 4e-4, 1e-3]
        args.lr = learning_rates[global_random.randint(0, 2)]
    if args.type == "fets":
        id = int(cid) % 15
        trainset = Fets2022(client_dirs[id])
        train_loader = DataLoader(trainset, args.batch_size, shuffle=True, collate_fn=lambda x:x)
        length = len(train_loader)
        trainF = fets.train
        validF = fets.valid
    elif args.type == "femnist":
        id = int(cid) % 7
        length = int(info["num_samples"].iloc[id] // args.batch_size)
        train_loader = dataset_partions[id].shuffle(buffer_size=1000, seed=args.seed).batch(args.batch_size)
        trainF = femnist.train
        validF = femnist.valid
    elif args.type == "cinic10":
        id = int(cid) % 10
        length = int(info["num_samples"][id] // args.batch_size)
        train_loader = dataset_partions[id].shuffle(seed=args.seed, buffer_size=1000).batch(args.batch_size)
        trainF = cinic.train
        validF = cinic.valid
    if args.mode == "fedref":
        net_instance = copy.deepcopy(aggregated_net)
        return clientRef.CustomNumpyClient(cid, net_instance, train_loader, length, args.epoch, lossf, SGD(net_instance.parameters(), args.lr), DEVICE, args, trainF, validF).to_client()
    elif args.mode == "fedavg":
        net_instance = copy.deepcopy(net)
        return client.CustomNumpyClient(net_instance, train_loader, length, args.epoch, lossf, SGD(net_instance.parameters(), args.lr), DEVICE, args, trainF, validF).to_client()
    elif args.mode == "fedprox":
        net_instance = copy.deepcopy(net)
        return clientProxy.CustomNumpyClient(net_instance, train_loader, length,args.epoch, lossf, SGD(net_instance.parameters(), args.lr), DEVICE, args, trainF, validF).to_client()
    elif args.mode == "fedopt":
        net_instance = copy.deepcopy(net)
        return clientOpt.CustomNumpyClient(net_instance, train_loader, length,args.epoch, lossf, SGD(net_instance.parameters(), args.lr), DEVICE, args, trainF, validF).to_client()
    elif args.mode == "adabest":
        net_instance = copy.deepcopy(net)
        return clientAdaBest.CustomNumpyClient(cid, net_instance, train_loader, length,args.epoch, lossf, SGD(net_instance.parameters(), args.lr), DEVICE, args, trainF, validF).to_client()
    elif args.mode == "fedeve":
        net_instance = copy.deepcopy(net)
        return clientFedEve.CustomNumpyClient(cid, net_instance, train_loader, length,args.epoch, lossf, SGD(net_instance.parameters(), args.lr), DEVICE, args, trainF, validF).to_client()
    elif args.mode == "afedpd":
        net_instance = copy.deepcopy(net)
        return clientAFedPD.CustomNumpyClient(cid, net_instance, train_loader, length,args.epoch, lossf, SGD(net_instance.parameters(), args.lr), DEVICE, args, trainF, validF).to_client()
    else:
        raise ValueError(f"Unknown mode: {args.mode}. Please choose from ['fedavg', 'fedref', 'fedprox', 'fedopt', 'adabest', 'fedeve'].")
    

if __name__ =="__main__":
    warnings.filterwarnings("ignore")
    fets.make_model_folder(f"./Models/{args.version}")
    if args.type == "fets":
        server_eval_loss = KLDLoss(num_classes=5)
    elif args.type == "cinic10":
        server_eval_loss = KLDLoss(num_classes=10)
    elif args.type == "femnist":
        server_eval_loss = KLDLoss(num_classes=62)
    if args.mode =="fedavg":
        strategy = avg.FedAvg(net, server_eval_loss, validLoader, args, inplace=True, evaluate_fn=lambda p, c: c,  min_fit_clients=args.numberOfNodes, min_available_clients=args.numberOfNodes, min_evaluate_clients=args.numberOfNodes)
    elif args.mode =="fedref":
        strategy = ref.FedRef(ref_net, aggregated_net, server_eval_loss, validLoader, args, args.prime,evaluate_fn=lambda p, c: c, inplace=False, min_fit_clients=args.numberOfNodes, min_available_clients=args.numberOfNodes, min_evaluate_clients=args.numberOfNodes)
    elif args.mode =="fedprox":
        strategy = prox.FedProx(net, server_eval_loss, validLoader, args, proximal_mu=0.5, evaluate_fn=lambda p, c: c,inplace=False, min_fit_clients=args.numberOfNodes, min_available_clients=args.numberOfNodes, min_evaluate_clients=args.numberOfNodes)
    elif args.mode =="fedopt":
        strategy = opt.FedOpt(net, server_eval_loss, validLoader, args, initial_parameters=[layer.cpu().detach().numpy() for layer in net.parameters()], min_fit_clients=args.numberOfNodes, min_available_clients=args.numberOfNodes, min_evaluate_clients=args.numberOfNodes, evaluate_fn=lambda p, c: c, eta=1e-2, beta_1=0.9, beta_2=0.99, tau=1e-4)
    elif args.mode == "adabest":
        strategy = adabest.AdaBest(net, server_eval_loss, validLoader, args,evaluate_fn=lambda p, c: c, min_fit_clients=args.numberOfNodes, min_available_clients=args.numberOfNodes, min_evaluate_clients=args.numberOfNodes)
    elif args.mode == "fedeve":
        strategy = eve.FedEve(net, server_eval_loss, validLoader, args, evaluate_fn=lambda p, c: c, min_fit_clients=args.numberOfNodes, min_available_clients=args.numberOfNodes, min_evaluate_clients=args.numberOfNodes)
    elif args.mode == "afedpd":
        strategy = afedpd.A_FedPD(net, server_eval_loss, validLoader, args, evaluate_fn=lambda p, c: c,  min_fit_clients=args.numberOfNodes, min_available_clients=args.numberOfNodes, min_evaluate_clients=args.numberOfNodes)
    else:
        raise ValueError(f"Unknown mode: {args.mode}. Please choose from ['fedavg', 'fedref', 'fedprox', 'fedopt', 'adabest', 'fedeve'].")
    
    def server_fn(context):
        return fl.server.ServerAppComponents(strategy= strategy, config=fl.server.ServerConfig(args.round))
    
    if args.gpu:
        fl.simulation.run_simulation(
     client_app= fl.client.ClientApp(client_fn=client_fn),
     server_app= fl.server.ServerApp(server_fn=server_fn),
     num_supernodes= args.numberOfNodes,
     backend_config={"client_resources": {"num_cpus": 1.0 , "num_gpus": 1}},
     verbose_logging=False
    )
    else:
        fl.simulation.run_simulation(
     client_app= fl.client.ClientApp(client_fn=client_fn),
     server_app= fl.server.ServerApp(server_fn=server_fn),
     num_supernodes= args.numberOfNodes,
     backend_config={"client_resources": {"num_cpus": 1.0, "num_gpus": 0}},
     verbose_logging=False
    )
    