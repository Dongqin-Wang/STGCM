import time
import torch
from torch.utils.data import DataLoader
from torch import optim
from tqdm import tqdm
from evaluator import evaluator as ev
from util import bipartite_dataset, deg_dist, gen_top_k
from data_loader import Data_loader
from stgcm import STGCM
import argparse
from copy import deepcopy
import numpy as np


class EarlyStopping:
    def __init__(self, patience=10, delta=0.001, metric='nDCG@10', mode='max', verbose=True):
        self.patience = patience
        self.delta = delta
        self.metric = metric
        self.mode = mode
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.best_epoch = 0
        self.best_state_dict = None

    def __call__(self, current_score, epoch, model):
        if self.best_score is None:
            self.best_score = current_score
            self.best_epoch = epoch
            self.best_state_dict = deepcopy(model.state_dict())
            if self.verbose:
                print(f'Initial best {self.metric}: {self.best_score:.4f}')
        elif ((self.mode == 'max' and current_score <= self.best_score + self.delta) or
              (self.mode == 'min' and current_score >= self.best_score - self.delta)):
            self.counter += 1
            if self.verbose:
                print(f'EarlyStopping counter: {self.counter}/{self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = current_score
            self.best_epoch = epoch
            self.best_state_dict = deepcopy(model.state_dict())
            self.counter = 0
            if self.verbose:
                print(f'New best {self.metric}: {self.best_score:.4f} at epoch {epoch}')


def main(args):
    # 初始化设置
    torch.manual_seed(42)
    np.random.seed(42)

    # 数据加载
    data_class = Data_loader(args.dataset, args.version)
    print('Data loading...')
    train, test = data_class.data_load()

    # 检查数据是否加载正确
    print(f"Train set size: {len(train)}, Test set size: {len(test)}")
    print(f"Positive samples in train: {len(train[train['rating'] >= args.offset])}")
    print(f"Positive samples in test: {len(test[test['rating'] >= args.offset])}")

    if len(train[train['rating'] >= args.offset]) == 0:
        raise ValueError("No positive samples in training set! Check your offset value.")

    # 负采样分布
    print('Generating negative candidates...')
    neg_dist = deg_dist(train, data_class.num_v)

    # 设备设置
    device = torch.device("cuda:5" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 模型初始化
    model = STGCM(
        train, data_class.num_u, data_class.num_v,
        offset=args.offset, p_layers=args.p_layers,
        dim=args.dim, device=device, reg=args.reg,
      n_layers=args.n_layers,
        o_layers=args.o_layers
    ).to(device)

    # 检查模型参数
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total model parameters: {total_params}")

    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', patience=1, factor=0.5, verbose=True)

    # 早停机制
    early_stopping = EarlyStopping(
        patience=3,
        delta=0.001,
        metric='nDCG@10',
        mode='max'
    )

    # 数据集初始化
    print("\nPreparing dataset...")
    training_dataset = bipartite_dataset(
        train, neg_dist, args.offset,
        data_class.num_u, data_class.num_v, args.K,
        total_groups=50,
        dataset_name=args.dataset
    )

    # 训练循环
    print(f"\nTraining on {device}...")
    model.train()

    for epoch in range(1, args.epoch + 1):
        epoch_start = time.time()

        # 每20个epoch切换负样本组
        if epoch % 20 == 1:
            group_idx = (epoch - 1) // 20
            if group_idx < 50:
                training_dataset.switch_neg_group(group_idx)
                print(f"\nSwitched to negative sample group {group_idx}")
            else:
                raise ValueError("Exceeded pre-generated 50 sample groups!")

        # 训练步骤
        ds = DataLoader(training_dataset, batch_size=args.batch_size, shuffle=True)
        pbar = tqdm(ds, desc=f'Epoch {epoch}/{args.epoch}', position=0)

        total_loss = 0
        for u, v, w, negs in pbar:
            optimizer.zero_grad()
            loss = model(u, v, w, negs, device)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            pbar.set_postfix({'loss': loss.item()})

        # 每20个epoch评估
        if epoch % 20 == 0:
            model.eval()
            with torch.no_grad():
                # 生成推荐
                emb = model.aggregate()
                emb_u, emb_v = torch.split(emb, [data_class.num_u, data_class.num_v])
                r_hat = emb_u.cpu().mm(emb_v.cpu().t())

                # 确保没有推荐训练集中的物品
                reco = gen_top_k(data_class, r_hat)

                # 评估
                evaluator = ev(data_class, reco, args)
                evaluator.precision_and_recall()
                evaluator.normalized_DCG()

                print("\n" + "=" * 80)
                print(" /* Recommendation Accuracy */")
                print('Precision@N:', evaluator.p['total'][evaluator.N - 1])
                print('Recall@N:', evaluator.r['total'][evaluator.N - 1])
                print('nDCG@N:', evaluator.nDCG['total'][evaluator.N - 1])
                print("=" * 80 + "\n")

                # 早停检查
                current_score = evaluator.nDCG['total'][2]  # N=[1,5,10,15,20]
                early_stopping(current_score, epoch, model)
                scheduler.step(current_score)

                if early_stopping.early_stop:
                    print(f"Early stopping triggered at epoch {epoch}!")
                    print(f"Best nDCG@10: {early_stopping.best_score:.4f} at epoch {early_stopping.best_epoch}")
                    model.load_state_dict(early_stopping.best_state_dict)
                    break

            model.train()

    print(f"\nTraining completed")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='ml-1m', help="Dataset name")
    parser.add_argument('--version', type=int, default=1, help="Dataset version")
    parser.add_argument('--batch_size', type=int, default=1024, help="Batch size")
    parser.add_argument('--dim', type=int, default=64, help="Embedding dimension")
    parser.add_argument('--lr', type=float, default=5e-3, help="Learning rate")
    parser.add_argument('--offset', type=float, default=3.5, help="Rating threshold")
    parser.add_argument('--K', type=int, default=40, help="Negative samples per positive")
    parser.add_argument('--p_layers', type=int, default=4, help="Number of positive graph GNN layers")
    parser.add_argument('--n_layers', type=int, default=5, help="Number of negative graph GNN layers")
    parser.add_argument('--o_layers', type=int, default=4, help="Number of original graph GNN layers")
    parser.add_argument('--epoch', type=int, default=1000, help="Total epochs")
    parser.add_argument('--reg', type=float, default=0.1, help="Regularization coefficient")
    args = parser.parse_args()

    # 打印参数
    print("=" * 50)
    print("Training Configuration:")
    for arg in vars(args):
        print(f"{arg}: {getattr(args, arg)}")
    print("=" * 50)

    main(args)







