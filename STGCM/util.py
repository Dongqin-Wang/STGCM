import os
import time
import numpy as np
from torch.utils.data import Dataset
import torch
from tqdm import tqdm

class bipartite_dataset(Dataset):
    def __init__(self, train, neg_dist, offset, num_u, num_v, K, total_groups=50, dataset_name=""):
        # 确保所有ID在有效范围内
        train['userId'] = train['userId'].clip(1, num_u)
        train['movieId'] = train['movieId'].clip(1, num_v)

        self.edge_1 = torch.tensor(train['userId'].values - 1)
        self.edge_2 = torch.tensor(train['movieId'].values - 1) + num_u
        self.edge_3 = torch.tensor(train['rating'].values) - offset
        self.neg_dist = neg_dist.to('cpu')
        self.K = K
        self.num_u = num_u
        self.num_v = num_v
        self.tot = np.arange(num_v)
        self.train = train
        self.total_groups = total_groups
        self.dataset_name = dataset_name
        # 按数据集命名的文件
        self.sample_file = f'neg_samples_{dataset_name}_{num_u}_{num_v}_{K}_{total_groups}.pt'
        self.current_group = 0

        # 加载或生成负样本
        if os.path.exists(self.sample_file):
            print(f'Loading {dataset_name} negative samples from {self.sample_file}')
            self.edge_4_tot = torch.load(self.sample_file)
        else:
            print(f'Generating {total_groups} groups for {dataset_name}...')
            self.edge_4_tot = self._generate_all_samples()
            torch.save(self.edge_4_tot, self.sample_file)
            print(f'Saved {dataset_name} samples to {self.sample_file}')

        # 初始化第一组负样本
        self.edge_4 = self.edge_4_tot[:, :, 0]

    def _generate_all_samples(self):
        st = time.time()
        edge_4_tot = torch.empty((len(self.edge_1), self.K, self.total_groups), dtype=torch.long)

        # 获取所有用户ID（包括可能没有交互的用户）
        all_users = np.arange(1, self.num_u + 1)
        train_users = set(self.train['userId'].unique())

        # 外层进度条：组生成进度
        group_pbar = tqdm(total=self.total_groups,
                          desc=f'Generating {self.dataset_name} groups',
                          position=0)

        for group_idx in range(self.total_groups):
            # 内层进度条：当前组的用户处理进度
            user_pbar = tqdm(total=len(all_users), desc=f'Group {group_idx + 1}/{self.total_groups}', position=1,
                             leave=False)

            for j in all_users:
                # 获取当前用户的正样本
                if j in train_users:
                    pos = self.train[self.train['userId'] == j]['movieId'].values - 1
                    pos = np.clip(pos, 0, self.num_v - 1)
                else:
                    pos = np.array([])

                # 获取负样本候选
                neg = np.setdiff1d(self.tot, pos) if len(pos) > 0 else self.tot
                if len(neg) == 0:
                    neg = np.arange(self.num_v)

                # 计算采样概率
                neg_dist_neg = self.neg_dist[neg].numpy()
                denominator = neg_dist_neg.sum()
                p = neg_dist_neg / denominator if denominator > 0 else np.ones(len(neg))/len(neg)
                p = np.nan_to_num(p, nan=0.0)
                p = p / p.sum()

                # 采样负样本
                if j in train_users:
                    sample_size = len(pos) * self.K
                    temp = (torch.tensor(np.random.choice(neg, sample_size, replace=True, p=p)) + self.num_u)
                    edge_4_tot[self.edge_1 == j-1, :, group_idx] = temp.view(-1, self.K)

                user_pbar.update(1)
            user_pbar.close()
            group_pbar.update(1)

        group_pbar.close()
        print(f'{self.dataset_name} samples generated in {time.time()-st:.2f}s')
        return edge_4_tot








    def switch_neg_group(self, group_idx):
        """切换到指定组的负样本"""
        if group_idx >= self.total_groups:
            raise ValueError(f"Requested group {group_idx} exceeds total groups {self.total_groups}")
        self.current_group = group_idx
        self.edge_4 = self.edge_4_tot[:, :, group_idx]

    def __len__(self):
        return len(self.edge_1)

    def __getitem__(self, idx):
        return self.edge_1[idx], self.edge_2[idx], self.edge_3[idx], self.edge_4[idx]

def deg_dist(train, num_v):
    uni, cou = np.unique(train['movieId'].values-1, return_counts=True)
    uni = np.clip(uni, 0, num_v-1)
    cou = cou ** 0.75
    deg = np.zeros(num_v)
    deg[uni] = cou
    return torch.tensor(deg)

def gen_top_k(data_class, r_hat, K=300):
    all_items = set(np.arange(1, data_class.num_v + 1))
    # tot_items = set(data_class.train['movieId']).union(set(data_class.test['movieId']))
    tot_items = set(data_class.train_set['movieId']).union(set(data_class.test_set['movieId']))
    no_items = all_items - tot_items
    tot_items = torch.tensor(list(tot_items)) - 1
    no_items = (torch.tensor(list(no_items)) - 1).long()
    r_hat[:, no_items] = -np.inf

    # for u, i in data_class.train.values[:, :-1].astype(int) - 1:
    for u, i in data_class.train_set.values[:, :-1].astype(int) - 1:
        r_hat[u, i] = -np.inf

    _, reco = torch.topk(r_hat, K)
    return reco.numpy()



