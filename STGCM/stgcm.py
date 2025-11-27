import torch
from torch import nn
from torch_geometric.data import Data
from convols import LightGConv
from torch_geometric.nn import HeteroConv, GATConv, AGNNConv
import torch.nn.functional as F


class STGCM(nn.Module):
    def __init__(self, train, num_u, num_v, offset, p_layers, n_layers,o_layers, dim, reg,
                 device=torch.device("cuda:0" if torch.cuda.is_available() else "cpu")):
        super(STGCM, self).__init__()
        self.M = num_u
        self.N = num_v
        self.p_layers = p_layers
        self.n_layers = n_layers
        self.o_layers = o_layers
        self.device = device
        self.reg = reg
        self.embed_dim = dim

        # 构造原始图的边索引
        edge_user_all = torch.clamp(torch.tensor(train['userId'].values - 1), 0, num_u - 1).to(device)
        edge_item_all = torch.clamp(torch.tensor(train['movieId'].values - 1), 0, num_v - 1).to(device) + self.M
        edge_all = torch.stack((
            torch.cat((edge_user_all, edge_item_all), 0),
            torch.cat((edge_item_all, edge_user_all), 0)
        ), 0).to(device)
        self.data_orig = Data(edge_index=edge_all)

        # 构造正图的边索引
        pos_mask = train['rating'] >= offset
        if pos_mask.sum() == 0:
            max_rating = train['rating'].max()
            min_rating = train['rating'].min()
            raise ValueError(f"No positive samples found! Rating range: {min_rating}-{max_rating}, offset: {offset}")

        edge_user = torch.clamp(torch.tensor(train[pos_mask]['userId'].values - 1), 0, num_u - 1).to(device)
        edge_item_global = torch.clamp(torch.tensor(train[pos_mask]['movieId'].values - 1), 0, num_v - 1).to(
            device) + self.M
        edge_ = torch.stack((
            torch.cat((edge_user, edge_item_global), 0),
            torch.cat((edge_item_global, edge_user), 0)
        ), 0).to(device)
        self.data_p = Data(edge_index=edge_)

        # 构造负图的边索引
        self.n_edge_user = torch.clamp(torch.tensor(train['userId'].values - 1), 0, num_u - 1).to(device)
        self.n_edge_item_local = torch.clamp(torch.tensor(train['movieId'].values - 1), 0, num_v - 1).to(device)

        # 初始化嵌入
        self.E = nn.Parameter(torch.empty(self.M + self.N, dim))
        nn.init.xavier_normal_(self.E.data)
        self.E2 = nn.Parameter(torch.empty(self.M + self.N, dim))
        nn.init.xavier_normal_(self.E2.data)
        self.E_orig = nn.Parameter(torch.empty(self.M + self.N, dim))
        nn.init.xavier_normal_(self.E_orig.data)

        # 初始化用户和物品嵌入
        self.user_emb = nn.Parameter(torch.empty(self.M, dim))
        nn.init.xavier_normal_(self.user_emb)
        self.item_emb = nn.Parameter(torch.empty(self.N, dim))
        nn.init.xavier_normal_(self.item_emb)

        # 原始图卷积
        self.orig_convs = nn.ModuleList()
        for _ in range(o_layers):
            self.orig_convs.append(AGNNConv(requires_grad=True, add_self_loops=True))

        # 正图卷积
        self.convs = nn.ModuleList()
        for _ in range(p_layers):
            self.convs.append(LightGConv())

        # 负图卷积
        self.negative_convs = nn.ModuleList()
        for _ in range(n_layers):
            conv = HeteroConv({
                ('user', 'edge_', 'item'): GATConv(dim, dim, add_self_loops=False),
                ('item', 'edge_', 'user'): GATConv(dim, dim, add_self_loops=False)
            }, aggr='mean')
            self.negative_convs.append(conv.to(device))

        # 注意力机制
        self.attn = nn.Linear(dim, dim)
        nn.init.xavier_normal_(self.attn.weight)
        self.q = nn.Linear(dim, 1, bias=False)
        nn.init.xavier_normal_(self.q.weight)
        self.attn_softmax = nn.Softmax(dim=1)



    def aggregate(self):
        # 生成z_o（原始图）
        z_o = self.E_orig
        for conv in self.orig_convs:
            z_o = conv(z_o, self.data_orig.edge_index)

        # 生成z_p（正图）
        B = [self.E]
        x = self.convs[0](self.E, self.data_p.edge_index)
        B.append(x)
        for i in range(1, self.p_layers):
            x = self.convs[i](x, self.data_p.edge_index)
            B.append(x)
        z_p = sum(B) / len(B)

        # 生成z_n（负图）
        x_dict = {
            'user': self.user_emb,
            'item': self.item_emb
        }
        edge_index_dict = {
            ('user', 'edge_', 'item'): torch.stack([
                self.n_edge_user,
                self.n_edge_item_local
            ]),
            ('item', 'edge_', 'user'): torch.stack([
                self.n_edge_item_local,
                self.n_edge_user
            ])
        }

        for conv in self.negative_convs:
            x_dict = conv(x_dict, edge_index_dict)
            x_dict['user'] = F.relu(x_dict['user'])
            x_dict['item'] = F.relu(x_dict['item'])

        z_n = torch.cat([x_dict['user'], x_dict['item']], dim=0)

        # 注意力融合
        q_p = self.q(F.dropout(torch.tanh(self.attn(z_o)), p=0.7, training=self.training))
        k_p = self.q(F.dropout(torch.tanh(self.attn(z_p)), p=0.7, training=self.training))
        alpha_p = self.attn_softmax(torch.cat([q_p, k_p], dim=1))
        z_p_new = alpha_p[:, 0].view(-1, 1) * z_o + alpha_p[:, 1].view(-1, 1) * z_p

        q_n = self.q(F.dropout(torch.tanh(self.attn(z_o)), p=0.7, training=self.training))
        k_n = self.q(F.dropout(torch.tanh(self.attn(z_n)), p=0.7, training=self.training))
        alpha_n = self.attn_softmax(torch.cat([q_n, k_n], dim=1))
        z_n_new = alpha_n[:, 0].view(-1, 1) * z_o + alpha_n[:, 1].view(-1, 1) * z_n

        w_p_new = self.q(F.dropout(torch.tanh(self.attn(z_p_new)), p=0.7, training=self.training))
        w_n_new = self.q(F.dropout(torch.tanh(self.attn(z_n_new)), p=0.7, training=self.training))
        alpha_final = self.attn_softmax(torch.cat([w_p_new, w_n_new], dim=1))
        Z = alpha_final[:, 0].view(-1, 1) * z_p_new + alpha_final[:, 1].view(-1, 1) * z_n_new

        return Z


    def forward(self, u, v, w, negs, device):
        u = u.to(device)
        v = v.to(device)
        w = w.to(device)
        negs = negs.to(device)

        # 确保索引在有效范围内
        u = torch.clamp(u, 0, self.M - 1)
        v = torch.clamp(v, self.M, self.M + self.N - 1)
        negs = torch.clamp(negs, self.M, self.M + self.N - 1)

        emb = self.aggregate()
        u_ = emb[u]
        v_ = emb[v]
        n_ = emb[negs]
        w_ = w

        positive = torch.mul(u_, v_)
        negative = torch.mul(u_.view(len(u_), 1, self.embed_dim), n_)

        sBPR_loss = F.logsigmoid(
            ((-1 / 2 * torch.sign(w_) + 3 / 2)).view(len(u_), 1) * positive.sum(dim=1).view(len(u_), 1) -
            negative.sum(dim=2)
        ).sum(dim=1)

        reg_loss = u_.norm(dim=1).pow(2).sum() + v_.norm(dim=1).pow(2).sum() + n_.norm(dim=2).pow(2).sum()
        total_loss = -torch.sum(sBPR_loss) + self.reg * reg_loss
        return total_loss






