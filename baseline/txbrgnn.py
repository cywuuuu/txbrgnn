
import time

import dgl
import torch
from torch import nn, optim
import torch.nn.functional as F

from baseline.grec_conv import GRecConv
import task_dataloader

device = 'cuda' if torch.cuda.is_available() else 'cpu'


    
class TxBrGNN(nn.Module):
    def __init__(self, tasks, hidden_dim=64, sim_dict=None, graph_dict=None, edge_dropout=0.3, n_layers=2, use_text_emb=True, use_id_emb=True, use_aug_graph=True, alpha=0.1, use_complex_mlp=False, aug_graph_name="aggr", device='cuda'):
        super(TxBrGNN, self).__init__()
        self.domain_id_map = dict()
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.latent_dim = hidden_dim
        self.n_layers = n_layers
        self.domains = tasks
        self.sim_dict = sim_dict
        self.f = nn.Sigmoid()
        self.use_complex_mlp = use_complex_mlp
        self.total_user_num = task_dataloader.get_num_for_domain(task_dataloader.DOMAIN_TOTAL_USER_ID_DICT, tasks)
        self.total_item_num = task_dataloader.get_num_for_domain(task_dataloader.DOMAIN_TOTAL_ITEM_ID_DICT, tasks)
        self.aggr_user = torch.nn.Embedding(
            num_embeddings=self.total_user_num, embedding_dim=hidden_dim // 2)
        self.aggr_item = torch.nn.Embedding(
            num_embeddings=self.total_item_num, embedding_dim=hidden_dim // 2)
        nn.init.normal_(self.aggr_user.weight, std=0.1)
        nn.init.normal_(self.aggr_item.weight, std=0.1)
        self.conv = GRecConv(layer=self.n_layers, alpha=alpha, edge_drop=edge_dropout)
        user_embList = []
        item_embList = []
        map_func = dict()
        
        for i, task in enumerate(tasks):
            self.domain_id_map[task] = i
            map_func[task] = nn.Linear(hidden_dim // 2, hidden_dim // 2, bias=False)
            user_embList.append(torch.nn.Embedding(
                num_embeddings=len(task_dataloader.USER_DICT[task]), embedding_dim=hidden_dim // 2))
            item_embList.append(torch.nn.Embedding(
                num_embeddings=len(task_dataloader.ITEM_DICT[task]), embedding_dim=hidden_dim // 2))
            nn.init.normal_(user_embList[i].weight, std=0.1)
            nn.init.normal_(item_embList[i].weight, std=0.1)
        self.map_func = nn.ModuleDict(map_func)
        self.embedding_user = nn.ModuleList(user_embList)
        self.embedding_item = nn.ModuleList(item_embList)
        self.edge_dropout = edge_dropout
        self.graph_dict = graph_dict
        self.cos_fn = nn.CosineSimilarity()
        self.dis_fn = nn.PairwiseDistance(p=2)
        self.ablation = False
        self.device = device

        self.total_user_text_tensor = task_dataloader.total_user_text_tensor.float().to(self.device)
        self.total_item_text_tensor = task_dataloader.total_item_text_tensor.float().to(self.device)
        self.text_tensor_dim = self.total_user_text_tensor.shape[1]
        self.text_emb_dim = hidden_dim // 2 
        self.user_text_inter_mlp = self.gen_mlp(hidden_dim)    
        self.item_text_inter_mlp = self.gen_mlp(hidden_dim)
        
        self.domain_item_text_mlp = dict()
        for task in tasks:
            self.domain_item_text_mlp[task] = self.gen_mlp(hidden_dim)
        
        self.domain_user_text_mlp = dict()
        for task in tasks:
            self.domain_user_text_mlp[task] = self.gen_mlp(hidden_dim)
        
        self.domain_user_text_tensor = dict()
        for task, tensor in task_dataloader.domain_user_text_tensor.items():
            self.domain_user_text_tensor[task] = tensor.float().to(self.device)
        
        self.domain_item_text_tensor = dict()
        for task, tensor in task_dataloader.domain_item_text_tensor.items():
            self.domain_item_text_tensor[task] = tensor.float().to(self.device)
        
        self.map_func = nn.ModuleDict(map_func)
        self.embedding_user = nn.ModuleList(user_embList)
        self.embedding_item = nn.ModuleList(item_embList)
        self.use_text_emb = use_text_emb
        self.use_id_emb = use_id_emb
        self.use_aug_graph = use_aug_graph
        self.migrate_graph_name = aug_graph_name
        print("Use text embedding: ", self.use_text_emb)
        print("Use ID embedding: ", self.use_id_emb)
        print("Use augmented graph: ", self.use_aug_graph)
        print("Use complex MLP: ", self.use_complex_mlp)
        print("aug_graph_name:", self.migrate_graph_name)
    def gen_mlp(self, hidden_dim):
        if self.use_complex_mlp:
            return nn.Sequential(
                nn.Linear(self.text_tensor_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),  # 添加批标准化
                nn.LeakyReLU(),                  # 可以替换为 nn.LeakyReLU() 或 nn.GELU()
                nn.Dropout(0.1),            # 添加 Dropout 层，防止过拟合
                nn.Linear(hidden_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),  # 再次批标准化
                nn.LeakyReLU(),
                nn.Dropout(0.1),            # 再次 Dropout
                nn.Linear(hidden_dim, self.text_emb_dim)
            ).to(self.device)
        else:
            return nn.Sequential(
                    nn.Linear(self.text_tensor_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Linear(hidden_dim, self.text_emb_dim)
                ).to(self.device)

    
    def migrate(self, task_all, new_tasks, total_sim_graph, global_sim_graph):
        pass

    def reinit_with_new_domain(self, pretrain_tasks, new_tasks, similarity_matrix=None, graph_dict=None):
        self.graph_dict = graph_dict
        self.total_user_text_tensor = task_dataloader.total_user_text_tensor.float().to(self.device)
        self.total_item_text_tensor = task_dataloader.total_item_text_tensor.float().to(self.device)
        new_total_user_count = len(task_dataloader.TOTAL_USER_ID_DICT)
        new_total_item_count = len(task_dataloader.TOTAL_ITEM_ID_DICT)
        task_all = pretrain_tasks + new_tasks
        
        hidden_dim = self.latent_dim
        
        # 如果没有提供 similarity_matrix，默认每个任务的相似度都相等
        
        domain_similarity_matrix = {new_task: {task: 1 for task in pretrain_tasks} for new_task in new_tasks}
        
        # 计算带有相似度加权的 MLP 初始化参数
        def get_similarity_weighted_weights(mlp_dict, pretrain_tasks, new_task, similarity_matrix):
            weighted_weights = {}
            total_similarity = 0
            
            for i, task in enumerate(pretrain_tasks):
                similarity = similarity_matrix[new_task][task]
                total_similarity += similarity
                
                # 遍历每个 pretrain_task 的 MLP
                for name, layer in mlp_dict[task].named_children():
                    if isinstance(layer, nn.Linear):
                        task_weights = layer.weight.data
                        
                        if name not in weighted_weights:
                            weighted_weights[name] = similarity * task_weights.clone()
                        else:
                            weighted_weights[name] += similarity * task_weights
            
            # 归一化权重
            for name in weighted_weights:
                weighted_weights[name] /= total_similarity
            
            return weighted_weights

        
        # 初始化 user_text_inter_mlp 和 item_text_inter_mlp
        for task in new_tasks:
            # 获取相似度加权后的权重
            weighted_user_weights = get_similarity_weighted_weights(self.domain_user_text_mlp, pretrain_tasks, task, domain_similarity_matrix)
            weighted_item_weights = get_similarity_weighted_weights(self.domain_item_text_mlp, pretrain_tasks, task, domain_similarity_matrix)

            # 初始化新的 MLP
            self.domain_item_text_mlp[task] = self.gen_mlp(hidden_dim)

            self.domain_user_text_mlp[task] = self.gen_mlp(hidden_dim)

            # 遍历所有层并手动设置权重为加权平均值
            for name, layer in self.domain_item_text_mlp[task].named_children():
                if isinstance(layer, nn.Linear) and name in weighted_item_weights:
                    layer.weight.data.copy_(weighted_item_weights[name])

            for name, layer in self.domain_user_text_mlp[task].named_children():
                if isinstance(layer, nn.Linear) and name in weighted_user_weights:
                    layer.weight.data.copy_(weighted_user_weights[name])

            for task, tensor in task_dataloader.domain_user_text_tensor.items():
                if task in new_tasks:
                    self.domain_user_text_tensor[task] = tensor.float().to(self.device)
            

            for task, tensor in task_dataloader.domain_item_text_tensor.items():
                if task in new_tasks:
                    self.domain_item_text_tensor[task] = tensor.float().to(self.device)

            
            self.domains = task_all
            total_sim_graph = self.graph_dict[self.migrate_graph_name]
            total_sim_graph_directed = self.graph_dict["aggr_directed"]
            self.aggr_user = self.expand_embedding_layer(self.aggr_user, new_total_user_count)
            self.aggr_item = self.expand_embedding_layer(self.aggr_item, new_total_item_count)
            
            total_user_embeddings = self.aggr_user.weight.data.to(self.device)
            total_item_embeddings = self.aggr_item.weight.data.to(self.device)
            total_user_num = len(task_dataloader.TOTAL_USER_ID_DICT)
            total_item_num = len(task_dataloader.TOTAL_ITEM_ID_DICT)
            

            embedding_dim = self.latent_dim // 2

            for i, task in enumerate(task_all):
                if task in new_tasks:
                    self.domain_id_map[task] = i
                    self.map_func[task] = nn.Linear(self.latent_dim // 2, self.latent_dim // 2, bias=False, device=self.device)
                    self.embedding_user.append(torch.nn.Embedding(
                        num_embeddings=len(task_dataloader.USER_DICT[task]), embedding_dim=self.latent_dim // 2 , device=self.device))
                    self.embedding_item.append(torch.nn.Embedding(
                        num_embeddings=len(task_dataloader.ITEM_DICT[task]), embedding_dim=self.latent_dim // 2, device=self.device))
                
            total_embeddings = torch.cat([total_user_embeddings, total_item_embeddings], dim=0)
            total_propagated_embeddings = self.conv(total_sim_graph, total_embeddings)
            total_propagated_user_emb, total_propagated_item_emb = torch.split(total_propagated_embeddings, [total_user_num, total_item_num])
            self.aggr_user = torch.nn.Embedding.from_pretrained(total_propagated_user_emb, freeze=False)
            self.aggr_item = torch.nn.Embedding.from_pretrained(total_propagated_item_emb, freeze=False)
            global_user_num = task_dataloader.global_user_num
            global_item_num = task_dataloader.global_item_num
            # TODO 改成有向图
            global_sim_graph = self.graph_dict["global_sim"]
            global_sim_graph_directed = self.graph_dict["global_sim_directed"]
            global_user_num = task_dataloader.global_user_num
            global_item_num = task_dataloader.global_item_num
            global_user_embeddings = torch.zeros(global_user_num, embedding_dim).to(self.device)
            global_item_embeddings = torch.zeros(global_item_num, embedding_dim).to(self.device)
            for domain in task_all:

                domain_user_embeddings = self.embedding_user[self.domain_id_map[domain]].weight.data.to(self.device)
                domain_item_embeddings = self.embedding_item[self.domain_id_map[domain]].weight.data.to(self.device)

                global_user_embeddings, global_item_embeddings = self.domain_to_global_embedding(
                    global_user_embeddings, global_item_embeddings, domain_user_embeddings, domain_item_embeddings, domain)

            
            global_embeddings = torch.cat([global_user_embeddings, global_item_embeddings], dim=0)
            global_propagated_embeddings = self.conv(global_sim_graph, global_embeddings)
            global_propagated_user_emb, global_propagated_item_emb = torch.split(global_propagated_embeddings, [global_user_num, global_item_num])
            for i, domain in enumerate(task_all):
                if domain in new_tasks:
                    domain_user_embeddings, domain_item_embeddings = self.global_to_domain_embedding(domain, global_propagated_user_emb, global_propagated_item_emb)
                    self.embedding_user[i] = torch.nn.Embedding.from_pretrained(domain_user_embeddings, freeze=False)
                    self.embedding_item[i] = torch.nn.Embedding.from_pretrained(domain_item_embeddings, freeze=False)
        


    def expand_embedding_layer(self, embedding_layer, new_num_embeddings):
        old_num_embeddings, embedding_dim = embedding_layer.weight.shape
        
        # 确保新嵌入的数量大于旧的数量
        if new_num_embeddings <= old_num_embeddings:
            raise ValueError("新嵌入的数量必须大于旧的数量")
        
        # 获取原始权重
        old_weights = embedding_layer.weight.data
        
        # 创建新的 nn.Embedding 层，指定新的嵌入数量
        new_embedding_layer = nn.Embedding(new_num_embeddings, embedding_dim)
        
        # 将旧的权重复制到新的嵌入层中
        new_embedding_layer.weight.data[:old_num_embeddings] = old_weights
        
        # 对新加的嵌入进行随机初始化 (从 old_num_embeddings 到 new_num_embeddings)
        nn.init.normal_(new_embedding_layer.weight.data[old_num_embeddings:], std=0.1)
        
        return new_embedding_layer
    
    import torch

    def domain_to_global_embedding(self, global_user_embeddings, global_item_embeddings, domain_user_embeddings, domain_item_embeddings, domain):

        # 获取域内用户ID映射到全局ID的字典
        domain_userid2globalid = task_dataloader.DOMAIN_USER_2GLOBAL_ID[domain]
        domain_itemid2globalid = task_dataloader.DOMAIN_ITEM_2GLOBAL_ID[domain]

        # 更新全局用户embedding
        for local_id, global_id in domain_userid2globalid.items():
            global_user_embeddings[global_id] = domain_user_embeddings[local_id]

        # 更新全局物品embedding
        for local_id, global_id in domain_itemid2globalid.items():
            global_item_embeddings[global_id] = domain_item_embeddings[local_id]

        return global_user_embeddings, global_item_embeddings


    def global_to_domain_embedding(self, domain, global_user_embeddings, global_item_embeddings):

        # 获取全局ID映射到域内用户ID的字典
        globalid2domainuserid = task_dataloader.GLOBAL_USER_2DOMAIN_ID[domain]
        globalid2domainitemid = task_dataloader.GLOBAL_ITEM_2DOMAIN_ID[domain]

        # 创建存储域内用户和物品embedding的Tensor
        num_domain_users = len(task_dataloader.USER_DICT[domain])
        num_domain_items = len(task_dataloader.ITEM_DICT[domain])
        embedding_dim = self.latent_dim // 2

        domain_user_embeddings = torch.zeros(num_domain_users, embedding_dim).to(self.device)
        domain_item_embeddings = torch.zeros(num_domain_items, embedding_dim).to(self.device)

        # 从全局embedding中提取域内用户embedding
        for global_id, local_id in globalid2domainuserid.items():
            domain_user_embeddings[local_id] = global_user_embeddings[global_id]

        # 从全局embedding中提取域内物品embedding
        for global_id, local_id in globalid2domainitemid.items():
            domain_item_embeddings[local_id] = global_item_embeddings[global_id]

        return domain_user_embeddings, domain_item_embeddings

    def computer(self, graph, domain, mode='normal'):
        if mode == 'dis_inter':
            users_emb = self.aggr_user.weight
            items_emb = self.aggr_item.weight
            users_id_emb = F.normalize(users_emb, p=2, dim=1)
            items_id_emb = F.normalize(items_emb, p=2, dim=1)
            layer_emb = torch.cat([users_id_emb, items_id_emb])
            t_emb = self.conv(graph, layer_emb)
            uss, its = torch.split(t_emb, [users_id_emb.shape[0], items_id_emb.shape[0]])
            uss, its = uss[task_dataloader.USER_DOMAIN_DICT[domain]], its[task_dataloader.ITEM_DOMAIN_DICT[domain]]
            if self.use_text_emb:
                users_text_emb = self.user_text_inter_mlp(self.total_user_text_tensor[task_dataloader.USER_DOMAIN_DICT[domain]])
                items_text_emb = self.item_text_inter_mlp(self.total_item_text_tensor[task_dataloader.ITEM_DOMAIN_DICT[domain]])
                users_text_emb = F.normalize(users_text_emb, p=2, dim=1)
                items_text_emb = F.normalize(items_text_emb, p=2, dim=1)
                uss = F.normalize(uss, p=2, dim=1)
                its = F.normalize(its, p=2, dim=1)
            if self.use_id_emb:
                pass
            users_emb = (uss if self.use_id_emb else 0) + (users_text_emb if self.use_text_emb else 0)
            items_emb = (its if self.use_id_emb else 0) + (items_text_emb if self.use_text_emb else 0)
        elif mode == 'dis_intra':
            users_emb = self.embedding_user[self.domain_id_map[domain]].weight
            items_emb = self.embedding_item[self.domain_id_map[domain]].weight
            users_id_emb = F.normalize(users_emb, p=2, dim=1)
            items_id_emb = F.normalize(items_emb, p=2, dim=1)
            layer_emb = torch.cat([users_id_emb, items_id_emb])
            layer_emb = self.conv(graph, layer_emb)
            light_out = layer_emb                
            uss = light_out[:users_id_emb.shape[0]]
            its = light_out[users_id_emb.shape[0]:]
            if self.use_text_emb:
                users_text_emb = self.domain_user_text_mlp[domain](self.domain_user_text_tensor[domain])
                items_text_emb = self.domain_item_text_mlp[domain](self.domain_item_text_tensor[domain])
                users_text_emb = F.normalize(users_text_emb, p=2, dim=1)
                items_text_emb = F.normalize(items_text_emb, p=2, dim=1)

                uss = F.normalize(uss, p=2, dim=1)
                its = F.normalize(its, p=2, dim=1)
            if self.use_id_emb:
                pass
            users_emb = (uss if self.use_id_emb else 0) + (users_text_emb if self.use_text_emb else 0)
            items_emb = (its if self.use_id_emb else 0) + (items_text_emb if self.use_text_emb else 0)
        else:
            user_intra, item_intra = self.computer(self.graph_dict[domain], domain, mode='dis_intra')
            if self.use_aug_graph:
                user_inter, item_inter = self.computer(self.graph_dict['combine'], domain, mode='dis_inter')
            else:
                user_inter, item_inter = self.computer(self.graph_dict["aggr"], domain, mode='dis_inter')
            users_emb = torch.cat([user_inter, user_intra], dim=1)
            items_emb = torch.cat([item_inter, item_intra], dim=1)
            return users_emb, items_emb
        
        users, items = torch.split(torch.cat([users_emb, items_emb]), [len(task_dataloader.USER_DOMAIN_DICT[domain]), len(task_dataloader.ITEM_DOMAIN_DICT[domain])])
        
        
        return users, items
    def computer_text_id_emb(self, graph, domain):
        

        users_emb = self.aggr_user.weight
        items_emb = self.aggr_item.weight
        users_id_emb = F.normalize(users_emb, p=2, dim=1)
        items_id_emb = F.normalize(items_emb, p=2, dim=1)
        layer_emb = torch.cat([users_id_emb, items_id_emb])
        
        t_emb = self.conv(self.graph_dict['combine'], layer_emb)
        uss, its = torch.split(t_emb, [users_id_emb.shape[0], items_id_emb.shape[0]])
        uss, its = uss[task_dataloader.USER_DOMAIN_DICT[domain]], its[task_dataloader.ITEM_DOMAIN_DICT[domain]]
        if self.use_text_emb:
            users_text_emb = self.user_text_inter_mlp(self.total_user_text_tensor[task_dataloader.USER_DOMAIN_DICT[domain]])
            items_text_emb = self.item_text_inter_mlp(self.total_item_text_tensor[task_dataloader.ITEM_DOMAIN_DICT[domain]])
            inter_users_text_emb = F.normalize(users_text_emb, p=2, dim=1)
            inter_items_text_emb = F.normalize(items_text_emb, p=2, dim=1)
            inter_uss = F.normalize(uss, p=2, dim=1)
            inter_its = F.normalize(its, p=2, dim=1)

        users_emb = self.embedding_user[self.domain_id_map[domain]].weight
        items_emb = self.embedding_item[self.domain_id_map[domain]].weight
        users_id_emb = F.normalize(users_emb, p=2, dim=1)
        items_id_emb = F.normalize(items_emb, p=2, dim=1)
        layer_emb = torch.cat([users_id_emb, items_id_emb])
        layer_emb = self.conv(graph, layer_emb)
        light_out = layer_emb                
        uss = light_out[:users_id_emb.shape[0]]
        its = light_out[users_id_emb.shape[0]:]
        if self.use_text_emb:
            users_text_emb = self.domain_user_text_mlp[domain](self.domain_user_text_tensor[domain])
            items_text_emb = self.domain_item_text_mlp[domain](self.domain_item_text_tensor[domain])
            intra_users_text_emb = F.normalize(users_text_emb, p=2, dim=1)
            intra_items_text_emb = F.normalize(items_text_emb, p=2, dim=1)

            intra_uss = F.normalize(uss, p=2, dim=1)
            intra_its = F.normalize(its, p=2, dim=1)

        return (inter_users_text_emb, inter_items_text_emb, inter_uss, inter_its), (intra_users_text_emb, intra_items_text_emb, intra_uss, intra_its)

    def getUsersRating(self, users, items, graph, domain, mode='normal'):
        all_users, all_items = self.computer(graph, domain, mode)
        users_emb = all_users[users.long()]
        items_emb = all_items[items.long()]
        rating = torch.mul(users_emb, items_emb).sum(1)
        return rating

    def getUsersRatingCross(self, users, items, graph, domain, mode='normal'):
        mode = "normal"
        all_users, all_items = self.computer(graph, domain, mode)
        users_emb = all_users[users.long()]
        items_emb = all_items[items.long()]
        rating = self.f(torch.matmul(users_emb, items_emb.t()))
        return rating
        # return rating

    
    def get_text_id_emb(self, graph, users, domain, items ):


        inter_text_id_embs, intra_text_id_embs = self.computer_text_id_emb(graph, domain)
        inter_users_text_emb, inter_items_text_emb, inter_uss, inter_its = inter_text_id_embs
        intra_users_text_emb, intra_items_text_emb, intra_uss, intra_its = intra_text_id_embs


        users_text_emb = torch.cat([inter_users_text_emb, intra_users_text_emb], dim=1)
        items_text_emb = torch.cat([inter_items_text_emb, intra_items_text_emb], dim=1)
        users_id_emb = torch.cat([inter_uss, intra_uss], dim=1)
        items_id_emb = torch.cat([inter_its, intra_its], dim=1)
        if users is not None and items is not None:
            return users_text_emb[users], items_text_emb[items], users_id_emb[users], items_id_emb[items]
        else:
            return users_text_emb, items_text_emb, users_id_emb, items_id_emb

    def getEmbedding(self, graph, users, domain, pos_items, neg_items, mode='normal'):
        all_users, all_items = self.computer(graph, domain, mode)
        users_emb = all_users[users]
        pos_emb = all_items[pos_items]
        neg_emb = all_items[neg_items]

        if self.ablation:
            users_emb1 = self.aggr_user.weight[task_dataloader.USER_DOMAIN_DICT[domain]]
            items_emb1 = self.aggr_item.weight[task_dataloader.ITEM_DOMAIN_DICT[domain]]
        else:
            users_emb1 = self.embedding_user[self.domain_id_map[domain]].weight
            items_emb1 = self.embedding_item[self.domain_id_map[domain]].weight
        users_emb2 = self.aggr_user.weight[task_dataloader.USER_DOMAIN_DICT[domain]]
        items_emb2 = self.aggr_item.weight[task_dataloader.ITEM_DOMAIN_DICT[domain]]
        user_emb = torch.cat([users_emb1, users_emb2], dim=1)
        item_emb = torch.cat([items_emb1, items_emb2], dim=1)
        users_emb_ego = user_emb[users]
        pos_emb_ego = item_emb[pos_items]
        neg_emb_ego = item_emb[neg_items]

        return users_emb, pos_emb, neg_emb, users_emb_ego, pos_emb_ego, neg_emb_ego
    def get_final_embedding(self, graph, users, pos_items, neg_items, domain, mode='normal'):
        """
        获取经过 GNN（LightGCN）传播后的最终 embedding
        用于计算主损失（如 BPR, InfoNCE）
        """
        all_users, all_items = self.computer(graph, domain, mode)

        users_emb = all_users[users]
        pos_emb = all_items[pos_items]
        neg_emb = all_items[neg_items]

        return users_emb, pos_emb, neg_emb
    def get_input_embedding(self, users, pos_items, neg_items, domain):
        """
        获取初始 id/text embedding（未传播前），用于计算 reg loss
        """
        if self.ablation:
            users_emb1 = self.aggr_user.weight[task_dataloader.USER_DOMAIN_DICT[domain]]
            items_emb1 = self.aggr_item.weight[task_dataloader.ITEM_DOMAIN_DICT[domain]]
        else:
            users_emb1 = self.embedding_user[self.domain_id_map[domain]].weight
            items_emb1 = self.embedding_item[self.domain_id_map[domain]].weight

        users_emb2 = self.aggr_user.weight[task_dataloader.USER_DOMAIN_DICT[domain]]
        items_emb2 = self.aggr_item.weight[task_dataloader.ITEM_DOMAIN_DICT[domain]]

        user_emb = torch.cat([users_emb1, users_emb2], dim=1)
        item_emb = torch.cat([items_emb1, items_emb2], dim=1)

        users_emb_ego = user_emb[users]
        pos_emb_ego = item_emb[pos_items]
        neg_emb_ego = item_emb[neg_items]  # [B] or [B, N] → [B, D] or [B, N, D]

        return users_emb_ego, pos_emb_ego, neg_emb_ego

    def bpr_loss(self, graph, users, pos, neg, domain, mode='normal'):
        (users_emb, pos_emb, neg_emb,
         userEmb0, posEmb0, negEmb0) = self.getEmbedding(graph, users.long(), domain, pos.long(), neg.long(), mode)
        reg_loss = (1 / 2) * (userEmb0.norm(2).pow(2) +
                              posEmb0.norm(2).pow(2) +
                              negEmb0.norm(2).pow(2)) / float(len(users))
        pos_scores = torch.mul(users_emb, pos_emb)
        pos_scores = torch.sum(pos_scores, dim=1)
        neg_scores = torch.mul(users_emb, neg_emb)
        neg_scores = torch.sum(neg_scores, dim=1)
        loss = torch.mean(F.softplus(neg_scores - pos_scores))

        return loss, reg_loss
    def reg_loss(self, graph, users, pos, neg, domain, mode='normal'):
        """
        计算正则项：这里保证如果是多负样本情况，则先对负样本做平均。
        """
        userEmb0, posEmb0, negEmb0 = self.get_input_embedding(users.long(), pos.long(), neg.long(), domain)
        if negEmb0.dim() == 3:
            # 多个负样本取平均，确保每个用户只贡献一个负向量
            negEmb0 = negEmb0.mean(dim=1)  # [B, D']
        reg = 0.5 * (
            userEmb0.norm(2).pow(2) +
            posEmb0.norm(2).pow(2) +
            negEmb0.norm(2).pow(2)
        ) / float(len(users))
        return reg
    
    def nce_loss(self, graph, users, pos_items, neg_items, domain, mode='normal', tau=0.2):
        """
        计算 InfoNCE 损失，同时返回正则项 reg_loss。
        """
        # 获取传播后的 embedding
        users_emb, pos_emb, neg_emb = self.get_final_embedding(graph, users.long(), pos_items.long(), neg_items.long(), domain, mode)
        # 对 embedding 归一化（采用余弦相似度）
        users_emb = F.normalize(users_emb, dim=-1)
        pos_emb = F.normalize(pos_emb, dim=-1)
        neg_emb = F.normalize(neg_emb, dim=-1)  # shape: [B, neg_sample, D]

        # 主损失部分：计算正样本和负样本相似度
        pos_scores = torch.sum(users_emb * pos_emb, dim=-1)  # [B]
        neg_scores = torch.matmul(users_emb.unsqueeze(1), neg_emb.permute(0, 2, 1)).squeeze(1)  # [B, neg_sample]

        numerator = torch.exp(pos_scores / tau)
        denominator = numerator + torch.sum(torch.exp(neg_scores / tau), dim=1)
        loss = torch.mean(-torch.log(numerator / denominator))
        # 正则项（调用 reg_loss）
        # reg = self.reg_l/oss(graph, users, pos_items, neg_items, domain, mode)
        return loss, 0
    
    def modal_contrastive_loss(self, graph, users, pos, domain, temperature=0.2):
        def modality_contrastive_loss(id_emb, text_emb, temperature=0.2):
            id_emb = F.normalize(id_emb, dim=1)  # 归一化
            text_emb = F.normalize(text_emb, dim=1)

            pos_score = torch.sum(id_emb * text_emb, dim=1) / temperature  # 计算正样本相似性
            pos_exp = torch.exp(pos_score)

            neg_score = torch.matmul(id_emb, text_emb.T) / temperature  # 计算所有样本的两两相似性
            neg_exp = torch.exp(neg_score).sum(dim=1)

            loss = -torch.log(pos_exp / neg_exp)
            return loss.mean()
        
        users_text_emb, items_text_emb, users_id_emb, items_id_emb = self.get_text_id_emb(graph, users, domain, pos)
        users_loss = modality_contrastive_loss(users_id_emb, users_text_emb, temperature)
        items_loss = modality_contrastive_loss(items_id_emb, items_text_emb, temperature)
        return users_loss+items_loss


    def cal_discrepancy_loss(self, domain):
        users_emb1 = self.embedding_user[self.domain_id_map[domain]].weight
        items_emb1 = self.embedding_item[self.domain_id_map[domain]].weight
        users_emb2 = self.aggr_user.weight[task_dataloader.USER_DOMAIN_DICT[domain]]
        items_emb2 = self.aggr_item.weight[task_dataloader.ITEM_DOMAIN_DICT[domain]]
        loss = torch.mean(self.cos_fn(users_emb1, users_emb2)) + torch.mean(self.cos_fn(items_emb1, items_emb2))
        return loss

    def cal_align_loss(self, domain1, domain2, pairs, temperature=0.2, batch_size=1024):
        # 获取两域的图嵌入（LightGCN输出）
        users_emb, items_emb = self.computer(self.graph_dict[domain1], domain1, mode="normal")
        d1_emb = torch.cat([users_emb, items_emb])
        users_emb, items_emb = self.computer(self.graph_dict[domain2], domain2, mode="normal")
        d2_emb = torch.cat([users_emb, items_emb])

        # 取出所有对齐对
        z1_all = F.normalize(d1_emb[pairs[0]], dim=1)  # [N, d]
        z2_all = F.normalize(d2_emb[pairs[1]], dim=1)  # [N, d]

        total_loss = 0.0
        num_samples = len(z1_all)
        num_batches = (num_samples + batch_size - 1) // batch_size

        for i in range(num_batches):
            start = i * batch_size
            end = min((i + 1) * batch_size, num_samples)

            z1 = z1_all[start:end]  # [B, d]
            z2 = z2_all[start:end]  # [B, d]

            # 正样本对
            pos_score = torch.sum(z1 * z2, dim=1) / temperature         # [B]
            pos_exp = torch.exp(pos_score)

            # 负样本构建（当前 batch 内）
            logits = torch.matmul(z1, z2.T) / temperature               # [B, B]
            neg_exp = torch.exp(logits).sum(dim=1)                     # [B]

            # 对比损失
            loss = -torch.log(pos_exp / neg_exp)                       # [B]
            total_loss += loss.sum()

        return total_loss / num_samples



    
    # def cal_align_loss(self, domain1, domain2, pairs):

    #     users_emb, items_emb = self.computer(self.graph_dict[domain1], domain1, mode="normal")
    #     d1_emb = torch.cat([users_emb, items_emb])
    #     users_emb, items_emb = self.computer(self.graph_dict[domain2], domain2, mode="normal")
    #     d2_emb = torch.cat([users_emb, items_emb])
    #     # d1_emb, d2_emb = self.map_func[domain1](d1_emb), self.map_func[domain2](d2_emb)
    #     align_loss = torch.mean(self.dis_fn(d1_emb[pairs[0]], d2_emb[pairs[1]]))

    #     return align_loss

    def forward(self, graph, users, items, domain):
        # compute embedding
        all_users, all_items = self.computer(graph, domain)
        users_emb = all_users[users]
        items_emb = all_items[items]
        inner_pro = torch.mul(users_emb, items_emb)
        gamma = torch.sum(inner_pro, dim=1)
        return gamma
