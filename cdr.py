import collections
import os.path
import pickle
import time
import torch
import os

from LibMTL._record import _PerformanceMeter
from LibMTL.utils import set_random_seed, set_device
from LibMTL.config import LibMTL_args, prepare_args
from baseline.txbrgnn import TxBrGNN
from baseline.edda import EDDA
from util_functions import *
import task_dataloader 
from tqdm import tqdm
import warnings
import dgl
import scipy.sparse as sp
import random
from baseline.lightgcn import LightGCN
warnings.filterwarnings('ignore', category=UserWarning, message='TypedStorage is deprecated')
reg_lambda = None
alpha = None
contrastive_lambda = None
temperature = None
loss_type = None
device = "cpu"
def create_train_graph(tasks):
    graph_pairs = dict()
    for task in tasks:
        src = []
        dst = []
        u_i_pairs = set()
        for uid in tqdm(task_dataloader.TRAIN_RECORDS[task], desc=f'Creating {task} graph'):
            iids = task_dataloader.TRAIN_RECORDS[task][uid]
            for iid in iids:
                if (uid, iid) not in u_i_pairs:
                    src.append(int(uid))
                    dst.append(int(iid))
                    u_i_pairs.add((uid, iid))
        u_num, i_num = len(task_dataloader.USER_DICT[task]), len(task_dataloader.ITEM_DICT[task])
        src_ids = torch.tensor(src)
        dst_ids = torch.tensor(dst) + u_num
        g = dgl.graph((src_ids, dst_ids), num_nodes=u_num + i_num)
        g = dgl.to_bidirected(g)
        graph_pairs[task] = g
    return graph_pairs


def create_aggr_graph():
    src = []
    dst = []
    u_i_pairs = set()
    for uid in tqdm(task_dataloader.TOTAL_TRAIN_RECORDS, desc='Creating aggr graph'):
        iids = task_dataloader.TOTAL_TRAIN_RECORDS[uid]
        for iid in iids:
            if (uid, iid) not in u_i_pairs:
                src.append(int(uid))
                dst.append(int(iid))
                u_i_pairs.add((uid, iid))

    u_num, i_num = len(task_dataloader.TOTAL_USER_ID_DICT), len(task_dataloader.TOTAL_ITEM_ID_DICT)

    # 创建 DGL 图
    src_ids = torch.tensor(src)
    dst_ids = torch.tensor(dst) + u_num  # 将 item id 偏移
    g = dgl.graph((src_ids, dst_ids), num_nodes=u_num + i_num)
    g = dgl.to_bidirected(g)

    # 同时创建 CSR matrix
    src_np = np.array(src)
    dst_np = np.array(dst) + u_num  # 偏移 item id
    data = np.ones_like(src_np, dtype=np.float32)

    # 构建 CSR 矩阵，大小为 (u_num + i_num) x (u_num + i_num)
    csr_matrix = sp.csr_matrix((data, (src_np, dst_np)), shape=(u_num + i_num, u_num + i_num))

    # 确保矩阵是对称的（双向图）
    csr_matrix = csr_matrix + csr_matrix.T

    return g, csr_matrix


def cal_sim(domains, train_graphs):
    cos = nn.CosineSimilarity(dim=1)
    tanh = nn.Tanh()
    sim_dict = collections.defaultdict(dict)
    rw_len = 4
    walk_times = 10000
    node_sample_num_max = 10000
    for i in tqdm(range(len(domains)), desc='Calculating similarity'):
        for j in range(i + 1, len(domains)):
            # g1 = train_graphs[domains[i]]
            # g2 = train_graphs[domains[j]]
            g1 = dgl.add_self_loop(train_graphs[domains[i]])
            g2 = dgl.add_self_loop(train_graphs[domains[j]])
            indices = torch.tensor(task_dataloader.USER_OVERLAP_DICT[(domains[i], domains[j])])
            sampling_size = min(node_sample_num_max, indices[0].shape[0])
            ppr_g1 = torch.zeros((sampling_size, g1.num_nodes()))
            ppr_g2 = torch.zeros((sampling_size, g2.num_nodes()))

            sampled_src = indices[:, random.sample(range(indices[0].shape[0]), sampling_size)]
            trace_g1, _ = dgl.sampling.random_walk(g1, sampled_src[0].repeat(walk_times), length=rw_len)
            trace_g2, _ = dgl.sampling.random_walk(g2, sampled_src[1].repeat(walk_times), length=rw_len)
            dst_g1 = trace_g1[:, -1].reshape(walk_times, sampling_size).T
            dst_g2 = trace_g2[:, -1].reshape(walk_times, sampling_size).T
            for m in range(sampling_size):
                ppr_g1[m] = torch.bincount(dst_g1[m], minlength=g1.num_nodes())
            # ppr_g1 = ppr_g1[:, indices[0]]
            ppr_g1_norm = F.normalize(ppr_g1[:, indices[0]], p=1)
            for m in range(sampling_size):
                ppr_g2[m] = torch.bincount(dst_g2[m], minlength=g2.num_nodes())
            # ppr_g2 = ppr_g2[:, indices[1]]
            ppr_g2_norm = F.normalize(ppr_g2[:, indices[1]], p=1)

            sim = cos(ppr_g1_norm, ppr_g2_norm)
            # sim = sigmoid(sim)
            sim = tanh(sim)
            # sim = elu(sim)
            sim = float(torch.mean(sim))
            sim_dict[domains[i]][domains[j]] = sim
            sim_dict[domains[j]][domains[i]] = sim

    for dom in domains:
        sim_dict[dom][dom] = 1

    for d1 in domains:
        print('|', end='')
        for d2 in domains:
            print(f' {sim_dict[d1][d2]:.3f} ', end='')
        print('|')
    return sim_dict


def batch(x, bs):
    x = list(range(x))
    return [x[i:i + bs] for i in range(0, len(x), bs)]


def cal_align(domains, train_graphs):
    u_rw_len = 4
    i_rw_len = 3
    rw_times = 500
    node_sample_num_max = 10000
    align_dict = dict()
    batch_size = 4196
    for i in tqdm(range(len(domains)), desc='Calculating alignment'):
        for j in range(i + 1, len(domains)):
            g1 = train_graphs[domains[i]]
            g2 = train_graphs[domains[j]]
            indices = torch.tensor(task_dataloader.USER_OVERLAP_DICT[(domains[i], domains[j])])
            sampling_size = min(node_sample_num_max, indices[0].shape[0])
            ppr_g1 = torch.zeros((g1.num_nodes(), g1.num_nodes()))
            ppr_g2 = torch.zeros((g2.num_nodes(), g2.num_nodes()))
            sampled_src = indices[:, random.sample(range(indices[0].shape[0]), sampling_size)]
            d_g1 = []
            for nodes in batch(g1.num_nodes(), batch_size):
                trace_g1_u, _ = dgl.sampling.random_walk(g1, torch.tensor(nodes).repeat(rw_times), length=u_rw_len)
                trace_g1_i, _ = dgl.sampling.random_walk(g1, torch.tensor(nodes).repeat(rw_times), length=i_rw_len)

                tr_g1_u_end = torch.where(trace_g1_u[:, -1] == -1, trace_g1_u[:, 0], trace_g1_u[:, -1])
                tr_g1_i_end = torch.where(trace_g1_i[:, -1] == -1, trace_g1_i[:, 0], trace_g1_i[:, -1])

                dst_g1_u = tr_g1_u_end.reshape(rw_times, len(nodes)).T
                dst_g1_i = tr_g1_i_end.reshape(rw_times, len(nodes)).T
                dst_g1 = torch.cat([dst_g1_u, dst_g1_i], dim=1)
                d_g1.append(dst_g1)
            dst_g1 = torch.cat(d_g1)

            d_g2 = []
            for nodes in batch(g2.num_nodes(), batch_size):
                trace_g2_u, _ = dgl.sampling.random_walk(g2, torch.tensor(nodes).repeat(rw_times), length=u_rw_len)
                trace_g2_i, _ = dgl.sampling.random_walk(g2, torch.tensor(nodes).repeat(rw_times), length=i_rw_len)

                tr_g2_u_end = torch.where(trace_g2_u[:, -1] == -1, trace_g2_u[:, 0], trace_g2_u[:, -1])
                tr_g2_i_end = torch.where(trace_g2_i[:, -1] == -1, trace_g2_i[:, 0], trace_g2_i[:, -1])

                dst_g2_u = tr_g2_u_end.reshape(rw_times, len(nodes)).T
                dst_g2_i = tr_g2_i_end.reshape(rw_times, len(nodes)).T
                dst_g2 = torch.cat([dst_g2_u, dst_g2_i], dim=1)
                d_g2.append(dst_g2)
            dst_g2 = torch.cat(d_g2)

            for m in range(g1.num_nodes()):
                ppr_g1[m] = torch.bincount(dst_g1[m], minlength=g1.num_nodes())
            # ppr_g1 = ppr_g1[:, indices[0]]
            ppr_g1_norm = F.normalize(ppr_g1[:, sampled_src[0]], p=2)
            for m in range(g2.num_nodes()):
                ppr_g2[m] = torch.bincount(dst_g2[m], minlength=g2.num_nodes())
            # ppr_g2 = ppr_g2[:, indices[1]]
            ppr_g2_norm = F.normalize(ppr_g2[:, sampled_src[1]], p=2)
            sims = torch.matmul(ppr_g1_norm, ppr_g2_norm.T)
            align_dict[(domains[i], domains[j])] = dict()
            align_dict[(domains[j], domains[i])] = dict()
            for topk in [1, 3]:
                # topk = 3
                _, indices1 = torch.topk(sims, topk)
                src1 = torch.arange(g1.num_nodes()).unsqueeze(1).expand(-1, topk).flatten()
                dst1 = indices1.flatten()

                src1, dst1 = torch.cat([src1, indices[0]]), torch.cat([dst1, indices[1]])

                align_dict[(domains[i], domains[j])][topk] = (src1, dst1)
                _, indices2 = torch.topk(sims.T, topk)
                src2 = torch.arange(g2.num_nodes()).unsqueeze(1).expand(-1, topk).flatten()
                dst2 = indices2.flatten()

                src2, dst2 = torch.cat([src2, indices[1]]), torch.cat([dst2, indices[0]])

                align_dict[(domains[j], domains[i])][topk] = (src2, dst2)

    return align_dict


def create_aggr_domain_graph(agg_domains, graph_dict):
    aggr_graph = graph_dict['aggr']
    u_num = len(task_dataloader.TOTAL_USER_ID_DICT)
    aggr_dom_ids = dict()
    for domain in agg_domains:
        aggr_dom_ids[domain] = task_dataloader.ITEM_DOMAIN_DICT[domain] + u_num
    for domain in agg_domains:
        rel_domains = agg_domains[domain]
        for rel_d in rel_domains:
            aggr_dom_ids[domain] = torch.cat([aggr_dom_ids[domain], aggr_dom_ids[rel_d]]).unique()
    for domain in agg_domains:
        graph_dict['aggr' + domain] = dgl.to_bidirected(dgl.in_subgraph(aggr_graph, aggr_dom_ids[domain]))





def uniform_sample_new(i_num, train_records):
    """
    移植的 UniformSample 函数，用于新的 demo_sample 项目。
    """

    
    users = [u for u in train_records for _ in train_records[u]]
    user_num = len(users)
    n_users = max(train_records.keys()) + 1
    users = np.random.randint(0, n_users, user_num)
    # pos_items = [pos_i for u in train_records for pos_i in train_records[u]]
    
    # play_num = sum(len(train_records[x]) for x in train_records)
    pos_items = []
    neg_items = []
    user_all = []
    allPos = train_records

    
    for i, user in enumerate(users):
        posForUser = allPos[user]
        if len(posForUser) == 0:
            continue

        posindex = np.random.randint(0, len(posForUser))
        positem = posForUser[posindex]
        while True:
            negitem = np.random.randint(0, i_num)
            if negitem in posForUser:
                continue
            else:
                break
        # S.append([user, positem, negitem])
        user_all.append(user)
        pos_items.append(positem)
        neg_items.append(negitem)
    

    
    return torch.LongTensor(user_all), torch.LongTensor(pos_items), torch.LongTensor(neg_items)


def test_similar_node(align_dict, d1, d2, item_id_in_d1, fea_d):
    item_id_in_d2 = int(align_dict[(d1, d2)][1][1][len(task_dataloader.USER_ID_DICT[d1]) + item_id_in_d1] - len(task_dataloader.USER_ID_DICT[d2]))
    print(fea_d[d1][task_dataloader.ID_ITEM_DICT[d1][item_id_in_d1]])
    print()
    print(fea_d[d2][task_dataloader.ID_ITEM_DICT[d2][item_id_in_d2]])


def combine_graphs_with_similarity2(similarity_matrix, graph_csr):
    """
    将 DGL 图和相似度 CSR 矩阵相加并生成新的 DGL 图
    """

    # Step 2: 检查 CSR matrix 的维度是否匹配
    if graph_csr.shape != similarity_matrix.shape:
        raise ValueError("DGL graph and similarity matrix must have the same shape.")
    
    # Step 3: 将两个 CSR 矩阵相加
    combined_csr = graph_csr + similarity_matrix

    # Step 4: 将相加后的 CSR matrix 转换回 DGL graph
    combined_graph = csr2dglgraph(combined_csr)
    
    return combined_graph # num_nodes=45767, num_edges=686440,


def combine_graphs_with_similarity2csr(similarity_matrix, graph_csr):
    """
    将 DGL 图和相似度 CSR 矩阵相加并生成新的 DGL 图
    """

    # Step 2: 检查 CSR matrix 的维度是否匹配
    if graph_csr.shape != similarity_matrix.shape:
        raise ValueError("DGL graph and similarity matrix must have the same shape.")
    
    # Step 3: 将两个 CSR 矩阵相加
    combined_csr = graph_csr + similarity_matrix

    # Step 4: 将相加后的 CSR matrix 转换回 DGL graph
    # combined_graph = csr2dglgraph(combined_csr)
    
    return combined_csr # num_nodes=45767, num_edges=686440,

def combine_graphs_with_similarity(similarity_matrix, graph_csr):
    """
    将 DGL 图的 CSR 矩阵和相似度 CSR 矩阵相加并生成新的 DGL 图，同时标注边类型。
    
    边类型：
    - 0: 原始图的边
    - 1: 相似度矩阵的边
    - 2: 两者的重叠边
    """
    # 检查 CSR matrix 的维度是否匹配
    if graph_csr.shape != similarity_matrix.shape:
        raise ValueError("DGL graph and similarity matrix must have the same shape.")

    num_nodes = graph_csr.shape[0]  # 确保节点数

    # 将两个 CSR 矩阵转换为 COO 格式
    graph_coo = graph_csr.tocoo()
    similarity_coo = similarity_matrix.tocoo()

    # 原始图的边 (row, col, data)
    src_graph = graph_coo.row
    dst_graph = graph_coo.col
    weight_graph = graph_coo.data

    # 相似度矩阵的边 (row, col, data)
    src_sim = similarity_coo.row
    dst_sim = similarity_coo.col
    weight_sim = similarity_coo.data

    # 创建一个字典来存储每条边的类型
    edge_dict = {}
    
    # 遍历原始图的边，类型标记为 0
    for src, dst, weight in zip(src_graph, dst_graph, weight_graph):
        edge_dict[(src, dst)] = (weight, 0)

    # 遍历相似度矩阵的边
    for src, dst, weight in zip(src_sim, dst_sim, weight_sim):
        if (src, dst) in edge_dict:  # 如果边在原始图中也存在
            existing_weight, _ = edge_dict[(src, dst)]
            edge_dict[(src, dst)] = (existing_weight + weight, 2)  # 类型标记为 2
        else:  # 新增边，类型标记为 1
            edge_dict[(src, dst)] = (weight, 1)

    # 将边信息拆分为源节点、目标节点、权重、类型
    src, dst, weights, edge_types = zip(*[
        (src, dst, weight, edge_type)
        for (src, dst), (weight, edge_type) in edge_dict.items()
    ])

    # 创建新的 DGL 图，并指定节点数量
    combined_graph = dgl.graph((torch.tensor(src), torch.tensor(dst)), num_nodes=num_nodes)

    # 添加边权重和边类型
    combined_graph.edata['weight'] = torch.tensor(weights, dtype=torch.float32)
    combined_graph.edata['type'] = torch.tensor(edge_types, dtype=torch.int32)

    return combined_graph
def csr2dglgraph(combined_csr):
    src, dst = combined_csr.nonzero()
    combined_graph = dgl.graph((src, dst), num_nodes=combined_csr.shape[0])
    return combined_graph

import copy
import json


def save_model_init_params(model_params, file_path):
    """保存模型初始化参数（使用pickle）"""
    with open(file_path, 'wb') as f:
        pickle.dump(model_params, f)

def load_model_init_params(file_path):
    """加载模型初始化参数（使用pickle）"""
    with open(file_path, 'rb') as f:
        model_params = pickle.load(f)
    return model_params

def get_metric(total_result, select_result, stop_metric, pos=0):
    if stop_metric == "auc":
        return total_result[select_result][stop_metric]
    else:
        return total_result[select_result][stop_metric][pos]


pretrain_dir = ""
def pretrain(params, task_names, stop_metric="ndcg"):
    global pretrain_dir
    # top_ks = [10, 20]
    u_batch_size = 1024
    
    print("PARAMS: ", params)
    FORMAT = '%(asctime)s: %(message)s'
    logging.basicConfig(filename='test_edda.log', format=FORMAT, level=logging.DEBUG)
    kwargs, optim_param, scheduler_param = prepare_args(params)

    print("DEVICE: ", device)
    task_dataloader.task_dataloader(params.dataset, task_names, load_sim=check_load_text(params), params=params)
    
    target_task = params.target

    # 创建 pretrain 文件夹
    pretrain_dir = f'pretrain/{params.dataset}_{params.model}_pfrt'
    if not os.path.exists(pretrain_dir):
        os.makedirs(pretrain_dir)

    task_dict = {task: {'metrics': ['NDCG20'],
                        'metrics_fn': NumMetric(),
                        'loss_fn': LightGCNLoss(),
                        'weight': [1 if target_task is None or task == target_task else 0]} for task in task_names}

    hidden_dim = params.hidden_dim
    kwargs['arch_args']['hidden_dim'] = hidden_dim
    meter = _PerformanceMeter(task_dict, True)
    train_graphs = create_train_graph(task_names)
    train_graphs['aggr'], graph_csr = create_aggr_graph()
    all_best_result = []
    all_final_result_json = []
    best_model = None  # 用于记录最好的模型
    best_metrics = -1      # 用于记录最好的 AUC 值
    best_epoch = 0     # 用于记录最佳模型所在的 epoch

    if check_load_text(params):
        train_graphs["combine"] = combine_graphs_with_similarity2(similarity_matrix=task_dataloader.similarity_matrices["aggr"], graph_csr=graph_csr)
        train_graphs["combine_csr"] = combine_graphs_with_similarity2csr(similarity_matrix=task_dataloader.similarity_matrices["aggr"], graph_csr=graph_csr)
        train_graphs["graph_csr"] = graph_csr
    sim_dict = dict()
    
    align_dict_path = f'align_dict/{params.dataset}_{task_names}_{params.model}_{task_dataloader.dirname}_pr_all.pth'
    print("align_dict_path: ", align_dict_path)
    if params.coe_dis != 0:
        if os.path.exists(align_dict_path):
            align_dict = torch.load(align_dict_path)
        else:
            if not os.path.exists('align_dict'):
                os.mkdir('align_dict')
            align_dict = cal_align(task_names, train_graphs)
            torch.save(align_dict, align_dict_path)
        print("align_dict keys: ", align_dict.keys())
    else:
        align_dict = None

    # align_dict = task_dataloader.domain_sim_pairs

    for task in train_graphs:
        if isinstance(train_graphs[task], dgl.DGLGraph):
            train_graphs[task] = train_graphs[task].to(device)

    if params.model == "edda":
        model = EDDA(task_names, params.hidden_dim, sim_dict=sim_dict,
                            graph_dict=train_graphs, edge_dropout=params.edge_dropout, device=device).to(device)
    elif "edda" in params.model or "txbrgnn" in params.model:
        print("PARAMS: ", task_names, params.hidden_dim, sim_dict, train_graphs, params.edge_dropout, params.n_layers, device)
        model_params = gen_model_params(params, task_names, device, train_graphs, sim_dict)
        model = edda_model_factory(params, device, model_params)
        save_model_init_params(model_params, os.path.join(pretrain_dir, 'model_init_params.json'))
    elif params.model == "lgn":
        config = {}
        config['latent_dim_rec'] = params.hidden_dim
        config['lightGCN_n_layers'] = params.n_layers
        config['keep_prob'] = 0.6
        config['A_split'] = False
        config["pretrain"] = 0
        config["dropout"] = False
        n_users = len(task_dataloader.TOTAL_USER_ID_DICT)
        m_items = len(task_dataloader.TOTAL_ITEM_ID_DICT)
        model = LightGCN(config, n_users, m_items, graph_csr, device=device).to(device)
    else:
        raise ValueError('Model not found')
    print("pretrain", model)
    for name, param in model.named_parameters():
        print(f"Layer: {name}, Requires Grad: {param.requires_grad}")

    optimizer = torch.optim.Adam(model.parameters(), lr=optim_param['lr'])

    best_result = None
    patience = params.pretrain_patience  # 设定patience，即多少个epoch没有提升就停止
    patience_counter = 0
    select_result = 'result'
    epoch = 0
    print(f"Epoch {epoch}, ZERO SHOT:")
    res = evaluate_model(params, task_names, target_d=None, meter=meter, train_graphs=train_graphs, model=model, epoch=epoch, mode="val", prefix="**ZEROSHOT-Pretrain_")
    res = evaluate_model(params, task_names, target_d=None, meter=meter, train_graphs=train_graphs, model=model, epoch=epoch, mode="test", prefix="**ZEROSHOT-Pretrain_")




    for epoch in range(params.epoch):
        # 训练阶段
        if params.model in params.multi_domain or "edda" in params.model:
            train_edda(train_graphs, model, optimizer, task_names, device, meter, epoch, params, align_dict, loss_type=loss_type)
        else:
            train(model, optimizer, device, meter, epoch, params, )
            # train_d(model, optimizer, device, meter, epoch, params, domains=task_names)
        
                
        # 测试阶段
        if epoch % 1 == 0:
            total_result, result_json = evaluate_model(params, task_names, target_d=None, meter=meter, train_graphs=train_graphs, model=model, epoch=epoch, mode="val", prefix="**Pretrain_")

            # Early stopping 和更新最佳模型
            if best_result is None or total_result[select_result]['auc'] > best_result[select_result]['auc']:
                best_result = total_result
                best_epoch = epoch
                patience_counter = 0  # 重置耐心计数器

                # 记录最好的模型参数
                best_model = copy.deepcopy(model.state_dict())
                best_auc = best_result[select_result]['auc']
            else:
                patience_counter += 1

            # 如果在若干个epoch内没有提升，提前停止训练
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch}, best result at epoch {best_epoch}")
                break
    model.load_state_dict(best_model)
    # Final evaluation on the test set
    final_result, final_result_json = evaluate_model(params, task_names, target_d=None, meter=meter, train_graphs=train_graphs, model=model, epoch=epoch, mode="test", prefix="Pretrain_")

    # 输出最佳情况的结果
    print(f"Training finished. Best result at epoch {best_epoch}:")
    print(best_result)


    # Print results for the current run

    
    # Convert result json to native types (for json serializability)
    def convert_to_native_types(obj):
        if isinstance(obj, dict):
            return {str(k): convert_to_native_types(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_to_native_types(i) for i in obj]
        elif isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        else:
            return obj

    # Convert and append results
    final_result_json = convert_to_native_types(final_result_json)
    all_best_result.append(final_result)
    all_final_result_json.append(final_result_json)

    # 保存最佳模型
    if best_model is not None:
        torch.save(best_model, os.path.join(pretrain_dir, f'best_model.pth'))
        print(f"Best model saved with {stop_metric}: {best_auc}")

    return all_best_result, all_final_result_json



def finetune(params, pretrain_task, finetune_task, stop_metric="ndcg"):
    global pretrain_dir
    # top_ks = [10, 20]
    task_names = finetune_task
    u_batch_size = 1024
    print("PARAMS: ", params)
    FORMAT = '%(asctime)s: %(message)s'
    logging.basicConfig(filename='test_edda.log', format=FORMAT, level=logging.DEBUG)
    kwargs, optim_param, scheduler_param = prepare_args(params)
    sim_dict = dict()

    # pretrain_dir = f'pretrain/{params.dataset}_{params.model}'
    pretrain_model_path = os.path.join(pretrain_dir, 'best_model.pth')

    task_dataloader.reload_task(params.dataset, pretrain_task, finetune_task, load_sim=check_load_text(params), params=params)
    train_graphs = None
    if params.model == "edda":
        model = EDDA(task_names, params.hidden_dim, sim_dict=sim_dict,
                            graph_dict=train_graphs, edge_dropout=params.edge_dropout, device=device).to(device)
    elif "edda" in params.model or "txbrgnn" in params.model:
        model_params = load_model_init_params(os.path.join(pretrain_dir, 'model_init_params.json'))
        model_params["graph_dict"] = train_graphs
        model_params["device"] = device
        model = edda_model_factory(params, device, model_params)
        print("before init", model)
    
    elif params.model == "lgn":
        config = {}
        config['latent_dim_rec'] = params.hidden_dim
        config['lightGCN_n_layers'] = params.n_layers
        config['keep_prob'] = 0.6
        config['A_split'] = False
        config["pretrain"] = 0
        config["dropout"] = False
        n_users = len(task_dataloader.TOTAL_USER_ID_DICT)
        m_items = len(task_dataloader.TOTAL_ITEM_ID_DICT)
        model = LightGCN(config, n_users, m_items, graph_csr, device=device).to(device)
    else:
        raise ValueError('Model not found')
    
    if os.path.exists(pretrain_model_path):
        model.load_state_dict(torch.load(pretrain_model_path))
        print(f"Loaded pretrain model from {pretrain_model_path}, model_dict: {model}")
    else:
        raise FileNotFoundError(f"Pretrained model not found at {pretrain_model_path}")
    target_task = params.target

    task_dict = {task: {'metrics': ['NDCG20'],
                        'metrics_fn': NumMetric(),
                        'loss_fn': LightGCNLoss(),
                        'weight': [1 if target_task is None or task == target_task else 0]} for task in task_names}
    
    hidden_dim = params.hidden_dim
    kwargs['arch_args']['hidden_dim'] = hidden_dim
    
    task_dataloader.reinitialize_task(params.dataset, pretrain_task, finetune_task, load_sim=check_load_text(params), params=params)

    meter = _PerformanceMeter(task_dict, True)
    train_graphs = create_train_graph(task_names)
    train_graphs['aggr'], graph_csr = create_aggr_graph()

    best_model = None  # 用于记录最好的模型
    best_metrics = -1      # 用于记录最好的 AUC 值
    best_epoch = 0     # 用于记录最佳模型所在的 epoch

    if check_load_text(params):

        train_graphs["combine_csr"] = combine_graphs_with_similarity2csr(similarity_matrix=task_dataloader.similarity_matrices["aggr"], graph_csr=graph_csr)
        train_graphs["graph_csr"] = graph_csr
        train_graphs["combine"] = combine_graphs_with_similarity2(similarity_matrix=task_dataloader.similarity_matrices["aggr"], graph_csr=graph_csr)
        train_graphs["global_sim"] = csr2dglgraph(task_dataloader.similarity_matrix_global["global_aggr"])
        train_graphs["global_sim_directed"] = csr2dglgraph(task_dataloader.similarity_matrix_global["global_directed_aggr"])
        train_graphs["aggr_directed"] = csr2dglgraph(task_dataloader.similarity_matrices["directed_aggr"])
    
    
    align_dict_path = f'align_dict/{params.dataset}_{task_names}_{params.model}_ft_all.pth'
    print("align_dict_path: ", align_dict_path)
    #         align_dict = torch.load(align_dict_path)
    #     else:
    #             os.mkdir('align_dict')
    #         align_dict = cal_align(task_names, train_graphs)
    #         torch.save(align_dict, align_dict_path)
    # else:
    #     align_dict = None
    align_dict = task_dataloader.domain_sim_pairs

    for task in train_graphs:
        if isinstance(train_graphs[task], dgl.DGLGraph):
            train_graphs[task] = train_graphs[task].to(device)
    

    model.reinit_with_new_domain(pretrain_tasks=pretrain_task, new_tasks=finetune_task, graph_dict=train_graphs)
    print("after reinit", model)
    for name, param in model.named_parameters():
        print(f"Layer: {name}, Requires Grad: {param.requires_grad}")

    optimizer = torch.optim.Adam(model.parameters(), lr=optim_param['lr'])

    best_result = None
    # patience = 4  # 设定patience，即多少个epoch没有提升就停止
    patience = params.finetune_patience   # 设定patience，即多少个epoch没有提升就停止
    patience_counter = 0
    select_result = 'result'
    epoch = 0
    print(f"Epoch {epoch}, ZERO SHOT:")
    res = evaluate_model(params, finetune_task, target_d=target_task, meter=meter, train_graphs=train_graphs, model=model, epoch=epoch, mode="val", prefix="**ZEROSHOT-Finetune_")
    res = evaluate_model(params, finetune_task, target_d=target_task, meter=meter, train_graphs=train_graphs, model=model, epoch=epoch, mode="test", prefix="**ZEROSHOT-Finetune_")

    for epoch in range(params.epoch):
        # 训练阶段
        if params.model in params.multi_domain or "edda" in params.model or "txbrgnn" in params.model:
            if params.ft_prt_task == 0:
                print("using only finetune tasks")
                train_edda(train_graphs, model, optimizer, finetune_task, device, meter, epoch, params, align_dict, loss_type=loss_type)
            else:
                train_edda(train_graphs, model, optimizer, task_names, device, meter, epoch, params, align_dict, loss_type=loss_type)
        else:
            # train(model, optimizer, device, meter, epoch, params,)
            train_d(model, optimizer, device, meter, epoch, params, domains=task_names)

                
        # 测试阶段
        if epoch % 1 == 0:
        
            total_result, result_json = evaluate_model(params, task_names, target_d=target_task, meter=meter, train_graphs=train_graphs, model=model, epoch=epoch, mode="val", prefix="**Finetune_")

            # Early stopping 和更新最佳模型
            if best_result is None or total_result[select_result]['auc'] > best_result[select_result]['auc']:
                best_result = total_result
                best_epoch = epoch
                patience_counter = 0  # 重置耐心计数器

                # 记录最好的模型参数
                best_model = copy.deepcopy(model.state_dict())
                best_auc = best_result[select_result]['auc']
            else:
                patience_counter += 1

            # 如果在若干个epoch内没有提升，提前停止训练
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch}, best result at epoch {best_epoch}")
                break
    
    final_result, final_result_json = evaluate_model(params, task_names, target_d=target_task, meter=meter, train_graphs=train_graphs, model=model, epoch=epoch, mode="test", prefix="Finetune_")
    print("**final_result: ", final_result)
    
    model.load_state_dict(best_model)
    final_result, final_result_json = evaluate_model(params, task_names, target_d=target_task, meter=meter, train_graphs=train_graphs, model=model, epoch=epoch, mode="test", prefix="Finetune_")
    print("**best_result: ", final_result)
    
    # 输出最佳情况的结果
    print(f"Training finished. Best result at epoch {best_epoch}:")
    print(best_result)
    del model
    del optimizer
    return final_result, final_result_json




#     model.train()
#     meter.record_time('begin')
#     # topk = params.topk
#     users, posItems, negItems = uniform_sample_new(len(task_dataloader.TOTAL_ITEM_ID_DICT), task_dataloader.TOTAL_TRAIN_RECORDS)

#     # users, posItems, negItems = demo_sample(len(task_dataloader.TOTAL_ITEM_ID_DICT), task_dataloader.TOTAL_TRAIN_RECORDS)
#     users, posItems, negItems = shuffle(users, posItems, negItems)
#         optimizer.zero_grad()
#         user, pos, neg = user.to(device), pos.to(device), neg.to(device)
#         bpr_loss, reg_loss = model.bpr_loss(user, pos, neg)
#         gcn_loss = bpr_loss + reg_loss * reg_lambda
#         gcn_loss.backward()
#         optimizer.step()


def train_d(model, optimizer, device, meter, epoch, params, domains):
    model.train()
    meter.record_time('begin')
    # topk = params.topk
    # users, posItems, negItems = uniform_sample_new(len(task_dataloader.TOTAL_ITEM_ID_DICT), task_dataloader.TOTAL_TRAIN_RECORDS)
    for domain in domains:
        start_time = time.time()
        users, posItems, negItems = uniform_sample_new_itemlist(list(task_dataloader.DOMAIN_TOTAL_ITEM_ID_DICT[domain].values()), task_dataloader.TOTAL_TRAIN_RECORDS_sep[domain])
        end_time = time.time()
        # users, posItems, negItems = demo_sample(len(task_dataloader.TOTAL_ITEM_ID_DICT), task_dataloader.TOTAL_TRAIN_RECORDS)
        users, posItems, negItems = shuffle(users, posItems, negItems)
        for user, pos, neg in minibatch(users, posItems, negItems, batch_size=params.bs):
            optimizer.zero_grad()
            user, pos, neg = user.to(device), pos.to(device), neg.to(device)
            bpr_loss, reg_loss = model.bpr_loss(user, pos, neg)
            gcn_loss = bpr_loss + reg_loss * reg_lambda
            gcn_loss.backward()
            optimizer.step()


def process_result(all_best_result):
    avg_best_auc = sum([result['result']['auc'] for result in all_best_result]) / len(all_best_result)

    avg_best_mean_auc = sum([result['result']['mean_auc'] for result in all_best_result]) / len(
        all_best_result)
    avg_best_mean_recall = sum([result['result']['mean_recall'] for result in all_best_result]) / len(
        all_best_result)
    avg_best_mean_precision = sum([result['result']['mean_precision'] for result in all_best_result]) / len(
        all_best_result)
    avg_best_mean_ndcg = sum([result['result']['mean_ndcg'] for result in all_best_result]) / len(
        all_best_result)
    avg_best_mean_mrr = sum([result['result']['mean_mrr'] for result in all_best_result]) / len(
        all_best_result)
    # 打印 UserNeg 结果
    print(f"Average Best AUC: {avg_best_auc}")
    print(f"Average Best Mean AUC: {avg_best_mean_auc}")
    print(f"Average Best Mean Recall: {avg_best_mean_recall}")
    print(f"Average Best Mean Precision: {avg_best_mean_precision}")
    print(f"Average Best Mean NDCG: {avg_best_mean_ndcg}")
    print(f"Average Best Mean MRR: {avg_best_mean_mrr}")
    # 记录 UserNeg 平均值

import time  # 导入 time 模块

if __name__ == '__main__':
    # 记录程序开始执行的时间
    start_time = time.time()
    

    
    params = load_model_args(LibMTL_args)

    if True:
        task_dataloader.NEG_SAMPLE_SIZE = params.NEG_SAMPLE_SIZE
        task_dataloader.dirname = params.dirname
        # set device
        # set_device(params.gpu)
        os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
        # os.environ["CUDA_VISIBLE_DEVICES"] = ""
        # set random seed
        device = f'cuda:{params.gpu}' if torch.cuda.is_available() else 'cpu'
        if params.runs == 1:
            set_random_seed(params.seed)
        # params.target
        reg_lambda = params.reg_lambda
        contrastive_lambda = params.contrastive_lambda
        temperature = params.temperature
        alpha = params.alpha
        loss_type = params.loss_type
        if params.ithresh <= 0 and params.uthresh > 0:
            params.ithresh = params.uthresh
        elif params.ithresh <= 0 and params.uthresh <= 0:
            params.ithresh = None
            params.uthresh = None
        
        if any(substring in params.dataset for substring in ["amazon_reviews", "AliCCP", "amazon_3_book_beauty_clothing_6month360_core20", "amazon_ATCCEHMS_1020_1years360_core10"]):        
            subdir = os.path.join(task_dataloader.dataset_base, params.dataset, task_dataloader.dirname)
            task_names = get_domains(subdir)
            finetune_task_names = configurations[params.dataset]["downstream"]["domains"]
            pretrain_task_names = configurations[params.dataset]["pretrain"]["domains"]
            print("Task names: ", task_names)
            print("Pretrain task names: ", pretrain_task_names)
            print("Finetune task names: ", finetune_task_names)
            # pretrain_task_names = ['d0', 'd1']
            # finetune_task_names = ['d2']
            # # task_dataloader.gen_all_similar_pairs(task_names, params.dataset, params.uthresh, params.ithresh)
            # task_dataloader.gen_all_similar_pairs(task_names, params.dataset, params.uthresh, params.ithresh)
        else:
            task_names = ['Arts', 'Inst', 'Music', 'Pantry', 'Video', 'Luxury']
        all_best_result = []
        all_final_result_json = [] 
        
        for i in range(params.runs):
        # Pretrain 过程
            print(f"Run {i + 1}")
            best_result = pretrain(params, pretrain_task_names)
            
            # Finetune 过程
            best_result, final_result_json = finetune(params, pretrain_task=pretrain_task_names, finetune_task=finetune_task_names)
            all_best_result.append(best_result)
            all_final_result_json.append(final_result_json)

        
        # Convert result json to native types (for json serializability)
        def convert_to_native_types(obj):
            if isinstance(obj, dict):
                return {str(k): convert_to_native_types(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_to_native_types(i) for i in obj]
            elif isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            else:
                return obj

        all_final_result_json = convert_to_native_types(all_final_result_json)
        print("All final results: ", all_final_result_json)



        # 打印参数
        for arg, value in vars(params).items():
            print(f"{arg}: {value}")
        print(f"Pretrain result: {all_best_result}")
        # 处理 Finetune 结果
        process_result(all_best_result)

        # 保存预训练模型
        # (假设这里有保存模型的代码，视具体情况而定)
        # 记录程序结束时间
        end_time = time.time()
        elapsed_time = end_time - start_time
        print(f"Execution time: {elapsed_time:.2f} seconds")
