import collections
import os.path
import pickle
import time
import torch

from LibMTL._record import _PerformanceMeter
from LibMTL.utils import set_random_seed, set_device
from LibMTL.config import LibMTL_args, prepare_args
from baseline.edda import EDDA
from util_functions import *
import task_dataloader 
from tqdm import tqdm
import warnings
import dgl
import scipy.sparse as sp
import random
import copy
from baseline.lightgcn import LightGCN
warnings.filterwarnings('ignore', category=UserWarning, message='TypedStorage is deprecated')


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

    csr_matrix = csr_matrix + csr_matrix.T
        # 创建 DOK 矩阵，逐元素插入
    # 创建 DOK 矩阵，逐元素插入 (u_num, i_num)
    dok_matrix = sp.dok_matrix((u_num, i_num), dtype=np.float32)  # 只需要 u_num 和 i_num 的矩阵
    for s, d in zip(src_np, dst_np):
        dok_matrix[s, d - u_num] = 1.0  # 注意 dst_id 偏移了 u_num

    return g, csr_matrix, dok_matrix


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


def combine_graphs_with_similarity(similarity_matrix, graph_csr):
    """
    将 DGL 图和相似度 CSR 矩阵相加并生成新的 DGL 图
    """

    # Step 2: 检查 CSR matrix 的维度是否匹配
    if graph_csr.shape != similarity_matrix.shape:
        raise ValueError("DGL graph and similarity matrix must have the same shape.")
    
    # Step 3: 将两个 CSR 矩阵相加
    combined_csr = graph_csr + similarity_matrix

    # Step 4: 将相加后的 CSR matrix 转换回 DGL graph
    src, dst = combined_csr.nonzero()
    combined_graph = dgl.graph((src, dst), num_nodes=combined_csr.shape[0])
    
    return combined_graph

def combine_graphs_with_similarity_v2(similarity_matrix, graph_csr):
    """
    将 DGL 图和相似度 CSR 矩阵相加并生成新的 DGL 图，同时返回边集合的分界点。
    """
    # Step 1: 检查 CSR matrix 的维度是否匹配
    if graph_csr.shape != similarity_matrix.shape:
        raise ValueError("DGL graph and similarity matrix must have the same shape.")

    # Step 2: 提取 graph_csr 和 similarity_matrix 中的边集合
    # graph_csr 的边
    graph_src, graph_dst = graph_csr.nonzero()
    graph_edges = torch.stack((graph_src, graph_dst), dim=1)  # (num_edges, 2)

    # similarity_matrix 的边
    sim_src, sim_dst = similarity_matrix.nonzero()
    sim_edges = torch.stack((sim_src, sim_dst), dim=1)  # (num_edges, 2)

    # Step 3: 合并边集合
    combined_edges = torch.cat([graph_edges, sim_edges], dim=0)

    # Step 4: 计算分界点
    boundary = graph_edges.shape[0]  # graph_csr 的边数

    # Step 5: 创建新的 DGL 图
    combined_graph = dgl.graph((combined_edges[:, 0], combined_edges[:, 1]), num_nodes=graph_csr.shape[0])

    return combined_graph, boundary



def main(params):
    top_ks=[10, 20]
    u_batch_size=1024
    
    print("PARAMS: ", params)
    FORMAT = '%(asctime)s: %(message)s'
    logging.basicConfig(filename='test_edda.log', format=FORMAT, level=logging.DEBUG)
    kwargs, optim_param, scheduler_param = prepare_args(params)

    device = f'cuda:{params.gpu}' if torch.cuda.is_available() else 'cpu'
    # device = "cpu"
    import os
    import re

    task_dataloader.NEG_SAMPLE_SIZE = params.NEG_SAMPLE_SIZE
    task_dataloader.dirname = params.dirname

    reg_lambda = params.reg_lambda
    alpha = params.alpha
    if params.ithresh <= 0 and params.uthresh > 0:
        params.ithresh = params.uthresh
    elif params.ithresh <= 0 and params.uthresh <= 0:
        params.ithresh = None
        params.uthresh = None
    subdir = os.path.join(task_dataloader.dataset_base, params.dataset, task_dataloader.dirname)

    task_names = get_domains(subdir)
    if len(params.exclude_domains) > 0:
        task_names = [task_name for task_name in task_names if task_name not in params.exclude_domains]

    target_d = params.target

    task_dataloader.task_dataloader(params.dataset, task_names, load_sim=check_load_text(params) , params=params)
    target_task = params.target

    task_dict = {task: {'metrics': ['NDCG20'],
                        'metrics_fn': NumMetric(),
                        'loss_fn': LightGCNLoss(),
                        'weight': [1 if target_task is None or task == target_task else 0]} for task in task_names}

    hidden_dim = params.hidden_dim
    kwargs['arch_args']['hidden_dim'] = hidden_dim
    meter = _PerformanceMeter(task_dict, True)
    train_graphs = create_train_graph(task_names)
    train_graphs['aggr'], graph_csr, graph_dok = create_aggr_graph()
    all_best_result = []
    all_final_result_json = []
    for i in range(params.runs):
        print(f"RUN {i}")
        if "edda" in params.model or "txbrgnn" in params.model:
            if len(task_names) == 1:
                train_graphs['combine'] = train_graphs["aggr"]
            else:
                if "v5" in params.model:
                    train_graphs['combine'] = combine_graphs_with_similarity_v2(similarity_matrix=task_dataloader.similarity_matrices["aggr"], graph_csr=graph_csr)
                else:
                    train_graphs["combine"] = combine_graphs_with_similarity(similarity_matrix=task_dataloader.similarity_matrices["aggr"], graph_csr=graph_csr)
        
        sim_dict = dict()
        
        if params.coe_dis != 0:
            if "edda" in params.model:
                if os.path.exists(f'align_dict/{params.dataset}_run_all.pth'):
                    align_dict = torch.load(f'align_dict/{params.dataset}_run_all.pth')
                else:
                    if not os.path.exists('align_dict'):
                        os.mkdir('align_dict')
                    align_dict = cal_align(task_names, train_graphs)
                    torch.save(align_dict, f'align_dict/{params.dataset}_run_all.pth')
                print("align_dict keys: ", align_dict.keys())
            else:
                align_dict = task_dataloader.domain_sim_pairs
        else:
            align_dict = None
        for task in train_graphs:
            train_graphs[task] = train_graphs[task].to(device)

        if "edda" == params.model:
            model = EDDA(task_names, params.hidden_dim, sim_dict=sim_dict,
                                graph_dict=train_graphs, edge_dropout=params.edge_dropout, device=device).to(device)
        elif "edda" in params.model or "txbrgnn" in params.model:
            print("PARAMS: ", task_names, params.hidden_dim, sim_dict, train_graphs, params.edge_dropout, params.n_layers, device)
            
            model_params = gen_model_params(params, task_names, device, train_graphs, sim_dict)
            model = edda_model_factory(params, device, model_params)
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

        optimizer = torch.optim.Adam(model.parameters(), lr=optim_param['lr'], weight_decay=optim_param['weight_decay'])

        best_result = None
        best_epoch = 0
        patience = params.pretrain_patience  # 设定patience，即多少个epoch没有提升就停止 2
        patience_counter = 0
        select_result = "result"
        zero_result, zero_json = evaluate_model(params, task_names, target_d=None, meter=meter, train_graphs=train_graphs, model=model, epoch=0, mode="test")
        print("Zero result: ", zero_result, zero_json)
        for epoch in range(params.epoch):
            # 训练阶段
            if params.model in params.multi_domain or "edda" in params.model or "txbrgnn" in params.model:
                train_edda(train_graphs, model, optimizer, task_names, device, meter, epoch, params, align_dict, loss_type=params.loss_type)
            else:
                train(model, optimizer, device, meter, epoch, params)
            
                
            # 测试阶段
            if epoch % 1 == 0:
                total_result, result_json = evaluate_model(params, task_names, target_d, meter, train_graphs, model, epoch)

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
        final_result, final_result_json = evaluate_model(params, task_names, target_d=None, meter=meter, train_graphs=train_graphs, model=model, epoch=epoch, mode="test")
        
        # 输出最佳情况的结果
        print(f"Training finished. Best result at epoch {best_epoch}:")
        print(best_result)
        print(f"RUN {i} val best result: {best_result}")
        print(f"RUN {i} test result: {final_result}")
        all_best_result.append(final_result)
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
        final_result_json = convert_to_native_types(final_result_json)
        all_final_result_json.append(final_result_json)
        # 删除模型及相关变量
        del model
        del optimizer

        # 清空 CUDA 缓存
        torch.cuda.empty_cache()
    return all_best_result, all_final_result_json





#     model.train()
#     meter.record_time('begin')
#     # topk = params.topk
#     users, posItems, negItems = uniform_sample_new(len(task_dataloader.TOTAL_ITEM_ID_DICT), task_dataloader.TOTAL_TRAIN_RECORDS)
#     # users, posItems, negItems = demo_sample(len(task_dataloader.TOTAL_ITEM_ID_DICT), task_dataloader.TOTAL_TRAIN_RECORDS)
#     users, posItems, negItems = shuffle(users, posItems, negItems)
#         optimizer.zero_grad()
#         user, pos, neg = user.to(device), pos.to(device), neg.to(device)
#             gcn_loss, _, _, _, _ = model.loss(torch.concat((user, user), dim=0), torch.concat((pos, neg), dim=0))
#         else:
        
#             bpr_loss, reg_loss = model.bpr_loss(user, pos, neg)
            
#             gcn_loss = bpr_loss + reg_loss * 1e-4

#         gcn_loss.backward()
#         optimizer.step()


import time
from collections import defaultdict

if __name__ == '__main__':
    # 记录开始时间
    start_time = time.time()
    
    import os
    import pprint
    params = load_model_args(LibMTL_args)
    # set device
    # set_device(params.gpu)
    task_dataloader.NEG_SAMPLE_SIZE = params.NEG_SAMPLE_SIZE
    # set random seed
    if params.runs == 1:
        set_random_seed(params.seed)
    
    print("PARAMS: ", params)
    all_best_result, all_final_result = main(params)

    final_json = aggregate_results_with_runs(all_final_result)
    print("Final JSON: ", final_json)
    import json
    os.makedirs("logs", exist_ok=True)
    with open(f"logs/{params.model}_{params.dataset}_aggregated_results.json", "w") as json_file:
        json.dump(final_json, json_file, indent=4)

    for arg, value in vars(params).items():
        print(f"{arg}: {value}")
    print(all_best_result)
    # UserNeg 相关计算
    avg_best_auc = sum([result['result']['auc'] for result in all_best_result]) / len(all_best_result)
    avg_best_mean_auc = sum([result['result']['mean_auc'] for result in all_best_result]) / len(all_best_result)
    avg_best_mean_recall = sum([result['result']['recall'] for result in all_best_result]) / len(all_best_result)
    avg_best_mean_precision = sum([result['result']['precision'] for result in all_best_result]) / len(all_best_result)
    avg_best_mean_ndcg = sum([result['result']['ndcg'] for result in all_best_result]) / len(all_best_result)
    
    # 打印 UserNeg 结果
    print(f"Average Best AUC: {avg_best_auc}")
    print(f"Average Best Mean AUC: {avg_best_mean_auc}")
    print(f"Average Best Mean Recall: {avg_best_mean_recall}")
    print(f"Average Best Mean Precision: {avg_best_mean_precision}")
    print(f"Average Best Mean NDCG: {avg_best_mean_ndcg}")
    
    
    try:
        # Target 相关计算（从 userneg 中提取）
        avg_best_auc_target = sum([result['result']['target_auc'] for result in all_best_result]) / len(all_best_result)
        avg_best_mean_auc_target = sum([result['result']['target_mean_auc'] for result in all_best_result]) / len(all_best_result)
        avg_best_mean_recall_target = sum([result['result']['target_mean_recall'] for result in all_best_result]) / len(all_best_result)
        avg_best_mean_precision_target = sum([result['result']['target_mean_precision'] for result in all_best_result]) / len(all_best_result)
        avg_best_mean_ndcg_target = sum([result['result']['target_mean_ndcg'] for result in all_best_result]) / len(all_best_result)

        # 打印 Target 结果
        print(f"Average Best AUC (Target): {avg_best_auc_target}")
        print(f"Average Best Mean AUC (Target): {avg_best_mean_auc_target}")
        print(f"Average Best Mean Recall (Target): {avg_best_mean_recall_target}")
        print(f"Average Best Mean Precision (Target): {avg_best_mean_precision_target}")
        print(f"Average Best Mean NDCG (Target): {avg_best_mean_ndcg_target}")

        # 记录 UserNeg 和 Target 平均值
    except:
        print("target not found")
        
    
    # 计算并打印执行时间
    end_time = time.time()
    elapsed_time = end_time - start_time
    print(f"Execution time: {elapsed_time:.2f} seconds")
