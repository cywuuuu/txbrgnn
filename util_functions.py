import collections
import logging
import math
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import re
import os
import task_dataloader
from sklearn.metrics import roc_auc_score, accuracy_score, log_loss
from baseline.txbrgnn import TxBrGNN
from baseline.edda import EDDA
from LibMTL.loss import AbsLoss
from LibMTL.metrics import AbsMetric
from reckit import randint_choice
def get_common_args(parser):
    # 定义两个模型共有的参数
    parser.add_argument('--model', default='lgn', type=str, help='Model name: choose between "txbrgnn", "edda", "lgn"')
    parser.add_argument('--dirname', default='splits', type=str, help='Directory name of the domain split CSVs inside the dataset folder')
    parser.add_argument('--gpu', type=str, default='0', help='GPU card ID')  # 保持为0
    parser.add_argument('--dataset', type=str, default='amazon_ATCCEHMS_1020_1years360_core10', help='dataset name [amazon_ATCCEHMS_1020_1years360_core10, amazon_3_book_beauty_clothing_6month360_core20]')  # 保持amazon_reviews
    parser.add_argument('--userb4item_datasets', type=bool, default=True, help='user before item')  # 修改为5000
    parser.add_argument('--epoch', type=int, default=5000, help='number of epochs')  # 修改为5000
    parser.add_argument('--seed', type=int, default=2024, help='random seed')  # 保持3434
    parser.add_argument('--bs', default=4096, type=int, help='batch size')  # 保持8192
    parser.add_argument('--target', nargs='+', default=["d7"], help='Target tasks')  # 保持d2
    parser.add_argument('--NEG_SAMPLE_SIZE', type=int, default=100, help='Negative sample size')  # 保持5
    # 修改 multi_domain 为给定的值
    parser.add_argument('--multi_domain', nargs='+', default=["edda", "txbrgnn", "edda"], help='Multi-domain recommendation')
    parser.add_argument('--reg_lambda', type=float, default=5e-5, help='Regularization lambda')  # 保持0.001
    parser.add_argument("--contrastive_lambda", type=float, default=1e-4, help='Contrastive loss lambda')  # 保持0.1
    parser.add_argument("--temperature", type=float, default=0.15, help='Temperature for contrastive loss')  # 保持0.1
    parser.add_argument('--runs', type=int, default=3, help='Number of runs')  # 保持为1
    parser.add_argument("--ft_prt_task", type=int, default=0, help='finetune with pretrain task data')  # 保持0
    parser.add_argument('--uthresh', type=float, default=-1, help='uthresh')  # 保持0.5
    parser.add_argument('--ithresh', type=float, default=-1, help='uthresh')  # 保持0.5
    parser.add_argument('--alpha', type=float, default=0.1, help='alpha')  # 保持0.5
    parser.add_argument("--topks", nargs='+', default=[10, 20], help='Top K items to recommend')  # 保持1
    parser.add_argument("--exclude_domains", nargs='+', default=[ "d4", "d5", "d6"], help='Domains to exclude')  # 保持1
    parser.add_argument("--loss_type", type=str, default="bpr", help='Loss type')  # 保持bpr
    parser.add_argument("--nce_neg_sample_size", type=int, default=256, help='Negative sample size for NCE loss')  # 保持5
    parser.add_argument("--pretrain_patience", type=int, default=10, help='Patience for pretraining')  # 保持5
    parser.add_argument("--finetune_patience", type=int, default=10, help='Patience for finetuning')  # 保持5
    return parser

def get_custom_ours_args(parser):
    # EDDA模型特定的参数
    parser.add_argument('--lr', type=float, default=0.001, help='learning rate')  # 保持0.005
    parser.add_argument('--input_size', default=128, type=int, help='input size')  # 保持128
    parser.add_argument('--hidden_dim', default=1024, type=int, help='hidden dimension')  # 修改为1024
    parser.add_argument('--topk', default=1, type=int, help='Top K items to recommend')  # 保持1
    
    parser.add_argument('--coe_dis', default=0.3, type=float, help='coefficient of discrepancy loss')  # 修改为0.0
    parser.add_argument('--edge_dropout', default=0.3, type=float, help='Edge dropout ratio for EDDA')  # 保持0.3
    parser.add_argument('--dataset_path', default='/', type=str, help='dataset path')  # 保持/
    parser.add_argument('--n_layers', default=2, type=int, help='number of layers in EDDA')  # 保持1
    parser.add_argument('--pretrain_path', type=str, default=None, help='Path to pre-trained model')  # 保持None
    parser.add_argument('--thres', default=-1, type=float, help='threshold for graph similarity, -1 for average')  # 保持-1

    return parser

def get_prft_ours_args(parser):
    # EDDA模型特定的参数
    parser.add_argument('--lr', type=float, default=0.001, help='learning rate')  # 保持0.005
    parser.add_argument('--input_size', default=128, type=int, help='input size')  # 保持128
    parser.add_argument('--hidden_dim', default=64, type=int, help='hidden dimension')  # 修改为1024
    parser.add_argument('--topk', default=1, type=int, help='Top K items to recommend')  # 保持1
    parser.add_argument('--coe_dis', default=0.3, type=float, help='coefficient of discrepancy loss')  # 修改为0.0
    parser.add_argument('--edge_dropout', default=0.3, type=float, help='Edge dropout ratio for EDDA')  # 保持0.3
    parser.add_argument('--dataset_path', default='/', type=str, help='dataset path')  # 保持/
    parser.add_argument('--n_layers', default=2, type=int, help='number of layers in EDDA')  # 保持1
    parser.add_argument('--pretrain_path', type=str, default=None, help='Path to pre-trained model')  # 保持None
    parser.add_argument('--thres', default=-1, type=float, help='threshold for graph similarity, -1 for average')  # 保持-1

    return parser



def get_edda_args(parser):
    # EDDA模型特定的参数
    parser.add_argument('--lr', type=float, default=0.001, help='learning rate')
    parser.add_argument('--input_size', default=128, type=int, help='input size')
    parser.add_argument('--hidden_dim', default=128, type=int, help='hidden dimension')
    parser.add_argument('--aggr_dim', default=64, type=int, help='aggregation dimension')
    parser.add_argument('--topk', default=1, type=int, help='Top K items to recommend')
    parser.add_argument('--coe_dis', default=0, type=float, help='coefficient of discrepancy loss')
    parser.add_argument('--edge_dropout', default=0.3, type=float, help='Edge dropout ratio for EDDA')
    parser.add_argument('--dataset_path', default='/', type=str, help='dataset path')
    parser.add_argument('--n_layers', default=2, type=int, help='number of layers in EDDA')
    parser.add_argument('--pretrain_path', type=str, default=None, help='Path to pre-trained model')
    parser.add_argument('--thres', default=-1, type=float, help='threshold for graph similarity, -1 for average')

    return parser

def get_lgn_args(parser):
    # LightGCN模型特定的参数
    parser.add_argument('--input_size', default=128, type=int, help='input size')
    parser.add_argument('--bpr_batch', type=int, default=2048, help='batch size for BPR loss training')
    parser.add_argument('--hidden_dim', type=int, default=64, help='embedding size of LightGCN')
    parser.add_argument('--n_layers', type=int, default=2, help='number of layers in LightGCN')
    parser.add_argument('--lr', type=float, default=0.001, help='learning rate for LightGCN')
    parser.add_argument('--decay', type=float, default=1e-3, help='L2 weight decay for LightGCN')
    parser.add_argument('--dropout', type=int, default=0, help='whether to use dropout')
    parser.add_argument('--keepprob', type=float, default=0.6, help='dropout keep probability')
    parser.add_argument('--a_fold', type=int, default=100, help='fold number to split large adj matrix')
    parser.add_argument('--testbatch', type=int, default=1024, help='batch size for testing')
    parser.add_argument('--tensorboard', type=int, default=1, help='enable tensorboard')
    parser.add_argument('--comment', type=str, default="lgn", help='comment for model logging')
    parser.add_argument('--load', type=int, default=0, help='whether to load a pre-trained model')
    parser.add_argument('--pretrain', type=int, default=0, help='use pre-trained weights or not')
    parser.add_argument('--neg_mode', type=str, default='random', help='negative sampling mode')
    parser.add_argument('--coe_dis', default=0, type=float, help='coefficient of discrepancy loss')
    parser.add_argument('--edge_dropout', default=0.3, type=float, help='Edge dropout ratio for EDDA')  # 保持0.3

    return parser


def load_model_args(parser, custom_config_file=None):
    # 添加通用参数，包括model参数
    parser = get_common_args(parser)
    args, _ = parser.parse_known_args()  # 暂时解析已知参数，特别是model
    
    # 根据选择的模型加载对应的参数
    if 'edda' in args.model:
        parser = get_edda_args(parser)
    elif args.model == 'lgn':
        parser = get_lgn_args(parser)
    elif 'txbrgnn' in args.model:
        parser = get_custom_ours_args(parser)
    else:
        raise ValueError("Invalid model name. Choose either 'edda' or 'lgn'.")
    args = parser.parse_args()  # 最终解析所有参数
    print(args)
    return args  # 最终解析所有参数

    


configurations = {
    "amazon_ATCCEHMS_1020_1years360_core10": {
        "pretrain": {
            "domains": ["d0", "d1", "d2", "d3",]
        },
        "downstream": {
            "domains": ["d7"],

        }
    },
    "amazon_ATCCEHMS_1020_1years360_core10_cleaned_SFR-Embedding-Mistral": {
        "pretrain": {
            "domains": ["d0", "d1", "d2", "d3",]
        },
        "downstream": {
            "domains": ["d7"],

        }
    },
    "amazon_3_book_beauty_clothing_6month360_core20": {
        "pretrain": {
            "domains": ["d0", "d1"]
            # "domains": ["d2"],
        },
        "downstream": {
            "domains": ["d2"],
        }
    }
    ,
    "amazon_ATCCEHMS_1020_1years360_core10_cleaned_bert-base-uncased": {
        "pretrain": {
            "domains": ["d0", "d1", "d2", "d3", "d4", "d5"]
        },
        "downstream": {
            "domains": ["d7"],
        }
    },
    "amazon_4_620_6month360_core20_cleaned_bert-base-uncased": {
        "pretrain": {
            "domains": ["d0", "d1"]
        },
        "downstream": {
            "domains": ["d2"],
        }
    }
}
def evaluate_model(params, task_names, target_d, meter, train_graphs, model, epoch, mode="val", prefix=""):
    if params.model in params.multi_domain or "edda" in params.model or "txbrgnn" in params.model:
        # result_interactneg = test_edda_interactneg(train_graphs, model, task_names, meter, epoch, 'test')
        result, record_json = test_generic(model, task_names, meter, epoch, mode=mode, userneg=False, train_graph=train_graphs, model_name=params.model, target_d=target_d, top_ks=params.topks)

        # result_user = test_generic(model, task_names, meter, epoch, mode=mode, userneg=True, train_graph=train_graphs, model_name=params.model, target_d=target_d)

        total_result = {"result": result, }

        print("====================================")

        print(f"[EPOCH {epoch}] ({mode}) {prefix}result: {result}")

        print("====================================")



    else:
        result, record_json = test_generic(model, task_names, meter, epoch, mode=mode, userneg=False, model_name=params.model, target_d=target_d, top_ks=params.topks)

        # result_user = test_generic(model, task_names, meter, epoch, mode=mode, userneg=True, model_name=params.model, target_d=target_d)
        total_result = {"result": result}

        print("====================================")

        print(f"[EPOCH {epoch}] ({mode}) {prefix}result: {result}")

        print("====================================")

                

                
    return total_result, record_json


from collections import defaultdict
def aggregate_results_with_runs(results_list):
    # 用于存储所有的统计值
    aggregated = defaultdict(lambda: defaultdict(list))
    runs = []  # 用于单独记录每个运行的结果

    # 遍历每个 run 的结果
    for run_result in results_list:
        runs.append(run_result)  # 保存每个单独的运行结果
        for key, metrics in run_result.items():
            for metric, value in metrics.items():
                if isinstance(value, list):
                    # 如果是 list, 则添加每个值
                    aggregated[key][metric].append(value)
                else:
                    # 直接添加非列表值
                    aggregated[key][metric].append(value)

    # 计算平均值和方差
    final_result = {"runs": runs}  # 添加所有运行的记录
    for key, metrics in aggregated.items():
        final_result[key] = {}
        for metric, values in metrics.items():
            if isinstance(values[0], list):
                # 对 list 的每个元素单独求平均和方差
                arr = np.array(values)  # 转为二维数组
                mean = arr.mean(axis=0).tolist()
                var = arr.var(axis=0).tolist()
                final_result[key][metric] = {'mean': mean, 'variance': var}
            else:
                # 对非列表值直接求平均和方差
                mean = np.mean(values)
                var = np.var(values)
                final_result[key][metric] = {'mean': mean, 'variance': var}

    return final_result
def get_records(mode, domain, userneg=False, use_total_graph=True):

    if use_total_graph:
        item_id_dict = task_dataloader.TOTAL_ITEM_ID_DICT
        if userneg:
            if mode == 'train' or mode == 'val':
                return task_dataloader.TOTAL_TRAIN_RECORDS_sep[domain], task_dataloader.TOTAL_VAL_RECORDS_sep_userneg[domain], item_id_dict

            else:
                return task_dataloader.TOTAL_TRAIN_RECORDS_sep[domain], task_dataloader.TOTAL_TEST_RECORDS_sep_userneg[domain], item_id_dict

        else:
            if mode == 'train' or mode == 'val':
                return task_dataloader.TOTAL_TRAIN_RECORDS_sep[domain], task_dataloader.TOTAL_VAL_RECORDS_sep_interneg[domain], item_id_dict

            else:
                return task_dataloader.TOTAL_TRAIN_RECORDS_sep[domain], task_dataloader.TOTAL_TEST_RECORDS_sep_interneg[domain], item_id_dict

    else:
        item_id_dict = task_dataloader.ITEM_ID_DICT[domain]

        if userneg:
            if mode == 'val':
                return task_dataloader.TRAIN_RECORDS[domain], task_dataloader.VAL_RECORDS_userneg[domain], item_id_dict

            else:
                return task_dataloader.TRAIN_RECORDS[domain], task_dataloader.TEST_RECORDS_userneg[domain], item_id_dict

        else:
            if mode == 'val':
                return task_dataloader.TRAIN_RECORDS[domain], task_dataloader.VAL_RECORDS[domain], item_id_dict

            else:
                return task_dataloader.TRAIN_RECORDS[domain], task_dataloader.TEST_RECORDS[domain], item_id_dict



def gen_model_params(params, task_names, device, train_graphs, sim_dict):
    use_complex_mlp = False
    aug_graph_name = "combine"
    use_complex_mlp, aug_graph_name, use_text_emb, use_id_emb, use_aug_graph = False, "combine", True, True, True
    model_params = {

                "tasks": task_names,
                "hidden_dim": params.hidden_dim,
                "sim_dict": sim_dict,
                "graph_dict": train_graphs,
                "edge_dropout": params.edge_dropout,
                "n_layers": params.n_layers,
                "use_text_emb": use_text_emb, 
                "use_id_emb": use_id_emb,
                "use_aug_graph": use_aug_graph,
                "alpha": params.alpha,
                "use_complex_mlp": use_complex_mlp,
                "aug_graph_name": aug_graph_name,
                "device": device
            }

    
    return model_params




def train(model, optimizer, device, meter, epoch, params):
    model.train()
    meter.record_time('begin')

    # 采样方式根据 loss_type 选择
    if params.loss_type == "bpr":
        users, posItems, negItems = bpr_sample(len(task_dataloader.TOTAL_ITEM_ID_DICT), task_dataloader.TOTAL_TRAIN_RECORDS)
    elif params.loss_type == "nce":
        users, posItems, negItems = infonce_sample(len(task_dataloader.TOTAL_ITEM_ID_DICT), task_dataloader.TOTAL_TRAIN_RECORDS, neg_sample=params.nce_neg_sample_size)
    else:
        raise ValueError(f"Unsupported loss_type: {params.loss_type}")

    users, posItems, negItems = shuffle(users, posItems, negItems)

    for user, pos, neg in minibatch(users, posItems, negItems, batch_size=params.bs):
        optimizer.zero_grad()
        user, pos, neg = user.to(device), pos.to(device), neg.to(device)

        if params.loss_type == "bpr":
            main_loss, reg_loss = model.bpr_loss(user, pos, neg)
        elif params.loss_type == "nce":
            main_loss, reg_loss = model.nce_loss(user, pos, neg)

        # contrastive loss 可选：如果你想在 train 中也加 modal_contrastive_loss，可以取消注释下行并设定相关参数
        # modal_contrastive_loss = model.modal_contrastive_loss(user, pos, temperature=params.temperature)
        # gcn_loss = main_loss + reg_loss * reg_lambda + contrastive_lambda * modal_contrastive_loss

        gcn_loss = main_loss + reg_loss * params.reg_lambda
        gcn_loss.backward()
        optimizer.step()

        # 可选记录 loss 日志
        # meter.losses['total']._update_loss(main_loss, reg_loss * reg_lambda)
        # meter.update(0, 1, 'total')

    meter.record_time('end')
    meter.get_score('train')
    meter.display(epoch=epoch, mode='train')
    meter.reinit()
def train_edda(graph, model, optimizer, domains, device, meter, epoch, params, align_dict=None, loss_type="bpr"):
    model.train()
    meter.record_time('begin')
    topk = params.topk
    for domain in domains:

        if params.loss_type == "bpr":
            users, posItems, negItems = bpr_sample(len(task_dataloader.ITEM_DICT[domain]), task_dataloader.TRAIN_RECORDS[domain])
        elif params.loss_type == "nce":
            users, posItems, negItems = infonce_sample(len(task_dataloader.ITEM_DICT[domain]), task_dataloader.TRAIN_RECORDS[domain], neg_sample=params.nce_neg_sample_size)
        # users, posItems, negItems = uniform_sample_new(len(task_dataloader.ITEM_DICT[domain]), task_dataloader.TRAIN_RECORDS[domain])
        users, posItems, negItems = shuffle(users, posItems, negItems)
        for user, pos, neg in minibatch(users, posItems, negItems, batch_size=params.bs):
            optimizer.zero_grad()
            user, pos, neg = user.to(device), pos.to(device), neg.to(device)
            if loss_type == "bpr":
                main_loss, reg_loss = model.bpr_loss(graph[domain], user, pos, neg, domain, mode='dis_all')
            elif loss_type == "nce":
                main_loss, reg_loss = model.nce_loss(graph[domain], user, pos, neg, domain, mode='dis_all')
            if params.model == "txbrgnn":
                modal_contrastive_loss = model.modal_contrastive_loss(graph[domain], user, pos, domain, temperature=params.temperature)
                gcn_loss = main_loss + reg_loss * params.reg_lambda + params.contrastive_lambda * modal_contrastive_loss
            else:
                gcn_loss = main_loss + reg_loss * params.reg_lambda
            gcn_loss.backward()
            optimizer.step()
            meter.losses[domain]._update_loss(main_loss, reg_loss * params.reg_lambda)
            meter.update(0, 1, domain)

    if params.coe_dis != 0 and "edda" in params.model:
        for i in range(len(domains)):
            for j in range(len(domains)):
                if i != j:
                    d1, d2 = domains[i], domains[j]
                    optimizer.zero_grad()
                    align_loss = model.cal_align_loss(d1, d2, align_dict[(d1, d2)][topk]) * params.coe_dis
                    align_loss.backward()
                    optimizer.step()

    meter.record_time('end')
    meter.get_score('train')
    meter.display(epoch=epoch, mode='train')
    meter.reinit()




'''
{
    "{domain1}": {
        "auc": auc,
        "recall": recall,
        "precision": precision,
        "ndcg": ndcg,
    }, 
    ...
    "total":{
        
    }, 
    "target_domain": {
        "{domain1}": {
            "auc": auc,
            "recall": recall,
            "precision": precision,
            "ndcg": ndcg,
        }, 
    }
}
'''

def check_load_text(params):
    return "edda" in params.model or "txbrgnn" in params.model

def test_generic(model, domains, meter, epoch, mode, userneg=False, train_graph=None, model_name='lgn', top_ks=[1, 10, 20, 50], u_batch_size=1024, target_d=None):

    model.eval()

    rating_list = []

    label_list = []

    usercnt_list = []

    intercnt_list = []

    recall_list = []

    precision_list = []

    ndcg_list = []

    mrr_list = []

    auc_list = []

    
    # 目标域专用列表
    target_rating_list = []

    target_label_list = []

    target_usercnt_list = []

    target_recall_list = []

    target_precision_list = []

    target_ndcg_list = []

    target_mrr_list = []

    target_auc_list = []


    # 新的结果字典
    detailed_results = {

        "total": {},
        f"target_domain[{target_d}]": {}
    }


    if mode == 'val':
        meter.has_val = True
    use_total_graph = train_graph is None
    for i, domain in enumerate(domains):

        train_records, test_records, item_id_dict = get_records(mode, domain, userneg, use_total_graph)


        if not use_total_graph:
            result = test_model_common(model, train_records, test_records, domain, graph=train_graph[domain], arch="cross", top_ks=top_ks, u_batch_size=1024, item_id_dict=item_id_dict)

        else:
            result = test_model_common(model, train_records, test_records, domain, graph=None, arch="all", top_ks=top_ks, u_batch_size=u_batch_size, item_id_dict=item_id_dict)


        auc, recall, precision, ndcg, mrr, label, rating, usercnt = result
        users_num = len(test_records)

        interaction_num = sum(len(r) for r in test_records.values())

        # 更新总体列表
        rating_list.extend(rating)

        label_list.extend(label)

        usercnt_list.append(usercnt)

        intercnt_list.append(interaction_num)

        recall_list.append(recall)

        precision_list.append(precision)

        ndcg_list.append(ndcg)

        mrr_list.append(mrr)

        auc_list.append(auc)


        # 更新详细结果字典
        detailed_results[domain] = {

            "auc": auc,
            "recall": recall,
            "precision": precision,
            "ndcg": ndcg,
        }


        # 添加目标域数据
        if target_d is not None and domain in target_d:
            target_rating_list.extend(rating)

            target_label_list.extend(label)

            target_usercnt_list.append(usercnt)

            target_recall_list.append(recall)

            target_precision_list.append(precision)

            target_ndcg_list.append(ndcg)

            target_mrr_list.append(mrr)

            target_auc_list.append(auc)


            detailed_results[f"target_domain[{target_d}]"] = {

                "auc": auc,
                "recall": recall,
                "precision": precision,
                "ndcg": ndcg,
            }


        print(f"EPOCH [{epoch}] DOMAIN[{domain}] [|SEP|: {'User Neg' if userneg else 'Inter Neg'} {task_dataloader.NEG_SAMPLE_SIZE}]: AUC: {auc}, recall: {recall}, precision: {precision}, ndcg: {ndcg}, mrr: {mrr}")


    # 计算总体指标
    # total_auc = roc_auc_score(label_list, rating_list)
    print(f"Total user count: {usercnt_list}")

    print(f"Total interaction count: {intercnt_list}")

    total_usercnt = sum(usercnt_list)

    total_inercnt = sum(intercnt_list)

    total_auc = sum([x * y for x, y in zip(intercnt_list, auc_list)]) / total_inercnt

    total_precision = sum([x * y for x, y in zip(usercnt_list, precision_list)]) / total_usercnt

    total_recall = sum([x * y for x, y in zip(usercnt_list, recall_list)]) / total_usercnt

    total_ndcg = sum([x * y for x, y in zip(usercnt_list, ndcg_list)]) / total_usercnt

    total_mrr = sum([x * y for x, y in zip(usercnt_list, mrr_list)]) / total_usercnt

    mean_recall = sum(recall_list) / len(recall_list)

    mean_precision = sum(precision_list) / len(precision_list)

    mean_ndcg = sum(ndcg_list) / len(ndcg_list)

    mean_mrr = sum(mrr_list) / len(mrr_list)

    mean_auc = sum(auc_list) / len(auc_list)


    total_result = {

        'auc': total_auc, 
        'recall': total_recall, 
        'precision': total_precision, 
        'ndcg': total_ndcg, 
        'mrr': total_mrr,

        "precision_list": precision_list, 
        "recall_list": recall_list, 
        "ndcg_list": ndcg_list,
        "auc_list": auc_list,
        "mrr_list": mrr_list,

        "mean_recall": mean_recall, 
        "mean_precision": mean_precision, 
        "mean_ndcg": mean_ndcg, 
        "mean_mrr": mean_mrr, 
        "mean_auc": mean_auc
    }


    detailed_results["total"] = {

        "auc": total_auc,
        "recall": total_recall,
        "precision": total_precision,
        "ndcg": total_ndcg,
    }


    if target_d is not None:
        # 目标域的指标
        target_auc = roc_auc_score(target_label_list, target_rating_list) if target_label_list else None


        target_usercnt = sum(target_usercnt_list)

        
        target_precision = (sum([x * y for x, y in zip(target_usercnt_list, target_precision_list)]) / target_usercnt) if target_usercnt else None

        target_recall = (sum([x * y for x, y in zip(target_usercnt_list, target_recall_list)]) / target_usercnt) if target_usercnt else None

        target_ndcg = (sum([x * y for x, y in zip(target_usercnt_list, target_ndcg_list)]) / target_usercnt) if target_usercnt else None

        target_mrr = (sum([x * y for x, y in zip(target_usercnt_list, target_mrr_list)]) / target_usercnt) if target_usercnt else None

        
        
        target_mean_recall = (sum(target_recall_list) / len(target_recall_list)) if target_recall_list else None

        target_mean_precision = (sum(target_precision_list) / len(target_precision_list)) if target_precision_list else None

        target_mean_ndcg = (sum(target_ndcg_list) / len(target_ndcg_list)) if target_ndcg_list else None

        target_mean_mrr = (sum(target_mrr_list) / len(target_mrr_list)) if target_mrr_list else None

        target_mean_auc = (sum(target_auc_list) / len(target_auc_list)) if target_auc_list else None


        total_result.update({

                    # 目标域的平铺结果
            'target_auc': target_auc, 
            
            'target_recall': target_recall, 
            'target_precision': target_precision, 
            'target_ndcg': target_ndcg, 
            'target_mrr': target_mrr,
            
            "target_mean_auc": target_mean_auc,

            
            "target_mean_recall": target_mean_recall, 
            "target_mean_precision": target_mean_precision, 
            "target_mean_ndcg": target_mean_ndcg, 
            "target_mean_mrr": target_mean_mrr

            
        })

    return total_result, detailed_results




def edda_model_factory(params, device, model_params):

    if params.model == "edda":
        model = EDDA(**model_params).to(device)

    elif params.model == "txbrgnn":
        model = TxBrGNN(**model_params).to(device)

    elif params.model == "edda":
        model = EDDA(**model_params).to(device)

    else:
        raise ValueError(f'Model {params.model} not found')

    
    return model

def get_domains(directory):

    # 使用集合来存储 domain，避免重复
    domains = set()

    
    # 正则表达式匹配 {domain}_train/val/test.csv
    pattern = re.compile(r'^(d\d+)_(train|val|test)\.csv$')

    
    # 遍历文件夹中的文件
    for filename in os.listdir(directory):

        match = pattern.match(filename)

        if match:
            domain = match.group(1)  # 获取 domain 部分

            domains.add(domain)


    return sorted(list(domains))

    
class LightGCNLoss(AbsLoss):

    r"""The Mean Square Error loss function.
    """

    def __init__(self):

        super(LightGCNLoss, self).__init__()


    def compute_loss(self, bpr_loss, reg_loss):

        r"""
        """
        loss = bpr_loss + reg_loss

        return loss

    def _update_loss(self, pred, gt):

        loss = self.compute_loss(pred, gt)

        self.record.append(loss.item())

        self.bs.append(1)

        return loss


class MSELoss(AbsLoss):

    r"""The Mean Square Error loss function.
    """

    def __init__(self):

        super(MSELoss, self).__init__()


        self.loss_fn = nn.MSELoss()


    def compute_loss(self, pred, gt):

        r"""
        """
        pred = pred.squeeze(1)

        loss = self.loss_fn(pred, gt)

        return loss


class NumMetric(AbsMetric):

    r"""Calculate the Mean Absolute Error.
    """

    def __init__(self):

        super(NumMetric, self).__init__()


    def update_fun(self, preded, gt):

        r"""
        """
        self.record.append(preded)

        self.bs.append(gt)


    def score_fun(self):

        r"""
        """
        if len(self.bs) == 0:

            return [0]

        return [(sum(self.record) / sum(self.bs))]


    def __str__(self) -> str:

        return f"NumMetric(record={self.record}, bs={self.bs}, score={self.score_fun()})"


class MSEMetric(AbsMetric):

    r"""Calculate the Mean Square Error.
    """

    def __init__(self):

        super(MSEMetric, self).__init__()


    def update_fun(self, preded, gt):

        r"""
        """
        pred = preded.clone()

        pred = pred.squeeze(1)

        # pred[pred < 1] = 1
        # pred[pred > 5] = 5
        self.record.append(((pred - gt) ** 2).sum().item())

        self.bs.append(pred.size()[0])


    def score_fun(self):

        r"""
        """
        return [(sum(self.record) / sum(self.bs))]



def test_one_batch(X, topks):

    sorted_items = X[0].numpy()

    groundTrue = X[1]

    r = getLabel(groundTrue, sorted_items)  # r equals to unisrec's pos_idx

    pre, recall, ndcg, mrr = [], [], [], []  # 添加 mrr 列表


    for k in topks:
        ret = RecallPrecision_ATk(groundTrue, r, k)

        pre.append(ret['precision'])

        recall.append(ret['recall'])

        ndcg.append(NDCGatK_r(groundTrue, r, k))

        # mrr.append(MRRatK_r(r, k))  # 调用 MRRatK_r 计算 MRR@K

    return {'recall': np.array(recall),

            'precision': np.array(pre),
            'ndcg': np.array(ndcg),
            'mrr': 0}  # 返回 MRR 的结果



def getUsersRating(batch_users, items, model, task=None, graph=None, arch='normal'):

    if arch == "all":
        return model.getUsersRating(batch_users, items, mode=arch)

    if arch == "cross":
        return model.getUsersRatingCross(batch_users, items, graph, task, mode='normal')

    mode = 'dis_all' if arch.startswith('dis') else 'normal'

    return model.getUsersRating(batch_users, items, graph, task, mode=mode)




def get_topK_itemids(rating_tensor, test_record, maxK, batch_users):


    u_batch_size = rating_tensor.shape[0]

    rating_K = torch.zeros((u_batch_size, maxK), dtype=torch.long)  # 初始化 rating_K 大小，存放 itemid

    rating_tensor = rating_tensor.to("cpu")

    for user_idx, user_id in enumerate(batch_users):

        # 获取当前用户的 test_record 中所有 itemid
        test_items = [itemid for itemid, _ in test_record[user_id]]

        
        # 从 rating tensor 中获取当前用户对这些 itemid 的评分
        user_ratings = rating_tensor[user_idx, test_items]

        
        # 对评分进行降序排序并获取排序后的索引
        _, top_indices = torch.topk(user_ratings, k=min(maxK, len(test_items)), dim=0)

        
        # 通过索引找到 topK 对应的 itemid
        top_itemids = torch.tensor(test_items)[top_indices]

        
        # 将 topK itemid 存入 rating_K
        rating_K[user_idx, :top_itemids.shape[0]] = top_itemids

    
    return rating_K

def test_model_common(model, train_records, test_records, task=None, graph=None, arch='normal', top_ks=[1, 10, 20, 50], u_batch_size=1024, item_id_dict=None):

    model.eval()

    max_K = max(top_ks)

    results = {'precision': np.zeros(len(top_ks)),
               'recall': np.zeros(len(top_ks)),
               'ndcg': np.zeros(len(top_ks)),
               'mrr': np.zeros(len(top_ks)),
               'auc': 0.0}

    with torch.no_grad():

        users = list(test_records.keys())

        label_list, score_list, rating_full_list, groundTrue_list = [], [], [], []

        # Initialize test items (all items in the dataset)
        test_items_all = torch.LongTensor(range(max(item_id_dict.values()) + 1)).to(model.device) if task_dataloader else None

        for batch_users in minibatch(users, batch_size=u_batch_size):

            # Prepare the test batch
            test_user_idx = torch.LongTensor([idx for idx, u in enumerate(batch_users) for _ in test_records[u]])
            test_items = torch.LongTensor([r[0] for u in batch_users for r in test_records[u]])
            train_allPos = [train_records[u] for u in batch_users]

            groundTrue = [[r[0] for r in test_records[u] if r[1] == 1] for u in batch_users]

            # Compute user ratings for all items
            rating = getUsersRating(torch.LongTensor(batch_users).to(model.device), test_items_all, model, task, graph, arch).cpu()

            rating_mask = rating.clone()
            exclude_index, exclude_items = [], []

            for range_i, items in enumerate(train_allPos):
                exclude_index.extend([range_i] * len(items))
                exclude_items.extend(items)

            rating_mask[exclude_index, exclude_items] = -(1 << 10)  # or you could use -inf

            rating_K = get_topK_itemids(rating_mask, test_records, max_K, batch_users)
            # Mask the items that are already in the training set

            rating_full_list.append(rating_K.cpu())
            groundTrue_list.append(groundTrue)

            # Collect labels and scores for evaluation
            labels = torch.LongTensor([r[1] for u in batch_users for r in test_records[u]]).to(model.device)
            score_list.append(rating[test_user_idx.cpu(), test_items.cpu()])
            label_list.append(labels)

        # Compute AUC
        label_list = torch.cat(label_list)
        score_list = torch.cat(score_list)

        labels = label_list.cpu().numpy()
        predictions = score_list.cpu().numpy()

        results['auc'] = roc_auc_score(labels, predictions)

        # Compute Precision, Recall, NDCG, and MRR
        for rating_K, groundTrue in zip(rating_full_list, groundTrue_list):

            batch_result = test_one_batch((rating_K, groundTrue), topks=top_ks)

            results['recall'] += batch_result['recall']
            results['precision'] += batch_result['precision']
            results['ndcg'] += batch_result['ndcg']
            results['mrr'] += batch_result['mrr']

        num_users = len(users)
        results['recall'] /= num_users
        results['precision'] /= num_users
        results['ndcg'] /= num_users
        results['mrr'] /= num_users

        results = {k: np.round(v, 8) if isinstance(v, np.ndarray) else round(v, 8) for k, v in results.items()}

        return results['auc'], results['recall'], results['precision'], results['ndcg'], results["mrr"], label_list.cpu().numpy().tolist(), score_list.cpu().numpy().tolist(), num_users



















































        









def test_model_common3(model, train_records, test_records, task=None, graph=None, arch='normal', top_ks=[1, 10, 20, 50], u_batch_size=1024, item_id_dict=None):

    model.eval()

    max_K = max(top_ks)

    results = {'precision': np.zeros(len(top_ks)),

               'recall': np.zeros(len(top_ks)),
               'ndcg': np.zeros(len(top_ks)),
               'mrr': np.zeros(len(top_ks)),
               'auc': 0.0}


    with torch.no_grad():

        users = list(test_records.keys())

        label_list, score_list, rating_K_list, groundTrue_list = [], [], [], []


        test_items_all = torch.LongTensor(range(max(item_id_dict.values()) + 1)).to(model.device) if task_dataloader else None


        for batch_users in minibatch(users, batch_size=u_batch_size):

            # Prepare the test batch
            test_users = torch.LongTensor([u for u in batch_users for _ in test_records[u]]).to(model.device)

            test_items = torch.LongTensor([r[0] for u in batch_users for r in test_records[u]]).to(model.device)

            train_allPos = [train_records[u] for u in batch_users]
            labels = torch.LongTensor([r[1] for u in batch_users for r in test_records[u]]).to(model.device)

            test_user_idx = torch.LongTensor([idx for idx, u in enumerate(batch_users) for _ in test_records[u]]).to(model.device)


            groundTrue = [[r[0] for r in test_records[u] if r[1] == 1] for u in batch_users]


            # Compute user ratings
            rating = getUsersRating(torch.LongTensor(batch_users).to(model.device), test_items_all, model, task, graph, arch)

            rating_mask = rating.clone()

            rating = rating[test_user_idx, test_items]


            # Mask the items that are already in the training set
            exclude_index, exclude_items = [], []

            for range_i, items in enumerate(train_allPos):

                exclude_index.extend([range_i] * len(items))

                exclude_items.extend(items)

            rating_mask[exclude_index, exclude_items] = -(1 << 10)





            label_list.append(labels)

            score_list.append(rating)


        # Compute AUC
        label_list = torch.cat(label_list)

        score_list = torch.cat(score_list)

        # auc = roc_auc_score(label_list.cpu().numpy(), score_list.cpu().numpy())


        labels = label_list.cpu().numpy()

        predictions = score_list.cpu().numpy()

        results['auc'] = roc_auc_score(labels, predictions)

        num_users = len(users)
        results['recall'] = 0

        results['precision'] = 0

        results['ndcg'] = 0

        results['mrr'] = 0

        results = {k: np.round(v, 8) if isinstance(v, np.ndarray) else round(v, 8) for k, v in results.items()}


        return results['auc'], results['recall'], results['precision'], results['ndcg'], results["mrr"], label_list.cpu().numpy().tolist(), score_list.cpu().numpy().tolist(), num_users


def test_model3(model, train_records, test_records, task, graph=None, arch='normal', top_ks=[1, 10, 20, 50], u_batch_size=1024):

    return test_model_common(model, train_records, test_records, task, graph, arch="cross", top_ks=top_ks, u_batch_size=u_batch_size)



def test_lgn_model_2(model, train_records, test_records):

    return test_model_common(model, train_records, test_records, arch="all", top_ks=[1, 10, 20, 50], u_batch_size=1024)


    
    
            
            

            
            
            



        
        

        

        
        

                
                
                
                
                
                




        



def compare_positive_samples(train_records, test_records):

    """
    比较训练集和测试集中的正样本重合度。

    参数：
    train_records (dict): 训练集记录，格式为 {userid: [itemid1, itemid2, ...], ...}。
    test_records (dict): 测试集记录，格式为 {userid: [(itemid1, label1), (itemid2, label2), ...], ...}。

    返回：
    tuple: 重合的正样本数和重合的正样本列表。
    """
    # 提取训练集中的正样本 (userid, itemid)
    train_positive_samples = set((userid, itemid) for userid, itemids in train_records.items() for itemid in itemids)


    # 提取测试集中的正样本 (userid, itemid)
    test_positive_samples = set((userid, itemid) for userid, itemids in test_records.items() for itemid, label in itemids if label == 1)


    # 计算重合的正样本
    overlap_samples = train_positive_samples & test_positive_samples
    print(f"重合的正样本数: {len(overlap_samples)}")

    return len(overlap_samples), overlap_samples


def remove_overlapping_samples(train_records, test_records):

    """
    从训练集中移除在测试集中出现的正样本。

    参数：
    train_records (dict): 训练集记录，格式为 {userid: [itemid1, itemid2, ...], ...}。
    test_records (dict): 测试集记录，格式为 {userid: [(itemid1, label1), (itemid2, label2), ...], ...}。

    返回：
    dict: 更新后的训练集记录。
    """
    _, train_positive_samples = compare_positive_samples(train_records, test_records)

    # 创建一个新的测试集字典，去除重合的正样本
    updated_test_records = {}

    for userid, itemids in test_records.items():

        # 过滤掉在训练集中出现的正样本
        updated_itemids = [(itemid, label) for itemid, label in itemids if (userid, itemid) not in train_positive_samples]

        updated_test_records[userid] = updated_itemids


    return updated_test_records

def shuffle(*arrays, **kwargs):

    require_indices = kwargs.get('indices', False)


    if len(set(len(x) for x in arrays)) != 1:

        raise ValueError('All inputs to shuffle must have '

                         'the same length.')


    shuffle_indices = np.arange(len(arrays[0]))

    np.random.shuffle(shuffle_indices)


    if len(arrays) == 1:

        result = arrays[0][shuffle_indices]

    else:
        result = tuple(x[shuffle_indices] for x in arrays)


    if require_indices:
        return result, shuffle_indices
    else:
        return result
from tqdm import tqdm

def minibatch(*tensors, **kwargs):

    batch_size = kwargs.get('batch_size', 10000)


    if len(tensors) == 1:

        tensor = tensors[0]

        for i in tqdm(range(0, len(tensor), batch_size)):

            yield tensor[i:i + batch_size]

    else:
        for i in tqdm(range(0, len(tensors[0]), batch_size)):

            yield tuple(x[i:i + batch_size] for x in tensors)



def bpr_sample(i_num, play_records):

    users = [u for u in play_records for _ in play_records[u]]

    pos_items = [pos_i for u in play_records for pos_i in play_records[u]]

    play_num = sum(len(play_records[x]) for x in play_records)

    neg_items = np.random.randint(0, i_num, play_num)


    return torch.LongTensor(users), torch.LongTensor(pos_items), torch.LongTensor(neg_items)







def infonce_sample(i_num, play_records, neg_sample=256):
    users, pos_items, neg_items = [], [], []

    for user, pos_list in tqdm(play_records.items(), desc="NCE Sampling", total=len(play_records)):
        interacted = set(pos_list)
        for pos_i in pos_list:
            users.append(user)
            pos_items.append(pos_i)

            # 使用 reckit 的高效负采样（自动排除）
            negs = randint_choice(i_num, size=neg_sample, exclusion=interacted)
            neg_items.append(negs)

    users = torch.LongTensor(np.array(users))
    pos_items = torch.LongTensor(np.array(pos_items))
    neg_items = torch.LongTensor(np.array(neg_items))  # shape: [N, neg_sample]
    return users, pos_items, neg_items
def non_sampling(play_records):

    users = list(play_records.keys())

    data = list(play_records.values())

    lens = np.array([len(i) for i in data])

    mask = np.arange(lens.max()) < lens[:, None]

    items = np.full_like(mask, -1, dtype=np.long)

    items[mask] = np.concatenate(data)

    return torch.LongTensor(users), torch.LongTensor(items)



def UniformSample_original_python(u_num, i_num, play_records):

    """
    the original implement of BPR Sampling in LightGCN
    :return:
        np.array
    """
    total_start = time.time()

    play_num = sum(len(play_records[x]) for x in play_records)

    users = np.random.randint(0, u_num, play_num)

    S = []

    sample_time1 = 0.
    sample_time2 = 0.
    for i, user in enumerate(users):

        start = time.time()

        posForUser = play_records[user]

        if len(posForUser) == 0:

            continue
        sample_time2 += time.time() - start

        posindex = np.random.randint(0, len(posForUser))

        positem = posForUser[posindex]

        while True:
            negitem = np.random.randint(0, i_num)

            if negitem in posForUser:
                continue
            else:
                break
        S.append([user, positem, negitem])

        end = time.time()

        sample_time1 += end - start
    total = time.time() - total_start

    print('Sample time: ', total)

    return np.array(S)



def RecallPrecision_ATk(test_data, r, k):

    """
    test_data should be a list? cause users may have different amount of pos items. shape (test_batch, k)
    pred_data : shape (test_batch, k) NOTE: pred_data should be pre-sorted
    k : top-k
    """
    right_pred = r[:, :k].sum(1)

    precis_n = k
    recall_n = np.array([len(test_data[i]) for i in range(len(test_data))])

    
    # 过滤掉 recall_n 为 0 的用户
    valid_idx = recall_n > 0
    
    # 只对 valid_idx 中的用户计算 recall
    recall = np.sum(right_pred[valid_idx] / recall_n[valid_idx])

    precis = np.sum(right_pred) / precis_n

    
    return {'recall': recall, 'precision': precis}





def NDCGatK_r(test_data, r, k):

    """
    Normalized Discounted Cumulative Gain
    rel_i = 1 or 0, so 2^{rel_i} - 1 = 1 or 0
    """
    assert len(r) == len(test_data)

    pred_data = r[:, :k]


    test_matrix = np.zeros((len(pred_data), k))

    for i, items in enumerate(test_data):

        length = k if k <= len(items) else len(items)

        test_matrix[i, :length] = 1

    max_r = test_matrix
    idcg = np.sum(max_r * 1. / np.log2(np.arange(2, k + 2)), axis=1)

    dcg = pred_data * (1. / np.log2(np.arange(2, k + 2)))

    dcg = np.sum(dcg, axis=1)

    idcg[idcg == 0.] = 1.

    ndcg = dcg / idcg
    ndcg[np.isnan(ndcg)] = 0.

    return np.sum(ndcg)



def getLabel(test_data, pred_data):

    r = []

    for i in range(len(test_data)):

        groundTrue = test_data[i]

        predictTopK = pred_data[i]

        pred = list(map(lambda x: x in groundTrue, predictTopK)) 

        # pred[i] = 1 if predictTopK[i] in groundTrue else 0
        pred = np.array(pred).astype("float")

        r.append(pred)

    return np.array(r).astype('float')




def uniform_sample_new_itemlist(i_list, train_records):

    users = [u for u in train_records for _ in train_records[u]]
    pos_items = [pos_i for u in train_records for pos_i in train_records[u]]

    # Calculate the total number of interactions
    play_num = len(users)

    # Generate negative samples by randomly selecting from i_list
    neg_items = np.random.choice(i_list, play_num)

    return torch.LongTensor(users), torch.LongTensor(pos_items), torch.LongTensor(neg_items)
























