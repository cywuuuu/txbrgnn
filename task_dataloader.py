import collections
import random
import time
import dgl
import json
from torch.utils.data import DataLoader, Dataset, random_split
import torch
import os
import torch.nn as nn
from tqdm import tqdm
import pickle
import numpy as np
import scipy.sparse as sp
from itertools import combinations
from sklearn.metrics.pairwise import cosine_similarity
import pandas as pd
import faiss
USER_DICT = dict()
ITEM_DICT = dict()
USER_ID_DICT = dict()  # {tasks: {user_o_ids: user_n_ids]}}
ITEM_ID_DICT = dict()
ID_USER_DICT = dict()
ID_ITEM_DICT = dict()  # {tasks: {item_n_ids: item_o_ids}}
TRAIN_RECORDS = dict()  # {tasks: {user_n_ids: [item_n_ids]}}
VAL_RECORDS = dict()
VAL_RECORDS_userneg = dict()
TEST_RECORDS = dict()
TEST_RECORDS_userneg = dict()
USER_OVERLAP_DICT = dict()  # {(domain1, domain2): [[id1s], [id2s]]]
TOTAL_TRAIN_RECORDS = collections.defaultdict(list)  # {user_n_ids: [item_n_ids]}
TOTAL_TRAIN_RECORDS_userneg = collections.defaultdict(list)
TOTAL_TRAIN_RECORDS_sep = dict()
TOTAL_TRAIN_RECORDS_pretrain = collections.defaultdict(list)
TOTAL_TRAIN_RECORDS_userneg_pretrain = collections.defaultdict(list)
TOTAL_TRAIN_RECORDS_finetune = collections.defaultdict(list)
TOTAL_TRAIN_RECORDS_userneg_finetune = collections.defaultdict(list)

TOTAL_VAL_RECORDS_sep_userneg = dict()  # {tasks: {user_n_ids: [item_n_ids]}}
TOTAL_VAL_RECORDS_sep_interneg = dict()  # {tasks: {user_n_ids: [item_n_ids]}}
TOTAL_VAL_RECORDS_userneg = collections.defaultdict(list)  # {user_n_ids: [item_n_ids]}
TOTAL_VAL_RECORDS_interneg = collections.defaultdict(list)  # {user_n_ids: [item_n_ids]}
TOTAL_TEST_RECORDS_sep_userneg = dict()  # {tasks: {user_n_ids: [item_n_ids]}}
TOTAL_TEST_RECORDS_sep_interneg = dict()  # {tasks: {user_n_ids: [item_n_ids]}}
TOTAL_TEST_RECORDS_userneg = collections.defaultdict(list)  # {user_n_ids: [item_n_ids]}
TOTAL_TEST_RECORDS_interneg = collections.defaultdict(list)  # {user_n_ids: [item_n_ids]}
TOTAL_USER_ID_DICT = dict()  # {user_o_ids: [user_n_ids]}
TOTAL_ITEM_ID_DICT = dict()  # {user_o_ids: [user_n_ids]}
DOMAIN_TOTAL_USER_ID_DICT = dict()  # {tasks: {user_o_ids: user_n_ids}}
DOMAIN_TOTAL_ITEM_ID_DICT = dict()  # {tasks: {user_o_ids: user_n_ids}}
GLOBAL_USER_ID_DICT = dict()
GLOBAL_ITEM_ID_DICT = dict()
# Global to local mapping
GLOBAL_USER_2DOMAIN_ID = {}
GLOBAL_ITEM_2DOMAIN_ID = {}
similarity_matrix_global = None
# Local to global mapping
DOMAIN_USER_2GLOBAL_ID = {}
DOMAIN_ITEM_2GLOBAL_ID = {}
USER_DOMAIN_DICT = dict()
ITEM_DOMAIN_DICT = dict()
NEG_SAMPLE_SIZE = 100
# NEG_SAMPLE_SIZE = 0
userb4item_datasets = True
all_user_prompt_dict = dict()
all_item_prompt_dict = dict()
similarity_matrices = dict()
all_user_text_tensor = None
all_item_text_tensor = None
total_user_text_tensor = None
total_item_text_tensor = None
domain_user_text_tensor = dict()
domain_item_text_tensor = dict()
mapped_similar_user_pairs = None
mapped_similar_item_pairs = None
domain_similar_user_pairs = {}
domain_similar_item_pairs = {}
domain_sim_pairs = None
domain_similarity_matrix = None
global_user_id = 0
global_item_id = 0
global_user_num = 0
global_item_num = 0
tuid = 0 
tiid = 0
uid = 0
iid = 0
dataset_base = 'data'
# 确保缓存文件夹存在
CACHE_DIR = "cache"
dirname = ""
os.makedirs(CACHE_DIR, exist_ok=True)

def compare_positive_samples(train_records, test_records):
    train_positive_samples = set((userid, itemid) for userid, itemids in train_records.items() for itemid in itemids)
    try:
        test_positive_samples = set((userid, itemid) for userid, itemids in test_records.items() for itemid, label in itemids if label == 1)
    except:
        test_positive_samples = set((userid, itemid) for userid, itemids in test_records.items() for itemid in itemids)
    overlap_samples = train_positive_samples & test_positive_samples
    print(f"重合的正样本数: {len(overlap_samples)}， 测试集正样本数: {len(test_positive_samples)}")
    print(f"重合比例: {len(overlap_samples) / len(test_positive_samples) * 100:.2f}%")
    return len(overlap_samples), overlap_samples

def remove_overlapping_samples(train_records, test_records):
    _, train_positive_samples = compare_positive_samples(train_records, test_records)
    try:
        updated_test_records = {}
        for userid, itemids in test_records.items():
            # 过滤掉在训练集中出现的正样本
            updated_itemids = [(itemid, label) for itemid, label in itemids if (userid, itemid) not in train_positive_samples]
            updated_test_records[userid] = updated_itemids
    except:
        updated_test_records = {}
        for userid, itemids in test_records.items():
            # 过滤掉在训练集中出现的正样本
            updated_itemids = [itemid for itemid in itemids if (userid, itemid) not in train_positive_samples]
            updated_test_records[userid] = updated_itemids

    compare_positive_samples(train_records, updated_test_records)
    return updated_test_records

def create_overlap_dict(tasks):
    global USER_OVERLAP_DICT
    for i, task1 in tqdm(enumerate(tasks), desc='Creating overlap dict', mininterval=10):
        for j in range(i + 1, len(tasks)):
            task2 = tasks[j]
            for user in USER_DICT[task1]:
                if user in USER_DICT[task2]:
                    if (task1, task2) not in USER_OVERLAP_DICT:
                        USER_OVERLAP_DICT[(task1, task2)] = [[], []]
                    USER_OVERLAP_DICT[(task1, task2)][0].append(USER_ID_DICT[task1][user])
                    USER_OVERLAP_DICT[(task1, task2)][1].append(USER_ID_DICT[task2][user])


def aggregate_similar_userids(similar_dict):

    aggregated_similar_userid = set()  # 使用集合来自动去重
    total_len = 0
    for key, similar_userid in similar_dict.items():
        total_len += len(similar_userid)
        if type(key) == tuple:
            aggregated_similar_userid.update(similar_userid)  # 添加元素到集合中，会自动去重

    
    print(f"aggr ratio(total_pairs/d2d_pairs): {len(aggregated_similar_userid) / total_len * 100:.2f}%")
    return list(aggregated_similar_userid)

def aggregate_directed_similar_userids(similar_dict, new_tasks):

    aggregated_similar_userid = set()  # 使用集合来自动去重

    for key, similar_userid in similar_dict.items():
        if type(key) == tuple:
            if key[0] in new_tasks and key[1] in new_tasks:
                continue
            aggregated_similar_userid.update(similar_userid)  # 添加元素到集合中，会自动去重

    return list(aggregated_similar_userid)

def create_similarity_matrix(similar_userid, similar_itemid, user_num, item_num, self_connection=False):
    n_nodes = user_num + item_num

    rows = []
    cols = []
    data = []

    for u1, u2 in similar_userid:
        rows.append(u1)
        cols.append(u2)
        rows.append(u2)
        cols.append(u1)
        data.append(1.0)
        data.append(1.0)

    for i1, i2 in similar_itemid:
        rows.append(user_num + i1)
        cols.append(user_num + i2)
        rows.append(user_num + i2)
        cols.append(user_num + i1)
        data.append(1.0)
        data.append(1.0)
    rows = np.array(rows, dtype=np.int32)
    cols = np.array(cols, dtype=np.int32)
    data = np.array(data, dtype=np.float32)

    similarity_matrix = sp.csr_matrix((data, (rows, cols)), shape=(n_nodes, n_nodes))
    if self_connection:
        similarity_matrix += sp.eye(n_nodes)
    
    return similarity_matrix
def generate_similarity_matrices(user_pairs_dict, item_pairs_dict, user_num, item_num):
    """生成包含所有相似对的稀疏矩阵的字典"""
    similarity_matrices = {}
    
    for key in user_pairs_dict.keys():
        # 针对每个 key 生成稀疏矩阵
        user_matrix = create_similarity_matrix(user_pairs_dict[key], item_pairs_dict[key], user_num, item_num)
        # 存储稀疏矩阵
        similarity_matrices[key] = user_matrix
    return similarity_matrices

class GCNDataset(Dataset):
    def __init__(self, task, mode, dataset='Amazon_5core'):
        f = open('{}/{}/{}/{}_{}.csv'.format(dataset_base, dataset, dirname, task, mode), 'r')
        self.rating_list = f.readlines()
        self.task = task
        f.close()

    def __getitem__(self, i):
        item, user, _ = self.rating_list[i].strip().split(',')
        neg_item = random.choice(tuple(ITEM_DICT[self.task]))
        return USER_ID_DICT[self.task][user], ITEM_ID_DICT[self.task][item], ITEM_ID_DICT[self.task][neg_item]

    def __len__(self):
        return len(self.rating_list)


def get_test_inputs(users, task):
    item_ids = torch.arange(len(ITEM_DICT[task]))
    testids = torch.cartesian_prod(users.cpu(), item_ids)
    return testids[:, 0], testids[:, 1]




def build_global_id_dict():
    # 假设 ITEM_ID_DICT 和 USER_ID_DICT 是你已经加载的字典，格式为 {task: {name: id}}
    # GLOBAL_USER_ID_DICT 和 GLOBAL_ITEM_ID_DICT 是最终的全局重新编码字典
    global GLOBAL_USER_ID_DICT
    global GLOBAL_ITEM_ID_DICT

    # Global to local mapping
    global GLOBAL_USER_2DOMAIN_ID
    global GLOBAL_ITEM_2DOMAIN_ID

    # Local to global mapping
    global DOMAIN_USER_2GLOBAL_ID
    global DOMAIN_ITEM_2GLOBAL_ID

    # 初始化全局ID计数器
    global global_user_id
    global global_item_id

    # 为每个域的 item 重新编码
    for task, item_dict in tqdm(ITEM_ID_DICT.items(), mininterval=10):
        GLOBAL_ITEM_ID_DICT[task] = {}
        GLOBAL_ITEM_2DOMAIN_ID[task] = {}
        DOMAIN_ITEM_2GLOBAL_ID[task] = {}
        for name, local_id in item_dict.items():
            # 如果该 item 还没有全局 ID，则分配新的全局 ID
            if name not in GLOBAL_ITEM_ID_DICT:
                GLOBAL_ITEM_ID_DICT[task][name] = global_item_id
                GLOBAL_ITEM_2DOMAIN_ID[task][global_item_id] = local_id
                DOMAIN_ITEM_2GLOBAL_ID[task][local_id] = global_item_id
                global_item_id += 1
            else:
                # 如果 item 已经在其他域存在，记录全局 ID 到该域的局部 ID
                global_id = GLOBAL_ITEM_ID_DICT[task][name]
                GLOBAL_ITEM_2DOMAIN_ID[task][global_id] = local_id
                DOMAIN_ITEM_2GLOBAL_ID[task][local_id] = global_id

    # 为每个域的 user 重新编码
    for task, user_dict in tqdm(USER_ID_DICT.items(), mininterval=10):
        GLOBAL_USER_ID_DICT[task] = {}
        GLOBAL_USER_2DOMAIN_ID[task] = {}
        DOMAIN_USER_2GLOBAL_ID[task] = {}  
        for name, local_id in user_dict.items():
            # 如果该 user 还没有全局 ID，则分配新的全局 ID
            if name not in GLOBAL_USER_ID_DICT:
                GLOBAL_USER_ID_DICT[task][name] = global_user_id
                GLOBAL_USER_2DOMAIN_ID[task][global_user_id] = local_id
                DOMAIN_USER_2GLOBAL_ID[task][local_id] = global_user_id
                global_user_id += 1
            else:
                # 如果 user 已经在其他域存在，记录全局 ID 到该域的局部 ID
                global_id = GLOBAL_USER_ID_DICT[task][name]
                GLOBAL_USER_2DOMAIN_ID[task][global_id] = local_id
                DOMAIN_USER_2GLOBAL_ID[task][local_id] = global_id





def initial_for_total_gcn(dataset, tasks, output_mode = True, pretrain_tasks=None, finetune_tasks=None):
    global TOTAL_USER_ID_DICT
    global TOTAL_ITEM_ID_DICT
    global DOMAIN_TOTAL_USER_ID_DICT
    global DOMAIN_TOTAL_ITEM_ID_DICT
    global TOTAL_TRAIN_RECORDS
    global TOTAL_TRAIN_RECORDS_userneg
    global TOTAL_TRAIN_RECORDS_pretrain
    global TOTAL_TRAIN_RECORDS_userneg_pretrain
    global TOTAL_TRAIN_RECORDS_finetune
    global TOTAL_TRAIN_RECORDS_userneg_finetune
    global TOTAL_VAL_RECORDS_sep_userneg
    global TOTAL_VAL_RECORDS_userneg
    global TOTAL_TEST_RECORDS_sep_userneg
    global TOTAL_TEST_RECORDS_userneg
    global TOTAL_VAL_RECORDS_interneg
    global TOTAL_TEST_RECORDS_interneg
    global USER_DOMAIN_DICT
    global ITEM_DOMAIN_DICT
    global tuid
    global tiid
    user_domain_set = collections.defaultdict(set)
    item_domain_set = collections.defaultdict(set)
    for d in tasks:
        DOMAIN_TOTAL_USER_ID_DICT[d] = dict()
        DOMAIN_TOTAL_ITEM_ID_DICT[d] = dict()
        TOTAL_TRAIN_RECORDS_sep[d] = collections.defaultdict(list)
        TOTAL_VAL_RECORDS_sep_userneg[d] = collections.defaultdict(list)
        TOTAL_TEST_RECORDS_sep_userneg[d] = collections.defaultdict(list)
        TOTAL_VAL_RECORDS_sep_interneg[d] = collections.defaultdict(list)
        TOTAL_TEST_RECORDS_sep_interneg[d] = collections.defaultdict(list)
        modes = ['train', 'val', 'test']
        for mode in modes:
            f = open('{}/{}/{}/{}_{}.csv'.format(dataset_base, dataset, dirname, d, mode), 'r')
            for rating in tqdm(f.readlines(), desc='Loading total data for {} task {}'.format(mode, d), mininterval=10):
                if userb4item_datasets:
                    user, item, _ = rating.strip().split(',')
                else:
                    item, user, _ = rating.strip().split(',')
                if user not in TOTAL_USER_ID_DICT:
                    TOTAL_USER_ID_DICT[user] = tuid
                    DOMAIN_TOTAL_USER_ID_DICT[d][user] = tuid
                    
                    tuid += 1
                if item not in TOTAL_ITEM_ID_DICT:
                    TOTAL_ITEM_ID_DICT[item] = tiid
                    DOMAIN_TOTAL_ITEM_ID_DICT[d][item] = tiid
                    tiid += 1
                if mode == 'train':
                    TOTAL_TRAIN_RECORDS[TOTAL_USER_ID_DICT[user]].append(TOTAL_ITEM_ID_DICT[item])
                    TOTAL_TRAIN_RECORDS_userneg[TOTAL_USER_ID_DICT[user]].append((TOTAL_ITEM_ID_DICT[item], 1))
                    TOTAL_TRAIN_RECORDS_sep[d][TOTAL_USER_ID_DICT[user]].append(TOTAL_ITEM_ID_DICT[item])
                    if pretrain_tasks and d in pretrain_tasks:
                        TOTAL_TRAIN_RECORDS_pretrain[TOTAL_USER_ID_DICT[user]].append(TOTAL_ITEM_ID_DICT[item])
                        TOTAL_TRAIN_RECORDS_userneg_pretrain[TOTAL_USER_ID_DICT[user]].append((TOTAL_ITEM_ID_DICT[item], 1))
                    if finetune_tasks and d in finetune_tasks:
                        TOTAL_TRAIN_RECORDS_finetune[TOTAL_USER_ID_DICT[user]].append(TOTAL_ITEM_ID_DICT[item])
                        TOTAL_TRAIN_RECORDS_userneg_finetune[TOTAL_USER_ID_DICT[user]].append((TOTAL_ITEM_ID_DICT[item], 1))
                
                elif mode == 'val':
                    TOTAL_VAL_RECORDS_sep_userneg[d][TOTAL_USER_ID_DICT[user]].append((TOTAL_ITEM_ID_DICT[item], 1))
                    TOTAL_VAL_RECORDS_sep_interneg[d][TOTAL_USER_ID_DICT[user]].append((TOTAL_ITEM_ID_DICT[item], 1))
                    TOTAL_VAL_RECORDS_userneg[TOTAL_USER_ID_DICT[user]].append((TOTAL_ITEM_ID_DICT[item], 1))
                    # TOTAL_VAL_RECORDS_interneg[TOTAL_USER_ID_DICT[user]].append((TOTAL_ITEM_ID_DICT[item], 1))
                elif mode == 'test':
                    TOTAL_TEST_RECORDS_sep_userneg[d][TOTAL_USER_ID_DICT[user]].append((TOTAL_ITEM_ID_DICT[item], 1))
                    TOTAL_TEST_RECORDS_sep_interneg[d][TOTAL_USER_ID_DICT[user]].append((TOTAL_ITEM_ID_DICT[item], 1))
                    TOTAL_TEST_RECORDS_userneg[TOTAL_USER_ID_DICT[user]].append((TOTAL_ITEM_ID_DICT[item], 1))
                    # TOTAL_TEST_RECORDS_interneg[TOTAL_USER_ID_DICT[user]].append((TOTAL_ITEM_ID_DICT[item], 1))
                user_domain_set[d].add((USER_ID_DICT[d][user], TOTAL_USER_ID_DICT[user]))
                item_domain_set[d].add((ITEM_ID_DICT[d][item], TOTAL_ITEM_ID_DICT[item]))
            f.close()
    all_items = list(TOTAL_ITEM_ID_DICT.values())
    for t in tasks:
        for u in TOTAL_VAL_RECORDS_sep_userneg[t]:
            for neg_item_id in random.choices(list(item_domain_set[t]),
                                              k=NEG_SAMPLE_SIZE):
                TOTAL_VAL_RECORDS_sep_userneg[t][u].append((neg_item_id[1], 0))
        for u in TOTAL_TEST_RECORDS_sep_userneg[t]:
            for neg_item_id in random.choices(list(item_domain_set[t]),
                                              k=NEG_SAMPLE_SIZE):
                TOTAL_TEST_RECORDS_sep_userneg[t][u].append((neg_item_id[1], 0))

    for t in tasks:
        for u in TOTAL_VAL_RECORDS_sep_interneg[t]:
            for neg_item_id in random.choices(list(item_domain_set[t]),
                                              k=NEG_SAMPLE_SIZE * len(TOTAL_VAL_RECORDS_sep_interneg[t][u])):
                TOTAL_VAL_RECORDS_sep_interneg[t][u].append((neg_item_id[1], 0))
        for u in TOTAL_TEST_RECORDS_sep_interneg[t]:
            for neg_item_id in random.choices(list(item_domain_set[t]),
                                              k=NEG_SAMPLE_SIZE * len(TOTAL_TEST_RECORDS_sep_interneg[t][u])):
                TOTAL_TEST_RECORDS_sep_interneg[t][u].append((neg_item_id[1], 0))
    if output_mode:
        def save_user_item_dict_to_txt(user_item_dict, output_file):
            sorted_user_ids = sorted(user_item_dict.keys())
            with open(output_file, 'w') as f:
                for user_id in sorted_user_ids:
                    item_ids = user_item_dict[user_id]
                    f.write(f"{user_id} {' '.join(map(str, item_ids))}\n")
        save_user_item_dict_to_txt(TOTAL_TRAIN_RECORDS, '{}/{}/train.txt'.format(dataset_base, dataset))
        # save_user_item_dict_to_txt(TOTAL_VAL_RECORDS_interneg, './data/{}/val.txt'.format(dataset))
        # save_user_item_dict_to_txt(TOTAL_TEST_RECORDS_interneg, './data/{}/test.txt'.format(dataset))

    for t in tasks:
        USER_DOMAIN_DICT[t] = torch.LongTensor([x for _, x in sorted(user_domain_set[t])]) # USER_DOMAIN_DICT 保存了对应的 total user id
        ITEM_DOMAIN_DICT[t] = torch.LongTensor([x for _, x in sorted(item_domain_set[t])])

def map_to_total_id(prompt_dict, total_id_dict, dict_type="user"):

    text_list = [None] * len(total_id_dict)
    # 遍历 prompt_dict，将其映射到 total_id_dict 中的全局ID
    for original_id, prompt_encoding in prompt_dict.items():
        original_id_str = str(original_id)
        if original_id_str in total_id_dict:
            total_id = total_id_dict[original_id_str]  # 获取全局ID
            text_list[total_id] = prompt_encoding  # 按全局ID索引存储
    
    # 将列表转换为 tensor
    return torch.tensor(np.array(text_list)).squeeze()

def map_pairs_to_total_id(similar_pairs, total_id_dict, dict_type="user"):
    import itertools

    mapped_pairs = {}
    # max_value = max(itertools.chain(*lst))
    # 遍历类似于 {(0, 1): [(user_a, user_b), ...], ...} 这样的 pairs
    hit = 0
    total = 0
    for task_pair, pairs_list in similar_pairs.items():
        mapped_list = []  # 存储映射后的用户或物品对
        
        for tup in pairs_list:
            a = tup[0]
            b = tup[1]
            str_a = str(a)
            str_b = str(b)
            if str_a in total_id_dict and str_b in total_id_dict:
                hit += 1
                mapped_a = total_id_dict[str_a]
                mapped_b = total_id_dict[str_b]
                mapped_list.append((mapped_a, mapped_b))  # 添加映射后的 (user_a, user_b) 对
            else:
                pass
            total += 1
        mapped_pairs[task_pair] = mapped_list
        print(f"hit: {hit}, total: {total}")
    return mapped_pairs
def map_domain_pairs_to_domain_id(similar_pairs, id_dict, d1, d2, user_id_dict=None):

    d1_list = []
    d2_list = []
    for tup in similar_pairs:


        domain1_id_dict = id_dict.get(f"d{d1}") 
        domain2_id_dict = id_dict.get(f"d{d2}") 
        
        if domain1_id_dict is None or domain2_id_dict is None:
            continue  
        
        a, b = tup[0], tup[1]
        str_a, str_b = str(a), str(b)

        if str_a in domain1_id_dict and str_b in domain2_id_dict:
            if user_id_dict is None:
                mapped_a = domain1_id_dict[str_a]
                mapped_b = domain2_id_dict[str_b]
            else:
                mapped_a = domain1_id_dict[str_a] + len(user_id_dict[f"d{d1}"])
                mapped_b = domain2_id_dict[str_b] + len(user_id_dict[f"d{d2}"])
            d1_list.append(mapped_a)
            d2_list.append(mapped_b)
        else:
            pass  
            
    return torch.tensor(d1_list).to(torch.int), torch.tensor(d2_list).to(torch.int)

def map_pairs_to_global_id(similar_pairs, total_id_dict, dict_type="user", prefix="d"):

    mapped_pairs = {}
    hit, miss = 0, 0
    # 遍历类似于 {(0, 1): [(user_a, user_b), ...], ...} 这样的 pairs
    for task_pair, pairs_list in similar_pairs.items():
        d_a, d_b = task_pair
        mapped_list = []  # 存储映射后的用户或物品对
        for (a, b) in pairs_list:
            str_a = str(a)
            str_b = str(b)
            
            da_id_dict = total_id_dict[f"{prefix}{d_a}"]
            db_id_dict = total_id_dict[f"{prefix}{d_b}"]

            if str_a in da_id_dict and str_b in db_id_dict:
                hit += 1
                mapped_a = da_id_dict[str_a]
                mapped_b = db_id_dict[str_b]
                mapped_list.append((mapped_a, mapped_b))  # 添加映射后的 (user_a, user_b) 对
            else:
                miss += 1
        
        mapped_pairs[task_pair] = mapped_list
        print(f"hit: {hit}, miss: {miss}")
    return mapped_pairs

def initialization(dataset, tasks):
    global USER_DICT
    global ITEM_DICT
    global TRAIN_RECORDS
    global VAL_RECORDS, VAL_RECORDS_userneg
    global TEST_RECORDS, TEST_RECORDS_userneg
    global uid, iid

    for d in tasks:
        modes = ['train', 'val', 'test']
        USER_DICT[d] = set()
        ITEM_DICT[d] = set()

        USER_ID_DICT[d] = dict()
        ITEM_ID_DICT[d] = dict()
        ID_USER_DICT[d] = dict()
        ID_ITEM_DICT[d] = dict()
        uid = 0
        iid = 0
        for mode in modes:
            f = open('{}/{}/{}/{}_{}.csv'.format(dataset_base, dataset, dirname, d, mode), 'r')
            for rating in tqdm(f.readlines(), desc='Loading data for {} task {}'.format(mode, d), mininterval=10):
                
                if userb4item_datasets:
                    user, item, _ = rating.strip().split(',')
                else:
                    item, user, _ = rating.strip().split(',')

                if user not in USER_DICT[d]:
                    USER_ID_DICT[d][user] = uid
                    ID_USER_DICT[d][uid] = user
                    uid += 1
                    USER_DICT[d].add(user)
                if item not in ITEM_DICT[d]:
                    ITEM_ID_DICT[d][item] = iid
                    ID_ITEM_DICT[d][iid] = item

                    iid += 1
                    ITEM_DICT[d].add(item)
            f.close()
    for d in tasks:
        
        modes = ['train', 'val', 'test']
        TRAIN_RECORDS[d] = collections.defaultdict(list)
        VAL_RECORDS[d] = collections.defaultdict(list)
        TEST_RECORDS[d] = collections.defaultdict(list)
        VAL_RECORDS_userneg[d] = collections.defaultdict(list)
        TEST_RECORDS_userneg[d] = collections.defaultdict(list)
        for mode in modes:
            with open('{}/{}/{}/{}_{}.csv'.format(dataset_base, dataset, dirname, d, mode), 'r') as f:
                for line in tqdm(f.readlines(), desc='Loading data for {} task {}'.format(mode, d), mininterval=10):
                    if userb4item_datasets:
                        user, item, _ = line.strip().split(',')
                    else:
                        item, user, _ = line.strip().split(',')
                    if mode == 'train':
                        TRAIN_RECORDS[d][USER_ID_DICT[d][user]].append(ITEM_ID_DICT[d][item])
                    elif mode == 'val':
                        user_id = USER_ID_DICT[d][user]
                        if ITEM_ID_DICT[d][item] not in TRAIN_RECORDS[d][user_id]:
                            VAL_RECORDS[d][user_id].append((ITEM_ID_DICT[d][item], 1))
                            VAL_RECORDS_userneg[d][user_id].append((ITEM_ID_DICT[d][item], 1))
                            for neg_item in random.sample(tuple(ITEM_DICT[d]), NEG_SAMPLE_SIZE):
                                neg_item_id = ITEM_ID_DICT[d][neg_item]
                                VAL_RECORDS[d][user_id].append((neg_item_id, 0))
                    else:
                        user_id = USER_ID_DICT[d][user]
                        if ITEM_ID_DICT[d][item] not in TRAIN_RECORDS[d][user_id]:
                            TEST_RECORDS[d][user_id].append((ITEM_ID_DICT[d][item], 1))
                            TEST_RECORDS_userneg[d][user_id].append((ITEM_ID_DICT[d][item], 1))
                            for neg_item in random.sample(tuple(ITEM_DICT[d]), NEG_SAMPLE_SIZE):
                                neg_item_id = ITEM_ID_DICT[d][neg_item]
                                TEST_RECORDS[d][user_id].append((neg_item_id, 0))
            if mode == "val":
                for user_id in tqdm(VAL_RECORDS_userneg[d], desc='Adding negative samples for {} task {}'.format(mode, d), mininterval=10):
                    for neg_item in random.sample(tuple(ITEM_DICT[d]), NEG_SAMPLE_SIZE):
                        neg_item_id = ITEM_ID_DICT[d][neg_item]
                        VAL_RECORDS_userneg[d][user_id].append((neg_item_id, 0))
            elif mode == "test":
                for user_id in tqdm(TEST_RECORDS_userneg[d], desc='Adding negative samples for {} task {}'.format(mode, d), mininterval=10):
                    for neg_item in random.sample(tuple(ITEM_DICT[d]), NEG_SAMPLE_SIZE):
                        neg_item_id = ITEM_ID_DICT[d][neg_item]
                        TEST_RECORDS_userneg[d][user_id].append((neg_item_id, 0))
        # val_cnt = count_label_1_pairs(VAL_RECORDS)
        # test_cnt = count_label_1_pairs(TEST_RECORDS)
        VAL_RECORDS_userneg[d] = remove_overlapping_samples(TRAIN_RECORDS[d], VAL_RECORDS_userneg[d])
        TEST_RECORDS_userneg[d] = remove_overlapping_samples(TRAIN_RECORDS[d], TEST_RECORDS_userneg[d])
        pass
    print(f"stats, users: {uid}, items: {iid}, tasks: {len(tasks)}, interactions: {sum([len(TRAIN_RECORDS[d]) for d in tasks])}")


def top_k_similar_pairs(similarity_matrix, items, items2, k, thresh):
    similar_pairs = []
    num_items = similarity_matrix.shape[0]
    
    for i in tqdm(range(num_items), desc='Processing items', mininterval=10):
        # 获取 item `i` 对应的相似度
        similarities = similarity_matrix[i]
        
        # 只获取 items2 中的相似度
        similarities_items2 = similarities
        
        # 获取 items2 中的 top-k 项目索引
        top_k_indices = np.argsort(similarities_items2)[-k:]
        
        # 遍历这些 top-k 项目
        for j in top_k_indices:
            # 检查相似度是否大于阈值，并且排除 self-pair
            if items[i] != items2[j] and similarities_items2[j] > thresh:
                similar_pairs.append((items[i], items2[j]))
    
    return similar_pairs


import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from itertools import combinations
from tqdm import tqdm

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from itertools import combinations
from tqdm import tqdm
import numpy as np
import faiss
from collections import defaultdict
from tqdm import tqdm

def find_similar_pairs_global_batch(domain_dict, prompt_dict, pair_type, top_k=5, thresh=0.98, batch_size=500):
    # 提取所有item和对应的编码向量
    items = list(prompt_dict.keys())
    vectors = np.array([prompt_dict[item] for item in items]).astype('float32').squeeze()
    
    # 使用faiss构建索引
    faiss.normalize_L2(vectors)  # 归一化以使用余弦相似度
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)

    # 初始化结果存储
    similar_pairs_all = defaultdict(list)

    # 分批进行搜索并显示进度
    num_batches = (vectors.shape[0] + batch_size - 1) // batch_size  # 计算批次数
    for batch_idx in tqdm(range(num_batches), desc="Processing batches", mininterval=10):
        start = batch_idx * batch_size
        end = min((batch_idx + 1) * batch_size, vectors.shape[0])

        # 当前批次查询
        batch_vectors = vectors[start:end]
        D, I = index.search(batch_vectors, top_k + 1)  # +1以避免自身配对

        # 将批次结果存储
        for i in range(D.shape[0]):
            item_idx = start + i
            item = items[item_idx]
            for j in range(1, top_k + 1):  # 跳过自身配对
                if D[i, j] > thresh:
                    similar_pairs_all[item].append((items[I[i, j]], D[i, j]))

    # 按domain获取Top-k相似对
    domain_pairs = {}
    for domain1, domain2 in tqdm(list(combinations(domain_dict.keys(), 2)), desc='Filtering domain-domain pairs', mininterval=10):
        items_domain1 = domain_dict[domain1]
        items_domain2 = domain_dict[domain2]
        
        pairs = []
        for item1 in items_domain1:
            if item1 in similar_pairs_all:
                for item2, similarity in similar_pairs_all[item1]:
                    if item2 in items_domain2 and item1 != item2:
                        pairs.append((item1, item2, similarity))
        
        # 取Top-k
        domain_pairs[(domain1, domain2)] = sorted(pairs, key=lambda x: x[2], reverse=True)[:top_k]

    return domain_pairs
def find_similar_pairs_global(domain_dict, prompt_dict, pair_type, top_k=5, thresh=0.98, batch_size=500):
    # 提取所有item和对应的编码向量
    items = list(prompt_dict.keys())
    vectors = np.array([prompt_dict[item] for item in items]).astype('float32').squeeze()
    
    # 使用faiss构建索引
    faiss.normalize_L2(vectors)  # 归一化以使用余弦相似度
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)

    # 查询所有向量的Top-k近邻
    D, I = index.search(vectors, top_k + 1)  # +1以避免自身配对
    similar_pairs_all = defaultdict(list)

    # 构建所有item的Top-k相似对集合
    for i, item in enumerate(items):
        for j in range(1, top_k + 1):  # 跳过自身配对
            if D[i, j] > thresh:
                similar_pairs_all[item].append((items[I[i, j]], D[i, j]))

    # 按domain获取Top-k相似对
    domain_pairs = {}
    for domain1, domain2 in tqdm(list(combinations(domain_dict.keys(), 2)), desc='Filtering domain-domain pairs', mininterval=10):
        items_domain1 = domain_dict[domain1]
        items_domain2 = domain_dict[domain2]
        
        pairs = []
        for item1 in items_domain1:
            if item1 in similar_pairs_all:
                for item2, similarity in similar_pairs_all[item1]:
                    if item2 in items_domain2 and item1 != item2:
                        pairs.append((item1, item2, similarity))
        
        # 取Top-k
        domain_pairs[(domain1, domain2)] = sorted(pairs, key=lambda x: x[2], reverse=True)[:top_k]

    return domain_pairs

def find_similar_pairs(domain_dict, prompt_dict, pair_type, top_k=5, thresh=0.98, batch_size=500):
    similar_pairs = {}

    for domain1, domain2 in tqdm(combinations(domain_dict.keys(), 2), desc=f'Finding {pair_type} pairs', mininterval=10):
        items_domain1 = domain_dict[domain1]
        items_domain2 = domain_dict[domain2]

        codes_domain1 = [prompt_dict.get(item) for item in items_domain1 if prompt_dict.get(item) is not None]
        codes_domain2 = [prompt_dict.get(item) for item in items_domain2 if prompt_dict.get(item) is not None]

        if codes_domain1 and codes_domain2:
            codes_domain1 = np.vstack(codes_domain1).astype('float32')
            codes_domain2 = np.vstack(codes_domain2).astype('float32')

            # 使用minibatch处理代码
            similar_pairs[(domain1, domain2)] = faiss_top_k_similar_pairs(codes_domain1, codes_domain2, items_domain1, items_domain2, top_k, thresh, batch_size)
    
    return similar_pairs
def faiss_top_k_similar_pairs(codes_domain1, codes_domain2, items_domain1, items_domain2, k, thresh, batch_size=None):
    # 创建faiss索引
    index = faiss.IndexFlatIP(codes_domain2.shape[1])  # 使用内积进行相似度查询
    faiss.normalize_L2(codes_domain2)  # 将codes_domain2向量单位化
    index.add(codes_domain2)

    # 将codes_domain1向量单位化
    faiss.normalize_L2(codes_domain1)

    # 直接查询Top-k相似对
    D, I = index.search(codes_domain1, k)  # D是相似度，I是索引

    similar_pairs = []
    for i in range(D.shape[0]):
        for j in range(k):
            if D[i, j] > thresh:  # 过滤掉相似度低于阈值的对
                item1 = items_domain1[i]
                item2 = items_domain2[I[i, j]]
                if item1 != item2:  # 排除self-pair
                    similar_pairs.append((item1, item2))

    return similar_pairs
def faiss_top_k_similar_pairs_batch(codes_domain1, codes_domain2, items_domain1, items_domain2, k, thresh, batch_size):

    index = faiss.IndexFlatIP(codes_domain2.shape[1])  # Inner Product for cosine similarity
    faiss.normalize_L2(codes_domain2)  # Normalize for cosine similarity
    index.add(codes_domain2)

    similar_pairs = []

    # 按batch处理codes_domain1
    num_batches = (codes_domain1.shape[0] + batch_size - 1) // batch_size

    for batch_idx in tqdm(range(num_batches), desc='Processing minibatches', mininterval=10):
        start = batch_idx * batch_size
        end = min(start + batch_size, codes_domain1.shape[0])
        
        batch_codes_domain1 = codes_domain1[start:end]
        faiss.normalize_L2(batch_codes_domain1)  # Normalize for cosine similarity

        # 查询Top-k相似项
        D, I = index.search(batch_codes_domain1, k)  # D是相似度分数，I是索引

        for i in range(D.shape[0]):
            for j in range(k):
                if D[i, j] > thresh:  # 检查是否大于阈值
                    item1 = items_domain1[start + i]
                    item2 = items_domain2[I[i, j]]
                    if item1 != item2:
                        similar_pairs.append((item1, item2))

    return similar_pairs
def minibatch_top_k_similar_pairs(codes_domain1, codes_domain2, items_domain1, items_domain2, k, thresh, batch_size):
    similar_pairs = []
    
    # 按照batch_size处理codes_domain1的向量
    num_batches = (codes_domain1.shape[0] + batch_size - 1) // batch_size  # 向上取整得到批次数

    for batch_idx in tqdm(range(num_batches), desc='Processing minibatches', mininterval=10):
        start = batch_idx * batch_size
        end = min(start + batch_size, codes_domain1.shape[0])
        
        # 取当前批次的codes_domain1向量
        batch_codes_domain1 = codes_domain1[start:end]

        # 计算当前批次与所有codes_domain2的相似度
        similarities = cosine_similarity(batch_codes_domain1, codes_domain2)

        for i in range(similarities.shape[0]):
            item_similarities = similarities[i]

            # 过滤出符合阈值的项
            valid_indices = np.where(item_similarities > thresh)[0]
            
            # 创建候选相似对
            candidates = [(item_similarities[j], items_domain1[start + i], items_domain2[j]) for j in valid_indices if items_domain1[start + i] != items_domain2[j]]

            # 按相似度排序并取top-k
            top_k_candidates = sorted(candidates, key=lambda x: x[0], reverse=True)[:k]
            
            # 添加到结果列表
            similar_pairs.extend([(item1, item2) for _, item1, item2 in top_k_candidates])

    return similar_pairs


def get_num_for_domain(data, domain):
    selected_values = set()

    # 遍历指定的keys，提取对应的value值
    for key in domain:
        if key in data:  # 检查key是否在字典中
            selected_values.update(data[key].values())  # 添加value到集合中

    # 获取最大值，如果没有找到有效的值，返回None
    return max(selected_values)+1 if selected_values else None
def gen_all_similar_pairs(tasks, dataset, uthresh=None, ithresh=None):
    root_dir = '{}/{}'.format(dataset_base, dataset)
    item_prompt_dict_path = os.path.join(root_dir, 'item_prompt_dict.pkl')
    user_prompt_dict_path = os.path.join(root_dir, 'user_prompt_dict.pkl')
    similar_user_pairs_path = os.path.join(root_dir, f'similar_user_pairs_{uthresh}.pkl')
    similar_item_pairs_path = os.path.join(root_dir, f'similar_item_pairs_{ithresh}.pkl')
    with open(user_prompt_dict_path, 'rb') as f:
        all_user_prompt_dict = pickle.load(f)

    with open(item_prompt_dict_path, 'rb') as f:
        all_item_prompt_dict = pickle.load(f)
    new_df = pd.read_csv(f'{dataset_base}/{dataset}/interaction.csv')
    domain_user_dict = {}
    domain_item_dict = {}

    # 为每个domain记录userid和itemid
    for domain in new_df['domain'].unique():
        domain_data = new_df[new_df['domain'] == domain]
        domain_user_dict[domain] = list(set(domain_data['userid']))
        domain_item_dict[domain] = list(set(domain_data['itemid']))

    top_k = 5
    thresh = 0.98
        # Try to load user pairs if file exists
    if os.path.exists(similar_user_pairs_path):
        print("Loading similar user pairs from file...", similar_item_pairs_path)
        with open(similar_user_pairs_path, 'rb') as f:
            all_similar_user_pairs = pickle.load(f)
    else:
        print("Generating similar user pairs...")
        all_similar_user_pairs = find_similar_pairs_global_batch(domain_user_dict, all_user_prompt_dict, 'user', top_k, thresh)
        # Save the generated user pairs
        with open(similar_user_pairs_path, 'wb') as f:
            pickle.dump(all_similar_user_pairs, f)

    # Try to load item pairs if file exists
    if os.path.exists(similar_item_pairs_path):
        print("Loading similar item pairs from file...", similar_item_pairs_path)
        with open(similar_item_pairs_path, 'rb') as f:
            all_similar_item_pairs = pickle.load(f)
    else:
        print("Generating similar item pairs...")
        all_similar_item_pairs = find_similar_pairs_global_batch(domain_item_dict, all_item_prompt_dict, 'item', top_k, thresh)
        # Save the generated item pairs
        with open(similar_item_pairs_path, 'wb') as f:
            pickle.dump(all_similar_item_pairs, f)
def is_full_mapping(d):
    n = len(d)  # 获取字典长度
    
    # 尝试将键转换为整数
    try:
        keys = {int(k) for k in d.keys()}  # 将键转换为整数集合
    except ValueError:
        # 如果转换失败（存在非数字字符串），则直接返回 False
        return False
    
    # 直接使用值的集合
    values = set(d.values())
    
    # 检查键和值的范围
    # keys_in_range = all(0 <= k < n for k in keys)
    values_in_range = all(0 <= v < n for v in values)
    
    # 检查键和值是否唯一且覆盖 0~n-1 的全部元素
    # keys_unique = keys == set(range(n))
    values_unique = values == set(range(n))
    
    return  values_in_range and  values_unique


def compute_domain_similarity(new_tasks, pretrain_tasks, user_pairs, item_pairs, user_weight=0.5, item_weight=0.5):
    """
    计算 domain_similarity_matrix，输出嵌套字典形式的任务相似矩阵。
    
    :param new_tasks: 集合，新的任务集合（如 {"new_task_1", "new_task_2"}）
    :param pretrain_tasks: 集合，预训练任务集合（如 {"pretrain_task_1", "pretrain_task_2"}）
    :param user_pairs: 字典，用户相似对 {("task1", "task2"): [(u1, u2, score), ...], ...}
    :param item_pairs: 字典，物品相似对 {("task1", "task2"): [(i1, i2, score), ...], ...}
    :param user_weight: float，用户相似性矩阵的权重
    :param item_weight: float，物品相似性矩阵的权重
    :return: 字典，形式为 {new_task: {pretrain_task: similarity_value, ...}, ...}
    """
    # 提取所有任务列表并建立索引映射
    all_tasks = sorted(new_tasks + pretrain_tasks)  # 将新任务和预训练任务合并，保证索引顺序一致
    task_index = {task: idx for idx, task in enumerate(all_tasks)}
    num_tasks = len(all_tasks)
    
    # 初始化用户和物品的相似性矩阵
    user_similarity_matrix = np.zeros((num_tasks, num_tasks))
    item_similarity_matrix = np.zeros((num_tasks, num_tasks))
    
    # 填充用户相似性矩阵
    for (task1, task2), pairs in user_pairs.items():
        if f"d{task1}" in all_tasks and f"d{task2}" in all_tasks:
            i, j = task_index[f"d{task1}"], task_index[f"d{task2}"]
            user_similarity_matrix[i, j] = len(pairs)
            user_similarity_matrix[j, i] = len(pairs)  # 对称性
    
    # 填充物品相似性矩阵
    for (task1, task2), pairs in item_pairs.items():
        if f"d{task1}" in all_tasks and f"d{task2}" in all_tasks:
            i, j = task_index[f"d{task1}"], task_index[f"d{task2}"]
            item_similarity_matrix[i, j] = len(pairs)
            item_similarity_matrix[j, i] = len(pairs)  # 对称性
    
    # 归一化函数
    #     max_val = np.max(matrix)
    
    # # 归一化用户和物品相似性矩阵
    # user_similarity_matrix_normalized = normalize_matrix(user_similarity_matrix)
    # item_similarity_matrix_normalized = normalize_matrix(item_similarity_matrix)
    
    # 计算统一相似度矩阵
    final_similarity_matrix = (
        user_weight * user_similarity_matrix + 
        item_weight * item_similarity_matrix
    )
    
    # 转换为嵌套字典形式
    domain_similarity_matrix = {
        new_task: {
            pretrain_task: final_similarity_matrix[task_index[new_task], task_index[pretrain_task]]
            for pretrain_task in pretrain_tasks
        }
        for new_task in new_tasks
    }
    
    return domain_similarity_matrix

def similar_load(dataset, tasks,  new_tasks=None, pretrain_tasks=None, uthresh=0.99, ithresh=0.99):

    
    global all_user_prompt_dict, all_item_prompt_dict, similarity_matrices
    global all_user_text_tensor, all_item_text_tensor
    global total_user_text_tensor, total_item_text_tensor
    global domain_user_text_tensor, domain_item_text_tensor
    global mapped_similar_user_pairs, mapped_similar_item_pairs,domain_similar_user_pairs, domain_similar_item_pairs, domain_sim_pairs
    global GLOBAL_USER_ID_DICT, GLOBAL_ITEM_ID_DICT, GLOBAL_ITEM_2DOMAIN_ID, GLOBAL_USER_2DOMAIN_ID, DOMAIN_USER_2GLOBAL_ID, DOMAIN_ITEM_2GLOBAL_ID
    global similarity_matrices, similarity_matrix_global, global_user_num, global_item_num, domain_similarity_matrix
    global TOTAL_ITEM_ID_DICT, TOTAL_USER_ID_DICT
    root_dir = '{}/{}'.format(dataset_base, dataset)
    if uthresh is not None:
        similar_user_pairs_path = os.path.join(root_dir, f'similar_user_pairs_{uthresh}.pkl')
    else:
        similar_user_pairs_path = os.path.join(root_dir, 'similar_user_pairs.pkl')
    if ithresh is not None:
        similar_item_pairs_path = os.path.join(root_dir, f'similar_item_pairs_{ithresh}.pkl')
    else:
        similar_item_pairs_path = os.path.join(root_dir, 'similar_item_pairs.pkl')
    item_prompt_dict_path = os.path.join(root_dir, 'item_prompt_dict.pkl')
    user_prompt_dict_path = os.path.join(root_dir, 'user_prompt_dict.pkl')

    with open(user_prompt_dict_path, 'rb') as f:
        all_user_prompt_dict = pickle.load(f)

    with open(item_prompt_dict_path, 'rb') as f:
        all_item_prompt_dict = pickle.load(f)
    all_user_num = len(all_user_prompt_dict)
    all_item_num = len(all_item_prompt_dict)
    all_user_text_tensor = torch.tensor(np.array([all_user_prompt_dict[i] for i in range(all_user_num)])).squeeze()
    all_item_text_tensor = torch.tensor(np.array([all_item_prompt_dict[i] for i in range(all_item_num)])).squeeze()
    is_full_mapping(TOTAL_ITEM_ID_DICT)
    is_full_mapping(TOTAL_USER_ID_DICT)
    total_user_text_tensor = map_to_total_id(all_user_prompt_dict, TOTAL_USER_ID_DICT, dict_type="user")
    total_item_text_tensor = map_to_total_id(all_item_prompt_dict, TOTAL_ITEM_ID_DICT, dict_type="item")
    total_user_num = max(TOTAL_USER_ID_DICT.values()) + 1
    total_item_num = max(TOTAL_ITEM_ID_DICT.values()) + 1

    for task in tasks:
        domain_item_text_tensor[task] = map_to_total_id(all_item_prompt_dict, ITEM_ID_DICT[task], dict_type="item")
        assert len(domain_item_text_tensor[task]) == len(ITEM_ID_DICT[task])
        domain_user_text_tensor[task] = map_to_total_id(all_user_prompt_dict, USER_ID_DICT[task], dict_type="user")
        assert len(domain_user_text_tensor[task]) == len(USER_ID_DICT[task])
    if len(tasks) == 1:
        print("Only one domain, no need to load similar pairs.")
        return
    with open(similar_user_pairs_path, 'rb') as f:
        print(f"Loading similar user pairs from {similar_user_pairs_path}")
        all_similar_user_pairs = pickle.load(f)
    with open(similar_item_pairs_path, 'rb') as f:
        print(f"Loading similar item pairs from {similar_item_pairs_path}")
        all_similar_item_pairs = pickle.load(f)

    total_similar_user_pairs = {}
    total_similar_item_pairs = {}
    for (d1, d2), pairs in all_similar_user_pairs.items():
        if f"d{d1}" in tasks and f"d{d2}" in tasks:
            total_similar_user_pairs[(d1, d2)] = pairs
            print(f"domain pair: {d1}, {d2}, user pairs: {len(pairs)}")
    for (d1, d2), pairs in all_similar_item_pairs.items():
        if f"d{d1}" in tasks and f"d{d2}" in tasks:
            total_similar_item_pairs[(d1, d2)] = pairs
            print(f"domain pair: {d1}, {d2}, item pairs: {len(pairs)}")
            
    # 用来将 total_similar_user_pairs 和 total_similar_item_pairs 重新映射到 domain IDs


    for (d1, d2), pairs in total_similar_user_pairs.items():
        # 获取对应的 user_id_dict 和 item_id_dict
        domain_similar_user_pairs[(f'd{d1}', f'd{d2}')] = map_domain_pairs_to_domain_id(pairs, USER_ID_DICT, d1=d1, d2=d2)
        domain_similar_user_pairs[(f'd{d2}', f'd{d1}')] = map_domain_pairs_to_domain_id(pairs, USER_ID_DICT, d1=d2, d2=d1)
    for (d1, d2), pairs in total_similar_item_pairs.items():
        # 获取对应的 user_id_dict 和 item_id_dict
        domain_similar_item_pairs[(f'd{d1}', f'd{d2}')] = map_domain_pairs_to_domain_id(pairs, ITEM_ID_DICT, d1=d1, d2=d2, user_id_dict=USER_ID_DICT)
        domain_similar_item_pairs[(f'd{d2}', f'd{d1}')] = map_domain_pairs_to_domain_id(pairs, ITEM_ID_DICT, d1=d2, d2=d1, user_id_dict=USER_ID_DICT)
    # 合并两个字典
    domain_sim_pairs = defaultdict(dict)

    # 遍历用户的 domain pair 字典并加入到 merged_pairs
    for key, value in domain_similar_user_pairs.items():
        domain_sim_pairs[key][1] = value

    # 遍历物品的 domain pair 字典并加入到 merged_pairs
    for key, value in domain_similar_item_pairs.items():
        if key in domain_sim_pairs:
            # 如果 key 已存在，合并两个 tensor
            tensor1_user, tensor2_user = domain_sim_pairs[key][1]
            tensor1_item, tensor2_item = value
            domain_sim_pairs[key][1] = (
                torch.cat((tensor1_user, tensor1_item)),
                torch.cat((tensor2_user, tensor2_item))
            )
        else:
            # 如果 key 不存在，直接添加
            domain_sim_pairs[key][1] = value


    total_similar_user_pairs = map_pairs_to_total_id(total_similar_user_pairs, TOTAL_USER_ID_DICT, dict_type="user")

    total_similar_item_pairs = map_pairs_to_total_id(total_similar_item_pairs, TOTAL_ITEM_ID_DICT, dict_type="item")
    
    
    
    total_similar_user_pairs["aggr"] = aggregate_similar_userids(total_similar_user_pairs)
    total_similar_item_pairs["aggr"] = aggregate_similar_userids(total_similar_item_pairs)
    # similarity_matrices = similarity_matrix_local
    total_similar_user_pairs["directed_aggr"] = aggregate_directed_similar_userids(total_similar_user_pairs, tasks)
    total_similar_item_pairs["directed_aggr"] = aggregate_directed_similar_userids(total_similar_item_pairs, tasks)
    
    similarity_matrices = generate_similarity_matrices(total_similar_user_pairs, total_similar_item_pairs, total_user_num, total_item_num)
    # # 保存局部ID相似矩阵

        
    # ---- 新增部分：基于global ID的相似矩阵处理 ----
    if new_tasks:
        # 调用函数
        domain_similarity_matrix = compute_domain_similarity(
            new_tasks,
            pretrain_tasks,
            all_similar_user_pairs,
            all_similar_item_pairs,
            user_weight=0.5,
            item_weight=0.5
        )
        global_similar_user_pairs = {}
        global_similar_item_pairs = {}
        for (d1, d2), pairs in all_similar_user_pairs.items():
            if f"d{d1}" in tasks and f"d{d2}" in tasks:
                global_similar_user_pairs[(d1, d2)] = pairs
        for (d1, d2), pairs in all_similar_item_pairs.items():
            if f"d{d1}" in tasks and f"d{d2}" in tasks:
                global_similar_item_pairs[(d1, d2)] = pairs
        build_global_id_dict()



        mapped_similar_user_pairs_global = map_pairs_to_global_id(global_similar_user_pairs, GLOBAL_USER_ID_DICT, dict_type="user")
        mapped_similar_item_pairs_global = map_pairs_to_global_id(global_similar_item_pairs, GLOBAL_ITEM_ID_DICT, dict_type="item")
        
        
        mapped_similar_user_pairs_global["global_aggr"] = aggregate_similar_userids(mapped_similar_user_pairs_global)
        mapped_similar_item_pairs_global["global_aggr"] = aggregate_similar_userids(mapped_similar_item_pairs_global)
        
        mapped_similar_user_pairs_global["global_directed_aggr"] = aggregate_directed_similar_userids(mapped_similar_user_pairs_global, new_tasks)
        mapped_similar_item_pairs_global["global_directed_aggr"] = aggregate_directed_similar_userids(mapped_similar_item_pairs_global, new_tasks)
        
        # Step 3: 计算全局 user 和 item 的数量
        global_user_num = global_user_id
        global_item_num = global_item_id

        # Step 4: 使用全局ID生成相似矩阵，复用已有的create_similarity_matrix函数
        similarity_matrix_global = generate_similarity_matrices(mapped_similar_user_pairs_global, mapped_similar_item_pairs_global, global_user_num, global_item_num)
        
# 保存全局变量到文件


#     initialization(dataset, tasks)
#     initial_for_total_gcn(dataset, tasks)
#         similar_load(dataset, tasks)

import hashlib
def reload_task(dataset, prt_tasks, new_tasks, load_sim=False, params=None):
    # 生成带有 reload 前缀的缓存文件名称
    model_name = params.model
    cache_file = generate_cache_file_path(dataset, prt_tasks, load_sim, prefix=model_name, uthresh=params.uthresh, ithresh=params.ithresh)
    assert os.path.exists(cache_file), f"Cache file {cache_file} not found."
    
    
    load_variables(cache_file) 

def reinitialize_task(dataset, prt_tasks, new_tasks, load_sim=False, params=None):
    task_names = prt_tasks + new_tasks

    initialization(dataset, new_tasks)
    initial_for_total_gcn(dataset, new_tasks)
    
    if load_sim:
        similar_load(dataset, task_names, new_tasks=new_tasks, pretrain_tasks=prt_tasks, uthresh=params.uthresh, ithresh=params.ithresh)
    create_overlap_dict(task_names)
    # # 保存初始化后的变量到缓存文件
    # save_variables(cache_file)

    # 保存 `ITEM_ID_DICT` 和 `USER_ID_DICT` 到文件
    with open(f'{dataset_base}/{dataset}/item_id_dict.pkl', 'wb') as f:
        pickle.dump(ITEM_ID_DICT, f)
    with open(f'{dataset_base}/{dataset}/user_id_dict.pkl', 'wb') as f:
        pickle.dump(USER_ID_DICT, f)

def task_dataloader(dataset, tasks, load_sim=False, params=None, pretrain_tasks=None, finetune_tasks=None):
    # 生成缓存文件的唯一标识符
    model_name = params.model
    userb4item_datasets = params.userb4item_datasets
    if pretrain_tasks is not None:
        cache_file = generate_cache_file_path(dataset, tasks, load_sim, prefix=f"{pretrain_tasks}to{finetune_tasks}_"+model_name, uthresh=params.uthresh, ithresh=params.ithresh)
    else:
        cache_file = generate_cache_file_path(dataset, tasks, load_sim, prefix=model_name, uthresh=params.uthresh, ithresh=params.ithresh)
    
    # 检查缓存文件是否存在
    if os.path.exists(cache_file):
        print("Loading from cache...")
        load_variables(cache_file)  # 从缓存文件加载
    else:
        # 如果缓存文件不存在，进行初始化
        print("Initializing and saving to cache...")
        initialization(dataset, tasks)
        initial_for_total_gcn(dataset, tasks, pretrain_tasks=pretrain_tasks, finetune_tasks=finetune_tasks)
        if load_sim:
            similar_load(dataset, tasks, uthresh=params.uthresh, ithresh=params.ithresh)
        create_overlap_dict(tasks)
        # 保存初始化后的变量到缓存文件
        save_variables(cache_file)

def generate_cache_file_path(dataset, tasks, load_sim, prefix="", uthresh=0.99, ithresh=0.99):
    # 创建参数字符串并生成唯一哈希值
    param_str = f"{prefix}_{dataset}_{tasks}_{load_sim}_{dirname}_{NEG_SAMPLE_SIZE}_uthresh_{uthresh}_ithresh_{ithresh}"
    print("Using param string:", param_str)
    hash_str = hashlib.md5(param_str.encode()).hexdigest()
    
    # 生成缓存文件名
    cache_file_name = f"{prefix}_cache_{hash_str}.pkl" if prefix else f"cache_{hash_str}.pkl"
    cache_file_path = os.path.join(CACHE_DIR, cache_file_name)
    
    # 生成元数据文件名
    metadata_file_name = cache_file_name.replace(".pkl", "_metadata.json")
    metadata_file_path = os.path.join(CACHE_DIR, metadata_file_name)
    metadata = {
        "prefix": prefix,
        "dataset": dataset,
        "tasks": tasks,
        "load_sim": load_sim, 
        "dirname": dirname,
        "NEG_SAMPLE_SIZE": NEG_SAMPLE_SIZE,
        "uthresh": uthresh,
        "ithresh": ithresh,
    }
    print("Using metadata:", metadata)
    with open(metadata_file_path, "w") as meta_file:
        json.dump(metadata, meta_file)

    print(f"cache meta json saves to: {metadata_file_path}")
    return cache_file_path




def save_variables(file_path):
    global_vars = {
        "USER_DICT": USER_DICT,
        "ITEM_DICT": ITEM_DICT,
        # "DOMAIN_EMB": DOMAIN_EMB,
        "DOMAIN_TOTAL_USER_ID_DICT": DOMAIN_TOTAL_USER_ID_DICT,
        "DOMAIN_TOTAL_ITEM_ID_DICT": DOMAIN_TOTAL_ITEM_ID_DICT,
        "USER_ID_DICT": USER_ID_DICT,
        "ITEM_ID_DICT": ITEM_ID_DICT,
        "ID_USER_DICT": ID_USER_DICT,
        "ID_ITEM_DICT": ID_ITEM_DICT,
        "TRAIN_RECORDS": TRAIN_RECORDS,
        "VAL_RECORDS": VAL_RECORDS,
        "VAL_RECORDS_userneg": VAL_RECORDS_userneg,
        "TEST_RECORDS": TEST_RECORDS,
        "TEST_RECORDS_userneg": TEST_RECORDS_userneg,
        "USER_OVERLAP_DICT": USER_OVERLAP_DICT,
        "TOTAL_TRAIN_RECORDS": TOTAL_TRAIN_RECORDS,
        "TOTAL_TRAIN_RECORDS_userneg": TOTAL_TRAIN_RECORDS_userneg,
        "TOTAL_TRAIN_RECORDS_sep": TOTAL_TRAIN_RECORDS_sep,
        "TOTAL_TRAIN_RECORDS_pretrain": TOTAL_TRAIN_RECORDS_pretrain,
        "TOTAL_TRAIN_RECORDS_userneg_pretrain": TOTAL_TRAIN_RECORDS_userneg_pretrain,
        "TOTAL_TRAIN_RECORDS_finetune": TOTAL_TRAIN_RECORDS_finetune,
        "TOTAL_TRAIN_RECORDS_userneg_finetune": TOTAL_TRAIN_RECORDS_userneg_finetune, 
        "TOTAL_VAL_RECORDS_sep_userneg": TOTAL_VAL_RECORDS_sep_userneg,
        "TOTAL_VAL_RECORDS_sep_interneg": TOTAL_VAL_RECORDS_sep_interneg,
        "TOTAL_VAL_RECORDS_userneg": TOTAL_VAL_RECORDS_userneg,
        "TOTAL_VAL_RECORDS_interneg": TOTAL_VAL_RECORDS_interneg,
        "TOTAL_TEST_RECORDS_sep_userneg": TOTAL_TEST_RECORDS_sep_userneg,
        "TOTAL_TEST_RECORDS_sep_interneg": TOTAL_TEST_RECORDS_sep_interneg,
        "TOTAL_TEST_RECORDS_userneg": TOTAL_TEST_RECORDS_userneg,
        "TOTAL_TEST_RECORDS_interneg": TOTAL_TEST_RECORDS_interneg,
        "TOTAL_USER_ID_DICT": TOTAL_USER_ID_DICT,
        "TOTAL_ITEM_ID_DICT": TOTAL_ITEM_ID_DICT,
        "USER_DOMAIN_DICT": USER_DOMAIN_DICT,
        "ITEM_DOMAIN_DICT": ITEM_DOMAIN_DICT,
        "NEG_SAMPLE_SIZE": NEG_SAMPLE_SIZE,
        "userb4item_datasets": userb4item_datasets,
        "user_prompt_dict": all_user_prompt_dict,
        "item_prompt_dict": all_item_prompt_dict,
        "similarity_matrices": similarity_matrices,
        # "user_text_tensor": all_user_text_tensor,
        # "item_text_tensor": all_item_text_tensor,
        "total_user_text_tensor": total_user_text_tensor,
        "total_item_text_tensor": total_item_text_tensor,
        "domain_user_text_tensor": domain_user_text_tensor,
        "domain_item_text_tensor": domain_item_text_tensor,
        "mapped_similar_user_pairs": mapped_similar_user_pairs,
        "mapped_similar_item_pairs": mapped_similar_item_pairs,
        # "domain_similar_user_pairs": domain_similar_user_pairs,
        # "domain_similar_item_pairs": domain_similar_item_pairs,
        "domain_similarity_matrix": domain_similarity_matrix,
        "domain_sim_pairs": domain_sim_pairs,
        "tuid": tuid, 
        "tiid": tiid,
        "uid": uid, 
        "iid": iid,
    }

    # 使用pickle保存变量
    with open(file_path, 'wb') as f:
        pickle.dump(global_vars, f)
def count_label_1_pairs(data):
    """
    统计所有 (userid, itemid) 中 label == 1 的数量

    参数:
    - data: dict，类似 {'d0': defaultdict(list), 'd1': defaultdict(list), ...} 的结构

    返回:
    - int，总的 label == 1 的对数
    """
    label_1_count = 0
    all_cnt = 0
    for domain, users in data.items():
        for userid, item_label_pairs in users.items():
            label_1_count += sum(1 for itemid, label in item_label_pairs if label == 1)
            all_cnt += len(item_label_pairs)
    return label_1_count, all_cnt
# 从文件加载全局变量
def load_variables(file_path):
    global USER_DICT, ITEM_DICT, USER_ID_DICT, ITEM_ID_DICT, ID_USER_DICT, ID_ITEM_DICT
    global TRAIN_RECORDS, VAL_RECORDS, VAL_RECORDS_userneg, TEST_RECORDS, TEST_RECORDS_userneg
    global USER_OVERLAP_DICT
    global TOTAL_TRAIN_RECORDS, TOTAL_TRAIN_RECORDS_userneg, TOTAL_TRAIN_RECORDS_sep
    global TOTAL_TRAIN_RECORDS_pretrain, TOTAL_TRAIN_RECORDS_userneg_pretrain, TOTAL_TRAIN_RECORDS_finetune, TOTAL_TRAIN_RECORDS_userneg_finetune
    global TOTAL_VAL_RECORDS_sep_userneg, TOTAL_VAL_RECORDS_sep_interneg, TOTAL_VAL_RECORDS_userneg, TOTAL_VAL_RECORDS_interneg
    global TOTAL_TEST_RECORDS_sep_userneg, TOTAL_TEST_RECORDS_sep_interneg, TOTAL_TEST_RECORDS_userneg, TOTAL_TEST_RECORDS_interneg
    global TOTAL_USER_ID_DICT, TOTAL_ITEM_ID_DICT, USER_DOMAIN_DICT, ITEM_DOMAIN_DICT, NEG_SAMPLE_SIZE, userb4item_datasets
    global all_user_prompt_dict, all_item_prompt_dict, similarity_matrices, all_user_text_tensor, all_item_text_tensor
    global total_user_text_tensor, total_item_text_tensor, domain_user_text_tensor, domain_item_text_tensor
    global mapped_similar_user_pairs, mapped_similar_item_pairs, domain_similar_user_pairs, domain_similar_item_pairs, domain_sim_pairs, domain_similarity_matrix
    global uid, iid, tiid, tuid, DOMAIN_TOTAL_ITEM_ID_DICT, DOMAIN_TOTAL_USER_ID_DICT
    if os.path.exists(file_path):
        with open(file_path, 'rb') as f:
            global_vars = pickle.load(f)

        # 恢复全局变量
        USER_DICT = global_vars["USER_DICT"]
        ITEM_DICT = global_vars["ITEM_DICT"]


        USER_ID_DICT = global_vars["USER_ID_DICT"]
        ITEM_ID_DICT = global_vars["ITEM_ID_DICT"]
        ID_USER_DICT = global_vars["ID_USER_DICT"]
        ID_ITEM_DICT = global_vars["ID_ITEM_DICT"]
        TRAIN_RECORDS = global_vars["TRAIN_RECORDS"]
        VAL_RECORDS = global_vars["VAL_RECORDS"]
        # cnt_label1 = count_label_1_pairs(VAL_RECORDS)
        VAL_RECORDS_userneg = global_vars["VAL_RECORDS_userneg"]
        TEST_RECORDS = global_vars["TEST_RECORDS"]
        # cnt_label1 = count_label_1_pairs(TEST_RECORDS)
        TEST_RECORDS_userneg = global_vars["TEST_RECORDS_userneg"]
        USER_OVERLAP_DICT = global_vars["USER_OVERLAP_DICT"]

        TOTAL_TRAIN_RECORDS = global_vars["TOTAL_TRAIN_RECORDS"]
        TOTAL_TRAIN_RECORDS_userneg = global_vars["TOTAL_TRAIN_RECORDS_userneg"]
        try:
            TOTAL_TRAIN_RECORDS_pretrain = global_vars["TOTAL_TRAIN_RECORDS_pretrain"]
            TOTAL_TRAIN_RECORDS_userneg_pretrain = global_vars["TOTAL_TRAIN_RECORDS_userneg_pretrain"]
            TOTAL_TRAIN_RECORDS_finetune = global_vars["TOTAL_TRAIN_RECORDS_finetune"]
            TOTAL_TRAIN_RECORDS_userneg_finetune = global_vars["TOTAL_TRAIN_RECORDS_userneg_finetune"]
        except:
            pass
        
        TOTAL_TRAIN_RECORDS_sep = global_vars["TOTAL_TRAIN_RECORDS_sep"]
        TOTAL_VAL_RECORDS_sep_userneg = global_vars["TOTAL_VAL_RECORDS_sep_userneg"]
        TOTAL_VAL_RECORDS_sep_interneg = global_vars["TOTAL_VAL_RECORDS_sep_interneg"]
        TOTAL_VAL_RECORDS_userneg = global_vars["TOTAL_VAL_RECORDS_userneg"]
        TOTAL_VAL_RECORDS_interneg = global_vars["TOTAL_VAL_RECORDS_interneg"]
        TOTAL_TEST_RECORDS_sep_userneg = global_vars["TOTAL_TEST_RECORDS_sep_userneg"]
        TOTAL_TEST_RECORDS_sep_interneg = global_vars["TOTAL_TEST_RECORDS_sep_interneg"]
        TOTAL_TEST_RECORDS_userneg = global_vars["TOTAL_TEST_RECORDS_userneg"]
        TOTAL_TEST_RECORDS_interneg = global_vars["TOTAL_TEST_RECORDS_interneg"]
        TOTAL_USER_ID_DICT = global_vars["TOTAL_USER_ID_DICT"]
        TOTAL_ITEM_ID_DICT = global_vars["TOTAL_ITEM_ID_DICT"]
        USER_DOMAIN_DICT = global_vars["USER_DOMAIN_DICT"]
        ITEM_DOMAIN_DICT = global_vars["ITEM_DOMAIN_DICT"]
        NEG_SAMPLE_SIZE = global_vars["NEG_SAMPLE_SIZE"]
        userb4item_datasets = global_vars["userb4item_datasets"]
        all_user_prompt_dict = global_vars["user_prompt_dict"]
        all_item_prompt_dict = global_vars["item_prompt_dict"]
        similarity_matrices = global_vars["similarity_matrices"]
        # all_user_text_tensor = global_vars["user_text_tensor"]
        # all_item_text_tensor = global_vars["item_text_tensor"]
        total_user_text_tensor = global_vars["total_user_text_tensor"]
        total_item_text_tensor = global_vars["total_item_text_tensor"]
        domain_user_text_tensor = global_vars["domain_user_text_tensor"]
        domain_item_text_tensor = global_vars["domain_item_text_tensor"]
        mapped_similar_user_pairs = global_vars["mapped_similar_user_pairs"]
        mapped_similar_item_pairs = global_vars["mapped_similar_item_pairs"]
        # domain_similar_user_pairs = global_vars["domain_similar_user_pairs"]
        # domain_similar_item_pairs = global_vars["domain_similar_item_pairs"]
        domain_sim_pairs = global_vars["domain_sim_pairs"]
        domain_similarity_matrix = global_vars["domain_similarity_matrix"]
        tuid = global_vars["tuid"]
        tiid = global_vars["tiid"]
        uid = global_vars["uid"]
        iid = global_vars["iid"]
        DOMAIN_TOTAL_ITEM_ID_DICT = global_vars["DOMAIN_TOTAL_ITEM_ID_DICT"]
        DOMAIN_TOTAL_USER_ID_DICT = global_vars["DOMAIN_TOTAL_USER_ID_DICT"]
    else:
        print(f"File {file_path} does not exist.")




if __name__ == '__main__':

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    task_names = ['d0', 'd1']
    new_task_names = ['d2']
    task_dataloader("amazon_reviews", task_names, batch_size=8192, load_sim=True)
    reload_task("amazon_reviews", task_names, new_task_names, batch_size=8192, load_sim=True)
    
    print(total_user_text_tensor)
    
    