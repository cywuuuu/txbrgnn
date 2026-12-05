#!/usr/bin/env python
# -*- coding: utf-8 -*-

from math import nan
import os
from re import T
import re
from tracemalloc import start
import torch
import numpy as np
import random
import argparse
import json
import html
import pandas as pd
from transformers import AutoTokenizer, AutoModel
import torch
from collections import defaultdict
import pickle
from transformers import AutoTokenizer, AutoModelForCausalLM
from tqdm import tqdm
def load_config(config_path):
    parser = argparse.ArgumentParser()
    parser.add_argument("--use_cuda", type=int, default=1, help="Use CUDA if available")
    parser.add_argument("--data_path", type=str, default="dataset", help="Path to the dataset")
    parser.add_argument("--save_path", type=str, default="save", help="Path to save the results")
    parser.add_argument("--itemid_all", type=int, default=1368287, help="Total number of item IDs")
    parser.add_argument("--early_stop", type=int, default=3, help="Early stopping criteria")
    parser.add_argument("--is_increment", type=int, default=0, help="Flag for incremental training")
    parser.add_argument("--is_evaluate_multi_domain", type=int, default=1, help="Evaluate across multiple domains")
    parser.add_argument("--bs", type=int, default=512, help="Batch size")
    parser.add_argument("--epoch", type=int, default=10, help="Number of epochs")
    parser.add_argument("--wd", type=float, default=1e-8, help="Weight decay")
    parser.add_argument("--is_gauc", type=int, default=0, help="Flag for GAUC calculation")
    parser.add_argument("--amazon_reviews_new_default", type=int, nargs='+', default=[0, 1, 2, 3], help="Default Amazon reviews")

    # 新增的参数
    parser.add_argument('--data_process', type=bool, default=True, help="Process data flag")
    parser.add_argument('--model', type=str, default='graph_model', help="Model to use")
    parser.add_argument('--base_model', type=str, default='mmoe', help="Base model")
    parser.add_argument('--seed', type=int, default=2000, help="Random seed")
    parser.add_argument('--is_set_seed', type=int, default=1, help="Flag to set seed")
    parser.add_argument('--lr', type=float, default=1e-3, help="Learning rate")
    parser.add_argument('--l2_reg', type=float, default=0.0001, help="L2 regularization")
    parser.add_argument('--gpu', type=str, default='0', help="GPU id to use")
    parser.add_argument("--graph_loss", type=str, default="bpr", help="Graph loss function")
    parser.add_argument("--graph_sample_degree", type=int, default=3, help="Graph sample degree")
    parser.add_argument('--embed_dim', type=int, default=32, help="Dimension of embedding")
    parser.add_argument('--run_cnt', type=int, default=0, help="Run count")
    parser.add_argument("--label_name", type=str, default='click', help="Label name")
    parser.add_argument("--dataset_name", type=str, default='amazon_review', help="Dataset name")
    parser.add_argument("--group_strategy", type=str, default='amazon_reviews_default', help="Group strategy")
    parser.add_argument("--neg_sample", type=bool, default=True, help="Graph negative sampling flag")
    parser.add_argument("--adj_only_train", type=bool, default=True, help="Adjacency only train flag")
    parser.add_argument("--use_text", type=bool, default=True, help="Use text flag")
    parser.add_argument("--finetune", type=bool, default=True, help="Finetune flag")
    parser.add_argument("--all_graph", type=bool, default=True, help="All graph flag")
    parser.add_argument('--downsample_freq_thresh', type=int, default=10, help="Downsample frequency threshold")
    parser.add_argument("--sample_mode", type=str, default=None, help="Sample mode")
    parser.add_argument('--sample_n_domain', type=int, default=30, help="Number of sample domains")
    parser.add_argument('--prepare2train_month', type=int, default=12, help="Months to prepare for training")
    parser.add_argument('--domain_filter', type=str, default=None, help="Domain filter")
    parser.add_argument('--update_lr', type=float, default=1e-2, help="Update learning rate")
    parser.add_argument('--final_lr', type=float, default=1e-4, help="Final learning rate")
    parser.add_argument('--aug_ratio', type=float, default=0.15, help="Augmentation ratio")
    parser.add_argument('--warm_up_interval', type=int, default=100, help="Warm-up interval")
    parser.add_argument('--regroup_interval', type=int, default=2000, help="Regroup interval")
    parser.add_argument('--regroup_update_step', type=int, default=5, help="Regroup update step")
    parser.add_argument('--regroup_eval_step', type=int, default=5, help="Regroup evaluation step")
    parser.add_argument('--hier_cluster_gini_weight', type=float, default=1.5, help="Hierarchical clustering gini weight")
    parser.add_argument('--candidate_mask_num', type=int, default=10, help="Number of candidate masks")
    parser.add_argument('--random_modify_sigma', type=float, default=0.2, help="Sigma for random modification")
    parser.add_argument('--init_active_percent', type=float, default=0.7, help="Initial active percentage")
    parser.add_argument("--cluster_num", type=int, default=9, help="Number of clusters")
    parser.add_argument("--dlm_iters", type=int, default=3, help="DLM iterations")
    parser.add_argument("--dlm_update_rate", type=float, default=0.9, help="DLM update rate")

    args = parser.parse_args()

    if args.is_set_seed:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed(args.seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    
    args_dict = vars(args)

    return args

def remapping(data):
    unique_users = data['userid'].unique()
    unique_items = data['itemid'].unique()
    uid2adjuid = {old_id: new_id for new_id, old_id in enumerate(unique_users)}
    iid2adjiid = {old_id: new_id for new_id, old_id in enumerate(unique_items)}

    data["userid"] = data["userid"].map(uid2adjuid)
    data["itemid"] = data["itemid"].map(iid2adjiid)
    return data

def data_pre(load_config):
    config_path = 'config.json'
    args = load_config(config_path)

    
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    datapre = DataPreprocessing(args.data_path, domains=[], dataset_name=args.dataset_name, label_name=args.label_name,
                                downsample_freq_thresh=args.downsample_freq_thresh,
                                sample_n_domain=args.sample_n_domain,
                                sample_mode=args.sample_mode,
                                prepare2train_month=args.prepare2train_month,
                                is_aug=('aread' in args.model), aug_ratio=args.aug_ratio)

    datapre.main()


    return datapre.preprocess_path
import pandas as pd

def filter_users_with_positive_samples(df):
    """
    筛选出具有两个及以上正样本（label=1）的userid所在的行。
    
    参数:
        df (pd.DataFrame): 包含 'userid', 'itemid', 'label' 列的 DataFrame。
    
    返回:
        pd.DataFrame: 仅包含符合条件的 userid 的 DataFrame。
    """
    # Step 1: 找出有两个及以上正样本（label=1）的userid
    print("before filter:", len(df))
    valid_userids = df[df['label'] == 1].groupby('userid').filter(lambda x: len(x) >= 2)['userid'].unique()
    
    # Step 2: 根据筛选出的userid，过滤原始数据框
    filtered_df = df[df['userid'].isin(valid_userids)]
    print("after filter:", len(filtered_df))
    return filtered_df
def filter_users_with_positive_samples(df):
    """
    筛选出具有两个及以上正样本（label=1）的userid所在的行。
    
    参数:
        df (pd.DataFrame): 包含 'userid', 'itemid', 'label' 列的 DataFrame。
    
    返回:
        pd.DataFrame: 仅包含符合条件的 userid 的 DataFrame。
    """
    print("before filter:", len(df))
    valid_userids = df[df['label'] == 1].groupby('userid').filter(lambda x: len(x) >= 2)['userid'].unique()
    filtered_df = df[df['userid'].isin(valid_userids)]
    print("after filter:", len(filtered_df))
    return filtered_df

def filter_users_with_positive_samples(df):
    """
    筛选出具有两个及以上正样本（label=1）的userid所在的行。
    
    参数:
        df (pd.DataFrame): 包含 'userid', 'itemid', 'label' 列的 DataFrame。
    
    返回:
        pd.DataFrame: 仅包含符合条件的 userid 的 DataFrame。
    """
    print("Before filter - total rows:", len(df))
    valid_userids = df[df['label'] == 1].groupby('userid').filter(lambda x: len(x) >= 2)['userid'].unique()
    filtered_df = df[df['userid'].isin(valid_userids)]
    print("After filter - total rows:", len(filtered_df))
    return filtered_df

def filter_data_by_domain(data):
    """
    按照每个 domain 对数据进行 filter_users_with_positive_samples 处理，并统计每个 domain 的数据过滤情况。
    
    参数:
        data (pd.DataFrame): 包含 'domain' 列的数据。
    
    返回:
        pd.DataFrame: 过滤后的数据。
    """
    filtered_data = []
    domain_stats = []
    
    for domain, group in data.groupby('domain'):
        original_size = len(group)
        print(f"Processing domain: {domain} - original size: {original_size}")
        
        filtered_group = filter_users_with_positive_samples(group)
        filtered_size = len(filtered_group)
        
        # 添加 domain 的统计信息
        domain_stats.append({
            "domain": domain,
            "original_size": original_size,
            "filtered_size": filtered_size,
            "reduction": original_size - filtered_size
        })
        
        filtered_data.append(filtered_group)
    
    # 打印每个 domain 的统计信息
    print("\nFilter Statistics by Domain:")
    for stats in domain_stats:
        print(f"Domain: {stats['domain']}, Original Size: {stats['original_size']}, "
              f"Filtered Size: {stats['filtered_size']}, Reduction: {stats['reduction']}")
    
    return pd.concat(filtered_data, axis=0)

def calculate_itemid_overlap_rate(df):
    # 计算每个domain的itemid数量
    itemid_counts = df.groupby('domain')['itemid'].nunique().reset_index(name='itemid_count')

    # 计算所有domain的itemid总数
    total_itemids = df['itemid'].nunique()

    # 计算每个domain的itemid重叠率
    itemid_overlap_rates = itemid_counts.merge(df.groupby('domain')['itemid'].apply(set).reset_index(name='itemids'), on='domain', how='left')
    itemid_overlap_rates['overlap'] = itemid_overlap_rates.apply(lambda row: len(row['itemids'].intersection(df[(df['domain'] != row['domain']) & (df['itemid'].isin(row['itemids']))]['itemid'])), axis=1)
    itemid_overlap_rates['overlap_rate'] = itemid_overlap_rates['overlap'] / itemid_overlap_rates['itemid_count']

    # 打印itemid重叠率
    print("Domain\tItemID Overlap Rate")
    for index, row in itemid_overlap_rates.iterrows():
        print(f"{row['domain']}\t{row['overlap_rate']:.2%}")
        
def clean_text(raw_text):
    if raw_text is np.nan:  # 如果是 NaN，返回空字符串
        return ''
    
    if isinstance(raw_text, list):  # 如果是列表，拼接成字符串
        cleaned_text = ' '.join(raw_text)
    elif isinstance(raw_text, dict):  # 如果是字典，转换为字符串
        cleaned_text = str(raw_text)
    else:
        cleaned_text = raw_text

    # 去除HTML实体、新行和特殊字符
    cleaned_text = html.unescape(cleaned_text)
    cleaned_text = re.sub(r'["\n\r]*', '', cleaned_text)

    # 确保文本以句号结尾
    index = -1
    while -index < len(cleaned_text) and cleaned_text[index] == '.':
        index -= 1
    index += 1
    if index == 0:
        cleaned_text += '.'
    else:
        cleaned_text = cleaned_text[:index] + '.'

    # 如果文本过长，则清空文本（可选的预处理步骤）
    #     cleaned_text = ''
    return cleaned_text
def apply_cleaning_to_dataframe(df, column_name):
    """
    对指定的 DataFrame 列应用 clean_text 函数。

    参数:
        df: pandas DataFrame
        column_name: 需要清洗的列名
    
    返回:
        清洗后的 DataFrame
    """
    if column_name not in df.columns:
        raise ValueError(f"列 '{column_name}' 不存在于 DataFrame 中")
    
    df[f"{column_name}_cleaned"] = df[column_name].apply(clean_text)
    return df
if __name__ == '__main__':
    
    import argparse
    import os
    parser = argparse.ArgumentParser(description="TextBridgeGNN data preprocessing")
    parser.add_argument('--input_csv', type=str, required=True,
                        help='path to the raw interaction CSV (e.g. amazon_ATCCEHMS_1020_1years360_core10.csv)')
    parser.add_argument('--encoder', type=str, default='SFR-Embedding-Mistral',
                        choices=['SFR-Embedding-Mistral', 'llama-3-8b-instruct', 'bge-m3', 'bert-base-uncased'],
                        help='text encoder used to produce profile embeddings')
    parser.add_argument('--encoder_dir', type=str, default='',
                        help='local directory containing encoder weights; empty = resolve from the HF hub')
    parser.add_argument('--no_cleaning', action='store_true', help='skip the cleaning stage')
    parser.add_argument('--gpu', type=str, default='0', help='CUDA_VISIBLE_DEVICES value')
    args = parser.parse_args()

    do_cleaning = not args.no_cleaning
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    model_name = args.encoder
    encoder_root = args.encoder_dir
    preprocess_path = args.input_csv
    
    preprocess_folder = preprocess_path.split('.csv')[0]
    root_dir = preprocess_folder + f"_{'cleaned' if do_cleaning else 'raw'}_{model_name}"
    preprocess_folder = root_dir
    if not os.path.exists(preprocess_folder):
        os.makedirs(preprocess_folder)
    data = pd.read_csv(preprocess_path)
    

    data = remapping(data)
    from sklearn.utils import shuffle
    data_sorted = data.sort_values(by=["timestamp", "userid", "itemid"], kind='mergesort')

    # 2. 计算各个数据集的大小
    total_size = len(data)
    train_size = int(total_size * 0.8)
    valid_size = int(total_size * 0.1)
    test_size = total_size - train_size - valid_size

    # 3. 划分数据集并 Shuffle
    train_data = shuffle(data_sorted.iloc[:train_size], random_state=42)  # Shuffle train data
    valid_data = shuffle(data_sorted.iloc[train_size:train_size + valid_size], random_state=42)  # Shuffle validation data
    test_data = shuffle(data_sorted.iloc[train_size + valid_size:], random_state=42)  # Shuffle test data
    
    print(f"train size: {len(train_data)}, valid size: {len(valid_data)}, test size: {len(test_data)}")
    
    # 4. 对每个 domain 进行 filter_users_with_positive_samples 处理
    # train_data = filter_data_by_domain(train_data)
    # valid_data = filter_data_by_domain(valid_data)
    # test_data = filter_data_by_domain(test_data)
    train_user_set = set(train_data['userid'])
    train_item_set = set(train_data['itemid'])

    valid_data = valid_data[(valid_data['userid'].isin(train_user_set)) & (valid_data['itemid'].isin(train_item_set))]
    test_data = test_data[(test_data['userid'].isin(train_user_set)) & (test_data['itemid'].isin(train_item_set))]

    data = pd.concat([train_data, valid_data, test_data], axis=0)
    # 假设 train_data, valid_data, test_data 是 DataFrame
    train_data['split'] = 'train'  # 为 train 数据添加 split 列
    valid_data['split'] = 'valid'  # 为 valid 数据添加 split 列
    test_data['split'] = 'test'    # 为 test 数据添加 split 列
    print("train_data:", len(train_data))
    print("valid_data:", len(valid_data))
    print("test_data:", len(test_data))
    # 合并所有数据
    data = pd.concat([train_data, valid_data, test_data], axis=0)



    # calculate_itemid_overlap_rate(data)
    # calculate_userid_overlap_rate(data)
    label_name = 'label'
    damain_counts = data['domain'].value_counts()
    domain_positive = data.groupby(by='domain')[label_name].sum()
    domain_statistics = pd.concat([damain_counts, domain_positive], axis=1)
    print('counts of each domain in total data:')
    print(domain_statistics)
    sample_data = data
    nan_token = "[NaN]"
    text_feats = ['review_text', 'description']
    sample_data.fillna(nan_token, inplace=True)
    for col in text_feats:
        print(f"col {col} avg len:")
        word_counts = sample_data[col].apply(lambda x: len(x.split()))
        average_word_count = word_counts.mean()

        print("平均单词数量：", average_word_count)

    unique_users = data['userid'].unique()
    unique_items = data['itemid'].unique()
    uid2adjuid = {old_id: new_id for new_id, old_id in enumerate(unique_users)}
    iid2adjiid = {old_id: new_id for new_id, old_id in enumerate(unique_items)}
    adjuid2uid = {new_id: old_id for new_id, old_id in enumerate(unique_users)}
    adjiid2iid = {new_id: old_id for new_id, old_id in enumerate(unique_items)}
    
    data["userid"] = data["userid"].map(uid2adjuid)
    data["itemid"] = data["itemid"].map(iid2adjiid)
    
    train_data["userid"] = train_data["userid"].map(uid2adjuid)
    train_data["itemid"] = train_data["itemid"].map(iid2adjiid)
    valid_data["userid"] = valid_data["userid"].map(uid2adjuid)
    valid_data["itemid"] = valid_data["itemid"].map(iid2adjiid)
    test_data["userid"] = test_data["userid"].map(uid2adjuid)
    test_data["itemid"] = test_data["itemid"].map(iid2adjiid)
    

    # DATA PREPROCESSING

    subgraph_mapping = {}
    # subgraph = {}
    
    domain_groups = data.groupby('domain')
    

    for domain, group in domain_groups:
        unique_users = group['userid'].unique()
        unique_items = group['itemid'].unique()

        user_id_mapping = {old_id: new_id for new_id, old_id in enumerate(unique_users)}
        item_id_mapping = {old_id: new_id for new_id, old_id in enumerate(unique_items)}
        reverse_user_id_mapping = {new_id: old_id for new_id, old_id in enumerate(unique_users)}
        reverse_item_id_mapping = {new_id: old_id for new_id, old_id in enumerate(unique_items)}
        data.loc[group.index, 'subgraph_userid'] = group['userid'].map(user_id_mapping)
        data.loc[group.index, 'subgraph_itemid'] = group['itemid'].map(item_id_mapping)
        subgraph_mapping[domain] = {
            'uid2subuid': user_id_mapping,
            'iid2subiid': item_id_mapping,
            'subuid2uid': reverse_user_id_mapping,
            'subiid2iid': reverse_item_id_mapping
        }
    
    domain_groups = train_data.groupby('domain')
    for domain, group in domain_groups:
        train_data.loc[group.index, 'subgraph_userid'] = group['userid'].map(subgraph_mapping[domain]['uid2subuid'])
        train_data.loc[group.index, 'subgraph_itemid'] = group['itemid'].map(subgraph_mapping[domain]['iid2subiid'])

    
    print(train_data['subgraph_userid'].isna().any())

    # 检查train_data中'subgraph_itemid'列是否存在NaN值
    print(train_data['subgraph_itemid'].isna().any())
    subdir = os.path.join(preprocess_folder, "splits")
    # subdir2 = os.path.join(preprocess_folder, "subdir2")
    os.makedirs(subdir, exist_ok=True)
    # os.makedirs(subdir2, exist_ok=True)

    def save_domain_csv(df, dataset_type, subdir):
        columns_to_save = ['userid', 'itemid', 'label']
        total_length = 0
        for domain in df['domain'].unique():
            domain_df = df[df['domain'] == domain][columns_to_save]
            domain_length = len(domain_df)
            total_length += domain_length
            
            file_name = f"d{domain}_{dataset_type}.csv"
            file_path = os.path.join(subdir, file_name)
            domain_df.to_csv(file_path, index=False, header=False)

            # 打印每个域的 CSV 文件长度
            print(f"Saved {file_name} with {domain_length} rows.")
        # 打印数据集总长度
        print(f"Total {dataset_type} data length: {total_length}")

    # 检查数据集长度
    print("BBB train_data:", len(train_data))
    print("BBB valid_data:", len(valid_data))
    print("BBB test_data:", len(test_data))

    # 保存并打印每个 CSV 的长度
    save_domain_csv(train_data.sort_values(by='timestamp'), 'train', subdir)
    save_domain_csv(valid_data.sort_values(by='timestamp'), 'val', subdir)
    save_domain_csv(test_data.sort_values(by='timestamp'), 'test', subdir)
    
    data = pd.concat([train_data, valid_data, test_data], axis=0)
    # 修改文件名，在文件名前加上 "_with_split"
    base, ext = os.path.splitext(preprocess_path)  # 分割文件名和扩展名
    new_path = f"{base}_with_split{ext}"           # 新文件路径
    # 保存到新路径
    data.to_csv(new_path, index=False)
    # train_data = train_data[train_data['label'] == 1]
    # valid_data = valid_data[valid_data['label'] == 1]
    # test_data = test_data[test_data['label'] == 1]
    # save_domain_csv(train_data.sort_values(by='timestamp'), 'train', subdir2)
    # save_domain_csv(valid_data.sort_values(by='timestamp'), 'val', subdir2)
    # save_domain_csv(test_data.sort_values(by='timestamp'), 'test', subdir2)
    

    df = train_data
    import time
    if do_cleaning:
        start_time = time.time()
        clean_df_path = os.path.join(preprocess_folder, "cleaned_df.csv")
        if not os.path.exists(clean_df_path):
            df = apply_cleaning_to_dataframe(df, 'review_text')
            df.to_csv(clean_df_path, index=False)
        else:
            df = pd.read_csv(clean_df_path)
        end_time = time.time()
        print(f"Cleaning time: {end_time - start_time:.2f} seconds")
    print("数据集的前五行：")
    print(df.head())

    print("\n数据集的信息：")
    print(df.info())

    print("\n数据集的描述性统计信息：")
    print(df.describe())
    import pandas as pd

    # 构建新的数据框
    new_df = df[['userid', 'itemid', 'label', 'domain', "timestamp"]]
    import os
    # 保存新的数据框为 CSV 文件
    new_file_path = os.path.join(root_dir, 'interaction.csv')
    new_df.to_csv(new_file_path, index=False)

    # 定义 k 值
    k = 5
    from tqdm import tqdm
    # 假设 user_features 是你的 DataFrame，user_review_hist 是包含评论的列
    t = tqdm.pandas(desc="Processing reviews")
    df = df.sort_values(by='timestamp')
        
    print("Before fillna -  NaN count:", df.isna().sum())
    df.fillna("", inplace=True)
    # 再次检查 NaN 值情况
    print("After fillna -  NaN count:", df.isna().sum())
    
    # 计算每个 userid 最近互动过的 k 个 itemid 和评论
    user_item_hist = df.groupby('userid')['itemid'].apply(lambda x: list(x.tail(k))).reset_index(name='user_item_hist')
    user_review_hist = df.groupby('userid')['review_text'].apply(lambda x: list(x.tail(k))).reset_index(name='user_review_hist')

    # 计算每个 itemid 最近互动过的 k 个 userid 和评论
    item_user_hist = df.groupby('itemid')['userid'].apply(lambda x: list(x.tail(k))).reset_index(name='item_user_hist')
    item_review_hist = df.groupby('itemid')['review_text'].apply(lambda x: list(x.tail(k))).reset_index(name='item_review_hist')

    # 将用户的历史交互信息合并到新的数据框中
    user_features = new_df[['userid']].drop_duplicates()
    user_features = user_features.merge(user_item_hist, on='userid', how='left')
    user_features = user_features.merge(user_review_hist, on='userid', how='left')

    # 将商品的历史交互信息合并到新的数据框中
    item_features = df[['itemid', 'cateid', 'title', 'description', 'price', 'feature', 'brand', 'salesRank', "brand_raw", "sales_rank"]].drop_duplicates()
    item_features = item_features.merge(item_user_hist, on='itemid', how='left')
    item_features = item_features.merge(item_review_hist, on='itemid', how='left')

    # user_features.to_csv(os.path.join(root_dir, 'user_features.csv'), index=False)
    # item_features.to_csv(os.path.join(root_dir, 'item_features.csv'), index=False)
    
    
    # 保存用户特征和商品特征为新的 CSV 文件
    user_features_file_path = os.path.join(root_dir, 'user_features.csv')  # 替换为要保存的用户特征文件路径
    item_features_file_path =  os.path.join(root_dir, 'item_features.csv')  # 替换为要保存的商品特征文件路径
            # 文件路径
    item_prompt_dict_path = os.path.join(root_dir, 'item_prompt_dict.pkl')
    user_prompt_dict_path = os.path.join(root_dir, 'user_prompt_dict.pkl')
    simple_item_prompt_dict_path = os.path.join(root_dir, 'simple_item_prompt_dict.pkl')
    simple_user_prompt_dict_path = os.path.join(root_dir, 'simple_user_prompt_dict.pkl')
    
    if not (os.path.exists(simple_item_prompt_dict_path) and os.path.exists(user_prompt_dict_path)):
        encoder_path = model_name if not encoder_root else os.path.join(encoder_root, model_name)
        if model_name.startswith("bge"):
            from FlagEmbedding import BGEM3FlagModel
            model = BGEM3FlagModel(encoder_path, use_fp16=True)
        else:
            tokenizer = AutoTokenizer.from_pretrained(encoder_path)
            model = AutoModel.from_pretrained(encoder_path, device_map='auto', torch_dtype=torch.float16)
            
            # 将模型移动到 GPU
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {device}")

        


        item_prompt_dict = {"itemid": np.array([])}
        user_prompt_dict = {"userid": np.array([])}
        import pickle

        if not os.path.exists(item_features_file_path):
            def compress_review(review, max_length=500):
                if len(review) > max_length:
                    return review[:max_length] + '...'
                return review

            user_features['user_review_hist'] = user_features['user_review_hist'].progress_apply(lambda x: [compress_review(review, 400) for review in x])
            item_features['item_review_hist'] = item_features['item_review_hist'].progress_apply(lambda x: [compress_review(review, 400) for review in x])
            item_features[['title', 'description', 'feature', 'salesRank']] = item_features[['title', 'description', 'feature', 'salesRank']].progress_apply(lambda x: compress_review(x, 300))
            
            # 生成用户的prompt
            def generate_user_prompt(row):
                prompt = f"User {row['userid']} recently interacted with items: {row['user_item_hist']}, recent reviews: {row['user_review_hist']}"
                return prompt

            def generate_simple_user_prompt(row):
                prompt = f"User {row['userid']} recently interacted with items: {row['user_item_hist']}"
                return prompt
            
            user_features['prompt'] = user_features.apply(generate_user_prompt, axis=1)
            user_features['simple_prompt'] = user_features.apply(generate_simple_user_prompt, axis=1)
            def generate_simple_item_prompt(row):
                prompt = (
                    f"Item {row['itemid']} (Category: {row['cateid']}, Title: {row['title']}, Description: {row['description']}, "
                    f"Price: {row['price']}, Feature: {row['feature']}, Brand: {row['brand_raw']}, Sales Rank: {row['salesRank']}) "
                )
                return prompt
            
            
            def generate_complex_item_prompt(row):
                prompt = (
                    f"Item {row['itemid']} (Category: {row['cateid']}, Title: {row['title']}, Description: {row['description']}, "
                    f"Price: {row['price']}, Feature: {row['feature']}, Brand: {row['brand_raw']}, Sales Rank: {row['salesRank']}) "
                    f"recently interacted with users: {row['item_user_hist']}, recent reviews: {row['item_review_hist']}"
                )
                return prompt

            item_features['complex_prompt'] = item_features.progress_apply(generate_complex_item_prompt, axis=1)
            item_features['simple_prompt'] = item_features.progress_apply(generate_simple_item_prompt, axis=1)
            
            
            # 设定截断的百分比
            truncate_percentage = 0.01  # 截断前 5% 的长 prompt
            
            # 找到需要截断的 prompt 长度阈值
            user_prompt_lengths = user_features['prompt'].apply(len)
            item_prompt_lengths = item_features['complex_prompt'].apply(len)
            all_prompt_lengths = pd.concat([user_prompt_lengths, item_prompt_lengths])
            length_threshold = all_prompt_lengths.quantile(1 - truncate_percentage)
            
            # 打印裁剪前的最大长度和长度分布
            print("裁剪前最大长度:", all_prompt_lengths.max())
            print("裁剪前长度分布：")
            print(all_prompt_lengths.describe())
            
            # 定义裁剪函数，限制 prompt 长度
            def truncate_prompt(prompt, max_length=length_threshold):
                if len(prompt) > max_length:
                    return prompt[:int(max_length)] + "..."
                return prompt
            
            # 对过长的 user 和 item prompt 进行裁剪
            user_features['prompt'] = user_features['prompt'].apply(lambda x: truncate_prompt(x) if len(x) > length_threshold else x)
            item_features['complex_prompt'] = item_features['complex_prompt'].apply(lambda x: truncate_prompt(x) if len(x) > length_threshold else x)
            user_features['simple_prompt'] = user_features['simple_prompt'].apply(lambda x: truncate_prompt(x) if len(x) > length_threshold else x)
            item_features['simple_prompt'] = item_features['simple_prompt'].apply(lambda x: truncate_prompt(x) if len(x) > length_threshold else x)
            # 重新计算并打印裁剪后的长度分布
            # all_prompt_lengths_after = pd.concat([user_features['prompt'].apply(len), item_features['complex_prompt'].apply(len)])
            all_prompt_lengths_after = pd.concat([user_features['simple_prompt'].apply(len), item_features['simple_prompt'].apply(len)])
            print("裁剪后最大长度:", all_prompt_lengths_after.max())
            print("裁剪后长度分布：")
            print(all_prompt_lengths_after.describe())


            item_features.to_csv(item_features_file_path, index=False)
            user_features.to_csv(user_features_file_path, index=False)


        else:
            
            item_features = pd.read_csv(item_features_file_path)
            user_features = pd.read_csv(user_features_file_path)


        print("start encoding")
        def encode_and_store(features, prompt_col, id_col):
            encoded_dict = {}
            tqdm_desc = f"Encoding {prompt_col}"

            if model_name.startswith("bge"):
                prompts = features[prompt_col].tolist()
                embeddings = model.encode(prompts, batch_size=512)['dense_vecs']

                for idx, (_, row_dict) in enumerate(features.iterrows()):
                    itemid_value = row_dict[id_col]
                    encoded_dict[itemid_value] = embeddings[idx]
            else:
                for idx, (_, row_dict) in enumerate(features.iterrows()):
                    prompt = row_dict[prompt_col]
                    if model_name == "bert-base-uncased":
                        inputs = tokenizer(prompt, return_tensors="pt", max_length=512, truncation=True).to(device)
                    else:
                        inputs = tokenizer(prompt, return_tensors="pt").to(device)
                    with torch.no_grad():
                        outputs = model(**inputs)
                    encoded_dict[row_dict[id_col]] = outputs.last_hidden_state.mean(dim=1).cpu().numpy()

            return encoded_dict
        # simple_item_prompt_dict = encode_and_store(item_features, 'simple_prompt', 'itemid')
        # simple_user_prompt_dict = encode_and_store(user_features, 'simple_prompt', 'userid')
        # with open(simple_item_prompt_dict_path, 'wb') as f:
        #     pickle.dump(simple_item_prompt_dict, f)
        
        # with open(simple_user_prompt_dict_path, 'wb') as f:
        #     pickle.dump(simple_user_prompt_dict, f)
        item_prompt_dict = encode_and_store(item_features, 'complex_prompt', 'itemid')
        user_prompt_dict = encode_and_store(user_features, 'prompt', 'userid')
        with open(item_prompt_dict_path, 'wb') as f:
            pickle.dump(item_prompt_dict, f)
        
        with open(user_prompt_dict_path, 'wb') as f:
            pickle.dump(user_prompt_dict, f)

    else:
        import pandas as pd
        import numpy as np
        from itertools import combinations
        from sklearn.metrics.pairwise import cosine_similarity
        import pickle
        from tqdm import tqdm


        
        # 读取数据
        new_df = pd.read_csv(new_file_path)
        # item_features = pd.read_csv(item_features_file_path)
        # user_features = pd.read_csv(user_features_file_path)
        # 从pkl文件加载prompt字典

        with open(user_prompt_dict_path, 'rb') as f:
            user_prompt_dict = pickle.load(f)

        with open(item_prompt_dict_path, 'rb') as f:
            item_prompt_dict = pickle.load(f)

        # with open(simple_user_prompt_dict_path, 'rb') as f:
        #     simple_user_prompt_dict = pickle.load(f)
        
        # with open(simple_item_prompt_dict_path, 'rb') as f:
        #     simple_item_prompt_dict = pickle.load(f)

    # 初始化存储每个domain的userid和itemid的字典
    domain_user_dict = {}
    domain_item_dict = {}

    # 为每个domain记录userid和itemid
    for domain in new_df['domain'].unique():
        domain_data = new_df[new_df['domain'] == domain]
        domain_user_dict[domain] = list(set(domain_data['userid']))
        domain_item_dict[domain] = list(set(domain_data['itemid']))
    
    if model_name == "llama-3-8b-instruct":
        u_thresh = 0.98  # Set a similarity threshold
        i_thresh = 0.98  # Set a similarity threshold
        top_k = 5  # Set a top-k value
    elif model_name == "bge-m3":
        u_thresh = 0.88  # Set a similarity threshold
        i_thresh = 0.88  # Set a similarity threshold
        top_k = 30  # Set a top-k value
    else:
        u_thresh = 0.99  # Set a similarity threshold
        i_thresh = 0.98  # Set a similarity threshold
        top_k = 5  # Set a top-k value
        



    # 创建一个用于存储相似pair的列表
    similar_user_pairs = []
    similar_item_pairs = []
    from tqdm import tqdm
    import numpy as np
    from sklearn.metrics.pairwise import cosine_similarity
    import matplotlib.pyplot as plt
    from itertools import combinations
    from itertools import combinations
    from sklearn.metrics.pairwise import cosine_similarity
    import numpy as np
    import matplotlib.pyplot as plt
    from tqdm import tqdm

    similar_user_pairs = {}
    similar_item_pairs = {}

    import faiss
    



    def find_similar_pairs(domain_dict, prompt_dict, pair_type, top_k=5, thresh=0.98, batch_size=5000):
        similar_pairs = {}

        for domain1, domain2 in tqdm(combinations(domain_dict.keys(), 2), desc=f'Finding {pair_type} pairs'):
            items_domain1 = domain_dict[domain1]
            items_domain2 = domain_dict[domain2]

            codes_domain1 = [prompt_dict.get(item) for item in items_domain1 if prompt_dict.get(item) is not None]
            codes_domain2 = [prompt_dict.get(item) for item in items_domain2 if prompt_dict.get(item) is not None]

            if codes_domain1 and codes_domain2:
                codes_domain1 = np.vstack(codes_domain1).astype('float32')
                codes_domain2 = np.vstack(codes_domain2).astype('float32')

                similarity_matrix_file = os.path.join(root_dir, f"similarity_matrix_{pair_type}_{domain1}_{domain2}.pkl")

                # Check if the similarity matrix already exists
                if os.path.exists(similarity_matrix_file):
                    with open(similarity_matrix_file, 'rb') as f:
                        D, I = pickle.load(f)
                else:
                    # If not, calculate it and save to the file
                    D, I = faiss_top_k_similar_pairs(codes_domain1, codes_domain2, items_domain1, items_domain2, top_k, batch_size)
                    with open(similarity_matrix_file, 'wb') as f:
                        pickle.dump((D, I), f)

                # Filter based on the threshold
                pairs = []
                for i in range(D.shape[0]):
                    for j in range(top_k):
                        if D[i, j] > thresh:
                            item1 = items_domain1[i]
                            item2 = items_domain2[I[i, j]]
                            if item1 != item2:
                                pairs.append((item1, item2))

                similar_pairs[(domain1, domain2)] = pairs

        return similar_pairs


    def faiss_top_k_similar_pairs(codes_domain1, codes_domain2, items_domain1, items_domain2, k, batch_size):
        # Build faiss index with inner product distance (for cosine similarity)
        index = faiss.IndexFlatIP(codes_domain2.shape[1])
        faiss.normalize_L2(codes_domain2)
        index.add(codes_domain2)

        D_all = []
        I_all = []

        # Process codes_domain1 in batches
        num_batches = (codes_domain1.shape[0] + batch_size - 1) // batch_size

        for batch_idx in tqdm(range(num_batches), desc='Processing minibatches'):
            start = batch_idx * batch_size
            end = min(start + batch_size, codes_domain1.shape[0])
            
            batch_codes_domain1 = codes_domain1[start:end]
            faiss.normalize_L2(batch_codes_domain1)

            # Perform top-k search
            D, I = index.search(batch_codes_domain1, k)

            # Accumulate results
            D_all.append(D)
            I_all.append(I)

        # Concatenate all batch results
        D_all = np.vstack(D_all)
        I_all = np.vstack(I_all)

        return D_all, I_all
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

                valid_indices = np.where(item_similarities > thresh)[0]

                candidates = [(item_similarities[j], items_domain1[start + i], items_domain2[j]) for j in valid_indices if items_domain1[start + i] != items_domain2[j]]

                top_k_candidates = sorted(candidates, key=lambda x: x[0], reverse=True)[:k]

                similar_pairs.extend([(item1, item2) for _, item1, item2 in top_k_candidates])

        return similar_pairs
            # save similar pairs
    similar_user_pairs_path = os.path.join(root_dir, f'similar_user_pairs_{u_thresh}_{top_k}.pkl')
    similar_item_pairs_path = os.path.join(root_dir, f'similar_item_pairs_{i_thresh}_{top_k}.pkl')
    
    if not os.path.exists(similar_user_pairs_path):
        similar_user_pairs = find_similar_pairs(domain_user_dict, user_prompt_dict, 'user', top_k, u_thresh, batch_size=5000)
        with open(similar_user_pairs_path, 'wb') as f:
            pickle.dump(similar_user_pairs, f)    
    else:
        with open(similar_user_pairs_path, 'rb') as f:
            similar_user_pairs = pickle.load(f)
    if not os.path.exists(similar_item_pairs_path):
        similar_item_pairs = find_similar_pairs(domain_item_dict, item_prompt_dict, 'item', top_k, i_thresh, batch_size=5000)
        with open(similar_item_pairs_path, 'wb') as f:
            pickle.dump(similar_item_pairs, f)
        print("Done")
    else:
        with open(similar_item_pairs_path, 'rb') as f:
            similar_item_pairs = pickle.load(f)
        # 函数：统计相似对信息
    def summarize_similar_pairs(similar_pairs):
        summary = {
            'total_pairs': 0,
            'domain_pair_counts': {},
            'highest_similarity': 0,
            'highest_similarity_pair': None
        }

        # 遍历所有域对的相似对，生成统计信息
        for (domain1, domain2), pairs in similar_pairs.items():
            pair_count = len(pairs)
            summary['total_pairs'] += pair_count
            summary['domain_pair_counts'][(domain1, domain2)] = pair_count
        return summary

    # 生成并打印统计信息
    user_summary = summarize_similar_pairs(similar_user_pairs)
    item_summary = summarize_similar_pairs(similar_item_pairs)

    print("User Pair Statistics Across Domains:")
    print(f"  Total User Pairs: {user_summary['total_pairs']}")
    print("  User Pairs by Domain Pairs:", user_summary['domain_pair_counts'])

    print("\nItem Pair Statistics Across Domains:")
    print(f"  Total Item Pairs: {item_summary['total_pairs']}")
    print("  Item Pairs by Domain Pairs:", item_summary['domain_pair_counts'])


        
    
