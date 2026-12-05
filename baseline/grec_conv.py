import torch
from dgl.nn.pytorch import EdgeWeightNorm
import dgl.function as fn
from torch import nn


class GRecConv(nn.Module):
    def __init__(self, layer, alpha, edge_drop=0, num_edge_types=2, hidden_dim=None, ):
        super(GRecConv, self).__init__()
        self._layer = layer
        self._alpha = alpha
        self.edge_drop = nn.Dropout(edge_drop)

    def forward(self, graph, feat, edge_weight=None):
        with graph.local_scope():
            if edge_weight is None:
                src_norm = torch.pow(
                    graph.out_degrees().to(feat).clamp(min=1), -0.5
                )
                shp = src_norm.shape + (1,) * (feat.dim() - 1)
                src_norm = torch.reshape(src_norm, shp).to(feat.device)
                dst_norm = torch.pow(
                    graph.in_degrees().to(feat).clamp(min=1), -0.5
                )
                shp = dst_norm.shape + (1,) * (feat.dim() - 1)
                dst_norm = torch.reshape(dst_norm, shp).to(feat.device)
            else:
                edge_weight = EdgeWeightNorm("both")(graph, edge_weight)
            last_feat = feat
            for _ in range(self._layer):
                # normalization by src node
                if edge_weight is None:
                    feat = feat * src_norm
                graph.ndata["h"] = feat
                w = (
                    torch.ones(graph.number_of_edges(), 1)
                    if edge_weight is None
                    else edge_weight
                )
                if self.training:
                    graph.edata["w"] = self.edge_drop(w).to(feat.device)
                else:
                    graph.edata["w"] = w.to(feat.device)
                graph.update_all(fn.u_mul_e("h", "w", "m"), fn.sum("m", "h"))
                feat = graph.ndata.pop("h")
                # normalization by dst node
                if edge_weight is None:
                    feat = feat * dst_norm
                feat = (1 - self._alpha) * feat + self._alpha * last_feat
                last_feat = feat
            return feat
class GRecConvPrune(nn.Module):
    def __init__(self, layer, alpha, edge_drop=0, num_edge_types=2, hidden_dim=None):
        super(GRecConvPrune, self).__init__()
        self._layer = layer
        self._alpha = alpha
        self.edge_drop = nn.Dropout(edge_drop)

    def forward(self, graph, feat, edge_weight=None, mask=None):
        with graph.local_scope():
            if edge_weight is None:
                src_norm = torch.pow(
                    graph.out_degrees().to(feat).clamp(min=1), -0.5
                )
                shp = src_norm.shape + (1,) * (feat.dim() - 1)
                src_norm = torch.reshape(src_norm, shp).to(feat.device)
                dst_norm = torch.pow(
                    graph.in_degrees().to(feat).clamp(min=1), -0.5
                )
                shp = dst_norm.shape + (1,) * (feat.dim() - 1)
                dst_norm = torch.reshape(dst_norm, shp).to(feat.device)
            else:
                edge_weight = EdgeWeightNorm("both")(graph, edge_weight)

            last_feat = feat
            for _ in range(self._layer):
                # normalization by src node
                if edge_weight is None:
                    feat = feat * src_norm
                graph.ndata["h"] = feat

                # Apply edge dropout and mask
                w = (
                    torch.ones(graph.number_of_edges(), 1, device=feat.device)
                    if edge_weight is None
                    else edge_weight
                )
                if mask is not None:
                    w = w * mask
                if self.training:
                    graph.edata["w"] = self.edge_drop(w)
                else:
                    graph.edata["w"] = w
                graph.update_all(fn.u_mul_e("h", "w", "m"), fn.sum("m", "h"))
                feat = graph.ndata.pop("h")
                
                # normalization by dst node
                if edge_weight is None:
                    feat = feat * dst_norm
                feat = (1 - self._alpha) * feat + self._alpha * last_feat
                last_feat = feat
            return feat


class GRecConvEdgeType(nn.Module):
    def __init__(self, layer, alpha, num_edge_types=2, hidden_dim=None, edge_drop=0):
        super(GRecConvEdgeType, self).__init__()
        self._layer = layer  # 图卷积层数
        self._alpha = alpha  # 残差连接比例
        self.edge_drop = nn.Dropout(edge_drop)  # 边 Dropout

        # 如果提供边类型数量和隐藏维度，初始化嵌入层
        if num_edge_types is not None and hidden_dim is not None:
            self.edge_type_embedding = nn.Embedding(num_edge_types, hidden_dim)
            nn.init.constant_(self.edge_type_embedding.weight, 1.0)  # 初始化为全1
        else:
            self.edge_type_embedding = None

    def forward(self, graph, feat):
        """
        参数:
        - graph (DGLGraph): 输入图，需包含 edata['type'] (边类型) 和 edata['weight'] (边权重，可选)
        - feat (Tensor): 节点特征, shape = (num_nodes, feat_dim)
        
        返回:
        - feat (Tensor): 更新后的节点特征, shape = (num_nodes, feat_dim)
        """
        with graph.local_scope():
            # 如果提供了边类型嵌入
            if self.edge_type_embedding is not None and 'type' in graph.edata:
                edge_type_feat = self.edge_type_embedding(graph.edata['type'])  # shape: (num_edges, hidden_dim)
            else:
                edge_type_feat = None  # 不使用边类型特征

            # 归一化因子初始化
            src_norm = torch.pow(graph.out_degrees().float().clamp(min=1), -0.5).to(feat.device)
            dst_norm = torch.pow(graph.in_degrees().float().clamp(min=1), -0.5).to(feat.device)

            # 调整特征维度
            src_norm = src_norm.unsqueeze(-1)
            dst_norm = dst_norm.unsqueeze(-1)

            last_feat = feat
            for _ in range(self._layer):
                # Step 1: 对源节点特征进行归一化
                feat = feat * src_norm
                graph.ndata['h'] = feat  # 将节点特征保存到图中

                # Step 2: 处理边特征
                if edge_type_feat is not None:  # 如果使用边类型特征
                    # edge_weight = graph.edata.get('weight', torch.ones(graph.number_of_edges(), feat.size(-1)).to(feat.device))
                    edge_weight = edge_type_feat  # 使用边类型修正权重
                else:  # 默认使用均匀权重
                    edge_weight = graph.edata.get('weight', torch.ones(graph.number_of_edges(), feat.size(-1)).to(feat.device))

                # 边权重 Dropout
                if self.training:
                    edge_weight = self.edge_drop(edge_weight)
                graph.edata['w'] = edge_weight  # 存储边特征作为权重
                
                # Step 3: 消息传递
                graph.update_all(
                    fn.u_mul_e('h', 'w', 'm'),  # 消息 = 源节点特征 * 边特征
                    fn.sum('m', 'h')           # 聚合消息
                )
                feat = graph.ndata.pop('h')  # 获取更新后的节点特征

                # Step 4: 对目标节点特征进行归一化
                feat = feat * dst_norm
                
                # Step 5: 残差连接
                feat = (1 - self._alpha) * feat + self._alpha * last_feat
                last_feat = feat

            return feat