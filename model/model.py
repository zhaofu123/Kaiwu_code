#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Author: Tencent AI Arena Authors

Drone Delivery policy network.
智运无人机策略网络。
"""

import numpy as np
import torch
import torch.nn as nn
from agent_ppo.conf.conf import Config
import torch.nn.functional as F

def make_fc_layer(in_features: int, out_features: int):
    """Create and initialize a linear layer with orthogonal init.

    创建并初始化线性层（正交初始化）。
    """
    fc = nn.Linear(in_features, out_features)
    nn.init.orthogonal_(fc.weight)
    nn.init.zeros_(fc.bias)
    return fc


class MLP(nn.Module):
    """Multi-layer perceptron.

    多层感知器。
    """

    def __init__(
        self,
        fc_feat_dim_list: list,
        name: str,
        non_linearity: nn.Module = nn.ReLU,
        non_linearity_last: bool = False,
    ):
        super().__init__()
        self.fc_layers = nn.Sequential()
        for i in range(len(fc_feat_dim_list) - 1):
            fc = make_fc_layer(fc_feat_dim_list[i], fc_feat_dim_list[i + 1])
            self.fc_layers.add_module(f"{name}_fc{i + 1}", fc)
            if i + 1 < len(fc_feat_dim_list) - 1 or non_linearity_last:
                self.fc_layers.add_module(f"{name}_relu{i + 1}", non_linearity())

    def forward(self, x):
        return self.fc_layers(x)


class Model(nn.Module):
    """Actor-Critic model for Drone Delivery.

    智运无人机 Actor-Critic 模型。
    """

    def __init__(self, device=None):
        super().__init__()
        self.device = device

        hidden_layer = [32,64,64]
        
        self.hero_MLP = FlexibleMLP(feature_dim=9,hidden_sizes=hidden_layer) #Hero 特征 9
        self.station_MLP = FlexibleMLP(feature_dim=6,hidden_sizes=hidden_layer) #Station 特征 (10, 6)
        self.charger_MLP=FlexibleMLP(feature_dim=5,hidden_sizes=hidden_layer) #Charger 特征 (2, 5)
        self.npc_MLP = FlexibleMLP(feature_dim=7,hidden_sizes=hidden_layer)#4，7
        

        self.norm = nn.LayerNorm(64)

        # 注意力
        self.hero_charger = nn.MultiheadAttention(embed_dim=64, num_heads=1, batch_first=True)
        self.hero_station = nn.MultiheadAttention(embed_dim=64, num_heads=1, batch_first=True)
        self.charger_station = nn.MultiheadAttention(embed_dim=64, num_heads=1, batch_first=True)
        self.hero_npc = nn.MultiheadAttention(num_heads=1,embed_dim=64,batch_first=True)

        # 特征融合层
        self.fusion_decision_MLP = nn.Sequential(
            nn.Linear(256,128),
            nn.ReLU(),
            nn.Linear(128,64),
            nn.ReLU()
        )
        self.fusion_way_MLP = nn.Sequential(
            nn.Linear(192,128),
            nn.ReLU(),
            nn.Linear(128,64),
            nn.ReLU()
        )
        
        # Actor 输出层
        self.actor_head = nn.Linear(64, 8)  # 任务选择
        
        # Critic 输出层
        self.value_head = nn.Linear(64, 1)  # 价值估计

    def forward(self, s, inference=False):
        """Forward pass.

        前向传播。
        """
        hero_feat,npc_feat,station_feat, charger_feat , map_feat= restore_features(s)

        # 特征编码
        hero_emb = self.hero_MLP(hero_feat).unsqueeze(0)  # [1, 1, 64]
        station_emb = self.station_MLP(station_feat).unsqueeze(0)  # [1, 10, 64]
        charger_emb = self.charger_MLP(charger_feat).unsqueeze(0)  # [1, 2, 64]
        npc_emb = self.npc_MLP(npc_feat).unsqueeze(0)

        # 所有嵌入向量在输入attention之前要先正则化
        hero_input = self.norm(hero_emb)  # [1, 1, 64]
        station_input = self.norm(station_emb)  # [1, 10, 64]
        charger_input = self.norm(charger_emb)  # [1, 2, 64]
        npc_input = self.norm(npc_emb)
        # Attention 计算
        hero_charger_output, _ = self.hero_charger(query=hero_input, key=charger_input, value=charger_input)  # [1, 1, 64]
        hero_station_output, _ = self.hero_station(query=hero_input, key=station_input, value=station_input)  # [1, 1, 64]
        charger_station_output, _ = self.charger_station(query=charger_input, key=station_input, value=station_input)  # [1, 2, 64]
        hero_npc_output, _ = self.hero_npc(query=hero_input, key=npc_input, value=npc_input)

        # 还原成一维
        hero_npc_attn = hero_npc_output.squeeze(0).squeeze(0)
        hero_charger_attn = hero_charger_output.squeeze(0).squeeze(0)  # [64]
        hero_station_attn = hero_station_output.squeeze(0).squeeze(0)  # [64]
        
        # charger_station_output先从[1,2,64]变成[2,64],经过meanpool，从[2,64]变成64
        charger_station_attn = charger_station_output.squeeze(0)  # [2, 64]
        charger_station_attn = charger_station_attn.mean(dim=0)  # [64]

        # 决策层特征融合
        hero_emb_flat = hero_emb.squeeze(0).squeeze(0)
        fusion_decision = torch.cat([
            hero_emb_flat,
            hero_charger_attn,
            hero_station_attn,
            charger_station_attn
        ], dim=-1)  # [256]

        decision_output = self.fusion_decision_MLP(fusion_decision)

        # 寻路层特征融合
        fusion_way = torch.cat([
            decision_output,
            hero_emb_flat,
            hero_npc_attn
        ],dim=-1) #192

        way_output = self.fusion_way_MLP(fusion_way)

        #生成action和value
        action = self.actor_head(way_output)
        value = self.value_head(way_output)

        return action,value

    def set_train_mode(self):
        self.train()

    def set_eval_mode(self):
        self.eval()


def restore_features(feature):
    """
    将展平的特征向量还原为五个tensor
            feature = np.concatenate(
            [
                hero_feat,
                npc_feat,
                station_feat,
                charger_feat,
                map_feat,
            ]
        )
    
    Args:
        feature: np.array, 展平的一维特征向量，shape (121,)
    
    Returns:
        tuple: (hero_features, npc_features, warehouse_features, charger_features, station_features)
            - hero_features: shape (1, 9)
            - npc_features: shape (4, 7)
            - station_features: shape (10, 6)
            - charger_features: shape (2, 5)
            `map_features:(21,21)
    """
    # 确保输入是一维数组
    feature = np.array(feature).flatten()
    
    # 定义各特征的大小
    hero_size = 9
    npc_size = 4 * 7      # 28
    charger_size = 2 * 5  # 10
    station_size = 10 * 6  # 60
    map_size = 21*21
    
    # 计算起始索引
    idx = 0
    
    # 1. 提取 Hero 特征 (1, 9)
    hero_features = feature[idx:idx + hero_size].reshape(1, hero_size)
    idx += hero_size
    
    # 2. 提取 NPC 特征 (4, 7)
    npc_features = feature[idx:idx + npc_size].reshape(4, 7)
    idx += npc_size
    
    # 3. 提取 Station 特征 (10, 6)
    station_features = feature[idx:idx + station_size].reshape(10, 6)
    idx += station_size

    # 4. 提取 Charger 特征 (2, 5)
    charger_features = feature[idx:idx + charger_size].reshape(2, 5)
    
    # 5.提取map
    map_features = feature[idx:idx + map_size].reshape(21, 21)
    
    return torch.tensor(hero_features), torch.tensor(npc_features), torch.tensor(station_features), torch.tensor(charger_features),torch.tensor(map_features)


class FlexibleMLP(nn.Module):
    def __init__(self, feature_dim, hidden_sizes=None, dropout_rate=0.0):
        """
        参数:
            feature_dim: int, 每个特征向量的维度
            hidden_sizes: list, 隐藏层大小，最后一个即为输出维度
                          默认 [32, 64, 128, 256]
            dropout_rate: float, dropout 比例，默认 0.0
        """
        super(FlexibleMLP, self).__init__()
        
        if hidden_sizes is None:
            hidden_sizes = [32, 64, 128, 256]
        
        layers = []
        prev_size = feature_dim
        
        # 构建隐藏层，最后一层为输出层（无激活函数）
        for i, hidden_size in enumerate(hidden_sizes):
            layers.append(nn.Linear(prev_size, hidden_size))
            
            # 如果不是最后一层，添加 GELU 激活和 dropout
            if i < len(hidden_sizes) - 1:
                layers.append(nn.GELU())
                if dropout_rate > 0:
                    layers.append(nn.Dropout(dropout_rate))
            
            prev_size = hidden_size
        
        self.network = nn.Sequential(*layers)
        self._initialize_weights()
    
    def _initialize_weights(self):
        """使用 Xavier 初始化权重"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward(self, x):
        """
        参数:
            x: tensor, 形状为 [num_features, feature_dim]
        返回:
            output: tensor, 形状为 [num_features, 256]
        """
        return self.network(x)