#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Author: Tencent AI Arena Authors

Drone Delivery feature preprocessor.
智运无人机特征预处理器。
"""
import math
from collections import deque
import numpy as np
from agent_ppo.conf.conf import Config


def norm(v, max_v, min_v=0):
    """Normalize v to [0, 1].

    将 v 归一化到 [0, 1]。
    """
    v = np.clip(v, min_v, max_v)
    return (v - min_v) / (max_v - min_v)


def _get_pos_feature( cur_pos, target_pos, is_target=False):
    """Compute 7D position feature for a target relative to current position.

    计算目标位置相对于当前位置的 7 维特征。
    """
    relative_pos = (target_pos[0] - cur_pos[0], target_pos[1] - cur_pos[1])
    dist = np.sqrt(relative_pos[0] ** 2 + relative_pos[1] ** 2)
    abs_norm = norm(np.array(target_pos), 128, -128)
    return np.array(
        [
            norm(relative_pos[0] / max(dist, 1e-4), 1, -1),
            norm(relative_pos[1] / max(dist, 1e-4), 1, -1),
            abs_norm[0],
            abs_norm[1],
            norm(dist, 1.41 * 128),
            1.0 if is_target else 0.0,
        ]
    )


class Preprocessor:
    """feature preprocessor for Drone Delivery.

    智运无人机预处理器，仅保留最少信息。
    """

    def __init__(self):
        self.reset()

    def reset(self):
        """Reset all internal state.

        重置所有状态。
        """
        self.cur_pos = (0, 0)
        self.prev_hero_pos=(0,0)
        # Game state / 游戏状态
        self.last_battery=100
        self.battery = 100
        self.battery_max = 100
        self.packages = []
        self.last_battery=100
        self.last_packages=[]
        self.delivered = 0
        self.last_delivered = 0
        self.step_no = 0
        self.prev_npc_pos={}
        # Entities / 实体
        self.stations = []

        self.illegal_action=[]

        self.npc_count = 4
        self.charger_count = 2
        self.station_count = 10
        self.warehouse_count = 1

        self.nearest_npc_dist=0.0
        self.warehouse_dist = 0.0
        self.nearest_charger_dist = 0.0
        self.nearest_station_dist = 0.0
        self.last_five_pos = deque([(-1,-1),(-1,-1),(-1,-1),(-1,-1),(-1,-1)])
        self.last_five_delivered = deque([(0,0),(0,0),(0,0),(0,0),(0,0)])

        
    def _parse_obs(self, env_obs):
        """
        从 observation 字典中解析必要字段。
        """
        obs = env_obs["observation"]

        frame_state = obs["frame_state"]
    
        hero = frame_state["heroes"]

        self.step_no = obs.get("step_no", 0)

        # 地图信息
        self.map_info = obs.get("map_info",[[]]) #0:不可通行
        #hero特征
        self.prev_hero_pos = self.cur_pos
        self.cur_pos = (hero["pos"]["x"], hero["pos"]["z"])
        self.last_battery = self.battery
        self.last_packages = self.packages
        self.last_delivered = self.delivered
        self.delivered = hero.get("delivered", 0)
        self.last_battery=self.battery
        self.battery = hero.get("battery", self.battery_max)
        self.battery_max = hero.get("battery_max", 100)
        self.packages = hero.get("packages", [])
        while(len(self.packages)<3):
            self.packages.append(0)


        #  NPCs（npcs 是列表）
        self.npcs = []
        npc_list = frame_state.get("npcs", [])
        for i in range(self.npc_count):
            if i < len(npc_list):
                npc = npc_list[i]
                npc_pos = (npc["pos"]["x"], npc["pos"]["z"])
                npc_id = npc.get("npc_id", f"npc_{i}")
                
                velocity = (0, 0)
                if npc_id in self.prev_npc_pos:
                    prev_pos = self.prev_npc_pos[npc_id]
                    velocity = (npc_pos[0] - prev_pos[0], npc_pos[1] - prev_pos[1])
                
                self.npcs.append({
                    "pos": npc_pos,
                    "velocity": velocity,
                    "valid": 1
                })
                self.prev_npc_pos[npc_id] = npc_pos
            else:
                self.npcs.append({"pos": (0, 0), "velocity": (0, 0), "valid": 0})
        
        # Parse organs（所有物件都在这里）
        organs = frame_state.get("organs", [])
        
        # 仓库（sub_type=1）
        self.warehouses = []
        warehouses = [o for o in organs if o.get("sub_type") == 1]
        if warehouses:
            wh = warehouses[0]
            pos_x, pos_z = wh["pos"]["x"], wh["pos"]["z"]
            width, height = wh.get("w", 0), wh.get("h", 0)
            self.warehouses.append({
                "pos": (pos_x, pos_z),
                "width": width,
                "height": height,
                "center": (pos_x + width / 2, pos_z + height / 2),
                "valid": 1
            })
        else:
            self.warehouses.append({
                "pos": (0, 0), "width": 0, "height": 0, "center": (0, 0), "valid": 0
            })
        
        # 充电桩（sub_type=2）
        self.chargers = []
        chargers = [o for o in organs if o.get("sub_type") == 2]
        for i in range(self.charger_count):
            if i < len(chargers):
                ch = chargers[i]
                self.chargers.append({
                    "pos": (ch["pos"]["x"], ch["pos"]["z"]),
                    "valid": 1
                })
            else:
                self.chargers.append({"pos": (0, 0), "valid": 0})
        
        # 驿站（sub_type=3）  
        self.stations = []
        stations = [o for o in organs if o.get("sub_type") == 3]
        for i in range(self.station_count):
            if i < len(stations):
                st = stations[i]
                st_id = st.get("config_id")
                has_match = any(pkg == st_id for pkg in self.packages)
                self.stations.append({
                    "config_id":st_id,
                    "pos": (st["pos"]["x"], st["pos"]["z"]),
                    "has_matching_package": 1 if has_match else 0,
                    "valid": 1
                })
            else:
                self.stations.append({
                    "pos": (0, 0), "has_matching_package": 0, "valid": 0})

        self.legal_act = obs.get("legal_action", [1] * 8)

        # 奖励函数相关
        self.last_nearest_npc_dist = self.nearest_npc_dist
        self.nearest_npc_dist,self.nearest_npc_pos=self._get_nearest_npc()
        self.last_warehouse_dist = self.warehouse_dist
        self.warehouse_dist = math.sqrt((self.warehouses[0]["pos"][0]-self.cur_pos[0]) ** 2+(self.warehouses[0]["pos"][1]-self.cur_pos[1])**2) #曼哈顿距离
        self.last_nearest_charger_dist = self.nearest_charger_dist
        self.nearest_charger_dist,self.nearest_charger_pos = self._get_nearest_charger()
        self.last_nearest_station_dist = self.nearest_station_dist
        self.nearest_station_dist,self.nearest_station_pos = self._get_nearest_station()
        self.pre_five_pos=self.last_five_pos.popleft()
        self.last_five_pos.append(self.cur_pos)
        self.pre_five_delivered = self.last_five_delivered.popleft()
        self.last_five_delivered.append(max(0, self.delivered - self.last_delivered))

    def feature_process(self, env_obs, last_action):
        """

        核心特征提取方法，返回 107 维特征向量
        """
        self._parse_obs(env_obs)

        #   hero : 9 dim
        battery_ratio = norm(self.battery, self.battery_max)
        packages_num=0
        for i in self.packages:
            if i!= 0:
                packages_num+=1
        package_count_norm = norm(packages_num, 3)
        cur_pos_norm = norm(np.array(self.cur_pos, dtype=float), 128, -128)
        step_norm = min(self.step_no / 1000.0, 1.0)
        deliver_norm = norm(self.delivered,25)
        hero_feat = np.array(
            [
                battery_ratio,
                package_count_norm,
                cur_pos_norm[0],
                cur_pos_norm[1],
                step_norm,
                deliver_norm
            ]
        )
        hero_feat = np.concatenate([hero_feat,np.array(self.packages)])

        # npc : 7 dim * 4
        npc_feat = np.array([])
        for npc in self.npcs:
            if npc["valid"]:
                (x,z)=(npc["pos"][0],npc["pos"][1])
                npc_feat=np.concatenate([npc_feat,_get_pos_feature((x,z),self.cur_pos)[:5]])
                npc_feat=np.concatenate([npc_feat,np.array([npc["velocity"][0]])])
                npc_feat=np.concatenate([npc_feat,np.array([npc["velocity"][1]])])
            else:
                npc_feat=np.concatenate([npc_feat,np.array([0.0]*7)])
        # station : 6 dim * 10
        station_feat = np.array([])
        for station in self.stations:
            if station["valid"]:
                (x,z)=(station["pos"][0],station["pos"][1])
                station_feat=np.concatenate([station_feat,_get_pos_feature((x,z),self.cur_pos)[:5]])
                station_feat=np.concatenate([station_feat,np.array([float(station["has_matching_package"])])])
            else:
                station_feat=np.concatenate([station_feat,np.array([0.0]*6)])

        # warehouse
        warehouse_feat =  np.array([])
        #charger : 5 dim * 2
        charger_feat = np.array([])
        for charger in self.chargers: 
            if charger["valid"]:
                (x,z) = (charger["pos"][0],charger["pos"][1])
                charger_feat=np.concatenate([charger_feat,_get_pos_feature((x,z),self.cur_pos)[:5]])
            else:
                charger_feat=np.concatenate([charger_feat,np.array([0.0]*5)])
            
        map_feat=np.array(self.map_info).flatten()
        # dim 107 + 21 * 21
        feature = np.concatenate(
            [
                hero_feat,
                npc_feat,
                station_feat,
                charger_feat,
                map_feat,
            ]
        )

        # 如果hero绝对位置没有改变，屏蔽last_action
        legal_action = self._get_legal_action()
        legal_action = self.is_bump()
        if (self.prev_hero_pos is not None and 
            self.prev_hero_pos == self.cur_pos and 
            last_action is not None and 
            0 <= last_action < len(legal_action)):
            self.illegal_action.append(last_action)
            for i in self.illegal_action:
                legal_action[i]=0
            # 确保至少有一个合法动作
            if sum(legal_action) == 0:
                legal_action = [1] * 8
        #print(f"last action = {last_action}")
        if(self.prev_hero_pos!=self.cur_pos) :self.illegal_action=[]

        reward = self._reward_process()

        return feature, legal_action, reward

    def _get_legal_action(self):
        """Get legal action mask.

        获取合法动作掩码。
        """
        if hasattr(self, "legal_act") and self.legal_act:
            legal_action = [int(x) for x in self.legal_act[:8]]
        else:
            legal_action = [1] * 8

        if sum(legal_action) == 0:
            return [1] * 8

        return legal_action

    def _reward_process(self):
        """
        奖励函数。
        """
        reward = 0.0
        battery_ratio = norm(self.battery, self.battery_max)
        packages_num=0
        last_packages_num=0
        for i in self.packages:
            if i!= 0:
                packages_num+=1
        for i in self.last_packages:
            if i!= 0:
                last_packages_num+=1
        
        #  投递奖励
        newly_delivered = max(0, self.delivered - self.last_delivered)
        if newly_delivered > 0:
            reward += 10.0 * newly_delivered
        
        # 充电奖励
        newly_charged = max(0, self.battery - self.last_battery)
        if newly_charged > 0:
            reward += 10 * newly_charged / self.battery_max 

        # 补货奖励
        newly_packets = max(0, packages_num - last_packages_num)
        if newly_packets > 0:
            reward+= 5 * newly_packets

        # 按照电量和包裹数量分类，不同阶段步长奖励不同
        reward += self.multi_reward(battery_ratio=battery_ratio,packages_num=packages_num)

        # npc奖励：一定距离触发
        reward+=npc_reward(self.nearest_npc_dist)

        # 撞墙奖励
        reward += len(self.illegal_action) * (-1)

        # 徘徊奖励
        five_delivered = False
        for i in self.last_five_delivered:
            if i==1: five_delivered=True
        if (abs(self.cur_pos[0]-self.pre_five_pos[0])+abs(self.cur_pos[1]-self.pre_five_pos[1])<3) and (five_delivered==False) and (self.pre_five_pos!=(-1,-1)):
            reward += -0.3
        return [reward]

    def _get_nearest_npc(self):
        min_dist=250.0
        nearest_npc_pos = (0,0)
        for npc in self.npcs:
            if npc["valid"]:
                (x,z)=(npc["pos"][0],npc["pos"][1])
                relative_pos = (npc["pos"][0] - self.cur_pos[0], npc["pos"][1] - self.cur_pos[1])
                dist = math.sqrt(relative_pos[0] ** 2 + relative_pos[1] ** 2)
                if dist<min_dist:
                    min_dist=dist
                    nearest_npc_pos=(x,z)
        return min_dist,nearest_npc_pos

    def _get_nearest_charger(self):
        min_dist=250.0
        nearest_charger_pos = (0,0)
        for charger in self.chargers:
            if charger["valid"]:
                (x,z)=(charger["pos"][0],charger["pos"][1])
                relative_pos = (charger["pos"][0] - self.cur_pos[0], charger["pos"][1] - self.cur_pos[1])
                dist = math.sqrt(relative_pos[0] ** 2 + relative_pos[1] ** 2)
                if dist<min_dist:
                    min_dist=dist
                    nearest_charger_pos=(x,z)

        dist = abs(nearest_charger_pos[0]-self.cur_pos[0]) + abs(nearest_charger_pos[1] - self.cur_pos[1])
        return min_dist,nearest_charger_pos

    def _get_nearest_station(self):
        min_dist=250.0
        nearest_charger_pos = (0,0)
        for station in self.stations:
            if station["valid"] and station["has_matching_package"]==1 :
                (x,z)=(station["pos"][0],station["pos"][1])
                relative_pos = (station["pos"][0] - self.cur_pos[0], station["pos"][1] - self.cur_pos[1])
                dist = math.sqrt(relative_pos[0] ** 2 + relative_pos[1] ** 2)
                if dist<min_dist:
                    min_dist=dist
                    nearest_station_pos=(x,z)
        return min_dist,nearest_station_pos


    def multi_reward(self,battery_ratio,packages_num):
        if 0.2<battery_ratio <=1 and packages_num ==3: #送货
            if self.last_nearest_station_dist-self.nearest_station_dist >=0: return 1
            else: return -1
        if 0.2<battery_ratio <=1 and packages_num ==2: #送货
            if self.last_nearest_station_dist-self.nearest_station_dist>=0: return 0.5
            else: return -0.5
        if 0.2<battery_ratio <=1 and packages_num ==1: #补货或者送货
            if self.warehouse_dist>self.nearest_station_dist: 
                if self.last_nearest_station_dist-self.nearest_station_dist>=0: return 0.3
                else: return -0.3
            else : 
                if self.last_warehouse_dist - self.warehouse_dist>=0: return 0.3
                else: return -0.3
        if 0.2<battery_ratio <=1 and packages_num ==0: #补货
            if self.last_warehouse_dist - self.warehouse_dist>=0: return 1
            else: return -1
        if battery_ratio <=0.2: #去最近的充电站或者驿站
            if self.nearest_charger_dist >= self.warehouse_dist:
                if self.last_warehouse_dist - self.warehouse_dist>=0: return 1
                else: return -1
            else: 
                if self.last_nearest_charger_dist - self.nearest_charger_dist>=0:
                    return 1
                else: return -1

    def is_bump(self):
        legal_action = [1,1,1,1,1,1,1,1]
        if self.map_info[10][9] == 0: legal_action[2]=0
        if self.map_info[9][9] == 0: legal_action[3]=0
        if self.map_info[9][10] == 0: legal_action[4]=0
        if self.map_info[11][10] == 0: legal_action[0]=0
        if self.map_info[11][9] == 0: legal_action[1]=0
        if self.map_info[9][11] == 0: legal_action[5]=0
        if self.map_info[10][11] == 0: legal_action[6]=0
        if self.map_info[11][11] == 0: legal_action[7]=0
        if self.cur_pos[0]+1 > 128: 
            legal_action[1]=0
            legal_action[0]=0
        if self.cur_pos[1]+1 > 128:
            legal_action[5]=0
            legal_action[6]=0
        if self.cur_pos[0]+1 > 128 and self.cur_pos[1]+1 > 128:
            legal_action[7]=0
        
        return legal_action



def npc_reward(x):
    """
    f(10)=0,f(0)=-3，从10到0的过程中，函数值变小的速度越来越快
    """
    if 0 <= x <= 10:
        return -3/10 * (x - 10)**2
    else:
        return 0

