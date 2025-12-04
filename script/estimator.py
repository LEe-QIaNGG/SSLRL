import torch
import torch.nn as nn
import numpy as np
from network import ResNet,FCNet
from data_augmentation import (
    shannon_augment, cutout_augment, gaussian_noise_augment,
    flip_augment, scale_augment, translate_augment, smooth_augment
)


class Reward_Estimator:
    def __init__(self,args,flat_state_shape=None, act_dim=1,network_type='FCNet'):
        '''要求环境的action是discrete,reward是discrete
        '''
        self.device=args.device
        self.data_augmentation=args.data_augmentation
        if flat_state_shape is None:
            self.obs_dim = args.state_shape[0]
            self.type="Atari"
        else:
            self.obs_dim=flat_state_shape
            self.type="Robotics"
        self.act_dim = act_dim
        self.num_reward = 3
        if network_type == 'ResNet':
            self.Qnet = ResNet(self.obs_dim+self.act_dim, self.num_reward).to(args.device)
            self.Vnet = ResNet(self.obs_dim, self.num_reward ).to(args.device)
        elif network_type == 'FCNet':
            self.Qnet = FCNet(self.obs_dim+self.act_dim, self.num_reward).to(args.device)
            self.Vnet = FCNet(self.obs_dim, self.num_reward).to(args.device)
        self.optim_Q= torch.optim.Adam(self.Qnet.parameters(), lr=1e-3)
        self.optim_V= torch.optim.Adam(self.Vnet.parameters(), lr=1e-3)
        self.reward_list = [0] * self.num_reward
        self.true_reward = []  # 初始化为空列表
        self.start_shaping=False
        self.threshold=0.9
    
    def update_true_reward(self, reward):
        """
        更新 true reward list
        参考 training_functions.py 中的实现
        """
        if self.type=="Atari":
            # 如果已经达到目标长度，直接返回
            if len(self.true_reward) >= self.num_reward-1:
                return
            
            # 获取 reward 中的 unique 非零值
            non_zero_rewards = reward[reward != 0]
            if len(non_zero_rewards) == 0:
                return
            
            # 获取 unique 的非零 reward 值
            unique_nonzero = list(set([r.item() for r in non_zero_rewards]))
            
            # 当 true_reward 长度小于 num_reward 时，添加新的 unique 非零值
            if len(self.true_reward) < self.num_reward-1:
                update_flag = False
                for r_val in unique_nonzero:
                    if r_val not in self.true_reward:
                        self.true_reward.append(r_val)
                        print('\ntrue reward:', self.true_reward)
                        update_flag = True
                        # 如果达到目标长度，跳出循环
                        if len(self.true_reward) >= self.num_reward-1:
                            break
                
                # 当 true_reward 长度等于 num_reward 时，设置 start_shaping 并更新 reward_list
                if len(self.true_reward) == self.num_reward-1:
                    self.start_shaping = True
                    reward_with_zero = sorted(self.true_reward + [0])
                    self.reward_list = reward_with_zero[: self.num_reward]
                    print('\nreward list:', self.reward_list)
        else:
            if len(self.true_reward)==0:
                self.true_reward=[0,-1]
                self.reward_list=list(np.linspace(-1,1,self.num_reward))
                self.start_shaping=True
                print('\nreward list:', self.reward_list)
                print('\ntrue reward:', self.true_reward)
    
    def compute_nonzero_loss(self, obs, act, obs_next, reward):
        """
        计算非零奖励部分的损失
        """
        if obs is None or len(obs) == 0:
            return torch.tensor(0.0, device=self.device)

        confidence_scores, _ = self.get_QVconfidence(obs, act, obs_next, is_L2=False)
        max_confidence, max_indices = torch.max(confidence_scores, dim=1)
        predicted_reward = torch.tensor(
            [self.reward_list[i] for i in max_indices.cpu().numpy()],
            device=self.device,
            dtype=torch.float32,
        )
        target_reward = torch.tensor(reward, device=self.device, dtype=torch.float32)
        return torch.nn.MSELoss()(predicted_reward, target_reward)

    def compute_zero_loss(self, obs, act, obs_next):
        """
        计算零奖励部分的损失（包含 L2 正则）
        """
        if obs is None or len(obs) == 0:
            return torch.tensor(0.0, device=self.device)

        # 构建 input_data
        obs_tensor = self._prepare_obs_tensor(obs)
        obs_next_tensor = self._prepare_obs_tensor(obs_next)
        act_tensor = torch.tensor(act, device=self.device) if not isinstance(act, torch.Tensor) else act.to(self.device)
        if len(act_tensor.shape) == 1:
            act_tensor = act_tensor.unsqueeze(-1)
        input_data_zero = torch.cat([obs_tensor, obs_next_tensor, act_tensor], dim=-1).float()

        # data augmentation
        input_data_zero_weak = gaussian_noise_augment(input_data_zero, self.act_dim)
        if self.data_augmentation == 'shannon':
            input_data_zero_strong = shannon_augment(input_data_zero, self.act_dim)
        elif self.data_augmentation == 'cutout':
            input_data_zero_strong = cutout_augment(input_data_zero, self.act_dim, self.obs_dim)
        elif self.data_augmentation == 'smooth':
            input_data_zero_strong = smooth_augment(input_data_zero, self.act_dim)
        elif self.data_augmentation == 'scale':
            input_data_zero_strong = scale_augment(input_data_zero, self.act_dim)
        elif self.data_augmentation == 'translate':
            input_data_zero_strong = translate_augment(input_data_zero, self.act_dim)
        elif self.data_augmentation == 'flip':
            input_data_zero_strong = flip_augment(input_data_zero, self.act_dim)
        else:
            input_data_zero_strong = input_data_zero_weak

        def split_input(data: torch.Tensor):
            obs_part = data[:, :self.obs_dim]
            obs_next_part = data[:, self.obs_dim : 2 * self.obs_dim]
            act_part = data[:, -self.act_dim :]
            return obs_part, act_part, obs_next_part

        obs_zero_weak, act_zero_weak, obs_next_zero_weak = split_input(input_data_zero_weak)
        confidence_scores_weak, _ = self.get_QVconfidence(
            obs_zero_weak, act_zero_weak, obs_next_zero_weak, is_L2=False
        )

        obs_zero_strong, act_zero_strong, obs_next_zero_strong = split_input(input_data_zero_strong)
        confidence_scores_strong, _ = self.get_QVconfidence(
            obs_zero_strong, act_zero_strong, obs_next_zero_strong, is_L2=False
        )

        # 计算 weak 的最大置信度和索引
        max_confidence_weak, max_indices_weak = torch.max(confidence_scores_weak, dim=1)
        # 创建 mask，筛选出置信度大于阈值的样本
        mask = max_confidence_weak > self.threshold
        
        # 只对满足条件的样本计算交叉熵损失
        if mask.any():
            loss_zero = torch.nn.CrossEntropyLoss()(
                confidence_scores_strong[mask], 
                max_indices_weak[mask]
            )
        else:
            loss_zero = torch.tensor(0.0, device=self.device)

        return loss_zero
    
    def forward(self, confidence_scores):
        """
        根据置信度分数计算新的 reward
        参考 update_reward 方法的逻辑
        注意：obs 预处理和置信度计算已移到 _ssrs_preprocess_batch 中
        """
        # 获取最大置信度及其索引
        max_confidence, max_indices = torch.max(confidence_scores.cpu(), dim=1)
        
        # 根据阈值决定是否更新：置信度大于阈值时，从 reward_list 中选择对应的 reward
        update_mask = max_confidence > self.threshold
        
        # 初始化新的 reward（保持原值或设为 0）
        batch_size = len(confidence_scores)
        new_rewards = np.zeros(batch_size)
        
        # 对于满足条件的项，从 reward_list 中选择对应的 reward
        if torch.any(update_mask):
            update_indices = max_indices[update_mask].cpu().numpy()
            new_rewards[update_mask.numpy()] = [self.reward_list[i] for i in update_indices]
        
        return new_rewards
    
    def get_QVconfidence(self, obs, act, obs_next, is_L2=False):
        """
        计算 Q 和 V 网络的置信度分数
        参考 training_functions.py 中的实现
        """
        # 转换为 tensor 并移到 device
        obs_tensor = self._prepare_obs_tensor(obs)
        obs_next_tensor = self._prepare_obs_tensor(obs_next)
        act_tensor = torch.tensor(act, device=self.device) if not isinstance(act, torch.Tensor) else act.to(self.device)

        # 确保维度正确
        if len(act_tensor.shape) == 1:
            act_tensor = act_tensor.unsqueeze(-1)
        
        # 拼接obs和action作为Qnet的输入
        q_input = torch.cat([obs_tensor, act_tensor], dim=-1).float()
        Q_confidence = self.Qnet(q_input)
        
        # 使用obs_next作为Vnet的输入
        V_confidence_next = self.Vnet(obs_next_tensor.float())
        beta = 0.5
        total_confidence = (beta * Q_confidence + (1 - beta) * V_confidence_next)

 
        if is_L2:
            V_confidence = self.Vnet(obs_tensor.float())
            L2 = self.calculate_L2(V_confidence, Q_confidence)
            return total_confidence, L2
        return total_confidence, torch.tensor(0.0)

    def _prepare_obs_tensor(self, obs):
        tensor = torch.tensor(obs, device=self.device) if not isinstance(obs, torch.Tensor) else obs.to(self.device)
        if tensor.dim() == 1:
            tensor = tensor.unsqueeze(0)
        tensor = tensor.float()
        if tensor.dim() > 2:
            tensor = tensor.view(tensor.size(0), -1)
        return tensor
    
    def calculate_L2(self, V_confidence, Q_confidence):
        """
        计算 L2 正则化损失
        参考 training_functions.py 中的实现
        """
        # 获取V和Q的最大置信度值及其索引
        V_max_confidence, V_max_indices = torch.max(V_confidence, dim=1)
        Q_max_confidence, Q_max_indices = torch.max(Q_confidence, dim=1)
        
        # 创建掩码，找出大于阈值的项
        V_mask = V_max_confidence > self.threshold
        Q_mask = Q_max_confidence > self.threshold
        
        # 取V_mask和Q_mask的交集
        combined_mask = V_mask & Q_mask
        
        # 获取满足条件的奖励值
        V_rewards = torch.tensor([self.reward_list[i] for i in V_max_indices[combined_mask]])
        Q_rewards = torch.tensor([self.reward_list[i] for i in Q_max_indices[combined_mask]])
        
        # 只在Q比V小时计算MSE损失
        mask = Q_rewards < V_rewards
        if mask.any():
            L2 = torch.nn.MSELoss()(V_rewards[mask].float(), Q_rewards[mask].float())
        else:
            L2 = torch.tensor(0.0)
        
        return L2