import torch
import torch.nn as nn
import numpy as np
from network import ResNet,FCNet
from data_augmentation import (
    shannon_augment, cutout_augment, gaussian_noise_augment,
    flip_augment, scale_augment, translate_augment, smooth_augment
)
class ConvFeatureNet(nn.Module):
    """简化版 Atari 卷积特征提取网络，输出扁平特征."""

    def __init__(self, state_shape: tuple[int, int, int]):
        super().__init__()
        c, h, w = state_shape
        self.encoder = nn.Sequential(
            nn.Conv2d(c, 32, kernel_size=8, stride=4),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(inplace=True),
        )
        with torch.no_grad():
            dummy = torch.zeros(1, c, h, w)
            out = self.encoder(dummy)
            self.output_dim = int(np.prod(out.shape[1:]))

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        if obs.dim() == 3:
            obs = obs.unsqueeze(0)
        obs = obs.float() / 255.0
        feats = self.encoder(obs)
        return feats.view(feats.size(0), -1)


class Reward_Estimator:
    def __init__(self,args,flat_state_shape=None, act_dim=1,network_type='FCNet'):
        '''要求环境的action是discrete,reward是discrete
        '''
        self.device=args.device
        self.data_augmentation=args.data_augmentation
        self.feature_net: nn.Module | None = None
        self.state_shape: tuple[int, int, int] | None = None
        self.type = "Atari" if flat_state_shape is None else "Robotics"

        if flat_state_shape is not None:
            self.obs_dim = flat_state_shape
        else:
            state_shape = args.state_shape
            if isinstance(state_shape, tuple) and len(state_shape) == 3:
                self.feature_net = ConvFeatureNet(state_shape).to(self.device)
                self.state_shape = tuple(int(dim) for dim in state_shape)
                self.obs_dim = self.feature_net.output_dim
            else:
                # 默认视作已扁平化的向量
                self.obs_dim = int(np.prod(state_shape)) if isinstance(state_shape, tuple) else int(state_shape)

        self.act_dim = act_dim
        self.num_reward = 9
        if network_type == 'ResNet':
            self.Qnet = ResNet(self.obs_dim+self.act_dim, self.num_reward).to(args.device)
            self.Vnet = ResNet(self.obs_dim, self.num_reward ).to(args.device)
        elif network_type == 'FCNet':
            self.Qnet = FCNet(self.obs_dim+self.act_dim, self.num_reward).to(args.device)
            self.Vnet = FCNet(self.obs_dim, self.num_reward).to(args.device)
        q_params = list(self.Qnet.parameters())
        if self.feature_net is not None:
            q_params += list(self.feature_net.parameters())
        self.optim_Q= torch.optim.Adam(q_params, lr=1e-3)
        self.optim_V= torch.optim.Adam(self.Vnet.parameters(), lr=1e-3)
        self.reward_list = [0] * self.num_reward
        self.true_reward=[0]
        self.threshold=0.85
    
    def update_true_reward(self, reward):
        """
        更新 true reward list
        参考 training_functions.py 中的实现
        """
        if self.type=="Atari":
            non_zero_rewards = reward[reward != 0]
            if len(non_zero_rewards) == 0 or len(self.true_reward) >= self.num_reward:
                return
            update_flag=False
            for r in non_zero_rewards:
                if r.item() not in self.true_reward:
                    self.true_reward.append(r.item())
                    update_flag=True
            
            if update_flag:
                if len(self.true_reward) > 0:
                    x = np.arange(len(self.true_reward))
                    y = np.array(self.true_reward)
                    f = np.interp(np.linspace(0, len(self.true_reward) - 1, self.num_reward), x, y)
                    self.true_reward = sorted(self.true_reward)
                    f = np.sort(f)
                    self.reward_list = f.tolist()
                print('\nreward list:', self.reward_list)
                print('\ntrue reward:', self.true_reward)
        else:
            if len(self.true_reward)==1:
                self.true_reward=[0,-1]
                self.reward_list=list(np.linspace(-1,1,self.num_reward))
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
            [self.reward_list[i] if conf > self.threshold else 0 for i, conf in zip(max_indices, max_confidence)],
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

        # 计算交叉熵损失
        loss_zero = torch.nn.CrossEntropyLoss()(confidence_scores_strong, confidence_scores_weak.argmax(dim=1))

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
        if self.feature_net is not None:
            tensor = tensor.float()
            if tensor.dim() == 2 and self.state_shape is not None:
                c, h, w = self.state_shape
                expected = c * h * w
                actual = tensor.shape[1]
                if actual != expected:
                    # 尝试根据实际长度推断方形尺寸
                    inferred_hw = int(np.sqrt(actual / c))
                    if inferred_hw * inferred_hw * c == actual:
                        tensor = tensor.view(tensor.size(0), c, inferred_hw, inferred_hw)
                    else:
                        # 回退到直接视作平铺向量
                        return tensor
                else:
                    tensor = tensor.view(tensor.size(0), c, h, w)
            elif tensor.dim() == 3 and self.state_shape is not None:
                # 缺少 batch 维，直接补齐
                tensor = tensor.unsqueeze(0)
                tensor = tensor.view(tensor.size(0), *self.state_shape)
            elif tensor.dim() > 4:
                tensor = tensor.view(tensor.size(0), *self.state_shape)
            return self.feature_net(tensor)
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