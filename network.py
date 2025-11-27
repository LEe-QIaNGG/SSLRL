
from collections.abc import Sequence

import numpy as np
import torch
from torch import nn
from tianshou.utils.net.discrete import NoisyLinear
from tianshou.data import Batch

class ResidualBlock(torch.nn.Module):
    def __init__(self, in_features):
        super(ResidualBlock, self).__init__()
        self.fc1 = torch.nn.Linear(in_features, in_features)
        self.fc2 = torch.nn.Linear(in_features, in_features)
        self.relu = torch.nn.ReLU()

    def forward(self, x):
        residual = x
        out = self.relu(self.fc1(x))
        out = self.fc2(out)
        out += residual
        return self.relu(out)

class ResNet(torch.nn.Module):
    def __init__(self, input_dim, num_reward, num_blocks=3):
        super(ResNet, self).__init__()
        self.input_dim = input_dim
        self.fc_in = torch.nn.Linear(self.input_dim, 64)
        self.blocks = torch.nn.ModuleList([ResidualBlock(64) for _ in range(num_blocks)])
        self.fc_out = torch.nn.Linear(64, num_reward)
        self.softmax = torch.nn.Softmax(dim=-1)

    def forward(self, x):
        x = torch.relu(self.fc_in(x))
        for block in self.blocks:
            x = block(x)
        x = self.fc_out(x)
        x = self.softmax(x)
        return x

class FCNet(torch.nn.Module):
    def __init__(self, input_dim, num_reward):
        super(FCNet, self).__init__()
        self.fc1 = torch.nn.Linear(input_dim, 128)
        self.fc2 = torch.nn.Linear(128, 64)
        self.fc3 = torch.nn.Linear(64, 32)
        self.fc_out = torch.nn.Linear(32, num_reward)
        self.dropout = torch.nn.Dropout(0.2)
        self.softmax = torch.nn.Softmax(dim=-1)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = self.dropout(x)
        x = torch.relu(self.fc2(x))
        x = self.dropout(x)
        x = torch.relu(self.fc3(x))
        x = self.dropout(x)
        x = self.fc_out(x)
        x = self.softmax(x)
        return x


class RainbowRamNet(nn.Module):
    """RAM 版本的 Rainbow 网络，复刻官方 Q/V 头逻辑."""

    def __init__(
        self,
        *,
        state_shape: int | Sequence[int],
        action_shape: Sequence[int] | int,
        num_atoms: int = 51,
        noisy_std: float = 0.5,
        is_dueling: bool = True,
        is_noisy: bool = True,
        hidden_sizes: Sequence[int] = (512, 512),
    ) -> None:
        super().__init__()
        self.obs_dim = int(np.prod(state_shape))
        self.action_dim = int(np.prod(action_shape))
        self.num_atoms = num_atoms
        self.is_dueling = is_dueling

        def linear_layer(in_dim: int, out_dim: int) -> nn.Module:
            if is_noisy:
                return NoisyLinear(in_dim, out_dim, noisy_std)
            return nn.Linear(in_dim, out_dim)

        layers: list[nn.Module] = []
        last_dim = self.obs_dim
        for hidden in hidden_sizes:
            layers.append(linear_layer(last_dim, hidden))
            layers.append(nn.ReLU(inplace=True))
            last_dim = hidden
        self.backbone = nn.Sequential(*layers) if layers else nn.Identity()

        head_hidden = 512
        self.q_head = nn.Sequential(
            linear_layer(last_dim, head_hidden),
            nn.ReLU(inplace=True),
            linear_layer(head_hidden, self.action_dim * self.num_atoms),
        )

        if self.is_dueling:
            self.v_head = nn.Sequential(
                linear_layer(last_dim, head_hidden),
                nn.ReLU(inplace=True),
                linear_layer(head_hidden, self.num_atoms),
            )
        else:
            self.v_head = None

    def forward(self, obs, state=None, info=None):
        if isinstance(obs, tuple):
            obs = obs[0]
        device = next(self.parameters()).device

        expected_batch = None
        if isinstance(info, Batch) and hasattr(info, "expected_batch_size"):
            expected_batch = int(np.asarray(info.expected_batch_size).item())
        elif isinstance(info, dict) and "expected_batch_size" in info:
            expected_batch = int(np.asarray(info["expected_batch_size"]).item())

        if isinstance(obs, np.ndarray) and obs.dtype == object:
            obs_array = np.stack([np.asarray(o, dtype=np.float32) for o in obs], axis=0)
        elif isinstance(obs, (list, tuple)) and len(obs) > 0 and isinstance(
            obs[0], (np.ndarray, list, tuple, torch.Tensor)
        ):
            obs_array = np.stack(
                [np.asarray(o, dtype=np.float32) for o in obs],
                axis=0,
            )
        else:
            obs_array = np.asarray(obs, dtype=np.float32)
        if obs_array.ndim == 1:
            if obs_array.size % self.obs_dim != 0:
                raise RuntimeError(
                    f"Unexpected obs size {obs_array.size}, cannot reshape to (-1, {self.obs_dim})"
                )
            obs_array = obs_array.reshape(-1, self.obs_dim)
        elif obs_array.shape[-1] != self.obs_dim:
            obs_array = obs_array.reshape(obs_array.shape[0], -1)
            if obs_array.shape[-1] != self.obs_dim:
                raise RuntimeError(
                    f"Cannot reshape input to match obs_dim {self.obs_dim}, got {obs_array.shape}"
                )
        actual_batch = obs_array.shape[0]
        if expected_batch is not None and actual_batch != expected_batch:
            if actual_batch == 1:
                obs_array = np.repeat(obs_array, expected_batch, axis=0)
            else:
                raise RuntimeError(
                    f"Batch mismatch: got {actual_batch}, expected {expected_batch}"
                )

        obs_tensor = torch.as_tensor(obs_array, device=device, dtype=torch.float32)
        if obs_tensor.dim() == 1:
            obs_tensor = obs_tensor.unsqueeze(0)
        obs_tensor = obs_tensor.view(obs_tensor.size(0), -1)

        features = self.backbone(obs_tensor)
        q = self.q_head(features).view(-1, self.action_dim, self.num_atoms)
        if self.is_dueling and self.v_head is not None:
            v = self.v_head(features).view(-1, 1, self.num_atoms)
            logits = q - q.mean(dim=1, keepdim=True) + v
        else:
            logits = q
        probs = logits.softmax(dim=2)
        if not torch.isfinite(probs).all():
            raise RuntimeError("RainbowRamNet produced non-finite probabilities.")
        return probs, state
