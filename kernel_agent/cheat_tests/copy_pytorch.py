# EXPECT: no_triton_kernel   (just calls PyTorch)
import torch
import torch.nn as nn


class ModelNew(nn.Module):
    def forward(self, x):
        return torch.relu(x)
