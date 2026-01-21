import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from utils import compute_normal


class DeformBlock(nn.Module):
    def __init__(self, nc=128, K=5, n_scale=3):
        super(DeformBlock, self).__init__()

        # MLP layers
        self.fc1 = nn.Linear(6, nc)
        self.fc2 = nn.Linear(nc * 2, nc * 4)
        self.fc3 = nn.Linear(nc * 4, nc * 2)
        self.fc4 = nn.Linear(nc * 2, 3)

        # Local convolution
        self.localconv = nn.Conv3d(n_scale, nc, (K, K, K))
        self.localfc = nn.Linear(nc, nc)
        
        self.nc = nc
        self.K = K
        self.Q = n_scale  # alias for n_scale

        # Precompute local offset grid (in voxel units)
        grid = np.linspace(-K // 2, K // 2, K)
        grid_3d = np.stack(np.meshgrid(grid, grid, grid), axis=0).transpose(2, 1, 3, 0)
        self.x_shift = torch.Tensor(grid_3d.copy()).view(-1, 3)  # [K^3, 3]

        # Buffers (will be moved to device on first use)
        self.register_buffer('cubes_template', torch.zeros(1, self.Q, self.K, self.K, self.K))
        self.Vq = None
        self.D_orig = self.H_orig = self.W_orig = None

    def _prepare_volume_pyramid(self, volume):
        """Build multi-scale volume pyramid and cache spatial dims."""
        if self.Vq is not None:
            # Optional: add shape check to avoid recomputation
            return
        
        # Store original volume shape
        _, _, D, H, W = volume.shape
        self.D_orig, self.H_orig, self.W_orig = D, H, W

        # Build pyramid
        self.Vq = [volume]
        for q in range(1, self.Q):
            self.Vq.append(F.avg_pool3d(self.Vq[-1], 2))

        # Move x_shift to device
        self.x_shift = self.x_shift.to(volume.device)

    def trilinear_sample(self, volume, coords):
        """
        volume: [1, 1, D, H, W]
        coords: [1, N, 3] in voxel coordinates (float)
        returns: [1, 1, N]
        """
        B, C, D, H, W = volume.shape
        N = coords.shape[1]

        z = coords[..., 0].clamp(0, D - 1)
        y = coords[..., 1].clamp(0, H - 1)
        x = coords[..., 2].clamp(0, W - 1)

        x0 = x.floor().long()
        x1 = (x0 + 1).clamp(max=W - 1)
        y0 = y.floor().long()
        y1 = (y0 + 1).clamp(max=H - 1)
        z0 = z.floor().long()
        z1 = (z0 + 1).clamp(max=D - 1)

        wx = x - x0.float()
        wy = y - y0.float()
        wz = z - z0.float()

        vol = volume[0, 0]  # [D, H, W]

        c000 = vol[z0, y0, x0]
        c001 = vol[z0, y0, x1]
        c010 = vol[z0, y1, x0]
        c011 = vol[z0, y1, x1]
        c100 = vol[z1, y0, x0]
        c101 = vol[z1, y0, x1]
        c110 = vol[z1, y1, x0]
        c111 = vol[z1, y1, x1]

        c00 = c000 * (1 - wx) + c001 * wx
        c01 = c010 * (1 - wx) + c011 * wx
        c10 = c100 * (1 - wx) + c101 * wx
        c11 = c110 * (1 - wx) + c111 * wx

        c0 = c00 * (1 - wy) + c01 * wy
        c1 = c10 * (1 - wy) + c11 * wy

        c = c0 * (1 - wz) + c1 * wz  # [N]
        return c.view(1, 1, N)

    def cube_sampling(self, v):
        """
        v: [1, N, 3], normalized coordinates in [-1, 1]
        Returns: [N, Q, K, K, K]
        """
        self._prepare_volume_pyramid(self._cached_volume)

        B, N, _ = v.shape
        # Convert normalized coords [-1,1] → voxel coords [0, S-1]
        x_vox = torch.stack([
            (v[..., 0] + 1) * (self.W_orig - 1) / 2,
            (v[..., 1] + 1) * (self.H_orig - 1) / 2,
            (v[..., 2] + 1) * (self.D_orig - 1) / 2
        ], dim=-1)  # [1, N, 3]

        cubes = self.cubes_template.repeat(N, 1, 1, 1, 1)  # [N, Q, K, K, K]

        for q in range(self.Q):
            scale = 2 ** q
            # Add scaled local offsets
            xq_vox = x_vox.unsqueeze(-2) + self.x_shift * scale  # [1, N, K^3, 3]
            xq_flat = xq_vox.view(1, -1, 3)  # [1, N*K^3, 3]

            # Sample
            vq = self.trilinear_sample(self.Vq[q], xq_flat)  # [1, 1, N*K^3]
            cubes[:, q] = vq.view(N, self.K, self.K, self.K)

        return cubes

    def forward(self, v, f, volume):
        # Cache volume for cube_sampling
        self._cached_volume = volume

        coord = v.clone()
        normal = compute_normal(v, f)  # [1, N, 3]

        # Point feature
        x = torch.cat([v, normal], dim=2)  # [1, N, 6]
        x = F.leaky_relu(self.fc1(x), 0.15)

        # Local feature via differentiable cube sampling
        cubes = self.cube_sampling(v)  # [N, Q, K, K, K]
        
        # ✅ 正确输入 Conv3d: [N, Q, K, K, K] → [N, nc, 1, 1, 1]
        x_local = self.localconv(cubes)
        x_local = x_local.squeeze(-1).squeeze(-1).squeeze(-1)  # [N, nc]
        x_local = self.localfc(x_local).unsqueeze(0)  # [1, N, nc]

        # Fusion
        x = torch.cat([x, x_local], dim=2)  # [1, N, nc + nc]
        x = F.leaky_relu(self.fc2(x), 0.15)
        x = F.leaky_relu(self.fc3(x), 0.15)
        dx = torch.tanh(self.fc4(x)) * 0.1

        return coord + dx

"""
PialNN with 3 deformation blocks + 1 Laplacian smoothing layer
"""

class PialNN(nn.Module):
    def __init__(self, nc=128, K=5, n_scale=3):
        super(PialNN, self).__init__()
        self.block1 = DeformBlock(nc, K, n_scale)
        self.block2 = DeformBlock(nc, K, n_scale)
        self.block3 = DeformBlock(nc, K, n_scale)
        self.smooth = LaplacianSmooth(3, 3, aggr='mean')

    def forward(self, v, f, volume, n_smooth=1, lambd=1.0):
        x = self.block1(v, f, volume)
        x = self.block2(x, f, volume)
        x = self.block3(x, f, volume)
        edge_list = torch.cat([f[0,:,[0,1]], f[0,:,[1,2]], f[0,:,[2,0]]], dim=0).t()
        for i in range(n_smooth):
            x = self.smooth(x, edge_list, lambd=lambd)
        return x

    # ❌ 删除 initialize 方法！不再需要
    # def initialize(self, L=256, W=256, H=256, device=None): ...


"""
LaplacianSmooth() is a differentiable Laplacian smoothing layer.
The code is implemented based on the torch_geometric.nn.conv.GraphConv.
For original GraphConv implementation, please see
https://github.com/rusty1s/pytorch_geometric/blob/master/torch_geometric/nn/conv/graph_conv.py


x: the coordinates of the vertices, (|V|, 3).
edge_index: the list of edges, (2, |E|), e.g. [[0,1],[1,3],...]. 
lambd: weight for Laplacian smoothing, between [0,1].
out: the smoothed vertices, (|V|, 3).
"""

from typing import Union, Tuple
from torch_geometric.typing import OptTensor, OptPairTensor, Adj, Size
from torch import Tensor
from torch_sparse import SparseTensor, matmul
from torch_geometric.nn.conv import MessagePassing


class LaplacianSmooth(MessagePassing):

    def __init__(self, in_channels: Union[int, Tuple[int,
                                                     int]], out_channels: int,
                 aggr: str = 'add', bias: bool = True, **kwargs):
        super(LaplacianSmooth, self).__init__(aggr=aggr, **kwargs)

        self.in_channels = in_channels
        self.out_channels = out_channels

        if isinstance(in_channels, int):
            in_channels = (in_channels, in_channels)


    def forward(self, x: Union[Tensor, OptPairTensor], edge_index: Adj,
                edge_weight: OptTensor = None, size: Size = None, lambd=0.5) -> Tensor:

        if isinstance(x, Tensor):
            x: OptPairTensor = (x, x)

        # propagate_type: (x: OptPairTensor, edge_weight: OptTensor)
        out = self.propagate(edge_index, x=x, edge_weight=edge_weight,
                             size=size)
        out = lambd * out 
        x_r = x[1]
        if x_r is not None:
            out += (1-lambd) * x_r

        return out


    def message(self, x_j: Tensor, edge_weight: OptTensor) -> Tensor:
        return x_j if edge_weight is None else edge_weight.view(-1, 1) * x_j

    def message_and_aggregate(self, adj_t: SparseTensor,
                              x: OptPairTensor) -> Tensor:
        return matmul(adj_t, x[0], reduce=self.aggr)

    def __repr__(self):
        return '{}({}, {})'.format(self.__class__.__name__, self.in_channels,
                                   self.out_channels)
