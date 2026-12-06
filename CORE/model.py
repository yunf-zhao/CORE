import time

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class KNNGateRecon(nn.Module):

    def __init__(
        self,
        feat_dim: int,
        hidden_dims: list = None,
        embed_dim: int = 64,
        dropout: float = 0.1,
        use_residual: bool = True,
        knn_k: int = 10,
        temperature: float = 1.0,
        gate_init_bias: float = 2.0,
    ):
        super().__init__()

        if hidden_dims is None:
            hidden_dims = [256, 128]

        self.feat_dim = feat_dim
        self.embed_dim = embed_dim
        self.knn_k = knn_k
        self.temperature = temperature

        layers = []
        dims = [feat_dim] + hidden_dims
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            layers.append(nn.LayerNorm(dims[i + 1]))
            layers.append(nn.LeakyReLU(0.2))
            layers.append(nn.Dropout(dropout))
        self.backbone = nn.Sequential(*layers)
        backbone_out = hidden_dims[-1]

        self.metric_head = nn.Linear(backbone_out, embed_dim)
        self.value_head = nn.Sequential(
            nn.Linear(backbone_out, backbone_out),
            nn.LeakyReLU(0.2),
            nn.Linear(backbone_out, feat_dim),
        )
        self.gate_head = nn.Sequential(
            nn.Linear(backbone_out, backbone_out),
            nn.LeakyReLU(0.2),
            nn.Linear(backbone_out, feat_dim),
        )

        with torch.no_grad():
            self.gate_head[-1].bias.fill_(gate_init_bias)
        self.use_residual = use_residual
        if use_residual and feat_dim == embed_dim:
            self.residual_proj = nn.Identity()
        elif use_residual:
            self.residual_proj = nn.Linear(feat_dim, embed_dim)
        else:
            self.residual_proj = None

    def encode_all(self, x: torch.Tensor):

        h = self.backbone(x)
        z = self.metric_head(h)
        if self.residual_proj is not None:
            z = z + self.residual_proj(x)
        v = self.value_head(h)
        g_logit = self.gate_head(h)
        return z, v, g_logit

    def encode_metric(self, x: torch.Tensor) -> torch.Tensor:
        h = self.backbone(x)
        z = self.metric_head(h)
        if self.residual_proj is not None:
            z = z + self.residual_proj(x)
        return z

    def reconstruct(
        self,
        z_query: torch.Tensor,
        z_context: torch.Tensor,
        v_context: torch.Tensor,
        g_logit_context: torch.Tensor,
        x_context: torch.Tensor,
        k: int,
    ):

        dist = torch.cdist(z_query, z_context, p=2)
        k_actual = max(min(k, z_context.shape[0]), 1)
        topk_dist, topk_idx = torch.topk(dist, k_actual, dim=1, largest=False)

        scale = self.temperature * max(np.sqrt(self.embed_dim), 1.0)
        weights = F.softmax(-topk_dist / scale, dim=1)

        x_nb = x_context[topk_idx]
        v_nb = v_context[topk_idx]
        g_nb = torch.sigmoid(g_logit_context[topk_idx])


        h_fused = g_nb * x_nb + (1.0 - g_nb) * v_nb
        x_recon = (weights.unsqueeze(-1) * h_fused).sum(dim=1)


        return x_recon


    def get_train_loss(
        self,
        x_query: torch.Tensor,
        x_context: torch.Tensor,
    ) -> torch.Tensor:

        if x_context.shape[0] < self.knn_k:
            return torch.tensor(0.0, device=x_query.device, requires_grad=True)

        z_query = self.encode_metric(x_query)
        z_context, v_context, g_logit_context = self.encode_all(x_context)

        x_recon = self.reconstruct(
            z_query, z_context, v_context, g_logit_context, x_context, self.knn_k
        )

        loss = F.mse_loss(x_recon, x_query)

        if torch.isnan(loss) or torch.isinf(loss):
            return torch.tensor(0.0, device=x_query.device, requires_grad=True)

        return loss


    @torch.no_grad()
    def encode_support(self, support_x: torch.Tensor):
        z, v, g_logit = self.encode_all(support_x)
        return z, v, g_logit

    @torch.no_grad()
    def get_test_score_with_cached_support(
        self,
        query_x: torch.Tensor,
        support_cache: tuple,
        support_x: torch.Tensor,
    ) -> torch.Tensor:

        z_support, v_support, g_logit_support = support_cache
        z_query = self.encode_metric(query_x)

        x_recon = self.reconstruct(
            z_query, z_support, v_support, g_logit_support, support_x, self.knn_k
        )

        return F.mse_loss(x_recon, query_x, reduction='none').mean(dim=1)


    @torch.no_grad()
    def get_gate_stats(self, x: torch.Tensor):
        h = self.backbone(x)
        g = torch.sigmoid(self.gate_head(h))
        return {
            "mean": g.mean().item(),
            "std": g.std().item(),
            "min": g.min().item(),
            "max": g.max().item(),
            "pct_above_0.9": (g > 0.9).float().mean().item(),
            "pct_below_0.1": (g < 0.1).float().mean().item(),
        }