"""RoBlock layers operating on (batch, fields, channels) tensors."""

import torch
from torch import nn
from torch.nn import functional as F

from fuxictr.pytorch.layers import FeatureEmbedding

from .embedding_ops import compute_pairwise_hsic, rebalance_embedding_spectrum
from .feature_interactions import (
    CompressedInteractionExpert,
    CrossInteractionExpert,
    DenseInteractionExpert,
    FactorizationMachineInteraction,
    sample_interaction_types,
)
from .validation import validate_hidden_dims, validate_positive_int


class RoBlockLayer(nn.Module):
    """Decouple, regenerate, and interact with a residual connection."""

    def __init__(
        self, block_dim, embedding_dim, num_fields, num_components,
        interaction_types=None, projection_hidden_dim=128, router_hidden_dim=64,
        use_spectrum_rebalancing=True, use_hsic=True,
        spectrum_power_iterations=3, spectrum_num_vectors=3,
        interaction_config=None,
    ):
        super().__init__()
        self.decoupler = EmbeddingDecoupler(
            block_dim, embedding_dim, num_components,
            projection_hidden_dim=projection_hidden_dim,
            use_spectrum_rebalancing=use_spectrum_rebalancing,
            use_hsic=use_hsic,
            spectrum_power_iterations=spectrum_power_iterations,
            spectrum_num_vectors=spectrum_num_vectors,
        )
        self.regenerator = MultiHeadEmbeddingRegenerator(
            block_dim, num_components, router_hidden_dim=router_hidden_dim
        )
        self.interaction_layer = HeterogeneousInteractionLayer(
            embedding_dim, block_dim, num_fields, num_components,
            interaction_types=interaction_types,
            projection_hidden_dim=projection_hidden_dim,
            interaction_config=interaction_config,
        )

    def forward(self, inputs):
        component_embeddings, residual, hsic = self.decoupler(inputs)
        regenerated = self.regenerator(residual, component_embeddings)
        return self.interaction_layer(regenerated) + residual, hsic


class MultiEmbeddingEncoder(nn.Module):
    """Concatenate independent base embeddings and project to block width."""

    def __init__(
        self, feature_map, embedding_dim, block_dim, num_components,
        projection_hidden_dim=128,
    ):
        super().__init__()
        num_components = validate_positive_int(num_components, "num_components")
        self.embedding_tables = nn.ModuleList([
            FeatureEmbedding(feature_map, embedding_dim)
            for _ in range(num_components)
        ])
        self.projection = ResidualProjection(
            num_components * embedding_dim, block_dim,
            hidden_dim=projection_hidden_dim,
        )
        self.num_fields = feature_map.num_fields
        self.embedding_dim = embedding_dim

    def forward(self, inputs):
        embeddings = [
            F.normalize(embedding_table(inputs), p=2, dim=-1)
            for embedding_table in self.embedding_tables
        ]
        if embeddings[0].shape[1:] != (self.num_fields, self.embedding_dim):
            raise ValueError(
                "Each feature must produce one vector of embedding_dim channels; "
                "pool sequence features and use a common embedding dimension."
            )
        return self.projection(torch.cat(embeddings, dim=-1))


class HeterogeneousInteractionLayer(nn.Module):
    """Apply a seeded selection of shape-preserving interaction experts."""

    def __init__(
        self, embedding_dim, block_dim, num_fields, num_components,
        interaction_types=None, projection_hidden_dim=128,
        interaction_config=None,
    ):
        super().__init__()
        if interaction_types is not None and not isinstance(interaction_types, (list, tuple)):
            raise ValueError("interaction_types must be a list of interaction names.")
        candidates = list(interaction_types or ["FM", "CIN", "DNN", "DCN"])
        if any(not isinstance(name, str) for name in candidates):
            raise ValueError("interaction_types must contain strings.")
        unsupported = set(candidates) - {"FM", "CIN", "DNN", "DCN"}
        if unsupported:
            raise ValueError(f"Unsupported interaction types: {sorted(unsupported)}.")
        self.interaction_types = sample_interaction_types(candidates, num_components)
        interaction_config = interaction_config or {}
        factories = {
            "FM": lambda: FactorizationMachineInteraction(
                num_fields, embedding_dim,
                num_layers=interaction_config.get("fm_num_layers", 2),
                hidden_dim=interaction_config.get("fm_hidden_dim", 64),
                projection_rank=interaction_config.get("fm_rank", 16),
            ),
            "CIN": lambda: CompressedInteractionExpert(
                num_fields, embedding_dim,
                hidden_dims=interaction_config.get("cin_hidden_dims"),
            ),
            "DNN": lambda: DenseInteractionExpert(
                num_fields, embedding_dim,
                hidden_dims=interaction_config.get("dnn_hidden_dims"),
            ),
            "DCN": lambda: CrossInteractionExpert(
                num_fields, embedding_dim,
                num_layers=interaction_config.get("cross_num_layers", 2),
            ),
        }
        self.experts = nn.ModuleList([
            factories[name]() for name in self.interaction_types
        ])
        self.projection = ResidualProjection(
            num_components * embedding_dim, block_dim,
            hidden_dim=projection_hidden_dim,
        )

    def forward(self, component_embeddings):
        if len(component_embeddings) != len(self.experts):
            raise ValueError("The component count must match the interaction expert count.")
        outputs = [
            expert(embedding)
            for expert, embedding in zip(self.experts, component_embeddings)
        ]
        return self.projection(torch.cat(outputs, dim=-1))


class MultiHeadEmbeddingRegenerator(nn.Module):
    """Mix component embeddings with a field-wise, row-normalized router."""

    def __init__(self, block_dim, num_components, router_hidden_dim=64):
        super().__init__()
        self.num_components = validate_positive_int(num_components, "num_components")
        router_hidden_dim = validate_positive_int(router_hidden_dim, "router_hidden_dim")
        self.router = nn.Sequential(
            nn.Linear(block_dim, router_hidden_dim),
            nn.GELU(),
            nn.Linear(router_hidden_dim, num_components * num_components),
        )

    def forward(self, inputs, component_embeddings):
        if len(component_embeddings) != self.num_components:
            raise ValueError("The component count must match the router head count.")
        batch_size, num_fields, _ = inputs.shape
        stacked = torch.stack(component_embeddings, dim=2)  # (B, N, M, K)
        weights = self.router(inputs).reshape(
            batch_size, num_fields, self.num_components, self.num_components
        )
        weights = F.softmax(weights, dim=-1)
        regenerated = torch.einsum("bnij,bnjk->bnik", weights, stacked)
        return list(regenerated.unbind(dim=2))


class EmbeddingDecoupler(nn.Module):
    """Rebalance the spectrum and extract components with HSIC regularization."""

    def __init__(
        self, block_dim, embedding_dim, num_components, projection_hidden_dim=128,
        use_spectrum_rebalancing=True, use_hsic=True,
        spectrum_power_iterations=3, spectrum_num_vectors=3,
    ):
        super().__init__()
        self.use_spectrum_rebalancing = use_spectrum_rebalancing
        self.use_hsic = use_hsic
        self.spectrum_power_iterations = validate_positive_int(
            spectrum_power_iterations, "spectrum_power_iterations"
        )
        self.spectrum_num_vectors = validate_positive_int(
            spectrum_num_vectors, "spectrum_num_vectors"
        )
        self.component_projections = nn.ModuleList([
            ResidualProjection(block_dim, embedding_dim, hidden_dim=projection_hidden_dim)
            for _ in range(num_components)
        ])

    def forward(self, inputs):
        residual = inputs
        if self.training and self.use_spectrum_rebalancing:
            residual = rebalance_embedding_spectrum(
                inputs, num_power_iterations=self.spectrum_power_iterations,
                num_random_vectors=self.spectrum_num_vectors,
            )
        component_embeddings = [projection(residual) for projection in self.component_projections]
        hsic = residual.new_zeros(())
        if self.training and self.use_hsic:
            hsic = compute_pairwise_hsic(component_embeddings).mean()
        return component_embeddings, residual, hsic


class ResidualProjection(nn.Module):
    """Project channels through normalized hidden layers and a residual path."""

    def __init__(self, input_dim, output_dim, hidden_dim=128):
        super().__init__()
        hidden_dim = validate_positive_int(hidden_dim, "hidden_dim")
        self.hidden_layers = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )
        self.output_projection = nn.Linear(hidden_dim, output_dim)
        self.residual_projection = (
            nn.Linear(input_dim, output_dim) if input_dim != output_dim else nn.Identity()
        )

    def forward(self, inputs):
        outputs = self.output_projection(self.hidden_layers(inputs))
        return outputs + self.residual_projection(inputs)


class PredictionHead(nn.Module):
    """Predict a logit from the flattened, depth-averaged representation."""

    def __init__(self, input_dim, hidden_dims=None):
        super().__init__()
        hidden_dims = validate_hidden_dims(
            [128, 64] if hidden_dims is None else hidden_dims, "head_hidden_dims"
        )
        if len(hidden_dims) != 2:
            raise ValueError("head_hidden_dims must contain exactly two dimensions.")
        first_dim, second_dim = hidden_dims
        self.network = nn.Sequential(
            nn.Linear(input_dim, first_dim),
            nn.BatchNorm1d(first_dim),
            nn.ReLU(),
            nn.Linear(first_dim, second_dim),
            nn.LayerNorm(second_dim),
            nn.ReLU(),
            nn.Linear(second_dim, 1),
        )

    def forward(self, inputs):
        if not self.training or inputs.size(0) != 1:
            return self.network(inputs)
        # A singleton final batch cannot estimate BatchNorm variance.
        outputs = inputs
        for layer in self.network:
            if isinstance(layer, nn.BatchNorm1d):
                outputs = F.batch_norm(
                    outputs, layer.running_mean, layer.running_var,
                    layer.weight, layer.bias, training=False, eps=layer.eps,
                )
            else:
                outputs = layer(outputs)
        return outputs
