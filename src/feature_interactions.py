"""Feature interaction experts with shape-preserving outputs."""

import random

import torch
from torch import nn

from fuxictr.pytorch.torch_utils import get_activation

from .validation import validate_hidden_dims, validate_positive_int


class FactorizationMachineInteraction(nn.Module):
    """Apply a low-rank bilinear interaction followed by a dense projection.

    ``num_layers`` counts all linear layers, including the output projection.
    """

    def __init__(
        self,
        num_fields: int,
        embedding_dim: int,
        num_layers: int = 2,
        hidden_dim: int = 64,
        projection_rank: int = 16,
    ) -> None:
        super().__init__()
        self.num_fields = validate_positive_int(num_fields, "num_fields")
        self.embedding_dim = validate_positive_int(embedding_dim, "embedding_dim")
        self.projection_rank = validate_positive_int(
            projection_rank, "projection_rank"
        )
        num_layers = validate_positive_int(num_layers, "num_layers")
        hidden_dim = validate_positive_int(hidden_dim, "hidden_dim")
        self.field_projection = nn.Parameter(
            torch.empty(self.num_fields, self.projection_rank)
        )
        self.normalization = nn.LayerNorm(self.num_fields * self.projection_rank)
        self.projection = DenseNetwork(
            input_dim=self.num_fields * self.projection_rank,
            output_dim=self.num_fields * self.embedding_dim,
            hidden_dims=[hidden_dim] * (num_layers - 1),
        )
        self._reset_parameters()

    def _reset_parameters(self):
        nn.init.kaiming_uniform_(self.field_projection)

    def forward(self, inputs):
        # Project field-wise bilinear interactions to the configured rank.
        outputs = inputs.transpose(1, 2) @ self.field_projection
        outputs = torch.bmm(inputs, outputs)
        outputs = outputs.reshape(-1, self.num_fields * self.projection_rank)
        outputs = self.projection(self.normalization(outputs))
        return outputs.reshape(-1, self.num_fields, self.embedding_dim)


class CompressedInteractionExpert(nn.Module):
    """Restore compressed interaction outputs to the input embedding shape."""

    def __init__(self, num_fields, embedding_dim, hidden_dims=None):
        super().__init__()
        self.num_fields = validate_positive_int(num_fields, "num_fields")
        self.embedding_dim = validate_positive_int(embedding_dim, "embedding_dim")
        if hidden_dims is None:
            hidden_dims = [32, 32]
        self.compression_network = CompressedInteractionNetwork(
            self.num_fields,
            hidden_dims,
            output_dim=self.num_fields * self.embedding_dim,
        )

    def forward(self, inputs):
        batch_size = inputs.size(0)
        return self.compression_network(inputs).reshape(
            batch_size, self.num_fields, self.embedding_dim
        )


class CompressedInteractionNetwork(nn.Module):
    """Pool explicit field interactions at each compression layer."""

    def __init__(self, num_fields, hidden_dims, output_dim):
        super().__init__()
        self.num_fields = validate_positive_int(num_fields, "num_fields")
        self.output_dim = validate_positive_int(output_dim, "output_dim")
        self.hidden_dims = validate_hidden_dims(hidden_dims, "hidden_dims")
        self.output_projection = nn.Linear(sum(self.hidden_dims), self.output_dim)
        self.compression_layers = nn.ModuleDict()
        for index, hidden_dim in enumerate(self.hidden_dims):
            input_channels = (
                self.num_fields * self.hidden_dims[index - 1]
                if index > 0 else self.num_fields ** 2
            )
            self.compression_layers[f"layer_{index + 1}"] = nn.Conv1d(
                input_channels, hidden_dim, kernel_size=1
            )

    def forward(self, inputs):
        pooled_outputs = []
        base_embeddings = inputs
        batch_size, _, embedding_dim = base_embeddings.shape
        hidden_embeddings = base_embeddings
        for layer in self.compression_layers.values():
            interactions = torch.einsum(
                "bhd,bmd->bhmd", base_embeddings, hidden_embeddings
            )
            interactions = interactions.reshape(batch_size, -1, embedding_dim)
            hidden_embeddings = layer(interactions)
            pooled_outputs.append(hidden_embeddings.sum(dim=-1))
        return self.output_projection(torch.cat(pooled_outputs, dim=-1))


class DenseInteractionExpert(nn.Module):
    """Transform flattened embeddings with configurable dense hidden layers."""

    def __init__(self, num_fields, embedding_dim, hidden_dims=None):
        super().__init__()
        self.num_fields = validate_positive_int(num_fields, "num_fields")
        self.embedding_dim = validate_positive_int(embedding_dim, "embedding_dim")
        self.input_dim = self.num_fields * self.embedding_dim
        if hidden_dims is None:
            hidden_dims = [128, 128]
        self.dense_network = DenseNetwork(
            input_dim=self.input_dim,
            output_dim=self.input_dim,
            hidden_dims=hidden_dims,
        )

    def forward(self, inputs):
        batch_size = inputs.size(0)
        outputs = self.dense_network(inputs.reshape(batch_size, self.input_dim))
        return outputs.reshape(batch_size, self.num_fields, self.embedding_dim)


class DenseNetwork(nn.Module):
    """Build activated linear hidden layers followed by a linear output layer.

    An omitted or empty ``hidden_dims`` list creates a single linear layer.
    """

    def __init__(self, input_dim, output_dim, hidden_dims=None, activation="ReLU"):
        super().__init__()
        self.input_dim = validate_positive_int(input_dim, "input_dim")
        self.output_dim = validate_positive_int(output_dim, "output_dim")
        self.hidden_dims = validate_hidden_dims(
            [] if hidden_dims is None else hidden_dims,
            "hidden_dims",
            allow_empty=True,
        )
        dense_layers = []
        current_dim = self.input_dim
        for hidden_dim in self.hidden_dims:
            dense_layers.append(nn.Linear(current_dim, hidden_dim))
            dense_layers.append(get_activation(activation))
            current_dim = hidden_dim
        dense_layers.append(nn.Linear(current_dim, self.output_dim))
        self.layers = nn.Sequential(*dense_layers)

    def forward(self, inputs):
        return self.layers(inputs)


class CrossInteractionExpert(nn.Module):
    """Apply residual cross interactions without a separate deep branch."""

    def __init__(self, num_fields, embedding_dim, num_layers=2):
        super().__init__()
        self.num_fields = validate_positive_int(num_fields, "num_fields")
        self.embedding_dim = validate_positive_int(embedding_dim, "embedding_dim")
        self.cross_network = CrossNetworkV2(
            self.num_fields * self.embedding_dim, num_layers
        )

    def forward(self, inputs):
        batch_size = inputs.size(0)
        outputs = self.cross_network(inputs.reshape(batch_size, -1))
        return outputs.reshape(batch_size, self.num_fields, self.embedding_dim)


class CrossNetworkV2(nn.Module):
    """Compute residual cross layers against the original input."""

    def __init__(self, input_dim, num_layers):
        super().__init__()
        self.input_dim = validate_positive_int(input_dim, "input_dim")
        self.num_layers = validate_positive_int(num_layers, "num_layers")
        self.cross_layers = nn.ModuleList(
            nn.Linear(self.input_dim, self.input_dim)
            for _ in range(self.num_layers)
        )

    def forward(self, inputs):
        hidden = inputs
        for layer in self.cross_layers:
            hidden = hidden + inputs * layer(hidden)
        return hidden


def sample_interaction_types(interaction_types, num_components):
    """Sample interaction types while preserving feasible heterogeneity.

    Sampling uses replacement. Single components and single distinct candidates
    are valid. When heterogeneity is possible, bounded rejection sampling is
    followed by a forced replacement of the final component if necessary.
    """
    if not interaction_types:
        raise ValueError("interaction_types must not be empty")
    num_components = validate_positive_int(num_components, "num_components")

    candidates = list(dict.fromkeys(interaction_types))
    if num_components == 1 or len(candidates) == 1:
        return [random.choice(interaction_types) for _ in range(num_components)]

    for _ in range(100):
        sampled = [random.choice(interaction_types) for _ in range(num_components)]
        if len(set(sampled)) > 1:
            return sampled

    alternatives = [name for name in candidates if name != sampled[0]]
    sampled[-1] = random.choice(alternatives)
    return sampled
