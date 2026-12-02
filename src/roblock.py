"""RoBlock: wide and deep scaling through embedding collapse mitigation."""

import logging

import torch
from torch import nn

from fuxictr.pytorch.models import BaseModel

from .roblock_layers import MultiEmbeddingEncoder, PredictionHead, RoBlockLayer
from .validation import (
    validate_bool,
    validate_hidden_dims,
    validate_nonnegative_float,
    validate_nonnegative_int,
    validate_positive_int,
)


_RENAMED_PARAMETERS = {
    "emb_size": "block_dim",
    "num_layers": "num_blocks",
    "components": "num_components",
    "beta": "hsic_weight",
    "expert_name": "interaction_types",
    "use_rank_normalization": "use_spectrum_rebalancing",
    "rank_iterations": "spectrum_power_iterations",
    "rank_vectors": "spectrum_num_vectors",
    "reshape_hidden_dim": "projection_hidden_dim",
    "head_hidden_units": "head_hidden_dims",
    "fm_num_hidden": "fm_num_layers",
    "cin_hidden_units": "cin_hidden_dims",
    "dnn_hidden_units": "dnn_hidden_dims",
    "dcn_num_layers": "cross_num_layers",
}


class RoBlock(BaseModel):
    """Stack RoBlocks and average their representations for CTR prediction."""

    def __init__(
        self, feature_map, model_id="RoBlock", gpu=-1,
        embedding_dim=8, block_dim=16, num_blocks=2, num_components=2,
        hsic_weight=0.001, interaction_types=None, learning_rate=0.001,
        projection_hidden_dim=128, router_hidden_dim=64, head_hidden_dims=None,
        use_spectrum_rebalancing=True, use_hsic=True,
        spectrum_power_iterations=3, spectrum_num_vectors=3,
        fm_rank=16, fm_num_layers=2, fm_hidden_dim=64,
        cin_hidden_dims=None, dnn_hidden_dims=None, cross_num_layers=2,
        embedding_regularizer=None, net_regularizer=None, **kwargs,
    ):
        renamed = set(kwargs) & set(_RENAMED_PARAMETERS)
        if renamed:
            replacements = ", ".join(
                f"{name} -> {_RENAMED_PARAMETERS[name]}" for name in sorted(renamed)
            )
            raise ValueError(f"Update renamed RoBlock parameters: {replacements}.")
        super().__init__(
            feature_map, model_id=model_id, gpu=gpu,
            embedding_regularizer=embedding_regularizer,
            net_regularizer=net_regularizer, **kwargs,
        )
        self.embedding_dim = validate_positive_int(embedding_dim, "embedding_dim")
        self.block_dim = validate_positive_int(block_dim, "block_dim")
        self.num_blocks = validate_positive_int(num_blocks, "num_blocks")
        self.num_fields = validate_positive_int(feature_map.num_fields, "num_fields")
        num_components = validate_nonnegative_int(num_components, "num_components")
        self.num_components = num_components or (self.block_dim // self.embedding_dim + 1)
        self.hsic_weight = validate_nonnegative_float(hsic_weight, "hsic_weight")
        use_spectrum_rebalancing = validate_bool(
            use_spectrum_rebalancing, "use_spectrum_rebalancing"
        )
        use_hsic = validate_bool(use_hsic, "use_hsic")
        projection_hidden_dim = validate_positive_int(
            projection_hidden_dim, "projection_hidden_dim"
        )
        interaction_config = {
            "fm_rank": validate_positive_int(fm_rank, "fm_rank"),
            "fm_num_layers": validate_positive_int(fm_num_layers, "fm_num_layers"),
            "fm_hidden_dim": validate_positive_int(fm_hidden_dim, "fm_hidden_dim"),
            "cin_hidden_dims": validate_hidden_dims(
                [32, 32] if cin_hidden_dims is None else cin_hidden_dims, "cin_hidden_dims"
            ),
            "dnn_hidden_dims": validate_hidden_dims(
                [128, 128] if dnn_hidden_dims is None else dnn_hidden_dims,
                "dnn_hidden_dims", allow_empty=True,
            ),
            "cross_num_layers": validate_positive_int(cross_num_layers, "cross_num_layers"),
        }
        self.embedding_encoder = MultiEmbeddingEncoder(
            feature_map, self.embedding_dim, self.block_dim, self.num_components,
            projection_hidden_dim=projection_hidden_dim,
        )
        self.blocks = nn.ModuleList([
            RoBlockLayer(
                self.block_dim, self.embedding_dim, self.num_fields, self.num_components,
                interaction_types=interaction_types,
                projection_hidden_dim=projection_hidden_dim,
                router_hidden_dim=router_hidden_dim,
                use_spectrum_rebalancing=use_spectrum_rebalancing,
                use_hsic=use_hsic and self.hsic_weight > 0,
                spectrum_power_iterations=spectrum_power_iterations,
                spectrum_num_vectors=spectrum_num_vectors,
                interaction_config=interaction_config,
            ) for _ in range(self.num_blocks)
        ])
        self.prediction_head = PredictionHead(
            self.num_fields * self.block_dim, hidden_dims=head_hidden_dims
        )
        logging.info(
            "RoBlock: num_fields=%d, embedding_dim=%d, block_dim=%d, "
            "num_components=%d, num_blocks=%d",
            self.num_fields, self.embedding_dim, self.block_dim,
            self.num_components, self.num_blocks,
        )
        for index, block in enumerate(self.blocks):
            logging.info(
                "Block %d interactions: %s", index + 1,
                block.interaction_layer.interaction_types,
            )
        self.compile(kwargs["optimizer"], kwargs["loss"], learning_rate)
        self.reset_parameters()
        self.model_to_device()

    def forward(self, inputs):
        features = self.get_inputs(inputs)
        hidden = self.embedding_encoder(features)  # (B, N, D)
        hsic_loss = hidden.new_zeros(())
        block_representations = []
        for block in self.blocks:
            hidden, block_hsic = block(hidden)
            block_representations.append(hidden)
            hsic_loss = hsic_loss + block_hsic
        pooled = torch.stack(block_representations, dim=0).mean(dim=0)
        logits = self.prediction_head(pooled.flatten(start_dim=1))
        return {
            "y_pred": self.output_activation(logits),
            "aux_loss": self.hsic_weight * hsic_loss,
        }

    def compute_loss(self, return_dict, y_true):
        loss = super().compute_loss(return_dict, y_true)
        return loss + return_dict["aux_loss"]
