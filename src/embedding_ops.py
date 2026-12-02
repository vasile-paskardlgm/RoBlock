"""Numerically stable embedding spectrum rebalancing and HSIC regularization."""

import itertools

import torch
from torch.nn import functional as F

from .validation import validate_nonnegative_int, validate_positive_int


def rebalance_embedding_spectrum(
    inputs: torch.Tensor,
    num_power_iterations: int = 3,
    num_random_vectors: int = 3,
) -> torch.Tensor:
    """Subtract the mean of rank-one projections from a batch of embeddings.

    Args:
        inputs: Floating-point tensor with shape (batch, fields, embedding_dim).
        num_power_iterations: Number of power iterations, allowing zero.
        num_random_vectors: Number of shared random starting vectors.

    Returns:
        A tensor with the same shape, dtype, and device as inputs.
    """
    if inputs.ndim != 3 or not inputs.is_floating_point():
        raise ValueError("inputs must be a three-dimensional floating-point tensor")
    if inputs.size(1) < 1 or inputs.size(2) < 1:
        raise ValueError("inputs must have positive field and embedding dimensions")
    num_power_iterations = validate_nonnegative_int(
        num_power_iterations, "num_power_iterations"
    )
    num_random_vectors = validate_positive_int(
        num_random_vectors, "num_random_vectors"
    )

    batch_size, _, embedding_dim = inputs.shape
    epsilon = torch.finfo(inputs.dtype).eps
    vectors = torch.randn(
        num_random_vectors, embedding_dim, device=inputs.device, dtype=inputs.dtype
    )
    vectors = vectors[:, None, :].expand(-1, batch_size, -1)
    vectors = F.normalize(vectors, dim=-1, eps=epsilon)

    # Batch-wise rescaling preserves directions and avoids squaring input scale.
    scale = inputs.abs().amax(dim=(1, 2), keepdim=True)
    scale = torch.where(scale > 0, scale, torch.ones_like(scale))
    power_inputs = inputs / scale
    for _ in range(num_power_iterations):
        projected = torch.einsum("bnd,lbd->lbn", power_inputs, vectors)
        vectors = torch.einsum("bnd,lbn->lbd", power_inputs, projected)
        vectors = F.normalize(vectors, dim=-1, eps=epsilon)

    projected = torch.einsum("bnd,lbd->lbn", inputs, vectors)
    norm_squared = vectors.square().sum(dim=-1).clamp_min(epsilon)
    projections = (
        projected.unsqueeze(-1) * vectors.unsqueeze(2)
        / norm_squared[:, :, None, None]
    )
    return inputs - projections.mean(dim=0)


def compute_pairwise_hsic(component_embeddings):
    """Return one field-centered linear HSIC value per batch sample.

    Each component has shape (batch, fields, embedding_dim). Average pairwise
    dependence across components, not across the batch. The return shape is
    (batch,), while an empty component list returns the scalar 0.0.
    """
    if not component_embeddings:
        return 0.0

    first_component = component_embeddings[0]
    batch_size, num_fields, _ = first_component.shape
    num_components = len(component_embeddings)
    total_hsic = first_component.new_zeros(batch_size)
    if num_components < 2 or num_fields < 2:
        return total_hsic

    num_pairs = num_components * (num_components - 1) // 2
    for left_component, right_component in itertools.combinations(
        component_embeddings, 2
    ):
        # Each batch sample uses its own fields as covariance observations.
        left_centered = left_component - left_component.mean(dim=1, keepdim=True)
        right_centered = (
            right_component - right_component.mean(dim=1, keepdim=True)
        )
        covariance = torch.bmm(left_centered.transpose(1, 2), right_centered)
        hsic = covariance.square().sum(dim=(1, 2)) / (num_fields - 1) ** 2
        total_hsic = total_hsic + hsic
    return total_hsic / num_pairs
