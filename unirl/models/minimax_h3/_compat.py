"""Thin 2-D ``timestep_indices`` adapter over diffusers' ``MiniMaxH3Transformer3DModel``."""

from __future__ import annotations

import inspect
from typing import Any

import torch
import torch.nn as nn
from diffusers.models.modeling_utils import get_parameter_dtype
from diffusers.models.transformers.transformer_minimax_h3 import (
    MINIMAX_H3_MODALITY_NUM,
    MiniMaxH3AdaLayerNormOut,
    MiniMaxH3Transformer3DModel,
    MiniMaxH3TransformerBlock,
    MiniMaxH3TransformerOutput,
)
from diffusers.utils import apply_lora_scale

# DELETE-WHEN: upstream diffusers MiniMaxH3Transformer3DModel.forward natively accepts 2-D [B, seq_len] timestep_indices.
_NORM_OUT_PARAMS = ("self", "hidden_states", "temb", "timestep_indices")
_BLOCK_PARAMS = ("self", "hidden_states", "temb", "adaln_indices", "rotary_emb", "attention_mask")
_TRANSFORMER_PARAMS = (
    "self",
    "hidden_states",
    "audio_hidden_states",
    "encoder_hidden_states",
    "timestep",
    "timestep_indices",
    "token_tags",
    "position_ids",
    "video_indices",
    "audio_indices",
    "text_indices",
    "attention_kwargs",
    "return_dict",
)


def _require_signature(fn: Any, expected: tuple[str, ...], what: str) -> None:
    """Fail closed if an upstream diffusers ``forward`` signature drifts."""
    actual = tuple(inspect.signature(fn).parameters)
    if actual != expected:
        raise RuntimeError(
            f"MiniMax-H3 {what} drifted from the diffusers surface expected by the batched-timestep adapter: "
            f"expected parameters {expected}, got {actual}."
        )


@apply_lora_scale("attention_kwargs")
def _forward_2d_timesteps(
    self: MiniMaxH3Transformer3DModel,
    hidden_states: torch.Tensor,
    audio_hidden_states: torch.Tensor,
    encoder_hidden_states: torch.Tensor,
    timestep: torch.Tensor,
    timestep_indices: torch.Tensor,
    token_tags: torch.Tensor,
    position_ids: torch.Tensor,
    video_indices: torch.Tensor,
    audio_indices: torch.Tensor,
    text_indices: torch.Tensor,
    attention_kwargs: dict[str, Any] | None = None,
    return_dict: bool = True,
) -> MiniMaxH3TransformerOutput | tuple[torch.Tensor, torch.Tensor]:
    """Run ``MiniMaxH3Transformer3DModel`` with per-batch-item ``[B, S]`` ``timestep_indices``."""
    del attention_kwargs  # consumed by @apply_lora_scale
    if position_ids.ndim != 2 or position_ids.shape[-1] != 3:
        raise ValueError(f"`position_ids` must be a `(seq_len, 3)` tensor, got {list(position_ids.shape)}.")
    sequence_length = position_ids.shape[0]
    batch_size = hidden_states.shape[0]
    if token_tags.shape != (sequence_length,) or timestep_indices.shape != (batch_size, sequence_length):
        raise ValueError(
            "`token_tags` must be `(seq_len,)` and `timestep_indices` must be `(seq_len,)` or "
            "`(batch_size, seq_len)` matching `position_ids`, got "
            f"{list(token_tags.shape)} and {list(timestep_indices.shape)} for batch_size={batch_size} "
            f"and seq_len={sequence_length}."
        )

    rotary_emb = self.rope(position_ids)
    video_embeds = self.proj_in(hidden_states.to(get_parameter_dtype(self.proj_in)))
    audio_embeds = self.audio_proj_in(audio_hidden_states.to(get_parameter_dtype(self.audio_proj_in)))
    text_embeds = self.context_embedder(encoder_hidden_states.to(get_parameter_dtype(self.context_embedder)))
    text_embeds = self.token_refiner(text_embeds)

    packed = text_embeds.new_zeros((text_embeds.shape[0], sequence_length, text_embeds.shape[-1]))
    packed = packed.index_copy(1, text_indices, text_embeds)
    packed = packed.index_copy(1, video_indices, video_embeds.to(text_embeds.dtype))
    packed = packed.index_copy(1, audio_indices, audio_embeds.to(text_embeds.dtype))

    temb = self.time_proj(timestep)
    temb = self.time_embedder(temb.to(get_parameter_dtype(self.time_embedder)))
    adaln_indices = timestep_indices * MINIMAX_H3_MODALITY_NUM + token_tags

    for block in self.transformer_blocks:
        if torch.is_grad_enabled() and self.gradient_checkpointing:
            packed = self._gradient_checkpointing_func(block, packed, temb, adaln_indices, rotary_emb)
        else:
            packed = block(packed, temb, adaln_indices, rotary_emb)

    packed = self.norm_out(packed, temb, timestep_indices).to(get_parameter_dtype(self.proj_out))
    video_output = self.proj_out(packed).index_select(1, video_indices)
    audio_output = self.audio_proj_out(packed).index_select(1, audio_indices)

    if not return_dict:
        return (video_output, audio_output)
    return MiniMaxH3TransformerOutput(sample=video_output, audio_sample=audio_output)


def enable_batched_timestep_indices() -> None:
    """Extend diffusers' MiniMax-H3 classes to accept ``[B, S]`` ``timestep_indices`` when batching steps."""
    if getattr(MiniMaxH3Transformer3DModel, "_unirl_batched_timesteps", False):
        return

    _require_signature(MiniMaxH3AdaLayerNormOut.forward, _NORM_OUT_PARAMS, "MiniMaxH3AdaLayerNormOut.forward")
    _require_signature(MiniMaxH3TransformerBlock.forward, _BLOCK_PARAMS, "MiniMaxH3TransformerBlock.forward")
    _require_signature(MiniMaxH3Transformer3DModel.forward, _TRANSFORMER_PARAMS, "MiniMaxH3Transformer3DModel.forward")

    orig_norm_out_forward = MiniMaxH3AdaLayerNormOut.forward
    orig_block_forward = MiniMaxH3TransformerBlock.forward
    orig_transformer_forward = MiniMaxH3Transformer3DModel.forward

    def norm_out_forward(
        self: MiniMaxH3AdaLayerNormOut,
        hidden_states: torch.Tensor,
        temb: torch.Tensor,
        timestep_indices: torch.Tensor,
    ) -> torch.Tensor:
        if timestep_indices.ndim == 1:
            return orig_norm_out_forward(self, hidden_states, temb, timestep_indices)
        shift, scale = self.linear(nn.functional.silu(temb).to(get_parameter_dtype(self.linear))).chunk(2, dim=-1)
        hidden_states = self.norm(hidden_states)
        return hidden_states * (1.0 + scale[timestep_indices]) + shift[timestep_indices]

    def block_forward(
        self: MiniMaxH3TransformerBlock,
        hidden_states: torch.Tensor,
        temb: torch.Tensor,
        adaln_indices: torch.Tensor,
        rotary_emb: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if adaln_indices.ndim == 1:
            return orig_block_forward(self, hidden_states, temb, adaln_indices, rotary_emb, attention_mask)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaln_proj(temb)

        residual = hidden_states
        norm_hidden_states = self.norm1(hidden_states)
        norm_hidden_states = norm_hidden_states * (1.0 + scale_msa[adaln_indices]) + shift_msa[adaln_indices]
        attn_output = self.attn(norm_hidden_states, rotary_emb, attention_mask)
        hidden_states = residual + gate_msa[adaln_indices] * attn_output

        residual = hidden_states
        norm_hidden_states = self.norm2(hidden_states)
        norm_hidden_states = norm_hidden_states * (1.0 + scale_mlp[adaln_indices]) + shift_mlp[adaln_indices]
        ff_output = self.ff(norm_hidden_states)
        return residual + gate_mlp[adaln_indices] * ff_output

    def transformer_forward(
        self: MiniMaxH3Transformer3DModel,
        hidden_states: torch.Tensor,
        audio_hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        timestep_indices: torch.Tensor,
        token_tags: torch.Tensor,
        position_ids: torch.Tensor,
        video_indices: torch.Tensor,
        audio_indices: torch.Tensor,
        text_indices: torch.Tensor,
        attention_kwargs: dict[str, Any] | None = None,
        return_dict: bool = True,
    ) -> MiniMaxH3TransformerOutput | tuple[torch.Tensor, torch.Tensor]:
        if timestep_indices.ndim == 1:
            return orig_transformer_forward(
                self,
                hidden_states,
                audio_hidden_states,
                encoder_hidden_states,
                timestep,
                timestep_indices,
                token_tags,
                position_ids,
                video_indices,
                audio_indices,
                text_indices,
                attention_kwargs=attention_kwargs,
                return_dict=return_dict,
            )
        return _forward_2d_timesteps(
            self,
            hidden_states,
            audio_hidden_states,
            encoder_hidden_states,
            timestep,
            timestep_indices,
            token_tags,
            position_ids,
            video_indices,
            audio_indices,
            text_indices,
            attention_kwargs=attention_kwargs,
            return_dict=return_dict,
        )

    MiniMaxH3AdaLayerNormOut.forward = norm_out_forward
    MiniMaxH3TransformerBlock.forward = block_forward
    MiniMaxH3Transformer3DModel.forward = transformer_forward
    MiniMaxH3Transformer3DModel._unirl_batched_timesteps = True


__all__ = ["enable_batched_timestep_indices"]
