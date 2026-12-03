from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn as nn

# Shared index mappings should mirror ppo_env
WEIGHT_TO_IDX = {"fp32": 0, "fp16": 1, "fp8": 2, "fp4": 3, "w8": 4, "w4": 5}
ACT_TO_IDX = {"a32": 0, "a16": 1}


@dataclass
class TokenFeatures:
    """Structured token fields used to embed an observation step.

    Fields map to the requested design:
      - op_type: {q,k,v,o,ffn1,ffn2} as an integer id in [0,5]
      - layer_kind: 0=text, 1=vision, 2=other
      - layer_idx: per-kind monotonically increasing id (clamped in embedding)
      - mkn: (logM, logK, logN) floats
      - scalars: [lambda, lambda_size, cum_latency_ratio, cum_size_ratio]
      - prev_w: previous weight precision index
      - prev_a: previous activation precision index
    """

    op_type: int
    layer_kind: int
    layer_idx: int
    mkn: Tuple[float, float, float]
    scalars: Tuple[float, float, float, float]
    prev_w: int
    prev_a: int


def _make_pos_ids(batch: int, length: int, device: torch.device) -> torch.Tensor:
    return torch.arange(length, device=device).unsqueeze(0).expand(batch, length)


class TransformerTokenEmbedder(nn.Module):
    """Embeds structured token fields to a common d_model and sums them.

    Components:
      - op embedding: 6 x d_model
      - layer id embeddings (text/vision): max_layers x d_model each
      - dims projection: Linear(3 -> d_model)
      - scalar projection: Linear(4 -> d_model)
      - prev action embeddings: |W| x d_model, |A| x d_model (summed)
      - optional positional embedding added by the encoder wrapper
    """

    def __init__(
        self,
        d_model: int = 256,
        max_text_layers: int = 128,
        max_vision_layers: int = 128,
        num_w: int = len(WEIGHT_TO_IDX),
        num_a: int = len(ACT_TO_IDX),
    ) -> None:
        super().__init__()
        self.op_emb = nn.Embedding(6, d_model)
        self.text_layer_emb = nn.Embedding(max_text_layers, d_model)
        self.vision_layer_emb = nn.Embedding(max_vision_layers, d_model)
        self.dims_proj = nn.Linear(3, d_model)
        self.scalar_proj = nn.Linear(4, d_model)
        self.prev_w_emb = nn.Embedding(num_w, d_model)
        self.prev_a_emb = nn.Embedding(num_a, d_model)

    def forward(
        self,
        op_type: torch.Tensor,  # [B, L]
        layer_kind: torch.Tensor,  # [B, L]
        layer_idx: torch.Tensor,  # [B, L]
        mkn: torch.Tensor,  # [B, L, 3]
        scalars: torch.Tensor,  # [B, L, 4]
        prev_w: torch.Tensor,  # [B, L]
        prev_a: torch.Tensor,  # [B, L]
    ) -> torch.Tensor:
        B, L = op_type.shape
        device = op_type.device
        x = self.op_emb(op_type)
        # Select layer embedding by kind; default to zeros for other
        # Masks
        is_text = (layer_kind == 0).unsqueeze(-1)
        is_vision = (layer_kind == 1).unsqueeze(-1)
        # Clamp indices to embedding range
        li_text = layer_idx.clamp(min=0, max=self.text_layer_emb.num_embeddings - 1)
        li_vision = layer_idx.clamp(min=0, max=self.vision_layer_emb.num_embeddings - 1)
        x = x + torch.where(
            is_text,
            self.text_layer_emb(li_text),
            torch.zeros(B, L, x.size(-1), device=device),
        )
        x = x + torch.where(
            is_vision,
            self.vision_layer_emb(li_vision),
            torch.zeros(B, L, x.size(-1), device=device),
        )
        x = x + self.dims_proj(mkn)
        x = x + self.scalar_proj(scalars)
        x = x + self.prev_w_emb(prev_w) + self.prev_a_emb(prev_a)
        return x


class TransformerActorCritic(nn.Module):
    """Shared encoder for policy (w/a) and value with padded batching support.

    forward_padded expects a dict of tensors with shapes [B, L] or [B, L, C]
    and a 1D `lengths` tensor denoting valid tokens per sequence.
    """

    def __init__(
        self,
        d_model: int = 256,
        nhead: int = 8,
        num_layers: int = 1,
        context_len: int = 16,
        num_w: int = len(WEIGHT_TO_IDX),
        num_a: int = len(ACT_TO_IDX),
        max_text_layers: int = 128,
        max_vision_layers: int = 128,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.context_len = context_len
        self.embed = TransformerTokenEmbedder(
            d_model=d_model,
            max_text_layers=max_text_layers,
            max_vision_layers=max_vision_layers,
            num_w=num_w,
            num_a=num_a,
        )
        enc_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, batch_first=True)
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.pos_emb = nn.Embedding(context_len, d_model)
        self.head_w = nn.Linear(d_model, num_w)
        self.head_a = nn.Linear(d_model, num_a)
        self.head_v = nn.Linear(d_model, 1)

    def _encode(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        # x: [B, L, d_model]
        B, L, _ = x.shape
        device = x.device
        pos = _make_pos_ids(B, L, device).clamp_max(self.context_len - 1)
        x = x + self.pos_emb(pos)
        idxs = _make_pos_ids(B, L, device)
        key_padding_mask = idxs >= lengths.unsqueeze(1)
        h = self.encoder(x, src_key_padding_mask=key_padding_mask)
        last_idx = (lengths - 1).clamp(min=0)
        rep = h[torch.arange(B, device=device), last_idx]
        return rep

    def forward_padded(self, batch: Dict[str, torch.Tensor], lengths: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.embed(
            op_type=batch["op_type"],
            layer_kind=batch["layer_kind"],
            layer_idx=batch["layer_idx"],
            mkn=batch["mkn"],
            scalars=batch["scalars"],
            prev_w=batch["prev_w"],
            prev_a=batch["prev_a"],
        )
        rep = self._encode(x, lengths)
        return self.head_w(rep), self.head_a(rep), self.head_v(rep).squeeze(-1)

    def forward_sequence(self, tokens: Sequence[TokenFeatures], device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch, lengths = collate_token_sequences([tokens], context_len=self.context_len, device=device)
        return self.forward_padded(batch, lengths)


def collate_token_sequences(
    sequences: Sequence[Sequence[TokenFeatures]],
    context_len: int,
    device: torch.device,
) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
    """Pad a list of token sequences to a fixed length and stack into a batch.

    Returns a dict of tensors with shapes [B, L] or [B, L, C] and lengths [B].
    """
    B = len(sequences)
    L_max = min(max((len(s) for s in sequences), default=1), context_len)

    def zeros_2d(dtype=torch.long) -> torch.Tensor:
        return torch.zeros((B, L_max), dtype=dtype, device=device)

    def zeros_3d(C: int) -> torch.Tensor:
        return torch.zeros((B, L_max, C), dtype=torch.float32, device=device)

    op_type = zeros_2d(torch.long)
    layer_kind = zeros_2d(torch.long)
    layer_idx = zeros_2d(torch.long)
    mkn = zeros_3d(3)
    scalars = zeros_3d(4)
    prev_w = zeros_2d(torch.long)
    prev_a = zeros_2d(torch.long)
    lengths = torch.zeros(B, dtype=torch.long, device=device)

    for b, seq in enumerate(sequences):
        L = min(len(seq), L_max)
        lengths[b] = L
        start = max(0, len(seq) - L)
        view = seq[start:]
        for t, tok in enumerate(view):
            op_type[b, t] = int(tok.op_type)
            layer_kind[b, t] = int(tok.layer_kind)
            layer_idx[b, t] = int(tok.layer_idx)
            mkn[b, t, 0] = float(tok.mkn[0])
            mkn[b, t, 1] = float(tok.mkn[1])
            mkn[b, t, 2] = float(tok.mkn[2])
            scalars[b, t, 0] = float(tok.scalars[0])
            scalars[b, t, 1] = float(tok.scalars[1])
            scalars[b, t, 2] = float(tok.scalars[2])
            scalars[b, t, 3] = float(tok.scalars[3])
            prev_w[b, t] = int(tok.prev_w)
            prev_a[b, t] = int(tok.prev_a)

    batch = {
        "op_type": op_type,
        "layer_kind": layer_kind,
        "layer_idx": layer_idx,
        "mkn": mkn,
        "scalars": scalars,
        "prev_w": prev_w,
        "prev_a": prev_a,
    }
    return batch, lengths

