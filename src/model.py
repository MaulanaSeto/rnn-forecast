"""
model.py — PyTorch model classes for the lightweight LSTM + Attention IDX Stock Forecasting.

Contains:
    - BahdanauAttention: Additive attention block.
    - LSTMAttention: Baseline LSTM model with static embeddings and Bahdanau Attention.
    - LSTMAttention_NoAttention: Ablation variant replacing Attention with the last hidden state.
    - LSTMAttention_NoStatic: Ablation variant disabling static features/metadata.
"""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F
from torch import Tensor


# Bahdanau (Additive) Attention
class BahdanauAttention(nn.Module):
    """Bahdanau (Additive) Attention mechanism.

    Computes query-key alignment scores as:
        score = v^T * tanh(W_q(query) + W_k(key))
    """

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.v = nn.Linear(d_model, 1, bias=False)

    def forward(self, query: Tensor, keys: Tensor) -> tuple[Tensor, Tensor]:
        """Forward pass.

        Parameters
        ----------
        query : Tensor
            Shape ``(B, 1, d_model)`` (future features projected).
        keys : Tensor
            Shape ``(B, T, d_model)`` (LSTM hidden states over time).

        Returns
        -------
        context : Tensor
            Shape ``(B, d_model)`` (weighted sum of keys).
        weights : Tensor
            Shape ``(B, T)`` (attention weights).
        """
        # query: (B, 1, D) -> (B, 1, 1, D)
        # keys: (B, T, D) -> (B, 1, T, D)
        q_proj = self.W_q(query).unsqueeze(2)
        k_proj = self.W_k(keys).unsqueeze(1)

        # Additive score: (B, 1, T, D) -> (B, 1, T)
        scores = self.v(torch.tanh(q_proj + k_proj)).squeeze(-1)

        # Normalization
        weights = F.softmax(scores, dim=-1)  # (B, 1, T)

        # Weighted sum: (B, 1, T) x (B, T, D) -> (B, 1, D)
        context = torch.bmm(weights, keys)

        return context.squeeze(1), weights.squeeze(1)


# Baseline LSTMAttention Model
class LSTMAttention(nn.Module):
    """LSTM model with static metadata embeddings and Bahdanau Attention.

    Parameters
    ----------
    n_static : int
        Number of static features (typically 3: sector_id, board_id, cap_bin_id).
    n_past : int
        Number of past features (typically 204).
    n_future : int
        Number of future features (typically 6).
    d_model : int, optional
        Hidden state and embedding size (default 64).
    n_lstm_layers : int, optional
        Number of stacked LSTM layers (default 1).
    dropout : float, optional
        Dropout rate (default 0.1).
    lookback : int, optional
        Lookback window size (default 60).
    horizon : int, optional
        Forecasting horizon (default 1).
    use_checkpoint : bool, optional
        Kept for config compatibility, unused here.
    """

    def __init__(
        self,
        n_static: int,
        n_past: int,
        n_future: int,
        d_model: int = 64,
        n_lstm_layers: int = 1,
        dropout: float = 0.1,
        lookback: int = 60,
        horizon: int = 1,
        use_checkpoint: bool = False,
    ) -> None:
        super().__init__()

        self.d_model = d_model
        self.n_lstm_layers = n_lstm_layers
        self.lookback = lookback
        self.horizon = horizon

        # Static Metadata Embeddings
        # sector_id: 0..29, board_id: 0..9, cap_bin_id: 0..4
        self.sector_embed = nn.Embedding(30, d_model)
        self.board_embed = nn.Embedding(10, d_model)
        self.cap_embed = nn.Embedding(5, d_model)
        self.static_proj = nn.Linear(d_model * 3, d_model)

        # Projections for past and future features
        self.past_proj = nn.Linear(n_past, d_model)
        self.future_proj = nn.Linear(n_future, d_model)

        # LSTM Layer
        self.lstm = nn.LSTM(
            input_size=d_model,
            hidden_size=d_model,
            num_layers=n_lstm_layers,
            batch_first=True,
            dropout=dropout if n_lstm_layers > 1 else 0.0,
        )

        # Static vectors projection to initialize LSTM states
        self.init_h = nn.Linear(d_model, n_lstm_layers * d_model)
        self.init_c = nn.Linear(d_model, n_lstm_layers * d_model)

        # Additive Attention
        self.attention = BahdanauAttention(d_model)

        # Output projection
        self.output_fc = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )

    def forward(self, static_x: Tensor, past_x: Tensor, future_x: Tensor) -> Tensor:
        """Forward pass.

        Parameters
        ----------
        static_x : Tensor
            Static features, shape ``(B, n_static)``.
        past_x : Tensor
            Past time-varying features, shape ``(B, lookback, n_past)``.
        future_x : Tensor
            Future known features, shape ``(B, horizon, n_future)``.

        Returns
        -------
        Tensor
            Forecast of shape ``(B, horizon)``.
        """
        # 1. Embed Static Features
        sector_ids = static_x[:, 0].long()
        board_ids = static_x[:, 1].long()
        cap_ids = static_x[:, 2].long()

        sect_emb = self.sector_embed(sector_ids)
        board_emb = self.board_embed(board_ids)
        cap_emb = self.cap_embed(cap_ids)

        fused_static = torch.cat([sect_emb, board_emb, cap_emb], dim=-1)
        c_static = self.static_proj(fused_static)  # (B, d_model)

        # 2. Project continuous past and future inputs
        past_embedded = self.past_proj(past_x)  # (B, lookback, d_model)
        future_embedded = self.future_proj(future_x)  # (B, horizon, d_model)

        # 3. Initialize LSTM hidden & cell states from static encoding
        h0 = (
            self.init_h(c_static)
            .view(-1, self.n_lstm_layers, self.d_model)
            .transpose(0, 1)
            .contiguous()
        )
        c0 = (
            self.init_c(c_static)
            .view(-1, self.n_lstm_layers, self.d_model)
            .transpose(0, 1)
            .contiguous()
        )

        # 4. Pass through LSTM
        lstm_out, _ = self.lstm(past_embedded, (h0, c0))  # (B, lookback, d_model)

        # 5. Attention (use future feature as query)
        query = future_embedded[:, 0:1, :]  # (B, 1, d_model) (horizon is 1)
        context, _ = self.attention(query, lstm_out)  # (B, d_model)

        # 6. Dense layer
        combined = torch.cat([context, query.squeeze(1)], dim=-1)  # (B, d_model * 2)
        out = self.output_fc(
            combined
        )  # (B, 1) (since horizon is 1, returns (B, horizon))

        return out


# Ablation 1: LSTM without Attention
class LSTMAttention_NoAttention(LSTMAttention):
    """Ablation variant: LSTM without attention.

    Replaces the attention context vector with the final hidden state of the LSTM.
    """

    def forward(self, static_x: Tensor, past_x: Tensor, future_x: Tensor) -> Tensor:
        # 1. Embed Static Features
        sector_ids = static_x[:, 0].long()
        board_ids = static_x[:, 1].long()
        cap_ids = static_x[:, 2].long()

        sect_emb = self.sector_embed(sector_ids)
        board_emb = self.board_embed(board_ids)
        cap_emb = self.cap_embed(cap_ids)

        fused_static = torch.cat([sect_emb, board_emb, cap_emb], dim=-1)
        c_static = self.static_proj(fused_static)

        # 2. Project continuous inputs
        past_embedded = self.past_proj(past_x)
        future_embedded = self.future_proj(future_x)

        # 3. Initialize LSTM states
        h0 = (
            self.init_h(c_static)
            .view(-1, self.n_lstm_layers, self.d_model)
            .transpose(0, 1)
            .contiguous()
        )
        c0 = (
            self.init_c(c_static)
            .view(-1, self.n_lstm_layers, self.d_model)
            .transpose(0, 1)
            .contiguous()
        )

        # 4. Pass through LSTM
        lstm_out, _ = self.lstm(past_embedded, (h0, c0))

        # 5. No Attention: Take the last step output of the LSTM sequence
        context = lstm_out[:, -1, :]  # (B, d_model)
        query = future_embedded[:, 0, :]  # (B, d_model)

        # 6. Dense layer
        combined = torch.cat([context, query], dim=-1)  # (B, d_model * 2)
        out = self.output_fc(combined)  # (B, 1)

        return out


# Ablation 2: LSTM without Static Features
class LSTMAttention_NoStatic(LSTMAttention):
    """Ablation variant: LSTM without static metadata embeddings.

    Initializes the LSTM hidden and cell states with zeros instead of static projections.
    """

    def forward(self, static_x: Tensor, past_x: Tensor, future_x: Tensor) -> Tensor:
        # 1. Project continuous inputs
        past_embedded = self.past_proj(past_x)  # (B, lookback, d_model)
        future_embedded = self.future_proj(future_x)  # (B, horizon, d_model)

        # 2. Initialize LSTM hidden & cell states with ZEROS (no static information)
        h0 = torch.zeros(
            self.n_lstm_layers, past_x.size(0), self.d_model, device=past_x.device
        )
        c0 = torch.zeros(
            self.n_lstm_layers, past_x.size(0), self.d_model, device=past_x.device
        )

        # 3. Pass through LSTM
        lstm_out, _ = self.lstm(past_embedded, (h0, c0))

        # 4. Attention
        query = future_embedded[:, 0:1, :]  # (B, 1, d_model)
        context, _ = self.attention(query, lstm_out)  # (B, d_model)

        # 5. Dense layer
        combined = torch.cat([context, query.squeeze(1)], dim=-1)  # (B, d_model * 2)
        out = self.output_fc(combined)  # (B, 1)

        return out
