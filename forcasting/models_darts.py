"""
models_darts.py
----------------
Factory functions for Darts deep-learning models:
- RNNModel (LSTM/GRU), TCNModel, NBEATSModel, TFTModel, TransformerModel, NHiTSModel
All models here are configured for:
- past_covariates support (rain + rolling sums)
- input_chunk_length (lookback) and output_chunk_length (horizon)
"""

from __future__ import annotations
from typing import Dict, List

from darts.models import (
    RNNModel, TCNModel, NBEATSModel, TFTModel, TransformerModel, NHiTSModel
)


def build_models_for_horizon(
    h: int,
    input_len: int,
    epochs: int = 40,
    batch_size: int = 64,
    num_workers: int = 0,
    use_lstm: bool = True,
    use_tcn: bool = True,
    use_nbeats: bool = True,
    use_tft: bool = True,
    use_transformer: bool = True,
    use_nhits: bool = True,
) -> Dict[str, object]:
    """
    Return a dict: model_name -> Darts model instance configured for horizon h.
    """

    common = dict(
        input_chunk_length=input_len,
        output_chunk_length=h,
        batch_size=batch_size,
        n_epochs=epochs,
        random_state=42,
        num_loader_workers=num_workers,
        # Set to CPU by default; switch to "cuda" if available in your environment
        pl_trainer_kwargs={"accelerator": "cpu", "devices": 1},
    )

    models = {}

    if use_lstm:
        models[f"LSTM@H{h}"] = RNNModel(model="LSTM", hidden_dim=128, n_rnn_layers=2, dropout=0.1, **common)
        models[f"GRU@H{h}"] = RNNModel(model="GRU", hidden_dim=128, n_rnn_layers=2, dropout=0.1, **common)

    if use_tcn:
        models[f"TCN@H{h}"] = TCNModel(
            num_filters=32, kernel_size=3, dilation_base=2, weight_norm=True, dropout=0.1, **common
        )

    if use_nbeats:
        models[f"NBEATS@H{h}"] = NBEATSModel(
            num_stacks=30, num_blocks=1, num_layers=2, layer_widths=128, **common
        )

    if use_tft:
        models[f"TFT@H{h}"] = TFTModel(
            hidden_size=64, lstm_layers=1, dropout=0.1, add_relative_index=True, **common
        )

    if use_transformer:
        models[f"Transformer@H{h}"] = TransformerModel(
            d_model=64, nhead=4, num_encoder_layers=2, num_decoder_layers=2, dropout=0.1, **common
        )

    if use_nhits:
        models[f"NHiTS@H{h}"] = NHiTSModel(
            num_stacks=8, num_blocks=2, num_layers=2, layer_widths=128, **common
        )

    return models
