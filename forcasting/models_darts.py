"""
models_darts.py
----------------
Factory functions for Darts deep-learning models:
- RNNModel (LSTM/GRU), TCNModel, NBEATSModel, TFTModel, TransformerModel, NHiTSModel
"""

from __future__ import annotations
from typing import Dict

from darts.models import (
    RNNModel, TCNModel, NBEATSModel, TFTModel, TransformerModel, NHiTSModel
)

def build_models_for_horizon(
    h: int,
    input_len: int,
    epochs: int = 40,
    batch_size: int = 64,
    num_workers: int = 0,   # kept for signature, used in train_darts.py during .fit()
    use_lstm: bool = True,
    use_tcn: bool = True,
    use_nbeats: bool = True,
    use_tft: bool = True,
    use_transformer: bool = True,
    use_nhits: bool = True,
) -> Dict[str, object]:

    # Common constructor kwargs accepted by TorchForecastingModel children
    common = dict(
        input_chunk_length=input_len,
        output_chunk_length=h,           # ignored by RNNModel (fixed to 1), used by others
        batch_size=batch_size,
        n_epochs=epochs,
        random_state=42,
        pl_trainer_kwargs={"accelerator": "cpu", "devices": 1},  # set to "cuda" if you have a GPU
    )

    models: Dict[str, object] = {}

    # RNNs require training_length >= input_chunk_length
    if use_lstm:
        models[f"LSTM@H{h}"] = RNNModel(
            model="LSTM",
            hidden_dim=128,
            n_rnn_layers=2,
            dropout=0.1,
            training_length=input_len,
            **common
        )

    # Optional GRU alongside LSTM
    models[f"GRU@H{h}"] = RNNModel(
        model="GRU",
        hidden_dim=128,
        n_rnn_layers=2,
        dropout=0.1,
        training_length=input_len,
        **common
    )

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
