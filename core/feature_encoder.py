"""Encode centerline and image feature sequences and fuse them with segment geometry."""

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence


class VesselFeatureEncoder(nn.Module):
    def __init__(self, cfg, data_info):
        super().__init__()
        dims = data_info["feature_dims"]
        hidden = cfg.encoder_lstm_hidden
        layers = cfg.encoder_lstm_layers
        recurrent_dropout = cfg.encoder_dropout if layers > 1 else 0.0
        self.output_dim = cfg.encoder_output_dim
        fusion_input_dim = 0

        self.cl_encoder = None
        self.cl_normalization = None
        if dims.get("cl", 0) > 0:
            self.cl_encoder = nn.LSTM(
                dims["cl"],
                hidden,
                num_layers=layers,
                batch_first=True,
                bidirectional=True,
                dropout=recurrent_dropout,
            )
            self.cl_normalization = nn.LayerNorm(2 * hidden)
            fusion_input_dim += 2 * hidden
        self.cnn_encoder = None
        self.cnn_normalization = None
        if dims.get("cnn", 0) > 0:
            self.cnn_encoder = nn.LSTM(
                dims["cnn"],
                hidden,
                num_layers=layers,
                batch_first=True,
                bidirectional=True,
                dropout=recurrent_dropout,
            )
            self.cnn_normalization = nn.LayerNorm(2 * hidden)
            fusion_input_dim += 2 * hidden

        self.geo_encoder = None
        self.geo_normalization = None
        if dims.get("geo", 0) > 0:
            self.geo_encoder = nn.Sequential(
                nn.Linear(dims["geo"], cfg.encoder_geo_dim),
                nn.ReLU(),
            )
            self.geo_normalization = nn.LayerNorm(cfg.encoder_geo_dim)
            fusion_input_dim += cfg.encoder_geo_dim

        n_modalities = int(self.cl_encoder is not None) + int(self.cnn_encoder is not None)
        n_modalities += int(self.geo_encoder is not None)
        self.modality_gate = nn.Linear(fusion_input_dim, n_modalities)
        nn.init.zeros_(self.modality_gate.weight)
        nn.init.zeros_(self.modality_gate.bias)
        self.fusion = nn.Sequential(
            nn.Linear(fusion_input_dim, self.output_dim),
            nn.ReLU(),
            nn.Dropout(cfg.encoder_dropout),
        )

    def forward(self, case_batch):
        segment_features = []
        if self.cl_encoder is not None:
            packed = pack_padded_sequence(
                case_batch["cl"],
                case_batch["cl_lengths"].cpu(),
                batch_first=True,
                enforce_sorted=False,
            )
            _, (hidden, _) = self.cl_encoder(packed)
            cl_feature = torch.cat([hidden[-2], hidden[-1]], dim=1)
            segment_features.append(self.cl_normalization(cl_feature))
        if self.cnn_encoder is not None:
            packed = pack_padded_sequence(
                case_batch["cnn"],
                case_batch["cnn_lengths"].cpu(),
                batch_first=True,
                enforce_sorted=False,
            )
            _, (hidden, _) = self.cnn_encoder(packed)
            cnn_feature = torch.cat([hidden[-2], hidden[-1]], dim=1)
            segment_features.append(self.cnn_normalization(cnn_feature))
        if self.geo_encoder is not None:
            geo_feature = self.geo_encoder(case_batch["geo"])
            segment_features.append(self.geo_normalization(geo_feature))

        combined = torch.cat(segment_features, dim=1)
        weights = torch.softmax(self.modality_gate(combined), dim=1)
        weighted_features = []
        n_modalities = len(segment_features)
        for index, features in enumerate(segment_features):
            # Preserve the input scale when the modality weights start out uniform.
            weighted_features.append(features * weights[:, index : index + 1] * n_modalities)
        return self.fusion(torch.cat(weighted_features, dim=1))
