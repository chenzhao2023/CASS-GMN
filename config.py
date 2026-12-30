"""Defaults for ICA graph matching."""

from pathlib import Path

import torch


class Config:
    def __init__(self):
        self.features = Path("data/features.pkl")
        self.output = Path("experiments/run")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = "float32"
        self.cpu_threads = 8
        self.num_workers = 0
        self.pin_memory = self.device == "cuda"

        self.model_name = "CASS-GMN"
        self.exp_fold_number = 0
        self.exp_random_seed = 42

        self.data_class_names = ("LMA", "LAD", "LCX", "D", "OM")
        self.data_num_folds = 5
        self.data_val_fraction = 0.1
        self.data_split_seed = 42
        self.data_labeled_ratio = 0.1
        self.data_label_seed = 42
        self.data_template_fraction = 0.1
        self.data_template_seed = 42
        self.data_pair_seed = 42
        self.data_pair_cache_size = 2048
        # Compute length fractions before normalizing geometry.
        self.data_segment_length_feature = "scalars.centerline_length_px"
        self.ssl_num_references = 2
        self.ssl_data_seed = 43
        self.ssl_coordination_tolerance = 1e-10
        self.ssl_coordination_max_iterations = 1000

        self.encoder_lstm_hidden = 64
        self.encoder_lstm_layers = 1
        self.encoder_geo_dim = 64
        self.encoder_output_dim = 128
        self.encoder_dropout = 0.2

        self.eagmn_hidden_dim = 64
        self.eagmn_mlp_layers = 3
        self.eagmn_message_steps = 3
        self.eagmn_attention_steps = 3

        self.train_steps = 30000
        self.train_batch_size = 16
        self.train_val_batch_size = 16
        self.train_lr = 0.0003
        self.train_lr_update_interval = 2000
        self.train_min_lr = 0.000001
        self.train_weight_decay = 0.0001
        self.train_val_interval = 2000
        self.train_earlystop_patience = 5

        self.ssl_lambda_u = 0.5
        self.ssl_warmup_steps = 500
        self.ssl_rampup_steps = 2000
