"""Model construction."""

import torch

from .model import CASSGMN


def build_model(cfg, data_info):
    if cfg.model_name != "CASS-GMN":
        raise ValueError("Expected model_name=CASS-GMN.")
    return CASSGMN(cfg, data_info).to(dtype=getattr(torch, cfg.dtype))


__all__ = ["CASSGMN", "build_model"]
