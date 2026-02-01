"""
Tennis Match Prediction Model
==============================

A modular system for predicting tennis match outcomes at the point level.
"""

__version__ = "2.0.0"

from .data.loader import load_matches, load_points
from .data.parser import parse_point_winner, parse_server
from .features.base import PlayerEncoder
from .features.momentum import add_momentum_features
from .features.context import add_context_features
from .models.probability import (
    game_win_prob_from_points,
    set_win_prob_dp,
    match_win_prob,
)
from .models.point_model import PointPredictionModel
from .evaluation.metrics import TennisMetrics

__all__ = [
    "load_matches",
    "load_points",
    "parse_point_winner",
    "parse_server",
    "PlayerEncoder",
    "add_momentum_features",
    "add_context_features",
    "game_win_prob_from_points",
    "set_win_prob_dp",
    "match_win_prob",
    "PointPredictionModel",
    "TennisMetrics",
]
