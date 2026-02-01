#!/usr/bin/env python3
"""
Unit tests for refactored tennis model.

Run with: python test_refactored.py
"""

import numpy as np
import pandas as pd
from scipy import sparse


def test_data_loader():
    """Test data loading functions."""
    print("Testing data loader...")
    
    from tennis_model.data.loader import make_tourney_date, _norm_col
    
    # Test date generation
    date = make_tourney_date(2023, "ausopen")
    assert date.year == 2023
    assert date.month == 1
    
    # Test column normalization
    assert _norm_col("Player1") == "player1"
    assert _norm_col("P1_ID") == "p1id"
    
    print("✓ Data loader tests passed")


def test_parser():
    """Test parsing utilities."""
    print("Testing parser...")
    
    from tennis_model.data.parser import score_to_pts, to_side
    
    # Test score parsing
    assert score_to_pts("0") == 0
    assert score_to_pts("15") == 1
    assert score_to_pts("30") == 2
    assert score_to_pts("40") == 3
    assert score_to_pts("AD") == 4
    
    # Test side conversion
    series = pd.Series([1, 2, "1.0", "2.0", None, "invalid"])
    result = to_side(series)
    assert result.iloc[0] == 1
    assert result.iloc[1] == 2
    assert result.iloc[2] == 1
    assert result.iloc[3] == 2
    assert pd.isna(result.iloc[4])
    assert pd.isna(result.iloc[5])
    
    print("✓ Parser tests passed")


def test_probability_calculations():
    """Test probability calculation functions."""
    print("Testing probability calculations...")
    
    from tennis_model.models.probability import (
        game_win_prob_from_points,
        tiebreak_win_prob_dp,
        set_win_prob_dp,
        match_win_prob
    )
    
    # Test game probability from 0-0
    p_game = game_win_prob_from_points(0.65, 0, 0)
    assert 0.8 < p_game < 0.85, f"Expected ~0.83, got {p_game}"
    
    # Test deuce
    p_deuce = game_win_prob_from_points(0.65, 3, 3)
    assert 0.75 < p_deuce < 0.80, f"Expected ~0.77, got {p_deuce}"
    
    # Test server advantage
    p_ad = game_win_prob_from_points(0.65, 4, 3)
    assert 0.90 < p_ad < 0.95, f"Expected ~0.92, got {p_ad}"
    
    # Test tiebreak
    p_tb = tiebreak_win_prob_dp(0.65, 0.60, 1)
    assert 0 <= p_tb <= 1
    
    # Test set probability
    p_set = set_win_prob_dp(3, 2, 1, 0.65, 0.60)
    assert 0 <= p_set <= 1
    
    # Test match probability
    p_match = match_win_prob(1, 0, 3, 0.6)
    assert 0.5 < p_match < 1.0  # Leading 1-0 in best-of-3
    
    print("✓ Probability calculation tests passed")


def test_player_encoder():
    """Test player encoding."""
    print("Testing player encoder...")
    
    from tennis_model.features.base import PlayerEncoder
    
    # Create sample data
    points = pd.DataFrame({
        "server_key": ["Nadal", "Federer", "Nadal", "Djokovic"],
        "returner_key": ["Federer", "Nadal", "Djokovic", "Nadal"],
    })
    
    encoder = PlayerEncoder()
    X = encoder.fit_transform(points)
    
    # Check shape
    assert X.shape[0] == 4, "Should have 4 rows"
    assert X.shape[1] == 1 + 2 * 3, "Should have intercept + 2 * 3 players"
    
    # Check it's sparse
    assert sparse.issparse(X), "Should return sparse matrix"
    
    # Check transform on new data
    new_points = pd.DataFrame({
        "server_key": ["Nadal", "Federer"],
        "returner_key": ["Djokovic", "Nadal"],
    })
    X_new = encoder.transform(new_points)
    assert X_new.shape[0] == 2
    
    print("✓ Player encoder tests passed")


def test_momentum_features():
    """Test momentum feature engineering."""
    print("Testing momentum features...")
    
    from tennis_model.features.momentum import add_momentum_features
    
    # Create sample data
    points = pd.DataFrame({
        "match_id": ["m1"] * 20,
        "set_no": [1] * 20,
        "game_no": [1] * 10 + [2] * 10,
        "pt_no": list(range(1, 11)) + list(range(1, 11)),
        "server_key": ["Nadal"] * 10 + ["Federer"] * 10,
        "returner_key": ["Federer"] * 10 + ["Nadal"] * 10,
        "server_won_point": [1, 1, 0, 1, 0, 1, 1, 1, 0, 1] * 2,
    })
    
    result = add_momentum_features(points, windows=[5])
    
    # Check new columns exist
    assert "srv_win_rate_L5" in result.columns
    assert "ret_win_rate_L5" in result.columns
    assert "momentum_shift_L5" in result.columns
    assert "srv_streak" in result.columns
    
    # Check values make sense
    assert result["srv_win_rate_L5"].min() >= 0
    assert result["srv_win_rate_L5"].max() <= 1
    
    print("✓ Momentum feature tests passed")


def test_context_features():
    """Test context feature engineering."""
    print("Testing context features...")
    
    from tennis_model.features.context import add_context_features
    
    # Create sample data with game scores
    points = pd.DataFrame({
        "match_id": ["m1"] * 5,
        "set_no": [1] * 5,
        "game_no": [1] * 5,
        "pt_no": [1, 2, 3, 4, 5],
        "_gA": [0, 0, 1, 2, 5],
        "_gB": [0, 1, 1, 2, 4],
        "p1_pt_in_game": [0, 1, 2, 3, 3],
        "p2_pt_in_game": [0, 0, 1, 2, 3],
        "p1key": ["Nadal"] * 5,
        "p2key": ["Federer"] * 5,
        "server_key": ["Nadal"] * 5,
    })
    
    result = add_context_features(points)
    
    # Check new columns exist
    assert "is_breakpoint" in result.columns
    assert "game_deficit" in result.columns
    assert "high_pressure" in result.columns
    assert "total_games_in_set" in result.columns
    
    # Check game deficit calculation
    assert result["game_deficit"].iloc[0] == 0  # 0-0
    assert result["game_deficit"].iloc[1] == 1  # 0-1
    
    print("✓ Context feature tests passed")


def test_point_model():
    """Test point prediction model."""
    print("Testing point model...")
    
    from tennis_model.models.point_model import PointPredictionModel
    
    # Create synthetic training data
    np.random.seed(42)
    n = 1000
    
    players = ["Nadal", "Federer", "Djokovic", "Murray"]
    
    # Ensure server != returner by construction
    points_list = []
    for i in range(n):
        server_idx = i % len(players)
        returner_idx = (i + 1) % len(players)  # Always different
        
        points_list.append({
            "match_id": f"m{i//50}",
            "set_no": 1,
            "game_no": i//10,
            "pt_no": i,
            "server_key": players[server_idx],
            "returner_key": players[returner_idx],
            "server_won_point": np.random.randint(0, 2),
            "srv_win_rate_L5": np.random.rand(),
            "high_pressure": np.random.randint(0, 2),
        })
    
    points = pd.DataFrame(points_list)
    
    # Split data - ensure both sets have data
    split_idx = int(0.8 * len(points))
    train = points.iloc[:split_idx].copy()
    test = points.iloc[split_idx:].copy()
    
    assert len(train) > 0, "Train set is empty"
    assert len(test) > 0, "Test set is empty"
    
    # Train model
    model = PointPredictionModel(use_momentum=True, use_context=True)
    model.fit(train)
    
    # Predict
    proba = model.predict_proba(test)
    
    # Check output shape
    assert proba.shape[0] == len(test)
    assert proba.shape[1] == 2
    
    # Check probabilities are valid
    assert np.all(proba >= 0)
    assert np.all(proba <= 1)
    assert np.allclose(proba.sum(axis=1), 1.0)
    
    # Check predictions
    pred = model.predict(test)
    assert pred.shape[0] == len(test)
    assert set(pred).issubset({0, 1})
    
    print("✓ Point model tests passed")


def test_metrics():
    """Test evaluation metrics."""
    print("Testing metrics...")
    
    from tennis_model.evaluation.metrics import TennisMetrics
    
    # Create synthetic predictions
    np.random.seed(42)
    y_true = np.random.randint(0, 2, 1000)
    y_pred_proba = np.random.rand(1000)
    
    # Test evaluate
    metrics = TennisMetrics.evaluate(y_true, y_pred_proba)
    
    assert "log_loss" in metrics
    assert "brier" in metrics
    assert "accuracy" in metrics
    assert "roc_auc" in metrics
    
    # Check values are in valid range
    assert 0 <= metrics["accuracy"] <= 1
    assert 0 <= metrics["roc_auc"] <= 1
    
    print("✓ Metrics tests passed")


def run_all_tests():
    """Run all tests."""
    print("="*60)
    print("RUNNING UNIT TESTS")
    print("="*60)
    print()
    
    try:
        test_data_loader()
        test_parser()
        test_probability_calculations()
        test_player_encoder()
        test_momentum_features()
        test_context_features()
        test_point_model()
        test_metrics()
        
        print()
        print("="*60)
        print("ALL TESTS PASSED ✓")
        print("="*60)
        return True
        
    except AssertionError as e:
        print(f"\n✗ Test failed: {e}")
        return False
    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = run_all_tests()
    exit(0 if success else 1)
