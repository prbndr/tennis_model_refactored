#!/usr/bin/env python3
"""
Simple example of using the tennis prediction model.

This is a minimal working example you can run to test the refactored code.
"""

import pandas as pd
from tennis_model.data import load_data, parse_server
from tennis_model.features import add_momentum_features, add_context_features, add_elo_features
from tennis_model.models import PointPredictionModel, train_test_split_temporal
from tennis_model.evaluation import TennisMetrics
from tennis_model.utils import auto_fix_player_names, apply_manual_fixes


def main():
    # Configuration
    DATA_DIR = "/Users/pbandaru/repos/tennis_slam_pointbypoint"  # Adjust to your data directory
    
    print("Loading data...")
    matches, points = load_data(DATA_DIR)
    
    print("\nParsing points...")
    points = parse_server(points)
    
    # FIX PLAYER NAMES
    print("\n" + "="*60)
    print("FIXING PLAYER NAME DUPLICATES")
    print("="*60)
    unique_before = pd.concat([points['player1'], points['player2']]).nunique()
    print(f"Before: {unique_before} unique players")
    
    points = apply_manual_fixes(points)
    points = auto_fix_player_names(points)
    
    unique_after = pd.concat([points['player1'], points['player2']]).nunique()
    print(f"After: {unique_after} unique players")
    print(f"Reduction: {unique_before - unique_after} players ({(unique_before - unique_after)/unique_before*100:.1f}%)")
    print("="*60)
    
    print("\nAdding features...")
    print("  Adding ELO ratings...")
    points = add_elo_features(points, matches)
    print("  Adding momentum features...")
    points = add_momentum_features(points, windows=[5, 10, 20])
    print("  Adding context features...")
    points = add_context_features(points)
    
    print("\nSplitting data...")
    train_points, test_points = train_test_split_temporal(points, test_size=0.2)
    
    print("\nTraining baseline model (player identity only)...")
    baseline = PointPredictionModel(use_momentum=False, use_context=False, use_elo=False)
    baseline.fit(train_points)
    
    print("\nTraining full model (with ELO + momentum + context)...")
    full_model = PointPredictionModel(use_momentum=True, use_context=True, use_elo=True)
    full_model.fit(train_points)
    
    print("\n" + "="*60)
    print("BASELINE MODEL (Player Identity Only)")
    print("="*60)
    y_test = test_points["server_won_point"].to_numpy()
    proba_baseline = baseline.predict_proba(test_points)[:, 1]
    TennisMetrics.print_summary(y_test, proba_baseline, test_points)
    
    print("\n" + "="*60)
    print("FULL MODEL (Player + ELO + Momentum + Context)")
    print("="*60)
    proba_full = full_model.predict_proba(test_points)[:, 1]
    TennisMetrics.print_summary(y_test, proba_full, test_points)
    
    print("\n" + "="*60)
    print("IMPROVEMENT SUMMARY")
    print("="*60)
    
    from sklearn.metrics import log_loss
    
    baseline_ll = log_loss(y_test, proba_baseline)
    full_ll = log_loss(y_test, proba_full)
    improvement = baseline_ll - full_ll
    
    print(f"Baseline log loss:  {baseline_ll:.4f}")
    print(f"Full model log loss: {full_ll:.4f}")
    print(f"Improvement:         {improvement:.4f} ({improvement/baseline_ll*100:.1f}%)")
    
    print("\nTop Servers:")
    print(full_model.get_top_players(n=5)["serve"])
    
    print("\nTop Returners:")
    print(full_model.get_top_players(n=5)["return"])


if __name__ == "__main__":
    main()
