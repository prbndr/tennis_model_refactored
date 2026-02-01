#!/usr/bin/env python3
"""
Main training script for tennis prediction model.

Usage:
    python train.py --data_dir tennis_slam_pointbypoint --test_size 0.2
"""

import argparse
from pathlib import Path

from tennis_model.data import load_data, parse_server
from tennis_model.features import add_momentum_features, add_context_features
from tennis_model.models import PointPredictionModel, train_test_split_temporal
from tennis_model.evaluation import TennisMetrics


def main():
    parser = argparse.ArgumentParser(description="Train tennis prediction model")
    parser.add_argument(
        "--data_dir",
        type=str,
        required=True,
        help="Directory containing tennis data files"
    )
    parser.add_argument(
        "--test_size",
        type=float,
        default=0.2,
        help="Fraction of data for testing"
    )
    parser.add_argument(
        "--use_momentum",
        action="store_true",
        default=True,
        help="Use momentum features"
    )
    parser.add_argument(
        "--use_context",
        action="store_true",
        default=True,
        help="Use context features"
    )
    parser.add_argument(
        "--cv_splits",
        type=int,
        default=0,
        help="Number of cross-validation splits (0 = no CV)"
    )
    
    args = parser.parse_args()
    
    print("="*60)
    print("TENNIS MATCH PREDICTION MODEL - TRAINING")
    print("="*60)
    
    # 1. Load data
    print("\n[1/5] Loading data...")
    matches, points = load_data(args.data_dir)
    
    # 2. Parse point data
    print("\n[2/5] Parsing point data...")
    points = parse_server(points)
    
    # 3. Add features
    print("\n[3/5] Engineering features...")
    
    if args.use_momentum:
        print("  Adding momentum features...")
        points = add_momentum_features(points, windows=[5, 10, 20])
    
    if args.use_context:
        print("  Adding context features...")
        points = add_context_features(points)
    
    print(f"  Total features: {len(points.columns)}")
    
    # 4. Train/test split
    print("\n[4/5] Splitting data...")
    train_points, test_points = train_test_split_temporal(points, test_size=args.test_size)
    
    # 5. Train model
    print("\n[5/5] Training model...")
    model = PointPredictionModel(
        use_momentum=args.use_momentum,
        use_context=args.use_context,
    )
    
    model.fit(train_points)
    
    print("\nModel trained successfully!")
    print(f"  Players encoded: {model.encoder.n_players}")
    print(f"  Momentum features: {len(model.momentum_features)}")
    print(f"  Context features: {len(model.context_features)}")
    
    # 6. Evaluate
    print("\n" + "="*60)
    print("EVALUATION ON TEST SET")
    print("="*60)
    
    y_test = test_points["server_won_point"].to_numpy()
    proba_test = model.predict_proba(test_points)[:, 1]
    
    TennisMetrics.print_summary(y_test, proba_test, test_points)
    
    # 7. Show top players
    print("\n" + "="*60)
    print("TOP PLAYERS BY STRENGTH")
    print("="*60)
    
    top_players = model.get_top_players(n=10)
    
    print("\nBest Servers:")
    print(top_players["serve"].to_string(index=False))
    
    print("\nBest Returners:")
    print(top_players["return"].to_string(index=False))
    
    # 8. Cross-validation (optional)
    if args.cv_splits > 0:
        print("\n" + "="*60)
        print(f"CROSS-VALIDATION ({args.cv_splits} splits)")
        print("="*60)
        
        from tennis_model.models import cross_validate_temporal
        
        cv_results = cross_validate_temporal(points, model, n_splits=args.cv_splits)
    
    print("\n" + "="*60)
    print("TRAINING COMPLETE")
    print("="*60)


if __name__ == "__main__":
    main()
