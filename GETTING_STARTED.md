# Getting Started with the Refactored Tennis Model

This guide will walk you through using the refactored codebase step-by-step.

## Step 1: Set Up Your Environment

### Copy Files to Your Project

```bash
# Copy the entire tennis_model directory to your project
cp -r tennis_model /path/to/your/project/

# Copy the scripts
cp train.py example_usage.py test_refactored.py /path/to/your/project/

# Copy requirements
cp requirements.txt README.md /path/to/your/project/
```

### Install Dependencies

```bash
cd /path/to/your/project
pip install -r requirements.txt
```

Or install individually:
```bash
pip install numpy pandas scipy scikit-learn
```

## Step 2: Verify Installation

Run the unit tests to make sure everything works:

```bash
python test_refactored.py
```

You should see:
```
===========================================================
RUNNING UNIT TESTS
===========================================================

Testing data loader...
✓ Data loader tests passed
Testing parser...
✓ Parser tests passed
...
===========================================================
ALL TESTS PASSED ✓
===========================================================
```

## Step 3: Run a Quick Example

### Option A: Use the Example Script

```bash
# Update DATA_DIR in example_usage.py to point to your data
# Then run:
python example_usage.py
```

### Option B: Interactive Python/Jupyter

```python
from tennis_model.data import load_data, parse_server
from tennis_model.features import add_momentum_features, add_context_features
from tennis_model.models import PointPredictionModel, train_test_split_temporal

# 1. Load your data
DATA_DIR = "tennis_slam_pointbypoint"  # Change to your path
matches, points = load_data(DATA_DIR)

# 2. Parse and prepare
points = parse_server(points)
points = add_momentum_features(points, windows=[5, 10, 20])
points = add_context_features(points)

# 3. Split data
train_points, test_points = train_test_split_temporal(points, test_size=0.2)

# 4. Train model
model = PointPredictionModel(use_momentum=True, use_context=True)
model.fit(train_points)

# 5. Evaluate
proba = model.predict_proba(test_points)[:, 1]
y_test = test_points["server_won_point"].to_numpy()

from tennis_model.evaluation import TennisMetrics
TennisMetrics.print_summary(y_test, proba, test_points)
```

## Step 4: Compare Baseline vs Full Model

This is the key test to see the improvement from momentum + context features:

```python
from sklearn.metrics import log_loss

# Baseline: player identity only
baseline = PointPredictionModel(use_momentum=False, use_context=False)
baseline.fit(train_points)
proba_baseline = baseline.predict_proba(test_points)[:, 1]

# Full model: all features
full_model = PointPredictionModel(use_momentum=True, use_context=True)
full_model.fit(train_points)
proba_full = full_model.predict_proba(test_points)[:, 1]

# Compare
y_test = test_points["server_won_point"].to_numpy()
print(f"Baseline log loss: {log_loss(y_test, proba_baseline):.4f}")
print(f"Full model log loss: {log_loss(y_test, proba_full):.4f}")
print(f"Improvement: {(log_loss(y_test, proba_baseline) - log_loss(y_test, proba_full)):.4f}")
```

**Expected results:**
- Baseline: 0.664
- Full model: 0.60-0.63
- Improvement: 0.03-0.06

## Step 5: Analyze the Results

### Check Probability Swings

```python
from tennis_model.evaluation import TennisMetrics

# Analyze how much predictions change during matches
swing_stats = TennisMetrics.swing_analysis(test_points)

print(f"Zero swing rate: {swing_stats['pct_zero_swing']:.1%}")
print(f"Big swing rate (95th percentile): {swing_stats['pct_big_swing']:.1%}")
```

**Expected:**
- Baseline: ~89% zero swing (predictions barely change)
- Full model: ~65-75% zero swing (predictions update more dynamically)

### Check Top Players

```python
top_players = model.get_top_players(n=10)

print("Best Servers:")
print(top_players["serve"])

print("\nBest Returners:")
print(top_players["return"])
```

### Check Break Point Performance

```python
bp_stats = TennisMetrics.breakpoint_analysis(test_points)

print(f"Break points: {bp_stats['pct_breakpoints']:.1%} of all points")
print(f"Server wins BP: {bp_stats['bp_held_rate']:.1%}")
print(f"Server wins regular: {bp_stats['regular_held_rate']:.1%}")
```

## Step 6: Dive Deeper - Probability Calculations

The refactored code makes it easy to compute game/set/match probabilities:

```python
from tennis_model.models.probability import (
    game_win_prob_from_points,
    set_win_prob_dp,
    match_win_prob
)

# Example: Nadal serving at 30-30 (p_pt = 0.65)
p_game = game_win_prob_from_points(p=0.65, a=2, b=2)
print(f"P(Nadal wins game from 30-30): {p_game:.3f}")

# Example: Set probability from 3-2, Nadal serving next
p_set = set_win_prob_dp(
    gA=3, gB=2, 
    next_server=1,  # Nadal (player A) serves next
    pA=0.65,        # Nadal's point win prob on serve
    pB=0.60         # Opponent's point win prob on serve
)
print(f"P(Nadal wins set from 3-2): {p_set:.3f}")

# Example: Match probability from 1-1 in best-of-3
p_match = match_win_prob(setsA=1, setsB=1, best_of=3, set_p=0.6)
print(f"P(Nadal wins match from 1-1): {p_match:.3f}")
```

## Step 7: Customize Features

Add your own domain knowledge:

```python
def add_custom_features(points):
    """Add custom features based on domain knowledge."""
    df = points.copy()
    
    # Example: Clay court specialists
    clay_specialists = ["Rafael Nadal", "Dominic Thiem"]
    df["srv_on_clay_advantage"] = (
        (df["server_key"].isin(clay_specialists)) &
        (df["slam"] == "frenchopen")
    ).astype(int)
    
    # Example: First serve vs second serve (if data available)
    if "ServeNumber" in df.columns:
        df["is_second_serve"] = (df["ServeNumber"] == 2).astype(int)
    
    # Example: Rally length momentum
    if "RallyCount" in df.columns:
        df["long_rally"] = (df["RallyCount"] > 10).astype(int)
    
    return df

# Use in pipeline
points = add_custom_features(points)
```

## Step 8: Export Model for Production

```python
import pickle

# Save model
with open("tennis_model.pkl", "wb") as f:
    pickle.dump(model, f)

# Load model later
with open("tennis_model.pkl", "rb") as f:
    loaded_model = pickle.load(f)

# Use loaded model
predictions = loaded_model.predict_proba(new_points)[:, 1]
```

## Troubleshooting

### "Module not found: tennis_model"

Make sure you're in the correct directory:
```bash
cd /path/to/your/project  # Should contain tennis_model/ directory
python example_usage.py
```

### "No such file or directory: tennis_slam_pointbypoint"

Update the data path:
```python
DATA_DIR = "/full/path/to/tennis_slam_pointbypoint"
matches, points = load_data(DATA_DIR)
```

### Memory errors with large datasets

Process in chunks:
```python
import glob

# Load only first 10 tournaments
files = sorted(glob.glob(f"{DATA_DIR}/*-points.csv"))[:10]
points = load_concat_csv(files)
```

### Predictions don't improve

Check that features are being created:
```python
print("Columns:", points.columns.tolist())
print("Has momentum features:", "srv_win_rate_L10" in points.columns)
print("Has context features:", "is_breakpoint" in points.columns)
```

## Next Steps

1. **Add ELO ratings** - See `tennis_improvements.md` for implementation
2. **Try cross-validation** - Use `cross_validate_temporal()` for robust evaluation
3. **Experiment with GBT** - Replace LogisticRegression with LightGBM
4. **Build prediction API** - Create Flask/FastAPI endpoint for live predictions
5. **Hyperparameter tuning** - Grid search over C, windows, feature combinations

## File Reference

```
Your Project/
├── tennis_model/              # Main package
│   ├── data/                  # Data loading & parsing
│   ├── features/              # Feature engineering
│   ├── models/                # Models & probability calculations
│   └── evaluation/            # Metrics & validation
├── train.py                   # Command-line training script
├── example_usage.py           # Simple working example
├── test_refactored.py         # Unit tests
├── requirements.txt           # Dependencies
└── README.md                  # Full documentation
```

## Quick Command Reference

```bash
# Run tests
python test_refactored.py

# Run example
python example_usage.py

# Train with defaults
python train.py --data_dir tennis_slam_pointbypoint

# Train with cross-validation
python train.py --data_dir tennis_slam_pointbypoint --cv_splits 5

# Train baseline only (no momentum)
python train.py --data_dir tennis_slam_pointbypoint --use_momentum False
```

## Getting Help

- Check `README.md` for full API reference
- Check `tennis_improvements.md` for future enhancements
- Read docstrings: `help(PointPredictionModel)`
- Inspect: `print(model.encoder.n_players)`
