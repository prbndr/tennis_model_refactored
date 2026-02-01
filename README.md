# Tennis Match Prediction Model - Refactored

A modular, production-ready tennis match prediction system that predicts point-by-point outcomes using player skill, momentum, and contextual features.

## Project Structure

```
tennis_model/
├── __init__.py
├── data/
│   ├── __init__.py
│   ├── loader.py          # Data loading with robust schema handling
│   └── parser.py          # Point/score parsing utilities
├── features/
│   ├── __init__.py
│   ├── base.py            # Player encoding & base features
│   ├── momentum.py        # Momentum & recent form features
│   └── context.py         # Situational context features
├── models/
│   ├── __init__.py
│   ├── probability.py     # Game/set/match probability calculations
│   └── point_model.py     # Main point prediction model
└── evaluation/
    ├── __init__.py
    └── metrics.py         # Tennis-specific metrics

Scripts:
├── train.py               # Main training script
├── example_usage.py       # Simple usage example
└── requirements.txt       # Dependencies
```

## Installation

```bash
# Install dependencies
pip install -r requirements.txt

# Or install individually
pip install numpy pandas scipy scikit-learn
```

## Quick Start

### 1. Simple Example

```python
from tennis_model.data import load_data, parse_server
from tennis_model.features import add_momentum_features, add_context_features
from tennis_model.models import PointPredictionModel, train_test_split_temporal

# Load data
matches, points = load_data("tennis_slam_pointbypoint")

# Parse and add features
points = parse_server(points)
points = add_momentum_features(points)
points = add_context_features(points)

# Train/test split
train_points, test_points = train_test_split_temporal(points, test_size=0.2)

# Train model
model = PointPredictionModel(use_momentum=True, use_context=True)
model.fit(train_points)

# Predict
proba = model.predict_proba(test_points)[:, 1]
```

### 2. Run Full Training Pipeline

```bash
python train.py --data_dir tennis_slam_pointbypoint --test_size 0.2
```

### 3. Run Example Script

```bash
python example_usage.py
```

## Features

### Base Features (Player Identity)
- One-hot encoding for server and returner
- Sparse matrix representation for efficiency
- ~500-1000 unique players across dataset

### Momentum Features
- `srv_win_rate_L5/L10/L20`: Server's recent point win rates
- `ret_win_rate_L5/L10/L20`: Returner's recent point win rates
- `momentum_shift_L10`: Difference in recent form
- `srv_streak`: Current consecutive points won/lost
- `bp_conversion_LN`: Break point conversion rates

### Context Features
- `is_breakpoint`: Whether point is a break point
- `is_set_point`: Whether point is a set point
- `is_match_point`: Whether point is a match point
- `game_deficit`: Games behind in current set
- `must_hold`: Must-hold situations (down a break, etc.)
- `serving_for_set`: Serving to win the set
- `high_pressure`: Any high-stakes point

## API Reference

### Data Loading

```python
from tennis_model.data import load_data, parse_server

# Load all data
matches, points = load_data("path/to/data")

# Parse server/winner/score
points = parse_server(points)
```

### Feature Engineering

```python
from tennis_model.features import (
    add_momentum_features,
    add_context_features,
    add_fatigue_features
)

# Add momentum features
points = add_momentum_features(points, windows=[5, 10, 20])

# Add contextual features
points = add_context_features(points)

# Add fatigue proxies (optional)
points = add_fatigue_features(points)
```

### Model Training

```python
from tennis_model.models import PointPredictionModel

# Initialize model
model = PointPredictionModel(
    use_momentum=True,
    use_context=True,
    C=1.0,              # Regularization strength
    max_iter=400
)

# Fit
model.fit(train_points)

# Predict probabilities
proba = model.predict_proba(test_points)[:, 1]

# Get binary predictions
pred = model.predict(test_points)
```

### Evaluation

```python
from tennis_model.evaluation import TennisMetrics

# Compute all metrics
metrics = TennisMetrics.evaluate(y_true, y_pred_proba)

# Print comprehensive summary
TennisMetrics.print_summary(y_true, y_pred_proba, points)

# Analyze probability swings
swing_stats = TennisMetrics.swing_analysis(points)

# Break point analysis
bp_stats = TennisMetrics.breakpoint_analysis(points)
```

### Probability Calculations

```python
from tennis_model.models.probability import (
    game_win_prob_from_points,
    set_win_prob_dp,
    match_win_prob
)

# P(server wins game from 30-30)
p_game = game_win_prob_from_points(p=0.65, a=2, b=2)

# P(player A wins set from 3-2, A serving next)
p_set = set_win_prob_dp(gA=3, gB=2, next_server=1, pA=0.65, pB=0.60)

# P(player A wins match from 1-1 sets in best-of-3)
p_match = match_win_prob(setsA=1, setsB=1, best_of=3, set_p=0.6)
```

## Expected Performance

### Baseline (Player Identity Only)
- Log loss: ~0.664
- Accuracy: ~61.6%
- Swing rate: ~11% (89% of predictions are constant)

### With Momentum + Context Features
- Log loss: ~0.60-0.63 (improvement of 0.03-0.06)
- Accuracy: ~63-65%
- Swing rate: ~25-35% (much more dynamic predictions)

## Command-Line Training

```bash
# Basic training
python train.py --data_dir tennis_slam_pointbypoint

# With cross-validation
python train.py --data_dir tennis_slam_pointbypoint --cv_splits 5

# Player identity only (no momentum)
python train.py --data_dir tennis_slam_pointbypoint --use_momentum False
```

## Comparing Models

```python
# Baseline: player identity only
baseline = PointPredictionModel(use_momentum=False, use_context=False)
baseline.fit(train_points)
baseline_proba = baseline.predict_proba(test_points)[:, 1]

# Full model: all features
full = PointPredictionModel(use_momentum=True, use_context=True)
full.fit(train_points)
full_proba = full.predict_proba(test_points)[:, 1]

# Compare
from sklearn.metrics import log_loss
print(f"Baseline: {log_loss(y_test, baseline_proba):.4f}")
print(f"Full:     {log_loss(y_test, full_proba):.4f}")
```

## Customization

### Add Your Own Features

```python
def add_custom_features(points: pd.DataFrame) -> pd.DataFrame:
    """Add domain-specific features."""
    df = points.copy()
    
    # Example: surface preference
    df["srv_on_preferred_surface"] = (
        ((df["server_key"] == "Rafael Nadal") & (df["slam"] == "frenchopen")) |
        ((df["server_key"] == "Roger Federer") & (df["slam"] == "wimbledon"))
    ).astype(int)
    
    return df

# Use in pipeline
points = add_custom_features(points)
```

### Modify Model Architecture

```python
from sklearn.ensemble import GradientBoostingClassifier

class GBTPointModel(PointPredictionModel):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.clf = GradientBoostingClassifier(
            n_estimators=500,
            learning_rate=0.05,
            max_depth=6
        )
```

## Data Format

### Expected File Structure
```
tennis_slam_pointbypoint/
├── 2011-ausopen-matches.csv
├── 2011-ausopen-points.csv
├── 2011-frenchopen-matches.csv
├── 2011-frenchopen-points.csv
...
```

### Match File Columns
- `match_id`: Unique match identifier
- `player1`, `player2`: Player names
- `p1id`, `p2id`: Player IDs (optional)
- `year`, `slam`: Tournament metadata

### Point File Columns
- `match_id`: Links to match file
- `SetNo`, `GameNo`, `PointNumber`: Position in match
- `PointServer`, `PointWinner`: Who served/won (1 or 2)
- `P1Score`, `P2Score`: Score within game ("0", "15", "30", "40", "AD")
- `P1GamesWon`, `P2GamesWon`: Games won in current set

## Testing

```python
# Run example to verify installation
python example_usage.py

# Should output:
# - Data loading confirmation
# - Training progress
# - Evaluation metrics
# - Top players by serve/return strength
```

## Troubleshooting

### Import Error
```bash
# Make sure you're in the parent directory of tennis_model/
cd /path/to/project
python example_usage.py
```

### Data Not Found
```python
# Update DATA_DIR in example_usage.py or pass to load_data()
matches, points = load_data("/full/path/to/tennis_slam_pointbypoint")
```

### Memory Issues
```python
# Load subset of data
import glob
files = sorted(glob.glob("tennis_slam_pointbypoint/*-points.csv"))[:10]  # First 10 only
```

## Next Steps

1. **Add ELO ratings** (see improvement plan)
2. **Add surface-specific features**
3. **Implement GBT model** for non-linear interactions
4. **Build prediction API** for live match predictions

## License

MIT
