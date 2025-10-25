#!/usr/bin/env python3
"""
Unified entry point for training and evaluating classifiers.

Usage:
    python main.py --data iris.csv --model mlp --epochs 80
    python main.py --data Pulsar.csv --model knn --neighbors 5
    python main.py --data iris.csv --model xgboost --n_estimators 100
    python main.py --data iris.csv --model all --no-plots
"""

import argparse
import sys
from pathlib import Path
from PR.train import Trainer, KNNTrainer, XGBoostTrainer


def train_mlp(data_path, args):
    """Train MLP classifier."""
    print("\n" + "=" * 70)
    print("Training MLP (Multi-Layer Perceptron)")
    print("=" * 70)
    
    trainer = Trainer(
        data_path,
        test_size=args.test_size,
        seed=args.seed,
        batch_size=args.batch_size,
        lr=args.lr
    )
    
    trainer.train(epochs=args.epochs)
    accuracy = trainer.eval(show_plots=args.show_plots)
    
    return {'model': 'MLP', 'accuracy': accuracy}


def train_knn(data_path, args):
    """Train KNN classifier."""
    print("\n" + "=" * 70)
    print("Training KNN (K-Nearest Neighbors)")
    print("=" * 70)
    
    trainer = KNNTrainer(
        data_path,
        test_size=args.test_size,
        seed=args.seed,
        batch_size=args.batch_size,
        n_neighbors=args.neighbors,
        weights=args.knn_weights,
        metric=args.knn_metric,
        p=args.knn_p
    )
    
    trainer.train()
    accuracy = trainer.eval(show_plots=args.show_plots)
    
    return {'model': 'KNN', 'accuracy': accuracy}


def train_xgboost(data_path, args):
    """Train XGBoost classifier."""
    print("\n" + "=" * 70)
    print("Training XGBoost (Gradient Boosting)")
    print("=" * 70)
    
    trainer = XGBoostTrainer(
        data_path,
        test_size=args.test_size,
        seed=args.seed,
        batch_size=args.batch_size,
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        learning_rate=args.xgb_lr
    )
    
    trainer.train(verbose=args.verbose)
    accuracy = trainer.eval(show_plots=args.show_plots)
    
    if args.show_plots or args.feature_importance:
        importance = trainer.get_feature_importance()
        print("\nFeature Importance:")
        for i, imp in enumerate(importance):
            print(f"  Feature {i}: {imp:.4f}")
    
    return {'model': 'XGBoost', 'accuracy': accuracy}


def train_all(data_path, args):
    """Train all classifiers and compare."""
    print("\n" + "=" * 70)
    print("Training All Classifiers")
    print("=" * 70)
    
    results = []
    
    # Train each model
    results.append(train_mlp(data_path, args))
    results.append(train_knn(data_path, args))
    results.append(train_xgboost(data_path, args))
    
    # Print comparison
    print("\n" + "=" * 70)
    print("COMPARISON SUMMARY")
    print("=" * 70)
    print(f"{'Model':<15} {'Accuracy':<15}")
    print("-" * 70)
    for r in results:
        print(f"{r['model']:<15} {r['accuracy']:<15.4f}")
    
    best = max(results, key=lambda x: x['accuracy'])
    print("\n" + "-" * 70)
    print(f"Best Model: {best['model']} (Accuracy: {best['accuracy']:.4f})")
    print("=" * 70)
    
    return results


def main():
    parser = argparse.ArgumentParser(
        description='Train and evaluate machine learning classifiers',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Train MLP on iris dataset
  python main.py --data iris.csv --model mlp --epochs 80

  # Train KNN with 5 neighbors
  python main.py --data iris.csv --model knn --neighbors 5

  # Train XGBoost with custom parameters
  python main.py --data Pulsar.csv --model xgboost --n_estimators 200 --max_depth 8

  # Compare all models without plots (faster)
  python main.py --data iris.csv --model all --no-plots

  # Train with custom train/test split
  python main.py --data iris.csv --model mlp --test_size 0.3 --seed 123
        """
    )
    
    # Required arguments
    parser.add_argument('--data', '-d', type=str, required=True,
                        help='Path to CSV training data file')
    parser.add_argument('--model', '-m', type=str, 
                        choices=['mlp', 'knn', 'xgboost', 'all'], 
                        default='xgboost',
                        help='Model to train (default: xgboost)')
    
    # Common arguments
    parser.add_argument('--test_size', type=float, default=0.2,
                        help='Test set size ratio (default: 0.2)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed (default: 42)')
    parser.add_argument('--batch_size', type=int, default=16,
                        help='Batch size (default: 16)')
    parser.add_argument('--no-plots', action='store_true',
                        help='Disable visualization plots')
    parser.add_argument('--verbose', '-v', action='store_true',
                        help='Verbose output')
    
    # MLP specific arguments
    mlp_group = parser.add_argument_group('MLP options')
    mlp_group.add_argument('--epochs', type=int, default=10,
                           help='Number of training epochs (default: 10)')
    mlp_group.add_argument('--lr', type=float, default=1e-2,
                           help='Learning rate (default: 0.01)')
    
    # KNN specific arguments
    knn_group = parser.add_argument_group('KNN options')
    knn_group.add_argument('--neighbors', '-k', type=int, default=5,
                           help='Number of neighbors (default: 5)')
    knn_group.add_argument('--knn_weights', type=str, 
                           choices=['uniform', 'distance'], 
                           default='uniform',
                           help='Weight function (default: uniform)')
    knn_group.add_argument('--knn_metric', type=str, default='minkowski',
                           help='Distance metric (default: minkowski)')
    knn_group.add_argument('--knn_p', type=int, default=2,
                           help='Power parameter for Minkowski (default: 2)')
    
    # XGBoost specific arguments
    xgb_group = parser.add_argument_group('XGBoost options')
    xgb_group.add_argument('--n_estimators', type=int, default=100,
                           help='Number of boosting rounds (default: 100)')
    xgb_group.add_argument('--max_depth', type=int, default=6,
                           help='Maximum tree depth (default: 6)')
    xgb_group.add_argument('--xgb_lr', type=float, default=0.3,
                           help='XGBoost learning rate (default: 0.3)')
    xgb_group.add_argument('--feature_importance', action='store_true',
                           help='Show feature importance for XGBoost')
    
    args = parser.parse_args()
    
    # Set show_plots flag (inverse of no-plots)
    args.show_plots = not args.no_plots
    
    # Check if data file exists
    data_path = Path(args.data)
    if not data_path.exists():
        # Try relative to script directory
        script_dir = Path(__file__).parent
        data_path = script_dir / args.data
        if not data_path.exists():
            print(f"Error: Data file not found: {args.data}")
            print(f"Tried: {args.data} and {data_path}")
            sys.exit(1)
    
    data_path = str(data_path)
    print(f"Using dataset: {data_path}")
    
    # Train the specified model(s)
    if args.model == 'mlp':
        train_mlp(data_path, args)
    elif args.model == 'knn':
        train_knn(data_path, args)
    elif args.model == 'xgboost':
        train_xgboost(data_path, args)
    elif args.model == 'all':
        train_all(data_path, args)
    
    print("\nTraining completed successfully!")


if __name__ == "__main__":
    main()
