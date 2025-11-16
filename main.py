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
import os
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from PR.train import MLPTrainer, KNNTrainer, SVMTrainer, LDATrainer
from PR.dataset import DatasetLoader
import numpy as np


def train_mlp(dataset_id, args):
    """Train MLP classifier."""
    print("\n" + "=" * 70)
    print("Training MLP (Multi-Layer Perceptron)")
    print("=" * 70)

    trainer = MLPTrainer(
        dataset_id,
        test_size=args.test_size,
        seed=args.seed,
        cross_val_folds=args.cross_val_folds,
        max_iter=args.epochs,
        lr=args.lr,
    )

    if args.hyperparameter_tuning:
        print("Running hyperparameter tuning for MLP...")
        trainer.tune_hyperparameters()
    else:
        trainer.train()

    accuracy = trainer.eval(show_plots=args.show_plots)

    return {"model": "MLP", "accuracy": accuracy}


def train_knn(dataset_id, args):
    """Train KNN classifier."""
    print("\n" + "=" * 70)
    print("Training KNN (K-Nearest Neighbors)")
    print("=" * 70)

    trainer = KNNTrainer(
        dataset_id,
        test_size=args.test_size,
        seed=args.seed,
        cross_val_folds=args.cross_val_folds,
        n_neighbors=args.neighbors,
        weights=args.knn_weights,
        metric=args.knn_metric,
        p=args.knn_p,
    )

    if args.hyperparameter_tuning:
        print("Running hyperparameter tuning for KNN...")
        trainer.tune_hyperparameters()
    else:
        trainer.train()

    accuracy = trainer.eval(show_plots=args.show_plots)

    return {"model": "KNN", "accuracy": accuracy}


def train_svm(dataset_id, args):
    """Train SVM classifier."""
    print("\n" + "=" * 70)
    print("Training SVM (Support Vector Machine)")
    print("=" * 70)

    trainer = SVMTrainer(
        dataset_id,
        test_size=args.test_size,
        seed=args.seed,
        cross_val_folds=args.cross_val_folds,
        C=args.svm_c,
        kernel=args.svm_kernel,
        gamma=args.svm_gamma,
    )

    if args.hyperparameter_tuning:
        print("Running hyperparameter tuning for SVM...")
        trainer.tune_hyperparameters()
    else:
        trainer.train(verbose=args.verbose)

    accuracy = trainer.eval(show_plots=args.show_plots)

    if args.show_plots or args.feature_importance:
        importance = trainer.get_feature_importance()
        if importance is not None:
            print("\nFeature Importance:")
            for i, imp in enumerate(importance):
                print(f"  Feature {i}: {imp:.4f}")

    return {"model": "SVM", "accuracy": accuracy}


def train_lda(dataset_id, args):
    """Train LDA classifier."""
    print("\n" + "=" * 70)
    print("Training LDA (Linear Discriminant Analysis)")
    print("=" * 70)

    trainer = LDATrainer(
        dataset_id,
        test_size=args.test_size,
        seed=args.seed,
        cross_val_folds=args.cross_val_folds,
    )

    trainer.train()
    accuracy = trainer.eval(show_plots=args.show_plots)

    return {"model": "LDA", "accuracy": accuracy}



def train_all(dataset_id, args):
    """Train all classifiers and compare."""
    print("\n" + "=" * 70)
    print("Training All Classifiers")
    print("=" * 70)

    results = []

    # Train each model
    results.append(train_mlp(dataset_id, args))
    results.append(train_knn(dataset_id, args))
    results.append(train_svm(dataset_id, args))
    results.append(train_lda(dataset_id, args))

    # Print comparison
    print("\n" + "=" * 70)
    print("COMPARISON SUMMARY")
    print("=" * 70)
    print(f"{'Model':<15} {'Accuracy':<15}")
    print("-" * 70)
    for r in results:
        print(f"{r['model']:<15} {r['accuracy']:<15.4f}")

    best = max(results, key=lambda x: x["accuracy"])
    print("\n" + "-" * 70)
    print(f"Best Model: {best['model']} (Accuracy: {best['accuracy']:.4f})")
    print("=" * 70)

    return results


def sample_size_analysis(dataset_id, args):
    """Analyze performance with varying training sample sizes."""
    print("\n" + "=" * 70)
    print("Training Sample Size Analysis")
    print("=" * 70)

    results = {"MLP": [], "KNN": [], "SVM": []}

    for subset_percent in args.training_subsets:
        print(f"\n----- Training with {subset_percent * 100}% of the data -----")

        # Create a temporary loader and modify its training data
        temp_loader = DatasetLoader(dataset_id, args.test_size, args.seed)

        n_samples = int(len(temp_loader.X_train) * subset_percent)

        temp_loader.X_train = temp_loader.X_train[:n_samples]
        temp_loader.y_train = temp_loader.y_train[:n_samples]

        # Train MLP
        mlp_trainer = MLPTrainer(dataset_id, args.test_size, args.seed)
        mlp_trainer.set_experiment_name(
            f"MLP_sample_size_{int(subset_percent * 100)}pct"
        )
        mlp_trainer.loader = temp_loader
        mlp_trainer.train()
        mlp_accuracy = mlp_trainer.eval(show_plots=args.show_plots)
        results["MLP"].append(mlp_accuracy)

        # Train KNN
        knn_trainer = KNNTrainer(dataset_id, args.test_size, args.seed)
        knn_trainer.set_experiment_name(
            f"KNN_sample_size_{int(subset_percent * 100)}pct"
        )
        knn_trainer.loader = temp_loader
        knn_trainer.train()
        knn_accuracy = knn_trainer.eval(show_plots=args.show_plots)
        results["KNN"].append(knn_accuracy)

        # Train SVM
        svm_trainer = SVMTrainer(dataset_id, args.test_size, args.seed)
        svm_trainer.set_experiment_name(
            f"SVM_sample_size_{int(subset_percent * 100)}pct"
        )
        svm_trainer.loader = temp_loader
        svm_trainer.train()
        svm_accuracy = svm_trainer.eval(show_plots=args.show_plots)
        results["SVM"].append(svm_accuracy)

    # Print summary table
    print("\n" + "=" * 70)
    print("SAMPLE SIZE ANALYSIS SUMMARY")
    print("=" * 70)
    header = f"{'Subset %':<15}" + "".join([f"{model:<15}" for model in results.keys()])
    print(header)
    print("-" * 70)

    for i, subset in enumerate(args.training_subsets):
        row = f"{subset * 100:<15.0f}"
        row += "".join([f"{results[model][i]:<15.4f}" for model in results.keys()])
        print(row)
    print("=" * 70)


def determine_pca_components(loader, variance_threshold=0.95):
    """
    Determines the number of PCA components needed to explain a certain amount of variance.
    """
    print(f"\nDetermining PCA components for {variance_threshold * 100}% variance...")
    
    pca = PCA()
    pca.fit(loader.X_train)
    
    cumulative_variance = np.cumsum(pca.explained_variance_ratio_)
    n_components = np.argmax(cumulative_variance >= variance_threshold) + 1
    
    print(f"Number of components to explain {variance_threshold * 100}% variance: {n_components}")
    
    # Plot cumulative explained variance
    plt.figure(figsize=(8, 5))
    plt.plot(range(1, len(cumulative_variance) + 1), cumulative_variance, marker='o', linestyle='--')
    plt.xlabel("Number of Components")
    plt.ylabel("Cumulative Explained Variance")
    plt.title("PCA Explained Variance")
    plt.axhline(y=variance_threshold, color='r', linestyle='-')
    plt.axvline(x=n_components, color='g', linestyle='-')
    plt.grid(True)
    
    # Save the plot
    output_dir = os.path.join("results", str(loader.dataset_id), "PCA_n_components_" + str(n_components))
    os.makedirs(output_dir, exist_ok=True)
    plot_path = os.path.join(output_dir, "pca_explained_variance.png")
    plt.savefig(plot_path)
    print(f"Explained variance plot saved to: {plot_path}")
    plt.show()
    
    return n_components


def pca_analysis(dataset_id, args):
    """Analyze performance with PCA."""
    print("\n" + "=" * 70)
    print("PCA Analysis")
    print("=" * 70)

    results = {"MLP": [], "KNN": [], "SVM": []}
    
    for n_components in args.pca_n_components:
        print(f"\n----- Running PCA with {n_components} components -----")

        # Create a temporary loader and modify its training data
        temp_loader = DatasetLoader(dataset_id, args.test_size, args.seed)

        # Apply PCA
        from sklearn.decomposition import PCA
        
        pca = PCA(n_components=n_components)
        
        temp_loader.X_train = pca.fit_transform(temp_loader.X_train)
        temp_loader.X_test = pca.transform(temp_loader.X_test)

        # Train MLP
        mlp_trainer = MLPTrainer(dataset_id, args.test_size, args.seed)
        mlp_trainer.set_experiment_name(
            f"MLP_pca_{n_components}_components"
        )
        mlp_trainer.loader = temp_loader
        mlp_trainer.train()
        mlp_accuracy = mlp_trainer.eval(show_plots=args.show_plots)
        results["MLP"].append(mlp_accuracy)

        # Train KNN
        knn_trainer = KNNTrainer(dataset_id, args.test_size, args.seed)
        knn_trainer.set_experiment_name(
            f"KNN_pca_{n_components}_components"
        )
        knn_trainer.loader = temp_loader
        knn_trainer.train()
        knn_accuracy = knn_trainer.eval(show_plots=args.show_plots)
        results["KNN"].append(knn_accuracy)

        # Train SVM
        svm_trainer = SVMTrainer(dataset_id, args.test_size, args.seed)
        svm_trainer.set_experiment_name(
            f"SVM_pca_{n_components}_components"
        )
        svm_trainer.loader = temp_loader
        svm_trainer.train()
        svm_accuracy = svm_trainer.eval(show_plots=args.show_plots)
        results["SVM"].append(svm_accuracy)

    # Print summary table
    print("\n" + "=" * 70)
    print("PCA ANALYSIS SUMMARY")
    print("=" * 70)
    header = f"{'N Components':<15}" + "".join([f"{model:<15}" for model in results.keys()])
    print(header)
    print("-" * 70)

    for i, n_components in enumerate(args.pca_n_components):
        row = f"{n_components:<15}"
        row += "".join([f"{results[model][i]:<15.4f}" for model in results.keys()])
        print(row)
    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(
        description="Train and evaluate machine learning classifiers",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Train MLP on Iris dataset (ID 53)
  python main.py --id 53 --model mlp --epochs 80

  # Train KNN with 5 neighbors on the Wine dataset (ID 109)
  python main.py --id 109 --model knn --neighbors 5

  # Train SVM with custom parameters on the Breast Cancer Wisconsin dataset (ID 17)
  python main.py --id 17 --model svm --svm_c 1.0 --svm_kernel rbf

  # Compare all models on the Abalone dataset (ID 1)
  python main.py --id 1 --model all --no-plots
  
  # Run hyperparameter tuning for SVM on the Wine dataset
  python main.py --id 109 --model svm --hyperparameter-tuning
  
  # Run sample size analysis on the Wine dataset
  python main.py --id 109 --sample-size-analysis

  # Run PCA analysis on the Wine dataset
  python main.py --id 109 --pca-analysis --pca-n-components 2 5 10
  
  # Run PCA experiment with variance threshold on the Wine dataset
  python main.py --id 109 --pca-analysis --pca-variance-threshold 0.95
        """,
    )

    # Required arguments
    parser.add_argument(
        "--id", type=int, required=True, help="Dataset ID from the UCI repository"
    )
    parser.add_argument(
        "--model",
        "-m",
        type=str,
        choices=["mlp", "knn", "svm", "lda", "all"],
        default="svm",
        help="Model to train (default: svm)",
    )

    # Common arguments
    parser.add_argument(
        "--test_size",
        type=float,
        default=0.2,
        help="Test set size ratio (default: 0.2)",
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Random seed (default: 42)"
    )
    parser.add_argument(
        "--cross_val_folds",
        type=int,
        default=0,
        help="Number of cross-validation folds (default: 0)",
    )
    parser.add_argument(
        "--no-plots", action="store_true", help="Disable visualization plots"
    )
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose output")

    # Experiment control
    parser.add_argument(
        "--hyperparameter-tuning",
        action="store_true",
        help="Run hyperparameter tuning instead of single training.",
    )
    parser.add_argument(
        "--sample-size-analysis", action="store_true", help="Run sample size analysis."
    )
    parser.add_argument(
        "--training_subsets",
        type=float,
        nargs="+",
        default=[0.25, 0.5, 0.75, 1.0],
        help="Subsets of training data for sample size analysis.",
    )
    parser.add_argument(
        "--pca-analysis", action="store_true", help="Run PCA analysis."
    )
    parser.add_argument(
        "--pca-n-components",
        type=int,
        nargs="+",
        default=[2, 5, 10],
        help="Number of PCA components for analysis.",
    )
    parser.add_argument(
        "--pca-variance-threshold",
        type=float,
        help="Determine PCA components for a given variance threshold (e.g., 0.95).",
    )

    # MLP specific arguments
    mlp_group = parser.add_argument_group("MLP options")
    mlp_group.add_argument(
        "--epochs",
        type=int,
        default=200,
        help="Number of training epochs (default: 200)",
    )
    mlp_group.add_argument(
        "--lr", type=float, default=1e-3, help="Learning rate (default: 0.001)"
    )

    # KNN specific arguments
    knn_group = parser.add_argument_group("KNN options")
    knn_group.add_argument(
        "--neighbors",
        "-k",
        type=int,
        default=5,
        help="Number of neighbors (default: 5)",
    )
    knn_group.add_argument(
        "--knn_weights",
        type=str,
        choices=["uniform", "distance"],
        default="uniform",
        help="Weight function (default: uniform)",
    )
    knn_group.add_argument(
        "--knn_metric",
        type=str,
        default="minkowski",
        help="Distance metric (default: minkowski)",
    )
    knn_group.add_argument(
        "--knn_p",
        type=int,
        default=2,
        help="Power parameter for Minkowski (default: 2)",
    )

    # SVM specific arguments
    svm_group = parser.add_argument_group("SVM options")
    svm_group.add_argument(
        "--svm_c",
        type=float,
        default=1.0,
        help="SVM regularization parameter (default: 1.0)",
    )
    svm_group.add_argument(
        "--svm_kernel",
        type=str,
        default="rbf",
        choices=["linear", "poly", "rbf", "sigmoid"],
        help="SVM kernel type (default: rbf)",
    )
    svm_group.add_argument(
        "--svm_gamma",
        type=str,
        default="scale",
        help="SVM kernel coefficient (default: scale)",
    )
    svm_group.add_argument(
        "--feature_importance",
        action="store_true",
        help="Show feature importance for SVM",
    )

    args = parser.parse_args()

    # Set show_plots flag (inverse of no-plots)
    args.show_plots = not args.no_plots

    dataset_id = args.id
    print(f"Using dataset ID: {dataset_id}")

    if args.show_plots:
        loader = DatasetLoader(dataset_id, test_size=args.test_size, seed=args.seed)
        loader.plot_distribution()

    if args.pca_variance_threshold:
        loader = DatasetLoader(dataset_id, test_size=args.test_size, seed=args.seed)
        determine_pca_components(loader, args.pca_variance_threshold)
    elif args.sample_size_analysis:
        sample_size_analysis(dataset_id, args)
    elif args.pca_analysis:
        pca_analysis(dataset_id, args)
    elif args.model == "mlp":
        train_mlp(dataset_id, args)
    elif args.model == "knn":
        train_knn(dataset_id, args)
    elif args.model == "svm":
        train_svm(dataset_id, args)
    elif args.model == "lda":
        train_lda(dataset_id, args)
    elif args.model == "all":
        train_all(dataset_id, args)

    print("\nTraining completed successfully!")



if __name__ == "__main__":
    main()
