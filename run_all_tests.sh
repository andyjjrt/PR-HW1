#!/bin/bash
# run_all_tests.sh - Automated test execution for datasets 545, 572, 53, 186

echo "=========================================="
echo "Starting Automated Test Suite"
echo "Datasets: 545, 572, 53, 186"
echo "=========================================="
echo ""

# Phase 1: Baseline with 10-fold Cross-Validation
echo "=========================================="
echo "PHASE 1: Baseline Performance (10-fold CV)"
echo "=========================================="
for dataset in 545 572 53 186; do
    echo ""
    echo ">>> Running baseline 10-fold CV tests for dataset $dataset..."
    uv run python main.py --id $dataset --model all --cross_val_folds 10
    echo ">>> Completed dataset $dataset baseline"
    echo ""
done

echo ""
echo "=========================================="
echo "PHASE 2: Hyperparameter Tuning"
echo "=========================================="
for dataset in 545 572 53 186; do
    for model in mlp knn svm; do
        echo ""
        echo ">>> Tuning $model for dataset $dataset..."
        uv run python main.py --id $dataset --model $model --hyperparameter-tuning
        echo ">>> Completed $model tuning for dataset $dataset"
        echo ""
    done
done

echo ""
echo "=========================================="
echo "PHASE 3: Sample Size Analysis"
echo "=========================================="
for dataset in 545 572 53 186; do
    echo ""
    echo ">>> Sample size analysis for dataset $dataset..."
    uv run python main.py --id $dataset --sample-size-analysis
    echo ">>> Completed sample size analysis for dataset $dataset"
    echo ""
done

echo ""
echo "=========================================="
echo "All Tests Completed!"
echo "=========================================="
echo "Results are ready for compilation into RESULT.md"
