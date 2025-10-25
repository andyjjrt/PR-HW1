#!/bin/bash
# Wrapper script to run main.py with uv

# Check if uv is available
if ! command -v uv &> /dev/null; then
    echo "Error: uv not found. Please install uv or activate your virtual environment."
    exit 1
fi

# Run main.py with all arguments
uv run python main.py "$@"
