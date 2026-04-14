#!/bin/bash

# Configuration
PYTHON_ENV=".venv/bin/python" # Can be just "python" if activated
SCRIPT="analyze_out.py"

# The target memory systems you want to evaluate
MODELS=("memOS")

for MODEL in "${MODELS[@]}"; do
    RESULTS_DIR="out/${MODEL}"
    OUTPUT_DIR="analysis/${MODEL}/0.3threshold"

    echo "=========================================================="
    echo "Running analysis for [ ${MODEL} ]"
    echo "  > Results Dir : ${RESULTS_DIR}"
    echo "  > Output Dir  : ${OUTPUT_DIR}"
    echo "=========================================================="

    if [ ! -d "${RESULTS_DIR}" ]; then
        echo "Warning: Results directory '${RESULTS_DIR}' does not exist. Skipping."
        echo ""
        continue
    fi

    # Create output directory
    mkdir -p "${OUTPUT_DIR}"

    # Run the Python script with custom arguments (prefix follows the system logic e.g., 'mem0g_...json')
    $PYTHON_ENV $SCRIPT \
        --results_dir "${RESULTS_DIR}" \
        --output_dir "${OUTPUT_DIR}" \
        --prefix "${MODEL}"

    echo "Analysis for ${MODEL} completed."
    echo ""
done

echo "All evaluations finished!"
