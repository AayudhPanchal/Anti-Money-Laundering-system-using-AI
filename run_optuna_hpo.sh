#!/bin/bash

# =============================================================================
# Optuna HPO Wrapper for GNN Training
# =============================================================================
# This wrapper script creates and submits a SLURM job for hyperparameter 
# optimization using Optuna. It supports all 5 GNN architectures: 
# GAT, RGCN, GINE, PNA, HYBRID
#
# Usage:
#   bash run_optuna_hpo.sh --model_type <MODEL> --classification_type <TYPE> [--n_trials <N>]
#
# Arguments:
#   --model_type             GNN model type (GAT, RGCN, GINE, PNA, HYBRID)
#   --classification_type    Task type (node, edge)
#   --n_trials              Number of Optuna trials [default: 100]
#
# Example:
#   bash run_optuna_hpo.sh --model_type GAT --classification_type node --n_trials 300
#
# Note: Autoencoder type and latent dimension are optimized as hyperparameters
# =============================================================================

# Define log function at the beginning
log() {
    echo "[$(date +'%Y-%m-%d %H:%M:%S')] $@"
}

# =============================================================================
# Parse Command Line Arguments
# =============================================================================

MODEL_TYPE=""
CLASSIFICATION_TYPE=""
N_TRIALS=100  # Default value

while [[ $# -gt 0 ]]; do
    case $1 in
        --model_type)
            MODEL_TYPE="$2"
            shift 2
            ;;
        --classification_type)
            CLASSIFICATION_TYPE="$2"
            shift 2
            ;;
        --n_trials)
            N_TRIALS="$2"
            shift 2
            ;;
        *)
            echo "Unknown parameter: $1"
            exit 1
            ;;
    esac
done

# =============================================================================
# Validate Required Parameters
# =============================================================================

if [[ -z "$MODEL_TYPE" || -z "$CLASSIFICATION_TYPE" ]]; then
    echo "Error: --model_type and --classification_type are required!"
    echo "Usage: bash $0 --model_type <MODEL> --classification_type <TYPE> [--n_trials <N>]"
    echo ""
    echo "Arguments:"
    echo "  --model_type             GNN model type (GAT, RGCN, GINE, PNA, HYBRID)"
    echo "  --classification_type    Task type (node, edge)"
    echo "  --n_trials              Number of Optuna trials [default: 100]"
    echo ""
    echo "Example:"
    echo "  bash $0 --model_type GAT --classification_type node --n_trials 300"
    echo ""
    echo "Note: Autoencoder type and latent dimension are optimized as hyperparameters"
    exit 1
fi

# Validate model type
case "$MODEL_TYPE" in
    "GAT"|"RGCN"|"GINE"|"PNA"|"HYBRID")
        log "Valid model type: $MODEL_TYPE"
        ;;
    *)
        echo "Error: Invalid model type '$MODEL_TYPE'. Must be one of: GAT, RGCN, GINE, PNA, HYBRID"
        exit 1
        ;;
esac

# Validate classification type
case "$CLASSIFICATION_TYPE" in
    "node"|"edge")
        log "Valid classification type: $CLASSIFICATION_TYPE"
        ;;
    *)
        echo "Error: Invalid classification type '$CLASSIFICATION_TYPE'. Must be: node or edge"
        exit 1
        ;;
esac

# Validate HYBRID model constraint
if [[ "$MODEL_TYPE" == "HYBRID" && "$CLASSIFICATION_TYPE" != "node" ]]; then
    echo "Error: HYBRID model only supports node classification. Use --classification_type node"
    exit 1
fi

# =============================================================================
# Create Output Directories
# =============================================================================

log "Creating output directories..."
mkdir -p ./optuna_logs
mkdir -p ./optuna_errors
mkdir -p ./optuna_models

# =============================================================================
# Determine Memory Requirements Based on Model Type
# =============================================================================

MEMORY_REQ="32G"  # Default memory

case "$MODEL_TYPE" in
    "HYBRID")
        MEMORY_REQ="40G"
        ;;
    "PNA")
        MEMORY_REQ="36G"
        ;;
esac

# =============================================================================
# Generate Job Name for Tracking
# =============================================================================

JOB_NAME="optuna_${MODEL_TYPE}_${CLASSIFICATION_TYPE}_t${N_TRIALS}"

# =============================================================================
# Create Temporary SLURM Script
# =============================================================================

TEMP_SCRIPT="temp_optuna_${JOB_NAME}.sh"

cat > $TEMP_SCRIPT << SCRIPT_END
#!/bin/bash
# --- Use the DETAILED name for job, output, and error files ---
#SBATCH --job-name=${JOB_NAME}
#SBATCH --output=./optuna_logs/optuna_${JOB_NAME}_%j.log
#SBATCH --error=./optuna_errors/optuna_${JOB_NAME}_%j.err
#---------------------------------------------------------------
#SBATCH --partition=gpu
#SBATCH --gres=shard:1
#SBATCH --nodelist=node1
#SBATCH --mem=${MEMORY_REQ}

log() {
    echo "[\$(date +'%Y-%m-%d %H:%M:%S')] \$@"
}

log "--- Starting Optuna HPO Job ---"
log "Configuration: ${JOB_NAME}"
log "Model Type: ${MODEL_TYPE}"
log "Classification Type: ${CLASSIFICATION_TYPE}"
log "Number of Trials: ${N_TRIALS}"
log "Memory Allocated: ${MEMORY_REQ}"

# --- CORRECT ENVIRONMENT SETUP ---
log "Loading Anaconda and CUDA modules..."
module load anaconda3-2024.2

log "Sourcing conda.sh to enable 'conda activate'..."
source /apps/compilers/anaconda3-24.2/etc/profile.d/conda.sh

log "Activating Conda environment 'gnn_venv'..."
conda activate gnn_venv

# --- MEMORY OPTIMIZATION ---
log "Setting CUDA memory management..."

# Model-specific memory optimization
if [[ "${MODEL_TYPE}" == "HYBRID" ]]; then
    log "Applying HYBRID-specific memory optimizations..."
    export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:64,expandable_segments:True,garbage_collection_threshold:0.6
    export CUDA_LAUNCH_BLOCKING=1
    export CUDA_CACHE_DISABLE=1
elif [[ "${MODEL_TYPE}" == "PNA" ]]; then
    log "Applying PNA-specific memory optimizations..."
    export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128,expandable_segments:True,garbage_collection_threshold:0.7
else
    log "Applying standard memory optimizations..."
    export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:256,expandable_segments:True
fi

export CUDA_VISIBLE_DEVICES=0

log "--- DIAGNOSTICS START ---"
log "1. Active Conda environment:"
echo \$CONDA_DEFAULT_ENV
log "2. Python executable path:"
which python
log "3. Loaded modules:"
module list
log "4. CUDA memory config:"
echo "PYTORCH_CUDA_ALLOC_CONF=\$PYTORCH_CUDA_ALLOC_CONF"
log "5. Model Type: ${MODEL_TYPE}"
log "6. Classification Type: ${CLASSIFICATION_TYPE}"
log "7. Number of Trials: ${N_TRIALS}"
log "8. Memory Allocated: ${MEMORY_REQ}"
log "--- DIAGNOSTICS END ---"

log "Running optuna_gnn_hpo.py..."
log "Current working directory: \$(pwd)"
log "Python version: \$(python --version)"
log "Python path: \$(which python)"

# Build the command
BASE_CMD="python optuna_gnn_hpo.py"
BASE_CMD="\$BASE_CMD --model_type ${MODEL_TYPE}"
BASE_CMD="\$BASE_CMD --classification_type ${CLASSIFICATION_TYPE}"
BASE_CMD="\$BASE_CMD --n_trials ${N_TRIALS}"

log "Executing command: \$BASE_CMD"

# Pre-execution validation for complex models
if [[ "${MODEL_TYPE}" == "HYBRID" || "${MODEL_TYPE}" == "PNA" ]]; then
    log "Complex model pre-execution checks:"
    log "  - GPU memory available: \$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 2>/dev/null || echo 'N/A') MB"
    log "  - Python torch version: \$(python -c 'import torch; print(torch.__version__)' 2>/dev/null || echo 'Not available')"
    log "  - PyTorch Geometric available: \$(python -c 'import torch_geometric; print(torch_geometric.__version__)' 2>/dev/null || echo 'Not available')"
    log "  - Optuna version: \$(python -c 'import optuna; print(optuna.__version__)' 2>/dev/null || echo 'Not available')"
fi

# Execute the optimization
\$BASE_CMD
EXIT_CODE=\$?

log "Python script exit code: \$EXIT_CODE"

if [ \$EXIT_CODE -eq 0 ]; then
    log "Optuna HPO completed successfully!"
elif [ \$EXIT_CODE -eq 124 ]; then
    log "ERROR: Optuna HPO timed out"
else
    log "ERROR: Optuna HPO failed with exit code: \$EXIT_CODE"
fi

# Post-execution cleanup for memory-intensive models
if [[ "${MODEL_TYPE}" == "HYBRID" || "${MODEL_TYPE}" == "PNA" ]]; then
    log "Performing post-execution memory cleanup..."
    python -c "import torch; torch.cuda.empty_cache(); print('CUDA cache cleared')" 2>/dev/null || echo "Cache cleanup skipped"
fi

log "--- Optuna HPO Job Finished ---"
SCRIPT_END

# =============================================================================
# Submit the Job
# =============================================================================

log "Submitting job with configuration: ${JOB_NAME}"
sbatch $TEMP_SCRIPT

# Store job submission info
echo "Job submitted successfully!"
echo "  -> Job name in queue: ${JOB_NAME}"
echo "  -> Log file:  ./optuna_logs/optuna_${JOB_NAME}_<job_id>.log"
echo "  -> Error file: ./optuna_errors/optuna_${JOB_NAME}_<job_id>.err"
echo "  -> Model type: ${MODEL_TYPE}"
echo "  -> Classification type: ${CLASSIFICATION_TYPE}"
echo "  -> Number of trials: ${N_TRIALS}"
echo "  -> Memory allocated: ${MEMORY_REQ}"

# Model-specific submission notes
case "$MODEL_TYPE" in
    "HYBRID")
        echo "  -> HYBRID model notes:"
        echo "     • Memory-optimized configuration applied (${MEMORY_REQ})"
        echo "     • Node classification only"
        echo "     • Monitor GPU memory usage closely"
        echo "     • Autoencoder type and latent dimension will be optimized"
        ;;
    "PNA")
        echo "  -> PNA model notes:"
        echo "     • High memory requirements (${MEMORY_REQ})"
        echo "     • Conservative batch sizes will be tested"
        echo "     • Autoencoder type and latent dimension will be optimized"
        ;;
    *)
        echo "  -> Notes:"
        echo "     • Autoencoder type and latent dimension will be optimized"
        echo "     • All architecture-specific hyperparameters will be tuned"
        ;;
esac

# Clean up temporary script
rm $TEMP_SCRIPT

echo "Temporary script cleaned up."
