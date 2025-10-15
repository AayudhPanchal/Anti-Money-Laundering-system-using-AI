#!/bin/bash

# This script generates and submits a Slurm job for training a GNN.
# It takes model and training parameters as command-line arguments.
# ---

# Parse command line arguments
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
        --autoencoder_type)
            AUTOENCODER_TYPE="$2"
            shift 2
            ;;
        --latent_dim)
            LATENT_DIM="$2"
            shift 2
            ;;
        --epochs)
            EPOCHS="$2"
            shift 2
            ;;
        --learning_rate)
            LEARNING_RATE="$2"
            shift 2
            ;;
        --hidden_dim)
            HIDDEN_DIM="$2"
            shift 2
            ;;
        --cv_folds)
            CV_FOLDS="$2"
            shift 2
            ;;
        --data_split_strategy)
            DATA_SPLIT_STRATEGY="$2"
            shift 2
            ;;
        --edge_batch_size)
            EDGE_BATCH_SIZE="$2"
            shift 2
            ;;
        --node_batch_size)
            NODE_BATCH_SIZE="$2"
            shift 2
            ;;
        # GAT specific parameters
        --gat_heads)
            GAT_HEADS="$2"
            shift 2
            ;;
        --gat_edge_updates)
            GAT_EDGE_UPDATES="$2"
            shift 2
            ;;
        # RGCN specific parameters
        --rgcn_num_relations)
            RGCN_NUM_RELATIONS="$2"
            shift 2
            ;;
        --rgcn_num_bases)
            RGCN_NUM_BASES="$2"
            shift 2
            ;;
        --rgcn_edge_updates)
            RGCN_EDGE_UPDATES="$2"
            shift 2
            ;;
        # GINE specific parameters
        --gine_edge_updates)
            GINE_EDGE_UPDATES="$2"
            shift 2
            ;;
        # PNA specific parameters
        --pna_aggregators)
            PNA_AGGREGATORS="$2"
            shift 2
            ;;
        --pna_scalers)
            PNA_SCALERS="$2"
            shift 2
            ;;
        --pna_edge_updates)
            PNA_EDGE_UPDATES="$2"
            shift 2
            ;;
        *)
            echo "Unknown parameter: $1"
            exit 1
            ;;
    esac
done

# Check required parameters (batch size parameters are optional and classification-specific)
if [[ -z "$MODEL_TYPE" || -z "$CLASSIFICATION_TYPE" || -z "$AUTOENCODER_TYPE" || -z "$LATENT_DIM" || -z "$EPOCHS" || -z "$LEARNING_RATE" || -z "$HIDDEN_DIM" || -z "$CV_FOLDS" || -z "$DATA_SPLIT_STRATEGY" ]]; then
    echo "Error: All core parameters are required!"
    echo "Required: --model_type, --classification_type, --autoencoder_type, --latent_dim, --epochs, --learning_rate, --hidden_dim, --cv_folds, --data_split_strategy"
    exit 1
fi

# Validate classification-specific batch size parameters
if [[ "$CLASSIFICATION_TYPE" == "edge" && -n "$NODE_BATCH_SIZE" ]]; then
    echo "Warning: --node_batch_size specified for edge classification. This parameter will be ignored."
fi

if [[ "$CLASSIFICATION_TYPE" == "node" && -n "$EDGE_BATCH_SIZE" ]]; then
    echo "Warning: --edge_batch_size specified for node classification. This parameter will be ignored."
fi

# Create output and error directories if they don't exist
mkdir -p ./outputs
mkdir -p ./errors

# Set default architecture-specific parameters if not provided
case "$MODEL_TYPE" in
    "GAT")
        GAT_HEADS=${GAT_HEADS:-4}
        GAT_EDGE_UPDATES=${GAT_EDGE_UPDATES:-True}
        ;;
    "RGCN")
        RGCN_NUM_RELATIONS=${RGCN_NUM_RELATIONS:-8}
        RGCN_NUM_BASES=${RGCN_NUM_BASES:-4}
        RGCN_EDGE_UPDATES=${RGCN_EDGE_UPDATES:-True}
        ;;
    "GINE")
        GINE_EDGE_UPDATES=${GINE_EDGE_UPDATES:-False}
        ;;
    "PNA")
        PNA_AGGREGATORS=${PNA_AGGREGATORS:-"mean,min,max,std"}
        PNA_SCALERS=${PNA_SCALERS:-"identity,amplification,attenuation"}
        PNA_EDGE_UPDATES=${PNA_EDGE_UPDATES:-True}
        ;;
esac

# Set default batch sizes and optimizer if not provided
# Very aggressive reduction for memory-constrained environments
BATCH_SIZE=""
if [[ "$CLASSIFICATION_TYPE" == "edge" ]]; then
    EDGE_BATCH_SIZE=${EDGE_BATCH_SIZE:-250}  # Reduced from 500 for extreme memory constraints
    BATCH_SIZE=$EDGE_BATCH_SIZE
else
    NODE_BATCH_SIZE=${NODE_BATCH_SIZE:-500}  # Reduced from 1000 for extreme memory constraints
    BATCH_SIZE=$NODE_BATCH_SIZE
fi

# Generate the single, detailed name for the job and log files with architecture-specific params
LR_CLEAN=$(echo "$LEARNING_RATE" | sed 's/\./_/g')
CONFIG_BASE="${MODEL_TYPE}_${CLASSIFICATION_TYPE}_${AUTOENCODER_TYPE}_${LATENT_DIM}d_e${EPOCHS}_lr${LR_CLEAN}_h${HIDDEN_DIM}_cv${CV_FOLDS}_${DATA_SPLIT_STRATEGY}_adam_bs${BATCH_SIZE}"

# Add architecture-specific parameters to config string
ARCH_PARAMS=""
case "$MODEL_TYPE" in
    "GAT")
        EU_VAL=$([ "$GAT_EDGE_UPDATES" = "True" ] && echo "1" || echo "0")
        ARCH_PARAMS="_h${GAT_HEADS}_eu${EU_VAL}"
        ;;
    "RGCN")
        EU_VAL=$([ "$RGCN_EDGE_UPDATES" = "True" ] && echo "1" || echo "0")
        ARCH_PARAMS="_rel${RGCN_NUM_RELATIONS}_b${RGCN_NUM_BASES}_eu${EU_VAL}"
        ;;
    "GINE")
        EU_VAL=$([ "$GINE_EDGE_UPDATES" = "True" ] && echo "1" || echo "0")
        ARCH_PARAMS="_eu${EU_VAL}"
        ;;
    "PNA")
        # Convert aggregators to abbreviations (e.g., "mean,min,max,std" -> "mmms")
        AGG_ABBREV=$(echo "$PNA_AGGREGATORS" | sed 's/mean/m/g; s/min/m/g; s/max/m/g; s/std/s/g; s/,//g')
        # Convert scalers to abbreviations (e.g., "identity,amplification,attenuation" -> "iaa")
        SCL_ABBREV=$(echo "$PNA_SCALERS" | sed 's/identity/i/g; s/amplification/a/g; s/attenuation/a/g; s/,//g')
        EU_VAL=$([ "$PNA_EDGE_UPDATES" = "True" ] && echo "1" || echo "0")
        ARCH_PARAMS="_ag${AGG_ABBREV}_sc${SCL_ABBREV}_eu${EU_VAL}"
        ;;
esac

CONFIG_STRING="${CONFIG_BASE}${ARCH_PARAMS}"

# Create temporary SLURM script
TEMP_SCRIPT="temp_slurm_${CONFIG_STRING}.sh"

cat > $TEMP_SCRIPT << SCRIPT_END
#!/bin/bash
# --- Use the DETAILED name for job, output, and error files ---
#SBATCH --job-name=${CONFIG_STRING}
#SBATCH --output=./outputs/updated_train_${CONFIG_STRING}_%j.log
#SBATCH --error=./errors/updated_train_${CONFIG_STRING}_%j.log
#---------------------------------------------------------------
#SBATCH --partition=gpu
#SBATCH --gres=shard:1
#SBATCH --nodelist=node1
#SBATCH --mem=32G

log() {
    echo "[\$(date +'%Y-%m-%d %H:%M:%S')] \$@"
}

log "--- Starting GNN Training Job ---"
log "Configuration: ${CONFIG_STRING}"

# --- CORRECT ENVIRONMENT SETUP ---
# This sequence is required to properly activate Conda and load GPU libraries in a Slurm job.
log "Loading Anaconda and CUDA modules..."
module load anaconda3-2024.2

log "Sourcing conda.sh to enable 'conda activate'..."
source /apps/compilers/anaconda3-24.2/etc/profile.d/conda.sh

log "Activating Conda environment 'gnn_venv'..."
conda activate gnn_venv
# -------------------------------

# --- DIAGNOSTIC COMMANDS ---
# This block helps confirm the environment is correct. You can remove it later.
# --- MEMORY OPTIMIZATION FOR MINI-BATCHING ---
log "Setting CUDA memory management for mini-batching..."
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128,expandable_segments:True
export CUDA_LAUNCH_BLOCKING=1
export CUDA_VISIBLE_DEVICES=0
# -----------------------------------------------

log "--- DIAGNOSTICS START ---"
log "1. Active Conda environment:"
echo \$CONDA_DEFAULT_ENV
log "2. Python executable path:"
which python
log "3. Loaded modules:"
module list
log "4. CUDA memory config:"
echo "PYTORCH_CUDA_ALLOC_CONF=\$PYTORCH_CUDA_ALLOC_CONF"
log "--- DIAGNOSTICS END ---"
# -----------------------------

log "Running updated_training.py..."
log "Current working directory: \$(pwd)"
log "Python version: \$(python --version)"
log "Python path: \$(which python)"

# Build the command dynamically based on model type and parameters
# Start with base command and all standard parameters
CMD="python updated_training.py --model_type ${MODEL_TYPE} --classification_type ${CLASSIFICATION_TYPE} --autoencoder_type ${AUTOENCODER_TYPE} --latent_dim ${LATENT_DIM} --epochs ${EPOCHS} --learning_rate ${LEARNING_RATE} --hidden_dim ${HIDDEN_DIM} --cv_folds ${CV_FOLDS} --data_split_strategy ${DATA_SPLIT_STRATEGY}"

# Add batch size parameters based on classification type
if [[ "${CLASSIFICATION_TYPE}" = "edge" && -n "${EDGE_BATCH_SIZE}" ]]; then
    CMD="\$CMD --edge_batch_size ${EDGE_BATCH_SIZE}"
fi
if [[ "${CLASSIFICATION_TYPE}" = "node" && -n "${NODE_BATCH_SIZE}" ]]; then
    CMD="\$CMD --node_batch_size ${NODE_BATCH_SIZE}"
fi

# Add architecture-specific parameters
case "${MODEL_TYPE}" in
    "GAT")
        CMD="\$CMD --gat_heads ${GAT_HEADS} --gat_edge_updates ${GAT_EDGE_UPDATES}"
        ;;
    "RGCN")
        CMD="\$CMD --rgcn_num_relations ${RGCN_NUM_RELATIONS} --rgcn_num_bases ${RGCN_NUM_BASES} --rgcn_edge_updates ${RGCN_EDGE_UPDATES}"
        ;;
    "GINE")
        CMD="\$CMD --gine_edge_updates ${GINE_EDGE_UPDATES}"
        ;;
    "PNA")
        CMD="\$CMD --pna_aggregators ${PNA_AGGREGATORS} --pna_scalers ${PNA_SCALERS} --pna_edge_updates ${PNA_EDGE_UPDATES}"
        ;;
esac

# Execute the command
log "Executing command: \$CMD"

# Try direct execution first to check if it's a command building issue
log "Trying direct python execution..."
python --version
log "Python version check completed"

log "Checking if training.py exists..."
ls -la training.py
log "File check completed"

# Now execute the full command with error capturing
log "About to execute: \$CMD"
eval \$CMD 2>&1
PYTHON_EXIT_CODE=\$?
log "Python script exit code: \$PYTHON_EXIT_CODE"

EXIT_CODE=\$PYTHON_EXIT_CODE

if [ \$EXIT_CODE -eq 0 ]; then
    log "Training script completed successfully!"
else
    log "ERROR: Training script failed with exit code: \$EXIT_CODE"
fi

log "--- Job Finished ---"
SCRIPT_END

# Submit the job
sbatch $TEMP_SCRIPT

# Clean up temporary script
rm $TEMP_SCRIPT

echo "Job submitted successfully!"
echo "  -> Job name in queue: ${CONFIG_STRING}"
echo "  -> Log files prefix:  train_${CONFIG_STRING}"