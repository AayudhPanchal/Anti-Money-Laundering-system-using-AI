#!/bin/bash

# Define log function at the beginning
log() {
    echo "[$(date +'%Y-%m-%d %H:%M:%S')] $@"
}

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
        # HYBRID specific parameters
        --hybrid_heads)
            HYBRID_HEADS="$2"
            shift 2
            ;;
        --hybrid_num_relations)
            HYBRID_NUM_RELATIONS="$2"
            shift 2
            ;;
        --hybrid_temporal_attention)
            HYBRID_TEMPORAL_ATTENTION="$2"
            shift 2
            ;;
        --hybrid_projection_layers)
            HYBRID_PROJECTION_LAYERS="$2"
            shift 2
            ;;
        *)
            echo "Unknown parameter: $1"
            exit 1
            ;;
    esac
done

# Check required parameters
if [[ -z "$MODEL_TYPE" || -z "$CLASSIFICATION_TYPE" || -z "$AUTOENCODER_TYPE" || -z "$LATENT_DIM" || -z "$EPOCHS" || -z "$LEARNING_RATE" || -z "$HIDDEN_DIM" || -z "$CV_FOLDS" || -z "$DATA_SPLIT_STRATEGY" ]]; then
    echo "Error: All core parameters are required!"
    echo "Required: --model_type, --classification_type, --autoencoder_type, --latent_dim, --epochs, --learning_rate, --hidden_dim, --cv_folds, --data_split_strategy"
    exit 1
fi

# Validate model_type includes HYBRID
case "$MODEL_TYPE" in
    "GAT"|"RGCN"|"GINE"|"PNA"|"HYBRID")
        echo "Valid model type: $MODEL_TYPE"
        ;;
    *)
        echo "Error: Invalid model type '$MODEL_TYPE'. Must be one of: GAT, RGCN, GINE, PNA, HYBRID"
        exit 1
        ;;
esac

# Validate HYBRID model is only used for node classification
if [[ "$MODEL_TYPE" == "HYBRID" && "$CLASSIFICATION_TYPE" != "node" ]]; then
    echo "Error: HYBRID model only supports node classification. Use --classification_type node"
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
    "HYBRID")
        # HYBRID model defaults with memory-conscious settings
        HYBRID_HEADS=${HYBRID_HEADS:-4}
        HYBRID_NUM_RELATIONS=${HYBRID_NUM_RELATIONS:-8}
        HYBRID_TEMPORAL_ATTENTION=${HYBRID_TEMPORAL_ATTENTION:-True}
        HYBRID_PROJECTION_LAYERS=${HYBRID_PROJECTION_LAYERS:-2}
        
        echo "HYBRID model configuration:"
        echo "  - Heads: $HYBRID_HEADS"
        echo "  - Relations: $HYBRID_NUM_RELATIONS"
        echo "  - Temporal Attention: $HYBRID_TEMPORAL_ATTENTION"
        echo "  - Projection Layers: $HYBRID_PROJECTION_LAYERS"
        echo "  - Hidden Dim: $HIDDEN_DIM"
        echo "  - Batch Size: $NODE_BATCH_SIZE"
        ;;
esac

# Set default batch sizes if not provided and determine memory requirements
BATCH_SIZE=""
MEMORY_REQ="32G"  # Default memory

if [[ "$CLASSIFICATION_TYPE" == "edge" ]]; then
    # Special handling for HYBRID (which doesn't support edge classification)
    if [[ "$MODEL_TYPE" == "HYBRID" ]]; then
        echo "Error: HYBRID model does not support edge classification"
        exit 1
    fi
    
    # Memory-conscious edge batch sizes
    if [[ "$MODEL_TYPE" == "PNA" ]]; then
        EDGE_BATCH_SIZE=${EDGE_BATCH_SIZE:-128}  # Very conservative for PNA edge
        MEMORY_REQ="36G"
    else
        EDGE_BATCH_SIZE=${EDGE_BATCH_SIZE:-256}  # Reduced for memory constraints
    fi
    BATCH_SIZE=$EDGE_BATCH_SIZE
else
    # Node classification batch sizes
    if [[ "$MODEL_TYPE" == "HYBRID" ]]; then
        NODE_BATCH_SIZE=${NODE_BATCH_SIZE:-256}  # Conservative for HYBRID complexity
        MEMORY_REQ="40G"
    elif [[ "$MODEL_TYPE" == "PNA" ]]; then
        NODE_BATCH_SIZE=${NODE_BATCH_SIZE:-512}  # Moderate for PNA
        MEMORY_REQ="36G"
    else
        NODE_BATCH_SIZE=${NODE_BATCH_SIZE:-1024}  # Standard for other models
    fi
    BATCH_SIZE=$NODE_BATCH_SIZE
fi

# Generate the detailed name for the job and log files with architecture-specific params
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
    "HYBRID")
        TA_VAL=$([ "$HYBRID_TEMPORAL_ATTENTION" = "True" ] && echo "1" || echo "0")
        ARCH_PARAMS="_h${HYBRID_HEADS}_rel${HYBRID_NUM_RELATIONS}_ta${TA_VAL}_proj${HYBRID_PROJECTION_LAYERS}"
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
#SBATCH --mem=${MEMORY_REQ}

log() {
    echo "[\$(date +'%Y-%m-%d %H:%M:%S')] \$@"
}

log "--- Starting GNN Training Job ---"
log "Configuration: ${CONFIG_STRING}"
log "Model Type: ${MODEL_TYPE}"
log "Memory Allocated: ${MEMORY_REQ}"

# --- CORRECT ENVIRONMENT SETUP ---
log "Loading Anaconda and CUDA modules..."
module load anaconda3-2024.2

log "Sourcing conda.sh to enable 'conda activate'..."
source /apps/compilers/anaconda3-24.2/etc/profile.d/conda.sh

log "Activating Conda environment 'gnn_venv'..."
conda activate gnn_venv

# --- MEMORY OPTIMIZATION FOR MINI-BATCHING ---
log "Setting CUDA memory management for mini-batching..."

# Model-specific memory optimization
if [[ "${MODEL_TYPE}" == "HYBRID" ]]; then
    log "Applying HYBRID-specific memory optimizations..."
    export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:64,expandable_segments:True,garbage_collection_threshold:0.6
    export CUDA_LAUNCH_BLOCKING=1
    export CUDA_CACHE_DISABLE=1  # Disable CUDA kernel cache for memory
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
log "7. Batch Size: ${BATCH_SIZE}"
log "8. Memory Allocated: ${MEMORY_REQ}"
log "--- DIAGNOSTICS END ---"

log "Running updated_training.py..."
log "Current working directory: \$(pwd)"
log "Python version: \$(python --version)"
log "Python path: \$(which python)"

# Build the command dynamically based on model type and parameters
BASE_CMD="python updated_training.py"
BASE_CMD="\$BASE_CMD --model_type ${MODEL_TYPE}"
BASE_CMD="\$BASE_CMD --classification_type ${CLASSIFICATION_TYPE}"
BASE_CMD="\$BASE_CMD --autoencoder_type ${AUTOENCODER_TYPE}"
BASE_CMD="\$BASE_CMD --latent_dim ${LATENT_DIM}"
BASE_CMD="\$BASE_CMD --epochs ${EPOCHS}"
BASE_CMD="\$BASE_CMD --learning_rate ${LEARNING_RATE}"
BASE_CMD="\$BASE_CMD --hidden_dim ${HIDDEN_DIM}"
BASE_CMD="\$BASE_CMD --cv_folds ${CV_FOLDS}"
BASE_CMD="\$BASE_CMD --data_split_strategy ${DATA_SPLIT_STRATEGY}"

# Add batch size parameters based on classification type
if [[ "${CLASSIFICATION_TYPE}" = "edge" && -n "${EDGE_BATCH_SIZE}" ]]; then
    BASE_CMD="\$BASE_CMD --edge_batch_size ${EDGE_BATCH_SIZE}"
fi
if [[ "${CLASSIFICATION_TYPE}" = "node" && -n "${NODE_BATCH_SIZE}" ]]; then
    BASE_CMD="\$BASE_CMD --node_batch_size ${NODE_BATCH_SIZE}"
fi

# Add architecture-specific parameters
case "${MODEL_TYPE}" in
    "GAT")
        BASE_CMD="\$BASE_CMD --gat_heads ${GAT_HEADS} --gat_edge_updates ${GAT_EDGE_UPDATES}"
        ;;
    "RGCN")
        BASE_CMD="\$BASE_CMD --rgcn_num_relations ${RGCN_NUM_RELATIONS} --rgcn_num_bases ${RGCN_NUM_BASES} --rgcn_edge_updates ${RGCN_EDGE_UPDATES}"
        ;;
    "GINE")
        BASE_CMD="\$BASE_CMD --gine_edge_updates ${GINE_EDGE_UPDATES}"
        ;;
    "PNA")
        BASE_CMD="\$BASE_CMD --pna_aggregators '${PNA_AGGREGATORS}' --pna_scalers '${PNA_SCALERS}' --pna_edge_updates ${PNA_EDGE_UPDATES}"
        ;;
    "HYBRID")
        BASE_CMD="\$BASE_CMD --hybrid_heads ${HYBRID_HEADS} --hybrid_num_relations ${HYBRID_NUM_RELATIONS} --hybrid_temporal_attention ${HYBRID_TEMPORAL_ATTENTION} --hybrid_projection_layers ${HYBRID_PROJECTION_LAYERS}"
        ;;
esac

log "Executing command: \$BASE_CMD"

# Pre-execution validation for HYBRID model
if [[ "${MODEL_TYPE}" == "HYBRID" ]]; then
    log "HYBRID model pre-execution checks:"
    log "  - GPU memory available: \$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 2>/dev/null || echo 'N/A') MB"
    log "  - Python torch version: \$(python -c 'import torch; print(torch.__version__)' 2>/dev/null || echo 'Not available')"
    log "  - PyTorch Geometric available: \$(python -c 'import torch_geometric; print(torch_geometric.__version__)' 2>/dev/null || echo 'Not available')"
fi

# Execute directly without timeout wrapper initially to debug
if [[ "${MODEL_TYPE}" == "HYBRID" || "${MODEL_TYPE}" == "PNA" ]]; then
    log "Executing with extended timeout for complex model..."
    \$BASE_CMD
    EXIT_CODE=\$?
else
    log "Executing with standard timeout..."
    \$BASE_CMD
    EXIT_CODE=\$?
fi

log "Python script exit code: \$EXIT_CODE"

if [ \$EXIT_CODE -eq 0 ]; then
    log "Training script completed successfully!"
elif [ \$EXIT_CODE -eq 124 ]; then
    log "ERROR: Training script timed out"
else
    log "ERROR: Training script failed with exit code: \$EXIT_CODE"
fi

# Post-execution cleanup for memory-intensive models
if [[ "${MODEL_TYPE}" == "HYBRID" || "${MODEL_TYPE}" == "PNA" ]]; then
    log "Performing post-execution memory cleanup..."
    python -c "import torch; torch.cuda.empty_cache(); print('CUDA cache cleared')" 2>/dev/null || echo "Cache cleanup skipped"
fi

log "--- Job Finished ---"
SCRIPT_END

# Submit the job
log "Submitting job with configuration: ${CONFIG_STRING}"
sbatch $TEMP_SCRIPT

# Store job submission info
echo "Job submitted successfully!"
echo "  -> Job name in queue: ${CONFIG_STRING}"
echo "  -> Log files prefix:  updated_train_${CONFIG_STRING}"
echo "  -> Model type: ${MODEL_TYPE}"
echo "  -> Classification type: ${CLASSIFICATION_TYPE}"
echo "  -> Batch size: ${BATCH_SIZE}"
echo "  -> Memory allocated: ${MEMORY_REQ}"

# Model-specific submission notes
case "$MODEL_TYPE" in
    "HYBRID")
        echo "  -> HYBRID model notes:"
        echo "     • Memory-optimized configuration applied (${MEMORY_REQ})"
        echo "     • Extended timeout (2 hours) for complex training"
        echo "     • Node classification only"
        echo "     • Monitor GPU memory usage closely"
        ;;
    "PNA")
        echo "  -> PNA model notes:"
        echo "     • High memory requirements (${MEMORY_REQ})"
        echo "     • Extended timeout applied"
        echo "     • Conservative batch sizes used"
        ;;
esac

# Clean up temporary script
rm $TEMP_SCRIPT

echo "Temporary script cleaned up."