from pathlib import Path
from dataclasses import dataclass

# --------------------------------------------------------
# CONFIG. DATASET ROOT
# --------------------------------------------------------

DATA_ROOT = Path("/home/daryumin/Corpora/phoenix2014/phoenix-2014-multisigner")

TRAIN_SPLIT = "train"
DEV_SPLIT = "dev"
TEST_SPLIT = "test"

FEATURE_FOLDER = "features/fullFrame-210x260px"

# -----------------------------------------------------------
# CONFIG. MODEL NAME 
# -----------------------------------------------------------

MODEL_NAME = "Qwen/Qwen2.5-VL-7B-Instruct"

# -----------------------------------------------------------
# CONFIG. LORA PATH 
# -----------------------------------------------------------
MODEL_PATH = "/home/daryumin/ampoliakov/phoenix-translation-qwen/lora" 

# -----------------------------------------------------------
# CONFIG. PROMPTS 
# -----------------------------------------------------------

SYSTEM_PROMPT = "You are an expert German Sign Language translator."
USER_PROMPT = "Translate the sign language video into fluent spoken German."

# -----------------------------------------------------------
# CONFIG. VIDEO PARSING PARAMETERS 
# -----------------------------------------------------------

MAX_FRAMES = 48
FRAME_SAMPLING = "uniform"
IMAGE_MODE = "RGB"

IGNORE_INDEX = -100
MAX_TEXT_LENGTH = 256

# -----------------------------------------------------------
# CONFIG. LORA PARAMETERS
# -----------------------------------------------------------

LORA_R = 64
LORA_ALPHA = 128
LORA_DROPOUT = 0.05
LORA_TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj"
]

# -----------------------------------------------------------
# CONFIG. MODEL TRAINING PARAMETERS
# -----------------------------------------------------------

NUM_EPOCHS = 5
LEARNING_RATE = 2e-4
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.03
BATCH_SIZE = 1
GRADIENT_ACCUMULATION = 16
GRADIENT_CHECKPOINTING = True
BF16 = True
SAVE_STEPS = 500
LOGGING_STEPS = 10
EVAL_STEPS = 500

MAX_NEW_TOKENS = 128
NUM_BEAMS = 1
DO_SAMPLE = False
TEMPERATURE = 0.0

# -----------------------------------------------------------
# CONFIG. OUTPUT PARAMETERS
# -----------------------------------------------------------

OUTPUT_DIR = Path("/home/daryumin/ampoliakov/phoenix-translation-qwen/output")
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"

# -----------------------------------------------------------
# CONFIG. METRICS
# -----------------------------------------------------------

BLEU = True
ROUGE = True
CHRF = True

NUM_WORKERS = 4
PIN_MEMORY = True
PERSISTENT_WORKERS = True

# -----------------------------------------------------------
# CONFIG. FREEZE METRICS
# -----------------------------------------------------------

TRAIN_VISION_ENCODER = False 
TRAIN_PROJECTOR = True 
TRAIN_LLM = True

# -----------------------------------------------------------
# CONFIG. PROJECT CONFIG
# -----------------------------------------------------------

@dataclass(frozen=True)
class ProjectConfig:
    model_name: str = MODEL_NAME
    max_frames: int = MAX_FRAMES
    batch_size: int = BATCH_SIZE
    learning_rate: float = LEARNING_RATE
    epochs: int = NUM_EPOCHS
    lora_r: int = LORA_R
    lora_alpha: int = LORA_ALPHA
    output_dir: Path = OUTPUT_DIR
