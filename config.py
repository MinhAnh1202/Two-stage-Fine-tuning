# config.py
import torch

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Data
VOC_ROOT_TRAIN = "/path/to/VOCtrainval_06-Nov-2007"
VOC_ROOT_TEST  = "/path/to/VOCtest_06-Nov-2007"
NUM_WORKERS = 2

# Classes
VOC_CLASSES = [
    "aeroplane","bicycle","bird","boat","bottle","bus","car","cat",
    "chair","cow","diningtable","dog","horse","motorbike","person",
    "pottedplant","sheep","sofa","train","tvmonitor"
]
BASE_CLASSES  = VOC_CLASSES[:-4]
NOVEL_CLASSES = VOC_CLASSES[-4:]

# Train hyperparams
BATCH_SIZE   = 4
BASE_EPOCHS  = 10
FT_EPOCHS    = 5
K_SHOT       = 5
PATIENCE     = 4
LR_BASE      = 1e-4
LR_FT        = 5e-4
WD           = 1e-4
VAL_IOU_LIST = [0.5]  # use [0.5] to match stage-1 val metric
