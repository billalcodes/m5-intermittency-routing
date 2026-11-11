from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "m5-forecasting-accuracy"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = PROJECT_ROOT / "figures"

CALENDAR_PATH = DATA_DIR / "calendar.csv"
PRICES_PATH = DATA_DIR / "sell_prices.csv"
SALES_EVALUATION_PATH = DATA_DIR / "sales_train_evaluation.csv"
SALES_VALIDATION_PATH = DATA_DIR / "sales_train_validation.csv"

ID_COLUMNS = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]

HORIZON = 28
TRAIN_LAST_DAY = 1913
TEST_DAYS = [f"d_{i}" for i in range(TRAIN_LAST_DAY + 1, TRAIN_LAST_DAY + 1 + HORIZON)]
VAL_TRAIN_LAST_DAY = TRAIN_LAST_DAY - HORIZON

ADI_THRESHOLD = 1.32
CV2_THRESHOLD = 0.49

SBC_LABELS = ["smooth", "erratic", "intermittent", "lumpy"]

ML_LAGS = [28, 35, 42, 56]
ML_ROLL = [7, 28, 56]
ML_TRAIN_WINDOW_DAYS = 365
ML_CATEGORICALS = ["item_id", "dept_id", "cat_id", "store_id", "state_id"]


def ensure_dirs():
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
