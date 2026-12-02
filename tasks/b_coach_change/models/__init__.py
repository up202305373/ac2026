from functools import partial

from .baseline import train_and_predict as _baseline
from .coach import train_and_predict as coach_ensemble

MODELS = {
    "baseline_no_change": partial(_baseline, strategy="no_change"),
    "baseline_repeat_firers": partial(_baseline, strategy="repeat_firers"),
    "baseline_bottom30": partial(_baseline, strategy="bottom30"),
    "coach_ensemble": coach_ensemble,
}
