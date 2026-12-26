from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "model" / "best_lr.pkl"
LIMITS = {
    "age": (18, 100),
    "gender": (1, 2),
    "height": (100, 250),
    "weight": (30, 300),
    "ap_hi": (70, 250),
    "ap_lo": (40, 150),
    "cholesterol": (1, 3),
    "gluc": (1, 3),
    "smoke": (0, 1),
    "alco": (0, 1),
    "active": (0, 1),
}
FEATURES = list(LIMITS)


class ClinicalInputError(ValueError):
    pass


def valid_rows(frame):
    valid = frame["ap_hi"] > frame["ap_lo"]
    for field, (low, high) in LIMITS.items():
        values = frame[field]
        valid &= values.between(low, high)
        if field != "weight":
            valid &= values.mod(1).eq(0)
    return valid


def clinical_input(form):
    import pandas as pd

    if set(form) != set(FEATURES) or any(len(form.getlist(key)) != 1 for key in FEATURES):
        raise ClinicalInputError("Enter each clinical field exactly once.")
    try:
        values = {key: float(form[key]) for key in FEATURES}
    except ValueError:
        raise ClinicalInputError("Enter a number for every clinical field.") from None
    frame = pd.DataFrame([values])
    if not valid_rows(frame).iat[0]:
        raise ClinicalInputError("Check the field ranges and make sure systolic pressure exceeds diastolic pressure.")
    return frame
