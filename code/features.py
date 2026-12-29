"""Input schema and preprocessing shared by training, testing and inference."""
import math

# (raw column in ai4i2020.csv, short client field, unit) in the exact order the model expects
SCHEMA = [
    ("Type", "type", "L/M/H"),
    ("Air temperature [K]", "air_temp_k", "K"),
    ("Process temperature [K]", "process_temp_k", "K"),
    ("Rotational speed [rpm]", "speed_rpm", "rpm"),
    ("Torque [Nm]", "torque_nm", "Nm"),
    ("Tool wear [min]", "tool_wear_min", "min"),
]
RAW_COLUMNS = [raw for raw, _, _ in SCHEMA]
FIELDS = [field for _, field, _ in SCHEMA]
TARGET = "Machine failure"

# Type is an ordered quality grade (Low < Medium < High), so a fixed ordinal code is used.
# Nothing is learned from the data, so there is nothing that could leak from validation or test.
TYPE_CODE = {"L": 0, "M": 1, "H": 2}


class InvalidReading(ValueError):
    """A raw reading that must not be sent to the model."""


def encode_frame(df):
    """Dataset rows -> numeric feature table in schema order."""
    out = df[RAW_COLUMNS].copy()
    out["Type"] = out["Type"].map(TYPE_CODE)
    if out.isna().any().any():
        raise ValueError("Missing value or unknown Type in dataset")
    out.columns = FIELDS
    return out.astype(float)


def encode_reading(reading):
    """One raw reading (dict) -> checked feature list in schema order."""
    missing = [f for f in FIELDS if f not in reading or reading[f] is None]
    if missing:
        raise InvalidReading(f"missing field: {', '.join(missing)}")
    if reading["type"] not in TYPE_CODE:
        raise InvalidReading(f"unsupported type {reading['type']!r}, use L, M or H")
    row = [float(TYPE_CODE[reading["type"]])]
    for field in FIELDS[1:]:
        value = reading[field]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise InvalidReading(f"{field} is not a number: {value!r}")
        if not math.isfinite(value):
            raise InvalidReading(f"{field} is not finite: {value!r}")
        row.append(float(value))
    return row


def to_csv(rows):
    return "\n".join(",".join(repr(float(v)) for v in row) for row in rows)
