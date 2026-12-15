"""Feature engineering and preprocessing helpers.

All functions in `add_features` work row by row (no statistics are learned),
so they can be applied to train, validation and test without leakage.
Everything that learns from data (imputer, encoders, scaler) lives inside
the sklearn ColumnTransformer and is fitted on the training data only.
"""
import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder

from src.config import PROCESSED_DIR, HIGH_SEVERITY, RANDOM_STATE

# ---------------------------------------------------------------------------
# Column groups
# ---------------------------------------------------------------------------
TARGET = "Severity"

# Raw columns that are known at the moment the accident is reported
RAW_NUMERIC = ["Start_Lat", "Start_Lng", "Temperature(F)", "Humidity(%)", "Pressure(in)",
               "Visibility(mi)", "Wind_Speed(mph)", "Precipitation(in)"]
BOOL_COLS = ["Amenity", "Bump", "Crossing", "Give_Way", "Junction", "No_Exit", "Railway",
             "Roundabout", "Station", "Stop", "Traffic_Calming", "Traffic_Signal"]
RAW_CATEGORICAL = ["Weather_Condition", "Wind_Direction", "Timezone", "Sunrise_Sunset", "Civil_Twilight"]
STATE_COL = ["State"]

# New features created by add_features()
NEW_NUMERIC = ["hour", "day_of_week", "month", "hour_sin", "hour_cos", "infra_count",
               "wind_speed_log", "precipitation_log"]
NEW_FLAGS = ["is_weekend", "is_rush_hour", "is_night", "is_holiday", "is_interstate", "is_highway",
             "is_rain", "is_snow", "is_fog", "is_thunder", "is_low_visibility"]
NEW_CATEGORICAL = ["weather_group", "street_type"]

# Post-event or suspicious columns: never in the main model, only in leakage experiments
LEAKY_COLS = ["End_Time", "End_Lat", "End_Lng", "Distance(mi)", "Description", "Source"]
# Columns dropped for other reasons (IDs, constants, too many missing values, too many categories)
DROPPED_COLS = ["ID", "Country", "Turning_Loop", "Wind_Chill(F)", "Weather_Timestamp", "Airport_Code",
                "Zipcode", "City", "County", "Street", "Nautical_Twilight", "Astronomical_Twilight"]


def load_model_sample():
    """Load the chronological sample created in notebook 00."""
    df = pd.read_csv(PROCESSED_DIR / "model_sample.csv", low_memory=False)
    df["Start_Time"] = pd.to_datetime(df["Start_Time"], format="%Y-%m-%d %H:%M:%S", errors="coerce")
    df["End_Time"] = pd.to_datetime(df["End_Time"], format="%Y-%m-%d %H:%M:%S", errors="coerce")
    for col in ["Start_Lat", "Start_Lng", "Temperature(F)", "Humidity(%)", "Pressure(in)",
                "Visibility(mi)", "Wind_Speed(mph)", "Precipitation(in)", "Wind_Chill(F)", "Distance(mi)"]:
        df[col] = df[col].astype("float32")
    return df


def weather_group(condition):
    """Group ~100 raw weather strings into a few simple groups."""
    if pd.isna(condition):
        return "Missing"
    c = condition.lower()
    if "thunder" in c or "t-storm" in c or "tornado" in c or "funnel" in c:
        return "Thunderstorm"
    if "snow" in c or "sleet" in c or "ice" in c or "wintry" in c or "hail" in c or "freezing" in c:
        return "Snow/Ice"
    if "rain" in c or "drizzle" in c or "shower" in c:
        return "Rain"
    if "fog" in c or "mist" in c or "haze" in c or "smoke" in c or "dust" in c or "sand" in c:
        return "Fog/Haze"
    if "cloud" in c or "overcast" in c:
        return "Cloudy"
    if "clear" in c or "fair" in c:
        return "Clear"
    return "Other"


def street_type(street):
    """Rough road type from the street name (known when the accident is reported)."""
    if pd.isna(street):
        return "Missing"
    s = " " + street.upper() + " "
    if " I-" in s or "INTERSTATE" in s:
        return "Interstate"
    if " US-" in s or " HWY" in s or "HIGHWAY" in s or " SR-" in s or " STATE ROUTE" in s or " ROUTE" in s:
        return "Highway"
    if " FWY" in s or "FREEWAY" in s or " EXPY" in s or "EXPRESSWAY" in s or " PKWY" in s or "TPKE" in s:
        return "Freeway/Parkway"
    if " AVE" in s or " BLVD" in s:
        return "Avenue/Boulevard"
    if " RD" in s or " ROAD" in s:
        return "Road"
    if " ST" in s or " STREET" in s or " DR" in s or " LN" in s or " CT" in s or " WAY" in s:
        return "Local street"
    return "Other"


def add_features(df):
    """Create new features from columns that are known at report time (row-wise only)."""
    out = df.copy()
    t = out["Start_Time"]
    out["hour"] = t.dt.hour.astype("float32")
    out["day_of_week"] = t.dt.dayofweek.astype("float32")
    out["month"] = t.dt.month.astype("float32")
    out["hour_sin"] = np.sin(2 * np.pi * out["hour"] / 24).astype("float32")
    out["hour_cos"] = np.cos(2 * np.pi * out["hour"] / 24).astype("float32")
    out["is_weekend"] = (out["day_of_week"] >= 5).astype("int8")
    out["is_rush_hour"] = out["hour"].isin([7, 8, 9, 16, 17, 18]).astype("int8")
    out["is_night"] = (out["Sunrise_Sunset"] == "Night").astype("int8")

    holidays = USFederalHolidayCalendar().holidays(start="2016-01-01", end="2023-12-31")
    out["is_holiday"] = t.dt.normalize().isin(holidays).astype("int8")

    out["weather_group"] = out["Weather_Condition"].map(weather_group)
    out["is_rain"] = (out["weather_group"] == "Rain").astype("int8")
    out["is_snow"] = (out["weather_group"] == "Snow/Ice").astype("int8")
    out["is_fog"] = (out["weather_group"] == "Fog/Haze").astype("int8")
    out["is_thunder"] = (out["weather_group"] == "Thunderstorm").astype("int8")
    out["is_low_visibility"] = (out["Visibility(mi)"] < 2).astype("int8")

    out["street_type"] = out["Street"].map(street_type)
    out["is_interstate"] = (out["street_type"] == "Interstate").astype("int8")
    out["is_highway"] = out["street_type"].isin(["Highway", "Freeway/Parkway"]).astype("int8")

    out["infra_count"] = out[BOOL_COLS].sum(axis=1).astype("float32")
    out["wind_speed_log"] = np.log1p(out["Wind_Speed(mph)"].clip(lower=0)).astype("float32")
    out["precipitation_log"] = np.log1p(out["Precipitation(in)"].clip(lower=0)).astype("float32")
    for col in BOOL_COLS:
        out[col] = out[col].astype("int8")
    out["high_severity"] = out[TARGET].isin(HIGH_SEVERITY).astype("int8")
    return out


# ---------------------------------------------------------------------------
# Feature sets used in the project
# ---------------------------------------------------------------------------
def feature_set(name):
    """Return (numeric, flags, categorical, target_encoded) column lists for a feature set.

    'original' : raw columns only
    'full'     : raw columns + new engineered features (main model)
    """
    if name == "original":
        return RAW_NUMERIC, BOOL_COLS, RAW_CATEGORICAL, STATE_COL
    if name == "full":
        numeric = [c for c in RAW_NUMERIC if c not in ["Wind_Speed(mph)", "Precipitation(in)"]] + NEW_NUMERIC
        return numeric, BOOL_COLS + NEW_FLAGS, RAW_CATEGORICAL + NEW_CATEGORICAL, STATE_COL
    raise ValueError(name)


def build_preprocessor(numeric, flags, categorical, target_encoded, scale=True):
    """ColumnTransformer: impute + (scale) numeric, keep 0/1 flags, one-hot categories, target-encode State."""
    numeric_steps = [("impute", SimpleImputer(strategy="median", add_indicator=True))]
    if scale:
        numeric_steps.append(("scale", StandardScaler()))
    categorical_steps = [
        ("impute", SimpleImputer(strategy="constant", fill_value="Missing")),
        # rare categories (< 0.5% of train rows) are grouped into one "infrequent" column
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=0.005,
                                 sparse_output=False, dtype=np.float32)),
    ]
    transformers = [
        ("num", Pipeline(numeric_steps), numeric),
        ("flag", "passthrough", flags),
        ("cat", Pipeline(categorical_steps), categorical),
    ]
    if target_encoded:
        # TargetEncoder uses internal cross-fitting on the training data (target encoding inside folds)
        te_steps = [("impute", SimpleImputer(strategy="constant", fill_value="Missing")),
                    ("te", TargetEncoder(target_type="auto", random_state=RANDOM_STATE))]
        if scale:
            te_steps.append(("scale", StandardScaler()))
        transformers.append(("state", Pipeline(te_steps), target_encoded))
    return ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=True)


def split_periods(df):
    """Return train, val, test frames using the `period` column (chronological split)."""
    train = df[df["period"] == "train"].reset_index(drop=True)
    val = df[df["period"] == "val"].reset_index(drop=True)
    test = df[df["period"] == "test"].reset_index(drop=True)
    return train, val, test


def prepare_splits():
    """Load the sample, split by period, drop in-sample duplicates and add new features.

    This repeats the steps of notebook 02 so that every modelling notebook uses the same data.
    """
    df = load_model_sample()
    train, val, test = split_periods(df)
    key = ["Start_Time", "Start_Lat", "Start_Lng"]
    frames = []
    for frame in [train, val, test]:
        frame = frame.drop_duplicates(subset=key).reset_index(drop=True)
        frames.append(add_features(frame))
    return frames[0], frames[1], frames[2]


def feature_columns(name="full"):
    """All input columns of a feature set, in the order used by build_preprocessor."""
    numeric, flags, categorical, target_encoded = feature_set(name)
    return numeric + flags + categorical + target_encoded
