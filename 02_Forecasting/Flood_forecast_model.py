

# ── Cell 1: Imports ────────────────────────────────────────────────────────────
import os, warnings, json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch_geometric.nn as pyg_nn
import matplotlib.pyplot as plt
from pathlib import Path
from torch.utils.data import Dataset, DataLoader

warnings.filterwarnings('ignore')

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'✅ Imports done — device: {device}')

# ── Model / output naming (this revision) ─────────────────────────────────────
MODEL_NAME   = 'godavari_flood_forecast_v17_4_180lb_14day_26stations_raw'
RUN_TRAINING = True                                    # ← train from scratch (v17.4, 26 stations)
MODEL_PT     = f'{MODEL_NAME}.pt'                     # ← v17.4 checkpoint (saved during training)
PLOTS_DIR    = 'forecast_plots_v17_4_180lb_14day_26stations_raw'

# ── WHAT CHANGED IN v17.4 (vs v17.3) ───────────────────────────────────────────
#  1. ENC_LEN: 365 → 180 days. DOY sin/cos already gives explicit seasonal
#     position, and AMI/Q_lag/Q_roll/P_acc already carry short-to-medium
#     antecedent memory, so the raw LSTM lookback is no longer the sole
#     carrier of seasonal/antecedent context. 180 days still spans a full
#     monsoon-to-recession cycle. This is a PARALLEL variant, not a
#     replacement for v17.3 (365-day) — compare val/test metrics before
#     deciding which to keep; expected to help mostly via faster
#     convergence / more training windows, not guaranteed to beat 365-day.
#  2. TEST_END_CAP: 2018-12-31 → 2020-12-31 (full 2014-2020 test tail,
#     no longer artificially truncated).
#  3. ARCHITECTURE: added a learnable per-lead-day embedding (LEAD_EMB_DIM=8)
#     concatenated into the decoder input at every step, alongside the
#     existing station embedding. Purely additive — no existing feature or
#     pathway removed — gives the model an explicit handle on lead-specific
#     bias now that the horizon is short (14 steps). Changes dec_in width,
#     so v17.3 checkpoints are NOT compatible with this model class.
RESULTS_CSV_MULTILEAD     = f'{MODEL_NAME}_multilead_test_results.csv'
OPERATIONAL_CSV           = f'{MODEL_NAME}_30day_operational_forecast.csv'
BKAPPA_CSV                = f'{MODEL_NAME}_bkappa_percentile_stats.csv'

os.makedirs(PLOTS_DIR, exist_ok=True)

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 1: HYPERPARAMETERS & PATHS
# ══════════════════════════════════════════════════════════════════════════════

# ── Paths ─────────────────────────────────────────────────────────────────────
# Two-file input, same as v17_1 — ONLY the met-forcing CSV's structure changed
# (now a single long-format file covering all 26 stations, with lat/lon).
# The gap-filled flow CSV is unchanged in format (wide, one q_{sid} column per
# station) and must itself already contain columns for all 26 stations.
IMPUTED_CSV = 'merged_26_stations_forcing_raw.csv'            # gap-filled flow (unchanged format)
MET_CSV     = 'merged_26_stations_forcing.csv'     # NEW: 26-station long-format met forcing

# ── Station config (26 stations: 20 original CAMELS + 6 new catchment) ────────
# Station IDs are kept as STRINGS throughout the pipeline (v17_1 used plain
# ints) because the 6 new catchment stations use non-numeric gauge_id values.
# If your actual gauge_id values for gd_z/gd_g/gd_s/gd_d/gd_b/gd_k differ from
# what's in merged_26_stations_forcing.csv, update this list to match exactly.
SELECTED_STATIONS = [
    '3002', '3005', '3008', '3018', '3020', '3029', '3031', '3045', '3055', '3068',
    '3071', '3073', '3074', '3075', '3079', '3085', '3092', '3098', '3103', '3109',
    'gd_z', 'gd_g', 'gd_s', 'gd_d', 'gd_b', 'gd_k'
]
NUM_STATIONS = len(SELECTED_STATIONS)
id_to_idx = {sid: i for i, sid in enumerate(SELECTED_STATIONS)}

# ── Forecast configuration ─────────────────────────────────────────────────────
ENC_LEN   = 180   # hindcast window  (days) — reduced 365 → 180 (v17.4, see header note)
DEC_LEN   = 14    # forecast horizon (days) — reduced 30 → 14 (v17.3)
STRIDE    = 1     # slide stride for training windows (1 = full, maximises samples)

# ── Model hyperparameters ──────────────────────────────────────────────────────
SPATIAL_HIDDEN  = 64
TEMPORAL_HIDDEN = 128
DROPOUT         = 0.2
STATION_EMB_DIM = 8     # learnable per-station embedding (NEW in v17)
LEAD_EMB_DIM    = 8     # learnable per-lead-day embedding, decoder-only (NEW in v17.4)

# ── Training ──────────────────────────────────────────────────────────────────
EPOCHS      = 120
BATCH       = 16
LR          = 3e-4
WD          = 1e-5
GRAD_CLIP   = 1.0
PATIENCE    = 20   # early stopping

# ── Scale split (must match your imputation pipeline) ─────────────────────────
SCALE_SPLIT_FRAC = 0.70   # 70 % of timeline → fit scalers

# ── Chronological TRAIN / VAL / TEST split (NEW in v17) ─────────────────────────
# Applied once, on the full shared timeline, identically for all 26 stations.
# TEST is held out from BOTH training and scaler fitting and is the sole basis
# for the final reported metrics. VAL is used only for early stopping.
TRAIN_FRAC = 0.70
VAL_FRAC   = 0.15
TEST_FRAC  = 0.15   # last 15% of the 1980-2020 timeline (≈ 2014-2020)

# ── Multi-lead evaluation config (NEW) ────────────────────────────────────────
TEST_END_CAP = '2020-12-31'   # cap test period to this date (inclusive) — raised to cover full 2014-2020 tail (v17.4)
EVAL_LEADS   = list(range(1, DEC_LEN + 1))  # evaluate every lead day 1-DEC_LEN (1-indexed); derived from DEC_LEN so it can't drift out of sync

print('✅ Configuration loaded')

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 2: GRAPH TOPOLOGY  (identical to imputation model)
# ══════════════════════════════════════════════════════════════════════════════

HYDRO_EDGES = [
    # ---- Main western Godavari stem ----
    ('3020', '3029'), ('3029', '3079'), ('3079', '3109'), ('3109', '3055'),
    ('3055', '3098'), ('3098', '3073'), ('3073', '3045'), ('3045', '3075'),

    # ---- Northern tributary system ----
    ('3074', '3008'), ('3008', '3005'), ('3005', '3103'),
    ('3103', '3098'), ('3103', '3073'),

    # ---- Local tributary near confluence ----
    ('3071', '3073'),

    # ---- Southern-west tributary ----
    ('3085', '3055'), ('3085', '3098'),

    # ---- Eastern tributary system ----
    ('3068', '3031'), ('3031', '3002'), ('3002', '3018'),
    ('3018', '3073'), ('3018', '3045'),

    # ---- South-eastern tributary ----
    ('3092', '3045'),

    # ---- Skip / multi-hop downstream connections ----
    ('3020', '3079'), ('3029', '3109'), ('3079', '3055'), ('3109', '3098'),
    ('3055', '3073'), ('3098', '3045'), ('3073', '3075'),

    # Northern tributary skip links
    ('3074', '3005'), ('3008', '3103'), ('3005', '3098'),
    ('3005', '3073'), ('3103', '3045'),

    # Eastern tributary skip links
    ('3068', '3002'), ('3031', '3018'), ('3002', '3073'),
    ('3018', '3045'), ('3092', '3075'),

    # Strong outlet connectivity
    ('3055', '3045'), ('3098', '3075'), ('3071', '3045'),
    ('3103', '3075'), ('3018', '3075'), ('3045', '3075'),

    # ---- New catchment stations (added as headwater/tributary inflows into
    # their nearest downstream gauged station, per the basin map) ----
    ('gd_z', '3109'),                 # gd_z sits next to 3109 on the western stem
    ('gd_g', '3074'), ('gd_g', '3008'),   # gd_g between 3074 and 3008 (northern trib.)
    ('gd_s', '3055'), ('gd_s', '3098'),   # gd_s just upstream of 3055 / near 3103-3098
    ('gd_d', '3085'),                 # gd_d upstream of 3085 on the southern tributary
    ('gd_b', '3075'),                 # gd_b near the south-eastern outlet cluster
    ('gd_k', '3092'), ('gd_k', '3075'),   # gd_k near 3092 / south-eastern outlet
]

# Validate: every station ID in HYDRO_EDGES must exist in SELECTED_STATIONS
_all_edge_ids = {sid for pair in HYDRO_EDGES for sid in pair}
_missing_edge_ids = _all_edge_ids - set(SELECTED_STATIONS)
if _missing_edge_ids:
    raise ValueError(f'❌ Edge station IDs not in SELECTED_STATIONS: {_missing_edge_ids}')

edge_index = torch.tensor(
    [[id_to_idx[src], id_to_idx[dst]] for src, dst in HYDRO_EDGES],
    dtype=torch.long
).t().contiguous().to(device)

print(f'✅ Graph: {NUM_STATIONS} stations, {edge_index.shape[1]} directed edges')

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3: HELPER FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════════

def log_transform(arr):
    return np.where(np.isfinite(arr) & (arr >= 0), np.log1p(arr), np.nan)

def inv_log_transform(arr):
    return np.expm1(np.clip(arr, 0, None))

def robust_scale_fit(arr, fit_rows):
    """Fit 5th/95th percentile scaler on training rows only."""
    train_part = arr[:fit_rows]
    mn = np.nanpercentile(train_part,  5, axis=0)
    mx = np.nanpercentile(train_part, 95, axis=0)
    rng = mx - mn
    rng[~np.isfinite(rng) | (rng == 0)] = 1.0
    return (arr - mn) / rng, mn, mx

def inverse_scale(arr, mn, mx):
    return arr * (mx - mn) + mn

def calc_nse(obs, sim):
    mask = np.isfinite(obs) & np.isfinite(sim) & (obs >= 0)
    obs, sim = obs[mask], sim[mask]
    if len(obs) < 2: return np.nan
    denom = np.sum((obs - obs.mean()) ** 2)
    if denom == 0: return np.nan
    return float(1.0 - np.sum((sim - obs) ** 2) / denom)

def calc_kge(obs, sim):
    mask = np.isfinite(obs) & np.isfinite(sim) & (obs >= 0)
    obs, sim = obs[mask], sim[mask]
    if len(obs) < 2 or obs.std() == 0: return np.nan
    r     = np.corrcoef(obs, sim)[0, 1]
    beta  = sim.mean() / (obs.mean() + 1e-10)
    gamma = (sim.std() / (sim.mean() + 1e-10)) / (obs.std() / (obs.mean() + 1e-10))
    return float(1.0 - np.sqrt((r - 1)**2 + (beta - 1)**2 + (gamma - 1)**2))

print('✅ Helper functions defined')

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 4: DATA LOADING & FEATURE ENGINEERING
# ══════════════════════════════════════════════════════════════════════════════

print('\n── Loading data ──')

# ── 4a. Load imputed streamflow — UNCHANGED format from v17_1 ────────────────
# Wide CSV: one 'q_{sid}' column per station. Must now contain all 26 columns
# (including q_gd_z, q_gd_g, q_gd_s, q_gd_d, q_gd_b, q_gd_k) since
# SELECTED_STATIONS has grown from 20 to 26 — the loading LOGIC itself is
# unchanged, only SELECTED_STATIONS (and therefore flow_cols) is longer.
imp_df = pd.read_csv(IMPUTED_CSV, index_col='date', parse_dates=True)
flow_cols = [f'q_{sid}' for sid in SELECTED_STATIONS]
imp_df = imp_df[flow_cols]

# ── 4b. Load meteorological forcing — NEW 26-station long-format CSV ─────────
# This is the ONLY file whose structure changed: a single long-format CSV
# (date, gauge_id, prcp, pet, tmax, tmin, [srad, wind, rel_humidity], lat,
# lon) covering all 26 stations, replacing the old met-only CSV.
met_raw = pd.read_csv(MET_CSV)
met_raw.columns = met_raw.columns.str.strip().str.lower()

# Parse date robustly: score each candidate format by how many rows it
# actually parses, instead of trusting a single `errors='coerce'` call that
# can silently turn most rows into NaT with no indication anything went wrong.
_best_parsed, _best_fmt, _best_ok = None, None, -1
for fmt in ['%d-%m-%Y', '%Y-%m-%d', '%m-%d-%Y', None]:
    parsed = pd.to_datetime(met_raw['date'], format=fmt, dayfirst=True, errors='coerce')
    ok = int(parsed.notna().sum())
    if ok > _best_ok:
        _best_parsed, _best_fmt, _best_ok = parsed, fmt, ok
    if ok == len(met_raw):
        break
print(f'   Date format selected: {_best_fmt!r}  ({_best_ok}/{len(met_raw)} rows parsed)')
met_raw['date'] = _best_parsed
met_raw = met_raw.dropna(subset=['date'])

# Rename columns robustly (substring match, handles unit/symbol suffixes)
# Explicit exact-name mapping for the known met-CSV columns (safer than
# substring matching now that the real column names are known):
#   date, gauge_id, q_obs, prcp, tmax, tmin, pet, ghi_lat, ghi_lon
# q_obs is IGNORED here on purpose — flow comes from the separate gap-filled
# IMPUTED_CSV, not from this file. ghi_lat/ghi_lon are also not used (spatial
# structure comes from edge_index/HYDRO_EDGES, not raw coordinates).
_EXACT_MAP = {
    'date': 'date', 'gauge_id': 'gauge_id',
    'prcp': 'P', 'pet': 'PET', 'tmax': 'tmax', 'tmin': 'tmin',
}
mapping = {}
for col in met_raw.columns:
    if col in _EXACT_MAP:
        mapping[col] = _EXACT_MAP[col]
    elif 'prcp' in col:    mapping[col] = 'P'
    elif col != 'q_obs' and 'pet' in col:   mapping[col] = 'PET'
    elif 'tmax' in col:  mapping[col] = 'tmax'
    elif 'tmin' in col:  mapping[col] = 'tmin'
    # srad, wind, rel-humidity, ghi_lat/ghi_lon, q_obs intentionally left
    # unmapped/unused — see note above.
met_raw = met_raw.rename(columns=mapping)
print(f'   met_raw columns after mapping: {met_raw.columns.tolist()}')

# gauge_id kept as STRING (not int, unlike v17_1): the 6 new catchment
# stations (gd_z, gd_g, gd_s, gd_d, gd_b, gd_k) use non-numeric IDs, so a
# numeric coercion here would silently drop them.
met_raw['gauge_id'] = met_raw['gauge_id'].astype(str).str.strip()
met_raw = met_raw[met_raw['gauge_id'].isin(SELECTED_STATIONS)]
met_raw = met_raw[(met_raw['date'].dt.year >= 1980) & (met_raw['date'].dt.year <= 2022)]
print(f'   met_raw rows after date/gauge_id cleaning: {len(met_raw)}')

# ── 4c. Align time axis — driven by the (unchanged) flow file, as in v17_1 ───
time_axis = pd.date_range(start=imp_df.index.min(), end=imp_df.index.max(), freq='D')
imp_df    = imp_df.reindex(time_axis)
T         = len(time_axis)
SCALE_SPLIT = int(T * SCALE_SPLIT_FRAC)

print(f'   Time axis: {time_axis[0].date()} → {time_axis[-1].date()}  ({T} days)')
print(f'   Scale split at index {SCALE_SPLIT}  ({time_axis[SCALE_SPLIT].date()})')

# ── 4d. Pivot met variables ───────────────────────────────────────────────────
_MET_VARS = ['P', 'PET', 'tmax', 'tmin']
_missing_vars = [v for v in _MET_VARS if v not in met_raw.columns]
if _missing_vars:
    raise KeyError(f'❌ Missing expected columns in met CSV: {_missing_vars}  '
                    f'(available columns: {met_raw.columns.tolist()})')

def pivot_var(df, var):
    pv = df.pivot_table(index='date', columns='gauge_id', values=var)
    return pv.reindex(index=time_axis, columns=SELECTED_STATIONS).values

flow_vals = imp_df.values.astype(np.float64)   # [T, N] — already imputed, no NaN
p_vals    = pivot_var(met_raw, 'P')
pet_vals  = pivot_var(met_raw, 'PET')
tmax_vals = pivot_var(met_raw, 'tmax')
tmin_vals = pivot_var(met_raw, 'tmin')

# Fill met NaNs (flow is already gap-filled, so it's left untouched here,
# same as v17_1)
for arr, name in [(p_vals, 'P'), (pet_vals, 'PET'),
                  (tmax_vals, 'tmax'), (tmin_vals, 'tmin')]:
    df_tmp = pd.DataFrame(arr, index=time_axis, columns=SELECTED_STATIONS)
    arr[:] = df_tmp.interpolate(method='linear', limit=14).ffill().bfill().values
    print(f'   {name} NaN after fill: {np.isnan(arr).sum()}')

print(f'   flow NaN: {np.isnan(flow_vals).sum()}')

# ── 4e. Log-transform flow, robust-scale everything ──────────────────────────
log_flow = log_transform(flow_vals)   # [T, N]
flow_log_scaled, flow_min, flow_max = robust_scale_fit(log_flow, SCALE_SPLIT)
p_scaled,   p_min,   p_max   = robust_scale_fit(p_vals,    SCALE_SPLIT)
pet_scaled, pet_min, pet_max = robust_scale_fit(pet_vals,  SCALE_SPLIT)
tmax_scaled, _, _            = robust_scale_fit(tmax_vals, SCALE_SPLIT)
tmin_scaled, _, _            = robust_scale_fit(tmin_vals, SCALE_SPLIT)

# ── 4f. Precipitation accumulators (1-day lag, selected windows) ──────────────
ACC_WINDOWS = [1, 3, 7, 15, 30]
p_df = pd.DataFrame(p_vals, index=time_axis,
                    columns=SELECTED_STATIONS).fillna(0.0)
p_acc_scaled = {}
for w in ACC_WINDOWS:
    raw_w = p_df.rolling(window=w, min_periods=1).sum().shift(1).bfill().values.astype(np.float32)
    sc_w, _, _ = robust_scale_fit(raw_w, SCALE_SPLIT)
    p_acc_scaled[w] = np.clip(sc_w, -0.5, 5.0).astype(np.float32)

# ── 4g. Lagged Q channels (built from the gap-filled flow series above) ───────
Q_LAGS = [1, 3, 7, 15]
flow_log_df = pd.DataFrame(flow_log_scaled, index=time_axis,
                            columns=SELECTED_STATIONS)
q_lag_scaled = {}
for lag in Q_LAGS:
    q_lag_scaled[lag] = flow_log_df.shift(lag).bfill().values.astype(np.float32)

# ── 4h. Rolling means ─────────────────────────────────────────────────────────
Q_ROLL = [7, 30]
q_roll_scaled = {}
for w in Q_ROLL:
    raw = (flow_log_df
           .rolling(window=w, min_periods=max(1, w // 2))
           .mean().shift(1).bfill().values.astype(np.float32))
    sc, _, _ = robust_scale_fit(raw, SCALE_SPLIT)
    q_roll_scaled[w] = np.clip(sc, -0.5, 5.0).astype(np.float32)

# ── 4i. AMI (antecedent moisture index) ──────────────────────────────────────
alpha_ami = 0.25
ami_raw   = np.zeros_like(p_vals, dtype=np.float32)
for t in range(1, T):
    ami_raw[t] = alpha_ami * p_vals[t - 1] + (1.0 - alpha_ami) * ami_raw[t - 1]
ami_scaled, _, _ = robust_scale_fit(ami_raw, SCALE_SPLIT)
ami_scaled = np.clip(ami_scaled, -0.5, 5.0).astype(np.float32)

# ── 4j. DOY encoding ──────────────────────────────────────────────────────────
doy_arr = np.array([d.dayofyear for d in time_axis], dtype=np.float32)
doy_sin = (np.sin(2.0 * np.pi * doy_arr / 365.25)[:, None]
           * np.ones((1, NUM_STATIONS), dtype=np.float32))
doy_cos = (np.cos(2.0 * np.pi * doy_arr / 365.25)[:, None]
           * np.ones((1, NUM_STATIONS), dtype=np.float32))

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 5: BUILD ENCODER AND DECODER FEATURE TENSORS
#
# KEY DESIGN PRINCIPLE:
#   Encoder  (365-day history)  → full feature set including lagged Q
#                                  (model can see past flow to build state)
#   Decoder  (14-day future)    → MET ONLY (P, PET, Tmax, Tmin, P_acc, AMI,
#                                  DOY)  — NO streamflow channels
#                                  This enforces causal forecasting strictness.
#                                  In operational use, decoder met features
#                                  would be replaced with NWP/ECMWF forecasts.
# ══════════════════════════════════════════════════════════════════════════════

# ── Encoder feature channels ──────────────────────────────────────────────────
# ch 0  : flow (log-scaled)
# ch 1  : P
# ch 2  : PET
# ch 3  : tmax
# ch 4  : tmin
# ch 5  : AMI
# ch 6  : doy_sin
# ch 7  : doy_cos
# ch 8-12: P_acc (5 windows)
# ch 13-16: Q_lag (4 lags)
# ch 17-18: Q_roll (2 windows)

ENC_CHANNELS = 1 + 4 + 1 + 2 + len(ACC_WINDOWS) + len(Q_LAGS) + len(Q_ROLL)  # = 19
DEC_CHANNELS = 4 + 1 + 2 + len(ACC_WINDOWS)                                    # = 12

print(f'\n   Encoder channels: {ENC_CHANNELS}')
print(f'   Decoder channels: {DEC_CHANNELS}')

def build_X_enc(t_start, t_end):
    """Build encoder feature matrix [T_slice, N, ENC_CHANNELS]."""
    sl = slice(t_start, t_end)
    ch = [
        flow_log_scaled[sl],  # ch 0 — flow
        p_scaled[sl],         # ch 1
        pet_scaled[sl],       # ch 2
        tmax_scaled[sl],      # ch 3
        tmin_scaled[sl],      # ch 4
        ami_scaled[sl],       # ch 5
        doy_sin[sl],          # ch 6
        doy_cos[sl],          # ch 7
    ]
    for w in ACC_WINDOWS:
        ch.append(p_acc_scaled[w][sl])
    for lag in Q_LAGS:
        ch.append(q_lag_scaled[lag][sl])
    for w in Q_ROLL:
        ch.append(q_roll_scaled[w][sl])
    # stack → [T, N, C]
    arr = np.stack(ch, axis=-1)
    # Clip & replace any residual NaN with 0
    arr = np.nan_to_num(arr, nan=0.0, posinf=2.0, neginf=-0.5)
    return arr.astype(np.float32)

def build_X_dec(t_start, t_end):
    """Build decoder feature matrix [T_slice, N, DEC_CHANNELS] — MET only."""
    sl = slice(t_start, t_end)
    ch = [
        p_scaled[sl],
        pet_scaled[sl],
        tmax_scaled[sl],
        tmin_scaled[sl],
        ami_scaled[sl],
        doy_sin[sl],
        doy_cos[sl],
    ]
    for w in ACC_WINDOWS:
        ch.append(p_acc_scaled[w][sl])
    arr = np.stack(ch, axis=-1)
    arr = np.nan_to_num(arr, nan=0.0, posinf=2.0, neginf=-0.5)
    return arr.astype(np.float32)

print('✅ Feature builders defined')

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 6: DATASET CLASS
# ══════════════════════════════════════════════════════════════════════════════

class ForecastDataset(Dataset):
    """
    Slides a (ENC_LEN + DEC_LEN) window across the full record.

    Each sample:
        x_enc  : [ENC_LEN, N, ENC_CHANNELS]  — 365-day history (full features)
        x_dec  : [DEC_LEN, N, DEC_CHANNELS]  — 14-day future met (no flow)
        y_tgt  : [DEC_LEN, N, 1]             — log-scaled flow targets

    Parameters
    ----------
    valid_idx : list of int  — time steps in the FULL record allowed as
                               the END of the encoder window (train/val/test
                               split is applied by the caller).
    """
    def __init__(self, valid_idx, stride=1):
        # Filter: ensure full enc+dec window fits
        self.indices = [
            t for t in valid_idx
            if t >= ENC_LEN and t + DEC_LEN <= T
        ][::stride]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        t = self.indices[i]  # t = first day of decoder window
        x_enc = build_X_enc(t - ENC_LEN, t)       # [ENC_LEN, N, C_enc]
        x_dec = build_X_dec(t,           t + DEC_LEN)   # [DEC_LEN, N, C_dec]
        y_raw = flow_log_scaled[t: t + DEC_LEN]         # [DEC_LEN, N]
        y_tgt = np.nan_to_num(y_raw, nan=0.0)[..., None]   # [DEC_LEN, N, 1]
        return (
            torch.FloatTensor(x_enc),
            torch.FloatTensor(x_dec),
            torch.FloatTensor(y_tgt),
        )

# ── Train / validation / test split (NEW in v17) ────────────────────────────────
# Chronological split over the FULL shared timeline (same cut points for every
# station, since the model is trained jointly across the graph). The old
# legacy 3-station held-out-window exclusion was removed — it's redundant now
# that train/val/test already give a clean, honest chronological split.
usable_range = list(range(ENC_LEN, T - DEC_LEN))   # t = first day of decoder window
n_usable     = len(usable_range)

train_end = usable_range[int(n_usable * TRAIN_FRAC)]
val_end   = usable_range[int(n_usable * (TRAIN_FRAC + VAL_FRAC))]

train_idx = [t for t in usable_range if t <  train_end]
val_idx   = [t for t in usable_range if train_end <= t < val_end]
test_idx  = [t for t in usable_range if t >= val_end]   # clean chronological tail

test_start_date = time_axis[test_idx[0]].date()
test_end_date   = time_axis[min(test_idx[-1] + DEC_LEN - 1, T - 1)].date()

# ── Cap test end to TEST_END_CAP (NEW) ────────────────────────────────────────
_cap_ts = pd.Timestamp(TEST_END_CAP).date()
if test_end_date > _cap_ts:
    test_end_date = _cap_ts
    print(f'   ⚠️  Test period capped to {TEST_END_CAP} (TEST_END_CAP)')

print(f'\n✅ Chronological split  (train {TRAIN_FRAC:.0%} / val {VAL_FRAC:.0%} / test {TEST_FRAC:.0%})')
print(f'   Train: {time_axis[train_idx[0]].date()} → {time_axis[train_idx[-1]].date()}')
print(f'   Val:   {time_axis[val_idx[0]].date()} → {time_axis[val_idx[-1]].date()}')
print(f'   Test:  {test_start_date} → {test_end_date}  (capped at {TEST_END_CAP})')

train_ds  = ForecastDataset(train_idx, stride=STRIDE)
val_ds    = ForecastDataset(val_idx,   stride=1)

train_dl  = DataLoader(train_ds, batch_size=BATCH, shuffle=True,  num_workers=0, pin_memory=False)
val_dl    = DataLoader(val_ds,   batch_size=BATCH, shuffle=False, num_workers=0, pin_memory=False)

print(f'\n✅ Datasets built')
print(f'   Train samples: {len(train_ds)}  |  Val samples: {len(val_ds)}')

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 7: MODEL
# ══════════════════════════════════════════════════════════════════════════════

class HydrologicalPeakCMALLoss(nn.Module):
    """
    Asymmetric Laplacian NLL (CMAL) + peak-sharpening log-cosh loss.  (v17)

    v2 used a raw MSE term on flood-exceedance steps. MSE's gradient grows
    unboundedly with error magnitude, which on log-scaled flow can make
    peak-step gradients dominate/destabilize training on the rare biggest
    floods. log-cosh behaves like MSE for small errors but like a (smooth)
    L1 term for large ones — same intent (sharpen peaks) with a gentler,
    more stable gradient on the most extreme events. peak_weight raised
    0.5 → 0.8 since this is the main lever found to reduce v2's
    peak-underprediction (visible in the F1 / NSE shortfalls above).

    Parameters
    ----------
    peak_weight   : float  — weight of the peak term (0.8 in v17)
    eps           : float  — numerical stability floor
    """
    def __init__(self, peak_weight=0.8, eps=1e-6):
        super().__init__()
        self.peak_weight = peak_weight
        self.eps         = eps
        self._threshold  = None   # set externally after computing training quantile

    def set_threshold(self, threshold: float):
        """Call once after computing the 90th-percentile of training targets."""
        self._threshold = threshold

    @staticmethod
    def _log_cosh(x):
        # numerically-stable log(cosh(x)) = |x| + log((1+exp(-2|x|))/2)
        ax = torch.abs(x)
        return ax + torch.log1p(torch.exp(-2.0 * ax)) - torch.log(torch.tensor(2.0, device=x.device))

    def forward(self, mu, b, kappa, target):
        b     = torch.clamp(b,     min=self.eps)
        kappa = torch.clamp(kappa, min=self.eps)
        diff  = target - mu

        # ── Base CMAL NLL ──────────────────────────────────────────────────────
        abs_err  = torch.where(diff >= 0, diff * kappa, -diff / kappa)
        nll_loss = (torch.log(b) + torch.log(kappa + 1.0 / kappa)
                    + abs_err / b).mean()

        # ── Peak-sharpening log-cosh on flood exceedance steps (NEW in v17) ─────
        if self._threshold is not None and self.peak_weight > 0.0:
            flood_mask = (target > self._threshold).float()
            peak_err   = self._log_cosh(mu - target)
            peak_loss  = (flood_mask * peak_err).sum() / (flood_mask.sum() + self.eps)
            return nll_loss + self.peak_weight * peak_loss

        return nll_loss


class GodavariFloodForecasterV17(nn.Module):
    """
    Encoder-Decoder ST-GNN for probabilistic streamflow forecasting.  (v17)

    Architecture
    ────────────
    ┌──────────────────────────────────────────────────────────┐
    │  For each time step in encoder/decoder window:           │
    │    x_t  ‖ station_embedding  → SAGEConv(L1) → LayerNorm  │
    │         → ELU → Dropout → SAGEConv(L2) → LayerNorm → ELU │
    │    + residual projection from raw (x_t ‖ embedding)      │
    │  → node representations [B*N, W, spatial_hidden]         │
    └──────────────────────────────────────────────────────────┘
         │  (encoder, ALL timesteps kept)   │  (decoder)
         ▼                                  ▼
    LSTM-enc (2 layers)            LSTM-dec (2 layers)
    h_n, c_n  ──── linear transfer ──→  h_dec, c_dec
    enc_outs (all W_enc steps) ──┐
                                 ▼
                     Luong attention(query=dec step t,
                                     keys/values=enc_outs)
                                 │
                                 ▼
                    [dec_out_t ‖ context_t] → FC Head → (μ, log_b, log_κ)
                                 │
                                 ▼
                     exp() ensures b, κ > 0

    NEW vs v2
    ─────────
    • Per-station learnable embedding concatenated to the raw feature
      vector before the GNN, so the *same* GNN/LSTM weights can express
      station-specific hydrological behaviour (drainage area, baseflow
      index) rather than averaging it away across 26 heterogeneous
      catchments.
    • Luong attention lets the decoder condition on the FULL encoder
      sequence, not just its final compressed state — important
      for multi-week monsoon recession and antecedent-moisture effects
      that a single (h_n, c_n) vector can under-represent.

    NEW in v17.4
    ────────────
    • Per-lead-day learnable embedding, concatenated into the decoder
      input at every step (decoder-only — the encoder has no "lead"
      concept). Additive alongside the existing station embedding;
      nothing removed. Gives the model an explicit handle on
      lead-specific bias with a short (14-step) horizon.
    """
    def __init__(self, enc_channels, dec_channels,
                 spatial_hidden, temporal_hidden, num_stations,
                 dec_max_len, station_emb_dim=8, lead_emb_dim=8, dropout=0.2):
        super().__init__()
        self.spatial_hidden  = spatial_hidden
        self.temporal_hidden = temporal_hidden
        self.num_stations    = num_stations

        # ── Station embedding (NEW in v17) ───────────────────────────────────
        self.station_emb = nn.Embedding(num_stations, station_emb_dim)

        # ── Lead-day embedding, decoder-only (NEW in v17.4) ──────────────────
        self.lead_emb = nn.Embedding(dec_max_len, lead_emb_dim)

        enc_in = enc_channels + station_emb_dim
        dec_in = dec_channels + station_emb_dim + lead_emb_dim

        # ── Shared spatial encoder layers (weights shared enc/dec) ──────────
        self.enc_gnn1 = pyg_nn.SAGEConv(enc_in,         spatial_hidden)
        self.enc_gnn2 = pyg_nn.SAGEConv(spatial_hidden, spatial_hidden)
        self.enc_res  = nn.Linear(enc_in, spatial_hidden, bias=False)

        self.dec_gnn1 = pyg_nn.SAGEConv(dec_in,         spatial_hidden)
        self.dec_gnn2 = pyg_nn.SAGEConv(spatial_hidden, spatial_hidden)
        self.dec_res  = nn.Linear(dec_in, spatial_hidden, bias=False)

        self.ln1 = nn.LayerNorm(spatial_hidden)
        self.ln2 = nn.LayerNorm(spatial_hidden)
        self.act = nn.ELU()
        self.drop = nn.Dropout(dropout)

        # ── Temporal encoder (365-day hindcast) ──────────────────────────────
        self.encoder_rnn = nn.LSTM(spatial_hidden, temporal_hidden,
                                   num_layers=2, batch_first=True,
                                   dropout=dropout)

        # ── Temporal decoder (14-day forecast) ───────────────────────────────
        self.decoder_rnn = nn.LSTM(spatial_hidden, temporal_hidden,
                                   num_layers=2, batch_first=True,
                                   dropout=dropout)

        # ── State transfer: encoder hidden → decoder initial state ────────────
        self.h_transfer = nn.Linear(temporal_hidden, temporal_hidden)
        self.c_transfer = nn.Linear(temporal_hidden, temporal_hidden)

        # ── Luong attention (NEW): decoder query → encoder keys/values ────────
        self.attn_W = nn.Linear(temporal_hidden, temporal_hidden, bias=False)

        # ── Output head: μ, log_b, log_κ per station per horizon step ─────────
        # Input = [decoder_hidden ‖ attention_context]
        self.fc_head = nn.Sequential(
            nn.Linear(temporal_hidden * 2, temporal_hidden // 2),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(temporal_hidden // 2, 3),
        )

    def _gnn_pass(self, x_flat, ei_b, gnn1, gnn2, res_proj):
        """One spatial pass for a single time step."""
        res = res_proj(x_flat)
        h1  = self.drop(self.act(self.ln1(gnn1(x_flat, ei_b))))
        h2  = self.drop(self.act(self.ln2(gnn2(h1, ei_b))))
        return h2 + res   # [B*N, spatial_hidden]

    def _build_ei_batch(self, B, N, ei):
        """Tile edge_index for a batch of B graphs."""
        E  = ei.size(1)
        ei_b  = ei.repeat(1, B)
        offs  = torch.arange(B, device=ei.device).repeat_interleave(E) * N
        return ei_b + offs

    def forward(self, x_enc, x_dec, edge_index):
        """
        x_enc : [B, ENC_LEN, N, enc_channels]
        x_dec : [B, DEC_LEN, N, dec_channels]
        Returns  mu, b, kappa — each [B, DEC_LEN, N, 1]
        """
        B, W_enc, N, F_enc = x_enc.shape
        _, W_dec, _,  F_dec = x_dec.shape

        ei_b = self._build_ei_batch(B, N, edge_index)

        # ── Station embedding, broadcast over batch & time ───────────────────
        station_idx = torch.arange(N, device=x_enc.device)
        emb = self.station_emb(station_idx)                  # [N, emb_dim]
        emb_enc = emb.unsqueeze(0).expand(B, -1, -1)          # [B, N, emb_dim]

        # ── Lead-day embedding, broadcast over batch & station (NEW in v17.4) ─
        lead_idx = torch.arange(W_dec, device=x_dec.device)
        lead_e   = self.lead_emb(lead_idx)                            # [W_dec, lead_dim]
        lead_e_b = lead_e.unsqueeze(0).unsqueeze(2).expand(B, W_dec, N, -1)  # [B, W_dec, N, lead_dim]

        # ── Encoder spatial pass ──────────────────────────────────────────────
        enc_spatial = []
        for t in range(W_enc):
            x_t = torch.cat([x_enc[:, t], emb_enc], dim=-1).reshape(B * N, F_enc + emb.shape[-1])
            h = self._gnn_pass(x_t, ei_b, self.enc_gnn1, self.enc_gnn2, self.enc_res)
            enc_spatial.append(h.view(B * N, 1, -1))
        enc_spatial = torch.cat(enc_spatial, dim=1)   # [B*N, W_enc, H_sp]

        # ── Encode history → all outputs + final (h_n, c_n) ──────────────────
        enc_outs, (h_n, c_n) = self.encoder_rnn(enc_spatial)
        # enc_outs: [B*N, W_enc, H_t]  — kept in full for attention (NEW)

        # ── Transfer encoder state to decoder ────────────────────────────────
        h_dec = torch.tanh(self.h_transfer(h_n))
        c_dec = self.c_transfer(c_n)

        # ── Decoder spatial pass ──────────────────────────────────────────────
        dec_spatial = []
        for t in range(W_dec):
            x_t = torch.cat([x_dec[:, t], emb_enc, lead_e_b[:, t]], dim=-1).reshape(
                B * N, F_dec + emb.shape[-1] + lead_e_b.shape[-1])
            h = self._gnn_pass(x_t, ei_b, self.dec_gnn1, self.dec_gnn2, self.dec_res)
            dec_spatial.append(h.view(B * N, 1, -1))
        dec_spatial = torch.cat(dec_spatial, dim=1)   # [B*N, W_dec, H_sp]

        # ── Decode future horizon (LSTM) ──────────────────────────────────────
        dec_out, _ = self.decoder_rnn(dec_spatial, (h_dec, c_dec))
        # dec_out: [B*N, W_dec, H_t]

        # ── Luong attention: each decoder step attends over enc_outs (NEW) ────
        # score_t = dec_out_t · W · enc_outs^T   → softmax over W_enc
        proj_enc   = self.attn_W(enc_outs)                       # [B*N, W_enc, H_t]
        scores     = torch.bmm(dec_out, proj_enc.transpose(1, 2)) # [B*N, W_dec, W_enc]
        attn_w     = torch.softmax(scores, dim=-1)
        context    = torch.bmm(attn_w, enc_outs)                  # [B*N, W_dec, H_t]

        fused = torch.cat([dec_out, context], dim=-1)             # [B*N, W_dec, 2*H_t]

        # ── Distributional output ─────────────────────────────────────────────
        params = self.fc_head(fused)              # [B*N, W_dec, 3]
        params = params.view(B, N, W_dec, 3).permute(0, 2, 1, 3)
        # → [B, W_dec, N, 3]

        mu    = params[..., 0:1]
        b     = torch.exp(params[..., 1:2])      # strictly positive
        kappa = torch.exp(params[..., 2:3])      # strictly positive
        return mu, b, kappa


model     = GodavariFloodForecasterV17(ENC_CHANNELS, DEC_CHANNELS,
                                       SPATIAL_HIDDEN, TEMPORAL_HIDDEN,
                                       NUM_STATIONS, DEC_LEN,
                                       STATION_EMB_DIM, LEAD_EMB_DIM, DROPOUT)
model     = model.to(device)

# ── Loss: peak-sharpening CMAL (v17: log-cosh, higher weight) ──────────────────
criterion = HydrologicalPeakCMALLoss(peak_weight=0.8)
# Compute the 90th-percentile of training targets (log-scaled) as peak threshold
_train_targets = flow_log_scaled[train_idx]
_peak_thr = float(np.nanpercentile(_train_targets[np.isfinite(_train_targets)], 90))
criterion.set_threshold(_peak_thr)
print(f'   Peak-sharpening threshold (log-scaled): {_peak_thr:.4f}')

optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)

# CosineAnnealingWarmRestarts: T_0=30 → restarts every 30 epochs, min_lr=1e-6
scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
    optimizer, T_0=30, T_mult=1, eta_min=1e-6)

total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f'\n✅ Model built — {total_params:,} trainable parameters')

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 8: TRAINING LOOP
# ══════════════════════════════════════════════════════════════════════════════
if RUN_TRAINING:
    print('\n── Training ──')
    best_val_loss = float('inf')
    patience_ctr  = 0
    train_losses  = []
    val_losses    = []

    for epoch in range(1, EPOCHS + 1):
        # ── Train ─────────────────────────────────────────────────────────────────
        model.train()
        ep_train = 0.0
        for x_enc, x_dec, y_tgt in train_dl:
            x_enc = x_enc.to(device)     # [B, ENC_LEN, N, C_enc]
            x_dec = x_dec.to(device)     # [B, DEC_LEN, N, C_dec]
            y_tgt = y_tgt.to(device)     # [B, DEC_LEN, N, 1]

            optimizer.zero_grad()
            mu, b, kappa = model(x_enc, x_dec, edge_index)
            loss = criterion(mu, b, kappa, y_tgt)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()
            ep_train += loss.item()

        ep_train /= max(len(train_dl), 1)
        train_losses.append(ep_train)

        # ── Validate ──────────────────────────────────────────────────────────────
        model.eval()
        ep_val = 0.0
        with torch.no_grad():
            for x_enc, x_dec, y_tgt in val_dl:
                x_enc = x_enc.to(device)
                x_dec = x_dec.to(device)
                y_tgt = y_tgt.to(device)
                mu, b, kappa = model(x_enc, x_dec, edge_index)
                ep_val += criterion(mu, b, kappa, y_tgt).item()
        ep_val /= max(len(val_dl), 1)
        val_losses.append(ep_val)
        scheduler.step(epoch - 1)   # CosineAnnealingWarmRestarts takes epoch index

        # ── Checkpoint & early stopping ───────────────────────────────────────────
        if ep_val < best_val_loss:
            best_val_loss = ep_val
            patience_ctr  = 0
            torch.save({
                'epoch':        epoch,
                'model_state':  model.state_dict(),
                'optimizer':    optimizer.state_dict(),
                'val_loss':     ep_val,
                'enc_channels': ENC_CHANNELS,
                'dec_channels': DEC_CHANNELS,
            }, MODEL_PT)
            flag = ' ✅ (best)'
        else:
            patience_ctr += 1
            flag = f'  [{patience_ctr}/{PATIENCE}]'

        if epoch % 5 == 0 or epoch == 1:
            print(f'  Epoch {epoch:3d}/{EPOCHS}  '
                  f'train={ep_train:.4f}  val={ep_val:.4f}{flag}')

        if patience_ctr >= PATIENCE:
            print(f'\n  Early stopping at epoch {epoch}')
            break

    print(f'\n✅ Training done — best val loss: {best_val_loss:.4f}')

    # ── Plot training curves ───────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(train_losses, label='Train NLL', linewidth=1.5)
    ax.plot(val_losses,   label='Val NLL',   linewidth=1.5)
    ax.set_xlabel('Epoch'); ax.set_ylabel('Asymmetric Laplacian NLL')
    ax.set_title('Godavari Flood Forecaster — Training Curve')
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(f'{PLOTS_DIR}/training_curve.png', dpi=150)
    plt.close(fig)
    print(f'  Saved: {PLOTS_DIR}/training_curve.png')
else:
    print('\n── Skipping training (RUN_TRAINING=False) — reusing existing checkpoint ──')

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 9: RETURN-PERIOD THRESHOLDS
# ══════════════════════════════════════════════════════════════════════════════

def compute_return_period_thresholds(flow_matrix):
    """
    Compute 1-year, 2-year, 5-year return period flood thresholds per station
    using percentile exceedance on monsoon-season (JJAS) flows.

    Rationale: The Godavari has extreme inter-annual flow variance.
    Annual Maximum Series (AMS / Gumbel) inflates 2-yr and 5-yr thresholds
    to unrealistic levels because a handful of catastrophic monsoon years
    dominate the AMS distribution.  Using JJAS percentiles gives thresholds
    that are physically grounded and produce non-NaN F1 scores.

    Percentile mapping (tuned to Godavari flood frequency):
        1-yr RP  → 90th percentile of JJAS flows
        2-yr RP  → 96th percentile of JJAS flows
        5-yr RP  → 99th percentile of JJAS flows

    Parameters
    ----------
    flow_matrix : [T, N]  — real-space discharge (m³/s)

    Returns
    -------
    dict  {1: [N], 2: [N], 5: [N]}  — thresholds in m³/s
    """
    pct_map = {1: 90, 2: 96, 5: 99}
    thresholds = {rp: [] for rp in pct_map}

    # Month array aligned to the full time_axis
    months = pd.Series(time_axis).dt.month.values
    jjas_mask = np.isin(months, [6, 7, 8, 9])

    for si in range(NUM_STATIONS):
        col   = flow_matrix[:, si]
        valid = np.isfinite(col) & (col > 0)

        # Prefer monsoon-only sample if large enough; fall back to full year
        monsoon_valid = col[jjas_mask & valid]
        src = monsoon_valid if len(monsoon_valid) >= 100 else col[valid]

        for rp, pct in pct_map.items():
            thresholds[rp].append(float(np.percentile(src, pct)))

    return {k: np.array(v) for k, v in thresholds.items()}


# Compute thresholds on full imputed record (real m³/s)
rp_thresholds = compute_return_period_thresholds(flow_vals)
print('\n── Return-period thresholds (m³/s) ──')
print(f'  {"Station":>8}  {"1-yr":>10}  {"2-yr":>10}  {"5-yr":>10}')
for si, sid in enumerate(SELECTED_STATIONS):
    print(f'  {sid:>8}  '
          f'{rp_thresholds[1][si]:>10.0f}  '
          f'{rp_thresholds[2][si]:>10.0f}  '
          f'{rp_thresholds[5][si]:>10.0f}')

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 10: LOAD BEST CHECKPOINT + FORECAST/EVAL HELPER FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════════

# Load best checkpoint saved during v17 training
if not os.path.exists(MODEL_PT):
    raise FileNotFoundError(
        f'Could not find "{MODEL_PT}" in the working directory.\n'
        f'Make sure RUN_TRAINING=True and that training completed successfully '
        f'(the best checkpoint is auto-saved to "{MODEL_PT}" during training).'
    )
ckpt = torch.load(MODEL_PT, map_location=device)
model.load_state_dict(ckpt['model_state'])
model.eval()
print(f'\n── Loaded best v17 checkpoint: epoch {ckpt["epoch"]}  val_loss={ckpt["val_loss"]:.4f} ──')

def run_forecast_window(t_start_enc, t_end):
    """
    Run a single forecast pass.
    t_start_enc : first day of encoder window
    t_end       : last day of decoder window (exclusive)
    Returns mu, b, kappa — [1, DEC_LEN, N, 1] each
    """
    x_enc = build_X_enc(t_start_enc, t_start_enc + ENC_LEN)   # [ENC, N, C]
    x_dec = build_X_dec(t_start_enc + ENC_LEN, t_end)          # [DEC, N, C]
    x_enc_t = torch.FloatTensor(x_enc).unsqueeze(0).to(device)  # [1, ENC, N, C]
    x_dec_t = torch.FloatTensor(x_dec).unsqueeze(0).to(device)
    with torch.no_grad():
        mu, b, kappa = model(x_enc_t, x_dec_t, edge_index)
    return (mu.cpu().numpy().squeeze(0),    # [DEC, N, 1]
            b.cpu().numpy().squeeze(0),
            kappa.cpu().numpy().squeeze(0))


def cmal_quantile(p, mu_s, b_s, k_s):
    """Analytical quantile of the CMAL (Asymmetric Laplacian) distribution."""
    thresh = 1.0 / (1.0 + k_s ** 2)
    return np.where(
        p <= thresh,
        mu_s + (b_s / k_s) * np.log(np.clip(2 * p * (k_s ** 2 + 1) / 2, 1e-10, None)),
        mu_s - b_s * k_s * np.log(np.clip(2 * (1 - p) * (k_s ** 2 + 1) / 2, 1e-10, None)),
    )


def _decode_step(d, si, mu_sc, b_sc, kap_sc):
    """
    Convert one decoder step for one station from log-scaled space to m³/s.
    Returns (mu_real, lo_real, hi_real) using the real CMAL 80% interval
    (NOT a placeholder ±30% band).
    """
    def _inv(val_sc):
        v = val_sc * (flow_max[si] - flow_min[si]) + flow_min[si]
        return max(0.0, float(inv_log_transform(np.array([v]))[0]))

    mu_real = _inv(mu_sc[d, si, 0])
    lo_sc   = cmal_quantile(0.10, mu_sc[d, si, 0], b_sc[d, si, 0], kap_sc[d, si, 0])
    hi_sc   = cmal_quantile(0.90, mu_sc[d, si, 0], b_sc[d, si, 0], kap_sc[d, si, 0])
    return mu_real, _inv(lo_sc), _inv(hi_sc)

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 11: MULTI-LEAD TEST-SET EVALUATION — ALL 26 STATIONS
#
# Non-overlapping DEC_LEN-stride windows across [test_start_date → TEST_END_CAP].
# FIX (carried over from v15→v16): every decoder step (d = 0..6) is collected
# from every window, giving a CONTINUOUS daily series for hydrograph plots.
# Per-lead metrics then use only the subset of steps matching that lead
# (d = L-1), so metrics are still fair comparisons across leads.
# The original v8 multilead version only saved one step per window per lead,
# producing a sparse 1-in-30-day series that broke the hydrograph shape —
# this is fixed here exactly as it was for v15/v16.
# ══════════════════════════════════════════════════════════════════════════════

def evaluate_period_multilead(sid, s_str, e_str, leads=EVAL_LEADS):
    """
    Slide non-overlapping DEC_LEN windows across [s_str, e_str] for one station.

    ALL decoder steps (d=0..DEC_LEN-1) are collected in every window, producing
    a continuous daily series (used for hydrograph plots) WITH real CMAL
    prediction intervals.  Per-lead records isolate only step d = L-1 for
    lead L, used for NSE/KGE/F1 metrics.

    Returns
    -------
    lead_dfs : dict { lead_int : DataFrame(dates, obs, mu, pi_low, pi_high) }
    full_df  : DataFrame(dates, obs, mu, pi_low, pi_high)
               Complete daily series — ALL steps from ALL windows concatenated.
               Use this for hydrograph plots so the shape is correct.
    """
    si    = id_to_idx[sid]
    s_ts  = pd.Timestamp(s_str)
    e_ts  = pd.Timestamp(e_str)
    t_idx = np.where((time_axis >= s_ts) & (time_axis <= e_ts))[0]

    lead_set = set(leads)
    records  = {L: {'dates': [], 'obs': [], 'mu': [], 'pi_low': [], 'pi_high': []}
                for L in leads}
    full_rec = {'dates': [], 'obs': [], 'mu': [], 'pi_low': [], 'pi_high': []}

    for ws in range(t_idx[0], t_idx[-1] - DEC_LEN + 2, DEC_LEN):
        we = ws + DEC_LEN
        if ws < ENC_LEN:
            continue
        mu_sc, b_sc, kap_sc = run_forecast_window(ws - ENC_LEN, we)

        # ── iterate over ALL decoder steps (d = 0 … DEC_LEN-1) ───────────────
        for d in range(DEC_LEN):
            target_t = ws + d
            if target_t > t_idx[-1] or target_t >= T:
                continue

            mu_r, lo_r, hi_r = _decode_step(d, si, mu_sc, b_sc, kap_sc)
            obs_r  = float(flow_vals[target_t, si])
            date_t = time_axis[target_t]

            # Full continuous record (all steps → daily hydrograph)
            full_rec['dates'].append(date_t)
            full_rec['obs'].append(obs_r)
            full_rec['mu'].append(mu_r)
            full_rec['pi_low'].append(lo_r)
            full_rec['pi_high'].append(hi_r)

            # Per-lead record: only save if this decoder step matches a lead
            L = d + 1          # lead day (1-indexed)
            if L in lead_set:
                records[L]['dates'].append(date_t)
                records[L]['obs'].append(obs_r)
                records[L]['mu'].append(mu_r)
                records[L]['pi_low'].append(lo_r)
                records[L]['pi_high'].append(hi_r)

    lead_dfs = {L: pd.DataFrame(records[L]) for L in leads}
    full_df  = pd.DataFrame(full_rec)
    return lead_dfs, full_df


print(f'\n── Evaluating TEST period {test_start_date} → {test_end_date} ')
print(f'    Leads: {EVAL_LEADS} days  |  {NUM_STATIONS} stations ──')

multilead_summary = []   # one row per (station, lead)
test_results_full  = {}   # continuous daily series for hydrograph plots
test_results_lead1 = {}   # lead-1 only subset for scatter metrics

for sid in SELECTED_STATIONS:
    si = id_to_idx[sid]
    # returns (per-lead dicts, full continuous daily df)
    lead_dfs, full_df = evaluate_period_multilead(
        sid, str(test_start_date), str(test_end_date))
    if not full_df.empty:
        test_results_full[sid] = full_df

    for L in EVAL_LEADS:
        df = lead_dfs[L]
        if df.empty:
            continue

        obs = df['obs'].values
        sim = df['mu'].values
        valid = np.isfinite(obs) & np.isfinite(sim) & (obs >= 0)

        nse = calc_nse(obs[valid], sim[valid])
        kge = calc_kge(obs[valid], sim[valid])

        # F1 @ 1, 2, 5-yr return periods
        tolerance = 2
        rp_metrics = {}
        for rp in [1, 2, 5]:
            thr     = rp_thresholds[rp][si]
            obs_exc = obs > thr
            sim_exc = sim > thr

            tp, fp, fn = 0, 0, 0
            for oed in np.where(obs_exc)[0]:
                window = range(max(0, oed - tolerance),
                               min(len(sim_exc), oed + tolerance + 1))
                if any(sim_exc[w] for w in window):
                    tp += 1
                else:
                    fn += 1
            for sed in np.where(sim_exc)[0]:
                window = range(max(0, sed - tolerance),
                               min(len(obs_exc), sed + tolerance + 1))
                if not any(obs_exc[w] for w in window):
                    fp += 1

            prec = tp / (tp + fp) if (tp + fp) > 0 else np.nan
            rec  = tp / (tp + fn) if (tp + fn) > 0 else np.nan
            f1   = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else np.nan
            rp_metrics[rp] = f1

        if L == 1:
            test_results_lead1[sid] = df   # subset for scatter panel

        multilead_summary.append({
            'station':     sid,
            'lead_days':   L,
            'period':      f'{test_start_date}_{test_end_date}',
            'n_windows':   valid.sum(),
            'nse':         round(nse, 4) if not np.isnan(nse) else None,
            'kge':         round(kge, 4) if not np.isnan(kge) else None,
            'f1_1yr':      round(rp_metrics[1], 4) if not np.isnan(rp_metrics[1]) else None,
            'f1_2yr':      round(rp_metrics[2], 4) if not np.isnan(rp_metrics[2]) else None,
            'f1_5yr':      round(rp_metrics[5], 4) if not np.isnan(rp_metrics[5]) else None,
            'thr_1yr_m3s': round(rp_thresholds[1][si], 1),
            'thr_2yr_m3s': round(rp_thresholds[2][si], 1),
            'thr_5yr_m3s': round(rp_thresholds[5][si], 1),
        })

        print(f'  Station {sid:>5}  Lead {L:>2}d   ' +
              f'NSE={nse:.3f}  KGE={kge:.3f}  ' +
              f'F1(1yr)={rp_metrics[1]:.3f}  ' +
              f'F1(2yr)={rp_metrics[2] if not np.isnan(rp_metrics[2]) else float("nan"):.3f}')

multilead_df = pd.DataFrame(multilead_summary)
multilead_df.to_csv(RESULTS_CSV_MULTILEAD, index=False)
print(f'\n✅ Saved: {RESULTS_CSV_MULTILEAD}')

# ── Per-lead summary table ────────────────────────────────────────────────────
print('\n── Mean NSE / KGE / F1(1yr) by lead day (all 26 stations) ──')
for L in EVAL_LEADS:
    sub = multilead_df[multilead_df['lead_days'] == L]
    print(f'  Lead {L:>2}d   ' +
          f'Mean NSE={sub["nse"].mean():.4f}   ' +
          f'Mean KGE={sub["kge"].mean():.4f}   ' +
          f'Mean F1(1yr)={sub["f1_1yr"].mean():.4f}')

# Gather lead-1 NSE/KGE for plot titles
lead1_metrics = {
    row['station']: (row['nse'] or np.nan, row['kge'] or np.nan)
    for row in multilead_summary if row['lead_days'] == 1
}

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 12: DIAGNOSTIC PLOTS — TEST SET, ALL 26 STATIONS  (NSE/KGE annotated)
#
# FIX (carried over from v15→v16): Panel 1 (hydrograph) now uses the
# CONTINUOUS daily full_df (all decoder steps) instead of the sparse
# lead-1-only series, AND uses real CMAL prediction intervals instead of
# the previous ±30% placeholder band.
# ══════════════════════════════════════════════════════════════════════════════

def _make_diagnostic_plot(sid, full_df, lead1_df, nse_l1, kge_l1, out_path):
    """
    Panel 1 (hydrograph) : uses full_df — continuous daily series (all decoder
                           steps), with REAL CMAL 80% prediction intervals.
    Panel 2 (scatter)    : uses lead1_df — sparse lead-1 only points, each a
                           true 1-day-ahead forecast.
    """
    si  = id_to_idx[sid]

    obs_f = full_df['obs'].values
    mu_f  = full_df['mu'].values
    lo_f  = full_df['pi_low'].values
    hi_f  = full_df['pi_high'].values
    dts_f = full_df['dates'].values

    obs_s = lead1_df['obs'].values
    mu_s  = lead1_df['mu'].values
    dts_s = lead1_df['dates'].values

    fig, axes = plt.subplots(2, 1, figsize=(16, 9))

    # ── Panel 1: continuous hydrograph ────────────────────────────────────
    ax = axes[0]
    ax.fill_between(dts_f, lo_f, hi_f, alpha=0.25, color='steelblue', label='80% PI')
    ax.plot(dts_f, obs_f, 'k-', linewidth=1.2, label='Observed')
    ax.plot(dts_f, mu_f,  '--', linewidth=1.2, color='steelblue', label='Forecast μ (all leads)')
    for rp, col in [(1, 'gold'), (2, 'orange'), (5, 'red')]:
        thr = rp_thresholds[rp][si]
        ax.axhline(thr, linestyle=':', linewidth=0.9, color=col,
                   label=f'{rp}-yr RP ({thr:.0f} m³/s)')
    ax.set_ylabel('Discharge (m³/s)')
    ax.set_title(
        f'Station {sid} — TEST {test_start_date} → {test_end_date}  |  '
        f'Lead-1 NSE = {nse_l1:.3f}   KGE = {kge_l1:.3f}')
    ax.legend(fontsize=8, ncol=3); ax.grid(alpha=0.3)

    # ── Panel 2: lead-1 obs vs forecast scatter ───────────────────────────
    ax = axes[1]
    months = pd.to_datetime(dts_s).month
    jjas   = np.isin(months, [6, 7, 8, 9])
    valid  = np.isfinite(obs_s) & np.isfinite(mu_s)
    ax.scatter(obs_s[valid & ~jjas], mu_s[valid & ~jjas],
               alpha=0.3, s=6, c='grey', label='Non-monsoon')
    ax.scatter(obs_s[valid & jjas],  mu_s[valid & jjas],
               alpha=0.5, s=10, c='orangered', label='Monsoon (JJAS)')
    if valid.any():
        mx_val = np.nanmax([obs_s[valid].max(), mu_s[valid].max()])
        ax.plot([0, mx_val], [0, mx_val], 'k--', linewidth=0.8, label='1:1 line')
    ax.set_xlabel('Observed (m³/s)'); ax.set_ylabel('Forecast μ (m³/s)')
    ax.set_title(f'Station {sid} — Obs vs Lead-1 Forecast   |   NSE = {nse_l1:.3f}')
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f'  Saved: {out_path}')


for sid in SELECTED_STATIONS:
    if sid not in test_results_full:
        continue
    if sid not in test_results_lead1:
        print(f'  ⚠️  Station {sid}: no lead-1 data available — skipping plot')
        continue
    nse_l1, kge_l1 = lead1_metrics.get(sid, (np.nan, np.nan))
    _make_diagnostic_plot(
        sid,
        full_df=test_results_full[sid],       # continuous daily → hydrograph panel
        lead1_df=test_results_lead1[sid],     # lead-1 only     → scatter panel
        nse_l1=nse_l1,
        kge_l1=kge_l1,
        out_path=f'{PLOTS_DIR}/station_{sid}_test.png')


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 12B: b / κ SENSITIVITY ANALYSIS — LOW vs HIGH DISCHARGE PERCENTILES
#
# (Same analysis added to v16 for the static-feature LSTM model — applied
# here to the GNN-based v8 architecture for direct comparison.)
#
# The CMAL (Asymmetric Laplacian) loss has two shape parameters per
# prediction:
#     b      → overall scale (uncertainty width, always > 0)
#     kappa  → asymmetry      (kappa > 1 penalizes UNDER-prediction harder,
#                               kappa < 1 penalizes OVER-prediction harder,
#                               kappa = 1 is the symmetric Laplace case)
#
# Recall the loss term (HydrologicalPeakCMALLoss.forward):
#     diff = target - mu
#     abs_err = diff * kappa        if diff >= 0   (target > mu → UNDER-pred)
#             = -diff / kappa       if diff <  0   (target < mu → OVER-pred)
#     loss   = log(b) + log(kappa + 1/kappa) + abs_err / b
#
# This section pools (mu, b, kappa) samples from every TEST-period decoder
# step (all leads, all stations), bins each station's predictions into
# percentile groups (driest 20% → highest 20%/peaks), and produces box
# plots of b and kappa for each bin — revealing whether the GNN's loss
# became more sensitive to under-prediction precisely at flood peaks.
# ══════════════════════════════════════════════════════════════════════════════

N_PCTL_BINS = 5
BIN_LABELS  = ['Q1 (driest 20%)', 'Q2', 'Q3', 'Q4', 'Q5 (peak flows)']


def collect_bkappa_samples(sid, s_str, e_str):
    """
    Collect raw (mu_real, b, kappa) for EVERY decoder step (all 7 leads)
    across the TEST period for one station.

    b and kappa are kept in their NATIVE network-output space (the same
    space the CMAL loss operates in) — NOT inverse-transformed.
    """
    si    = id_to_idx[sid]
    s_ts  = pd.Timestamp(s_str)
    e_ts  = pd.Timestamp(e_str)
    t_idx = np.where((time_axis >= s_ts) & (time_axis <= e_ts))[0]

    mu_list, b_list, k_list = [], [], []
    for ws in range(t_idx[0], t_idx[-1] - DEC_LEN + 2, DEC_LEN):
        we = ws + DEC_LEN
        if ws < ENC_LEN:
            continue
        mu_sc, b_sc, kap_sc = run_forecast_window(ws - ENC_LEN, we)

        for d in range(DEC_LEN):
            target_t = ws + d
            if target_t > t_idx[-1] or target_t >= T:
                continue
            mu_r, _, _ = _decode_step(d, si, mu_sc, b_sc, kap_sc)
            mu_list.append(mu_r)
            b_list.append(float(b_sc[d, si, 0]))
            k_list.append(float(kap_sc[d, si, 0]))

    return pd.DataFrame({'mu': mu_list, 'b': b_list, 'kappa': k_list})


print(f'\n── Collecting b / κ samples across TEST period for percentile analysis ──')

bkappa_frames = []
for sid in SELECTED_STATIONS:
    df_s = collect_bkappa_samples(sid, str(test_start_date), str(test_end_date))
    if df_s.empty:
        continue

    try:
        df_s['bin'] = pd.qcut(df_s['mu'], N_PCTL_BINS, labels=False, duplicates='drop')
    except ValueError:
        print(f'   ⚠️  Station {sid}: insufficient variation for {N_PCTL_BINS}-bin qcut — skipped')
        continue

    df_s['station'] = sid
    bkappa_frames.append(df_s)
    print(f'   Station {sid:>5}: {len(df_s):>5} samples collected')

bkappa_all = pd.concat(bkappa_frames, ignore_index=True)
n_bins_actual = bkappa_all['bin'].nunique()
print(f'\n✅ Pooled {len(bkappa_all)} (mu, b, kappa) samples across '
      f'{len(bkappa_frames)} stations  |  {n_bins_actual} percentile bins')

# ── Summary statistics per bin (saved to CSV) ─────────────────────────────────
bkappa_stats = (
    bkappa_all.groupby('bin')
    .agg(
        n_samples   = ('mu',    'count'),
        mu_mean     = ('mu',    'mean'),
        mu_median   = ('mu',    'median'),
        b_mean      = ('b',     'mean'),
        b_median    = ('b',     'median'),
        b_std       = ('b',     'std'),
        kappa_mean  = ('kappa', 'mean'),
        kappa_median= ('kappa', 'median'),
        kappa_std   = ('kappa', 'std'),
    )
    .reset_index()
)
bkappa_stats['bin_label'] = bkappa_stats['bin'].apply(
    lambda i: BIN_LABELS[i] if i < len(BIN_LABELS) else f'Q{i+1}')
bkappa_stats.to_csv(BKAPPA_CSV, index=False)
print(f'\n✅ Saved: {BKAPPA_CSV}')
print(bkappa_stats.to_string(index=False))

print('\n── Interpretation guide ──')
print('   kappa > 1  →  loss penalizes UNDER-prediction more (model pushed to avoid underpredicting)')
print('   kappa < 1  →  loss penalizes OVER-prediction more  (model pushed to avoid overpredicting)')
print('   kappa = 1  →  symmetric loss (no preference)')
mean_low_k  = bkappa_stats.loc[bkappa_stats['bin'] == bkappa_stats['bin'].min(), 'kappa_mean'].values[0]
mean_high_k = bkappa_stats.loc[bkappa_stats['bin'] == bkappa_stats['bin'].max(), 'kappa_mean'].values[0]
print(f'   Mean kappa @ lowest-flow bin : {mean_low_k:.4f}')
print(f'   Mean kappa @ peak-flow bin   : {mean_high_k:.4f}')
if mean_high_k > mean_low_k:
    print('   → Model became MORE averse to under-prediction at flood peaks (desirable for safety)')
else:
    print('   → Model became LESS averse to under-prediction at flood peaks (worth investigating further)')

# ── Box plots: b and kappa by percentile bin ──────────────────────────────────
present_bins = sorted(bkappa_all['bin'].unique())
b_data       = [bkappa_all.loc[bkappa_all['bin'] == bi, 'b'].values     for bi in present_bins]
kappa_data   = [bkappa_all.loc[bkappa_all['bin'] == bi, 'kappa'].values for bi in present_bins]
labels_used  = [BIN_LABELS[bi] if bi < len(BIN_LABELS) else f'Q{bi+1}' for bi in present_bins]

fig, axes = plt.subplots(1, 2, figsize=(15, 6))

# Panel 1: b (scale parameter)
ax = axes[0]
bp1 = ax.boxplot(b_data, labels=labels_used, patch_artist=True, showfliers=False)
for patch in bp1['boxes']:
    patch.set_facecolor('steelblue'); patch.set_alpha(0.6)
ax.set_ylabel('b  (scale parameter, log-flow space)')
ax.set_title('CMAL scale parameter (b) by discharge percentile')
ax.grid(alpha=0.3, axis='y')
ax.tick_params(axis='x', rotation=20)

# Panel 2: kappa (asymmetry parameter)
ax = axes[1]
bp2 = ax.boxplot(kappa_data, labels=labels_used, patch_artist=True, showfliers=False)
for patch in bp2['boxes']:
    patch.set_facecolor('orangered'); patch.set_alpha(0.6)
ax.axhline(1.0, color='black', linestyle='--', linewidth=1.2,
           label='κ = 1 (symmetric loss)')
ax.set_ylabel('κ  (asymmetry parameter)')
ax.set_title('CMAL asymmetry parameter (κ) by discharge percentile\n'
             '(κ>1: penalizes under-prediction more · κ<1: penalizes over-prediction more)')
ax.legend(fontsize=9)
ax.grid(alpha=0.3, axis='y')
ax.tick_params(axis='x', rotation=20)

fig.suptitle(
    f'b / κ Sensitivity Across Discharge Percentiles — All {len(bkappa_frames)} Stations Pooled '
    f'(v17, GNN model)\n'
    f'TEST period {test_start_date} → {test_end_date}  |  N = {len(bkappa_all)} samples',
    fontsize=12)
fig.tight_layout(rect=[0, 0, 1, 0.93])

bkappa_plot_path = f'{PLOTS_DIR}/bkappa_percentile_boxplot.png'
fig.savefig(bkappa_plot_path, dpi=150)
plt.close(fig)
print(f'\n✅ Saved: {bkappa_plot_path}')


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 13: OPERATIONAL FORECAST (last 365 days → next 14 days)
# ══════════════════════════════════════════════════════════════════════════════

print('\n── Operational 14-day forecast from end of record ──')
t_enc_start = T - ENC_LEN - DEC_LEN
t_dec_start = T - DEC_LEN

x_enc_op = build_X_enc(t_enc_start, t_enc_start + ENC_LEN)
x_dec_op = build_X_dec(t_dec_start, T)

x_enc_op_t = torch.FloatTensor(x_enc_op).unsqueeze(0).to(device)
x_dec_op_t = torch.FloatTensor(x_dec_op).unsqueeze(0).to(device)

with torch.no_grad():
    mu_op, b_op, kap_op = model(x_enc_op_t, x_dec_op_t, edge_index)

mu_op  = mu_op.cpu().numpy().squeeze(0)    # [7, N, 1]
b_op   = b_op.cpu().numpy().squeeze(0)
kap_op = kap_op.cpu().numpy().squeeze(0)

# Build forecast dates
last_obs_date   = time_axis[-DEC_LEN - 1]
forecast_dates  = pd.date_range(start=time_axis[-DEC_LEN], periods=DEC_LEN, freq='D')

# Convert μ to real m³/s
op_rows = []
for d in range(DEC_LEN):
    row = {'forecast_date': forecast_dates[d]}
    for si, sid in enumerate(SELECTED_STATIONS):
        mu_log  = mu_op[d, si, 0] * (flow_max[si] - flow_min[si]) + flow_min[si]
        mu_real = float(inv_log_transform(np.array([mu_log]))[0])
        mu_real = max(0.0, mu_real)
        row[f'q_mu_{sid}'] = round(mu_real, 2)

        # Flood alert flag: does μ exceed 1-year RP threshold?
        row[f'alert_{sid}'] = int(mu_real > rp_thresholds[1][si])
    op_rows.append(row)

op_df = pd.DataFrame(op_rows)
op_df.to_csv(OPERATIONAL_CSV, index=False)

print('\n  14-day operational forecast (μ in m³/s):')
print(op_df[['forecast_date'] + [f'q_mu_{sid}' for sid in SELECTED_STATIONS]]
      .to_string(index=False))

alert_cols = [f'alert_{sid}' for sid in SELECTED_STATIONS]
if op_df[alert_cols].any().any():
    print('\n  ⚠️  FLOOD ALERTS (μ > 1-yr return period):')
    for _, row in op_df.iterrows():
        alerts = [sid for sid in SELECTED_STATIONS if row[f'alert_{sid}'] == 1]
        if alerts:
            print(f'    {row["forecast_date"].date()}  →  stations: {alerts}')
else:
    print('\n  ✅ No stations exceed 1-year return period threshold in the 14-day window.')

print(f'\n✅ Saved: {OPERATIONAL_CSV}')
print(f'✅ All outputs written to:')
print(f'   {MODEL_PT}   (v17 trained weights)')
print(f'   {RESULTS_CSV_MULTILEAD}   ← NSE/KGE/F1 per station per lead day (1-{DEC_LEN})')
print(f'   {BKAPPA_CSV}   ← b/κ summary stats by discharge percentile  (NEW in v17)')
print(f'   {PLOTS_DIR}/bkappa_percentile_boxplot.png   ← b/κ box plots  (NEW in v17)')
print(f'   {OPERATIONAL_CSV}')
print(f'   {PLOTS_DIR}/')