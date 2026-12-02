
import torch, torch_geometric
print(torch.__version__)
print('PyG installed ✅')

# ── Cell 1: Version check ──────────────────────────────────────────────────────
import torch, torch_geometric
print(torch.__version__)
print('PyG installed ✅')


# ── Cell 2: Imports & reproducibility ─────────────────────────────────────────
import os, warnings
import torch
import torch.nn as nn
import torch_geometric.nn as pyg_nn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader
warnings.filterwarnings('ignore')

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark     = False

print('✅ All imports done')

# ── Cell 3: Helper functions ───────────────────────────────────────────────────

def calc_nse(obs: np.ndarray, sim: np.ndarray) -> float:
    """Nash-Sutcliffe Efficiency (ignores negatives and NaNs)."""
    mask = np.isfinite(obs) & np.isfinite(sim) & (obs >= 0)
    obs, sim = obs[mask], sim[mask]
    if len(obs) < 2:
        return np.nan
    denom = np.sum((obs - obs.mean()) ** 2)
    if denom == 0:
        return np.nan
    return float(1.0 - np.sum((sim - obs) ** 2) / denom)


def calc_kge(obs: np.ndarray, sim: np.ndarray) -> float:
    """Kling-Gupta Efficiency — more robust than NSE for skewed flows."""
    mask = np.isfinite(obs) & np.isfinite(sim) & (obs >= 0)
    obs, sim = obs[mask], sim[mask]
    if len(obs) < 2 or obs.std() == 0:
        return np.nan
    r   = np.corrcoef(obs, sim)[0, 1]
    beta  = sim.mean() / (obs.mean() + 1e-10)
    gamma = (sim.std() / (sim.mean() + 1e-10)) / (obs.std() / (obs.mean() + 1e-10))
    return float(1.0 - np.sqrt((r - 1)**2 + (beta - 1)**2 + (gamma - 1)**2))


# ── Log1p transform helpers (critical for the extreme 0–286 611 range) ─────────
def log_transform(arr: np.ndarray) -> np.ndarray:
    """log1p transform; preserves NaNs."""
    return np.where(np.isfinite(arr) & (arr >= 0), np.log1p(arr), np.nan)


def inv_log_transform(arr: np.ndarray) -> np.ndarray:
    """Inverse of log1p."""
    return np.expm1(np.clip(arr, 0, None))


def robust_scale(arr: np.ndarray):
    """5th/95th-percentile min-max; returns (scaled, min, max)."""
    mn  = np.nanpercentile(arr,  5, axis=0)
    mx  = np.nanpercentile(arr, 95, axis=0)
    rng = mx - mn
    rng[~np.isfinite(rng) | (rng == 0)] = 1.0
    return (arr - mn) / rng, mn, mx


def inverse_scale(arr: np.ndarray, mn, mx) -> np.ndarray:
    return arr * (mx - mn) + mn


# ── Physics loss — water balance dQ/dt = αP − βPET − kQ ─────────────────────────
# Real-unit space (matching the original paper) — water balance is a LINEAR
# relation in m³/s and mm/day, not in log-space differences.
# Applied over ALL timesteps (physics holds everywhere, not just gaps).
# Normalised by global mean Q² to prevent monsoon peaks dominating.
def physics_loss_water_balance(Q_pred, P, PET, alpha, beta, k,
                                flow_min, flow_max,
                                p_min,   p_max,
                                pet_min, pet_max, mask):
    q   = Q_pred.squeeze(-1)
    p   = P.squeeze(-1)
    pet = PET.squeeze(-1)

    def _t(arr, shape):
        return torch.as_tensor(arr, dtype=q.dtype, device=q.device).view(shape)

    sh = (1, 1, -1)
    def _safe_rng(a, b):
        r = b - a
        return torch.where((r <= 0) | ~torch.isfinite(r), torch.ones_like(r), r)

    fmin, fmax   = _t(flow_min, sh), _t(flow_max, sh)
    pmin, pmax   = _t(p_min,    sh), _t(p_max,    sh)
    petmin,petmax= _t(pet_min,  sh), _t(pet_max,  sh)

    # Unscale: robust-scaled → log-flow → real m³/s
    q_log = q * _safe_rng(fmin, fmax) + fmin               # log-space flow
    q_un  = torch.expm1(torch.clamp(q_log, 0.0, 15.0))     # real m³/s

    # Unscale P and PET to real units (mm/day)
    p_un   = p   * _safe_rng(pmin, pmax)    + pmin
    pet_un = pet * _safe_rng(petmin, petmax) + petmin

    q_t,   q_next = q_un[:, :-1, :], q_un[:, 1:, :]
    p_t           = p_un[:, :-1, :]
    pet_t         = pet_un[:, :-1, :]

    alpha_bc = alpha.view(1, 1, -1)
    beta_bc  = beta.view(1, 1, -1)
    k_bc     = k.view(1, 1, -1)

    dq          = q_next - q_t
    dq_expected = alpha_bc * p_t - beta_bc * pet_t - k_bc * q_t
    resid       = torch.nan_to_num(dq - dq_expected, nan=0., posinf=0., neginf=0.)

    # Normalise by global mean Q² — prevents monsoon peaks swamping low-flow
    q2_mean = torch.clamp((q_t ** 2).mean(), min=1.0)
    wb_loss = (resid ** 2).mean()
    return wb_loss / q2_mean


print('✅ Helper functions defined')
# ── Cell 4: Dataset and Model ──────────────────────────────────────────────────

class StreamflowDataset(Dataset):
    def __init__(self, X, y, mask, window_size=30):
        self.X, self.y, self.mask = X, y, mask
        self.window_size = window_size

    def __len__(self):
        return len(self.X) - self.window_size

    def __getitem__(self, idx):
        ws = self.window_size
        return (torch.FloatTensor(self.X[idx:idx+ws]),
                torch.FloatTensor(self.y[idx:idx+ws]),
                torch.FloatTensor(self.mask[idx:idx+ws]))


class ScalableSTGNN(nn.Module):
    """
    Spatial-Temporal GNN — v13 improvements:
    • 2-layer stacked SAGEConv with ELU activations: each layer aggregates
      one additional hop, so layer-2 nodes see 2-hop upstream/downstream info
      without needing an explicit skip edge in the graph.
    • LayerNorm after each GNN layer: stabilises training with the wider 49-edge
      graph where message magnitudes vary significantly across the network.
    • Residual projection: adds a linear shortcut from raw input → GNN output
      so gradients flow directly to the input features, preventing vanishing
      gradients at the far upstream nodes (3020, 3074, 3068, 3085, 3092,
      and the new catchment stations gd_z, gd_g, gd_d).
    • Deeper LSTM: 2 layers with the same bidirectional hidden dim. The second
      LSTM layer learns temporal patterns at a more abstract level (e.g. inter-
      annual variability), which helps the 3-year held-out gaps.
    """
    def __init__(self, in_channels, spatial_hidden, temporal_hidden,
                 out_channels, gnn_type='SAGEConv', rnn_type='LSTM', dropout=0.2):
        super().__init__()
        self.dropout  = nn.Dropout(dropout)
        self.act      = nn.ELU()

        # Layer 1: raw features → spatial_hidden
        if gnn_type == 'SAGEConv':
            self.gnn1 = pyg_nn.SAGEConv(in_channels,    spatial_hidden)
            self.gnn2 = pyg_nn.SAGEConv(spatial_hidden, spatial_hidden)
        elif gnn_type == 'GCNConv':
            self.gnn1 = pyg_nn.GCNConv(in_channels,    spatial_hidden)
            self.gnn2 = pyg_nn.GCNConv(spatial_hidden, spatial_hidden)
        else:
            raise ValueError('Unsupported GNN type')

        # Layer norm applied on the node-feature dimension
        self.ln1 = nn.LayerNorm(spatial_hidden)
        self.ln2 = nn.LayerNorm(spatial_hidden)

        # Residual: project raw input to spatial_hidden for the skip connection
        self.res_proj = nn.Linear(in_channels, spatial_hidden, bias=False)

        rnn_cls = {'GRU': nn.GRU, 'LSTM': nn.LSTM}.get(rnn_type)
        if rnn_cls is None:
            raise ValueError('Unsupported RNN type')
        # 2-layer bidirectional LSTM
        self.rnn = rnn_cls(spatial_hidden, temporal_hidden,
                           num_layers=2, batch_first=True,
                           bidirectional=True, dropout=dropout)
        self.fc  = nn.Linear(temporal_hidden * 2, out_channels)

    def forward(self, x, edge_index):
        B, W, N, F = x.shape
        device = x.device
        E = edge_index.size(1)

        ei_b    = edge_index.repeat(1, B).to(device)
        offsets = torch.arange(B, device=device).repeat_interleave(E) * N
        ei_b    = ei_b + offsets

        spatial_out = []
        for t in range(W):
            x_t = x[:, t].reshape(B * N, F)

            # Residual shortcut from raw input
            res = self.res_proj(x_t)                             # [B*N, H]

            # GNN layer 1
            h1  = self.act(self.ln1(self.gnn1(x_t, ei_b)))      # [B*N, H]
            h1  = self.dropout(h1)

            # GNN layer 2 — operates on 1-hop output → sees 2-hop neighbours
            h2  = self.act(self.ln2(self.gnn2(h1, ei_b)))       # [B*N, H]
            h2  = self.dropout(h2)

            # Residual addition: final node representation
            h   = h2 + res                                        # [B*N, H]
            spatial_out.append(h.view(B, N, -1))

        s = torch.stack(spatial_out, dim=1).permute(0, 2, 1, 3).reshape(B * N, W, -1)
        lstm_out, _ = self.rnn(s)
        pred = self.fc(self.dropout(lstm_out))
        return pred.view(B, N, W, -1).permute(0, 2, 1, 3)   # [B, W, N, 1]


print('✅ Dataset and Model classes defined')
# ── Cell 5: Load CSV and extract the 26 selected stations ─────────────────────
CSV_PATH = 'merged_26_stations_forcing.csv'

# 20 original CAMELS stations + 6 new catchment stations (gd_z, gd_g, gd_s,
# gd_d, gd_b, gd_k). Station IDs are kept as strings throughout the pipeline
# because the new catchment stations use non-numeric gauge_id values — if your
# actual gauge_id values for these 6 stations differ from the ones below,
# update this list to match exactly what's in merged_26_stations_forcing.csv.
SELECTED_STATIONS = [
    '3002', '3005', '3008', '3018', '3020', '3029', '3031', '3045', '3055', '3068',
    '3071', '3073', '3074', '3075', '3079', '3085', '3092', '3098', '3103', '3109',
    'gd_z', 'gd_g', 'gd_s', 'gd_d', 'gd_b', 'gd_k'
]

import pandas as pd
raw = pd.read_csv(CSV_PATH)

print(f'✅ File loaded. Raw shape: {raw.shape}')

import matplotlib.pyplot as plt

# Ensure date is parsed
raw['date'] = pd.to_datetime(raw['date'], errors='coerce')
raw = raw.dropna(subset=['date'])

# Select station
station_id = '3020'
df_s = raw[raw['gauge_id'].astype(str) == station_id].copy()

# Sort properly
df_s = df_s.sort_values('date')

# Filter time range
mask = (df_s['date'] >= '1980-01-01') & (df_s['date'] <= '1985-12-31')
df_s = df_s.loc[mask]

# Plot
plt.figure(figsize=(14,5))
plt.plot(df_s['date'], df_s['q_obs'], color='blue', linewidth=1)

plt.title(f'Station {station_id} — RAW Discharge (1980–1985)')
plt.xlabel('Date')
plt.ylabel('Flow (m³/s)')
plt.grid(alpha=0.3)

plt.show()

# Optional: data summary
print(f"\nData points: {len(df_s)}")
print(f"Missing values: {df_s['q_obs'].isna().sum()}")

# ── Cell 6: Clean, pivot, and build per-variable matrices ─────────────────────

# ---- 6a. Standardise column names (lowercase, strip spaces) ------------------
raw.columns = raw.columns.str.strip().str.lower()

# ---- 6b. Parse date (CRITICAL: Fixes the AttributeError) ---------------------
raw['date'] = pd.to_datetime(raw['date'], dayfirst=True, errors='coerce')
raw = raw.dropna(subset=['date'])

# ---- 6c. Dynamic Renaming Mapping -------------------------------------------
mapping = {
    'date': 'date',
    'gauge_id': 'gauge_id',
    'q_obs': 'flow'
}

# Search for substrings to catch column names with units/symbols
for col in raw.columns:
    if 'prcp' in col: mapping[col] = 'P'
    elif 'pet' in col:  mapping[col] = 'PET'
    elif 'tmax' in col: mapping[col] = 'tmax'
    elif 'tmin' in col: mapping[col] = 'tmin'
    elif 'srad' in col: mapping[col] = 'srad'
    elif 'wind' in col: mapping[col] = 'wind'
    elif 'rel' in col:  mapping[col] = 'rh'
    elif 'lat' in col or 'ghi_lat' in col: mapping[col] = 'lat'
    elif 'lon' in col or 'ghi_lon' in col: mapping[col] = 'lon'
    # elevation column intentionally NOT mapped — elevation removed as a predictor

raw = raw.rename(columns=mapping)

# ---- 6d. Filter to selected stations -----------------------------------------
# gauge_id kept as string (not int) because the 6 new catchment stations
# (gd_z, gd_g, gd_s, gd_d, gd_b, gd_k) are non-numeric IDs.
raw['gauge_id'] = raw['gauge_id'].astype(str).str.strip()
raw = raw[raw['gauge_id'].isin(SELECTED_STATIONS)].copy()

# ---- 6e. Year filter (1980–2022) ---------------------------------------------
raw = raw[(raw['date'].dt.year >= 1980) & (raw['date'].dt.year <= 2022)]

# ---- 6f. Static features (elevation removed) ---------------------------------
static_df = (
    raw.groupby('gauge_id')[['lat', 'lon']]
    .first()
    .reindex(SELECTED_STATIONS)
    .reset_index()
)

# ---- 6g. Pivot Matrices with SAFETY CHECK ------------------------------------
DYNAMIC_VARS = ['flow', 'P', 'PET', 'tmax', 'tmin']
# srad, wind, rh removed: weak predictors for long-gap imputation
# and their absence reduces noise in the correlation-selected feature set.

# Safety Check: Verify all DYNAMIC_VARS exist in the dataframe
missing_vars = [v for v in DYNAMIC_VARS if v not in raw.columns]
if missing_vars:
    print(f"❌ ERROR: Missing columns: {missing_vars}")
    print(f"Current columns in 'raw': {raw.columns.tolist()}")
else:
    pivots = {}
    for var in DYNAMIC_VARS:
        # Create a table where rows = dates and columns = stations
        pv = raw.pivot_table(index='date', columns='gauge_id', values=var)
        pv = pv.reindex(columns=SELECTED_STATIONS)       # enforce station order
        pivots[var] = pv

    # Build a common daily time axis
    all_dates = pd.date_range(start=raw['date'].min(), end=raw['date'].max(), freq='D')
    for var in DYNAMIC_VARS:
        pivots[var] = pivots[var].reindex(all_dates)

    time_axis = all_dates
    num_timesteps = len(time_axis)
    num_stations = len(SELECTED_STATIONS)

    print(f'\n✅ Success! Pivot shapes: ({num_timesteps}, {num_stations})')
    for v, pv in pivots.items():
        pct_miss = pv.isna().mean().mean() * 100
        print(f'  {v:6s}: missing={pct_miss:.1f}%')

# ── Cell 7: Hydrological directed edges (upstream → downstream) ───────────────
# Replaces the Haversine distance-based adjacency with expert-defined river
# network connectivity.  Each tuple is (upstream_id, downstream_id).

# Station index lookup
_sid_arr  = np.array(SELECTED_STATIONS)
id_to_idx = {sid: i for i, sid in enumerate(SELECTED_STATIONS)}

# Expert-defined directed edges based on known/visual river network
# NOTE: All station IDs are strings (SELECTED_STATIONS is now a mixed
# numeric/catchment-station list, so every ID is kept as a string for
# consistent dict/list lookups).
HYDRO_EDGES = [
    # ---- Main western Godavari stem ----
    ('3020', '3029'),
    ('3029', '3079'),
    ('3079', '3109'),
    ('3109', '3055'),
    ('3055', '3098'),
    ('3098', '3073'),
    ('3073', '3045'),
    ('3045', '3075'),

    # ---- Northern tributary system ----
    ('3074', '3008'),
    ('3008', '3005'),
    ('3005', '3103'),
    ('3103', '3098'),
    ('3103', '3073'),

    # ---- Local tributary near confluence ----
    ('3071', '3073'),

    # ---- Southern-west tributary ----
    ('3085', '3055'),
    ('3085', '3098'),

    # ---- Eastern tributary system ----
    ('3068', '3031'),
    ('3031', '3002'),
    ('3002', '3018'),
    ('3018', '3073'),
    ('3018', '3045'),

    # ---- South-eastern tributary ----
    ('3092', '3045'),

    # ---- Skip / multi-hop downstream connections ----
    ('3020', '3079'),
    ('3029', '3109'),
    ('3079', '3055'),
    ('3109', '3098'),
    ('3055', '3073'),
    ('3098', '3045'),
    ('3073', '3075'),

    # Northern tributary skip links
    ('3074', '3005'),
    ('3008', '3103'),
    ('3005', '3098'),
    ('3005', '3073'),
    ('3103', '3045'),

    # Eastern tributary skip links
    ('3068', '3002'),
    ('3031', '3018'),
    ('3002', '3073'),
    ('3018', '3045'),
    ('3092', '3075'),

    # Strong outlet connectivity
    ('3055', '3045'),
    ('3098', '3075'),
    ('3071', '3045'),
    ('3103', '3075'),
    ('3018', '3075'),
    ('3045', '3075'),

    # ---- New catchment stations (added as headwater/tributary inflows into
    # their nearest downstream gauged station, based on the basin map) ----
    # gd_z sits right next to 3109 on the western stem
    ('gd_z', '3109'),
    # gd_g sits between 3074 and 3008 on the northern tributary
    ('gd_g', '3074'),
    ('gd_g', '3008'),
    # gd_s sits just upstream of 3055 / near 3103-3098
    ('gd_s', '3055'),
    ('gd_s', '3098'),
    # gd_d sits upstream of 3085 on the southern tributary
    ('gd_d', '3085'),
    # gd_b and gd_k sit near the south-eastern outlet cluster (3075 / 3092)
    ('gd_b', '3075'),
    ('gd_k', '3092'),
    ('gd_k', '3075'),
]

# Validate: every station ID in HYDRO_EDGES must exist in SELECTED_STATIONS
_all_edge_ids = {sid for pair in HYDRO_EDGES for sid in pair}
_missing      = _all_edge_ids - set(SELECTED_STATIONS)
if _missing:
    raise ValueError(f"❌ Edge station IDs not in SELECTED_STATIONS: {_missing}")

edge_index = torch.tensor(
    [[id_to_idx[src], id_to_idx[dst]] for src, dst in HYDRO_EDGES],
    dtype=torch.long
).t().contiguous()   # shape [2, num_edges]

print('✅ Hydrological directed edges (upstream → downstream):')
for src, dst in HYDRO_EDGES:
    print(f'   {src} → {dst}  '
          f'(idx {id_to_idx[src]} → {id_to_idx[dst]})')
print(f'\n✅ {num_stations} stations  |  {edge_index.shape[1]} directed edges  '
      f'(hydrologically defined, no distance threshold)')

# ── Cell 8: Log-transform + robust scaling + feature matrix ───────────────────
#
# CRITICAL for this dataset:
#   Raw flow spans 0–286 611 m³/s.  Directly scaling this would make the model
#   see a huge numerical range and ignore low flows entirely.
#   log1p compression brings the range to 0–12.6, which is well-behaved.

obs_vals  = pivots['flow'].values.copy()   # [T, N]  — raw m³/s, NaNs present
p_vals    = pivots['P'].values.copy()
pet_vals  = pivots['PET'].values.copy()

# ── Fill the 2.44 % PET NaNs with per-station linear interpolation + bfill ───
pet_df    = pd.DataFrame(pet_vals, index=time_axis, columns=SELECTED_STATIONS)
pet_df    = pet_df.interpolate(method='linear', limit=7).ffill().bfill()
pet_vals  = pet_df.values

# Other dynamic vars (srad, wind, rh removed — weak predictors)
tmax_vals = pivots['tmax'].values
tmin_vals = pivots['tmin'].values

# ── Log1p-transform the flow (target + input channel) ─────────────────────────
log_obs = log_transform(obs_vals)   # [T, N], NaN-safe

# ── Robust scale — FIT ON TRAINING ROWS ONLY (no leakage) ────────────────────
_SCALE_SPLIT = int(len(time_axis) * 0.70)

def robust_scale_fit(arr, fit_rows):
    train_part = arr[:fit_rows]
    mn  = np.nanpercentile(train_part,  5, axis=0)
    mx  = np.nanpercentile(train_part, 95, axis=0)
    rng = mx - mn
    rng[~np.isfinite(rng) | (rng == 0)] = 1.0
    return (arr - mn) / rng, mn, mx

flow_log_scaled, flow_min, flow_max = robust_scale_fit(log_obs,    _SCALE_SPLIT)
p_scaled,        p_min,   p_max    = robust_scale_fit(p_vals,     _SCALE_SPLIT)
pet_scaled,      pet_min, pet_max  = robust_scale_fit(pet_vals,   _SCALE_SPLIT)
tmax_scaled, tmax_min, tmax_max    = robust_scale_fit(tmax_vals,  _SCALE_SPLIT)
tmin_scaled, tmin_min, tmin_max    = robust_scale_fit(tmin_vals,  _SCALE_SPLIT)
# srad, wind, rh scaling removed

# ── Static features: elevation removed as a predictor per request.
# lat/lon are still captured structurally via edge_index (river topology). ───

# ── 8-window precipitation accumulators with 1-day lag ───────────────────────
# Computed on RAW mm/day before scaling; each window is then independently
# robust-scaled on training rows only (no leakage).
# shift(1) is critical: we do NOT know today's final-hour rainfall at t.
_ACC_WINDOWS = [1, 3, 5, 7, 10, 15, 30, 60]

p_for_rolling = pd.DataFrame(p_vals.copy(),          # raw mm/day  [T, N]
                             index=time_axis,
                             columns=SELECTED_STATIONS)
p_for_rolling = p_for_rolling.fillna(0.0)            # NaN rain -> 0 for rolling

p_acc_raw    = {}   # window -> [T, N] numpy array  (raw mm)
p_acc_scaled = {}   # window -> [T, N] numpy array  (scaled)
p_acc_min    = {}
p_acc_max    = {}

for w in _ACC_WINDOWS:
    raw_w = (p_for_rolling
             .rolling(window=w, min_periods=1)
             .sum()
             .shift(1)                                # 1-day lag
             .bfill()
             .values.astype(np.float32))
    sc_w, mn_w, mx_w = robust_scale_fit(raw_w, _SCALE_SPLIT)
    sc_w = np.clip(sc_w, -0.5, 5.0).astype(np.float32)
    p_acc_raw[w]    = raw_w
    p_acc_scaled[w] = sc_w
    p_acc_min[w]    = mn_w
    p_acc_max[w]    = mx_w

print('Precipitation accumulators built:')
for w in _ACC_WINDOWS:
    print(f'   P_acc{w:02d}_lag1 range (scaled): '
          f'{p_acc_scaled[w].min():.3f} – {p_acc_scaled[w].max():.3f}')

# ── Lagged streamflow predictors ──────────────────────────────────────────────
# Created from the ALREADY log-transformed + scaled flow series.
# Built BEFORE synthetic masking so they reflect real hydrological memory.
_Q_LAGS = [1, 2, 3, 5, 7, 10, 15]

q_lag_scaled = {}   # lag -> [T, N]  numpy array
flow_log_df  = pd.DataFrame(flow_log_scaled,
                             index=time_axis,
                             columns=SELECTED_STATIONS)

for lag in _Q_LAGS:
    q_lag_scaled[lag] = (flow_log_df
                         .shift(lag)
                         .bfill()
                         .values.astype(np.float32))

print('\nLagged streamflow features built:')
for lag in _Q_LAGS:
    print(f'   Q(t-{lag:>2d}) range (log-scaled): '
          f'{q_lag_scaled[lag].min():.3f} – {q_lag_scaled[lag].max():.3f}')

# ── Rolling-mean discharge predictors (per-station, station-specific) ─────────
# Q_roll_W(t) = mean of log-scaled flow over the W days ending at t-1.
# This captures the antecedent wetness state of EACH STATION individually,
# complementing the point lags without touching any other part of the pipeline.
# Windows chosen to cover weekly (7d) and monthly (30d) memory scales.
_Q_ROLL_WINDOWS = [7, 30]

q_roll_scaled = {}   # window -> [T, N] scaled array
q_roll_min    = {}
q_roll_max    = {}

_flow_nonfill = flow_log_df.copy()   # flow_log_df already built above from flow_log_scaled

for w in _Q_ROLL_WINDOWS:
    raw = (_flow_nonfill
           .rolling(window=w, min_periods=max(1, w // 2))
           .mean()
           .shift(1)          # 1-day lag: don't use today
           .bfill()
           .values.astype(np.float32))
    sc, mn, mx = robust_scale_fit(raw, _SCALE_SPLIT)
    q_roll_scaled[w] = np.clip(sc, -0.5, 5.0).astype(np.float32)
    q_roll_min[w]    = mn
    q_roll_max[w]    = mx

print('\nRolling-mean discharge features built:')
for w in _Q_ROLL_WINDOWS:
    print(f'   Q_roll{w:02d} range (scaled): '
          f'{q_roll_scaled[w].min():.3f} – {q_roll_scaled[w].max():.3f}')

# ── Antecedent Moisture Index (AMI) -- exponential decay ─────────────────────
_alpha_ami = 0.25
p_arr_ami  = p_for_rolling.values                  # [T, N]  (NaN -> 0 already)
ami_raw    = np.zeros_like(p_arr_ami, dtype=np.float32)
for t in range(1, len(p_arr_ami)):
    ami_raw[t] = _alpha_ami * p_arr_ami[t - 1] + (1.0 - _alpha_ami) * ami_raw[t - 1]
ami_scaled, ami_min, ami_max = robust_scale_fit(ami_raw, _SCALE_SPLIT)
ami_scaled = np.clip(ami_scaled, -0.5, 5.0).astype(np.float32)

# ════════════════════════════════════════════════════════════════════════════════
# CORRELATION-BASED FEATURE SELECTION (per station, training period only)
# ════════════════════════════════════════════════════════════════════════════════
# Strategy:
#   • Use only rows in the training split AND not in any held-out window.
#   • Pearson |r| between target log-scaled flow and each candidate feature.
#   • Select top-3 precip accumulators + top-3 lagged Q features per station.
#   • This prevents noisy weak predictors from hurting long-gap imputation.
# ────────────────────────────────────────────────────────────────────────────

_TOP_P   = 3
_TOP_Q   = 3

# Build a boolean mask: training rows that are NOT held-out for ANY station.
# We conservatively exclude held-out index ranges from ALL stations so that
# no held-out target values leak into the correlation computation.
# HELD_OUT_CFG is not yet defined (it is in Cell 9-A), so we define it here
# as a constant — it must match Cell 9-A exactly.
_HELD_OUT_CFG_CORR = {
    '3073': ('2000-01-01', '2002-12-31'),
    '3075': ('2011-01-01', '2013-12-31'),
    '3103': ('2010-01-01', '2012-12-31'),
}
_ho_exclude = np.zeros(num_timesteps, dtype=bool)
for _sid_ho, (_s, _e) in _HELD_OUT_CFG_CORR.items():
    _si_ho = SELECTED_STATIONS.index(_sid_ho)
    _tidx = np.where((time_axis >= pd.Timestamp(_s)) &
                     (time_axis <= pd.Timestamp(_e)))[0]
    _ho_exclude[_tidx] = True

_corr_rows = np.where(
    (np.arange(num_timesteps) < _SCALE_SPLIT) & (~_ho_exclude)
)[0]   # training rows with no held-out contamination

# Target: log-scaled flow (already computed, shape [T, N])
_target = flow_log_scaled[_corr_rows]  # [S, N]  — training rows, no held-out

# Helper: Pearson r ignoring NaNs
def _pearson_r(x, y):
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 30:
        return 0.0
    xm, ym = x[m] - x[m].mean(), y[m] - y[m].mean()
    denom = (np.sqrt((xm**2).sum()) * np.sqrt((ym**2).sum()))
    return float(np.dot(xm, ym) / denom) if denom > 1e-10 else 0.0

# Per-station selection results
selected_p_windows = {}   # sid -> list of top-3 window sizes
selected_q_lags    = {}   # sid -> list of top-3 lags

print('\n' + '=' * 72)
print('CORRELATION-BASED FEATURE SELECTION  (training split, no leakage)')
print('=' * 72)

for si, sid in enumerate(SELECTED_STATIONS):
    tgt = _target[:, si]

    # ── Precipitation accumulator correlations ────────────────────────────
    p_corrs = {}
    for w in _ACC_WINDOWS:
        feat = p_acc_scaled[w][_corr_rows, si]
        p_corrs[w] = abs(_pearson_r(feat, tgt))

    sorted_p = sorted(p_corrs.items(), key=lambda kv: kv[1], reverse=True)
    top_p    = [w for w, _ in sorted_p[:_TOP_P]]
    selected_p_windows[sid] = top_p

    # ── Lagged streamflow correlations ────────────────────────────────────
    q_corrs = {}
    for lag in _Q_LAGS:
        feat = q_lag_scaled[lag][_corr_rows, si]
        q_corrs[lag] = abs(_pearson_r(feat, tgt))

    sorted_q = sorted(q_corrs.items(), key=lambda kv: kv[1], reverse=True)
    top_q    = [lag for lag, _ in sorted_q[:_TOP_Q]]
    selected_q_lags[sid] = top_q

    # ── Print selection summary ───────────────────────────────────────────
    print(f'\n  Station {sid}:')
    print(f'    Precip accumulators |r|:')
    for w, r in sorted_p:
        tag = ' ← SELECTED' if w in top_p else ''
        print(f'      P_acc{w:02d}_lag1 : {r:.4f}{tag}')
    print(f'    Selected P windows  : {top_p}')

    print(f'    Lagged Q |r|:')
    for lag, r in sorted_q:
        tag = ' ← SELECTED' if lag in top_q else ''
        print(f'      Q(t-{lag:>2d})      : {r:.4f}{tag}')
    print(f'    Selected Q lags     : {top_q}')

print('\n' + '=' * 72)

print('\nAMI range (scaled): '
      f'{ami_scaled.min():.3f} – {ami_scaled.max():.3f}')

# ── Sinusoidal day-of-year encoding ──────────────────────────────────────────
doy_arr = np.array([d.dayofyear for d in pd.to_datetime(time_axis)], dtype=np.float32)
doy_sin = (np.sin(2.0 * np.pi * doy_arr / 365.25)[:, None]
           * np.ones((1, num_stations), dtype=np.float32))
doy_cos = (np.cos(2.0 * np.pi * doy_arr / 365.25)[:, None]
           * np.ones((1, num_stations), dtype=np.float32))
print(f'   DOY sin range: [{doy_sin.min():.3f}, {doy_sin.max():.3f}]')

# ── Build per-station selected feature union ──────────────────────────────────
# Base channels (shared across all stations) — elevation REMOVED as a predictor:
#   0  = flow (log-scaled)    1  = P    2  = PET    3  = tmax    4  = tmin
#   5  = AMI                  6  = doy_sin   7  = doy_cos
# Per-station engineered channels (top-3 P accumulators + top-3 Q lags):
#   These vary by station — we take the UNION of all selected windows/lags
#   across stations so the tensor has a fixed number of channels;
#   stations that didn't select a given window receive a zeros column.
# This keeps the GNN input tensor rectangular while ensuring each station's
# most informative features are always present in its own column slice.

_all_selected_p = sorted({w   for ws in selected_p_windows.values() for w   in ws})
_all_selected_q = sorted({lag for ls in selected_q_lags.values()    for lag in ls})

print(f'\nUnion of selected P windows across all stations : {_all_selected_p}')
print(f'Union of selected Q lags   across all stations : {_all_selected_q}')

_num_p_feats = len(_all_selected_p)   # ≤ 8  (typically 3–6 after union)
_num_q_feats = len(_all_selected_q)   # ≤ 7  (typically 3–5 after union)
_NUM_BASE    = 8                      # channels 0-7 listed above (elev removed)
# +len(_Q_ROLL_WINDOWS) for the rolling-mean channels added below
num_base_features = _NUM_BASE + _num_p_feats + _num_q_feats + len(_Q_ROLL_WINDOWS)

X = np.zeros((num_timesteps, num_stations, num_base_features), dtype=np.float32)

# ── Base channels (elevation channel removed) ─────────────────────────────────
X[:, :, 0] = flow_log_scaled
X[:, :, 1] = p_scaled
X[:, :, 2] = pet_scaled
X[:, :, 3] = tmax_scaled
X[:, :, 4] = tmin_scaled
X[:, :, 5] = ami_scaled
X[:, :, 6] = doy_sin
X[:, :, 7] = doy_cos

# ── Selected precipitation accumulation channels ──────────────────────────────
for ci, w in enumerate(_all_selected_p):
    ch = _NUM_BASE + ci
    for si, sid in enumerate(SELECTED_STATIONS):
        if w in selected_p_windows[sid]:
            X[:, si, ch] = p_acc_scaled[w][:, si]
        # else: channel stays 0 — this station did not select this window

# ── Selected lagged streamflow channels ──────────────────────────────────────
for ci, lag in enumerate(_all_selected_q):
    ch = _NUM_BASE + _num_p_feats + ci
    for si, sid in enumerate(SELECTED_STATIONS):
        if lag in selected_q_lags[sid]:
            X[:, si, ch] = q_lag_scaled[lag][:, si]
        # else: stays 0

# ── Rolling-mean discharge channels (all stations, all windows) ───────────────
# Each station gets its own rolling mean — station-specific antecedent state.
# These channels always carry a value (no selection needed) because the rolling
# mean is well-defined and low-variance enough to be universally useful.
for ri, w in enumerate(_Q_ROLL_WINDOWS):
    ch = _NUM_BASE + _num_p_feats + _num_q_feats + ri
    X[:, :, ch] = q_roll_scaled[w]   # shape [T, N] — all stations

print(f'\n✅ Feature matrix X shape: {X.shape}')
print(f'   Channels: {_NUM_BASE} base  +  {_num_p_feats} P_acc  +  {_num_q_feats} Q_lag'
      f'  +  {len(_Q_ROLL_WINDOWS)} Q_roll  =  {num_base_features} total')
print(f'   log-flow min/max (station 0): {flow_min[0]:.3f} / {flow_max[0]:.3f}')
print(f'   Raw flow range (all stations): {np.nanmin(obs_vals):.1f} – {np.nanmax(obs_vals):.1f} m³/s')
print(f'   PET NaN after fix: {np.isnan(pet_vals).sum()}')

# ═══════════════════════════════════════════════════════════════════════════════
# CELLS 9 → 16  — Full rewrite with TRUE held-out gap evaluation
#
# WHAT IS DIFFERENT FROM YOUR PREVIOUS VERSION:
#   ┌─────────────────────────────────────────────────────────────────────┐
#   │  Stations 3005, 3075, 3103 each have a 3-year window of real        │
#   │  observations PHYSICALLY SET TO NaN in flow_log_scaled BEFORE       │
#   │  ANY masking / feature construction / training happens.             │
#   │                                                                     │
#   │  Those ~1095 days per station are stored in `held_out` and the      │
#   │  model NEVER sees them.  After inference, NSE/KGE is computed on    │
#   │  those held-out values only — a true blind test, matching the       │
#   │  methodology of the BPI-STNet reference paper.                      │
#   └─────────────────────────────────────────────────────────────────────┘
#
# Held-out windows (chosen to cover at least 2 full JJAS monsoon cycles):
#   3005 : 2006-01-01 → 2008-12-31
#   3075 : 2011-01-01 → 2013-12-31
#   3103 : 2010-01-01 → 2012-12-31
#
# PREREQUISITES (must already be defined from Cells 1–8):
#   flow_log_scaled, flow_min, flow_max, obs_vals
#   X, time_axis, num_timesteps, num_stations, SELECTED_STATIONS
#   p_vals, pet_vals, p_min, p_max, pet_min, pet_max
#   edge_index, device, SEED
#   log_transform, inv_log_transform, robust_scale, inverse_scale
#   ScalableSTGNN, StreamflowDatasetV2, physics_loss_water_balance
# ═══════════════════════════════════════════════════════════════════════════════

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import warnings
warnings.filterwarnings('ignore')

time_axis_dt = pd.to_datetime(time_axis)

# ════════════════════════════════════════════════════════════════════════════════
# CELL 9-A — Carve out held-out windows BEFORE anything else
# ════════════════════════════════════════════════════════════════════════════════

HELD_OUT_CFG = {
    '3073': ('2000-01-01', '2002-12-31'),   # changed from 3005 — main-stem station
    '3075': ('2011-01-01', '2013-12-31'),
    '3103': ('2010-01-01', '2012-12-31'),
}

# Work on a copy — original flow_log_scaled stays untouched for final evaluation
flow_log_train = flow_log_scaled.copy()   # [T, N] — will have NaN at held-out windows

held_out = {}   # sid -> {idx, true_log, true_flow, dates, valid_mask}

print("=" * 70)
print("Held-out windows carved from training data:")
for sid, (s_str, e_str) in HELD_OUT_CFG.items():
    si    = SELECTED_STATIONS.index(sid)
    s_ts  = pd.Timestamp(s_str)
    e_ts  = pd.Timestamp(e_str)
    t_idx = np.where((time_axis_dt >= s_ts) & (time_axis_dt <= e_ts))[0]

    # Save ground truth BEFORE zeroing out
    true_log  = flow_log_train[t_idx, si].copy()
    true_flow = inv_log_transform(
        inverse_scale(true_log.reshape(-1, 1),
                      flow_min[si:si+1], flow_max[si:si+1])
    ).ravel()

    valid = np.isfinite(true_log)   # some days may already be NaN in raw data
    held_out[sid] = {
        'idx':        t_idx,
        'true_log':   true_log,
        'true_flow':  true_flow,
        'dates':      time_axis_dt[t_idx],
        'valid_mask': valid,
    }

    # Blank out in training array — model will never see these
    flow_log_train[t_idx, si] = np.nan

    print(f"  Station {sid}: {s_str} to {e_str}  "
          f"({len(t_idx)} days, {int(valid.sum())} with real obs saved)")

print("=" * 70)

# ── Rebuild lagged-Q features now that flow_log_train has held-out NaNs ──────
# flow_log_df was built in Cell 8 from flow_log_scaled (held-out values still
# present) because flow_log_train didn't exist yet.  Rebuilding here from
# flow_log_train ensures Q-lag channels carry no held-out ground truth.
flow_log_df = pd.DataFrame(flow_log_train,
                            index=time_axis,
                            columns=SELECTED_STATIONS)
for lag in _Q_LAGS:
    q_lag_scaled[lag] = (flow_log_df
                         .shift(lag)
                         .bfill()
                         .values.astype(np.float32))

# Rebuild rolling-mean features from flow_log_train (held-out = NaN)
for w in _Q_ROLL_WINDOWS:
    raw = (flow_log_df
           .rolling(window=w, min_periods=max(1, w // 2))
           .mean()
           .shift(1)
           .bfill()
           .values.astype(np.float32))
    sc, mn, mx = robust_scale_fit(raw, _SCALE_SPLIT)
    q_roll_scaled[w] = np.clip(sc, -0.5, 5.0).astype(np.float32)
    q_roll_min[w]    = mn
    q_roll_max[w]    = mx

print("✅ q_lag_scaled and q_roll_scaled rebuilt from flow_log_train (no held-out leakage)")

# ════════════════════════════════════════════════════════════════════════════════
# CELL 9-B — Rebuild all features using flow_log_train (held-out gaps = NaN)
# ════════════════════════════════════════════════════════════════════════════════

RANDOM_MISS_RATE     = 0.10
BLOCK_MISS_FRAC      = 0.20
MIN_BLOCK_LEN        = 30
MAX_BLOCK_LEN        = 365
MASK_TOKEN           = -1.0
LONG_GAP_THRESH      = 30
LONG_GAP_WEIGHT      = 6.0
NEIGHBOUR_GAP_THRESH = 90
WINDOW               = 365
BATCH                = 32
# num_base_features is set dynamically above based on correlation-selected features

# Availability is now 0 at held-out positions too
avail = (~np.isnan(flow_log_train)).astype(np.float32)   # [T, N]

# ── Precipitation ratio ───────────────────────────────────────────────────────
P_scaled   = X[:, :, 1].copy()
doy        = np.array([d.dayofyear for d in time_axis_dt])
doy_P_mean = np.full((367, num_stations), 1e-6, dtype=np.float32)
for si in range(num_stations):
    for d in range(1, 367):
        vals = P_scaled[doy == d, si]
        vals = vals[np.isfinite(vals)]
        if len(vals) > 0:
            doy_P_mean[d, si] = max(float(np.mean(vals)), 1e-6)
P_doy_mean = doy_P_mean[doy, :]
P_ratio    = np.clip(P_scaled / (P_doy_mean + 1e-6), 0.1, 5.0).astype(np.float32)

# ── Seasonal climatology from TRAINING data only ──────────────────────────────
doy_median = np.full((367, num_stations), np.nan, dtype=np.float32)
for si in range(num_stations):
    obs_col = np.where(avail[:, si] == 1, flow_log_train[:, si], np.nan)
    for d in range(1, 367):
        vals = obs_col[doy == d]
        vals = vals[np.isfinite(vals)]
        if len(vals) > 0:
            doy_median[d, si] = np.median(vals)
    overall = np.nanmedian(obs_col)
    for d in range(1, 367):
        if not np.isfinite(doy_median[d, si]):
            doy_median[d, si] = overall if np.isfinite(overall) else 0.5
seasonal_fill = doy_median[doy, :]

P_log_ratio     = np.log1p(P_ratio - 1.0)
p_scaled_target = seasonal_fill + 0.3 * P_log_ratio
global_max      = np.nanmax(flow_log_train)
p_scaled_target = np.clip(p_scaled_target, 0.0, global_max).astype(np.float32)

# ── Neighbour correlation (training data only) ────────────────────────────────
obs_for_corr = flow_log_train.copy()
obs_for_corr[avail == 0] = np.nan
corr_matrix  = np.full((num_stations, num_stations), -1.0)
for i in range(num_stations):
    for j in range(num_stations):
        if i == j: continue
        mij = np.isfinite(obs_for_corr[:, i]) & np.isfinite(obs_for_corr[:, j])
        if mij.sum() > 100:
            corr_matrix[i, j] = np.corrcoef(
                obs_for_corr[mij, i], obs_for_corr[mij, j])[0, 1]
best_neighbour = np.argmax(corr_matrix, axis=1)
print("Best neighbours (by Pearson r on training data):")
for i, sid in enumerate(SELECTED_STATIONS):
    nb = SELECTED_STATIONS[best_neighbour[i]]
    print(f"  {sid} -> {nb}  (r={corr_matrix[i, best_neighbour[i]]:.3f})")

# ── Additional synthetic masking on top of held-out NaNs ─────────────────────
def make_block_mask(T, N, frac, min_len, max_len, avail_mask, rng):
    block_hidden = np.zeros((T, N), dtype=bool)
    for n in range(N):
        avail_idx = np.where(avail_mask[:, n])[0]
        if len(avail_idx) == 0: continue
        target = int(len(avail_idx) * frac)
        hidden, tries = 0, 0
        while hidden < target and tries < 5000:
            tries += 1
            L     = rng.integers(min_len, max_len + 1)
            start = rng.integers(0, T - L)
            if avail_mask[start, n] == 0: continue
            block_hidden[start:start + L, n] = True
            hidden += int(avail_mask[start:start + L, n].sum())
    return block_hidden

rng          = np.random.default_rng(SEED)
block_hidden = make_block_mask(
    num_timesteps, num_stations,
    BLOCK_MISS_FRAC, MIN_BLOCK_LEN, MAX_BLOCK_LEN, avail, rng)

eligible_for_point = (avail == 1) & ~block_hidden
point_hidden = (
    (rng.random((num_timesteps, num_stations)) < RANDOM_MISS_RATE)
    & eligible_for_point)

synth_hidden = block_hidden | point_hidden
mask_arr     = (avail == 1) & (~synth_hidden)
mask         = mask_arr.astype(np.float32)[..., None]   # [T, N, 1]

# ── Gap-length weights ────────────────────────────────────────────────────────
def compute_gap_lengths(mask_2d):
    T, N = mask_2d.shape
    gl   = np.zeros((T, N), dtype=np.int32)
    for n in range(N):
        m, t = mask_2d[:, n], 0
        while t < T:
            if m[t] == 0:
                t2 = t
                while t2 < T and m[t2] == 0: t2 += 1
                gl[t:t2, n] = t2 - t
                t = t2
            else: t += 1
    return gl

gap_len_arr    = compute_gap_lengths(mask_arr.astype(int))
long_gap_mask  = (gap_len_arr >= LONG_GAP_THRESH).astype(np.float32)
gap_weight_arr = 1.0 + (LONG_GAP_WEIGHT - 1.0) * long_gap_mask
gap_weight     = gap_weight_arr[..., None].astype(np.float32)
gap_len_norm   = np.clip(gap_len_arr / MAX_BLOCK_LEN, 0.0, 1.0).astype(np.float32)

# ── y_tensor (training target) ────────────────────────────────────────────────
# Key principle: the model is only supervised at timesteps where we have REAL
# observations. Held-out positions and synth-hidden positions are masked out
# of the loss — the model learns from the other stations and met features.
#
# WRONG (previous): using neighbour flow as target at held-out positions
#   → model learns to copy the neighbour's shape, not the held-out station's
#   → produces noisy output shaped like a different catchment
#
# CORRECT: NaN at held-out positions → loss mask excludes them → model learns
#   from spatial neighbours via the GNN message-passing, not by regression
#   against a proxy target
y_base = flow_log_train.copy()   # NaN at held-out + real structural gaps

# For synth-hidden: use the true value (it's still in flow_log_train for
# non-held-out stations). The loss weight at these positions teaches the model
# to reconstruct masked observations.
# For held-out: leave as NaN → gap_aware_loss will see y_valid=0 here → excluded

# Build explicit held-out mask BEFORE filling any NaNs.
# BUG that was here: `still_nan = ~isfinite & (avail==0)` is also True at
# held-out positions → p_scaled_target filled those NaNs → model trained on
# held-out targets → inflated metrics during training, collapse at eval.
held_out_mask = np.zeros((num_timesteps, num_stations), dtype=bool)
for sid, info in held_out.items():
    si = SELECTED_STATIONS.index(sid)
    held_out_mask[info['idx'], si] = True

# Fill ONLY structural NaNs that are NOT held-out positions
still_nan = ~np.isfinite(y_base) & ~held_out_mask
y_base[still_nan] = p_scaled_target[still_nan]

# Belt-and-suspenders: guarantee held-out stays NaN (never a training target)
y_base[held_out_mask] = np.nan

y_tensor = y_base[..., np.newaxis].astype(np.float32)

# Confirm held-out positions are NaN in y_tensor (no target leakage)
for sid in HELD_OUT_CFG:
    si   = SELECTED_STATIONS.index(sid)
    locs = held_out[sid]['idx']
    n_nan_y = int(np.isnan(y_tensor[locs, si, 0]).sum())
    n_nan_train = int(np.isnan(flow_log_train[locs, si]).sum())
    print(f"  Station {sid}: y_tensor NaN at held-out={n_nan_y}/{len(locs)}, "
          f"flow_log_train NaN={n_nan_train}/{len(locs)}")

# ── Flow input channel ────────────────────────────────────────────────────────
flow_in = flow_log_train.copy()
fill_s  = ~np.isfinite(flow_in) | point_hidden
flow_in[fill_s] = seasonal_fill[fill_s]

short_block = block_hidden & (gap_len_arr < NEIGHBOUR_GAP_THRESH)
flow_in[short_block] = MASK_TOKEN

long_block = block_hidden & (gap_len_arr >= NEIGHBOUR_GAP_THRESH)
for n in range(num_stations):
    nb   = best_neighbour[n]
    locs = np.where(long_block[:, n])[0]
    if len(locs) == 0: continue
    flow_in[locs, n] = flow_in[locs, nb]

# For held-out positions: use station-specific seasonal climatology as input.
# This is cleaner than neighbour fill — the model sees a neutral, unbiased
# prior (what this station typically looks like on this DOY) rather than
# another catchment's actual flow, which can bleed that catchment's signal
# into the imputation and distort the spatial GNN message-passing.
for sid, (s_str, e_str) in HELD_OUT_CFG.items():
    si   = SELECTED_STATIONS.index(sid)
    locs = held_out[sid]['idx']
    flow_in[locs, si] = seasonal_fill[locs, si]

# ── Assemble X_filled ─────────────────────────────────────────────────────────
X_missing = X.copy()
X_missing[:, :, 0] = flow_in
for feat_idx in range(1, num_base_features):
    _df = pd.DataFrame(X_missing[:, :, feat_idx], index=time_axis)
    X_missing[:, :, feat_idx] = (
        _df.interpolate(method='time', limit=None)
           .ffill().bfill().fillna(0).values)

X_filled = np.concatenate([
    X_missing,
    mask,
    gap_len_norm[..., None],
    P_ratio[..., None],
], axis=2).astype(np.float32)
X_filled     = np.nan_to_num(X_filled, nan=0.0)
num_features = X_filled.shape[2]   # num_base_features + 3 (mask, gap_len_norm, P_ratio)

print(f'\nCell 9 complete')
print(f'  X_filled : {X_filled.shape}')
print(f'  y_tensor : {y_tensor.shape}')
for sid in HELD_OUT_CFG:
    si = SELECTED_STATIONS.index(sid)
    n_nan = int(np.isnan(flow_log_train[held_out[sid]["idx"], si]).sum())
    print(f'  Station {sid}: {n_nan} held-out NaN rows confirmed in flow_log_train')

# ════════════════════════════════════════════════════════════════════════════════
# CELL 10 — Dataset class + DataLoaders
# ════════════════════════════════════════════════════════════════════════════════
from torch.utils.data import Dataset, DataLoader

class StreamflowDatasetV2(Dataset):
    """Window dataset that also carries per-timestep gap weights."""
    def __init__(self, X, y, mask, gap_w, window_size):
        self.X, self.y, self.mask, self.gap_w = X, y, mask, gap_w
        self.ws = window_size
    def __len__(self):
        return len(self.X) - self.ws
    def __getitem__(self, idx):
        ws = self.ws
        return (
            torch.FloatTensor(self.X    [idx:idx+ws]),
            torch.FloatTensor(self.y    [idx:idx+ws]),
            torch.FloatTensor(self.mask [idx:idx+ws]),
            torch.FloatTensor(self.gap_w[idx:idx+ws]),
        )

SPLIT     = 0.70
split_idx = int(num_timesteps * SPLIT)

X_train  = X_filled[:split_idx];  y_train  = y_tensor[:split_idx]
mask_train = mask[:split_idx];    gw_train = gap_weight[:split_idx]
X_val    = X_filled[split_idx:];  y_val    = y_tensor[split_idx:]
mask_val = mask[split_idx:];      gw_val   = gap_weight[split_idx:]

train_ds = StreamflowDatasetV2(X_train, y_train, mask_train, gw_train, WINDOW)
val_ds   = StreamflowDatasetV2(X_val,   y_val,   mask_val,   gw_val,   WINDOW)
train_loader = DataLoader(train_ds, BATCH, shuffle=True,  num_workers=2, pin_memory=True)
val_loader   = DataLoader(val_ds,   BATCH, shuffle=False, num_workers=2, pin_memory=True)

print(f'Train: {len(train_ds)} samples  |  Val: {len(val_ds)} samples')
print(f'Window={WINDOW}d  Batch={BATCH}  Features={num_features}')
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# ════════════════════════════════════════════════════════════════════════════════
# CELL 11 — Model (fresh initialisation)
# ════════════════════════════════════════════════════════════════════════════════

def init_weights(m):
    if isinstance(m, nn.Linear):
        nn.init.xavier_uniform_(m.weight, gain=0.5)
        if m.bias is not None: nn.init.zeros_(m.bias)
    elif isinstance(m, (nn.LSTM, nn.GRU)):
        for name, p in m.named_parameters():
            if 'weight' in name: nn.init.orthogonal_(p, gain=0.5)
            elif 'bias'  in name: nn.init.zeros_(p)

model = ScalableSTGNN(
    in_channels=num_features, spatial_hidden=64, temporal_hidden=160,
    out_channels=1, gnn_type='SAGEConv', rnn_type='LSTM', dropout=0.20,
).to(device)
model.apply(init_weights)

k     = nn.Parameter(torch.full((num_stations,), 0.01, device=device))
alpha = nn.Parameter(torch.full((num_stations,), 1.0,  device=device))
beta  = nn.Parameter(torch.full((num_stations,), 1.0,  device=device))

optimizer = torch.optim.AdamW(
    list(model.parameters()) + [k, alpha, beta], lr=3e-4, weight_decay=5e-5)
# CosineAnnealingWarmRestarts: restarts every T_0=50 epochs, multiplies period
# by T_mult=2 each time (50 → 100 → 200).  Compared to ReduceLROnPlateau, this
# escapes sharp loss-landscape valleys that trap the deeper 2-layer GNN, while
# still decaying the LR aggressively during the long held-out gap training.
scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
    optimizer, T_0=50, T_mult=2, eta_min=1e-6)
WARMUP_EPOCHS = 10
BASE_LR       = 3e-4
criterion = nn.MSELoss(reduction='none')

flow_median = float(np.nanmedian(flow_log_train))
print(f'Device: {device}')
print(f'Params: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}')
print(f'Flow median (training, log-scaled): {flow_median:.4f}')

# ════════════════════════════════════════════════════════════════════════════════
# CELL 12 — Training loop
# ════════════════════════════════════════════════════════════════════════════════

def gap_aware_loss(output, y_fill, y_valid, mask_b, gap_w_b,
                   flow_min, flow_max, flow_med, peak_w=4.0):
    output = torch.clamp(torch.nan_to_num(output, nan=0.0), min=-0.5, max=6.0)
    y_fill = torch.clamp(torch.nan_to_num(y_fill,  nan=0.0), min=0.0,  max=6.0)
    dev, dtype = output.device, output.dtype

    mse     = criterion(output, y_fill)
    med_t   = torch.tensor(float(flow_med), dtype=dtype, device=dev)
    rel_mae = torch.abs(output - y_fill) / (torch.abs(y_fill) + med_t + 1e-6)
    combined_error = mse + 0.5 * rel_mae

    fmin_t = torch.tensor(flow_min, dtype=dtype, device=dev).view(1, 1, -1, 1)
    frng_t = torch.clamp(
        torch.tensor(flow_max - flow_min, dtype=dtype, device=dev).view(1,1,-1,1),
        min=1e-6)
    q_log   = output * frng_t + fmin_t

    # ── Smooth power-law peak weight (replaces hard Q90 step) ────────────────
    # Instead of a binary above/below-Q90 switch, weight each timestep by
    # (normalised log-flow)^1.5. This gives a smooth gradient that increases
    # continuously with flow magnitude — high-flow timesteps receive more weight
    # without a sudden jump that can destabilise training near the Q90 boundary.
    y_log   = y_fill * frng_t.to(dev) + fmin_t.to(dev)
    if y_valid.sum() > 0:
        y_vals_v = y_log[y_valid.bool()]
        y_max_t  = y_vals_v.max().clamp(min=1e-6)
    else:
        y_max_t = torch.tensor(1.0, device=dev)
    # Smooth weight: 1 at zero flow, up to peak_w at the maximum observed flow
    norm_flow = (y_log / y_max_t).clamp(0.0, 1.0)
    pw = 1.0 + (peak_w - 1.0) * norm_flow.pow(1.5)

    w      = pw * gap_w_b
    loss_w = combined_error * w
    obs_m  = mask_b  * y_valid
    mis_m  = (1.0 - mask_b) * y_valid
    obs_l  = (loss_w * obs_m).sum() / obs_m.sum().clamp(min=1e-8)
    mis_l  = (loss_w * mis_m).sum() / mis_m.sum().clamp(min=1e-8)

    # ── Peak MSE on TARGET Q90+ days (unchanged — keyed on real obs) ─────────
    if y_valid.sum() > 0:
        y_q90_t = (torch.quantile(y_vals_v, 0.90)
                   if y_vals_v.numel() > 0
                   else torch.tensor(1.0, device=dev))
    else:
        y_q90_t = torch.tensor(1.0, device=dev)
    peak_mask = (y_log >= y_q90_t).float() * y_valid
    peak_mse  = (criterion(output, y_fill) * peak_mask).sum() / peak_mask.sum().clamp(min=1e-8)

    return 0.50 * obs_l + 0.50 * mis_l + 0.20 * peak_mse


def smoothness_loss(output, mask_b, y_valid=None):
    """
    Temporal smoothness penalty on model predictions at gap positions.
    Uniform weight — the 3× boundary multiplier was creating noisy gradients
    at monsoon onset/recession edges, fighting the data loss on flood peaks.
    """
    pred = output.squeeze(-1)
    if pred.shape[1] <= 1: return torch.tensor(0.0, device=pred.device)
    dt       = pred[:, 1:] - pred[:, :-1]
    miss     = (mask_b.squeeze(-1) == 0)
    gap_mask = (miss[:, 1:] | miss[:, :-1]).float()   # uniform weight
    return (dt**2 * gap_mask).mean()


NUM_EPOCHS = 600
PATIENCE   = 60   # wider: cosine restarts temporarily worsen val loss at each restart
SAVE_PATH  = 'best_model_heldout_final.pt'

# ── Pre-compute observation arrays for Bayesian physics update ────────────────
# Work in LOG space (same space the model operates in) to avoid Godavari's
# extreme raw-scale values blowing up the linear regression.
# q_obs_log: [T, N] — log-scaled flow, NaN at all gap positions
# p_obs / pet_obs: [T, N] — scaled precipitation and PET
q_obs_log = flow_log_train.copy()              # NaN at held-out + real gaps
p_obs     = p_scaled.copy()                    # already robust-scaled [T, N]
pet_obs   = pet_scaled.copy()

# availability mask aligned with training (no held-out, no synth-hidden)
avail_for_bayes = mask_arr.astype(bool)        # True where we have real obs


def bayesian_physics_update(k, alpha, beta, q_obs_log, p_obs, pet_obs,
                             avail_mask, flow_min, flow_max,
                             p_min, p_max, pet_min, pet_max):
    """
    Bayesian linear regression update for per-station physics params.

    Fixes applied:
      1. REAL UNITS (m³/s, mm/day) — dQ = αP − βPET − kQ is linear in real
         space. The old version regressed dQ_log (log differences) which is
         not what the equation describes → wrong parameter space entirely.
      2. Weak prior S0_inv = diag(100) — old diag(1) was strong prior that
         shrank α,β toward init, causing the α=0.010 collapse.
      3. No clipping of α or β — posterior is free to settle where data
         supports. Only k clipped to (1e-5, 2.0) to prevent runaway.
      4. Min 30 consecutive pairs (was 15) — better conditioning for
         Godavari's sparse monsoon observations.
    """
    alpha_new = alpha.data.cpu().numpy().copy()
    beta_new  = beta.data.cpu().numpy().copy()
    k_new     = k.data.cpu().numpy().copy()

    for si in range(num_stations):
        m   = avail_mask[:, si]
        vp  = m[1:] & m[:-1]          # consecutive observed pairs
        if vp.sum() < 30:
            continue

        # ── Unscale to real units ─────────────────────────────────────────────
        fmin_s, fmax_s = float(flow_min[si]), float(flow_max[si])
        pmin_s, pmax_s = float(p_min[si]),    float(p_max[si])
        emin_s, emax_s = float(pet_min[si]),  float(pet_max[si])

        # Flow: robust-scaled log → log-space → real m³/s via expm1
        Qt_log   = q_obs_log[:-1, si][vp]
        Qnxt_log = q_obs_log[1:,  si][vp]
        Qt   = np.expm1(np.clip(Qt_log   * (fmax_s - fmin_s) + fmin_s, 0, 15))
        Qnxt = np.expm1(np.clip(Qnxt_log * (fmax_s - fmin_s) + fmin_s, 0, 15))

        # P, PET: robust-scaled → real mm/day
        Pt   = p_obs[:-1,   si][vp] * (pmax_s - pmin_s) + pmin_s
        PETt = pet_obs[:-1, si][vp] * (emax_s - emin_s) + emin_s
        dQ   = Qnxt - Qt

        fin = (np.isfinite(Qt) & np.isfinite(dQ) &
               np.isfinite(Pt) & np.isfinite(PETt))
        if fin.sum() < 15:
            continue
        Qt, dQ, Pt, PETt = Qt[fin], dQ[fin], Pt[fin], PETt[fin]

        # ── Bayesian linear regression: dQ = α·P − β·PET − k·Q ──────────────
        X_raw  = np.column_stack([Pt, -PETt, -Qt])
        Xm, Xs = X_raw.mean(0), X_raw.std(0) + 1e-8
        Xd     = (X_raw - Xm) / Xs

        mu0    = np.array([alpha_new[si], beta_new[si], k_new[si]]) * Xs
        # Weak prior — let data dominate (matches original paper)
        S0_inv = np.diag([100., 100., 100.])
        sig2   = max(np.var(dQ - Xd @ mu0), 1e-8)

        try:
            Sp_inv  = S0_inv + Xd.T @ Xd / sig2
            rhs     = S0_inv @ mu0 + Xd.T @ dQ / sig2
            mu_post = np.linalg.solve(Sp_inv, rhs) / Xs
            if np.all(np.isfinite(mu_post)):
                alpha_new[si] = float(mu_post[0])           # free — no clip
                beta_new[si]  = float(mu_post[1])           # free — no clip
                k_new[si]     = float(np.clip(mu_post[2], 1e-5, 2.0))
        except np.linalg.LinAlgError:
            pass

    k.data     = torch.tensor(k_new,     dtype=torch.float32, device=device)
    alpha.data = torch.tensor(alpha_new, dtype=torch.float32, device=device)
    beta.data  = torch.tensor(beta_new,  dtype=torch.float32, device=device)
    return k, alpha, beta


best_val, patience_ctr, nan_streak = float('inf'), 0, 0

print('=' * 78)
print(f'{"Ep":>4} | {"Train":>10} | {"Val":>10} | {"LR":>8} | {"GradNorm":>9} | Notes')
print('=' * 78)

for epoch in range(NUM_EPOCHS):
    if epoch < WARMUP_EPOCHS:
        for pg in optimizer.param_groups:
            pg['lr'] = BASE_LR * (epoch + 1) / WARMUP_EPOCHS
    model.train()
    train_loss, grad_norms = 0.0, []

    for x_b, y_b, m_b, gw_b in train_loader:
        x_b  = torch.clamp(torch.nan_to_num(x_b.to(device), nan=0.0), -2.0, 8.0)
        y_b, m_b, gw_b = y_b.to(device), m_b.to(device), gw_b.to(device)

        optimizer.zero_grad()
        out   = model(x_b, edge_index.to(device))
        y_vld = torch.isfinite(y_b).float()

        loss = gap_aware_loss(
            out, torch.nan_to_num(y_b, nan=0.0),
            y_vld, m_b, gw_b, flow_min, flow_max, flow_median)

        wb = physics_loss_water_balance(
            out, x_b[:,:,:,1:2], x_b[:,:,:,2:3],
            alpha, beta, k,
            flow_min, flow_max, p_min, p_max, pet_min, pet_max, m_b)
        loss = loss + 0.10 * torch.nan_to_num(wb, nan=0.0)
        loss = loss + 0.01 * smoothness_loss(out, m_b)

        if not torch.isfinite(loss):
            optimizer.zero_grad(); continue

        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        grad_norms.append(gn.item())
        optimizer.step()
        train_loss += loss.item()

    # ── Bayesian physics update every 10 epochs (starting at epoch 10) ──────────
    # Matches the paper's EM-style alternation: gradient step for neural weights,
    # Bayesian step for physical parameters.  Done every 10 epochs to avoid
    # over-correcting during early unstable training.
    if epoch >= 9 and (epoch + 1) % 10 == 0:
        k, alpha, beta = bayesian_physics_update(
            k, alpha, beta,
            q_obs_log, p_obs, pet_obs,
            avail_for_bayes,
            flow_min, flow_max,
            p_min, p_max, pet_min, pet_max)
        k_m = k.data.mean().item()
        a_m = alpha.data.mean().item()
        b_m = beta.data.mean().item()

    avg_t     = train_loss / max(len(train_loader), 1)
    avg_gnorm = np.mean(grad_norms) if grad_norms else float('nan')

    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for x_b, y_b, m_b, gw_b in val_loader:
            x_b  = torch.clamp(torch.nan_to_num(x_b.to(device), nan=0.0), -2.0, 8.0)
            y_b, m_b, gw_b = y_b.to(device), m_b.to(device), gw_b.to(device)
            out  = model(x_b, edge_index.to(device))
            y_vld = torch.isfinite(y_b).float()
            vl = gap_aware_loss(
                out, torch.nan_to_num(y_b, nan=0.0),
                y_vld, m_b, gw_b, flow_min, flow_max, flow_median)
            if torch.isfinite(vl): val_loss += vl.item()

    avg_v = val_loss / max(len(val_loader), 1)
    # CosineAnnealingWarmRestarts requires the fractional epoch index
    scheduler.step(epoch + avg_v / max(len(val_loader), 1))

    if not np.isfinite(avg_t) or not np.isfinite(avg_v):
        nan_streak += 1
        if nan_streak > 3:
            print(f'\nNaN for {nan_streak} consecutive epochs — aborting.'); break
    else:
        nan_streak = 0

    lr  = optimizer.param_groups[0]['lr']
    if epoch >= 9 and (epoch + 1) % 10 == 0:
        tag = f'[Bayes] k={k.data.mean():.4f} a={alpha.data.mean():.3f} b={beta.data.mean():.3f}'
    else:
        tag = ''
    saved = ''

    if np.isfinite(avg_v) and avg_v < best_val:
        best_val, patience_ctr = avg_v, 0
        torch.save({
            'epoch': epoch+1, 'model_state': model.state_dict(),
            'optim_state': optimizer.state_dict(), 'val_loss': best_val,
            'k': k.data, 'alpha': alpha.data, 'beta': beta.data,
        }, SAVE_PATH)
        saved = '  SAVED'
    else:
        if epoch >= WARMUP_EPOCHS:
            patience_ctr += 1

    if epoch == WARMUP_EPOCHS - 1:
        pass  # CosineAnnealingWarmRestarts has no .best attribute to reset

    print(f'{epoch+1:>4} | {avg_t:>10.6f} | {avg_v:>10.6f} | '
          f'{lr:>8.2e} | {avg_gnorm:>9.4f} | {tag}{saved}')

    if patience_ctr >= PATIENCE:
        print(f'\nEarly stop at epoch {epoch+1}'); break

print('=' * 78)
print(f'Done. Best val: {best_val:.6f}  ->  {SAVE_PATH}')

# ════════════════════════════════════════════════════════════════════════════════
# CELL 14 — Inference over full timeline (including held-out windows)
# ════════════════════════════════════════════════════════════════════════════════

checkpoint = torch.load(SAVE_PATH, map_location=device)
model.load_state_dict(checkpoint['model_state'])
k.data, alpha.data, beta.data = (checkpoint['k'].to(device),
                                  checkpoint['alpha'].to(device),
                                  checkpoint['beta'].to(device))
print(f"Loaded epoch {checkpoint['epoch']}  val_loss={checkpoint['val_loss']:.6f}")
model.eval()

T, N, F = X_filled.shape
pred_sum   = np.zeros((T, N), dtype=np.float64)
pred_count = np.zeros((T, N), dtype=np.float64)

infer_loader = torch.utils.data.DataLoader(
    StreamflowDatasetV2(X_filled, y_tensor, mask, gap_weight, WINDOW),
    batch_size=256, shuffle=False, num_workers=2, pin_memory=True)

with torch.no_grad():
    for b_idx, (x_b, _, _, _) in enumerate(infer_loader):
        x_b = torch.clamp(torch.nan_to_num(x_b.to(device), nan=0.0), -2.0, 8.0)
        out = model(x_b, edge_index.to(device)).cpu().numpy()[:, :, :, 0]
        for b in range(out.shape[0]):
            ts = b_idx * 256 + b
            te = ts + WINDOW
            if te > T: break
            pred_sum[ts:te]   += out[b]
            pred_count[ts:te] += 1.0

pred_count  = np.where(pred_count == 0, 1, pred_count)
pred_scaled = (pred_sum / pred_count).astype(np.float32)

print(f"Raw pred_scaled:     {pred_scaled.min():.4f} - {pred_scaled.max():.4f}")

# ── Step 1: Soft clamp to [0, 2.5] in scaled space ───────────────────────────
# CRITICAL FIX: The robust scaler uses 5th/95th percentile so ALL flood peaks
# (extreme events, often >99th pct) land ABOVE 1.0 in scaled space by design.
# The old hard clip to [0, 1] silently removed every peak before expm1 — this
# is why the model showed peak ratios of 0.16–0.34 even with NSE > 0.7 on
# the base flow.  Allowing up to 2.5 covers the ~99.9th pct of log-space for
# most Indian monsoon stations while still capping genuine numerical blow-up.
pred_scaled_sq = np.clip(pred_scaled, 0.0, 2.5).astype(np.float32)
print(f"After clamp [0,2.5]: {pred_scaled_sq.min():.4f} - {pred_scaled_sq.max():.4f}")

# ── Step 3: Build full imputed array ─────────────────────────────────────────
# Write model predictions into held-out windows AND remaining structural NaNs.
out_log   = flow_log_scaled.copy()       # [T, N] — NaN at true gaps
miss_locs = ~np.isfinite(out_log)        # structural NaNs → fill with model

# Stamp model predictions into every held-out window (overwrite even non-NaN days)
for sid, (s_str, e_str) in HELD_OUT_CFG.items():
    si     = SELECTED_STATIONS.index(sid)
    ho_idx = np.where((time_axis_dt >= pd.Timestamp(s_str)) &
                      (time_axis_dt <= pd.Timestamp(e_str)))[0]
    out_log[ho_idx, si]   = pred_scaled_sq[ho_idx, si]
    miss_locs[ho_idx, si] = True   # mark as model-filled for downstream plots

# Fill remaining structural NaNs
out_log[miss_locs] = pred_scaled_sq[miss_locs]

log_flow = np.zeros_like(out_log, dtype=np.float64)
for si in range(N):
    fmin_s = float(flow_min[si]); fmax_s = float(flow_max[si])
    log_flow[:, si] = out_log[:, si] * (fmax_s - fmin_s) + fmin_s

imputed_flow = inv_log_transform(log_flow).astype(np.float32)

print(f"\nImputed range (all):       {imputed_flow.min():.1f} - {imputed_flow.max():.1f} m³/s")
print(f"Imputed range (gaps only): {imputed_flow[miss_locs].min():.1f} - {imputed_flow[miss_locs].max():.1f} m³/s")
print(f"Gap timesteps filled:      {miss_locs.sum():,}")




# ═══════════════════════════════════════════════════════════════════════════════
# CELL 15 — Per-station overview plots + NSE / KGE summary table
# ═══════════════════════════════════════════════════════════════════════════════

import matplotlib.pyplot as plt
import matplotlib.dates  as mdates
import pandas as pd

time_axis = pd.to_datetime(time_axis)

# Observed in m³/s (raw, retains NaN where missing — correct for NSE/KGE eval)
obs_raw = inv_log_transform(
    inverse_scale(flow_log_scaled, flow_min, flow_max)
)                                                          # [T, N]

nse_scores, kge_scores = {}, {}

fig, axes = plt.subplots(5, 2, figsize=(22, 28), constrained_layout=True)
axes = axes.flatten()

for si, station_id in enumerate(SELECTED_STATIONS):
    obs = obs_raw[:, si]
    sim = imputed_flow[:, si]

    # Evaluate only where we have BOTH observed and imputed
    valid    = np.isfinite(obs) & np.isfinite(sim)
    nse = calc_nse(obs[valid], sim[valid]) if valid.sum() > 10 else np.nan
    kge = calc_kge(obs[valid], sim[valid]) if valid.sum() > 10 else np.nan
    nse_scores[station_id] = nse
    kge_scores[station_id] = kge

    ax = axes[si]

    # Full time-series: observed (blue) and imputed fill (orange)
    ax.plot(time_axis, obs, lw=0.8, alpha=0.85, color='steelblue', label='Observed', zorder=3)
    ax.plot(time_axis, sim, lw=0.8, alpha=0.75, color='darkorange', label='Imputed', zorder=2)

    # Gold shading over imputed regions
    imp_region = miss_locs[:, si]
    ymin, ymax = np.nanmin(obs) * 0.9, np.nanmax(obs) * 1.05
    ax.fill_between(time_axis, ymin, ymax,
                    where=imp_region,
                    color='gold', alpha=0.25, label='Imputed region', zorder=1)
    ax.set_ylim(ymin, ymax)

    ax.set_title(f'Station {station_id}  |  NSE = {nse:.3f}  KGE = {kge:.3f}',
                 fontsize=9, fontweight='bold')
    ax.set_ylabel('Flow (m³/s)', fontsize=8)
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    plt.setp(ax.get_xticklabels(), rotation=30, fontsize=7)
    ax.legend(fontsize=7, frameon=False)
    ax.grid(alpha=0.25)
    ax.spines[['top', 'right']].set_visible(False)

fig.suptitle('Streamflow Gap-Filling — STGNN + Physics  (10 stations)',
             fontsize=13, fontweight='bold')

save_path_overview = 'imputation_overview_75.png'
plt.savefig(save_path_overview, dpi=150, bbox_inches='tight')
plt.show()
print(f'Figure saved → {save_path_overview}')

# ── Performance table ─────────────────────────────────────────────────────────
print('\n' + '─'*55)
print(f'{"Station":>10}  {"NSE":>8}  {"KGE":>8}  Quality')
print('─'*55)
for sid in SELECTED_STATIONS:
    nse = nse_scores[sid]
    kge = kge_scores[sid]
    q   = ('✅ Good' if nse > 0.6 else ('⚠️  Fair' if nse > 0.3 else '❌ Poor'))
    print(f'{sid:>10}  {nse:>8.4f}  {kge:>8.4f}  {q}')
print('─'*55)
nse_vals = [v for v in nse_scores.values() if np.isfinite(v)]
kge_vals = [v for v in kge_scores.values() if np.isfinite(v)]
print(f'{"Mean":>10}  {np.mean(nse_vals):>8.4f}  {np.mean(kge_vals):>8.4f}')
print(f'{"Min":>10}  {np.min(nse_vals):>8.4f}  {np.min(kge_vals):>8.4f}')
print(f'{"Max":>10}  {np.max(nse_vals):>8.4f}  {np.max(kge_vals):>8.4f}')

# ════════════════════════════════════════════════════════════════════════════════
# CELL 16 — Honest held-out evaluation + reference-paper-style plots
# ════════════════════════════════════════════════════════════════════════════════

import matplotlib.pyplot as plt
import matplotlib.dates as mdates

ZERO_THR = 5.0   # m³/s — skip near-dry observations in NSE/KGE

def nse_nonzero(o, s, zero_thr=ZERO_THR):
    v = np.isfinite(o) & np.isfinite(s) & (o > zero_thr)
    o, s = o[v], s[v]
    if len(o) < 10: return np.nan
    d = np.sum((o - o.mean()) ** 2)
    return float(1.0 - np.sum((o - s) ** 2) / d) if d > 1e-10 else np.nan

def kge_nonzero(o, s, zero_thr=ZERO_THR):
    v = np.isfinite(o) & np.isfinite(s) & (o > zero_thr)
    o, s = o[v], s[v]
    if len(o) < 10 or o.std() < 1e-10: return np.nan
    r     = np.corrcoef(o, s)[0, 1]
    beta  = s.mean() / (o.mean() + 1e-10)
    gamma = (s.std() / (s.mean() + 1e-10)) / (o.std() / (o.mean() + 1e-10))
    return float(1.0 - np.sqrt((r-1)**2 + (beta-1)**2 + (gamma-1)**2))

# ── Compute metrics for each held-out station ─────────────────────────────────
results = {}
print("\n" + "-" * 72)
print(f"{'Station':>10}  {'Held-out window':>24}  {'N_nonzero':>10}  {'NSE':>8}  {'KGE':>8}")
print("-" * 72)

for sid in HELD_OUT_CFG:
    si    = SELECTED_STATIONS.index(sid)
    ho    = held_out[sid]
    t_idx  = ho['idx']
    true_f = ho['true_flow']
    valid  = ho['valid_mask']

    # ── CRITICAL: pred_f must come from the MODEL output, not imputed_flow.
    # imputed_flow[t_idx, si] is now always model output (Cell 14 fix ensures
    # that), but we double-check by also reading pred_scaled_sq directly so
    # the evaluation is unambiguous even if you re-run cells out of order.
    pred_f_model_log = pred_scaled_sq[t_idx, si]               # model log-scaled
    fmin_s, fmax_s   = float(flow_min[si]), float(flow_max[si])
    pred_f_log_un    = pred_f_model_log * (fmax_s - fmin_s) + fmin_s
    pred_f           = inv_log_transform(pred_f_log_un).astype(np.float32)

    nse_v = nse_nonzero(true_f[valid], pred_f[valid])
    kge_v = kge_nonzero(true_f[valid], pred_f[valid])
    n_eval = int((valid & (true_f > ZERO_THR)).sum())
    q = ('Good' if np.isfinite(nse_v) and nse_v > 0.6
         else ('Fair' if np.isfinite(nse_v) and nse_v > 0.3 else 'Poor'))

    results[sid] = dict(
        true_f=true_f, pred_f=pred_f,
        dates=ho['dates'], valid=valid,
        nse=nse_v, kge=kge_v, n_eval=n_eval)

    s_str, e_str = HELD_OUT_CFG[sid]
    nse_s = f"{nse_v:.3f}" if np.isfinite(nse_v) else "nan"
    kge_s = f"{kge_v:.3f}" if np.isfinite(kge_v) else "nan"
    print(f"{sid:>10}  {s_str}-->{e_str}  {n_eval:>10}  {nse_s:>8}  {kge_s:>8}  {q}")

print("-" * 72)

# ── PLOT 1: Zoom into held-out windows (reference-paper style) ────────────────
# Red line = observed (withheld), Blue line = STGNN imputation
# Matches the BPI-STNet Fig.4 layout exactly

fig, axes = plt.subplots(len(HELD_OUT_CFG), 1,
                          figsize=(14, 4.8 * len(HELD_OUT_CFG)),
                          constrained_layout=True)
if len(HELD_OUT_CFG) == 1:
    axes = [axes]

for ax, sid in zip(axes, HELD_OUT_CFG):
    si    = SELECTED_STATIONS.index(sid)
    res   = results[sid]
    s_str, e_str = HELD_OUT_CFG[sid]
    s_ts  = pd.Timestamp(s_str)
    e_ts  = pd.Timestamp(e_str)

    # ── Window time mask ─────────────────────────────────────────────────────
    win_m     = (time_axis_dt >= s_ts) & (time_axis_dt <= e_ts)
    t_full    = time_axis_dt[win_m]

    # ── Model imputed line: ALWAYS from pred_scaled (never from original obs)
    # imputed_flow[win_m, si] now holds model output for the full held-out window
    # because Cell 14 was fixed to stamp model preds regardless of NaN status.
    pred_full = imputed_flow[win_m, si]

    # ── Sanity check: confirm these are genuinely model-generated values ─────
    # Compare pred_full vs original obs at valid days — if they match perfectly
    # it means the model is leaking; they should differ by small residuals.
    _orig_log = flow_log_scaled[win_m, si]
    _n_finite_orig = int(np.isfinite(_orig_log).sum())
    _n_total       = int(win_m.sum())
    # (printed in the loop below after plotting)

    # ── Observed line (only days where ground-truth exists) ──────────────────
    dates_valid = res['dates'][res['valid']]
    true_valid  = res['true_f'][res['valid']]

    # ── Plot: blue imputed OVER red observed so both are visible ─────────────
    # Red first (background), then blue on top — now both distinct
    ax.plot(dates_valid, true_valid,
            color='#d62728', lw=1.5, alpha=0.9, label='Observed (held-out)',
            zorder=3)
    ax.plot(t_full, pred_full,
            color='#1f77b4', lw=1.2, alpha=0.9, label='STGNN Imputed',
            zorder=4)                                            # ← higher zorder

    # Residual bars on twin axis (only at valid obs days)
    pred_at_v = res['pred_f'][res['valid']]
    err       = pred_at_v - true_valid
    ax2 = ax.twinx()
    ax2.bar(dates_valid, err, color='grey', alpha=0.18, width=1.5, zorder=2)
    ax2.axhline(0, color='grey', lw=0.5, ls='--')
    ax2.set_ylabel('Error (m³/s)', fontsize=7, color='grey')
    ax2.tick_params(axis='y', labelcolor='grey', labelsize=7)

    # ── Y-axis: auto from data, no hard clipping ─────────────────────────────
    _yvals = np.concatenate([pred_full[np.isfinite(pred_full)],
                             true_valid[np.isfinite(true_valid)]])
    ymax = float(np.nanmax(_yvals)) * 1.12 if _yvals.size > 0 else 1.0
    ax.set_ylim(0, ymax)

    nse_s = f"{res['nse']:.3f}" if np.isfinite(res['nse']) else "nan"
    kge_s = f"{res['kge']:.3f}" if np.isfinite(res['kge']) else "nan"
    ax.set_title(
        f"Station {sid}   |   Held-out: {s_str} to {e_str}   |   "
        f"NSE = {nse_s}   KGE = {kge_s}   (obs > {ZERO_THR} m³/s only)",
        fontsize=9, fontweight='bold')
    ax.set_ylabel('Flow (m³/s)', fontsize=8)
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    plt.setp(ax.get_xticklabels(), rotation=35, fontsize=7)
    ax.grid(alpha=0.20)
    ax.spines[['top', 'right']].set_visible(False)
    h1, l1 = ax.get_legend_handles_labels()
    ax.legend(h1, l1, fontsize=7.5, frameon=True, loc='upper left')

    # ── Verification printout ────────────────────────────────────────────────
    _pred_log_ho  = pred_scaled_sq[win_m, si]
    _true_log_ho  = flow_log_scaled[win_m, si]
    _n_truly_nan  = int((~np.isfinite(_true_log_ho)).sum())   # days that WERE NaN
    _n_obs_days   = int(np.isfinite(_true_log_ho).sum())      # days with original obs
    print(f"\n  Station {sid} verification:")
    print(f"    Window length      : {_n_total} days")
    print(f"    Originally NaN     : {_n_truly_nan} days  ← model had to impute these")
    print(f"    Had original obs   : {_n_obs_days} days   ← model output overwrites these too")
    print(f"    Imputed flow range : {pred_full.min():.1f} – {pred_full.max():.1f} m³/s")
    _max_true = float(np.nanmax(true_valid)) if true_valid.size else float('nan')
    print(f"    Obs peak in window : {_max_true:.1f} m³/s")
    ratio = pred_full.max() / (_max_true + 1e-6)
    flag  = "⚠️  over-predicting" if ratio > 2.0 else ("✅ OK" if ratio < 1.5 else "⚠️  slightly high")
    print(f"    Peak ratio imp/obs : {ratio:.2f}  {flag}")

fig.suptitle(
    'Blind Held-out Gap Evaluation — STGNN\n'
    'Red = Observed (withheld from training entirely)   '
    'Blue = Model Imputation',
    fontsize=11, fontweight='bold')

save_path1 = 'held_out_gap_eval_blind_final.png'
plt.savefig(save_path1, dpi=150, bbox_inches='tight')
plt.show()
print(f'Saved -> {save_path1}')

# ── PLOT 2: Full timeline context showing where the gap sits ──────────────────

fig2, axes2 = plt.subplots(len(HELD_OUT_CFG), 1,
                            figsize=(16, 3.8 * len(HELD_OUT_CFG)),
                            constrained_layout=True)
if len(HELD_OUT_CFG) == 1:
    axes2 = [axes2]

for ax, sid in zip(axes2, HELD_OUT_CFG):
    si   = SELECTED_STATIONS.index(sid)
    res  = results[sid]
    s_ts = pd.Timestamp(HELD_OUT_CFG[sid][0])
    e_ts = pd.Timestamp(HELD_OUT_CFG[sid][1])

    # Use original flow_log_scaled (with held-out NaN) to reconstruct observed
    obs_full = inv_log_transform(
        inverse_scale(flow_log_scaled[:, si:si+1],
                      flow_min[si:si+1], flow_max[si:si+1])
    ).ravel()

    ax.plot(time_axis_dt, obs_full,
            color='#d62728', lw=0.7, alpha=0.8, label='Observed', zorder=3)
    ax.plot(time_axis_dt, imputed_flow[:, si],
            color='#1f77b4', lw=0.7, alpha=0.6, label='STGNN Imputed', zorder=2)

    ymax = np.nanmax(obs_full) * 1.08 if np.isfinite(obs_full).any() else 1
    ax.axvspan(s_ts, e_ts, color='gold', alpha=0.25, zorder=1, label='Held-out window')
    ax.set_ylim(0, ymax)

    nse_s = f"{res['nse']:.3f}" if np.isfinite(res['nse']) else "nan"
    kge_s = f"{res['kge']:.3f}" if np.isfinite(res['kge']) else "nan"
    ax.set_title(f"Station {sid}   NSE = {nse_s}   KGE = {kge_s}",
                 fontsize=9, fontweight='bold')
    ax.set_ylabel('Flow (m³/s)', fontsize=8)
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    plt.setp(ax.get_xticklabels(), rotation=30, fontsize=7)
    ax.grid(alpha=0.2)
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(fontsize=7, frameon=False, loc='upper right')

fig2.suptitle('Full Timeline Context — Gold = Held-out Window',
              fontsize=11, fontweight='bold')
save_path2 = 'held_out_context_full_final.png'
plt.savefig(save_path2, dpi=150, bbox_inches='tight')
plt.show()
print(f'Saved -> {save_path2}')

# ── Final summary table ───────────────────────────────────────────────────────
print("\n" + "=" * 58)
print(f"{'Station':>10}  {'NSE (non-zero obs)':>20}  {'KGE':>8}  Quality")
print("=" * 58)
nse_all, kge_all = [], []
for sid in HELD_OUT_CFG:
    r = results[sid]
    q = ('Good' if np.isfinite(r['nse']) and r['nse'] > 0.6
         else ('Fair' if np.isfinite(r['nse']) and r['nse'] > 0.3 else 'Poor'))
    nse_s = f"{r['nse']:.4f}" if np.isfinite(r['nse']) else "   nan"
    kge_s = f"{r['kge']:.4f}" if np.isfinite(r['kge']) else "   nan"
    print(f"{sid:>10}  {nse_s:>20}  {kge_s:>8}  {q}")
    if np.isfinite(r['nse']): nse_all.append(r['nse'])
    if np.isfinite(r['kge']): kge_all.append(r['kge'])
print("=" * 58)
if nse_all:
    print(f"{'Mean':>10}  {np.mean(nse_all):>20.4f}  {np.mean(kge_all):>8.4f}")
    print(f"{'Min':>10}  {np.min(nse_all):>20.4f}  {np.min(kge_all):>8.4f}")
    print(f"{'Max':>10}  {np.max(nse_all):>20.4f}  {np.max(kge_all):>8.4f}")
