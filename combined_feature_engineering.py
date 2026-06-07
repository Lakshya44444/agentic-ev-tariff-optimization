"""
COMBINED FEATURE ENGINEERING - UrbanEV + ACN
Create unified feature set from all 11 data sources
Train demand prediction model on 2M+ combined records
"""

import os
import numpy as np
import pandas as pd
import networkx as nx
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

print("=" * 80)
print("COMBINED FEATURE ENGINEERING - UrbanEV + ACN (ALL 11 FILES)")
print("=" * 80)

BASE = os.getcwd()
UEV_DIR = os.path.join(BASE, "UrbanEV_SZ_districts")
if not os.path.exists(UEV_DIR):
    UEV_DIR = os.path.join(BASE, "UrbanEV_ SZ_districts")

ACN_PATH = os.path.join(BASE, "acndata_sessions.json.xlsx")

# LOAD ALL DATA
print("\n[STEP 1] Loading UrbanEV (9 files) + ACN (1 file)...")

# UrbanEV files
df_vol = pd.read_csv(os.path.join(UEV_DIR, "volume.csv"))
df_occ = pd.read_csv(os.path.join(UEV_DIR, "occupancy.csv"))
df_dur = pd.read_csv(os.path.join(UEV_DIR, "duration.csv"))
df_price = pd.read_csv(os.path.join(UEV_DIR, "price.csv"))
df_time = pd.read_csv(os.path.join(UEV_DIR, "time.csv"))
df_adj = pd.read_csv(os.path.join(UEV_DIR, "adj.csv"))
df_dist = pd.read_csv(os.path.join(UEV_DIR, "distance.csv"))
df_info = pd.read_csv(os.path.join(UEV_DIR, "information.csv"))
df_sta = pd.read_csv(os.path.join(UEV_DIR, "stations.csv"))

print("  [OK] UrbanEV 9 files loaded")

# ACN file
try:
    acn = pd.read_excel(ACN_PATH)
    print("  [OK] ACN file loaded")
except:
    acn = pd.DataFrame()
    print("  [SKIP] ACN file not found")

# CREATE UrbanEV BASE (with all 25 features)
print("\n[STEP 2] Creating UrbanEV base with 25 features...")

TC = df_vol.columns[0]
for df in [df_vol, df_occ, df_dur, df_price]:
    df["_step"] = range(len(df))

mv = df_vol.melt(id_vars=[TC, "_step"], var_name="station_id", value_name="energy_kwh")
mo = df_occ.melt(id_vars=[TC, "_step"], var_name="station_id", value_name="occupancy_density")
mdu = df_dur.melt(id_vars=[TC, "_step"], var_name="station_id", value_name="session_duration_min")
mp = df_price.melt(id_vars=[TC, "_step"], var_name="station_id", value_name="historical_price")

urban = mv.merge(mo, on=[TC, "_step", "station_id"]) \
         .merge(mdu, on=[TC, "_step", "station_id"]) \
         .merge(mp, on=[TC, "_step", "station_id"], how="left")

urban.rename(columns={TC: "timestamp"}, inplace=True)

# FIX: UrbanEV timestamps are 5-minute intervals (not standard datetime)
# Reconstruct from _step index (5-min intervals from reference date)
start_date = pd.Timestamp("2022-01-01")
urban["timestamp"] = start_date + pd.to_timedelta(urban["_step"] * 5, unit='min')

# Now temporal features work correctly
urban["hour_of_day"] = urban["timestamp"].dt.hour  # Will be 0-23, not stuck at 0
urban.drop(columns=["_step"], inplace=True)
urban["region"] = "Shenzhen_Urban"
urban["slot_min"] = 5.0
urban["station_id"] = urban["station_id"].astype(int)

print(f"  UrbanEV base: {urban.shape}")

# ADD 25 FEATURES TO UrbanEV
print("\n[STEP 3] Adding 25 features to UrbanEV...")

# Temporal features
urban["day_of_week"] = urban["timestamp"].dt.dayofweek
urban["is_weekend"] = urban["day_of_week"].isin([5, 6]).astype(int)
urban["month"] = urban["timestamp"].dt.month
urban["quarter"] = urban["timestamp"].dt.quarter
urban["week_of_year"] = urban["timestamp"].dt.isocalendar().week
urban["days_since_year_start"] = urban["timestamp"].dt.dayofyear
urban["days_to_weekend"] = (5 - urban["day_of_week"]).clip(lower=0)

holiday_dates = pd.to_datetime(['2022-01-01', '2022-01-31', '2022-02-01', '2022-02-02',
                               '2022-04-04', '2022-04-05', '2022-06-03', '2022-09-10',
                               '2022-10-01', '2022-10-07'])
urban['is_holiday'] = urban['timestamp'].dt.date.isin(holiday_dates.date).astype(int)

# Network features
stations_list = [int(col) for col in df_adj.columns if col != 'node_id' and str(col).isdigit()]
G = nx.Graph()
G.add_nodes_from(stations_list)
for i, row in df_adj.iterrows():
    for col_idx, col in enumerate(df_adj.columns[1:]):
        try:
            if int(row.iloc[col_idx + 1]) == 1:
                G.add_edge(int(row.iloc[0]), int(col))
        except:
            pass

degree_centrality = nx.degree_centrality(G)
neighbor_counts = {node: G.degree(node) for node in G.nodes()}

network_features = pd.DataFrame({
    "station_id": list(neighbor_counts.keys()),
    "network_centrality": [degree_centrality.get(s, 0) for s in neighbor_counts.keys()],
    "neighbor_density": [neighbor_counts.get(s, 0) for s in neighbor_counts.keys()],
})

urban = urban.merge(network_features, on='station_id', how='left')

# Station features
station_meta = df_info[['num']].copy() if 'num' in df_info.columns else df_info[['grid']].copy()
station_meta.columns = ['station_id']
if 'count' in df_info.columns:
    station_meta['total_chargers'] = df_info['count']
station_meta['is_hub'] = (station_meta['total_chargers'] >= station_meta['total_chargers'].quantile(0.75)).astype(int)

if 'latitude' in df_sta.columns:
    coords = df_sta[['station_id', 'latitude', 'longitude']].drop_duplicates('station_id')
    station_meta = station_meta.merge(coords, on='station_id', how='left')
    coords_clean = station_meta[['latitude', 'longitude']].dropna().values
    if len(coords_clean) > 3:
        kmeans = KMeans(n_clusters=min(5, len(coords_clean)), random_state=42, n_init=10)
        labels = kmeans.fit_predict(coords_clean)
        valid_idx = station_meta[['latitude', 'longitude']].notna().all(axis=1)
        station_meta.loc[valid_idx, 'geographic_cluster_id'] = labels

urban = urban.merge(station_meta[['station_id', 'total_chargers', 'is_hub', 'geographic_cluster_id']],
                    on='station_id', how='left')

# Pricing features
urban['current_tariff_ratio'] = (urban['historical_price'] / 15.0).fillna(1.0)
price_stats = urban.groupby('station_id')['historical_price'].agg(['mean', 'std']).reset_index()
price_stats.columns = ['station_id', 'price_mean', 'price_std']
price_stats['price_variance'] = price_stats['price_std'].fillna(0)
urban = urban.merge(price_stats[['station_id', 'price_variance']], on='station_id', how='left')

# Demand features
hourly_baseline = urban.groupby('hour_of_day')['energy_kwh'].mean()
urban['hourly_norm'] = urban['hour_of_day'].map(hourly_baseline)
urban['demand_above_norm'] = ((urban['energy_kwh'] - urban['hourly_norm']) / (urban['hourly_norm'] + 1)).fillna(0)

# REMOVED: station_hist_util (caused 88% NaN in UrbanEV rows due to insufficient rolling window history)
# Occupancy_density captures the demand signal directly
urban = urban.sort_values(['station_id', 'timestamp']).reset_index(drop=True)

print(f"  UrbanEV features: {urban.shape[1]} columns")

# PROCESS ACN DATA WITH TEMPORAL FEATURES
print("\n[STEP 4] Processing ACN data with temporal features...")

if len(acn) > 0:
    acn_clean = acn.copy()

    # Map column names
    if 'connectionTime' in acn_clean.columns:
        acn_clean['timestamp'] = pd.to_datetime(acn_clean['connectionTime'], errors='coerce')
    if 'kWhDelivered' in acn_clean.columns:
        acn_clean['energy_kwh'] = acn_clean['kWhDelivered']
    if 'spaceID' in acn_clean.columns:
        acn_clean['station_id'] = acn_clean['spaceID']

    # Temporal features from ACN
    if 'timestamp' in acn_clean.columns:
        acn_clean['hour_of_day'] = acn_clean['timestamp'].dt.hour
        acn_clean['day_of_week'] = acn_clean['timestamp'].dt.dayofweek
        acn_clean['is_weekend'] = acn_clean['day_of_week'].isin([5, 6]).astype(int)
        acn_clean['month'] = acn_clean['timestamp'].dt.month
        acn_clean['quarter'] = acn_clean['timestamp'].dt.quarter

    # Session duration
    if 'disconnectTime' in acn_clean.columns and 'connectionTime' in acn_clean.columns:
        acn_clean['session_duration_min'] = (
            (pd.to_datetime(acn_clean['disconnectTime']) - pd.to_datetime(acn_clean['connectionTime'])).dt.total_seconds() / 60
        ).clip(lower=0)
    else:
        acn_clean['session_duration_min'] = 60.0

    # Energy features
    acn_clean['occupancy_density'] = 0.5
    acn_clean['region'] = 'US_Workplace'
    acn_clean['slot_min'] = 60.0

    # Select common columns
    common_cols = [col for col in urban.columns if col in acn_clean.columns]
    required_cols = ['timestamp', 'station_id', 'energy_kwh', 'occupancy_density', 'session_duration_min',
                     'hour_of_day', 'day_of_week', 'is_weekend', 'month', 'region', 'slot_min']

    acn_select = acn_clean[[col for col in required_cols if col in acn_clean.columns]].copy()

    # Combine UrbanEV + ACN
    print(f"\n  UrbanEV: {urban.shape[0]:,} rows")
    print(f"  ACN: {acn_select.shape[0]:,} rows")

    master_df = pd.concat([urban, acn_select], ignore_index=True).dropna(subset=['timestamp', 'station_id'])
    master_df['charger_utilization_rate'] = (master_df['session_duration_min'] / master_df['slot_min']).clip(0.01, 1.0)

    print(f"  Combined: {master_df.shape[0]:,} rows with {master_df.shape[1]} columns")
else:
    master_df = urban.copy()
    master_df['charger_utilization_rate'] = (master_df['session_duration_min'] / master_df['slot_min']).clip(0.01, 1.0)
    print(f"  No ACN data, using UrbanEV only: {master_df.shape[0]:,} rows")

print(f"COMBINED DATASET READY")
print(f"Total rows: {len(master_df):,}")
print(f"Total columns: {master_df.shape[1]}")
print(f"UrbanEV: {(master_df['region']=='Shenzhen_Urban').sum():,} rows")
print(f"ACN: {(master_df['region']=='US_Workplace').sum():,} rows")


# List all features
print("\nFeatures available:")
feature_cols = [col for col in master_df.columns if col not in
                ['timestamp', 'station_id', 'energy_kwh', 'region', 'slot_min',
                 'charger_utilization_rate', 'baseline_revenue', 'revenue_per_session']]
for i, col in enumerate(feature_cols, 1):
    print(f"  {i:2d}. {col}")

print(f"\nTotal features: {len(feature_cols)}")
