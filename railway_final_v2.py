"""
Indian Railways Train Schedule - Data Analysis Project
=======================================================
5 Objectives:
  OBJ 1 — Route Frequency
  OBJ 2 — Speed & Efficiency
  OBJ 3 — Peak Departure Hours
  OBJ 4 — Station Hubs
  OBJ 5 — Train Type Comparison
"""

# ─────────────────────────────────────────────
# STEP 1: LOAD LIBRARIES
# ─────────────────────────────────────────────
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import warnings
warnings.filterwarnings('ignore')

print("=" * 60)
print("   INDIAN RAILWAYS - DATA ANALYSIS PROJECT")
print("=" * 60)
print("✅ STEP 1: Libraries loaded!\n")

# ─────────────────────────────────────────────
# STEP 2: DATA CLEANING
# ─────────────────────────────────────────────
print("=" * 60)
print("STEP 2: DATA CLEANING")
print("=" * 60)

df = pd.read_csv(r'C:\Users\Lenovo\Downloads\isl_wise_train_detail_03082015_v1.csv')

# Clean column names
df.columns = df.columns.str.strip().str.lower().str.replace(' ', '_')
str_cols = df.select_dtypes(include='object').columns
for col in str_cols:
    df[col] = df[col].astype(str).str.strip()

df['train_no.'] = df['train_no.'].str.replace("'", "")

# Time → minutes
def time_to_minutes(t):
    try:
        t = t.strip().replace("'", "")
        h, m, s = map(int, t.split(':'))
        return h * 60 + m
    except:
        return np.nan

df['arrival_minutes']   = df['arrival_time'].apply(time_to_minutes)
df['departure_minutes'] = df['departure_time'].apply(time_to_minutes)
df['stop_duration']     = (df['departure_minutes'] - df['arrival_minutes']).clip(lower=0)
df['distance']          = pd.to_numeric(df['distance'], errors='coerce')

before = len(df)
df.dropna(subset=['distance', 'arrival_minutes', 'departure_minutes'], inplace=True)
print(f"Raw rows: {before} → Clean rows: {len(df)}")
print(f"Trains: {df['train_no.'].nunique()} | Stations: {df['station_code'].nunique()}")

# ── FEATURE ENGINEERING ──────────────────────
# Route = Source → Destination
df['route'] = df['source_station_code'] + ' → ' + df['destination_station_code']

# Travel time per train (max departure − min arrival in minutes)
train_times = df.groupby('train_no.').agg(
    total_distance=('distance', 'max'),
    min_arrival=('arrival_minutes', 'min'),
    max_departure=('departure_minutes', 'max'),
    num_stops=('islno', 'max'),
    source=('source_station_code', 'first'),
    destination=('destination_station_code', 'first'),
    train_name=('train_name', 'first')
).reset_index()

train_times['travel_time_hrs'] = (train_times['max_departure'] - train_times['min_arrival']) / 60
train_times = train_times[train_times['travel_time_hrs'] > 0]
train_times['speed_kmph'] = train_times['total_distance'] / train_times['travel_time_hrs']
train_times = train_times[(train_times['speed_kmph'] > 10) & (train_times['speed_kmph'] < 300)]

# Train type from name
def classify_train(name):
    name = str(name).upper()
    if 'RAJDHANI' in name:   return 'Rajdhani'
    elif 'SHATABDI' in name: return 'Shatabdi'
    elif 'DURONTO'  in name: return 'Duronto'
    elif 'EXPRESS'  in name: return 'Express'
    elif 'MAIL'     in name: return 'Mail'
    elif 'PASSENGER'in name: return 'Passenger'
    elif 'SUVIDHA'  in name: return 'Suvidha'
    elif 'SPL'      in name or 'SPECIAL' in name: return 'Special'
    else:                    return 'Other'

train_times['train_type'] = train_times['train_name'].apply(classify_train)
df['train_type']          = df['train_name'].apply(classify_train)
df['departure_hour']      = (df['departure_minutes'] / 60).astype(int) % 24

print("✅ Feature engineering done!\n")

# ─────────────────────────────────────────────
# STEP 3: EDA
# ─────────────────────────────────────────────
print("=" * 60)
print("STEP 3: EDA")
print("=" * 60)
print(df[['distance','stop_duration','departure_minutes']].describe().round(2))

# ─────────────────────────────────────────────
# STEP 4: 10 MEANINGFUL VISUALIZATIONS
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 4: VISUALIZATIONS  (close each window for next)")
print("=" * 60)

BG    = '#0f0f1a'
PANEL = '#16213e'
GRID  = '#1e2a45'
WHITE = 'white'
COLORS = ['#00d4ff','#ff6b6b','#ffd93d','#6bcb77','#a855f7',
          '#f97316','#ec4899','#14b8a6','#facc15','#84cc16']

def make_fig(title, figsize=(12, 6)):
    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(PANEL)
    fig.suptitle(title, color=WHITE, fontsize=14, fontweight='bold', y=1.01)
    for spine in ax.spines.values():
        spine.set_edgecolor(GRID)
    ax.tick_params(colors='#aaaaaa', labelsize=9)
    ax.xaxis.label.set_color('#bbbbbb')
    ax.yaxis.label.set_color('#bbbbbb')
    ax.yaxis.grid(True, color=GRID, linestyle='--', alpha=0.6)
    ax.set_axisbelow(True)
    return fig, ax

# ══════════════════════════════════════════════════════════
# OBJ 1 — ROUTE FREQUENCY
# ══════════════════════════════════════════════════════════

# CHART 1: Top 15 Routes by Number of Trains
print("\n📊 Chart 1: Top 15 Routes by Train Count (OBJ 1)...")
route_freq = df.groupby('route')['train_no.'].nunique().sort_values(ascending=False).head(15)
fig1, ax1 = make_fig('OBJ 1 — Chart 1/2: Top 15 Most Frequent Train Routes', figsize=(13, 7))
bars = ax1.barh(route_freq.index[::-1], route_freq.values[::-1], color=COLORS[:15], edgecolor=BG, height=0.65)
for bar, val in zip(bars, route_freq.values[::-1]):
    ax1.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height()/2,
             f'{val} trains', va='center', color=WHITE, fontsize=9, fontweight='bold')
ax1.set_xlabel('Number of Unique Trains')
ax1.set_title('Top 15 Most Frequent Train Routes (Source → Destination)',
              color='#aaaaaa', fontsize=11, pad=8)
ax1.set_xlim(0, route_freq.max() * 1.25)
plt.tight_layout()
plt.show()

# CHART 2: Top 10 Source Stations × Top 8 Dest — Heatmap Matrix
print("📊 Chart 2: Route Frequency Matrix Heatmap (OBJ 1)...")
top_src  = df['source_station_code'].value_counts().head(10).index
top_dest = df['destination_station_code'].value_counts().head(8).index
matrix   = df[df['source_station_code'].isin(top_src) & df['destination_station_code'].isin(top_dest)]
pivot    = matrix.groupby(['source_station_code','destination_station_code'])['train_no.'].nunique().unstack(fill_value=0)

fig2, ax2 = plt.subplots(figsize=(13, 7))
fig2.patch.set_facecolor(BG)
fig2.suptitle('OBJ 1 — Chart 2/2: Route Frequency Matrix (Source vs Destination)',
              color=WHITE, fontsize=14, fontweight='bold')
sns.heatmap(pivot, ax=ax2, cmap='YlOrRd', annot=True, fmt='d',
            linewidths=0.4, linecolor=BG,
            annot_kws={'size': 9, 'color': 'black'},
            cbar_kws={'shrink': 0.7})
ax2.set_xlabel('Destination Station', color='#aaaaaa', fontsize=10)
ax2.set_ylabel('Source Station',      color='#aaaaaa', fontsize=10)
ax2.tick_params(colors='#aaaaaa', labelsize=9)
ax2.set_xticklabels(ax2.get_xticklabels(), rotation=30, ha='right', color='#dddddd')
ax2.set_yticklabels(ax2.get_yticklabels(), rotation=0,  color='#dddddd')
plt.tight_layout()
plt.show()

# ══════════════════════════════════════════════════════════
# OBJ 2 — SPEED & EFFICIENCY
# ══════════════════════════════════════════════════════════

# CHART 3: Average Speed by Train Type — Clustered Bar
print("📊 Chart 3: Average Speed by Train Type (OBJ 2)...")
speed_by_type = train_times.groupby('train_type')['speed_kmph'].agg(['mean','median','count']).reset_index()
speed_by_type = speed_by_type[speed_by_type['count'] >= 5].sort_values('mean', ascending=False)

fig3, ax3 = make_fig('OBJ 2 — Chart 1/2: Average Speed by Train Type (km/h)', figsize=(12, 6))
x = np.arange(len(speed_by_type))
b1 = ax3.bar(x - 0.2, speed_by_type['mean'],   0.35, label='Mean Speed',   color='#00d4ff', edgecolor=BG)
b2 = ax3.bar(x + 0.2, speed_by_type['median'], 0.35, label='Median Speed', color='#ffd93d', edgecolor=BG)
for bar in b1:
    ax3.text(bar.get_x()+bar.get_width()/2, bar.get_height()+1,
             f'{bar.get_height():.0f}', ha='center', color=WHITE, fontsize=8, fontweight='bold')
for bar in b2:
    ax3.text(bar.get_x()+bar.get_width()/2, bar.get_height()+1,
             f'{bar.get_height():.0f}', ha='center', color=WHITE, fontsize=8, fontweight='bold')
ax3.set_xticks(x)
ax3.set_xticklabels(speed_by_type['train_type'], color='#dddddd', fontsize=10)
ax3.set_ylabel('Speed (km/h)')
ax3.set_title('Mean vs Median Speed per Train Category', color='#aaaaaa', fontsize=11)
ax3.legend(facecolor=PANEL, labelcolor=WHITE, fontsize=9)
plt.tight_layout()
plt.show()

# CHART 4: Speed vs Distance Scatter (coloured by train type)
print("📊 Chart 4: Speed vs Distance Scatter (OBJ 2)...")
fig4, ax4 = make_fig('OBJ 2 — Chart 2/2: Speed vs Total Distance by Train Type', figsize=(12, 7))
train_types_list = train_times['train_type'].unique()
color_map = {t: COLORS[i % len(COLORS)] for i, t in enumerate(train_types_list)}
for ttype in train_types_list:
    sub = train_times[train_times['train_type'] == ttype]
    ax4.scatter(sub['total_distance'], sub['speed_kmph'],
                color=color_map[ttype], alpha=0.55, s=25, label=ttype, edgecolors='none')
ax4.set_xlabel('Total Route Distance (km)')
ax4.set_ylabel('Average Speed (km/h)')
ax4.set_title('Each dot = one train | Color = train type', color='#aaaaaa', fontsize=10)
ax4.legend(facecolor=PANEL, labelcolor=WHITE, fontsize=8, markerscale=1.5,
           loc='upper right', framealpha=0.4)
plt.tight_layout()
plt.show()

# ══════════════════════════════════════════════════════════
# OBJ 3 — PEAK DEPARTURE HOURS
# ══════════════════════════════════════════════════════════

# CHART 5: Departure Frequency by Hour (Histogram / Line)
print("📊 Chart 5: Peak Departure Hours (OBJ 3)...")
hour_counts = df.groupby('departure_hour')['train_no.'].nunique().sort_index()
fig5, ax5 = make_fig('OBJ 3 — Chart 1/2: Train Departures by Hour of Day', figsize=(13, 6))
bars5 = ax5.bar(hour_counts.index, hour_counts.values,
                color=[COLORS[2] if v == hour_counts.max() else '#3a7bd5' for v in hour_counts.values],
                edgecolor=BG, width=0.75)
ax5_line = ax5.twinx()
ax5_line.plot(hour_counts.index, hour_counts.values, color='#ff6b6b',
              linewidth=2.5, marker='o', markersize=5, label='Trend')
ax5_line.set_ylabel('(Line) Train Count', color='#ff6b6b', fontsize=9)
ax5_line.tick_params(colors='#ff6b6b')
ax5_line.set_facecolor(PANEL)
peak_hour = hour_counts.idxmax()
ax5.axvline(peak_hour, color='#ffd93d', linestyle='--', linewidth=2,
            label=f'Peak Hour: {peak_hour}:00')
ax5.set_xlabel('Hour of Day (0 = Midnight, 12 = Noon)')
ax5.set_ylabel('Number of Unique Trains Departing')
ax5.set_xticks(range(0, 24))
ax5.set_xticklabels([f'{h}:00' for h in range(24)], rotation=45, ha='right', fontsize=7.5)
ax5.legend(facecolor=PANEL, labelcolor=WHITE, fontsize=9)
plt.tight_layout()
plt.show()

# CHART 6: Departure Heatmap — Hour × Train Type
print("📊 Chart 6: Departure Hour × Train Type Heatmap (OBJ 3)...")
heat_data = df.groupby(['departure_hour','train_type'])['train_no.'].nunique().unstack(fill_value=0)
fig6, ax6 = plt.subplots(figsize=(14, 6))
fig6.patch.set_facecolor(BG)
fig6.suptitle('OBJ 3 — Chart 2/2: Departure Frequency Heatmap (Hour × Train Type)',
              color=WHITE, fontsize=14, fontweight='bold')
sns.heatmap(heat_data, ax=ax6, cmap='Blues', annot=True, fmt='d',
            linewidths=0.3, linecolor=BG,
            annot_kws={'size': 7},
            cbar_kws={'shrink': 0.6})
ax6.set_xlabel('Train Type',  color='#aaaaaa', fontsize=10)
ax6.set_ylabel('Hour of Day', color='#aaaaaa', fontsize=10)
ax6.tick_params(colors='#aaaaaa', labelsize=8)
ax6.set_xticklabels(ax6.get_xticklabels(), rotation=30, ha='right', color='#dddddd')
ax6.set_yticklabels(ax6.get_yticklabels(), rotation=0, color='#dddddd')
plt.tight_layout()
plt.show()

# ══════════════════════════════════════════════════════════
# OBJ 4 — STATION HUBS
# ══════════════════════════════════════════════════════════

# CHART 7: Bubble Chart — Top 30 Station Hubs
print("📊 Chart 7: Station Hubs Bubble Chart (OBJ 4)...")
station_trains   = df.groupby('station_code')['train_no.'].nunique().rename('train_count')
station_arrivals = df.groupby('station_code')['arrival_minutes'].mean().rename('avg_arrival')
station_dist     = df.groupby('station_code')['distance'].mean().rename('avg_dist')
station_hub      = pd.concat([station_trains, station_arrivals, station_dist], axis=1).dropna()
top30            = station_hub.sort_values('train_count', ascending=False).head(30).reset_index()

fig7, ax7 = make_fig('OBJ 4 — Chart 1/2: Top 30 Station Hubs (Bubble Size = Train Count)', figsize=(14, 8))
scatter = ax7.scatter(
    range(len(top30)),
    top30['avg_dist'],
    s=top30['train_count'] * 4,
    c=top30['train_count'],
    cmap='plasma',
    alpha=0.85,
    edgecolors=WHITE,
    linewidths=0.4
)
for i, row in top30.iterrows():
    ax7.annotate(row['station_code'],
                 (i, row['avg_dist']),
                 textcoords='offset points', xytext=(0, 8),
                 ha='center', color=WHITE, fontsize=7.5, fontweight='bold')
cbar = plt.colorbar(scatter, ax=ax7, pad=0.01)
cbar.set_label('Number of Trains', color='#aaaaaa')
cbar.ax.yaxis.set_tick_params(color='#aaaaaa')
plt.setp(cbar.ax.yaxis.get_ticklabels(), color='#aaaaaa')
ax7.set_xticks(range(len(top30)))
ax7.set_xticklabels(top30['station_code'], rotation=45, ha='right', fontsize=8, color='#dddddd')
ax7.set_ylabel('Average Distance from Source (km)')
ax7.set_title('Bubble size & color = number of trains passing through', color='#aaaaaa', fontsize=10)
plt.tight_layout()
plt.show()

# CHART 8: Top 20 Stations — Horizontal Bar (Trains + Stops)
print("📊 Chart 8: Top 20 Station Hubs - Bar Chart (OBJ 4)...")
station_stops = df.groupby('station_code').size().rename('total_stops')
hub_bar = pd.concat([station_trains, station_stops], axis=1).dropna()
hub_bar = hub_bar.sort_values('train_count', ascending=False).head(20).reset_index()

fig8, ax8 = make_fig('OBJ 4 — Chart 2/2: Top 20 Station Hubs by Train Count', figsize=(13, 8))
x8 = np.arange(len(hub_bar))
b8a = ax8.bar(x8 - 0.2, hub_bar['train_count'],  0.38, label='Unique Trains', color='#00d4ff', edgecolor=BG)
b8b = ax8.bar(x8 + 0.2, hub_bar['total_stops']/10, 0.38, label='Total Stops (÷10)', color='#ff6b6b', edgecolor=BG)
ax8.set_xticks(x8)
ax8.set_xticklabels(hub_bar['station_code'], rotation=45, ha='right', fontsize=9, color='#dddddd')
ax8.set_ylabel('Count')
ax8.set_title('Unique trains vs total stop events at each station hub', color='#aaaaaa', fontsize=10)
ax8.legend(facecolor=PANEL, labelcolor=WHITE, fontsize=9)
plt.tight_layout()
plt.show()

# ══════════════════════════════════════════════════════════
# OBJ 5 — TRAIN TYPE COMPARISON
# ══════════════════════════════════════════════════════════

# CHART 9: Donut Chart — Train Type Share
print("📊 Chart 9: Train Type Distribution Donut (OBJ 5)...")
type_counts = train_times['train_type'].value_counts()
fig9, ax9 = plt.subplots(figsize=(10, 8))
fig9.patch.set_facecolor(BG)
fig9.suptitle('OBJ 5 — Chart 1/2: Train Type Distribution (Donut Chart)',
              color=WHITE, fontsize=14, fontweight='bold')
wedges, texts, autotexts = ax9.pie(
    type_counts.values,
    labels=type_counts.index,
    autopct='%1.1f%%',
    colors=COLORS[:len(type_counts)],
    pctdistance=0.78,
    startangle=140,
    wedgeprops=dict(width=0.55, edgecolor=BG, linewidth=2),
    textprops={'color': WHITE, 'fontsize': 11, 'fontweight': 'bold'}
)
for at in autotexts:
    at.set_fontsize(9)
    at.set_color(BG)
    at.set_fontweight('bold')
# Centre label
ax9.text(0, 0, f'{type_counts.sum()}\nTrains', ha='center', va='center',
         color=WHITE, fontsize=16, fontweight='bold')
ax9.set_facecolor(BG)
plt.tight_layout()
plt.show()

# CHART 10: Stacked Bar — Train Type × Avg Speed, Distance, Stops
print("📊 Chart 10: Train Type Multi-Metric Stacked Comparison (OBJ 5)...")
type_metrics = train_times.groupby('train_type').agg(
    avg_speed=('speed_kmph',     'mean'),
    avg_dist =('total_distance', 'mean'),
    avg_stops=('num_stops',      'mean')
).reset_index()
type_metrics = type_metrics[type_metrics['avg_speed'] > 0].sort_values('avg_speed', ascending=False)

# Normalize 0-100 for comparison
for col in ['avg_speed','avg_dist','avg_stops']:
    type_metrics[col+'_n'] = (type_metrics[col] / type_metrics[col].max()) * 100

fig10, ax10 = make_fig('OBJ 5 — Chart 2/2: Train Type Multi-Metric Comparison (Normalized 0–100)', figsize=(13, 7))
x10 = np.arange(len(type_metrics))
w   = 0.25
b10a = ax10.bar(x10 - w,   type_metrics['avg_speed_n'], w, label='Speed (norm)', color='#00d4ff', edgecolor=BG)
b10b = ax10.bar(x10,       type_metrics['avg_dist_n'],  w, label='Distance (norm)', color='#ffd93d', edgecolor=BG)
b10c = ax10.bar(x10 + w,   type_metrics['avg_stops_n'], w, label='Stops (norm)', color='#6bcb77', edgecolor=BG)
for bars, vals in [(b10a, type_metrics['avg_speed_n']),
                   (b10b, type_metrics['avg_dist_n']),
                   (b10c, type_metrics['avg_stops_n'])]:
    for bar, val in zip(bars, vals):
        ax10.text(bar.get_x()+bar.get_width()/2, bar.get_height()+1,
                  f'{val:.0f}', ha='center', va='bottom', color=WHITE, fontsize=7.5)
ax10.set_xticks(x10)
ax10.set_xticklabels(type_metrics['train_type'], rotation=20, ha='right', fontsize=10, color='#dddddd')
ax10.set_ylabel('Normalized Score (0–100)')
ax10.set_title('Higher bar = better performance on that metric relative to all train types',
               color='#aaaaaa', fontsize=10)
ax10.legend(facecolor=PANEL, labelcolor=WHITE, fontsize=9)
plt.tight_layout()
plt.show()

print("\n✅ All 10 charts displayed!")

# ─────────────────────────────────────────────
# STEP 5: HYPOTHESIS TESTING
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 5: HYPOTHESIS TESTING")
print("=" * 60)

# Test 1: T-Test — Speed difference between Express vs Rajdhani
raj  = train_times[train_times['train_type']=='Rajdhani']['speed_kmph']
expr = train_times[train_times['train_type']=='Express']['speed_kmph']
if len(raj) > 5 and len(expr) > 5:
    t, p = stats.ttest_ind(raj, expr)
    print(f"\n📌 T-Test: Rajdhani vs Express Speed")
    print(f"   Rajdhani Mean: {raj.mean():.1f} km/h | Express Mean: {expr.mean():.1f} km/h")
    print(f"   T={t:.3f} | P={p:.6f}")
    print(f"   {'✅ Significant difference (p<0.05)' if p<0.05 else '❌ No significant difference'}")

# Test 2: ANOVA — Speed across all train types
groups_speed = [train_times[train_times['train_type']==t]['speed_kmph'].dropna()
                for t in train_times['train_type'].unique() if len(train_times[train_times['train_type']==t]) > 5]
f, p2 = stats.f_oneway(*groups_speed)
print(f"\n📌 ANOVA: Speed difference across all train types")
print(f"   F={f:.3f} | P={p2:.6e}")
print(f"   {'✅ Speeds differ significantly (p<0.05)' if p2<0.05 else '❌ No significant difference'}")

# Test 3: Chi-Square — Route vs Train Type
ct = pd.crosstab(df['source_station_code'].where(df['source_station_code'].isin(
     df['source_station_code'].value_counts().head(6).index)),
     df['train_type']).dropna()
chi2, p3, dof, _ = stats.chi2_contingency(ct)
print(f"\n📌 Chi-Square: Route vs Train Type association")
print(f"   Chi2={chi2:.2f} | P={p3:.6e} | DOF={dof}")
print(f"   {'✅ Route & Train Type are associated (p<0.05)' if p3<0.05 else '❌ Independent'}")

# ─────────────────────────────────────────────
# STEP 6: CREATE & TEST MODEL
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 6: MODEL — Predict Train Speed")
print("=" * 60)

model_df = train_times[['total_distance','num_stops','travel_time_hrs','speed_kmph']].dropna()
X = model_df[['total_distance','num_stops','travel_time_hrs']]
y = model_df['speed_kmph']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"Training: {len(X_train)} | Testing: {len(X_test)}")

model = LinearRegression()
model.fit(X_train, y_train)

print("\n📐 Coefficients:")
for f, c in zip(X.columns, model.coef_):
    print(f"   {f:20s}: {c:.4f}")
print(f"   {'Intercept':20s}: {model.intercept_:.4f}")

# ─────────────────────────────────────────────
# STEP 7: PREDICTION
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 7: PREDICTION — Speed Estimates")
print("=" * 60)

y_pred = model.predict(X_test).clip(0)
print(f"\n{'Distance':>10} | {'Stops':>6} | {'Actual Speed':>13} | {'Predicted':>10} | {'Error':>8}")
print("-" * 60)
for i in range(12):
    d  = X_test['total_distance'].values[i]
    s  = X_test['num_stops'].values[i]
    ya = y_test.values[i]
    yp = y_pred[i]
    print(f"{d:>10.0f} | {s:>6.0f} | {ya:>13.1f} | {yp:>10.1f} | {ya-yp:>+8.1f}")

# ─────────────────────────────────────────────
# STEP 8: FINAL RESULTS
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 8: FINAL RESULTS")
print("=" * 60)

mae  = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2   = r2_score(y_test, y_pred)

print(f"""
+--------------------------------------------------+
|           MODEL PERFORMANCE METRICS              |
+--------------------------------------------------+
|  Target Variable  : Train Speed (km/h)           |
|  Mean Abs Error   : {mae:>8.2f} km/h                |
|  RMSE             : {rmse:>8.2f} km/h                |
|  R2 Score         : {r2:>8.4f}                    |
+--------------------------------------------------+
""")

print("📌 KEY INSIGHTS BY OBJECTIVE:")
top_route = df.groupby('route')['train_no.'].nunique().idxmax()
print(f"   OBJ 1 Route Freq   → Busiest route: {top_route}")
fastest = train_times.groupby('train_type')['speed_kmph'].mean().idxmax()
print(f"   OBJ 2 Speed        → Fastest type : {fastest} ({train_times.groupby('train_type')['speed_kmph'].mean().max():.1f} km/h)")
print(f"   OBJ 3 Peak Depart  → Peak hour    : {hour_counts.idxmax()}:00 ({hour_counts.max()} trains)")
top_hub = station_trains.idxmax()
print(f"   OBJ 4 Station Hub  → Busiest hub  : {top_hub} ({station_trains.max()} trains)")
dominant = type_counts.idxmax()
print(f"   OBJ 5 Train Type   → Dominant type: {dominant} ({type_counts.max()} trains, {type_counts.max()/type_counts.sum()*100:.1f}%)")
print(f"   Model R2 = {r2:.4f} — explains {r2*100:.1f}% of speed variance")

print("\n" + "=" * 60)
print("   PROJECT COMPLETE ✅")
print("=" * 60)
