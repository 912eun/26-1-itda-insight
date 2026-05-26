"""
EDA: 조직적 어뷰징 탐지가 필요한 이유 (전체 데이터 기준)
4개 패널 — 파란 계열 색상
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import os

# ── 한글 폰트 ──────────────────────────────────────────────
for font in fm.findSystemFonts():
    if any(k in font for k in ["AppleGothic", "NanumGothic", "Malgun", "NotoSansCJK"]):
        plt.rcParams["font.family"] = fm.FontProperties(fname=font).get_name()
        break
plt.rcParams["axes.unicode_minus"] = False

# ── 색상 ───────────────────────────────────────────────────
C_FRAUD  = "#1D4ED8"
C_NORMAL = "#93C5FD"
C_ANNOT  = "#DC2626"
BURST_COLORS = ["#CBD5E1", "#93C5FD", "#3B82F6", "#1D4ED8", "#1E3A8A"]

# ── 데이터 ─────────────────────────────────────────────────
DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "raw", "yelpzip.csv")
df = pd.read_csv(DATA_PATH, parse_dates=["date"])
df["is_fraud"]  = (df["label"] == -1).astype(int)
df["date_only"] = df["date"].dt.date

OVERALL = df["is_fraud"].mean() * 100   # 13.2%

# ── ① rating 분포 ─────────────────────────────────────────
ratings  = [1, 2, 3, 4, 5]
r_fraud  = df[df["is_fraud"]==1]["rating"].value_counts(normalize=True).reindex(ratings, fill_value=0) * 100
r_normal = df[df["is_fraud"]==0]["rating"].value_counts(normalize=True).reindex(ratings, fill_value=0) * 100

# ── ② 식당 타겟 집중도 ────────────────────────────────────
prod_fraud   = df.groupby("prod_id")["is_fraud"].sum().sort_values(ascending=False)
total_fraud  = prod_fraud.sum()
total_prods  = len(prod_fraud)
deciles      = np.arange(0.1, 1.1, 0.1)
conc_vals    = [prod_fraud.head(int(total_prods * d)).sum() / total_fraud * 100 for d in deciles]

# ── ③ Burst → fraud rate ──────────────────────────────────
daily    = df.groupby(["prod_id", "date_only"]).size().reset_index(name="daily_n")
df_burst = df.merge(daily, on=["prod_id", "date_only"])
thresholds    = [1, 2, 3, 5, 10]
burst_labels  = ["1건+\n(전체)", "2건+", "3건+", "5건+", "10건+"]
burst_ratios  = [df_burst[df_burst["daily_n"] >= t]["is_fraud"].mean() * 100 for t in thresholds]
burst_ns      = [len(df_burst[df_burst["daily_n"] >= t]) for t in thresholds]

# ── ④ 유저 리뷰 수 구간별 사기 비율 ─────────────────────
bins       = [(1,1), (2,5), (6,20), (21,9999)]
bin_labels = ["1건", "2~5건", "6~20건", "21건+"]
user_total = df.groupby("user_id")["is_fraud"].count()
def fraud_rate_for_bin(lo, hi):
    uids = user_total[(user_total >= lo) & (user_total <= hi)].index
    return df[df["user_id"].isin(uids)]["is_fraud"].mean() * 100
bin_rates = [fraud_rate_for_bin(lo, hi) for lo, hi in bins]
bin_ns    = [len(user_total[(user_total >= lo) & (user_total <= hi)]) for lo, hi in bins]

# ── 시각화 ─────────────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("EDA: 조직적 어뷰징 탐지가 필요한 이유",
             fontsize=15, fontweight="bold", y=0.98)
fig.text(0.5, 0.95,
         "개별 리뷰 신호는 약하지만, 집단·구조적 패턴에서 강한 사기 신호가 나타난다",
         ha="center", fontsize=10, color="#475569")

# ─ ①: rating 분포 ────────────────────────────────────────
ax = axes[0, 0]
x, w = np.arange(5), 0.35
ax.bar(x - w/2, r_fraud.values,  w, label="사기",  color=C_FRAUD,  edgecolor="none")
ax.bar(x + w/2, r_normal.values, w, label="정상", color=C_NORMAL, edgecolor="none")
ax.set_xticks(x)
ax.set_xticklabels([f"{r}점" for r in ratings])
ax.set_title("① 개별 신호 약함: 평점 분포 비교", fontsize=12)
ax.set_ylabel("비율 (%)")
ax.legend(fontsize=9)
ax.spines[["top", "right"]].set_visible(False)
ax.text(0.98, 0.96, "분포 형태 유사\n→ 단독 탐지 어려움",
        transform=ax.transAxes, ha="right", va="top", fontsize=8, color="#64748B",
        bbox=dict(boxstyle="round,pad=0.4", fc="#F1F5F9", ec="none"))

# ─ ②: 식당 집중도 ────────────────────────────────────────
ax = axes[0, 1]
bar_x = np.arange(len(deciles))
bars = ax.bar(bar_x, conc_vals,
              color=[C_FRAUD if d <= 0.1 else C_NORMAL for d in deciles],
              edgecolor="none")
ax.set_xticks(bar_x)
ax.set_xticklabels([f"상위\n{int(d*100)}%" for d in deciles], fontsize=8)
ax.set_title("② 사기는 소수 식당에 집중", fontsize=12)
ax.set_ylabel("전체 사기 리뷰 중 누적 비율 (%)")
ax.spines[["top", "right"]].set_visible(False)
# 상위 10% 강조
ax.text(0, conc_vals[0] + 2, f"{conc_vals[0]:.0f}%",
        ha="center", fontsize=11, color=C_ANNOT, fontweight="bold")
ax.text(0.35, 0.92, f"상위 10% 식당이\n사기의 {conc_vals[0]:.0f}% 차지",
        transform=ax.transAxes, ha="left", va="top",
        fontsize=9, color=C_ANNOT,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=C_ANNOT, lw=0.8))

# ─ ③: Burst ─────────────────────────────────────────────
ax = axes[1, 0]
bars3 = ax.bar(burst_labels, burst_ratios,
               color=BURST_COLORS, edgecolor="none", width=0.55)
ax.axhline(OVERALL, color="#3B82F6", linestyle="--", linewidth=1.5,
           label=f"전체 평균 {OVERALL:.1f}%")
ax.legend(fontsize=9)
ax.set_title("③ Burst 강도 → 사기 비율 급등", fontsize=12)
ax.set_ylabel("사기 리뷰 비율 (%)")
ax.set_ylim(0, 45)
ax.spines[["top", "right"]].set_visible(False)
for bar, val, n in zip(bars3, burst_ratios, burst_ns):
    ax.text(bar.get_x() + bar.get_width()/2, val + 0.8,
            f"{val:.1f}%", ha="center", fontsize=9)
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() * 0.1,
            f"n={n:,}", ha="center", fontsize=7, color="white")
ratio_x = len(thresholds) - 1
ax.text(ratio_x, burst_ratios[-1] + 5,
        f"{burst_ratios[-1]/OVERALL:.1f}배↑",
        ha="center", fontsize=12, color=C_ANNOT, fontweight="bold")

# ─ ④: 1회성 계정 ─────────────────────────────────────────
ax = axes[1, 1]
colors4 = [C_FRAUD] + [C_NORMAL] * (len(bins) - 1)
bars4 = ax.bar(bin_labels, bin_rates, color=colors4, edgecolor="none", width=0.5)
ax.axhline(OVERALL, color="#3B82F6", linestyle="--", linewidth=1.5,
           label=f"전체 평균 {OVERALL:.1f}%")
ax.legend(fontsize=9)
ax.set_title("④ 1회성 계정의 사기 비율 압도적", fontsize=12)
ax.set_ylabel("해당 유저군의 사기 리뷰 비율 (%)")
ax.set_ylim(0, 40)
ax.spines[["top", "right"]].set_visible(False)
for bar, val, (lo, hi) in zip(bars4, bin_rates, bins):
    n = len(user_total[(user_total >= lo) & (user_total <= hi)])
    ax.text(bar.get_x() + bar.get_width()/2, val + 0.8,
            f"{val:.1f}%", ha="center", fontsize=10)
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() * 0.1,
            f"n={n:,}", ha="center", fontsize=7, color="white")
ax.annotate("리뷰 1건 = 소모성 계정\n→ 사기 비율 최고",
            xy=(0, bin_rates[0]), xytext=(1.2, bin_rates[0] + 5),
            fontsize=9, color=C_ANNOT,
            arrowprops=dict(arrowstyle="->", color=C_ANNOT, lw=1.2))

plt.tight_layout(rect=[0, 0, 1, 0.94])

OUT = os.path.join(os.path.dirname(__file__), "..", "outputs", "figures",
                   "eda_organized_fraud_evidence.png")
plt.savefig(OUT, dpi=150, bbox_inches="tight")
plt.close()
print(f"저장: {OUT}")
