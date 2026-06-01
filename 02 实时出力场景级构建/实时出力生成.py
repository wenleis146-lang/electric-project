# -*- coding: utf-8 -*-
"""
Created on Sat Apr  4 21:12:16 2026

@author: lucky
"""
"""
新能源与负荷波动实时联合出力场景构成
"""

import os, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import matplotlib.ticker as mticker
from sklearn.preprocessing import MinMaxScaler
from sklearn.cluster import KMeans
from openpyxl import Workbook
from openpyxl.styles import Font, Alignment, Border, Side
from openpyxl.utils import get_column_letter

warnings.filterwarnings('ignore')


# 格式配置
def _setup_font():
    for name in ['Microsoft YaHei', 'SimHei', 'SimSun']:
        if name in {f.name for f in fm.fontManager.ttflist}:
            plt.rcParams['font.family'] = name
            plt.rcParams['axes.unicode_minus'] = False
            return
    for path in ['/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc',
                 '/usr/share/fonts/truetype/wqy/wqy-microhei.ttc',
                 '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc']:
        if os.path.exists(path):
            fm.fontManager.addfont(path)
            plt.rcParams['font.family'] = fm.FontProperties(fname=path).get_name()
            plt.rcParams['axes.unicode_minus'] = False
            return
    plt.rcParams['axes.unicode_minus'] = False

_setup_font()

# （1）字体
FS_TICK     = 14    # 刻度字体
FS_LABEL    = 15    # 轴标签字体
FS_TITLE    = 12    # 子图标题字体
FS_SUPTITLE = 15    # 总标题字体
FS_LEGEND   = 10    # 图例字体
FW          = 350  # 加粗

# （2）样式
_T   = Side(style='thin',   color='000000')
_L   = Side(style='thin',   color='BBBBBB')
BDR  = Border(left=_T, right=_T, top=_T, bottom=_T)
LBDR = Border(left=_L, right=_L, top=_L, bottom=_L)

PALETTE = ['#E63946', '#457B9D', '#2A9D8F', '#F4A261', '#9B59B6', '#264653', '#F4D03F']


def mh(ws, r1, c1, r2, c2, val, sz=10, bold=True):
    from openpyxl.styles import PatternFill
    if r1 != r2 or c1 != c2:
        ws.merge_cells(start_row=r1, start_column=c1, end_row=r2, end_column=c2)
    c = ws.cell(row=r1, column=c1, value=val)
    c.font      = Font(name='Arial', bold=bold, size=sz)
    c.fill      = PatternFill('solid', start_color='D9D9D9', end_color='D9D9D9')
    c.alignment = Alignment(horizontal='center', vertical='center', wrap_text=True)
    c.border    = BDR
    return c

def sh(c, sz=10, bold=True):
    from openpyxl.styles import PatternFill
    c.font      = Font(name='Arial', bold=bold, size=sz)
    c.fill      = PatternFill('solid', start_color='D9D9D9', end_color='D9D9D9')
    c.alignment = Alignment(horizontal='center', vertical='center', wrap_text=True)
    c.border    = BDR

def sc(c, bold=False, fmt='0.00'):
    c.font          = Font(name='Arial', size=9, bold=bold)
    c.alignment     = Alignment(horizontal='center', vertical='center')
    c.border        = LBDR
    c.number_format = fmt



# STEP 1  读取原始数据
print("=" * 55)
print("STEP 1  读取原始数据")
lf_raw = pd.read_excel('load_forecast_date.xlsx',      header=0).apply(pd.to_numeric, errors='coerce')
rl_raw = pd.read_excel('real_load_date.xlsx',          header=0).apply(pd.to_numeric, errors='coerce')
rf_raw = pd.read_excel('renewable_forecast_date.xlsx', header=0).apply(pd.to_numeric, errors='coerce')
rr_raw = pd.read_excel('real_renewable_date.xlsx',     header=0).apply(pd.to_numeric, errors='coerce')

N_T    = 96
N_DAYS = lf_raw.shape[1]
time_str = [f'{h:02d}:{m:02d}' for h in range(24) for m in (0, 15, 30, 45)]
print(f"  {N_T} 时刻 × {N_DAYS} 天")


# STEP 2  全量误差占比
print("STEP 2  计算误差占比")
def err_ratio(real_df, fcst_df):
    r = real_df.values.astype(float)
    f = fcst_df.values.astype(float)
    ratio = np.where(np.abs(f) > 1e-6, (r - f) / f, 0.0)
    return np.nan_to_num(ratio, nan=0.0)

le_ratio_all = err_ratio(rl_raw, lf_raw)
re_ratio_all = err_ratio(rr_raw, rf_raw)


# STEP 3  K-Means 聚类
print("STEP 3  K-Means 聚类")
X      = np.nan_to_num(np.hstack([re_ratio_all.T, le_ratio_all.T]))
X_norm = MinMaxScaler().fit_transform(X)

k_range  = np.arange(2, 11)
inertias = np.array([
    KMeans(n_clusters=int(k), random_state=42, n_init=10).fit(X_norm).inertia_
    for k in k_range
])

x_n = (k_range  - k_range[0])  / (k_range[-1]  - k_range[0])
y_n = (inertias - inertias[-1]) / (inertias[0]  - inertias[-1])

perp_dist = np.abs(x_n + y_n - 1.0) / np.sqrt(2)
best_idx  = int(np.argmax(perp_dist))
best_k    = int(k_range[best_idx])
K         = best_k
print(f"  最优聚类数 K = {K}")

km     = KMeans(n_clusters=K, random_state=42, n_init=10)
labels = km.fit_predict(X_norm)
centers   = km.cluster_centers_
scene_idx = {k: np.where(labels == k)[0] for k in range(K)}
n_k_list  = [len(scene_idx[k]) for k in range(K)]
rep_days  = {}
for k in range(K):
    idx = scene_idx[k]
    rep_days[k] = int(idx[np.argmin(np.linalg.norm(X_norm[idx] - centers[k], axis=1))])
    print(f"  场景{k+1}: 代表日=第{rep_days[k]+1}天  共{n_k_list[k]}天")

# STEP 4  典型日预测数据
print("STEP 4  读取典型日预测数据")
load_fcst_df = pd.read_excel('typical_forecast_date.xlsx', sheet_name='Sheet1', header=1)
re_fcst_df   = pd.read_excel('typical_forecast_date.xlsx', sheet_name='Sheet2', header=1)

DAY_COLS  = ['典型日1', '典型日2', '典型日3', '典型日4', '典型日5', '典型日6']
N_TYPICAL = 6
load_fcst = load_fcst_df[DAY_COLS].values.astype(float)
re_fcst   = re_fcst_df  [DAY_COLS].values.astype(float)
typ_time  = load_fcst_df['时刻'].tolist()
typ_tidx  = load_fcst_df['时间点序号'].tolist()


# STEP 5  实际出力
print("STEP 5  计算实际出力")
le_by_k = {k: le_ratio_all[:, scene_idx[k]] for k in range(K)}
re_by_k = {k: re_ratio_all[:, scene_idx[k]] for k in range(K)}

load_actual = {d: {k: (1 + le_by_k[k]) * load_fcst[:, d:d+1]
                   for k in range(K)} for d in range(N_TYPICAL)}
re_actual   = {d: {k: (1 + re_by_k[k]) * re_fcst  [:, d:d+1]
                   for k in range(K)} for d in range(N_TYPICAL)}

rep_col = {k: list(scene_idx[k]).index(rep_days[k]) for k in range(K)}


# STEP 6  AGC 出清曲线
print("STEP 6  计算 AGC 出清曲线")
W_LOAD    = 1.0
W_RE      = 0.5
SIGMA_THR = 2.0
ALPHA     = 0.8

def calc_agc(load_mat, re_mat):
    lr = np.diff(load_mat, axis=0)
    rr = np.diff(re_mat,   axis=0)
    sl = np.nan_to_num(lr.std(axis=1, ddof=0), nan=0.0)
    sr = np.nan_to_num(rr.std(axis=1, ddof=0), nan=0.0)
    def unc(rate, std):
        thr    = SIGMA_THR * std[:, np.newaxis]
        excess = np.sign(rate) * np.maximum(0.0, np.abs(rate) - thr)
        return np.nan_to_num(excess.mean(axis=1), nan=0.0)
    return ALPHA * (W_LOAD * unc(lr, sl) + W_RE * unc(rr, sr))

agc_curve = {d: {k: calc_agc(load_actual[d][k], re_actual[d][k])
                 for k in range(K)} for d in range(N_TYPICAL)}

total_nan = sum(np.isnan(agc_curve[d][k]).sum()
                for d in range(N_TYPICAL) for k in range(K))


# STEP 7  可视化
print("STEP 7  生成可视化图像")

# ── 横坐标：1~96 整数 ──
tpts    = np.arange(1, 97)           
xticks  = np.arange(1, 97, 4)         
xlabels = [str(int(p)) for p in xticks]


def _bold_ticks(ax, skip_x=False):
    if not skip_x:
        for lbl in ax.get_xticklabels():
            lbl.set_fontweight(FW)
    for lbl in ax.get_yticklabels():
        lbl.set_fontweight(FW)


# ── 图3：Kneedle 双图──
fig3, axes3 = plt.subplots(1, 2, figsize=(14, 5.5), facecolor='white')
fig3.suptitle('肘点法求解最优聚类数 K', fontsize=FS_SUPTITLE, fontweight=FW, y=1.01)

# 左图：原始 SSE
ax_l = axes3[0]
ax_l.set_facecolor('white')
ax_l.plot(k_range, inertias, 'o-', color='#457EC1', lw=2.5, ms=8,
          mfc='white', mew=2.5, label='SSE 惯性值', zorder=3)
ax_l.axvline(x=best_k, color='#E63946', lw=2.0, ls='--', alpha=0.85,
             label=f'肘点 K={K}')
ax_l.scatter([best_k], [inertias[best_idx]], s=150, color='#E63946', zorder=5)
for kv, ine, di in zip(k_range, inertias, perp_dist):
    ax_l.annotate(f'{di:.3f}', xy=(kv, ine),
                  xytext=(kv + 0.12, ine + (inertias[0] - inertias[-1]) * 0.015),
                  fontsize=9, color='#444444', ha='left')
ax_l.set_xlabel('聚类数 K', fontsize=FS_LABEL, fontweight=FW)
ax_l.set_ylabel('SSE 惯性值', fontsize=FS_LABEL, fontweight=FW)
ax_l.set_title('SSE 肘击法（Kneedle 算法）', fontsize=FS_TITLE, fontweight=FW)
ax_l.xaxis.set_major_locator(mticker.MultipleLocator(1))
ax_l.set_xlim(k_range[0] - 0.5, k_range[-1] + 0.5)
ax_l.grid(True, alpha=0.25, ls='--', color='#CCCCCC')
ax_l.legend(fontsize=FS_LEGEND, loc='upper right', framealpha=0.9)
ax_l.tick_params(axis='both', labelsize=FS_TICK)
_bold_ticks(ax_l)

# 右图：归一化 SSE + 真正垂直距离
ax_r = axes3[1]
ax_r.set_facecolor('white')
ax_r.plot([0, 1], [1, 0], '--', color='#AAAAAA', lw=1.8, label='首尾连线', zorder=2)
ax_r.plot(x_n, y_n, 'o-', color='#457EC1', lw=2.5, ms=8,
          mfc='white', mew=2.5, label='归一化 SSE', zorder=3)

for i, (xp, yp, kv, di) in enumerate(zip(x_n, y_n, k_range, perp_dist)):
    is_best = (kv == best_k)
    t_foot  = (xp + yp - 1.0) / 2.0
    fx = xp - t_foot
    fy = yp - t_foot
    ax_r.plot([xp, fx], [yp, fy],
              color='#E63946',
              lw=(2.2 if is_best else 1.2),
              alpha=(1.0 if is_best else 0.55),
              zorder=4)
    if is_best:
        sq    = 0.018
        dir_v = np.array([xp - fx, yp - fy])
        dir_v /= np.linalg.norm(dir_v)
        dir_l = np.array([-dir_v[1], dir_v[0]])
        c1 = np.array([fx, fy]) + sq * dir_v
        c2 = c1 + sq * dir_l
        c3 = np.array([fx, fy]) + sq * dir_l
        ax_r.plot([c1[0], c2[0], c3[0]], [c1[1], c2[1], c3[1]],
                  color='#E63946', lw=1.2, alpha=0.8, zorder=4)
    mx = (xp + fx) / 2
    my = (yp + fy) / 2
    ax_r.annotate(f'{di:.3f}', xy=(mx, my),
                  xytext=(mx + 0.03, my + 0.015),
                  fontsize=9, color='#666666', ha='left', va='center',
                  fontweight=('normal'))

ax_r.scatter([x_n[best_idx]], [y_n[best_idx]], s=180, color='#E63946',
             zorder=5, label=f'最大距离 K={best_k}')
ax_r.set_xticks(x_n)
ax_r.set_xticklabels([str(int(k)) for k in k_range], fontsize=FS_TICK,
                     fontweight=FW)
ax_r.set_xlabel('聚类数 K', fontsize=FS_LABEL, fontweight=FW)
ax_r.set_ylabel('归一化 SSE', fontsize=FS_LABEL, fontweight=FW)
ax_r.set_title('归一化 SSE — Kneedle 距离可视化', fontsize=FS_TITLE, fontweight=FW)
ax_r.set_xlim(-0.06, 1.10)
ax_r.set_ylim(-0.08, 1.14)
ax_r.grid(True, alpha=0.25, ls='--', color='#CCCCCC')
ax_r.legend(fontsize=FS_LEGEND, loc='upper right', framealpha=0.9)
ax_r.tick_params(axis='both', labelsize=FS_TICK)
_bold_ticks(ax_r, skip_x=True)   # x轴已在set_xticklabels中设置fontweight

plt.tight_layout()
plt.savefig('fig3_kneedle.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.close()


# ── 图1 图2：误差曲线
for ratio_all, fname, sup_title in [
    (re_ratio_all, 'fig1_error_renewable.png',
     f'各场景新能源出力预测误差占比（K={K}）'),
    (le_ratio_all, 'fig2_error_load.png',
     f'各场景负荷预测误差占比（K={K}）'),
]:
    fig, axes = plt.subplots(
        K, 1,
        figsize=(12, 1.5 * K),
        facecolor='white',
        sharex=True
    )
    if K == 1:
        axes = [axes]

    fig.suptitle(sup_title, fontsize=FS_SUPTITLE, fontweight=FW, y=1.005)

    for k, ax in enumerate(axes):
        col  = PALETTE[k % len(PALETTE)]
        mask = labels == k
        days_in_scene = ratio_all[:, mask]
        m = days_in_scene.mean(axis=1) * 100
        s = days_in_scene.std (axis=1) * 100
        r = ratio_all[:, rep_days[k]]  * 100

        ax.set_facecolor('white')
        ax.fill_between(tpts, m - s, m + s,
                        alpha=0.18, color=col, label='±1σ')
        ax.plot(tpts, m, '--', color=col, lw=1.3, alpha=0.75, label='场景均值')
        ax.plot(tpts, r, '-',  color=col, lw=2.2,
                label=f'代表日')
        ax.axhline(0, color='#888888', lw=0.8, ls=':', alpha=0.6)

        ax.set_xlim(1, 96)
       
        ax.set_ylabel('')   
        ax.set_title(
            f'场景 {k+1}',
            fontsize=FS_TITLE, fontweight=FW, color=col, loc='left', pad=4
        )
        ax.legend(fontsize=FS_LEGEND, loc='upper right', framealpha=0.88,
                  ncol=3, handlelength=1.5, columnspacing=1.0)
        ax.grid(True, alpha=0.2, ls='--', color='#CCCCCC')
        ax.tick_params(axis='both', labelsize=FS_TICK)
        _bold_ticks(ax, skip_x=(k < K - 1))  

       
        if k == K - 1:
            ax.set_xticks(xticks)
            ax.set_xticklabels(xlabels, fontsize=FS_TICK, fontweight=FW)
            ax.set_xlabel('时段', fontsize=FS_LABEL, fontweight=FW)

    fig.text(
        0.05, 0.5, '误差占比 (%)',
        va='center', ha='center', rotation='vertical',
        fontsize=FS_LABEL, fontweight=FW, color='#333333'
    )
    # 为纵轴标签留出左边距
    plt.tight_layout(rect=[0.05, 0, 1, 1])
    plt.savefig(fname, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()


# STEP 8  写入 Excel（9个Sheet）
print("STEP 8  写入 Excel")
wb = Workbook()
wb.remove(wb.active)

# Sheet 1：新能源误差占比典型日
ws1 = wb.create_sheet('新能源误差占比典型日')
mh(ws1, 1, 1, 1, 2+K, f'新能源出力预测误差占比典型日数据（K={K}，联合聚类）', sz=11)
ws1.row_dimensions[1].height = 20
sh(ws1.cell(row=2, column=1, value='时刻'))
sh(ws1.cell(row=2, column=2, value='时间点序号'))
for k in range(K):
    sh(ws1.cell(row=2, column=3+k,
                value=f'场景{k+1}\n第{rep_days[k]+1}天·{n_k_list[k]}天'), sz=9)
    ws1.column_dimensions[get_column_letter(3+k)].width = 14
ws1.column_dimensions['A'].width = 7
ws1.column_dimensions['B'].width = 10
ws1.row_dimensions[2].height = 28
for t in range(96):
    sc(ws1.cell(row=t+3, column=1, value=time_str[t]), fmt='@')
    sc(ws1.cell(row=t+3, column=2, value=t+1), fmt='0', bold=True)
    for k in range(K):
        sc(ws1.cell(row=t+3, column=3+k,
                    value=round(float(re_ratio_all[t, rep_days[k]]) * 100, 4)))

# Sheet 2：负荷误差占比典型日
ws2 = wb.create_sheet('负荷误差占比典型日')
mh(ws2, 1, 1, 1, 2+K, f'负荷预测误差占比典型日数据（K={K}，联合聚类）', sz=11)
ws2.row_dimensions[1].height = 20
sh(ws2.cell(row=2, column=1, value='时刻'))
sh(ws2.cell(row=2, column=2, value='时间点序号'))
for k in range(K):
    sh(ws2.cell(row=2, column=3+k,
                value=f'场景{k+1}\n第{rep_days[k]+1}天·{n_k_list[k]}天'), sz=9)
    ws2.column_dimensions[get_column_letter(3+k)].width = 14
ws2.column_dimensions['A'].width = 7
ws2.column_dimensions['B'].width = 10
ws2.row_dimensions[2].height = 28
for t in range(96):
    sc(ws2.cell(row=t+3, column=1, value=time_str[t]), fmt='@')
    sc(ws2.cell(row=t+3, column=2, value=t+1), fmt='0', bold=True)
    for k in range(K):
        sc(ws2.cell(row=t+3, column=3+k,
                    value=round(float(le_ratio_all[t, rep_days[k]]) * 100, 4)))

# Sheet 3：聚类统计摘要
ws3 = wb.create_sheet('聚类统计摘要')
STAT_HDR = ['场景编号', '代表日', '场景天数', '占比(%)', '负荷峰值(MW)', '负荷谷值(MW)',
            '负荷均值(MW)', '新能源峰值(MW)', '新能源均值(MW)', 'Kneedle肘点K', 'SSE惯性值']
mh(ws3, 1, 1, 1, len(STAT_HDR),
   f'K-Means聚类统计摘要（负荷+新能源联合，K={K}，Kneedle自动选取）', sz=11)
ws3.row_dimensions[1].height = 20
for ci, h in enumerate(STAT_HDR, 1):
    sh(ws3.cell(row=2, column=ci, value=h), sz=9)
    ws3.column_dimensions[get_column_letter(ci)].width = 14
ws3.row_dimensions[2].height = 18
for k in range(K):
    rep = rep_days[k]; cnt = n_k_list[k]
    ld  = lf_raw.iloc[:, rep].values.astype(float)
    rd  = rf_raw.iloc[:, rep].values.astype(float)
    for ci, v in enumerate([
        f'场景{k+1}', f'第{rep+1}天', cnt, round(cnt/N_DAYS*100, 1),
        round(float(ld.max()),  1), round(float(ld.min()),  1), round(float(ld.mean()), 1),
        round(float(rd.max()),  1), round(float(rd.mean()), 1),
        (f'★ K={K}'                        if k == 0 else ''),
        (round(float(inertias[best_idx]),2) if k == 0 else ''),
    ], 1):
        sc(ws3.cell(row=k+3, column=ci, value=v), bold=(ci==1))

ws3.row_dimensions[K+3].height = 8
mh(ws3, K+4, 1, K+4, 5, 'Kneedle算法求解过程（真正垂直距离）', sz=10)
ws3.row_dimensions[K+4].height = 16
for ci, h in enumerate(['聚类数K', 'SSE惯性值', '归一化SSE', '真正垂直距离', '是否肘点'], 1):
    sh(ws3.cell(row=K+5, column=ci, value=h), sz=9)
for i, (kv, ine, yn_, di) in enumerate(zip(k_range, inertias, y_n, perp_dist)):
    is_b = (kv == best_k)
    for ci, v in enumerate([int(kv), round(float(ine),2), round(float(yn_),4),
                             round(float(di),4), '★ 最佳K' if is_b else ''], 1):
        sc(ws3.cell(row=K+6+i, column=ci, value=v), bold=is_b)

# Sheet 4~9：典型日1~6
COL_L   = 3
COL_R   = 3 + K
COL_A   = 3 + K*2
TOT_COL = 2 + K*3

for d in range(N_TYPICAL):
    ws = wb.create_sheet(title=f'典型日{d+1}')
    mh(ws, 1, 1, 1, TOT_COL,
       f'典型日{d+1} — 各场景实际出力与AGC出清曲线（K={K}，α={ALPHA}）', sz=11)
    ws.row_dimensions[1].height = 22
    mh(ws, 2, 1,     3, 1,         '时刻')
    mh(ws, 2, 2,     3, 2,         '时间点序号')
    mh(ws, 2, COL_L, 2, COL_L+K-1, f'负荷实际出力（MW）  ·  典型日{d+1}预测基准')
    mh(ws, 2, COL_R, 2, COL_R+K-1, f'新能源实际出力（MW）  ·  典型日{d+1}预测基准')
    mh(ws, 2, COL_A, 2, COL_A+K-1, f'AGC出清曲线（MW）  α={ALPHA}，1.2×负荷+0.8×新能源')
    ws.row_dimensions[2].height = 22
    for k in range(K):
        sh(ws.cell(row=3, column=COL_L+k, value=f'场景{k+1}'), sz=9)
        sh(ws.cell(row=3, column=COL_R+k, value=f'场景{k+1}'), sz=9)
        sh(ws.cell(row=3, column=COL_A+k, value=f'AGC场景{k+1}'), sz=9)
    ws.row_dimensions[3].height = 18
    for t in range(N_T):
        row = t + 4
        sc(ws.cell(row=row, column=1, value=typ_time[t]), fmt='@')
        sc(ws.cell(row=row, column=2, value=int(typ_tidx[t])), fmt='0', bold=True)
        for k in range(K):
            sc(ws.cell(row=row, column=COL_L+k,
                       value=round(float(load_actual[d][k][t, rep_col[k]]), 2)))
            sc(ws.cell(row=row, column=COL_R+k,
                       value=round(float(re_actual[d][k][t, rep_col[k]]), 2)))
            if t == 0:
                ws.cell(row=row, column=COL_A+k).value = None
            else:
                sc(ws.cell(row=row, column=COL_A+k,
                           value=round(float(agc_curve[d][k][t-1]), 4)), fmt='0.0000')
    ws.column_dimensions['A'].width = 7
    ws.column_dimensions['B'].width = 10
    for k in range(K):
        ws.column_dimensions[get_column_letter(COL_L+k)].width = 13
        ws.column_dimensions[get_column_letter(COL_R+k)].width = 13
        ws.column_dimensions[get_column_letter(COL_A+k)].width = 13



# STEP 9  保存
out_path = 'complete_results.xlsx'
wb.save(out_path)
print("=" * 55)
print(f"完成 → {out_path}")