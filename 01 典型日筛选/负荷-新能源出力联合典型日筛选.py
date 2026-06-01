# -*- coding: utf-8 -*-
"""
Created on Thu Apr  2 12:43:50 2026

@author: lucky
"""
"""
负荷-新能源出力 K-Means 联合典型日筛选 + AGC二次调频预留值后处理
"""

import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
from openpyxl.chart import LineChart, Reference
import warnings
warnings.filterwarnings('ignore')


# 中文字体
def setup_chinese_font():
    path = 'C:/Windows/Fonts/simhei.ttf'
    if os.path.exists(path):
        fm.fontManager.addfont(path)
        prop = fm.FontProperties(fname=path)
        plt.rcParams['font.family'] = prop.get_name()
        print(f"[字体] 使用: {prop.get_name()} ({path})")
        return

setup_chinese_font()
plt.rcParams['axes.unicode_minus'] = False

# 参数配置
RE_FILE      = 'renewable_forecast_date.xlsx'
LOAD_FILE    = 'load_forecast_date.xlsx'
SHEET        = 'Sheet1'
K_MIN, K_MAX = 2, 12
N_INIT       = 20
RANDOM_STATE = 42
INTERVAL_MIN = 15
AGC_SIGMA    = 2.0        
AGC_QUANTILE = 0.95       
HOUR_STEP    = 4         
W_LOAD       = 1.5         # 净负荷计算中负荷的波动权重
W_RE         = 0.8         # 净负荷计算中新能源的波动权重

# ── 统一字体尺寸常量 ──
FS_TICK     = 17    # 刻度字体
FS_LABEL    = 18    # 轴标签字体
FS_TITLE    = 15    # 子图标题字体
FS_SUPTITLE = 16    # 总标题字体
FS_LEGEND   = 15    # 图例字体
FW          = 700  # 加粗


# 1. 读取数据

df_re   = pd.read_excel(RE_FILE,   sheet_name=SHEET)
df_load = pd.read_excel(LOAD_FILE, sheet_name=SHEET)

re_raw   = df_re.values.T    # (n_days, 96)
load_raw = df_load.values.T  # (n_days, 96)
n_days, n_points = re_raw.shape
assert re_raw.shape == load_raw.shape, "两数据集天数或时间点数不一致"
print(f"[数据] 天数={n_days}, 时间点数={n_points}")


# 2. 标准化拼接特征
re_scaled   = StandardScaler().fit_transform(re_raw)
load_scaled = StandardScaler().fit_transform(load_raw)
data_feat   = np.hstack([load_scaled, re_scaled])  # (n_days, 192)


# 3. Kneedle 确定最佳 K
K_range = range(K_MIN, K_MAX + 1)
inertias, sil_scores = [], []
for k in K_range:
    km = KMeans(n_clusters=k, n_init=N_INIT, random_state=RANDOM_STATE)
    km.fit(data_feat)
    inertias.append(km.inertia_)
    sil_scores.append(silhouette_score(data_feat, km.labels_))

ks    = np.array(list(K_range), dtype=float)
sse   = np.array(inertias, dtype=float)
ks_n  = (ks  - ks.min())  / (ks.max()  - ks.min())
sse_n = (sse - sse.min()) / (sse.max() - sse.min())

p1 = np.array([ks_n[0],  sse_n[0]])
p2 = np.array([ks_n[-1], sse_n[-1]])
line_vec = p2 - p1
line_len = np.linalg.norm(line_vec)
kneedle_dists = [
    np.abs(np.cross(line_vec, p1 - np.array([ks_n[i], sse_n[i]]))) / line_len
    for i in range(len(ks_n))
]
elbow_idx = int(np.argmax(kneedle_dists))
best_k    = int(ks[elbow_idx])
print(f" 最佳 K = {best_k}，Kneedle距离 = {kneedle_dists[elbow_idx]:.4f}")

# 4. 聚类 & 典型日
km_best = KMeans(n_clusters=best_k, n_init=30, random_state=RANDOM_STATE)
labels  = km_best.fit_predict(data_feat)

typical_days, cluster_sizes, cluster_indices = {}, {}, {}
for c in range(best_k):
    idx = np.where(labels == c)[0]
    cluster_sizes[c]   = len(idx)
    cluster_indices[c] = idx
    dist_c = np.linalg.norm(data_feat[idx] - km_best.cluster_centers_[c], axis=1)
    typical_days[c]    = idx[np.argmin(dist_c)]

for c in range(best_k):
    print(f"  簇{c+1}: 典型日=第{typical_days[c]+1}天，共{cluster_sizes[c]}天")

# 5. AGC 调频预留计算
net_load_all = W_LOAD * load_raw - W_RE * re_raw   # (n_days, 96) 加权净负荷
delta_all    = np.zeros_like(net_load_all)
delta_all[:, 1:] = np.diff(net_load_all, axis=1)

n_hours     = n_points // HOUR_STEP        # 24
hour_labels = [f"{h:02d}:00" for h in range(n_hours)]

agc_up_typical   = {}
agc_down_typical = {}

for c in range(best_k):
    idx     = cluster_indices[c]
    delta_c = delta_all[idx, :]           
    sigma_c = delta_c.std(axis=0, ddof=0) 
    threshold = AGC_SIGMA * sigma_c        

    up_c   = np.maximum(0,  delta_c - threshold)
    down_c = np.maximum(0, -threshold - delta_c)

    up_q   = np.quantile(up_c,   AGC_QUANTILE, axis=0)  
    down_q = np.quantile(down_c, AGC_QUANTILE, axis=0)  

    agc_up_typical[c]   = up_q.reshape(n_hours, HOUR_STEP).max(axis=1)
    agc_down_typical[c] = down_q.reshape(n_hours, HOUR_STEP).max(axis=1)

    print(f"  簇{c+1} AGC上调峰值={agc_up_typical[c].max():.2f} MW，"
          f"下调峰值={agc_down_typical[c].max():.2f} MW")


#可视化
time_min = np.arange(n_points) * INTERVAL_MIN
time_str = [f"{m//60:02d}:{m%60:02d}" for m in time_min]

#  横坐标：1~96 整数
x_int      = np.arange(1, n_points + 1)         
tick_pos   = np.arange(1, n_points + 1, 4)        
tick_labs  = [str(int(p)) for p in tick_pos]      

colors = plt.cm.tab10(np.linspace(0, 0.9, best_k))


def style_white(ax, title, xlabel, ylabel):
    ax.set_facecolor('white')
    for sp in ax.spines.values():
        sp.set_color('#cccccc')
        sp.set_linewidth(0.8)
    # 刻度字体
    ax.tick_params(colors='#333333', labelsize=FS_TICK)
    for lbl in ax.get_xticklabels() + ax.get_yticklabels():
        lbl.set_fontweight(FW)
    ax.grid(True, color='#e5e5e5', lw=0.8, linestyle='--')
    # 标题与轴标签
    ax.set_title(title, color='#1a1a1a', fontsize=FS_TITLE, fontweight=FW, pad=10)
    ax.set_xlabel(xlabel, color='#333333', fontsize=FS_LABEL, fontweight=FW)
    ax.set_ylabel(ylabel, color='#333333', fontsize=FS_LABEL, fontweight=FW)



# 图1: 肘击法
fig1, axes = plt.subplots(1, 2, figsize=(16, 6))
fig1.patch.set_facecolor('white')
fig1.subplots_adjust(left=0.07, right=0.97, top=0.88, bottom=0.12, wspace=0.30)

ax1 = axes[0]
ax1.plot(list(K_range), inertias, 'o-', color='#2196F3', lw=2.5, ms=8, label='SSE 惯性值')
ax1.plot([K_MIN, K_MAX], [inertias[0], inertias[-1]], '--', color='#999999', lw=1.2, label='首尾连线')
ax1.axvline(best_k, color='#F44336', lw=2, ls='--', zorder=3)
ax1.scatter([best_k], [inertias[elbow_idx]], color='#F44336', zorder=6, s=160,
            label=f'肘点 K={best_k}')
for i, (k, d) in enumerate(zip(K_range, kneedle_dists)):
    ax1.annotate(f'{d:.3f}', (k, inertias[i]), textcoords='offset points',
                 xytext=(0, 9), ha='center', fontsize=9, color='#666666')
style_white(ax1, 'SSE 肘击法（Kneedle 算法）', '聚类数 K', 'SSE 惯性值')
ax1.legend(fontsize=FS_LEGEND, framealpha=0.9, loc='upper right')
ax1.yaxis.get_offset_text().set_color('#333333')

ax2 = axes[1]
ax2.plot(list(K_range), sse_n, 'o-', color='#2196F3', lw=2.5, ms=8, label='归一化 SSE')
ax2.plot([K_MIN, K_MAX], [sse_n[0], sse_n[-1]], '--', color='#999999', lw=1.2, label='首尾连线')
for i, (k, d) in enumerate(zip(K_range, kneedle_dists)):
    p    = np.array([ks_n[i], sse_n[i]])
    t    = np.dot(p - p1, line_vec) / line_len**2
    proj = p1 + t * line_vec
    proj_k = proj[0] * (ks[-1] - ks[0]) + ks[0]
    ax2.plot([k, proj_k], [sse_n[i], proj[1]], color='#F44336', alpha=0.6, lw=1.2)
    ax2.annotate(f'{d:.3f}', (k, sse_n[i]), textcoords='offset points',
                 xytext=(5, 4), fontsize=9, color='#666666')
ax2.scatter([best_k], [sse_n[elbow_idx]], color='#F44336', zorder=6, s=160,
            label=f'最大距离 K={best_k}')
style_white(ax2, '归一化 SSE — Kneedle 距离可视化', '聚类数 K', '归一化 SSE')
ax2.legend(fontsize=FS_LEGEND, framealpha=0.9, loc='upper right')

fig1.suptitle('肘击法求解最优聚类数 K', fontsize=FS_SUPTITLE, fontweight=FW,
              color='#1a1a1a', y=0.98)
fig1.savefig('fig1_elbow_method.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.close(fig1)
print("[输出] fig1_elbow_method.png 已保存")


# 图2: 典型日负荷曲线
fig2, ax = plt.subplots(figsize=(16, 7))
fig2.patch.set_facecolor('white')
fig2.subplots_adjust(left=0.07, right=0.97, top=0.88, bottom=0.22)
for c in range(best_k):
    td = typical_days[c]
    ax.plot(x_int, load_raw[td], color=colors[c], lw=2.5,
            marker='o', markevery=8, ms=5,
            label=f'典型日{c+1}')
style_white(ax, f'典型日负荷出力曲线', '时段', '负荷出力 (MW)')
ax.set_xticks(tick_pos)
ax.set_xticklabels(tick_labs, fontsize=FS_TICK, fontweight=FW,
                   rotation=0, ha='center')
ax.set_xlim(0, n_points + 1)
ax.legend(ncol=3, fontsize=FS_LEGEND, framealpha=0.95,
          loc='upper center', bbox_to_anchor=(0.5, -0.16),
          edgecolor='#cccccc', fancybox=False)
fig2.savefig('fig2_load_typical_days.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.close(fig2)
print("[输出] fig2_load_typical_days.png 已保存")


# 图3: 典型日新能源曲线
fig3, ax = plt.subplots(figsize=(16, 7))
fig3.patch.set_facecolor('white')
fig3.subplots_adjust(left=0.07, right=0.97, top=0.88, bottom=0.22)
for c in range(best_k):
    td = typical_days[c]
    ax.plot(x_int, re_raw[td], color=colors[c], lw=2.5,
            marker='s', markevery=8, ms=5,
            label=f'典型日{c+1}')
style_white(ax, f'典型日 新能源出力曲线', '时段', '新能源出力 (MW)')
ax.set_xticks(tick_pos)
ax.set_xticklabels(tick_labs, fontsize=FS_TICK, fontweight=FW,
                   rotation=0, ha='center')
ax.set_xlim(0, n_points + 1)
ax.legend(ncol=3, fontsize=FS_LEGEND, framealpha=0.95,
          loc='upper center', bbox_to_anchor=(0.5, -0.16),
          edgecolor='#cccccc', fancybox=False)
fig3.savefig('fig3_renewable_typical_days.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.close(fig3)
print("[输出] fig3_renewable_typical_days.png 已保存")

# Excel 样式定义

wb = Workbook()

thin   = Side(style='thin',   color='BFBFBF')
medium = Side(style='medium', color='1F3864')
bd     = Border(left=thin, right=thin, top=thin, bottom=thin)
bd_hdr = Border(left=thin, right=thin, top=thin, bottom=medium)

FILL_HDR  = PatternFill('solid', fgColor='1F3864')  
FILL_ALT  = PatternFill('solid', fgColor='EEF2F8')  
FILL_WHT  = PatternFill('solid', fgColor='FFFFFF')  
FILL_MARK = PatternFill('solid', fgColor='FFF2CC')  

def write_title(ws, text, end_col):
    ws.merge_cells(f'A1:{get_column_letter(end_col)}1')
    c = ws['A1']
    c.value     = text
    c.font      = Font(name='Arial', bold=True, size=12, color='FFFFFF')
    c.fill      = FILL_HDR
    c.alignment = Alignment(horizontal='center', vertical='center')
    ws.row_dimensions[1].height = 26

def write_header(ws, row, headers):
    for col, h in enumerate(headers, 1):
        cell = ws.cell(row=row, column=col, value=h)
        cell.font      = Font(name='Arial', bold=True, size=10, color='FFFFFF')
        cell.fill      = FILL_HDR
        cell.alignment = Alignment(horizontal='center', vertical='center', wrap_text=True)
        cell.border    = bd_hdr
    ws.row_dimensions[row].height = 32

def write_row(ws, row, vals, alt=True, bold=False, font_color='000000', fill=None):
    if fill is None:
        fill = FILL_ALT if alt else FILL_WHT
    for col, v in enumerate(vals, 1):
        cell = ws.cell(row=row, column=col, value=v)
        cell.fill      = fill
        cell.border    = bd
        cell.alignment = Alignment(horizontal='center', vertical='center')
        cell.font      = Font(name='Arial', size=9, bold=bold, color=font_color)


# Sheet1: 负荷出力典型日（15min，96点）
n_data_cols = 2 + best_k
hdrs_15min  = ['时刻', '时间点序号'] + [
    f'典型日{c+1}（第{typical_days[c]+1}天·{cluster_sizes[c]}天）'
    for c in range(best_k)
]

def build_15min_sheet(ws, title, raw_data):
    write_title(ws, title, n_data_cols)
    write_header(ws, 2, hdrs_15min)
    for i, ts in enumerate(time_str):
        vals = [ts, i+1] + [round(float(raw_data[typical_days[c], i]), 2) for c in range(best_k)]
        write_row(ws, i+3, vals, alt=(i % 2 == 0))
    ws.column_dimensions['A'].width = 10
    ws.column_dimensions['B'].width = 10
    for c in range(best_k):
        ws.column_dimensions[get_column_letter(3+c)].width = 18

ws1 = wb.active
ws1.title = '负荷出力典型日'
build_15min_sheet(ws1, f'负荷出力典型日数据（K={best_k}，联合聚类）', load_raw)

# Sheet2: 新能源出力典型日（15min，96点）
ws2 = wb.create_sheet('新能源出力典型日')
build_15min_sheet(ws2, f'新能源出力典型日数据（K={best_k}，联合聚类）', re_raw)


# Sheet3: 聚类统计摘要
ws3 = wb.create_sheet('聚类统计摘要')
write_title(ws3, 'K-Means 聚类统计摘要（负荷+新能源联合）', 9)
write_header(ws3, 2, ['簇编号', '典型日（第几天）', '代表天数', '占比(%)',
                       '负荷峰值', '负荷谷值', '负荷均值', '新能源峰值', '新能源均值'])
for c in range(best_k):
    td = typical_days[c]
    write_row(ws3, c+3, [
        f'簇{c+1}', f'第{td+1}天', cluster_sizes[c],
        round(cluster_sizes[c] / n_days * 100, 1),
        round(float(load_raw[td].max()),  2),
        round(float(load_raw[td].min()),  2),
        round(float(load_raw[td].mean()), 2),
        round(float(re_raw[td].max()),    2),
        round(float(re_raw[td].mean()),   2),
    ], alt=(c % 2 == 0))
for col, w in zip('ABCDEFGHI', [10, 16, 12, 10, 12, 12, 12, 12, 12]):
    ws3.column_dimensions[col].width = w


# Sheet4: 肘击法求解过程
ws4 = wb.create_sheet('肘击法求解过程')
write_title(ws4, '肘击法（Kneedle算法）求解过程', 5)
write_header(ws4, 2, ['聚类数 K', 'SSE 惯性值', '归一化 SSE', 'Kneedle距离', '是否肘点'])
for i, k in enumerate(K_range):
    is_elbow = (k == best_k)
    write_row(ws4, i+3,
        [k, round(inertias[i], 2), round(float(sse_n[i]), 4),
         round(kneedle_dists[i], 4), '最佳K' if is_elbow else ''],
        alt=(i % 2 == 0),
        bold=is_elbow,
        font_color='CC0000' if is_elbow else '000000',
        fill=FILL_MARK if is_elbow else None)
for col, w in zip('ABCDE', [12, 16, 14, 14, 14]):
    ws4.column_dimensions[col].width = w

# Sheet5: AGC上调频预留典型日（1h，24点）
ws5 = wb.create_sheet('AGC上调频预留典型日')
n_agc_cols  = 2 + best_k
hdrs_agc_up = ['时刻（整点）', '小时序号'] + [
    f'典型日{c+1}上调频（第{typical_days[c]+1}天·{cluster_sizes[c]}天）'
    for c in range(best_k)
]
write_title(ws5, f'AGC上调频预留典型日（K={best_k}，1h步长，±{AGC_SIGMA}σ阈值，单位MW）', n_agc_cols)
write_header(ws5, 2, hdrs_agc_up)
for i, hl in enumerate(hour_labels):
    vals = [hl, i+1] + [round(float(agc_up_typical[c][i]), 4) for c in range(best_k)]
    write_row(ws5, i+3, vals, alt=(i % 2 == 0))
ws5.column_dimensions['A'].width = 14
ws5.column_dimensions['B'].width = 10
for c in range(best_k):
    ws5.column_dimensions[get_column_letter(3+c)].width = 22


# Sheet6: AGC下调频预留典型日（1h，24点）
ws6 = wb.create_sheet('AGC下调频预留典型日')
hdrs_agc_dn = ['时刻（整点）', '小时序号'] + [
    f'典型日{c+1}下调频（第{typical_days[c]+1}天·{cluster_sizes[c]}天）'
    for c in range(best_k)
]
write_title(ws6, f'AGC下调频预留典型日（K={best_k}，1h步长，±{AGC_SIGMA}σ阈值，单位MW）', n_agc_cols)
write_header(ws6, 2, hdrs_agc_dn)
for i, hl in enumerate(hour_labels):
    vals = [hl, i+1] + [round(float(agc_down_typical[c][i]), 4) for c in range(best_k)]
    write_row(ws6, i+3, vals, alt=(i % 2 == 0))
ws6.column_dimensions['A'].width = 14
ws6.column_dimensions['B'].width = 10
for c in range(best_k):
    ws6.column_dimensions[get_column_letter(3+c)].width = 22


# Sheet7: 各簇包含日期编号
ws7 = wb.create_sheet('各簇包含日期编号')
max_cluster_size = max(cluster_sizes[c] for c in range(best_k))

write_title(ws7, f'各典型日（簇）包含的原始日期编号（共{n_days}天）', best_k)
write_header(ws7, 2, [
    f'典型日{c+1}（第{typical_days[c]+1}天·共{cluster_sizes[c]}天）'
    for c in range(best_k)
])

for row_i in range(max_cluster_size):
    for c in range(best_k):
        idx = cluster_indices[c]
        if row_i < len(idx):
            day_num    = idx[row_i] + 1
            is_typical = (idx[row_i] == typical_days[c])
            cell = ws7.cell(row=row_i+3, column=c+1, value=day_num)
            cell.fill      = FILL_MARK if is_typical else (FILL_ALT if row_i % 2 == 0 else FILL_WHT)
            cell.border    = bd
            cell.alignment = Alignment(horizontal='center', vertical='center')
            cell.font      = Font(name='Arial', size=9,
                                  bold=is_typical,
                                  color='CC0000' if is_typical else '000000')
        else:
            cell = ws7.cell(row=row_i+3, column=c+1, value='')
            cell.fill   = FILL_WHT
            cell.border = bd

for c in range(best_k):
    ws7.column_dimensions[get_column_letter(c+1)].width = 18


# 保存
wb.save('load_re_typical_days.xlsx')
print("[输出] load_re_typical_days.xlsx 已保存（7个工作表）")
print("全部完成！")