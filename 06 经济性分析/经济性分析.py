# -*- coding: utf-8 -*-
"""
Created on Sun Apr 19 13:38:55 2026

@author: lucky
"""

"""
储能电站经济性分析 ：纯市场电价驱动套利

"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib import font_manager
from pathlib import Path


# 1. 工具函数

def configure_windows_chinese_font():
    preferred_fonts = ["Microsoft YaHei", "SimHei", "SimSun", "KaiTi", "FangSong"]
    available_fonts = {font.name for font in font_manager.fontManager.ttflist}
    for font_name in preferred_fonts:
        if font_name in available_fonts:
            plt.rcParams["font.family"] = "sans-serif"
            plt.rcParams["font.sans-serif"] = [font_name]
            plt.rcParams["axes.unicode_minus"] = False
            return font_name

    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = preferred_fonts + ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    return "DejaVu Sans"


SELECTED_FONT = configure_windows_chinese_font()

#  统一字体尺寸常量
FS_TICK     = 15    # 刻度字体
FS_LABEL    = 16    # 轴标签字体
FS_TITLE    = 16    # 子图标题字体
FS_LEGEND   = 12    # 图例字体
FW          = 450  # 加粗

plt.rcParams.update({
    'axes.spines.top':    False,
    'axes.spines.right':  False,
    'axes.grid':          True,
    'grid.color':         '#E0E0E0',
    'grid.linewidth':     0.6,
    'axes.facecolor':     '#FAFAFA',
    'figure.facecolor':   'white',
    'axes.labelsize':     FS_LABEL,
    'axes.titlesize':     FS_TITLE,
    'xtick.labelsize':    FS_TICK,
    'ytick.labelsize':    FS_TICK,
    'legend.fontsize':    FS_LEGEND,
    'lines.linewidth':    2.0,
})


# 2. 数据读取
INPUT_FILE = '时变电价.xlsx'

df_raw     = pd.read_excel(INPUT_FILE, sheet_name='Sheet1', header=None)
prices_all = df_raw.iloc[1:, :].values.astype(float)  
n_days     = prices_all.shape[0]
dt         = 0.25   

daily_mean   = prices_all.mean(axis=1)
daily_max    = prices_all.max(axis=1)
daily_spread = daily_max - prices_all.min(axis=1)


# 3. 参数设置
EFF_C   = 0.91
EFF_D   = 0.91
SOC_MIN = 0.10
SOC_MAX = 0.90

C_E     = 1000     # 元/kWh
C_P     = 150     # 元/kW
GAMMA   = 0.05
Y_YEAR  = 12
ALPHA   = 0.02
ZETA    = 0.10
C_FIXED = 80.0   # 万元/年

RHO           = GAMMA * (1+GAMMA)**Y_YEAR / ((1+GAMMA)**Y_YEAR - 1)
C_FIXED_DAILY = C_FIXED * 1e4 / 365   # 元/天

K_C     = 0.05    # 价格弹性（元/MW²·h）
K_D     = 0.05
C_CYCLE = 100     # 退化成本（元/MWh放电量）

# 4.各典型场景划分和命名
def assign_case(i):
    s=daily_spread[i]; m=daily_mean[i]; mx=daily_max[i]
    if   s>900 and mx>=1000: return 'A'
    elif s>700 and m>350:    return 'B'
    elif s>500 and m>300:    return 'C'
    elif m<250:               return 'D'
    else:                     return 'E'

CASES = {
    'A': {'name':'Case A：高波动代表日',   'charge_th':80,  'discharge_th':450,
          'color':'#E24B4A', 'P_max_linear':2500, 'P_max_log':2500},
    'B': {'name':'Case B：高峰谷差日',     'charge_th':150, 'discharge_th':420,
          'color':'#BA7517', 'P_max_linear':2000, 'P_max_log':2000},
    'C': {'name':'Case C：中等峰谷差日',   'charge_th':200, 'discharge_th':380,
          'color':'#1D9E75', 'P_max_linear':1000, 'P_max_log':1000},
    'D': {'name':'Case D：低均价平坦日',   'charge_th':60,  'discharge_th':300,
          'color':'#378ADD', 'P_max_linear':2000, 'P_max_log':2000},
    'E': {'name':'Case E：普通平稳日',     'charge_th':120, 'discharge_th':380,
          'color':'#7F77DD', 'P_max_linear':2000, 'P_max_log':2000},
}

for cid, meta in CASES.items():
    idxs = [i for i in range(n_days) if assign_case(i)==cid]
    meta['day_indices'] = idxs
    meta['n_days']      = len(idxs)
    meta['rep_price']   = prices_all[idxs].mean(axis=0) if idxs else np.zeros(96)
    meta['all_prices']  = prices_all[idxs] if idxs else np.zeros((1,96))

print("Case分布:")
for cid,m in CASES.items():
    print(f"  {m['name']}: {m['n_days']}天，P_max={m['P_max_linear']}MW")

T_LIST  = [2, 3, 4]
TC      = ['#1F4E79', '#C55A11', '#375623']   # T=2,3,4 颜色


# 5. 仿真函数
def simulate_day(day_prices, charge_th, discharge_th, E_MWh, P_MW):
    soc=0.50; revenue=0.0; e_dis=0.0
    for p in day_prices:
        max_ch  = min(P_MW, (SOC_MAX-soc)*E_MWh/(EFF_C*dt))
        max_dis = min(P_MW, (soc-SOC_MIN)*E_MWh*EFF_D/dt)
        if p<=charge_th and max_ch>1e-6:
            pw=min(P_MW,max_ch); en=pw*dt
            soc+=en*EFF_C/E_MWh
            revenue-=en*(p+K_C*P_MW)
        elif p>=discharge_th and max_dis>1e-6:
            pw=min(P_MW,max_dis); en=pw*dt
            soc-=en/(EFF_D*E_MWh)
            revenue+=en*max(p-K_D*P_MW, 0.0)
            e_dis+=en
    return revenue, e_dis


def calc_total_cost_annual(E_MWh, P_MW, e_dis_year):
    Cinv     = E_MWh*1000*C_E + P_MW*1000*C_P
    cap_year = RHO*Cinv + ALPHA*Cinv - ZETA*Cinv/(1+GAMMA)**Y_YEAR
    degrade  = e_dis_year*C_CYCLE
    return cap_year + degrade + C_FIXED*1e4


def make_p_linear(P_max):
    return (
        [0]
        + list(range(5,   51,   5))
        + list(range(60,  201,  20))
        + list(range(250, min(P_max,2000)+1, 50))
        + (list(range(2050, P_max+1, 50)) if P_max>2000 else [])
    )


def make_p_log(P_max):
    base = [0.25,0.5,1,2,4,8,16,32,64,100,150,200,250,350,500,700,1000,1500,2000]
    if P_max > 2000:
        base += [2500]
    return [p for p in base if p <= P_max]


def make_sparse_log_ticks(P_max):
    major = [0.25, 0.5, 1, 2, 4, 8, 16, 32, 64, 100, 200, 500, 1000, 2000]
    if P_max > 2000:
        major.append(3000)
    return [p for p in major if p <= P_max]



# 6. 主仿真

print("\n运行仿真...")
sim_cache = {}

for cid, meta in CASES.items():
    n   = meta['n_days'] or 1
    cth = meta['charge_th']; dth = meta['discharge_th']
    P_max = meta['P_max_log']
    all_P = sorted(set(make_p_linear(P_max) + make_p_log(P_max)))

    for T in T_LIST:
        for P in all_P:
            if P == 0:
                sim_cache[(cid,T,P)] = (0.0, C_FIXED)
                continue
            E = P*T
            total_rev=0.0; total_edis=0.0
            for dp in meta['all_prices']:
                r,ed = simulate_day(dp,cth,dth,E,P)
                total_rev+=r; total_edis+=ed
            rev_yr  = total_rev/n*365/1e4
            cost_yr = calc_total_cost_annual(E,P,total_edis/n*365)/1e4
            sim_cache[(cid,T,P)] = (rev_yr, cost_yr)

print("仿真完成。")


# 7. 绘图

OUT_DIR = Path('.')


def get_linear_data(cid, T, P_max):
    P_list = make_p_linear(P_max)
    revs   = [sim_cache[(cid,T,P)][0]/365 for P in P_list]
    costs  = [sim_cache[(cid,T,P)][1]/365 for P in P_list]
    return P_list, revs, costs


def get_log_data(cid, T, P_max):
    P_list = make_p_log(P_max)
    ars    = [sim_cache[(cid,T,P)][0]/P  for P in P_list]
    acs    = [sim_cache[(cid,T,P)][1]/P  for P in P_list]
    return P_list, ars, acs


def _apply_tick_style(ax):
    """刻度加粗（补充 rcParams 无法覆盖的加粗）"""
    for lbl in ax.get_xticklabels() + ax.get_yticklabels():
        lbl.set_fontweight(FW)


# 图1：典型电价图 
def plot_price_curves(save_path):
    time_x = np.arange(96) * 0.25
    fig, ax = plt.subplots(figsize=(12, 4))

    colors = {cid: meta['color'] for cid,meta in CASES.items()}
    for cid, meta in CASES.items():
        ax.plot(time_x, meta['rep_price'],
                color=colors[cid], linewidth=1.8, label=meta['name'])

    ax.set_xlabel('时刻（小时）', fontsize=FS_LABEL, fontweight=FW)
    ax.set_ylabel('电价（元/MWh）', fontsize=FS_LABEL, fontweight=FW)
    ax.set_title('典型电价曲线（元/MWh）', fontsize=FS_TITLE, fontweight=FW)
    ax.set_xlim(0, 24)
    ax.set_xticks(range(0, 25, 2))
    ax.legend(loc='upper left', framealpha=0.8, fontsize=FS_LEGEND)
    _apply_tick_style(ax)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  保存: {save_path}")


#  图2：收益 & 成本总量曲线（日均万元/天）
def plot_total_curves(cid, save_path):
    meta   = CASES[cid]
    P_max  = meta['P_max_linear']
    fig, ax = plt.subplots(figsize=(9, 5.5))

    from matplotlib.lines import Line2D
    legend_elements = []
    for ti, T in enumerate(T_LIST):
        P_list, revs, costs = get_linear_data(cid, T, P_max)
        ax.plot(P_list, revs,  color=TC[ti], linewidth=2.2,
                linestyle='-',  label=f'收益 T={T}h')
        ax.plot(P_list, costs, color=TC[ti], linewidth=1.6,
                linestyle='--', label=f'成本 T={T}h')
        legend_elements.append(Line2D([0],[0],color=TC[ti],lw=2.2,ls='-',
                                      label=f'收益 T={T}h'))
        legend_elements.append(Line2D([0],[0],color=TC[ti],lw=1.6,ls='--',
                                      label=f'成本 T={T}h'))

    ax.set_xlabel('P（MW）', fontsize=FS_LABEL, fontweight=FW)
    ax.set_ylabel('万元/天',  fontsize=FS_LABEL, fontweight=FW)
    ax.set_title(f'储能电站成本及收益曲线（{meta["name"]}）',
                 fontsize=FS_TITLE, fontweight=FW)
    ax.set_xlim(0, P_max)
    ax.set_ylim(bottom=0)
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x,_: f'{int(x)}'))
    ax.axhline(C_FIXED_DAILY/1e4, color='gray', linewidth=0.8,
               linestyle=':', alpha=0.7)
    ax.legend(handles=legend_elements, ncol=2, fontsize=FS_LEGEND,
              loc='upper left', framealpha=0.85)
    _apply_tick_style(ax)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  保存: {save_path}")


#  图3：AR & AC（万元/MW/年，双对数轴）
def plot_arac_curves(cid, save_path):
    meta   = CASES[cid]
    P_max  = meta['P_max_log']
    fig, ax = plt.subplots(figsize=(9, 5.5))

    from matplotlib.lines import Line2D
    legend_elements = []
    for ti, T in enumerate(T_LIST):
        P_list, ars, acs = get_log_data(cid, T, P_max)
        ax.plot(P_list, ars, color=TC[ti], linewidth=2.2,
                linestyle='-',  label=f'收益 T={T}h')
        ax.plot(P_list, acs, color=TC[ti], linewidth=1.6,
                linestyle='--', label=f'成本 T={T}h')
        legend_elements.append(Line2D([0],[0],color=TC[ti],lw=2.2,ls='-',
                                      label=f'收益 T={T}h'))
        legend_elements.append(Line2D([0],[0],color=TC[ti],lw=1.6,ls='--',
                                      label=f'成本 T={T}h'))

    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('P（MW）',      fontsize=FS_LABEL, fontweight=FW)
    ax.set_ylabel('万元/MW/年',   fontsize=FS_LABEL, fontweight=FW)
    ax.set_title(f'{meta["name"]}',
                 fontsize=FS_TITLE, fontweight=FW)

    x_ticks = make_sparse_log_ticks(P_max)
    ax.set_xticks(x_ticks)
    ax.get_xaxis().set_major_formatter(
        ticker.FuncFormatter(lambda x,_: f'{x:.4g}'))
    ax.tick_params(axis='x', which='minor', bottom=False)

    ax.legend(handles=legend_elements, ncol=2, fontsize=FS_LEGEND,
              loc='upper right', framealpha=0.85)
    _apply_tick_style(ax)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  保存: {save_path}")

print("\n生成图片...")

plot_price_curves(OUT_DIR / '00_典型电价曲线.png')

for cid in CASES:
    short = CASES[cid]['name'].split('：')[0]
    plot_total_curves(cid, OUT_DIR / f'{cid}1_{short}_收益成本曲线.png')
    plot_arac_curves( cid, OUT_DIR / f'{cid}2_{short}_AR_AC曲线.png')

print("\n完成！共生成 11 张图片。")