# -*- coding: utf-8 -*-
"""
Created on Mon Apr  6 20:42:09 2026

@author: lucky
"""


"""
实时电能量市场 + 辅助服务市场（二次调频/AGC）联合出清系统  v4
RT_Joint_Market_MPC_v4.py

相对 v3-pct-fixed 的主要变更：

[Change-1] 输入文件重构
  - day_ahead_joint_results_typical4.xlsx : 典型日4的日前计划（火电、储能、新能源、AGC需求）
  - load_renewable_real_date.xlsx         : 包含典型日4各场景实时负荷、新能源、AGC净需求
    ├─ 新能源误差占比典型日  → 场景误差百分比
    ├─ 负荷误差占比典型日    → 场景误差百分比
    ├─ 聚类统计摘要          → 场景概率
    └─ 典型日4               → 各场景实时负荷(MW)、新能源(MW)、AGC净需求(MW) 直接使用

[Change-2] 储能实时偏移惩罚（电能量市场）
  - 从日前计划 p_da_ess[t] 读取储能日前净出力
  - 当实时净出力在 ±30% 偏移范围内时，不施加惩罚
  - 超出 ±30% 的部分（偏移量 - 0.3×|p_da_ess|）才按 DEV_PEN 惩罚
  - 实现：在目标函数中加入分段线性惩罚，通过辅助变量 d_pos, d_neg 建模

[Change-3] 储能SOC约束改为全时域回归
  - 去掉 MPC 滚动窗口，改为 96 个 15min 时段整体一次性优化
  - 末态强制回到初始 SOC：SOC[T] = SOC_INIT

[Change-4] SOC惩罚改为过程偏离惩罚
  - 不再使用窗口末态软惩罚
  - 在成本汇总中对各时段 SOC 偏离初始值施加过程惩罚

[Change-5] 输出去掉颜色和充放电模式标注
  - 所有 Excel 输出使用统一白底/灰色表头，无条件颜色填充
  - 去掉"充电/放电"模式列

[Change-6] AGC净需求按场景读取
  - 每个场景有独立的 AGC 净需求曲线（从典型日4的第17-23列读取）
  - 求解时每个场景使用其对应的 AGC_NET[s_idx, t]

[Change-7] 电能量实时电价模块
  - 基于容量利用率的分段线性定价，计算每时段实时 MCP
  - 各场景独立计算 MCP 后加权得到期望电价
  - AGC 辅助服务容量电价 / 里程电价（全天加权汇总）
  - 新增 Sheet6: 实时电价（各场景MCP、利用率、期望值、AGC电价页脚）
"""

import numpy as np
import pandas as pd
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import csr_matrix
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
import warnings
warnings.filterwarnings('ignore')


class RTJointMarketMPC:
    """实时电能量 + AGC 联合出清（全时域一次性 MILP，v4）。"""

    _FNT_HDR  = Font(name='Arial', bold=True, size=9)
    _FNT_DATA = Font(name='Arial', size=9)
    _ALIGN_C  = Alignment(horizontal='center', vertical='center')
    _ALIGN_R  = Alignment(horizontal='right',  vertical='center')
    _thin     = Side(style='thin', color='CCCCCC')
    _BORDER   = Border(left=_thin, right=_thin, top=_thin, bottom=_thin)
    _FILL_HDR = PatternFill("solid", start_color="D9D9D9")  # 统一灰色表头
    _FILL_NIL = PatternFill()                                 # 无填充（白底）

    # [Change-7] 分段线性定价锚点：(容量利用率, MCP 元/MWh)
    _PRICE_ANCHORS = [
        ( 0.00,   40),
        ( 0.25,   40),
        ( 0.33,   60),
        ( 0.38,   70),
        ( 0.40,   80),
        ( 0.50,  90),
        ( 0.65,  390),
        ( 0.70,  450),
        ( 0.76,  850),
        ( 0.80,  950),
        ( 0.88,  960),
        ( 0.90,  970),
        ( 1.00, 1000),
    ]

    def __init__(
        self,
        wind_pen: float      = 30.0,
        slack_pen: float     = 500.0,
        soc_track_pen: float = 200.0,
        dev_pen: float       = 300.0,    # [Change-2] 储能偏移惩罚系数(元/MWh)
        dev_band: float      = 0.30,     # [Change-2] 免惩罚偏移带 ±30%
        agc_cap_pct: float   = 0.015,
        T: int               = 96,
        DT: float            = 0.25,
    ):
        self.WIND_PEN      = wind_pen
        self.SLACK_PEN     = slack_pen
        self.SOC_TRACK_PEN = soc_track_pen
        self.DEV_PEN       = dev_pen
        self.DEV_BAND      = dev_band
        self.AGC_CAP_PCT   = agc_cap_pct
        self.T             = T
        self.DT            = DT
        self.SOC_TARGET    = None

        # 火电参数
        self.THERMAL_NAMES = None
        self.N_TH = None
        self.th_a = self.th_b = self.th_c = None
        self.th_pmin = self.th_pmax = None
        self.th_ramp_up = self.th_ramp_dn = None
        self.th_agc_cost = None

        # 储能参数
        self.P_ESS_MAX = self.E_CAP = self.EFF = None
        self.SOC_INIT = self.SOC_MIN = self.SOC_MAX = None
        self.C_DIS = self.C_CHA = self.C_AGC_STO = None

        # 日前计划
        self.P_DA_TH   = None   # (96, N_TH) 火电日前计划
        self.P_DA_ESS  = None   # (96,) 储能日前净出力
        self.ON_STATUS = None

        # 场景数据（各场景独立AGC）
        self.AGC_NET   = None   # (N_SC, 96) 各场景AGC净需求
        self._AGC_CAP  = None   # (96,) AGC容量上限

        self.LOAD_BASE = None
        self.RE_BASE   = None
        self.N_SC = None
        self.probs = None
        self.LOAD_SC = None   # (N_SC, 96)
        self.RE_SC   = None   # (N_SC, 96)

        self.results    = None
        self.total_cost = None
        self.time_labels = None

        self._ld_err_pct = None
        self._re_err_pct = None
        self._prices     = None   # [Change-7] 电价计算结果缓存

    # ══════════════════════════════════════════════════════════════
    #  数据加载
    # ══════════════════════════════════════════════════════════════

    def load_data(
        self,
        thermal_file:       str = 'thermal_data_file.xlsx',
        storage_file:       str = 'storage_data_file.xlsx',
        da_file:            str = 'day_ahead_joint_results_typical4.xlsx',
        load_re_real_file:  str = 'load_renewable_real_date.xlsx',
        da_data = None,
        typical_day_idx:    int = 4,   # 典型日4 → sheet名="典型日4"
    ):
        """
        加载所有输入数据。
        typical_day_idx: 1-based 典型日编号，对应 load_re_real_file 中的 sheet "典型日{N}"
        """
        self._load_thermal(thermal_file)
        self._load_storage(storage_file)
        if da_data is None:
            self._load_da(da_file)
        else:
            self._load_da_from_memory(da_data)
        self._load_real_scenarios(load_re_real_file, typical_day_idx)
        self._compute_agc_cap()
        self._build_time_labels()
        self._print_summary()

    def _expand_to_96(self, arr, axis=None):
        arr = np.asarray(arr, dtype=float)
        if axis is None:
            if arr.shape[0] <= 24:
                return np.repeat(arr, 4)
            return arr.copy()
        if arr.shape[axis] <= 24:
            return np.repeat(arr, 4, axis=axis)
        return arr.copy()

    def _load_thermal(self, path):
        th = pd.read_excel(path, sheet_name='火电机组数据')
        self.THERMAL_NAMES = th['机组名称'].tolist()
        self.N_TH          = len(self.THERMAL_NAMES)
        self.th_a          = th['煤耗系数a'].values.astype(float)
        self.th_b          = th['煤耗系数b'].values.astype(float)
        self.th_c          = th['煤耗系数c'].values.astype(float)
        self.th_pmin       = th['最小出力(MW)'].values.astype(float)
        self.th_pmax       = th['最大出力(MW)'].values.astype(float)
        self.th_ramp_up    = th['上爬坡率(MW/h)'].values.astype(float)
        self.th_ramp_dn    = th['下爬坡率(MW/h)'].values.astype(float)
        self.th_agc_cost   = th['调频成本(元/MWh)'].values.astype(float)

    def _load_storage(self, path):
        st = pd.read_excel(path, sheet_name='储能系统数据')
        self.P_ESS_MAX = float(st['额定功率(MW)'].iloc[0])
        self.E_CAP     = float(st['容量(MWh)'].iloc[0])
        self.EFF       = float(st['最大充放电效率'].iloc[0])
        self.SOC_INIT  = float(st['初始SOC'].iloc[0])
        self.SOC_MIN   = float(st['最小SOC'].iloc[0])
        self.SOC_MAX   = float(st['最大SOC'].iloc[0])
        self.SOC_TARGET = self.SOC_INIT
        self.C_DIS     = float(st['放电成本(元/MWh)'].iloc[0])
        self.C_CHA     = float(st['充电成本(元/MWh)'].iloc[0])
        self.C_AGC_STO = float(st['调频成本(元/MWh)'].iloc[0])

    def _load_da(self, path):
        """
        从日前计划文件读取：
          - 火电日前出力计划（24时段→重复为96时段）
          - 储能日前净出力计划（24时段→重复为96时段）
          - AGC调频需求曲线（用于计算容量上限参考）
        """
        N_TH = self.N_TH
        xl   = pd.ExcelFile(path)

        # ── 火电日前计划 ──────────────────────────────────────────
        df_th = pd.read_excel(xl, sheet_name='电能量_火电出力计划', header=0)
        n_rows = len(df_th)
        P_DA_raw = np.zeros((n_rows, N_TH))
        for _, row in df_th.iterrows():
            slot = int(row.iloc[0]) - 1
            if slot >= n_rows: continue
            for g, name in enumerate(self.THERMAL_NAMES):
                col = f'{name}(MW)'
                if col in df_th.columns:
                    v = row[col]
                    P_DA_raw[slot, g] = float(v) if pd.notna(v) else 0.0
        if n_rows <= 24:
            self.P_DA_TH = np.repeat(P_DA_raw, 4, axis=0)
        else:
            self.P_DA_TH = P_DA_raw

        self.ON_STATUS = (self.P_DA_TH > 0.0)

        # ── 储能日前净出力计划 ─────────────────────────────────────
        df_st = pd.read_excel(xl, sheet_name='电能量_储能调度计划', header=0)
        n_st = len(df_st)
        ess_da_raw = np.zeros(n_st)
        for _, row in df_st.iterrows():
            slot = int(row.iloc[0]) - 1
            if slot >= n_st: continue
            v = row['净出力(MW)'] if '净出力(MW)' in df_st.columns else 0.0
            ess_da_raw[slot] = float(v) if pd.notna(v) else 0.0
        if n_st <= 24:
            self.P_DA_ESS = np.repeat(ess_da_raw, 4)
        else:
            self.P_DA_ESS = ess_da_raw

        # ── AGC调频需求曲线（作为容量参考，不直接用于场景约束）─────
        df_agc = pd.read_excel(xl, sheet_name='辅助服务_调频需求曲线', header=0)
        n_agc = len(df_agc)
        agc_up  = np.zeros(n_agc)
        agc_dn  = np.zeros(n_agc)
        for _, row in df_agc.iterrows():
            slot = int(row.iloc[0]) - 1
            if slot >= n_agc: continue
            agc_up[slot] = float(row.get('上调需求(MW)', row.get('上调AGC需求(MW)', 0.0)))
            agc_dn[slot] = float(row.get('下调需求(MW)', row.get('下调AGC需求(MW)', 0.0)))
        if n_agc <= 24:
            agc_up = np.repeat(agc_up, 4)
            agc_dn = np.repeat(agc_dn, 4)
        self._agc_net_raw_da = agc_up - agc_dn  # 仅用于容量上限参考

        # ── 负荷预测基准（从新能源消纳+调频需求曲线推算）───────────
        if '负荷均值(MW)' in df_agc.columns:
            load_raw = np.zeros(n_agc)
            for _, row in df_agc.iterrows():
                slot = int(row.iloc[0]) - 1
                if slot >= n_agc: continue
                load_raw[slot] = float(row['负荷均值(MW)'])
            if n_agc <= 24:
                self.LOAD_BASE = np.repeat(load_raw, 4)
            else:
                self.LOAD_BASE = load_raw
        else:
            self.LOAD_BASE = np.ones(96) * 5000.0  # fallback

        if '新能源均值(MW)' in df_agc.columns:
            re_raw = np.zeros(n_agc)
            for _, row in df_agc.iterrows():
                slot = int(row.iloc[0]) - 1
                if slot >= n_agc: continue
                re_raw[slot] = float(row['新能源均值(MW)'])
            if n_agc <= 24:
                self.RE_BASE = np.repeat(re_raw, 4)
            else:
                self.RE_BASE = re_raw
        else:
            self.RE_BASE = np.ones(96) * 1000.0

    def _load_da_from_memory(self, da_data):
        """
        直接从日前市场内存结果读取，不再经由 Excel 中转。
        """
        p_da_th = np.asarray(da_data['p_da_th'], dtype=float)
        p_da_ess = np.asarray(da_data['p_da_ess'], dtype=float)
        agc_up = np.asarray(da_data['agc_up'], dtype=float)
        agc_dn = np.asarray(da_data['agc_dn'], dtype=float)

        if p_da_th.ndim != 2:
            raise ValueError("da_data['p_da_th'] must be a 2D array.")
        if p_da_th.shape[1] != self.N_TH:
            raise ValueError(
                f"da_data['p_da_th'] thermal unit count mismatch: "
                f"expected {self.N_TH}, got {p_da_th.shape[1]}."
            )

        self.P_DA_TH = self._expand_to_96(p_da_th, axis=0)
        self.P_DA_ESS = self._expand_to_96(p_da_ess)
        self._agc_net_raw_da = self._expand_to_96(agc_up - agc_dn)
        self.ON_STATUS = (self.P_DA_TH > 0.0)

        load_base = da_data.get('load')
        re_base = da_data.get('renew')
        if load_base is not None:
            self.LOAD_BASE = self._expand_to_96(load_base)
        else:
            self.LOAD_BASE = np.ones(self.T) * 5000.0

        if re_base is not None:
            self.RE_BASE = self._expand_to_96(re_base)
        else:
            self.RE_BASE = np.ones(self.T) * 1000.0

    def _load_real_scenarios(self, path: str, typical_day_idx: int):
        """
        从 load_renewable_real_date.xlsx 读取：
          - 聚类统计摘要 → 场景概率
          - 典型日{typical_day_idx} → 各场景实时负荷、新能源、AGC净需求（直接使用）
          - 新能源误差占比典型日、负荷误差占比典型日 → 用于输出展示

        Sheet 典型日N 列结构（96行数据，3行表头）：
          col 0: 时刻
          col 1: 时间点序号
          col 2..8: 负荷场景1..7 (MW)
          col 9..15: 新能源场景1..7 (MW)
          col 16..22: AGC净需求场景1..7 (MW)
        """
        xl = pd.ExcelFile(path)
        sheet_name = f'典型日{typical_day_idx}'

        # ── 场景概率 ───────────────────────────────────────────────
        df_stat = pd.read_excel(xl, sheet_name='聚类统计摘要', header=0, skiprows=1)
        df_re_err_tmp = pd.read_excel(xl, sheet_name='新能源误差占比典型日', header=0, skiprows=1)
        N_SC_from_err = df_re_err_tmp.shape[1] - 2  # 去掉时刻+序号列
        prob_series = pd.to_numeric(df_stat['占比(%)'], errors='coerce')
        prob_raw = prob_series.iloc[:N_SC_from_err].values.astype(float)
        N_SC = N_SC_from_err
        probs = prob_raw / prob_raw.sum()
        self.N_SC  = N_SC
        self.probs = probs

        # ── 从典型日sheet直接读取实时数据 ─────────────────────────
        df_day = pd.read_excel(xl, sheet_name=sheet_name, header=None, skiprows=3)
        df_day = df_day.iloc[:96, :]

        # 负荷场景
        self.LOAD_SC = np.zeros((N_SC, self.T))
        for s in range(N_SC):
            col_idx = 2 + s
            if col_idx < df_day.shape[1]:
                self.LOAD_SC[s, :] = df_day.iloc[:, col_idx].values.astype(float)

        # 新能源场景
        self.RE_SC = np.zeros((N_SC, self.T))
        for s in range(N_SC):
            col_idx = 9 + s
            if col_idx < df_day.shape[1]:
                vals = df_day.iloc[:, col_idx].values.astype(float)
                self.RE_SC[s, :] = np.clip(vals, 0.0, None)

        # AGC净需求（各场景独立）
        self.AGC_NET = np.zeros((N_SC, self.T))
        for s in range(N_SC):
            col_idx = 16 + s
            if col_idx < df_day.shape[1]:
                self.AGC_NET[s, :] = df_day.iloc[:, col_idx].values.astype(float)

        # ── 误差占比（用于输出Sheet）─────────────────────────────
        df_re_err = pd.read_excel(xl, sheet_name='新能源误差占比典型日', header=0, skiprows=1)
        df_ld_err = pd.read_excel(xl, sheet_name='负荷误差占比典型日',   header=0, skiprows=1)
        self._re_err_pct = df_re_err.iloc[:, 2:2+N_SC].values.astype(float)
        self._ld_err_pct = df_ld_err.iloc[:, 2:2+N_SC].values.astype(float)

        self._load_base_display = np.sum(
            [probs[s] * self.LOAD_SC[s] for s in range(N_SC)], axis=0
        )
        self._re_base_display = np.sum(
            [probs[s] * self.RE_SC[s] for s in range(N_SC)], axis=0
        )

    def _compute_agc_cap(self):
        """计算每时段 AGC 容量上限（用于约束储能 r_sup/r_dn 上界）。"""
        cap = np.minimum(
            self.AGC_CAP_PCT * np.maximum(self.LOAD_BASE, 100.0),
            self.P_ESS_MAX * 0.8
        )
        self._AGC_CAP = cap

    def _build_time_labels(self):
        self.time_labels = [f"{t//4:02d}:{(t%4)*15:02d}" for t in range(self.T)]

    def _print_summary(self):
        cap = self._AGC_CAP
        print("=" * 70)
        print("  实时电能量 + 二次调频（AGC）联合出清系统  v4（全时域 MILP）")
        print("  [变更1] 输入: DA典型日4 + 实时各场景负荷/新能源/AGC")
        print("  [变更2] 储能偏移惩罚: ±30%免惩罚带，超出部分施加惩罚")
        print("  [变更3] 储能SOC: 全时域一次性优化，末态硬约束回归初始SOC")
        print("  [变更4] SOC惩罚改为过程偏离惩罚，取消窗口末态软惩罚")
        print("  [变更5] 输出：统一白底/灰表头，无颜色区分")
        print("  [变更6] AGC净需求按场景独立读取")
        print("  [变更7] 电能量实时电价模块（MCP + AGC辅助服务电价）")
        print("=" * 70)
        print(f"  火电机组数: {self.N_TH}，场景数: {self.N_SC}，时段数: {self.T}")
        print(f"  场景概率: {[f'{p:.4f}' for p in self.probs]}")
        print(f"  在线机组(t=0): {self.ON_STATUS[0].sum()}/{self.N_TH}")
        print(f"  储能: {self.E_CAP}MWh / {self.P_ESS_MAX}MW  "
              f"SOC_init={self.SOC_INIT:.0%}  SOC_end=SOC_init")
        print(f"  AGC容量上限范围: [{cap.min():.1f}, {cap.max():.1f}] MW")
        print(f"  各场景AGC净需求范围: [{self.AGC_NET.min():.1f}, {self.AGC_NET.max():.1f}] MW")
        print(f"  储能日前净出力范围: [{self.P_DA_ESS.min():.1f}, {self.P_DA_ESS.max():.1f}] MW")
        print(f"  DEV_BAND=±{self.DEV_BAND:.0%}×|P_DA|（DA=0时全额惩罚）, DEV_PEN={self.DEV_PEN}元/MWh")
        print("  模式: 96时段一次性整体规划")
        print(f"  slack_pen={self.SLACK_PEN}  soc_track_pen={self.SOC_TRACK_PEN}")

    # ══════════════════════════════════════════════════════════════
    #  变量索引
    # ══════════════════════════════════════════════════════════════

    def _make_idx(self, N_TH, H):
        """
        变量布局（每时段连续变量块 VP_C 个，整型块 VP_I 个）：
          [tau*VP_C + 0..N_TH-1]       : p_th[g]
          [tau*VP_C + N_TH]             : p_dis
          [tau*VP_C + N_TH+1]           : p_cha
          [tau*VP_C + N_TH+2]           : p_re
          [tau*VP_C + N_TH+3]           : p_curt
          [tau*VP_C + N_TH+4..+3+N_TH] : r_up[g]
          [tau*VP_C + N_TH+4+N_TH..]   : r_dn[g]
          [tau*VP_C + N_TH+4+2N_TH]    : r_sup  (储能AGC上调)
          [tau*VP_C + N_TH+4+2N_TH+1]  : r_sdn  (储能AGC下调)
          [tau*VP_C + N_TH+4+2N_TH+2]  : s_agcp (AGC净平衡正松弛)
          [tau*VP_C + N_TH+4+2N_TH+3]  : s_agcn (AGC净平衡负松弛)
          [tau*VP_C + N_TH+4+2N_TH+4]  : d_pos  (储能偏移正超出量)
          [tau*VP_C + N_TH+4+2N_TH+5]  : d_neg  (储能偏移负超出量)
        整型块：
          [H*VP_C + tau]               : b_ch (充电=1)
        辅助标量：
          [H*(VP_C+VP_I)]              : delta_soc (SOC末态偏差正)
          [H*(VP_C+VP_I)+1]            : epsilon_soc (SOC末态偏差负)
        """
        VP_C = 3 * N_TH + 10   # 每时段连续变量数（+2 for d_pos, d_neg）
        VP_I = 1
        INT_OFFSET = H * VP_C

        def BC(tau): return tau * VP_C
        def BI(tau): return INT_OFFSET + tau

        IDX_DSOC = H * VP_C + H * VP_I
        IDX_ESOC = IDX_DSOC + 1
        N_VAR    = IDX_ESOC + 1

        def idx_pth(tau, g): return BC(tau) + g
        def idx_dis(tau):    return BC(tau) + N_TH
        def idx_cha(tau):    return BC(tau) + N_TH + 1
        def idx_re(tau):     return BC(tau) + N_TH + 2
        def idx_curt(tau):   return BC(tau) + N_TH + 3
        def idx_rup(tau, g): return BC(tau) + N_TH + 4 + g
        def idx_rdn(tau, g): return BC(tau) + N_TH + 4 + N_TH + g
        def idx_rsup(tau):   return BC(tau) + N_TH + 4 + 2 * N_TH
        def idx_rsdn(tau):   return BC(tau) + N_TH + 4 + 2 * N_TH + 1
        def idx_sagcp(tau):  return BC(tau) + N_TH + 4 + 2 * N_TH + 2
        def idx_sagcn(tau):  return BC(tau) + N_TH + 4 + 2 * N_TH + 3
        def idx_dpos(tau):   return BC(tau) + N_TH + 4 + 2 * N_TH + 4
        def idx_dneg(tau):   return BC(tau) + N_TH + 4 + 2 * N_TH + 5
        def idx_bch(tau):    return BI(tau)

        return dict(
            VP_C=VP_C, VP_I=VP_I, N_VAR=N_VAR,
            INT_OFFSET=INT_OFFSET, IDX_DSOC=IDX_DSOC, IDX_ESOC=IDX_ESOC,
            idx_pth=idx_pth, idx_dis=idx_dis, idx_cha=idx_cha,
            idx_re=idx_re, idx_curt=idx_curt,
            idx_rup=idx_rup, idx_rdn=idx_rdn,
            idx_rsup=idx_rsup, idx_rsdn=idx_rsdn,
            idx_sagcp=idx_sagcp, idx_sagcn=idx_sagcn,
            idx_dpos=idx_dpos, idx_dneg=idx_dneg,
            idx_bch=idx_bch,
        )

    # ══════════════════════════════════════════════════════════════
    #  单窗口 MILP 求解
    # ══════════════════════════════════════════════════════════════

    def _solve_window(self, t_start, soc_init_cur, s_idx, p_prev_th=None):
        T     = self.T
        N_TH  = self.N_TH
        DT    = self.DT
        EFF   = self.EFF
        E_CAP = self.E_CAP
        M     = self.P_ESS_MAX
    
        H      = T - t_start
        ts     = list(range(t_start, t_start + H))
        is_last = True
    
        load_act = self.LOAD_SC[s_idx]
        re_act   = self.RE_SC[s_idx]
        agc_net  = self.AGC_NET[s_idx]
    
        idx      = self._make_idx(N_TH, H)
        N_VAR    = idx['N_VAR']
        IDX_DSOC = idx['IDX_DSOC']
        IDX_ESOC = idx['IDX_ESOC']
        idx_pth  = idx['idx_pth'];  idx_dis  = idx['idx_dis']
        idx_cha  = idx['idx_cha'];  idx_re   = idx['idx_re']
        idx_curt = idx['idx_curt']; idx_rup  = idx['idx_rup']
        idx_rdn  = idx['idx_rdn'];  idx_rsup = idx['idx_rsup']
        idx_rsdn = idx['idx_rsdn']; idx_sagcp= idx['idx_sagcp']
        idx_sagcn= idx['idx_sagcn']; idx_bch = idx['idx_bch']
        idx_dpos = idx['idx_dpos']; idx_dneg = idx['idx_dneg']
    
        # ── 目标函数 ──────────────────────────────────────────────
        c_obj = np.zeros(N_VAR)
        for tau, t in enumerate(ts):
            # 火电出力成本 + AGC成本
            for g in range(N_TH):
                if self.ON_STATUS[t, g]:
                    mc = 2.0 * self.th_a[g] * self.P_DA_TH[t, g] + self.th_b[g]
                    c_obj[idx_pth(tau, g)] = mc * DT
                    c_obj[idx_rup(tau, g)] = self.th_agc_cost[g] * DT
                    c_obj[idx_rdn(tau, g)] = self.th_agc_cost[g] * DT
            # 储能电能量成本
            c_obj[idx_dis(tau)]   =  self.C_DIS * DT
            c_obj[idx_cha(tau)]   = -self.C_CHA * DT
            # 弃风惩罚
            c_obj[idx_curt(tau)]  =  self.WIND_PEN * DT
            # 储能AGC成本（低于火电，E_AGC约束下自然优先被调用）
            c_obj[idx_rsup(tau)]  =  self.C_AGC_STO * DT
            c_obj[idx_rsdn(tau)]  =  self.C_AGC_STO * DT
            # AGC净平衡松弛惩罚
            c_obj[idx_sagcp(tau)] =  self.SLACK_PEN * DT
            c_obj[idx_sagcn(tau)] =  self.SLACK_PEN * DT
            # 储能偏移超出30%惩罚
            c_obj[idx_dpos(tau)]  =  self.DEV_PEN * DT
            c_obj[idx_dneg(tau)]  =  self.DEV_PEN * DT
    
        c_obj[IDX_DSOC] = 0.0
        c_obj[IDX_ESOC] = 0.0
    
        # ── 变量边界 ──────────────────────────────────────────────
        lb = np.zeros(N_VAR)
        ub = np.full(N_VAR, np.inf)
        for tau, t in enumerate(ts):
            for g in range(N_TH):
                if self.ON_STATUS[t, g]:
                    lb[idx_pth(tau, g)] = float(self.th_pmin[g])
                    ub[idx_pth(tau, g)] = float(self.th_pmax[g])
                    ub[idx_rup(tau, g)] = min(
                        float(self.th_pmax[g] - self.th_pmin[g]),
                        float(self.th_ramp_up[g]) * DT
                    )
                    ub[idx_rdn(tau, g)] = min(
                        float(self.th_pmax[g] - self.th_pmin[g]),
                        float(self.th_ramp_dn[g]) * DT
                    )
                else:
                    ub[idx_pth(tau,g)] = ub[idx_rup(tau,g)] = ub[idx_rdn(tau,g)] = 0.0
    
            ub[idx_dis(tau)]  = M
            ub[idx_cha(tau)]  = M
            ub[idx_re(tau)]   = re_act[t]
            ub[idx_curt(tau)] = re_act[t]
    
            # ── [Fix-1] r_sup/r_sdn 上界：不再受 AGC_NET 符号限制 ──
            # 修改前：agc_val_t >= 0 才有 r_sup，否则锁零
            # 修改后：双向均可，由 E_AGC 约束自然决定实际取值方向
            agc_cap_t = float(self._AGC_CAP[t])
            ub[idx_rsup(tau)] = min(M, agc_cap_t)   # 不再与 agc_val_t 符号挂钩
            ub[idx_rsdn(tau)] = min(M, agc_cap_t)   # 不再与 agc_val_t 符号挂钩
    
            ub[idx_dpos(tau)] = 2.0 * M
            ub[idx_dneg(tau)] = 2.0 * M
            lb[idx_bch(tau)]  = 0.0
            ub[idx_bch(tau)]  = 1.0
    
        bounds = Bounds(lb=lb, ub=ub)
    
        # ── 整数性 ────────────────────────────────────────────────
        integrality = np.zeros(N_VAR)
        for tau in range(H):
            integrality[idx_bch(tau)] = 1
    
        # ── 约束矩阵 ──────────────────────────────────────────────
        n_eq         = 3 * H + 1
        n_ineq_ramp  = 2 * H * N_TH
        n_ineq_coup  = 2 * H * N_TH
        n_ineq_mutex = 6 * H
        n_ineq_soc   = 2 * H
        n_ineq_dev   = 2 * H
        n_total = (n_eq + n_ineq_ramp + n_ineq_coup +
                   n_ineq_mutex + n_ineq_soc + n_ineq_dev)
    
        rows_list = []; cols_list = []; data_list = []
        con_lb = np.full(n_total, -np.inf)
        con_ub = np.full(n_total,  np.inf)
    
        def add(row, col, val):
            rows_list.append(row); cols_list.append(col); data_list.append(float(val))
    
        row_ptr = 0
    
        # ── E1: 电能量功率平衡 ──────────────────────────────────
        # 只含电能量变量，r_sup/r_sdn 不参与（选择A：预留容量不实际出力）
        for tau, t in enumerate(ts):
            r = row_ptr + tau
            for g in range(N_TH):
                add(r, idx_pth(tau,g), 1.0)
            add(r, idx_dis(tau),  1.0)
            add(r, idx_cha(tau), -1.0)
            add(r, idx_re(tau),   1.0)
            con_lb[r] = con_ub[r] = float(load_act[t])
        row_ptr += H
    
        # ── E2: 弃风守恒 ────────────────────────────────────────
        for tau, t in enumerate(ts):
            r = row_ptr + tau
            add(r, idx_re(tau),   1.0)
            add(r, idx_curt(tau), 1.0)
            con_lb[r] = con_ub[r] = float(re_act[t])
        row_ptr += H
    
        # ── E3: 辅助服务功率平衡（E_AGC）±tol容差带 ────────────
        # 火电备用 + 储能备用 = AGC净需求
        # 储能AGC成本低于火电，优化器自然优先调用储能
        for tau, t in enumerate(ts):
            r = row_ptr + tau
            agc_val = float(agc_net[t])
            tol = max(0.5, abs(agc_val) * 0.02)
            for g in range(N_TH):
                add(r, idx_rup(tau,g),  1.0)
                add(r, idx_rdn(tau,g), -1.0)
            add(r, idx_rsup(tau),   1.0)
            add(r, idx_rsdn(tau),  -1.0)
            add(r, idx_sagcp(tau),  1.0)
            add(r, idx_sagcn(tau), -1.0)
            con_lb[r] = agc_val - tol
            con_ub[r] = agc_val + tol
        row_ptr += H
    
        # ── E4: SOC终态硬约束 ───────────────────────────────────
        # [Fix-3] 删除 r_sup/r_sdn 项
        # 修改前：SOC末态 = f(p_dis, p_cha, r_sup, r_sdn)
        # 修改后：SOC末态 = f(p_dis, p_cha) 仅由电能量出力决定
        r = row_ptr
        for k in range(H):
            add(r, idx_dis(k), -DT / EFF)   # 放电消耗SOC
            add(r, idx_cha(k),  DT * EFF)   # 充电补充SOC
            # idx_rsup/idx_rsdn 不再出现 ← [Fix-3]
        if is_last:
            rhs = (self.SOC_INIT - soc_init_cur) * E_CAP
            con_lb[r] = con_ub[r] = rhs
        else:
            add(r, IDX_DSOC,  1.0)
            add(r, IDX_ESOC, -1.0)
            rhs = (self.SOC_INIT - soc_init_cur) * E_CAP
            con_lb[r] = con_ub[r] = rhs
        row_ptr += 1
    
        # ── I1+I2: 爬坡约束 ────────────────────────────────────
        p_ref = (self.P_DA_TH[max(t_start-1,0), :].copy()
                 if p_prev_th is None else p_prev_th.copy())
        for tau, t in enumerate(ts):
            if tau == 0:
                prev_on = lambda g: float(p_ref[g]) > 0.0
            else:
                t_prev  = ts[tau-1]
                _po     = {g: bool(self.ON_STATUS[t_prev,g]) for g in range(N_TH)}
                prev_on = lambda g, d=_po: d[g]
            for g in range(N_TH):
                ru = float(self.th_ramp_up[g]) * DT
                rd = float(self.th_ramp_dn[g]) * DT
                r_i1 = row_ptr + tau * N_TH + g
                if self.ON_STATUS[t,g] and prev_on(g):
                    add(r_i1, idx_pth(tau,g), 1.0)
                    if tau == 0:
                        con_ub[r_i1] = float(p_ref[g]) + ru
                    else:
                        add(r_i1, idx_pth(tau-1,g), -1.0)
                        con_ub[r_i1] = ru
                else:
                    con_ub[r_i1] = float(self.th_pmax[g])
                r_i2 = row_ptr + H * N_TH + tau * N_TH + g
                if self.ON_STATUS[t,g] and prev_on(g):
                    add(r_i2, idx_pth(tau,g), -1.0)
                    if tau == 0:
                        con_ub[r_i2] = rd - float(p_ref[g])
                    else:
                        add(r_i2, idx_pth(tau-1,g), 1.0)
                        con_ub[r_i2] = rd
                else:
                    con_ub[r_i2] = float(self.th_pmax[g])
        row_ptr += 2 * H * N_TH
    
        # ── I3: p_th[g] + r_up[g] ≤ P_max[g]（火电电能量+AGC上调耦合）
        for tau, t in enumerate(ts):
            for g in range(N_TH):
                r = row_ptr + tau * N_TH + g
                if self.ON_STATUS[t,g]:
                    add(r, idx_pth(tau,g), 1.0)
                    add(r, idx_rup(tau,g), 1.0)
                    con_ub[r] = float(self.th_pmax[g])
                else:
                    con_ub[r] = 0.0
        row_ptr += H * N_TH
    
        # ── I4: p_th[g] - r_dn[g] ≥ P_min[g]（火电电能量+AGC下调耦合）
        for tau, t in enumerate(ts):
            for g in range(N_TH):
                r = row_ptr + tau * N_TH + g
                if self.ON_STATUS[t,g]:
                    add(r, idx_pth(tau,g), -1.0)
                    add(r, idx_rdn(tau,g),  1.0)
                    con_ub[r] = -float(self.th_pmin[g])
                else:
                    con_ub[r] = 0.0
        row_ptr += H * N_TH
    
        # ── I5~I10: 充放电互斥（大M法）────────────────────────
        # b_ch=1 → 充电模式；b_ch=0 → 放电模式
        # r_sup 在放电模式提供（与p_dis共享放电功率上限）
        # r_sdn 在充电模式提供（与p_cha共享充电功率上限）
        # 不修改，逻辑正确
        for tau in range(H):
            base = row_ptr + tau * 6
            # p_cha ≤ M × b_ch
            add(base+0, idx_cha(tau),  1.0)
            add(base+0, idx_bch(tau), -M)
            con_ub[base+0] = 0.0
            # p_dis ≤ M × (1-b_ch)
            add(base+1, idx_dis(tau),  1.0)
            add(base+1, idx_bch(tau),  M)
            con_ub[base+1] = M
            # r_sup ≤ M × (1-b_ch)（放电模式才能提供上调备用）
            add(base+2, idx_rsup(tau), 1.0)
            add(base+2, idx_bch(tau),  M)
            con_ub[base+2] = M
            # r_sdn ≤ M × b_ch（充电模式才能提供下调备用）
            add(base+3, idx_rsdn(tau), 1.0)
            add(base+3, idx_bch(tau), -M)
            con_ub[base+3] = 0.0
            # p_dis + r_sup ≤ M × (1-b_ch)（储能电能量+AGC上调共享放电功率上限）
            add(base+4, idx_dis(tau),  1.0)
            add(base+4, idx_rsup(tau), 1.0)
            add(base+4, idx_bch(tau),  M)
            con_ub[base+4] = M
            # p_cha + r_sdn ≤ M × b_ch（储能电能量+AGC下调共享充电功率上限）
            add(base+5, idx_cha(tau),  1.0)
            add(base+5, idx_rsdn(tau), 1.0)
            add(base+5, idx_bch(tau), -M)
            con_ub[base+5] = 0.0
        row_ptr += 6 * H
    
        # ── I11+I12: SOC上下界（累积约束）──────────────────────
        # [Fix-2] 删除 r_sup/r_sdn 的SOC影响项
        # 修改前：SOC[τ] = f(p_dis, p_cha, r_sup, r_sdn)
        # 修改后：SOC[τ] = f(p_dis, p_cha) 仅电能量出力影响SOC
        # r_sup 占用放电功率裕量但不消耗SOC（预留容量模型）
        E0 = soc_init_cur * E_CAP
        for tau in range(H):
            r11 = row_ptr + tau
            r12 = row_ptr + H + tau
            for k in range(tau + 1):
                # 放电消耗SOC（仅p_dis，不含r_sup）← [Fix-2]
                add(r11, idx_dis(k),  DT / EFF)
                # 充电补充SOC（仅p_cha，不含r_sdn）← [Fix-2]
                add(r11, idx_cha(k), -DT * EFF)
                add(r12, idx_dis(k), -DT / EFF)
                add(r12, idx_cha(k),  DT * EFF)
            # SOC不得低于 SOC_MIN
            con_ub[r11] =  E0 - self.SOC_MIN * E_CAP
            # SOC不得高于 SOC_MAX
            con_ub[r12] = -E0 + self.SOC_MAX * E_CAP
        row_ptr += 2 * H
    
        # ── I13+I14: 储能偏移量分解约束（不修改）──────────────
        for tau, t in enumerate(ts):
            p_da   = float(self.P_DA_ESS[t])
            band_t = self.DEV_BAND * abs(p_da)
            r13 = row_ptr + tau
            add(r13, idx_dpos(tau),  1.0)
            add(r13, idx_dis(tau),  -1.0)
            add(r13, idx_cha(tau),   1.0)
            con_lb[r13] = -(band_t + p_da)
            r14 = row_ptr + H + tau
            add(r14, idx_dneg(tau),  1.0)
            add(r14, idx_dis(tau),   1.0)
            add(r14, idx_cha(tau),  -1.0)
            con_lb[r14] = -(band_t - p_da)
        row_ptr += 2 * H
    
        assert row_ptr == n_total, f"row_ptr={row_ptr} != n_total={n_total}"
    
        A_sparse    = csr_matrix((data_list, (rows_list, cols_list)),
                                  shape=(n_total, N_VAR))
        constraints = LinearConstraint(A_sparse, lb=con_lb, ub=con_ub)
    
        result = milp(
            c=c_obj, constraints=constraints,
            integrality=integrality, bounds=bounds,
            options={'disp': False, 'time_limit': 60.0,
                     'mip_rel_gap': 1e-4, 'presolve': True},
        )
    
        if result.status not in [0, 1, 3]:
            x_th   = self.P_DA_TH[t_start:t_start+H, :]
            x_dis  = np.zeros(H); x_cha  = np.zeros(H)
            x_re   = np.minimum(re_act[t_start:t_start+H],
                                self.RE_BASE[t_start:t_start+H])
            x_curt = np.maximum(0.0, re_act[t_start:t_start+H] - x_re)
            x_rup  = np.zeros((H, N_TH)); x_rdn = np.zeros((H, N_TH))
            x_rsup = np.zeros(H); x_rsdn = np.zeros(H)
            b_ch   = np.zeros(H, dtype=int)
            soc_win= np.full(H+1, soc_init_cur)
            return (x_th, x_dis, x_cha, x_dis-x_cha, x_re, x_curt,
                    x_rup, x_rdn, x_rsup, x_rsdn, b_ch, soc_win,
                    result.fun or 0.0, result.status)
    
        x = result.x
        x_th = np.zeros((H, N_TH)); x_rup = np.zeros((H, N_TH))
        x_rdn = np.zeros((H, N_TH))
        x_dis = np.zeros(H); x_cha = np.zeros(H)
        x_re  = np.zeros(H); x_curt= np.zeros(H)
        x_rsup= np.zeros(H); x_rsdn= np.zeros(H)
        b_ch  = np.zeros(H, dtype=int)
        for tau in range(H):
            for g in range(N_TH):
                x_th[tau,g]  = max(0.0, x[idx_pth(tau,g)])
                x_rup[tau,g] = max(0.0, x[idx_rup(tau,g)])
                x_rdn[tau,g] = max(0.0, x[idx_rdn(tau,g)])
            x_dis[tau]  = max(0.0, x[idx_dis(tau)])
            x_cha[tau]  = max(0.0, x[idx_cha(tau)])
            x_re[tau]   = max(0.0, x[idx_re(tau)])
            x_curt[tau] = max(0.0, x[idx_curt(tau)])
            x_rsup[tau] = max(0.0, x[idx_rsup(tau)])
            x_rsdn[tau] = max(0.0, x[idx_rsdn(tau)])
            b_ch[tau]   = int(round(x[idx_bch(tau)]))
    
        # SOC轨迹：只由 p_dis/p_cha 决定，不含 r_sup/r_sdn ← [Fix-2,Fix-3]
        soc_win = np.zeros(H + 1)
        soc_win[0] = soc_init_cur
        for tau in range(H):
            soc_win[tau+1] = np.clip(
                soc_win[tau] + (-x_dis[tau]/EFF + x_cha[tau]*EFF) * DT / E_CAP,
                self.SOC_MIN, self.SOC_MAX
            )
    
        return (x_th, x_dis, x_cha, x_dis-x_cha, x_re, x_curt,
                x_rup, x_rdn, x_rsup, x_rsdn, b_ch, soc_win, result.fun, 0)

    # ══════════════════════════════════════════════════════════════
    #  单场景 MPC 滚动
    # ══════════════════════════════════════════════════════════════

    def _solve_scenario_full(self, s_idx):
        T = self.T
        N_TH = self.N_TH
        DT = self.DT
        E_CAP = self.E_CAP

        res = self._solve_window(0, self.SOC_INIT, s_idx, None)
        (x_th, x_dis, x_cha, x_net, x_re, x_curt,
         x_rup, x_rdn, x_rsup, x_rsdn, b_ch, soc, _, status) = res

        total_cost = 0.0
        for t in range(T):
            for g in range(N_TH):
                if self.ON_STATUS[t, g]:
                    mc = 2.0 * self.th_a[g] * self.P_DA_TH[t, g] + self.th_b[g]
                    total_cost += mc * x_th[t, g] * DT
                    total_cost += self.th_agc_cost[g] * (x_rup[t, g] + x_rdn[t, g]) * DT
            total_cost += self.C_DIS * x_dis[t] * DT - self.C_CHA * x_cha[t] * DT
            total_cost += self.WIND_PEN * x_curt[t] * DT
            total_cost += self.C_AGC_STO * (x_rsup[t] + x_rsdn[t]) * DT
            dev = x_net[t] - float(self.P_DA_ESS[t])
            band_t = self.DEV_BAND * abs(float(self.P_DA_ESS[t]))
            excess = max(0.0, abs(dev) - band_t)
            total_cost += self.DEV_PEN * excess * DT
            total_cost += self.SOC_TRACK_PEN * abs(soc[t + 1] - self.SOC_INIT) * E_CAP * DT

        n_infeas = 0 if status == 0 else 1
        soc_end_dev = abs(soc[T] - self.SOC_INIT)
        return (
            x_th, x_dis, x_cha, x_net, x_re, x_curt,
            x_rup, x_rdn, x_rsup, x_rsdn, b_ch, soc,
            total_cost, n_infeas, soc_end_dev,
        )

    def solve(self):
        print("\n开始联合市场全时域 MILP 整体求解 v4...")
        self.results = []
        for i in range(self.N_SC):
            print(f"  场景 {i+1}/{self.N_SC} (π={self.probs[i]:.4f})...", end='', flush=True)
            res = self._solve_scenario_full(i)
            self.results.append(res)
            soc_end = res[11][self.T]
            print(f"  成本={res[12]:,.0f}元  不可行={res[13]}  末态SOC={soc_end:.4f}(偏差{res[14]:.4f})")
        self.total_cost = sum(self.probs[i] * self.results[i][12] for i in range(self.N_SC))
        print(f"\n加权期望总成本（联合全时域 MILP v4）: {self.total_cost:,.0f} 元")

    # ══════════════════════════════════════════════════════════════
    #  [Change-7] 电能量实时电价模块
    # ══════════════════════════════════════════════════════════════

    def _compute_prices(self):
        """
        基于容量利用率的分段线性定价，计算每时段实时电价（MCP）及AGC辅助服务电价。

        计算逻辑：
          1. 在线容量 = Σ(在线火电上限) + 储能额定功率
          2. 净负荷   = 实时负荷 - 实时新能源上网 - 储能净出力（放电为正，充电为负）
          3. 容量利用率 util = 净负荷 / 在线容量
          4. MCP = 分段线性插值(util, _PRICE_ANCHORS)
          5. 各场景分别计算后按概率加权得到期望 MCP
          6. AGC容量电价 = 全天期望AGC成本（×DT）/ 全天期望总调频容量
          7. AGC里程电价 = AGC容量电价（与参考代码保持一致）
        """
        if self.results is None:
            raise RuntimeError("请先调用 solve()。")

        T     = self.T
        N_TH  = self.N_TH
        DT    = self.DT

        anchors_u = np.array([a[0] for a in self._PRICE_ANCHORS])
        anchors_p = np.array([a[1] for a in self._PRICE_ANCHORS])

        # ── 在线容量（与场景无关，由 ON_STATUS + 储能额定功率决定）─
        online_cap = np.array([
            sum(self.th_pmax[g] * float(self.ON_STATUS[t, g]) for g in range(N_TH))
            + self.P_ESS_MAX
            for t in range(T)
        ])

        # ── 各场景 MCP 与利用率 ────────────────────────────────────
        mcp_sc  = np.zeros((self.N_SC, T))
        util_sc = np.zeros((self.N_SC, T))

        for si in range(self.N_SC):
            x_dis = self.results[si][1]   # (T,) 放电出力
            x_cha = self.results[si][2]   # (T,) 充电出力
            x_re  = self.results[si][4]   # (T,) 实时新能源上网

            # 净负荷：负荷 - 新能源上网 - 储能净出力(放电为+)
            net_load = (self.LOAD_SC[si]
                        - x_re
                        - (x_dis - x_cha))

            util = np.where(online_cap > 1e-6,
                            net_load / online_cap,
                            0.0)
            mcp  = np.interp(util, anchors_u, anchors_p)

            util_sc[si] = util
            mcp_sc[si]  = mcp

        # ── 加权期望 ───────────────────────────────────────────────
        mcp_exp  = np.sum(
            [self.probs[si] * mcp_sc[si]  for si in range(self.N_SC)], axis=0
        )
        util_exp = np.sum(
            [self.probs[si] * util_sc[si] for si in range(self.N_SC)], axis=0
        )

        print(f"  ✓ 期望MCP: 均={mcp_exp.mean():.1f}  峰={mcp_exp.max():.1f}  "
              f"谷={mcp_exp.min():.1f}  峰谷差={mcp_exp.max()-mcp_exp.min():.1f} 元/MWh")
        print(f"    期望净负荷率: 均={util_exp.mean():.3f}  "
              f"峰={util_exp.max():.3f}  谷={util_exp.min():.3f}")

        # ── AGC辅助服务电价（全天加权汇总）──────────────────────────
        total_agc_cost = 0.0
        total_cap_up   = 0.0
        total_cap_dn   = 0.0

        for si in range(self.N_SC):
            x_rup  = self.results[si][6]   # (T, N_TH)
            x_rdn  = self.results[si][7]   # (T, N_TH)
            x_rsup = self.results[si][8]   # (T,)
            x_rsdn = self.results[si][9]   # (T,)

            # 场景 AGC 总成本（乘以 DT 得电量成本）
            agc_cost_si = (
                sum(
                    self.th_agc_cost[g] * (x_rup[t, g] + x_rdn[t, g])
                    for g in range(N_TH) for t in range(T)
                )
                + sum(
                    self.C_AGC_STO * (x_rsup[t] + x_rsdn[t])
                    for t in range(T)
                )
            ) * DT

            # 场景总上调 / 下调容量（MW，未乘 DT）
            cap_up_si = (
                sum(x_rup[t, g] for g in range(N_TH) for t in range(T))
                + float(x_rsup.sum())
            )
            cap_dn_si = (
                sum(x_rdn[t, g] for g in range(N_TH) for t in range(T))
                + float(x_rsdn.sum())
            )

            total_agc_cost += self.probs[si] * agc_cost_si
            total_cap_up   += self.probs[si] * cap_up_si
            total_cap_dn   += self.probs[si] * cap_dn_si

        total_cap  = total_cap_up + total_cap_dn
        cap_price  = total_agc_cost / total_cap if total_cap > 1e-6 else 0.0
        mile_price = cap_price   # 里程电价 = 容量电价（与参考代码一致）

        print(f"  AGC容量电价（定值）: {cap_price:.4f} 元/MW")
        print(f"  AGC里程电价（定值）: {mile_price:.4f} 元/MWh")

        # ── 缓存结果 ───────────────────────────────────────────────
        self._prices = {
            "mcp":          mcp_exp,        # (T,)    期望MCP
            "mcp_sc":       mcp_sc,         # (N_SC, T) 各场景MCP
            "util":         util_exp,       # (T,)    期望容量利用率
            "util_sc":      util_sc,        # (N_SC, T)
            "online_cap":   online_cap,     # (T,)    在线容量
            "cap_price":    cap_price,      # 标量    容量电价
            "mile_price":   mile_price,     # 标量    里程电价
            "agc_cost":     total_agc_cost, # 标量    期望AGC总成本(元)
            "cap_up_total": total_cap_up,   # 标量    期望上调容量(MW)
            "cap_dn_total": total_cap_dn,   # 标量    期望下调容量(MW)
        }

    # ══════════════════════════════════════════════════════════════
    #  Excel 输出（[Change-5] 去掉颜色和充放电模式标注）
    # ══════════════════════════════════════════════════════════════

    def export_excel(self, output_path='RT_Joint_Market_Clearing_v4.xlsx'):
        if self.results is None:
            raise RuntimeError("请先调用 solve()。")

        # [Change-7] 电价预计算（统一在此处调用一次，结果缓存至 self._prices）
        print("\n计算实时电价（MCP + AGC辅助服务电价）...")
        self._compute_prices()

        wb = Workbook(); wb.remove(wb.active)
        print("生成 Sheet1: 电能量-火电出清...")
        self._write_thermal_sheet(wb)
        print("生成 Sheet2: 电能量-储能出清...")
        self._write_ess_sheet(wb)
        print("生成 Sheet3: 新能源出清...")
        self._write_re_sheet(wb)
        print("生成 Sheet4: AGC辅助服务-火电...")
        self._write_agc_thermal_sheet(wb)
        print("生成 Sheet5: AGC辅助服务-储能...")
        self._write_agc_ess_sheet(wb)
        print("生成 Sheet6: 实时电价...")       # [Change-7]
        self._write_price_sheet(wb)

        wb.save(output_path)
        print(f"\n✓ 输出: {output_path}")
        print(f"联合期望加权总成本（全时域 MILP v4）: {self.total_cost:,.0f} 元")

    # ── 样式辅助 ──────────────────────────────────────────────────

    @staticmethod
    def _sw(ws, col, w):
        ws.column_dimensions[get_column_letter(col)].width = w

    def _wc(self, ws, row, col, val, bold=False, fmt=None, center=False):
        """写单元格（统一白底，无颜色）。"""
        c = ws.cell(row, col)
        c.value = val
        c.font  = Font(name='Arial', bold=bold, size=9)
        c.fill  = self._FILL_NIL
        c.alignment = self._ALIGN_C if center else self._ALIGN_R
        c.border = self._BORDER
        if fmt:
            c.number_format = fmt

    def _hdr(self, ws, row, col, label, span=1, width=10):
        """写表头（灰色背景，居中加粗）。"""
        if span > 1:
            ws.merge_cells(start_row=row, start_column=col,
                           end_row=row, end_column=col+span-1)
        c = ws.cell(row, col, label)
        c.font      = self._FNT_HDR
        c.fill      = self._FILL_HDR
        c.alignment = self._ALIGN_C
        c.border    = self._BORDER
        self._sw(ws, col, width)

    def _base_hdr(self, ws):
        ws.merge_cells(start_row=1, start_column=1, end_row=2, end_column=1)
        ws.merge_cells(start_row=1, start_column=2, end_row=2, end_column=2)
        self._hdr(ws,1,1,"时段",width=6)
        self._hdr(ws,1,2,"时间",width=7)
        ws.freeze_panes = "C3"

    def _base_row(self, ws, t, row):
        self._wc(ws, row, 1, t+1,                  bold=True, center=True)
        self._wc(ws, row, 2, self.time_labels[t],  bold=False, center=True)

    # ── Sheet 1: 火电出清 ──────────────────────────────────────────

    def _write_thermal_sheet(self, wb):
        ws = wb.create_sheet("电能量-火电出清"); self._base_hdr(ws)
        N = self.N_TH; co = 3
        for si in range(self.N_SC):
            cs = co + si * N
            self._hdr(ws, 1, cs, f"场景{si+1}(π={self.probs[si]:.3f})", span=N)
            for g, gn in enumerate(self.THERMAL_NAMES):
                self._hdr(ws, 2, cs+g, gn, width=9)
        cs_e = co + self.N_SC * N
        self._hdr(ws, 1, cs_e, "期望出力(MW)", span=N)
        for g, gn in enumerate(self.THERMAL_NAMES):
            self._hdr(ws, 2, cs_e+g, gn, width=9)
        for t in range(self.T):
            row = 3 + t; self._base_row(ws, t, row)
            for si in range(self.N_SC):
                for g in range(N):
                    self._wc(ws, row, co+si*N+g,
                             round(float(self.results[si][0][t,g]), 2), fmt='#,##0.00')
            for g in range(N):
                ev = sum(self.probs[si]*self.results[si][0][t,g] for si in range(self.N_SC))
                self._wc(ws, row, cs_e+g, round(ev, 2), bold=True, fmt='#,##0.00')

    # ── Sheet 2: 储能出清 [Change-5: 去掉模式列和颜色] ──────────────

    def _write_ess_sheet(self, wb):
        ws = wb.create_sheet("电能量-储能出清"); self._base_hdr(ws)
        cols = ['p_dis(MW)', 'p_cha(MW)', '净出力(MW)', 'SOC(%)']
        fmts = ['#,##0.00', '#,##0.00', '#,##0.00', '0.00%']
        co = 3; ncol = len(cols)
        for si in range(self.N_SC):
            cs = co + si * ncol
            self._hdr(ws, 1, cs, f"场景{si+1}", span=ncol)
            for j, cn in enumerate(cols):
                self._hdr(ws, 2, cs+j, cn, width=12)
        cs_e = co + self.N_SC * ncol
        exp_cols = ['期望p_dis', '期望p_cha', '期望净出力', '期望SOC']
        self._hdr(ws, 1, cs_e, "期望汇总", span=len(exp_cols))
        for j, cn in enumerate(exp_cols):
            self._hdr(ws, 2, cs_e+j, cn, width=12)
        for t in range(self.T):
            row = 3 + t; self._base_row(ws, t, row)
            for si in range(self.N_SC):
                cs = co + si * ncol
                dis = self.results[si][1][t]
                cha = self.results[si][2][t]
                net = self.results[si][3][t]
                sv  = self.results[si][11][t]
                vals = [dis, cha, net, sv]
                for j, (v, f) in enumerate(zip(vals, fmts)):
                    self._wc(ws, row, cs+j, round(v, 4) if j == 3 else round(v, 2), fmt=f)
            edis = sum(self.probs[si]*self.results[si][1][t] for si in range(self.N_SC))
            echa = sum(self.probs[si]*self.results[si][2][t] for si in range(self.N_SC))
            esoc = sum(self.probs[si]*self.results[si][11][t] for si in range(self.N_SC))
            exp_vals = [edis, echa, edis-echa, esoc]
            exp_fmts = ['#,##0.00', '#,##0.00', '#,##0.00', '0.00%']
            for j, (v, f) in enumerate(zip(exp_vals, exp_fmts)):
                self._wc(ws, row, cs_e+j,
                         round(v, 4) if j == 3 else round(v, 2), bold=True, fmt=f)

    # ── Sheet 3: 新能源出清 ──────────────────────────────────────────

    def _write_re_sheet(self, wb):
        ws = wb.create_sheet("新能源出清"); self._base_hdr(ws)
        co = 3
        for si in range(self.N_SC):
            cs = co + si * 3
            self._hdr(ws, 1, cs, f"场景{si+1}", span=3)
            for j, cn in enumerate(['实时RE(MW)', '弃风(MW)', '弃风率']):
                self._hdr(ws, 2, cs+j, cn, width=12)
        cs_e = co + self.N_SC * 3
        self._hdr(ws, 1, cs_e, "期望汇总", span=3)
        for j, cn in enumerate(['期望上网', '期望弃风', '弃风率']):
            self._hdr(ws, 2, cs_e+j, cn, width=13)
        for t in range(self.T):
            row = 3 + t; self._base_row(ws, t, row)
            for si in range(self.N_SC):
                cs = co + si * 3
                re_a = self.RE_SC[si][t]
                curt = self.results[si][5][t]
                cr   = curt / re_a if re_a > 1e-6 else 0.0
                for j, (v, f) in enumerate(zip(
                    [re_a, curt, cr], ['#,##0.00', '#,##0.00', '0.00%']
                )):
                    self._wc(ws, row, cs+j, round(v, 4), fmt=f)
            ea = sum(self.probs[si]*self.RE_SC[si][t] for si in range(self.N_SC))
            ec = sum(self.probs[si]*self.results[si][5][t] for si in range(self.N_SC))
            er = ec / ea if ea > 1e-6 else 0.0
            for j, (v, f) in enumerate(zip([ea, ec, er], ['#,##0.00', '#,##0.00', '0.00%'])):
                self._wc(ws, row, cs_e+j, round(v, 4), bold=True, fmt=f)

    # ── Sheet 4: AGC辅助服务-火电 ────────────────────────────────────

    def _write_agc_thermal_sheet(self, wb):
        ws = wb.create_sheet("AGC辅助服务-火电"); self._base_hdr(ws)
        N = self.N_TH; co = 3
        for si in range(self.N_SC):
            cs = co + si * 2 * N
            self._hdr(ws, 1, cs, f"场景{si+1}(π={self.probs[si]:.3f})", span=2*N)
            for g, gn in enumerate(self.THERMAL_NAMES):
                self._hdr(ws, 2, cs+2*g,   f"{gn}↑", width=10)
                self._hdr(ws, 2, cs+2*g+1, f"{gn}↓", width=10)
        cs_e = co + self.N_SC * 2 * N
        self._hdr(ws, 1, cs_e, "期望容量(MW)", span=2*N)
        for g, gn in enumerate(self.THERMAL_NAMES):
            self._hdr(ws, 2, cs_e+2*g,   f"{gn}↑", width=10)
            self._hdr(ws, 2, cs_e+2*g+1, f"{gn}↓", width=10)
        for t in range(self.T):
            row = 3 + t; self._base_row(ws, t, row)
            for si in range(self.N_SC):
                cs = co + si * 2 * N
                for g in range(N):
                    ru = self.results[si][6][t,g]
                    rd = self.results[si][7][t,g]
                    self._wc(ws, row, cs+2*g,   round(ru, 2), fmt='#,##0.00')
                    self._wc(ws, row, cs+2*g+1, round(rd, 2), fmt='#,##0.00')
            for g in range(N):
                eru = sum(self.probs[si]*self.results[si][6][t,g] for si in range(self.N_SC))
                erd = sum(self.probs[si]*self.results[si][7][t,g] for si in range(self.N_SC))
                self._wc(ws, row, cs_e+2*g,   round(eru, 2), bold=True, fmt='#,##0.00')
                self._wc(ws, row, cs_e+2*g+1, round(erd, 2), bold=True, fmt='#,##0.00')

    # ── Sheet 5: AGC辅助服务-储能 [Change-4, Change-5] ──────────────

    def _write_agc_ess_sheet(self, wb):
        ws = wb.create_sheet("AGC辅助服务-储能"); self._base_hdr(ws)
        co = 3
        cols = ['r_sup(MW)', 'r_sdn(MW)', '储能净出力(MW)', 'AGC净贡献(MW)']
        for si in range(self.N_SC):
            cs = co + si * 4
            self._hdr(ws, 1, cs, f"场景{si+1}", span=4)
            for j, cn in enumerate(cols):
                self._hdr(ws, 2, cs+j, cn, width=14)
        cs_e = co + self.N_SC * 4
        exp_cols = ['期望r_sup', '期望r_sdn', '期望储能净出力', '期望AGC净贡献']
        self._hdr(ws, 1, cs_e, "期望汇总", span=len(exp_cols))
        for j, cn in enumerate(exp_cols):
            self._hdr(ws, 2, cs_e+j, cn, width=14)
        for t in range(self.T):
            row = 3 + t; self._base_row(ws, t, row)
            for si in range(self.N_SC):
                cs = co + si * 4
                rsup = self.results[si][8][t]
                rsdn = self.results[si][9][t]
                ess_net = rsup - rsdn
                th_up = self.results[si][6][t].sum()
                th_dn = self.results[si][7][t].sum()
                agc_contrib = th_up - th_dn + rsup - rsdn
                for j, (v, f) in enumerate(zip(
                    [rsup, rsdn, ess_net, agc_contrib],
                    ['#,##0.00', '#,##0.00', '#,##0.00', '#,##0.00']
                )):
                    self._wc(ws, row, cs+j, round(v, 2), fmt=f)
            ers  = sum(self.probs[si]*self.results[si][8][t] for si in range(self.N_SC))
            erd  = sum(self.probs[si]*self.results[si][9][t] for si in range(self.N_SC))
            eth_up = sum(self.probs[si]*self.results[si][6][t].sum() for si in range(self.N_SC))
            eth_dn = sum(self.probs[si]*self.results[si][7][t].sum() for si in range(self.N_SC))
            e_contrib = eth_up - eth_dn + ers - erd
            for j, (v, f) in enumerate(zip(
                [ers, erd, ers-erd, e_contrib],
                ['#,##0.00', '#,##0.00', '#,##0.00', '#,##0.00']
            )):
                self._wc(ws, row, cs_e+j, round(v, 2), bold=True, fmt=f)

    # ── Sheet 6: 实时电价 [Change-7] ─────────────────────────────────

    def _write_price_sheet(self, wb):
        """
        实时电价 Sheet 结构：
          - 各场景 MCP（元/MWh）、容量利用率（小数）
          - 期望 MCP、期望利用率、在线容量（MW）
          - 页脚：AGC辅助服务电价汇总（5项指标）
        """
        if self._prices is None:
            self._compute_prices()

        ws = wb.create_sheet("实时电价")
        self._base_hdr(ws)

        prices     = self._prices
        mcp_exp    = prices["mcp"]
        util_exp   = prices["util"]
        mcp_sc     = prices["mcp_sc"]
        util_sc    = prices["util_sc"]
        online_cap = prices["online_cap"]
        co = 3

        # ── 表头：各场景（MCP + 利用率 各一列）────────────────────
        for si in range(self.N_SC):
            cs = co + si * 2
            self._hdr(ws, 1, cs, f"场景{si+1}(π={self.probs[si]:.3f})", span=2)
            self._hdr(ws, 2, cs,     "MCP(元/MWh)", width=13)
            self._hdr(ws, 2, cs + 1, "容量利用率",   width=11)

        # ── 表头：期望汇总（MCP + 利用率 + 在线容量 共三列）────────
        cs_e = co + self.N_SC * 2
        self._hdr(ws, 1, cs_e, "期望汇总", span=3)
        self._hdr(ws, 2, cs_e,     "期望MCP(元/MWh)", width=15)
        self._hdr(ws, 2, cs_e + 1, "期望容量利用率",   width=13)
        self._hdr(ws, 2, cs_e + 2, "在线容量(MW)",     width=13)

        # ── 数据行（96行）──────────────────────────────────────────
        for t in range(self.T):
            row = 3 + t
            self._base_row(ws, t, row)

            for si in range(self.N_SC):
                cs = co + si * 2
                self._wc(ws, row, cs,     round(float(mcp_sc[si, t]),  2), fmt='#,##0.00')
                self._wc(ws, row, cs + 1, round(float(util_sc[si, t]), 4), fmt='0.0000')

            self._wc(ws, row, cs_e,     round(float(mcp_exp[t]),    2),
                     bold=True, fmt='#,##0.00')
            self._wc(ws, row, cs_e + 1, round(float(util_exp[t]),   4),
                     bold=True, fmt='0.0000')
            self._wc(ws, row, cs_e + 2, round(float(online_cap[t]), 1),
                     bold=True, fmt='#,##0.0')

        # ── 页脚：AGC 辅助服务电价汇总 ──────────────────────────────
        footer_row = 3 + self.T + 1

        # 左侧标签单元格
        ws.merge_cells(start_row=footer_row, start_column=1,
                       end_row=footer_row, end_column=2)
        ws.cell(footer_row, 1, "AGC电价汇总").font      = self._FNT_HDR
        ws.cell(footer_row, 1).fill                      = self._FILL_HDR
        ws.cell(footer_row, 1).alignment                 = self._ALIGN_C
        ws.cell(footer_row, 1).border                    = self._BORDER

        # 5项指标：标签列 + 数值列（每项占2列）
        footer_items = [
            ("期望AGC总成本(元)",    prices["agc_cost"],     '#,##0.00'),
            ("期望上调容量(MW)",     prices["cap_up_total"], '#,##0.00'),
            ("期望下调容量(MW)",     prices["cap_dn_total"], '#,##0.00'),
            ("AGC容量电价(元/MW)",   prices["cap_price"],    '#,##0.0000'),
            ("AGC里程电价(元/MWh)",  prices["mile_price"],   '#,##0.0000'),
        ]
        for j, (label, val, fmt) in enumerate(footer_items):
            col_l = co + j * 2          # 标签列
            col_v = col_l + 1           # 数值列
            self._hdr(ws, footer_row, col_l, label, width=18)
            self._wc(ws, footer_row, col_v, round(float(val), 6),
                     bold=True, fmt=fmt)

    # ── Sheet 7: 系统成本汇总 ────────────────────────────────────────

    def _write_summary_sheet(self, wb):
        ws = wb.create_sheet("系统成本汇总"); self._base_hdr(ws)
        hdrs = ['期望负荷(MW)', '期望RE(MW)', '期望弃风(MW)',
                '电能量成本(元)', 'AGC成本(元)', '偏移惩罚(元)', '合计成本(元)',
                '期望AGC需求(MW)', '期望净贡献(MW)', '满足率',
                '期望SOC(%)', '末态SOC', '目标SOC']
        ws.merge_cells(start_row=1, start_column=3, end_row=1, end_column=2+len(hdrs))
        self._hdr(ws, 1, 3, "系统运行成本汇总 (v4 MILP)", span=len(hdrs))
        for j, h in enumerate(hdrs):
            self._hdr(ws, 2, 3+j, h, width=14)
        DT = self.DT; N_TH = self.N_TH
        for t in range(self.T):
            row = 3 + t; self._base_row(ws, t, row)
            eload = sum(self.probs[si]*self.LOAD_SC[si][t] for si in range(self.N_SC))
            ere   = sum(self.probs[si]*self.RE_SC[si][t]   for si in range(self.N_SC))
            ecurt = sum(self.probs[si]*self.results[si][5][t] for si in range(self.N_SC))
            e_em  = 0.0
            e_agc = 0.0
            e_dev = 0.0
            for si in range(self.N_SC):
                c_em = 0.0
                for g in range(N_TH):
                    if self.ON_STATUS[t, g]:
                        mc = 2.0*self.th_a[g]*self.P_DA_TH[t,g]+self.th_b[g]
                        c_em += mc * self.results[si][0][t,g] * DT
                c_em += self.C_DIS*self.results[si][1][t]*DT
                c_em -= self.C_CHA*self.results[si][2][t]*DT
                c_em += self.WIND_PEN*self.results[si][5][t]*DT
                e_em += self.probs[si] * c_em
                c_agc = 0.0
                for g in range(N_TH):
                    if self.ON_STATUS[t, g]:
                        c_agc += self.th_agc_cost[g]*(
                            self.results[si][6][t,g]+self.results[si][7][t,g])*DT
                c_agc += self.C_AGC_STO*(self.results[si][8][t]+self.results[si][9][t])*DT
                e_agc += self.probs[si] * c_agc
                p_da = float(self.P_DA_ESS[t])
                band_t = self.DEV_BAND * abs(p_da)
                dev = self.results[si][3][t] - p_da
                excess = max(0.0, abs(dev) - band_t)
                e_dev += self.probs[si] * self.DEV_PEN * excess * DT
            agc_net_exp = sum(
                self.probs[si]*float(self.AGC_NET[si,t]) for si in range(self.N_SC)
            )
            e_contrib = sum(self.probs[si]*(
                self.results[si][6][t].sum()-self.results[si][7][t].sum()
                +self.results[si][8][t]-self.results[si][9][t]
            ) for si in range(self.N_SC))
            rate = e_contrib / agc_net_exp if abs(agc_net_exp) > 0.1 else 1.0
            esoc = sum(self.probs[si]*self.results[si][11][t] for si in range(self.N_SC))
            esoc_end = sum(
                self.probs[si]*self.results[si][11][self.T] for si in range(self.N_SC)
            )
            vals = [eload, ere, ecurt, e_em, e_agc, e_dev, e_em+e_agc+e_dev,
                    agc_net_exp, e_contrib, rate,
                    esoc,
                    esoc_end if t == self.T-1 else '',
                    self.SOC_INIT]
            fmts = ['#,##0.0','#,##0.0','#,##0.0',
                    '#,##0','#,##0','#,##0','#,##0',
                    '#,##0.0','#,##0.0','0.0%',
                    '0.00%','0.00%','0.00%']
            for j, (v, f) in enumerate(zip(vals, fmts)):
                if v == '':
                    self._wc(ws, row, 3+j, '', fmt=None); continue
                self._wc(ws, row, 3+j,
                         round(float(v), 4) if j >= 9 else round(float(v), 2),
                         fmt=f)
        # 合计行
        rr = 3 + self.T
        ws.merge_cells(start_row=rr, start_column=1, end_row=rr, end_column=2)
        ws.cell(rr, 1, "全天合计").font  = self._FNT_HDR
        ws.cell(rr, 1).fill             = self._FILL_HDR
        ws.cell(rr, 1).alignment        = self._ALIGN_C
        self._wc(ws, rr, 3+6, round(self.total_cost, 0), bold=True, fmt='#,##0')
        esoc_end = sum(
            self.probs[si]*self.results[si][11][self.T] for si in range(self.N_SC)
        )
        dev = abs(esoc_end - self.SOC_INIT)
        self._wc(ws, rr, 3+11, round(esoc_end, 4), bold=True, fmt='0.00%')
        self._wc(ws, rr, 3+12, round(dev, 4),       bold=True, fmt='0.00%')

    # ── Sheet 8: 场景数据明细 ──────────────────────────────────────

    def _write_scenario_detail_sheet(self, wb):
        ws = wb.create_sheet("场景数据明细"); self._base_hdr(ws)
        self._hdr(ws, 1, 3, "负荷期望(MW)", width=13)
        self._hdr(ws, 1, 4, "RE期望(MW)",   width=13)
        ws.merge_cells(start_row=1, start_column=3, end_row=2, end_column=3)
        ws.merge_cells(start_row=1, start_column=4, end_row=2, end_column=4)
        co = 5
        for si in range(self.N_SC):
            cs = co + si * 4
            self._hdr(ws, 1, cs, f"场景{si+1} (π={self.probs[si]:.4f})", span=4)
            for j, cn in enumerate(
                ['实时负荷(MW)', '实时RE(MW)', 'AGC净需求(MW)', '负荷误差占比(%)']
            ):
                self._hdr(ws, 2, cs+j, cn, width=14)
        for t in range(self.T):
            row = 3 + t; self._base_row(ws, t, row)
            eload = sum(self.probs[si]*self.LOAD_SC[si][t] for si in range(self.N_SC))
            ere   = sum(self.probs[si]*self.RE_SC[si][t]   for si in range(self.N_SC))
            self._wc(ws, row, 3, round(eload, 2), fmt='#,##0.00')
            self._wc(ws, row, 4, round(ere,   2), fmt='#,##0.00')
            for si in range(self.N_SC):
                cs = co + si * 4
                ld  = self.LOAD_SC[si][t]
                re_ = self.RE_SC[si][t]
                agc = float(self.AGC_NET[si, t])
                ld_pct = self._ld_err_pct[t, si] if self._ld_err_pct is not None else 0.0
                for j, (v, f) in enumerate(zip(
                    [ld, re_, agc, ld_pct],
                    ['#,##0.00', '#,##0.00', '#,##0.00', '#,##0.0000']
                )):
                    self._wc(ws, row, cs+j, round(v, 4), fmt=f)


# ══════════════════════════════════════════════════════════════════════════════
#  入口
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    market = RTJointMarketMPC(
        wind_pen      = 200.0,
        slack_pen     = 50.0,
        soc_track_pen = 10.0,
        dev_pen       = 55.0,    # 储能偏移超带惩罚 元/MWh
        dev_band      = 0.30,     # ±30% 免惩罚带
        agc_cap_pct   = 0.05,
    )
    market.load_data(
        thermal_file      = 'thermal_data_file.xlsx',
        storage_file      = 'storage_data_file.xlsx',
        da_file           = 'day_ahead_joint_results_typical2.xlsx',
        load_re_real_file = 'load_renewable_real_date.xlsx',
        typical_day_idx   = 2,   # 使用 "典型日4" sheet
    )
    market.solve()
    market.export_excel('RT_Joint_Market_Clearing_v2.xlsx')
