# -*- coding: utf-8 -*-
"""
Created on Wed May  6 21:32:53 2026

@author: lucky
"""
"""
实时电能量市场 + 辅助服务市场联合出清系统
RT_Joint_Market_MPC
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
    """实时电能量 + AGC 联合出清（全时域一次性 MILP）"""

    _FNT_HDR  = Font(name='Arial', bold=True, size=9)
    _FNT_DATA = Font(name='Arial', size=9)
    _ALIGN_C  = Alignment(horizontal='center', vertical='center')
    _ALIGN_R  = Alignment(horizontal='right',  vertical='center')
    _thin     = Side(style='thin', color='CCCCCC')
    _BORDER   = Border(left=_thin, right=_thin, top=_thin, bottom=_thin)
    _FILL_HDR = PatternFill("solid", start_color="D9D9D9")
    _FILL_NIL = PatternFill()

    _PRICE_ANCHORS = [
        ( 0.00,   40),
        ( 0.25,   40),
        ( 0.33,   40),
        ( 0.38,   50),
        ( 0.45,   60),
        ( 0.48,   70),
        ( 0.50,  90),
        ( 0.65,  390),
        ( 0.68,  450),
        ( 0.70,  750),
        ( 0.76,  850),
        ( 0.80,  950),
        ( 0.88,  960),
        ( 0.90,  970),
        ( 1.00, 1000),
    ]

    # 折旧参数
    _DEG_DOD       = 0.9         # 参考放电深度
    _DEG_N_REF     = 6000        # 参考循环寿命（次）
    _DEG_BETA      = 1.2         # Wöhler 指数（雨流计数用）
    _DEG_ALPHA_AGC = 1.0         # 辅助服务激活系数（全部激活=1.0）
    _DEG_CAL_ANNUAL = 0.04       # 日历老化：每年损耗寿命比例（LFP典型值4%/年）

    def __init__(
        self,
        wind_pen: float      = 30.0,
        slack_pen: float     = 500.0,
        soc_track_pen: float = 200.0,
        dev_pen: float       = 300.0,
        dev_band: float      = 0.30,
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
        self.P_DA_TH   = None
        self.P_DA_ESS  = None
        self.ON_STATUS = None

        # 场景数据
        self.AGC_NET   = None
        self._AGC_CAP  = None

        self.LOAD_BASE = None
        self.RE_BASE   = None
        self.N_SC = None
        self.probs = None
        self.LOAD_SC = None
        self.RE_SC   = None

        self.results    = None
        self.total_cost = None
        self.time_labels = None

        self._ld_err_pct = None
        self._re_err_pct = None
        self._prices     = None

        #雨流计算结果缓存
        self._deg_results = None

    
    #  1.数据加载
   

    def load_data(
        self,
        thermal_file:       str = 'thermal_data_file.xlsx',
        storage_file:       str = 'storage_data_file.xlsx',
        da_file:            str = 'day_ahead_joint_results_typical4.xlsx',
        load_re_real_file:  str = 'load_renewable_real_date.xlsx',
        da_data = None,
        typical_day_idx:    int = 4,
    ):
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

    @staticmethod
    def _parse_slot(val):
        try:
            return int(float(str(val))) - 1
        except (ValueError, TypeError):
            return None

    def _load_da(self, path):
        N_TH = self.N_TH
        xl   = pd.ExcelFile(path)

        # 火电日前出力计划
        df_th    = pd.read_excel(xl, sheet_name='电能量_火电出力计划', header=0)
        n_rows   = len(df_th)
        P_DA_raw = np.zeros((n_rows, N_TH))
        for _, row in df_th.iterrows():
            slot = self._parse_slot(row.iloc[0])
            if slot is None or slot < 0 or slot >= n_rows:
                continue                          # 跳过合计行、标题行、越界行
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

        #  储能日前净出力计划 
        df_st      = pd.read_excel(xl, sheet_name='电能量_储能调度计划', header=0)
        n_st       = len(df_st)
        ess_da_raw = np.zeros(n_st)
        for _, row in df_st.iterrows():
            slot = self._parse_slot(row.iloc[0])
            if slot is None or slot < 0 or slot >= n_st:
                continue                          # 跳过"全日合计"等非数据行
            v = row['净出力(MW)'] if '净出力(MW)' in df_st.columns else 0.0
            ess_da_raw[slot] = float(v) if pd.notna(v) else 0.0
        if n_st <= 24:
            self.P_DA_ESS = np.repeat(ess_da_raw, 4)
        else:
            self.P_DA_ESS = ess_da_raw

        #  AGC调频需求曲线 
        df_agc  = pd.read_excel(xl, sheet_name='辅助服务_调频需求曲线', header=0)
        n_agc   = len(df_agc)
        agc_up  = np.zeros(n_agc)
        agc_dn  = np.zeros(n_agc)
        for _, row in df_agc.iterrows():
            slot = self._parse_slot(row.iloc[0])
            if slot is None or slot < 0 or slot >= n_agc:
                continue
            agc_up[slot] = float(row.get('上调需求(MW)', row.get('上调AGC需求(MW)', 0.0)))
            agc_dn[slot] = float(row.get('下调需求(MW)', row.get('下调AGC需求(MW)', 0.0)))
        if n_agc <= 24:
            agc_up = np.repeat(agc_up, 4)
            agc_dn = np.repeat(agc_dn, 4)
        self._agc_net_raw_da = agc_up - agc_dn

        if '负荷均值(MW)' in df_agc.columns:
            load_raw = np.zeros(n_agc)
            for _, row in df_agc.iterrows():
                slot = self._parse_slot(row.iloc[0])
                if slot is None or slot < 0 or slot >= n_agc:
                    continue
                load_raw[slot] = float(row['负荷均值(MW)'])
            if n_agc <= 24:
                self.LOAD_BASE = np.repeat(load_raw, 4)
            else:
                self.LOAD_BASE = load_raw
        else:
            self.LOAD_BASE = np.ones(96) * 5000.0

        if '新能源均值(MW)' in df_agc.columns:
            re_raw = np.zeros(n_agc)
            for _, row in df_agc.iterrows():
                slot = self._parse_slot(row.iloc[0])
                if slot is None or slot < 0 or slot >= n_agc:
                    continue
                re_raw[slot] = float(row['新能源均值(MW)'])
            if n_agc <= 24:
                self.RE_BASE = np.repeat(re_raw, 4)
            else:
                self.RE_BASE = re_raw
        else:
            self.RE_BASE = np.ones(96) * 1000.0

    def _load_da_from_memory(self, da_data):
        p_da_th  = np.asarray(da_data['p_da_th'],  dtype=float)
        p_da_ess = np.asarray(da_data['p_da_ess'], dtype=float)
        agc_up   = np.asarray(da_data['agc_up'],   dtype=float)
        agc_dn   = np.asarray(da_data['agc_dn'],   dtype=float)

        if p_da_th.ndim != 2:
            raise ValueError("da_data['p_da_th'] must be a 2D array.")
        if p_da_th.shape[1] != self.N_TH:
            raise ValueError(
                f"da_data['p_da_th'] thermal unit count mismatch: "
                f"expected {self.N_TH}, got {p_da_th.shape[1]}."
            )

        self.P_DA_TH  = self._expand_to_96(p_da_th, axis=0)
        self.P_DA_ESS = self._expand_to_96(p_da_ess)
        self._agc_net_raw_da = self._expand_to_96(agc_up - agc_dn)
        self.ON_STATUS = (self.P_DA_TH > 0.0)

        load_base = da_data.get('load')
        re_base   = da_data.get('renew')
        self.LOAD_BASE = (self._expand_to_96(load_base)
                          if load_base is not None else np.ones(self.T) * 5000.0)
        self.RE_BASE   = (self._expand_to_96(re_base)
                          if re_base   is not None else np.ones(self.T) * 1000.0)

    def _load_real_scenarios(self, path: str, typical_day_idx: int):
        xl = pd.ExcelFile(path)
        sheet_name = f'典型日{typical_day_idx}'

        df_stat      = pd.read_excel(xl, sheet_name='聚类统计摘要',      header=0, skiprows=1)
        df_re_err_tmp= pd.read_excel(xl, sheet_name='新能源误差占比典型日', header=0, skiprows=1)
        N_SC_from_err = df_re_err_tmp.shape[1] - 2
        prob_series  = pd.to_numeric(df_stat['占比(%)'], errors='coerce')
        prob_raw     = prob_series.iloc[:N_SC_from_err].values.astype(float)
        N_SC  = N_SC_from_err
        probs = prob_raw / prob_raw.sum()
        self.N_SC  = N_SC
        self.probs = probs

        df_day = pd.read_excel(xl, sheet_name=sheet_name, header=None, skiprows=3)
        df_day = df_day.iloc[:96, :]

        self.LOAD_SC = np.zeros((N_SC, self.T))
        for s in range(N_SC):
            col_idx = 2 + s
            if col_idx < df_day.shape[1]:
                self.LOAD_SC[s, :] = df_day.iloc[:, col_idx].values.astype(float)

        self.RE_SC = np.zeros((N_SC, self.T))
        for s in range(N_SC):
            col_idx = 9 + s
            if col_idx < df_day.shape[1]:
                vals = df_day.iloc[:, col_idx].values.astype(float)
                self.RE_SC[s, :] = np.clip(vals, 0.0, None)

        self.AGC_NET = np.zeros((N_SC, self.T))
        for s in range(N_SC):
            col_idx = 16 + s
            if col_idx < df_day.shape[1]:
                self.AGC_NET[s, :] = df_day.iloc[:, col_idx].values.astype(float)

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
        print("  实时电能量 + 二次调频（AGC）联合出清系统 ")
        print("=" * 70)
        print(f"  火电机组数: {self.N_TH}，场景数: {self.N_SC}，时段数: {self.T}")
        print(f"  场景概率: {[f'{p:.4f}' for p in self.probs]}")
        print(f"  在线机组(t=0): {self.ON_STATUS[0].sum()}/{self.N_TH}")
        print(f"  储能: {self.E_CAP}MWh / {self.P_ESS_MAX}MW  "
              f"SOC_init={self.SOC_INIT:.0%}  SOC_end=SOC_init")
        print(f"  AGC容量上限范围: [{cap.min():.1f}, {cap.max():.1f}] MW")
        print(f"  各场景AGC净需求范围: [{self.AGC_NET.min():.1f}, {self.AGC_NET.max():.1f}] MW")
        print(f"  储能日前净出力范围: [{self.P_DA_ESS.min():.1f}, {self.P_DA_ESS.max():.1f}] MW")


    #  2.继承日前部分决策变量
    def _make_idx(self, N_TH, H):
        VP_C = 3 * N_TH + 10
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

    #  3.单场景 MILP 求解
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

        # （1）目标函数
        c_obj = np.zeros(N_VAR)
        for tau, t in enumerate(ts):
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

            # 储能AGC成本（不含折旧，折旧仅在雨流后处理中核算）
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

        # （2）约束条件 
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

            agc_cap_t = float(self._AGC_CAP[t])
            ub[idx_rsup(tau)] = min(M, agc_cap_t)
            ub[idx_rsdn(tau)] = min(M, agc_cap_t)

            ub[idx_dpos(tau)] = 2.0 * M
            ub[idx_dneg(tau)] = 2.0 * M
            lb[idx_bch(tau)]  = 0.0
            ub[idx_bch(tau)]  = 1.0

        bounds = Bounds(lb=lb, ub=ub)

        
        integrality = np.zeros(N_VAR)
        for tau in range(H):
            integrality[idx_bch(tau)] = 1

       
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

        #【1】 电能量功率平衡
        for tau, t in enumerate(ts):
            r = row_ptr + tau
            for g in range(N_TH):
                add(r, idx_pth(tau,g), 1.0)
            add(r, idx_dis(tau),  1.0)
            add(r, idx_cha(tau), -1.0)
            add(r, idx_re(tau),   1.0)
            con_lb[r] = con_ub[r] = float(load_act[t])
        row_ptr += H

        # 【2】 弃风守恒
        for tau, t in enumerate(ts):
            r = row_ptr + tau
            add(r, idx_re(tau),   1.0)
            add(r, idx_curt(tau), 1.0)
            con_lb[r] = con_ub[r] = float(re_act[t])
        row_ptr += H

        # 【3】 辅助服务功率平衡（E_AGC）±tol容差带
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

        # 【4】 SOC终态硬约束
        r = row_ptr
        for k in range(H):
            add(r, idx_dis(k), -DT / EFF)
            add(r, idx_cha(k),  DT * EFF)
        if is_last:
            rhs = (self.SOC_INIT - soc_init_cur) * E_CAP
            con_lb[r] = con_ub[r] = rhs
        else:
            add(r, IDX_DSOC,  1.0)
            add(r, IDX_ESOC, -1.0)
            rhs = (self.SOC_INIT - soc_init_cur) * E_CAP
            con_lb[r] = con_ub[r] = rhs
        row_ptr += 1

        # 【5】 爬坡约束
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

        # 【6】储能市场联合功率约束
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

        # 【7】储能充放电互斥
        for tau in range(H):
            base = row_ptr + tau * 6
            add(base+0, idx_cha(tau),  1.0)
            add(base+0, idx_bch(tau), -M)
            con_ub[base+0] = 0.0
            add(base+1, idx_dis(tau),  1.0)
            add(base+1, idx_bch(tau),  M)
            con_ub[base+1] = M
            add(base+2, idx_rsup(tau), 1.0)
            add(base+2, idx_bch(tau),  M)
            con_ub[base+2] = M
            add(base+3, idx_rsdn(tau), 1.0)
            add(base+3, idx_bch(tau), -M)
            con_ub[base+3] = 0.0
            add(base+4, idx_dis(tau),  1.0)
            add(base+4, idx_rsup(tau), 1.0)
            add(base+4, idx_bch(tau),  M)
            con_ub[base+4] = M
            add(base+5, idx_cha(tau),  1.0)
            add(base+5, idx_rsdn(tau), 1.0)
            add(base+5, idx_bch(tau), -M)
            con_ub[base+5] = 0.0
        row_ptr += 6 * H

        # 【7】 储能SOC上下界
        E0 = soc_init_cur * E_CAP
        for tau in range(H):
            r11 = row_ptr + tau
            r12 = row_ptr + H + tau
            for k in range(tau + 1):
                add(r11, idx_dis(k),  DT / EFF)
                add(r11, idx_cha(k), -DT * EFF)
                add(r12, idx_dis(k), -DT / EFF)
                add(r12, idx_cha(k),  DT * EFF)
            con_ub[r11] =  E0 - self.SOC_MIN * E_CAP
            con_ub[r12] = -E0 + self.SOC_MAX * E_CAP
        row_ptr += 2 * H

        # 【7】储能偏移量分解约束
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

        soc_win = np.zeros(H + 1)
        soc_win[0] = soc_init_cur
        for tau in range(H):
            soc_win[tau+1] = np.clip(
                soc_win[tau] + (-x_dis[tau]/EFF + x_cha[tau]*EFF) * DT / E_CAP,
                self.SOC_MIN, self.SOC_MAX
            )

        return (x_th, x_dis, x_cha, x_dis-x_cha, x_re, x_curt,
                x_rup, x_rdn, x_rsup, x_rsdn, b_ch, soc_win, result.fun, 0)

    def _solve_scenario_full(self, s_idx):
        T     = self.T
        N_TH  = self.N_TH
        DT    = self.DT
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

            # 储能电能量成本
            total_cost += self.C_DIS * x_dis[t] * DT
            total_cost -= self.C_CHA * x_cha[t] * DT

            total_cost += self.WIND_PEN * x_curt[t] * DT

            # 储能AGC成本
            total_cost += self.C_AGC_STO * (x_rsup[t] + x_rsdn[t]) * DT

            # 偏移惩罚
            dev    = x_net[t] - float(self.P_DA_ESS[t])
            band_t = self.DEV_BAND * abs(float(self.P_DA_ESS[t]))
            excess = max(0.0, abs(dev) - band_t)
            total_cost += self.DEV_PEN * excess * DT

            # SOC过程偏离惩罚
            total_cost += self.SOC_TRACK_PEN * abs(soc[t + 1] - self.SOC_INIT) * E_CAP * DT

        n_infeas   = 0 if status == 0 else 1
        soc_end_dev = abs(soc[T] - self.SOC_INIT)
        return (
            x_th, x_dis, x_cha, x_net, x_re, x_curt,
            x_rup, x_rdn, x_rsup, x_rsdn, b_ch, soc,
            total_cost, n_infeas, soc_end_dev,
        )

    # 4.求解入口
    def solve(self):
        print("\n开始联合市场全时域 MILP 整体求解 ")
        self.results = []
        for i in range(self.N_SC):
            print(f"  场景 {i+1}/{self.N_SC} (π={self.probs[i]:.4f})", end='', flush=True)
            res = self._solve_scenario_full(i)
            self.results.append(res)
            soc_end = res[11][self.T]
            print(f"  成本={res[12]:,.0f}元  不可行={res[13]}  末态SOC={soc_end:.4f}")
        self.total_cost = sum(self.probs[i] * self.results[i][12] for i in range(self.N_SC))
        self._compute_rainflow_degradation()
        
    # 5.后处理

    #  （1） 雨流计数法折旧率计算

    @staticmethod
    def _extract_peaks_valleys(soc_arr: np.ndarray):
        """
        从 SOC 时序中提取峰谷转折点序列
        """
        pts = list(soc_arr)
        if len(pts) < 2:
            return pts

        pv = [pts[0]]
        for i in range(1, len(pts) - 1):
            # 局部极大或极小
            if (pts[i] >= pts[i-1] and pts[i] >= pts[i+1]) or \
               (pts[i] <= pts[i-1] and pts[i] <= pts[i+1]):
                # 避免重复添加相同值（平台段）
                if abs(pts[i] - pv[-1]) > 1e-9:
                    pv.append(pts[i])
        pv.append(pts[-1])
        return pv

    @staticmethod
    def _rainflow_count(pv: list):
        stack  = []
        cycles = []

        def _try_extract(st):
            """尝试从栈顶提取封闭回环。"""
            while len(st) >= 3:
                X = abs(st[-1] - st[-2])
                Y = abs(st[-2] - st[-3])
                if X >= Y:
                    # 提取回环 (st[-3], st[-2])
                    s_lo = min(st[-3], st[-2])
                    s_hi = max(st[-3], st[-2])
                    dod  = s_hi - s_lo
                    mean = (s_hi + s_lo) / 2.0
                    if dod > 1e-6:
                        cycles.append((dod, mean))
                    # 移除 st[-3] 和 st[-2]
                    st.pop(-3)
                    st.pop(-2)
                else:
                    break

        for pt in pv:
            stack.append(pt)
            _try_extract(stack)

        # 残余半循环处理
        for i in range(len(stack) - 1):
            dod  = abs(stack[i+1] - stack[i])
            mean = (stack[i+1] + stack[i]) / 2.0
            if dod > 1e-6:
                cycles.append((dod, mean))

        return cycles

    def _life_loss(self, dod: float) -> float:
        """
        单次循环寿命损耗
        """
        return (dod ** self._DEG_BETA) / self._DEG_N_REF

    def _compute_rainflow_degradation(self):
        if self.results is None:
            raise RuntimeError("请先调用 solve()。")

        EFF   = self.EFF
        E_CAP = self.E_CAP
        DT    = self.DT
        T     = self.T
        delta_cal = self._DEG_CAL_ANNUAL / 365.0

        print( "=" * 65)
        print(" 雨流计数法折旧率计算（循环老化 + 日历老化）")

        deg_per_scenario    = []
        cycles_per_scenario = []
        delta_cycle_list    = []

        for si in range(self.N_SC):
            x_dis  = self.results[si][1]    # (T,) 放电功率
            x_cha  = self.results[si][2]    # (T,) 充电功率
            x_rsup = self.results[si][8]    # (T,) AGC上调预留（放电模式）
            x_rsdn = self.results[si][9]    # (T,) AGC下调预留（充电模式）

            # 构建综合SOC曲线（电能量 + 辅助服务统一叠加）
            soc_combined = np.zeros(T + 1)
            soc_combined[0] = self.SOC_INIT
            for t in range(T):
                d_em   = (-x_dis[t] / EFF + x_cha[t] * EFF) * DT / E_CAP
                d_rsup = -x_rsup[t] * DT / (EFF * E_CAP)
                d_rsdn = +x_rsdn[t] * DT * EFF / E_CAP
                soc_combined[t+1] = np.clip(
                    soc_combined[t] + d_em + d_rsup + d_rsdn,
                    self.SOC_MIN, self.SOC_MAX
                )

            #对综合SOC执行雨流计数 
            pv           = self._extract_peaks_valleys(soc_combined)
            cycles       = self._rainflow_count(pv)
            delta_cycle  = sum(self._life_loss(dod) for dod, _ in cycles)

            # 叠加日历老化 
            delta_s = delta_cycle + delta_cal

            deg_per_scenario.append(delta_s)
            cycles_per_scenario.append(cycles)
            delta_cycle_list.append(delta_cycle)

        # 加权期望折旧率
        delta_bar       = sum(self.probs[si] * deg_per_scenario[si]
                              for si in range(self.N_SC))
        delta_bar_cycle = sum(self.probs[si] * delta_cycle_list[si]
                              for si in range(self.N_SC))
        delta_bar_cal   = delta_cal   

        life_years        = 1.0 / (delta_bar * 365) if delta_bar > 1e-10 else float('inf')
        
        def pct(x): return f"({x/delta_bar*100:.1f}%)" if delta_bar > 0 else ""

        print(f"  加权期望日折旧率  δ_bar       = {delta_bar:.6e}")
        print(f"  预计寿命          T_life      = {life_years:.1f} 年")
        print("=" * 65)

        self._deg_results = {
            "delta_per_scenario":  deg_per_scenario,
            "cycles_per_scenario": cycles_per_scenario,
            "delta_bar":           delta_bar,
            "delta_bar_cycle":     delta_bar_cycle,
            "delta_bar_cal":       delta_bar_cal,
            "life_years":          life_years
        }

   
    #  （2）电能量实时电价模块
    def _compute_prices(self):
        if self.results is None:
            raise RuntimeError("请先调用 solve()。")

        T    = self.T
        N_TH = self.N_TH
        DT   = self.DT

        anchors_u = np.array([a[0] for a in self._PRICE_ANCHORS])
        anchors_p = np.array([a[1] for a in self._PRICE_ANCHORS])

        online_cap = np.array([
            sum(self.th_pmax[g] * float(self.ON_STATUS[t, g]) for g in range(N_TH))
            + self.P_ESS_MAX
            for t in range(T)
        ])

        mcp_sc  = np.zeros((self.N_SC, T))
        util_sc = np.zeros((self.N_SC, T))

        for si in range(self.N_SC):
            x_dis = self.results[si][1]
            x_cha = self.results[si][2]
            x_re  = self.results[si][4]

            net_load = (self.LOAD_SC[si]
                        - x_re
                        - (x_dis - x_cha))

            util = np.where(online_cap > 1e-6,
                            net_load / online_cap, 0.0)
            mcp  = np.interp(util, anchors_u, anchors_p)

            util_sc[si] = util
            mcp_sc[si]  = mcp

        mcp_exp  = np.sum([self.probs[si]*mcp_sc[si]  for si in range(self.N_SC)], axis=0)
        util_exp = np.sum([self.probs[si]*util_sc[si] for si in range(self.N_SC)], axis=0)

        print(f" 期望MCP: 均={mcp_exp.mean():.1f}  峰={mcp_exp.max():.1f}  "
              f"谷={mcp_exp.min():.1f}  峰谷差={mcp_exp.max()-mcp_exp.min():.1f} 元/MWh")
        print(f"    期望净负荷率: 均={util_exp.mean():.3f}  "
              f"峰={util_exp.max():.3f}  谷={util_exp.min():.3f}")

        total_agc_cost = 0.0
        total_cap_up   = 0.0
        total_cap_dn   = 0.0

        for si in range(self.N_SC):
            x_rup  = self.results[si][6]
            x_rdn  = self.results[si][7]
            x_rsup = self.results[si][8]
            x_rsdn = self.results[si][9]

            agc_cost_si = (
                sum(self.th_agc_cost[g] * (x_rup[t, g] + x_rdn[t, g])
                    for g in range(N_TH) for t in range(T))
                + sum(self.C_AGC_STO * (x_rsup[t] + x_rsdn[t]) for t in range(T))
            ) * DT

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
        mile_price = cap_price

        self._prices = {
            "mcp":          mcp_exp,
            "mcp_sc":       mcp_sc,
            "util":         util_exp,
            "util_sc":      util_sc,
            "online_cap":   online_cap,
            "cap_price":    cap_price,
            "mile_price":   mile_price,
            "agc_cost":     total_agc_cost,
            "cap_up_total": total_cap_up,
            "cap_dn_total": total_cap_dn,
        }

   
    # （3） Excel 输出

    def export_excel(self, output_path='RT_Joint_Market_Clearing_v4_deg.xlsx'):
        if self.results is None:
            raise RuntimeError("请先调用 solve()。")

        print("计算实时电价")
        self._compute_prices()

        wb = Workbook(); wb.remove(wb.active)
        self._write_thermal_sheet(wb)
        self._write_ess_sheet(wb)
        self._write_re_sheet(wb)
        self._write_agc_thermal_sheet(wb)
        self._write_agc_ess_sheet(wb)
        self._write_price_sheet(wb)

        wb.save(output_path)
        print(f"联合期望加权总成本: {self.total_cost:,.0f} 元")

 
    @staticmethod
    def _sw(ws, col, w):
        ws.column_dimensions[get_column_letter(col)].width = w

    def _wc(self, ws, row, col, val, bold=False, fmt=None, center=False):
        c = ws.cell(row, col)
        c.value = val
        c.font  = Font(name='Arial', bold=bold, size=9)
        c.fill  = self._FILL_NIL
        c.alignment = self._ALIGN_C if center else self._ALIGN_R
        c.border = self._BORDER
        if fmt:
            c.number_format = fmt

    def _hdr(self, ws, row, col, label, span=1, width=10):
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
        self._wc(ws, row, 1, t+1,               bold=True, center=True)
        self._wc(ws, row, 2, self.time_labels[t], bold=False, center=True)

    # Sheet 1 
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

    # Sheet 2 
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
                    self._wc(ws, row, cs+j, round(v, 4) if j==3 else round(v, 2), fmt=f)
            edis = sum(self.probs[si]*self.results[si][1][t] for si in range(self.N_SC))
            echa = sum(self.probs[si]*self.results[si][2][t] for si in range(self.N_SC))
            esoc = sum(self.probs[si]*self.results[si][11][t] for si in range(self.N_SC))
            exp_vals = [edis, echa, edis-echa, esoc]
            exp_fmts = ['#,##0.00', '#,##0.00', '#,##0.00', '0.00%']
            for j, (v, f) in enumerate(zip(exp_vals, exp_fmts)):
                self._wc(ws, row, cs_e+j,
                         round(v, 4) if j==3 else round(v, 2), bold=True, fmt=f)

    # Sheet 3 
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
            ea = sum(self.probs[si]*self.RE_SC[si][t]     for si in range(self.N_SC))
            ec = sum(self.probs[si]*self.results[si][5][t] for si in range(self.N_SC))
            er = ec / ea if ea > 1e-6 else 0.0
            for j, (v, f) in enumerate(zip([ea, ec, er], ['#,##0.00', '#,##0.00', '0.00%'])):
                self._wc(ws, row, cs_e+j, round(v, 4), bold=True, fmt=f)

    #  Sheet 4 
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

    #  Sheet 5 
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
                    ['#,##0.00']*4
                )):
                    self._wc(ws, row, cs+j, round(v, 2), fmt=f)
            ers = sum(self.probs[si]*self.results[si][8][t] for si in range(self.N_SC))
            erd = sum(self.probs[si]*self.results[si][9][t] for si in range(self.N_SC))
            eth_up = sum(self.probs[si]*self.results[si][6][t].sum() for si in range(self.N_SC))
            eth_dn = sum(self.probs[si]*self.results[si][7][t].sum() for si in range(self.N_SC))
            e_contrib = eth_up - eth_dn + ers - erd
            for j, (v, f) in enumerate(zip(
                [ers, erd, ers-erd, e_contrib], ['#,##0.00']*4
            )):
                self._wc(ws, row, cs_e+j, round(v, 2), bold=True, fmt=f)

    #  Sheet 6 

    def _write_price_sheet(self, wb):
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

        for si in range(self.N_SC):
            cs = co + si * 2
            self._hdr(ws, 1, cs, f"场景{si+1}(π={self.probs[si]:.3f})", span=2)
            self._hdr(ws, 2, cs,     "MCP(元/MWh)", width=13)
            self._hdr(ws, 2, cs + 1, "容量利用率",   width=11)

        cs_e = co + self.N_SC * 2
        self._hdr(ws, 1, cs_e, "期望汇总", span=3)
        self._hdr(ws, 2, cs_e,     "期望MCP(元/MWh)", width=15)
        self._hdr(ws, 2, cs_e + 1, "期望容量利用率",   width=13)
        self._hdr(ws, 2, cs_e + 2, "在线容量(MW)",     width=13)

        for t in range(self.T):
            row = 3 + t
            self._base_row(ws, t, row)
            for si in range(self.N_SC):
                cs = co + si * 2
                self._wc(ws, row, cs,     round(float(mcp_sc[si, t]),  2), fmt='#,##0.00')
                self._wc(ws, row, cs + 1, round(float(util_sc[si, t]), 4), fmt='0.0000')
            self._wc(ws, row, cs_e,     round(float(mcp_exp[t]),    2), bold=True, fmt='#,##0.00')
            self._wc(ws, row, cs_e + 1, round(float(util_exp[t]),   4), bold=True, fmt='0.0000')
            self._wc(ws, row, cs_e + 2, round(float(online_cap[t]), 1), bold=True, fmt='#,##0.0')

        footer_row = 3 + self.T + 1
        ws.merge_cells(start_row=footer_row, start_column=1,
                       end_row=footer_row, end_column=2)
        ws.cell(footer_row, 1, "AGC电价汇总").font      = self._FNT_HDR
        ws.cell(footer_row, 1).fill                      = self._FILL_HDR
        ws.cell(footer_row, 1).alignment                 = self._ALIGN_C
        ws.cell(footer_row, 1).border                    = self._BORDER

        footer_items = [
            ("期望AGC总成本(元)",   prices["agc_cost"],     '#,##0.00'),
            ("期望上调容量(MW)",    prices["cap_up_total"], '#,##0.00'),
            ("期望下调容量(MW)",    prices["cap_dn_total"], '#,##0.00'),
            ("AGC容量电价(元/MW)",  prices["cap_price"],    '#,##0.0000'),
            ("AGC里程电价(元/MWh)", prices["mile_price"],   '#,##0.0000'),
        ]
        for j, (label, val, fmt) in enumerate(footer_items):
            col_l = co + j * 2
            col_v = col_l + 1
            self._hdr(ws, footer_row, col_l, label, width=18)
            self._wc(ws, footer_row, col_v, round(float(val), 6), bold=True, fmt=fmt)



# 主函数


if __name__ == '__main__':
    market = RTJointMarketMPC(
        wind_pen      = 200.0,
        slack_pen     = 50.0,
        soc_track_pen = 10.0,
        dev_pen       = 55.0,
        dev_band      = 0.30,
        agc_cap_pct   = 0.05,
    )
    market.load_data(
        thermal_file      = 'thermal_data_file.xlsx',
        storage_file      = 'storage_data_file.xlsx',
        da_file           = 'day_ahead_joint_results_typical1.xlsx',
        load_re_real_file = 'load_renewable_real_date.xlsx',
        typical_day_idx   = 1,
    )
    market.solve()
    market.export_excel('RT_Joint_Market_Clearing_v1.xlsx')