# -*- coding: utf-8 -*-
"""
Created on Wed Apr  1 11:44:38 2026

@author: lucky
"""
"""日前市场联合出清模型 
电能量市场 + 辅助服务市场同步 MILP 出清
"""

import os, math, warnings
import numpy as np
import pandas as pd
import openpyxl
from openpyxl.styles import Font, Alignment, PatternFill, Border, Side
from openpyxl.utils import get_column_letter
from scipy.optimize import linprog

import pyomo.environ as pyo
from pyomo.environ import (
    ConcreteModel, Set, Var, Binary, NonNegativeReals,
    Objective, Constraint, minimize, value, SolverFactory,
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

plt.rcParams["font.sans-serif"] = [
    "WenQuanYi Zen Hei", "Noto Sans CJK JP", "SimHei",
    "Arial Unicode MS", "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False
warnings.filterwarnings("ignore")



#  工具函数
def _clip(v, lo=0.0):
    try:
        return max(float(v), lo)
    except Exception:
        return lo


def _compress_96_to_24(arr):
    c = arr.shape[1]
    if c == 96:  return arr.reshape(arr.shape[0], 24, 4).mean(axis=2)
    raise ValueError(f"期望24或96列，实际{c}列")


def _bdr():
    s = Side(style="thin", color="000000")
    return Border(left=s, right=s, top=s, bottom=s)


def _fill(hex_color):
    return PatternFill("solid", fgColor=hex_color)


def _write_header(ws, headers, row=1, fill_color=None):
    hf = Font(bold=True, size=10)
    ca = Alignment(horizontal="center", vertical="center", wrap_text=True)
    fl = _fill(fill_color) if fill_color else None
    for j, h in enumerate(headers, 1):
        cl = ws.cell(row, j, h)
        cl.font = hf; cl.border = _bdr(); cl.alignment = ca
        if fl: cl.fill = fl
        ws.column_dimensions[get_column_letter(j)].width = max(len(str(h)) * 1.55 + 2, 12)


def _write_row(ws, r, values, n_center=2):
    df_font = Font(size=10)
    ra = Alignment(horizontal="right",  vertical="center")
    ca = Alignment(horizontal="center", vertical="center")
    for j, v in enumerate(values, 1):
        cl = ws.cell(r, j, v)
        cl.font = df_font; cl.border = _bdr()
        cl.alignment = ca if j <= n_center else ra



class DayAheadJointMarket:
    """日前电能量市场 + 日前辅助服务（AGC）市场联合 MILP 出清 """

    _DEF_RESERVE = dict(spinning_reserve_ratio=0.10, per_unit_reserve_ratio=0.20)
    _DEF_AGC = dict(
        storage_ramp_ratio=0.30, soc_recall_tol=0.30, energy_neutral=True,
    )

  
    def __init__(
        self,
        thermal_data_file,
        storage_data_file,
        load_re_typical_days_file,
        cost_curtailment=500.0,
        index=0,
        initial_status=None,
        initial_on_hours=None,
        initial_off_hours=None,
        reserve_config=None,
        agc_config=None,
    ):
        self.T   = 24
        self.DT  = 1.0
        self.idx = index
        self.cost_curtailment = cost_curtailment

        rc = {**self._DEF_RESERVE, **(reserve_config or {})}
        self._spin_ratio = float(rc["spinning_reserve_ratio"])
        self._pur        = float(rc["per_unit_reserve_ratio"])

        ac = {**self._DEF_AGC, **(agc_config or {})}
        self._st_ramp_ratio  = float(ac["storage_ramp_ratio"])
        self._soc_recall_tol = float(ac["soc_recall_tol"])
        self._energy_neutral = bool(ac["energy_neutral"])

        self.thermal_units = self._read_thermal(thermal_data_file)
        self.storage_unit  = self._read_storage(storage_data_file)

        G = len(self.thermal_units)
        self._u0 = [1]*G if initial_status is None else list(initial_status)[:G]
        self._init_on_h  = initial_on_hours
        self._init_off_h = initial_off_hours

        # 读取典型日文件：负荷、新能源、AGC需求
        load_mat96, re_mat96 = self._read_typical_days(load_re_typical_days_file)
        self._load_mat96 = load_mat96
        self._re_mat96   = re_mat96

        load24 = _compress_96_to_24(load_mat96)
        re24   = _compress_96_to_24(re_mat96)
        self.load_h = load24[self.idx]
        self.re_h   = re24[self.idx]

       
        self._read_agc_demand(load_re_typical_days_file)


        self.model      = None
        self.solved     = False
        self._rsv_vec   = None
        self._prices    = None

        n_typical = load_mat96.shape[0]
        print("=" * 65)
        print("  日前市场联合出清模型初始化完成")
        print(f"  典型日文件: {os.path.basename(load_re_typical_days_file)}")
        print(f"  典型日数量: {n_typical}  当前场景: 典型日{self.idx+1}")
        print(f"  负荷: {self.load_h.min():.0f}~{self.load_h.max():.0f} MW  "
              f"新能源峰值: {self.re_h.max():.0f} MW")
        print(f"  初始开机台数: {sum(self._u0)}/{G}  "
              f"旋转备用: {self._spin_ratio:.0%}  单机预留: {self._pur:.0%}")
        print(f"  弃风惩罚: {self.cost_curtailment} 元/MWh")
        print("=" * 65)

    
    #  1.数据读取
    def _read_thermal(self, fp):
        df = pd.read_excel(fp)
        df.columns = [c.strip() for c in df.columns]
        units = []
        for _, r in df.iterrows():
            pmax = float(r.get("最大出力(MW)", 0))
            if "调频成本(元/MWh)" in r.index and not pd.isna(r["调频成本(元/MWh)"]):
                fm = float(r["调频成本(元/MWh)"])
            else:
                fm = 40.0 if pmax >= 800 else (50.0 if pmax >= 500 else 60.0)
            units.append({
                "name":          str(r.get("机组名称", "")),
                "p_min":         float(r.get("最小出力(MW)", 0)),
                "p_max":         pmax,
                "ramp_up":       float(r.get("上爬坡率(MW/h)", pmax)),
                "ramp_dn":       float(r.get("下爬坡率(MW/h)", pmax)),
                "a":             float(r.get("煤耗系数a", 0)),
                "b":             float(r.get("煤耗系数b", 0)),
                "c":             float(r.get("煤耗系数c", 0)),
                "min_up_time":   float(r.get("最小开机时间(h)", 1)),
                "min_down_time": float(r.get("最小停机时间(h)", 1)),
                "min_run_time":  float(r.get("最小连续出力时间(h)", 1)),
                "startup_cost":  float(r.get("启动成本(元)", 0)),
                "shutdown_cost": float(r.get("启动成本(元)", 0)) * 0.5,
                "fm_cost":       fm,
            })
        print(f"  火电: {len(units)} 台  "
              f"Pmax合计={sum(u['p_max'] for u in units):.0f} MW  "
              f"Pmin合计={sum(u['p_min'] for u in units):.0f} MW")
        return units

    def _read_storage(self, fp):
        df = pd.read_excel(fp)
        df.columns = [c.strip() for c in df.columns]
        units = []
        for _, r in df.iterrows():
            if "调频成本(元/MWh)" in r.index and not pd.isna(r.get("调频成本(元/MWh)", None)):
                fm = float(r["调频成本(元/MWh)"])
            else:
                fm = 80.0

            units.append({
                "name":            str(r.get("储能名称", "")),
                "p_rated":         float(r.get("额定功率(MW)", 0)),
                "p_charge_max":    float(r.get("额定功率(MW)", 0)),
                "p_discharge_max": float(r.get("额定功率(MW)", 0)),
                "energy_capacity": float(r.get("容量(MWh)", 0)),
                "eta":             float(r.get("最大充放电效率", 1.0)),
                "initial_soc":     float(r.get("初始SOC", 0.5)),
                "soc_min":         float(r.get("最小SOC", 0.1)),
                "soc_max":         float(r.get("最大SOC", 0.9)),
                "discharge_price": float(r.get("放电成本(元/MWh)", 0)),
                "charge_price":    float(r.get("充电成本(元/MWh)", 0)),
                "fm_cost":         fm,
            })
        s = units[0]
        print(f"  储能: {s['p_rated']:.0f} MW / {s['energy_capacity']:.0f} MWh  "
              f"初始SOC={s['initial_soc']:.0%}  调频成本={s['fm_cost']} 元/MWh")
        return units

    def _read_typical_days(self, fp):
        wb = openpyxl.load_workbook(fp, read_only=True, data_only=True)

        def _parse_sheet(sheet_name):
            ws = wb[sheet_name]
            rows = list(ws.iter_rows(values_only=True))
            data = []
            for row in rows[2:]:
                vals = [v for v in row[2:] if v is not None]
                if not vals:
                    continue
                data.append([float(v) for v in vals])
            arr = np.array(data)
            if arr.shape[0] != 96:
                raise ValueError(
                    f"Sheet '{sheet_name}' 期望96个时间点，实际读取 {arr.shape[0]} 行。"
                )
            return arr.T

        load_mat96 = _parse_sheet("负荷出力典型日")
        re_mat96   = _parse_sheet("新能源出力典型日")
        wb.close()

        K = load_mat96.shape[0]
        print(f"  典型日数据读取完成: K={K} 个典型日 ")
        print(f"  负荷范围: {load_mat96.min():.0f}~{load_mat96.max():.0f} MW  "
              f"新能源范围: {re_mat96.min():.0f}~{re_mat96.max():.0f} MW")

        if self.idx >= K:
            raise ValueError(
                f"index={self.idx} 超出典型日数量 K={K}，请将 index 设为 0~{K-1}。"
            )
        return load_mat96, re_mat96

    def _read_agc_demand(self, fp):
        wb = openpyxl.load_workbook(fp, read_only=True, data_only=True)

        def _parse_agc_sheet(sheet_name):
            ws = wb[sheet_name]
            rows = list(ws.iter_rows(values_only=True))
            data = []
            for row in rows[2:]:
                vals = [v for v in row[2:] if v is not None]
                if not vals:
                    continue
                data.append([float(v) if v is not None else 0.0 for v in vals])
            arr = np.array(data)
            if arr.shape[0] != 24:
                raise ValueError(
                    f"Sheet '{sheet_name}' 期望24个时间点，实际读取 {arr.shape[0]} 行。"
                )
            return arr

        agc_up_mat = _parse_agc_sheet("AGC上调频预留典型日")
        agc_dn_mat = _parse_agc_sheet("AGC下调频预留典型日")
        wb.close()

        K = agc_up_mat.shape[1]
        if self.idx >= K:
            raise ValueError(
                f"index={self.idx} 超出AGC典型日数量 K={K}，请将 index 设为 0~{K-1}。"
            )

        self.agc_up = agc_up_mat[:, self.idx]
        self.agc_dn = agc_dn_mat[:, self.idx]

        print(f"  AGC需求：")
        print(f"  AGC上调: 均={self.agc_up.mean():.1f} MW  峰={self.agc_up.max():.1f} MW")
        print(f"  AGC下调: 均={self.agc_dn.mean():.1f} MW  峰={self.agc_dn.max():.1f} MW")

  
    #  2.MILP 模型构建
    def build(self):
        gen = self.thermal_units
        sto = self.storage_unit[0]
        T, DT = self.T, self.DT
        G = len(gen)
        E = sto["energy_capacity"]
        eta = sto["eta"]
        renew = self.re_h.tolist()
        load  = self.load_h.tolist()
        cc    = self.cost_curtailment
        M_SLK = 1e6
        u0    = self._u0

        PR = sto["p_rated"]

        rsv_vec = self._spin_ratio * np.array(load)
        self._rsv_vec = rsv_vec
        rsv = {t: float(rsv_vec[t]) for t in range(T)}

        m = ConcreteModel(name="JointMarket_v4_typical_deg")
        m.T = Set(initialize=range(T), ordered=True)
        m.G = Set(initialize=range(G), ordered=True)

        # （1） 决策变量设置
        m.u    = Var(m.G, m.T, domain=Binary)
        m.v    = Var(m.G, m.T, domain=Binary)
        m.w    = Var(m.G, m.T, domain=Binary)
        m.p    = Var(m.G, m.T, domain=NonNegativeReals,
                     bounds=lambda m,g,t: (0, gen[g]["p_max"]))
        m.rup  = Var(m.G, m.T, domain=NonNegativeReals)
        m.rdn  = Var(m.G, m.T, domain=NonNegativeReals)

        m.pw   = Var(m.T, domain=NonNegativeReals,
                     bounds=lambda m,t: (0, renew[t]))
        m.pc   = Var(m.T, domain=NonNegativeReals,
                     bounds=lambda m,t: (0, renew[t]))

        m.b_ch = Var(m.T, domain=Binary)
        m.pch  = Var(m.T, domain=NonNegativeReals,
                     bounds=lambda m,t: (0, sto["p_charge_max"]))
        m.pds  = Var(m.T, domain=NonNegativeReals,
                     bounds=lambda m,t: (0, sto["p_discharge_max"]))
        m.sup  = Var(m.T, domain=NonNegativeReals,
                     bounds=lambda m,t: (0, PR))
        m.sdn  = Var(m.T, domain=NonNegativeReals,
                     bounds=lambda m,t: (0, PR))

        m.e    = Var(m.T, domain=NonNegativeReals,
                     bounds=lambda m,t: (sto["soc_min"]*E, sto["soc_max"]*E))

        m.slk_up = Var(m.T, domain=NonNegativeReals)
        m.slk_dn = Var(m.T, domain=NonNegativeReals)

        # （2） 目标函数
        def obj_rule(m):
            cost_th = sum(
                (gen[g]["a"]*m.p[g,t]**2 + gen[g]["b"]*m.p[g,t])*DT
                + gen[g]["c"]*m.u[g,t]*DT
                + gen[g]["startup_cost"] *m.v[g,t]
                + gen[g]["shutdown_cost"]*m.w[g,t]
                for g in m.G for t in m.T
            )
         
            cost_e = sum(
                cc * m.pc[t] * DT
                + sto["discharge_price"] * m.pds[t] * DT
                - sto["charge_price"]    * m.pch[t] * DT
                for t in m.T
            )
            cost_agc = sum(
                gen[g]["fm_cost"]*(m.rup[g,t]+m.rdn[g,t])
                for g in m.G for t in m.T
            ) + sum(sto["fm_cost"]*(m.sup[t]+m.sdn[t]) for t in m.T)
            cost_slk = M_SLK*sum(m.slk_up[t]+m.slk_dn[t] for t in m.T)
            return cost_th + cost_e + cost_agc + cost_slk

        m.OBJ = Objective(rule=obj_rule, sense=minimize)
        
        #（3）约束条件
        # 功率平衡 
        m.c_bal = Constraint(m.T, rule=lambda m,t:
            sum(m.p[g,t] for g in m.G) + m.pw[t] + m.pds[t] - m.pch[t] == load[t])

        # 火电出力与AGC预留共用容量
        m.c_p_hi = Constraint(m.G, m.T, rule=lambda m,g,t:
            m.p[g,t] + m.rup[g,t] <= (1-self._pur)*gen[g]["p_max"]*m.u[g,t])
        m.c_p_lo = Constraint(m.G, m.T, rule=lambda m,g,t:
            m.p[g,t] - m.rdn[g,t] >= gen[g]["p_min"]*m.u[g,t])
        m.c_rup_ramp = Constraint(m.G, m.T, rule=lambda m,g,t:
            m.rup[g,t] <= gen[g]["ramp_up"]*DT)
        m.c_rdn_ramp = Constraint(m.G, m.T, rule=lambda m,g,t:
            m.rdn[g,t] <= gen[g]["ramp_dn"]*DT)

        def ramp_up_r(m, g, t):
            if t == 0: return Constraint.Skip
            return m.p[g,t] - m.p[g,t-1] <= gen[g]["ramp_up"]*DT

        def ramp_dn_r(m, g, t):
            if t == 0: return Constraint.Skip
            return m.p[g,t-1] - m.p[g,t] <= gen[g]["ramp_dn"]*DT

        m.c_ramp_up = Constraint(m.G, m.T, rule=ramp_up_r)
        m.c_ramp_dn = Constraint(m.G, m.T, rule=ramp_dn_r)

        #启停逻辑 
        m.c_uvw = Constraint(m.G, m.T, rule=lambda m,g,t:
            m.v[g,t]-m.w[g,t] == m.u[g,t]-(u0[g] if t==0 else m.u[g,t-1]))
        m.c_vw  = Constraint(m.G, m.T, rule=lambda m,g,t:
            m.v[g,t]+m.w[g,t] <= 1)

        for g in m.G:
            MUT = math.ceil(gen[g]["min_up_time"] / DT)
            for t in m.T:
                end = min(t + MUT - 1, T - 1)
                expr = sum(m.u[g,s] for s in range(t, end+1)) >= MUT * m.v[g,t]
                m.add_component(f"c_mut_{g}_{t}", Constraint(expr=expr))
            if u0[g] == 1:
                if self._init_on_h is not None:
                    on_h = int(self._init_on_h[g])
                    force = max(0, MUT - on_h)
                else:
                    force = 0
                for t in range(min(force, T)):
                    m.add_component(f"c_mut_init_{g}_{t}",
                        Constraint(expr=(m.u[g,t] == 1)))

        for g in m.G:
            MDT = math.ceil(gen[g]["min_down_time"] / DT)
            for t in m.T:
                end = min(t + MDT - 1, T - 1)
                expr = sum(1 - m.u[g,s] for s in range(t, end+1)) >= MDT * m.w[g,t]
                m.add_component(f"c_mdt_{g}_{t}", Constraint(expr=expr))
            if u0[g] == 0:
                if self._init_off_h is not None:
                    off_h = int(self._init_off_h[g])
                    force = max(0, MDT - off_h)
                else:
                    force = 0
                for t in range(min(force, T)):
                    m.add_component(f"c_mdt_init_{g}_{t}",
                        Constraint(expr=(m.u[g,t] == 0)))

        for g in m.G:
            MRT = math.ceil(gen[g]["min_run_time"]/DT)
            MUT = math.ceil(gen[g]["min_up_time"]/DT)
            if MRT <= MUT: continue
            for t in m.T:
                end = min(t+MRT-1, T-1)
                expr = sum(m.u[g,s] for s in range(t, end+1)) >= MRT*m.v[g,t]
                m.add_component(f"c_mrt_{g}_{t}", Constraint(expr=expr))

        #  新能源消纳 
        m.c_renew = Constraint(m.T, rule=lambda m,t:
            m.pw[t] + m.pc[t] == renew[t])
        m.c_force_curtail = Constraint(m.T, rule=lambda m,t:
            m.pc[t] >= sum(gen[g]["p_min"]*m.u[g,t] for g in m.G)
                       + renew[t] - load[t])

        #  旋转备用 
        m.c_spin = Constraint(m.T, rule=lambda m,t:
            sum(gen[g]["p_max"]*m.u[g,t]-m.p[g,t] for g in m.G)
            + sto["p_rated"] - m.pds[t] >= rsv[t])

        #储能约束（储能在两个市场中同充or同放）
        m.c_ch_hi = Constraint(m.T, rule=lambda m,t:
            m.pch[t] <= sto["p_charge_max"] * m.b_ch[t])
        m.c_ds_hi = Constraint(m.T, rule=lambda m,t:
            m.pds[t] <= sto["p_discharge_max"] * (1 - m.b_ch[t]))
        m.c_sup_mode = Constraint(m.T, rule=lambda m,t:
            m.sup[t] <= PR * (1 - m.b_ch[t]))
        m.c_sdn_mode = Constraint(m.T, rule=lambda m,t:
            m.sdn[t] <= PR * m.b_ch[t])
        m.c_pds_sup = Constraint(m.T, rule=lambda m,t:
            m.pds[t] + m.sup[t] <= PR * (1 - m.b_ch[t]))
        m.c_pch_sdn = Constraint(m.T, rule=lambda m,t:
            m.pch[t] + m.sdn[t] <= PR * m.b_ch[t])

        E0 = sto["initial_soc"] * E
        m.c_soc = Constraint(m.T, rule=lambda m,t:
            m.e[t] == (E0 if t==0 else m.e[t-1])
                      + m.pch[t]*eta*DT - m.pds[t]/eta*DT)
        m.c_soc_end = Constraint(expr=(m.e[T-1] == E0))

        m.c_sup_soc = Constraint(m.T, rule=lambda m,t:
            m.sup[t] <= (m.e[t-1] - sto["soc_min"]*E) if t > 0
                        else m.sup[t] <= (E0 - sto["soc_min"]*E))
        m.c_sdn_soc = Constraint(m.T, rule=lambda m,t:
            m.sdn[t] <= (sto["soc_max"]*E - m.e[t-1]) if t > 0
                        else m.sdn[t] <= (sto["soc_max"]*E - E0))

        d_fm = self._st_ramp_ratio * PR
        for t in range(1, T):
            m.add_component(f"c_sup_rp_{t}",
                Constraint(expr=(m.sup[t] - m.sup[t-1] <= d_fm)))
            m.add_component(f"c_sup_rn_{t}",
                Constraint(expr=(m.sup[t-1] - m.sup[t] <= d_fm)))
            m.add_component(f"c_sdn_rp_{t}",
                Constraint(expr=(m.sdn[t] - m.sdn[t-1] <= d_fm)))
            m.add_component(f"c_sdn_rn_{t}",
                Constraint(expr=(m.sdn[t-1] - m.sdn[t] <= d_fm)))

        if not self._energy_neutral and self._soc_recall_tol is not None:
            tol = self._soc_recall_tol
            m.c_fm_hi = Constraint(expr=(
                m.e[T-1] <= min(sto["soc_max"], sto["initial_soc"]+tol) * E))
            m.c_fm_lo = Constraint(expr=(
                m.e[T-1] >= max(sto["soc_min"], sto["initial_soc"]-tol) * E))

        #AGC 辅助服务市场 
        m.c_agc_up = Constraint(m.T, rule=lambda m,t:
            sum(m.rup[g,t] for g in m.G) + m.sup[t] + m.slk_up[t]
            >= float(self.agc_up[t]))
        m.c_agc_dn = Constraint(m.T, rule=lambda m,t:
            sum(m.rdn[g,t] for g in m.G) + m.sdn[t] + m.slk_dn[t]
            >= float(self.agc_dn[t]))

        self.model = m
        print(f"  MILP 模型构建完成")
        return self

   
    #  3.模型求解
 
    def solve(self, solver_name="gurobi", tee=False, time_limit=600):
        m = self.model
        solver = SolverFactory(solver_name)
        tl_key = {"gurobi":"TimeLimit","cplex":"timelimit",
                  "glpk":"tmlim"}.get(solver_name, "TimeLimit")
        print(f"  求解器: {solver_name}  时限: {time_limit}s  ...")
        res = solver.solve(m, tee=tee, options={tl_key: time_limit})
        tc  = res.solver.termination_condition

        if tc in (pyo.TerminationCondition.optimal,
                  pyo.TerminationCondition.feasible):
            self.solved = True
            print(f"  求解成功  目标值: {value(m.OBJ):,.0f} 元")
            self._print_stats()
        else:
            self.solved = False
            print(f"  求解失败  状态: {res.solver.status}  终止条件: {tc}")
            return self

        self._compute_prices()
        return self

    def _print_stats(self):
        m   = self.model
        T   = self.T
        G   = len(self.thermal_units)
        DT  = self.DT

        tr = sum(self.re_h)*DT
        tc = sum(_clip(value(m.pc[t])) for t in range(T))*DT
        rate = tc/tr*100 if tr>0 else 0.0
        n_on = sum(1 for g in range(G) for t in range(T)
                   if value(m.u[g,t]) > 0.5)

        total_pds = sum(_clip(value(m.pds[t])) for t in range(T)) * DT
        print(f"  弃风率: {rate:.2f}%  总量={tr:.0f} MWh  弃风={tc:.0f} MWh")
        print(f"  火电开机时段数: {n_on}/{G*T}")
        print(f"  储能全日放电量: {total_pds:.2f} MWh")

        n_viol = 0
        for t in range(T):
            pch_t = _clip(value(m.pch[t]))
            pds_t = _clip(value(m.pds[t]))
            sup_t = _clip(value(m.sup[t]))
            sdn_t = _clip(value(m.sdn[t]))
            if pch_t > 1e-4 and pds_t > 1e-4: n_viol += 1
            if pch_t > 1e-4 and sup_t > 1e-4: n_viol += 1
            if pds_t > 1e-4 and sdn_t > 1e-4: n_viol += 1
       
    # 4.后处理
    #（1）出清电价计算
    def _compute_prices(self):
        m   = self.model
        gen = self.thermal_units
        sto = self.storage_unit[0]
        T   = self.T
        G   = len(gen)

        PRICE_ANCHORS = [
             ( 0.00,   40),
             ( 0.25,   40),
             ( 0.33,   40),
             ( 0.38,   50),
             ( 0.45,   60),
             ( 0.48,   70),
             ( 0.50,   90),
             ( 0.65,  390),
             ( 0.68,  450),
             ( 0.70,  750),
             ( 0.76,  850),
             ( 0.80,  950),
             ( 0.88,  960),
             ( 0.90,  970),
             ( 1.00, 1000),
         ]
        anchors_u = np.array([a[0] for a in PRICE_ANCHORS])
        anchors_p = np.array([a[1] for a in PRICE_ANCHORS])

        u_fix   = [[int(round(_clip(value(m.u[g,t])))) for t in range(T)]
                   for g in range(G)]
        pds_arr = np.array([_clip(value(m.pds[t])) for t in range(T)])
        pch_arr = np.array([_clip(value(m.pch[t])) for t in range(T)])

        load_h  = self.load_h
        online_cap = np.array([
            sum(gen[g]["p_max"] * u_fix[g][t] for g in range(G)) + sto["p_rated"]
            for t in range(T)
        ])
        net_load = (load_h
                    - np.array([_clip(value(m.pw[t])) for t in range(T)])
                    - pds_arr + pch_arr)
        util = np.where(online_cap > 0, net_load / online_cap, 0.0)
        mcp  = np.interp(util, anchors_u, anchors_p)

        self._prices = {
            "mcp":          mcp,
            "mcp_fuel":     mcp,
            "mcp_scarcity": np.zeros(T),
            "util":         util,
        }
        return self

   
    #（2）导出内存结果
    def export_results_data(self):
        if not self.solved:
            raise RuntimeError(
                "Day-ahead model must be solved before exporting in-memory results."
            )

        m = self.model
        G = len(self.thermal_units)
        T = self.T

        p_da_th = np.array([
            [_clip(value(m.p[g, t])) for g in range(G)]
            for t in range(T)
        ], dtype=float)
        p_da_ess = np.array([
            _clip(value(m.pds[t])) - _clip(value(m.pch[t]))
            for t in range(T)
        ], dtype=float)

        return {
            "typical_day_idx": self.idx + 1,
            "thermal_names":   [u["name"] for u in self.thermal_units],
            "p_da_th":         p_da_th,
            "p_da_ess":        p_da_ess,
            "agc_up":          np.array(self.agc_up, dtype=float),
            "agc_dn":          np.array(self.agc_dn, dtype=float),
            "load":            np.array(self.load_h, dtype=float),
            "renew":           np.array(self.re_h, dtype=float),
        }

    
    #  （3）保存 Excel 结果
    def save_results(self, output_path):
        if not self.solved:
            print("  模型未求解，跳过输出。"); return self

        m   = self.model
        gen = self.thermal_units
        sto = self.storage_unit[0]
        T   = self.T
        G   = len(gen)
        E   = sto["energy_capacity"]
        load  = self.load_h.tolist()
        renew = self.re_h.tolist()

        p_v   = {(g,t): _clip(value(m.p[g,t]))   for g in range(G) for t in range(T)}
        pch_v = {t: _clip(value(m.pch[t]))         for t in range(T)}
        pds_v = {t: _clip(value(m.pds[t]))         for t in range(T)}
        e_v   = {t: _clip(value(m.e[t]))           for t in range(T)}
        pw_v  = {t: _clip(value(m.pw[t]))          for t in range(T)}
        pc_v  = {t: _clip(value(m.pc[t]))          for t in range(T)}
        rup_v = {(g,t): _clip(value(m.rup[g,t]))  for g in range(G) for t in range(T)}
        rdn_v = {(g,t): _clip(value(m.rdn[g,t]))  for g in range(G) for t in range(T)}
        sup_v = {t: _clip(value(m.sup[t]))         for t in range(T)}
        sdn_v = {t: _clip(value(m.sdn[t]))         for t in range(T)}
        slku_v= {t: _clip(value(m.slk_up[t]))      for t in range(T)}
        slkd_v= {t: _clip(value(m.slk_dn[t]))      for t in range(T)}
        sfm_v = {t: e_v[t]/E for t in range(T)}
        wb = openpyxl.Workbook()

        #  Sheet 1: 火电出力计划 
        ws = wb.active; ws.title = "电能量_火电出力计划"
        hdr = ["时段"] + [f"{gen[g]['name']}(MW)" for g in range(G)]
        _write_header(ws, hdr, fill_color="D9E1F2")
        for t in range(T):
            _write_row(ws, t+2, [t+1]+[round(p_v[g,t],2) for g in range(G)])

        # Sheet 2: 储能调度计划 
        ws = wb.create_sheet("电能量_储能调度计划")
        hdr = [
            "时段", "充放状态",
            "充电功率(MW)", "放电功率(MW)",
            "SOC(%)", "净出力(MW)",
        ]
        _write_header(ws, hdr, fill_color="E2EFDA")
        for t in range(T):
            soc_pct = round(e_v[t]/E*100, 2)
            net     = round(pds_v[t]-pch_v[t], 2)
            act     = "充电" if pch_v[t]>1e-3 else ("放电" if pds_v[t]>1e-3 else "静止")
            _write_row(ws, t+2, [
                t+1, act,
                round(pch_v[t], 2), round(pds_v[t], 2),
                soc_pct, net,
            ])

        # Sheet 3: 新能源消纳 
        ws = wb.create_sheet("电能量_新能源消纳")
        hdr = ["时段","新能源预测(MW)","新能源上网(MW)","新能源弃风(MW)","时段弃风率(%)"]
        _write_header(ws, hdr, fill_color="E2EFDA")
        tr=tc=tw=0.0
        for t in range(T):
            r=round(renew[t],2); c=round(pc_v[t],2); w=round(pw_v[t],2)
            cr=round(c/r*100,4) if r>0 else 0.0
            _write_row(ws, t+2, [t+1, r, w, c, cr])
            tr+=r; tc+=c; tw+=w

        # Sheet 4: 辅助服务_调频需求曲线 
        ws = wb.create_sheet("辅助服务_调频需求曲线")
        hdr = ["时段","时刻","负荷均值(MW)","新能源均值(MW)",
               "上调AGC需求(MW)","下调AGC需求(MW)"]
        _write_header(ws, hdr, fill_color="FCE4D6")
        for t in range(T):
            _write_row(ws, t+2, [
                t+1, f"{t:02d}:00",
                round(load[t],1), round(renew[t],1),
                round(float(self.agc_up[t]),2),
                round(float(self.agc_dn[t]),2),
            ])

        # Sheet 5: 辅助服务_容量分配 
        ws = wb.create_sheet("辅助服务_容量分配")
        hdr = ["时段","时刻",
               "上调需求(MW)","火电上调(MW)","储能上调(MW)","上调合计(MW)","上调缺口(MW)",
               "下调需求(MW)","火电下调(MW)","储能下调(MW)","下调合计(MW)","下调缺口(MW)",
               "储能SOC(%)","时段AGC成本(元)"]
        _write_header(ws, hdr, fill_color="FCE4D6")
        total_agc = 0.0
        for t in range(T):
            th_up = sum(rup_v[g,t] for g in range(G))
            th_dn = sum(rdn_v[g,t] for g in range(G))
            ct = (sum(gen[g]["fm_cost"]*(rup_v[g,t]+rdn_v[g,t]) for g in range(G))
                  + sto["fm_cost"]*(sup_v[t]+sdn_v[t]))
            total_agc += ct
            _write_row(ws, t+2, [
                t+1, f"{t:02d}:00",
                round(float(self.agc_up[t]),2), round(th_up,2), round(sup_v[t],2),
                round(th_up+sup_v[t],2), round(slku_v[t],4),
                round(float(self.agc_dn[t]),2), round(th_dn,2), round(sdn_v[t],2),
                round(th_dn+sdn_v[t],2), round(slkd_v[t],4),
                round(sfm_v[t]*100,2), round(ct,0),
            ])

        # Sheet 6: 辅助服务_机组分配明细 
        ws = wb.create_sheet("辅助服务_机组分配明细")
        hdr = ["时段","时刻"]
        for g in range(G):
            hdr += [f"{gen[g]['name']}_上调(MW)", f"{gen[g]['name']}_下调(MW)"]
        hdr += ["储能_上调(MW)","储能_下调(MW)"]
        _write_header(ws, hdr, fill_color="FCE4D6")
        for t in range(T):
            row = [t+1, f"{t:02d}:00"]
            for g in range(G):
                row += [round(rup_v[g,t],2), round(rdn_v[g,t],2)]
            row += [round(sup_v[t],2), round(sdn_v[t],2)]
            _write_row(ws, t+2, row)

        #  Sheet 7: 电能量出清电价
        prices = self._prices
        if prices is not None:
            mcp      = prices["mcp"]
            util_arr = prices.get("util", np.zeros(T))

            ws2 = wb.create_sheet("电能量出清电价（逐时段）")
            hdr8 = ["时段","时刻","出清电价MCP(元/MWh)","净负荷率(%)"]
            _write_header(ws2, hdr8, fill_color="FFF2CC")
            for t in range(T):
                _write_row(ws2, t+2, [
                    t+1, f"{t:02d}:00",
                    round(float(mcp[t]), 2),
                    round(float(util_arr[t])*100, 2),
                ])
            stat_rows = [
                ["均值","─", round(mcp.mean(),2), round(util_arr.mean()*100,2)],
                ["峰值","─", round(mcp.max(),2),  round(util_arr.max()*100,2)],
                ["谷值","─", round(mcp.min(),2),  round(util_arr.min()*100,2)],
                ["峰谷差","─", round(mcp.max()-mcp.min(),2), "─"],
            ]
            for row in stat_rows:
                ws2.append(row)
            for r in range(T+2, T+6):
                for j in range(1, 5):
                    ws2.cell(r,j).font = Font(bold=True)
                    ws2.cell(r,j).fill = _fill("FFEB9C")

        wb.save(output_path)
        return self

    #  （4）可视化
    def save_charts(self, chart_dir):
        if not self.solved:
            print("  模型未求解，跳过可视化。"); return self
        os.makedirs(chart_dir, exist_ok=True)

        m   = self.model
        gen = self.thermal_units
        sto = self.storage_unit[0]
        T   = self.T
        G   = len(gen)
        E   = sto["energy_capacity"]
        load  = self.load_h
        renew = self.re_h
        ts    = np.arange(1, T+1)

        p_arr   = np.array([[_clip(value(m.p[g,t]))   for t in range(T)]
                             for g in range(G)])
        pch_arr = np.array([_clip(value(m.pch[t]))    for t in range(T)])
        pds_arr = np.array([_clip(value(m.pds[t]))    for t in range(T)])
        e_arr   = np.array([_clip(value(m.e[t]))      for t in range(T)])
        pw_arr  = np.array([_clip(value(m.pw[t]))     for t in range(T)])
        pc_arr  = np.array([_clip(value(m.pc[t]))     for t in range(T)])
        soc_arr = e_arr / E * 100
        rup_arr = np.array([[_clip(value(m.rup[g,t])) for t in range(T)]
                             for g in range(G)])
        rdn_arr = np.array([[_clip(value(m.rdn[g,t])) for t in range(T)]
                             for g in range(G)])
        sup_arr = np.array([_clip(value(m.sup[t]))    for t in range(T)])
        sdn_arr = np.array([_clip(value(m.sdn[t]))    for t in range(T)])

        prices = self._prices

        #  横坐标：1~24 整数 
        xticks = np.arange(1, T+1, 2)          
        xlabs  = [str(int(h)) for h in xticks]

        GRP = ["#1a3a5c","#2e75b6","#9dc3e6",
               "#7b3200","#c55a11","#f4b183","#ffd966",
               "#1e4620","#548235","#a9d18e","#d9ead3"]

        # 统一字体尺寸常量 
        FS_TICK  = 15   # 刻度字体
        FS_LABEL = 16   # 轴标签字体
        FS_TITLE = 15   # 子图标题字体
        FS_SUPTITLE = 16  # 总标题字体
        FS_LEGEND = 12  # 图例字体
        FW_LABEL = "bold"
        FW_TITLE = "bold"

        def _style(ax):
            ax.set_facecolor("white")
            ax.set_xlim(0.5, T+0.5)
            ax.set_xticks(xticks)
            ax.set_xticklabels(xlabs,
                               fontsize=FS_TICK, fontweight=FW_LABEL,
                               rotation=0, ha="center")
            ax.tick_params(axis="y", labelsize=FS_TICK)
            # y刻度加粗
            for lbl in ax.get_yticklabels():
                lbl.set_fontweight(FW_LABEL)
            ax.grid(axis="y", linestyle="--", lw=0.6, color="#cccccc", alpha=0.8)
            for sp in ax.spines.values(): sp.set_edgecolor("#cccccc")

        # 图1: 电力平衡调度图 
        fig, ax = plt.subplots(figsize=(14, 5.5))
        fig.patch.set_facecolor("white")
        bot = np.zeros(T); ptchs = []
        for g in range(G):
            c = GRP[g % len(GRP)]
            ax.bar(ts, p_arr[g], bottom=bot, color=c, width=0.85, linewidth=0, zorder=2)
            ptchs.append(mpatches.Patch(color=c, label=gen[g]["name"]))
            bot += p_arr[g]
        ax.bar(ts, pw_arr, bottom=bot, color="#70ad47", width=0.85, linewidth=0, zorder=2)
        ptchs.append(mpatches.Patch(color="#70ad47", label="新能源上网"))
        bot += pw_arr
        ax.bar(ts, pds_arr, bottom=bot, color="#ffc000", width=0.85, linewidth=0, zorder=2)
        ptchs.append(mpatches.Patch(color="#ffc000", label="储能放电"))
        ax.bar(ts, -pch_arr, color="#2e75b6", width=0.85, alpha=0.6, linewidth=0, zorder=2)
        ptchs.append(mpatches.Patch(color="#2e75b6", label="储能充电"))
        if pc_arr.sum() > 0.1:
            ax.bar(ts, pc_arr, bottom=bot, color="#ff4444", width=0.85,
                   alpha=0.5, linewidth=0, zorder=3, hatch="//")
            ptchs.append(mpatches.Patch(color="#ff4444", alpha=0.5, label="弃风"))
        ax.plot(ts, load, color="#c00000", lw=2.2, marker="o", ms=3.5, zorder=5)
        ptchs.append(mpatches.Patch(color="#c00000", label="系统负荷"))
        ax.set_title(
            f"电力平衡调度图（联合出清 v4-typical-deg，典型日{self.idx+1}）",
            fontsize=FS_TITLE, fontweight=FW_TITLE, pad=10)
        ax.set_xlabel("时段", fontsize=FS_LABEL, fontweight=FW_LABEL)
        ax.set_ylabel("功率 (MW)", fontsize=FS_LABEL, fontweight=FW_LABEL)
        _style(ax)
        ax.legend(handles=ptchs, loc="upper left", bbox_to_anchor=(1.01, 1.0),
                  fontsize=FS_LEGEND, framealpha=0.95, ncol=1)
        fig.tight_layout(rect=[0, 0, 0.83, 1])
        p1 = os.path.join(chart_dir, "fig1_power_balance.png")
        fig.savefig(p1, dpi=150, bbox_inches="tight"); plt.close(fig)

        # 图2: 储能调度计划 
        fig, ax1 = plt.subplots(figsize=(13, 4.5))
        fig.patch.set_facecolor("white")
        ax2 = ax1.twinx()
        bw = 0.38
        ax1.bar(ts-bw/2, pch_arr, width=bw, color="#2e75b6",
                alpha=0.85, label="充电(MW)")
        ax1.bar(ts+bw/2, pds_arr, width=bw, color="#ed7d31",
                alpha=0.85, label="放电(MW)")
        ax1.set_ylabel("充/放电功率 (MW)", fontsize=FS_LABEL, fontweight=FW_LABEL)
        ax2.plot(ts, soc_arr, color="#7030a0", lw=2.2, label="SOC(%)")
        ax2.axhline(sto["soc_min"]*100, color="#7030a0", ls=":", lw=1.2, alpha=0.6)
        ax2.axhline(sto["soc_max"]*100, color="#7030a0", ls=":", lw=1.2, alpha=0.6)
        ax2.set_ylabel("SOC (%)", fontsize=FS_LABEL, fontweight=FW_LABEL,
                       color="#7030a0")
        ax2.tick_params(axis="y", labelsize=FS_TICK, labelcolor="#7030a0")
        for lbl in ax2.get_yticklabels():
            lbl.set_fontweight(FW_LABEL)
        ax2.set_ylim(0, 115)
        ax1.set_title(
            f"储能调度计划（典型日{self.idx+1}）",
            fontsize=FS_TITLE, fontweight=FW_TITLE)
        ax1.set_xlabel("时段", fontsize=FS_LABEL, fontweight=FW_LABEL)
        _style(ax1)
        h1, l1 = ax1.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax1.legend(h1+h2, l1+l2, fontsize=FS_LEGEND, framealpha=0.95)
        fig.tight_layout()
        p2 = os.path.join(chart_dir, "fig2_storage.png")
        fig.savefig(p2, dpi=150, bbox_inches="tight"); plt.close(fig)

        # 图3: AGC容量分配 
        fig, (ax_u, ax_d) = plt.subplots(2, 1, figsize=(13, 8), sharex=True)
        fig.patch.set_facecolor("white")
        for ax, arr, dem, dem_label, req, req_color, ttl in [
            (ax_u, rup_arr, sup_arr, "储能上调",
             self.agc_up, "#c00000", "AGC上调容量分配"),
            (ax_d, rdn_arr, sdn_arr, "储能下调",
             self.agc_dn, "#2e75b6", "AGC下调容量分配"),
        ]:
            bot2 = np.zeros(T)
            for g in range(G):
                c = GRP[g % len(GRP)]
                ax.bar(ts, arr[g], bottom=bot2, color=c, width=0.85,
                       linewidth=0, alpha=0.85)
                bot2 += arr[g]
            ax.bar(ts, dem, bottom=bot2, color="#ffc000",
                   width=0.85, alpha=0.85, label=dem_label)
            ax.plot(ts, req, color=req_color, lw=2.2, ls="--",
                    label="需求")
            ax.set_ylabel("容量 (MW)", fontsize=FS_LABEL, fontweight=FW_LABEL)
            ax.set_title(ttl, fontsize=FS_TITLE, fontweight=FW_TITLE)
            ax.legend(fontsize=FS_LEGEND, framealpha=0.95)
            _style(ax)
        ax_d.set_xlabel("时段", fontsize=FS_LABEL, fontweight=FW_LABEL)
        fig.suptitle(f"AGC调频容量分配（典型日{self.idx+1}）",
                     fontsize=FS_SUPTITLE, fontweight=FW_TITLE)
        fig.tight_layout()
        p3 = os.path.join(chart_dir, "fig3_agc_allocation.png")
        fig.savefig(p3, dpi=150, bbox_inches="tight"); plt.close(fig)

        # fig4: 市场出清电价 
        if prices is not None:
            mcp  = prices["mcp"]
            util = prices.get("util", np.zeros(T))

            fig4, (ax_e, ax_a) = plt.subplots(2, 1, figsize=(13, 8), sharex=True)
            fig4.patch.set_facecolor("white")
            ax_e.plot(ts, mcp, color="#c00000", lw=2.5, marker="o", ms=5, zorder=5,
                      label=(f"MCP  均={mcp.mean():.0f}  峰={mcp.max():.0f}  "
                             f"谷={mcp.min():.0f}  峰谷差={mcp.max()-mcp.min():.0f}"
                             f" 元/MWh"))
            ax_e.fill_between(ts, mcp, alpha=0.12, color="#c00000")
            ax_e.set_ylabel("电价 (元/MWh)", fontsize=FS_LABEL, fontweight=FW_LABEL)
            ax_e.legend(fontsize=FS_LEGEND, framealpha=0.95)
            _style(ax_e)

            ax_a.bar(ts, util*100, width=0.8, color="#548235", alpha=0.65, label="净负荷率 (%)")
            ax_a.axhline(60, color="#888888", lw=1.0, ls=":", alpha=0.7)
            ax_a.axhline(70, color="#888888", lw=1.0, ls=":", alpha=0.7)
            ax_a.set_ylabel("净负荷率 (%)", fontsize=FS_LABEL, fontweight=FW_LABEL,
                            color="#548235")
            ax_a.tick_params(axis="y", labelsize=FS_TICK, labelcolor="#548235")
            for lbl in ax_a.get_yticklabels():
                lbl.set_fontweight(FW_LABEL)
            ax_a.set_xlabel("时段", fontsize=FS_LABEL, fontweight=FW_LABEL)
            ax_a.legend(fontsize=FS_LEGEND, framealpha=0.95)
            _style(ax_a)
            fig4.suptitle(f"日前市场出清电价（典型日{self.idx+1}）",
                          fontsize=FS_SUPTITLE, fontweight=FW_TITLE)
            fig4.tight_layout()
            p4 = os.path.join(chart_dir, "fig4_market_prices.png")
            fig4.savefig(p4, dpi=150, bbox_inches="tight"); plt.close(fig4)

        return self



#  主程序入口

def main():
    thermal_file        = "thermal_data_file.xlsx"
    storage_file        = "storage_data_file.xlsx"
    typical_days_file   = "load_re_typical_days.xlsx"

    TYPICAL_DAY_INDEX = 1

    reserve_config = dict(spinning_reserve_ratio=0.12, per_unit_reserve_ratio=0.17)
    agc_config     = dict(
        storage_ramp_ratio=0.30, soc_recall_tol=0.30, energy_neutral=False,
    )

    output_path = f"day_ahead_joint_results_typical{TYPICAL_DAY_INDEX+1}.xlsx"
    chart_dir   = f"charts_joint_typical{TYPICAL_DAY_INDEX+1}"

    market = DayAheadJointMarket(
        thermal_data_file         = thermal_file,
        storage_data_file         = storage_file,
        load_re_typical_days_file = typical_days_file,
        cost_curtailment          = 300.0,
        index                     = TYPICAL_DAY_INDEX,
        initial_status            = [1,1,1,0,0,0,0,0,0,0,0,0],
        initial_on_hours          = None,
        initial_off_hours         = None,
        reserve_config            = reserve_config,
        agc_config                = agc_config,
    )

    (market
     .build()
     .solve(solver_name="gurobi", tee=False, time_limit=600)
     .save_results(output_path)
     .save_charts(chart_dir)
    )

    print( "=" * 65)
    print("  联合出清完成！")
    print(f"  结果文件: {output_path}")
    print(f"  图表目录: {chart_dir}")
    if market._prices:
        p = market._prices
        mcp = p["mcp"]
        print(f"  MCP: 均={mcp.mean():.1f}  峰={mcp.max():.1f}  "
              f"谷={mcp.min():.1f}  峰谷差={mcp.max()-mcp.min():.1f} 元/MWh")
    print("=" * 65)


if __name__ == "__main__":
    main()