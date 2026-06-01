# -*- coding: utf-8 -*-
"""
Created on Tue Apr 14 14:06:46 2026

@author: lucky
"""
"""PSO upper-level model for storage sizing."""

import importlib.util
import itertools
import os
import tempfile
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import openpyxl
import pandas as pd
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

warnings.filterwarnings("ignore")
plt.rcParams["font.sans-serif"] = [
    "WenQuanYi Zen Hei", "Noto Sans CJK JP", "SimHei",
    "Arial Unicode MS", "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BASE_DIR)
MERGED_CODE_DIR = os.path.join(PROJECT_ROOT, "03 时序生产模拟")

DAY_AHEAD_FILE = os.path.join(MERGED_CODE_DIR, "日前联合市场出清.py")
REAL_TIME_FILE = os.path.join(MERGED_CODE_DIR, "实时联合市场出清.py")
THERMAL_FILE = os.path.join(MERGED_CODE_DIR, "thermal_data_file.xlsx")
STORAGE_TEMPLATE = os.path.join(MERGED_CODE_DIR, "storage_data_file.xlsx")
TYPICAL_DAYS_FILE = os.path.join(MERGED_CODE_DIR, "load_re_typical_days.xlsx")
REAL_SCENARIOS_FILE = os.path.join(MERGED_CODE_DIR, "load_renewable_real_date.xlsx")
STORAGE_SHEET_NAME = "储能系统数据"

TYPICAL_DAY_WEIGHTS = np.array([22.2, 24.2, 12.8, 14.2, 8.0, 18.7], dtype=float)
TYPICAL_DAY_WEIGHTS = TYPICAL_DAY_WEIGHTS / TYPICAL_DAY_WEIGHTS.sum()
FIXED_AGC_CAPACITY_PRICE = 30.0


def _load_module(module_name, file_path):
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


DayAheadJointMarket = _load_module("day_ahead_market_module", DAY_AHEAD_FILE).DayAheadJointMarket
RTJointMarketMPC = _load_module("real_time_market_module", REAL_TIME_FILE).RTJointMarketMPC


def _border():
    side = Side(style="thin", color="000000")
    return Border(left=side, right=side, top=side, bottom=side)


def _fill(color):
    return PatternFill("solid", fgColor=color)


def _write_header(ws, headers, row=1, fill_color=None):
    fill = _fill(fill_color) if fill_color else None
    for col, header in enumerate(headers, 1):
        cell = ws.cell(row, col, header)
        cell.font = Font(bold=True, size=10)
        cell.border = _border()
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        if fill:
            cell.fill = fill
        ws.column_dimensions[get_column_letter(col)].width = max(len(str(header)) * 1.6 + 2, 12)


def _write_row(ws, row_idx, values, n_center=2):
    for col, value in enumerate(values, 1):
        cell = ws.cell(row_idx, col, value)
        cell.font = Font(size=10)
        cell.border = _border()
        cell.alignment = (
            Alignment(horizontal="center", vertical="center")
            if col <= n_center else
            Alignment(horizontal="right", vertical="center")
        )


def compute_planning_cost_per_day(E, P, C_E, C_P, gamma, Y_year, alpha, zeta):
    investment = C_E * E + C_P * P
    rho = gamma * (1 + gamma) ** Y_year / ((1 + gamma) ** Y_year - 1)
    opex = alpha * investment
    residual = zeta * investment / (1 + gamma) ** Y_year
    return (rho * investment + opex - residual) / 365.0


def _create_storage_override_file(storage_power_mw, storage_capacity_mwh):
    df = pd.read_excel(STORAGE_TEMPLATE, sheet_name=STORAGE_SHEET_NAME)
    if "额定功率(MW)" in df.columns:
        df["额定功率(MW)"] = df["额定功率(MW)"].astype(float)
        df.loc[:, "额定功率(MW)"] = float(storage_power_mw)
    if "容量(MWh)" in df.columns:
        df["容量(MWh)"] = df["容量(MWh)"].astype(float)
        df.loc[:, "容量(MWh)"] = float(storage_capacity_mwh)

    fd, temp_path = tempfile.mkstemp(prefix="storage_override_", suffix=".xlsx", dir=BASE_DIR)
    os.close(fd)
    with pd.ExcelWriter(temp_path, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name=STORAGE_SHEET_NAME, index=False)
    return temp_path


def call_lower_model(E, P):
    storage_file = _create_storage_override_file(P, E)
    reserve_config = dict(spinning_reserve_ratio=0.10, per_unit_reserve_ratio=0.20)
    agc_config = dict(storage_ramp_ratio=0.30, soc_recall_tol=0.30, energy_neutral=False)
    initial_status = [1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0]

    try:
        day_details = []
        weighted_energy_rev = 0.0
        weighted_agc_rev = 0.0
        weighted_total_rev = 0.0

        for typical_day_idx in range(1, len(TYPICAL_DAY_WEIGHTS) + 1):
            da_market = DayAheadJointMarket(
                thermal_data_file=THERMAL_FILE,
                storage_data_file=storage_file,
                load_re_typical_days_file=TYPICAL_DAYS_FILE,
                cost_curtailment=300.0,
                index=typical_day_idx - 1,
                initial_status=initial_status,
                initial_on_hours=None,
                initial_off_hours=None,
                reserve_config=reserve_config,
                agc_config=agc_config,
            )
            da_market.build().solve(solver_name="gurobi", tee=False, time_limit=600)
            da_data = da_market.export_results_data()

            rt_market = RTJointMarketMPC(
                wind_pen=200.0,
                slack_pen=50.0,
                soc_track_pen=10.0,
                dev_pen=55.0,
                dev_band=0.30,
                agc_cap_pct=0.05,
            )
            rt_market.load_data(
                thermal_file=THERMAL_FILE,
                storage_file=storage_file,
                da_file="",
                da_data=da_data,
                load_re_real_file=REAL_SCENARIOS_FILE,
                typical_day_idx=typical_day_idx,
            )
            rt_market.solve()
            
            delta_bar_i = float(rt_market._deg_results["delta_bar"])

            rt_market._compute_prices()

            day_energy_rev = 0.0
            day_agc_rev = 0.0
            for scenario_idx in range(rt_market.N_SC):
                prob = float(rt_market.probs[scenario_idx])
                x_dis = rt_market.results[scenario_idx][1]
                x_cha = rt_market.results[scenario_idx][2]
                x_rsup = rt_market.results[scenario_idx][8]
                x_rsdn = rt_market.results[scenario_idx][9]
                mcp_sc = rt_market._prices["mcp_sc"][scenario_idx]
                dt = float(rt_market.DT)

                energy_rev_si = float(np.sum(mcp_sc * (x_dis - x_cha) * dt))
                agc_rev_si = float(np.sum(FIXED_AGC_CAPACITY_PRICE * (x_rsup + x_rsdn) * dt))
                day_energy_rev += prob * energy_rev_si
                day_agc_rev += prob * agc_rev_si

            day_total_rev = day_energy_rev + day_agc_rev
            weight = float(TYPICAL_DAY_WEIGHTS[typical_day_idx - 1])
            weighted_energy_rev += weight * day_energy_rev
            weighted_agc_rev += weight * day_agc_rev
            weighted_total_rev += weight * day_total_rev
            day_details.append(
                {
                    "typical_day": typical_day_idx,
                    "weight":      weight,
                    "energy_rev":  day_energy_rev,
                    "agc_rev":     day_agc_rev,
                    "total_rev":   day_total_rev,
                    "delta_bar":   delta_bar_i,
                }
            )

        # 系统级日折旧率：典型日权重加权求和
        delta_system = float(sum(
            float(TYPICAL_DAY_WEIGHTS[d["typical_day"] - 1]) * d["delta_bar"]
            for d in day_details
        ))

        # 储能预计使用年限 
        life_years = (
            1.0 / (delta_system * 365.0)
            if delta_system > 1e-12
            else float("inf")
        )

        print(f"\n  [折旧率] delta_system = {delta_system:.6e}  "
              f"→ life_years = {life_years:.2f} 年")

        return {
            "energy_rev":   weighted_energy_rev,
            "agc_rev":      weighted_agc_rev,
            "total_rev":    weighted_total_rev,
            "day_details":  day_details,
            # 折旧率相关返回值 
            "delta_system": delta_system,   # 系统级日折旧率
            "life_years":   life_years,     # 预计使用年限（年），供上层 Y_year 使用
        }
    finally:
        if os.path.exists(storage_file):
            os.remove(storage_file)


class PSOUpperModel:
    _E_LO, _E_HI = 400.0, 2000.0
    _P_LO, _P_HI = 100.0, 1000.0
    _DURATION_LO, _DURATION_HI = 2.0, 4.0

    def __init__(
        self,
        n_particles=25,
        max_iter=40,
        planning_params=None,
        E_bounds=None,
        P_bounds=None,
        w_max=0.9,
        w_min=0.4,
        c1=2.0,
        c2=2.0,
        result_dir="pso_results",
        verbose=True,
        diversity_E_thr=20.0,
        diversity_P_thr=10.0,
        diversity_gens=3,
        mutation_sigma_E=50.0,
        mutation_sigma_P=20.0,
        mutation_rate_init=0.20,
        mutation_rate_final=0.05,
        max_retries=3,
    ):
        self.result_dir = os.path.join(BASE_DIR, result_dir)
        self.verbose = verbose
        os.makedirs(self.result_dir, exist_ok=True)

        defaults = dict(C_E=1500.0, C_P=800.0, gamma=0.06, alpha=0.02, zeta=0.05)
        self.pp = {**defaults, **(planning_params or {})}
        self._Y_year_fallback = float(self.pp.pop("Y_year", 15.0))

        self.E_bounds = E_bounds if E_bounds else (self._E_LO, self._E_HI)
        self.P_bounds = P_bounds if P_bounds else (self._P_LO, self._P_HI)
        self.duration_bounds = (self._DURATION_LO, self._DURATION_HI)

        self.n_particles = n_particles
        self.max_iter = max_iter
        self.w_max = w_max
        self.w_min = w_min
        self.c1 = c1
        self.c2 = c2
        self.max_retries = max_retries

        self.diversity_E_thr = diversity_E_thr
        self.diversity_P_thr = diversity_P_thr
        self.diversity_gens = diversity_gens

        self.mutation_sigma_E = mutation_sigma_E
        self.mutation_sigma_P = mutation_sigma_P
        self.mutation_rate_init = mutation_rate_init
        self.mutation_rate_final = mutation_rate_final

        self.gbest_pos = None
        self.gbest_fitness = -np.inf
        self.gbest_revenue = None
        self.history = []
        self._detail_log = []
        self._cache = {}
        self.init_particle = self._load_initial_particle()

        print("\n" + "=" * 68)
        print("PSO upper model initialized")
        print(f"Search bounds: E in {self.E_bounds} MWh, P in {self.P_bounds} MW")
        print(f"Duration constraint: {self.duration_bounds[0]:.1f}~{self.duration_bounds[1]:.1f} h")
        print(f"Initial benchmark particle: E={self.init_particle[0]:.1f} MWh, "
              f"P={self.init_particle[1]:.1f} MW")
        print(f"Typical-day weights: {np.round(TYPICAL_DAY_WEIGHTS, 4).tolist()}")
        print(f"Fixed AGC capacity price: {FIXED_AGC_CAPACITY_PRICE} yuan/MWh")
        print(f"[Y_year] 规划年限由下层雨流折旧率动态返回，"
              f"后备默认值 = {self._Y_year_fallback:.1f} 年")
        print(f"Early-stop (diversity) | E_std<{self.diversity_E_thr}, "
              f"P_std<{self.diversity_P_thr}, consecutive_gens={self.diversity_gens}")
        print(f"Gaussian mutation | sigma_E={self.mutation_sigma_E}, "
              f"sigma_P={self.mutation_sigma_P}, "
              f"rate: {self.mutation_rate_init:.0%}→{self.mutation_rate_final:.0%}")
        print(f"Particle retry | max_retries={self.max_retries}")
        print("=" * 68)

    def _load_initial_particle(self):
        df = pd.read_excel(STORAGE_TEMPLATE, sheet_name=STORAGE_SHEET_NAME)
        p0 = float(df.loc[0, "额定功率(MW)"])
        e0 = float(df.loc[0, "容量(MWh)"])
        return self._project_to_feasible(e0, p0)

    def _project_to_feasible(self, E, P):
        E_lo, E_hi = self.E_bounds
        P_lo, P_hi = self.P_bounds
        d_lo, d_hi = self.duration_bounds

        p_min = max(P_lo, E_lo / d_hi)
        p_max = min(P_hi, E_hi / d_lo)
        P = float(np.clip(P, p_min, p_max))

        e_min = max(E_lo, d_lo * P)
        e_max = min(E_hi, d_hi * P)
        E = float(np.clip(E, e_min, e_max))
        return np.array([E, P], dtype=float)

    def _sample_random_particle(self):
        E_lo, E_hi = self.E_bounds
        P_lo, P_hi = self.P_bounds
        d_lo, d_hi = self.duration_bounds

        p_min = max(P_lo, E_lo / d_hi)
        p_max = min(P_hi, E_hi / d_lo)
        P = np.random.uniform(p_min, p_max)
        d_min = max(d_lo, E_lo / P)
        d_max = min(d_hi, E_hi / P)
        duration = np.random.uniform(d_min, d_max)
        return self._project_to_feasible(P * duration, P)

    def _init_particles_grid(self, N):
        pos = np.zeros((N, 2), dtype=float)
        pos[0, :] = self.init_particle

        grid_side = max(2, int(np.round(np.sqrt(N - 1))))
        grid_n = grid_side * grid_side

        E_lo, E_hi = self.E_bounds
        P_lo, P_hi = self.P_bounds
        d_lo, d_hi = self.duration_bounds

        p_min = max(P_lo, E_lo / d_hi)
        p_max = min(P_hi, E_hi / d_lo)
        grid_E_vals = np.linspace(E_lo, E_hi, grid_side)
        grid_P_vals = np.linspace(p_min, p_max, grid_side)

        grid_idx = 1
        for ge, gp in itertools.product(grid_E_vals, grid_P_vals):
            if grid_idx >= N:
                break
            pos[grid_idx, :] = self._project_to_feasible(ge, gp)
            grid_idx += 1

        for i in range(grid_idx, N):
            pos[i, :] = self._sample_random_particle()

        print(f"  [初始化] 基准粒子1个 + 网格粒子{grid_idx - 1}个({grid_side}×{grid_side}) "
              f"+ 随机粒子{N - grid_idx}个，共{N}个")
        return pos

    def _evaluate(self, E, P):
        key = (round(E, 1), round(P, 1))
        if key not in self._cache:
            self._cache[key] = call_lower_model(E, P)
        revenue = self._cache[key]

        # Y_year 从下层动态读取，替代原固定值 
        Y_year = float(revenue.get("life_years", self._Y_year_fallback))

        cost_per_day = compute_planning_cost_per_day(
            E, P,
            self.pp["C_E"], self.pp["C_P"],
            self.pp["gamma"],
            Y_year,           # ← 动态年限，由下层折旧率决定
            self.pp["alpha"], self.pp["zeta"],
        )
        fitness = revenue["total_rev"] - cost_per_day
        return fitness, revenue, cost_per_day

    def _evaluate_with_retry(self, E_init, P_init, particle_idx, iter_idx):
        E, P = E_init, P_init
        for attempt in range(self.max_retries + 1):
            try:
                fitness, revenue, cost_per_day = self._evaluate(E, P)
                if attempt > 0:
                    print(
                        f"  [重试成功] It{iter_idx:02d}/P{particle_idx:02d} "
                        f"第{attempt}次重采样后求解成功: E={E:.1f} MWh, P={P:.1f} MW"
                    )
                return fitness, revenue, cost_per_day, E, P
            except Exception as exc:
                if attempt < self.max_retries:
                    new_pos = self._sample_random_particle()
                    E, P = float(new_pos[0]), float(new_pos[1])
                    print(
                        f"  [跳过/重试] It{iter_idx:02d}/P{particle_idx:02d} "
                        f"第{attempt + 1}次求解失败（{exc.__class__.__name__}: {exc}），"
                        f"重新采样: E={E:.1f} MWh, P={P:.1f} MW"
                    )
                else:
                    print(
                        f"  [跳过] It{iter_idx:02d}/P{particle_idx:02d} "
                        f"连续 {self.max_retries + 1} 次求解均失败，本轮跳过该粒子。"
                        f"最后错误: {exc.__class__.__name__}: {exc}"
                    )
        return None, None, None, E_init, P_init

    def run(self):
        np.random.seed(42)
        N = self.n_particles
        Imax = self.max_iter
        E_lo, E_hi = self.E_bounds
        P_lo, P_hi = self.P_bounds
        v_max = np.array([(E_hi - E_lo) * 0.2, (P_hi - P_lo) * 0.2])

        pos = self._init_particles_grid(N)
        vel = np.column_stack([
            np.random.uniform(-(E_hi - E_lo) * 0.1, (E_hi - E_lo) * 0.1, N),
            np.random.uniform(-(P_hi - P_lo) * 0.1, (P_hi - P_lo) * 0.1, N),
        ])

        pbest_pos = pos.copy()
        pbest_fit = np.full(N, -np.inf)
        self.gbest_pos = pos[0].copy()
        self.gbest_fitness = -np.inf
        self.gbest_revenue = None
        self.history = []
        self._detail_log = []

        _diversity_stall_count = 0

        for it in range(Imax):
            w = self.w_max - (self.w_max - self.w_min) * it / max(Imax - 1, 1)
            mutation_rate = (
                self.mutation_rate_init
                + (self.mutation_rate_final - self.mutation_rate_init) * it / max(Imax - 1, 1)
            )

            iter_fits = []

            for i in range(N):
                pos[i, :] = self._project_to_feasible(pos[i, 0], pos[i, 1])
                E_i = float(pos[i, 0])
                P_i = float(pos[i, 1])

                fit, revenue, cost_d, E_used, P_used = self._evaluate_with_retry(
                    E_i, P_i, particle_idx=i + 1, iter_idx=it + 1
                )

                if fit is None:
                    iter_fits.append(-np.inf)
                    pos[i, :] = pbest_pos[i, :].copy()
                    log_entry = {
                        "iter": it + 1, "particle": i + 1,
                        "E": round(E_i, 1), "P": round(P_i, 1),
                        "duration_h": round(E_i / P_i, 4),
                        "fitness": "SKIPPED",
                        "weighted_total": "", "weighted_energy": "",
                        "weighted_agc": "", "cost_per_day": "",
                        "life_years": "", "delta_system": "",
                    }
                    for k in range(1, len(TYPICAL_DAY_WEIGHTS) + 1):
                        log_entry[f"day{k}_weight"] = ""
                        log_entry[f"day{k}_energy"] = ""
                        log_entry[f"day{k}_agc"] = ""
                        log_entry[f"day{k}_total"] = ""
                        log_entry[f"day{k}_delta"] = ""
                    self._detail_log.append(log_entry)
                    continue

                if E_used != E_i or P_used != P_i:
                    pos[i, :] = np.array([E_used, P_used])
                    E_i, P_i = E_used, P_used

                iter_fits.append(fit)

                # 读取动态年限和折旧率
                life_years_i   = float(revenue.get("life_years",   self._Y_year_fallback))
                delta_system_i = float(revenue.get("delta_system", float("nan")))

                if self.verbose:
                    print(
                        f"[It{it+1:02d}/P{i+1:02d}] E={E_i:7.1f}MWh P={P_i:6.1f}MW | "
                        f"duration={E_i/P_i:4.2f}h | "
                        f"Y_year={life_years_i:5.2f}y | "
                        f"fitness={fit:12.2f} | "
                        f"energy={revenue['energy_rev']:12.2f} | "
                        f"agc={revenue['agc_rev']:12.2f} | "
                        f"cost={cost_d:10.2f}"
                    )

                log_entry = {
                    "iter": it + 1, "particle": i + 1,
                    "E": round(E_i, 1), "P": round(P_i, 1),
                    "duration_h": round(E_i / P_i, 4),
                    "fitness": round(fit, 2),
                    "weighted_total":  round(revenue["total_rev"],  2),
                    "weighted_energy": round(revenue["energy_rev"], 2),
                    "weighted_agc":    round(revenue["agc_rev"],    2),
                    "cost_per_day":    round(cost_d, 2),
                    "life_years":   round(life_years_i,   4),
                    "delta_system": round(delta_system_i, 8),
                }
                for detail in revenue["day_details"]:
                    k = detail["typical_day"]
                    log_entry[f"day{k}_weight"] = round(detail["weight"],     6)
                    log_entry[f"day{k}_energy"] = round(detail["energy_rev"], 2)
                    log_entry[f"day{k}_agc"]    = round(detail["agc_rev"],    2)
                    log_entry[f"day{k}_total"]  = round(detail["total_rev"],  2)
                    log_entry[f"day{k}_delta"]  = round(detail["delta_bar"],  8)
                self._detail_log.append(log_entry)

                if fit > pbest_fit[i]:
                    pbest_fit[i] = fit
                    pbest_pos[i, :] = [E_i, P_i]

                if fit > self.gbest_fitness:
                    self.gbest_fitness = fit
                    self.gbest_pos = np.array([E_i, P_i])
                    self.gbest_revenue = revenue
                    print(
                        f"  >>> Global best updated: E={E_i:.1f} MWh, P={P_i:.1f} MW, "
                        f"fitness={fit:.2f}, Y_year={life_years_i:.2f}y"
                    )

            r1 = np.random.rand(N, 2)
            r2 = np.random.rand(N, 2)
            vel = (
                w * vel
                + self.c1 * r1 * (pbest_pos - pos)
                + self.c2 * r2 * (self.gbest_pos - pos)
            )
            vel = np.clip(vel, -v_max, v_max)
            pos = pos + vel
            for i in range(N):
                pos[i, :] = self._project_to_feasible(pos[i, 0], pos[i, 1])

            gbest_idx = int(np.argmin(np.linalg.norm(pos - self.gbest_pos, axis=1)))
            mutated_count = 0
            for i in range(N):
                if i == gbest_idx:
                    continue
                if np.random.rand() < mutation_rate:
                    noise = np.array([
                        np.random.randn() * self.mutation_sigma_E,
                        np.random.randn() * self.mutation_sigma_P,
                    ])
                    pos[i, :] = self._project_to_feasible(
                        pos[i, 0] + noise[0], pos[i, 1] + noise[1],
                    )
                    mutated_count += 1

            valid_fits = [f for f in iter_fits if f > -np.inf]
            E_std = float(np.std(pos[:, 0]))
            P_std = float(np.std(pos[:, 1]))

            self.history.append(
                {
                    "iter": it + 1, "w": round(w, 4),
                    "mutation_rate":    round(mutation_rate, 4),
                    "gbest_E":          round(float(self.gbest_pos[0]), 1),
                    "gbest_P":          round(float(self.gbest_pos[1]), 1),
                    "gbest_duration_h": round(float(self.gbest_pos[0] / self.gbest_pos[1]), 4),
                    "gbest_fitness":    round(float(self.gbest_fitness), 2),
                    "gbest_life_years": round(
                        float(self.gbest_revenue.get("life_years", self._Y_year_fallback)), 4
                    ) if self.gbest_revenue else "",
                    "best_fitness":  round(float(np.max(valid_fits)),  2) if valid_fits else "N/A",
                    "mean_fitness":  round(float(np.mean(valid_fits)), 2) if valid_fits else "N/A",
                    "worst_fitness": round(float(np.min(valid_fits)),  2) if valid_fits else "N/A",
                    "skipped":  iter_fits.count(-np.inf),
                    "mutated":  mutated_count,
                    "E_std":    round(E_std, 2),
                    "P_std":    round(P_std, 2),
                }
            )
            print(
                f"\nIteration {it+1:02d} done | w={w:.3f} | mut_rate={mutation_rate:.2%} | "
                f"mutated={mutated_count}/{N-1} | "
                f"best E={self.gbest_pos[0]:.1f} P={self.gbest_pos[1]:.1f} | "
                f"duration={self.gbest_pos[0]/self.gbest_pos[1]:.2f}h | "
                f"fitness={self.gbest_fitness:.2f} | "
                f"E_std={E_std:.1f} P_std={P_std:.1f} | "
                f"skipped={iter_fits.count(-np.inf)}/{N}\n"
            )

            if E_std < self.diversity_E_thr and P_std < self.diversity_P_thr:
                _diversity_stall_count += 1
                print(
                    f"  [多样性不足 {_diversity_stall_count}/{self.diversity_gens}] "
                    f"E_std={E_std:.2f}<{self.diversity_E_thr}, "
                    f"P_std={P_std:.2f}<{self.diversity_P_thr}"
                )
            else:
                _diversity_stall_count = 0

            if _diversity_stall_count >= self.diversity_gens:
                print(
                    f"\n[早停] 连续 {self.diversity_gens} 代种群多样性不足 "
                    f"（E_std={E_std:.2f} MWh < {self.diversity_E_thr}，"
                    f"P_std={P_std:.2f} MW < {self.diversity_P_thr}），"
                    f"提前终止迭代（第 {it + 1} 代）。"
                )
                break

        return self

    def save_results(self):
        if self.gbest_pos is None:
            print("PSO has not been run yet.")
            return self

        out_xlsx = os.path.join(self.result_dir, "pso_results.xlsx")
        out_chart = os.path.join(self.result_dir, "pso_convergence.png")
        wb = openpyxl.Workbook()

        #  Sheet1: PSO迭代统计
        ws1 = wb.active
        ws1.title = "PSO迭代统计"
        _write_header(
            ws1,
            [
                "迭代次数", "惯性权重w", "扰动概率",
                "全局最优E(MWh)", "全局最优P(MW)", "全局最优时长(h)",
                "全局最优适应度(元/天)", "全局最优规划年限(年)",   
                "本迭代最优(元/天)", "本迭代均值(元/天)", "本迭代最差(元/天)",
                "本迭代跳过粒子数", "本迭代扰动粒子数",
                "种群E标准差(MWh)", "种群P标准差(MW)",
            ],
            fill_color="D9E1F2",
        )
        for row_idx, item in enumerate(self.history, 2):
            _write_row(ws1, row_idx, [
                item["iter"], item["w"], item["mutation_rate"],
                item["gbest_E"], item["gbest_P"], item["gbest_duration_h"],
                item["gbest_fitness"], item.get("gbest_life_years", ""),  
                item["best_fitness"], item["mean_fitness"], item["worst_fitness"],
                item.get("skipped", 0), item.get("mutated", 0),
                item.get("E_std", ""), item.get("P_std", ""),
            ])

        #  Sheet2: 粒子详细日志
        ws2 = wb.create_sheet("粒子详细日志")
        headers = [
            "迭代", "粒子", "E(MWh)", "P(MW)", "时长(h)", "适应度(元/天)",
            "加权总收益(元/天)", "加权实时电能量收益(元/天)",
            "加权辅助服务收益(元/天)", "日均规划成本(元/天)",
            "规划年限Y_year(年)",   
            "系统级日折旧率δ",     
        ]
        for k in range(1, len(TYPICAL_DAY_WEIGHTS) + 1):
            headers += [
                f"典型日{k}权重", f"典型日{k}电能量收益",
                f"典型日{k}辅助服务收益", f"典型日{k}总收益",
                f"典型日{k}日折旧率δ",  
            ]
        _write_header(ws2, headers, fill_color="E2EFDA")
        for row_idx, item in enumerate(self._detail_log, 2):
            row = [
                item["iter"], item["particle"],
                item["E"], item["P"], item["duration_h"], item["fitness"],
                item["weighted_total"], item["weighted_energy"],
                item["weighted_agc"], item["cost_per_day"],
                item.get("life_years",   ""),   
                item.get("delta_system", ""),   
            ]
            for k in range(1, len(TYPICAL_DAY_WEIGHTS) + 1):
                row += [
                    item.get(f"day{k}_weight", ""),
                    item.get(f"day{k}_energy", ""),
                    item.get(f"day{k}_agc",    ""),
                    item.get(f"day{k}_total",  ""),
                    item.get(f"day{k}_delta",  ""),  
                ]
            _write_row(ws2, row_idx, row, n_center=6)

        # Sheet3: 最优解汇总
        ws3 = wb.create_sheet("最优解汇总")
        _write_header(ws3, ["项目", "数值", "单位", "说明"], fill_color="FFF2CC")
        best_E, best_P = float(self.gbest_pos[0]), float(self.gbest_pos[1])
        revenue = self.gbest_revenue
        best_life = float(revenue.get("life_years", self._Y_year_fallback))
        best_delta = float(revenue.get("delta_system", float("nan")))
        cost_d = compute_planning_cost_per_day(
            best_E, best_P,
            self.pp["C_E"], self.pp["C_P"],
            self.pp["gamma"],
            best_life,
            self.pp["alpha"], self.pp["zeta"],
        )
        rows = [
            ("最优储能容量E",         round(best_E, 1),          "MWh",  "PSO全局最优解"),
            ("最优储能功率P",         round(best_P, 1),          "MW",   "PSO全局最优解"),
            ("最优储能时长",          round(best_E / best_P, 4), "h",    "满足 2~4h 约束"),
            ("净日均收益（适应度）",   round(self.gbest_fitness,  2), "元/天", "加权总收益 - 日均规划成本"),
            ("加权实时电能量收益",     round(revenue["energy_rev"], 2), "元/天", "上层直接读取下层内部变量计算"),
            ("加权辅助服务收益",       round(revenue["agc_rev"],   2), "元/天",
             f"容量价格固定 {FIXED_AGC_CAPACITY_PRICE} 元/MWh"),
            ("加权总收益",            round(revenue["total_rev"],  2), "元/天", "实时电能量收益 + 辅助服务收益"),
            ("日均规划成本",          round(cost_d, 2), "元/天", "规划成本折现到日均（含动态Y_year）"),
            # ── 新增折旧率相关行 ──────────────────────────────
            ("规划年限Y_year（动态）", round(best_life, 4),  "年",  "由下层雨流折旧率计算得出，非固定值"),
            ("系统级日折旧率δ_system", round(best_delta, 8), "1/天", "Σ(典型日权重×δ_bar_i)"),
            # ─────────────────────────────────────────────────
            ("初始化基准粒子容量",     round(self.init_particle[0], 1), "MWh", "仅初始化固定，后续参与更新"),
            ("初始化基准粒子功率",     round(self.init_particle[1], 1), "MW",  "仅初始化固定，后续参与更新"),
        ]
        for detail in revenue["day_details"]:
            k = detail["typical_day"]
            rows.append((f"典型日{k}权重",         round(detail["weight"],     6), "-",    "典型日边际权重"))
            rows.append((f"典型日{k}电能量收益",   round(detail["energy_rev"], 2), "元/天", "已含场景权重"))
            rows.append((f"典型日{k}辅助服务收益", round(detail["agc_rev"],    2), "元/天", "已含场景权重"))
            rows.append((f"典型日{k}总收益",       round(detail["total_rev"],  2), "元/天", "典型日未乘边际权重前收益"))
            rows.append((f"典型日{k}日折旧率δ",    round(detail["delta_bar"],  8), "1/天",  "雨流+日历老化综合折旧率"))
        for row_idx, row in enumerate(rows, 2):
            _write_row(ws3, row_idx, list(row), n_center=0)

        wb.save(out_xlsx)
        print(f"Excel results saved: {out_xlsx}")
        self._plot_convergence(out_chart)
        return self

    def _plot_convergence(self, save_path):
        iters  = [item["iter"] for item in self.history]
        g_fit  = [item["gbest_fitness"] for item in self.history]
        iter_best = [
            item["best_fitness"] if item["best_fitness"] != "N/A" else float("nan")
            for item in self.history
        ]
        iter_mean = [
            item["mean_fitness"] if item["mean_fitness"] != "N/A" else float("nan")
            for item in self.history
        ]
        g_E    = [item["gbest_E"] for item in self.history]
        g_P    = [item["gbest_P"] for item in self.history]
        e_std  = [item.get("E_std", float("nan")) for item in self.history]
        p_std  = [item.get("P_std", float("nan")) for item in self.history]
        g_life = [
            item.get("gbest_life_years", float("nan"))
            for item in self.history
        ]

        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        fig.patch.set_facecolor("white")
        fig.suptitle("PSO upper model convergence", fontsize=14, fontweight="bold")

        def _style(ax):
            ax.grid(linestyle="--", lw=0.7, color="#cccccc", alpha=0.8)
            ax.set_facecolor("white")

        ax = axes[0, 0]
        ax.plot(iters, g_fit,    "o-",  color="#c00000", lw=2.2, ms=5, label="全局最佳值")
        ax.plot(iters, iter_best, "s--", color="#7030a0", lw=1.8, ms=4, alpha=0.9, label="各代最佳值")
        ax.plot(iters, iter_mean, "^:",  color="#2e75b6", lw=1.6, ms=4, alpha=0.8, label="各代平均值")
        ax.set_title("适应度收敛曲线", fontsize=11, fontweight="bold")
        ax.set_xlabel("迭代次数"); ax.set_ylabel("元/天")
        ax.legend(fontsize=9); _style(ax)

        ax = axes[0, 1]
        ax.plot(iters, g_E, "o-", color="#548235", lw=2.2, ms=5)
        ax.set_title("全局最优 E 收敛", fontsize=11, fontweight="bold")
        ax.set_xlabel("迭代次数"); ax.set_ylabel("MWh"); _style(ax)

        ax = axes[0, 2]
        ax.plot(iters, g_P, "o-", color="#ed7d31", lw=2.2, ms=5)
        ax.set_title("全局最优 P 收敛", fontsize=11, fontweight="bold")
        ax.set_xlabel("迭代次数"); ax.set_ylabel("MW"); _style(ax)

        ax = axes[1, 0]
        if self._detail_log:
            all_E  = [item["E"]    for item in self._detail_log if item["fitness"] != "SKIPPED"]
            all_P  = [item["P"]    for item in self._detail_log if item["fitness"] != "SKIPPED"]
            all_it = [item["iter"] for item in self._detail_log if item["fitness"] != "SKIPPED"]
            scatter = ax.scatter(all_E, all_P, c=all_it, cmap="Blues", s=30, alpha=0.55, edgecolors="none")
            fig.colorbar(scatter, ax=ax, label="迭代次数")
        if self.gbest_pos is not None:
            ax.scatter([self.gbest_pos[0]], [self.gbest_pos[1]],
                       color="#c00000", s=180, marker="*", label="最优解", zorder=5)
        ax.set_title("粒子搜索轨迹 (E-P)", fontsize=11, fontweight="bold")
        ax.set_xlabel("E (MWh)"); ax.set_ylabel("P (MW)")
        ax.legend(fontsize=9); _style(ax)

        ax = axes[1, 1]
        ax_twin = ax.twinx()
        ln1 = ax.plot(iters, e_std, "o-", color="#548235", lw=2.0, ms=5, label="E_std (MWh)")
        ln2 = ax_twin.plot(iters, p_std, "s--", color="#ed7d31", lw=1.8, ms=4, label="P_std (MW)")
        ax.axhline(self.diversity_E_thr, color="#548235", lw=1.0, ls=":", alpha=0.7,
                   label=f"E阈值={self.diversity_E_thr}")
        ax_twin.axhline(self.diversity_P_thr, color="#ed7d31", lw=1.0, ls=":", alpha=0.7)
        ax.set_title("种群多样性（标准差）", fontsize=11, fontweight="bold")
        ax.set_xlabel("迭代次数")
        ax.set_ylabel("E_std (MWh)", color="#548235")
        ax_twin.set_ylabel("P_std (MW)", color="#ed7d31")
        lns = ln1 + ln2; labs = [l.get_label() for l in lns]
        ax.legend(lns, labs, fontsize=8, loc="upper right"); _style(ax)

        ax = axes[1, 2]
        ax.plot(iters, g_life, "o-", color="#2e75b6", lw=2.2, ms=5, label="全局最优 Y_year (年)")
        ax.set_title("规划年限 Y_year 收敛（折旧率反馈）", fontsize=11, fontweight="bold")
        ax.set_xlabel("迭代次数"); ax.set_ylabel("年")
        ax.legend(fontsize=9); _style(ax)

        fig.tight_layout()
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Convergence chart saved: {save_path}")


def main():
    pso = PSOUpperModel(
        n_particles=15,
        max_iter=40,
        planning_params=dict(
            C_E=65 * 10000.0,
            C_P=15 * 10000.0,
            gamma=0.08,
            Y_year=12,      
            alpha=0.02,
            zeta=0.03,
        ),
        E_bounds=(200, 1200),
        P_bounds=(100, 600),
        w_max=0.9,
        w_min=0.4,
        c1=2.0,
        c2=2.0,
        result_dir="pso_results",
        verbose=True,
        diversity_E_thr=15.0,
        diversity_P_thr=5.0,
        diversity_gens=5,
        mutation_sigma_E=50.0,
        mutation_sigma_P=20.0,
        mutation_rate_init=0.20,
        mutation_rate_final=0.05,
        max_retries=3,
    )
    pso.run().save_results()

    best_E, best_P = pso.gbest_pos
    best_life = float(pso.gbest_revenue.get("life_years", pso._Y_year_fallback))
    print("\n" + "=" * 68)
    print("Bi-level optimization finished")
    print(f"Best storage plan: E = {best_E:.1f} MWh, P = {best_P:.1f} MW")
    print(f"Best duration    = {best_E / best_P:.2f} h")
    print(f"Planning Y_year  = {best_life:.2f} yr  (from lower-level degradation)")
    print(f"Net daily profit = {pso.gbest_fitness:.2f} yuan/day")
    print(f"Annual estimate  = {pso.gbest_fitness * 365:.2f} yuan/year")
    print(f"Result file      = {os.path.join(pso.result_dir, 'pso_results.xlsx')}")
    print(f"Convergence file = {os.path.join(pso.result_dir, 'pso_convergence.png')}")
    print("=" * 68)


if __name__ == "__main__":
    main()