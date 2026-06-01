import importlib.util
import os
import tempfile

import pandas as pd
from pyomo.environ import value


BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DAY_AHEAD_FILE = "日前联合市场出清.py"
REAL_TIME_FILE = "实时联合市场出清.py"
DEFAULT_OUTPUT_FILE = "联合市场汇总结果.xlsx"
DEFAULT_STORAGE_FILE = "storage_data_file.xlsx"
STORAGE_SHEET_NAME = "储能系统数据"


def _load_module(module_name, file_name):
    path = os.path.join(BASE_DIR, file_name)
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


da_module = _load_module("day_ahead_market_module", DAY_AHEAD_FILE)
rt_module = _load_module("real_time_market_module", REAL_TIME_FILE)

DayAheadJointMarket = da_module.DayAheadJointMarket
RTJointMarketMPC = rt_module.RTJointMarketMPC


def _build_day_ahead_storage_price_rows(typical_day_idx, da_market):
    da_market._compute_prices()

    model = da_market.model
    energy_capacity = float(da_market.storage_unit[0]["energy_capacity"])
    prices = da_market._prices["mcp"]
    rows = []

    for t in range(da_market.T):
        charge = float(value(model.pch[t]))
        discharge = float(value(model.pds[t]))
        soc = float(value(model.e[t])) / energy_capacity
        rows.append(
            {
                "典型日": typical_day_idx,
                "时段": t + 1,
                "时间": f"{t:02d}:00",
                "充电功率(MW)": round(charge, 4),
                "放电功率(MW)": round(discharge, 4),
                "净出力(MW)": round(discharge - charge, 4),
                "SOC(%)": round(soc * 100.0, 4),
                "日前电价(元/MWh)": round(float(prices[t]), 4),
            }
        )

    return rows


def _build_real_time_energy_rows(typical_day_idx, rt_market):
    rt_market._compute_prices()
    rows = []
    mcp_sc = rt_market._prices["mcp_sc"]

    for scenario_idx in range(rt_market.N_SC):
        result = rt_market.results[scenario_idx]
        probability = float(rt_market.probs[scenario_idx])

        for t in range(rt_market.T):
            charge = float(result[2][t])
            discharge = float(result[1][t])
            soc = float(result[11][t])
            rows.append(
                {
                    "典型日": typical_day_idx,
                    "场景": scenario_idx + 1,
                    "场景概率": round(probability, 6),
                    "时段": t + 1,
                    "时间": rt_market.time_labels[t],
                    "充电功率(MW)": round(charge, 4),
                    "放电功率(MW)": round(discharge, 4),
                    "净出力(MW)": round(discharge - charge, 4),
                    "SOC(%)": round(soc * 100.0, 4),
                    "实时电价(元/MWh)": round(float(mcp_sc[scenario_idx, t]), 4),
                }
            )

    return rows


def _build_real_time_aux_rows(typical_day_idx, rt_market):
    rows = []

    for scenario_idx in range(rt_market.N_SC):
        result = rt_market.results[scenario_idx]
        probability = float(rt_market.probs[scenario_idx])

        for t in range(rt_market.T):
            up_reg = float(result[8][t])
            down_reg = float(result[9][t])
            rows.append(
                {
                    "典型日": typical_day_idx,
                    "场景": scenario_idx + 1,
                    "场景概率": round(probability, 6),
                    "时段": t + 1,
                    "时间": rt_market.time_labels[t],
                    "上调辅助服务(MW)": round(up_reg, 4),
                    "下调辅助服务(MW)": round(down_reg, 4),
                    "辅助服务净出力(MW)": round(up_reg - down_reg, 4),
                }
            )

    return rows


def _write_summary_excel(output_path, day_ahead_rows, rt_energy_rows, rt_aux_rows):
    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        pd.DataFrame(day_ahead_rows).to_excel(writer, sheet_name="日前电能量市场", index=False)
        pd.DataFrame(rt_energy_rows).to_excel(writer, sheet_name="实时电能量市场", index=False)
        pd.DataFrame(rt_aux_rows).to_excel(writer, sheet_name="实时辅助服务市场", index=False)


def _create_storage_override_file(base_storage_file, storage_power_mw, storage_capacity_mwh):
    if storage_power_mw is None and storage_capacity_mwh is None:
        return base_storage_file, None

    df = pd.read_excel(base_storage_file, sheet_name=STORAGE_SHEET_NAME)
    if "额定功率(MW)" in df.columns:
        df["额定功率(MW)"] = df["额定功率(MW)"].astype(float)
    if "容量(MWh)" in df.columns:
        df["容量(MWh)"] = df["容量(MWh)"].astype(float)
    if storage_power_mw is not None:
        df.loc[:, "额定功率(MW)"] = float(storage_power_mw)
    if storage_capacity_mwh is not None:
        df.loc[:, "容量(MWh)"] = float(storage_capacity_mwh)

    fd, temp_path = tempfile.mkstemp(prefix="storage_override_", suffix=".xlsx", dir=BASE_DIR)
    os.close(fd)
    with pd.ExcelWriter(temp_path, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name=STORAGE_SHEET_NAME, index=False)

    return temp_path, temp_path


def run_joint_market_sequence(
    storage_power_mw=None,
    storage_capacity_mwh=None,
    output_path=None,
):
    """
    执行六个典型日的日前+实时联合市场出清，汇总结果并计算折旧率。

    返回值
    ------
    dict，包含以下字段：
      - "output_path"   : str，汇总 Excel 路径
      - "delta_system"  : float，系统级日折旧率
                          = Σ_i (p_i × δ_bar_i)
                          其中 p_i 为典型日概率（归一化），δ_bar_i 为典型日 i 的
                          场景加权日折旧率（由雨流计数法 + 日历老化计算得出）
      - "life_years"    : float，储能预计使用年限（年）
                          = 1 / (delta_system × 365)
                          作为上层模型的输入参数，用于全生命周期收益计算
      - "delta_per_day" : list[float]，各典型日的 δ_bar_i（长度=6）
    """
    thermal_file      = os.path.join(BASE_DIR, "thermal_data_file.xlsx")
    storage_file      = os.path.join(BASE_DIR, DEFAULT_STORAGE_FILE)
    typical_days_file = os.path.join(BASE_DIR, "load_re_typical_days.xlsx")
    load_re_real_file = os.path.join(BASE_DIR, "load_renewable_real_date.xlsx")
    output_path       = output_path or os.path.join(BASE_DIR, DEFAULT_OUTPUT_FILE)

    reserve_config = dict(spinning_reserve_ratio=0.10, per_unit_reserve_ratio=0.20)
    agc_config     = dict(storage_ramp_ratio=0.30, soc_recall_tol=0.30, energy_neutral=False)

    # 各典型日出现概率（百分比），归一化后用于加权
    typical_day_probs_pct = [12.8, 24.2, 24.2, 14.2, 8.0, 16.7]
    prob_sum = sum(typical_day_probs_pct)
    # 归一化为权重（保证 Σ=1，即使原始概率之和不恰好为100）
    typical_day_weights = [p / prob_sum for p in typical_day_probs_pct]

    day_ahead_rows  = []
    rt_energy_rows  = []
    rt_aux_rows     = []
    override_storage_file = None

    # ── [折旧率] 各典型日的日折旧率 δ_bar_i ───────────────────────
    delta_per_day = []   # 长度=6，依次存放典型日1～6的δ_bar

    try:
        storage_file, override_storage_file = _create_storage_override_file(
            storage_file,
            storage_power_mw,
            storage_capacity_mwh,
        )

        for typical_day_idx in range(1, 7):
            print("\n" + "=" * 80)
            print(
                f"Starting typical day {typical_day_idx} "
                f"(probability={typical_day_probs_pct[typical_day_idx - 1]}%)"
            )
            print("=" * 80)

            # ── 日前市场出清 ───────────────────────────────────────
            da_market = DayAheadJointMarket(
                thermal_data_file         = thermal_file,
                storage_data_file         = storage_file,
                load_re_typical_days_file = typical_days_file,
                cost_curtailment          = 300.0,
                index                     = typical_day_idx - 1,
                initial_status            = [1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                initial_on_hours          = None,
                initial_off_hours         = None,
                reserve_config            = reserve_config,
                agc_config                = agc_config,
            )

            da_market.build().solve(solver_name="gurobi", tee=False, time_limit=600)
            da_data = da_market.export_results_data()
            day_ahead_rows.extend(
                _build_day_ahead_storage_price_rows(typical_day_idx, da_market)
            )

            # ── 实时市场出清 ───────────────────────────────────────
            rt_market = RTJointMarketMPC(
                wind_pen      = 200.0,
                slack_pen     = 50.0,
                soc_track_pen = 10.0,
                dev_pen       = 55.0,
                dev_band      = 0.30,
                agc_cap_pct   = 0.05,
            )
            rt_market.load_data(
                thermal_file      = thermal_file,
                storage_file      = storage_file,
                da_file           = "",
                da_data           = da_data,
                load_re_real_file = load_re_real_file,
                typical_day_idx   = typical_day_idx,
            )
            rt_market.solve()

            # ── [折旧率] 读取本典型日的场景加权日折旧率 δ_bar_i ────
            # rt_market.solve() 内部已调用 _compute_rainflow_degradation()
            # 结果缓存在 _deg_results["delta_bar"]（日折旧率，含循环+日历老化）
            delta_bar_i = rt_market._deg_results["delta_bar"]
            delta_per_day.append(delta_bar_i)
            print(f"  典型日{typical_day_idx} δ_bar = {delta_bar_i:.6e}"
                  f"  (权重 {typical_day_weights[typical_day_idx-1]:.4f})")

            rt_energy_rows.extend(
                _build_real_time_energy_rows(typical_day_idx, rt_market)
            )
            rt_aux_rows.extend(
                _build_real_time_aux_rows(typical_day_idx, rt_market)
            )

        # ── [折旧率] 系统级日折旧率：典型日概率加权求和 ────────────
        # δ_system = Σ_i (weight_i × δ_bar_i)
        delta_system = sum(
            typical_day_weights[i] * delta_per_day[i]
            for i in range(6)
        )

        # ── [折旧率] 储能预计使用年限（上层模型输入参数）────────────
        # T_life = 1 / (δ_system × 365)
        life_years = 1.0 / (delta_system * 365) if delta_system > 1e-12 else float("inf")

        # ── 打印折旧率汇总 ─────────────────────────────────────────
        print("\n" + "=" * 80)
        print("  [折旧率汇总] 系统级折旧率计算结果")
        print("=" * 80)
        print(f"  {'典型日':>4}  {'概率权重':>8}  {'δ_bar_i':>14}  {'加权贡献':>14}")
        print(f"  {'-'*4}  {'-'*8}  {'-'*14}  {'-'*14}")
        for i in range(6):
            contrib = typical_day_weights[i] * delta_per_day[i]
            print(f"  {i+1:>4}  {typical_day_weights[i]:>8.4f}  "
                  f"{delta_per_day[i]:>14.6e}  {contrib:>14.6e}")
        print(f"  {'-'*4}  {'-'*8}  {'-'*14}  {'-'*14}")
        print(f"  {'合计':>4}  {'1.0000':>8}  {'':>14}  {delta_system:>14.6e}")
        print(f"\n  系统级日折旧率  δ_system = {delta_system:.8f}")
        print(f"  储能预计寿命    T_life   = {life_years:.2f} 年  ← 上层模型输入参数")
        print("=" * 80)

        _write_summary_excel(output_path, day_ahead_rows, rt_energy_rows, rt_aux_rows)
        print(f"\nSummary Excel generated: {output_path}")

        return {
            "output_path":   output_path,
            "delta_system":  delta_system,
            "life_years":    life_years,
            "delta_per_day": delta_per_day,
        }

    finally:
        if override_storage_file and os.path.exists(override_storage_file):
            os.remove(override_storage_file)


def run_lower_level_model(storage_power_mw, storage_capacity_mwh, output_path=None):
    """
    下层模型入口，供上层 PSO 在每次迭代时调用。
    """
    return run_joint_market_sequence(
        storage_power_mw     = storage_power_mw,
        storage_capacity_mwh = storage_capacity_mwh,
        output_path          = output_path,
    )


if __name__ == "__main__":
    result = run_joint_market_sequence()
    print(f"\ndelta_system = {result['delta_system']:.8f}")
    print(f" T_life       = {result['life_years']:.2f} 年")

