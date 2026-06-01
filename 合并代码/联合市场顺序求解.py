import importlib.util
import os


BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def _load_module(module_name, file_name):
    path = os.path.join(BASE_DIR, file_name)
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


da_module = _load_module("day_ahead_market_module", "日前联合市场出清.py")
rt_module = _load_module("real_time_market_module", "实时联合市场出清.py")

DayAheadJointMarket = da_module.DayAheadJointMarket
RTJointMarketMPC = rt_module.RTJointMarketMPC


def run_joint_market_sequence():
    thermal_file = os.path.join(BASE_DIR, "thermal_data_file.xlsx")
    storage_file = os.path.join(BASE_DIR, "storage_data_file.xlsx")
    typical_days_file = os.path.join(BASE_DIR, "load_re_typical_days.xlsx")
    load_re_real_file = os.path.join(BASE_DIR, "load_renewable_real_date.xlsx")

    reserve_config = dict(spinning_reserve_ratio=0.12, per_unit_reserve_ratio=0.17)
    agc_config = dict(
        storage_ramp_ratio=0.30,
        soc_recall_tol=0.30,
        energy_neutral=False,
    )

    typical_day_probs = [10.8, 24.2, 24.2, 14.2, 10.0, 16.7]

    for typical_day_idx in range(1, 7):
        print("\n" + "=" * 80)
        print(
            f"开始计算典型日{typical_day_idx} "
            f"(概率={typical_day_probs[typical_day_idx - 1]}%)"
        )
        print("=" * 80)

        da_output_path = os.path.join(
            BASE_DIR, f"day_ahead_joint_results_typical{typical_day_idx}.xlsx"
        )
        da_chart_dir = os.path.join(BASE_DIR, f"charts_joint_typical{typical_day_idx}")

        da_market = DayAheadJointMarket(
            thermal_data_file=thermal_file,
            storage_data_file=storage_file,
            load_re_typical_days_file=typical_days_file,
            cost_curtailment=300.0,
            index=typical_day_idx - 1,
            initial_status=[1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            initial_on_hours=None,
            initial_off_hours=None,
            reserve_config=reserve_config,
            agc_config=agc_config,
        )

        (
            da_market
            .build()
            .solve(solver_name="gurobi", tee=False, time_limit=600)
            .save_results(da_output_path)
            .save_charts(da_chart_dir)
        )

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
            thermal_file=thermal_file,
            storage_file=storage_file,
            da_file=da_output_path,
            da_data=da_data,
            load_re_real_file=load_re_real_file,
            typical_day_idx=typical_day_idx,
        )
        rt_market.solve()
        rt_market.export_excel(
            os.path.join(
                BASE_DIR, f"RT_Joint_Market_Clearing_typical{typical_day_idx}.xlsx"
            )
        )


if __name__ == "__main__":
    run_joint_market_sequence()
