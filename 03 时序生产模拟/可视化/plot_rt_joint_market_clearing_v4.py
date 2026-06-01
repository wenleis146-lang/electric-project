from __future__ import annotations

from pathlib import Path
from datetime import datetime, time
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from openpyxl import load_workbook
from openpyxl.utils import column_index_from_string


WORKBOOK_PATH = Path(r"RT_Joint_Market_Clearing_v1.xlsx")
OUTPUT_DIR = Path(r"charts_joint_typical1_15min")

SHEET_THERMAL = "电能量-火电出清"
SHEET_STORAGE = "电能量-储能出清"
SHEET_RENEWABLE = "新能源出清"
SHEET_AGC_THERMAL = "AGC辅助服务-火电"
SHEET_AGC_STORAGE = "AGC辅助服务-储能"
SHEET_PRICE = "实时电价"

COL_TIME = "时间"
UP_ARROW = "\u2191"
DOWN_ARROW = "\u2193"

SCENARIO_COUNT = 7
THERMAL_BLOCK_STARTS = ["C", "N", "Y", "AJ", "AU", "BF", "BQ"]
STORAGE_BLOCK_STARTS = ["C", "G", "K", "O", "S", "W", "AA"]
RENEWABLE_BLOCK_STARTS = ["C", "F", "I", "L", "O", "R", "U"]
AGC_THERMAL_BLOCK_STARTS = ["C", "Y", "AU", "BQ", "CM", "DI", "EE"]
AGC_STORAGE_BLOCK_STARTS = ["C", "G", "K", "O", "S", "W", "AA"]
PRICE_BLOCK_STARTS = ["C", "E", "G", "I", "K", "M", "O"]

SOC_MIN = 10
SOC_MAX = 90
CAPACITY_SERVICE_PRICE = None
MILEAGE_SERVICE_PRICE = None

THERMAL_COLORS = [
    "#27486c",
    "#3c7bb6",
    "#8fb3d9",
    "#d0e0ef",
    "#8f4200",
    "#cc5c00",
    "#ffd65c",
    "#355f2a",
    "#56853a",
    "#add18a",
    "#dce9d6",
]

# ── 统一字体尺寸常量 ──
FS_TICK     = 15    # 刻度字体
FS_LABEL    = 16    # 轴标签字体
FS_TITLE    = 15    # 子图标题字体
FS_LEGEND   = 12    # 图例字体
FW          = 500  # 加粗


def set_windows_chinese_font() -> None:
    preferred_fonts = ["Microsoft YaHei", "SimHei", "SimSun", "KaiTi", "FangSong"]
    installed_fonts = {f.name for f in font_manager.fontManager.ttflist}
    for font_name in preferred_fonts:
        if font_name in installed_fonts:
            plt.rcParams["font.sans-serif"] = [font_name]
            break
    plt.rcParams["axes.unicode_minus"] = False


def read_block(
    ws,
    start_col: str,
    width: int,
    *,
    header_row: int = 2,
    time_col: str = "B",
    data_start_row: int = 3,
) -> pd.DataFrame:
    start_idx = column_index_from_string(start_col)
    time_idx = column_index_from_string(time_col)
    headers = [ws.cell(row=header_row, column=start_idx + offset).value for offset in range(width)]
    rows = []
    for row in range(data_start_row, ws.max_row + 1):
        time_value = ws.cell(row=row, column=time_idx).value
        values = [ws.cell(row=row, column=start_idx + offset).value for offset in range(width)]
        rows.append([time_value, *values])
    df = pd.DataFrame(rows, columns=[COL_TIME, *headers])
    df[COL_TIME] = df[COL_TIME].apply(normalize_time_value)
    df = df[df[COL_TIME].notna()].reset_index(drop=True)
    for col in df.columns[1:]:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
    return df


def normalize_time_value(value) -> str | None:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    if isinstance(value, datetime):
        value = value.strftime("%H:%M")
    elif isinstance(value, time):
        value = value.strftime("%H:%M")
    else:
        value = str(value).strip()

    if not value or value.lower() == "nan":
        return None
    if value.startswith("1900-"):
        value = value.split(" ")[-1][:5]
    if len(value) >= 5:
        value = value[:5]
    if value == "24:00":
        return "23:45"
    return value


def load_scenario_tables(workbook_path: Path) -> list[dict[str, pd.DataFrame]]:
    wb = load_workbook(workbook_path, data_only=True)
    result: list[dict[str, pd.DataFrame]] = []
    for idx in range(SCENARIO_COUNT):
        result.append(
            {
                "name": f"场景{idx + 1}",
                "thermal": read_block(wb[SHEET_THERMAL], THERMAL_BLOCK_STARTS[idx], 11),
                "storage": read_block(wb[SHEET_STORAGE], STORAGE_BLOCK_STARTS[idx], 4),
                "renewable": read_block(wb[SHEET_RENEWABLE], RENEWABLE_BLOCK_STARTS[idx], 3),
                "agc_thermal": read_block(wb[SHEET_AGC_THERMAL], AGC_THERMAL_BLOCK_STARTS[idx], 22),
                "agc_storage": read_block(wb[SHEET_AGC_STORAGE], AGC_STORAGE_BLOCK_STARTS[idx], 4),
                "price": read_block(wb[SHEET_PRICE], PRICE_BLOCK_STARTS[idx], 2),
            }
        )
    return result


def build_time_axis(time_series: Iterable) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """横坐标改为 1~96 的整数，每隔4个显示一个刻度（对应整点时刻）。"""
    labels = pd.Series(list(time_series)).apply(normalize_time_value)
    labels = labels[labels.notna()].tolist()
    n = len(labels)
    x = np.arange(1, n + 1)               # 1, 2, 3, ..., 96
    tick_pos = np.arange(1, n + 1, 4)     # 1, 5, 9, ..., 93
    tick_labels = [str(int(p)) for p in tick_pos]   # "1", "5", "9", ...
    return x, tick_pos, tick_labels


def style_axis(ax, tick_pos, tick_labels, ylabel: str) -> None:
    """统一坐标轴样式：字体放大加粗。"""
    ax.set_ylabel(ylabel, fontsize=FS_LABEL, fontweight=FW)
    ax.set_xticks(tick_pos)
    ax.set_xticklabels(tick_labels, fontsize=FS_TICK, fontweight=FW,
                       rotation=0, ha="center")
    ax.tick_params(axis="y", labelsize=FS_TICK)
    for lbl in ax.get_yticklabels():
        lbl.set_fontweight(FW)
    ax.grid(True, axis="y", linestyle="--", linewidth=0.8, alpha=0.45)
    ax.margins(x=0.01)


def scenario_output_dir(base_dir: Path, scenario_name: str) -> Path:
    out_dir = base_dir / scenario_name
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def plot_power_balance(data: dict[str, pd.DataFrame], output_dir: Path, scenario_name: str) -> None:
    thermal = data["thermal"].copy()
    storage = data["storage"].copy()
    renewable = data["renewable"].copy()

    x, tick_pos, tick_labels = build_time_axis(thermal[COL_TIME])
    thermal_cols = [col for col in thermal.columns if col != COL_TIME]
    renewable_feed = renewable["实时RE(MW)"]
    curtailed = renewable["弃风(MW)"]
    p_dis = storage["p_dis(MW)"]
    p_cha = storage["p_cha(MW)"]
    inferred_load = thermal[thermal_cols].sum(axis=1) + renewable_feed + curtailed + p_dis

    fig, ax = plt.subplots(figsize=(14, 6), dpi=150)
    bottom = np.zeros(len(thermal))
    for idx, col in enumerate(thermal_cols):
        ax.bar(
            x,
            thermal[col],
            bottom=bottom,
            color=THERMAL_COLORS[idx % len(THERMAL_COLORS)],
            width=0.82,
            edgecolor="none",
            label=col,
        )
        bottom += thermal[col].to_numpy()

    ax.bar(x, renewable_feed, bottom=bottom, color="#77b547", width=0.82, edgecolor="none", label="新能源上网")
    bottom += renewable_feed.to_numpy()
    ax.bar(x, p_dis, bottom=bottom, color="#ffb000", width=0.82, edgecolor="none", label="储能放电")
    ax.bar(x, -p_cha, color="#3a78b8", width=0.82, edgecolor="none", label="储能充电")
    ax.bar(
        x,
        curtailed,
        bottom=bottom,
        color="#ffb3b3",
        width=0.82,
        hatch="//",
        edgecolor="#ff7a7a",
        linewidth=0.0,
        label="弃风",
    )
    ax.plot(x, inferred_load, color="#d00000", linewidth=2.2, marker="o", markersize=3.5, label="系统负荷", zorder=5)

    ax.set_title(f"电力平衡调度图（{scenario_name}，15min）", fontsize=FS_TITLE, fontweight=FW, pad=12)
    style_axis(ax, tick_pos, tick_labels, "功率 (MW)")
    ax.set_xlabel("时段", fontsize=FS_LABEL, fontweight=FW)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=True, fontsize=FS_LEGEND)
    plt.tight_layout()
    fig.savefig(output_dir / "fig1_power_balance_15min.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_storage_schedule(data: dict[str, pd.DataFrame], output_dir: Path, scenario_name: str) -> None:
    storage = data["storage"].copy()
    x, tick_pos, tick_labels = build_time_axis(storage[COL_TIME])
    p_dis = storage["p_dis(MW)"]
    p_cha = storage["p_cha(MW)"]
    soc = storage["SOC(%)"] * 100 if storage["SOC(%)"].max() <= 1.5 else storage["SOC(%)"]

    fig, ax1 = plt.subplots(figsize=(14, 5.2), dpi=150)
    ax1.bar(x, p_cha, width=0.68, color="#5b8cc0", label="充电 (MW)")
    ax1.bar(x, p_dis, width=0.68, color="#f28c48", label="放电 (MW)")
    ax1.set_title(f"储能调度计划（{scenario_name}，15min）", fontsize=FS_TITLE, fontweight=FW, pad=12)
    ax1.set_xlabel("时段", fontsize=FS_LABEL, fontweight=FW)
    style_axis(ax1, tick_pos, tick_labels, "充/放电功率 (MW)")

    ax2 = ax1.twinx()
    ax2.plot(x, soc, color="#6f35a5", linewidth=2.3, label="SOC (%)")
    ax2.axhline(SOC_MIN, color="#8d5fc2", linestyle=":", linewidth=1.4, alpha=0.9)
    ax2.axhline(SOC_MAX, color="#8d5fc2", linestyle=":", linewidth=1.4, alpha=0.9)
    ax2.set_ylabel("SOC (%)", color="#6f35a5", fontsize=FS_LABEL, fontweight=FW)
    ax2.tick_params(axis="y", labelsize=FS_TICK, labelcolor="#6f35a5")
    for lbl in ax2.get_yticklabels():
        lbl.set_fontweight(FW)
    ax2.set_ylim(0, max(110, float(soc.max()) + 10))

    handles1, labels1 = ax1.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(handles1 + handles2, labels1 + labels2, loc="upper right",
               frameon=True, fontsize=FS_LEGEND)
    plt.tight_layout()
    fig.savefig(output_dir / "fig2_storage_15min.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_agc_allocation(data: dict[str, pd.DataFrame], output_dir: Path, scenario_name: str) -> None:
    agc_thermal = data["agc_thermal"].copy()
    agc_storage = data["agc_storage"].copy()
    x, tick_pos, tick_labels = build_time_axis(agc_storage[COL_TIME])

    thermal_up_cols = [col for col in agc_thermal.columns if col != COL_TIME and str(col).endswith(UP_ARROW)]
    thermal_down_cols = [col for col in agc_thermal.columns if col != COL_TIME and str(col).endswith(DOWN_ARROW)]
    thermal_up = agc_thermal[thermal_up_cols].sum(axis=1)
    thermal_down = agc_thermal[thermal_down_cols].sum(axis=1)
    storage_up = agc_storage["r_sup(MW)"]
    storage_down = agc_storage["r_sdn(MW)"]
    total_up = thermal_up + storage_up
    total_down = thermal_down + storage_down

    fig, ax = plt.subplots(figsize=(14, 6), dpi=150)

    # 上调（正方向）：火力在下，储能叠加在上
    ax.bar(x, thermal_up, width=0.82, color="#405d7c", edgecolor="none", label="火力上调")
    ax.bar(x, storage_up, bottom=thermal_up, width=0.82, color="#ffc72c", edgecolor="none", label="储能上调")
    ax.plot(x, total_up, color="#d20f0f", linestyle="--", linewidth=1.8, label="上调需求")

    # 下调（负方向）：火力紧靠零轴向下，储能继续向下叠加
    ax.bar(x, -thermal_down, width=0.82, color="#6a94b8", edgecolor="none", label="火力下调")
    ax.bar(x, -storage_down, bottom=-thermal_down, width=0.82, color="#f5c518", edgecolor="none", label="储能下调")
    ax.plot(x, -total_down, color="#2f76c3", linestyle="--", linewidth=1.8, label="下调需求")

    ax.axhline(0, color="black", linewidth=0.8, alpha=0.6)
    ax.set_title(f"AGC调频容量分配（{scenario_name}）", fontsize=FS_TITLE, fontweight=FW, pad=12)
    ax.set_xlabel("时段", fontsize=FS_LABEL, fontweight=FW)
    style_axis(ax, tick_pos, tick_labels, "容量 (MW)")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=True, fontsize=FS_LEGEND)

    plt.tight_layout()
    fig.savefig(output_dir / "fig3_agc_allocation_15min.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_market_prices(data: dict[str, pd.DataFrame], output_dir: Path, scenario_name: str) -> None:
    price = data["price"].copy()
    x, tick_pos, tick_labels = build_time_axis(price[COL_TIME])
    mcp = price["MCP(元/MWh)"]

    fig, ax1 = plt.subplots(figsize=(14, 4.8), dpi=150)

    ax1.fill_between(x, mcp.to_numpy(), color="#e8a7a7", alpha=0.35)
    ax1.plot(x, mcp, color="#d00000", linewidth=2.1, marker="o", markersize=3.2)
    label = f"MCP   均={mcp.mean():.0f}   谷={mcp.min():.0f}   峰={mcp.max():.0f}   元/MWh"
    ax1.plot([], [], color="#d00000", linewidth=2.1, marker="o", markersize=3.2, label=label)
    ax1.legend(loc="upper center", frameon=True, fontsize=FS_LEGEND)
    ax1.set_title(f"市场出清电价（{scenario_name}）", fontsize=FS_TITLE, fontweight=FW, pad=12)
    style_axis(ax1, tick_pos, tick_labels, "电价（元/MWh）")
    ax1.set_xlabel("时段", fontsize=FS_LABEL, fontweight=FW)
    plt.tight_layout()
    fig.savefig(output_dir / "fig4_market_prices_15min.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    set_windows_chinese_font()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for scenario_data in load_scenario_tables(WORKBOOK_PATH):
        out_dir = scenario_output_dir(OUTPUT_DIR, scenario_data["name"])
        plot_power_balance(scenario_data, out_dir, scenario_data["name"])
        plot_storage_schedule(scenario_data, out_dir, scenario_data["name"])
        plot_agc_allocation(scenario_data, out_dir, scenario_data["name"])
        plot_market_prices(scenario_data, out_dir, scenario_data["name"])
    print(f"已生成 {SCENARIO_COUNT} 个场景的可视化，输出目录：{OUTPUT_DIR}")


if __name__ == "__main__":
    main()
