import matplotlib.pyplot as plt

PRICE_ANCHORS = [
    (0.00,   40),
    (0.25,   40),
    (0.33,   40),
    (0.38,   40),
    (0.45,   60),
    (0.48,   70),
    (0.50,   90),
    (0.65,  390),
    (0.70,  750),
    (0.75,  850),
    (0.80,  950),
    (1.00, 1000),
]

def main() -> None:
    x_values = [point[0] for point in PRICE_ANCHORS]
    y_values = [point[1] for point in PRICE_ANCHORS]

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(x_values, y_values, color="#d9480f", linewidth=2.2, markersize=6)

    ax.set_title("分段线性定价锚点折线图", fontsize=16, fontweight=500)
    ax.set_xlabel("容量利用率",       fontsize=17, fontweight=500)
    ax.set_ylabel("MCP（元/MWh）",    fontsize=17, fontweight=500)

    ax.tick_params(axis="both", labelsize=15)   # ← 刻度数字调大

    ax.set_xlim(0, 1.00)
    ax.set_ylim(0, 1050)
    ax.grid(True, linestyle="--", alpha=0.35)

    fig.tight_layout()
    fig.savefig("price_anchors.png", dpi=200)
    plt.show()

if __name__ == "__main__":
    main()
