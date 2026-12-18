"""项目绘图样式与图片导出。"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLORS = ("#31799c", "#0d8067", "#a66532", "#94a3b8")


def configure_plots():
    """设置英文图表字体、配色和坐标轴样式。"""
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10,
        "axes.titlesize": 11, "axes.labelsize": 10,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.prop_cycle": matplotlib.cycler(color=COLORS),
        "figure.dpi": 100, "savefig.dpi": 180,
    })


def save_figure(figure, path):
    """按统一分辨率导出图片。"""
    figure.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
