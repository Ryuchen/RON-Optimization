"""Generate the README figures from docs/results.json with the standard library."""

import json
from html import escape
from pathlib import Path

DOCS = Path(__file__).resolve().parent
INK = "#162640"
GRAY = "#50647c"
GRID = "#d8e0ec"
PURPLE = "#6147b1"
TEAL = "#00796b"
RUST = "#ac4a20"


class Figure:
    def __init__(self, title, height):
        self.items = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="{height}" viewBox="0 0 1000 {height}" role="img" aria-labelledby="title">',
            f'<title id="title">{escape(title)}</title>',
            '<rect width="100%" height="100%" fill="#fafbfe"/>',
            '<g font-family="Arial, PingFang SC, Hiragino Sans GB, Microsoft YaHei, sans-serif">',
        ]
        self.text(32, 44, title, 25, INK, bold=True)

    def text(self, x, y, label, size=18, color=GRAY, anchor="start", bold=False):
        self.items.append(
            f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" fill="{color}" text-anchor="{anchor}" font-weight="{600 if bold else 400}">{escape(str(label))}</text>'
        )

    def line(self, x, y, x2, y2, color=GRID, width=1):
        self.items.append(
            f'<line x1="{x:.2f}" y1="{y:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" stroke="{color}" stroke-width="{width}"/>'
        )

    def box(self, x, y, w, h, color):
        self.items.append(
            f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h}" rx="4" fill="{color}"/>'
        )

    def dot(self, x, y, color):
        self.items.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="6" fill="{color}"/>')

    def save(self, name):
        (DOCS / name).write_text(
            "\n".join([*self.items, "</g></svg>", ""]), encoding="utf-8"
        )


def calendar(data):
    from samples import load
    from study import windows

    samples = load()
    n = len(samples.ids)
    fig = Figure("扩展训练窗口与时间外评估", 390)
    for x, label, color in [
        (35, "训练段", PURPLE),
        (170, "校准段", TEAL),
        (304, "测试段", RUST),
    ]:
        fig.box(x, 70, 20, 15, color)
        fig.text(x + 30, 84, label)
    fig.text(965, 84, "横轴为按日期排序后的样本序号", 17, GRAY, "end")
    x0, width = 99, 680
    for i, (parts, fold) in enumerate(zip(windows(n), data["folds"], strict=True)):
        y = 130 + i * 53
        if (
            samples.dates[parts[2]][0] != fold["test_start"]
            or samples.dates[parts[2]][-1] != fold["test_end"]
        ):
            raise ValueError("Fold dates do not match the recorded evaluation")
        fig.text(32, y + 27, f"W{i + 1}", 18, INK)
        for span, color in zip(parts, (PURPLE, TEAL, RUST), strict=True):
            left = x0 + span.start * width / n
            count = span.stop - span.start
            w = count * width / n
            fig.box(left, y, w - 2, 39, color)
            fig.text(left + w / 2, y + 26, count, 18, "#fff", "middle", True)
        fig.text(960, y + 27, f"{100 * fold['coverage']:.0f}%", 19, INK, "end")
    for k in (0, 95, 125, 175, 225, 275, 325):
        fig.text(x0 + k * width / n, 118, k, 16, GRAY, "middle")
    fig.text(960, 118, "联合覆盖率", 17, GRAY, "end")
    fig.text(
        32,
        367,
        f"四个测试段共 {data['n_test']} 个样本。联合覆盖率为 {data['coverage']:.0%}，校准目标为 90%。",
    )
    fig.save("time-windows.svg")


def errors(data):
    fig = Figure("逐批预测的平均绝对误差（MAE）", 470)
    for x, label, color in [
        (36, "最近十次化验中位数", PURPLE),
        (305, "残差校正 ExtraTrees", TEAL),
    ]:
        fig.dot(x, 79, color)
        fig.text(x + 16, 85, label, 18, INK)
    fig.text(965, 85, "越低越好", 17, GRAY, "end")
    for j, (left, title, low, high) in enumerate(
        [(135, "RON 损失", 0.14, 0.23), (590, "产品硫含量（μg/g）", 0, 1)]
    ):
        fig.text(left + 163, 133, title, 21, INK, "middle", True)
        for i in range(5):
            x = left + 82 * i
            fig.line(x, 149, x, 393)
            fig.text(x, 420, f"{low + (high - low) * i / 4:.3f}", 16, GRAY, "middle")
        for i, fold in enumerate([*data["folds"], data]):
            y = 174 + i * 47
            if j == 0:
                fig.text(32, y + 5, f"W{i + 1}" if i < 4 else "合并", 18, INK)
            raw = [
                fold["models"][m]["mae"][j] for m in ["lag_median", "adaptive_trees"]
            ]
            x1, x2 = [left + 328 * (v - low) / (high - low) for v in raw]
            fig.line(x1, y - 6, x2, y + 6, GRAY, 2)
            fig.dot(x1, y - 6, PURPLE)
            fig.dot(x2, y + 6, TEAL)
    fig.line(30, 339, 962, 339)
    fig.text(
        32,
        455,
        "每对点对应相同测试样本，纵向错开以避免遮挡。两图量纲与横轴范围不同。",
        17,
    )
    fig.save("paired-errors.svg")


if __name__ == "__main__":
    import sys

    sys.path.insert(0, str(DOCS.parent))
    data = json.loads((DOCS / "results.json").read_text(encoding="utf-8"))
    calendar(data)
    errors(data)
