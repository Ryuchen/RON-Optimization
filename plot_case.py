"""Rebuild the diagnostic figure from the recorded predictions, without plotting dependencies."""

import json
from pathlib import Path


def chart(trace):
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="840" height="316" viewBox="0 0 840 316" role="img" aria-labelledby="title">',
        '<title id="title">133 号样本从原状态到单步候选的预测轨迹</title>',
        '<rect width="840" height="316" fill="#14132b" rx="14"/>',
        '<g fill="#f3f1ff" font-family="system-ui,sans-serif" font-size="14">',
        '<text x="26" y="34" font-weight="bold" font-size="18">样本 133　单步候选的离线诊断</text>',
        f'<text x="814" y="34" text-anchor="end" fill="#ffc68a">{"通过端点筛选" if trace["endpoint_pass"] else "未通过筛选"}</text>',
    ]
    for i, (name, limit) in enumerate(
        [("RON 损失", trace["loss_threshold"]), ("产品硫含量 (μg/g)", 5.0)]
    ):
        left = 26 + 416 * i
        values = [p[i] for p in trace["predicted_loss_sulfur"]]
        margin = trace["margin"][i]
        max_y = max(max(values) + margin, limit) * 1.12

        def y(v, scale=max_y):
            return 243 - 154 * v / scale

        parts.append(f'<text x="{left}" y="73">{name}</text>')
        for x, t in [(left, 0), (left + 138, 50), (left + 276, 100)]:
            parts.extend(
                [
                    f'<path d="M{x} 90V244" stroke="#393855"/>',
                    f'<text x="{x}" y="261" fill="#cbc6e6">{t}%</text>',
                ]
            )
        for series, color, dash in [
            (values, "#ad96ff", "none"),
            ([v + margin for v in values], "#ffbc73", "none"),
            ([limit] * len(values), "#66dec8", "5 4"),
        ]:
            points = " ".join(
                f"{left + 276 * j / (len(series) - 1):.2f},{y(v):.2f}"
                for j, v in enumerate(series)
            )
            parts.append(
                f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2.5" stroke-dasharray="{dash}"/>'
            )
            parts.append(
                f'<text x="{left + 316}" y="{y(series[-1]) + 5:.2f}" fill="{color}">{series[-1]:.3f}</text>'
            )
    parts.extend(
        [
            '<text x="26" y="294" fill="#ad96ff">━ 点预测</text>',
            '<text x="143" y="294" fill="#ffbc73">━ 加入误差余量</text>',
            '<text x="316" y="294" fill="#66dec8">┄ 筛选阈值</text>',
            '<text x="814" y="294" text-anchor="end" fill="#cbc6e6">横轴为单步移动比例</text>',
            "</g></svg>",
        ]
    )
    return "\n".join(parts) + "\n"


if __name__ == "__main__":
    docs = Path(__file__).parent / "docs"
    results = json.loads((docs / "results.json").read_text())
    (docs / "sample-133.svg").write_text(chart(results["sample_133"]), encoding="utf-8")
