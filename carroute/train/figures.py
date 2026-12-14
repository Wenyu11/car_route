"""Portable, offline learning curves. Only aggregate metrics leave the trainer."""
import csv
from xml.etree import ElementTree as ET

INK, MUTED, TRAIN, VALID, TEST = "#15334b", "#516a80", "#087d70", "#325fcc", "#c15313"


def write_figures(folder, metrics, settings):
    history = metrics["history"]
    final = metrics.get("test")
    with (folder / "history.csv").open("w", encoding="utf8", newline="") as f:
        out = csv.writer(f)
        out.writerow(["epoch", "train_loss", "validation_loss", "validation_ade_m", "validation_fde_m",
                      "validation_rmse_m", "test_loss", "test_ade_m", "test_fde_m", "test_rmse_m"])
        for row in history:
            # 不用 0 填充未测的轮次，防止后续分析把占位值误认为测试成绩。
            test = ([final["loss"], final["network"]["ade_m"], final["network"]["fde_m"], final["network"]["rmse_m"]]
                    if final and row is history[-1] else [""]*4)
            out.writerow([row[k] for k in ("epoch", "train_loss", "validation_loss", "ade_m", "fde_m", "rmse_m")] + test)

    root = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", viewBox="0 0 1160 520",
                      width="1160", height="520", **{"font-family": "Arial, Microsoft YaHei, sans-serif"})

    def node(tag, **attrs):
        return ET.SubElement(root, tag, {k.replace("_", "-"): str(v) for k, v in attrs.items()})

    def text(x, y, label, color=INK, size=15, anchor="start", bold=False):
        node("text", x=x, y=y, fill=color, font_size=size, text_anchor=anchor,
             font_weight="bold" if bold else "normal").text = str(label)

    def line(x, y, x2, y2, color="#dce5ed", width=1):
        node("line", x1=x, y1=y, x2=x2, y2=y2, stroke=color, stroke_width=width)

    def plot(x0, title, xlabel, xs, curves):
        # 所有曲线共用零基线与同一线性比例尺。单轮时只画实测点。
        w, h, bottom = 438, 190, 330
        peak = max(max(values) for values, _ in curves) or 1.
        def x(i):
            return x0 + w*(i/(len(xs)-1) if len(xs)>1 else .5)
        def y(v):
            return bottom - h*v/peak
        text(x0-58, 106, title, size=18, bold=True)
        for i in range(5):
            v = peak*i/4
            line(x0, y(v), x0+w, y(v))
            text(x0-10, y(v)+5, f"{v:.3g}", MUTED, 13, "end")
        ticks = sorted({round((len(xs)-1)*i/4) for i in range(5)})
        for i in ticks:
            text(x(i), bottom+23, xs[i], MUTED, 14, "middle")
        text(x0+w/2, bottom+49, xlabel, MUTED, 14, "middle")
        for values, color in curves:
            coords = [(x(i+len(xs)-len(values)), y(v)) for i, v in enumerate(values)]
            if len(values)>1:
                node("polyline", points=" ".join(f"{u:.2f},{v:.2f}" for u,v in coords),
                     fill="none", stroke=color, stroke_width=2.8, stroke_linejoin="round")
            for u,v in (coords if len(values)<=24 else coords[-1:]):
                node("circle", cx=u, cy=v, r=5 if color == TEST else 3.5, fill=color, stroke="white")

    node("rect", width=1160, height=520, fill="#ffffff")
    text(30, 38, "轨迹预测  /  拟合评估", size=22, bold=True)
    text(30, 65, f'{settings["architecture"]}   ·   {settings["objective"]}   ·   {len(history)} 轮', MUTED)
    for left, label, color in [(630, "训练", TRAIN), (755, "验证", VALID), (880, "测试（仅最终权重）", TEST)]:
        if color == TEST and not final:
            continue
        line(left, 40, left+22, 40, color, 4)
        text(left+30, 45, label, color, 16, bold=True)
    line(580, 96, 580, 380)
    losses = [([r["train_loss"] for r in history], TRAIN), ([r["validation_loss"] for r in history], VALID)]
    errors = [(metrics["network"]["by_step_m"], VALID)]
    if final:
        losses.append(([final["loss"]], TEST))
        errors.append((final["network"]["by_step_m"], TEST))
    plot(90, "01   损失随训练轮次变化", "训练轮次  /  Epoch", [r["epoch"] for r in history], losses)
    plot(673, "02   各预测时刻的平均位置误差 (m)", "预测时长 (s)",
         [f"{t:.3g}" for t in metrics["horizon_s"]], errors)
    node("rect", x=24, y=403, width=1112, height=97, rx=12, fill="#f1f6fa")
    text(44, 440, f'训练  ·  {metrics["train_drives"]} 条     最后一轮损失  {history[-1]["train_loss"]:.6g}', TRAIN, 16, bold=True)
    best = min(history, key=lambda r: r["validation_loss"])
    text(44, 475, f'最低验证损失  {best["validation_loss"]:.6g}   /   第 {best["epoch"]} 轮', MUTED)
    for data, label, count, y0, color in [(metrics, "验证", metrics["validation_drives"], 440, VALID),
                                          (final, "测试", metrics["test_drives"], 475, TEST)]:
        if data:
            m = data["network"]
            text(435, y0, f'{label} · {count} 条    Loss {data["loss"]:.6g}    ADE {m["ade_m"]:.4f} m    FDE {m["fde_m"]:.4f} m    RMSE {m["rmse_m"]:.4f} m', color, 15, bold=True)
        else:
            text(480, y0, "未分配独立测试行程", MUTED)
    ET.ElementTree(root).write(folder / "fit.svg", encoding="utf-8", xml_declaration=True)
