#!/usr/bin/env python3
"""Render the publication timeline from the captured half-second bins.

Use --trace MAV0 RUN to reconstruct the string for one unthrottled TUM VI
replay. Only camera times, observed VI states and live publications are used.
"""
import argparse
import csv
from html import escape
from itertools import groupby
from pathlib import Path


def read_table(path):
    with path.open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def trace(mav0, run):
    with (mav0 / "cam0/data.csv").open() as stream:
        times = [int(r[0]) for r in csv.reader(stream) if r and not r[0].startswith("#")]
    live = [int(x["timestamp_ns"]) for x in read_table(run / "online_poses.csv")]
    if not live or sorted(set(live)) != live or not set(live).issubset(times):
        raise ValueError("Expected ordered, unique, exposure-time publications")
    published = set(live)
    states = {int(x["timestamp_ns"]): x["status"] for x in read_table(run / "vislam.csv")}
    bins = {}
    for t in times:
        if t < live[0]:
            event = 0
        elif t not in published:
            event = 3
        elif states.get(t) not in ("initialized", "fused"):
            event = 2
        else:
            event = 1
        key = (t - times[0]) // 500_000_000
        bins[key] = max(bins.get(key, 0), event)
    if len(bins) != max(bins) + 1:
        raise ValueError("Missing input intervals")
    return "".join("PFWM"[bins[i]] for i in range(len(bins)))


def render(rows):
    index = {(r["dataset"], r["camera"], r["version"], int(r["repeat"])): r
             for r in rows}
    if len(index) != 32 or len(rows) != len(index):
        raise ValueError("Expected two versions, two cameras, four scenes and two runs")
    pen, muted = "#162e40", "#4b6477"
    palette = {"P": "#c2cdd5", "F": "#067b74", "W": "#d98216", "M": "#b44556"}
    body = ['<svg xmlns="http://www.w3.org/2000/svg" width="1252" height="775" '
            'viewBox="0 0 1252 775" role="img" aria-labelledby="ttl desc">',
            '<title id="ttl">单目与双目在线更新状态</title>',
            '<desc id="desc">每组先列首次合并，再列加入运动检查的两次回放。'
            '对照最右列的高频里程计分段数与在线 ATE。颜色仅标识更新状态。</desc>',
            '<rect width="1252" height="775" rx="14" fill="#f8fafc"/>',
            '<g font-family="Noto Sans CJK SC, Microsoft YaHei, sans-serif">']

    def box(x, y, w, h, color):
        body.append(f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" fill="{color}"/>')

    def label(x, y, text, size=14, color=pen, weight=400, anchor="start"):
        body.append(f'<text x="{x:g}" y="{y:g}" font-size="{size}" fill="{color}" '
                    f'font-weight="{weight}" text-anchor="{anchor}">{escape(str(text))}</text>')

    label(25, 41, "移动前景下的在线更新", 25, weight=700)
    label(26, 69, "同一版本分两行，按第 1、2 遍排列。每格 0.5 秒，保留最严重的状态。", 15, muted)
    for x, code, text in ((25, "P", "首发前"), (139, "F", "正常融合"),
                          (267, "W", "有发布，存在拒绝、桥接或其他非融合状态"),
                          (627, "M", "首发后缺发布")):
        box(x, 90, 18, 12, palette[code])
        label(x + 25, 102, text, 14)
    box(823, 90, 25, 12, "#acc6ea")
    label(856, 102, "前景出现时段", 14)
    label(1226, 102, "ATE 单位为 cm", 14, muted, anchor="end")
    label(25, 179, "条件", 14, muted)
    label(112, 179, "版本", 14, muted)
    for origin, room, header in ((205, "", "Room1  ·  60 µs / 行"),
                                 (730, "Room3", "Room3  ·  35 µs / 行")):
        label(origin, 146, header, 19, weight=700)
        label(origin + 416, 179, "段数", 14, muted, anchor="end")
        label(origin + 490, 179, "ATE", 14, muted, anchor="end")
        scale = 2.6
        for sec in (0, 30, 60, 90, 120):
            label(origin + sec * scale, 179, str(sec), 13, muted, anchor="middle")
        label(origin + 368, 179, "秒", 13, muted, anchor="end")
        for j, (scene, camera, title) in enumerate((
                ("Moving", "mono", "单前景单目"), ("Moving", "stereo", "单前景双目"),
                ("Crowd", "mono", "四前景单目"), ("Crowd", "stereo", "四前景双目"))):
            y = 195 + j * 125
            if not room:
                label(25, y + 56, title, 14, weight=700)
                box(25, y + 111, 1201, 1, "#d4dee6")
            for lo, hi in ((12, 30), (51, 69), (92, 116)):
                box(origin + lo * scale, y - 5, (hi - lo) * scale, 110, "#e0ebfb")
                box(origin + lo * scale, y - 5, (hi - lo) * scale, 4, "#acc6ea")
            for k, (version, name) in enumerate((("a217b27", "首次合并"), ("final", "加入检查"))):
                if not room:
                    label(112, y + 26 + 56 * k, name, 14, pen if k else muted)
                for iteration in (1, 2):
                    row = index[room + scene, camera, version, iteration]
                    seq = row["bins"]
                    if not 280 <= len(seq) <= 284:
                        raise ValueError("Expected full input times, including any lost tail")
                    dy = y + k * 56 + (iteration - 1) * 22
                    start = 0
                    for event, span in groupby(seq):
                        count = sum(1 for _ in span)
                        box(origin + start * scale / 2, dy + 3, count * scale / 2, 15,
                            palette[event])
                        start += count
                    label(origin + 416, dy + 16, row["imu_segments"], 14, muted, anchor="end")
                    ate = row["odom_ate_cm"]
                    label(origin + 490, dy + 16, f"{float(ate):.2f}" if ate else "未完成",
                          14, pen if ate else palette["M"], anchor="end")
    label(25, 722, "段数为高频 IMU 里程计的连续片段数。图中只标记状态，绿色区间仍可能有位姿误差。", 14, muted)
    label(25, 748, "首发 ATE 按完整回放的共同曝光评分。中断的短轨迹不参与整段误差比较。", 14, muted)
    return "\n".join(body + ["</g>", "</svg>", ""])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, nargs=2, metavar=("MAV0", "RUN"))
    parser.add_argument("--table", type=Path)
    parser.add_argument("--svg", type=Path)
    args = parser.parse_args()
    if args.trace:
        print(trace(*args.trace))
    elif args.table and args.svg:
        args.svg.write_text(render(read_table(args.table)), encoding="utf-8")
    else:
        parser.error("Specify --trace MAV0 RUN or --table TABLE --svg FILE")
