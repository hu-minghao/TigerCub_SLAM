"""Report the IMU-to-antenna estimate without modifying a run or its survey."""
import argparse
from collections import Counter
import csv
from html import escape
import json
from pathlib import Path

import numpy as np


def arm(row):
    xyz = np.array([float(row[f"lever_arm_{axis}_m"]) for axis in "xyz"])
    if not np.isfinite(xyz).all():
        raise ValueError("Non-finite antenna position")
    return xyz


def read_run(root):
    """Use receiver epochs, excluding rejected and pre-alignment measurements."""
    summary = json.loads((root / "gnss_summary.json").read_text())
    with (root / "gnss_events.csv").open() as stream:
        events = [r for r in csv.DictReader(stream) if r["status"] in ("aligned", "fused")]
    if not events or not summary["aligned"] or len(events) != summary["updates"]:
        raise ValueError(f"Missing or incomplete GNSS alignment in {root}")
    times = np.array([int(r["timestamp_ns"]) for r in events], dtype=np.int64)
    ranks = np.array([int(r["lever_arm_observable_rank"]) for r in events])
    if np.any(np.diff(times) <= 0) or np.any((ranks < 0) | (ranks > 3)):
        raise ValueError(f"Invalid receiver times or observability rank in {root}")
    graph = np.stack([arm(r) for r in events])
    joint = np.full_like(graph, np.nan)
    reasons = Counter()
    if summary.get("joint_viba"):
        with (root / "gnss_joint.csv").open() as stream:
            for row in csv.DictReader(stream):
                reasons[row["status"]] += 1
                if row["accepted"] != "1":
                    continue
                stamp = int(row["last_gnss_ns"])
                i = times.searchsorted(stamp)
                if (i == len(times) or times[i] != stamp or stamp > int(row["timestamp_ns"])
                        or np.isfinite(joint[i, 0])):
                    raise ValueError(f"Unmatched or repeated GNSS joint epoch in {root}")
                joint[i] = arm(row)
        if (sum(reasons.values()) != summary["joint_trials"] or
                np.isfinite(joint[:, 0]).sum() != summary["joint_updates"]):
            raise ValueError(f"Incomplete joint log in {root}")

    seconds = (times - times[0]) * 1e-9
    tail = graph[seconds >= seconds[-1] - 60.]
    run_file = root / "run.json"
    camera = json.loads(run_file.read_text()).get("mode") if run_file.exists() else None
    stats = dict(run=root.name, camera=camera, mode=summary["mode"], source=summary["source"],
                 estimate_lever_arm=summary["estimate_lever_arm"],
                 prior_sigma_m=summary["lever_arm_prior_sigma_m"],
                 initial_m=summary["initial_body_to_antenna_m"],
                 graph_final_m=graph[-1].tolist(), published_final_m=summary["body_to_antenna_m"],
                 updates=len(events), rank_counts=dict(sorted(Counter(ranks.tolist()).items())),
                 joint_status=dict(reasons), duration_s=float(seconds[-1]),
                 graph_last_60s_peak_to_peak_m=np.ptp(tail, axis=0).tolist())
    return stats, seconds, graph, ranks, joint


def plot(runs, path):
    # Keep Plotly optional for batch diagnostics and for the C++ test suite.
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=.055,
                        row_heights=[.28, .28, .28, .16])
    colors = ["#087f8c", "#ce541c", "#6956c4", "#546477", "#a92f72"]
    cameras = Counter(run[0]["camera"] for run in runs)
    for i, (stats, seconds, graph, ranks, joint) in enumerate(runs):
        color = colors[i % len(colors)]
        camera = stats["camera"]
        labels = {"mono": "单目", "monocular": "单目", "stereo": "双目"}
        name = labels[camera] if camera in labels and cameras[camera] == 1 else escape(stats["run"])
        for j, axis in enumerate("XYZ", 1):
            for group, values, label in (("graph", graph, "接收机图"), ("joint", joint, "联合窗")):
                if group == "joint" and not np.isfinite(values[:, 0]).any():
                    continue
                trace = name + " · " + label
                fig.add_trace(go.Scatter(
                    name=trace, x=seconds, y=100 * values[:, j - 1],
                    mode="lines" if group == "graph" else "markers",
                    line=dict(color=color, width=2), marker=dict(color=color, size=3, opacity=.45),
                    legendgroup=f"{i}-{group}", showlegend=j == 1,
                    hovertemplate="%{x:.2f} s · %{y:.3f} cm<extra>%{fullData.name}</extra>"),
                    row=j, col=1)
            fig.update_yaxes(title_text=f"{axis}  /  cm", row=j, col=1)
        fig.add_trace(go.Scatter(name=name, x=seconds, y=ranks, mode="lines",
                                 line=dict(color=color, shape="hv"), showlegend=False,
                                 legendgroup=f"{i}-graph"), row=4, col=1)
    fig.update_yaxes(title_text="可观测维数", range=[-.12, 3.12], dtick=1, row=4, col=1)
    fig.update_xaxes(title_text="各次全球对齐后经过的时间  /  s", row=4, col=1)
    fig.update_layout(
        title="IMU 至 GNSS 天线的杆臂变化 · 机体坐标系",
        template="plotly_white", height=840, hovermode="x unified",
        legend=dict(orientation="h", y=1.01, x=0, yanchor="bottom"),
        margin=dict(l=80, r=28, t=130, b=70))
    with path.open("x", encoding="utf-8") as stream:
        fig.write_html(stream, include_plotlyjs=True, config=dict(displaylogo=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path, help="Tiger run or GNSS replay folders")
    parser.add_argument("--html", type=Path, help="Write a standalone interactive Plotly report")
    args = parser.parse_args()
    results = [read_run(root) for root in args.runs]
    if args.html:
        plot(results, args.html)
    print(json.dumps([r[0] for r in results], indent=2, ensure_ascii=False, allow_nan=False))
