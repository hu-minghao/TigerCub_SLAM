#!/usr/bin/env python3
"""Density-normalized MapEval visualization for two maps with different point counts."""

import argparse
import html
import json
import time
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from map_quality import evaluation
from map_quality import compare_mme as cmp
from map_quality import visualize_mme as viz

CLASS_COLORS = ["#2b8cbe", "#f39c12", "#e74c3c"]
CLASS_RGB = ["rgb(43, 140, 190)", "rgb(243, 156, 18)", "rgb(231, 76, 60)"]
CLASS_LABELS = ["双方一致支持", "独有可靠覆盖", "孤立体素/疑似噪声"]


def _plotly_html(comparison, labels, bounds):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    details = comparison["voxel_details"]
    fig = make_subplots(rows=1, cols=2,
                        specs=[[{"type": "scene"}, {"type": "scene"}]],
                        subplot_titles=labels)
    for map_index, key in enumerate(("reference", "candidate")):
        centers = details[key]["centers"]
        classes = details[key]["classes"]
        for class_index in range(3):
            mask = classes == class_index
            if not mask.any():
                continue
            pts = centers[mask]
            fig.add_trace(go.Scatter3d(
                x=pts[:, 0], y=pts[:, 1], z=pts[:, 2], mode="markers",
                name=CLASS_LABELS[class_index] if map_index == 0 else None,
                showlegend=(map_index == 0),
                marker={"size": 3.0, "color": CLASS_RGB[class_index], "opacity": 0.82},
                hovertemplate=(f"{html.escape(labels[map_index])}<br>"
                               f"{CLASS_LABELS[class_index]}<br>"
                               "x=%{x:.2f} y=%{y:.2f} z=%{z:.2f}<extra></extra>"),
            ), row=1, col=map_index + 1)
    fig.update_scenes(
        xaxis_title="X (m)", yaxis_title="Y (m)", zaxis_title="Z (m)",
        aspectmode="data",
        xaxis={"range": bounds[0], "backgroundcolor": "rgb(25,25,25)", "gridcolor": "rgb(70,70,70)"},
        yaxis={"range": bounds[1], "backgroundcolor": "rgb(25,25,25)", "gridcolor": "rgb(70,70,70)"},
        zaxis={"range": bounds[2], "backgroundcolor": "rgb(25,25,25)", "gridcolor": "rgb(70,70,70)"},
        camera={"eye": {"x": 1.5, "y": -1.6, "z": 1.1}},
    )
    fig.update_layout(
        template="plotly_dark", paper_bgcolor="rgb(15,15,15)", plot_bgcolor="rgb(15,15,15)",
        height=720, margin={"l": 0, "r": 0, "t": 55, "b": 0},
        legend={"x": 0.01, "y": 0.98, "bgcolor": "rgba(20,20,20,0.7)"},
        font={"color": "#dddddd"},
    )
    return fig.to_html(full_html=False, include_plotlyjs="cdn",
                       config={"displaylogo": False, "responsive": True})


def _class_counts(classes):
    return [int((classes == index).sum()) for index in range(3)]


def _metric_table(comparison, labels):
    ref = comparison["reference"]
    cand = comparison["candidate"]
    ranking = comparison["ranking"]
    rows = [
        ("点数 Points", ref["point_count"], cand["point_count"]),
        ("占用体素 Occupied voxels", ref["occupied_voxels"], cand["occupied_voxels"]),
        ("可靠/孤立体素", f"{ref['reliable_voxels']} / {ref['occupied_voxels'] - ref['reliable_voxels']}",
         f"{cand['reliable_voxels']} / {cand['occupied_voxels'] - cand['reliable_voxels']}"),
        ("并集覆盖率 Coverage (%)", f"{ref['coverage_union_percent']:.1f}",
         f"{cand['coverage_union_percent']:.1f}"),
        ("跨图支持率 Support (%)", f"{ref['cross_support_percent']:.1f}",
         f"{cand['cross_support_percent']:.1f}"),
        ("Balanced MME ↓", f"{ref['mme_balanced_mean']:.3f}", f"{cand['mme_balanced_mean']:.3f}"),
        ("孤立体素 Isolated (%) ↓", f"{ref['isolated_voxel_percent']:.2f}",
         f"{cand['isolated_voxel_percent']:.2f}"),
    ]
    keys = ["points", "occupied", "reliable", "coverage_union", "cross_support",
            "mme_balanced", "isolated_voxels"]
    body = []
    for index, (name, rv, cv) in enumerate(rows):
        better = "-"
        key = keys[index]
        if key in ranking["metrics"]:
            item = ranking["metrics"][key]
            better = item.get("better", item.get("decision", "-"))
        body.append(f"<tr><td>{html.escape(name)}</td><td>{html.escape(str(rv))}</td>"
                    f"<td>{html.escape(str(cv))}</td><td>{html.escape(better)}</td></tr>")
    table = (f"<table><tr><th>指标</th><th>{html.escape(labels[0])}</th>"
             f"<th>{html.escape(labels[1])}</th><th>更优</th></tr>{''.join(body)}</table>")
    pair = comparison["pairwise"]
    pair_html = (
        "<table><tr><th>成对一致性</th><th>数值</th></tr>"
        f"<tr><td>容差体素支持 F1</td><td>{pair['voxel_support_f1_percent']:.1f}%</td></tr>"
        f"<tr><td>共享高斯 AWD 均值</td><td>{pair['awd_shared_mean_m']:.4f} m</td></tr>"
        f"<tr><td>SCS 局部一致性</td><td>{pair['scs']:.4f}</td></tr>"
        f"<tr><td>体素 Chamfer</td><td>{pair['voxel_chamfer_symmetric_m']:.4f} m</td></tr>"
        "</table>"
    )
    return table, pair_html


def _mme_colorscale(cmap_name="viridis", samples=64):
    matplotlib, _, _ = viz._matplotlib()
    cmap = viz._get_cmap(matplotlib, cmap_name)
    scale = []
    for index in range(samples):
        fraction = index / (samples - 1)
        red, green, blue, _ = cmap(fraction)
        scale.append([fraction, f"rgb({int(red * 255)},{int(green * 255)},{int(blue * 255)})"])
    return scale


def _compute_mme_comparison(maps, labels, mme_k, threshold, max_points=6000):
    maps_data = {}
    all_valid_values = []
    for point_set, label in zip(maps, labels):
        k = max(2, min(int(mme_k), len(point_set) - 1))
        values, valid = evaluation.compute_point_mme(point_set, mode="knn", k=k)
        selected_indices = np.flatnonzero(valid)
        if max_points > 0 and len(selected_indices) > max_points:
            rng = np.random.default_rng(0)
            selected_indices = np.sort(rng.choice(selected_indices, size=max_points,
                                                  replace=False))
        selected = point_set[selected_indices]
        selected_values = values[selected_indices]
        valid_values = values[valid]
        all_valid_values.append(valid_values)
        good = valid_values <= threshold
        maps_data[label] = {
            "point_count": int(len(point_set)),
            "valid_points": int(valid.sum()),
            "valid_percent": float(valid.mean() * 100.0),
            "mme_k": int(k),
            "mme_mean": float(valid_values.mean()),
            "mme_median": float(np.median(valid_values)),
            "mme_p05": float(np.percentile(valid_values, 5)),
            "mme_p95": float(np.percentile(valid_values, 95)),
            "threshold": float(threshold),
            "good_points": int(good.sum()),
            "bad_points": int((~good).sum()),
            "good_percent": float(good.mean() * 100.0),
            "bad_percent": float((~good).mean() * 100.0),
            "display_points": selected,
            "display_values": selected_values,
            "full_mme_values": valid_values,
            "display_sampled": bool(max_points > 0 and len(valid_indices := np.flatnonzero(valid)) > max_points),
        }
    combined = np.concatenate(all_valid_values)
    vmin, vmax = np.percentile(combined, (2.0, 98.0))
    if vmax <= vmin:
        vmin, vmax = float(combined.min()), float(combined.max())
    return {
        "labels": list(labels),
        "threshold": float(threshold),
        "mme_k": int(mme_k),
        "color_range": [float(vmin), float(vmax)],
        "maps": [maps_data[label] for label in labels],
        "display_sampled": any(maps_data[label]["display_sampled"] for label in labels),
    }


def _mme_html_table(mme_info, labels):
    maps = mme_info["maps"]
    rows = [
        ("点数", [str(m["point_count"]) for m in maps]),
        ("MME 有效点数 (%)", [f"{m['valid_points']} ({m['valid_percent']:.1f}%)" for m in maps]),
        ("MME 均值 ↓", [f"{m['mme_mean']:.3f}" for m in maps]),
        ("MME 中位数 ↓", [f"{m['mme_median']:.3f}" for m in maps]),
        ("MME P05 / P95", [f"{m['mme_p05']:.3f} / {m['mme_p95']:.3f}" for m in maps]),
        (f"优 (≤ {mme_info['threshold']:.2f}) (%)",
         [f"{m['good_percent']:.1f}% ({m['good_points']}点)" for m in maps]),
        (f"差 (> {mme_info['threshold']:.2f}) (%)",
         [f"{m['bad_percent']:.1f}% ({m['bad_points']}点)" for m in maps]),
    ]
    body = "".join(
        "<tr><td>" + html.escape(name) + "</td>" +
        "".join(f"<td>{html.escape(value)}</td>" for value in values) + "</tr>"
        for name, values in rows)
    return (f"<table><tr><th>指标</th><th>{html.escape(labels[0])}</th>"
            f"<th>{html.escape(labels[1])}</th></tr>{body}</table>")


def _plotly_mme_html(mme_info, labels, bounds):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    maps = mme_info["maps"]
    threshold = mme_info["threshold"]
    vmin, vmax = mme_info["color_range"]
    colorscale = _mme_colorscale("viridis")
    titles = [f"{labels[0]} 连续 MME", f"{labels[1]} 连续 MME",
              f"{labels[0]} 阈值≤{threshold:.2f} (优 {maps[0]['good_percent']:.1f}%)",
              f"{labels[1]} 阈值≤{threshold:.2f} (优 {maps[1]['good_percent']:.1f}%)"]
    fig = make_subplots(rows=2, cols=2,
                        specs=[[{"type": "scene"}, {"type": "scene"}],
                               [{"type": "scene"}, {"type": "scene"}]],
                        subplot_titles=titles, vertical_spacing=0.08, horizontal_spacing=0.05)
    for index, item in enumerate(maps, start=1):
        pts = item["display_points"]
        vals = item["display_values"]
        show_scale = index == len(maps)
        marker = {"size": 2.0, "opacity": 0.85, "color": vals,
                  "colorscale": colorscale, "cmin": vmin, "cmax": vmax,
                  "showscale": show_scale}
        if show_scale:
            marker["colorbar"] = {"title": "MME<br>(lower = better)",
                                  "len": 0.45, "thickness": 13, "y": 0.78}
        fig.add_trace(go.Scatter3d(
            x=pts[:, 0], y=pts[:, 1], z=pts[:, 2], mode="markers",
            marker=marker, name=f"{labels[index - 1]} MME", showlegend=False,
            hovertemplate=(f"{html.escape(labels[index - 1])}<br>"
                           "MME=%{marker.color:.3f}<extra></extra>"),
        ), row=1, col=index)
        good = vals <= threshold
        for mask, color, legend_name in ((~good, "rgb(231,76,60)", f"差 (>{threshold:.2f})"),
                                         (good, "rgb(46,204,113)", f"优 (≤{threshold:.2f})")):
            if not mask.any():
                continue
            chosen = pts[mask]
            fig.add_trace(go.Scatter3d(
                x=chosen[:, 0], y=chosen[:, 1], z=chosen[:, 2], mode="markers",
                marker={"size": 2.0, "color": color, "opacity": 0.88},
                name=legend_name if index == 1 else None, showlegend=(index == 1),
                customdata=vals[mask],
                hovertemplate=(f"{html.escape(labels[index - 1])}<br>"
                               "MME=%{customdata:.3f}<extra></extra>"),
            ), row=2, col=index)
    fig.update_scenes(
        xaxis_title="X (m)", yaxis_title="Y (m)", zaxis_title="Z (m)",
        aspectmode="data",
        xaxis={"range": bounds[0], "backgroundcolor": "rgb(25,25,25)", "gridcolor": "rgb(70,70,70)"},
        yaxis={"range": bounds[1], "backgroundcolor": "rgb(25,25,25)", "gridcolor": "rgb(70,70,70)"},
        zaxis={"range": bounds[2], "backgroundcolor": "rgb(25,25,25)", "gridcolor": "rgb(70,70,70)"},
        camera={"eye": {"x": 1.5, "y": -1.6, "z": 1.1}},
    )
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgb(15,15,15)",
                      plot_bgcolor="rgb(15,15,15)", height=900,
                      margin={"l": 0, "r": 75, "t": 55, "b": 0},
                      legend={"x": 0.82, "y": 0.45, "bgcolor": "rgba(20,20,20,0.7)"},
                      font={"color": "#dddddd"})
    return fig.to_html(full_html=False, include_plotlyjs="cdn",
                       config={"displaylogo": False, "responsive": True})


def _build_mme_threshold_figure(mme_info, labels, bounds, elev=24.0, azim=-60.0):
    from matplotlib.patches import Patch
    matplotlib, plt, colors = viz._matplotlib()
    cmp._configure_cjk_font(matplotlib)
    cmap = viz._get_cmap(matplotlib, "viridis")
    vmin, vmax = mme_info["color_range"]
    norm = colors.Normalize(vmin=vmin, vmax=vmax, clip=True)
    fig = plt.figure(figsize=(18.2, 14.2), facecolor="#f4f6f9")
    grid = fig.add_gridspec(2, 5, width_ratios=[1.0, 1.0, 0.11, 0.07, 0.72],
                            left=0.015, right=0.985, top=0.93, bottom=0.05,
                            hspace=0.16, wspace=0.0)
    axes3d = []
    for row, map_index in enumerate((0, 1)):
        for col in (0, 1):
            axis = fig.add_subplot(grid[row, col], projection="3d")
            axes3d.append(axis)
    maps = mme_info["maps"]
    threshold = mme_info["threshold"]
    for index, item in enumerate(maps):
        pts = item["display_points"]
        vals = item["display_values"]
        ax_mme = axes3d[index]
        ax_mme.scatter(pts[:, 0], pts[:, 1], pts[:, 2], c=vals, cmap=cmap, norm=norm,
                       s=3.0, marker="o", linewidths=0, depthshade=False, alpha=0.86)
        ax_mme.set_title(f"{labels[index]} — 连续 MME (k={item['mme_k']})\n"
                         f"均值={item['mme_mean']:.2f}  中位数={item['mme_median']:.2f}",
                         fontsize=12, fontweight="bold", pad=10)
        ax_thr = axes3d[index + 2]
        good = vals <= threshold
        ax_thr.scatter(pts[~good, 0], pts[~good, 1], pts[~good, 2], c=CLASS_COLORS[2],
                       s=3.0, marker="o", linewidths=0, depthshade=False, alpha=0.86)
        ax_thr.scatter(pts[good, 0], pts[good, 1], pts[good, 2], c="#2ecc71",
                       s=3.0, marker="o", linewidths=0, depthshade=False, alpha=0.88)
        ax_thr.set_title(f"{labels[index]} — 阈值 {threshold:.2f}\n"
                         f"优 {item['good_percent']:.1f}% / 差 {item['bad_percent']:.1f}%",
                         fontsize=12, fontweight="bold", pad=10)
    for axis in axes3d:
        axis.set_facecolor("#ffffff")
        axis.set_xlim(*bounds[0]); axis.set_ylim(*bounds[1]); axis.set_zlim(*bounds[2])
        axis.set_box_aspect(tuple(b[1] - b[0] for b in bounds), zoom=1.03)
        axis.set_xlabel("X (m)"); axis.set_ylabel("Y (m)"); axis.set_zlabel("Z (m)")
        axis.tick_params(labelsize=9)
        axis.view_init(elev=elev, azim=azim)
        for pane in (axis.xaxis.pane, axis.yaxis.pane, axis.zaxis.pane):
            pane.set_facecolor((0.97, 0.975, 0.985, 1.0))
            pane.set_edgecolor("#c4ccd6")
        axis.grid(True, color="#c4ccd6", linewidth=0.5, alpha=0.6)

    # Camera synchronization across all 2x2 MME views.
    active = {"axis": None}

    def copy_view(source, target):
        changed = False
        elev_s, azim_s = float(source.elev), float(source.azim)
        roll_s = float(getattr(source, "roll", 0.0))
        if (abs(target.elev - elev_s) > 1e-9 or abs(target.azim - azim_s) > 1e-9
                or abs(float(getattr(target, "roll", 0.0)) - roll_s) > 1e-9):
            target.view_init(elev=elev_s, azim=azim_s, roll=roll_s)
            changed = True
        lims = (source.get_xlim3d(), source.get_ylim3d(), source.get_zlim3d())
        cur = (target.get_xlim3d(), target.get_ylim3d(), target.get_zlim3d())
        if any(abs(a - b) > 1e-10 for l, c in zip(lims, cur) for a, b in zip(l, c)):
            target.set_xlim3d(lims[0]); target.set_ylim3d(lims[1]); target.set_zlim3d(lims[2])
            changed = True
        if changed:
            fig._combined_bg_valid = False
            fig.canvas.draw_idle()

    def on_press(event):
        if event.inaxes in axes3d:
            active["axis"] = event.inaxes

    def sync(event):
        source = event.inaxes if getattr(event, "inaxes", None) in axes3d else active["axis"]
        if source is None:
            return
        for target in axes3d:
            if target is not source:
                copy_view(source, target)

    def on_release(event):
        if active["axis"] is not None:
            for target in axes3d:
                if target is not active["axis"]:
                    copy_view(active["axis"], target)
            active["axis"] = None
        flush_pending = getattr(fig, "_combined_flush_pending", None)
        if flush_pending is not None:
            flush_pending()

    fig._mme_sync = (copy_view, active)
    fig.canvas.mpl_connect("button_press_event", on_press)
    fig.canvas.mpl_connect("motion_notify_event", sync)
    fig.canvas.mpl_connect("button_release_event", on_release)
    fig.canvas.mpl_connect("scroll_event", sync)

    cax = fig.add_subplot(grid[0, 3])
    mappable = matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap)
    mappable.set_array([])
    cbar = fig.colorbar(mappable, cax=cax)
    cbar.set_label("逐点 MME（越低越好）", fontsize=10)
    cbar.ax.tick_params(labelsize=9)
    cax_pos = cax.get_position()
    right_pos = axes3d[1].get_position()
    cax.set_position([cax_pos.x0, right_pos.y0 + right_pos.height * 0.18,
                      cax_pos.width, right_pos.height * 0.64])
    legend_axis = fig.add_subplot(grid[1, 3])
    legend_axis.axis("off")
    legend_axis.legend(handles=[Patch(facecolor="#2ecc71", label=f"优 MME≤{threshold:.2f}"),
                                Patch(facecolor=CLASS_COLORS[2], label=f"差 MME>{threshold:.2f}")],
                       loc="center", frameon=False, fontsize=9)
    fig.canvas.draw()
    right_top = axes3d[1].get_position()
    right_bottom = axes3d[3].get_position()
    info = fig.add_subplot(grid[:, 5])
    info_pos = info.get_position()
    info.set_position([info_pos.x0, right_bottom.y0, info_pos.width,
                       right_top.y1 - right_bottom.y0])
    info.axis("off")
    info.set_title("MME 与阈值指标", fontsize=13, fontweight="bold")
    lines = [f"共同阈值: {threshold:.2f}",
             f"MME kNN k: {mme_info['mme_k']}",
             f"共同色标: [{vmin:.2f}, {vmax:.2f}]", ""]
    for label, item in zip(labels, maps):
        lines += [
            f"{label}",
            f"  点数: {item['point_count']}",
            f"  有效 MME 点: {item['valid_percent']:.1f}%",
            f"  MME 均值: {item['mme_mean']:.3f}",
            f"  MME 中位数: {item['mme_median']:.3f}",
            f"  MME P05~P95: {item['mme_p05']:.3f} ~ {item['mme_p95']:.3f}",
            f"  优(≤阈值): {item['good_percent']:.1f}% ({item['good_points']}点)",
            f"  差(>阈值): {item['bad_percent']:.1f}% ({item['bad_points']}点)",
            "",
        ]
    lines += ["蓝紫=低 MME(局部更一致)", "黄色=高 MME(局部更离散)",
              "绿=优 MME≤阈值", "红=差 MME>阈值",
              "两图使用同一阈值与同一 MME 色标"]
    if mme_info["display_sampled"]:
        lines.append("三维视图为显示采样，指标按全量点统计")
    info.text(0.0, 0.97, "\n".join(lines), va="top", ha="left", fontsize=10.2,
              color="#1f2937", linespacing=1.4, transform=info.transAxes,
              bbox={"boxstyle": "round,pad=0.55", "facecolor": "#ffffff",
                    "edgecolor": "#cfd8e3"})
    fig.suptitle(f"MME 与同一阈值对比（k={mme_info['mme_k']}，阈值={threshold:.2f}）",
                 fontsize=15, fontweight="bold", color="#111827")

    def align_info_panel():
        top_pos = axes3d[1].get_position()
        bottom_pos = axes3d[3].get_position()
        info_pos = info.get_position()
        y0 = bottom_pos.y0
        height = top_pos.y1 - y0
        if abs(info_pos.y0 - y0) > 1e-5 or abs(info_pos.height - height) > 1e-5:
            info.set_position([info_pos.x0, y0, info_pos.width, height])
            return True
        return False

    aligning = {"busy": False}

    def on_draw(event):
        if aligning["busy"]:
            return
        if align_info_panel():
            aligning["busy"] = True
            fig.canvas.draw_idle()
            aligning["busy"] = False

    fig._mme_align = align_info_panel
    fig.canvas.mpl_connect("draw_event", on_draw)
    return fig, plt, axes3d


def _build_combined_figure(comparison, mme_info, labels, bounds, threshold=-4.0,
                           elev=24.0, azim=-60.0):
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.patches import Patch, Rectangle
    from matplotlib.widgets import Slider

    matplotlib, plt, colors = viz._matplotlib()
    cmp._configure_cjk_font(matplotlib)
    cmap = viz._get_cmap(matplotlib, "viridis")
    vmin, vmax = mme_info["color_range"]
    norm = colors.Normalize(vmin=vmin, vmax=vmax, clip=True)
    binary_cmap = ListedColormap(["#2ecc71", CLASS_COLORS[2]])
    binary_norm = BoundaryNorm([-0.5, 0.5, 1.5], binary_cmap.N)
    maps_mme = mme_info["maps"]

    fig = plt.figure(figsize=(20.0, 11.5), facecolor="#f4f6f9")
    grid = fig.add_gridspec(2, 5,
                            width_ratios=[1.0, 1.0, 1.0, 0.20, 0.74],
                            height_ratios=[1.0, 1.0],
                            left=0.012, right=0.992, top=0.895, bottom=0.035,
                            hspace=0.12, wspace=0.0)

    # 3 columns (density / continuous MME / threshold) x 2 rows (OV / Tiger).
    axes3d = []
    details = comparison["voxel_details"]
    for index, key in enumerate(("reference", "candidate")):
        axis = fig.add_subplot(grid[index, 0], projection="3d")
        axes3d.append(axis)
        centers = details[key]["centers"]
        classes = details[key]["classes"]
        for class_index in range(3):
            mask = classes == class_index
            if mask.any():
                pts = centers[mask]
                axis.scatter(pts[:, 0], pts[:, 1], pts[:, 2], c=CLASS_COLORS[class_index],
                             s=6, marker="s", linewidths=0, depthshade=False, alpha=0.86)
        axis.set_title(f"{labels[index]} — 密度归一化体素视图",
                       fontsize=12, fontweight="bold", pad=8)

    initial_threshold = float(threshold)
    cont_axes = []
    for index in range(2):
        axis_cont = fig.add_subplot(grid[index, 1], projection="3d")
        axes3d.append(axis_cont)
        cont_axes.append(axis_cont)
        axis_cont.set_title("", fontsize=11.5, fontweight="bold", pad=8)
    thr_axes = []
    for index in range(2):
        axis_thr = fig.add_subplot(grid[index, 2], projection="3d")
        axes3d.append(axis_thr)
        thr_axes.append(axis_thr)
        axis_thr.set_title("", fontsize=11.5, fontweight="bold", pad=8)

    continuous_scatters = []
    threshold_scatters = []
    for index, item in enumerate(maps_mme):
        pts = item["display_points"]
        vals = item["display_values"]
        rgba = cmap(norm(vals)).copy()
        rgba[:, 3] = np.where(vals <= initial_threshold, 0.88, 0.0)
        continuous_scatters.append(cont_axes[index].scatter(
            pts[:, 0], pts[:, 1], pts[:, 2], c=rgba, s=2.4, marker="o",
            linewidths=0, depthshade=False))
        classes = np.where(vals <= initial_threshold, 0, 1)
        initial_colors = binary_cmap(binary_norm(classes))
        threshold_scatters.append(thr_axes[index].scatter(
            pts[:, 0], pts[:, 1], pts[:, 2], c=initial_colors, s=2.4, marker="o",
            linewidths=0, depthshade=False, alpha=0.90))

    for axis in axes3d:
        axis.set_facecolor("#ffffff")
        axis.set_xlim(*bounds[0]); axis.set_ylim(*bounds[1]); axis.set_zlim(*bounds[2])
        axis.set_box_aspect(tuple(b[1] - b[0] for b in bounds), zoom=1.03)
        axis.set_xlabel("X (m)", fontsize=9); axis.set_ylabel("Y (m)", fontsize=9)
        axis.set_zlabel("Z (m)", fontsize=9)
        axis.tick_params(labelsize=8)
        for pane in (axis.xaxis.pane, axis.yaxis.pane, axis.zaxis.pane):
            pane.set_facecolor((0.97, 0.975, 0.985, 1.0))
            pane.set_edgecolor("#c4ccd6")
        axis.grid(True, color="#c4ccd6", linewidth=0.5, alpha=0.6)
        axis.view_init(elev=elev, azim=azim)

    # Synchronize all six 3D views.
    active = {"axis": None}

    def copy_view(source, target):
        changed = False
        elev_s, azim_s = float(source.elev), float(source.azim)
        roll_s = float(getattr(source, "roll", 0.0))
        if (abs(target.elev - elev_s) > 1e-9 or abs(target.azim - azim_s) > 1e-9
                or abs(float(getattr(target, "roll", 0.0)) - roll_s) > 1e-9):
            target.view_init(elev=elev_s, azim=azim_s, roll=roll_s)
            changed = True
        lims = (source.get_xlim3d(), source.get_ylim3d(), source.get_zlim3d())
        cur = (target.get_xlim3d(), target.get_ylim3d(), target.get_zlim3d())
        if any(abs(a - b) > 1e-10 for l, c in zip(lims, cur) for a, b in zip(l, c)):
            target.set_xlim3d(lims[0]); target.set_ylim3d(lims[1]); target.set_zlim3d(lims[2])
            changed = True
        if changed:
            fig.canvas.draw_idle()

    def on_press(event):
        if event.inaxes in axes3d:
            active["axis"] = event.inaxes

    def sync(event):
        source = event.inaxes if getattr(event, "inaxes", None) in axes3d else active["axis"]
        if source is None:
            return
        for target in axes3d:
            if target is not source:
                copy_view(source, target)

    def on_release(event):
        if active["axis"] is not None:
            for target in axes3d:
                if target is not active["axis"]:
                    copy_view(active["axis"], target)

    fig._combined_sync = (copy_view, active)
    fig.canvas.mpl_connect("button_press_event", on_press)
    fig.canvas.mpl_connect("motion_notify_event", sync)
    fig.canvas.mpl_connect("button_release_event", on_release)
    fig.canvas.mpl_connect("scroll_event", sync)

    fig.canvas.draw()
    # Right info panel spanning both rows, aligned with right-side 3D plot extents.
    right_top = axes3d[4].get_position().y1
    right_bottom = axes3d[5].get_position().y0
    info = fig.add_subplot(grid[:, 4])
    info_pos = info.get_position()
    info.set_position([info_pos.x0, right_bottom, info_pos.width, right_top - right_bottom])
    info.axis("off")
    info.set_title("综合评价与 MME 指标", fontsize=13, fontweight="bold", color="#1f2937")

    # Shared MME colorbar and horizontal threshold slider at the bottom of the info panel.
    mappable = matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap)
    mappable.set_array([])
    cax = info.inset_axes([0.10, 0.160, 0.80, 0.022])
    cbar = fig.colorbar(mappable, cax=cax, orientation="horizontal")
    cbar.set_label("逐点 MME（越低越好；蓝紫=低，黄=高）", fontsize=9, labelpad=4)
    cbar.ax.xaxis.set_label_position("top")
    cbar.ax.tick_params(labelsize=8)

    # Slider must be a top-level figure Axes (not an inset child Axes), otherwise
    # Matplotlib maps mouse events to the parent panel and Slider never sees them.
    info_rect = info.get_position()
    slider_ax = fig.add_axes([
        info_rect.x0 + 0.10 * info_rect.width,
        info_rect.y0 + 0.045 * info_rect.height,
        0.80 * info_rect.width,
        0.040 * info_rect.height,
    ])
    slider_ax.set_zorder(10)
    slider_ax.set_facecolor("#f4f6f9")
    all_values = np.concatenate([item["full_mme_values"] for item in maps_mme])
    valstep = 0.05
    initial_threshold = float(np.round(initial_threshold / valstep) * valstep)
    data_lo = float(np.percentile(all_values, 1))
    data_hi = float(np.percentile(all_values, 99))
    valmin = float(np.floor(min(data_lo, initial_threshold) / valstep) * valstep - valstep)
    valmax = float(np.ceil(max(data_hi, initial_threshold) / valstep) * valstep + valstep)
    threshold_slider = Slider(slider_ax, "", valmin, valmax, valinit=initial_threshold,
                              valstep=valstep, orientation="horizontal", valfmt="%.2f",
                              color="#2ecc71")
    # We drive redraws ourselves with a throttled blit (much faster than full 3D redraws).
    threshold_slider.drawon = False
    threshold_slider.track.set_facecolor("#d7dee8")
    threshold_slider.track.set_edgecolor("#aab6c5")
    threshold_slider.poly.set_facecolor("#2ecc71")
    threshold_slider.poly.set_edgecolor("#1e8e4e")
    slider_handle = getattr(threshold_slider, "_handle", None)
    if slider_handle is not None:
        slider_handle.set_markersize(15)
        slider_handle.set_markeredgewidth(2)
    threshold_slider.valtext.set_fontsize(9.5)
    threshold_slider.valtext.set_color("#1f2937")
    slider_ax.tick_params(labelsize=8)
    slider_ax.set_title("MME 阈值（拖动筛选）", fontsize=9, loc="left",
                        fontweight="bold", color="#334155")

    ref, cand = comparison["reference"], comparison["candidate"]
    ranking = comparison["ranking"]
    density_lines = [
        f"综合胜出: {ranking['winner']}",
        f"综合得分: {labels[0]} {ranking['score_reference']:.2f} | "
        f"{labels[1]} {ranking['score_candidate']:.2f}",
        f"体素尺寸: {comparison['settings']['voxel_size_m']:g} m   "
        f"匹配半径: {comparison['settings']['match_radius_m']:g} m",
        "指标对比（数值为 " + labels[0] + " / " + labels[1] + "）:",
    ]
    for key, name, field, arrow in [
            ("coverage_union", "并集覆盖率", "coverage_union_percent", "↑"),
            ("cross_support", "跨图支持率", "cross_support_percent", "↑"),
            ("mme_balanced", "Balanced MME", "mme_balanced_mean", "↓"),
            ("isolated_voxels", "孤立体素%", "isolated_voxel_percent", "↓")]:
        item = ranking["metrics"].get(key)
        if item:
            density_lines.append(
                f"  {name}{arrow}: {ref[field]:.2f} / {cand[field]:.2f} -> {item['better']} 更优")
    pair = comparison["pairwise"]
    density_lines += [
        f"容差体素支持 F1: {pair['voxel_support_f1_percent']:.1f}%",
        f"共享高斯 AWD: {pair['awd_shared_mean_m']:.3f} m   SCS: {pair['scs']:.3f}",
        "权重: 覆盖 0.35, 支持 0.20, MME 0.25, 孤立体素 0.20",
        "点数多少不计分; 蓝/绿=支持, 橙=独有, 红=疑似噪声",
    ]
    info.text(0.0, 0.99, "\n".join(density_lines), va="top", ha="left",
              fontsize=9.5, color="#1f2937", linespacing=1.32, transform=info.transAxes)
    # Score bars under density section.
    bar_ax = info.inset_axes([0.03, 0.645, 0.94, 0.075])
    scores = [ranking["score_reference"], ranking["score_candidate"]]
    bar_ax.barh([1, 0], scores, color=["#2b8cbe", "#2ca02c"], height=0.55)
    bar_ax.set_yticks([1, 0]); bar_ax.set_yticklabels(labels, fontsize=8.5)
    bar_ax.set_xlim(0, 1); bar_ax.set_xticks([])
    for spine in bar_ax.spines.values():
        spine.set_visible(False)
    for y_val, score_val in zip([1, 0], scores):
        bar_ax.text(min(score_val + 0.02, 0.86), y_val, f"{score_val:.2f}",
                    va="center", fontsize=8.5)
    bar_ax.set_title("综合得分", fontsize=9, loc="left", color="#334155")

    def mme_info_lines(current_threshold):
        lines = [
            "MME 与同一阈值对比",
            f"当前阈值: {current_threshold:.2f}   kNN k={mme_info['mme_k']}",
            f"共同色标: [{vmin:.2f}, {vmax:.2f}]",
        ]
        for label, item in zip(labels, maps_mme):
            full_vals = item["full_mme_values"]
            good = full_vals <= current_threshold
            good_pct = float(good.mean() * 100.0)
            lines += [
                f"{label}:",
                f"  MME 均值={item['mme_mean']:.3f}  中位={item['mme_median']:.3f}",
                f"  优(≤阈值)={good_pct:.1f}% ({int(good.sum())}点)",
                f"  差(>阈值)={100.0 - good_pct:.1f}% ({int((~good).sum())}点)",
            ]
        lines += ["", "连续 MME 行仅显示 MME≤阈值的点",
                  "蓝紫=低 MME 好, 黄=高 MME 差", "绿=优, 红=差",
                  "指标按全量点统计; 三维显示可采样"]
        return lines

    mme_text = info.text(0.0, 0.605, "\n".join(mme_info_lines(initial_threshold)),
                         va="top", ha="left", fontsize=9.5, color="#1f2937",
                         linespacing=1.32, transform=info.transAxes,
                         bbox={"boxstyle": "round,pad=0.5", "facecolor": "#ffffff",
                               "edgecolor": "#cfd8e3"})

    suptitle = fig.suptitle(
        f"地图对比可视化 — 密度归一化胜出: {ranking['winner']} | "
        f"MME 阈值: {initial_threshold:.2f}",
        fontsize=15, fontweight="bold", color="#111827", y=0.985)

    dynamic_artists = [
        *continuous_scatters,
        *threshold_scatters,
        axes3d[2].title, axes3d[3].title, axes3d[4].title, axes3d[5].title,
        mme_text, threshold_slider.poly, threshold_slider.valtext, suptitle,
    ]
    if slider_handle is not None:
        dynamic_artists.append(slider_handle)

    def apply_threshold(thr):
        thr = float(thr)
        for index, item in enumerate(maps_mme):
            vals = item["display_values"]
            rgba = cmap(norm(vals)).copy()
            rgba[:, 3] = np.where(vals <= thr, 0.88, 0.0)
            continuous_scatters[index].set_facecolors(rgba)
            classes = np.where(vals <= thr, 0, 1)
            threshold_scatters[index].set_facecolors(binary_cmap(binary_norm(classes)))
            full_vals = item["full_mme_values"]
            good = full_vals <= thr
            good_pct = float(good.mean() * 100.0)
            axes3d[2 + index].set_title(
                f"{labels[index]} — 连续 MME（仅显示 MME≤{thr:.2f}）\n"
                f"均值={item['mme_mean']:.2f}  优 {good_pct:.1f}%",
                fontsize=11.5, fontweight="bold", color="#111827", pad=8)
            axes3d[4 + index].set_title(
                f"{labels[index]} — 阈值 {thr:.2f}\n"
                f"优 {good_pct:.1f}% / 差 {100.0 - good_pct:.1f}%",
                fontsize=11.5, fontweight="bold", color="#111827", pad=8)
        mme_text.set_text("\n".join(mme_info_lines(thr)))
        suptitle.set_text(
            f"地图对比可视化 — 密度归一化胜出: {ranking['winner']} | MME 阈值: {thr:.2f}")

    fig._combined_bg = None
    fig._combined_bg_valid = False

    def rebuild_background():
        for artist in dynamic_artists:
            artist.set_visible(False)
        try:
            fig.canvas.draw()
            fig._combined_bg = fig.canvas.copy_from_bbox(fig.bbox)
            fig._combined_bg_valid = True
        finally:
            for artist in dynamic_artists:
                artist.set_visible(True)

    def blit_dynamic():
        if not fig._combined_bg_valid or fig._combined_bg is None:
            rebuild_background()
        canvas = fig.canvas
        try:
            canvas.restore_region(fig._combined_bg)
            for index in range(2):
                axes3d[2 + index].draw_artist(continuous_scatters[index])
                axes3d[4 + index].draw_artist(threshold_scatters[index])
            for axis in axes3d[2:6]:
                axis.draw_artist(axis.title)
            info.draw_artist(mme_text)
            slider_ax.draw_artist(threshold_slider.poly)
            if slider_handle is not None:
                slider_ax.draw_artist(slider_handle)
            slider_ax.draw_artist(threshold_slider.valtext)
            fig.draw_artist(suptitle)
            canvas.blit(fig.bbox)
        except Exception:
            fig._combined_bg_valid = False
            canvas.draw_idle()

    def render_threshold(thr):
        apply_threshold(thr)
        blit_dynamic()

    # Initial state is drawn into the background buffer once, then dynamic artists are blitted.
    apply_threshold(initial_threshold)
    rebuild_background()
    blit_dynamic()

    fig._combined_update = render_threshold
    fig._combined_apply = apply_threshold
    fig._combined_axes = axes3d
    fig._combined_slider = threshold_slider

    throttle = {"pending": None, "timer": None, "last": 0.0}
    min_interval = 0.045

    def flush_pending(*_args):
        if throttle["pending"] is None:
            return
        value = throttle["pending"]
        throttle["pending"] = None
        render_threshold(value)
        throttle["last"] = time.monotonic()

    def on_timer(*_args):
        try:
            if throttle["timer"] is not None:
                throttle["timer"].stop()
        finally:
            flush_pending()

    def schedule_flush(delay):
        try:
            if throttle["timer"] is None:
                timer = fig.canvas.new_timer(interval=max(1, int(delay * 1000)))
                timer.add_callback(on_timer)
                throttle["timer"] = timer
            else:
                throttle["timer"].interval = max(1, int(delay * 1000))
            throttle["timer"].start()
        except Exception:
            flush_pending()

    def on_slider_changed(value):
        throttle["pending"] = float(value)
        elapsed = time.monotonic() - throttle["last"]
        if elapsed >= min_interval:
            flush_pending()
        else:
            schedule_flush(min_interval - elapsed)

    fig._combined_flush_pending = flush_pending
    threshold_slider.on_changed(on_slider_changed)
    fig.canvas.mpl_connect("resize_event", lambda *_: setattr(fig, "_combined_bg_valid", False))
    return fig, plt


def _save_mme_png(path, mme_info, labels, bounds, dpi=150, elev=24.0, azim=-60.0):
    fig, plt, _ = _build_mme_threshold_figure(mme_info, labels, bounds, elev, azim)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _write_html(path, comparison, labels, bounds, mme_info=None):
    winner = comparison["ranking"]["winner"]
    ref = comparison["reference"]
    cand = comparison["candidate"]
    plot_html = _plotly_html(comparison, labels, bounds)
    table, pair_html = _metric_table(comparison, labels)
    mme_section_buttons = ""
    mme_section = ""
    if mme_info is not None:
        mme_section_buttons = ('<button class="tab-btn" onclick="showTab(\'mme\')">'
                               'MME 与同一阈值对比</button>')
        mme_plot = _plotly_mme_html(mme_info, labels, bounds)
        mme_table = _mme_html_table(mme_info, labels)
        mme_section = f"""
<div id="tab-mme" class="tab-content" style="display:none">
<div class="layout"><div class="plot">{mme_plot}</div><aside class="panel">
<h2>MME 与阈值指标</h2>{mme_table}
<div class="note">
共同阈值 {mme_info['threshold']:.2f}（两图相同）；MME 色标共同范围
[{mme_info['color_range'][0]:.2f}, {mme_info['color_range'][1]:.2f}]；
蓝紫=低 MME（局部更一致），黄色=高 MME；
绿=优（MME≤阈值），红=差（MME>阈值）。指标按全量点统计。
</div></aside></div></div>"""
    ref_counts = _class_counts(comparison["voxel_details"]["reference"]["classes"])
    cand_counts = _class_counts(comparison["voxel_details"]["candidate"]["classes"])
    score_r = comparison["ranking"]["score_reference"]
    score_c = comparison["ranking"]["score_candidate"]
    bars = f"""
<div class="bars">
  <div class="bar-row"><span class="bar-label">{html.escape(labels[0])}</span>
    <div class="bar-track"><div class="bar-fill ref" style="width:{score_r*100:.1f}%"></div></div>
    <span class="bar-score">{score_r:.2f}</span></div>
  <div class="bar-row"><span class="bar-label">{html.escape(labels[1])}</span>
    <div class="bar-track"><div class="bar-fill cand" style="width:{score_c*100:.1f}%"></div></div>
    <span class="bar-score">{score_c:.2f}</span></div>
</div>"""
    doc = f"""<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">
<title>Density-normalized MapEval Comparison</title>
<style>
body {{ background:#111; color:#e6e6e6; font-family:system-ui,sans-serif; margin:16px 20px; }}
h1 {{ font-size:21px; margin:0 0 6px; }} h2 {{ font-size:15px; color:#9fd7ff; margin:0 0 6px; }}
.winner {{ background:#16324a; border:1px solid #3a6f9c; border-radius:6px; padding:10px 14px;
          margin:8px 0 12px; font-size:16px; }}
.winner b {{ font-size:19px; color:#7ee2a8; }}
.layout {{ display:flex; gap:16px; align-items:flex-start; flex-wrap:wrap; }}
.plot {{ flex:1 1 900px; min-width:0; }}
.panel {{ flex:0 0 360px; max-width:100%; }}
table {{ border-collapse:collapse; width:100%; font-size:12.5px; margin:8px 0; }}
th,td {{ border:1px solid #444; padding:4px 7px; text-align:left; }}
th {{ background:#222; }} .note {{ color:#aaa; font-size:12.5px; line-height:1.45; }}
.swatch {{ display:inline-block; width:11px; height:11px; margin-right:4px; vertical-align:middle; }}
.bars {{ margin:8px 0 10px; }}
.bar-row {{ display:flex; align-items:center; gap:8px; margin:4px 0; font-size:12.5px; }}
.bar-label {{ width:56px; }} .bar-score {{ width:38px; text-align:right; }}
.bar-track {{ flex:1; background:#2a2a2a; height:12px; border-radius:3px; overflow:hidden; }}
.bar-fill {{ height:12px; }} .bar-fill.ref {{ background:#2b8cbe; }} .bar-fill.cand {{ background:#2ca02c; }}
.tabs {{ margin:8px 0 10px; }} .tab-btn {{ background:#1e293b; color:#dbeafe; border:1px solid #3b5f82;
 border-radius:5px; padding:7px 14px; margin-right:6px; cursor:pointer; font-size:13px; }}
.tab-btn.active {{ background:#2b6ca3; color:#fff; }}
</style></head><body>
<h1>密度归一化 MapEval 对比（点数无关）</h1>
<div class="winner">综合胜出: <b>{html.escape(winner)}</b>
 · 综合得分：{html.escape(labels[0])} {score_r:.2f} vs {html.escape(labels[1])} {score_c:.2f}
 · 体素 {comparison['settings']['voxel_size_m']:g}m，匹配半径 {comparison['settings']['match_radius_m']:g}m</div>
<div class="tabs"><button class="tab-btn active" onclick="showTab('density')">密度归一化对比</button>{mme_section_buttons}</div>
<div id="tab-density" class="tab-content">
<div class="layout"><div class="plot">{plot_html}</div><aside class="panel">
<h2>综合得分</h2>{bars}
<h2>指标与排名</h2>{table}{pair_html}
<div class="note">
<span class="swatch" style="background:#2b8cbe"></span>双方一致支持：
{html.escape(labels[0])} {ref_counts[0]} 体素 / {html.escape(labels[1])} {cand_counts[0]} 体素<br>
<span class="swatch" style="background:#f39c12"></span>独有可靠覆盖：
{html.escape(labels[0])} {ref_counts[1]} / {html.escape(labels[1])} {cand_counts[1]}<br>
<span class="swatch" style="background:#e74c3c"></span>孤立体素/疑似噪声：
{html.escape(labels[0])} {ref_counts[2]} / {html.escape(labels[1])} {cand_counts[2]}<br><br>
评分权重：覆盖率 0.35、跨图支持 0.20、Balanced MME 0.25、孤立体素 0.20；
点数/每体素点数不参与评分。蓝色为双方支持区域，橙色为独有可靠覆盖，红色为疑似噪声；
无真值时该算法给出相对排序，若有稠密 GT 请优先做相对 GT 的 MapEval。
</div></aside></div></div>{mme_section}
<script>
function showTab(name) {{
  document.querySelectorAll('.tab-content').forEach(function(el) {{
    el.style.display = (el.id === 'tab-' + name) ? 'block' : 'none';
  }});
  document.querySelectorAll('.tab-btn').forEach(function(btn) {{
    btn.classList.toggle('active', btn.getAttribute('onclick').indexOf("'" + name + "'") >= 0);
  }});
  setTimeout(function() {{
    if (window.Plotly) {{
      document.querySelectorAll('#tab-' + name + ' .plotly-graph-div').forEach(function(gd) {{
        Plotly.Plots.resize(gd);
      }});
    }}
  }}, 80);
}}
</script></body></html>"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(doc, encoding="utf-8")


def _build_png_figure(comparison, labels, bounds, elev=24.0, azim=-60.0):
    from matplotlib.patches import Patch, Rectangle
    matplotlib, plt, colors = viz._matplotlib()
    cmp._configure_cjk_font(matplotlib)
    fig = plt.figure(figsize=(18.0, 8.4), facecolor="#f4f6f9")
    grid = fig.add_gridspec(1, 5, width_ratios=[1.0, 0.03, 1.0, 0.09, 0.78],
                            left=0.015, right=0.985, top=0.88, bottom=0.07, wspace=0.0)
    details = comparison["voxel_details"]
    axes3d = []
    for index, key in enumerate(("reference", "candidate")):
        axis = fig.add_subplot(grid[0, index * 2], projection="3d")
        axes3d.append(axis)
        centers = details[key]["centers"]
        classes = details[key]["classes"]
        for class_index in range(3):
            mask = classes == class_index
            if not mask.any():
                continue
            pts = centers[mask]
            axis.scatter(pts[:, 0], pts[:, 1], pts[:, 2], c=CLASS_COLORS[class_index],
                         s=7, marker="s", linewidths=0, depthshade=False, alpha=0.86)
        axis.set_xlim(*bounds[0]); axis.set_ylim(*bounds[1]); axis.set_zlim(*bounds[2])
        axis.set_box_aspect(tuple(b[1] - b[0] for b in bounds), zoom=1.03)
        axis.set_xlabel("X (m)"); axis.set_ylabel("Y (m)"); axis.set_zlabel("Z (m)")
        axis.tick_params(labelsize=9)
        for pane in (axis.xaxis.pane, axis.yaxis.pane, axis.zaxis.pane):
            pane.set_facecolor((0.97, 0.975, 0.985, 1.0))
            pane.set_edgecolor("#c4ccd6")
        axis.grid(True, color="#c4ccd6", linewidth=0.5, alpha=0.6)
        axis.view_init(elev=elev, azim=azim)
        axis.set_title(f"{labels[index]} — 密度归一化体素视图",
                       fontsize=13, fontweight="bold", color="#111827", pad=10)

    # Synchronize camera between the two 3D views.
    active = {"axis": None}

    def copy_view(source, target):
        changed = False
        elev_s, azim_s = float(source.elev), float(source.azim)
        roll_s = float(getattr(source, "roll", 0.0))
        if (abs(target.elev - elev_s) > 1e-9 or abs(target.azim - azim_s) > 1e-9
                or abs(float(getattr(target, "roll", 0.0)) - roll_s) > 1e-9):
            target.view_init(elev=elev_s, azim=azim_s, roll=roll_s)
            changed = True
        lims = (source.get_xlim3d(), source.get_ylim3d(), source.get_zlim3d())
        cur = (target.get_xlim3d(), target.get_ylim3d(), target.get_zlim3d())
        if any(abs(a - b) > 1e-10 for l, c in zip(lims, cur) for a, b in zip(l, c)):
            target.set_xlim3d(lims[0]); target.set_ylim3d(lims[1]); target.set_zlim3d(lims[2])
            changed = True
        if changed:
            fig.canvas.draw_idle()

    def on_press(event):
        if event.inaxes in axes3d:
            active["axis"] = event.inaxes

    def sync(event):
        source = event.inaxes if getattr(event, "inaxes", None) in axes3d else active["axis"]
        if source is not None:
            copy_view(source, axes3d[1] if source is axes3d[0] else axes3d[0])

    def on_release(event):
        if active["axis"] is not None:
            class E:
                inaxes = active["axis"]
            sync(E())

    fig._density_sync = (copy_view, active)
    fig.canvas.mpl_connect("button_press_event", on_press)
    fig.canvas.mpl_connect("motion_notify_event", sync)
    fig.canvas.mpl_connect("button_release_event", on_release)
    fig.canvas.mpl_connect("scroll_event", sync)

    ref, cand = comparison["reference"], comparison["candidate"]
    ranking = comparison["ranking"]
    # Ensure 3D axes have their final square aspect positions before aligning the side panel.
    fig.canvas.draw()
    right_pos = axes3d[1].get_position()
    info = fig.add_subplot(grid[0, 4])
    info_pos = info.get_position()
    info.set_position([info_pos.x0, right_pos.y0, info_pos.width, right_pos.height])
    info.axis("off")
    info.set_title("综合评价", fontsize=13, fontweight="bold", color="#1f2937")
    lines = [
        f"综合胜出: {ranking['winner']}",
        f"综合得分: {labels[0]} {ranking['score_reference']:.2f}  |  "
        f"{labels[1]} {ranking['score_candidate']:.2f}",
        "",
        f"体素尺寸: {comparison['settings']['voxel_size_m']:g} m    "
        f"匹配半径: {comparison['settings']['match_radius_m']:g} m",
        "",
        "指标对比（数值为 " + labels[0] + " / " + labels[1] + "）:",
    ]
    metric_labels = [("coverage_union", "并集覆盖率", "coverage_union_percent", "↑"),
                     ("cross_support", "跨图支持率", "cross_support_percent", "↑"),
                     ("mme_balanced", "Balanced MME", "mme_balanced_mean", "↓"),
                     ("isolated_voxels", "孤立体素%", "isolated_voxel_percent", "↓")]
    for key, name, field, arrow in metric_labels:
        item = ranking["metrics"].get(key)
        if not item:
            continue
        better = item["better"]
        lines.append(f"  {name}{arrow}: {ref[field]:.2f} / {cand[field]:.2f}  ->  {better} 更优")
    pair = comparison["pairwise"]
    lines += [
        "",
        f"容差体素支持 F1: {pair['voxel_support_f1_percent']:.1f}%",
        f"共享高斯 AWD: {pair['awd_shared_mean_m']:.3f} m",
        f"SCS 局部一致性: {pair['scs']:.3f}",
        "",
        "评分权重: 覆盖率 0.35, 支持 0.20, MME 0.25, 孤立体素 0.20",
        "点数多少不计分; 绿/蓝=支持, 橙=独有, 红=疑似噪声",
    ]
    info.text(0.0, 0.97, "\n".join(lines), va="top", ha="left", fontsize=10.2,
              color="#1f2937", linespacing=1.45, transform=info.transAxes,
              bbox={"boxstyle": "round,pad=0.55", "facecolor": "#ffffff",
                    "edgecolor": "#cfd8e3"})
    bar_ax = info.inset_axes([0.03, 0.02, 0.94, 0.12])
    scores = [ranking["score_reference"], ranking["score_candidate"]]
    bar_colors = ["#2b8cbe", "#2ca02c"]
    bar_ax.barh([1, 0], scores, color=bar_colors, height=0.55)
    bar_ax.set_yticks([1, 0]); bar_ax.set_yticklabels(labels, fontsize=9)
    bar_ax.set_xlim(0, 1); bar_ax.set_xticks([])
    for spine in bar_ax.spines.values():
        spine.set_visible(False)
    for y, value in zip([1, 0], scores):
        bar_ax.text(min(value + 0.02, 0.86), y, f"{value:.2f}", va="center", fontsize=9)
    bar_ax.set_title("综合得分", fontsize=9.5, loc="left", color="#334155")
    legend = [Patch(facecolor=CLASS_COLORS[i], label=CLASS_LABELS[i]) for i in range(3)]
    fig.legend(handles=legend, loc="lower center", ncol=3, frameon=False, fontsize=10)
    fig.suptitle(f"密度归一化 MapEval 对比 — 综合胜出: {ranking['winner']}",
                 fontsize=15, fontweight="bold", color="#111827")

    def align_info_panel():
        right_pos = axes3d[1].get_position()
        info_pos = info.get_position()
        if (abs(info_pos.y0 - right_pos.y0) > 1e-5
                or abs(info_pos.height - right_pos.height) > 1e-5):
            info.set_position([info_pos.x0, right_pos.y0, info_pos.width, right_pos.height])
            return True
        return False

    aligning = {"busy": False}

    def on_draw(event):
        if aligning["busy"]:
            return
        if align_info_panel():
            aligning["busy"] = True
            fig.canvas.draw_idle()
            aligning["busy"] = False

    fig._density_align = align_info_panel
    fig.canvas.mpl_connect("draw_event", on_draw)
    return fig, plt


def _save_png(path, comparison, labels, bounds, dpi=150, elev=24.0, azim=-60.0):
    fig, plt = _build_png_figure(comparison, labels, bounds, elev=elev, azim=azim)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("maps", nargs=2, help="Two SE(3)-aligned maps (PCD/PLY)")
    parser.add_argument("--labels", nargs=2, default=None)
    parser.add_argument("--voxel-size", type=float, default=0.5)
    parser.add_argument("--match-factor", type=float, default=1.5)
    parser.add_argument("--covariance-shrinkage", type=float, default=0.8)
    parser.add_argument("--mme-k", type=int, default=10)
    parser.add_argument("--neighbor-radius-factor", type=float, default=2.0)
    parser.add_argument("--min-neighbors", type=int, default=2)
    parser.add_argument("--output-html")
    parser.add_argument("--output-png")
    parser.add_argument("--output-mme-png")
    parser.add_argument("--output-json")
    parser.add_argument("--mme-threshold", type=float, default=-4.0,
                        help="Shared MME threshold for both maps (default -4.0)")
    parser.add_argument("--mme-max-points", type=int, default=6000,
                        help="Max points rendered per map in MME view (0 = all)")
    parser.add_argument("--open-html", action="store_true")
    parser.add_argument("--show", action="store_true")
    parser.add_argument("--dpi", type=int, default=150)
    parser.add_argument("--elev", type=float, default=24.0)
    parser.add_argument("--azim", type=float, default=-60.0)
    args = parser.parse_args(argv)
    viz._INTERACTIVE = bool(args.show)
    labels = args.labels or [Path(args.maps[0]).stem, Path(args.maps[1]).stem]
    maps = [evaluation.read_point_cloud(path) for path in args.maps]
    comparison = evaluation.compute_density_normalized_comparison(
        maps[0], maps[1], reference_name=labels[0], candidate_name=labels[1],
        voxel_size=args.voxel_size, match_radius_factor=args.match_factor,
        covariance_shrinkage=args.covariance_shrinkage, mme_k=args.mme_k,
        neighbor_radius_factor=args.neighbor_radius_factor,
        min_neighbors=args.min_neighbors, return_details=True)
    all_points = np.vstack((comparison["voxel_details"]["reference"]["centers"],
                            comparison["voxel_details"]["candidate"]["centers"]))
    bmin, bmax = all_points.min(axis=0), all_points.max(axis=0)
    margin = np.maximum((bmax - bmin) * 0.03, 0.2)
    lo, hi = bmin - margin, bmax + margin
    bounds = [(float(lo[i]), float(hi[i])) for i in range(3)]
    mme_info = None
    if args.output_html or args.output_mme_png or args.show:
        mme_info = _compute_mme_comparison(
            maps, labels, args.mme_k, args.mme_threshold, args.mme_max_points)
    if args.output_json:
        payload = {key: value for key, value in comparison.items() if key != "voxel_details"}
        if mme_info is not None:
            payload["mme_comparison"] = {
                "threshold": mme_info["threshold"], "mme_k": mme_info["mme_k"],
                "color_range": mme_info["color_range"],
                "maps": [{key: value for key, value in item.items()
                          if not key.startswith("display_")}
                         for item in mme_info["maps"]],
            }
        path = Path(args.output_json)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2) + "\n")
    if args.output_html:
        _write_html(args.output_html, comparison, labels, bounds, mme_info=mme_info)
        if args.open_html:
            import webbrowser
            webbrowser.open(Path(args.output_html).resolve().as_uri())
    if args.output_png:
        _save_png(args.output_png, comparison, labels, bounds,
                  dpi=args.dpi, elev=args.elev, azim=args.azim)
    if args.output_mme_png:
        if mme_info is None:
            mme_info = _compute_mme_comparison(
                maps, labels, args.mme_k, args.mme_threshold, args.mme_max_points)
        _save_mme_png(args.output_mme_png, mme_info, labels, bounds,
                      dpi=args.dpi, elev=args.elev, azim=args.azim)
    if args.show:
        if mme_info is None:
            mme_info = _compute_mme_comparison(
                maps, labels, args.mme_k, args.mme_threshold, args.mme_max_points)
        fig_combined, plt = _build_combined_figure(
            comparison, mme_info, labels, bounds, threshold=args.mme_threshold,
            elev=args.elev, azim=args.azim)
        fig_combined._combined_figure = fig_combined
        plt.show()
        plt.close(fig_combined)
    print(f"Density-normalized winner: {comparison['ranking']['winner']} "
          f"({labels[0]} {comparison['ranking']['score_reference']:.2f} vs "
          f"{labels[1]} {comparison['ranking']['score_candidate']:.2f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
