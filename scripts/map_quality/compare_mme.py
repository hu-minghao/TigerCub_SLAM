#!/usr/bin/env python3
"""Concise multi-map MME quality comparison with shared scale 3D voxels and XY heatmaps."""

import argparse
import csv
import html
import json
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from map_quality import evaluation
from map_quality import surface as surface_tool
from map_quality import visualize_mme as viz

POINT_CLOUD_CANDIDATES = ("points.pcd", "points.ply", "map.pcd", "map.ply")
TRAJECTORY_CANDIDATES = (
    "trajectory.tum", "poses.tum", "trajectory.csv", "poses.csv",
    "trajectory_imu.tum", "trajectory_imu.csv", "online_poses.csv",
)


def resolve_map_and_trajectory(path, trajectory=None):
    """Resolve a map file or run-output directory and its optional trajectory."""
    source = Path(path)
    if source.is_dir():
        map_path = next((source / name for name in POINT_CLOUD_CANDIDATES
                         if (source / name).is_file()), None)
        if map_path is None:
            found = sorted([item for item in source.iterdir()
                            if item.is_file() and item.suffix.lower() in (".pcd", ".ply")])
            if not found:
                raise FileNotFoundError(
                    f"No PCD/PLY map found in directory: {source}")
            map_path = found[0]
        if trajectory is not None:
            traj_path = Path(trajectory)
            if not traj_path.is_absolute() and not traj_path.exists():
                traj_path = source / traj_path
        else:
            traj_path = next((source / name for name in TRAJECTORY_CANDIDATES
                              if (source / name).is_file()), None)
            if traj_path is None:
                candidates = sorted([item for item in source.iterdir()
                                     if item.is_file() and item.suffix.lower() in (".tum", ".csv")])
                if len(candidates) == 1:
                    traj_path = candidates[0]
    else:
        map_path = source
        traj_path = Path(trajectory) if trajectory is not None else None
    if not map_path.is_file():
        raise FileNotFoundError(f"Map file not found: {map_path}")
    if traj_path is not None and not traj_path.is_file():
        raise FileNotFoundError(f"Trajectory file not found: {traj_path}")
    return map_path, traj_path


def _quaternion_to_rotation(quaternion):
    """Convert a TUM qx,qy,qz,qw quaternion to a 3x3 rotation matrix."""
    q = np.asarray(quaternion, dtype=np.float64)
    if q.shape != (4,) or not np.isfinite(q).all():
        return None
    norm = float(np.linalg.norm(q))
    if norm < 1e-12:
        return None
    x, y, z, w = q / norm
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
    ], dtype=np.float64)


def load_trajectory_data(path):
    """Load TUM/CSV trajectory positions and optional qx,qy,qz,qw quaternions."""
    source = Path(path)
    positions = []
    quaternions = []
    has_quaternions = False
    if source.suffix.lower() == ".csv":
        with source.open("r", newline="") as handle:
            reader = csv.DictReader(handle)
            fields = reader.fieldnames or []
            if all(name in fields for name in ("tx", "ty", "tz")):
                has_quaternions = all(name in fields for name in ("qx", "qy", "qz", "qw"))
                for row in reader:
                    valid = row.get("valid")
                    if valid not in (None, "", "1", "1.0", "true", "True"):
                        try:
                            if float(valid) == 0.0:
                                continue
                        except ValueError:
                            pass
                    try:
                        positions.append([float(row["tx"]), float(row["ty"]), float(row["tz"])])
                        if has_quaternions:
                            quaternions.append([float(row["qx"]), float(row["qy"]),
                                                float(row["qz"]), float(row["qw"])])
                    except (TypeError, ValueError):
                        positions.pop()
                        if has_quaternions and quaternions:
                            quaternions.pop()
                        continue
            else:
                handle.seek(0)
                for line in handle:
                    line = line.strip()
                    if not line or line.startswith("#"):
                        continue
                    try:
                        values = [float(part) for part in line.replace(",", " ").split()]
                    except ValueError:
                        continue
                    if len(values) >= 8:
                        positions.append(values[1:4])
                        quaternions.append(values[4:8])
                        has_quaternions = True
                    elif len(values) >= 3:
                        positions.append(values[:3])
    else:
        try:
            data = np.loadtxt(source, comments="#", ndmin=2)
        except ValueError as exc:
            raise ValueError(f"Unsupported trajectory format: {source}") from exc
        if data.size == 0:
            return {"positions": np.empty((0, 3), dtype=np.float64), "quaternions": None}
        if data.shape[1] >= 8:
            result = np.asarray(data[:, 1:4], dtype=np.float64)
            quats = np.asarray(data[:, 4:8], dtype=np.float64)
            finite = np.isfinite(result).all(axis=1) & np.isfinite(quats).all(axis=1)
            return {"positions": result[finite], "quaternions": quats[finite]}
        if data.shape[1] == 3:
            positions = data[:, :3]
        elif data.shape[1] == 4:
            positions = data[:, 1:4]
        else:
            raise ValueError(f"Unsupported trajectory format: {source}")
    result = np.asarray(positions, dtype=np.float64)
    if result.ndim != 2 or result.shape[1] != 3:
        result = result.reshape(-1, 3)
    finite = np.isfinite(result).all(axis=1)
    if quaternions:
        quats = np.asarray(quaternions, dtype=np.float64)
        if quats.ndim != 2 or quats.shape[1] != 4 or len(quats) != len(result):
            quats = None
        else:
            valid_quats = np.isfinite(quats).all(axis=1)
            finite = finite & valid_quats
    else:
        quats = None
    return {"positions": result[finite],
            "quaternions": quats[finite] if quats is not None else None}


def load_trajectory(path):
    """Load TUM/CSV trajectory positions as an Nx3 array."""
    return load_trajectory_data(path)["positions"]


GOOD_RGB = "rgb(46, 204, 113)"
BAD_RGB = "rgb(231, 76, 60)"
GOOD_HEX = "#2ecc71"
BAD_HEX = "#e74c3c"
THRESHOLD_COLORSCALE = [[0.0, GOOD_RGB], [1.0, BAD_RGB]]

_CJK_FONT_CONFIGURED = False


def _configure_cjk_font(matplotlib):
    """Select an installed CJK font so Chinese labels render without missing glyphs."""
    global _CJK_FONT_CONFIGURED
    if _CJK_FONT_CONFIGURED:
        return
    from matplotlib import font_manager
    candidates = [
        ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", "Noto Sans CJK JP"),
        ("/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc", "Noto Sans CJK JP"),
        ("/usr/share/fonts/truetype/wqy/wqy-microhei.ttc", "WenQuanYi Micro Hei"),
        ("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc", "WenQuanYi Zen Hei"),
        ("/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf", "Droid Sans Fallback"),
    ]
    for path, family in candidates:
        if not Path(path).exists():
            continue
        try:
            font_manager.fontManager.addfont(path)
        except Exception:
            pass
        current = list(matplotlib.rcParams.get("font.sans-serif", []))
        families = [family] + [item for item in current if item != family]
        matplotlib.rcParams["font.family"] = "sans-serif"
        matplotlib.rcParams["font.sans-serif"] = families
        matplotlib.rcParams["axes.unicode_minus"] = False
        _CJK_FONT_CONFIGURED = True
        return


def aggregate_voxels(points, values, valid, voxel_size):
    keys = np.floor(points / voxel_size).astype(np.int64)
    unique, inverse = np.unique(keys, axis=0, return_inverse=True)
    count_all = np.bincount(inverse, minlength=len(unique))
    count_valid = np.bincount(inverse, weights=valid.astype(np.int64), minlength=len(unique))
    sum_valid = np.bincount(inverse, weights=np.where(valid, values, 0.0), minlength=len(unique))
    keep = count_valid > 0
    centers = (unique[keep].astype(np.float64) + 0.5) * voxel_size
    return {"centers": centers, "mean_mme": sum_valid[keep] / count_valid[keep],
            "point_count": count_all[keep], "valid_count": count_valid[keep]}


def project_xy(points, values, valid, voxel_size):
    keys = np.floor(points[:, :2] / voxel_size).astype(np.int64)
    unique, inverse = np.unique(keys, axis=0, return_inverse=True)
    count_all = np.bincount(inverse, minlength=len(unique))
    count_valid = np.bincount(inverse, weights=valid.astype(np.int64), minlength=len(unique))
    sum_valid = np.bincount(inverse, weights=np.where(valid, values, 0.0), minlength=len(unique))
    ix, iy = unique[:, 0], unique[:, 1]
    ix_min, ix_max, iy_min, iy_max = int(ix.min()), int(ix.max()), int(iy.min()), int(iy.max())
    shape = (iy_max - iy_min + 1, ix_max - ix_min + 1)
    z = np.full(shape, np.nan, dtype=np.float64)
    counts = np.zeros(shape, dtype=np.int64)
    keep = count_valid > 0
    rows, cols = iy[keep] - iy_min, ix[keep] - ix_min
    z[rows, cols] = sum_valid[keep] / count_valid[keep]
    counts[rows, cols] = count_all[keep]
    return (np.arange(ix_min, ix_max + 1) + 0.5) * voxel_size, \
           (np.arange(iy_min, iy_max + 1) + 0.5) * voxel_size, z, counts, int(keep.sum())


def _cube_mesh(centers, values, voxel_size):
    offsets = np.array([[dx, dy, dz] for dx in (-0.5, 0.5)
                        for dy in (-0.5, 0.5) for dz in (-0.5, 0.5)]) * voxel_size
    vertices = (centers[:, None, :] + offsets[None, :, :]).reshape(-1, 3)
    faces = np.array([[0, 2, 1], [1, 2, 3], [4, 5, 6], [5, 7, 6],
                      [0, 1, 4], [1, 5, 4], [1, 3, 5], [3, 7, 5],
                      [2, 6, 3], [3, 6, 7], [0, 4, 2], [2, 4, 6]], dtype=np.int64)
    faces = (faces[None] + (np.arange(len(centers)) * 8)[:, None, None]).reshape(-1, 3)
    return vertices, faces, np.repeat(values, 8)


def _mme_stats(values, valid):
    selected = values[valid]
    return {
        "valid_points": int(valid.sum()),
        "valid_percent": float(valid.mean() * 100.0),
        "mean": float(selected.mean()),
        "median": float(np.median(selected)),
        "p05": float(np.percentile(selected, 5)),
        "p95": float(np.percentile(selected, 95)),
    }


def evaluate_input(points, label, source, args):
    values, valid = evaluation.compute_point_mme(
        points, mode=args.mode, k=args.k, radius=args.radius,
        min_neighbors=args.min_neighbors)
    if not valid.any():
        raise ValueError(f"{label}: no valid MME points; increase neighbors/radius")
    local = evaluation.compute_local_metrics(points, k_values=(), mme_radii=())
    voxel_keys = np.floor(points / args.voxel_size).astype(np.int64)
    unique_voxels, counts = np.unique(voxel_keys, axis=0, return_counts=True)
    voxels = aggregate_voxels(points, values, valid, args.voxel_size)
    stats = {
        "label": label,
        "input": Path(source).name,
        "point_count": int(len(points)),
        "bounds_min": [float(v) for v in points.min(axis=0)],
        "bounds_max": [float(v) for v in points.max(axis=0)],
        "self_nearest_neighbor_median": local["self_nearest_neighbor"]["median"],
        "self_nearest_neighbor_mean": local["self_nearest_neighbor"]["mean"],
        "sor_outlier_percent": local["sor_outlier"]["outlier_ratio_percent"],
        "occupied_voxels": int(len(unique_voxels)),
        "points_per_voxel_mean": float(counts.mean()),
        "mme": _mme_stats(values, valid),
    }
    if args.mme_threshold is not None:
        selected = values[valid]
        better = selected <= float(args.mme_threshold)
        stats["mme_threshold"] = {
            "threshold": float(args.mme_threshold),
            "better_points": int(better.sum()),
            "worse_points": int((~better).sum()),
            "better_percent": float(better.mean() * 100.0),
            "worse_percent": float((~better).mean() * 100.0),
        }
    data = {"points": points, "values": values, "valid": valid, "stats": stats,
            "voxel_centers": voxels["centers"], "voxel_mean_mme": voxels["mean_mme"],
            "xy": project_xy(points, values, valid, args.voxel_size)}
    if args.view == "surface":
        mesh = surface_tool.reconstruct_surface(
            points, values, valid, spacing=args.surface_spacing,
            target_faces=args.surface_faces)
        data["surface"] = mesh
        stats["surface_vertices"] = int(len(mesh["vertices"]))
        stats["surface_faces"] = int(len(mesh["faces"]))
    return data


def _summary_html(entries, args, vmin, vmax):
    if len(entries) == 1:
        s = entries[0]["stats"]
        text = (f"<li><b>{html.escape(s['label'])}</b>：{s['point_count']} 点，"
                f"MME 均值 {s['mme']['mean']:.2f}，最近邻中位数 "
                f"{s['self_nearest_neighbor_median']:.3f}m，"
                f"SOR 离群点 {s['sor_outlier_percent']:.2f}%。</li>")
        if args.mme_threshold is not None:
            text += (f"<li><b>阈值 MME≤{args.mme_threshold:.2f}</b>："
                     f"优于阈值 {s['mme_threshold']['better_percent']:.1f}% / "
                     f"差于阈值 {s['mme_threshold']['worse_percent']:.1f}%；"
                     "绿色=优，红色=差。</li>")
        else:
            text += (f"<li>颜色越偏蓝紫局部越紧凑一致，越偏黄局部越离散；共同色标 "
                     f"[{vmin:.2f}, {vmax:.2f}]，体素 {args.voxel_size:g}m。</li>")
        return text
    best_mme = min(entries, key=lambda e: e["stats"]["mme"]["mean"])
    best_nn = min(entries, key=lambda e: e["stats"]["self_nearest_neighbor_median"])
    best_sor = min(entries, key=lambda e: e["stats"]["sor_outlier_percent"])
    threshold_bullet = ""
    if args.mme_threshold is not None:
        per_map = " / ".join(
            f"{html.escape(e['stats']['label'])} 优 {e['stats']['mme_threshold']['better_percent']:.1f}% "
            f"差 {e['stats']['mme_threshold']['worse_percent']:.1f}%" for e in entries)
        threshold_bullet = (f"<li><b>阈值 MME≤{args.mme_threshold:.2f}（越低越好）</b>："
                            f"{per_map}；绿色=优于阈值，红色=差于阈值。</li>")
    mme_text = " / ".join(f"{html.escape(e['stats']['label'])} {e['stats']['mme']['mean']:.2f}"
                          for e in entries)
    nn_text = " / ".join(f"{html.escape(e['stats']['label'])} "
                         f"{e['stats']['self_nearest_neighbor_median']:.3f}m" for e in entries)
    sor_text = " / ".join(f"{html.escape(e['stats']['label'])} "
                          f"{e['stats']['sor_outlier_percent']:.2f}%" for e in entries)
    read_note = (f"<li><b>读图</b>：共同色标 [{vmin:.2f}, {vmax:.2f}]"
                 + ("，3D 点云颜色为逐点 MME" if args.view in ("points", "both") else
                    "，3D 曲面由邻近点云重建连接并插值 MME" if args.view == "surface" else
                    f"，体素 {args.voxel_size:g}m"))
    if args.mme_threshold is not None:
        read_note += f"；已启用阈值 {args.mme_threshold:.2f}（绿=优，红=差）。"
    else:
        read_note += "；蓝紫 = 局部质量好，黄色 = 局部离散/混乱。"
    read_note += " MME 受点密度影响，需结合轨迹和一致性综合判断。</li>"
    return (f"<li><b>局部一致性</b>（MME 越低越好）：{mme_text}，"
            f"<b>{html.escape(best_mme['stats']['label'])} 更优</b>。</li>"
            f"<li><b>采样密度</b>（最近邻中位数越小越密）：{nn_text}，"
            f"<b>{html.escape(best_nn['stats']['label'])} 更密</b>。</li>"
            f"<li><b>离群点</b>（SOR 越低越干净）：{sor_text}，"
            f"{html.escape(best_sor['stats']['label'])} 略干净。</li>"
            + threshold_bullet + read_note)


def _metric_table(entries, args):
    labels = [html.escape(item["stats"]["label"]) for item in entries]
    rows = [
        ("点数 Points", [str(e["stats"]["point_count"]) for e in entries]),
        ("占用体素 @{:g}m".format(args.voxel_size),
         [str(e["stats"]["occupied_voxels"]) for e in entries]),
        ("最近邻中位数 (m)", [f"{e['stats']['self_nearest_neighbor_median']:.4f}" for e in entries]),
        ("最近邻均值 (m)", [f"{e['stats']['self_nearest_neighbor_mean']:.4f}" for e in entries]),
        ("SOR 离群点 (%)", [f"{e['stats']['sor_outlier_percent']:.2f}" for e in entries]),
        ("MME 均值 ↓", [f"{e['stats']['mme']['mean']:.3f}" for e in entries]),
        ("MME 中位数 ↓", [f"{e['stats']['mme']['median']:.3f}" for e in entries]),
    ]
    if args.mme_threshold is not None:
        rows += [
            (f"优于阈值 MME≤{args.mme_threshold:.2f} (%)",
             [f"{e['stats']['mme_threshold']['better_percent']:.1f}%" for e in entries]),
            (f"差于阈值 MME>{args.mme_threshold:.2f} (%)",
             [f"{e['stats']['mme_threshold']['worse_percent']:.1f}%" for e in entries]),
        ]
    head = "<tr><th>核心指标</th>" + "".join(f"<th>{label}</th>" for label in labels) + "</tr>"
    body = "".join("<tr><td>{}</td>{}</tr>".format(
        html.escape(name), "".join(f"<td>{value}</td>" for value in values))
        for name, values in rows)
    return "<table>" + head + body + "</table>"


def _pairwise_table(entries, args):
    if len(entries) < 2:
        return ""
    rows = []
    for i in range(len(entries)):
        for j in range(i + 1, len(entries)):
            a, b = entries[i], entries[j]
            pair = evaluation.compute_pair_metrics(
                a["points"], b["points"], voxel_sizes=(args.voxel_size,))
            ab = pair["directional"]["reference_to_candidate"]
            ba = pair["directional"]["candidate_to_reference"]
            vox = pair["voxel_overlap"][str(args.voxel_size)]
            rows.append(
                f"<tr><td>{html.escape(a['stats']['label'])} ↔ {html.escape(b['stats']['label'])}</td>"
                f"<td>{pair['chamfer_symmetric']:.3f}</td>"
                f"<td>{pair['average_hausdorff']:.3f}</td>"
                f"<td>{ab['mean']:.3f} / {ba['mean']:.3f}</td>"
                f"<td>{vox['f1_percent']:.1f}%</td>"
                f"<td>{vox['precision_percent']:.1f}% / {vox['recall_percent']:.1f}%</td></tr>")
    return ("<table><tr><th>Pair</th><th>Chamfer (m)</th><th>AHD (m)</th>"
            "<th>NN mean A→B / B→A (m)</th>"
            f"<th>体素 F1 @{args.voxel_size:g}m</th>"
            f"<th>Precision / Recall @{args.voxel_size:g}m</th></tr>"
            + "".join(rows) + "</table>")


def _explanation_table():
    rows = [
        ("MME (Mean Map Entropy)",
         "局部邻域高斯微分熵 0.5·ln((2πe)³·detΣ)。越低表示局部点越紧凑、结构越一致；"
         "越高表示局部越离散/噪声/重影。图中为体素内有效点 MME 均值。"),
        ("Self nearest neighbor", "同图点到最近邻的距离，越小采样越密；不等于绝对精度。"),
        ("SOR outliers", "k=10 近邻平均距离超过全局均值+3σ 的点比例，越低越干净。"),
        ("Shared color scale", "所有地图共用同一 MME 色标范围，蓝紫=低/好，黄色=高/差，空白=无有效点。"),
        ("MME threshold", "指定 --mme-threshold 后，MME ≤ 阈值的点/区域显示为绿色（质量优），> 阈值显示为红色（质量差）。"),
        ("Pairwise consistency",
         "已 SE(3) 对齐后的双向最近邻距离、对称 Chamfer、AHD；体素 Precision 为候选体素被参考覆盖的比例。"),
    ]
    return ("<table><tr><th>指标 / Metric</th><th>说明 / Definition</th></tr>" +
            "".join(f"<tr><td>{html.escape(a)}</td><td>{html.escape(b)}</td></tr>"
                    for a, b in rows) + "</table>")


def render_html_dashboard(path, entries, args, vmin, vmax):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    matplotlib, _, _ = viz._matplotlib()
    colorscale = viz._plotly_colorscale(matplotlib, args.colormap)
    count = len(entries)
    if args.view == "xy":
        rows, specs = 1, [[{"type": "xy"} for _ in range(count)]]
        titles = [e["stats"]["label"] for e in entries]
    elif args.view in ("3d", "surface", "points"):
        rows, specs = 1, [[{"type": "scene"} for _ in range(count)]]
        titles = [e["stats"]["label"] for e in entries]
    else:
        rows = 2
        specs = [[{"type": "scene"} for _ in range(count)],
                 [{"type": "xy"} for _ in range(count)]]
        titles = ([e["stats"]["label"] for e in entries] +
                  [f"{e['stats']['label']} XY" for e in entries])
    figure = make_subplots(rows=rows, cols=count, specs=specs, subplot_titles=titles,
                           row_heights=[0.56, 0.44] if rows == 2 else None,
                           vertical_spacing=0.08, horizontal_spacing=0.04)
    is_points = args.view in ("points", "both")
    for index, item in enumerate(entries, start=1):
        threshold = args.mme_threshold
        show_trace_scale = bool(threshold is None and args.view == "points" and index == count)
        if args.view == "surface":
            mesh = item["surface"]
            mesh_vertices, mesh_faces = mesh["vertices"], mesh["faces"]
            intensity = mesh["vertex_mme"]
            trace_opts = {"coloraxis": "coloraxis"}
            if threshold is not None:
                intensity = np.where(intensity <= threshold, 0.0, 1.0)
                trace_opts = {"colorscale": THRESHOLD_COLORSCALE, "cmin": 0, "cmax": 1,
                              "showscale": bool(index == count),
                              "colorbar": {"tickvals": [0, 1],
                                           "ticktext": [f"≤{threshold:.1f} 优", f">{threshold:.1f} 差"],
                                           "len": 0.6, "thickness": 14, "x": 1.0}}
            figure.add_trace(go.Mesh3d(
                x=mesh_vertices[:, 0], y=mesh_vertices[:, 1], z=mesh_vertices[:, 2],
                i=mesh_faces[:, 0], j=mesh_faces[:, 1], k=mesh_faces[:, 2],
                intensity=intensity, opacity=0.98, flatshading=False,
                showlegend=False, name=item["stats"]["label"],
                lighting={"ambient": 0.65, "diffuse": 0.75, "specular": 0.1, "roughness": 0.5},
                **trace_opts,
            ), row=1, col=index)
        elif args.view == "3d":
            vertices, faces, intensity = _cube_mesh(
                item["voxel_centers"], item["voxel_mean_mme"], args.voxel_size)
            trace_opts = {"coloraxis": "coloraxis"}
            if threshold is not None:
                intensity = np.where(intensity <= threshold, 0.0, 1.0)
                trace_opts = {"colorscale": THRESHOLD_COLORSCALE, "cmin": 0, "cmax": 1,
                              "showscale": bool(index == count),
                              "colorbar": {"tickvals": [0, 1],
                                           "ticktext": [f"≤{threshold:.1f} 优", f">{threshold:.1f} 差"],
                                           "len": 0.6, "thickness": 14, "x": 1.0}}
            figure.add_trace(go.Mesh3d(
                x=vertices[:, 0], y=vertices[:, 1], z=vertices[:, 2],
                i=faces[:, 0], j=faces[:, 1], k=faces[:, 2],
                intensity=intensity, opacity=0.75, flatshading=True,
                showlegend=False, name=item["stats"]["label"],
                **trace_opts,
            ), row=1, col=index)
        elif is_points:
            points, values, valid = item["points"], item["values"], item["valid"]
            if threshold is not None:
                good = valid & (values <= threshold)
                bad = valid & (values > threshold)
                for mask, color in ((bad, BAD_RGB), (good, GOOD_RGB)):
                    if mask.any():
                        selected = points[mask]
                        figure.add_trace(go.Scatter3d(
                            x=selected[:, 0], y=selected[:, 1], z=selected[:, 2],
                            mode="markers",
                            marker={"size": max(args.point_size, 1.0),
                                    "color": color, "opacity": 0.88},
                            showlegend=False, customdata=values[mask],
                            hovertemplate=f"{html.escape(item['stats']['label'])}<br>"
                                          "MME=%{customdata:.3f}<extra></extra>",
                        ), row=1, col=index)
                if (~valid).any():
                    invalid = points[~valid]
                    figure.add_trace(go.Scatter3d(
                        x=invalid[:, 0], y=invalid[:, 1], z=invalid[:, 2],
                        mode="markers",
                        marker={"size": max(args.point_size, 1.0),
                                "color": "rgb(160,160,160)", "opacity": 0.45},
                        showlegend=False, hoverinfo="skip",
                    ), row=1, col=index)
            else:
                selected = points[valid]
                marker = {"size": max(args.point_size, 1.0), "opacity": 0.85,
                          "color": values[valid], "colorscale": colorscale,
                          "cmin": vmin, "cmax": vmax, "showscale": show_trace_scale}
                if show_trace_scale:
                    marker["colorbar"] = {"title": "Per-point MME<br>(lower = better)",
                                          "len": 0.65, "thickness": 14}
                figure.add_trace(go.Scatter3d(
                    x=selected[:, 0], y=selected[:, 1], z=selected[:, 2],
                    mode="markers", marker=marker, showlegend=False,
                    customdata=values[valid],
                    hovertemplate=f"{html.escape(item['stats']['label'])}<br>"
                                  "MME=%{customdata:.3f}<extra></extra>",
                ), row=1, col=index)
                if (~valid).any():
                    invalid = points[~valid]
                    figure.add_trace(go.Scatter3d(
                        x=invalid[:, 0], y=invalid[:, 1], z=invalid[:, 2],
                        mode="markers",
                        marker={"size": max(args.point_size, 1.0),
                                "color": "rgb(160,160,160)", "opacity": 0.45},
                        showlegend=False, hoverinfo="skip",
                    ), row=1, col=index)
        if args.view in ("xy", "both"):
            xy_row = 2 if args.view == "both" else 1
            x_centers, y_centers, z_grid, count_grid, _ = item["xy"]
            if threshold is not None:
                binary = np.where(np.isfinite(z_grid), (z_grid > threshold).astype(float), np.nan)
                figure.add_trace(go.Heatmap(
                    x=x_centers, y=y_centers, z=binary, customdata=z_grid,
                    colorscale=THRESHOLD_COLORSCALE, zmin=0, zmax=1,
                    xgap=1, ygap=1, zsmooth=False,
                    showscale=bool(index == count),
                    colorbar={"tickvals": [0, 1],
                              "ticktext": [f"≤{threshold:.1f} 优", f">{threshold:.1f} 差"],
                              "len": 0.6, "thickness": 14, "y": 0.5, "x": 1.0},
                    hovertemplate=("x=%{x:.2f} y=%{y:.2f}<br>"
                                   "mean MME=%{customdata:.3f}<extra></extra>"),
                ), row=xy_row, col=index)
            else:
                figure.add_trace(go.Heatmap(
                    x=x_centers, y=y_centers, z=z_grid, customdata=count_grid,
                    coloraxis="coloraxis", xgap=1, ygap=1, zsmooth=False,
                    colorbar={"title": "XY mean MME<br>(lower = better)",
                              "len": 0.55, "thickness": 14, "y": 0.5, "x": 1.0},
                    hovertemplate=("x=%{x:.2f} y=%{y:.2f}<br>"
                                   "mean MME=%{z:.3f}<br>points=%{customdata}<extra></extra>"),
                ), row=xy_row, col=index)
            figure.update_xaxes(title_text="X (m)", showgrid=False, color="#dddddd",
                                row=xy_row, col=index)
            figure.update_yaxes(title_text="Y (m)", showgrid=False, color="#dddddd",
                                scaleanchor=f"x{index}" if index > 1 else "x",
                                scaleratio=1, row=xy_row, col=index)
    if args.view in ("3d", "surface", "points", "both"):
        figure.update_scenes(
            xaxis_title="X (m)", yaxis_title="Y (m)", zaxis_title="Z (m)",
            aspectmode="data",
            xaxis={"backgroundcolor": "rgb(25,25,25)", "gridcolor": "rgb(70,70,70)"},
            yaxis={"backgroundcolor": "rgb(25,25,25)", "gridcolor": "rgb(70,70,70)"},
            zaxis={"backgroundcolor": "rgb(25,25,25)", "gridcolor": "rgb(70,70,70)"},
            camera={"eye": {"x": 1.5, "y": -1.6, "z": 1.1}},
        )
    figure.update_annotations(font_size=14, font_color="#ffffff")
    layout = {
        "template": "plotly_dark", "paper_bgcolor": "rgb(15,15,15)",
        "plot_bgcolor": "rgb(15,15,15)",
        "height": 780 if rows == 1 else 980,
        "margin": {"l": 5, "r": 75, "t": 40, "b": 15},
        "font": {"color": "#dddddd"},
    }
    if args.mme_threshold is None and args.view != "points":
        layout["coloraxis"] = {
            "colorscale": colorscale, "cmin": vmin, "cmax": vmax,
            "colorbar": {"title": "MME<br>(lower = better)", "len": 0.6,
                         "thickness": 14, "y": 0.5, "x": 1.0},
        }
    figure.update_layout(**layout)
    plotly_html = figure.to_html(
        full_html=False, include_plotlyjs=args.plotly_js,
        config={"displaylogo": False, "responsive": True})
    pairwise = _pairwise_table(entries, args)
    pairwise_details = (f"<details><summary>地图间一致性 / Pairwise consistency</summary>"
                        f"{pairwise}</details>" if pairwise else "")
    document = f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>MME Map Quality Comparison</title>
<style>
body {{ background:#111; color:#e6e6e6; font-family:system-ui,-apple-system,sans-serif;
        margin:14px 18px; line-height:1.4; }}
h1 {{ color:#fff; font-size:20px; margin:0 0 4px; }}
.sub {{ color:#aaa; font-size:12px; margin-bottom:8px; }}
.layout {{ display:flex; gap:14px; align-items:flex-start; flex-wrap:wrap; }}
.plot {{ flex:1 1 960px; min-width:0; }}
.panel {{ flex:0 0 310px; max-width:100%; }}
.box {{ background:#1b2430; border:1px solid #35506b; border-radius:6px;
        padding:8px 12px; margin:8px 0 10px; font-size:13px; }}
.box ul {{ margin:3px 0; padding-left:18px; }}
table {{ border-collapse:collapse; margin:8px 0 10px; width:100%; font-size:12px; }}
th, td {{ border:1px solid #444; padding:4px 6px; text-align:left; }}
th {{ background:#222; color:#fff; }} tr:nth-child(even) {{ background:#171717; }}
details {{ margin:8px 0; font-size:12px; }} summary {{ cursor:pointer; color:#9fd7ff; }}
</style></head><body>
<h1>MME 点云地图质量对比</h1>
<div class="sub">模式: {args.mode}{f", k={args.k}" if args.mode == "knn" else f", radius={args.radius:g}m"} ·
视图: {args.view} · {("阈值: " + f"{args.mme_threshold:.2f}（绿=优 ≤ 阈值，红=差 > 阈值）") if args.mme_threshold is not None else f"共同色标: [{vmin:.2f}, {vmax:.2f}]"}</div>
<div class="layout">
<div class="plot">{plotly_html}</div>
<aside class="panel">
<div class="box"><b>核心结论</b><ul>{_summary_html(entries, args, vmin, vmax)}</ul></div>
{_metric_table(entries, args)}
{pairwise_details}
<details><summary>指标定义 / Metric definitions</summary>{_explanation_table()}</details>
</aside>
</div>
</body></html>"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(document, encoding="utf-8")


def _draw_panels(fig, grid, entries, args, vmin, vmax, cmap, norm):
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from matplotlib.colors import BoundaryNorm, ListedColormap
    threshold = args.mme_threshold
    binary_cmap = ListedColormap([GOOD_HEX, BAD_HEX])
    binary_norm = BoundaryNorm([-0.5, 0.5, 1.5], binary_cmap.N)
    all_parts = [item["points"] for item in entries]
    all_parts += [item["surface"]["vertices"] for item in entries if "surface" in item]
    all_points = np.vstack(all_parts)
    bmin, bmax = all_points.min(axis=0), all_points.max(axis=0)
    center = (bmin + bmax) * 0.5
    half = max(float((bmax - bmin).max()) * 0.52, 0.5)
    margin = np.maximum((bmax - bmin) * 0.03, 0.2)
    lo, hi = bmin - margin, bmax + margin
    box = np.maximum(hi - lo, 0.5)
    for index, item in enumerate(entries):
        s = item["stats"]
        if args.view == "surface":
            ax3d = fig.add_subplot(grid[0, index], projection="3d")
            mesh = item["surface"]
            vertices, faces = mesh["vertices"], mesh["faces"]
            face_mme = mesh["vertex_mme"][faces].mean(axis=1)
            if threshold is None:
                face_colors = cmap(norm(face_mme))
            else:
                face_colors = [GOOD_HEX if value <= threshold else BAD_HEX for value in face_mme]
            collection = Poly3DCollection(
                vertices[faces], facecolors=face_colors,
                edgecolors="none", alpha=0.95)
            ax3d.add_collection3d(collection)
            ax3d.set_xlim(lo[0], hi[0]); ax3d.set_ylim(lo[1], hi[1])
            ax3d.set_zlim(lo[2], hi[2]); ax3d.set_box_aspect(tuple(box), zoom=1.05)
            ax3d.set_xlabel("X (m)"); ax3d.set_ylabel("Y (m)"); ax3d.set_zlabel("Z (m)")
            ax3d.view_init(elev=args.elev, azim=args.azim)
            ax3d.set_title(f"{s['label']} 3D surface MME\n"
                           f"MME mean={s['mme']['mean']:.2f}")
        elif args.view == "3d":
            ax3d = fig.add_subplot(grid[0, index], projection="3d")
            pts, vals = item["voxel_centers"], item["voxel_mean_mme"]
            size = max(4.0, min(28.0, 7000.0 / max(len(pts), 1)))
            if threshold is None:
                ax3d.scatter(pts[:, 0], pts[:, 1], pts[:, 2], c=vals, cmap=cmap, norm=norm,
                             s=size, marker="s", linewidths=1, edgecolors="none",
                             depthshade=False, alpha=0.8)
            else:
                good = vals <= threshold
                ax3d.scatter(pts[good, 0], pts[good, 1], pts[good, 2], c=GOOD_HEX,
                             s=size, marker="s", linewidths=0, depthshade=False, alpha=0.85)
                ax3d.scatter(pts[~good, 0], pts[~good, 1], pts[~good, 2], c=BAD_HEX,
                             s=size, marker="s", linewidths=0, depthshade=False, alpha=0.85)
            ax3d.set_xlim(lo[0], hi[0]); ax3d.set_ylim(lo[1], hi[1])
            ax3d.set_zlim(lo[2], hi[2]); ax3d.set_box_aspect(tuple(box), zoom=1.05)
            ax3d.set_xlabel("X (m)"); ax3d.set_ylabel("Y (m)"); ax3d.set_zlabel("Z (m)")
            ax3d.view_init(elev=args.elev, azim=args.azim)
            ax3d.set_title(f"{s['label']}\nMME mean={s['mme']['mean']:.2f}")
        elif args.view in ("points", "both"):
            ax3d = fig.add_subplot(grid[0, index], projection="3d")
            points, values, valid = item["points"], item["values"], item["valid"]
            if threshold is None:
                ax3d.scatter(points[valid, 0], points[valid, 1], points[valid, 2],
                             c=values[valid], cmap=cmap, norm=norm,
                             s=args.point_size, marker="o", linewidths=0,
                             depthshade=False, alpha=0.85)
            else:
                good = valid & (values <= threshold)
                bad = valid & (values > threshold)
                ax3d.scatter(points[bad, 0], points[bad, 1], points[bad, 2],
                             c=BAD_HEX, s=args.point_size, marker="o",
                             linewidths=0, depthshade=False, alpha=0.88)
                ax3d.scatter(points[good, 0], points[good, 1], points[good, 2],
                             c=GOOD_HEX, s=args.point_size, marker="o",
                             linewidths=0, depthshade=False, alpha=0.88)
            if (~valid).any():
                ax3d.scatter(points[~valid, 0], points[~valid, 1], points[~valid, 2],
                             c="#a0a0a0", s=args.point_size, linewidths=0,
                             depthshade=False, alpha=0.4)
            ax3d.set_xlim(lo[0], hi[0]); ax3d.set_ylim(lo[1], hi[1])
            ax3d.set_zlim(lo[2], hi[2]); ax3d.set_box_aspect(tuple(box), zoom=1.05)
            ax3d.set_xlabel("X (m)"); ax3d.set_ylabel("Y (m)"); ax3d.set_zlabel("Z (m)")
            ax3d.view_init(elev=args.elev, azim=args.azim)
            ax3d.set_title(f"{s['label']} 3D point cloud\nMME mean={s['mme']['mean']:.2f}")
        if args.view in ("xy", "both"):
            row = 1 if args.view == "both" else 0
            axis = fig.add_subplot(grid[row, index])
            x_centers, y_centers, z_grid, _, _ = item["xy"]
            if threshold is None:
                axis.pcolormesh(x_centers, y_centers, np.ma.masked_invalid(z_grid),
                                cmap=cmap, norm=norm, shading="auto")
            else:
                binary = np.where(np.isfinite(z_grid), (z_grid > threshold).astype(float), np.nan)
                axis.pcolormesh(x_centers, y_centers, np.ma.masked_invalid(binary),
                                cmap=binary_cmap, norm=binary_norm, shading="auto")
            axis.set_aspect("equal", adjustable="box")
            axis.set_xlim(center[0] - half, center[0] + half)
            axis.set_ylim(center[1] - half, center[1] + half)
            axis.set_xlabel("X (m)"); axis.set_ylabel("Y (m)")
            axis.set_title(f"{s['label']}  XY MME\nMME={s['mme']['mean']:.2f}")


def _build_figure(entries, args, vmin, vmax):
    matplotlib, plt, colors = viz._matplotlib()
    _configure_cjk_font(matplotlib)
    cmap = viz._get_cmap(matplotlib, args.colormap)
    norm = colors.Normalize(vmin=vmin, vmax=vmax, clip=True)
    count = len(entries)
    both = args.view == "both"
    height = 10.5 if both else 8.0
    fig = plt.figure(figsize=(9.2 * count + 3.2, height))
    grid = fig.add_gridspec(2 if both else 1, count + 2,
                            width_ratios=[1.0] * count + [0.32, 0.05],
                            height_ratios=[1.05, 1.0] if both else None,
                            hspace=0.26, wspace=0.38)
    fig.subplots_adjust(left=0.015, right=0.985, top=0.895, bottom=0.03)
    _draw_panels(fig, grid, entries, args, vmin, vmax, cmap, norm)
    from matplotlib.colors import BoundaryNorm, ListedColormap
    if args.mme_threshold is None:
        scalar = matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap)
        scalar.set_array([])
        if args.view in ("points", "both"):
            label = "Per-point MME (lower = better)"
            detail = "3D point cloud" + (f" + XY @{args.voxel_size:g}m" if both else "")
        elif args.view == "surface":
            label = "Surface vertex MME (lower = better)"
            detail = f"surface spacing {args.surface_spacing:g}m"
        elif args.view == "3d":
            label = f"Voxel mean MME @{args.voxel_size:g}m (lower = better)"
            detail = f"voxel {args.voxel_size:g}m"
        else:
            label = f"XY cell mean MME @{args.voxel_size:g}m (lower = better)"
            detail = f"voxel {args.voxel_size:g}m"
        cax = fig.add_subplot(grid[:, count + 1])
        fig.colorbar(scalar, cax=cax, label=label)
    else:
        binary_cmap = ListedColormap([GOOD_HEX, BAD_HEX])
        binary_norm = BoundaryNorm([-0.5, 0.5, 1.5], binary_cmap.N)
        scalar = matplotlib.cm.ScalarMappable(norm=binary_norm, cmap=binary_cmap)
        scalar.set_array([])
        cax = fig.add_subplot(grid[:, count + 1])
        cbar = fig.colorbar(scalar, cax=cax, ticks=[0, 1])
        cbar.ax.set_yticklabels([f"<= {args.mme_threshold:.2f}\ngood", f"> {args.mme_threshold:.2f}\nbad"])
        cbar.set_label("MME threshold")
        detail = f"threshold {args.mme_threshold:.2f}: green ≤ (good), red > (bad)"
    side = fig.add_subplot(grid[:, count])
    side.axis("off")
    lines = ["核心指标"]
    for item in entries:
        s = item["stats"]
        lines += [f"{s['label']}", f"  点数: {s['point_count']}",
                  f"  MME均值: {s['mme']['mean']:.2f} (越低越一致)",
                  f"  最近邻中位数: {s['self_nearest_neighbor_median']:.3f} m (越小越密)",
                  f"  SOR离群点: {s['sor_outlier_percent']:.2f}% (越低越干净)",
                  f"  占用体素: {s['occupied_voxels']} (越多覆盖越广)"]
        if args.mme_threshold is not None:
            lines += [f"  优于阈值 ≤{args.mme_threshold:.2f}: "
                      f"{s['mme_threshold']['better_percent']:.1f}%",
                      f"  差于阈值 >{args.mme_threshold:.2f}: "
                      f"{s['mme_threshold']['worse_percent']:.1f}%"]
        lines.append("")
    if args.mme_threshold is None:
        lines += ["蓝紫=局部质量好", "黄色=局部离散"]
    else:
        lines += ["绿色=优(≤阈值)", "红色=差(>阈值)"]
    side.text(0.0, 1.0, "\n".join(lines), va="top", ha="left",
              fontsize=9.5, transform=side.transAxes)
    fig.suptitle(f"MME 对比 — 共同色标 [{vmin:.2f}, {vmax:.2f}], {detail}",
                 fontsize=13, y=0.985)
    return fig, plt


def render_compare_png(path, entries, args, vmin, vmax, show=False):
    fig, plt = _build_figure(entries, args, vmin, vmax)
    if path is not None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=args.dpi, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)


def build_interactive_mme(entry, args):
    """Build a single matplotlib window with MME view, threshold view, histogram and controls."""
    matplotlib, plt, colors = viz._matplotlib()
    _configure_cjk_font(matplotlib)
    from matplotlib.lines import Line2D
    from matplotlib.patches import FancyBboxPatch, Rectangle
    from matplotlib.widgets import Button, Slider

    points = np.asarray(entry["points"], dtype=np.float64)
    values = np.asarray(entry["values"], dtype=np.float64).copy()
    valid = np.asarray(entry["valid"], dtype=bool).copy()
    stats = dict(entry["stats"])
    stats["mme"] = dict(stats["mme"])
    default_threshold = -4.0 if args.mme_threshold is None else float(args.mme_threshold)
    valid_vals_init = values[valid]
    data_lo = float(np.percentile(valid_vals_init, 1))
    data_hi = float(np.percentile(valid_vals_init, 99))
    valstep = 0.05
    default_threshold = float(np.round(default_threshold / valstep) * valstep)
    valmin = float(np.floor(min(data_lo, default_threshold) / valstep) * valstep - 2 * valstep)
    valmax = float(np.ceil(max(data_hi, default_threshold) / valstep) * valstep + 2 * valstep)

    cmap = viz._get_cmap(matplotlib, args.colormap)
    vmin, vmax = np.percentile(valid_vals_init, args.percentile_clip)
    if vmax <= vmin:
        vmin, vmax = float(valid_vals_init.min()), float(valid_vals_init.max())
    if vmax <= vmin:
        vmin, vmax = vmin - 0.5, vmax + 0.5
    norm = colors.Normalize(vmin=vmin, vmax=vmax, clip=True)
    good_rgba_const = np.array([0.063, 0.725, 0.506, 0.90], dtype=np.float64)  # #10b981
    bad_rgba_const = np.array([0.937, 0.267, 0.267, 0.78], dtype=np.float64)   # #ef4444

    trajectory = entry.get("trajectory")
    trajectory_positions = None
    trajectory_display = None
    trajectory_quaternions = None
    start_rotation = None
    trajectory_length_m = 0.0
    start_end_dist_m = 0.0
    if trajectory is not None:
        trajectory_positions = np.asarray(trajectory["positions"], dtype=np.float64)
        if trajectory_positions.ndim != 2 or trajectory_positions.shape[1] != 3:
            trajectory_positions = trajectory_positions.reshape(-1, 3)
        if len(trajectory_positions) >= 2:
            diffs = np.diff(trajectory_positions, axis=0)
            trajectory_length_m = float(np.linalg.norm(diffs, axis=1).sum())
            start_end_dist_m = float(np.linalg.norm(
                trajectory_positions[-1] - trajectory_positions[0]))
        if len(trajectory_positions) > 500:
            step_idx = np.linspace(0, len(trajectory_positions) - 1, 500, dtype=np.int64)
            step_idx[0] = 0
            step_idx[-1] = len(trajectory_positions) - 1
            trajectory_display = trajectory_positions[np.unique(step_idx)]
        else:
            trajectory_display = trajectory_positions
        raw_quaternions = trajectory.get("quaternions")
        if raw_quaternions is not None:
            trajectory_quaternions = np.asarray(raw_quaternions, dtype=np.float64)
            if (trajectory_quaternions.ndim == 2 and trajectory_quaternions.shape[1] == 4
                    and len(trajectory_quaternions) == len(trajectory_positions)):
                start_rotation = _quaternion_to_rotation(trajectory_quaternions[0])
            else:
                trajectory_quaternions = None

    # Compute both full bounds and smart outlier-clipped focus bounds (P01~P99 + full trajectory).
    full_pts = points
    if trajectory_positions is not None and len(trajectory_positions):
        full_pts = np.vstack([points, trajectory_positions])
    full_bmin, full_bmax = full_pts.min(axis=0), full_pts.max(axis=0)
    full_margin = np.maximum((full_bmax - full_bmin) * 0.03, 0.2)
    full_lo, full_hi = full_bmin - full_margin, full_bmax + full_margin

    core_bmin = np.percentile(points, 1.0, axis=0)
    core_bmax = np.percentile(points, 99.0, axis=0)
    if trajectory_positions is not None and len(trajectory_positions):
        core_bmin = np.minimum(core_bmin, trajectory_positions.min(axis=0))
        core_bmax = np.maximum(core_bmax, trajectory_positions.max(axis=0))
    focus_margin = np.maximum((core_bmax - core_bmin) * 0.06, 0.2)
    focus_lo, focus_hi = core_bmin - focus_margin, core_bmax + focus_margin

    # Default to focus view if far outliers inflate the bounding box span by > 35%.
    full_span = float(np.max(full_hi - full_lo))
    focus_span = float(np.max(focus_hi - focus_lo))
    has_outliers = full_span > focus_span * 1.35 and len(points) >= 50
    state = {
        "threshold": float(default_threshold),
        "focus_bounds": bool(has_outliers),
        "filter_left_good": True,
        "hide_right_bad": False,
        "show_trajectory": True,
        "knn_indices": entry.get("knn_indices"),
    }

    def current_bounds():
        if state["focus_bounds"]:
            lo_cur, hi_cur = focus_lo, focus_hi
        else:
            lo_cur, hi_cur = full_lo, full_hi
        return lo_cur, hi_cur, np.maximum(hi_cur - lo_cur, 0.5)

    lo, hi, box = current_bounds()

    valid_indices = np.flatnonzero(valid)
    max_display = int(getattr(args, "interactive_max_points", 6000) or 0)
    if max_display > 0 and len(valid_indices) > max_display:
        rng = np.random.default_rng(0)
        picked = np.sort(rng.choice(valid_indices, size=max_display, replace=False))
        display_sampled = True
    else:
        picked = valid_indices
        display_sampled = False
    selected = points[picked]
    selected_values = values[picked].copy()

    fig = plt.figure(figsize=(21.6, 11.2), facecolor="#f1f5f9")
    # Background cards for the 3D views and right sidebar.
    for card_rect in (
        (0.010, 0.042, 0.362, 0.892),
        (0.380, 0.042, 0.362, 0.892),
        (0.750, 0.548, 0.240, 0.386),
        (0.750, 0.312, 0.240, 0.224),
        (0.750, 0.042, 0.240, 0.258),
    ):
        fig.patches.append(FancyBboxPatch(
            (card_rect[0], card_rect[1]), card_rect[2], card_rect[3],
            boxstyle="round,pad=0.004,rounding_size=0.010",
            facecolor="#ffffff", edgecolor="#cbd5e1", linewidth=1.0,
            transform=fig.transFigure, zorder=-10))

    ax_mme = fig.add_axes([0.012, 0.135, 0.324, 0.750], projection="3d")
    cax = fig.add_axes([0.052, 0.062, 0.278, 0.018])
    ax_thr = fig.add_axes([0.382, 0.135, 0.324, 0.750], projection="3d")
    ax_ratio = fig.add_axes([0.422, 0.060, 0.278, 0.022])
    ax_info = fig.add_axes([0.758, 0.556, 0.224, 0.368])
    ax_info.axis("off")
    ax_hist = fig.add_axes([0.768, 0.340, 0.208, 0.158])

    base_mme_rgba = cmap(norm(selected_values)).copy()
    base_mme_rgba[:, 3] = 0.88
    mme_rgba = base_mme_rgba.copy()
    thr_rgba = np.empty((len(selected_values), 4), dtype=np.float64)
    init_good = selected_values <= default_threshold
    if state["filter_left_good"]:
        mme_rgba[:, 3] = np.where(init_good, 0.88, 0.0)
    thr_rgba[init_good] = good_rgba_const
    thr_rgba[~init_good] = bad_rgba_const

    # Do NOT pass `alpha=` to scatter so Path3DCollection preserves per-point RGBA alpha.
    scatter_mme = ax_mme.scatter(
        selected[:, 0], selected[:, 1], selected[:, 2],
        c=mme_rgba, s=args.point_size, marker="o", linewidths=0, depthshade=False)
    mappable = matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap)
    mappable.set_array([])
    cbar = fig.colorbar(mappable, cax=cax, orientation="horizontal")
    cbar.ax.tick_params(labelsize=8.5, colors="#334155")
    cbar.set_label("逐点 MME 颜色标尺（越低越紧凑一致：蓝紫 = 优，黄 = 差）",
                   fontsize=9.2, color="#1e293b", labelpad=4)
    cbar.ax.xaxis.set_label_position("top")

    scatter_thr = ax_thr.scatter(
        selected[:, 0], selected[:, 1], selected[:, 2],
        c=thr_rgba, s=args.point_size, marker="o", linewidths=0, depthshade=False)

    # Good / Bad ratio progress bar under the threshold 3D view.
    ax_ratio.set_xlim(0.0, 100.0)
    ax_ratio.set_ylim(0.0, 1.0)
    ax_ratio.set_xticks([])
    ax_ratio.set_yticks([])
    ax_ratio.set_navigate(False)
    ax_ratio.set_facecolor("#fee2e2")
    for spine in ax_ratio.spines.values():
        spine.set_edgecolor("#cbd5e1")
        spine.set_linewidth(0.8)
    ratio_good_rect = Rectangle((0.0, 0.0), 50.0, 1.0, facecolor="#10b981", edgecolor="none")
    ax_ratio.add_patch(ratio_good_rect)
    ratio_text = ax_ratio.text(
        50.0, 0.5, "", ha="center", va="center", fontsize=8.8,
        fontweight="bold", color="#0f172a")
    ax_ratio.set_title("全量点云优/差比例（绿 ≤ 阈值 | 红 > 阈值）",
                       fontsize=9.2, color="#1e293b", pad=4, fontweight="bold")

    # Trajectory, start/end markers, and start pose coordinate frame on both 3D views.
    traj_artists_by_axis = {ax_mme: [], ax_thr: []}
    legend_artists = []
    if trajectory_positions is not None and len(trajectory_positions):
        traj_start = trajectory_positions[0]
        traj_end = trajectory_positions[-1]
        traj_delta = np.maximum((hi - lo) * 0.035, 0.15)
        traj_handles = [
            Line2D([0], [0], color="#ff1fd1", lw=1.4, label="轨迹"),
            Line2D([0], [0], linestyle="none", marker="*", markersize=12,
                   markerfacecolor="#00b7ff", markeredgecolor="#064b66", label="起点"),
            Line2D([0], [0], linestyle="none", marker="D", markersize=7.5,
                   markerfacecolor="#ff8c00", markeredgecolor="#5a2c00", label="终点"),
        ]
        if start_rotation is not None:
            traj_handles.append(
                Line2D([0], [0], color="#e6194b", lw=2.2, label="起点姿态 XYZ"))
        for axis in (ax_mme, ax_thr):
            line_traj = axis.plot(
                trajectory_display[:, 0], trajectory_display[:, 1], trajectory_display[:, 2],
                color="#ff1fd1", linewidth=1.4, solid_capstyle="round", zorder=50)[0]
            sc_start = axis.scatter(
                [traj_start[0]], [traj_start[1]], [traj_start[2]],
                c="#00b7ff", s=180, marker="*", edgecolors="#064b66",
                linewidths=0.8, depthshade=False, zorder=60)
            txt_start = axis.text(
                traj_start[0] - traj_delta[0], traj_start[1] - traj_delta[1],
                traj_start[2] + traj_delta[2],
                "起点", color="#006b99", fontsize=10.0, fontweight="bold", zorder=62)
            traj_artists_by_axis[axis].extend([line_traj, sc_start, txt_start])
            if len(trajectory_positions) > 1:
                sc_end = axis.scatter(
                    [traj_end[0]], [traj_end[1]], [traj_end[2]],
                    c="#ff8c00", s=90, marker="D", edgecolors="#5a2c00",
                    linewidths=0.8, depthshade=False, zorder=61)
                txt_end = axis.text(
                    traj_end[0] + traj_delta[0], traj_end[1] + traj_delta[1],
                    traj_end[2] + traj_delta[2],
                    "终点", color="#b35300", fontsize=10.0, fontweight="bold", zorder=62)
                traj_artists_by_axis[axis].extend([sc_end, txt_end])
            if start_rotation is not None:
                pose_axis_len = max(float(np.max(hi - lo)) * 0.07, 0.45)
                axis_colors = ("#e6194b", "#2eb82e", "#1e66ff")
                axis_names = ("X", "Y", "Z")
                for col in range(3):
                    vector = start_rotation[:, col] * pose_axis_len
                    endpoint = traj_start + vector
                    ln_halo = axis.plot(
                        [traj_start[0], endpoint[0]], [traj_start[1], endpoint[1]],
                        [traj_start[2], endpoint[2]], color="#ffffff",
                        linewidth=4.8, solid_capstyle="round", alpha=0.85, zorder=68)[0]
                    ln_axis = axis.plot(
                        [traj_start[0], endpoint[0]], [traj_start[1], endpoint[1]],
                        [traj_start[2], endpoint[2]], color=axis_colors[col],
                        linewidth=2.6, solid_capstyle="round", zorder=70)[0]
                    txt_axis = axis.text(
                        endpoint[0], endpoint[1], endpoint[2], axis_names[col],
                        color=axis_colors[col], fontsize=10.0, fontweight="bold", zorder=72)
                    traj_artists_by_axis[axis].extend([ln_halo, ln_axis, txt_axis])
            leg = axis.legend(handles=traj_handles, loc="upper left",
                              bbox_to_anchor=(0.01, 0.96), fontsize=8.8,
                              framealpha=0.90, facecolor="#ffffff", edgecolor="#cbd5e1",
                              borderpad=0.45)
            legend_artists.append((axis, leg))

    for axis in (ax_mme, ax_thr):
        axis.set_facecolor("none")
        axis.patch.set_alpha(0.0)
        axis.set_xlim(lo[0], hi[0]); axis.set_ylim(lo[1], hi[1])
        axis.set_zlim(lo[2], hi[2]); axis.set_box_aspect(tuple(box), zoom=0.96)
        axis.set_xlabel("X (m)", fontsize=9.5, labelpad=4)
        axis.set_ylabel("Y (m)", fontsize=9.5, labelpad=4)
        axis.set_zlabel("Z (m)", fontsize=9.5, labelpad=4)
        axis.tick_params(labelsize=8.5, colors="#334155")
        for pane in (axis.xaxis.pane, axis.yaxis.pane, axis.zaxis.pane):
            pane.set_facecolor((0.968, 0.976, 0.988, 1.0))
            pane.set_edgecolor("#cbd5e1")
        axis.grid(True, color="#cbd5e1", linewidth=0.5, alpha=0.65)
        axis.view_init(elev=args.elev, azim=args.azim)

    # MME Histogram in the middle of the right sidebar.
    hist_bins = 34
    hist_counts, hist_edges = np.histogram(
        valid_vals_init, bins=hist_bins, range=(valmin, valmax))
    hist_centers = 0.5 * (hist_edges[:-1] + hist_edges[1:])
    hist_widths = (hist_edges[1:] - hist_edges[:-1]) * 0.88
    hist_bars = ax_hist.bar(
        hist_centers, hist_counts, width=hist_widths,
        color="#10b981", edgecolor="none", alpha=0.88)
    ax_hist.set_facecolor("#f8fafc")
    ax_hist.set_xlim(valmin, valmax)
    ax_hist.set_ylim(0, max(float(hist_counts.max()) * 1.15, 1.0))
    ax_hist.set_yticks([])
    ax_hist.tick_params(axis="x", labelsize=8, colors="#334155")
    for spine_name, spine in ax_hist.spines.items():
        spine.set_visible(spine_name in ("bottom", "left"))
        spine.set_edgecolor("#cbd5e1")
    hist_thr_line = ax_hist.axvline(
        default_threshold, color="#0f172a", linestyle="--", linewidth=1.8, zorder=10)
    hist_med_line = ax_hist.axvline(
        stats["mme"]["median"], color="#6366f1", linestyle=":", linewidth=1.3, zorder=9)
    ax_hist.set_title("MME 分布直方图（点击/拖动直方图可直接调阈值）",
                      fontsize=9.2, fontweight="bold", color="#1e293b", pad=5)

    # Top-level Sliders and Quick Action Buttons in the bottom-right control card.
    fig.text(0.762, 0.278, "实时参数调节与视图控制", fontsize=10.0,
             fontweight="bold", color="#0f172a")
    threshold_ax = fig.add_axes([0.812, 0.236, 0.136, 0.024])
    k_ax = fig.add_axes([0.812, 0.194, 0.136, 0.024])
    size_ax = fig.add_axes([0.812, 0.152, 0.136, 0.024])
    for s_ax in (threshold_ax, k_ax, size_ax):
        s_ax.set_facecolor("#e2e8f0")
        s_ax.set_zorder(10)

    threshold_slider = Slider(
        threshold_ax, "MME 阈值 ", valmin, valmax, valinit=default_threshold,
        valstep=valstep, orientation="horizontal", valfmt="%.2f", color="#10b981")
    k_slider = Slider(
        k_ax, "邻域 k 值 ", 5, 30, valinit=int(round(args.k)),
        valstep=1, orientation="horizontal", valfmt="%d", color="#3b82f6")
    size_slider = Slider(
        size_ax, "点云大小 ", 0.5, 6.0, valinit=float(args.point_size),
        valstep=0.5, orientation="horizontal", valfmt="%.1f", color="#8b5cf6")

    slider_handles = []
    for sl, poly_col, edge_col in (
        (threshold_slider, "#10b981", "#059669"),
        (k_slider, "#3b82f6", "#2563eb"),
        (size_slider, "#8b5cf6", "#6d28d9"),
    ):
        sl.drawon = False
        sl.track.set_facecolor("#cbd5e1")
        sl.track.set_edgecolor("#94a3b8")
        sl.poly.set_facecolor(poly_col)
        sl.poly.set_edgecolor(edge_col)
        sl.label.set_fontsize(9.0)
        sl.label.set_color("#1e293b")
        sl.label.set_fontweight("bold")
        sl.valtext.set_fontsize(9.0)
        sl.valtext.set_color("#0f172a")
        sl.valtext.set_fontweight("bold")
        h = getattr(sl, "_handle", None)
        if h is not None:
            h.set_markersize(11)
            h.set_markeredgewidth(1.6)
            slider_handles.append((sl.ax, h))

    # Row 1: View preset buttons; Row 2: Display filter / bounds toggle buttons.
    buttons = []

    def make_button(rect, text, bg_color="#f1f5f9", text_color="#1e293b"):
        b_ax = fig.add_axes(rect)
        b_ax.set_zorder(10)
        btn = Button(b_ax, text, color=bg_color, hovercolor=bg_color, useblit=False)
        btn.drawon = False
        btn.label.set_fontsize(8.4)
        btn.label.set_color(text_color)
        btn.label.set_fontweight("bold")
        for sp in b_ax.spines.values():
            sp.set_edgecolor("#94a3b8")
            sp.set_linewidth(0.8)
        buttons.append(btn)
        return btn

    btn_iso = make_button([0.758, 0.100, 0.043, 0.032], "3D等轴")
    btn_xy = make_button([0.804, 0.100, 0.043, 0.032], "俯视XY")
    btn_xz = make_button([0.850, 0.100, 0.043, 0.032], "正视XZ")
    btn_yz = make_button([0.896, 0.100, 0.043, 0.032], "侧视YZ")
    btn_reset = make_button([0.942, 0.100, 0.040, 0.032], "重置R", bg_color="#e0e7ff", text_color="#1d4ed8")

    btn_focus = make_button([0.758, 0.054, 0.054, 0.032], "")
    btn_left_mode = make_button([0.815, 0.054, 0.054, 0.032], "")
    btn_right_mode = make_button([0.872, 0.054, 0.054, 0.032], "")
    btn_traj_mode = make_button([0.929, 0.054, 0.053, 0.032], "")

    def style_toggle_button(btn, active, label_text):
        bg = "#dcfce7" if active else "#f1f5f9"
        fg = "#15803d" if active else "#334155"
        edge = "#22c55e" if active else "#94a3b8"
        btn.color = bg
        btn.hovercolor = bg
        btn.ax.set_facecolor(bg)
        btn.label.set_text(label_text)
        btn.label.set_color(fg)
        for sp in btn.ax.spines.values():
            sp.set_edgecolor(edge)

    def refresh_toggle_buttons():
        style_toggle_button(
            btn_focus, state["focus_bounds"],
            "视野:聚焦" if state["focus_bounds"] else "视野:全图")
        style_toggle_button(
            btn_left_mode, state["filter_left_good"],
            "左图:仅优" if state["filter_left_good"] else "左图:全部")
        style_toggle_button(
            btn_right_mode, state["hide_right_bad"],
            "右图:隐差" if state["hide_right_bad"] else "右图:全部")
        has_traj = trajectory_positions is not None and len(trajectory_positions) > 0
        style_toggle_button(
            btn_traj_mode, has_traj and state["show_trajectory"],
            ("轨迹:显示" if state["show_trajectory"] else "轨迹:隐藏") if has_traj else "无轨迹")

    refresh_toggle_buttons()

    fig.text(
        0.50, 0.015,
        "操作提示: 左键旋转 | 滚轮缩放 | 右键平移 | 点击/拖动直方图可直接调阈值 | "
        "快捷键: [1/2/3/4] 切换视角   [F] 聚焦主体/全图   [G] 左图仅看优质点   "
        "[H] 右图隐藏差质点   [T] 轨迹开关   [←/→] 微调阈值   [R] 重置",
        ha="center", va="center", fontsize=9.0, color="#475569", fontweight="bold")

    # Synchronize 3D views with throttling during drag and clean release state.
    active_axes = {"axis": None, "last_sync": 0.0, "hist_dragging": False}

    def copy_view(source, target, redraw=True):
        changed = False
        elev, azim = float(source.elev), float(source.azim)
        roll = float(getattr(source, "roll", 0.0))
        if (abs(target.elev - elev) > 1e-9 or abs(target.azim - azim) > 1e-9
                or abs(float(getattr(target, "roll", 0.0)) - roll) > 1e-9):
            target.view_init(elev=elev, azim=azim, roll=roll)
            changed = True
        limits = (source.get_xlim3d(), source.get_ylim3d(), source.get_zlim3d())
        current = (target.get_xlim3d(), target.get_ylim3d(), target.get_zlim3d())
        if any(abs(a - b) > 1e-10 for left, right in zip(limits, current)
               for a, b in zip(left, right)):
            target.set_xlim3d(limits[0])
            target.set_ylim3d(limits[1])
            target.set_zlim3d(limits[2])
            changed = True
        for attribute in ("dist", "_dist"):
            if hasattr(source, attribute) and hasattr(target, attribute):
                try:
                    value = getattr(source, attribute)
                    if abs(float(getattr(target, attribute)) - float(value)) > 1e-10:
                        setattr(target, attribute, value)
                        changed = True
                except (AttributeError, TypeError, ValueError):
                    pass
        if changed:
            fig._mme_bg_valid = False
            if redraw:
                fig.canvas.draw_idle()
        return changed

    def make_info_lines(threshold):
        all_valid_vals = values[valid]
        good_all = all_valid_vals <= threshold
        good_cnt = int(good_all.sum())
        bad_cnt = int((~good_all).sum())
        good_pct = float(good_all.mean() * 100.0) if len(good_all) else 0.0
        bad_pct = 100.0 - good_pct
        nn_mean = stats.get("self_nearest_neighbor_mean", stats["self_nearest_neighbor_median"])
        sample_str = (f"{len(selected)}/{stats['point_count']} 点"
                      if display_sampled else f"{stats['point_count']} 点 (全量)")
        bounds_mode_str = "聚焦主体(P01~P99)" if state["focus_bounds"] else "完整范围(100%)"
        lines = [
            f"■ 地图概览: {stats['label']}",
            f"  点云数量: {stats['point_count']} 点 | 渲染: {sample_str}",
            f"  占用体素: {stats['occupied_voxels']} 个 (@{args.voxel_size:g}m) | 视野: {bounds_mode_str}",
            f"  坐标范围: X[{stats['bounds_min'][0]:.1f},{stats['bounds_max'][0]:.1f}] "
            f"Y[{stats['bounds_min'][1]:.1f},{stats['bounds_max'][1]:.1f}] "
            f"Z[{stats['bounds_min'][2]:.1f},{stats['bounds_max'][2]:.1f}]m",
            f"■ 局部几何与 MME 指标 (k={int(round(args.k))})",
            f"  最近邻距: 中位数 {stats['self_nearest_neighbor_median']:.4f} m | 均值 {nn_mean:.4f} m",
            f"  SOR 离群: {stats['sor_outlier_percent']:.2f}% (越低越干净)",
            f"  MME 均值: {stats['mme']['mean']:.3f} | 中位数: {stats['mme']['median']:.3f}",
            f"  MME 分位: P05 = {stats['mme']['p05']:.2f} ~ P95 = {stats['mme']['p95']:.2f} (越低越好)",
        ]
        if trajectory_positions is not None and len(trajectory_positions):
            pose_note = " | 起点轴: 红X/绿Y/蓝Z" if start_rotation is not None else ""
            lines += [
                f"■ 轨迹与起点姿态: {trajectory.get('name', 'trajectory')} ({len(trajectory_positions)} 位姿)",
                f"  轨迹总长: {trajectory_length_m:.1f} m | 起止距离: {start_end_dist_m:.2f} m{pose_note}",
            ]
        lines += [
            f"■ 当前阈值统计 (阈值 ≤ {threshold:.2f})",
            f"  优质点 (绿 ≤ {threshold:.2f}): {good_pct:.1f}% ({good_cnt} 点)",
            f"  差质点 (红 > {threshold:.2f}): {bad_pct:.1f}% ({bad_cnt} 点)",
        ]
        return lines, good_pct, bad_pct, good_cnt, bad_cnt

    info_text = ax_info.text(
        0.01, 0.985, "", va="top", ha="left",
        fontsize=9.1, color="#0f172a", linespacing=1.32, transform=ax_info.transAxes)

    suptitle = fig.suptitle(
        "", fontsize=14.5, fontweight="bold", color="#0f172a", y=0.972)

    # Dynamic artist list for fast partial blitting on slider/histogram interaction.
    dynamic_artists = [
        scatter_mme, scatter_thr,
        ax_mme.title, ax_thr.title,
        ratio_good_rect, ratio_text,
        info_text,
        *hist_bars, hist_thr_line, hist_med_line,
        threshold_slider.poly, threshold_slider.valtext,
        k_slider.poly, k_slider.valtext,
        size_slider.poly, size_slider.valtext,
        suptitle,
    ]
    for _, h_artist in slider_handles:
        dynamic_artists.append(h_artist)
    for axis_item in (ax_mme, ax_thr):
        dynamic_artists.extend(traj_artists_by_axis[axis_item])
    for _, leg_artist in legend_artists:
        dynamic_artists.append(leg_artist)

    fig._mme_bg = None
    fig._mme_bg_valid = False

    def rebuild_background():
        for artist in dynamic_artists:
            artist.set_visible(False)
        try:
            fig.canvas.draw()
            fig._mme_bg = fig.canvas.copy_from_bbox(fig.bbox)
            fig._mme_bg_valid = True
        finally:
            for artist in dynamic_artists:
                artist.set_visible(True)
            show_t = bool(state["show_trajectory"])
            for axis_item in (ax_mme, ax_thr):
                for t_art in traj_artists_by_axis[axis_item]:
                    t_art.set_visible(show_t)
            for _, leg_artist in legend_artists:
                leg_artist.set_visible(show_t)

    def blit_dynamic():
        if not fig._mme_bg_valid or fig._mme_bg is None:
            rebuild_background()
        canvas = fig.canvas
        try:
            canvas.restore_region(fig._mme_bg)
            ax_mme.draw_artist(scatter_mme)
            ax_thr.draw_artist(scatter_thr)
            if state["show_trajectory"]:
                for axis_item in (ax_mme, ax_thr):
                    for t_art in traj_artists_by_axis[axis_item]:
                        axis_item.draw_artist(t_art)
                for axis_item, leg_artist in legend_artists:
                    axis_item.draw_artist(leg_artist)
            ax_mme.draw_artist(ax_mme.title)
            ax_thr.draw_artist(ax_thr.title)
            ax_ratio.draw_artist(ratio_good_rect)
            ax_ratio.draw_artist(ratio_text)
            ax_info.draw_artist(info_text)
            for bar_patch in hist_bars:
                ax_hist.draw_artist(bar_patch)
            ax_hist.draw_artist(hist_med_line)
            ax_hist.draw_artist(hist_thr_line)
            for sl in (threshold_slider, k_slider, size_slider):
                sl.ax.draw_artist(sl.poly)
                sl.ax.draw_artist(sl.valtext)
            for s_ax, h_artist in slider_handles:
                s_ax.draw_artist(h_artist)
            fig.draw_artist(suptitle)
            canvas.blit(fig.bbox)
        except Exception:
            fig._mme_bg_valid = False
            canvas.draw_idle()

    def apply_state(threshold=None):
        if threshold is not None:
            state["threshold"] = float(threshold)
        thr = state["threshold"]
        good_disp = selected_values <= thr

        # Update left continuous MME RGBA.
        mme_rgba[:] = base_mme_rgba
        if state["filter_left_good"]:
            mme_rgba[:, 3] = np.where(good_disp, 0.88, 0.0)
        scatter_mme.set_facecolors(mme_rgba)

        # Update right threshold RGBA.
        thr_rgba[good_disp] = good_rgba_const
        thr_rgba[~good_disp] = bad_rgba_const
        if state["hide_right_bad"]:
            thr_rgba[~good_disp, 3] = 0.0
        scatter_thr.set_facecolors(thr_rgba)

        lines, good_pct, bad_pct, good_cnt, bad_cnt = make_info_lines(thr)
        info_text.set_text("\n".join(lines))

        left_mode_note = f"（仅显示 ≤ {thr:.2f}）" if state["filter_left_good"] else f"(k={int(round(args.k))})"
        ax_mme.set_title(
            f"{stats['label']} — 连续 MME 三维点云 {left_mode_note}\n"
            f"均值 = {stats['mme']['mean']:.2f}   中位数 = {stats['mme']['median']:.2f}   "
            f"P05~P95 = [{stats['mme']['p05']:.2f}, {stats['mme']['p95']:.2f}]",
            fontsize=11.8, fontweight="bold", color="#0f172a", y=1.09)

        right_mode_note = "（已隐藏差质点）" if state["hide_right_bad"] else ""
        ax_thr.set_title(
            f"{stats['label']} — 阈值分类视图 ≤ {thr:.2f}{right_mode_note}\n"
            f"优(≤阈值): {good_pct:.1f}% ({good_cnt}点) 绿色   "
            f"差(>阈值): {bad_pct:.1f}% ({bad_cnt}点) 红色",
            fontsize=11.8, fontweight="bold", color="#0f172a", y=1.09)

        ratio_good_rect.set_width(good_pct)
        ratio_text.set_text(f"优质 {good_pct:.1f}% ({good_cnt}点)   |   差质 {bad_pct:.1f}% ({bad_cnt}点)")

        for bar_patch, center_val in zip(hist_bars, hist_centers):
            bar_patch.set_facecolor("#10b981" if center_val <= thr else "#ef4444")
        hist_thr_line.set_xdata([thr, thr])
        hist_med_line.set_xdata([stats["mme"]["median"], stats["mme"]["median"]])

        suptitle.set_text(
            f"点云地图质量交互分析 — {stats['label']}  |  "
            f"MME 均值 {stats['mme']['mean']:.2f}  |  "
            f"当前阈值 {thr:.2f}（优 {good_pct:.1f}% / 差 {bad_pct:.1f}%）")

    def update_threshold(value):
        thr = float(value)
        if abs(threshold_slider.val - thr) > 1e-6:
            old_events = threshold_slider.eventson
            threshold_slider.eventson = False
            threshold_slider.set_val(thr)
            threshold_slider.eventson = old_events
        apply_state(thr)
        blit_dynamic()

    # Throttled slider dispatcher so dragging is silky smooth without event backlog.
    throttle = {"pending_thr": None, "timer": None, "last": 0.0}
    min_interval = 0.035

    def flush_pending(*_args):
        if throttle["pending_thr"] is None:
            return
        val = throttle["pending_thr"]
        throttle["pending_thr"] = None
        update_threshold(val)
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

    def on_threshold_slider_changed(value):
        throttle["pending_thr"] = float(value)
        elapsed = time.monotonic() - throttle["last"]
        if elapsed >= min_interval:
            flush_pending()
        else:
            schedule_flush(min_interval - elapsed)

    def update_k(value):
        nonlocal selected_values, base_mme_rgba
        new_k = int(round(float(value)))
        if new_k == int(round(args.k)):
            return
        args.k = new_k
        if args.mode == "knn":
            if state["knn_indices"] is None or state["knn_indices"].shape[1] < new_k:
                max_k_q = min(30, max(new_k, len(points) - 1))
                from scipy.spatial import cKDTree
                tree_k = cKDTree(points)
                state["knn_indices"] = tree_k.query(points, k=max_k_q + 1, workers=-1)[1][:, 1:]
            new_values, new_valid = evaluation.compute_point_mme(
                points, mode="knn", k=new_k, knn_indices=state["knn_indices"])
        else:
            new_values, new_valid = evaluation.compute_point_mme(
                points, mode=args.mode, k=new_k, radius=args.radius,
                min_neighbors=args.min_neighbors)
        values[:] = new_values
        valid[:] = new_valid
        stats["mme"] = _mme_stats(values, valid)
        selected_values = values[picked].copy()
        finite_sel = selected_values[np.isfinite(selected_values)]
        low, high = np.percentile(finite_sel, args.percentile_clip)
        if high <= low:
            low, high = float(np.nanmin(selected_values)), float(np.nanmax(selected_values))
        if high <= low:
            low, high = low - 0.5, high + 0.5
        norm.vmin, norm.vmax = low, high
        base_mme_rgba = cmap(norm(selected_values)).copy()
        base_mme_rgba[:, 3] = 0.88

        # Update histogram heights for new k.
        new_counts, _ = np.histogram(values[valid], bins=hist_edges)
        for bar_patch, h_val in zip(hist_bars, new_counts):
            bar_patch.set_height(float(h_val))
        ax_hist.set_ylim(0, max(float(new_counts.max()) * 1.15, 1.0))
        fig._mme_bg_valid = False
        apply_state(state["threshold"])
        blit_dynamic()

    def update_point_size(value):
        size = float(value)
        args.point_size = size
        scatter_mme.set_sizes([size])
        scatter_thr.set_sizes([size])
        blit_dynamic()

    threshold_slider.on_changed(on_threshold_slider_changed)
    k_slider.on_changed(update_k)
    size_slider.on_changed(update_point_size)

    # Button & keyboard callbacks.
    def set_view_angle(elev_val, azim_val):
        for axis in (ax_mme, ax_thr):
            axis.view_init(elev=elev_val, azim=azim_val)
        fig._mme_bg_valid = False
        blit_dynamic()

    def apply_bounds_mode():
        lo_b, hi_b, box_b = current_bounds()
        for axis in (ax_mme, ax_thr):
            axis.set_xlim(lo_b[0], hi_b[0])
            axis.set_ylim(lo_b[1], hi_b[1])
            axis.set_zlim(lo_b[2], hi_b[2])
            axis.set_box_aspect(tuple(box_b), zoom=0.96)
        refresh_toggle_buttons()
        fig._mme_bg_valid = False
        apply_state(state["threshold"])
        blit_dynamic()

    def toggle_focus(*_args):
        state["focus_bounds"] = not state["focus_bounds"]
        apply_bounds_mode()

    def toggle_left_mode(*_args):
        state["filter_left_good"] = not state["filter_left_good"]
        refresh_toggle_buttons()
        fig._mme_bg_valid = False
        apply_state(state["threshold"])
        blit_dynamic()

    def toggle_right_mode(*_args):
        state["hide_right_bad"] = not state["hide_right_bad"]
        refresh_toggle_buttons()
        fig._mme_bg_valid = False
        apply_state(state["threshold"])
        blit_dynamic()

    def toggle_traj_mode(*_args):
        if trajectory_positions is None or len(trajectory_positions) == 0:
            return
        state["show_trajectory"] = not state["show_trajectory"]
        show_t = state["show_trajectory"]
        for axis_item in (ax_mme, ax_thr):
            for t_art in traj_artists_by_axis[axis_item]:
                t_art.set_visible(show_t)
        for _, leg_artist in legend_artists:
            leg_artist.set_visible(show_t)
        refresh_toggle_buttons()
        fig._mme_bg_valid = False
        blit_dynamic()

    def reset_all(*_args):
        state["focus_bounds"] = bool(has_outliers)
        state["filter_left_good"] = True
        state["hide_right_bad"] = False
        state["show_trajectory"] = True
        for axis_item in (ax_mme, ax_thr):
            for t_art in traj_artists_by_axis[axis_item]:
                t_art.set_visible(True)
        for _, leg_artist in legend_artists:
            leg_artist.set_visible(True)
        lo_b, hi_b, box_b = current_bounds()
        for axis in (ax_mme, ax_thr):
            axis.set_xlim(lo_b[0], hi_b[0])
            axis.set_ylim(lo_b[1], hi_b[1])
            axis.set_zlim(lo_b[2], hi_b[2])
            axis.set_box_aspect(tuple(box_b), zoom=0.96)
            axis.view_init(elev=args.elev, azim=args.azim)
        refresh_toggle_buttons()
        fig._mme_bg_valid = False
        update_threshold(default_threshold)

    btn_iso.on_clicked(lambda *_: set_view_angle(24.0, -60.0))
    btn_xy.on_clicked(lambda *_: set_view_angle(90.0, -90.0))
    btn_xz.on_clicked(lambda *_: set_view_angle(0.0, -90.0))
    btn_yz.on_clicked(lambda *_: set_view_angle(0.0, 0.0))
    btn_reset.on_clicked(reset_all)
    btn_focus.on_clicked(toggle_focus)
    btn_left_mode.on_clicked(toggle_left_mode)
    btn_right_mode.on_clicked(toggle_right_mode)
    btn_traj_mode.on_clicked(toggle_traj_mode)

    # Mouse interaction: 3D view sync + direct histogram click/drag threshold adjustment.
    def set_threshold_from_hist(event):
        if event.xdata is None:
            return
        clipped = float(np.clip(event.xdata, valmin, valmax))
        snapped = float(np.round(clipped / valstep) * valstep)
        threshold_slider.set_val(snapped)

    def on_press(event):
        if event.inaxes in (ax_mme, ax_thr):
            active_axes["axis"] = event.inaxes
        elif event.inaxes == ax_hist and event.button == 1:
            active_axes["hist_dragging"] = True
            set_threshold_from_hist(event)

    def sync_event(event):
        if active_axes["hist_dragging"] and event.inaxes == ax_hist:
            set_threshold_from_hist(event)
            return
        if getattr(event, "name", "") == "scroll_event":
            if event.inaxes in (ax_mme, ax_thr):
                source = event.inaxes
                copy_view(source, ax_thr if source is ax_mme else ax_mme, redraw=True)
            return
        source = active_axes["axis"]
        if source is None:
            return
        now = time.monotonic()
        if now - active_axes["last_sync"] >= 0.033:
            active_axes["last_sync"] = now
            copy_view(source, ax_thr if source is ax_mme else ax_mme, redraw=True)

    def on_release(event):
        if active_axes["hist_dragging"]:
            active_axes["hist_dragging"] = False
            flush_pending()
        if active_axes["axis"] is not None:
            source = active_axes["axis"]
            active_axes["axis"] = None
            copy_view(source, ax_thr if source is ax_mme else ax_mme, redraw=True)
        flush_pending()

    def on_key(event):
        key = (event.key or "").lower()
        if key == "1":
            set_view_angle(24.0, -60.0)
        elif key == "2":
            set_view_angle(90.0, -90.0)
        elif key == "3":
            set_view_angle(0.0, -90.0)
        elif key == "4":
            set_view_angle(0.0, 0.0)
        elif key == "f":
            toggle_focus()
        elif key == "g":
            toggle_left_mode()
        elif key == "h":
            toggle_right_mode()
        elif key == "t":
            toggle_traj_mode()
        elif key == "r":
            reset_all()
        elif key in ("left", "down"):
            new_v = float(np.clip(state["threshold"] - valstep, valmin, valmax))
            threshold_slider.set_val(new_v)
            flush_pending()
        elif key in ("right", "up"):
            new_v = float(np.clip(state["threshold"] + valstep, valmin, valmax))
            threshold_slider.set_val(new_v)
            flush_pending()

    fig._mme_sync_views = (copy_view, active_axes)
    fig._mme_sliders = [threshold_slider, k_slider, size_slider, *buttons]
    fig.canvas.mpl_connect("button_press_event", on_press)
    fig.canvas.mpl_connect("motion_notify_event", sync_event)
    fig.canvas.mpl_connect("button_release_event", on_release)
    fig.canvas.mpl_connect("scroll_event", sync_event)
    fig.canvas.mpl_connect("key_press_event", on_key)
    fig.canvas.mpl_connect("resize_event", lambda *_: setattr(fig, "_mme_bg_valid", False))

    apply_state(default_threshold)
    rebuild_background()
    blit_dynamic()
    return fig, threshold_slider, update_threshold


def render_interactive_mme(entry, args):
    fig, slider, update = build_interactive_mme(entry, args)
    # Keep all sliders and callbacks alive while the GUI event loop runs.
    fig._mme_slider = slider
    fig._mme_sliders = getattr(fig, "_mme_sliders", [slider])
    fig._mme_update = update
    viz._matplotlib()[1].show()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("positional_input", nargs="?",
                        help="Input PCD/PLY file or run directory; simplest use opens interactive window")
    parser.add_argument("trajectory_input", nargs="?",
                        help="Optional trajectory file (TUM/CSV) to overlay: map.pcd poses.tum")
    parser.add_argument("--input", action="append",
                        help="Point cloud file or run directory (repeat for comparison)")
    parser.add_argument("--trajectory",
                        help="Trajectory file (TUM/CSV) to overlay in single-map interactive view; "
                             "auto-detected when input is a run directory")
    parser.add_argument("--label", action="append")
    parser.add_argument("--mode", choices=("knn", "radius"), default="knn")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--radius", type=float, default=0.5)
    parser.add_argument("--min-neighbors", type=int, default=5)
    parser.add_argument("--voxel-size", type=float, default=0.5)
    parser.add_argument("--view", choices=("points", "xy", "3d", "surface", "both"), default="points",
                        help="Default 3D point cloud colored by MME with metrics beside it")
    parser.add_argument("--point-size", type=float, default=2.0,
                        help="Point size for 3D point cloud view")
    parser.add_argument("--mme-threshold", type=float, default=None,
                        help="Optional MME quality threshold: <= threshold is good (green), > threshold is bad (red)")
    parser.add_argument("--surface-spacing", type=float, default=0.3,
                        help="Grid spacing for connected surface reconstruction (m)")
    parser.add_argument("--surface-faces", type=int, default=12000,
                        help="Target triangle count for the reconstructed surface")
    parser.add_argument("--colormap", default="viridis")
    parser.add_argument("--percentile-clip", type=float, nargs=2, default=(2.0, 98.0))
    parser.add_argument("--color-range", type=float, nargs=2, default=None)
    parser.add_argument("--output-html")
    parser.add_argument("--output-png")
    parser.add_argument("--output-json")
    parser.add_argument("--open-html", action="store_true")
    parser.add_argument("--show", action="store_true",
                        help="Show matplotlib window; single-map mode is interactive with threshold slider")
    parser.add_argument("--interactive", action="store_true",
                        help="Show matplotlib window with live threshold slider (single map)")
    parser.add_argument("--interactive-max-points", type=int, default=12000,
                        help="Max points rendered in interactive window for responsiveness (0 = all)")
    parser.add_argument("--plotly-js", choices=("cdn", "inline"), default="cdn")
    parser.add_argument("--dpi", type=int, default=150)
    parser.add_argument("--elev", type=float, default=24.0)
    parser.add_argument("--azim", type=float, default=-60.0)
    args = parser.parse_args(argv)
    inputs = list(args.input or [])
    if args.positional_input:
        inputs.insert(0, args.positional_input)
    if not inputs:
        parser.error("Provide an input PCD/PLY file or run directory")
    trajectory_arg = args.trajectory or args.trajectory_input
    trajectory_path = None
    if len(inputs) == 1:
        try:
            map_path, trajectory_path = resolve_map_and_trajectory(inputs[0], trajectory_arg)
        except (FileNotFoundError, ValueError) as exc:
            parser.error(str(exc))
        inputs = [str(map_path)]
    elif trajectory_arg:
        parser.error("trajectory overlay is supported only in single-map mode")
    auto_interactive = (bool(args.positional_input) and not any((
        args.output_html, args.output_png, args.output_json, args.show, args.interactive)))
    if auto_interactive:
        args.interactive = True
    if not any((args.output_html, args.output_png, args.output_json, args.show, args.interactive)):
        parser.error("Provide at least one of --output-html, --output-png, --output-json, --show or --interactive")
    if args.open_html and not args.output_html:
        parser.error("--open-html requires --output-html")
    if args.voxel_size <= 0:
        parser.error("--voxel-size must be positive")
    args.input = inputs
    labels = args.label or []
    if labels and len(labels) != len(args.input):
        parser.error("--label count must match --input count")
    if not labels:
        labels = [Path(item).stem for item in args.input]
    if (args.interactive or (args.show and len(args.input) == 1)) and len(args.input) != 1:
        parser.error("--interactive / single-map --show requires exactly one --input")
    viz._INTERACTIVE = bool(args.show or args.interactive)
    entries = [evaluate_input(evaluation.read_point_cloud(path), label, path, args)
               for path, label in zip(args.input, labels)]
    if trajectory_path is not None and len(entries) == 1:
        try:
            trajectory_data = load_trajectory_data(trajectory_path)
        except Exception as exc:
            parser.error(f"Failed to load trajectory {trajectory_path}: {exc}")
        if len(trajectory_data["positions"]) == 0:
            parser.error(f"Trajectory has no valid positions: {trajectory_path}")
        entries[0]["trajectory"] = {
            "positions": trajectory_data["positions"],
            "quaternions": trajectory_data["quaternions"],
            "name": trajectory_path.name,
            "source": str(trajectory_path),
        }
    if args.view == "surface":
        shown_values = np.concatenate([item["surface"]["vertex_mme"] for item in entries])
    elif args.view == "xy":
        shown_values = np.concatenate([
            item["xy"][2][np.isfinite(item["xy"][2])] for item in entries])
    elif args.view in ("points", "both"):
        shown_values = np.concatenate([item["values"][item["valid"]] for item in entries])
    else:
        shown_values = np.concatenate([item["voxel_mean_mme"] for item in entries])
    if args.color_range is not None:
        vmin, vmax = args.color_range
    else:
        vmin, vmax = np.percentile(shown_values, args.percentile_clip)
        if vmax <= vmin:
            vmin, vmax = float(shown_values.min()), float(shown_values.max())
    if args.output_json:
        result = {"settings": {
            "mode": args.mode, "k": args.k, "radius": args.radius,
            "min_neighbors": args.min_neighbors, "voxel_size": args.voxel_size,
            "view": args.view, "colormap": args.colormap,
            "point_size": args.point_size,
            "mme_threshold": args.mme_threshold,
            "surface_spacing": args.surface_spacing,
            "surface_faces": args.surface_faces,
            "percentile_clip": list(args.percentile_clip),
            "shared_color_range": [float(vmin), float(vmax)],
            "alignment_note": "Inputs must share a rigid SE(3) frame; no scale estimation is performed.",
        }, "maps": [item["stats"] for item in entries]}
        if len(entries) >= 2:
            result["pairwise"] = {}
            for i in range(len(entries)):
                for j in range(i + 1, len(entries)):
                    key = f"{entries[i]['stats']['label']} vs {entries[j]['stats']['label']}"
                    result["pairwise"][key] = evaluation.compute_pair_metrics(
                        entries[i]["points"], entries[j]["points"],
                        voxel_sizes=(args.voxel_size,))
        path = Path(args.output_json)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, indent=2) + "\n")
    if args.output_html:
        render_html_dashboard(args.output_html, entries, args, vmin, vmax)
        if args.open_html:
            import webbrowser
            webbrowser.open(Path(args.output_html).resolve().as_uri())
    if args.output_png:
        render_compare_png(args.output_png, entries, args, vmin, vmax, show=False)
    if args.interactive or (args.show and len(entries) == 1):
        render_interactive_mme(entries[0], args)
    elif args.show:
        render_compare_png(None, entries, args, vmin, vmax, show=True)
    for item in entries:
        s = item["stats"]
        print(f"{s['label']}: points={s['point_count']} voxels={s['occupied_voxels']} "
              f"selfNN={s['self_nearest_neighbor_median']:.4f} "
              f"SOR={s['sor_outlier_percent']:.2f}% "
              f"MME mean={s['mme']['mean']:.3f} median={s['mme']['median']:.3f}")
    print(f"shared color range=[{vmin:.3f}, {vmax:.3f}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
