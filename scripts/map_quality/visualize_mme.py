#!/usr/bin/env python3
"""Visualize per-point Mean Map Entropy as a 3D point cloud."""

import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from map_quality import evaluation

_INTERACTIVE = False


def _matplotlib():
    import matplotlib
    if not _INTERACTIVE:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import colors
    return matplotlib, plt, colors


def _get_cmap(matplotlib, name):
    if hasattr(matplotlib, "colormaps"):
        return matplotlib.colormaps[name]
    import matplotlib.cm as cm
    return cm.get_cmap(name)


def mme_color_range(values, valid, clip_percentiles):
    selected = values[valid]
    if len(selected) == 0:
        raise ValueError("No valid points have an MME value")
    low, high = np.percentile(selected, clip_percentiles)
    if high <= low:
        low = float(selected.min())
        high = float(selected.max())
    if high <= low:
        low -= 0.5
        high += 0.5
    return float(low), float(high)


def mme_to_rgb(values, valid, cmap_name, vmin, vmax):
    matplotlib, _, _ = _matplotlib()
    cmap = _get_cmap(matplotlib, cmap_name)
    normalized = np.clip((values - vmin) / (vmax - vmin), 0.0, 1.0)
    colors = (cmap(normalized) * 255.0).astype(np.uint8)
    colors[~valid] = np.array([160, 160, 160, 255], dtype=np.uint8)
    return colors


def write_mme_ply(path, points, values, valid, cmap_name, vmin, vmax):
    colors = mme_to_rgb(values, valid, cmap_name, vmin, vmax)
    points = np.asarray(points, dtype="<f4")
    values = np.asarray(values, dtype="<f4")
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        "comment MME lower is more locally consistent; invalid points are gray\n"
        f"element vertex {len(points)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "property float mme\nend_header\n"
    )
    dtype = np.dtype([
        ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
        ("red", "u1"), ("green", "u1"), ("blue", "u1"), ("mme", "<f4"),
    ])
    data = np.empty(len(points), dtype=dtype)
    data["x"], data["y"], data["z"] = points[:, 0], points[:, 1], points[:, 2]
    data["red"], data["green"], data["blue"] = colors[:, 0], colors[:, 1], colors[:, 2]
    data["mme"] = values
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        stream.write(header.encode("ascii"))
        stream.write(data.tobytes())


def render_png(path, points, values, valid, cmap_name, vmin, vmax,
               point_size=1.0, elev=24.0, azim=-60.0, dpi=160, title="MME",
               show=False):
    matplotlib, plt, colors = _matplotlib()
    cmap = _get_cmap(matplotlib, cmap_name)
    norm = colors.Normalize(vmin=vmin, vmax=vmax, clip=True)
    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection="3d")
    valid_points = points[valid]
    scatter = ax.scatter(
        valid_points[:, 0], valid_points[:, 1], valid_points[:, 2],
        c=values[valid], cmap=cmap, norm=norm, s=point_size,
        linewidths=0, depthshade=False, alpha=0.9)
    if (~valid).any():
        invalid = points[~valid]
        ax.scatter(invalid[:, 0], invalid[:, 1], invalid[:, 2],
                   c="#a0a0a0", s=point_size, linewidths=0, depthshade=False,
                   alpha=0.4)
    bounds_min = points.min(axis=0)
    bounds_max = points.max(axis=0)
    center = (bounds_min + bounds_max) * 0.5
    half = max(float((bounds_max - bounds_min).max()) * 0.52, 0.5)
    ax.set_xlim(center[0] - half, center[0] + half)
    ax.set_ylim(center[1] - half, center[1] + half)
    ax.set_zlim(center[2] - half, center[2] + half)
    ax.set_box_aspect((1, 1, 1))
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    ax.view_init(elev=elev, azim=azim)
    ax.set_title(title)
    fig.colorbar(scatter, ax=ax, shrink=0.62, pad=0.08,
                 label="MME (lower = more locally consistent)")
    if path is not None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)


def _plotly_colorscale(matplotlib, cmap_name, samples=64):
    cmap = _get_cmap(matplotlib, cmap_name)
    scale = []
    for index in range(samples):
        fraction = index / (samples - 1)
        red, green, blue, _ = cmap(fraction)
        scale.append([fraction, f"rgb({int(red * 255)},{int(green * 255)},{int(blue * 255)})"])
    return scale


def render_html(path, points, values, valid, cmap_name, vmin, vmax,
                point_size=1.5, title="MME", plotly_js="cdn"):
    import plotly.graph_objects as go
    matplotlib, _, _ = _matplotlib()
    colorscale = _plotly_colorscale(matplotlib, cmap_name)
    traces = []
    valid_points = points[valid]
    traces.append(go.Scatter3d(
        x=valid_points[:, 0], y=valid_points[:, 1], z=valid_points[:, 2],
        mode="markers",
        marker={"size": point_size, "color": values[valid],
                "colorscale": colorscale, "cmin": vmin, "cmax": vmax,
                "showscale": True, "opacity": 0.9,
                "colorbar": {"title": "MME<br>(lower is better)"}},
        text=[f"MME={value:.3f}" for value in values[valid]],
        hovertemplate="%{text}<extra></extra>", name="MME",
    ))
    if (~valid).any():
        invalid = points[~valid]
        traces.append(go.Scatter3d(
            x=invalid[:, 0], y=invalid[:, 1], z=invalid[:, 2],
            mode="markers",
            marker={"size": point_size, "color": "rgb(160,160,160)", "opacity": 0.5},
            text=["MME invalid"] * len(invalid),
            hovertemplate="%{text}<extra></extra>", name="invalid",
        ))
    figure = go.Figure(data=traces)
    figure.update_layout(
        title=title,
        template="plotly_dark",
        scene={"xaxis_title": "X (m)", "yaxis_title": "Y (m)", "zaxis_title": "Z (m)",
               "aspectmode": "data", "bgcolor": "rgb(20,20,20)"},
        margin={"l": 0, "r": 0, "t": 50, "b": 0},
        legend={"x": 0.01, "y": 0.99},
    )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.write_html(str(path), include_plotlyjs=plotly_js)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Input PCD or PLY point cloud")
    parser.add_argument("--mode", choices=("knn", "radius"), default="knn")
    parser.add_argument("--k", type=int, default=10, help="Neighbor count for kNN MME")
    parser.add_argument("--radius", type=float, default=0.5, help="Radius for radius MME (m)")
    parser.add_argument("--min-neighbors", type=int, default=5)
    parser.add_argument("--colormap", default="viridis")
    parser.add_argument("--percentile-clip", type=float, nargs=2, default=(2.0, 98.0))
    parser.add_argument("--point-size", type=float, default=1.0)
    parser.add_argument("--title", default=None)
    parser.add_argument("--elev", type=float, default=24.0)
    parser.add_argument("--azim", type=float, default=-60.0)
    parser.add_argument("--dpi", type=int, default=160)
    parser.add_argument("--plotly-js", choices=("cdn", "inline"), default="cdn")
    parser.add_argument("--output-png")
    parser.add_argument("--output-html")
    parser.add_argument("--output-ply")
    parser.add_argument("--show", action="store_true",
                        help="Open an interactive matplotlib 3D window")
    parser.add_argument("--open-html", action="store_true",
                        help="Open the generated Plotly HTML in the default browser")
    args = parser.parse_args(argv)
    if not any((args.output_png, args.output_html, args.output_ply, args.show)):
        parser.error("Provide at least one of --output-png, --output-html, --output-ply or --show")
    if args.open_html and not args.output_html:
        parser.error("--open-html requires --output-html")
    if args.percentile_clip[0] >= args.percentile_clip[1]:
        parser.error("--percentile-clip must have increasing values")
    global _INTERACTIVE
    _INTERACTIVE = bool(args.show)
    points = evaluation.read_point_cloud(args.input)
    values, valid = evaluation.compute_point_mme(
        points, mode=args.mode, k=args.k, radius=args.radius,
        min_neighbors=args.min_neighbors)
    if not valid.any():
        raise ValueError("No valid MME points; increase neighbors/radius")
    vmin, vmax = mme_color_range(values, valid, args.percentile_clip)
    title = args.title or f"{Path(args.input).stem} MME ({args.mode})"
    if args.output_ply:
        write_mme_ply(args.output_ply, points, values, valid, args.colormap, vmin, vmax)
    if args.output_png or args.show:
        render_png(args.output_png, points, values, valid, args.colormap, vmin, vmax,
                   point_size=args.point_size, elev=args.elev, azim=args.azim,
                   dpi=args.dpi, title=title, show=args.show)
    if args.output_html:
        render_html(args.output_html, points, values, valid, args.colormap, vmin, vmax,
                    point_size=max(args.point_size, 1.5), title=title,
                    plotly_js=args.plotly_js)
        if args.open_html:
            import webbrowser
            webbrowser.open(Path(args.output_html).resolve().as_uri())
    selected = values[valid]
    print(f"points={len(points)} valid={int(valid.sum())} "
          f"({valid.mean() * 100:.1f}%) MME mean={selected.mean():.3f} "
          f"median={np.median(selected):.3f} "
          f"p05={np.percentile(selected, 5):.3f} "
          f"p95={np.percentile(selected, 95):.3f} "
          f"color_range=[{vmin:.3f}, {vmax:.3f}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
