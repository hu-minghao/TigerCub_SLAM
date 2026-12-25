"""Point-cloud map quality evaluation without requiring a dense ground-truth map."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


DEFAULT_THRESHOLDS = (0.1, 0.2, 0.3, 0.5, 1.0)
DEFAULT_VOXEL_SIZES = (0.1, 0.2, 0.3, 0.5, 1.0)
DEFAULT_K_VALUES = (10, 20)
DEFAULT_MME_RADII = (0.5, 1.0)


def _parse_pcd_header(stream):
    header = {}
    line = stream.readline()
    while line:
        text = line.decode("ascii", errors="replace").strip()
        if not text or text.startswith("#"):
            line = stream.readline()
            continue
        key, *values = text.split()
        key = key.upper()
        if key == "DATA":
            header[key] = values[0].lower()
            break
        header[key] = values
        line = stream.readline()
    if "DATA" not in header or header["DATA"] not in ("ascii", "binary"):
        raise ValueError("Unsupported PCD DATA encoding")
    return header


def _read_pcd(path):
    with Path(path).open("rb") as stream:
        header = _parse_pcd_header(stream)
        fields = header["FIELDS"]
        sizes = [int(value) for value in header["SIZE"]]
        types = header["TYPE"]
        counts = [int(value) for value in header.get("COUNT", ["1"] * len(fields))]
        points = int(header["POINTS"][0])
        if len(fields) != len(sizes) or len(fields) != len(types) or len(fields) != len(counts):
            raise ValueError("Malformed PCD header")
        if header["DATA"] == "ascii":
            data = np.loadtxt(stream, dtype=np.float64, max_rows=points, ndmin=2)
            if data.shape[0] != points:
                raise ValueError("PCD point count does not match header")
            offsets = {}
            offset = 0
            for field, count in zip(fields, counts):
                offsets[field] = offset
                offset += count
            return np.column_stack([data[:, offsets[name]] for name in ("x", "y", "z")])
        dtype_fields = []
        for name, size, kind, count in zip(fields, sizes, types, counts):
            code = {"F": "f", "I": "i", "U": "u"}[kind]
            dtype_fields.append((name, f"<{code}{size}", (count,)) if count > 1 else
                                (name, f"<{code}{size}"))
        dtype = np.dtype(dtype_fields)
        raw = np.frombuffer(stream.read(dtype.itemsize * points), dtype=dtype, count=points)
        return np.column_stack([raw["x"], raw["y"], raw["z"]]).astype(np.float64)


def _ply_type(name):
    return {
        "char": "<i1", "int8": "<i1", "uchar": "<u1", "uint8": "<u1",
        "short": "<i2", "int16": "<i2", "ushort": "<u2", "uint16": "<u2",
        "int": "<i4", "int32": "<i4", "uint": "<u4", "uint32": "<u4",
        "float": "<f4", "float32": "<f4", "double": "<f8", "float64": "<f8",
    }[name]


def _read_ply(path):
    with Path(path).open("rb") as stream:
        lines = []
        while True:
            line = stream.readline()
            if not line:
                raise ValueError("PLY header is incomplete")
            text = line.decode("ascii", errors="replace").strip()
            lines.append(text)
            if text == "end_header":
                break
        fmt = None
        elements = []
        current = None
        for text in lines:
            words = text.split()
            if not words:
                continue
            if words[0] == "format":
                fmt = words[1]
            elif words[0] == "element":
                current = {"name": words[1], "count": int(words[2]), "properties": []}
                elements.append(current)
            elif words[0] == "property" and current is not None:
                if words[1] == "list":
                    current["properties"].append(("list", words[2], words[3], words[4]))
                else:
                    current["properties"].append(("scalar", words[1], words[2]))
        if fmt not in ("ascii", "binary_little_endian", "binary_big_endian"):
            raise ValueError("Unsupported PLY format")
        vertex = next((item for item in elements if item["name"] == "vertex"), None)
        if vertex is None:
            raise ValueError("PLY has no vertex element")
        props = vertex["properties"]
        names = [prop[2] for prop in props]
        if not {"x", "y", "z"}.issubset(names):
            raise ValueError("PLY vertex element lacks x/y/z")
        count = vertex["count"]
        if fmt == "ascii":
            rows = []
            while len(rows) < count:
                raw = stream.readline()
                if not raw:
                    break
                text = raw.decode("ascii", errors="replace").strip()
                if text:
                    rows.append([float(value) for value in text.split()])
            if len(rows) != count:
                raise ValueError("PLY vertex count does not match header")
            data = np.asarray(rows, dtype=np.float64)
            return np.column_stack([data[:, names.index(name)] for name in ("x", "y", "z")])
        if any(prop[0] == "list" for prop in props):
            raise ValueError("Binary PLY vertex list properties are unsupported")
        endian = "<" if fmt == "binary_little_endian" else ">"
        dtype = np.dtype([
            (prop[2], endian + _ply_type(prop[1])[1:]) for prop in props
        ])
        if elements[0]["name"] != "vertex":
            raise ValueError("Vertex element must be first in binary PLY")
        raw = np.frombuffer(stream.read(dtype.itemsize * count), dtype=dtype, count=count)
        return np.column_stack([raw["x"], raw["y"], raw["z"]]).astype(np.float64)


def read_point_cloud(path):
    suffix = Path(path).suffix.lower()
    if suffix == ".pcd":
        points = _read_pcd(path)
    elif suffix == ".ply":
        points = _read_ply(path)
    else:
        raise ValueError(f"Unsupported point cloud format: {suffix}")
    if points.ndim != 2 or points.shape[1] != 3 or len(points) == 0:
        raise ValueError("Point cloud must contain at least one xyz point")
    if not np.isfinite(points).all():
        raise ValueError("Point cloud contains non-finite coordinates")
    return np.asarray(points, dtype=np.float64)


def write_point_cloud_ply(path, points):
    points = np.asarray(points, dtype=np.float32)
    header = ("ply\nformat binary_little_endian 1.0\n"
              f"element vertex {len(points)}\n"
              "property float x\nproperty float y\nproperty float z\n"
              "end_header\n")
    with Path(path).open("wb") as stream:
        stream.write(header.encode("ascii"))
        stream.write(points.astype("<f4").tobytes())


def _summary(values):
    values = np.asarray(values, dtype=np.float64)
    if len(values) == 0:
        return {"samples": 0}
    return {
        "samples": int(len(values)),
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "rmse": float(np.sqrt(np.mean(values ** 2))),
        "p90": float(np.percentile(values, 90)),
        "p95": float(np.percentile(values, 95)),
        "max": float(values.max()),
    }


def compute_point_mme(points, mode="knn", k=10, radius=0.5, min_neighbors=5,
                      tree=None, knn_indices=None, neighborhoods=None):
    points = np.asarray(points, dtype=np.float64)
    values = np.full(len(points), np.nan, dtype=np.float64)
    if mode == "knn":
        if len(points) <= k:
            raise ValueError("Point cloud has too few points for the requested k")
        if knn_indices is not None and knn_indices.shape[1] >= k:
            indices = knn_indices[:, :k]
        else:
            if tree is None:
                tree = cKDTree(points)
            indices = tree.query(points, k=k + 1, workers=-1)[1][:, 1:]
        neighbors = points[indices]
        centered = neighbors - neighbors.mean(axis=1, keepdims=True)
        covariance = np.einsum("nij,nik->njk", centered, centered) / (k - 1)
        determinant = np.linalg.det(covariance)
        valid = determinant > 1e-18
        values[valid] = 0.5 * np.log((2.0 * np.pi * np.e) ** 3 * determinant[valid])
        return values, valid
    if mode != "radius":
        raise ValueError("MME mode must be 'knn' or 'radius'")
    if radius <= 0:
        raise ValueError("MME radius must be positive")
    if neighborhoods is None:
        if tree is None:
            tree = cKDTree(points)
        neighborhoods = tree.query_ball_point(points, radius, workers=-1)
    n_points = len(points)
    covariances = np.zeros((n_points, 3, 3), dtype=np.float64)
    has_covariance = np.zeros(n_points, dtype=bool)
    for index, neighbors in enumerate(neighborhoods):
        count = len(neighbors) - 1
        if count < min_neighbors:
            continue
        # Shifting by points[index] makes the self-term (j == index) zero,
        # so we avoid filtering out `index` in Python while keeping precision.
        shifted = points[neighbors] - points[index]
        mean_shifted = shifted.sum(axis=0) / count
        covariances[index] = (
            shifted.T @ shifted - count * (mean_shifted[:, None] * mean_shifted[None, :])
        ) / (count - 1)
        has_covariance[index] = True
    if has_covariance.any():
        candidate_indices = np.flatnonzero(has_covariance)
        determinants = np.linalg.det(covariances[candidate_indices])
        good = determinants > 1e-18
        valid_indices = candidate_indices[good]
        values[valid_indices] = 0.5 * np.log(
            (2.0 * np.pi * np.e) ** 3 * determinants[good])
    return values, np.isfinite(values)


def _mme_summary(values, valid):
    if not valid.any():
        return {"mean": None, "median": None, "valid_fraction": 0.0}
    selected = values[valid]
    return {
        "mean": float(selected.mean()),
        "median": float(np.median(selected)),
        "valid_fraction": float(valid.mean()),
    }


def compute_local_metrics(points, k_values=DEFAULT_K_VALUES,
                          mme_radii=DEFAULT_MME_RADII, sor_k=10):
    points = np.asarray(points, dtype=np.float64)
    tree = cKDTree(points)
    valid_ks = [int(k) for k in k_values if len(points) > k]
    max_query_k = max([1, int(sor_k)] + valid_ks)
    max_query_k = min(max_query_k, len(points) - 1)
    distances, indices = tree.query(points, k=max_query_k + 1, workers=-1)
    nearest = distances[:, 1]
    self_spacing = {
        "mean": float(nearest.mean()),
        "median": float(np.median(nearest)),
        "p90": float(np.percentile(nearest, 90)),
        "p95": float(np.percentile(nearest, 95)),
    }
    neighbor_distances = distances[:, 1:sor_k + 1]
    mean_neighbor = neighbor_distances.mean(axis=1)
    threshold = mean_neighbor.mean() + 3.0 * mean_neighbor.std()
    outliers = mean_neighbor > threshold
    knn_only_indices = indices[:, 1:]
    mme_knn = {}
    for k in k_values:
        if len(points) <= k:
            continue
        values, valid = compute_point_mme(
            points, mode="knn", k=k, tree=tree, knn_indices=knn_only_indices)
        if not valid.any():
            continue
        mme_knn[str(k)] = _mme_summary(values, valid)
    mme_radius = {}
    for radius in mme_radii:
        neighborhoods = tree.query_ball_point(points, radius, workers=-1)
        values, valid = compute_point_mme(
            points, mode="radius", radius=radius, tree=tree,
            neighborhoods=neighborhoods)
        item = _mme_summary(values, valid)
        item["neighbors_mean"] = float(np.mean([len(nb) for nb in neighborhoods]))
        mme_radius[str(radius)] = item
    counts = {}
    for size in DEFAULT_VOXEL_SIZES:
        voxels = np.floor(points / size).astype(np.int64)
        unique, counts_per_voxel = np.unique(voxels, axis=0, return_counts=True)
        counts[str(size)] = {
            "occupied_voxels": int(len(unique)),
            "points_per_voxel_mean": float(counts_per_voxel.mean()),
            "points_per_voxel_median": float(np.median(counts_per_voxel)),
        }
    return {
        "point_count": int(len(points)),
        "bounds_min": [float(value) for value in points.min(axis=0)],
        "bounds_max": [float(value) for value in points.max(axis=0)],
        "self_nearest_neighbor": self_spacing,
        "sor_outlier": {
            "k": int(sor_k),
            "mean_neighbor_distance": float(mean_neighbor.mean()),
            "std_neighbor_distance": float(mean_neighbor.std()),
            "threshold": float(threshold),
            "outlier_ratio_percent": float(outliers.mean() * 100.0),
        },
        "mme_knn": mme_knn,
        "mme_radius": mme_radius,
        "voxels": counts,
    }


def compute_pair_metrics(reference, candidate, thresholds=DEFAULT_THRESHOLDS,
                         voxel_sizes=DEFAULT_VOXEL_SIZES):
    reference = np.asarray(reference, dtype=np.float64)
    candidate = np.asarray(candidate, dtype=np.float64)
    reference_tree = cKDTree(reference)
    candidate_tree = cKDTree(candidate)
    ref_to_candidate = candidate_tree.query(reference, k=1)[0]
    candidate_to_reference = reference_tree.query(candidate, k=1)[0]
    directional = {}
    for name, distances in (("reference_to_candidate", ref_to_candidate),
                            ("candidate_to_reference", candidate_to_reference)):
        item = _summary(distances)
        item["within_threshold_percent"] = {
            str(threshold): float((distances <= threshold).mean() * 100.0)
            for threshold in thresholds
        }
        directional[name] = item
    voxel_overlap = {}
    for size in voxel_sizes:
        ref_voxels = set(map(tuple, np.floor(reference / size).astype(np.int64)))
        cand_voxels = set(map(tuple, np.floor(candidate / size).astype(np.int64)))
        intersection = len(ref_voxels & cand_voxels)
        precision = intersection / len(cand_voxels) if cand_voxels else 0.0
        recall = intersection / len(ref_voxels) if ref_voxels else 0.0
        f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
        voxel_overlap[str(size)] = {
            "reference_voxels": len(ref_voxels),
            "candidate_voxels": len(cand_voxels),
            "intersection": intersection,
            "precision_percent": float(precision * 100.0),
            "recall_percent": float(recall * 100.0),
            "f1_percent": float(f1 * 100.0),
            "jaccard_percent": float(intersection / len(ref_voxels | cand_voxels) * 100.0),
        }
    return {
        "directional": directional,
        "chamfer_symmetric": float(ref_to_candidate.mean() + candidate_to_reference.mean()),
        "average_hausdorff": float(max(ref_to_candidate.mean(), candidate_to_reference.mean())),
        "voxel_overlap": voxel_overlap,
    }


def _voxel_gaussian_model(points, voxel_size, cov_shrinkage):
    points = np.asarray(points, dtype=np.float64)
    keys = np.floor(points / voxel_size).astype(np.int64)
    unique, inverse = np.unique(keys, axis=0, return_inverse=True)
    count = np.bincount(inverse, minlength=len(unique)).astype(np.float64)
    sums = np.column_stack([
        np.bincount(inverse, weights=points[:, axis], minlength=len(unique))
        for axis in range(3)
    ])
    means = sums / count[:, None]
    moments = {}
    for i, j, name in ((0, 0, "xx"), (1, 1, "yy"), (2, 2, "zz"),
                       (0, 1, "xy"), (0, 2, "xz"), (1, 2, "yz")):
        moments[name] = np.bincount(
            inverse, weights=points[:, i] * points[:, j], minlength=len(unique)) / count
    pop_cov = np.zeros((len(unique), 3, 3), dtype=np.float64)
    pop_cov[:, 0, 0] = moments["xx"] - means[:, 0] ** 2
    pop_cov[:, 1, 1] = moments["yy"] - means[:, 1] ** 2
    pop_cov[:, 2, 2] = moments["zz"] - means[:, 2] ** 2
    pop_cov[:, 0, 1] = pop_cov[:, 1, 0] = moments["xy"] - means[:, 0] * means[:, 1]
    pop_cov[:, 0, 2] = pop_cov[:, 2, 0] = moments["xz"] - means[:, 0] * means[:, 2]
    pop_cov[:, 1, 2] = pop_cov[:, 2, 1] = moments["yz"] - means[:, 1] * means[:, 2]
    sample_scale = np.where(count > 1, count / np.maximum(count - 1, 1), 0.0)
    cov = pop_cov * sample_scale[:, None, None]
    prior_var = voxel_size ** 2 / 12.0
    cov = (1.0 - cov_shrinkage) * cov + cov_shrinkage * prior_var * np.eye(3)[None, :, :]
    cov += 1e-9 * np.eye(3)[None, :, :]
    return {"keys": unique, "centers": means, "counts": count, "covariances": cov}


def _w2_gaussian_batch(mu1, mu2, cov1, cov2):
    if len(mu1) == 0:
        return np.zeros(0, dtype=np.float64)
    eigvals, eigvecs = np.linalg.eigh(cov1)
    sqrt_eig = np.sqrt(np.clip(eigvals, 0.0, None))
    sqrt_cov1 = np.einsum("nij,nj,nkj->nik", eigvecs, sqrt_eig, eigvecs)
    middle = sqrt_cov1 @ cov2 @ sqrt_cov1
    middle = 0.5 * (middle + np.swapaxes(middle, 1, 2))
    middle_eig = np.linalg.eigvalsh(middle)
    trace_sqrt = np.sqrt(np.clip(middle_eig, 0.0, None)).sum(axis=1)
    mu_term = ((mu1 - mu2) ** 2).sum(axis=1)
    trace_term = (np.trace(cov1, axis1=1, axis2=2) +
                  np.trace(cov2, axis1=1, axis2=2) - 2.0 * trace_sqrt)
    return np.sqrt(np.clip(mu_term + trace_term, 0.0, None))


def _point_set_summaries(centers, mme_k, sor_k=10):
    count = len(centers)
    if count < 4:
        return {"mme_mean": None, "mme_median": None, "outlier_percent": 0.0}
    k = min(int(mme_k), count - 1)
    values, valid = compute_point_mme(centers, mode="knn", k=k)
    mme = None
    mme_median = None
    if valid.any():
        mme = float(values[valid].mean())
        mme_median = float(np.median(values[valid]))
    tree = cKDTree(centers)
    kk = min(int(sor_k), count - 1)
    distances = tree.query(centers, k=kk + 1)[0][:, 1:]
    mean_neighbor = distances.mean(axis=1)
    threshold = mean_neighbor.mean() + 3.0 * mean_neighbor.std()
    outlier_percent = float((mean_neighbor > threshold).mean() * 100.0)
    return {"mme_mean": mme, "mme_median": mme_median,
            "mme_k": int(k), "outlier_percent": outlier_percent}


def _scs_score(centers, errors, radius):
    if len(centers) < 3 or len(errors) != len(centers):
        return None
    tree = cKDTree(centers)
    neighborhoods = tree.query_ball_point(centers, radius)
    values = []
    for index, neighbors in enumerate(neighborhoods):
        if len(neighbors) < 2:
            continue
        local = errors[neighbors]
        mean_value = float(local.mean())
        if mean_value <= 1e-12:
            continue
        values.append(float(local.std() / mean_value))
    return float(np.mean(values)) if values else None


def compute_density_normalized_comparison(
        reference, candidate, reference_name="reference",
        candidate_name="candidate", voxel_size=0.5, match_radius_factor=1.5,
        covariance_shrinkage=0.8, mme_k=10, scs_radius_factor=2.0,
        neighbor_radius_factor=2.0, min_neighbors=2, return_details=False):
    """Compare maps with different point counts using voxelized MapEval metrics."""
    if voxel_size <= 0 or match_radius_factor <= 0:
        raise ValueError("Voxel size and match radius factor must be positive")
    if not 0.0 <= covariance_shrinkage <= 1.0:
        raise ValueError("covariance_shrinkage must be in [0, 1]")
    ref = _voxel_gaussian_model(reference, voxel_size, covariance_shrinkage)
    cand = _voxel_gaussian_model(candidate, voxel_size, covariance_shrinkage)
    match_radius = voxel_size * match_radius_factor
    neighbor_radius = voxel_size * neighbor_radius_factor

    def reliable_mask(model):
        tree = cKDTree(model["centers"])
        neighborhoods = tree.query_ball_point(model["centers"], neighbor_radius)
        neighbor_counts = np.array([len(item) - 1 for item in neighborhoods])
        mask = neighbor_counts >= int(min_neighbors)
        if not mask.any():
            mask = np.ones(len(model["centers"]), dtype=bool)
        return mask

    ref_reliable = reliable_mask(ref)
    cand_reliable = reliable_mask(cand)
    ref_centers = ref["centers"][ref_reliable]
    ref_covs = ref["covariances"][ref_reliable]
    ref_keys_good = ref["keys"][ref_reliable]
    cand_centers = cand["centers"][cand_reliable]
    cand_covs = cand["covariances"][cand_reliable]
    cand_keys_good = cand["keys"][cand_reliable]
    ref_tree = cKDTree(ref_centers)
    cand_tree = cKDTree(cand_centers)
    dist_rc, idx_rc = cand_tree.query(ref_centers, k=1)
    dist_cr, idx_cr = ref_tree.query(cand_centers, k=1)
    matched_rc = dist_rc <= match_radius
    matched_cr = dist_cr <= match_radius
    union_keys = np.unique(np.vstack((ref_keys_good, cand_keys_good)), axis=0)
    coverage_ref = float(len(ref_keys_good) / len(union_keys))
    coverage_cand = float(len(cand_keys_good) / len(union_keys))
    support_ref = float(matched_rc.mean())
    support_cand = float(matched_cr.mean())
    support_f1 = (2.0 * support_ref * support_cand / (support_ref + support_cand)
                  if support_ref + support_cand > 0 else 0.0)

    ref_summary = _point_set_summaries(ref_centers, mme_k)
    cand_summary = _point_set_summaries(cand_centers, mme_k)

    w_rc = _w2_gaussian_batch(
        ref_centers[matched_rc], cand_centers[idx_rc[matched_rc]],
        ref_covs[matched_rc], cand_covs[idx_rc[matched_rc]])
    w_cr = _w2_gaussian_batch(
        cand_centers[matched_cr], ref_centers[idx_cr[matched_cr]],
        cand_covs[matched_cr], ref_covs[idx_cr[matched_cr]])
    all_w = np.concatenate([w_rc, w_cr]) if len(w_rc) + len(w_cr) else np.zeros(0)
    awd = float(all_w.mean()) if len(all_w) else None
    awd_p95 = float(np.percentile(all_w, 95)) if len(all_w) else None
    scs_rc = _scs_score(ref_centers[matched_rc], w_rc,
                        scs_radius_factor * voxel_size)
    scs_cr = _scs_score(cand_centers[matched_cr], w_cr,
                        scs_radius_factor * voxel_size)
    scs_values = [value for value in (scs_rc, scs_cr) if value is not None]
    scs = float(np.mean(scs_values)) if scs_values else None
    isolated_ref = float((1.0 - ref_reliable.mean()) * 100.0)
    isolated_cand = float((1.0 - cand_reliable.mean()) * 100.0)

    ref_map = {
        "name": reference_name,
        "point_count": int(len(reference)),
        "occupied_voxels": int(len(ref["keys"])),
        "reliable_voxels": int(ref_reliable.sum()),
        "points_per_voxel_mean": float(ref["counts"].mean()),
        "coverage_union_fraction": coverage_ref,
        "coverage_union_percent": coverage_ref * 100.0,
        "cross_support_fraction": support_ref,
        "cross_support_percent": support_ref * 100.0,
        "isolated_voxel_percent": isolated_ref,
        "mme_balanced_mean": ref_summary["mme_mean"],
        "mme_balanced_median": ref_summary["mme_median"],
        "voxel_outlier_percent": ref_summary["outlier_percent"],
    }
    cand_map = {
        "name": candidate_name,
        "point_count": int(len(candidate)),
        "occupied_voxels": int(len(cand["keys"])),
        "reliable_voxels": int(cand_reliable.sum()),
        "points_per_voxel_mean": float(cand["counts"].mean()),
        "coverage_union_fraction": coverage_cand,
        "coverage_union_percent": coverage_cand * 100.0,
        "cross_support_fraction": support_cand,
        "cross_support_percent": support_cand * 100.0,
        "isolated_voxel_percent": isolated_cand,
        "mme_balanced_mean": cand_summary["mme_mean"],
        "mme_balanced_median": cand_summary["mme_median"],
        "voxel_outlier_percent": cand_summary["outlier_percent"],
    }
    pairwise = {
        "match_radius_m": float(match_radius),
        "voxel_support_f1_percent": float(support_f1 * 100.0),
        "awd_shared_mean_m": awd,
        "awd_shared_p95_m": awd_p95,
        "scs": scs,
        "voxel_chamfer_symmetric_m": float(dist_rc.mean() + dist_cr.mean()),
        "voxel_ahd_m": float(max(dist_rc.mean(), dist_cr.mean())),
        "matched_reference_percent": float(support_ref * 100.0),
        "matched_candidate_percent": float(support_cand * 100.0),
    }

    metric_specs = [
        ("coverage_union", "coverage_union_fraction", True, 0.02, 0.35),
        ("cross_support", "cross_support_fraction", True, 0.02, 0.20),
        ("mme_balanced", "mme_balanced_mean", False, None, 0.25),
        ("isolated_voxels", "isolated_voxel_percent", False, 0.5, 0.20),
    ]
    comparison = {}
    weighted_advantage = 0.0
    for key, field, higher_better, absolute_tolerance, weight in metric_specs:
        a = ref_map[field]
        b = cand_map[field]
        if a is None or b is None:
            comparison[key] = {"reference": a, "candidate": b,
                               "decision": "tie", "weight": weight}
            continue
        if field == "mme_balanced_mean":
            tolerance = max(0.05 * max(abs(a), abs(b)), 0.01)
        else:
            tolerance = absolute_tolerance if absolute_tolerance is not None else 0.0
        scale = max(abs(float(a)), abs(float(b)), 1e-12)
        if abs(a - b) <= tolerance:
            decision = "tie"
            advantage = 0.0
        elif (a > b) == higher_better:
            decision = reference_name
            advantage = min(1.0, abs(float(a) - float(b)) / scale)
        else:
            decision = candidate_name
            advantage = -min(1.0, abs(float(a) - float(b)) / scale)
        weighted_advantage += weight * advantage
        comparison[key] = {
            "reference": float(a), "candidate": float(b),
            "better": decision, "weight": weight,
            "higher_is_better": bool(higher_better),
            "tolerance": float(tolerance),
            "relative_advantage_reference": float(advantage),
        }
    score_ref = 0.5 + 0.5 * weighted_advantage
    score_cand = 1.0 - score_ref
    if score_ref - score_cand > 0.03:
        winner = reference_name
        winner_key = "reference"
    elif score_cand - score_ref > 0.03:
        winner = candidate_name
        winner_key = "candidate"
    else:
        winner = "tie"
        winner_key = "tie"
    ranking = {
        "method": "Density-normalized voxel MapEval comparison",
        "weights": {"coverage_union": 0.35, "cross_support": 0.20,
                    "mme_balanced": 0.25, "isolated_voxels": 0.20},
        "score_reference": float(score_ref), "score_candidate": float(score_cand),
        "winner": winner, "winner_key": winner_key,
        "winner_margin_threshold": 0.03,
        "metrics": comparison,
        "interpretation": "Higher coverage/support and lower balanced MME/outlier are better; point count per voxel is not rewarded.",
    }
    result = {
        "settings": {
            "voxel_size_m": float(voxel_size),
            "match_radius_m": float(match_radius),
            "match_radius_factor": float(match_radius_factor),
            "covariance_shrinkage": float(covariance_shrinkage),
            "mme_k": int(mme_k),
            "scs_radius_m": float(scs_radius_factor * voxel_size),
            "neighbor_radius_m": float(neighbor_radius),
            "min_neighbors": int(min_neighbors),
        },
        "reference": ref_map,
        "candidate": cand_map,
        "pairwise": pairwise,
        "ranking": ranking,
    }
    if return_details:
        ref_classes = np.ones(len(ref["keys"]), dtype=np.int64)  # 0 supported, 1 unique, 2 isolated
        ref_classes[~ref_reliable] = 2
        reliable_ref_indices = np.flatnonzero(ref_reliable)
        ref_classes[reliable_ref_indices[matched_rc]] = 0
        cand_classes = np.ones(len(cand["keys"]), dtype=np.int64)
        cand_classes[~cand_reliable] = 2
        reliable_cand_indices = np.flatnonzero(cand_reliable)
        cand_classes[reliable_cand_indices[matched_cr]] = 0
        result["voxel_details"] = {
            "class_names": ["supported", "unique_reliable", "isolated"],
            "reference": {"centers": ref["centers"], "classes": ref_classes},
            "candidate": {"centers": cand["centers"], "classes": cand_classes},
        }
    return result


def evaluate_maps(reference, candidate=None, reference_name="reference",
                  candidate_name="candidate", thresholds=DEFAULT_THRESHOLDS,
                  voxel_sizes=DEFAULT_VOXEL_SIZES, k_values=DEFAULT_K_VALUES,
                  mme_radii=DEFAULT_MME_RADII, density_voxel_size=0.5,
                  density_match_factor=1.5, density_cov_shrinkage=0.8,
                  density_mme_k=10, density_neighbor_radius_factor=2.0,
                  density_min_neighbors=2):
    result = {
        "metric_notes": {
            "mme": "Mean local Gaussian differential entropy; lower means more compact/local consistency.",
            "sor_outlier": "Fraction of points whose mean distance to k nearest neighbors exceeds mean + 3 std.",
            "voxel_precision": "Candidate occupied voxels also occupied by reference.",
            "voxel_recall": "Reference occupied voxels also occupied by candidate.",
            "chamfer_symmetric": "Mean reference-to-candidate nearest distance + mean candidate-to-reference nearest distance.",
            "alignment": "Inputs must already share a rigid SE(3) frame; no scale estimation is performed.",
        },
        "reference": {"name": reference_name, **compute_local_metrics(
            reference, k_values=k_values, mme_radii=mme_radii)},
    }
    if candidate is not None:
        result["candidate"] = {"name": candidate_name, **compute_local_metrics(
            candidate, k_values=k_values, mme_radii=mme_radii)}
        result["pairwise"] = compute_pair_metrics(
            reference, candidate, thresholds=thresholds, voxel_sizes=voxel_sizes)
        result["density_normalized"] = compute_density_normalized_comparison(
            reference, candidate, reference_name, candidate_name,
            voxel_size=density_voxel_size, match_radius_factor=density_match_factor,
            covariance_shrinkage=density_cov_shrinkage, mme_k=density_mme_k,
            neighbor_radius_factor=density_neighbor_radius_factor,
            min_neighbors=density_min_neighbors)
    return result


def render_markdown(result):
    lines = ["# Map quality evaluation", ""]
    names = [result["reference"]]
    if "candidate" in result:
        names.append(result["candidate"])
    lines += ["| Metric | " + " | ".join(item["name"] for item in names) + " |",
              "|---|" + "|".join("---:" for _ in names) + "|"]
    lines.append("| Points | " + " | ".join(str(item["point_count"]) for item in names) + " |")
    lines.append("| Self NN median (m) | " + " | ".join(
        f"{item['self_nearest_neighbor']['median']:.4f}" for item in names) + " |")
    lines.append("| Self NN mean (m) | " + " | ".join(
        f"{item['self_nearest_neighbor']['mean']:.4f}" for item in names) + " |")
    lines.append("| SOR outliers (%) | " + " | ".join(
        f"{item['sor_outlier']['outlier_ratio_percent']:.2f}" for item in names) + " |")
    for k in sorted({key for item in names for key in item["mme_knn"]}, key=int):
        lines.append(f"| MME kNN k={k} | " + " | ".join(
            f"{item['mme_knn'][k]['mean']:.3f}" if k in item["mme_knn"] else "-"
            for item in names) + " |")
    for radius in sorted({key for item in names for key in item["mme_radius"]}, key=float):
        lines.append(f"| MME radius {radius}m | " + " | ".join(
            f"{item['mme_radius'][radius]['mean']:.3f}"
            if item["mme_radius"][radius]["mean"] is not None else "-"
            for item in names) + " |")
    if "pairwise" in result:
        pair = result["pairwise"]
        lines += ["", "## Pairwise consistency", "",
                  "| Direction | Mean | Median | RMSE | P90 | P95 |",
                  "|---|---:|---:|---:|---:|---:|"]
        for key in ("reference_to_candidate", "candidate_to_reference"):
            item = pair["directional"][key]
            lines.append(f"| {key} | {item['mean']:.4f} | {item['median']:.4f} | "
                         f"{item['rmse']:.4f} | {item['p90']:.4f} | {item['p95']:.4f} |")
        lines += ["", f"Symmetric Chamfer: {pair['chamfer_symmetric']:.4f} m; "
                      f"Average Hausdorff: {pair['average_hausdorff']:.4f} m", "",
                  "| Voxel size (m) | Precision (%) | Recall (%) | F1 (%) |",
                  "|---:|---:|---:|---:|"]
        for size, item in pair["voxel_overlap"].items():
            lines.append(f"| {size} | {item['precision_percent']:.1f} | "
                         f"{item['recall_percent']:.1f} | {item['f1_percent']:.1f} |")
    if "density_normalized" in result:
        dn = result["density_normalized"]
        lines += ["", "## Density-normalized MapEval comparison", "",
                  f"Voxel size: {dn['settings']['voxel_size_m']} m; "
                  f"match radius: {dn['settings']['match_radius_m']} m; "
                  f"covariance shrinkage: {dn['settings']['covariance_shrinkage']}", "",
                  "| Metric | " + " | ".join([dn['reference']['name'], dn['candidate']['name']]) + " | Better |",
                  "|---|---:|---:|---|"]
        comparisons = dn["ranking"]["metrics"]
        rows = [
            ("Points", "point_count", "point_count"),
            ("Occupied voxels", "occupied_voxels", "occupied_voxels"),
            ("Points / voxel", "points_per_voxel_mean", "points_per_voxel_mean"),
            ("Coverage of union (%)", "coverage_union_percent", "coverage_union"),
            ("Cross-map support (%)", "cross_support_percent", "cross_support"),
            ("Balanced MME (lower better)", "mme_balanced_mean", "mme_balanced"),
            ("Isolated voxels (%)", "isolated_voxel_percent", "isolated_voxels"),
            ("Voxel SOR outlier (%)", "voxel_outlier_percent", ""),
        ]
        for label, field, key in rows:
            rv = dn["reference"][field]
            cv = dn["candidate"][field]
            if rv is None or cv is None:
                rv_s = cv_s = "-"
            elif isinstance(rv, int):
                rv_s, cv_s = str(rv), str(cv)
            else:
                rv_s, cv_s = f"{rv:.3f}", f"{cv:.3f}"
            if not key or key not in comparisons:
                better = "-"
            else:
                item = comparisons[key]
                better = item.get("better", item.get("decision", "-"))
            lines.append(f"| {label} | {rv_s} | {cv_s} | {better} |")
        pair_dn = dn["pairwise"]
        lines += ["", f"Tolerant voxel support F1: {pair_dn['voxel_support_f1_percent']:.1f}%; "
                      f"shared AWD (mean): {pair_dn['awd_shared_mean_m']:.4f} m; "
                      f"SCS: {pair_dn['scs']:.4f}" if pair_dn['scs'] is not None
                      else f"Tolerant voxel support F1: {pair_dn['voxel_support_f1_percent']:.1f}%; "
                           f"shared AWD (mean): {pair_dn['awd_shared_mean_m']:.4f} m",
                  "", f"Ranking winner: **{dn['ranking']['winner']}** "
                      f"(reference score {dn['ranking']['score_reference']:.2f}, "
                      f"candidate score {dn['ranking']['score_candidate']:.2f})"]
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("map", nargs="?",
                        help="Single PCD/PLY map or run directory (shorthand for --reference)")
    parser.add_argument("trajectory_positional", nargs="?",
                        help="Optional TUM/CSV trajectory to overlay in the interactive view")
    parser.add_argument("--reference", help="Reference PCD/PLY map or run directory")
    parser.add_argument("--trajectory",
                        help="Trajectory file (TUM/CSV) to overlay; auto-detected for a run directory")
    parser.add_argument("--candidate", help="Candidate PCD/PLY map, already SE(3)-aligned")
    parser.add_argument("--reference-name", default="reference")
    parser.add_argument("--candidate-name", default="candidate")
    parser.add_argument("--output-json", help="Write JSON metrics to this path")
    parser.add_argument("--output-markdown", help="Write Markdown summary to this path")
    parser.add_argument("--show", dest="show", action="store_true", default=None,
                        help="Show interactive MME visualization after evaluation (default for a single map)")
    parser.add_argument("--no-show", dest="show", action="store_false",
                        help="Disable the interactive visualization window")
    parser.add_argument("--mme-threshold", type=float, default=None,
                        help="Initial MME threshold for the interactive window (default -4.0)")
    parser.add_argument("--interactive-max-points", type=int, default=6000,
                        help="Max points rendered in the interactive window (0 = all)")
    parser.add_argument("--point-size", type=float, default=2.0,
                        help="Point size in the interactive window")
    parser.add_argument("--colormap", default="viridis",
                        help="Colormap for the interactive MME view")
    parser.add_argument("--percentile-clip", type=float, nargs=2, default=(2.0, 98.0),
                        help="Percentile color clip for the interactive MME view")
    parser.add_argument("--elev", type=float, default=24.0)
    parser.add_argument("--azim", type=float, default=-60.0)
    parser.add_argument("--density-voxel-size", type=float, default=0.5,
                        help="Voxel size in meters for density-normalized comparison")
    parser.add_argument("--density-match-factor", type=float, default=1.5,
                        help="Cross-map support match radius = factor * voxel size")
    parser.add_argument("--density-cov-shrinkage", type=float, default=0.8,
                        help="Shrinkage towards isotropic voxel covariance (0..1)")
    parser.add_argument("--density-mme-k", type=int, default=10,
                        help="kNN count for balanced MME on voxel centroids")
    parser.add_argument("--density-neighbor-radius-factor", type=float, default=2.0,
                        help="Same-map voxel neighborhood radius for isolated filtering")
    parser.add_argument("--density-min-neighbors", type=int, default=2,
                        help="Minimum same-map neighbors required to keep a voxel")
    args = parser.parse_args(argv)
    if args.map and args.reference:
        parser.error("provide either a positional map or --reference, not both")
    reference_path = args.reference or args.map
    if not reference_path:
        parser.error("provide a map path or --reference (optional --candidate for pairwise comparison)")
    trajectory_input = args.trajectory or args.trajectory_positional
    from map_quality import compare_mme as compare_tool
    try:
        reference_path, trajectory_path = compare_tool.resolve_map_and_trajectory(
            reference_path, trajectory_input)
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))
    reference = read_point_cloud(reference_path)
    candidate = read_point_cloud(args.candidate) if args.candidate else None
    result = evaluate_maps(
        reference, candidate, args.reference_name, args.candidate_name,
        density_voxel_size=args.density_voxel_size,
        density_match_factor=args.density_match_factor,
        density_cov_shrinkage=args.density_cov_shrinkage,
        density_mme_k=args.density_mme_k,
        density_neighbor_radius_factor=args.density_neighbor_radius_factor,
        density_min_neighbors=args.density_min_neighbors)
    result["inputs"] = {"reference": Path(reference_path).name,
                        "candidate": Path(args.candidate).name if args.candidate else None}
    if trajectory_path is not None and candidate is None:
        result["inputs"]["trajectory"] = trajectory_path.name
    if args.output_json:
        path = Path(args.output_json)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, indent=2) + "\n")
    if args.output_markdown:
        path = Path(args.output_markdown)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(render_markdown(result))
    print(render_markdown(result), end="")
    show = (candidate is None) if args.show is None else bool(args.show)
    if show:
        if candidate is not None:
            parser.error("--show supports a single map; omit --candidate or use density_compare.py")
        from types import SimpleNamespace
        from map_quality import compare_mme as compare_tool
        max_k = min(30, max(10, len(reference) - 1))
        tree = cKDTree(reference)
        knn_indices = tree.query(reference, k=max_k + 1, workers=-1)[1][:, 1:]
        values, valid = compute_point_mme(
            reference, mode="knn", k=10, tree=tree, knn_indices=knn_indices)
        if not valid.any():
            parser.error("no valid MME points to visualize")
        selected = values[valid]
        voxel_size = float(args.density_voxel_size)
        voxel_keys = np.floor(reference / voxel_size).astype(np.int64)
        ref_stats = result["reference"]
        raw_input_path = Path(args.reference or args.map)
        resolved_ref = Path(reference_path).resolve()
        if args.reference_name != "reference":
            display_label = args.reference_name
        elif raw_input_path.is_dir():
            display_label = raw_input_path.resolve().name
        elif resolved_ref.stem.lower() in ("points", "map") and resolved_ref.parent.name:
            display_label = resolved_ref.parent.name
        else:
            display_label = resolved_ref.stem
        entry = {
            "points": reference,
            "values": values,
            "valid": valid,
            "knn_indices": knn_indices,
            "stats": {
                "label": display_label,
                "input": Path(reference_path).name,
                "point_count": int(len(reference)),
                "bounds_min": ref_stats["bounds_min"],
                "bounds_max": ref_stats["bounds_max"],
                "self_nearest_neighbor_median": ref_stats["self_nearest_neighbor"]["median"],
                "self_nearest_neighbor_mean": ref_stats["self_nearest_neighbor"]["mean"],
                "sor_outlier_percent": ref_stats["sor_outlier"]["outlier_ratio_percent"],
                "occupied_voxels": int(len(np.unique(voxel_keys, axis=0))),
                "mme": {
                    "valid_points": int(valid.sum()),
                    "valid_percent": float(valid.mean() * 100.0),
                    "mean": float(selected.mean()),
                    "median": float(np.median(selected)),
                    "p05": float(np.percentile(selected, 5)),
                    "p95": float(np.percentile(selected, 95)),
                },
            },
        }
        if trajectory_path is not None:
            try:
                trajectory_data = compare_tool.load_trajectory_data(trajectory_path)
            except Exception as exc:
                parser.error(f"Failed to load trajectory {trajectory_path}: {exc}")
            if len(trajectory_data["positions"]) == 0:
                parser.error(f"Trajectory has no valid positions: {trajectory_path}")
            entry["trajectory"] = {
                "positions": trajectory_data["positions"],
                "quaternions": trajectory_data["quaternions"],
                "name": trajectory_path.name,
                "source": str(trajectory_path),
            }
        visual_args = SimpleNamespace(
            mode="knn", k=10, radius=0.5, min_neighbors=5,
            voxel_size=voxel_size, colormap=args.colormap,
            percentile_clip=tuple(args.percentile_clip),
            mme_threshold=args.mme_threshold, point_size=args.point_size,
            elev=args.elev, azim=args.azim,
            interactive_max_points=args.interactive_max_points,
        )
        compare_tool.viz._INTERACTIVE = True
        compare_tool.render_interactive_mme(entry, visual_args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
