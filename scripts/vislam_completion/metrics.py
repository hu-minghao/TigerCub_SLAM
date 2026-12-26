"""Scoring is optional and runs only after the solver has finished."""
import numpy as np

from .inertial import connected


def source_components(data):
    """Rate-limited exposures are consecutive on the original input clock."""
    return connected(data, data.original, getattr(data, "selected", None))


def coverage(data, states):
    baseline = states is data.original
    components = source_components(data) if baseline else connected(data, states)
    available = components >= 0
    dt = np.diff(data.time[available])
    ok = (np.diff(components[available]) == 0) & (dt <= 100_000_000)
    seconds = float(dt[ok].sum() * 1e-9)
    first = np.flatnonzero(available)
    added = [s for s, anchor in zip(states, data.original) if s is not None and anchor is None]
    visual = sum(s.status == "viba_visual" for s in added)
    selected = getattr(data, "selected", np.ones(len(states), dtype=bool))
    extra = int((available & ~selected).sum())
    return dict(frames=int(available.sum()), selected=len(data.time),
                coverage_pct=100.*int(available.sum())/len(data.time),
                first_s=float((data.time[first[0]] - data.time[0])*1e-9) if len(first) else None,
                added=len(added), added_visual=visual, added_without_visual=len(added)-visual,
                added_at_selected=len(added)-extra, added_outside_selection=extra,
                continuous_s=seconds, segments=int(available.sum()-ok.sum()))


def _align(x, y):
    a, b = x.mean(axis=0), y.mean(axis=0)
    u, _, vt = np.linalg.svd((x-a).T @ (y-b))
    r = u @ np.diag([1., 1., np.linalg.det(u @ vt)]) @ vt
    return r, b-a @ r


def evaluate(data, stages):
    """Report SE(3) ATE, shared timestamps and held-out fill-only errors."""
    import evaluate_euroc as eu

    ref, gt, gt_rot = eu.read_truth(data.dataset, data.time, body=True)
    t = data.time[ref]
    if len(t) < 3:
        raise ValueError("Not enough synchronized ground truth")
    old = np.array([s is not None for s in data.original])[ref]
    # Very early failures can have one or two valid anchors. They do not
    # determine a 3-D alignment, even if the recovered trajectory later does.
    unpaired = old.sum() < 3
    gt_seg = eu.reference_segments(data.dataset, t)
    original_segments = source_components(data)[ref]
    indices = np.flatnonzero(ref)
    result = {}
    for stage, states in stages.items():
        current = [states[i] for i in indices]
        valid = np.array([s is not None for s in current])
        if not np.all(valid[old]):
            raise ValueError("Lost an input pose while scoring")
        xyz = np.array([s.p if s else np.full(3, np.nan) for s in current])
        rotation = np.array([s.r if s else np.eye(3) for s in current])
        comp = original_segments if states is data.original else connected(data, states)[ref]
        if not unpaired:
            r, p = _align(xyz[old], gt[old])
            anchor_error = 100*np.linalg.norm(xyz @ r + p - gt, axis=1)

        def score(mask, parts, holdout=False):
            if not mask.any() or (not holdout and mask.sum() < 3):
                return {"frames": int(mask.sum()), "pairs_2s": 0}
            if holdout:
                error = anchor_error[mask]
            else:
                aligned, _ = eu.trajectory_alignment(xyz[mask], gt[mask], False)
                error = 100*np.linalg.norm(aligned - gt[mask], axis=1)
            segments = np.cumsum(np.r_[0, (np.diff(parts[mask]) != 0) |
                                       (np.diff(gt_seg[mask]) != 0)])
            delta, _, _ = eu.relative_error_vectors(
                t[mask], xyz[mask], rotation[mask], gt[mask], gt_rot[mask],
                interval_ns=2_000_000_000, tolerance_ns=20_000_000, segments=segments)
            metrics = dict(frames=int(mask.sum()),
                           ate_cm=float(np.sqrt(np.mean(error**2))),
                           max_cm=float(np.max(error)), pairs_2s=len(delta))
            if len(delta):
                metrics["rpe_2s_cm"] = 100*float(np.sqrt(np.mean(np.sum(delta**2, axis=1))))
            return metrics

        if unpaired:
            # Insufficient common poses for independent held-out errors.
            result[stage] = dict(all=score(valid, comp))
            continue
        # Separate newly recovered intervals. Do not pair two isolated holes
        # or allow the new points to influence their own rigid alignment.
        new = valid & ~old
        islands = np.cumsum(np.r_[0, (np.diff(comp) != 0) | (np.diff(old) != 0)
                                   | (np.diff(indices) != 1)])
        result[stage] = dict(all=score(valid, comp), shared=score(old, original_segments),
                             added=score(new, islands, True))
    return result
