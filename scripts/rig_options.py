"""Shared online-rig CLI. Import the optional numerical code only when enabled."""

MEDIAN = {
    "baseline_test": (str, "Main baseline validation, joint (default) or metric (experimental)"),
    "window_frames": (int, "Retained 15 Hz images per camera, 38..90 (default 60)"),
    "history_windows": (int, "Rolling history capacity (default twice the minimum fit count)"),
    "stable_windows": (int, "Successive rolling medians for the plateau test (default 3)"),
    "min_rotation_deg": (float, "Minimum change in degrees (default 0.15, stereo recovery has a 0.35 per-axis floor)"),
    "min_direction_mm": (float, "Minimum direction change as arc length in mm (default 0.5)"),
    "min_length_mm": (float, "Minimum length change in mm (default 0.5)"),
}
COMMON = {
    "fit_windows": (int, "Minimum informative fits (median 12, batch 8)"),
    "wins": (int, "Consecutive successful holdouts required (default 3)"),
    "gain_pct": (float, "Minimum comparison gain, percent (default 5, stereo recovery requires at least 15 per track group)"),
}


def add_options(parser):
    group = parser.add_argument_group("online calibration")
    group.add_argument("--online-method", choices=("median", "batch"),
                       help="New states use rolling medians. Existing states retain their policy")
    group.add_argument("--stereo-recovery", action="store_true", default=None,
                       help="Experimental secondary rotation recovery up to 6 deg. Requires median, "
                            "1.rotation or none, at least 12 fits and 3 validation windows")
    group.add_argument("--allow-motion-pause", action="store_true", default=None,
                       help="Also accept one low-excitation window inside a stronger validation "
                            "sequence with one extra win and twice the minimum gain")
    group.add_argument("--update-components", help="Comma-separated rotation,direction,length, optionally "
                       "prefixed with 1. or 2. (default 1.rotation), or none to monitor only")
    for key, (kind, help_text) in {**COMMON, **MEDIAN}.items():
        group.add_argument("--"+key.replace("_", "-"), type=kind, help=help_text)


def requested(args):
    names = ("online_method", "update_components", "allow_motion_pause", "stereo_recovery",
             *COMMON, *MEDIAN)
    return any(getattr(args, k) is not None for k in names)


def resolve(args, path):
    from online_rig import read, policy, rolling_policy, SCHEMAS, SCHEMA

    saved = read(path) if path.exists() else None
    options = {}
    if saved is not None:
        if saved.get("schema") not in SCHEMAS:
            raise ValueError("The state is not an online calibration")
        previous = saved["policy"]
        options.update({k: previous[k] for k in COMMON})
        options["components"] = ",".join(previous["enabled"]) or "none"
        method = "batch" if saved["schema"] == SCHEMA else "median"
        if args.online_method and args.online_method != method:
            raise ValueError("Use a separate state for a different calibration method")
        if method == "median":
            for k in ("window_frames", "history_windows", "stable_windows"):
                options[k] = previous[k]
            options["allow_motion_pause"] = previous.get("allow_motion_pause", False)
            options["stereo_recovery"] = previous.get("stereo_recovery", False)
            options["baseline_test"] = previous.get("baseline_test", "joint")
            minimum = previous["minimum"]
            options.update(min_rotation_deg=minimum["rotation"], min_direction_mm=minimum["direction"],
                           min_length_mm=minimum["length"])
    else:
        method = args.online_method or "median"
    if args.stereo_recovery:
        if method != "median":
            raise ValueError("Stereo recovery requires --online-method median")
        options["stereo_recovery"] = True
    if args.allow_motion_pause:
        if method != "median":
            raise ValueError("Motion pause validation requires --online-method median")
        options["allow_motion_pause"] = True
    if args.update_components is not None:
        options["components"] = args.update_components
    for k in (*COMMON, *MEDIAN):
        value = getattr(args, k)
        if value is not None:
            if k in MEDIAN and method == "batch":
                raise ValueError("Rolling median options require --online-method median")
            options[k] = value
    config = (rolling_policy if method == "median" else policy)(**options)
    if saved is not None and config != saved["policy"]:
        raise ValueError("Online policy changed. Use a separate state")
    return config
