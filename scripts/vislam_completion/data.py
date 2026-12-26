"""First-pass VI artifacts. A pose always denotes the metric IMU body."""
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .inertial import IMU, State, connected


def rows(path):
    if not path.exists():
        return []
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def samples(path):
    with path.open(newline="") as stream:
        return [r for r in csv.reader(stream) if r and not r[0].startswith("#")]


def metadata(path):
    return json.loads(path.read_text()) if path.exists() else {}


def vector(row, prefix, suffix="xyz"):
    v = np.array([float(row[prefix + c]) for c in suffix])
    if not np.isfinite(v).all():
        raise ValueError("Non-finite " + prefix + " in first-pass data")
    return v


def ordered(records, name):
    t = np.asarray([int(r["timestamp_ns"]) for r in records], np.int64)
    if not (np.diff(t) > 0).all():
        raise ValueError(f"Duplicate or unordered timestamps in {name}")
    return t


def terminal_poses(folder, info, *, required=False):
    # Online-only replay also writes trajectory_imu.csv, but at the local
    # map's last scale. Earlier archives can predate the inertial_ba flag.
    if info.get("inertial_ba") is False:
        if required:
            raise ValueError("inertial_ba is false. Use --source online for this run.")
        return []
    return rows(folder / "trajectory_imu.csv")


def recovery_plan(dataset, folder):
    """Select the initial solve from immutable input coverage, before reading any truth."""
    if not folder.is_dir():
        raise ValueError(f"Missing first-pass directory: {folder}")
    terminal = terminal_poses(folder, metadata(folder / "run.json"))
    online = rows(folder / "online_poses.csv")
    selection = rows(folder / "image_selection.csv")
    if not (selection or terminal or online):
        raise ValueError("No first-pass pose or image selection records for recovery")
    n = len(selection) if selection else len(samples(dataset / "cam0/data.csv"))
    if n == 0:
        raise ValueError("Empty first-pass timeline")
    count = sum(r.get("valid", "1") == "1" for r in online)
    final = sum(r.get("valid", "1") == "1" for r in terminal)
    info = dict(selected=n, valid_online=count, valid_terminal=final)
    if final:
        return dict(**info, source="terminal", scope="gaps", revisit=False,
                    refit_tail_s=0., reinitialize=False, reason="use_terminal_anchors")
    if not count:
        return dict(**info, source="local", scope="all", revisit=True,
                    refit_tail_s=0., reinitialize=True, reason="no_metric_frame")
    # A short prefix provides a poor velocity prior for a much longer missing
    # suffix. Use the original selection clock even for a raw camera export.
    restart = count * 4 < n
    return dict(**info, source="online", scope="all", revisit=True,
                refit_tail_s=0. if restart else 1.5, reinitialize=restart,
                reason="short_online_coverage" if restart else "online_only")


def nearest(ts, t):
    j = np.searchsorted(ts, t)
    if j == len(ts) or (j and t - ts[j-1] < ts[j] - t):
        j -= 1
    return j


@dataclass
class Run:
    dataset: Path
    folder: Path
    source: str
    time: np.ndarray
    sessions: np.ndarray
    original: list
    imu: IMU
    gravity: np.ndarray
    offset_ns: int
    calibration: dict
    info: dict
    diagnostics: dict
    input_rows: dict
    selected: np.ndarray


def _velocity(i, states, sessions, time, scheduled):
    # Fallback for old logs that have no velocity. Do not differentiate
    # across missing frames, session changes, or pauses in acquisition.
    indices = [i]
    pos = np.searchsorted(scheduled, i)
    for direction in (-1, 1):
        for d in (1, 2):
            index = pos + direction*d
            if not 0 <= index < len(scheduled):
                break
            j = scheduled[index]
            if (states[j] is None or sessions[j] != sessions[i] or
                    abs(time[j]-time[i]) > 200_000_000):
                break
            indices.append(j)
    if len(indices) < 2:
        raise ValueError(f"No velocity or local motion estimate for frame {i}")
    dt = (time[indices] - time[i]) * 1.e-9
    delta = np.asarray([states[j].p - states[i].p for j in indices])
    h = np.stack([dt, dt*dt], axis=1) if len(indices) >= 3 else dt[:, None]
    return np.linalg.lstsq(h, delta, rcond=None)[0][0]


def load(dataset, folder, *, source="auto", timeline="selected",
         offset_s=None, max_imu_ms=20., repair_status=(), mode=None, edge_hold_ms=0.):
    """Do not read truth here. Only use states at valid input pose times."""
    info = metadata(folder / "run.json")
    # Early exits can leave a run.json with just {"completed": false}.
    # A stereo input directory alone does not imply a stereo first pass.
    recorded = {"monocular": "mono", "mono": "mono", "binocular": "stereo",
                "stereo": "stereo"}.get(info.get("mode"))
    channels = len(metadata(folder / "rs_summary.json").get("row_delay_s", []))
    if not recorded:
        recorded = {1: "mono", 2: "stereo"}.get(channels)
    if mode and recorded and mode != recorded:
        raise ValueError("Requested camera mode conflicts with first-pass metadata")
    info["mode"] = recorded or mode
    terminal = folder / "trajectory_imu.csv"
    terminal_rows = ([] if source == "online" else
                     terminal_poses(folder, info, required=source == "terminal"))
    if source == "auto":
        source = ("terminal" if any(r.get("valid", "1") == "1" for r in terminal_rows)
                  else "online")
    path = terminal if source == "terminal" else folder / "online_poses.csv"
    prefix = "" if source == "terminal" else "odom_from_body_"
    stream = terminal_rows if source == "terminal" else rows(path)
    if source == "local" and any(r.get("valid", "1") == "1" for r in terminal_rows + stream):
        raise ValueError("Metric poses exist. Use --source auto or --source online instead.")
    if not stream and source != "local":
        raise ValueError(f"No metric body anchor in {path}. Cannot infer the world "
                         "frame from raw IMU alone. For an empty run, --source local "
                         "--viba --scope all reconstructs in a new local frame.")
    stamps = ordered(stream, path)
    selected = rows(folder / "image_selection.csv")
    camera = samples(dataset / "cam0/data.csv")
    raw = np.asarray([int(r[0]) for r in camera], dtype=np.int64)
    if not len(raw) or not (np.diff(raw) > 0).all():
        raise ValueError("Missing or unordered cam0 timestamps")
    scheduled = ordered(selected, "image_selection.csv") if selected else raw
    time = scheduled if timeline == "selected" else raw
    if not np.isin(scheduled, raw).all() or not np.isin(stamps, scheduled).all():
        raise ValueError("Camera and run timestamps disagree. Check the dataset and hand.")
    state_log = rows(folder / "inertial_states.csv") if source == "terminal" else []
    state_by_time = dict(zip(ordered(state_log, "inertial_states.csv"), state_log))
    vi = rows(folder / "vislam.csv")
    vi_times = ordered(vi, "vislam.csv")
    if source == "online":
        # First-publication logs contain odometry but usually no tracking
        # status. Only an exact VI timestamp can label that measurement.
        # Never infer the status of a lost frame from the nearest solver row.
        by_time = dict(zip(vi_times, vi))
        for t, row in zip(stamps, stream):
            row.setdefault("status", by_time.get(t, {}).get("status", source))
    ref = vi[-1] if vi else {}
    if offset_s is None and "offset_ns" not in ref:
        raise ValueError("Camera-IMU clock correction unknown. Supply --imu-offset-s.")
    offset = int(ref["offset_ns"]) if offset_s is None else round(offset_s * 1e9)
    gyro = rows(folder / "multiview_gyro.csv") if source == "terminal" else []
    response = np.eye(3)
    if gyro and int(gyro[-1]["active"]):
        response = np.array([[float(gyro[-1][f"m{i}{j}"]) for j in range(3)] for i in range(3)])
    packets = samples(dataset / "imu0/data.csv")
    imu = IMU([int(m[0]) for m in packets], [m[1:7] for m in packets],
              response, round(max_imu_ms * 1e6))
    original = [None] * len(time)
    sessions = np.zeros(len(time), dtype=np.int64)
    gravities = []
    velocity_source = {"terminal": 0, "odometry": 0, "finite_difference": 0}
    odom = rows(folder / "imu_odometry.csv") if source == "online" else []
    odom_times = ordered(odom, "imu_odometry.csv")
    for t, r, i in zip(stamps, stream, np.searchsorted(time, stamps)):
        status = r.get("status", source)
        if r.get("valid", "1") != "1" or status in repair_status:
            continue
        q = vector(r, prefix+"q", "xyzw")
        if not .999 <= np.linalg.norm(q) <= 1.001:
            raise ValueError(f"Invalid quaternion at {t}")
        rotation = Rotation.from_quat(q).as_matrix()
        position = vector(r, prefix+"t")
        session = int(r.get("session_id", 1))
        velocity = None
        if t in state_by_time:
            s = state_by_time[t]
            if "px" in s and (np.linalg.norm(vector(s, "p") - position) > .0001 or
                              np.linalg.norm(Rotation.from_quat(vector(
                                  s, "q", "xyzw")).as_matrix() - rotation) > .0001):
                raise ValueError(f"Body state does not match trajectory at {t}")
            velocity = vector(s, "v")
            velocity_source["terminal"] += 1
        elif vi:
            s = vi[nearest(vi_times, t)]
            if odom:
                j = nearest(odom_times, t+offset)
                if abs(odom_times[j] - (t+offset)) <= 10_000_000:
                    # Use a rotation-invariant body velocity if the log includes one.
                    if "vbx" in odom[j]:
                        velocity = rotation @ vector(odom[j], "vb")
                    else:
                        velocity = vector(odom[j], "v")
                    velocity_source["odometry"] += 1
        else:
            raise ValueError(f"Missing IMU bias and gravity for pose {t}")
        gravities.append(vector(s, "g"))
        original[i] = State(rotation, position, velocity, vector(s, "bg"), vector(s, "ba"),
                            status, int(r.get("keyframe", 0)), int(r.get("observations", 0)))
        sessions[i] = session
    if source == "local":
        # The original estimator never established a metric frame. Only the
        # new VIBA solution may emit poses. A seed is not a published state.
        sessions[:] = 1
        gravities.append(np.array([0., 0., 9.81]))
    if not gravities:
        raise ValueError("No valid metric anchors after filtering")
    gravity = np.median(gravities, axis=0)
    if not 9. < np.linalg.norm(gravity) < 11.:
        raise ValueError("Invalid gravity or inconsistent anchor frames")
    valid = np.flatnonzero([s is not None for s in original])
    selected_mask = np.isin(time, scheduled)
    nominal = np.flatnonzero(selected_mask)
    for i in valid:
        if original[i].v is None:
            original[i].v = _velocity(i, original, sessions, time, nominal)
            velocity_source["finite_difference"] += 1
    # A change of session is explicitly rejected inside fill().
    if len(valid):
        sessions[:valid[0]] = sessions[valid[0]]
    for i, j in zip(valid, [*valid[1:], len(time)]):
        sessions[i+1:j] = sessions[i]
    imu.hold_edges(time[0]+offset if original[0] is None else imu.measured_start,
                   time[-1]+offset if original[-1] is None else imu.measured_end,
                   round(edge_hold_ms * 1e6))
    edges = {str(i): imu.held_ns(t) for i, t in enumerate(time+offset) if imu.held_ns(t)}
    return Run(dataset, folder, source, time, sessions, original, imu, gravity,
               offset, ref, info,
               dict(velocity_sources=velocity_source, gyro_response=response.tolist(),
                    mode=info.get("mode"), timeline=timeline if selected else "camera",
                    offset_ns=offset, gravity_m_s2=gravity.tolist(), edge_hold_ms=edge_hold_ms,
                    held_ns_by_frame=edges, measured_imu_ns=[int(imu.measured_start), int(imu.measured_end)],
                    camera_frames=len(raw), selected_frames=len(scheduled), input_poses=len(stream),
                    invalid=sum(r.get("valid", "1") != "1" for r in stream),
                    excluded=sum(r.get("valid", "1") == "1" and
                                 r.get("status", source) in repair_status for r in stream),
                    calibration_source="override" if offset_s is not None else "vislam.csv",
                    input_file=str(path) if path.exists() else None, dataset=str(dataset),
                    world_frame="new_local" if source == "local" else "first_pass"),
               dict(zip(stamps, stream)), selected_mask)


def save_trajectory(directory, data, states):
    directory.mkdir()
    with (directory / "trajectory_imu.csv").open("w", newline="") as poses, \
            (directory / "trajectory_imu.tum").open("w") as tum, \
            (directory / "inertial_states.csv").open("w", newline="") as inertial:
        pc, sc = csv.writer(poses), csv.writer(inertial)
        pc.writerow("timestamp_ns tx ty tz qx qy qz qw valid keyframe status observations".split())
        sc.writerow("timestamp_ns vx vy vz bgx bgy bgz bax bay baz gx gy gz px py pz qw qx qy qz".split())
        for t, s in zip(data.time, states):
            if s is None:
                continue
            quat = Rotation.from_matrix(s.r).as_quat()
            pc.writerow([t, *s.p, *quat, 1, s.keyframe, s.status, s.observations])
            sc.writerow([t, *s.v, *s.bg, *s.ba, *data.gravity, *s.p, quat[3], *quat[:3]])
            sec, ns = divmod(int(t), 1_000_000_000)
            print(f"{sec}.{ns:09d}", *s.p, *quat, file=tum)


def save_audit(path, data, filled, final, reasons, support):
    components = connected(data, final)
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow("frame timestamp_ns original propagation final session component "
                        "inlier_pixels input_status input_valid first_pass_selected imu_edge_hold_ns".split())
        for i, t in enumerate(data.time):
            s, v = data.original[i], final[i]
            row = data.input_rows.get(t)
            writer.writerow([i, t, s.status if s else "", reasons[i], v.status if v else "",
                             data.sessions[i], components[i], support.get(i, 0),
                             row.get("status", data.source) if row else "",
                             row.get("valid", "1") if row else "", int(data.selected[i]),
                             data.imu.held_ns(t + data.offset_ns)])
