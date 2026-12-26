"""Shared options for single runs and archived WorldCode batches."""
import math


def parse_options(parser, argv=None):
    parser.add_argument("--recover", action="store_true",
                        help="Automatically choose gap VIBA, full recovery from online poses, "
                        "or a NEW LOCAL FRAME if no metric poses exist. Implies --viba")
    parser.add_argument("--source", choices=["auto", "terminal", "online", "local"], default="auto",
                        help="Prefer terminal, fall back to online odometry. Only for empty runs, "
                        "local uses images and IMU to reconstruct a new local frame")
    parser.add_argument("--timeline", choices=["selected", "camera"], default="selected",
                        help="Default keeps the original input rate limit")
    parser.add_argument("--repair-status", action="append", default=[], metavar="STATUS",
                        help="Additionally treat these pose statuses as absent (repeatable)")
    parser.add_argument("--imu-offset-s", type=float,
                        help="Override the saved camera to IMU time offset in seconds")
    parser.add_argument("--max-imu-ms", type=float, default=20.,
                        help="Do not integrate across larger IMU packet intervals")
    parser.add_argument("--edge-hold-ms", type=float, default=0.,
                        help="With VIBA, allow a short constant IMU reading at recording "
                             "boundaries only (0 by default, at most 20 ms)")
    parser.add_argument("--max-extrapolation-s", type=float, default=5.,
                        help="Limit one-sided integration per anchor. 0 disables extrapolation")
    parser.add_argument("--viba", action="store_true",
                        help="Jointly refine poses, velocities, biases and 3D points from actual images")
    parser.add_argument("--scope", choices=["gaps", "all"], default="gaps",
                        help="VIBA over missing intervals and their neighbors, or all connected frames")
    parser.add_argument("--revisit", action="store_true",
                        help="Check non-adjacent views and add verified pixel observations "
                        "in an extra pass of --viba --scope all")
    parser.add_argument("--reinitialize", action="store_true",
                        help="For a severely drifted short online run, initialize with optical "
                        "flow and IMU, then re-estimate even the original states")
    parser.add_argument("--refit-tail-s", type=float, default=0.,
                        help="For VIBA on an incomplete online run, release this many seconds "
                        "of trailing pose priors before loss. Does not modify the IMU-only result")
    parser.add_argument("--features", type=int, default=200, help="Target number of feature tracks")
    parser.add_argument("--evaluate", action="store_true",
                        help="Score saved outputs with synchronized body truth after solving")
    args = parser.parse_args(argv)
    if args.recover:
        if (args.source != "auto" or args.scope != "gaps" or args.repair_status or
                args.revisit or args.reinitialize or args.refit_tail_s):
            parser.error("--recover selects source, scope, initialization, tail and revisit. "
                         "Use manual mode to change these options or repair specific statuses.")
        args.viba = True
    if (not math.isfinite(args.max_imu_ms) or args.max_imu_ms <= 0 or
            not math.isfinite(args.max_extrapolation_s) or args.max_extrapolation_s < 0 or
            not math.isfinite(args.refit_tail_s) or args.refit_tail_s < 0 or
            (args.imu_offset_s is not None and not math.isfinite(args.imu_offset_s)) or
            args.features < 25):
        parser.error("Invalid time interval, offset or feature count")
    if (not 0. <= args.edge_hold_ms <= min(20., args.max_imu_ms) or
            (args.edge_hold_ms and not args.viba)):
        parser.error("--edge-hold-ms requires VIBA and may not exceed 20 ms or --max-imu-ms")
    if args.scope == "all" and not args.viba:
        parser.error("--scope all requires --viba")
    if args.refit_tail_s and (not args.viba or args.source == "terminal"):
        parser.error("--refit-tail-s requires --viba with --source online or auto")
    if args.revisit and (not args.viba or args.scope != "all"):
        parser.error("--revisit requires --viba --scope all")
    if args.source == "local" and (not args.viba or args.scope != "all" or
                                   args.refit_tail_s or args.repair_status):
        parser.error("--source local needs --viba --scope all without repair or tail refitting")
    if args.reinitialize and (not args.viba or args.scope != "all" or
                              args.source != "online" or args.refit_tail_s):
        parser.error("--reinitialize requires --source online --viba --scope all "
                     "without --refit-tail-s")
    return args
