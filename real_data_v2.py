# Example:
#   python .\real_data_v2.py --csv "csv_data\25_SECONDS_20260129010131-imu_data.csv" --show_water_plane --imu_mode full --min_peak_dist 0.65 --peak_thr 0.7

"""
pros:
- isolates peaks better (than real_data_2d_3d_paddle_replay.py) 
- animation is more smooth as well

cons:
- performance
"""

import argparse
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# ---------- Units (only used for BNO085-style CSV) ----------
G = 9.80665
MDPS_TO_RAD_S = (1.0 / 1000.0) * (math.pi / 180.0)  # mdps -> dps -> rad/s
MG_TO_M_S2 = (1.0 / 1000.0) * G                     # mg -> g -> m/s^2


# ---------- Small utilities ----------

def parse_time_to_seconds(hhmmssms: str) -> float:
    """Parse 'HH:MM:SS.mmm' -> seconds."""
    hh = int(hhmmssms[0:2])
    mm = int(hhmmssms[3:5])
    ss = int(hhmmssms[6:8])
    ms = int(hhmmssms[9:12])
    return hh * 3600 + mm * 60 + ss + ms / 1000.0


def moving_average(x: np.ndarray, w: int) -> np.ndarray:
    if w <= 1:
        return x
    k = np.ones(w) / w
    return np.convolve(x, k, mode="same")


def ease_in_out_sine(x: float) -> float:
    x = float(np.clip(x, 0.0, 1.0))
    return 0.5 - 0.5 * math.cos(math.pi * x)


def swing_theta_and_depth(p: float, swing_rad: float, max_depth: float):
    """Periodic swing (no teleport) + drive-only depth."""
    p = float(p % 1.0)
    half = 0.5 * swing_rad

    if p < 0.5:
        # DRIVE: +half -> -half
        u = p / 0.5
        s = ease_in_out_sine(u)
        theta = +half - s * swing_rad
        blade_depth = -max_depth * math.sin(math.pi * s)  # 0..max..0 during drive
        return theta, blade_depth, True
    else:
        # RECOVERY: -half -> +half
        u = (p - 0.5) / 0.5
        s = ease_in_out_sine(u)
        theta = -half + s * swing_rad
        blade_depth = 0.0
        return theta, blade_depth, False


# ---------- Quaternion math ----------
# Quaternion format: [w, x, y, z]

def q_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], dtype=float)


def q_conj(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    return np.array([w, -x, -y, -z], dtype=float)


def q_norm(q: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(q))
    if n == 0.0:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
    return q / n


def q_from_axis_angle(axis, angle: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=float)
    na = float(np.linalg.norm(axis))
    if na == 0.0 or angle == 0.0:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
    axis = axis / na
    half = 0.5 * float(angle)
    s = math.sin(half)
    return np.array([math.cos(half), axis[0] * s, axis[1] * s, axis[2] * s], dtype=float)


def q_rotate_vec(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate vector v by quaternion q."""
    w, x, y, z = q
    vx, vy, vz = v
    tx = 2.0 * (y * vz - z * vy)
    ty = 2.0 * (z * vx - x * vz)
    tz = 2.0 * (x * vy - y * vx)
    vpx = vx + w * tx + (y * tz - z * ty)
    vpy = vy + w * ty + (z * tx - x * tz)
    vpz = vz + w * tz + (x * ty - y * tx)
    return np.array([vpx, vpy, vpz], dtype=float)


def enforce_quat_continuity(qs: np.ndarray) -> np.ndarray:
    """Make quaternion signs continuous: if dot(q[i-1], q[i]) < 0, flip q[i]."""
    qs = np.asarray(qs, dtype=float).copy()
    for i in range(1, len(qs)):
        if float(np.dot(qs[i - 1], qs[i])) < 0.0:
            qs[i] = -qs[i]
    return qs


def quat_to_gyro_rad_s(qs: np.ndarray, dt: np.ndarray) -> np.ndarray:
    """Estimate angular velocity omega (rad/s) from quaternion differences."""
    qs = np.asarray(qs, dtype=float)
    n = len(qs)
    gyro = np.zeros((n, 3), dtype=float)

    # Enforce sign continuity to avoid fake jumps
    qs2 = enforce_quat_continuity(qs)

    for i in range(1, n):
        q0 = qs2[i - 1]
        q1 = qs2[i]
        dq = q_mul(q_conj(q0), q1)
        dq = q_norm(dq)

        w = float(np.clip(dq[0], -1.0, 1.0))
        angle = 2.0 * math.acos(w)

        # shortest arc
        if angle > math.pi:
            angle = 2.0 * math.pi - angle
            dq = -dq

        s = math.sqrt(max(1e-12, 1.0 - w * w))  # sin(angle/2)
        if s < 1e-6 or dt[i] <= 1e-6 or angle <= 1e-9:
            gyro[i] = gyro[i - 1]
            continue

        axis = dq[1:4] / s
        gyro[i] = axis * (angle / dt[i])

    gyro[0] = gyro[1] if n > 1 else gyro[0]
    return gyro


def extract_y_rotation_from_quat(q: np.ndarray) -> float:
    """Approx rotation about Y from quaternion (pitch for ZYX convention)."""
    w, x, y, z = q
    s = 2.0 * (w * y - z * x)
    s = float(np.clip(s, -1.0, 1.0))
    return math.asin(s)


# ---------- Paddle model ----------

def make_paddle_points() -> np.ndarray:
    """Teammate-style paddle points. Returns shape (3, N)."""
    y = np.linspace(0, 0.82, 10)
    points_add = np.column_stack([np.zeros_like(y), y, np.zeros_like(y)])

    a = np.linspace(-0.08, 0, 3)
    b = np.linspace(0, 0.08, 3)
    points_add_1 = np.column_stack([a, a, np.zeros_like(a)])
    points_add_2 = np.column_stack([b, a[::-1], np.zeros_like(a)])

    c = np.linspace(-0.48, -0.08, 8)
    points_add_3 = np.column_stack([-0.08 * np.ones_like(c), c, np.zeros_like(c)])
    points_add_4 = np.column_stack([0.08 * np.ones_like(c), c, np.zeros_like(c)])

    d = np.linspace(-0.08, 0.08, 5)
    points_add_5 = np.column_stack([d, -0.48 * np.ones_like(d), np.zeros_like(d)])

    pts = np.vstack((
        points_add,
        points_add_1,
        points_add_2,
        points_add_3,
        points_add_4,
        points_add_5,
    )).T

    return pts


def load_any_csv(path: str):
    """Load either CSV format."""
    df = pd.read_csv(path)
    cols = set(df.columns)

    # Case B: quaternion CSV
    if {"time_seconds", "acc_x", "acc_y", "acc_z", "q_w", "q_x", "q_y", "q_z"}.issubset(cols):
        t_sec = df["time_seconds"].to_numpy(dtype=float)
        t_sec = t_sec - float(t_sec[0])
        dt = np.diff(t_sec, prepend=t_sec[0])
        # Slightly harder clamp: tiny dt can explode gyro
        dt = np.clip(dt, 1e-3, 0.05)

        acc = df[["acc_x", "acc_y", "acc_z"]].to_numpy(dtype=float)

        qs = df[["q_w", "q_x", "q_y", "q_z"]].to_numpy(dtype=float)
        qs = np.array([q_norm(q) for q in qs], dtype=float)
        qs = enforce_quat_continuity(qs)  # IMPORTANT

        gyro = quat_to_gyro_rad_s(qs, dt)
        return df, t_sec, dt, gyro, acc, qs, "quat"

    # Case A: BNO085-style CSV
    required = {
        "hh:mm:ss.ms",
        "gyroX[mdps]", "gyroY[mdps]", "gyroZ[mdps]",
        "accX[mg]", "accY[mg]", "accZ[mg]",
    }
    if required.issubset(cols):
        t_sec = df["hh:mm:ss.ms"].astype(str).map(parse_time_to_seconds).to_numpy()
        t_sec = t_sec - t_sec[0]
        dt = np.diff(t_sec, prepend=t_sec[0])
        dt = np.clip(dt, 1e-4, 0.05)

        gyro = df[["gyroX[mdps]", "gyroY[mdps]", "gyroZ[mdps]"]].to_numpy(dtype=float) * MDPS_TO_RAD_S
        acc = df[["accX[mg]", "accY[mg]", "accZ[mg]"]].to_numpy(dtype=float) * MG_TO_M_S2
        return df, t_sec, dt, gyro, acc, None, "bno085"

    raise ValueError(
        "Unrecognized CSV format. Expected either:\n"
        "  - BNO085: hh:mm:ss.ms + gyroX[mdps].. + accX[mg]..\n"
        "  - QUAT  : time_seconds + acc_x/y/z + q_w/x/y/z"
    )


def gated_peak_pick(t_sec: np.ndarray, stroke_signal: np.ndarray, peak_thr: float, min_peak_dist_s: float):
    """Local maxima + threshold, then enforce min time distance between peaks."""
    cand = np.where(
        (stroke_signal[1:-1] > stroke_signal[:-2]) &
        (stroke_signal[1:-1] > stroke_signal[2:]) &
        (stroke_signal[1:-1] > peak_thr)
    )[0] + 1

    peaks = []
    last_t = -1e9
    for i in cand:
        if (t_sec[i] - last_t) >= min_peak_dist_s:
            peaks.append(i)
            last_t = t_sec[i]
        else:
            # Too close: keep the larger signal
            if len(peaks) > 0 and stroke_signal[i] > stroke_signal[peaks[-1]]:
                peaks[-1] = i
                last_t = t_sec[i]

    return np.array(peaks, dtype=int)


# ---------- Main ----------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="Path to CSV")
    ap.add_argument("--fps", type=int, default=60, help="Animation FPS")
    ap.add_argument("--acc_correction", action="store_true",
                    help="Small accel-based drift correction (mainly for gyro-integrated BNO085)")
    ap.add_argument("--acc_gain", type=float, default=0.02,
                    help="Accel correction gain per step (0.005..0.05)")
    ap.add_argument("--show_water_plane", action="store_true", help="Draw water plane at Z=0.30")
    ap.add_argument("--water_plane_size", type=float, default=1.5, help="Half-size of water plane square")
    ap.add_argument("--point_size", type=float, default=18.0, help="Scatter point size")
    ap.add_argument("--trail_len", type=int, default=120, help="Tip trail length (samples)")
    ap.add_argument("--force_fixed_phase", action="store_true",
                    help="Use fixed stroke_hz phase instead of peak-detect")
    ap.add_argument("--stroke_hz", type=float, default=1.3, help="Stroke Hz if --force_fixed_phase")
    ap.add_argument("--imu_mode", choices=["full", "roll_only", "none"], default="full",
                    help="Orientation mode. For quat CSV, 'full' uses q_w/x/y/z.")
    ap.add_argument("--no_2d", action="store_true", help="Disable the extra 2D window")

    # Peak detector tuning
    ap.add_argument("--min_peak_dist", type=float, default=0.60,
                    help="Minimum time between peaks (seconds). Tune 0.4–1.0")
    ap.add_argument("--peak_thr", type=float, default=0.65,
                    help="Peak threshold on normalized stroke_signal (0..1). Tune 0.6–0.85")

    args = ap.parse_args()

    df, t_sec, dt, gyro, acc, qs_in, source = load_any_csv(args.csv)

    # ---------- Phase estimation ----------
    gyro_mag = np.linalg.norm(gyro, axis=1)
    gyro_mag_s = moving_average(gyro_mag, 11)

    if args.force_fixed_phase:
        phase = (t_sec * float(args.stroke_hz)) % 1.0
        stroke_signal = (gyro_mag_s - np.min(gyro_mag_s)) / (np.ptp(gyro_mag_s) + 1e-9)
        peak_idx = np.array([], dtype=int)
    else:
        gm_min, gm_max = np.percentile(gyro_mag_s, 5), np.percentile(gyro_mag_s, 95)
        stroke_signal = (gyro_mag_s - gm_min) / (gm_max - gm_min + 1e-9)
        stroke_signal = np.clip(stroke_signal, 0.0, 1.0)

        peak_idx = gated_peak_pick(t_sec, stroke_signal, args.peak_thr, float(args.min_peak_dist))

        if len(peak_idx) < 2:
            phase = (t_sec * float(args.stroke_hz)) % 1.0
        else:
            phase = np.zeros_like(t_sec)
            for k in range(len(peak_idx) - 1):
                i0, i1 = int(peak_idx[k]), int(peak_idx[k + 1])
                if i1 > i0:
                    phase[i0:i1] = np.linspace(0.0, 1.0, i1 - i0, endpoint=False)
            phase[:int(peak_idx[0])] = 0.0
            last = int(peak_idx[-1])
            if last < len(phase):
                phase[last:] = np.linspace(0.0, 1.0, len(phase) - last, endpoint=False)

    # ---------- Orientation source ----------
    n = len(t_sec)
    qs_full = np.zeros((n, 4), dtype=float)
    qs_roll = np.zeros((n, 4), dtype=float)

    world_up = np.array([0.0, 0.0, 1.0], dtype=float)

    if source == "quat":
        qs_full[:] = qs_in
        for i in range(n):
            ang_y = extract_y_rotation_from_quat(qs_full[i])
            qs_roll[i] = q_from_axis_angle([0.0, 1.0, 0.0], ang_y)
    else:
        # integrate gyro to get qs_full, and integrate wy only to get qs_roll
        q = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
        q_roll = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)

        for i in range(n):
            wx, wy, wz = gyro[i]

            omega = np.array([wx, wy, wz], dtype=float)
            ang = float(np.linalg.norm(omega) * dt[i])
            if ang > 0.0:
                axis = omega / (np.linalg.norm(omega) + 1e-12)
                dq = q_from_axis_angle(axis, ang)
                q = q_norm(q_mul(q, dq))

            if args.acc_correction:
                a = acc[i]
                na = float(np.linalg.norm(a))
                if na > 1e-6:
                    g_body = (-a) / na
                    world_down = -world_up
                    world_down_in_body = q_rotate_vec(q_conj(q), world_down)
                    v1 = world_down_in_body / (np.linalg.norm(world_down_in_body) + 1e-9)
                    v2 = g_body

                    axis_err = np.cross(v1, v2)
                    s = float(np.linalg.norm(axis_err))
                    c = float(np.dot(v1, v2))
                    if s > 1e-6:
                        axis_err = axis_err / s
                        angle_err = math.atan2(s, c)
                        corr = q_from_axis_angle(axis_err, args.acc_gain * angle_err)
                        q = q_norm(q_mul(q, corr))

            qs_full[i] = q

            dq_roll = q_from_axis_angle([0.0, 1.0, 0.0], wy * dt[i])
            q_roll = q_norm(q_mul(q_roll, dq_roll))
            qs_roll[i] = q_roll

    # ---------- Paddle points ----------
    paddle_body = make_paddle_points()
    handle_idx: int = int(np.argmax(paddle_body[1]))
    tip_idx: int = int(np.argmin(paddle_body[1]))
    tip_body = paddle_body[:, tip_idx]

    # ---------- Stroke kinematic params ----------
    water_z = 0.30
    pivot_world = np.array([0.0, 0.0, 0.35], dtype=float)

    swing_deg = 65.0
    swing_rad = math.radians(swing_deg)
    max_depth = 0.22

    # ---------- Precompute tip_world + depth ----------
    tip_world = np.zeros((n, 3), dtype=float)
    depth_arr = np.zeros((n,), dtype=float)
    in_drive_arr = np.zeros((n,), dtype=bool)

    for i in range(n):
        p = float(phase[i])
        theta, blade_depth, in_drive = swing_theta_and_depth(p, swing_rad, max_depth)
        q_swing = q_from_axis_angle([0, 0, 1], theta)

        if args.imu_mode == "full":
            q_imu = qs_full[i]
        elif args.imu_mode == "roll_only":
            q_imu = qs_roll[i]
        else:
            q_imu = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)

        q_total = q_norm(q_mul(q_swing, q_imu))

        tip_rot = q_rotate_vec(q_total, tip_body)
        handle_rot = q_rotate_vec(q_total, paddle_body[:, handle_idx])

        T = pivot_world - handle_rot
        T_depth = np.array([0.0, 0.0, blade_depth], dtype=float)

        tip_world[i] = tip_rot + T + T_depth
        depth_arr[i] = blade_depth
        in_drive_arr[i] = in_drive

    # ---------- Animation time mapping ----------
    target_fps = max(1, int(args.fps))
    total_time = float(t_sec[-1]) if len(t_sec) else 0.0

    n_frames = max(2, int(total_time * target_fps)) if total_time > 0 else n
    anim_times = np.linspace(0.0, total_time, n_frames)
    idx_map = np.searchsorted(t_sec, anim_times, side="left")
    idx_map = np.clip(idx_map, 0, n - 1)

    # =========================
    # Window 1: 3D figure
    # =========================
    fig3d = plt.figure()
    ax3d = fig3d.add_subplot(111, projection="3d")
    ax3d.set_title("3D Paddle Stroke Replayer (pendulum + water entry/exit)")
    ax3d.set_xlabel("X")
    ax3d.set_ylabel("Y")
    ax3d.set_zlabel("Z")

    if args.show_water_plane:
        s = float(args.water_plane_size)
        grid = np.linspace(-s, s, 2)
        Xg, Yg = np.meshgrid(grid, grid)
        Zg = np.zeros_like(Xg) + water_z
        ax3d.plot_surface(Xg, Yg, Zg, alpha=0.2)

    ax3d.quiver(0, 0, 0, 0, 0, 1, length=0.5, normalize=True)

    # Initial pose
    i0 = int(idx_map[0])
    p0 = float(phase[i0])

    theta0, depth0, _ = swing_theta_and_depth(p0, swing_rad, max_depth)
    q_swing0 = q_from_axis_angle([0, 0, 1], theta0)

    if args.imu_mode == "full":
        q_imu0 = qs_full[i0]
    elif args.imu_mode == "roll_only":
        q_imu0 = qs_roll[i0]
    else:
        q_imu0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)

    q_total0 = q_norm(q_mul(q_swing0, q_imu0))

    paddle_world0 = np.zeros_like(paddle_body)
    for k in range(paddle_body.shape[1]):
        paddle_world0[:, k] = q_rotate_vec(q_total0, paddle_body[:, k])

    handle0 = paddle_world0[:, handle_idx]
    T0 = pivot_world - handle0
    paddle_world0 = paddle_world0 + (T0[:, None] + np.array([0.0, 0.0, depth0])[:, None])

    scat = ax3d.scatter(paddle_world0[0], paddle_world0[1], paddle_world0[2], s=args.point_size)
    trail_line, = ax3d.plot([], [], [])
    txt3d = ax3d.text2D(0.02, 0.95, "", transform=ax3d.transAxes)

    paddle_extent = float(np.max(np.linalg.norm(paddle_body.T, axis=1)))
    tip_extent = float(np.max(np.linalg.norm(tip_world, axis=1)))
    Rb = max(paddle_extent + float(np.linalg.norm(pivot_world)), tip_extent) + 0.6

    ax3d.set_xlim(-Rb, Rb)
    ax3d.set_ylim(-Rb, Rb)
    ax3d.set_zlim(-0.8, Rb)

    try:
        ax3d.set_box_aspect([1, 1, 1])
    except Exception:
        pass

    ax3d.view_init(elev=20, azim=-60)

    # =========================
    # Window 2: 2D figure
    # =========================
    if not args.no_2d:
        fig2d, ax2d = plt.subplots(2, 1, sharex=True, figsize=(10, 6))
        fig2d.suptitle("2D Signals (gyro magnitude / phase / depth) with time cursor")

        ax2d[0].plot(t_sec, gyro_mag, label="|gyro| (rad/s)")
        ax2d[0].plot(t_sec, gyro_mag_s, label="|gyro| smoothed", alpha=0.8)
        if len(peak_idx) > 0:
            ax2d[0].scatter(t_sec[peak_idx], gyro_mag_s[peak_idx], c='r', s=18, label="peaks", alpha=0.7)
        ax2d[0].set_ylabel("rad/s")
        ax2d[0].grid(True, alpha=0.25)
        ax2d[0].legend(loc="upper right")

        ax2d[1].plot(t_sec, phase, label="phase (0..1)")
        ax2d[1].plot(t_sec, depth_arr, label="blade depth (m)")
        ax2d[1].axhline(0.0, linewidth=1)
        ax2d[1].set_xlabel("time (s)")
        ax2d[1].set_ylabel("phase / depth")
        ax2d[1].grid(True, alpha=0.25)
        ax2d[1].legend(loc="upper right")

        v0 = t_sec[i0]
        cursor0 = ax2d[0].axvline(v0, linewidth=1.5)
        cursor1 = ax2d[1].axvline(v0, linewidth=1.5)
    else:
        fig2d, ax2d, cursor0, cursor1 = None, None, None, None

    # ---------- Update ----------
    def update(frame_k: int):
        i = int(idx_map[frame_k])
        p = float(phase[i])

        theta, blade_depth, in_drive = swing_theta_and_depth(p, swing_rad, max_depth)
        q_swing = q_from_axis_angle([0, 0, 1], theta)

        if args.imu_mode == "full":
            q_imu = qs_full[i]
        elif args.imu_mode == "roll_only":
            q_imu = qs_roll[i]
        else:
            q_imu = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)

        q_total = q_norm(q_mul(q_swing, q_imu))

        paddle_world = np.zeros_like(paddle_body)
        for k in range(paddle_body.shape[1]):
            paddle_world[:, k] = q_rotate_vec(q_total, paddle_body[:, k])

        handle_world = paddle_world[:, handle_idx]
        T = pivot_world - handle_world
        paddle_world = paddle_world + (T[:, None] + np.array([0.0, 0.0, blade_depth])[:, None])

        scat._offsets3d = (paddle_world[0], paddle_world[1], paddle_world[2])

        j0 = max(0, i - int(args.trail_len))
        trail_pts = tip_world[j0:i + 1]
        trail_line.set_data(trail_pts[:, 0], trail_pts[:, 1])
        trail_line.set_3d_properties(trail_pts[:, 2])

        txt3d.set_text(
            f"src={source}  t={t_sec[i]:.3f}s  sample={i}/{n-1}  phase={p:.2f}  "
            f"drive={'Y' if in_drive else 'N'}  depth={blade_depth:.2f}m"
        )

        if fig2d is not None:
            x = float(t_sec[i])
            cursor0.set_xdata([x, x])
            cursor1.set_xdata([x, x])
            w = 6.0
            ax2d[0].set_xlim(max(0.0, x - w / 2), min(float(t_sec[-1]), x + w / 2))
            #fig2d.canvas.draw_idle()

        return scat, trail_line, txt3d

    interval_ms = 1000.0 / max(1, int(args.fps))

    anim3d = FuncAnimation(fig3d, update, frames=len(idx_map), interval=interval_ms, blit=False)
    fig3d._anim = anim3d
    if fig2d is not None:
        fig2d._anim = anim3d

    plt.show()


if __name__ == "__main__":
    main()
