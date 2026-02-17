#!/usr/bin/env python3
"""
run_experiments.py
Batch runner for SO101 (lite6) PID investigation in MuJoCo.

What it does:
- Same trajectory for all runs: start -> zero -> hold -> start -> hold
- Disturbances always ON
- Evaluates P, PD, PI, PID families with >=5 gain combos each
- Generates:
  - CSV logs per run (t, q, q_ref, tau_cmd, tau_dist, sat)
  - PNG plots: joint position vs time (with reference)
  - summary.csv with quick metrics

Run examples:
  source .venv/bin/activate
  python run_experiments.py --model model/scene_urdf.xml --out results

If you want to see the viewer for ONE run:
  python run_experiments.py --model model/scene_urdf.xml --out results --viewer --only PID_05
"""

import argparse
import csv
import os
import math
from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional

import numpy as np
import mujoco

# matplotlib only for saving PNGs (headless ok)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ----------------------- Trajectory helpers -----------------------

def min_jerk(s: float) -> float:
    """Minimum jerk smoothing, s in [0,1]."""
    s = max(0.0, min(1.0, s))
    return 10*s**3 - 15*s**4 + 6*s**5

def build_q_ref(t: float, q_start: np.ndarray, q_zero: np.ndarray,
                T_move: float, T_hold: float) -> np.ndarray:
    """
    Scenario:
      move start->zero (T_move)
      hold at zero     (T_hold)
      move zero->start (T_move)
      hold at start    (T_hold)
    Total = 2*T_move + 2*T_hold
    """
    t1 = T_move
    t2 = t1 + T_hold
    t3 = t2 + T_move
    # t4 = t3 + T_hold

    if t < t1:
        s = min_jerk(t / T_move)
        return (1 - s) * q_start + s * q_zero
    if t < t2:
        return q_zero.copy()
    if t < t3:
        s = min_jerk((t - t2) / T_move)
        return (1 - s) * q_zero + s * q_start
    return q_start.copy()


# ----------------------- Disturbance model -----------------------

@dataclass
class DisturbanceCfg:
    amp_frac: float = 0.20   # amplitude as fraction of torque limit
    freq_hz: float = 1.2
    noise_frac: float = 0.05 # noise relative to amplitude
    seed: int = 123

class DisturbanceGen:
    def __init__(self, amp: np.ndarray, freq_hz: float, noise: np.ndarray, seed: int):
        self.amp = amp
        self.freq = freq_hz
        self.noise = noise
        rng = np.random.default_rng(seed)
        self.phase = rng.uniform(0, 2*np.pi, size=amp.shape)
        self.rng = rng

    def sample(self, t: float) -> np.ndarray:
        base = self.amp * np.sin(2*np.pi*self.freq*t + self.phase)
        n = self.noise * self.rng.standard_normal(size=self.amp.shape)
        return base + n


# ----------------------- Joint/Actuator mapping -----------------------

def get_hinge_joint_ids(model: mujoco.MjModel) -> List[int]:
    ids = []
    for j in range(model.njnt):
        if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE:
            ids.append(j)
    return ids

def joint_name(model: mujoco.MjModel, j_id: int) -> str:
    name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j_id)
    return name if name is not None else f"joint{j_id}"

def actuator_name(model: mujoco.MjModel, a_id: int) -> str:
    name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, a_id)
    return name if name is not None else f"act{a_id}"

def infer_arm_joints_and_actuators(model: mujoco.MjModel, n_arm: int = 6) -> Tuple[List[int], List[int]]:
    """
    Heuristic:
    - Select first N hinge joints excluding those that look like gripper/fingers.
    - Select first N actuators similarly.
    This works for many URDF->MuJoCo setups (lite6 typically 6 revolute joints).
    """
    bad_words = ("finger", "gripper", "left", "right", "hand", "claw")

    hinge = get_hinge_joint_ids(model)
    hinge = [j for j in hinge if all(w not in joint_name(model, j).lower() for w in bad_words)]
    if len(hinge) < n_arm:
        raise RuntimeError(f"Could not infer {n_arm} hinge joints. Found {len(hinge)}: {[joint_name(model,j) for j in hinge]}")
    joint_ids = hinge[:n_arm]

    acts = list(range(model.nu))
    acts = [a for a in acts if all(w not in actuator_name(model,a).lower() for w in bad_words)]
    if len(acts) < n_arm:
        # Some models may have fewer actuators if using other actuation, but for torque control we want >= n_arm.
        raise RuntimeError(f"Could not infer {n_arm} actuators. Found {len(acts)}: {[actuator_name(model,a) for a in acts]}")
    act_ids = acts[:n_arm]
    return joint_ids, act_ids

def qpos_indices_for_joints(model: mujoco.MjModel, joint_ids: List[int]) -> List[int]:
    return [int(model.jnt_qposadr[j]) for j in joint_ids]

def dof_indices_for_joints(model: mujoco.MjModel, joint_ids: List[int]) -> List[int]:
    return [int(model.jnt_dofadr[j]) for j in joint_ids]

def torque_limits_from_ctrlrange(model: mujoco.MjModel, act_ids: List[int], fallback: float = 5.0) -> np.ndarray:
    """
    For motor actuators, ctrlrange often corresponds to torque limits.
    If ctrlrange is not defined (zeros), fallback.
    """
    lims = np.zeros(len(act_ids), dtype=float)
    for i, a in enumerate(act_ids):
        lo, hi = model.actuator_ctrlrange[a]
        if hi > lo and (abs(lo) > 1e-12 or abs(hi) > 1e-12):
            lims[i] = max(abs(lo), abs(hi))
        else:
            lims[i] = fallback
    return lims


# ----------------------- PID controller -----------------------

@dataclass
class Gains:
    kp: np.ndarray
    ki: np.ndarray
    kd: np.ndarray

@dataclass
class PIDState:
    integ: np.ndarray

def pid_step(q: np.ndarray, qd: np.ndarray, q_ref: np.ndarray,
             gains: Gains, state: PIDState, dt: float,
             tau_lim: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Torque PID (derivative on measurement): tau = kp*e + ki*int(e) + kd*(-qd)
    Includes:
      - saturation
      - simple anti-windup: bleed integral when saturated
    Returns:
      tau_sat, sat_mask (0/1 per joint)
    """
    e = q_ref - q
    state.integ += e * dt

    tau = gains.kp * e + gains.ki * state.integ + gains.kd * (-qd)

    tau_sat = np.clip(tau, -tau_lim, tau_lim)
    sat = (np.abs(tau) > tau_lim).astype(float)

    # anti-windup (simple): if saturated, decay integral slightly
    state.integ = np.where(sat > 0, state.integ * 0.98, state.integ)
    return tau_sat, sat


# ----------------------- Experiment config -----------------------

def build_gain_grid() -> List[Tuple[str, Gains]]:
    """
    Returns list of (combo_id, Gains).
    Uniform gains across joints (simple + defendible).
    """
    def g(kp, ki, kd, n=5):
        return Gains(
            kp=np.ones(n)*kp,
            ki=np.ones(n)*ki,
            kd=np.ones(n)*kd
        )

    combos: List[Tuple[str, Gains]] = []

    # P (Ki=0, Kd=0)
    for i, kp in enumerate([5, 10, 20, 40, 80], start=1):
        combos.append((f"P_{i:02d}", g(kp, 0.0, 0.0)))

    # PD (Ki=0)
    pd = [(10,0.5), (20,1.0), (40,2.0), (60,3.0), (80,4.0)]
    for i, (kp, kd) in enumerate(pd, start=1):
        combos.append((f"PD_{i:02d}", g(kp, 0.0, kd)))

    # PI (Kd=0)
    pi = [(20,0.5), (20,1.0), (20,2.0), (20,4.0), (20,8.0)]
    for i, (kp, ki) in enumerate(pi, start=1):
        combos.append((f"PI_{i:02d}", g(kp, ki, 0.0)))

    # PID (all terms)
    pid = [(20,0.5,1.0), (40,0.5,2.0), (40,1.0,2.0), (60,1.0,3.0), (80,1.0,4.0)]
    for i, (kp, ki, kd) in enumerate(pid, start=1):
        combos.append((f"PID_{i:02d}", g(kp, ki, kd)))

    return combos


# ----------------------- Metrics (lightweight) -----------------------

def compute_metrics(t: np.ndarray, q: np.ndarray, q_ref: np.ndarray,
                    tau: np.ndarray, sat: np.ndarray,
                    T_move: float, T_hold: float) -> Dict[str, float]:
    """
    Quick metrics for reporting support.
    Computes mean RMS tracking error over all joints and overall saturation %.
    Also estimates overshoot % for the first move (start->zero) based on magnitude.
    """
    err = q_ref - q
    rms = float(np.sqrt(np.mean(err**2)))

    sat_pct = float(np.mean(sat) * 100.0)

    # overshoot heuristic during first move/hold-to-zero:
    # we look at each joint: target=0, overshoot if crosses beyond 0 relative to start sign
    # compute max abs(q) after crossing? Keep simple: max(|q|) during hold at zero.
    t_hold1_start = T_move
    t_hold1_end = T_move + T_hold
    mask = (t >= t_hold1_start) & (t <= t_hold1_end)
    if np.any(mask):
        max_abs_hold = float(np.max(np.abs(q[mask, :])))
    else:
        max_abs_hold = float(np.max(np.abs(q)))

    return {
        "rms_err": rms,
        "sat_pct": sat_pct,
        "max_abs_during_zero_hold": max_abs_hold,
    }


# ----------------------- Core simulation -----------------------

def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)

def run_combo(model: mujoco.MjModel, data: mujoco.MjData,
              joint_ids: List[int], act_ids: List[int],
              gains: Gains, combo_id: str,
              out_csv: str, out_png: str,
              T_move: float, T_hold: float, dt: float,
              dist_cfg: DisturbanceCfg,
              qpos0: np.ndarray, qvel0: np.ndarray,
              use_viewer: bool = False):
    # indices
    qpos_idx = qpos_indices_for_joints(model, joint_ids)
    dof_idx = dof_indices_for_joints(model, joint_ids)

    # torque limits from actuator ctrlrange
    tau_lim = torque_limits_from_ctrlrange(model, act_ids, fallback=5.0)

    # disturbance amplitude
    dist_amp = dist_cfg.amp_frac * tau_lim
    dist_noise = dist_cfg.noise_frac * dist_amp
    dist = DisturbanceGen(dist_amp, dist_cfg.freq_hz, dist_noise, dist_cfg.seed)

    # reset to same start state
    mujoco.mj_resetData(model, data)
    data.qpos[:] = qpos0
    data.qvel[:] = qvel0
    mujoco.mj_forward(model, data)

    q_start = data.qpos[qpos_idx].copy()
    q_zero = np.zeros_like(q_start)

    pid_state = PIDState(integ=np.zeros_like(q_start))

    T_total = 2*T_move + 2*T_hold
    steps = int(T_total / dt)

    # logs
    ts = np.zeros(steps)
    Q = np.zeros((steps, len(q_start)))
    Qref = np.zeros((steps, len(q_start)))
    Tau = np.zeros((steps, len(q_start)))
    Taud = np.zeros((steps, len(q_start)))
    Sat = np.zeros((steps, len(q_start)))

    viewer = None
    if use_viewer:
        from mujoco import viewer as mjviewer
        viewer = mjviewer.launch_passive(model, data)

    for k in range(steps):
        t = k * dt

        q = data.qpos[qpos_idx].copy()
        qd = data.qvel[dof_idx].copy()
        q_ref = build_q_ref(t, q_start, q_zero, T_move, T_hold)

        tau_cmd, sat = pid_step(q, qd, q_ref, gains, pid_state, dt, tau_lim)
        tau_dist = dist.sample(t)

        # apply: command torques through actuators (ctrl) and disturbances as external torques on dofs
        data.ctrl[act_ids] = tau_cmd
        data.qfrc_applied[dof_idx] = tau_dist

        mujoco.mj_step(model, data)

        if viewer is not None:
            viewer.sync()
            if not viewer.is_running():
                break

        ts[k] = t
        Q[k, :] = q
        Qref[k, :] = q_ref
        Tau[k, :] = tau_cmd
        Taud[k, :] = tau_dist
        Sat[k, :] = sat

    if viewer is not None:
        viewer.close()

    # trim in case viewer stopped early
    valid = ts > 0
    if np.sum(valid) > 10:
        last = np.max(np.where(valid)[0]) + 1
        ts, Q, Qref, Tau, Taud, Sat = ts[:last], Q[:last], Qref[:last], Tau[:last], Taud[:last], Sat[:last]

    # save CSV
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        n = Q.shape[1]
        header = (["t"] +
                  [f"q{i}" for i in range(n)] +
                  [f"qref{i}" for i in range(n)] +
                  [f"tau{i}" for i in range(n)] +
                  [f"taud{i}" for i in range(n)] +
                  [f"sat{i}" for i in range(n)])
        w.writerow(header)
        for i in range(len(ts)):
            w.writerow([ts[i]] + list(Q[i]) + list(Qref[i]) + list(Tau[i]) + list(Taud[i]) + list(Sat[i]))

    # plot: joint position vs time (+ reference)
    plt.figure(figsize=(10, 5))
    for j in range(Q.shape[1]):
        plt.plot(ts, Q[:, j], label=f"q{j}")
        plt.plot(ts, Qref[:, j], linestyle="--", linewidth=1, label=f"qref{j}")
    plt.title(f"Joint position vs time — {combo_id}")
    plt.xlabel("t [s]")
    plt.ylabel("q [rad]")
    plt.legend(ncol=4, fontsize=8)
    plt.tight_layout()
    plt.savefig(out_png, dpi=160)
    plt.close()

    metrics = compute_metrics(ts, Q, Qref, Tau, Sat, T_move, T_hold)
    return metrics


# ----------------------- Main -----------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="model/scene_urdf.xml", help="Path to MuJoCo XML (scene_urdf.xml)")
    ap.add_argument("--out", default="results", help="Output folder")
    ap.add_argument("--dt", type=float, default=0.002, help="Control timestep [s]")
    ap.add_argument("--T-move", type=float, default=3.0, help="Move duration [s]")
    ap.add_argument("--T-hold", type=float, default=2.0, help="Hold duration [s]")
    ap.add_argument("--dist-amp-frac", type=float, default=0.20, help="Disturbance amplitude as frac of torque limit")
    ap.add_argument("--dist-freq", type=float, default=1.2, help="Disturbance frequency [Hz]")
    ap.add_argument("--dist-noise-frac", type=float, default=0.05, help="Noise frac relative to amplitude")
    ap.add_argument("--seed", type=int, default=123, help="Seed (keeps disturbance comparable across runs)")
    ap.add_argument("--viewer", action="store_true", help="Show MuJoCo viewer (slower). Best used with --only")
    ap.add_argument("--only", default=None, help="Run only one combo_id (e.g., PID_05)")
    args = ap.parse_args()

    ensure_dir(args.out)
    csv_dir = os.path.join(args.out, "csv")
    plot_dir = os.path.join(args.out, "plots")
    ensure_dir(csv_dir)
    ensure_dir(plot_dir)

    model = mujoco.MjModel.from_xml_path(args.model)
    data = mujoco.MjData(model)

    # infer joints/actuators for 6-DOF arm
    joint_ids, act_ids = infer_arm_joints_and_actuators(model, n_arm=5)
    j_names = [joint_name(model, j) for j in joint_ids]
    a_names = [actuator_name(model, a) for a in act_ids]
    print("Using joints:", j_names)
    print("Using actuators:", a_names)

    # store initial pose (start pose)
    mujoco.mj_forward(model, data)
    qpos0 = data.qpos.copy()
    qvel0 = data.qvel.copy()

    dist_cfg = DisturbanceCfg(
        amp_frac=args.dist_amp_frac,
        freq_hz=args.dist_freq,
        noise_frac=args.dist_noise_frac,
        seed=args.seed
    )

    combos = build_gain_grid()
    if args.only is not None:
        combos = [c for c in combos if c[0] == args.only]
        if not combos:
            raise SystemExit(f"--only {args.only} not found. Available: {[cid for cid,_ in build_gain_grid()]}")

    summary_path = os.path.join(args.out, "summary.csv")
    with open(summary_path, "w", newline="") as fsum:
        wsum = csv.writer(fsum)
        wsum.writerow(["combo_id", "kp", "ki", "kd", "rms_err", "sat_pct", "max_abs_during_zero_hold"])

        for combo_id, gains in combos:
            out_csv = os.path.join(csv_dir, f"{combo_id}.csv")
            out_png = os.path.join(plot_dir, f"{combo_id}_q.png")

            # for printing gains (uniform)
            kp = float(gains.kp[0]); ki = float(gains.ki[0]); kd = float(gains.kd[0])

            print(f"\n=== Running {combo_id}: Kp={kp}, Ki={ki}, Kd={kd} ===")
            metrics = run_combo(
                model, data,
                joint_ids, act_ids,
                gains, combo_id,
                out_csv, out_png,
                T_move=args.T_move,
                T_hold=args.T_hold,
                dt=args.dt,
                dist_cfg=dist_cfg,
                qpos0=qpos0,
                qvel0=qvel0,
                use_viewer=args.viewer
            )

            wsum.writerow([combo_id, kp, ki, kd,
                           metrics["rms_err"], metrics["sat_pct"], metrics["max_abs_during_zero_hold"]])

    print("\nDone.")
    print(f"- Summary: {summary_path}")
    print(f"- CSV logs: {csv_dir}")
    print(f"- Plots   : {plot_dir}")

if __name__ == "__main__":
    main()
