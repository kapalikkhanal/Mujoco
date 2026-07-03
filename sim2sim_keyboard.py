"""
Sim2Sim: Run Isaac Lab trained G1-23DOF policy in MuJoCo with keyboard control.

Arrow keys control velocity commands:
  UP/DOWN    = forward/backward (lin_vel_x)
  LEFT/RIGHT = turn left/right (ang_vel_z)
  A/D        = strafe left/right (lin_vel_y)
  SPACE      = stop (zero all velocities)
  R          = reset robot pose
  Q/ESC      = quit

Usage:
  python sim2sim_keyboard.py --scene /path/to/scene_23dof.xml --policy /path/to/policy.pt
"""

import argparse
import numpy as np
import torch
import mujoco
import mujoco.viewer
import time
from collections import deque
from threading import Lock

# ─────────────────────── TRY KEYBOARD LIBRARIES ────────────────────────
try:
    from pynput import keyboard as pynput_kb
    USE_PYNPUT = True
except ImportError:
    USE_PYNPUT = False
    print("[WARN] pynput not found. Install with: pip install pynput")
    print("       Falling back to terminal input (less responsive).")

# ═══════════════════════════════════════════════════════════════════════
#  CONFIGURATION — adjust these to match your training config
# ═══════════════════════════════════════════════════════════════════════

SIM_DT       = 0.005
DECIMATION   = 4
CONTROL_DT   = SIM_DT * DECIMATION   # 0.02 s → 50 Hz policy
ACTION_SCALE = 0.25
HISTORY_LEN  = 5                      # observation history stacking

# Observation scales (must match training config)
ANG_VEL_SCALE   = 0.2
JOINT_VEL_SCALE = 0.05

# Keyboard velocity tuning
VEL_INCREMENT   = 0.1
MAX_LIN_VEL_X   = 1.0
MAX_LIN_VEL_Y   = 0.3
MAX_ANG_VEL_Z   = 0.5

# ─── 23 active joints in Isaac Lab order (same as URDF tree order) ───
JOINT_NAMES = [
    # Left leg (6)
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    # Right leg (6)
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    # Waist (1)
    "waist_yaw_joint",
    # Left arm (5)
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    # Right arm (5)
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
]
NUM_JOINTS = len(JOINT_NAMES)  # 23

# ─── Default standing joint positions (VERIFY against your robot cfg!) ──
# These come from UNITREE_G1_23DOF_CFG.init_state.joint_pos
# If the robot collapses immediately, these are likely wrong.
DEFAULT_JOINT_POS = {
    "left_hip_pitch_joint":      -0.1,
    "left_hip_roll_joint":        0.0,
    "left_hip_yaw_joint":         0.0,
    "left_knee_joint":            0.3,
    "left_ankle_pitch_joint":    -0.2,
    "left_ankle_roll_joint":      0.0,
    "right_hip_pitch_joint":     -0.1,
    "right_hip_roll_joint":       0.0,
    "right_hip_yaw_joint":        0.0,
    "right_knee_joint":           0.3,
    "right_ankle_pitch_joint":   -0.2,
    "right_ankle_roll_joint":     0.0,
    "waist_yaw_joint":            0.0,
    "left_shoulder_pitch_joint":  0.0,
    "left_shoulder_roll_joint":   0.0,
    "left_shoulder_yaw_joint":    0.0,
    "left_elbow_joint":           0.0,
    "left_wrist_roll_joint":      0.0,
    "right_shoulder_pitch_joint": 0.0,
    "right_shoulder_roll_joint":  0.0,
    "right_shoulder_yaw_joint":   0.0,
    "right_elbow_joint":          0.0,
    "right_wrist_roll_joint":     0.0,
}

# ─── PD gains (Kp, Kd) for torque control in MuJoCo ─────────────────
# Tune these if the robot shakes or is too floppy.
PD_GAINS = {
    "left_hip_pitch_joint":      (200, 5),
    "left_hip_roll_joint":       (200, 5),
    "left_hip_yaw_joint":        (200, 5),
    "left_knee_joint":           (300, 6),
    "left_ankle_pitch_joint":    (40,  2),
    "left_ankle_roll_joint":     (40,  2),
    "right_hip_pitch_joint":     (200, 5),
    "right_hip_roll_joint":      (200, 5),
    "right_hip_yaw_joint":       (200, 5),
    "right_knee_joint":          (300, 6),
    "right_ankle_pitch_joint":   (40,  2),
    "right_ankle_roll_joint":    (40,  2),
    "waist_yaw_joint":           (200, 5),
    "left_shoulder_pitch_joint": (40,  2),
    "left_shoulder_roll_joint":  (40,  2),
    "left_shoulder_yaw_joint":   (40,  2),
    "left_elbow_joint":          (40,  2),
    "left_wrist_roll_joint":     (20,  1),
    "right_shoulder_pitch_joint":(40,  2),
    "right_shoulder_roll_joint": (40,  2),
    "right_shoulder_yaw_joint":  (40,  2),
    "right_elbow_joint":         (40,  2),
    "right_wrist_roll_joint":    (20,  1),
}


# ═══════════════════════════════════════════════════════════════════════
#  HELPER FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════

def quat_rotate_inverse(q, v):
    """Rotate vector v by the inverse of quaternion q (scalar-first: w,x,y,z)."""
    w, x, y, z = q
    # v' = q* ⊗ v ⊗ q  (but we want inverse rotation = q* rotation)
    t = 2.0 * np.cross(np.array([x, y, z]), v)
    return v - w * t + np.cross(np.array([x, y, z]), t)


def get_projected_gravity(quat_wxyz):
    """Gravity vector [0,0,-1] expressed in the robot's local (body) frame."""
    return quat_rotate_inverse(quat_wxyz, np.array([0.0, 0.0, -1.0]))


def get_body_ang_vel(quat_wxyz, gyro_world):
    """Angular velocity in body frame. MuJoCo gyro sensor already gives body-frame."""
    return gyro_world  # gyro site sensor is already in local frame


# ═══════════════════════════════════════════════════════════════════════
#  MuJoCo INDEX MAPPING
# ═══════════════════════════════════════════════════════════════════════

class JointMapper:
    """Maps between Isaac Lab joint ordering and MuJoCo qpos/qvel/actuator indices."""

    def __init__(self, model: mujoco.MjModel):
        self.model = model
        self.num_joints = NUM_JOINTS

        # For each of the 23 active joints, find MuJoCo indices
        self.qpos_indices = []   # index into data.qpos
        self.qvel_indices = []   # index into data.qvel
        self.actuator_indices = []  # index into data.ctrl

        for name in JOINT_NAMES:
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if jid == -1:
                raise ValueError(f"Joint '{name}' not found in MuJoCo model!")
            # qpos / qvel address
            self.qpos_indices.append(model.jnt_qposadr[jid])
            self.qvel_indices.append(model.jnt_dofadr[jid])

        # Actuator name in MuJoCo doesn't have _joint suffix
        # e.g. joint "left_hip_pitch_joint" → actuator "left_hip_pitch"
        for name in JOINT_NAMES:
            act_name = name.replace("_joint", "")
            aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, act_name)
            if aid == -1:
                raise ValueError(f"Actuator '{act_name}' not found in MuJoCo model!")
            self.actuator_indices.append(aid)

        self.qpos_idx = np.array(self.qpos_indices)
        self.qvel_idx = np.array(self.qvel_indices)
        self.act_idx  = np.array(self.actuator_indices)

        # Default positions & PD gains as arrays (in Isaac Lab joint order)
        self.default_pos = np.array([DEFAULT_JOINT_POS[n] for n in JOINT_NAMES])
        self.kp = np.array([PD_GAINS[n][0] for n in JOINT_NAMES])
        self.kd = np.array([PD_GAINS[n][1] for n in JOINT_NAMES])

    def get_joint_pos(self, data):
        """Read 23 joint positions in Isaac Lab order."""
        return data.qpos[self.qpos_idx].copy()

    def get_joint_vel(self, data):
        """Read 23 joint velocities in Isaac Lab order."""
        return data.qvel[self.qvel_idx].copy()

    def apply_torques(self, data, target_pos):
        """PD control: compute torques and write to data.ctrl."""
        pos = self.get_joint_pos(data)
        vel = self.get_joint_vel(data)
        torques = self.kp * (target_pos - pos) - self.kd * vel
        data.ctrl[self.act_idx] = torques


# ═══════════════════════════════════════════════════════════════════════
#  KEYBOARD VELOCITY CONTROLLER
# ═══════════════════════════════════════════════════════════════════════

class VelocityCommand:
    def __init__(self):
        self.lock = Lock()
        self.lin_x = 0.0
        self.lin_y = 0.0
        self.ang_z = 0.0
        self.reset_flag = False
        self.quit_flag = False
        self._keys_pressed = set()

    def get(self):
        with self.lock:
            return np.array([self.lin_x, self.lin_y, self.ang_z], dtype=np.float32)

    def _update_from_keys(self):
        """Recompute velocity from currently-held keys."""
        with self.lock:
            # Reset to zero, then add from held keys
            self.lin_x = 0.0
            self.lin_y = 0.0
            self.ang_z = 0.0

            if 'up' in self._keys_pressed:
                self.lin_x += VEL_INCREMENT * 5
            if 'down' in self._keys_pressed:
                self.lin_x -= VEL_INCREMENT * 5
            if 'left' in self._keys_pressed:
                self.ang_z += VEL_INCREMENT * 3
            if 'right' in self._keys_pressed:
                self.ang_z -= VEL_INCREMENT * 3
            if 'a' in self._keys_pressed:
                self.lin_y += VEL_INCREMENT * 3
            if 'd' in self._keys_pressed:
                self.lin_y -= VEL_INCREMENT * 3

            # Clamp
            self.lin_x = np.clip(self.lin_x, -MAX_LIN_VEL_X, MAX_LIN_VEL_X)
            self.lin_y = np.clip(self.lin_y, -MAX_LIN_VEL_Y, MAX_LIN_VEL_Y)
            self.ang_z = np.clip(self.ang_z, -MAX_ANG_VEL_Z, MAX_ANG_VEL_Z)

    def start_listener(self):
        if not USE_PYNPUT:
            print("[INFO] No keyboard listener available. Using zero velocity.")
            return

        def on_press(key):
            k = self._key_to_str(key)
            if k:
                if k == 'q' or k == 'esc':
                    self.quit_flag = True
                    return False  # stop listener
                elif k == 'r':
                    with self.lock:
                        self.reset_flag = True
                elif k == 'space':
                    self._keys_pressed.clear()
                    self._update_from_keys()
                else:
                    self._keys_pressed.add(k)
                    self._update_from_keys()

        def on_release(key):
            k = self._key_to_str(key)
            if k:
                self._keys_pressed.discard(k)
                self._update_from_keys()

        listener = pynput_kb.Listener(on_press=on_press, on_release=on_release)
        listener.daemon = True
        listener.start()
        print("[INFO] Keyboard listener started.")

    @staticmethod
    def _key_to_str(key):
        try:
            if hasattr(key, 'char') and key.char:
                return key.char.lower()
        except AttributeError:
            pass
        mapping = {
            pynput_kb.Key.up:    'up',
            pynput_kb.Key.down:  'down',
            pynput_kb.Key.left:  'left',
            pynput_kb.Key.right: 'right',
            pynput_kb.Key.space: 'space',
            pynput_kb.Key.esc:   'esc',
        }
        return mapping.get(key, None)


# ═══════════════════════════════════════════════════════════════════════
#  OBSERVATION BUILDER
# ═══════════════════════════════════════════════════════════════════════

class ObservationBuilder:
    """Assembles the observation vector with history stacking."""

    def __init__(self, mapper: JointMapper, history_len: int = HISTORY_LEN):
        self.mapper = mapper
        self.history_len = history_len
        # Single-frame obs: ang_vel(3) + gravity(3) + cmd(3) + pos_rel(23) + vel_rel(23) + action(23) = 78
        self.single_obs_dim = 3 + 3 + 3 + NUM_JOINTS + NUM_JOINTS + NUM_JOINTS
        self.total_obs_dim = self.single_obs_dim * history_len
        # History buffer: oldest first → newest last
        self.history = deque(maxlen=history_len)
        # Initialize with zeros
        for _ in range(history_len):
            self.history.append(np.zeros(self.single_obs_dim, dtype=np.float32))
        self.last_action = np.zeros(NUM_JOINTS, dtype=np.float32)

    def reset(self):
        for i in range(self.history_len):
            self.history[i] = np.zeros(self.single_obs_dim, dtype=np.float32)
        self.last_action = np.zeros(NUM_JOINTS, dtype=np.float32)

    def build(self, data, model, vel_cmd):
        """Build single-frame obs, push to history, return full stacked obs."""
        # 1) Base angular velocity (body frame) — from gyro sensor
        gyro_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "imu_gyro")
        gyro_adr = model.sensor_adr[gyro_id]
        ang_vel = data.sensordata[gyro_adr:gyro_adr+3].copy()

        # 2) Projected gravity
        quat_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "imu_quat")
        quat_adr = model.sensor_adr[quat_id]
        quat_wxyz = data.sensordata[quat_adr:quat_adr+4].copy()
        proj_grav = get_projected_gravity(quat_wxyz)

        # 3) Velocity commands
        cmd = vel_cmd.copy()

        # 4) Joint positions relative to default
        joint_pos = self.mapper.get_joint_pos(data)
        joint_pos_rel = joint_pos - self.mapper.default_pos

        # 5) Joint velocities
        joint_vel = self.mapper.get_joint_vel(data)

        # 6) Assemble single-frame obs (with scales from training config)
        obs = np.concatenate([
            ang_vel * ANG_VEL_SCALE,         # 3
            proj_grav,                        # 3
            cmd,                              # 3
            joint_pos_rel,                    # 23
            joint_vel * JOINT_VEL_SCALE,      # 23
            self.last_action,                 # 23
        ]).astype(np.float32)

        # Push to history
        self.history.append(obs)

        # Concatenate history: [oldest, ..., newest]
        stacked = np.concatenate(list(self.history))
        return stacked


# ═══════════════════════════════════════════════════════════════════════
#  RESET ROBOT
# ═══════════════════════════════════════════════════════════════════════

def reset_robot(model, data, mapper):
    """Reset robot to default standing pose."""
    mujoco.mj_resetData(model, data)

    # Set pelvis height (from XML: pos="0 0 0.793")
    # Free joint qpos: [x, y, z, qw, qx, qy, qz]
    free_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "floating_base_joint")
    free_adr = model.jnt_qposadr[free_jid]
    data.qpos[free_adr + 0] = 0.0    # x
    data.qpos[free_adr + 1] = 0.0    # y
    data.qpos[free_adr + 2] = 0.793  # z
    data.qpos[free_adr + 3] = 1.0    # qw
    data.qpos[free_adr + 4] = 0.0    # qx
    data.qpos[free_adr + 5] = 0.0    # qy
    data.qpos[free_adr + 6] = 0.0    # qz

    # Set default joint positions
    for i, name in enumerate(JOINT_NAMES):
        data.qpos[mapper.qpos_idx[i]] = mapper.default_pos[i]

    mujoco.mj_forward(model, data)


# ═══════════════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="G1-23DOF Sim2Sim with keyboard control")
    parser.add_argument("--scene", type=str, required=True,
                        help="Path to MuJoCo scene XML (e.g. unitree_mujoco/.../scene_23dof.xml)")
    parser.add_argument("--policy", type=str, required=True,
                        help="Path to exported policy.pt")
    args = parser.parse_args()

    # ── Load policy ──
    print(f"[INFO] Loading policy from: {args.policy}")
    policy = torch.jit.load(args.policy, map_location="cpu")
    policy.eval()
    print("[INFO] Policy loaded successfully.")

    # ── Load MuJoCo model ──
    print(f"[INFO] Loading MuJoCo scene from: {args.scene}")
    model = mujoco.MjModel.from_xml_path(args.scene)
    data = mujoco.MjData(model)

    # Override sim dt to match training
    model.opt.timestep = SIM_DT
    print(f"[INFO] MuJoCo dt = {model.opt.timestep}, decimation = {DECIMATION}, "
          f"control dt = {CONTROL_DT:.4f}s")

    # ── Build joint mapper ──
    mapper = JointMapper(model)
    print(f"[INFO] Mapped {mapper.num_joints} joints successfully.")
    print(f"[INFO] Obs dim per frame: {3+3+3+NUM_JOINTS*3} × {HISTORY_LEN} history = "
          f"{(3+3+3+NUM_JOINTS*3)*HISTORY_LEN}")

    # ── Observation builder ──
    obs_builder = ObservationBuilder(mapper)

    # ── Keyboard controller ──
    vel_cmd = VelocityCommand()
    vel_cmd.start_listener()

    # ── Reset robot ──
    reset_robot(model, data, mapper)

    # ── Launch viewer ──
    print("\n" + "="*60)
    print("  CONTROLS:")
    print("    ↑ / ↓       = forward / backward")
    print("    ← / →       = turn left / turn right")
    print("    A / D        = strafe left / strafe right")
    print("    SPACE        = stop (zero velocity)")
    print("    R            = reset robot")
    print("    Q / ESC      = quit")
    print("="*60 + "\n")

    step_count = 0
    action = np.zeros(NUM_JOINTS, dtype=np.float32)

    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running() and not vel_cmd.quit_flag:
            step_start = time.time()

            # ── Check reset ──
            if vel_cmd.reset_flag:
                with vel_cmd.lock:
                    vel_cmd.reset_flag = False
                reset_robot(model, data, mapper)
                obs_builder.reset()
                action[:] = 0
                step_count = 0
                print("[INFO] Robot reset.")
                continue

            # ── Policy step (every DECIMATION sim steps) ──
            if step_count % DECIMATION == 0:
                # Build observation
                cmd = vel_cmd.get()
                obs_np = obs_builder.build(data, model, cmd)

                # Run policy
                with torch.no_grad():
                    obs_tensor = torch.from_numpy(obs_np).unsqueeze(0).float()
                    action_tensor = policy(obs_tensor)
                    action = action_tensor.squeeze(0).numpy()

                # Clip action (policies typically output in [-1, 1] ish range)
                action = np.clip(action, -10.0, 10.0)

                # Store for next obs
                obs_builder.last_action = action.copy()

                # Compute target joint positions
                target_pos = mapper.default_pos + action * ACTION_SCALE

                # Print velocity command periodically
                if step_count % (DECIMATION * 50) == 0:  # ~1 second
                    print(f"  cmd: vx={cmd[0]:+.2f}  vy={cmd[1]:+.2f}  wz={cmd[2]:+.2f}  |  "
                          f"action_norm={np.linalg.norm(action):.3f}")

            # ── PD control → torques ──
            mapper.apply_torques(data, target_pos)

            # ── Step simulation ──
            mujoco.mj_step(model, data)
            step_count += 1

            # ── Sync viewer ──
            viewer.sync()

            # ── Realtime sleep ──
            elapsed = time.time() - step_start
            sleep_time = SIM_DT - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

    print("[INFO] Done.")


if __name__ == "__main__":
    main()