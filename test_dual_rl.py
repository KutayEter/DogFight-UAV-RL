"""
test_dual_rl.py  –  FINAL BUILD

Düzeltilen sorunlar:
  1. UAV.move_dt = DT (0.05)  — eğitimle aynı fizik adımı; önce 0.015 vardı,
     mavi robot gibi yavaş uçuyordu.
  2. Test EvaderFSMPilot tamamen kaldırıldı; dogfight_env_fsm.EvaderFSMPilot
     doğrudan import ediliyor.  Eğitimde kim varsa testte de o var.
  3. evader_pilot.update() çağrısına lock_percent (0-100) tam gönderiliyor.
  4. reset_round() randomize pozisyon + seed'li FSM reset.
  5. DRAG_ENEMY heading blend açı-wrap düzeltmesi (angle_diff tabanlı).
  6. Tüm wrapper fonksiyonlar DogfightEnvFSMObs'a yönlendirildi.

Kullanım:
  python test_dual_rl.py
  python test_dual_rl.py --difficulty 1.15   # sert mavi
  python test_dual_rl.py --no-nose-cam       # sadece pybullet penceresi
"""

from __future__ import annotations

import argparse
import time
import random
import numpy as np
import pybullet as p
import pybullet_data
import cv2

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

# Eğitim ortamından FSM'i direkt alıyoruz — artık iki ayrı FSM yok.
from dogfight_env_fsm import (
    DogfightEnvFSM,
    DogfightEnvFSMObs,
    EvaderFSMPilot,
    DT,                 # 0.05  — fizik adımı
    ARENA_RADIUS,
    LOCK_DISTANCE,
    LOCK_TAIL_SCORE,
    LOCK_AIM_SCORE,
    LOCK_REQUIRED_TIME,
    angle_diff,
)

from world import create_world as create_world_cinematic


# ---------------------------------------------------------------------------
# Ayarlar
# ---------------------------------------------------------------------------

ROUND_TIME_SEC      = 120
RESET_DELAY_SEC     = 5.0

MISSILE_SPEED       = 2.2
MISSILE_HIT_DIST    = 5.0

SHOW_NOSE_CAMERA    = True
NOSE_CAM_W          = 640
NOSE_CAM_H          = 360
NOSE_CAMERA_RENDERER = p.ER_TINY_RENDERER
NOSE_CAM_EVERY_N    = 6

SMOOTH_FOLLOW_CAM   = True
CAM_DISTANCE        = 34
CAM_PITCH           = -28

RED_CONTROL_MODE    = "RL_ONLY"   # "RL_ONLY" veya "RL_LIGHT_ASSIST"
RED_SPEED_GOVERNOR  = True

SHOW_DEBUG_VECTORS  = False
SHOW_TARGET_LINE    = False
SHOW_FORWARD_LINE   = False


# ---------------------------------------------------------------------------
# UAV  (fizik = eğitimle birebir)
# ---------------------------------------------------------------------------

class UAV:
    """
    PyBullet görsel UAV.

    Kritik: move_dt == DT (0.05) olmalı; aksi takdirde UAV eğitim
    kinematiğiyle uyuşmaz ve mavi düzgün manevra yapamaz.
    """

    def __init__(self, client, start_pos, color, name, blue_difficulty: float = 1.0):
        self.p        = client
        self.name     = name
        self.is_blue  = "BLUE" in name.upper()
        self.pos      = np.array(start_pos, dtype=np.float64)
        self.heading  = np.random.uniform(-np.pi, np.pi)
        self.move_dt  = DT          # ← eğitimle senkron (eski: 0.015)

        if self.is_blue:
            # dogfight_env_fsm.BLUE_PARAMS — difficulty biraz güçlendirilmiş
            self.base_speed  = 9.0  * (0.9 + 0.1 * blue_difficulty)
            self.min_speed   = 6.5
            self.max_speed   = 13.8
            self.accel       = 0.071
            self.turn_rate   = 0.0196
            self.climb_rate  = 0.112
        else:
            # dogfight_env_fsm.RED_PARAMS — kesinlikle değiştirme
            self.base_speed  = 8.0
            self.min_speed   = 5.8
            self.max_speed   = 12.4
            self.accel       = 0.052
            self.turn_rate   = 0.0172
            self.climb_rate  = 0.100

        self.speed    = self.base_speed
        self.bank     = 0.0
        self.pitch    = 0.0
        self.crashed  = False
        self.fall_spd = 0.0
        self.spin     = 0.0

        visual = self.p.createVisualShape(
            shapeType=self.p.GEOM_MESH,
            fileName="model/kty.obj",
            meshScale=[0.2, 0.2, 0.2],
            rgbaColor=color,
        )
        self.body = self.p.createMultiBody(
            baseMass=1,
            baseVisualShapeIndex=visual,
            basePosition=self.pos.tolist(),
        )

    # --- helpers ---------------------------------------------------------------

    def get_position(self) -> np.ndarray:
        return self.pos.copy()

    def reset(self, start_pos: list | np.ndarray, heading: float | None = None):
        self.pos      = np.array(start_pos, dtype=np.float64)
        self.heading  = heading if heading is not None else np.random.uniform(-np.pi, np.pi)
        self.speed    = self.base_speed
        self.bank     = 0.0
        self.pitch    = 0.0
        self.crashed  = False
        self.fall_spd = 0.0
        self.spin     = 0.0
        self.p.resetBasePositionAndOrientation(
            self.body,
            self.pos.tolist(),
            self.p.getQuaternionFromEuler([np.pi / 2, 0, self.heading + np.pi]),
        )

    # --- kinematics (eğitimle birebir) -----------------------------------------

    def step(self, throttle: float, turn: float, climb: float):
        if self.crashed:
            return

        self.speed   = float(np.clip(self.speed + throttle * self.accel,
                                     self.min_speed, self.max_speed))
        self.heading += turn * self.turn_rate
        self.pos[2]  = float(np.clip(self.pos[2] + climb * self.climb_rate, 18.0, 55.0))
        self.pos[0] += np.cos(self.heading) * self.speed * self.move_dt
        self.pos[1] += np.sin(self.heading) * self.speed * self.move_dt

        target_bank  = -turn  * 0.65
        target_pitch =  climb * 0.18
        self.bank  += (target_bank  - self.bank)  * 0.08
        self.pitch += (target_pitch - self.pitch) * 0.06

        orn = self.p.getQuaternionFromEuler([
            np.pi / 2 + self.pitch,
            self.bank,
            self.heading + np.pi,
        ])
        self.p.resetBasePositionAndOrientation(self.body, self.pos.tolist(), orn)

    def crash_update(self, dt: float):
        self.crashed   = True
        self.fall_spd += 18.0 * dt
        self.pos[2]   -= self.fall_spd * dt
        self.pos[2]    = max(1.0, self.pos[2])
        self.pos[0]   += np.cos(self.heading) * self.speed * 0.006
        self.pos[1]   += np.sin(self.heading) * self.speed * 0.006
        self.spin     += 7.0 * dt
        self.heading  += 2.0 * dt

        orn = self.p.getQuaternionFromEuler([
            np.pi / 2 + np.sin(self.spin) * 1.2,
            np.cos(self.spin) * 1.1,
            self.heading + np.pi,
        ])
        self.p.resetBasePositionAndOrientation(self.body, self.pos.tolist(), orn)

        for _ in range(4):
            smoke = self.pos + np.random.uniform(-2.0, 2.0, size=3)
            p.addUserDebugLine(self.pos.tolist(), smoke.tolist(),
                               [0.25, 0.25, 0.25], 3, lifeTime=0.45)


# ---------------------------------------------------------------------------
# Missile
# ---------------------------------------------------------------------------

class Missile:
    def __init__(self):
        self.active = False
        self.pos    = np.zeros(3)
        self.trail  = []

        visual = p.createVisualShape(
            p.GEOM_SPHERE, radius=0.7, rgbaColor=[1, 0.25, 0.05, 1]
        )
        self.body = p.createMultiBody(
            baseMass=0, baseVisualShapeIndex=visual, basePosition=[0, 0, -100]
        )

    def fire(self, start_pos: np.ndarray):
        self.active = True
        self.pos    = np.array(start_pos, dtype=np.float64)
        self.trail  = []
        p.resetBasePositionAndOrientation(
            self.body, self.pos.tolist(), p.getQuaternionFromEuler([0, 0, 0])
        )

    def update(self, target_pos: np.ndarray) -> bool:
        if not self.active:
            return False
        vec  = np.array(target_pos, dtype=np.float64) - self.pos
        dist = float(np.linalg.norm(vec))

        if dist < MISSILE_HIT_DIST:
            self.active = False
            p.resetBasePositionAndOrientation(
                self.body, [0, 0, -100], p.getQuaternionFromEuler([0, 0, 0])
            )
            return True

        self.pos += vec / (dist + 1e-6) * MISSILE_SPEED
        p.resetBasePositionAndOrientation(
            self.body, self.pos.tolist(), p.getQuaternionFromEuler([0, 0, 0])
        )

        self.trail.append(self.pos.copy())
        if len(self.trail) > 30:
            self.trail.pop(0)
        for i in range(1, len(self.trail)):
            p.addUserDebugLine(
                self.trail[i - 1].tolist(), self.trail[i].tolist(),
                [1, 0.45, 0.05], 3, lifeTime=0.18
            )
        return False

    def hide(self):
        self.active = False
        self.trail  = []
        p.resetBasePositionAndOrientation(
            self.body, [0, 0, -100], p.getQuaternionFromEuler([0, 0, 0])
        )


# ---------------------------------------------------------------------------
# Explosion
# ---------------------------------------------------------------------------

class Explosion:
    def __init__(self):
        self.active     = False
        self.center     = np.zeros(3)
        self.start_time = 0.0

    def trigger(self, pos: np.ndarray):
        self.active     = True
        self.center     = np.array(pos, dtype=np.float64)
        self.start_time = time.time()

    def update(self):
        if not self.active:
            return
        elapsed = time.time() - self.start_time
        if elapsed > 1.2:
            self.active = False
            return
        radius      = 2 + elapsed * 14
        color_power = max(0.0, 1.0 - elapsed / 1.2)
        for _ in range(8):
            offset = np.random.uniform(-radius, radius, size=3)
            p.addUserDebugLine(
                self.center.tolist(), (self.center + offset).tolist(),
                [1, 0.25 * color_power, 0], 3, lifeTime=0.15
            )


# ---------------------------------------------------------------------------
# Yardımcı fonksiyonlar (DogfightEnvFSMObs'a yönlendirilmiş)
# ---------------------------------------------------------------------------

def tail_score(chaser: UAV, evader: UAV) -> float:
    return DogfightEnvFSMObs.tail_score(chaser, evader)

def aim_score_2d(chaser: UAV, evader: UAV) -> float:
    return DogfightEnvFSMObs.aim2d_score(chaser, evader)

def altitude_score(chaser: UAV, evader: UAV) -> float:
    return DogfightEnvFSMObs.altitude_score(chaser, evader)

def aim_score_3d(chaser: UAV, evader: UAV) -> float:
    return DogfightEnvFSMObs.aim3d_score(chaser, evader)


def lock_quality_rt(distance: float, tail: float, aim2d: float, alt: float) -> float:
    q_dist = float(np.clip((34.0 - distance) / 16.0,  0.0, 1.0))
    q_tail = float(np.clip((tail   - 0.78)   / 0.20,  0.0, 1.0))
    q_aim  = float(np.clip((aim2d  - 0.80)   / 0.18,  0.0, 1.0))
    q_alt  = float(np.clip((alt    - 0.55)   / 0.35,  0.0, 1.0))
    return float(q_dist * q_tail * q_aim * q_alt)


def update_lock_timer(lock_timer: float, dt: float,
                      distance: float, tail: float,
                      aim2d: float, alt: float,
                      missile_active: bool) -> tuple[float, str]:
    if missile_active:
        return lock_timer, "MISSILE ACTIVE"

    hard = (distance < LOCK_DISTANCE and tail > LOCK_TAIL_SCORE
            and aim2d > LOCK_AIM_SCORE and alt > 0.70)
    soft = (distance < 30.0 and tail > 0.82
            and aim2d > 0.84 and alt > 0.52)
    q    = lock_quality_rt(distance, tail, aim2d, alt)

    if hard:
        lock_timer += dt
        status = "HARD LOCK"
    elif soft:
        lock_timer += dt * (0.25 + 0.45 * q)
        status = "SOFT LOCK"
    else:
        lock_timer = max(0.0, lock_timer - dt * 1.10)
        status = "SEARCHING"

    return float(np.clip(lock_timer, 0.0, LOCK_REQUIRED_TIME)), status


# ---------------------------------------------------------------------------
# Normalizasyon yükleme
# ---------------------------------------------------------------------------

def load_norm(path: str, env_cls) -> VecNormalize:
    dummy = DummyVecEnv([lambda: env_cls()])
    norm  = VecNormalize.load(path, dummy)
    norm.training    = False
    norm.norm_reward = False
    return norm


# ---------------------------------------------------------------------------
# Round sıfırlama (randomize — artık sabit pozisyon yok)
# ---------------------------------------------------------------------------

def reset_round(chaser: UAV, evader: UAV,
                missile: Missile, evader_pilot: EvaderFSMPilot,
                rng: np.random.Generator):
    """
    Her round'u rastgele pozisyon + heading ile başlatır.
    Eğitim ortamının scenario mantığını basitçe yansıtır.
    """
    base_heading = rng.uniform(-np.pi, np.pi)
    cx = rng.uniform(-30, 30)
    cy = rng.uniform(-30, 30)
    center = np.array([cx, cy, 0.0])

    evader_pos  = center + np.array([np.cos(base_heading) * 70,
                                     np.sin(base_heading) * 70, 30.0])
    chaser_pos  = center - np.array([np.cos(base_heading) * 90,
                                     np.sin(base_heading) * 90, 0.0])
    chaser_pos[2] = 30.0

    evader_pos  = np.clip(evader_pos,  [-200, -200, 22], [200, 200, 50])
    chaser_pos  = np.clip(chaser_pos,  [-200, -200, 22], [200, 200, 50])

    chaser_heading = base_heading + rng.uniform(-0.8, 0.8)
    evader_heading = base_heading + rng.uniform(-0.7, 0.7)

    chaser.reset(chaser_pos, chaser_heading)
    evader.reset(evader_pos,  evader_heading)
    missile.hide()
    evader_pilot.reset(rng)   # seed'li reset → tekrarlanabilir manevra zinciri


# ---------------------------------------------------------------------------
# Kamera
# ---------------------------------------------------------------------------

_cam_target_smoothed = None
_cam_yaw_smoothed    = None


def _smooth_angle_deg(current: float, target: float, alpha: float) -> float:
    diff = (target - current + 180.0) % 360.0 - 180.0
    return current + diff * alpha


def update_follow_camera(target: UAV):
    global _cam_target_smoothed, _cam_yaw_smoothed

    pos         = target.get_position().astype(float)
    desired_yaw = float(np.degrees(target.heading) - 90.0)

    if not SMOOTH_FOLLOW_CAM:
        p.resetDebugVisualizerCamera(
            cameraDistance=CAM_DISTANCE, cameraYaw=desired_yaw,
            cameraPitch=CAM_PITCH, cameraTargetPosition=pos.tolist()
        )
        return

    if _cam_target_smoothed is None:
        _cam_target_smoothed = pos.copy()
        _cam_yaw_smoothed    = desired_yaw
    else:
        if np.linalg.norm(pos - _cam_target_smoothed) > 95.0:
            _cam_target_smoothed = pos.copy()
            _cam_yaw_smoothed    = desired_yaw
        else:
            _cam_target_smoothed += (pos - _cam_target_smoothed) * 0.10
            _cam_yaw_smoothed     = _smooth_angle_deg(_cam_yaw_smoothed, desired_yaw, 0.08)

    p.resetDebugVisualizerCamera(
        cameraDistance=CAM_DISTANCE, cameraYaw=_cam_yaw_smoothed,
        cameraPitch=CAM_PITCH, cameraTargetPosition=_cam_target_smoothed.tolist()
    )


# ---------------------------------------------------------------------------
# Kamera görüntüsü & HUD
# ---------------------------------------------------------------------------

def get_nose_camera(chaser: UAV) -> np.ndarray:
    pos     = chaser.get_position()
    cam_pos = np.array([pos[0], pos[1], pos[2] + 0.65])
    fwd     = np.array([np.cos(chaser.heading), np.sin(chaser.heading), 0.0])
    target  = cam_pos + fwd * 150.0

    view = p.computeViewMatrix(
        cameraEyePosition=cam_pos.tolist(),
        cameraTargetPosition=target.tolist(),
        cameraUpVector=[0, 0, 1],
    )
    proj = p.computeProjectionMatrixFOV(
        fov=78, aspect=NOSE_CAM_W / NOSE_CAM_H, nearVal=0.1, farVal=500
    )
    img = p.getCameraImage(
        width=NOSE_CAM_W, height=NOSE_CAM_H,
        viewMatrix=view, projectionMatrix=proj,
        renderer=NOSE_CAMERA_RENDERER,
    )
    rgb = np.reshape(img[2], (NOSE_CAM_H, NOSE_CAM_W, 4))[:, :, :3]
    return rgb.copy()


def draw_hud(frame_rgb: np.ndarray, hud_lines: list[str], lock_pct: int):
    frame = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
    cx, cy = NOSE_CAM_W // 2, NOSE_CAM_H // 2

    lock_color = (0, 255, 0)
    if lock_pct > 70:
        lock_color = (0, 0, 255)
    elif lock_pct > 30:
        lock_color = (0, 255, 255)

    cv2.line(frame,   (cx - 22, cy),      (cx + 22, cy),      lock_color, 1)
    cv2.line(frame,   (cx, cy - 22),      (cx, cy + 22),      lock_color, 1)
    cv2.circle(frame, (cx, cy), 34, lock_color, 1)
    cv2.circle(frame, (cx, cy),  6, lock_color, 1)

    x, y = NOSE_CAM_W - 285, 30
    for line in hud_lines:
        cv2.putText(frame, line, (x, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
        y += 24

    cv2.imshow("RED NOSE CAMERA", frame)
    cv2.waitKey(1)


def draw_debug(chaser: UAV, evader: UAV):
    if not SHOW_DEBUG_VECTORS:
        return
    c = chaser.get_position()
    e = evader.get_position()
    if SHOW_TARGET_LINE:
        p.addUserDebugLine(c.tolist(), e.tolist(), [1, 0.9, 0], 2, lifeTime=0.2)
    fwd = np.array([np.cos(chaser.heading), np.sin(chaser.heading), 0])
    lft = np.array([np.cos(chaser.heading + 0.45), np.sin(chaser.heading + 0.45), 0])
    rgt = np.array([np.cos(chaser.heading - 0.45), np.sin(chaser.heading - 0.45), 0])
    p.addUserDebugLine(c.tolist(), (c + lft * 55).tolist(), [0, 1, 0], 1, lifeTime=0.2)
    p.addUserDebugLine(c.tolist(), (c + rgt * 55).tolist(), [0, 1, 0], 1, lifeTime=0.2)
    if SHOW_FORWARD_LINE:
        p.addUserDebugLine(c.tolist(), (c + fwd * 70).tolist(), [0, 0.8, 1], 1, lifeTime=0.2)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",      default="models/ppo_red_fsm_v1_final.zip")
    parser.add_argument("--norm",       default="models/red_fsm_vecnormalize.pkl")
    parser.add_argument("--difficulty", type=float, default=1.0,
                        help="Mavi FSM zorluğu: 0.6 kolay / 1.0 normal / 1.15 sert")
    parser.add_argument("--no-nose-cam", dest="nose_cam", action="store_false")
    parser.add_argument("--seed",       type=int, default=0)
    args = parser.parse_args()

    global SHOW_NOSE_CAMERA
    SHOW_NOSE_CAMERA = args.nose_cam

    # --- Model yükle ----------------------------------------------------------
    chaser_model = PPO.load(args.model)
    chaser_norm  = load_norm(args.norm, DogfightEnvFSM)

    # --- PyBullet -------------------------------------------------------------
    p.connect(p.GUI)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, 0)

    for flag in [
        p.COV_ENABLE_GUI,
        p.COV_ENABLE_SHADOWS,
        p.COV_ENABLE_RGB_BUFFER_PREVIEW,
        p.COV_ENABLE_DEPTH_BUFFER_PREVIEW,
        p.COV_ENABLE_SEGMENTATION_MARK_PREVIEW,
    ]:
        p.configureDebugVisualizer(flag, 0)
    try:
        p.configureDebugVisualizer(p.COV_ENABLE_SINGLE_STEP_RENDERING, 0)
    except Exception:
        pass

    create_world_cinematic(detail="medium", show_arena_rings=False, show_grid=False)

    rng = np.random.default_rng(args.seed)

    chaser      = UAV(p, [0, -120, 30], [1, 0.1, 0.1, 1], "RED_RL")
    evader      = UAV(p, [120, 60, 30], [0.1, 0.3, 1, 1], "BLUE_FSM",
                      blue_difficulty=args.difficulty)
    evader_pilot = EvaderFSMPilot(difficulty=args.difficulty)
    evader_pilot.reset(rng)
    missile     = Missile()
    explosion   = Explosion()

    red_score   = 0
    blue_score  = 0
    lock_timer  = 0.0
    round_start = time.time()
    last_time   = time.time()
    round_over  = False
    round_over_t = 0.0
    status_text  = "MISSION ACTIVE"
    frame        = 0
    prev_dist    = None          # lock_timer hesabı için önceki mesafe

    # -------------------------------------------------------------------------
    # Ana döngü
    # -------------------------------------------------------------------------
    while True:
        now    = time.time()
        dt_r   = now - last_time   # gerçek zaman adımı (kamera/animasyon için)
        last_time = now

        remaining = max(0.0, ROUND_TIME_SEC - (now - round_start))

        pos_r = chaser.get_position()
        pos_b = evader.get_position()
        dist  = float(np.linalg.norm(pos_b - pos_r))

        t_sc  = tail_score(chaser, evader)
        a2d   = aim_score_2d(chaser, evader)
        alt   = altitude_score(chaser, evader)
        a3d   = aim_score_3d(chaser, evader)

        if not round_over:
            # ----- Kırmızı: PPO ------
            obs    = DogfightEnvFSMObs.build_chaser(chaser, evader,
                                                     prev_distance=prev_dist,
                                                     lock_timer=lock_timer)
            obs_n  = chaser_norm.normalize_obs(obs.reshape(1, -1))
            action, _ = chaser_model.predict(obs_n, deterministic=True)
            action    = action[0].copy()
            raw_action = action.copy()

            if RED_CONTROL_MODE == "RL_LIGHT_ASSIST":
                fwd_b   = np.array([np.cos(evader.heading), np.sin(evader.heading), 0.0])
                lead_t  = np.clip(dist / 120.0, 0.35, 1.25)
                lead_pt = pos_b + fwd_b * evader.speed * lead_t
                d_hd    = np.arctan2(lead_pt[1] - pos_r[1], lead_pt[0] - pos_r[0])
                h_err   = angle_diff(chaser.heading, d_hd)
                l_turn  = np.clip(h_err * 1.45, -1.0, 1.0)
                l_clmb  = np.clip((pos_b[2] - pos_r[2]) * 0.055, -0.65, 0.65)
                action[1] = np.clip(0.82 * raw_action[1] + 0.18 * l_turn,  -1.0, 1.0)
                action[2] = np.clip(0.88 * raw_action[2] + 0.12 * l_clmb, -1.0, 1.0)

            if RED_SPEED_GOVERNOR:
                clos = chaser.speed - evader.speed
                if   dist < 24 and clos > -0.2:
                    action[0] = min(action[0], -0.65)
                elif dist < 38 and clos > 0.15:
                    action[0] = min(action[0], -0.25)
                elif dist < 55 and clos > 0.55:
                    action[0] = min(action[0],  0.05)

            action = np.clip(action, -1.0, 1.0)

            # ----- Mavi: FSM (eğitimle aynı) ------
            lock_pct = float(min(100.0, (lock_timer / LOCK_REQUIRED_TIME) * 100.0))
            blue_action = evader_pilot.update(evader, chaser, frame,
                                              t_sc, a3d, lock_pct)

            # ----- Fizik adımları ------
            chaser.step(*action)
            evader.step(*blue_action)

            # ----- Güncelle ------
            dist  = float(np.linalg.norm(evader.get_position() - chaser.get_position()))
            prev_dist = dist
            t_sc  = tail_score(chaser, evader)
            a2d   = aim_score_2d(chaser, evader)
            alt   = altitude_score(chaser, evader)
            a3d   = aim_score_3d(chaser, evader)

            lock_timer, status_text = update_lock_timer(
                lock_timer, DT, dist, t_sc, a2d, alt, missile.active
            )

            # ----- Füze ------
            if lock_timer >= LOCK_REQUIRED_TIME and not missile.active:
                missile.fire(chaser.get_position())
                lock_timer  = 0.0
                status_text = "MISSILE AWAY"

            hit = missile.update(evader.get_position())
            if hit:
                red_score  += 1
                explosion.trigger(evader.get_position())
                evader.crashed  = True
                evader.fall_spd = 0.0
                evader.spin     = 0.0
                round_over      = True
                round_over_t    = now
                status_text     = "MISSILE HIT - BLUE FALLING"

            if remaining <= 0:
                blue_score += 1
                round_over  = True
                round_over_t = now
                status_text = "TIME EXPIRED - BLUE SURVIVED"

        else:
            explosion.update()
            if evader.crashed:
                evader.crash_update(dt_r)

            if now - round_over_t > RESET_DELAY_SEC:
                reset_round(chaser, evader, missile, evader_pilot, rng)
                round_start = time.time()
                lock_timer  = 0.0
                prev_dist   = None
                round_over  = False
                status_text = "MISSION ACTIVE"

        explosion.update()

        lock_pct_int = min(100, int((lock_timer / LOCK_REQUIRED_TIME) * 100))

        if frame % NOSE_CAM_EVERY_N == 0:
            draw_debug(chaser, evader)

            if SHOW_NOSE_CAMERA:
                nose = get_nose_camera(chaser)
                hud  = [
                    f"TIME:  {remaining:05.1f}s",
                    f"SCORE  R:{red_score}  B:{blue_score}",
                    f"DIST:  {dist:05.1f}m",
                    f"TAIL:  {t_sc:.2f}",
                    f"AIM2D: {a2d:.2f}",
                    f"ALT:   {alt:.2f}",
                    f"AIM3D: {a3d:.2f}",
                    f"LOCK:  {lock_pct_int:03d}%",
                    f"RED:   {RED_CONTROL_MODE}",
                    f"BLUE:  {evader_pilot.state}",
                    status_text,
                ]
                draw_hud(nose, hud, lock_pct_int)

        update_follow_camera(chaser)
        p.stepSimulation()
        time.sleep(1 / 90)
        frame += 1


if __name__ == "__main__":
    main()
