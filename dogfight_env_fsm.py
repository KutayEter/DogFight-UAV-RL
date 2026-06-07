"""
dogfight_env_fsm.py

Professional red RL training environment for the UAV dogfight simulator.

Goal:
- Train RED as the real PPO decision maker.
- BLUE is a strong FSM evasive pilot.
- Reward is not only "get closer"; it teaches tail position, 3D aim,
  altitude alignment, lock quality, and sustained lock time.

This environment is intentionally PyBullet-free for fast training.
It mirrors the kinematic controls used in test_dual_rl_v7_fsm_red.py.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import gymnasium as gym
from gymnasium import spaces
import numpy as np


DT = 0.05
ARENA_RADIUS = 220.0
MAX_ARENA_RADIUS = 340.0

LOCK_DISTANCE = 18.0
LOCK_TAIL_SCORE = 0.92
LOCK_AIM_SCORE = 0.95
LOCK_REQUIRED_TIME = 5.0

OBS_SIZE = 26


def angle_diff(a: float, b: float) -> float:
    """Smallest signed angular difference from a to b."""
    return float((b - a + np.pi) % (2 * np.pi) - np.pi)


def safe_norm(v: np.ndarray) -> float:
    return float(np.linalg.norm(v) + 1e-8)


@dataclass
class UAVParams:
    base_speed: float
    min_speed: float
    max_speed: float
    accel: float
    turn_rate: float
    climb_rate: float


RED_PARAMS = UAVParams(
    base_speed=8.0,
    min_speed=5.8,
    max_speed=12.4,
    accel=0.052,
    turn_rate=0.0172,
    climb_rate=0.100,
)

BLUE_PARAMS = UAVParams(
    base_speed=8.5,
    min_speed=6.2,
    max_speed=12.8,
    accel=0.063,
    turn_rate=0.0182,
    climb_rate=0.098,
)


class SimpleUAV:
    def __init__(self, params: UAVParams, start_pos: np.ndarray):
        self.params = params
        self.start_pos = np.array(start_pos, dtype=np.float32)
        self.pos = self.start_pos.copy()
        self.heading = 0.0
        self.speed = params.base_speed
        self.prev_pos = self.pos.copy()

    def reset(self, pos: np.ndarray, heading: float, speed: Optional[float] = None):
        self.pos = np.array(pos, dtype=np.float32)
        self.prev_pos = self.pos.copy()
        self.heading = float(heading)
        self.speed = float(self.params.base_speed if speed is None else speed)

    def step(self, throttle: float, turn: float, climb: float):
        throttle = float(np.clip(throttle, -1.0, 1.0))
        turn = float(np.clip(turn, -1.0, 1.0))
        climb = float(np.clip(climb, -1.0, 1.0))

        self.prev_pos = self.pos.copy()

        self.speed = float(np.clip(
            self.speed + throttle * self.params.accel,
            self.params.min_speed,
            self.params.max_speed,
        ))
        self.heading = float(self.heading + turn * self.params.turn_rate)
        self.pos[2] = float(np.clip(self.pos[2] + climb * self.params.climb_rate, 18.0, 55.0))

        self.pos[0] += np.cos(self.heading) * self.speed * DT
        self.pos[1] += np.sin(self.heading) * self.speed * DT

    def get_position(self) -> np.ndarray:
        return self.pos.copy()


class DogfightEnvFSMObs:
    """Shared observation/score helpers for training and PyBullet test scripts."""

    @staticmethod
    def _pos(obj) -> np.ndarray:
        if hasattr(obj, "get_position"):
            return np.array(obj.get_position(), dtype=np.float32)
        return np.array(obj.pos, dtype=np.float32)

    @staticmethod
    def angle_diff(a: float, b: float) -> float:
        return angle_diff(a, b)

    @staticmethod
    def tail_score(chaser, evader) -> float:
        c = DogfightEnvFSMObs._pos(chaser)
        e = DogfightEnvFSMObs._pos(evader)
        vec = c - e
        angle_from_evader_to_chaser = np.arctan2(vec[1], vec[0])
        diff = abs(angle_diff(evader.heading + np.pi, angle_from_evader_to_chaser))
        return float((np.cos(diff) + 1.0) / 2.0)

    @staticmethod
    def aim2d_score(chaser, evader) -> float:
        c = DogfightEnvFSMObs._pos(chaser)
        e = DogfightEnvFSMObs._pos(evader)
        vec = e - c
        desired_heading = np.arctan2(vec[1], vec[0])
        diff = abs(angle_diff(chaser.heading, desired_heading))
        return float((np.cos(diff) + 1.0) / 2.0)

    @staticmethod
    def altitude_score(chaser, evader) -> float:
        c = DogfightEnvFSMObs._pos(chaser)
        e = DogfightEnvFSMObs._pos(evader)
        alt_error = abs(float(e[2] - c[2]))
        # 0 m diff -> 1.0, 8 m diff -> ~0.51, 15 m diff -> ~0.20
        return float(np.exp(-alt_error / 12.0))

    @staticmethod
    def aim3d_score(chaser, evader) -> float:
        return float(DogfightEnvFSMObs.aim2d_score(chaser, evader) * DogfightEnvFSMObs.altitude_score(chaser, evader))

    @staticmethod
    def lock_quality(chaser, evader) -> float:
        c = DogfightEnvFSMObs._pos(chaser)
        e = DogfightEnvFSMObs._pos(evader)
        distance = float(np.linalg.norm(e - c))
        tail = DogfightEnvFSMObs.tail_score(chaser, evader)
        aim3d = DogfightEnvFSMObs.aim3d_score(chaser, evader)

        # Smooth quality, not a hard gate. This gives PPO gradients before the exact lock gate.
        q_dist = float(np.clip((65.0 - distance) / 47.0, 0.0, 1.0))
        q_tail = float(np.clip((tail - 0.55) / 0.45, 0.0, 1.0))
        q_aim = float(np.clip((aim3d - 0.55) / 0.45, 0.0, 1.0))
        return float(q_dist * q_tail * q_aim)

    @staticmethod
    def build_chaser(chaser, evader, prev_distance: Optional[float] = None, lock_timer: float = 0.0) -> np.ndarray:
        c = DogfightEnvFSMObs._pos(chaser)
        e = DogfightEnvFSMObs._pos(evader)
        rel = e - c
        distance = float(np.linalg.norm(rel) + 1e-8)

        bearing = np.arctan2(rel[1], rel[0])
        bearing_error = angle_diff(chaser.heading, bearing)

        evader_from_chaser = np.arctan2(c[1] - e[1], c[0] - e[0])
        tail_error = angle_diff(evader.heading + np.pi, evader_from_chaser)

        alt_error = float(rel[2])
        horizontal_distance = float(np.linalg.norm(rel[:2]) + 1e-8)
        vertical_angle = float(np.arctan2(rel[2], horizontal_distance))

        if prev_distance is None:
            closing_rate = 0.0
        else:
            closing_rate = float((prev_distance - distance) / DT)

        tail = DogfightEnvFSMObs.tail_score(chaser, evader)
        aim2d = DogfightEnvFSMObs.aim2d_score(chaser, evader)
        alt_score = DogfightEnvFSMObs.altitude_score(chaser, evader)
        lock_q = DogfightEnvFSMObs.lock_quality(chaser, evader)

        chaser_center = float(np.linalg.norm(c[:2]))
        evader_center = float(np.linalg.norm(e[:2]))
        speed_diff = float(chaser.speed - evader.speed)

        obs = np.array([
            rel[0] / 400.0,
            rel[1] / 400.0,
            rel[2] / 80.0,
            distance / 650.0,

            np.sin(chaser.heading),
            np.cos(chaser.heading),
            np.sin(evader.heading),
            np.cos(evader.heading),

            chaser.speed / 15.0,
            evader.speed / 15.0,
            speed_diff / 10.0,

            np.sin(bearing_error),
            np.cos(bearing_error),
            np.sin(tail_error),
            np.cos(tail_error),

            alt_error / 80.0,
            vertical_angle / 0.75,
            closing_rate / 18.0,

            tail,
            aim2d,
            alt_score,
            lock_q,
            np.clip(lock_timer / LOCK_REQUIRED_TIME, 0.0, 1.0),

            chaser_center / 300.0,
            evader_center / 300.0,
            np.clip((ARENA_RADIUS - evader_center) / ARENA_RADIUS, -1.0, 1.0),
        ], dtype=np.float32)

        return np.clip(obs, -1.0, 1.0)


class EvaderFSMPilot:
    CRUISE = "CRUISE"
    BREAK_LEFT = "BREAK_LEFT"
    BREAK_RIGHT = "BREAK_RIGHT"
    SCISSORS = "SCISSORS"
    HIGH_G_TURN = "HIGH_G_TURN"
    VERTICAL_CLIMB = "VERTICAL_CLIMB"
    VERTICAL_DIVE = "VERTICAL_DIVE"
    SPLIT_S = "SPLIT_S"
    DRAG_ENEMY = "DRAG_ENEMY"
    LAST_DITCH_ESCAPE = "LAST_DITCH_ESCAPE"

    def __init__(self, difficulty: float = 1.0):
        self.difficulty = float(np.clip(difficulty, 0.25, 1.25))
        self.state = self.CRUISE
        self.state_start_frame = 0
        self.state_duration = 120
        self.scissors_dir = 1.0
        self.preferred_break_dir = 1.0
        self.last_distance = None
        self.rng = np.random.default_rng()

    def reset(self, rng=None):
        self.rng = rng if rng is not None else np.random.default_rng()
        self.state = self.CRUISE
        self.state_start_frame = 0
        self.state_duration = int(self.rng.integers(110, 190))
        self.scissors_dir = float(self.rng.choice([-1.0, 1.0]))
        self.preferred_break_dir = float(self.rng.choice([-1.0, 1.0]))
        self.last_distance = None

    def _choice(self, values):
        return values[int(self.rng.integers(0, len(values)))]

    def _set_state(self, new_state: str, frame: int, duration: int):
        if new_state != self.state:
            self.state = new_state
            self.state_start_frame = frame
            self.state_duration = int(duration)
            self.scissors_dir = float(self.rng.choice([-1.0, 1.0]))
            self.preferred_break_dir = float(self.rng.choice([-1.0, 1.0]))

    def _age(self, frame: int) -> int:
        return int(frame - self.state_start_frame)

    def _choose_state(self, evader, chaser, frame: int, distance: float, tail: float, aim3d: float, arena_dist: float):
        blue_pos = evader.get_position()
        altitude = float(blue_pos[2])

        if arena_dist > ARENA_RADIUS * 0.96:
            self._set_state(self.DRAG_ENEMY, frame, int(self.rng.integers(85, 125)))
            return

        if distance < 32 and tail > 0.84 and aim3d > 0.82:
            self._set_state(
                self._choice([self.LAST_DITCH_ESCAPE, self.SPLIT_S, self.HIGH_G_TURN, self.SCISSORS]),
                frame,
                int(self.rng.integers(80, 130)),
            )
            return

        if distance < 80 and (aim3d > 0.64 or tail > 0.68):
            self._set_state(
                self._choice([
                    self.BREAK_LEFT,
                    self.BREAK_RIGHT,
                    self.SCISSORS,
                    self.HIGH_G_TURN,
                    self.VERTICAL_CLIMB if altitude < 48 else self.VERTICAL_DIVE,
                ]),
                frame,
                int(self.rng.integers(85, 150)),
            )
            return

        if distance < 145:
            self._set_state(
                self._choice([self.SCISSORS, self.DRAG_ENEMY, self.VERTICAL_CLIMB, self.VERTICAL_DIVE]),
                frame,
                int(self.rng.integers(105, 180)),
            )
            return

        self._set_state(self.CRUISE, frame, int(self.rng.integers(130, 220)))

    def update(self, evader, chaser, frame: int, tail: float, aim3d: float, lock_percent: float) -> np.ndarray:
        blue_pos = evader.get_position()
        red_pos = chaser.get_position()
        rel = blue_pos - red_pos
        distance = float(np.linalg.norm(rel))
        arena_dist = float(np.linalg.norm(blue_pos[:2]))

        if self.last_distance is None:
            closing_rate = 0.0
        else:
            closing_rate = self.last_distance - distance
        self.last_distance = distance

        state_expired = self._age(frame) >= self.state_duration
        lock_danger = lock_percent > 35 or (distance < 48 and tail > 0.78 and aim3d > 0.76)
        closing_danger = distance < 95 and closing_rate > 0.20

        if state_expired or lock_danger or closing_danger:
            self._choose_state(evader, chaser, frame, distance, tail, aim3d, arena_dist)

        away_heading = np.arctan2(rel[1], rel[0])
        to_center_heading = np.arctan2(-blue_pos[1], -blue_pos[0])
        edge_bias = float(np.clip((arena_dist - ARENA_RADIUS * 0.72) / (ARENA_RADIUS * 0.28), 0.0, 1.0))
        age = self._age(frame)

        desired_heading = away_heading
        throttle = 0.66
        target_alt = 31.0
        d = self.difficulty

        if self.state == self.CRUISE:
            desired_heading = away_heading + d * (0.58 * np.sin(frame * 0.030) + 0.28 * np.sin(frame * 0.011))
            throttle = 0.60
            target_alt = 31.0 + d * 3.5 * np.sin(frame * 0.020)

        elif self.state == self.BREAK_LEFT:
            desired_heading = away_heading + d * (1.55 + 0.25 * np.sin(age * 0.12))
            throttle = 0.92
            target_alt = 32.0 + d * 4.7 * np.sin(age * 0.055)

        elif self.state == self.BREAK_RIGHT:
            desired_heading = away_heading - d * (1.55 + 0.25 * np.sin(age * 0.12))
            throttle = 0.92
            target_alt = 32.0 + d * 4.7 * np.sin(age * 0.055)

        elif self.state == self.SCISSORS:
            phase_dir = 1.0 if np.sin(age * 0.115) >= 0 else -1.0
            desired_heading = away_heading + d * (phase_dir * 1.20 + 0.32 * np.sin(age * 0.24))
            throttle = 0.72
            target_alt = 30.0 + d * 4.2 * np.sin(age * 0.085)

        elif self.state == self.HIGH_G_TURN:
            direction = self.preferred_break_dir
            desired_heading = evader.heading + direction * d * 1.90
            throttle = 0.86
            target_alt = 31.5 + d * 2.8 * np.sin(age * 0.08)

        elif self.state == self.VERTICAL_CLIMB:
            desired_heading = away_heading + d * 0.52 * np.sin(age * 0.10)
            throttle = 0.98
            target_alt = 52.0

        elif self.state == self.VERTICAL_DIVE:
            desired_heading = away_heading + d * 0.82 * np.sin(age * 0.12)
            throttle = 0.98
            target_alt = 19.0

        elif self.state == self.SPLIT_S:
            direction = self.preferred_break_dir
            desired_heading = evader.heading + direction * d * 2.25
            throttle = 0.92
            target_alt = 19.0 if age < self.state_duration * 0.65 else 29.0

        elif self.state == self.DRAG_ENEMY:
            drag_heading = away_heading + d * 0.72 * np.sin(age * 0.055)
            state_error = angle_diff(evader.heading, drag_heading)
            center_error = angle_diff(evader.heading, to_center_heading)
            desired_error = (1.0 - edge_bias) * state_error + edge_bias * center_error
            turn = np.clip(desired_error * 2.65, -1.0, 1.0)
            climb = np.clip((30.0 + d * 5.8 * np.sin(age * 0.040) - blue_pos[2]) * 0.18, -1.0, 1.0)
            throttle = 0.77
            return np.array([throttle, turn, climb], dtype=np.float32)

        elif self.state == self.LAST_DITCH_ESCAPE:
            direction = self.preferred_break_dir
            jink = d * 0.62 * np.sin(age * 0.42)
            desired_heading = away_heading + direction * d * 2.05 + jink
            throttle = 1.00
            target_alt = 18.5 if blue_pos[2] > 31.0 else 53.0

        if distance < 95:
            throttle = max(throttle, 0.82)
        if lock_percent > 25:
            throttle = max(throttle, 0.90)

        state_error = angle_diff(evader.heading, desired_heading)
        center_error = angle_diff(evader.heading, to_center_heading)
        mixed_error = (1.0 - edge_bias) * state_error + edge_bias * center_error

        turn = np.clip(mixed_error * 2.75, -1.0, 1.0)
        climb = np.clip((target_alt - blue_pos[2]) * 0.18, -1.0, 1.0)

        if lock_percent > 20 and self.state != self.DRAG_ENEMY:
            turn = np.clip(turn + 0.16 * np.sin(frame * 0.47), -1.0, 1.0)
            climb = np.clip(climb + 0.14 * np.sin(frame * 0.31), -1.0, 1.0)

        return np.array([throttle, turn, climb], dtype=np.float32)


class DogfightEnvFSM(gym.Env):
    """
    RED PPO training environment against BLUE FSM.

    Action: [throttle, turn, climb]
    Observation: 26 features including 3D aim, altitude alignment, lock quality,
    closing rate and lock timer.
    """

    metadata = {"render_modes": []}

    def __init__(self, blue_difficulty: float = 1.0, max_steps: int = 1800):
        super().__init__()
        self.action_space = spaces.Box(
            low=np.array([-1.0, -1.0, -1.0], dtype=np.float32),
            high=np.array([1.0, 1.0, 1.0], dtype=np.float32),
            dtype=np.float32,
        )
        self.observation_space = spaces.Box(-1.0, 1.0, shape=(OBS_SIZE,), dtype=np.float32)

        self.blue_difficulty = float(blue_difficulty)
        self.max_steps = int(max_steps)

        self.chaser = SimpleUAV(RED_PARAMS, np.array([0, -120, 30], dtype=np.float32))
        self.evader = SimpleUAV(BLUE_PARAMS, np.array([120, 60, 30], dtype=np.float32))
        self.evader_pilot = EvaderFSMPilot(difficulty=blue_difficulty)

        self.frame = 0
        self.prev_distance = None
        self.lock_timer = 0.0
        self.prev_action = np.zeros(3, dtype=np.float32)
        self.last_info = {}

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        # Scenario randomization: red starts behind/offset/head-on sometimes.
        scenario = int(self.np_random.integers(0, 4))
        center = np.array([
            self.np_random.uniform(-35, 35),
            self.np_random.uniform(-35, 35),
            self.np_random.uniform(27, 38),
        ], dtype=np.float32)

        if scenario == 0:
            # Classic intercept: red behind and lower/slightly offset.
            base_heading = self.np_random.uniform(-np.pi, np.pi)
            evader_pos = center + np.array([np.cos(base_heading) * 70, np.sin(base_heading) * 70, 0], dtype=np.float32)
            chaser_pos = center - np.array([np.cos(base_heading) * 90, np.sin(base_heading) * 90, 0], dtype=np.float32)
            chaser_heading = base_heading + self.np_random.uniform(-0.8, 0.8)
            evader_heading = base_heading + self.np_random.uniform(-0.7, 0.7)
        elif scenario == 1:
            # Beam/side aspect.
            base_heading = self.np_random.uniform(-np.pi, np.pi)
            side = base_heading + np.pi / 2
            evader_pos = center + np.array([np.cos(base_heading) * 65, np.sin(base_heading) * 65, 0], dtype=np.float32)
            chaser_pos = center + np.array([np.cos(side) * 105, np.sin(side) * 105, 0], dtype=np.float32)
            chaser_heading = np.arctan2(evader_pos[1] - chaser_pos[1], evader_pos[0] - chaser_pos[0]) + self.np_random.uniform(-1.0, 1.0)
            evader_heading = base_heading + self.np_random.uniform(-1.2, 1.2)
        elif scenario == 2:
            # Close unstable merge.
            base_heading = self.np_random.uniform(-np.pi, np.pi)
            evader_pos = center + np.array([np.cos(base_heading) * 35, np.sin(base_heading) * 35, 0], dtype=np.float32)
            chaser_pos = center - np.array([np.cos(base_heading) * 45, np.sin(base_heading) * 45, 0], dtype=np.float32)
            chaser_heading = base_heading + self.np_random.uniform(-1.3, 1.3)
            evader_heading = base_heading + np.pi + self.np_random.uniform(-1.0, 1.0)
        else:
            # Far chase.
            base_heading = self.np_random.uniform(-np.pi, np.pi)
            evader_pos = center + np.array([np.cos(base_heading) * 105, np.sin(base_heading) * 105, 0], dtype=np.float32)
            chaser_pos = center - np.array([np.cos(base_heading) * 130, np.sin(base_heading) * 130, 0], dtype=np.float32)
            chaser_heading = base_heading + self.np_random.uniform(-0.9, 0.9)
            evader_heading = base_heading + self.np_random.uniform(-0.8, 0.8)

        chaser_pos[2] += self.np_random.uniform(-8, 8)
        evader_pos[2] += self.np_random.uniform(-10, 10)
        chaser_pos[2] = np.clip(chaser_pos[2], 20, 50)
        evader_pos[2] = np.clip(evader_pos[2], 20, 52)

        self.chaser.reset(chaser_pos, chaser_heading, self.np_random.uniform(7.4, 9.2))
        self.evader.reset(evader_pos, evader_heading, self.np_random.uniform(7.8, 9.6))

        self.frame = 0
        self.prev_distance = self._distance()
        self.lock_timer = 0.0
        self.prev_action = np.zeros(3, dtype=np.float32)
        self.evader_pilot.reset(self.np_random)
        self.last_info = {}

        return self._get_obs(), {}

    def step(self, action):
        action = np.array(action, dtype=np.float32)
        action = np.clip(action, -1.0, 1.0)

        self.chaser.step(float(action[0]), float(action[1]), float(action[2]))

        tail = DogfightEnvFSMObs.tail_score(self.chaser, self.evader)
        aim3d = DogfightEnvFSMObs.aim3d_score(self.chaser, self.evader)
        lock_percent = 100.0 * self.lock_timer / LOCK_REQUIRED_TIME
        blue_action = self.evader_pilot.update(self.evader, self.chaser, self.frame, tail, aim3d, lock_percent)
        self.evader.step(*blue_action)

        distance = self._distance()
        reward = self._reward(distance, action)

        terminated = False
        truncated = False
        success = False

        if self.lock_timer >= LOCK_REQUIRED_TIME:
            reward += 120.0
            terminated = True
            success = True

        chaser_center = np.linalg.norm(self.chaser.pos[:2])
        evader_center = np.linalg.norm(self.evader.pos[:2])
        if chaser_center > MAX_ARENA_RADIUS:
            reward -= 25.0
            terminated = True
        if distance > 680.0:
            reward -= 18.0
            terminated = True

        if self.frame >= self.max_steps:
            truncated = True

        self.prev_distance = distance
        self.prev_action = action.copy()
        self.frame += 1

        info = {
            "distance": distance,
            "tail_score": DogfightEnvFSMObs.tail_score(self.chaser, self.evader),
            "aim3d_score": DogfightEnvFSMObs.aim3d_score(self.chaser, self.evader),
            "aim2d_score": DogfightEnvFSMObs.aim2d_score(self.chaser, self.evader),
            "altitude_score": DogfightEnvFSMObs.altitude_score(self.chaser, self.evader),
            "lock_quality": DogfightEnvFSMObs.lock_quality(self.chaser, self.evader),
            "lock_timer": self.lock_timer,
            "lock_percent": 100.0 * self.lock_timer / LOCK_REQUIRED_TIME,
            "blue_state": self.evader_pilot.state,
            "success": success,
        }
        self.last_info = info

        return self._get_obs(), float(reward), terminated, truncated, info

    def _distance(self) -> float:
        return float(np.linalg.norm(self.evader.pos - self.chaser.pos))

    def _update_lock_timer(self, distance: float, tail: float, aim3d: float, lock_quality: float):
        in_hard_lock = distance < LOCK_DISTANCE and tail > LOCK_TAIL_SCORE and aim3d > LOCK_AIM_SCORE
        in_soft_lock = distance < 28.0 and tail > 0.84 and aim3d > 0.86

        if in_hard_lock:
            self.lock_timer += DT
        elif in_soft_lock:
            self.lock_timer += DT * 0.35 * lock_quality
        else:
            self.lock_timer = max(0.0, self.lock_timer - DT * 1.15)

        self.lock_timer = float(np.clip(self.lock_timer, 0.0, LOCK_REQUIRED_TIME))

    def _reward(self, distance: float, action: np.ndarray) -> float:
        prev_distance = self.prev_distance if self.prev_distance is not None else distance
        progress = float(prev_distance - distance)
        tail = DogfightEnvFSMObs.tail_score(self.chaser, self.evader)
        aim2d = DogfightEnvFSMObs.aim2d_score(self.chaser, self.evader)
        alt_score = DogfightEnvFSMObs.altitude_score(self.chaser, self.evader)
        aim3d = aim2d * alt_score
        lock_q = DogfightEnvFSMObs.lock_quality(self.chaser, self.evader)

        self._update_lock_timer(distance, tail, aim3d, lock_q)

        reward = 0.0

        # Dense shaping: approach but do not teach blind ramming.
        reward += np.clip(progress, -6.0, 6.0) * 0.28

        # Positioning layers.
        if distance < 180:
            reward += 0.08
        if distance < 115:
            reward += 0.10 + tail * 0.12
        if distance < 75:
            reward += tail * 0.34 + aim2d * 0.18 + alt_score * 0.18
        if distance < 45:
            reward += tail * 0.52 + aim3d * 0.46

        # Main professional objective: sustained high-quality lock.
        reward += lock_q * 1.15
        reward += (self.lock_timer / LOCK_REQUIRED_TIME) * 1.25

        if distance < 28 and tail > 0.84 and aim3d > 0.84:
            reward += 1.1
        if distance < LOCK_DISTANCE and tail > LOCK_TAIL_SCORE and aim3d > LOCK_AIM_SCORE:
            reward += 3.0

        # Altitude/pitch learning. This directly fixes the weakness you saw.
        alt_error = abs(float(self.evader.pos[2] - self.chaser.pos[2]))
        if distance < 90:
            reward += np.clip(1.0 - alt_error / 18.0, 0.0, 1.0) * 0.42
            reward -= np.clip((alt_error - 18.0) / 25.0, 0.0, 1.0) * 0.28

        # Overshoot / passing through target: punish being too close without tail control.
        if distance < 14.0 and tail < 0.78:
            reward -= 1.4
        if distance < 10.0:
            reward -= 0.9

        # Too far / not engaging.
        if distance > 260:
            reward -= 0.22
        if distance > 420:
            reward -= 0.75

        # Stay in arena.
        chaser_center = float(np.linalg.norm(self.chaser.pos[:2]))
        if chaser_center > ARENA_RADIUS:
            reward -= (chaser_center - ARENA_RADIUS) / 80.0

        # Smooth controls, but do not over-penalize maneuvering.
        action_change = np.linalg.norm(action - self.prev_action)
        reward -= float(np.clip(action_change * 0.018, 0.0, 0.06))
        reward -= 0.003

        return float(reward)

    def _get_obs(self) -> np.ndarray:
        return DogfightEnvFSMObs.build_chaser(
            self.chaser,
            self.evader,
            prev_distance=self.prev_distance,
            lock_timer=self.lock_timer,
        )
