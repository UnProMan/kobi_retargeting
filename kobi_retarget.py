"""Kimodo SOMA 모션을 KOBI 20축의 MuJoCo 자세로 변환한다.

    python kobi_retarget.py --kobi kobi-robot --out result motions/walk.npz

변환 순서는 process(), 실행 옵션과 파일 저장은 main()에서 확인할 수 있다.
입력 NPZ에는 posed_joints, global_rot_mats, foot_contacts가 필요하다.
출력은 모션별 *_qpos.npz와 전체 모션의 측정값을 담은 report.json이다.

T는 프레임 수다. 위치 P는 m, 전역 회전 R은 3×3 행렬, 관절각 q는 rad로 표현한다.
"""

import argparse
import json
import sys
import time
from itertools import product
from pathlib import Path
from types import ModuleType
from typing import NamedTuple

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot

from foot_lock import LEG, limit_speed, lock_feet, normalize_contacts


# 1. SOMA 관절과 좌표계 -------------------------------------------------------

# 같은 신체 부위라도 30관절 모델과 77관절 모델에서 배열 인덱스가 다르다.
IDX30 = dict(
    Hips=0, Chest=3, Head=6,
    LeftArm=11, LeftForeArm=12, LeftHand=13,
    RightArm=17, RightForeArm=18, RightHand=19,
    LeftLeg=22, LeftShin=23, LeftFoot=24, LeftToeBase=25,
    RightLeg=26, RightShin=27, RightFoot=28, RightToeBase=29,
)
IDX77 = dict(
    Hips=0, Chest=3, Head=6,
    LeftArm=12, LeftForeArm=13, LeftHand=14,
    RightArm=40, RightForeArm=41, RightHand=42,
    LeftLeg=67, LeftShin=68, LeftFoot=69, LeftToeBase=70,
    RightLeg=72, RightShin=73, RightFoot=74, RightToeBase=75,
)

# Kimodo (왼쪽, 위, 앞) → MuJoCo (앞, 왼쪽, 위)
M = np.array([
    [0.0, 0, 1],
    [1, 0, 0],
    [0, 1, 0],
])
SIDES = ("left", "right")

# Kimodo 예제에서 측정한 접지 시 관절 높이와 T자 자세의 골반 → 어깨 방향.
REST_ANKLE_H = 0.0806
REST_TOE_H = 0.0302
REST_TORSO = np.array([-0.0752, 0.0, 0.9972])  # 뒤로 약 4.3° 기울어짐
HUMAN_LEG = 0.432 + 0.423  # 허벅지 + 정강이 (m)
KOBI_LEG = 0.068 + 0.092


def load_motion(path):
    """관절별 위치 P[name] (T, 3)와 전역 회전 R[name] (T, 3, 3)을 반환한다."""
    with np.load(path) as motion:
        pos = np.asarray(motion["posed_joints"], float)
        rot = np.asarray(motion["global_rot_mats"], float)

    if pos.ndim == 4:  # 배치가 있으면 첫 번째 모션만 사용한다.
        pos, rot = pos[0], rot[0]

    joint_count = pos.shape[1]
    indices = {30: IDX30, 77: IDX77}.get(joint_count)
    if indices is None:
        raise ValueError(f"{path}: SOMA 30/77관절 모션이 아닙니다 (관절 {joint_count}개)")

    # 위치는 행벡터로 저장되어 있다. 회전은 입력과 출력 양쪽의 좌표계를 바꾼다.
    P = {name: pos[:, i] @ M.T for name, i in indices.items()}
    R = {name: M @ rot[:, i] @ M.T for name, i in indices.items()}
    return P, R


def _load_contacts(path, frames=None):
    """발 고정과 미끄러짐 측정에 사용할 양발의 접촉 신호를 읽는다."""
    with np.load(path) as motion:
        contacts = motion["foot_contacts"]
    if contacts.ndim == 3:  # load_motion과 같은 첫 번째 모션을 사용한다.
        contacts = contacts[0]
    return normalize_contacts(contacts, frames)


# 2. 회전과 방향 벡터 ---------------------------------------------------------

def T_(A):
    """프레임 축은 유지하고 각 행렬을 전치한다. 회전행렬에서는 역회전이다."""
    return np.swapaxes(A, -1, -2)


def wrap(a):
    """각도를 [-π, π) 범위로 옮긴다."""
    return (a + np.pi) % (2 * np.pi) - np.pi


def euler(R, seq):
    """회전행렬을 축 순서에 맞춰 각도(rad)로 분해한다. 'ZXY'는 Rz @ Rx @ Ry다."""
    return Rot.from_matrix(R).as_euler(seq)


def _unit_vector(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def angle_between(a, b):
    """두 방향 벡터가 이루는 각도(°)를 구한다."""
    cosine = (_unit_vector(a) * _unit_vector(b)).sum(axis=-1)
    # 반올림으로 내적이 ±1을 조금 넘으면 arccos가 NaN을 반환한다.
    return np.degrees(np.arccos(np.clip(cosine, -1, 1)))


# 3. 몸통, 다리, 목의 목표 자세 ----------------------------------------------

def root_rotation(R, P, mode):
    """허리가 고정된 KOBI의 골반과 몸통에 공통으로 적용할 회전을 구한다."""
    if mode == "hips":
        return R["Hips"]
    if mode == "chest":
        return R["Chest"]

    if mode == "torso":
        # 골반을 따라간 기준 자세에서 실제 골반 중심 → 어깨 중심 방향으로 기울인다.
        current = R["Hips"] @ REST_TORSO
        torso = (P["LeftArm"] + P["RightArm"] - P["LeftLeg"] - P["RightLeg"]) / 2
        target = _unit_vector(torso)

        # 외적으로 회전축을, 외적의 크기와 내적으로 회전각을 구한다.
        axis = np.cross(current, target)
        axis_length = np.linalg.norm(axis, axis=1, keepdims=True)
        dot = (current * target).sum(axis=1, keepdims=True)
        angle = np.arctan2(axis_length, dot)
        unit_axis = axis / np.maximum(axis_length, 1e-9)
        correction = Rot.from_rotvec(unit_axis * angle).as_matrix()
        return correction @ R["Hips"]

    # half 모드는 골반에서 가슴까지의 상대 회전을 절반만 적용한다.
    relative = Rot.from_matrix(T_(R["Hips"]) @ R["Chest"])
    half_rotation = Rot.from_rotvec(relative.as_rotvec() * 0.5)
    return R["Hips"] @ half_rotation.as_matrix()


def leg_demand(R, Rroot, side):
    """관절 범위를 적용하기 전 한쪽 다리의 목표 각도 6개를 구한다."""
    prefix = "Left" if side == "left" else "Right"
    sign = 1.0 if side == "left" else -1.0  # 오른쪽 yaw, roll 축은 왼쪽과 반대
    thigh = R[prefix + "Leg"]
    shin = R[prefix + "Shin"]
    foot = R[prefix + "Foot"]

    # 부모 기준 상대 회전 = 부모 전역 회전의 전치 @ 자식 전역 회전
    hip_rotation = T_(Rroot) @ thigh
    yaw, roll, pitch = euler(hip_rotation, "ZXY").T

    # 허벅지 좌표계에서 정강이의 아래쪽(-Z) 방향을 XZ 평면에 투영한다.
    shin_direction = -(T_(thigh) @ shin)[..., 2]
    knee = np.arctan2(-shin_direction[:, 0], -shin_direction[:, 2])

    ankle_rotation = T_(shin) @ foot
    ankle_pitch, ankle_roll, _ = euler(ankle_rotation, "YXZ").T
    return dict(
        hip_yaw=sign * yaw,
        hip_roll=sign * roll,
        hip_pitch=pitch,
        knee=knee,
        ankle_pitch=ankle_pitch,
        ankle_roll=sign * ankle_roll,
    )


def neck_demand(R, Rroot):
    """목에 roll 모터가 없으므로 해당 각도는 보고서에만 사용한다."""
    yaw, pitch, roll = euler(T_(Rroot) @ R["Head"], "ZYX").T
    return dict(neck_yaw=yaw, neck_pitch=pitch, _lost_roll=roll)


# 4. 팔의 방향과 역기구학 -----------------------------------------------------

def arm_targets(P, Rroot, side):
    """사람의 위팔과 아래팔 방향을 KOBI 몸통 좌표계의 단위벡터로 표현한다."""
    prefix = "Left" if side == "left" else "Right"
    upper_arm = P[prefix + "ForeArm"] - P[prefix + "Arm"]
    forearm = P[prefix + "Hand"] - P[prefix + "ForeArm"]
    world_to_root = T_(Rroot)

    def in_root_frame(vector):
        # 각 프레임의 3×3 행렬과 그 프레임의 3차원 벡터를 곱한다.
        return np.einsum("tij,tj->ti", world_to_root, _unit_vector(vector))

    return in_root_frame(upper_arm), in_root_frame(forearm)


def arm_dirs(p, r, e, m):
    """어깨 pitch(p), roll(r), 팔꿈치(e)와 좌우 부호(m)로 팔의 방향을 계산한다."""
    sin_p, cos_p = np.sin(p), np.cos(p)
    sin_r, cos_r = np.sin(r), np.cos(r)
    sin_e, cos_e = np.sin(e), np.cos(e)

    # 기준 방향 (0, 0, -1)에 위팔은 Ry(p) Rx(m*r), 아래팔은 Ry(p) Rx(m*r) Ry(e)를 적용한다.
    upper_arm = np.stack([-sin_p * cos_r, m * sin_r, -cos_p * cos_r], axis=-1)
    x, y, z = -sin_e, m * sin_r * cos_e, -cos_r * cos_e
    forearm = np.stack([cos_p * x + sin_p * z, y, -sin_p * x + cos_p * z], axis=-1)
    return upper_arm, forearm


def fit_arm(u, f, side, lim, tick):
    """위팔(u)과 아래팔(f) 방향을 따라가면서 이전 자세와 가까운 관절각을 찾는다."""
    sign = 1.0 if side == "left" else -1.0
    lower, upper = np.array(lim).T

    # 1. 허용 범위에서 어깨 pitch, 어깨 roll, 팔꿈치 각도 후보를 미리 만든다.
    samples = [np.linspace(a, b, n) for a, b, n in zip(lower, upper, (15, 11, 8))]
    grid = np.stack(np.meshgrid(*samples, indexing="ij"), axis=-1).reshape(-1, 3)
    grid_upper, grid_forearm = arm_dirs(*grid.T, sign)

    angles = np.zeros((len(u), 3))
    previous = None
    for t in range(len(u)):
        # 2. 위팔 방향에 더 큰 가중치를 두고 가장 가까운 후보를 찾는다.
        cost = ((grid_upper - u[t]) ** 2).sum(axis=1)
        cost += 0.5 * ((grid_forearm - f[t]) ** 2).sum(axis=1)
        if previous is not None:
            cost += 0.05 * ((grid - previous) ** 2).sum(axis=1)
        initial = grid[cost.argmin()]

        # 3. 격자 후보와 직전 자세에서 각각 최적화한 뒤 오차가 작은 해를 고른다.
        def residual(q):
            upper_arm, forearm = arm_dirs(*q, sign)
            change = 0.22 * (q - previous) if previous is not None else np.zeros(3)
            return np.concatenate([upper_arm - u[t], 0.707 * (forearm - f[t]), change])

        starts = [initial] if previous is None else [initial, previous]
        solutions = []
        for start in starts:
            start = np.clip(start, lower + 1e-6, upper - 1e-6)
            solution = least_squares(residual, start, bounds=(lower, upper), max_nfev=15)
            solutions.append(solution)

        previous = min(solutions, key=lambda result: result.cost).x
        angles[t] = previous
        tick()

    return angles


# 5. 여러 관절이 함께 움직일 때의 외피 제약 -----------------------------------

def _clip_leg_deg(q, side, limits, scl):
    """외피 규칙 A~C에 맞춘 고관절 yaw, roll과 발목 pitch를 도 단위로 반환한다."""
    return scl.clip_leg_targets(
        np.degrees(q[f"{side}_hip_yaw_joint"]),
        np.degrees(q[f"{side}_hip_roll_joint"]),
        np.degrees(q[f"{side}_knee_joint"]),
        np.degrees(q[f"{side}_ankle_pitch_joint"]),
        np.zeros_like(q[f"{side}_hip_yaw_joint"]),  # 고정된 허리
        limits,
        np,
    )


def _avoid_head_collision(q, limits, arm_head):
    """규칙 E와 F를 적용한다. 팔 동작을 살리기 위해 먼저 고개를 비킨다."""
    yaw = np.degrees(q["neck_yaw_joint"])
    pitch = np.degrees(q["neck_pitch_joint"])
    max_pitch = np.where(np.abs(yaw) < 44.99, 11.25, 7.0)
    pitch = np.clip(pitch, -14.0, max_pitch)

    rule = limits["F_arm_head"]
    rest = limits["rest_pose_deg"]["shoulder_roll"]
    for t in range(len(yaw)):
        for _ in range(60):
            move_head = False
            for side in SIDES:
                roll_key = f"{side}_shoulder_roll_joint"
                cap = arm_head.roll_cap_deg(
                    rule,
                    np.degrees(q[f"{side}_shoulder_pitch_joint"][t]),
                    yaw[t] * rule["neck_yaw_sign"][side],
                    pitch[t],
                )
                offset = np.degrees(q[roll_key][t]) - rest
                if cap < 0 or (offset > cap and pitch[t] > -5):
                    move_head = True
                elif offset > cap:
                    q[roll_key][t] = np.radians(rest + cap)

            if not move_head:
                break
            if pitch[t] > -5:
                pitch[t] -= 1.0
            else:
                yaw[t] *= 0.9

    q["neck_yaw_joint"] = np.radians(yaw)
    q["neck_pitch_joint"] = np.radians(pitch)


def apply_shell_rules(q, limits, scl, arm_head, leg_rule="roll"):
    """외피 규칙 A~F에 맞게 관절각 딕셔너리 q를 직접 수정한다.

    roll 모드는 다리 벌림을 유지하며 비틀기를 줄인다.
    yaw 모드는 비틀기를 우선하고 clip_leg_targets에서 다리를 더 벌린다.
    """
    for side in SIDES:
        yaw_key = f"{side}_hip_yaw_joint"
        roll_key = f"{side}_hip_roll_joint"
        knee_key = f"{side}_knee_joint"

        if leg_rule == "roll":
            factor = limits["A_between_legs"]["toe_out_factor"]
            roll = np.maximum(q[roll_key], 0.0)
            q[roll_key] = roll
            q[yaw_key] = np.clip(q[yaw_key], -roll, roll / factor)

        q[knee_key] = np.maximum(q[knee_key], 0.0)
        yaw, roll, ankle = _clip_leg_deg(q, side, limits, scl)
        q[yaw_key] = np.radians(yaw)
        q[roll_key] = np.radians(roll)
        q[f"{side}_ankle_pitch_joint"] = np.radians(ankle)

    _avoid_head_collision(q, limits, arm_head)

    # 규칙 D 중 팔을 내린 자세의 어깨 범위를 적용한다.
    rest = np.radians(limits["rest_pose_deg"]["shoulder_roll"])
    for side in SIDES:
        roll_key = f"{side}_shoulder_roll_joint"
        pitch_key = f"{side}_shoulder_pitch_joint"
        q[roll_key] = np.maximum(q[roll_key], rest)
        q[pitch_key] = np.minimum(q[pitch_key], np.radians(3.5))
    return q


# 6. KOBI 모델과 자세 계산 -----------------------------------------------------

class KobiModel(NamedTuple):
    """변환에 필요한 MuJoCo 모델, 개별 관절 범위(rad), 외피 규칙을 묶는다."""

    mj: ModuleType
    model: object
    names: list[str]
    joint_limits: dict
    shell: ModuleType
    checker: ModuleType
    arm_head: ModuleType
    rules: dict


def _initial_angles(P, R, Rroot, joint_limits, tick):
    """다리와 목은 목표 각도를 범위 안으로 자르고, 팔은 범위 안에서 최적화한다."""
    demand = {}
    for side in SIDES:
        for joint, values in leg_demand(R, Rroot, side).items():
            demand[f"{side}_{joint}_joint"] = values

    neck = neck_demand(R, Rroot)
    demand["neck_yaw_joint"] = neck["neck_yaw"]
    demand["neck_pitch_joint"] = neck["neck_pitch"]
    q = {name: np.clip(values, *joint_limits[name]) for name, values in demand.items()}

    for side in SIDES:
        joints = ("shoulder_pitch", "shoulder_roll", "elbow")
        names = [f"{side}_{joint}_joint" for joint in joints]
        bounds = [joint_limits[name] for name in names]
        upper_arm, forearm = arm_targets(P, Rroot, side)
        angles = fit_arm(upper_arm, forearm, side, bounds, tick)
        for i, name in enumerate(names):
            q[name] = angles[:, i].copy()

    return q, demand, neck["_lost_roll"]


def _body_rotation(model, data, name):
    """MuJoCo가 한 줄에 저장한 링크의 전역 회전을 3×3 행렬로 읽는다."""
    return data.xmat[model.body(name).id].reshape(3, 3)


def _set_joint_angles(qpos, q, addresses):
    for name, column in addresses.items():
        qpos[:, column] = q[name]


def _align_ankles(robot, qpos, q, R, data):
    """고관절과 무릎 보정 후 실제 정강이 방향을 기준으로 발목 각도를 다시 구한다."""
    for t, frame in enumerate(qpos):
        data.qpos[:] = frame
        robot.mj.mj_kinematics(robot.model, data)

        for side in SIDES:
            shin = _body_rotation(robot.model, data, f"{side}_knee_link")
            foot = R[side.capitalize() + "Foot"][t]
            pitch, roll, _ = euler(shin.T @ foot, "YXZ")
            if side == "right":
                roll = -roll

            for joint, angle in (("ankle_pitch", pitch), ("ankle_roll", roll)):
                name = f"{side}_{joint}_joint"
                q[name][t] = np.clip(angle, *robot.joint_limits[name])

    # 발목을 다시 계산했으므로 무릎 각도에 따른 발목 pitch 상한도 재적용한다.
    for side in SIDES:
        _, _, pitch_deg = _clip_leg_deg(q, side, robot.rules, robot.shell)
        q[f"{side}_ankle_pitch_joint"] = np.radians(pitch_deg)


def _place_root(robot, qpos, P, args, data):
    """골반의 수평 이동을 축소하고 가장 낮은 발 모서리를 기준으로 높이를 맞춘다."""
    scale = args.scale or KOBI_LEG / HUMAN_LEG
    hips = P["Hips"]
    qpos[:, :2] = (hips[:, :2] - hips[0, :2]) * scale

    # 양발의 발목과 발끝이 모두 들린 경우에만 점프 높이를 반영한다.
    lowest = np.min([
        P["LeftFoot"][:, 2] - REST_ANKLE_H,
        P["RightFoot"][:, 2] - REST_ANKLE_H,
        P["LeftToeBase"][:, 2] - REST_TOE_H,
        P["RightToeBase"][:, 2] - REST_TOE_H,
    ], axis=0)
    lift = np.maximum(lowest - args.lift_margin, 0) * scale

    model = robot.model
    corners = np.array(list(product((-1, 1), repeat=3)), float)
    foot_boxes = {
        i: corners * model.geom_size[i]
        for i in range(model.ngeom)
        if model.geom_type[i] == robot.mj.mjtGeom.mjGEOM_BOX
        and "ankle_roll" in model.body(model.geom_bodyid[i]).name
    }
    for t, frame in enumerate(qpos):
        frame[2] = 0
        data.qpos[:] = frame
        robot.mj.mj_kinematics(model, data)
        heights = []
        for geom, local_corners in foot_boxes.items():
            rotation = data.geom_xmat[geom].reshape(3, 3)
            world_corners = data.geom_xpos[geom] + local_corners @ rotation.T
            heights.append(world_corners[:, 2].min())
        frame[2] = lift[t] - min(heights)


def env_speed(k):
    """서보 무부하 속도(rad/s). kobi20/README.md 3절 참고."""
    if "hip_roll" in k:
        return 4.8171
    if "shoulder" in k or "elbow" in k:
        return 10.7861
    return 6.3879


def _apply_foot_lock(robot, qpos, q, addresses, contacts, args):
    """하체 접지를 보정한 뒤 목과 팔에 속도 제한과 외피 규칙을 번갈아 적용한다."""
    # 관절별 최대 변화량은 한 프레임 기준(rad)이다.
    step = {name: env_speed(name) * args.speed / args.fps for name in robot.names}
    leg_steps = np.array([step[f"{side}_{joint}_joint"] for side in SIDES for joint in LEG])
    qpos, turn = lock_feet(
        robot.mj, robot.model, qpos, contacts, robot.rules, robot.joint_limits, leg_steps
    )
    for name, column in addresses.items():
        q[name] = qpos[:, column].copy()

    # 접지 보정으로 몸이 더 돌아간 만큼 목을 되돌려 얼굴 방향을 유지한다.
    neck = "neck_yaw_joint"
    q[neck] = np.clip(q[neck] - turn, *robot.joint_limits[neck])
    upper_body = [
        name for name in robot.names
        if "neck" in name or "shoulder" in name or "elbow" in name
    ]
    for _ in range(8):
        for name in upper_body:
            smoothed = limit_speed(q[name], step[name])
            q[name] = np.clip(smoothed, *robot.joint_limits[name])
        apply_shell_rules(q, robot.rules, robot.shell, robot.arm_head, args.leg_rule)
        if all(np.abs(np.diff(q[name])).max() <= step[name] for name in upper_body):
            break

    _set_joint_angles(qpos, q, addresses)
    return qpos


# 7. 변환 결과 측정 -----------------------------------------------------------

def _count_violations(robot, q):
    """한 프레임에서 여러 규칙을 위반해도 한 번만 센다."""
    count = 0
    for t in range(len(q[robot.names[0]])):
        pose = {name: float(q[name][t]) for name in robot.names}
        if robot.checker.check_pose(pose, robot.rules):
            count += 1
    return count


def _joint_metrics(target, actual, bounds):
    """범위를 벗어난 목표 각도, 동작 폭, 보정 전후 상관계수를 계산한다."""
    lower, upper = bounds
    excess = np.maximum(np.maximum(lower - target, target - upper), 0)

    def amplitude(angles):
        return float(np.degrees(np.percentile(angles, 95) - np.percentile(angles, 5)))

    correlation = float(np.corrcoef(target, actual)[0, 1]) if actual.std() > 1e-6 else 0.0
    return dict(
        want=[float(np.degrees(target.min())), float(np.degrees(target.max()))],
        limit=np.degrees([lower, upper]).round(2).tolist(),
        clipped_pct=float((excess > 1e-6).mean() * 100),
        over_max=float(np.degrees(excess.max())),
        amp_human=amplitude(target),
        amp_robot=amplitude(actual),
        corr=correlation,
    )


def _measure_pose(robot, qpos, data):
    """최종 자세에서 팔다리 방향, 발의 위쪽 방향, 발바닥 기준점 위치를 읽는다."""
    model = robot.model
    segments = ("thigh", "shin", "uarm", "farm", "foot_tilt")
    directions = {
        f"{side}_{segment}": np.zeros((len(qpos), 3))
        for side in SIDES for segment in segments
    }
    feet = np.zeros((len(qpos), 2, 3))

    def z_axis(side, link):
        return _body_rotation(model, data, f"{side}_{link}_link")[:, 2]

    for t, frame in enumerate(qpos):
        data.qpos[:] = frame
        robot.mj.mj_kinematics(model, data)
        world_to_torso = _body_rotation(model, data, "torso_link").T
        for i, side in enumerate(SIDES):
            # 다리는 월드 기준, 팔은 몸통 기준으로 사람의 방향과 비교한다.
            directions[f"{side}_thigh"][t] = -z_axis(side, "hip_pitch")
            directions[f"{side}_shin"][t] = -z_axis(side, "knee")
            directions[f"{side}_uarm"][t] = world_to_torso @ -z_axis(side, "shoulder_roll")
            directions[f"{side}_farm"][t] = world_to_torso @ -z_axis(side, "elbow")
            directions[f"{side}_foot_tilt"][t] = z_axis(side, "ankle_roll")
            feet[t, i] = data.site(f"{side}_foot").xpos

    return directions, feet


def _segment_errors(directions, P, R, Rroot):
    """부위별 방향 오차의 평균과 최댓값(°)을 구한다."""
    errors = {}
    for side in SIDES:
        prefix = side.capitalize()
        upper_arm, forearm = arm_targets(P, Rroot, side)
        targets = {
            "thigh": -R[prefix + "Leg"][..., 2],
            "shin": -R[prefix + "Shin"][..., 2],
            "uarm": upper_arm,
            "farm": forearm,
            "foot_tilt": R[prefix + "Foot"][..., 2],
        }
        for segment, target in targets.items():
            key = f"{side}_{segment}"
            angle = angle_between(directions[key], target)
            errors[key] = [float(angle.mean()), float(angle.max())]
    return errors


def _speed_metrics(robot, q, xy, feet, P, contacts, args):
    """속도 제한을 초과한 관절과 접지 중 발의 수평 속도(m/s)를 측정한다."""
    angles = np.stack([q[name] for name in robot.names], axis=1)
    speeds = np.abs(np.diff(angles, axis=0)) * args.fps
    over_speed = {}
    for i, name in enumerate(robot.names):
        peak = speeds[:, i].max()
        if peak > env_speed(name) * args.speed * 1.001:
            over_speed[name] = float(peak)

    # 각 발의 뒤꿈치와 발끝이 모두 닿은 두 연속 프레임에서만 미끄러짐을 잰다.
    contact = contacts.reshape(len(feet), 2, 2) > 0.5  # 프레임, 좌우, 뒤꿈치/발끝
    planted = contact.all(axis=2)
    consecutive = planted[1:] & planted[:-1]

    def mean_slip(positions):
        delta = np.diff(positions[..., :2], axis=0)
        speed = np.linalg.norm(delta, axis=-1) * args.fps
        return float(speed[consecutive].mean()) if consecutive.any() else 0.0

    human_feet = np.stack([P["LeftFoot"], P["RightFoot"]], axis=1)
    root_steps = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    return dict(
        over_speed=over_speed,
        foot_slip_mps=mean_slip(feet),
        human_foot_slip_mps=mean_slip(human_feet),
        root_speed_mps=float(root_steps.mean() * args.fps),
    )


# 8. 모션 한 개의 변환 순서 ---------------------------------------------------

def process(path, args, env, tick):
    """사람 모션 한 개를 KOBI의 qpos (T, 27)와 측정 보고서로 변환한다."""
    robot = KobiModel(*env)
    model = robot.model
    data = robot.mj.MjData(model)
    P, R = load_motion(path)
    contacts = _load_contacts(path, len(P["Hips"]))

    # 1. 몸통을 기준으로 각 관절의 목표 자세를 구하고 외피 규칙을 적용한다.
    Rroot = root_rotation(R, P, args.root)
    q, demand, lost_roll = _initial_angles(P, R, Rroot, robot.joint_limits, tick)
    before = _count_violations(robot, q)
    apply_shell_rules(q, robot.rules, robot.shell, robot.arm_head, args.leg_rule)

    # 2. qpos는 몸 위치 3개, 쿼터니언 4개, 관절각 20개 순서다.
    qpos = np.zeros((len(Rroot), model.nq))
    addresses = {name: model.jnt_qposadr[model.joint(name).id] for name in robot.names}
    for t, rotation in enumerate(Rroot):
        # SciPy의 (x, y, z, w)를 MuJoCo의 (w, x, y, z)로 바꾼다.
        qpos[t, 3:7] = Rot.from_matrix(rotation).as_quat()[[3, 0, 1, 2]]
    _set_joint_angles(qpos, q, addresses)

    # 3. 보정된 다리에 발목을 맞춘 후, 발바닥 높이를 기준으로 몸을 배치한다.
    _align_ankles(robot, qpos, q, R, data)
    _set_joint_angles(qpos, q, addresses)
    _place_root(robot, qpos, P, args, data)
    if not args.no_foot_lock:
        qpos = _apply_foot_lock(robot, qpos, q, addresses, contacts, args)

    # 4. 최종 자세를 사람의 목표 자세와 비교한다.
    directions, feet = _measure_pose(robot, qpos, data)
    waist = Rot.from_matrix(T_(R["Hips"]) @ R["Chest"]).magnitude()
    report = dict(
        frames=len(qpos),
        joints={
            name: _joint_metrics(target, q[name], robot.joint_limits[name])
            for name, target in demand.items()
        },
        segments_deg=_segment_errors(directions, P, R, Rroot),
        shell_violation_frames_before=before,
        shell_violation_frames_after=_count_violations(robot, q),
        waist_bend_deg=[float(np.degrees(waist.mean())), float(np.degrees(waist.max()))],
        head_roll_max_deg=float(np.degrees(np.abs(lost_roll).max())),
    )
    report.update(_speed_metrics(robot, q, qpos[:, :2], feet, P, contacts, args))
    return qpos, report


# 9. 명령행 실행과 파일 저장 --------------------------------------------------

def _parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("motions", nargs="+")
    parser.add_argument("--kobi", required=True, help="kobi-robot 저장소 폴더")
    parser.add_argument("--out", default="result")
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument(
        "--root", choices=("torso", "hips", "half", "chest"), default="torso",
        help="로봇 몸통을 사람의 어디에 맞출지",
    )
    parser.add_argument(
        "--leg-rule", choices=("roll", "yaw"), default="roll",
        help="다리 외피 규칙을 맞출 때 우선할 것",
    )
    parser.add_argument("--no-foot-lock", action="store_true", help="디딘 발 고정을 끔(비교용)")
    parser.add_argument("--speed", type=float, default=0.8, help="서보 무부하 속도의 몇 배까지 쓸지")
    parser.add_argument("--scale", type=float, default=0.0, help="이동 거리 비율(0이면 다리 길이 비율)")
    parser.add_argument(
        "--lift-margin", type=float, default=0.03,
        help="이 높이(m, 사람 기준) 아래는 바닥에 닿은 것으로 봄",
    )
    return parser.parse_args()


def _load_robot(repository):
    import mujoco as mj

    kobi = Path(repository) / "kobi20"
    sys.path.insert(0, str(kobi / "shell_rules"))
    import shell_coupled_limits as shell
    import shell_coupled_checker as checker
    import shell_arm_head as arm_head

    rules = checker.load_limits(kobi / "shell_rules/shell_coupled_limits_v8.json")
    model = mj.MjModel.from_xml_path(str(kobi / "mujoco/scene_kobi20_v8.xml"))
    names = [
        model.joint(i).name
        for i in range(model.njnt)
        if model.jnt_type[i] == mj.mjtJoint.mjJNT_HINGE
    ]

    # MJCF 각도의 반올림 오차로 경계에서 규칙을 위반하지 않도록 0.01° 여유를 둔다.
    margin = np.radians(0.01)
    joint_limits = {}
    for name in names:
        lower, upper = model.joint(name).range
        joint_limits[name] = (lower + margin, upper - margin)
    return KobiModel(mj, model, names, joint_limits, shell, checker, arm_head, rules)


def _progress_callback(paths):
    """팔 최적화가 한 프레임 끝날 때마다 진행 상황을 갱신한다."""
    total = 0
    for path in paths:
        with np.load(path) as motion:
            total += 2 * motion["posed_joints"].shape[-3]  # 왼팔과 오른팔
    completed = 0
    start = time.time()

    def tick():
        nonlocal completed
        completed += 1
        if completed % 20 == 0 or completed == total:
            fraction = completed / total
            remaining = (time.time() - start) * (1 - fraction) / fraction
            bar = "#" * int(30 * fraction)
            print(
                f"\r[{bar:<30}] {completed}/{total}  남은 시간 {remaining:4.0f}초",
                end="", file=sys.stderr, flush=True,
            )

    return tick


def main():
    args = _parse_args()
    robot = _load_robot(args.kobi)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    tick = _progress_callback(args.motions)
    report = {}
    for path in map(Path, args.motions):
        name = path.parent.name if path.stem == "motion" else path.stem
        qpos, report[name] = process(path, args, robot, tick)
        np.savez(out / f"{name}_qpos.npz", qpos=qpos, fps=args.fps, joint_names=robot.names)

    print(file=sys.stderr)
    (out / "report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
