"""KOBI의 발 접촉과 관절 속도를 보정한다.

lock_feet()는 전체 모션을 한꺼번에 보며 몸과 양다리를 조정한다.
limit_speed()는 팔과 목 등 관절 하나의 각도 시계열을 부드럽게 만든다.

T는 프레임 수다. 위치는 m, 각도는 rad, 속도 상한은 프레임당 rad로 표현한다.
"""

import numpy as np
from scipy.linalg import solveh_banded


# 프레임마다 조정할 16개 값은 [몸 위치 xyz, 추가 yaw, 왼다리 6축, 오른다리 6축] 순서다.
# MuJoCo의 qpos는 몸 회전을 쿼터니언 4개로 저장하므로 아래 인덱스와 구분한다.
LEG = ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle_pitch", "ankle_roll")
SIDES = ("left", "right")
LEG_OFFSETS = (0, len(LEG))
N_JOINTS = len(SIDES) * len(LEG)
JOINT_START = 4
N_VARIABLES = JOINT_START + N_JOINTS
D = np.pi / 180  # 1도를 라디안으로 환산한 값

# 오차를 각 기준값으로 나눈 뒤 제곱해서 더한다. 기준값이 작을수록 엄격하다.
TOL = dict(
    contact=0.0010,  # 디딘 발의 수평 이동
    floor=0.0010,    # 바닥과의 높이 차이
    limit=0.2 * D,   # 관절 범위와 외피 규칙 위반
    root_step=0.004,  # 원래 골반 이동량과의 차이
    root_z=0.008,    # 골반 높이 변화
    root_yaw=4 * D,  # 추가로 회전한 각도
    acc_root=0.0008,  # 몸 위치의 2차 차분
    acc_joint=1.2 * D,  # 다리 관절각의 2차 차분
)
TOL_JOINT = np.array([5, 4, 4, 5, 6, 6]) * D  # LEG 순서로 원래 자세에서 허용할 편차
FOOT_CLEARANCE = 0.002  # 공중에 있는 발 모서리의 목표 최소 높이 (m)


# 1. 발뒤꿈치와 발끝의 접촉 구간 ----------------------------------------------

def normalize_contacts(contacts, frames=None):
    """왼발 뒤꿈치, 왼발 끝, 오른발 뒤꿈치, 오른발 끝 순서의 (T, 4) 배열을 반환한다."""
    contacts = np.asarray(contacts)
    if contacts.ndim != 2 or contacts.shape[1] not in (4, 6):
        raise ValueError(f"foot_contacts는 (T, 4) 또는 (T, 6)이어야 합니다. 입력 {contacts.shape}")
    if frames is not None and len(contacts) != frames:
        raise ValueError(f"발 접촉 {len(contacts)}프레임과 모션 {frames}프레임이 다릅니다.")

    if contacts.shape[1] == 6:
        # 한 발당 3열이다. walk.npz에서 각 발의 두 번째와 세 번째 신호가 동일하다.
        # 각 발의 첫 두 열만 선택해야 왼발 신호가 오른발로 넘어가지 않는다.
        return contacts[:, [0, 1, 3, 4]]
    return contacts


def clean_contacts(c, gap=3, short=3):
    """접촉이 잠깐 끊기면 잇고 짧은 접촉은 지운다. 양 끝에 걸친 구간은 유지한다."""
    cleaned = c.copy()
    for channel in range(cleaned.shape[1]):
        signal = cleaned[:, channel]
        for value, max_length in ((False, gap), (True, short)):
            # 끊긴 구간을 먼저 채우고, 변경된 신호에서 접촉 구간을 다시 찾는다.
            padded = np.r_[~signal[0], signal, ~signal[-1]]
            edges = np.flatnonzero(np.diff(padded.astype(int)))
            for start, end in zip(edges[:-1], edges[1:]):
                if start == 0 or end == len(signal):
                    continue
                if signal[start] == value and end - start <= max_length:
                    signal[start:end] = not value
    return cleaned


def intervals(x):
    """True가 연속되는 구간을 (시작 프레임, 끝 다음 프레임) 쌍으로 반환한다."""
    edges = np.flatnonzero(np.diff(np.r_[0, x.astype(int), 0]))
    return list(zip(edges[::2], edges[1::2]))


# 2. MuJoCo에서 발바닥 위치와 움직임 계산 -------------------------------------

class _FootKinematics:
    """양발의 모서리 8개를 추적한다. 한 발에서 뒤꿈치 두 점, 발끝 두 점 순서다."""

    def __init__(self, mj, model):
        self.mj = mj
        self.model = model
        self.data = mj.MjData(model)

        # qpos와 야코비안은 열 번호가 다르므로 관절 이름으로 각각 찾는다.
        self.names = [f"{side}_{joint}_joint" for side in SIDES for joint in LEG]
        self.qpos_cols = np.array([model.joint(name).qposadr[0] for name in self.names])
        self.dof_cols = np.array([model.joint(name).dofadr[0] for name in self.names])

        self.corners = []
        self.half_sizes = []
        for side in SIDES:
            geom = model.geom(f"{side}_foot").id
            body = model.geom_bodyid[geom]
            half_size = model.geom_size[geom]
            self.half_sizes.append(half_size)
            for sx in (-1, 1):  # 뒤꿈치, 발끝
                for sy in (-1, 1):
                    local_point = model.geom_pos[geom] + half_size * [sx, sy, -1]
                    self.corners.append((body, local_point))

    def evaluate(self, frame, *, with_jacobian=False):
        """한 자세에서 모서리의 월드 위치와, 필요하면 16개 변수에 대한 미분을 구한다."""
        data = self.data
        data.qpos[:] = frame
        self.mj.mj_kinematics(self.model, data)
        self.mj.mj_comPos(self.model, data)

        points = np.zeros((len(self.corners), 3))
        jacobian = None
        if with_jacobian:
            jacobian = np.zeros((len(self.corners), 3, N_VARIABLES))
            point_jac = np.zeros((3, self.model.nv))

        for i, (body, local_point) in enumerate(self.corners):
            rotation = data.xmat[body].reshape(3, 3)
            points[i] = data.xpos[body] + rotation @ local_point
            if with_jacobian:
                self.mj.mj_jac(self.model, data, point_jac, None, points[i], body)
                # 몸 전체를 옮기면 발도 같은 만큼 움직인다. yaw는 골반을 지나는 Z축 회전이다.
                offset = points[i] - frame[:3]
                jacobian[i, :, :3] = np.eye(3)
                jacobian[i, :, 3] = [-offset[1], offset[0], 0]
                jacobian[i, :, JOINT_START:] = point_jac[:, self.dof_cols]
        return points, jacobian


def _contact_anchors(points, contacts, half_sizes):
    """한 번 디딘 동안 유지할 발바닥 네 모서리의 수평 위치를 정한다."""
    anchors = np.full(points.shape[:2] + (2,), np.nan)
    for foot, half in enumerate(half_sizes):
        heel = contacts[:, 2 * foot]
        toe = contacts[:, 2 * foot + 1]
        corners = slice(4 * foot, 4 * foot + 4)
        for start, end in intervals(heel | toe):
            # 발바닥 전체가 닿은 프레임만 우선 사용한다. 없으면 해당 구간 전체를 쓴다.
            samples = points[start:end, corners]
            flat = heel[start:end] & toe[start:end]
            if flat.any():
                samples = samples[flat]

            center = samples.mean(axis=(0, 1))[:2]
            heel_to_toe = samples[:, 2:].mean(axis=1) - samples[:, :2].mean(axis=1)
            forward = heel_to_toe[:, :2].mean(axis=0)
            forward /= np.linalg.norm(forward)
            lateral = np.array([-forward[1], forward[0]])

            anchors[start:end, corners] = [
                center + sx * half[0] * forward + sy * half[1] * lateral
                for sx in (-1, 1) for sy in (-1, 1)
            ]
    return anchors


def _initial_path(reference, points, planted):
    """디딘 발의 상대 이동을 몸의 이동으로 상쇄해 첫 번째 수평 경로를 만든다."""
    xy = reference[:, :2]
    relative = points[..., :2] - xy[:, None, :]
    weights = (planted[1:] & planted[:-1]).astype(float)
    compensation = (weights[..., None] * -(relative[1:] - relative[:-1])).sum(axis=1)

    # 발이 모두 떠 있을 때는 원래 경로를 따르도록 작은 가중치를 남긴다.
    steps = (compensation + 0.3 * np.diff(xy, axis=0)) / (weights.sum(axis=1, keepdims=True) + 0.3)
    kernel = np.array([1, 2, 3, 2, 1.0]) / 9
    smoothed = np.stack([
        np.convolve(np.pad(steps[:, axis], 2, "edge"), kernel, "valid")
        for axis in (0, 1)
    ], axis=1)
    return xy[0] + np.r_[np.zeros((1, 2)), np.cumsum(smoothed, axis=0)]


# 3. 한 프레임에서 접지, 원래 자세, 관절 범위를 함께 고려 -----------------------

def _frame_terms(
    points, jacobian, anchors, planted, state, joint_error, height_error, bounds, toe_out
):
    """각 조건의 오차와 미분을 모아 한 프레임의 최소제곱 방정식을 만든다."""
    rows, errors = [], []

    def add(derivative, error, tolerance):
        # 스칼라 조건 한 개와 모서리 여러 개의 조건을 같은 방식으로 쌓는다.
        rows.append(np.atleast_2d(derivative) / tolerance)
        errors.append(np.atleast_1d(error / tolerance))

    # 디딘 점은 목표 위치에 붙이고, 나머지는 너무 낮을 때만 끌어올린다.
    for axis in (0, 1):
        drift = points[planted, axis] - anchors[planted, axis]
        add(jacobian[planted, axis], drift, TOL["contact"])
    add(jacobian[planted, 2], points[planted, 2], TOL["floor"])
    low = ~planted & (points[:, 2] < FOOT_CLEARANCE)
    add(jacobian[low, 2], points[low, 2] - FOOT_CLEARANCE, TOL["floor"])

    # 각 변수의 단위벡터는 그 변수 하나만 바꾸는 방향이다.
    basis = np.eye(N_VARIABLES)
    joint_basis = basis[JOINT_START:]
    angles = state[JOINT_START:]
    lower, upper = bounds
    for i, angle in enumerate(angles):
        add(joint_basis[i], joint_error[i], TOL_JOINT[i % len(LEG)])
        if angle < lower[i] or angle > upper[i]:
            excess = angle - np.clip(angle, lower[i], upper[i])
            add(joint_basis[i], excess, TOL["limit"])

    # 외피 규칙 A. 다리 벌림(roll)은 0, -yaw, toe_out * yaw 중 가장 큰 값 이상이어야 한다.
    for hip in LEG_OFFSETS:
        yaw, roll = angles[hip:hip + 2]
        for factor in (-1.0, toe_out):
            margin = roll - factor * yaw
            if margin < 0:
                direction = joint_basis[hip + 1] - factor * joint_basis[hip]
                add(direction, margin, TOL["limit"])
        if roll < 0:
            add(joint_basis[hip + 1], roll, TOL["limit"])

    # 지면에 닿은 발이 있으면 몸 높이에 여유를 주어 접지를 우선한다.
    add(basis[3], state[3], TOL["root_yaw"])
    height_tol = TOL["root_z"] * (3 if planted.any() else 1)
    add(basis[2], height_error, height_tol)

    J = np.concatenate(rows)
    residual = np.concatenate(errors)
    return J.T @ J, J.T @ residual


# 4. 프레임 사이의 이동량, 속도, 부드러움 -------------------------------------

def _second_difference(x):
    """연속된 세 프레임에서 이동량이 얼마나 바뀌었는지 구한다."""
    return x[2:] - 2 * x[1:-1] + x[:-2]


class _TrajectorySystem:
    """전체 모션의 최소제곱 방정식을 프레임별 블록과 두 이웃 대각선으로 저장한다.

    같은 시점에서는 여러 관절이 서로 영향을 주지만, 시간축에서는 같은 변수끼리만
    연결된다. 따라서 전체 (16T, 16T) 행렬을 만들 필요가 없다.
    """

    def __init__(self, frames):
        self.blocks = np.zeros((frames, N_VARIABLES, N_VARIABLES))
        self.gradient = np.zeros((frames, N_VARIABLES))
        self.adjacent = np.zeros((frames, N_VARIABLES))  # t와 t-1의 연결
        self.two_apart = np.zeros((frames, N_VARIABLES))  # t와 t-2의 연결

    def add_step_error(self, columns, error, weight):
        """두 프레임의 차이에 대한 벌점을 양쪽 프레임에 나눠 더한다."""
        self.blocks[1:, columns, columns] += weight
        self.blocks[:-1, columns, columns] += weight
        self.adjacent[1:, columns] -= weight
        self.gradient[1:, columns] += weight * error
        self.gradient[:-1, columns] -= weight * error

    def add_motion_terms(self, state, reference, step_error, joint_steps, vmax):
        # 수평 이동은 사람이 걸어간 경로를 약하게 따라간다.
        self.add_step_error(np.arange(2), step_error, 1 / TOL["root_step"] ** 2 * 0.25)

        # 관절마다 한 프레임에 허용한 각도를 넘는 부분에만 벌점을 준다.
        if vmax is not None:
            excess = joint_steps - np.clip(joint_steps, -vmax * 0.985, vmax * 0.985)
            weight = (excess != 0) / (0.1 * D) ** 2
            self.add_step_error(np.arange(JOINT_START, N_VARIABLES), excess, weight)

        # 몸의 흔들림은 줄이고, 관절은 원래 동작의 2차 차분을 절반 반영한다.
        acceleration = _second_difference(state)
        acceleration[:, JOINT_START:] -= _second_difference(reference)[:, JOINT_START:] * 0.5
        weights = np.r_[
            np.full(3, 1 / TOL["acc_root"]),
            1 / (1.5 * D),
            np.full(N_JOINTS, 1 / TOL["acc_joint"]),
        ] ** 2

        columns = np.arange(N_VARIABLES)
        for offset, coefficient in enumerate((1.0, -2.0, 1.0)):
            frames = slice(offset, len(state) - 2 + offset)
            self.gradient[frames] += coefficient * weights * acceleration
            self.blocks[frames, columns, columns] += coefficient * coefficient * weights
        self.adjacent[1:-1] -= 2 * weights
        self.adjacent[2:] -= 2 * weights
        self.two_apart[2:] += weights

    def solve(self):
        """SciPy의 상삼각 띠 행렬 형식으로 옮겨 프레임별 보정량을 구한다."""
        frames = len(self.blocks)
        width = 2 * N_VARIABLES
        band = np.zeros((width + 1, frames * N_VARIABLES))
        columns = np.arange(frames * N_VARIABLES).reshape(frames, N_VARIABLES)

        # 마지막 행이 주대각선이다. 해가 불안정해지지 않도록 대각 성분을 조금 키운다.
        for row in range(N_VARIABLES):
            for col in range(row, N_VARIABLES):
                scale = 1 + 1e-3 if row == col else 1
                band[width - (col - row), columns[:, col]] = self.blocks[:, row, col] * scale

        band[width - N_VARIABLES, columns[1:].ravel()] = self.adjacent[1:].ravel()
        band[0, columns[2:].ravel()] = self.two_apart[2:].ravel()
        delta = -solveh_banded(band, self.gradient.ravel()).reshape(frames, N_VARIABLES)

        # 한 번에 바꾸는 각도가 0.25 rad를 넘으면 전체 보정량을 같은 비율로 줄인다.
        peak_angle = np.abs(delta[:, 3:]).max()
        delta *= min(1.0, 0.25 / max(peak_angle, 1e-9))
        return delta


# 5. 보정량 적용과 최종 자세 정리 ---------------------------------------------

def _apply_delta(q, yaw, joint_cols, delta):
    """몸 위치, 누적 yaw, 다리 관절각과 몸의 쿼터니언을 함께 갱신한다."""
    q[:, :3] += delta[:, :3]
    yaw += delta[:, 3]
    q[:, joint_cols] += delta[:, JOINT_START:]

    # 월드 Z축 회전이므로 새 회전 쿼터니언을 기존 자세의 왼쪽에 곱한다.
    half_angle = delta[:, 3] / 2
    cos_half, sin_half = np.cos(half_angle), np.sin(half_angle)
    w, x, y, z = q[:, 3:7].T.copy()
    q[:, 3:7] = np.stack([
        cos_half * w - sin_half * z,
        cos_half * x - sin_half * y,
        cos_half * y + sin_half * x,
        cos_half * z + sin_half * w,
    ], axis=1)


def _finish_pose(q, feet, bounds, limits, toe_out):
    """남은 관절 범위 및 외피 규칙 위반을 정리하고 바닥을 뚫은 만큼 몸을 올린다."""
    angles = np.clip(q[:, feet.qpos_cols], *bounds)
    table = np.array(limits["C_knee_ankle"]["points_knee_to_ankle_max"])
    for hip in LEG_OFFSETS:
        # 규칙 A, B. 다리 벌림에 따라 비틀기를 제한한다.
        roll = np.maximum(angles[:, hip + 1], 0)
        angles[:, hip + 1] = roll
        max_yaw = np.minimum(roll / toe_out, 14.99 * D)
        angles[:, hip] = np.clip(angles[:, hip], -roll, max_yaw)

        # 규칙 C. 무릎 각도로 표를 보간해 발목 pitch의 상한을 구한다.
        knee_deg = angles[:, hip + 3] / D
        max_pitch = np.interp(knee_deg, table[:, 0], table[:, 1]) * D
        angles[:, hip + 4] = np.minimum(angles[:, hip + 4], max_pitch)

    q[:, feet.qpos_cols] = angles
    for frame in q:
        points, _ = feet.evaluate(frame)
        frame[2] -= min(points[:, 2].min(), 0)


def lock_feet(mj, model, qpos, contacts, limits, lim, vmax=None, step=None, iters=36):
    """디딘 발이 덜 밀리도록 몸과 양다리를 보정하고 (qpos, 추가 yaw)를 반환한다.

    qpos는 (T, 27)이며 원본을 수정하지 않는다. contacts는 한 발당 2개 또는
    3개의 접촉 신호를 왼발부터 담는다. limits는 외피 규칙이고
    lim은 관절별 각도 범위다. vmax는 다리 12축의 프레임당 최대 변화량이다.
    """
    feet = _FootKinematics(mj, model)
    lower, upper = np.array([lim[name] for name in feet.names]).T
    lower = lower.copy()
    lower[[3, 9]] = np.maximum(lower[[3, 9]], 0)  # 양쪽 무릎의 역방향 굽힘 방지
    bounds = lower, upper
    toe_out = limits["A_between_legs"]["toe_out_factor"]

    # 접촉 신호 하나를 발바닥 양쪽 모서리에 각각 적용한다. (T, 4) → (T, 8)
    contact = clean_contacts(normalize_contacts(contacts, len(qpos)) > 0.5)
    planted = np.repeat(contact, 2, axis=1)

    # 원래 자세는 비교 기준으로 남기고, 먼저 몸의 수평 경로만 조정한다.
    q = qpos.copy()
    yaw = np.zeros(len(q))
    reference = np.c_[q[:, :3], yaw, q[:, feet.qpos_cols]]
    original_steps = np.diff(qpos[:, :2], axis=0)
    points = np.array([feet.evaluate(frame)[0] for frame in q])
    q[:, :2] = _initial_path(qpos, points, planted)

    for iteration in range(iters):
        # 현재 자세에서 발의 위치와 각 변수가 그 위치에 미치는 영향을 계산한다.
        samples = [feet.evaluate(frame, with_jacobian=True) for frame in q]
        if iteration < 24 and iteration % 4 == 0:
            # 초기에는 몸의 경로에 따라 접지 목표를 갱신하고 이후에는 고정한다.
            points = np.array([positions for positions, _ in samples])
            anchors = _contact_anchors(points, contact, feet.half_sizes)

        # 위치와 관절의 차분은 yaw와 합치기 전에 입력 정밀도 그대로 계산한다.
        angles = q[:, feet.qpos_cols]
        step_error = np.diff(q[:, :2], axis=0) - original_steps
        height_error = q[:, 2] - qpos[:, 2]
        joint_steps = np.diff(angles, axis=0) if vmax is not None else None
        state = np.c_[q[:, :3], yaw, angles]
        joint_error = state[:, JOINT_START:] - reference[:, JOINT_START:]
        system = _TrajectorySystem(len(q))
        for t, (positions, jacobian) in enumerate(samples):
            system.blocks[t], system.gradient[t] = _frame_terms(
                positions, jacobian, anchors[t], planted[t],
                state[t], joint_error[t], height_error[t], bounds, toe_out,
            )

        # 프레임별 조건에 시간축 조건을 더한 뒤 모션 전체를 한 번에 갱신한다.
        system.add_motion_terms(state, reference, step_error, joint_steps, vmax)
        _apply_delta(q, yaw, feet.qpos_cols, system.solve())
        if step:
            step()

    _finish_pose(q, feet, bounds, limits, toe_out)
    return q, yaw


# 6. 상체 관절 하나의 속도 보정 ------------------------------------------------

def limit_speed(x, vmax, smooth=1.5, iters=60):
    """원래 각도 x에 가깝게 유지하면서 프레임당 변화량이 vmax 이내가 되도록 조정한다."""
    frames = len(x)
    angles = x.copy()
    weights = np.zeros(frames - 1)
    target = np.zeros(frames - 1)

    for _ in range(iters):
        # 원래 자세와의 차이와 2차 차분을 함께 줄인다. 마지막 행은 주대각선이다.
        band = np.zeros((3, frames))
        band[2] = 1.0
        rhs = x.copy()
        for offset, coefficient in enumerate((1.0, -2.0, 1.0)):
            band[2, offset:frames - 2 + offset] += coefficient * coefficient * smooth
        band[1, 1:-1] -= 2 * smooth
        band[1, 2:] -= 2 * smooth
        band[0, 2:] += smooth

        # 이전 반복에서 속도를 초과한 두 프레임을 목표 변화량에 가깝게 묶는다.
        band[2, 1:] += weights
        band[2, :-1] += weights
        band[1, 1:] -= weights
        rhs[1:] += weights * target
        rhs[:-1] -= weights * target

        angles = solveh_banded(band, rhs)
        delta = np.diff(angles)
        over = np.abs(delta) > vmax * 0.99
        if not over.any():
            break

        weights = np.where(over, 1e4, weights)
        target = np.where(over, np.sign(delta) * vmax * 0.98, target)

    return angles
