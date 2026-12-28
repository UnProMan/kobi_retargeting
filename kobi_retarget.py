"""Kimodo(SOMA) 모션 npz -> 코비 20축 MuJoCo qpos 변환 + 관절이 얼마나 잘리는지 측정.

사용 예:
    python kobi_retarget.py --kobi /path/to/kobi-robot --out result motion1.npz motion2.npz

입력 : Kimodo가 저장한 npz (30관절 또는 77관절, posed_joints / global_rot_mats 필요)
출력 : result/<이름>_qpos.npz  (qpos [프레임, 27], fps, joint_names)
       result/report.json      (관절별 측정값)
필요 : numpy, scipy, mujoco  (foot_lock.py를 같은 폴더에 둘 것)
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from foot_lock import LEG, lock_feet, limit_speed
from scipy.spatial.transform import Rotation as Rot

# ---------------------------------------------------------------- 입력 쪽 (SOMA)
IDX30 = dict(Hips=0, Chest=3, Head=6, LeftArm=11, LeftForeArm=12, LeftHand=13, RightArm=17, RightForeArm=18, RightHand=19,
             LeftLeg=22, LeftShin=23, LeftFoot=24, LeftToeBase=25, RightLeg=26, RightShin=27, RightFoot=28, RightToeBase=29)
IDX77 = dict(Hips=0, Chest=3, Head=6, LeftArm=12, LeftForeArm=13, LeftHand=14, RightArm=40, RightForeArm=41, RightHand=42,
             LeftLeg=67, LeftShin=68, LeftFoot=69, LeftToeBase=70, RightLeg=72, RightShin=73, RightFoot=74, RightToeBase=75)
# Kimodo(y 위, z 앞, x 왼쪽) -> MuJoCo(z 위, x 앞, y 왼쪽)
M = np.array([[0., 0, 1], [1, 0, 0], [0, 1, 0]])
REST_ANKLE_H, REST_TOE_H = 0.0806, 0.0302   # 발이 바닥에 닿았을 때 발목/발끝 관절 높이(m). Kimodo 예제 모션에서 잰 값
REST_TORSO = np.array([-0.0752, 0.0, 0.9972])  # T자 자세에서 엉덩이 중심 -> 어깨 중심 방향(MuJoCo 좌표). 원래 뒤로 4.3도 기울어 있음
HUMAN_LEG = 0.432 + 0.423                    # SOMA 허벅지 + 정강이(m)
SIDES = ("left", "right")


def load_motion(path):
    """npz를 읽어 관절 이름별 위치 P[이름] (T,3), 전역 회전 R[이름] (T,3,3)을 MuJoCo 좌표로 돌려준다."""
    d = np.load(path)
    pos, rot = np.asarray(d["posed_joints"], float), np.asarray(d["global_rot_mats"], float)
    if pos.ndim == 4:                         # 배치 차원이 있으면 첫 샘플만 사용
        pos, rot = pos[0], rot[0]
    idx = {30: IDX30, 77: IDX77}.get(pos.shape[1])
    if idx is None:
        raise ValueError(f"{path}: SOMA 30/77관절 모션이 아닙니다 (관절 {pos.shape[1]}개)")
    P = {n: pos[:, i] @ M.T for n, i in idx.items()}
    R = {n: M @ rot[:, i] @ M.T for n, i in idx.items()}
    return P, R


# ---------------------------------------------------------------- 각도 계산 도우미
T_ = lambda A: np.swapaxes(A, -1, -2)
wrap = lambda a: (a + np.pi) % (2 * np.pi) - np.pi


def euler(R, seq):
    """대문자 = 몸체 고정 축 순서. 'ZXY'면 R = Rz(a) Rx(b) Ry(c)."""
    return Rot.from_matrix(R).as_euler(seq)


def angle_between(a, b):
    a = a / np.linalg.norm(a, axis=-1, keepdims=True); b = b / np.linalg.norm(b, axis=-1, keepdims=True)
    return np.degrees(np.arccos(np.clip((a * b).sum(-1), -1, 1)))


def root_rotation(R, P, mode):
    """로봇은 허리가 없어 골반과 몸통이 한 덩어리다. 그 한 덩어리를 사람의 어디에 맞출지 고른다."""
    if mode == "torso":                       # 골반 방향을 유지하면서, 엉덩이 -> 어깨 선이 사람과 같은 기울기가 되게 돌린다
        now = R["Hips"] @ REST_TORSO
        want = (P["LeftArm"] + P["RightArm"] - P["LeftLeg"] - P["RightLeg"]) / 2
        want = want / np.linalg.norm(want, axis=1, keepdims=True)
        ax = np.cross(now, want); sn = np.linalg.norm(ax, axis=1, keepdims=True)
        ang = np.arctan2(sn, (now * want).sum(1, keepdims=True))
        return Rot.from_rotvec(ax / np.maximum(sn, 1e-9) * ang).as_matrix() @ R["Hips"]
    if mode == "hips":
        return R["Hips"]
    if mode == "chest":
        return R["Chest"]
    rel = Rot.from_matrix(T_(R["Hips"]) @ R["Chest"]).as_rotvec() * 0.5      # half: 골반과 가슴의 중간
    return R["Hips"] @ Rot.from_rotvec(rel).as_matrix()


# ---------------------------------------------------------------- 사람이 요구하는 각도(자르기 전)
def leg_demand(R, Rroot, side):
    S = "Left" if side == "left" else "Right"; m = 1.0 if side == "left" else -1.0
    yaw, roll, pitch = euler(T_(Rroot) @ R[S + "Leg"], "ZXY").T              # 로봇 엉덩이 순서: yaw -> roll -> pitch
    shin = (T_(R[S + "Leg"]) @ R[S + "Shin"])[..., 2] * -1                   # 허벅지에서 본 정강이 방향
    knee = np.arctan2(-shin[:, 0], -shin[:, 2])
    ap, ar, _ = euler(T_(R[S + "Shin"]) @ R[S + "Foot"], "YXZ").T
    return dict(hip_yaw=m * yaw, hip_roll=m * roll, hip_pitch=pitch, knee=knee, ankle_pitch=ap, ankle_roll=m * ar)


def neck_demand(R, Rroot):
    """로봇 몸통에서 본 머리 방향. 로봇 몸통 기준이라 얼굴이 향하는 곳이 사람과 같아진다."""
    yaw, pitch, roll = euler(T_(Rroot) @ R["Head"], "ZYX").T
    return dict(neck_yaw=yaw, neck_pitch=pitch, _lost_roll=roll)


def arm_targets(P, Rroot, side):
    """로봇 몸통에서 본 위팔/아래팔 방향."""
    S = "Left" if side == "left" else "Right"; C = T_(Rroot)
    u = P[S + "ForeArm"] - P[S + "Arm"]; f = P[S + "Hand"] - P[S + "ForeArm"]
    n = lambda v: np.einsum("tij,tj->ti", C, v / np.linalg.norm(v, axis=1, keepdims=True))
    return n(u), n(f)


def arm_dirs(p, r, e, m):
    """코비 팔 관절각 -> 위팔/아래팔 방향."""
    sp, cp, sr, cr, se, ce = np.sin(p), np.cos(p), np.sin(r), np.cos(r), np.sin(e), np.cos(e)
    u = np.stack([-sp * cr, m * sr, -cp * cr], -1)
    # R = Ry(p) Rx(m r) Ry(e), 방향 = R (0,0,-1)
    x, y, z = -se, m * sr * ce, -cr * ce
    return u, np.stack([cp * x + sp * z, y, -sp * x + cp * z], -1)


def fit_arm(u, f, side, lim, tick):
    """범위 안에서 위팔/아래팔 방향이 사람과 가장 비슷한 (어깨 앞뒤, 어깨 옆, 팔꿈치)를 프레임마다 찾는다."""
    m = 1.0 if side == "left" else -1.0
    lo, hi = np.array(lim).T
    g = [np.linspace(a, b, k) for a, b, k in zip(lo, hi, (15, 11, 8))]
    G = np.stack(np.meshgrid(*g, indexing="ij"), -1).reshape(-1, 3)
    gu, gf = arm_dirs(*G.T, m)
    out = np.zeros((len(u), 3)); prev = None
    for t in range(len(u)):
        cost = ((gu - u[t]) ** 2).sum(1) + 0.5 * ((gf - f[t]) ** 2).sum(1)
        if prev is not None:
            cost = cost + 0.05 * ((G - prev) ** 2).sum(1)
        x0 = G[cost.argmin()]
        def res(q):
            a, b = arm_dirs(*q, m)
            r = [a - u[t], 0.707 * (b - f[t])]
            r.append(0.22 * (q - prev) if prev is not None else np.zeros(3))  # 앞 프레임과 이어지게(부드럽게)
            return np.concatenate(r)
        starts = [x0] if prev is None else [x0, prev]
        best = min((least_squares(res, np.clip(s, lo + 1e-6, hi - 1e-6), bounds=(lo, hi), max_nfev=15) for s in starts), key=lambda s: s.cost)
        out[t] = prev = best.x
        tick()
    return out


# ---------------------------------------------------------------- 외피 충돌 규칙
def apply_shell_rules(q, limits, scl, arm_head, leg_rule="roll"):
    """관절 이름 -> 각도(rad) 배열 q를 외피 규칙 A~F 안으로 밀어 넣는다.

    규칙 A(엉덩이 옆 >= max(0, -비틀기, 1.6 x 비틀기))를 맞추는 방법:
      roll : 다리 벌림을 사람에 맞추고 비틀기(발끝 방향)를 줄인다
      yaw  : 비틀기를 사람에 맞추고 다리를 더 벌린다 (저장소의 clip_leg_targets 방식)
    """
    D, r = np.degrees, np.radians
    if leg_rule == "roll":
        for s in SIDES:
            ro = np.maximum(q[f"{s}_hip_roll_joint"], 0.0)
            q[f"{s}_hip_roll_joint"] = ro
            q[f"{s}_hip_yaw_joint"] = np.clip(q[f"{s}_hip_yaw_joint"], -ro, ro / limits["A_between_legs"]["toe_out_factor"])
    for s in SIDES:                                                           # A, B, C: 다리
        q[f"{s}_knee_joint"] = np.maximum(q[f"{s}_knee_joint"], 0.0)
        k = [f"{s}_{n}_joint" for n in ("hip_yaw", "hip_roll", "knee", "ankle_pitch")]
        y, ro, a = scl.clip_leg_targets(*[D(q[n]) for n in k], np.zeros_like(q[k[0]]), limits, np)
        q[k[0]], q[k[1]], q[k[3]] = r(y), r(ro), r(a)
    ny, npi = D(q["neck_yaw_joint"]), D(q["neck_pitch_joint"])                 # E: 목
    npi = np.clip(npi, -14.0, np.where(np.abs(ny) < 44.99, 11.25, 7.0))
    rule = limits["F_arm_head"]; rest = limits["rest_pose_deg"]["shoulder_roll"]
    for t in range(len(ny)):                                                  # F: 팔과 머리
        for _ in range(60):
            bad = False
            for s in SIDES:
                cap = arm_head.roll_cap_deg(rule, D(q[f"{s}_shoulder_pitch_joint"][t]), ny[t] * rule["neck_yaw_sign"][s], npi[t])
                off = D(q[f"{s}_shoulder_roll_joint"][t]) - rest
                if cap < 0 or (off > cap and npi[t] > -5):
                    bad = True                                                # 팔 동작을 살리려고 고개를 먼저 비킨다
                elif off > cap:
                    q[f"{s}_shoulder_roll_joint"][t] = r(rest + cap)
            if not bad:
                break
            if npi[t] > -5: npi[t] -= 1.0
            else: ny[t] *= 0.9
    q["neck_yaw_joint"], q["neck_pitch_joint"] = r(ny), r(npi)
    for s in SIDES:                                                           # D: 팔을 내린 자세의 바깥 상자
        q[f"{s}_shoulder_roll_joint"] = np.maximum(q[f"{s}_shoulder_roll_joint"], r(rest))
        q[f"{s}_shoulder_pitch_joint"] = np.minimum(q[f"{s}_shoulder_pitch_joint"], r(3.5))
    return q


# ---------------------------------------------------------------- 메인
def process(path, args, env, tick):
    mj, model, names, lim, scl, checker, arm_head, limits = env
    P, R = load_motion(path); T = len(P["Hips"])
    Rroot = root_rotation(R, P, args.root)
    dem = {}
    for s in SIDES:
        for k, v in leg_demand(R, Rroot, s).items(): dem[f"{s}_{k}_joint"] = v
    nd = neck_demand(R, Rroot); dem["neck_yaw_joint"], dem["neck_pitch_joint"] = nd["neck_yaw"], nd["neck_pitch"]
    q = {k: np.clip(v, *lim[k]) for k, v in dem.items()}
    for s in SIDES:
        ks = [f"{s}_{n}_joint" for n in ("shoulder_pitch", "shoulder_roll", "elbow")]
        sol = fit_arm(*arm_targets(P, Rroot, s), s, [lim[k] for k in ks], tick)
        for i, k in enumerate(ks): q[k] = sol[:, i]
    q = {k: v.copy() for k, v in q.items()}
    q_range = {k: v.copy() for k, v in q.items()}                             # 관절 범위만 적용한 값
    before = sum(bool(checker.check_pose({k: float(q[k][t]) for k in names}, limits)) for t in range(T))
    q = apply_shell_rules(q, limits, scl, arm_head, args.leg_rule)
    # 발목은 실제로 나온 다리 자세에서 발이 사람 발과 같은 기울기가 되도록 다시 계산
    data = mj.MjData(model)
    qpos = np.zeros((T, model.nq))
    adr = {k: model.jnt_qposadr[model.joint(k).id] for k in names}
    scale = args.scale or (0.068 + 0.092) / HUMAN_LEG
    for t in range(T):
        qpos[t, 3:7] = Rot.from_matrix(Rroot[t]).as_quat()[[3, 0, 1, 2]]
        for k in names: qpos[t, adr[k]] = q[k][t]
        data.qpos[:] = qpos[t]; mj.mj_kinematics(model, data)
        for s in SIDES:
            S = "Left" if s == "left" else "Right"; m = 1.0 if s == "left" else -1.0
            Rk = data.xmat[model.body(f"{s}_knee_link").id].reshape(3, 3)
            ap, ar, _ = euler(Rk.T @ R[S + "Foot"][t], "YXZ")
            for n, v in (("ankle_pitch", ap), ("ankle_roll", m * ar)):
                k = f"{s}_{n}_joint"; q[k][t] = np.clip(v, *lim[k])
    for s in SIDES:
        k = f"{s}_ankle_pitch_joint"
        q[k] = np.radians(scl.clip_leg_targets(*[np.degrees(q[f"{s}_{n}_joint"]) for n in ("hip_yaw", "hip_roll", "knee")], np.degrees(q[k]), np.zeros(T), limits, np)[2])
    # 루트 이동: 수평은 다리 길이 비율로 줄이고, 높이는 더 낮은 발이 바닥에 닿게(점프는 비율만큼 띄움)
    hip = P["Hips"]; xy = (hip[:, :2] - hip[0, :2]) * scale
    low = np.min([P[f"{S}Foot"][:, 2] - REST_ANKLE_H for S in ("Left", "Right")] + [P[f"{S}ToeBase"][:, 2] - REST_TOE_H for S in ("Left", "Right")], axis=0)
    lift = np.maximum(low - args.lift_margin, 0) * scale
    feet = [i for i in range(model.ngeom) if model.geom_type[i] == mj.mjtGeom.mjGEOM_BOX and "ankle_roll" in model.body(model.geom_bodyid[i]).name]
    corners = np.array([[a, b, c] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)], float)
    if not args.no_foot_lock:                                                 # 디딘 발을 바닥에 고정
        for t in range(T):                                                    # 먼저 높이만 대충 맞춘 시작 자세
            for k in names: qpos[t, adr[k]] = q[k][t]
            qpos[t, :3] = [*xy[t], 0]; data.qpos[:] = qpos[t]; mj.mj_kinematics(model, data)
            qpos[t, 2] = lift[t] - min((data.geom_xpos[g] + (corners * model.geom_size[g]) @ data.geom_xmat[g].reshape(3, 3).T)[:, 2].min() for g in feet)
        c = np.load(path)["foot_contacts"]; c = c[0] if c.ndim == 3 else c
        qpos, turn = lock_feet(mj, model, qpos, c, limits, lim, np.array([vstep(f"{s}_{n}_joint") for s in SIDES for n in LEG]))
        for k in names: q[k] = qpos[:, adr[k]].copy()
        q["neck_yaw_joint"] = np.clip(q["neck_yaw_joint"] - turn, *lim["neck_yaw_joint"])   # 몸이 돈 만큼 목을 되돌려 얼굴 방향 유지
        upper = [k for k in names if "neck" in k or "shoulder" in k or "elbow" in k]
        for _ in range(8):                                                    # 팔과 목: 속도 제한 <-> 외피 규칙을 번갈아 적용
            for k in upper: q[k] = np.clip(limit_speed(q[k], vstep(k)), *lim[k])
            q = apply_shell_rules(q, limits, scl, arm_head, args.leg_rule)
            if all(np.abs(np.diff(q[k])).max() <= vstep(k) for k in upper):
                break
        xy = qpos[:, :2].copy()
    seg = {k: np.zeros((T, 3)) for k in [f"{s}_{n}" for s in SIDES for n in ("thigh", "shin", "uarm", "farm")]}
    footR = {s: np.zeros((T, 3, 3)) for s in SIDES}; footP = np.zeros((T, 2, 3))
    for t in range(T):
        for k in names: qpos[t, adr[k]] = q[k][t]
        qpos[t, :3] = [*xy[t], 0 if args.no_foot_lock else qpos[t, 2]]
        data.qpos[:] = qpos[t]; mj.mj_kinematics(model, data)
        z = min((data.geom_xpos[g] + (corners * model.geom_size[g]) @ data.geom_xmat[g].reshape(3, 3).T)[:, 2].min() for g in feet)
        if args.no_foot_lock:
            qpos[t, 2] = lift[t] - z
        X = lambda b: data.xmat[model.body(b).id].reshape(3, 3)
        for i, s in enumerate(SIDES):
            seg[f"{s}_thigh"][t] = -X(f"{s}_hip_pitch_link")[:, 2]; seg[f"{s}_shin"][t] = -X(f"{s}_knee_link")[:, 2]
            seg[f"{s}_uarm"][t] = X("torso_link").T @ -X(f"{s}_shoulder_roll_link")[:, 2]
            seg[f"{s}_farm"][t] = X("torso_link").T @ -X(f"{s}_elbow_link")[:, 2]
            footR[s][t] = X(f"{s}_ankle_roll_link"); footP[t, i] = data.site(f"{s}_foot").xpos
    # ---- 측정
    rep = dict(frames=T, joints={}, segments_deg={}, shell_violation_frames_before=before)
    rep["shell_violation_frames_after"] = sum(bool(checker.check_pose({k: float(q[k][t]) for k in names}, limits)) for t in range(T))
    for k, v in dem.items():
        lo, hi = lim[k]; over = np.maximum(np.maximum(lo - v, v - hi), 0)
        amp = lambda a: float(np.degrees(np.percentile(a, 95) - np.percentile(a, 5)))
        corr = float(np.corrcoef(v, q[k])[0, 1]) if q[k].std() > 1e-6 else 0.0
        rep["joints"][k] = dict(want=[float(np.degrees(v.min())), float(np.degrees(v.max()))], limit=np.degrees([lo, hi]).round(2).tolist(),
                                clipped_pct=float((over > 1e-6).mean() * 100), over_max=float(np.degrees(over.max())),
                                amp_human=amp(v), amp_robot=amp(q[k]), corr=corr)
    for s in SIDES:
        S = "Left" if s == "left" else "Right"
        u, f = arm_targets(P, Rroot, s)
        for n, tgt in (("thigh", -R[S + "Leg"][..., 2]), ("shin", -R[S + "Shin"][..., 2]), ("uarm", u), ("farm", f)):
            e = angle_between(seg[f"{s}_{n}"], tgt); rep["segments_deg"][f"{s}_{n}"] = [float(e.mean()), float(e.max())]
        e = angle_between(footR[s][..., 2], R[S + "Foot"][..., 2]); rep["segments_deg"][f"{s}_foot_tilt"] = [float(e.mean()), float(e.max())]
    rel = Rot.from_matrix(T_(R["Hips"]) @ R["Chest"]).magnitude(); rep["waist_bend_deg"] = [float(np.degrees(rel.mean())), float(np.degrees(rel.max()))]
    rep["head_roll_max_deg"] = float(np.degrees(np.abs(nd["_lost_roll"]).max()))
    vel = np.abs(np.diff(np.stack([q[k] for k in names], 1), axis=0)) * args.fps
    rep["over_speed"] = {k: float(vel[:, i].max()) for i, k in enumerate(names) if vel[:, i].max() > env_speed(k) * args.speed * 1.001}
    con = np.load(path)["foot_contacts"]; con = (con[0] if con.ndim == 3 else con) > 0.5
    con = np.stack([con[:, :2].all(1), con[:, 2:].all(1)], 1)
    v = np.linalg.norm(np.diff(footP[..., :2], axis=0), axis=-1) * args.fps; c = con[1:] & con[:-1]
    rep["foot_slip_mps"] = float(v[c].mean()) if c.any() else 0.0
    hf = np.stack([P["LeftFoot"], P["RightFoot"]], 1); vh = np.linalg.norm(np.diff(hf[..., :2], axis=0), axis=-1) * args.fps
    rep["human_foot_slip_mps"] = float(vh[c].mean()) if c.any() else 0.0
    rep["root_speed_mps"] = float(np.linalg.norm(np.diff(xy, axis=0), axis=1).mean() * args.fps)
    return qpos, rep


def env_speed(k):
    """서보 무부하 속도(rad/s) - kobi20/README.md 3절."""
    return 4.8171 if "hip_roll" in k else 10.7861 if ("shoulder" in k or "elbow" in k) else 6.3879


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("motions", nargs="+"); ap.add_argument("--kobi", required=True, help="kobi-robot 저장소 폴더")
    ap.add_argument("--out", default="result"); ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--root", choices=("torso", "hips", "half", "chest"), default="torso", help="로봇 몸통을 사람의 어디에 맞출지")
    ap.add_argument("--leg-rule", choices=("roll", "yaw"), default="roll", help="다리 외피 규칙을 맞출 때 우선할 것")
    ap.add_argument("--no-foot-lock", action="store_true", help="디딘 발 고정을 끔(비교용)")
    ap.add_argument("--speed", type=float, default=0.8, help="서보 무부하 속도의 몇 배까지 쓸지")
    ap.add_argument("--scale", type=float, default=0.0, help="이동 거리 비율(0이면 다리 길이 비율)")
    ap.add_argument("--lift-margin", type=float, default=0.03, help="이 높이(m, 사람 기준) 아래는 바닥에 닿은 것으로 봄")
    args = ap.parse_args()
    import mujoco as mj
    kobi = Path(args.kobi) / "kobi20"; sys.path.insert(0, str(kobi / "shell_rules"))
    import shell_coupled_limits as scl, shell_coupled_checker as checker, shell_arm_head as arm_head
    limits = checker.load_limits(kobi / "shell_rules/shell_coupled_limits_v8.json")
    model = mj.MjModel.from_xml_path(str(kobi / "mujoco/scene_kobi20_v8.xml"))
    names = [model.joint(i).name for i in range(model.njnt) if model.jnt_type[i] == mj.mjtJoint.mjJNT_HINGE]
    eps = np.radians(0.01)                                                    # MJCF 반올림(60.0001도) 때문에 규칙에 걸리지 않게 조금 안쪽
    lim = {k: (model.joint(k).range[0] + eps, model.joint(k).range[1] - eps) for k in names}
    env = (mj, model, names, lim, scl, checker, arm_head, limits)
    global vstep
    vstep = lambda k: env_speed(k) * args.speed / args.fps                    # 한 프레임에 움직여도 되는 최대 각도(rad)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    total = 2 * sum(np.load(p)["posed_joints"].shape[-3] for p in args.motions); state = [0]; t0 = time.time()

    def tick():                                                               # 한 줄 진행 막대
        state[0] += 1
        if state[0] % 20 == 0 or state[0] == total:
            f = state[0] / total; left = (time.time() - t0) * (1 - f) / f
            print(f"\r[{'#' * int(30 * f):<30}] {state[0]}/{total}  남은 시간 {left:4.0f}초", end="", file=sys.stderr, flush=True)
    report = {}
    for p in map(Path, args.motions):
        name = p.parent.name if p.stem == "motion" else p.stem
        qpos, report[name] = process(p, args, env, tick)
        np.savez(out / f"{name}_qpos.npz", qpos=qpos, fps=args.fps, joint_names=names)
    print(file=sys.stderr)
    (out / "report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
