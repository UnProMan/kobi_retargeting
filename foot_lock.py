"""발 고정: 디딘 발이 미끄러지거나 뜨지 않도록 몸 위치와 다리 관절을 모션 전체에 대해 한꺼번에 푼다.

프레임마다 푸는 값 16개 = 몸 위치 3 + 몸 좌우 회전 1 + 다리 관절 12 (상체는 건드리지 않음)
맞추는 조건
  1) 디딘 발뒤꿈치/발끝은 바닥(z=0)에 붙고, 디딘 동안 같은 자리에 머문다
  2) 들고 있는 발은 바닥을 뚫지 않는다
  3) 다리 각도는 원래 리타게팅 결과에서 되도록 벗어나지 않는다
  4) 움직임은 부드럽다
  5) 관절 범위와 두 다리 사이 외피 규칙(A)을 지킨다
  6) 관절이 서보 속도 상한을 넘지 않는다
"""
import numpy as np
from scipy.linalg import solveh_banded

LEG = ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle_pitch", "ankle_roll")
D = np.pi / 180
# 각 조건에서 "이 정도 어긋남 = 벌점 1"이 되는 크기 (작을수록 엄격)
TOL = dict(contact=0.0010, floor=0.0010, limit=0.2 * D, root_step=0.004, root_z=0.008, root_yaw=4 * D, acc_root=0.0008, acc_joint=1.2 * D)
TOL_JOINT = np.array([5, 4, 4, 5, 6, 6]) * D


def clean_contacts(c, gap=3, short=3):
    """짧게 끊긴 접촉은 잇고, 아주 짧은 접촉은 지운다."""
    c = c.copy()
    for k in range(c.shape[1]):
        for val, n in ((False, gap), (True, short)):
            x = c[:, k]; edges = np.flatnonzero(np.diff(np.r_[~x[0], x, ~x[-1]].astype(int)))
            for a, b in zip(edges[:-1], edges[1:]):
                if x[a] == val and b - a <= n and a > 0 and b < len(x):
                    x[a:b] = not val
    return c


def intervals(x):
    e = np.flatnonzero(np.diff(np.r_[0, x.astype(int), 0]))
    return list(zip(e[::2], e[1::2]))


def lock_feet(mj, model, qpos, contacts, limits, lim, vmax=None, step=None, iters=36):
    """qpos (T,27), contacts (T,4)=[왼뒤꿈치, 왼발끝, 오른뒤꿈치, 오른발끝] -> 고정된 qpos, 몸이 추가로 돈 각도(rad)"""
    T = len(qpos); data = mj.MjData(model); con = clean_contacts(np.asarray(contacts) > 0.5)
    names = [f"{s}_{j}_joint" for s in ("left", "right") for j in LEG]
    qa = np.array([model.joint(n).qposadr[0] for n in names]); da = np.array([model.joint(n).dofadr[0] for n in names])
    lo, hi = np.array([lim[n] for n in names]).T; lo = lo.copy(); lo[[3, 9]] = np.maximum(lo[[3, 9]], 0)
    toe_out = limits["A_between_legs"]["toe_out_factor"]
    # 발바닥 네 모서리(뒤꿈치 2, 발끝 2)
    body, corner, group = [], [], []
    for f, s in enumerate(("left", "right")):
        g = model.geom(f"{s}_foot").id
        for e, sx in enumerate((-1, 1)):
            for sy in (-1, 1):
                body.append(model.geom_bodyid[g]); corner.append(model.geom_pos[g] + model.geom_size[g] * [sx, sy, -1]); group.append(2 * f + e)
    group = np.array(group); on = con[:, group]                               # (T,8)
    q, ref = qpos.copy(), qpos.copy(); yaw = np.zeros(T); N = 16
    ref_step = np.diff(ref[:, :3], axis=0)

    def fk(t, jac):
        data.qpos[:] = q[t]; mj.mj_kinematics(model, data); mj.mj_comPos(model, data)
        P, J = np.zeros((8, 3)), np.zeros((8, 3, N)); jp = np.zeros((3, model.nv)); com = q[t, :3]
        for i in range(8):
            P[i] = data.xpos[body[i]] + data.xmat[body[i]].reshape(3, 3) @ corner[i]
            if jac:
                mj.mj_jac(model, data, jp, None, P[i], body[i])
                J[i, :, :3] = np.eye(3); r = P[i] - com; J[i, :, 3] = [-r[1], r[0], 0]; J[i, :, 4:] = jp[:, da]
        return P, J

    segs = [(f, a, b) for f in (0, 1) for a, b in intervals(con[:, 2 * f] | con[:, 2 * f + 1])]

    def anchors(P):
        """디딘 구간마다 발이 머물 자리(위치 + 방향) 하나를 정한다. 두 부분이 다 닿은 프레임의 평균을 쓴다."""
        A = np.full((T, 8, 2), np.nan)
        for f, a, b in segs:
            i = slice(4 * f, 4 * f + 4); full = con[a:b, 2 * f] & con[a:b, 2 * f + 1]
            use = P[a:b, i][full] if full.any() else P[a:b, i]
            c = use.mean((0, 1))[:2]; d = (use[:, 2:].mean(1) - use[:, :2].mean(1))[:, :2].mean(0); d /= np.linalg.norm(d)
            half = model.geom_size[model.geom("left_foot" if f == 0 else "right_foot").id]
            n = np.array([-d[1], d[0]])
            A[a:b, i] = np.array([c + sx * half[0] * d + sy * half[1] * n for sx in (-1, 1) for sy in (-1, 1)])
        return A

    # 시작점: 디딘 발이 가장 덜 밀리는 몸 이동 경로 (선형 최소제곱)
    P = np.array([fk(t, False)[0] for t in range(T)])
    rel = P[..., :2] - q[:, None, :2]; w = (on[1:] & on[:-1]).astype(float)
    num = (w[..., None] * -(rel[1:] - rel[:-1])).sum(1) + 0.3 * ref_step[:, :2]
    vel = num / (w.sum(1, keepdims=True) + 0.3)
    k = np.array([1, 2, 3, 2, 1.]) / 9; vel = np.stack([np.convolve(np.pad(vel[:, i], 2, "edge"), k, "valid") for i in (0, 1)], 1)
    q[:, :2] = ref[0, :2] + np.r_[np.zeros((1, 2)), np.cumsum(vel, 0)]

    wa = np.r_[np.full(3, 1 / TOL["acc_root"]), 1 / (1.5 * D), np.full(12, 1 / TOL["acc_joint"])] ** 2
    for it in range(iters):
        PJ = [fk(t, True) for t in range(T)]; P = np.array([x[0] for x in PJ])
        if it % 4 == 0 and it < 24:
            A = anchors(P)
        H = np.zeros((T, N, N)); g = np.zeros((T, N)); off1 = np.zeros((T, N)); off2 = np.zeros((T, N))   # 시간 방향 결합은 대각만
        x = np.c_[q[:, :3], yaw, q[:, qa]]; xr = np.c_[ref[:, :3], np.zeros(T), ref[:, qa]]
        for t in range(T):
            J = PJ[t][1]; rows, res = [], []
            c = on[t]
            for ax in (0, 1):
                rows.append(J[c, ax] / TOL["contact"]); res.append((P[t, c, ax] - A[t, c, ax]) / TOL["contact"])
            rows.append(J[c, 2] / TOL["floor"]); res.append(P[t, c, 2] / TOL["floor"])
            low = ~c & (P[t, :, 2] < 0.002)                                   # 들고 있는 발은 2 mm 이상 띄움
            rows.append(J[low, 2] / TOL["floor"]); res.append((P[t, low, 2] - 0.002) / TOL["floor"])
            j = x[t, 4:]; r = np.zeros((0, N))
            E = np.eye(N)
            for i in range(12):
                rows.append(E[4 + i][None] / TOL_JOINT[i % 6]); res.append([(j[i] - xr[t, 4 + i]) / TOL_JOINT[i % 6]])
                if j[i] < lo[i] or j[i] > hi[i]:
                    rows.append(E[4 + i][None] / TOL["limit"]); res.append([(j[i] - np.clip(j[i], lo[i], hi[i])) / TOL["limit"]])
            for f in (0, 6):                                                  # 외피 규칙 A
                for coef in (-1.0, toe_out):
                    v = j[f + 1] - coef * j[f]
                    if v < 0:
                        rows.append((E[5 + f] - coef * E[4 + f])[None] / TOL["limit"]); res.append([v / TOL["limit"]])
                if j[f + 1] < 0:
                    rows.append(E[5 + f][None] / TOL["limit"]); res.append([j[f + 1] / TOL["limit"]])
            rows.append(E[3][None] / TOL["root_yaw"]); res.append([yaw[t] / TOL["root_yaw"]])
            rows.append(E[2][None] / (TOL["root_z"] * (3 if c.any() else 1))); res.append([(q[t, 2] - ref[t, 2]) / (TOL["root_z"] * (3 if c.any() else 1))])
            R = np.concatenate(rows); e = np.concatenate(res); H[t] = R.T @ R; g[t] = R.T @ e
        # 몸 이동 속도는 사람 경로에 약하게 묶음
        ws = 1 / TOL["root_step"] ** 2 * 0.25; dv = np.diff(q[:, :2], axis=0) - ref_step[:, :2]
        for i in (0, 1):
            H[1:, i, i] += ws; H[:-1, i, i] += ws; off1[1:, i] -= ws; g[1:, i] += ws * dv[:, i]; g[:-1, i] -= ws * dv[:, i]
        if vmax is not None:                                                  # 6) 관절이 한 프레임에 vmax보다 많이 움직이지 않게
            dv = np.diff(q[:, qa], axis=0); over = dv - np.clip(dv, -vmax * 0.985, vmax * 0.985)
            wv = (over != 0) / (0.1 * D) ** 2; i = np.arange(4, 16)
            H[1:, i, i] += wv; H[:-1, i, i] += wv; off1[1:, 4:] -= wv; g[1:, 4:] += wv * over; g[:-1, 4:] -= wv * over
        # 부드러움: 가속도(2차 차분)
        xs = x.copy(); s2 = xs[2:] - 2 * xs[1:-1] + xs[:-2]
        s2[:, 4:] -= (xr[2:] - 2 * xr[1:-1] + xr[:-2])[:, 4:] * 0.5           # 관절은 원래 움직임의 절반까지는 가속 허용
        idx = np.arange(N)
        for a_, ca in ((0, 1.), (1, -2.), (2, 1.)):
            g[a_:T - 2 + a_] += ca * wa * s2; H[a_:T - 2 + a_, idx, idx] += ca * ca * wa
        off1[1:T - 1] += -2 * wa; off1[2:T] += -2 * wa; off2[2:T] += wa
        # 띠 행렬로 풀기
        bw = 2 * N; ab = np.zeros((bw + 1, T * N)); lamb = 1e-3
        for r_ in range(N):
            for c_ in range(r_, N):
                ab[bw - (c_ - r_), np.arange(T) * N + c_] = H[:, r_, c_] * (1 + (lamb if r_ == c_ else 0))
        cols = (np.arange(T)[:, None] * N + idx)
        ab[bw - N, cols[1:].ravel()] = off1[1:].ravel(); ab[bw - 2 * N, cols[2:].ravel()] = off2[2:].ravel()
        dx = -solveh_banded(ab, g.ravel()).reshape(T, N)
        dx *= min(1.0, 0.25 / max(np.abs(dx[:, 3:]).max(), 1e-9))
        q[:, :3] += dx[:, :3]; yaw += dx[:, 3]; q[:, qa] += dx[:, 4:]
        h = dx[:, 3] / 2; w0, x0, y0, z0 = q[:, 3:7].T.copy(); ch, sh = np.cos(h), np.sin(h)
        q[:, 3:7] = np.stack([ch * w0 - sh * z0, ch * x0 - sh * y0, ch * y0 + sh * x0, ch * z0 + sh * w0], 1)
        if step: step()
    # 남은 아주 작은 위반 정리
    j = np.clip(q[:, qa], lo, hi)
    for f in (0, 6):
        j[:, f + 1] = np.maximum(j[:, f + 1], 0)
        j[:, f] = np.clip(j[:, f], -j[:, f + 1], np.minimum(j[:, f + 1] / toe_out, 14.99 * D))   # 규칙 A, B
        cp = np.array(limits["C_knee_ankle"]["points_knee_to_ankle_max"]); j[:, f + 4] = np.minimum(j[:, f + 4], np.interp(j[:, f + 3] / D, cp[:, 0], cp[:, 1]) * D)
    q[:, qa] = j
    for t in range(T):                                                        # 어떤 모서리도 바닥 아래로 내려가지 않게
        q[t, 2] -= min(fk(t, False)[0][:, 2].min(), 0)
    return q, yaw


def limit_speed(x, vmax, smooth=1.5, iters=60):
    """관절 하나의 각도 x(rad, T개)를 원래 값에 가깝게 두면서, 한 프레임 변화량이 vmax를 넘지 않게 부드럽게 만든다."""
    T = len(x); y = x.copy(); w = np.zeros(T - 1); target = np.zeros(T - 1)
    for _ in range(iters):
        ab = np.zeros((3, T)); ab[2] = 1.0; b = x.copy()                      # (y - x)^2
        for a_, ca in ((0, 1.), (1, -2.), (2, 1.)):                           # smooth * (2차 차분)^2
            ab[2, a_:T - 2 + a_] += ca * ca * smooth
        ab[1, 1:T - 1] -= 2 * smooth; ab[1, 2:T] -= 2 * smooth; ab[0, 2:T] += smooth
        ab[2, 1:] += w; ab[2, :-1] += w; ab[1, 1:] -= w; b[1:] += w * target; b[:-1] -= w * target
        y = solveh_banded(ab, b); dv = np.diff(y); over = np.abs(dv) > vmax * 0.99
        if not over.any():
            break
        w = np.where(over, 1e4, w); target = np.where(over, np.sign(dv) * vmax * 0.98, target)
    return y
