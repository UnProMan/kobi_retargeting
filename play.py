"""리타게팅 결과를 MuJoCo로 재생.

창으로 보기   : python play.py --kobi /path/to/kobi-robot result/이름_qpos.npz
영상으로 저장 : python play.py --kobi /path/to/kobi-robot result/이름_qpos.npz --human motion.npz --video out.mp4
                (--human을 주면 원본 사람 모션을 옆에 뼈대로 같이 그림)
"""
import argparse, os, subprocess, sys, time
from pathlib import Path
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("qpos"); ap.add_argument("--kobi", required=True)
ap.add_argument("--human"); ap.add_argument("--video"); ap.add_argument("--zoom", action="store_true", help="다리만 크게 보기"); ap.add_argument("--view", type=float, default=30, help="카메라 각도: 0 = 정면, 90 = 옆")
a = ap.parse_args()
if a.video and sys.platform.startswith("linux"):                  # 화면 없는 리눅스 서버용. 윈도우와 맥은 기본값 사용
    os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco as mj

z = np.load(a.qpos); qpos, fps = z["qpos"], float(z["fps"])
spec = mj.MjSpec.from_file(str(Path(a.kobi) / "kobi20/mujoco/scene_kobi20_v8.xml"))
spec.add_texture(name="sky", type=mj.mjtTexture.mjTEXTURE_SKYBOX, builtin=mj.mjtBuiltin.mjBUILTIN_GRADIENT, rgb1=[0.80, 0.87, 0.95], rgb2=[0.96, 0.97, 0.99], width=256, height=256)
model = spec.compile(); data = mj.MjData(model)

if not a.video:                                                 # 창으로 재생 (운동학만, 물리 없음)
    import mujoco.viewer
    with mujoco.viewer.launch_passive(model, data) as v:
        start = time.perf_counter()
        frame = 0
        while v.is_running():
            # 한 프레임 이상 밀리면 경과 시간에 맞는 자세부터 재생한다.
            elapsed = time.perf_counter() - start
            frame = max(frame, int(elapsed * fps))
            data.qpos[:] = qpos[frame % len(qpos)]
            mj.mj_forward(model, data)
            v.sync()

            # 시작 시각을 기준으로 예약해 계산 및 화면 갱신 시간이 누적되지 않게 한다.
            frame += 1
            remaining = start + frame / fps - time.perf_counter()
            if remaining > 0:
                time.sleep(remaining)
    sys.exit()

W, H = 960, 540
model.vis.global_.offwidth, model.vis.global_.offheight = W, H
ren = mj.Renderer(model, H, W); cam = mj.MjvCamera(); cam.distance, cam.elevation = 1.55, -12
model.vis.headlight.ambient[:] = 0.25; model.vis.headlight.diffuse[:] = 0.35; model.light_diffuse[:] = 0.35
opt = mj.MjvOption(); opt.geomgroup[:] = 0; opt.geomgroup[0:3] = 1
if a.human:
    from kobi_retarget import IDX30, IDX77
    P = np.load(a.human)["posed_joints"]; P = P[0] if P.ndim == 4 else P
    I = IDX30 if P.shape[1] == 30 else IDX77
    M = np.array([[0., 0, 1], [1, 0, 0], [0, 1, 0]]); P = P @ M.T
    chain = [("Hips", "Chest"), ("Chest", "Head")] + [(x + p, x + q) for x in ("Left", "Right") for p, q in
             (("Arm", "ForeArm"), ("ForeArm", "Hand"), ("Leg", "Shin"), ("Shin", "Foot"), ("Foot", "ToeBase"))]
    chain += [("Chest", "LeftArm"), ("Chest", "RightArm"), ("Hips", "LeftLeg"), ("Hips", "RightLeg")]
    S = 0.40                                                    # 코비 키에 맞춰 줄임


def add_human(scene, t, right):
    off = np.array([*(qpos[t, :2] - P[t, 0, :2] * S + 0.62 * right), 0])      # 화면 오른쪽에 나란히
    def geom():
        g = scene.geoms[scene.ngeom]; scene.ngeom += 1; return g
    for p, q in chain:
        col = np.array([0.15, 0.45, 0.85, 1] if p.startswith("Left") or q.startswith("Left") else [0.95, 0.55, 0.1, 1] if p.startswith("Right") or q.startswith("Right") else [0.3, 0.3, 0.35, 1], np.float32)
        g = geom(); mj.mjv_initGeom(g, mj.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.zeros(9), col)
        mj.mjv_connector(g, mj.mjtGeom.mjGEOM_CAPSULE, 0.012, P[t, I[p]] * S + off, P[t, I[q]] * S + off)
    g = geom(); mj.mjv_initGeom(g, mj.mjtGeom.mjGEOM_SPHERE, np.full(3, 0.042), P[t, I["Head"]] * S + off + [0, 0, 0.03], np.eye(3).ravel(), np.array([0.3, 0.3, 0.35, 1], np.float32))


ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(fps), "-i", "-",
                       "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", a.video], stdin=subprocess.PIPE)
def heading(t):
    w, x, y, zq = qpos[t, 3:7]; return np.arctan2(2 * (w * zq + x * y), 1 - 2 * (y * y + zq * zq))


t0 = time.time(); look = qpos[0, :2].copy(); hd = heading(0)
for t in range(len(qpos)):
    data.qpos[:] = qpos[t]; mj.mj_forward(model, data)
    look += 0.15 * (qpos[t, :2] - look)
    hd += 0.04 * ((heading(t) - hd + np.pi) % (2 * np.pi) - np.pi)              # 카메라는 로봇 앞쪽 비스듬한 곳에서 천천히 따라감
    az = hd + np.pi - np.radians(a.view); right = np.array([np.sin(az), -np.cos(az)])
    cam.azimuth = np.degrees(az); cam.lookat[:] = [*(look + (0.31 * right if a.human else 0)), 0.34]
    if a.zoom:
        cam.distance, cam.elevation = 0.62, -8; cam.lookat[:] = [*look, 0.12]
    ren.update_scene(data, cam, opt)
    ren.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0; ren.scene.flags[mj.mjtRndFlag.mjRND_REFLECTION] = 0
    if a.human:
        add_human(ren.scene, t, right)
    ff.stdin.write(ren.render().tobytes())
    f = (t + 1) / len(qpos); print(f"\r[{'#' * int(30 * f):<30}] {t + 1}/{len(qpos)}  남은 시간 {(time.time() - t0) * (1 - f) / f:4.0f}초", end="", file=sys.stderr, flush=True)
ff.stdin.close(); ff.wait(); print(file=sys.stderr)
