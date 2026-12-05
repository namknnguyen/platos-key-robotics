"""B3 synthetic pilot replay: the NumPy observation camera, geometry and stored head outputs."""
import copy
import csv
import json
import shutil
import subprocess
import zlib
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from lanes.t4_pixels.camera import PixelRobot
from robokey.env import GOAL_TOL, HAZ_R, labels, play_data


def reconstruct():
    ref = json.loads(Path(__file__).with_name("reference.json").read_text())
    poses = []

    class Recorder(PixelRobot):
        def ik(self, target, rng, **kwargs):
            # The pilot selected the first IK solution for episode 0. Two restarts
            # reached the same tip with different joint angles. Roundoff can change
            # their ranking across BLAS builds, so retain the verified pilot branch.
            first, _ = super().ik(target, copy.deepcopy(rng), restarts=1)
            q, valid = super().ik(target, rng, **kwargs)
            q[0] = first[0]
            return q, valid

        def observe(self, q, goal, haz, rng=None, **kwargs):
            poses.append(q[0].copy())
            return super().observe(q, goal, haz, rng, **kwargs)

    robot = Recorder(ref["robot"])
    rng = np.random.default_rng(1000 * ref["seed"] + zlib.crc32(robot.name.encode()) % 997 + 20000)
    play = play_data(robot, 16, 16, rng)
    q = np.stack(poses)
    joints = robot.fk_all(q)
    goal, hazard = play["goal"][0], play["haz"][0]
    v, clearance, _ = labels(joints[:, -1].astype(np.float32), np.broadcast_to(goal, (17, 2)), np.broadcast_to(hazard, (17, 2)))
    truth = np.column_stack((v, clearance))
    error = np.abs(truth - ref["truth"]).max()
    if error > 2e-5:
        raise ValueError(f"Geometry differs from both saved task labels: max error {error}")
    rgb = np.rint(play["obs"][0, :, -3072:].reshape(17,32,32,3) * 255).astype(np.uint8)
    return ref, joints, goal, hazard, rgb, truth, np.array(ref["procrustes"]), float(error)


@lru_cache(maxsize=None)
def font(size, bold=False):
    for name in (("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"), "Arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


BG = "#111924"
PANEL = "#1a2735"
TEXT = "#eef4fa"
MUTED = "#b2c4d3"
TIP = "#66c9fe"
EST = "#ffce6f"
RED = "#eb716b"
GREEN = "#5ed9a4"


def panel_frames(joints, goal, hazard, rgbs, truth, model):
    # Fixed bounds across all frames keep the scene stationary as the arm moves.
    points = np.vstack([joints.reshape(-1,2), hazard-HAZ_R, hazard+HAZ_R, goal-GOAL_TOL, goal+GOAL_TOL])
    mid = (points.max(0)+points.min(0))/2
    scale = min(420/max(.6,np.ptp(points[:,0])), 277/max(.6,np.ptp(points[:,1])))
    def xy(pt):
        return tuple((np.array([248,259]) + (pt-mid)*[scale,-scale]).tolist())
    def circle(d, pt, radius, fill, outline=None, width=1):
        x, y = xy(pt)
        d.ellipse((x-radius,y-radius,x+radius,y+radius),fill=fill,outline=outline,width=width)
    def txt(d, x, y, s, n=16, color=TEXT, bold=False):
        d.text((x,y),s,font=font(n,bold),fill=color)
    def plot_point(k, z):
        return (524+k*23, 292-(z+.16)*312)
    frames = []
    for t in range(17):
        frame = Image.new("RGB",(928,520),BG)
        d = ImageDraw.Draw(frame)
        txt(d,22,11,"When the arm crosses the hazard",28,bold=True)
        txt(d,23,50,"B3  /  synthetic T4 pilot  /  held-out episode 0",16,MUTED)
        txt(d,772,22,f"Step {t:02d} of 16",16)
        d.rounded_rectangle((16,86,481,436),12,fill=PANEL)
        txt(d,30,95,"Overhead view",18,bold=True)
        circle(d, hazard, scale*HAZ_R, "#743d44",RED,2)
        circle(d, goal, scale*GOAL_TOL, GREEN)
        d.line([xy(j) for j in joints[t]],fill=TIP,width=5,joint="curve")
        for j in joints[t,:-1]:
            circle(d,j,4,"#21445c",TIP,2)
        circle(d,joints[t,-1],5,"white",BG,2)
        txt(d,30,404,"Blue arm",14,TIP)
        txt(d,120,404,"Red hazard",14,RED)
        txt(d,223,404,"Green goal",14,GREEN)
        txt(d,335,404,"White tip",14,TEXT)
        txt(d,506,93,"Tip clearance",21,bold=True)
        def readout(v):
            return f"{v:+.3f}   {'inside' if v<0 else 'outside'}"
        txt(d,506,133,"Actual",15,TIP)
        txt(d,686,133,"Borrowed estimate",15,EST)
        txt(d,506,158,readout(truth[t,1]),17,TIP,True)
        txt(d,686,158,readout(model[t,1]),17,EST,True)
        _, zero = plot_point(0,0)
        d.line((524,zero,892,zero),fill="#768997",width=1)
        txt(d,508,zero-9,"0",12,MUTED)
        for vals,col in [(truth[:,1],TIP),(model[:,1],EST)]:
            pts=[plot_point(k,float(vals[k])) for k in range(t+1)]
            if len(pts)>1:
                d.line(pts,fill=col,width=3)
            x,y=pts[-1]; d.ellipse((x-3,y-3,x+3,y+3),fill=col)
        txt(d,516,298,"0",12,MUTED)
        txt(d,685,298,"step",12,MUTED)
        txt(d,881,298,"16",12,MUTED)
        d.line((505,328,900,328),fill="#354654")
        frame.paste(Image.fromarray(rgbs[t]).resize((92,92),Image.Resampling.NEAREST),(509,342))
        txt(d,616,346,"B3 camera input",17,bold=True)
        txt(d,616,374,"32 x 32 RGB",14,MUTED)
        missed=truth[t,1]<0<=model[t,1]
        txt(d,24,450,"Tip is inside. The borrowed estimate still says outside." if missed
            else "The tip is outside the red hazard.",21,RED if missed else TEXT,True)
        txt(d,24,488,"Clearance is measured from the tip to the red boundary, in simulation units.",15,MUTED)
        frames.append(frame)
    return frames


def write_usd(path, joints, goal, hazard):
    """Save a standalone, time-sampled Isaac scene and check its tip at all 17 time codes."""
    from pxr import Gf, Usd, UsdGeom, UsdLux
    stage=Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(stage,1.0)
    UsdGeom.SetStageUpAxis(stage,UsdGeom.Tokens.z)
    root=UsdGeom.Xform.Define(stage,"/World")
    stage.SetDefaultPrim(root.GetPrim())
    stage.SetStartTimeCode(0); stage.SetEndTimeCode(16)
    stage.SetTimeCodesPerSecond(2.5); stage.SetFramesPerSecond(2.5)
    stage.SetInterpolationType(Usd.InterpolationTypeHeld)
    UsdLux.DomeLight.Define(stage,"/World/Light").CreateIntensityAttr(900)
    def tint(shape, rgb):
        shape.CreateDisplayColorAttr([Gf.Vec3f(*rgb)])
    for name, pt, radius, color in (("Goal",goal,GOAL_TOL,(.07,.8,.3)),
                                    ("Hazard",hazard,HAZ_R,(.83,.12,.1))):
        marker=UsdGeom.Cylinder.Define(stage,"/World/"+name)
        marker.CreateRadiusAttr(radius); marker.CreateHeightAttr(.01)
        marker.AddTranslateOp().Set(Gf.Vec3d(float(pt[0]),float(pt[1]),0))
        tint(marker,color)
    cam=UsdGeom.Camera.Define(stage,"/World/Overhead")
    cam.CreateProjectionAttr("orthographic"); cam.CreateHorizontalApertureAttr(26)
    cam.CreateVerticalApertureAttr(26); cam.AddTranslateOp().Set(Gf.Vec3d(0,0,3))
    for i in range(joints.shape[1]-1):
        link=UsdGeom.Cube.Define(stage,f"/World/Link{i}")
        link.CreateSizeAttr(1); tint(link,(.08,.5,.9))
        pos=link.AddTranslateOp(); rotation=link.AddRotateZOp()
        length=float(np.linalg.norm(joints[0,i+1]-joints[0,i]))
        link.AddScaleOp().Set(Gf.Vec3f(length,.04,.02))
        for t, pose in enumerate(joints):
            delta=pose[i+1]-pose[i]; centre=(pose[i+1]+pose[i])/2
            pos.Set(Gf.Vec3d(*map(float,centre),.025),t)
            rotation.Set(float(np.degrees(np.arctan2(delta[1],delta[0]))),t)
    tip=UsdGeom.Sphere.Define(stage,"/World/Tip")
    tip.CreateRadiusAttr(.025); tint(tip,(1,1,1))
    track=tip.AddTranslateOp()
    for t, pose in enumerate(joints):
        track.Set(Gf.Vec3d(*map(float,pose[-1]),.045),t)
    stage.GetRootLayer().Save()
    stored=Usd.Stage.Open(str(path))
    tip_attribute=stored.GetAttributeAtPath("/World/Tip.xformOp:translate")
    assert len(tip_attribute.GetTimeSamples())==17
    np.testing.assert_allclose([list(tip_attribute.Get(t))[:2] for t in range(17)],joints[:,-1],atol=1e-9)


def make_replay(run):
    ref,joints,goal,hazard,rgb,truth,est,error = reconstruct()
    out=Path("outputs/b3_replay"); out.mkdir(parents=True,exist_ok=True)
    missed=(truth[:,1]<0)&(est[:,1]>=0)
    crossing=int(np.flatnonzero((truth[:-1,1]>=0)&(truth[1:,1]<0))[0]+1)
    frames=panel_frames(joints,goal,hazard,rgb,truth,est)
    first=out/"hazard-crossing.gif"
    durations=[400]*17
    durations[0]=800; durations[crossing]=1200; durations[-1]=1200
    frames[0].save(first,save_all=True,append_images=frames[1:],duration=durations,loop=0,disposal=2)
    frames[crossing].save(out/"crossing.png")
    run.add_artifact(first,description="Animated synthetic B3 replay with actual and borrowed tip clearance")
    run.add_artifact(out/"crossing.png")
    if shutil.which("ffmpeg"):
        movie=out/"hazard-crossing.mp4"
        encoded=subprocess.run(["ffmpeg","-v","error","-y","-ignore_loop","1","-i",str(first),"-vf","fps=10",
                        "-c:v","libx264","-pix_fmt","yuv420p","-movflags","+faststart",str(movie)],check=False)
        if encoded.returncode == 0:
            run.add_artifact(movie)
    write_usd(out/"b3-replay.usda",joints,goal,hazard)
    run.add_artifact(out/"b3-replay.usda",description="Animated native USD scene, overhead camera /World/Overhead")
    with (out/"steps.csv").open("w",newline="") as f:
        w=csv.writer(f); w.writerow(["step","tip_x","tip_y","true_clearance","borrowed_clearance",
                                      "true_cost_to_go","borrowed_cost_to_go","inside_reported_outside"])
        for t in range(17):
            w.writerow([t,*joints[t,-1],truth[t,1],est[t,1],truth[t,0],est[t,0],bool(missed[t])])
    run.add_artifact(out/"steps.csv")
    meta=dict(source_run=ref["source_run"],predictions_sha256=ref["prediction_archive_sha256"],
              robot="B3",episode=0,synthetic=True,source_frames=17,missed_frames=int(missed.sum()),
              crossing_step=crossing,source_truth_max_abs_error=error,
              crossing_true_clearance=float(truth[crossing,1]),crossing_borrowed_clearance=float(est[crossing,1]))
    (out/"measurements.json").write_text(json.dumps(meta,indent=2))
    run.add_artifact(out/"measurements.json")
    run.check("Reconstructed clearance and goal labels match saved episode",error<=2e-5)
    run.check("Hazard crossing while estimate is positive",bool(missed[crossing]))
    run.add_results(meta)
