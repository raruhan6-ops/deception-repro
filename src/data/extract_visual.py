"""Per-window visual cues with OpenFace 3.0 (manual §7.6).

Per sampled frame: RetinaFace face detection, then the OpenFace 3.0 multitask model ->
8-class emotion PROBABILITY distribution (softmax, kept as a distribution, not argmax),
8 AU outputs, gaze (yaw, pitch).

The openface-test 0.1.26 release does not document which AUs its 8 outputs are,
so they are stored as au_0..au_7 (see DEVIATIONS.md). Gaze units are also undocumented.

Weights (weights/, not committed): Alignment_RetinaFace.pth and MTL_backbone.pth from
huggingface.co/nutPace/openface_weights (linked by the official OpenFace-3.0 README), plus
weights/mobilenetV1X0.25_pretrain.tar, which RetinaFace loads from that hard-coded path.
"""
import cv2
import numpy as np
import pandas as pd
import torch
from openface.face_detection import FaceDetector
from openface.multitask_model import MultitaskPredictor
from openface.Pytorch_Retinaface.layers.functions.prior_box import PriorBox
from openface.Pytorch_Retinaface.utils.box_utils import decode
from openface.Pytorch_Retinaface.utils.nms.py_cpu_nms import py_cpu_nms
from tqdm import tqdm

from src.utils.io import ROOT, load_config, path, save_json

EMOTIONS = ["neutral", "happy", "sad", "surprise", "fear", "disgust", "anger", "contempt"]
N_AU = 8


class ArrayFaceDetector(FaceDetector):
    """FaceDetector.get_face reads from an image path; this does the same steps on a BGR array."""

    def get_face_array(self, img_raw: np.ndarray):
        img = np.float32(img_raw) - np.array([104, 117, 123], dtype=np.float32)
        img = torch.from_numpy(img.transpose(2, 0, 1)).unsqueeze(0).to(self.device)
        with torch.no_grad():
            loc, conf, _ = self.model(img)
        h, w, _ = img_raw.shape
        scale = torch.Tensor([w, h, w, h]).to(self.device)
        priors = PriorBox(self.cfg, image_size=(h, w)).forward().to(self.device)
        boxes = (decode(loc.data.squeeze(0), priors.data, self.cfg["variance"]) * scale).cpu().numpy()
        scores = conf.squeeze(0).data.cpu().numpy()[:, 1]
        keep = scores > self.confidence_threshold
        dets = np.hstack((boxes[keep], scores[keep, None])).astype(np.float32)
        if len(dets) == 0:
            return None, 0.0
        dets = dets[py_cpu_nms(dets, self.nms_threshold)]
        best = dets[0]
        if best[4] < self.vis_threshold:
            return None, float(best[4])
        x0, y0, x1, y1 = np.clip(best[:4].astype(int), 0, [w, h, w, h])
        face = img_raw[y0:y1, x0:x1]
        return (face if face.size else None), float(best[4])


def frame_cues(video: str, fps: float, detector, predictor) -> tuple[list[dict], float]:
    cap = cv2.VideoCapture(video)
    native = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, round(native / fps))
    frames = []
    for idx in range(0, n_frames, step):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, img = cap.read()
        if not ok:
            break
        t = idx / native
        face, conf = detector.get_face_array(img)
        if face is None:
            frames.append({"t": t, "face": False, "conf": conf})
            continue
        emo, gaze, au = predictor.predict(face)
        frames.append({
            "t": t, "face": True, "conf": conf,
            "emotion": torch.softmax(emo, 1)[0].cpu().numpy(),
            "au": au[0].cpu().numpy(),
            "gaze": gaze[0].cpu().numpy(),
        })
    cap.release()
    return frames, n_frames / native


def aggregate(frames: list[dict], t0: float, t1: float) -> dict:
    sel = [f for f in frames if t0 <= f["t"] < t1]
    faces = [f for f in sel if f["face"]]
    out = {"t0": round(t0, 2), "t1": round(t1, 2), "n_frames": len(sel),
           "face_frac": round(len(faces) / len(sel), 2) if sel else 0.0}
    if not faces:
        return out
    emo = np.stack([f["emotion"] for f in faces])
    au = np.stack([f["au"] for f in faces])
    gaze = np.stack([f["gaze"] for f in faces])
    out["emotion_probs"] = {e: round(float(p), 3) for e, p in zip(EMOTIONS, emo.mean(0))}
    out["au_mean"] = {f"au_{i}": round(float(v), 3) for i, v in enumerate(au.mean(0))}
    out["au_max"] = {f"au_{i}": round(float(v), 3) for i, v in enumerate(au.max(0))}
    out["gaze_mean"] = [round(float(v), 3) for v in gaze.mean(0)]
    out["gaze_std"] = [round(float(v), 3) for v in gaze.std(0)]
    return out


if __name__ == "__main__":
    cfg = load_config()
    fps, window_s = cfg["features"]["visual_fps"], cfg["features"]["window_s"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    detector = ArrayFaceDetector(str(ROOT / "weights/openface/Alignment_RetinaFace.pth"), device=device)
    predictor = MultitaskPredictor(str(ROOT / "weights/openface/MTL_backbone.pth"), device=device)
    df = pd.read_csv(path(cfg["paths"]["manifest"]))
    out_dir = path(cfg["paths"]["visual_dir"])
    rows = []
    for row in tqdm(df.itertuples(), total=len(df), desc="visual"):
        out = out_dir / f"{row.clip_id}.json"
        if out.exists():
            continue
        try:
            frames, dur = frame_cues(str(ROOT / row.video_path), fps, detector, predictor)
            edges = list(np.arange(0, dur, window_s)) + [dur]
            windows = [aggregate(frames, a, b) for a, b in zip(edges[:-1], edges[1:]) if b - a > 0.3]
            clip = aggregate(frames, 0.0, dur + 1e-6)
            save_json({"duration_s": round(dur, 2), "fps_sampled": fps, "window_s": window_s,
                       "clip": clip, "windows": windows}, out)
            rows.append((row.clip_id, clip["face_frac"], ""))
        except Exception as e:  # logged, never silently dropped (manual §7.8)
            rows.append((row.clip_id, None, repr(e)))
    log = pd.DataFrame(rows, columns=["clip_id", "face_frac", "error"])
    log.to_csv(path(cfg["paths"]["outputs"]) / "visual_extraction_log.csv", index=False)
    print(f"[visual] processed {len(log)} clips, errors: {(log.error != '').sum()}")
    if len(log):
        print(f"face_frac: mean {log.face_frac.mean():.2f}, clips < 0.5: {(log.face_frac < 0.5).sum()}")
