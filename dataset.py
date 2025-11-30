import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
import mediapipe as mp

mp_face = mp.solutions.face_detection.FaceDetection(model_selection=0, min_detection_confidence=0.4)

def read_hr_from_xmp(path):
    hr_values = []
    with open(path, "r") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            parts = s.split(",")
            if len(parts) >= 2:
                try:
                    hr_values.append(float(parts[1]))
                except:
                    pass
    if len(hr_values) == 0:
        return None
    return float(np.mean(hr_values))

def detect_face_roi(frame):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    res = mp_face.process(rgb)
    if not res.detections:
        return None
    det = res.detections[0]
    box = det.location_data.relative_bounding_box
    h, w, _ = frame.shape
    x1 = int(box.xmin * w); y1 = int(box.ymin * h)
    x2 = int((box.xmin + box.width) * w); y2 = int((box.ymin + box.height) * h)
    x1 = max(0, x1); y1 = max(0, y1); x2 = min(w-1, x2); y2 = min(h-1, y2)
    if x2 <= x1 or y2 <= y1:
        return None
    return frame[y1:y2, x1:x2]

class RPPGDataset(Dataset):

    def __init__(self, root, seq_len=60, frame_resize=(128,128), frames_step=1, transform=None, max_frames_per_subject=None):
        self.root = root
        self.seq_len = seq_len
        self.frame_resize = frame_resize
        self.transform = transform
        self.frames_step = frames_step
        self.samples = []  
        self._prepare_samples(max_frames_per_subject)

    def _prepare_samples(self, max_frames_per_subject):
        for sub in sorted(os.listdir(self.root)):
            folder = os.path.join(self.root, sub)
            if not os.path.isdir(folder):
                continue
            avi_file = None
            gt_file = None
            for f in os.listdir(folder):
                if f.lower().endswith(".avi") or f.lower().endswith(".mp4"):
                    avi_file = os.path.join(folder, f)
                if "gtdump" in f.lower() or f.lower().endswith(".xmp") or f.lower().endswith(".txt"):
                    gt_file = os.path.join(folder, f)
            if not avi_file or not gt_file:
                print(f"[DATA] skipping {sub}, missing video or gt")
                continue
            hr = read_hr_from_xmp(gt_file)
            if hr is None:
                print(f"[DATA] skipping {sub}, no HR in GT")
                continue

            cap = cv2.VideoCapture(avi_file)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()
            if total_frames < self.seq_len:
                print(f"[DATA] skipping {sub}, short video frames {total_frames}")
                continue

            max_start = total_frames - self.seq_len
            starts = list(range(0, max_start+1, self.seq_len))  
            if max_frames_per_subject is not None:
                starts = starts[:max_frames_per_subject]
            for s in starts:
                self.samples.append((avi_file, s, hr))
        print(f"[DATA] prepared {len(self.samples)} samples from {self.root}")

    def __len__(self):
        return len(self.samples)

    def _read_window(self, video_path, start_frame):
        cap = cv2.VideoCapture(video_path)
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        frames = []
        count = 0
        while len(frames) < self.seq_len:
            ret, frame = cap.read()
            if not ret:
                break
            if self.frames_step > 1 and (count % self.frames_step) != 0:
                count += 1
                continue
            count += 1
            roi = detect_face_roi(frame)
            if roi is None:
                h,w,_ = frame.shape
                cw = int(w*0.5); ch = int(h*0.5)
                cx = w//2; cy = h//2
                x1 = max(0, cx-cw//2); y1 = max(0, cy-ch//2)
                x2 = min(w-1, x1+cw); y2 = min(h-1, y1+ch)
                roi = frame[y1:y2, x1:x2]
            roi = cv2.resize(roi, self.frame_resize)
            frames.append(roi)
        cap.release()
        if len(frames) < self.seq_len:
            return None
        arr = np.stack(frames, axis=0)  
        return arr

    def __getitem__(self, idx):
        video_path, start, hr = self.samples[idx]
        win = self._read_window(video_path, start)
        if win is None:
            return None
        win = win.astype(np.float32) / 255.0
        # reorder to (T, C, H, W)
        win = np.transpose(win, (0,3,1,2))
        if self.transform is not None:
            win = self.transform(win)
        # label as float
        return torch.from_numpy(win), torch.tensor(hr, dtype=torch.float32)
