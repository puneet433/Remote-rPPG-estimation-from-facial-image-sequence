import cv2
import numpy as np
import torch
from collections import deque
from models_hybrid import RPPGNet

try:
    from scipy.signal import butter, filtfilt
    SCIPY = True
except:
    SCIPY = False


MODEL_PATH = r"C:\MyProject\models\rppgnet_best.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = RPPGNet(spatial_feat=64, shortterm_dim=128, lstm_hidden=128, seq_len=60).to(DEVICE)
ck = torch.load(MODEL_PATH, map_location=DEVICE)
model.load_state_dict(ck["model_state"] if "model_state" in ck else ck)
model.eval()

import mediapipe as mp
mp_face = mp.solutions.face_detection.FaceDetection(
    model_selection=0, min_detection_confidence=0.5
)

FPS = 30.0
SEQ_LEN = 60
GREEN_WINDOW_SEC = 30

buffer = deque(maxlen=SEQ_LEN)
green_buf = deque(maxlen=int(FPS * GREEN_WINDOW_SEC))
waveform_buf = deque(maxlen=900)   
hr_history = deque(maxlen=5)
br_history = deque(maxlen=5)

def get_roi(frame):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    out = mp_face.process(rgb)
    if not out.detections:
        return None, None
    
    d = out.detections[0]
    box = d.location_data.relative_bounding_box
    h, w, _ = frame.shape

    x1 = int(box.xmin * w)
    y1 = int(box.ymin * h)
    x2 = int((box.xmin + box.width) * w)
    y2 = int((box.ymin + box.height) * h)

    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w - 1, x2), min(h - 1, y2)

    if x2 <= x1 or y2 <= y1:
        return None, None

    return frame[y1:y2, x1:x2], (x1, y1, x2, y2)


def bandpass(x, fs, low=0.12, high=0.33):
    if SCIPY:
        b, a = butter(3, [low/(fs/2), high/(fs/2)], btype="band")
        return filtfilt(b, a, x)
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1/fs)
    mask = (f >= low) & (f <= high)
    Z = np.zeros_like(X)
    Z[mask] = X[mask]
    return np.fft.irfft(Z, len(x))


def estimate_br(signal, fs=30.0):
    if len(signal) < fs * 10:  
        return 0.0

    x = np.array(signal)
    x = x - np.mean(x)
    x = x - np.linspace(x[0], x[-1], len(x))

    xf = bandpass(x, fs)

    S = np.abs(np.fft.rfft(xf))
    freqs = np.fft.rfftfreq(len(xf), 1/fs)

    mask = (freqs >= 0.12) & (freqs <= 0.33)
    if not np.any(mask):
        return 0

    peak = freqs[mask][np.argmax(S[mask])]
    br = peak * 60.0
    return br if 6 < br < 30 else 0.0

def compute_sqi(signal, fs=30.0):
    N = len(signal)
    if N < fs * 5:  
        return 0.0

    x = np.array(signal)
    x = x - np.mean(x)

    xf = bandpass(x, fs, low=0.7, high=3.0)  

    S = np.abs(np.fft.rfft(xf))
    freqs = np.fft.rfftfreq(len(xf), 1/fs)

    mask = (freqs >= 0.7) & (freqs <= 3.0)
    if not np.any(mask):
        return 0.0
    
    signal_power = np.sum(S[mask]**2)
    noise_power = np.sum(S**2) - signal_power
    snr = signal_power / (noise_power + 1e-6)
    snr_norm = np.tanh(snr / 10.0)

    peak = np.max(S[mask])
    mean_noise = np.mean(S[~mask])
    dominance = np.tanh((peak / (mean_noise + 1e-6)) / 20.0)

    stability = np.tanh(1.0 / (np.var(x) + 1e-6))

    sqi = 0.5 * snr_norm + 0.3 * dominance + 0.2 * stability
    return float(np.clip(sqi, 0, 1))


def draw_waveform(frame, signal, x=20, y=150, w=400, h=120):
    if len(signal) < 20:
        return frame

    s = np.array(signal)
    s = (s - np.min(s)) / (np.max(s) - np.min(s) + 1e-6)
    s = s[-w:]

    for i in range(1, len(s)):
        x1 = x + i - 1
        y1 = y + int(h * (1 - s[i - 1]))
        x2 = x + i
        y2 = y + int(h * (1 - s[i]))
        cv2.line(frame, (x1, y1), (x2, y2), (0, 255, 255), 1)

    cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 255, 0), 1)
    cv2.putText(frame, "Waveform", (x, y - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,0), 2)

    return frame

cap = cv2.VideoCapture(0)
print("[INFO] Webcam started @ 30 FPS")

while True:
    ok, frame = cap.read()
    if not ok:
        break

    roi, bbox = get_roi(frame)
    if roi is None:
        cv2.putText(frame, "No Face", (20,40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255),2)

        cv2.imshow("rPPG Infer", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'): break
        continue

    roi = cv2.resize(roi, (128,128))

    # FOREHEAD region
    fh = roi[:40, 40:90]
    g = float(np.mean(fh[:,:,1]))
    green_buf.append(g)
    waveform_buf.append(g)

    arr = roi.astype(np.float32) / 255.0
    arr = np.transpose(arr, (2,0,1))
    buffer.append(arr)

    if len(buffer) == SEQ_LEN:
        X = torch.from_numpy(
            np.expand_dims(np.stack(buffer),0)
        ).float().to(DEVICE)

        with torch.no_grad():
            hr = float(model(X).cpu().numpy().squeeze())

        hr_history.append(hr)
        hr_s = np.mean(hr_history)

        cv2.putText(frame, f"HR: {hr_s:.1f} bpm", (20,40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,255,0),2)

        br = estimate_br(green_buf, fs=FPS)

        if br > 0:
            br_history.append(br)
            br_s = np.mean(br_history)
            cv2.putText(frame, f"BR: {br_s:.1f} bpm", (20,80),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255,200,0),2)
        else:
            cv2.putText(frame, "BR: -- warming...", (20,80),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,255),2)

        sqi = compute_sqi(green_buf, fs=FPS)
        color = (0,255,0) if sqi > 0.75 else ((0,255,255) if sqi > 0.45 else (0,0,255))

        cv2.putText(frame, f"SQI: {sqi:.2f}", (20,120),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

    else:
        cv2.putText(frame, f"Buffer {len(buffer)}/60", (20,40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,0),2)

    frame = draw_waveform(frame, waveform_buf)

    if bbox:
        x1,y1,x2,y2 = bbox
        cv2.rectangle(frame,(x1,y1),(x2,y2),(0,255,0),2)

    cv2.imshow("rPPG Infer", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
