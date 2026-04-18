"""
╔══════════════════════════════════════════════════╗
║   AIR CANVAS PRO — Web Deploy Version           ║
║   Streamlit + streamlit-webrtc + MediaPipe      ║
║   Omkar Pawar Portfolio Project                 ║
╚══════════════════════════════════════════════════╝
Run locally : streamlit run streamlit_app.py
Deploy free : share.streamlit.io
"""

import cv2
import numpy as np
import streamlit as st
import av
import threading
import urllib.request
import os
import time
import math
from collections import deque, Counter

import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from streamlit_webrtc import webrtc_streamer, WebRtcMode, RTCConfiguration

# ─────────────────────────────────────────────────
#  PAGE CONFIG
# ─────────────────────────────────────────────────
st.set_page_config(
    page_title="Air Canvas Pro | Omkar Pawar",
    page_icon="✍️",
    layout="wide",
)

st.markdown("""
<style>
  .stApp { background-color: #0e1117; }
  h1,h2,h3 { color: #00d4ff !important; }
  .stButton>button {
    background: #1a1a2e; color: #00d4ff;
    border: 1px solid #00d4ff; border-radius: 8px;
  }
  .stButton>button:hover { background: #00d4ff; color: #000; }
  .info-box {
    background: #1a1a2e; border-left: 4px solid #00d4ff;
    padding: 12px; border-radius: 5px; color: #ccc;
    margin: 8px 0;
  }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────
#  MODEL DOWNLOAD
# ─────────────────────────────────────────────────
MODEL_PATH = "hand_landmarker.task"
MODEL_URL  = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)

@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        with st.spinner("Downloading hand model... (10MB, once only)"):
            urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    base_opts = mp_python.BaseOptions(model_asset_path=MODEL_PATH)
    opts = mp_vision.HandLandmarkerOptions(
        base_options=base_opts,
        running_mode=mp_vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.5,
    )
    return mp_vision.HandLandmarker.create_from_options(opts)

# ─────────────────────────────────────────────────
#  CONSTANTS
# ─────────────────────────────────────────────────
HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),(0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20),(5,9),(9,13),(13,17),
]
PALETTE = {
    "White":  (255,255,255), "Red":    (0,0,255),
    "Green":  (0,220,80),    "Blue":   (255,100,0),
    "Yellow": (0,230,255),   "Purple": (255,0,200),
    "Orange": (0,140,255),   "Cyan":   (255,220,0),
    "Pink":   (180,100,255), "Lime":   (50,255,50),
}
TOOLBAR_H = 70

# ─────────────────────────────────────────────────
#  SESSION STATE
# ─────────────────────────────────────────────────
def init_state(W=1280, H=720):
    defaults = {
        "canvas":       np.zeros((H, W, 3), np.uint8),
        "history":      [],
        "prev_pt":      None,
        "stroke_pts":   [],
        "drawing":      False,
        "color":        "White",
        "brush":        8,
        "tool":         "Draw",
        "dark":         True,
        "shape_mode":   False,
        "last_gesture": "---",
        "frame_ts":     0,
        "smoother_buf": deque(maxlen=7),
        "shape_snapped": 0,
        "strokes_count": 0,
        "lock":         False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

# ─────────────────────────────────────────────────
#  HELPERS
# ─────────────────────────────────────────────────
def finger_states(lms, handedness):
    f = []
    diff = lms[4].x - lms[3].x
    f.append(diff < -0.01 if handedness == "Right" else diff > 0.01)
    for tip, pip in [(8,6),(12,10),(16,14),(20,18)]:
        f.append(lms[tip].y < lms[pip].y - 0.02)
    return f

def smooth_pt(pt, buf):
    buf.append(pt)
    return int(sum(p[0] for p in buf)/len(buf)), int(sum(p[1] for p in buf)/len(buf))

def draw_skeleton(frame, lms, H, W, color):
    pts = [(int(lm.x*W), int(lm.y*H)) for lm in lms]
    for a,b in HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], color, 1, cv2.LINE_AA)
    for i,pt in enumerate(pts):
        r = 5 if i in [4,8,12,16,20] else 3
        cv2.circle(frame, pt, r, color, -1, cv2.LINE_AA)

def snap_shape(pts, color, canvas, brush):
    if len(pts) < 20:
        return False
    arr = np.array(pts, dtype=np.int32)
    x,y,bw,bh = cv2.boundingRect(arr)
    if bw*bh < 400: return False
    hull       = cv2.convexHull(arr)
    peri       = cv2.arcLength(hull, True)
    approx     = cv2.approxPolyDP(hull, 0.04*peri, True)
    area       = cv2.contourArea(hull)
    if area < 100: return False
    circ = 4*math.pi*area/(peri**2+1e-6)
    n    = len(approx)
    # Circle
    if circ > 0.72:
        cv2.circle(canvas,(x+bw//2,y+bh//2),(bw+bh)//4,color,brush,cv2.LINE_AA)
        return True
    # Rectangle
    if 4 <= n <= 6:
        cv2.rectangle(canvas,(x,y),(x+bw,y+bh),color,brush,cv2.LINE_AA)
        return True
    # Triangle
    if n == 3:
        p3 = np.array([approx[i][0] for i in range(3)])
        cv2.polylines(canvas,[p3],True,color,brush,cv2.LINE_AA)
        return True
    return False

def draw_toolbar(frame, W, color_name, brush, tool, dark):
    bg = (18,18,18) if dark else (230,230,225)
    cv2.rectangle(frame,(0,0),(W,TOOLBAR_H),bg,-1)
    cv2.line(frame,(0,TOOLBAR_H),(W,TOOLBAR_H),(0,212,255),1)
    # Colors
    cx = 10
    for name,bgr in PALETTE.items():
        cv2.rectangle(frame,(cx,8),(cx+32,50),bgr,-1)
        if name == color_name:
            cv2.rectangle(frame,(cx-2,6),(cx+34,52),(255,255,255),2)
        cx += 38
    # Brushes
    bx = cx+8
    for label,size in [("S",6),("M",10),("L",16),("XL",24)]:
        sel = (size==brush)
        cv2.rectangle(frame,(bx,8),(bx+40,50),(45,45,45) if sel else (22,22,22),-1)
        cv2.rectangle(frame,(bx,8),(bx+40,50),(0,212,255) if sel else (55,55,55),1)
        cv2.circle(frame,((bx+bx+40)//2,22),min(size//2+1,10),(200,200,200),-1)
        cv2.putText(frame,label,(bx+10,48),cv2.FONT_HERSHEY_SIMPLEX,0.32,(120,120,120),1)
        bx += 48
    # Tools
    tx = W - 430
    for t in ["Draw","Erase","Shape","Clear","Undo"]:
        sel = (t==tool)
        cv2.rectangle(frame,(tx,8),(tx+76,50),(45,45,45) if sel else (22,22,22),-1)
        cv2.rectangle(frame,(tx,8),(tx+76,50),(0,212,255) if sel else (55,55,55),1)
        tc = (0,212,255) if sel else (160,160,160)
        cv2.putText(frame,t,(tx+6,34),cv2.FONT_HERSHEY_SIMPLEX,0.42,tc,1)
        tx += 84
    cv2.putText(frame,"AIR CANVAS PRO | Omkar Pawar",(W//2-110,62),
                cv2.FONT_HERSHEY_SIMPLEX,0.4,(60,60,60),1)

def toolbar_hit(px, py, W):
    if py > TOOLBAR_H: return None
    cx = 10
    for name in PALETTE:
        if cx <= px <= cx+32 and 8 <= py <= 50: return ('color',name)
        cx += 38
    bx = cx+8
    for label,size in [("S",6),("M",10),("L",16),("XL",24)]:
        if bx <= px <= bx+40 and 8 <= py <= 50: return ('brush',size)
        bx += 48
    tx = W - 430
    for t in ["Draw","Erase","Shape","Clear","Undo"]:
        if tx <= px <= tx+76 and 8 <= py <= 50: return ('tool',t)
        tx += 84
    return None

# ─────────────────────────────────────────────────
#  VIDEO FRAME CALLBACK
# ─────────────────────────────────────────────────
_lock    = threading.Lock()
_landmarker = None

def get_landmarker():
    global _landmarker
    if _landmarker is None:
        _landmarker = load_model()
    return _landmarker

def video_frame_callback(frame):
    img = frame.to_ndarray(format="bgr24")
    img = cv2.flip(img, 1)
    H, W = img.shape[:2]

    with _lock:
        # Init canvas if size changed
        if ("canvas" not in st.session_state or
                st.session_state.canvas.shape[:2] != (H,W)):
            init_state(W, H)

        st.session_state.frame_ts += 30
        canvas  = st.session_state.canvas
        color   = PALETTE.get(st.session_state.color, (255,255,255))
        brush   = st.session_state.brush
        tool    = st.session_state.tool
        dark    = st.session_state.dark
        s_mode  = st.session_state.shape_mode
        locked  = st.session_state.lock

        # Detect
        rgb    = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        try:
            result = get_landmarker().detect_for_video(
                mp_img, st.session_state.frame_ts)
        except Exception:
            result = None

        # Background
        bg = (20,20,20) if dark else (240,240,235)
        out = np.full_like(img, bg)
        # Blend camera
        cv2.addWeighted(img, 0.35, out, 0.65, 0, out)

        # Blend canvas
        if canvas.shape[:2] == out.shape[:2]:
            mask = canvas.any(axis=2)
            out[mask] = cv2.addWeighted(out,0.1,canvas,0.9,0)[mask]

        gesture = st.session_state.last_gesture

        if result and result.hand_landmarks and not locked:
            for hi,(lms_raw,hand_info) in enumerate(
                    zip(result.hand_landmarks, result.handedness)):
                if hi >= 2: break
                handedness = hand_info[0].category_name
                fingers    = finger_states(lms_raw, handedness)
                fcount     = sum(fingers)
                thumb,index,middle,ring,pinky = fingers

                ix  = int(lms_raw[8].x * W)
                iy  = int(lms_raw[8].y * H)
                ix,iy = smooth_pt((ix,iy), st.session_state.smoother_buf)

                skel_col = color if hi==0 else (100,220,100)
                draw_skeleton(out, lms_raw, H, W, skel_col)

                # Gestures
                if fcount == 5:
                    gesture = "Toolbar"
                    hit = toolbar_hit(ix, iy, W)
                    if hit:
                        kind,val = hit
                        if kind=='color':
                            st.session_state.color = val
                        elif kind=='brush':
                            st.session_state.brush = val
                        elif kind=='tool':
                            if val=='Clear':
                                canvas[:] = 0
                            elif val=='Undo' and st.session_state.history:
                                canvas[:] = st.session_state.history[-1]
                                st.session_state.history.pop()
                            else:
                                st.session_state.tool = val
                    st.session_state.prev_pt = None

                elif index and middle and not ring and not pinky:
                    gesture = "Hover"
                    if st.session_state.drawing and s_mode and st.session_state.stroke_pts:
                        if snap_shape(st.session_state.stroke_pts, color, canvas, brush):
                            st.session_state.shape_snapped += 1
                    st.session_state.prev_pt   = None
                    st.session_state.drawing   = False
                    st.session_state.stroke_pts = []

                elif index and not middle and not ring and not pinky:
                    if tool == "Erase":
                        gesture = "Erasing"
                        cv2.circle(canvas,(ix,iy),brush*2,(0,0,0),-1)
                        st.session_state.prev_pt = None
                    else:
                        gesture = f"Drawing ({st.session_state.color})"
                        if iy > TOOLBAR_H:
                            pp = st.session_state.prev_pt
                            if pp is not None:
                                if not st.session_state.drawing:
                                    st.session_state.history.append(canvas.copy())
                                    if len(st.session_state.history) > 30:
                                        st.session_state.history.pop(0)
                                    st.session_state.drawing = True
                                cv2.line(canvas, pp,(ix,iy),color,brush,cv2.LINE_AA)
                                st.session_state.stroke_pts.append((ix,iy))
                            st.session_state.prev_pt = (ix,iy)
                        else:
                            st.session_state.prev_pt = None

                elif fcount == 0:
                    gesture = "Erasing"
                    cv2.circle(canvas,(ix,iy),brush+6,(0,0,0),-1)
                    st.session_state.prev_pt = None

                elif thumb and not index and not middle and not ring and not pinky:
                    gesture = "Undo"
                    if st.session_state.history:
                        canvas[:] = st.session_state.history[-1]
                        st.session_state.history.pop()
                    st.session_state.prev_pt = None

                elif pinky and not index and not middle and not ring:
                    gesture = "Save (use button)"
                    st.session_state.prev_pt = None

                elif index and middle and ring and not pinky:
                    gesture = "Clear"
                    canvas[:] = 0
                    st.session_state.prev_pt = None

                else:
                    gesture = f"{fcount} fingers"
                    st.session_state.prev_pt = None

                # Cursor
                if index and not middle:
                    cv2.circle(out,(ix,iy),brush,color,2,cv2.LINE_AA)
                    cv2.circle(out,(ix,iy),3,color,-1,cv2.LINE_AA)

        st.session_state.last_gesture = gesture

        # Toolbar overlay
        draw_toolbar(out, W, st.session_state.color,
                     st.session_state.brush, st.session_state.tool,
                     st.session_state.dark)

        # HUD
        by = H-36
        cv2.rectangle(out,(0,by),(W,H),(12,12,12),-1)
        col = PALETTE.get(st.session_state.color,(255,255,255))
        cv2.circle(out,(16,by+17),7,col,-1)
        cv2.putText(out,f"{st.session_state.color} · {st.session_state.brush}px · {gesture}",
                    (30,by+22),cv2.FONT_HERSHEY_SIMPLEX,0.45,(160,160,160),1)
        cv2.putText(out,"5-fingers=toolbar  |  Index=draw  |  Peace=hover  |  Fist=erase  |  Thumb=undo",
                    (W//2-280,by+22),cv2.FONT_HERSHEY_SIMPLEX,0.35,(60,60,60),1)

        if st.session_state.shape_mode:
            cv2.putText(out,"SHAPE SNAP ON",(10,TOOLBAR_H+22),
                        cv2.FONT_HERSHEY_SIMPLEX,0.5,(0,255,200),1)
        if locked:
            cv2.putText(out,"LOCKED",(W//2-40,H//2),
                        cv2.FONT_HERSHEY_SIMPLEX,1.2,(0,0,255),2)

    return av.VideoFrame.from_ndarray(out, format="bgr24")


# ─────────────────────────────────────────────────
#  STREAMLIT UI
# ─────────────────────────────────────────────────
st.title("✍️ Air Canvas Pro")
st.markdown("""
<div class='info-box'>
<b>Draw in the air using your finger!</b> Uses MediaPipe hand tracking + OpenCV.<br>
Built by <b>Omkar Pawar</b> | Python · OpenCV · MediaPipe · Streamlit
</div>
""", unsafe_allow_html=True)

init_state()

col1, col2 = st.columns([3,1])

with col2:
    st.markdown("### 🎨 Controls")
    color_choice = st.selectbox("Color", list(PALETTE.keys()),
                                index=list(PALETTE.keys()).index(
                                    st.session_state.get("color","White")))
    st.session_state.color = color_choice

    brush_choice = st.select_slider("Brush size", [3,6,8,10,16,24],
                                     value=st.session_state.get("brush",8))
    st.session_state.brush = brush_choice

    tool_choice = st.radio("Tool", ["Draw","Erase","Shape"],
                            index=["Draw","Erase","Shape"].index(
                                st.session_state.get("tool","Draw")))
    st.session_state.tool = tool_choice

    st.markdown("---")
    c1,c2 = st.columns(2)
    with c1:
        if st.button("🧹 Clear"):
            if "canvas" in st.session_state:
                st.session_state.canvas[:] = 0
    with c2:
        if st.button("↩ Undo"):
            if st.session_state.get("history"):
                st.session_state.canvas[:] = st.session_state.history[-1]
                st.session_state.history.pop()

    dark = st.toggle("Dark mode", value=True)
    st.session_state.dark = dark

    shape_on = st.toggle("Shape snap", value=st.session_state.get("shape_mode",False))
    st.session_state.shape_mode = shape_on

    lock = st.toggle("Lock (no draw)", value=st.session_state.get("lock",False))
    st.session_state.lock = lock

    if st.button("💾 Save PNG"):
        if "canvas" in st.session_state:
            fname = f"air_canvas_{int(time.time())}.png"
            cv2.imwrite(fname, st.session_state.canvas)
            st.success(f"Saved: {fname}")

    st.markdown("---")
    st.markdown("### 📊 Stats")
    st.markdown(f"**Gesture:** `{st.session_state.get('last_gesture','---')}`")
    st.markdown(f"**Shapes snapped:** `{st.session_state.get('shape_snapped',0)}`")
    st.markdown(f"**Undo history:** `{len(st.session_state.get('history',[]))}`")

with col1:
    st.markdown("### 📷 Camera")
    RTC_CONFIG = RTCConfiguration({
        "iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]
    })
    webrtc_streamer(
        key="air-canvas-pro",
        mode=WebRtcMode.SENDRECV,
        rtc_configuration=RTC_CONFIG,
        video_frame_callback=video_frame_callback,
        media_stream_constraints={"video": {"width": 1280, "height": 720}, "audio": False},
        async_processing=True,
    )

st.markdown("---")
with st.expander("📖 How to use"):
    st.markdown("""
    | Gesture | Action |
    |---|---|
    | ☝️ Index finger only | Draw / Write |
    | ✌️ Index + Middle | Hover (lift pen) |
    | ✊ Fist | Erase |
    | 🖐 All 5 fingers | Use toolbar |
    | 👍 Thumb only | Undo |
    | 3 fingers up | Clear all |

    **Shape Snap:** Toggle ON → draw rough shape → lift pen (peace gesture) → auto-converts to perfect circle/rectangle/triangle!
    """)
