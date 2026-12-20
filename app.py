"""Streamlit client — all model prediction is performed by the FastAPI service."""
import base64
import csv
import hashlib
import io
import os
import tempfile
import zipfile
from pathlib import Path
import json
import requests
import streamlit as st
from PIL import Image, ImageOps

API = os.getenv("MASK_API_URL", "http://localhost:8000").rstrip("/")
ROOT = Path(__file__).resolve().parent
LABELS = {"with_mask": "With mask", "without_mask": "Without mask", "mask_weared_incorrect": "Incorrect mask"}
st.set_page_config(page_title="MaskVision | AI Detection", page_icon="🎯", layout="wide")

def api_predict(raw, confidence, name="image.jpg"):
    try:
        r = requests.post(f"{API}/predict", files={"file": (name, raw, "application/octet-stream")},
                          data={"confidence": str(confidence), "include_image": "true"}, timeout=(5,90))
        if not r.ok:
            try: detail=r.json().get("detail",r.reason)
            except ValueError: detail=r.reason
            raise RuntimeError(f"API {r.status_code}: {detail}")
        return r.json()
    except requests.RequestException as exc:
        raise RuntimeError("Cannot reach FastAPI. Start the API server and check MASK_API_URL.") from exc

def get_image(result):
    return base64.b64decode(result["annotated_image_base64"])

def render_prediction(raw, result, kind):
    cols=st.columns(2)
    with cols[0]:
        st.subheader("Original")
        with Image.open(io.BytesIO(raw)) as im:
            st.image(ImageOps.exif_transpose(im),use_container_width=True)
    with cols[1]:
        st.subheader("Detection")
        st.image(get_image(result),use_container_width=True)
    cards=st.columns(4)
    cards[0].metric("Detections", result["total_detections"])
    for col,(key,name) in zip(cards[1:],LABELS.items()):
        col.metric(name,result["counts"].get(key,0))
    st.caption(f"Server model inference: {result['inference_ms']:.1f} ms · threshold {result['confidence_threshold']:.0%}")
    st.dataframe(result["detections"],use_container_width=True,hide_index=True)
    c1,c2=st.columns(2)
    c1.download_button("Download annotated image",get_image(result),"prediction.jpg","image/jpeg",key=f"download_image_{kind}")
    c2.download_button("Download prediction JSON",json.dumps({k:v for k,v in result.items() if k!="annotated_image_base64"},indent=2),"prediction.json","application/json",key=f"download_json_{kind}")

def process_video(raw, confidence, interval, extension):
    import cv2
    frames=[]
    # Sample at most 30 frames; preview analysis, not tracking or continuous real-time video.
    with tempfile.TemporaryDirectory() as tmp:
        path=str(Path(tmp)/("input"+extension))
        Path(path).write_bytes(raw)
        cap=cv2.VideoCapture(path)
        try:
            fps=cap.get(cv2.CAP_PROP_FPS)
            if not cap.isOpened() or not 0.1 <= fps <= 240:
                raise RuntimeError("Unable to decode video or invalid frame rate.")
            total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            step=max(1,round(fps*interval))
            progress=st.progress(0,text="Analyzing sampled frames…")
            for idx in range(30):
                frame_index=idx*step
                if total>0 and frame_index>=total: break
                cap.set(cv2.CAP_PROP_POS_FRAMES,frame_index)
                ok,frame=cap.read()
                if not ok: break
                h,w=frame.shape[:2]
                if max(w,h)>1280:
                    scale=1280/max(w,h)
                    frame=cv2.resize(frame,(max(1,round(w*scale)),max(1,round(h*scale))))
                ok,encoded=cv2.imencode(".jpg",frame)
                if not ok: continue
                result=api_predict(encoded.tobytes(),confidence)
                frames.append((frame_index/fps,result))
                progress.progress((idx+1)/30)
            progress.empty()
        finally:
            cap.release()
    if not frames: raise RuntimeError("No readable frames found.")
    return frames

st.title("MaskVision")
st.caption("Face mask detection · YOLO11n · Arif Miah")
with st.sidebar:
    st.header("Settings")
    confidence=st.slider("Confidence threshold",0.05,0.95,0.25,0.05)
    st.caption("Higher threshold filters weaker detections.")
    st.divider()
    try:
        healthy=requests.get(f"{API}/health",timeout=3).ok
    except requests.RequestException:
        healthy=False
    (st.success if healthy else st.error)("API connected" if healthy else "API offline")
    st.code(API)
    st.caption("Portfolio demonstration — not certified for health or safety enforcement.")
tabs=st.tabs(["Image detection","Camera photo","Video analysis","Model performance"])
for tab,kind in zip(tabs[:2],["image","camera"]):
    with tab:
        upload=st.file_uploader("Choose JPEG, PNG or WebP",type=["jpg","jpeg","png","webp"],key="image_upload") if kind=="image" else st.camera_input("Capture a photo",key="camera_capture")
        if upload is not None:
            raw=upload.getvalue()
            key=hashlib.sha256(raw).hexdigest()+str(confidence)
            if st.button("Run detection",key=f"run_{kind}",type="primary"):
                with st.spinner("Running model inference…"):
                    try:
                        if len(raw)>8*1024*1024: raise RuntimeError("Maximum image size is 8 MB.")
                        st.session_state[f"pred_{kind}"]=(key,api_predict(raw,confidence,upload.name))
                    except RuntimeError as exc: st.error(str(exc))
            stored=st.session_state.get(f"pred_{kind}")
            if stored and stored[0]==key: render_prediction(raw,stored[1],kind)
        else:
            st.info("Upload an image to detect face masks." if kind=="image" else "Allow camera access and take a photo. This is not a live webcam stream.")
with tabs[2]:
    st.subheader("Sample frames from a video")
    st.caption("Analyzes up to 30 frames; counts are per-frame detections, not unique people or real-time tracking.")
    video=st.file_uploader("Upload MP4, MOV or AVI (max 30 MB)",type=["mp4","mov","avi"])
    interval=st.slider("Seconds between analyzed frames",0.5,3.0,1.0,0.5)
    if video:
        key=hashlib.sha256(video.getvalue()).hexdigest()+str((confidence,interval))
        if st.button("Analyze video",type="primary"):
            try:
                if video.size>30*1024*1024: raise RuntimeError("Video exceeds 30 MB.")
                st.session_state["video_result"]=(key,process_video(video.getvalue(),confidence,interval,Path(video.name).suffix.lower()))
            except RuntimeError as exc: st.error(str(exc))
        stored=st.session_state.get("video_result")
        if stored and stored[0]==key:
            frames=stored[1]
            st.metric("Frames analyzed",len(frames))
            frame_no=st.slider("Preview frame",0,len(frames)-1,0) if len(frames)>1 else 0
            t,result=frames[frame_no]
            st.image(get_image(result),caption=f"{t:.1f} seconds",use_container_width=True)
            table=[{"timestamp_seconds":round(t,2),**r["counts"]} for t,r in frames]
            st.dataframe(table,use_container_width=True,hide_index=True)
            out=io.BytesIO()
            with zipfile.ZipFile(out,"w",zipfile.ZIP_DEFLATED) as z:
                csv_out=io.StringIO()
                writer=csv.DictWriter(csv_out,fieldnames=list(table[0]))
                writer.writeheader();writer.writerows(table)
                z.writestr("frame_counts.csv",csv_out.getvalue())
                for i,(t,r) in enumerate(frames): z.writestr(f"frame_{i:03d}.jpg",get_image(r))
            st.download_button("Download annotated frames + CSV",out.getvalue(),"video_analysis.zip","application/zip")
with tabs[3]:
    st.subheader("Held-out test evaluation")
    m=json.loads((ROOT/"results/test_metrics.json").read_text())
    for col,(k,label) in zip(st.columns(4),[("map50","mAP@50"),("map50_95","mAP@50–95"),("precision","Precision"),("recall","Recall")]):
        col.metric(label, f"{m[k]:.2%}")
    st.caption(f"Original Colab evaluation · {m['test_images']} held-out images · not a live CPU benchmark")
    st.image(str(ROOT/"results/test_predictions.png"),caption="Ground truth vs predictions",use_container_width=True)
    st.dataframe(list(csv.DictReader((ROOT/"results/per_class_ap.csv").open())),use_container_width=True)
