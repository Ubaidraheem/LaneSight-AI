import hashlib
import json
import tempfile
from pathlib import Path
import cv2
import streamlit as st
from autotune import auto_settings
from model import get_model
from detector import LaneDetector
from pipeline import process_video

st.set_page_config(page_title="LaneSight AI · Video Lane Detection", page_icon="🛣️", layout="wide")
try:
    get_model()
except Exception as exc:
    st.error(f"Could not initialize the YOLOP lane detector: {exc}")
    st.stop()
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Figtree:wght@400;500;600;700&display=swap');
html,body,.stApp,.stApp p,.stApp label,h1,h2,h3{font-family:'Figtree',sans-serif}
.stApp{background:
 radial-gradient(ellipse 55% 700px at -12% 180px,transparent 62%,rgba(255,90,31,.85) 66%,rgba(120,30,5,.35) 70%,transparent 79%),
 radial-gradient(ellipse 45% 620px at 108% 300px,transparent 61%,rgba(45,120,130,.6) 67%,transparent 78%),
 #050505;background-repeat:no-repeat}
[data-testid="stSidebar"]{background:#0d0d0d;border-right:1px solid #262626}
[data-testid="stHeader"]{background:transparent}
.nav{display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap}
.logo{font-weight:700;font-size:22px;color:#fff}.links{display:flex;gap:34px}
.stApp .nav a{color:#ddd;text-decoration:none}.stApp .nav .links a:hover{color:#ff5a1f}
.stApp a.cta{display:inline-block;background:#ff5a1f;color:#fff;border-radius:8px;padding:9px 22px;font-weight:600;text-decoration:none}
.hero{text-align:center;padding:64px 0 40px}
.hero h1{font-size:clamp(36px,5.4vw,66px);font-weight:600;line-height:1.12;color:#fff;letter-spacing:-.02em}
.hero h1 .hl,.title .hl{color:#ff5a1f}.hero p{color:#aaa;max-width:54ch;margin:14px auto 24px}
.stats{display:grid;grid-template-columns:repeat(3,1fr);text-align:center;margin-bottom:56px}
.stats div{border-left:1px solid #262626;color:#ff5a1f}.stats div:first-child{border:0}
.stats b{display:block;font-size:34px;font-weight:600;color:#fff}
.title{font-size:36px;font-weight:600;color:#fff;line-height:1.2;margin-bottom:18px}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:12px;margin-bottom:56px}
.card{background:linear-gradient(150deg,#1b1b1b 45%,#3a170b);border:1px solid #2c2c2c;border-radius:12px;padding:18px;color:#999;font-size:14px}
.card b{display:block;color:#fff;font-size:17px;margin-top:28px}
.stButton button,.stDownloadButton button{background:#ff5a1f;color:#fff;border:0;border-radius:8px;font-weight:600;padding:.6rem 1.8rem}
[data-testid="stFileUploaderDropzone"]{background:#121212;border:1px solid #ff5a1f;border-radius:12px}
img,video{border-radius:12px;border:1px solid #2c2c2c}
@media(max-width:700px){.links{display:none}}
</style>
<div class="nav"><div class="logo">LaneSight<span style="color:#ff5a1f"> AI</span></div>
<div class="links"><a href="#home">Home</a><a href="#features">How it works</a><a href="#try">Try it</a></div>
<a class="cta" href="#try">Upload video</a></div>
<div class="hero" id="home"><h1>Detect <span class="hl">Lanes</span>.<br>Follow Every Curve.</h1>
<p>Turn driving footage into a clear view of the road. YOLOP finds lane markings; geometry and tracking follow their path.</p>
<a class="cta" href="#try">Get started</a></div>
<div class="stats"><div>Pretrained model<b>YOLOP</b></div><div>Inference engine<b>ONNX</b></div><div>Lane boundaries<b>2</b></div></div>
<div class="title" id="features">Neural perception.<br><span class="hl">Steady</span> lane tracking.</div>
<div class="cards">
<div class="card">A pretrained network predicts lane paint, drivable road and vehicle regions.<b>Scene perception</b></div>
<div class="card">Road and vehicle masks help reject misleading paint-like features.<b>Geometry checks</b></div>
<div class="card">Linked marking segments become a fitted boundary on each side.<b>Curve fitting</b></div>
<div class="card">Confidence gates and short temporal holds reduce flicker across frames.<b>Temporal tracking</b></div></div>
<div class="title" id="try">Try it on your <span class="hl">video</span>.</div>""", unsafe_allow_html=True)

with st.sidebar:
    st.header("Detection settings")
    auto = st.toggle("Auto-adjust to each video", True)
    panel = st.container()

sample = Path(__file__).parent / "samples" / "driving.mp4"
choice = st.radio("Video source", ["Included driving demo", "Upload your own"], horizontal=True)
upload = None
src = None
if choice == "Upload your own":
    upload = st.file_uploader("Upload a driving video", type=["mp4", "mov", "avi", "mkv"])
    if upload:
        if "workspace" not in st.session_state:
            st.session_state.workspace = tempfile.TemporaryDirectory(prefix="lanesight-")
        src = Path(st.session_state.workspace.name) / f"input{Path(upload.name).suffix.lower()}"
        video_id = upload.file_id
        if st.session_state.get("video") != video_id:
            src.write_bytes(upload.getbuffer())
else:
    if sample.exists():
        src = sample
        video_id = f"sample-{sample.stat().st_mtime_ns}"
    else:
        st.info("Add samples/driving.mp4 or choose Upload your own.")
if src is not None:
    if st.session_state.get("video") != video_id:
        try:
            with st.spinner("Reading the road · auto-adjusting to this video"):
                st.session_state.tuned = auto_settings(str(src))
        except (FileNotFoundError, RuntimeError) as exc:
            st.error(str(exc))
            st.stop()
        st.session_state.video = video_id
        st.session_state.pop("result", None)
        tuned = st.session_state.tuned
        if tuned:
            st.session_state.update(top=tuned["top"], bottom=tuned["bottom"],
                                    center=tuned["center"], thr=tuned["thr"])
tuned = st.session_state.get("tuned")
if auto and tuned:
    st.session_state.update(top=tuned["top"], bottom=tuned["bottom"],
                            center=tuned["center"], thr=tuned["thr"])
for key, value in dict(top=0.64, bottom=0.93, center=0.5, thr=22).items():
    st.session_state.setdefault(key, value)

with panel:
    top = st.slider("Road starts at", 0.40, 0.90, step=0.01, key="top", disabled=auto)
    bottom = st.slider("Road ends at (hide bonnet)", 0.70, 1.00, step=0.01, key="bottom", disabled=auto)
    center = st.slider("Camera centre", 0.30, 0.70, step=0.01, key="center", disabled=auto)
    thr = st.slider("Lane confidence threshold", 8, 60, key="thr", disabled=auto,
                    help="Model mask cutoff: slider value / 44, clipped to 0.20–0.80.")
    smooth = st.slider("Smoothing", 0.0, 0.92, 0.70, 0.02)
    fill = st.toggle("Fill the lane green", True)
    debug = st.toggle("Show segmentation mask", False)
    st.caption("YOLOP · CPU inference by default. Research demo; not a driving aid.")

if src is None:
    st.stop()
if auto and tuned and tuned["quality"] < 0.4:
    st.warning("Lanes are hard to read in this video. Turn off auto-adjust and fine-tune, "
               "or use a clearer original clip.")

def settings():
    return LaneDetector(top, bottom, center, thr, smooth, fill)

if top >= bottom:
    st.error("Road start must be above road end. Adjust the road region in the sidebar.")
    st.stop()
cap = cv2.VideoCapture(str(src))
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
fps = cap.get(cv2.CAP_PROP_FPS) or 25
at = st.slider("Preview frame", 0, max(total - 1, 1), min(int(fps * 2), max(total - 1, 1)))
cap.set(cv2.CAP_PROP_POS_FRAMES, at)
ok, frame = cap.read()
cap.release()
if not ok:
    st.error("This video could not be read. Try an MP4 file.")
    st.stop()
st.caption(f"{Path(src).name} · {frame.shape[1]} × {frame.shape[0]} · {fps:g} FPS · {total / fps:.1f} s")
before, after = st.columns(2)
before.markdown("**Original frame**")
before.image(frame, channels="BGR", width="stretch")
after.markdown("**Lane detection**" if not debug else "**Segmentation diagnostic**")
after.image(settings().process(frame, debug), channels="BGR", width="stretch")
st.caption("Orange: tracked boundaries · Green: validated lane region · Cyan: segmentation mask. "
           "A single-frame preview starts a fresh tracker; full-video export uses temporal history.")
config = dict(top=top, bottom=bottom, center=center, thr=thr, smooth=smooth, fill=fill)
result_key = hashlib.sha256(json.dumps([video_id, config, debug], sort_keys=True).encode()).hexdigest()

if st.button("Detect lanes in full video"):
    bar = st.progress(0.0, "Processing every frame")
    try:
        with tempfile.TemporaryDirectory(prefix="lanesight-export-") as workdir:
            dst = Path(workdir) / "output.mp4"
            report = process_video(src, dst, config, debug=debug,
                                   progress=lambda n, t: bar.progress(min(n / max(t, 1), 1.0),
                                                                      f"Processing frame {n} / {t}"))
            st.session_state.result = (result_key, dst.read_bytes(), report)
    except (ValueError, RuntimeError, OSError) as exc:
        st.error(f"Video processing failed: {exc}")
    finally:
        bar.empty()
result = st.session_state.get("result")
if result and result[0] == result_key:
    _, data, report = result
    st.subheader("Your road, traced.")
    a, b, c = st.columns(3)
    a.metric("Frames processed", f"{report['frames_processed']:,}")
    b.metric("Both boundaries visible", f"{report['both_boundaries_visible_fraction']:.1%}")
    c.metric("Processing speed", f"{report['processing_fps']:.1f} FPS")
    st.caption("Coverage includes short tracked holds. It is not detection accuracy. "
               "Export is a silent H.264 MP4, up to 960 pixels wide.")
    st.video(data)
    st.download_button("Download result", data, "lane_detected.mp4", "video/mp4")
    st.download_button("Download run report", json.dumps(report, indent=2),
                       "lane_report.json", "application/json")

recorded_video = Path(__file__).parent / "samples" / "lane_detected.mp4"
recorded_report = Path(__file__).parent / "reports" / "original_video.json"
if choice == "Included driving demo" and recorded_video.exists() and recorded_report.exists():
    with st.expander("See the recorded full-video result"):
        st.markdown("### Recorded run · supplied mountain-road video")
        recorded = json.loads(recorded_report.read_text(encoding="utf-8"))
        a, b, c = st.columns(3)
        a.metric("Frames processed", f"{recorded['frames_processed']:,}")
        b.metric("Both boundaries visible", f"{recorded['both_boundaries_visible_fraction']:.1%}")
        c.metric("Measured processing speed", f"{recorded['processing_fps']:.1f} FPS")
        st.caption("Saved output from the original supplied clip; the bundled input is a smaller transcode. "
                   "Coverage includes tracking holds and is not accuracy. This is a recorded run.")
        st.video(str(recorded_video))
        st.download_button("Download recorded MP4", recorded_video.read_bytes(),
                           "lanesight_recorded.mp4", "video/mp4")
        st.download_button("Download recorded report", recorded_report.read_bytes(),
                           "lanesight_recorded.json", "application/json")
