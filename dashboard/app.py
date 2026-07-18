import json
import tempfile
from pathlib import Path

import streamlit as st
from PIL import Image

from inference.detector import BGMIDetector
from inference.analyzer import DetectionAnalyzer
from inference.threat_analyzer import ThreatAnalyzer
from utils.json_export import JSONExporter


# ----------------------------------------------------
# PAGE CONFIG
# ----------------------------------------------------

st.set_page_config(
    page_title="BGMI Vision AI",
    page_icon="🎮",
    layout="wide"
)


# ----------------------------------------------------
# LOAD RESOURCES
# ----------------------------------------------------

@st.cache_resource
def load_detector():
    return BGMIDetector()


@st.cache_resource
def load_analyzer():
    return DetectionAnalyzer()


@st.cache_resource
def load_threat():
    return ThreatAnalyzer()


detector = load_detector()
analyzer = load_analyzer()
threat_analyzer = load_threat()

json_exporter = JSONExporter()


# ----------------------------------------------------
# HEADER
# ----------------------------------------------------

st.title("🎮 BGMI Vision AI")
st.subheader("Enemy Detection & Threat Analysis")

st.markdown("---")


# ----------------------------------------------------
# SIDEBAR
# ----------------------------------------------------

st.sidebar.header("Settings")

confidence = st.sidebar.slider(
    "Confidence",
    0.10,
    1.00,
    0.35,
    0.05
)

st.sidebar.info(
    f"Current Threshold : {confidence:.2f}"
)


# ----------------------------------------------------
# FILE UPLOADER
# ----------------------------------------------------

uploaded_file = st.file_uploader(
    "Upload BGMI Screenshot",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is None:

    st.info("Upload a BGMI screenshot to begin analysis.")

    st.stop()


# ----------------------------------------------------
# LOAD IMAGE
# ----------------------------------------------------

image = Image.open(uploaded_file).convert("RGB")

with tempfile.NamedTemporaryFile(
    suffix=".png",
    delete=False
) as tmp:

    image.save(tmp.name)

    image_path = tmp.name


# ----------------------------------------------------
# RUN AI
# ----------------------------------------------------

with st.spinner("Running BGMI Vision AI..."):

    results = detector.predict(
        image_path,
        conf=confidence
    )

    summary = analyzer.analyze(results)

    threat = threat_analyzer.analyze(summary)

annotated = results[0].plot()


# ----------------------------------------------------
# IMAGES
# ----------------------------------------------------

left, right = st.columns(2)

with left:

    st.subheader("📷 Original")

    st.image(
        image,
        use_container_width=True
    )

with right:

    st.subheader("🎯 AI Detection")

    st.image(
        annotated,
        channels="BGR",
        use_container_width=True
    )


# ----------------------------------------------------
# DETECTION SUMMARY
# ----------------------------------------------------

st.markdown("---")

st.subheader("📊 Detection Summary")

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Enemies",
    summary["enemy_count"]
)

c2.metric(
    "Teammates",
    summary["teammate_count"]
)

c3.metric(
    "Highest Confidence",
    f"{summary['highest_confidence']:.2f}"
)

c4.metric(
    "Average Confidence",
    f"{summary['average_confidence']:.2f}"
)


# ----------------------------------------------------
# THREAT ANALYSIS
# ----------------------------------------------------

st.markdown("---")

st.subheader("🛡 Threat Analysis")

a, b, c, d = st.columns(4)

a.metric(
    "Threat Score",
    threat["threat_score"]
)

b.metric(
    "Threat Level",
    threat["threat_level"]
)

priority = threat.get("priority_enemy")

if priority:
    priority_name = f"Enemy #{priority.enemy_id}"
else:
    priority_name = "None"

c.metric(
    "Priority Target",
    priority_name
)

d.metric(
    "Estimated Distance",
    threat.get("estimated_distance", "-")
)


# ----------------------------------------------------
# RECOMMENDATIONS
# ----------------------------------------------------

st.subheader("📋 Recommended Actions")

for action in threat["recommended_actions"]:

    st.success(action)


# ----------------------------------------------------
# DETECTION DETAILS
# ----------------------------------------------------

st.markdown("---")

st.subheader("🎯 Detection Details")

table = []

for i, detection in enumerate(summary["detections"], start=1):

    table.append({

        "ID": i,

        "Class": detection.class_name,

        "Confidence": round(
            detection.confidence,
            3
        ),

        "Bounding Box": detection.bbox

    })

st.dataframe(
    table,
    use_container_width=True,
    hide_index=True
)


# ----------------------------------------------------
# ENEMY DETAILS
# ----------------------------------------------------

if threat["enemies"]:

    st.markdown("---")

    st.subheader("🎯 Enemy Analysis")

    for enemy in threat["enemies"]:

        with st.expander(
            f"Enemy #{enemy.enemy_id}"
        ):

            st.write(
                f"Confidence : {enemy.confidence:.2f}"
            )

            st.write(
                f"Distance : {enemy.distance}"
            )

            st.write(
                f"Priority Score : {enemy.priority_score:.1f}"
            )


# ----------------------------------------------------
# JSON REPORT
# ----------------------------------------------------

json_path = json_exporter.export(
    image_name=Path(uploaded_file.name).name,
    summary=summary,
    threat=threat
)

with open(json_path, "r") as f:

    report = json.load(f)

st.markdown("---")

st.subheader("📄 JSON Report")

st.json(report)

st.download_button(
    "⬇ Download JSON Report",
    data=json.dumps(
        report,
        indent=4
    ),
    file_name="bgmi_analysis.json",
    mime="application/json"
)