import os
import time

import pandas as pd
import plotly.express as px
import streamlit as st
from pathlib import Path
from PIL import Image, ImageOps

os.environ["YOLO_AUTOINSTALL"] = "false"      # never install packages while the app runs

st.set_page_config(page_title="Autonomous Driving AI", page_icon="🚗", layout="wide")

DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
GROUP_COLORS = {
    "Verified Autopilot": "#C0392B",
    "Claimed, not verified": "#E67E22",
    "No Autopilot claim": "#7F8C8D",
}


# ---------- Tab 1: vehicle detection ----------

ROAD_MODEL = "Road-camera model (trained in this project)"
GENERAL_MODEL = "General model (original YOLO26n)"
MODELS = {
    # name: (weights file, classes to show; None means all classes)
    ROAD_MODEL: ("models/best.pt", None),
    GENERAL_MODEL: ("models/yolo26n.pt", [0, 1, 2, 3, 5, 7]),   # person, bicycle, car, motorcycle, bus, truck
}
MODEL_NOTES = {
    ROAD_MODEL: "Best for road-camera images like the samples. It can be wrong on close-up or street-level photos.",
    GENERAL_MODEL: "Better for everyday photos. It has no separate classes for vans or pickup trucks.",
}

@st.cache_resource
def load_model(weights):
    from ultralytics import YOLO
    return YOLO(weights)


def predict_image(image, confidence, model_name):
    weights, classes = MODELS[model_name]
    model = load_model(weights)
    start = time.time()
    result = model.predict(image, conf=confidence, classes=classes, verbose=False)[0]
    milliseconds = (time.time() - start) * 1000

    annotated = result.plot()[:, :, ::-1]      # BGR to RGB
    detections = pd.DataFrame({
        "class": [result.names[int(c)] for c in result.boxes.cls],
        "confidence": [round(float(c), 2) for c in result.boxes.conf],
        "box (xmin, ymin, xmax, ymax)": [str([int(v) for v in b]) for b in result.boxes.xyxy],
    })
    return annotated, detections, milliseconds


def detection_tab():
    left, right = st.columns([1, 2])

    with left:
        source = st.radio("Image source", ["Sample image", "Upload your own"], horizontal=True)
        if source == "Sample image":
            samples = sorted(Path("sample_images").glob("*.jpg"))
            file = st.selectbox("Choose a sample", samples, format_func=lambda p: p.name)
        else:
            file = st.file_uploader("Upload a road image", type=["jpg", "jpeg", "png"])
        model_name = st.selectbox("Model", list(MODELS))
        st.caption(MODEL_NOTES[model_name])
        confidence = st.slider("Confidence threshold", 0.10, 0.90, 0.40, 0.05)
        st.caption("A lower threshold finds more objects but gives more false detections.")

    if file is None:
        right.info("Upload an image to start.")
        return

    try:
        image = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
    except Exception:
        right.error("This file could not be read as an image. Please try a JPG or PNG.")
        return
    image.thumbnail((1920, 1920))

    with right:
        with st.spinner("Detecting vehicles..."):
            annotated, detections, milliseconds = predict_image(image, confidence, model_name)
        st.image(annotated, width="stretch")

    with left:
        a, b, c = st.columns(3)
        a.metric("Objects", len(detections))
        b.metric("Avg confidence", f"{detections['confidence'].mean():.0%}" if len(detections) else "-")
        c.metric("Time", f"{milliseconds:.0f} ms")

    if detections.empty:
        st.warning("No objects found. Try a lower confidence threshold.")
    else:
        chart, table = st.columns(2)
        counts = detections["class"].value_counts().reset_index()
        counts.columns = ["class", "count"]
        fig = px.bar(counts, x="count", y="class", orientation="h", text="count", title="Objects by class")
        fig.update_yaxes(autorange="reversed", title=None)
        chart.plotly_chart(fig, width="stretch")
        table.dataframe(detections, width="stretch", hide_index=True)
        table.download_button("Download CSV", detections.to_csv(index=False), "detections.csv", "text/csv")

    with st.expander("How accurate are the models?"):
        st.write("**Road-camera model:** YOLO26n, fine-tuned on 3,938 road-camera images and scored on 844 unseen test images: "
                 "**mAP50 0.654**, precision 0.692, recall 0.624.")
        scores = pd.read_csv("outputs/test_results.csv")
        fig = px.bar(scores, x="mAP50", y="class", orientation="h", text="mAP50", title="Test mAP50 by class")
        fig.update_yaxes(autorange="reversed", title=None)
        fig.update_xaxes(range=[0, 1])
        st.plotly_chart(fig, width="stretch")
        st.write("**General model:** the original YOLO26n, trained on the COCO dataset. "
                 "It was not scored on this project's test images, because its classes are different.")
        st.caption("These scores apply to road-camera images like the training data. Pedestrians and rare classes are often missed. This is a course project, "
                   "not a safety system.")


# ---------- Tab 2: Tesla analysis ----------

@st.cache_data
def load_tesla():
    tesla = pd.read_csv("data/tesla_clean.csv", parse_dates=["date"])
    tesla["occupant_died"] = (tesla["tesla_driver"] + tesla["tesla_occupant"]) > 0
    tesla["cyclist_ped_died"] = tesla["cyclists_peds"] > 0
    tesla["other_vehicle_died"] = tesla["other_vehicle"] > 0

    tesla["autopilot_group"] = "No Autopilot claim"
    tesla.loc[tesla["autopilot_claimed"] > 0, "autopilot_group"] = "Claimed, not verified"
    tesla.loc[tesla["verified_autopilot_deaths"] > 0, "autopilot_group"] = "Verified Autopilot"
    return tesla


def show(fig, place=st):
    place.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def count_table(series, name):
    table = series.value_counts().reset_index()
    table.columns = [name, "accidents"]
    return table


def tesla_tab():
    tesla = load_tesla()
    usa = tesla[tesla["country"] == "USA"]

    st.warning("The data lists fatal accidents only, with no miles driven. It cannot show whether "
               "Autopilot is safer or more dangerous than a human driver.")

    cards = st.columns(5)
    cards[0].metric("Fatal accidents", len(tesla))
    cards[1].metric("Deaths", int(tesla["deaths"].sum()))
    cards[2].metric("Tesla drivers killed", int(tesla["tesla_driver"].sum()))
    cards[3].metric("Autopilot claimed (accidents)", int((tesla["autopilot_claimed"] > 0).sum()))
    cards[4].metric("Verified Autopilot deaths", int(tesla["verified_autopilot_deaths"].sum()))

    st.subheader("When and where")
    left, right = st.columns(2)
    yearly = tesla.groupby("year").agg(accidents=("case_id", "count"), deaths=("deaths", "sum")).reset_index()
    show(px.bar(yearly, x="year", y=["accidents", "deaths"], barmode="group",
                title="Accidents and deaths per year", labels={"value": "count", "variable": ""}), left)
    monthly = tesla.set_index("date").resample("MS").size().reset_index(name="accidents")
    show(px.line(monthly, x="date", y="accidents", title="Accidents per month"), right)
    st.caption("The data ends on 17 January 2023, so 2023 is not a full year.")

    left, right = st.columns(2)
    daily = tesla["weekday"].value_counts().reindex(DAYS).reset_index()
    daily.columns = ["weekday", "accidents"]
    show(px.bar(daily, x="weekday", y="accidents", text="accidents", title="Accidents by day of the week"), left)
    show(px.bar(count_table(tesla["country"], "country"), x="country", y="accidents",
                title="Accidents by country"), right)

    left, right = st.columns(2)
    show(px.choropleth(count_table(usa["state"], "state"), locations="state", locationmode="USA-states",
                       color="accidents", scope="usa", color_continuous_scale="Reds",
                       title="Accidents by US state").update_geos(bgcolor="rgba(0,0,0,0)"), left)
    place = right.radio("Weekday heatmap for", ["Country", "US state"], horizontal=True)
    data, column = (tesla, "country") if place == "Country" else (usa, "state")
    heat = pd.crosstab(data[column], data["weekday"])[DAYS]
    fig = px.imshow(heat, text_auto=True, aspect="auto", color_continuous_scale="Reds",
                    height=700 if place == "Country" else 900)
    show(fig, right)

    st.subheader("Who died")
    left, right = st.columns(2)
    victims = tesla["deaths"].value_counts().sort_index().reset_index()
    victims.columns = ["deaths in the accident", "accidents"]
    fig = px.bar(victims, x="deaths in the accident", y="accidents", text="accidents", title="Victims per accident")
    fig.update_xaxes(dtick=1)
    show(fig, left)
    groups = pd.DataFrame({
        "victim": ["Tesla driver", "Tesla occupant", "Other vehicle", "Cyclist or pedestrian"],
        "deaths": tesla[["tesla_driver", "tesla_occupant", "other_vehicle", "cyclists_peds"]].sum().values,
    })
    show(px.bar(groups, x="victim", y="deaths", text="deaths", title="Deaths by type of victim"), right)
    both = tesla["occupant_died"] & tesla["cyclist_ped_died"]
    st.markdown(
        f"- A Tesla driver or occupant died in **{tesla['occupant_died'].sum()}** accidents "
        f"({tesla['occupant_died'].mean():.0%}).\n"
        f"- A cyclist or pedestrian died in **{tesla['cyclist_ped_died'].sum()}** accidents "
        f"({tesla['cyclist_ped_died'].mean():.0%}).\n"
        f"- Someone in another vehicle died in **{tesla['other_vehicle_died'].sum()}** accidents "
        f"({tesla['other_vehicle_died'].mean():.0%}).\n"
        f"- A Tesla occupant and a cyclist or pedestrian both died in **{both.sum()}** accident.\n"
        "- Eight accidents (12 deaths) do not record who died."
    )

    st.subheader("Car models and Autopilot")
    left, right = st.columns(2)
    show(px.bar(count_table(tesla["model"], "model"), x="model", y="accidents", text="accidents",
                title="Accidents by Tesla model").update_xaxes(type="category"), left)
    verified = tesla.groupby("year")[["verified_autopilot_deaths", "verified_plus_nhtsa_deaths"]].sum().reset_index()
    verified.columns = ["year", "Verified", "Verified + NHTSA reports"]
    show(px.bar(verified, x="year", y=["Verified", "Verified + NHTSA reports"], barmode="group",
                title="Autopilot deaths per year", labels={"value": "deaths", "variable": ""}), right)
    st.caption(f"The model is unknown in {(tesla['model'] == 'Unknown').sum()} of {len(tesla)} accidents, "
               "so comparisons between models are weak.")

    summary = tesla.groupby("autopilot_group").agg(
        accidents=("case_id", "count"), deaths=("deaths", "sum"), deaths_per_accident=("deaths", "mean"),
        occupant=("occupant_died", "mean"), cyclist=("cyclist_ped_died", "mean"),
        other=("other_vehicle_died", "mean")).loc[list(GROUP_COLORS)].reset_index()
    show(px.bar(summary, x="autopilot_group", y="accidents", text="accidents", color="autopilot_group",
                color_discrete_map=GROUP_COLORS, title="Accidents by Autopilot status",
                labels={"autopilot_group": ""}).update_layout(showlegend=False))
    table = summary.copy()
    table["deaths_per_accident"] = table["deaths_per_accident"].round(2)
    for column in ["occupant", "cyclist", "other"]:
        table[column] = (table[column] * 100).round().astype(int).astype(str) + "%"
    table.columns = ["Autopilot status", "Accidents", "Deaths", "Deaths per accident",
                     "Tesla occupant died", "Cyclist/pedestrian died", "Other vehicle death"]
    st.dataframe(table, width="stretch", hide_index=True)
    st.caption("Only 16 accidents are verified as Autopilot, so small differences mean little.")


st.title("Autonomous Driving AI")
tab1, tab2 = st.tabs(["Vehicle Detection", "Tesla Autopilot Safety"])
with tab1:
    detection_tab()
with tab2:
    tesla_tab()
