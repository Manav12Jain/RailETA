"""Historical replay. Run from the repository root with python -m raileta app."""

from datetime import datetime, time
from pathlib import Path
import sys
import time as timer
import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from raileta import read_metrics
from raileta.features import BANDS
from raileta.inference.service import service, LABELS
from raileta.replay import events

st.set_page_config(
    page_title="RailETA · Historical replay", layout="wide", initial_sidebar_state="expanded"
)
st.markdown(
    """<style>
.block-container {padding-top:3.5rem;max-width:1370px;padding-bottom:3rem}
h1,h2,h3 {letter-spacing:-.035em}
[data-testid="stSidebar"] h1 {color:#106c64}
[data-testid="stMetricValue"] {font-size:1.8rem;letter-spacing:-.04em}
[data-testid="stMetricLabel"] p {font-weight:600;color:#4d6370}

.st-key-notice {color:#84601b;font-size:.9rem}
@media(max-width:700px){.block-container{padding:3.5rem 1rem 2rem}h1{font-size:1.95rem}}
</style>""",
    unsafe_allow_html=True,
)

pages = [
    "Live replay",
    "Model performance",
    "Control room",
    "Station board",
    "Connection checker",
    "Delay patterns",
    "Station map",
]
st.sidebar.title("RailETA")
st.sidebar.caption("INDIAN RAILWAYS  /  HISTORICAL DATA")
page = st.sidebar.radio("View", pages, label_visibility="collapsed")
st.sidebar.divider()
st.sidebar.caption("All times use Indian Standard Time. Forecasts update at departure.")
st.sidebar.markdown("[RSTGCN dataset](https://github.com/KoyenaChowdhury/RSTGCN)")
st.sidebar.caption(
    "Chowdhury, Koley, Chakraborty and Ghosh · Railway-centric spatio-temporal graph convolutional network for train delay prediction"
)
with st.container(key="notice"):
    st.markdown("**Replay of September 2024 data, not live**")
st.title(page)


@st.cache_resource(show_spinner="Loading the timetable and trained models…")
def engine():
    return service()


def table(df):
    st.dataframe(df, hide_index=True, use_container_width=True)


def bars(df, x, y, title):
    chart = px.bar(df, x=x, y=y, color_discrete_sequence=["#117c73"], text_auto=".1f", title=title)
    chart.update_layout(
        height=310, margin=dict(t=55, l=12, b=6, r=12), plot_bgcolor="rgba(0,0,0,0)"
    )
    chart.update_xaxes(type="category")
    st.plotly_chart(chart, use_container_width=True)


def moment(s):
    dates = sorted(s.df.date.unique())
    a, b = st.columns(2)
    day = a.selectbox("Replay date", dates, index=min(1, len(dates) - 1))
    clock = b.time_input("Time in India", time(12, 0), step=60)
    return datetime.combine(datetime.fromisoformat(day).date(), clock)


def choose(s):
    a, b = st.columns([1, 2])
    dates = sorted(s.df.date.unique())
    day = a.selectbox(
        "Service date", dates, index=dates.index("2024-09-27") if "2024-09-27" in dates else 0
    )
    options = (
        s.df.loc[s.df.date == day, ["train", "service"]]
        .drop_duplicates("train")
        .sort_values("train")
    )
    lookup = dict(zip(options.train, options.service))
    numbers = list(lookup)
    train = b.selectbox(
        "Train",
        numbers,
        index=numbers.index(12303) if 12303 in numbers else 0,
        format_func=lambda n: f"{n}   {lookup[n]}",
    )
    trip = s.journey(train, day)
    stops = list(events(trip, route_order=True))
    if "order_flag" in trip and trip.order_flag.any():
        st.caption(
            "Order flag · Some records conflict with the timetable. Replay follows stop order."
        )
    key = f"{train}-{day}"
    if st.session_state.get("trip") != key:
        st.session_state.update(trip=key, pos=min(2, len(stops) - 2), playing=False)

    def step(k):
        st.session_state.pos = max(0, min(len(stops) - 1, st.session_state.pos + k))
        st.session_state.playing = False

    def play():
        st.session_state.playing = not st.session_state.playing

    pos = st.session_state.pos
    if page == pages[0]:
        a, b, c, d = st.columns([2, 1, 1, 1])
        speed = st.session_state.playing
        event = a.selectbox(
            "Departure time and stop",
            range(len(stops)),
            index=pos,
            format_func=lambda n: stops[n].when.strftime("%d %b  %H:%M")
            + "  ·  "
            + stops[n].station,
            key=f"at-{key}-{pos}",
        )
        if event != pos:
            step(event - pos)
            st.rerun()
        b.write("")
        b.button("Previous", on_click=step, args=(-1,), disabled=pos == 0, use_container_width=True)
        c.write("")
        c.button(
            "Pause" if speed else "Play",
            on_click=play,
            disabled=pos == len(stops) - 1,
            use_container_width=True,
        )
        d.write("")
        d.button(
            "Next stop",
            on_click=step,
            args=(1,),
            disabled=pos == len(stops) - 1,
            type="primary",
            use_container_width=True,
        )
    else:
        pos = st.selectbox(
            "Departing from",
            range(len(stops) - 1),
            index=min(pos, len(stops) - 2),
            format_func=lambda n: stops[n].station + " · " + trip.iloc[n]["name"],
        )
    return trip, stops, pos


def replay(s):
    trip, stops, pos = choose(s)
    event = stops[pos]
    row = trip.iloc[pos]
    last = len(stops) - 1
    st.progress(
        pos / last,
        text=f"{trip.iloc[0]['name']}  →  {trip.iloc[-1]['name']}   ·   Stop {pos + 1} of {last + 1}",
    )
    if pos < last:
        with st.expander("What if the current delay changes?"):
            alternate = st.slider(
                "Departure delay in minutes",
                0,
                max(180, event.delay),
                event.delay,
                key=f"delay-{event.train}-{event.date}-{pos}",
            )
            st.caption(
                "This scenario holds observed network traffic fixed. Past errors use the recorded journey."
            )
        predictions = (
            s.on_departure(event)
            if alternate == event.delay
            else s.forecast(event.train, event.date, event.station, alternate)
        )
        if alternate != event.delay:
            st.warning(f"Scenario active  ·  {alternate} minutes late instead of {event.delay}")
        dest = predictions[-1]
        with st.container(border=True):
            cols = st.columns(4)
            cols[0].metric("Current stop", event.station)
            cols[1].metric("Departure delay", f"{alternate} min")
            cols[2].metric(f"ETA at {dest['station']}", dest["eta"][-5:])
            cols[3].metric("Destination delay", f"{dest['delay']:.0f} min")
            st.caption(
                f"Departed {row['name']} at {event.when:%d %b %H:%M} in the replay. Destination window {dest['earliest'][5:]} to {dest['latest'][5:]}."
            )
        st.subheader("Upcoming arrivals")
        data = pd.DataFrame(
            [
                {
                    "Station": p["station"] + " · " + p["name"],
                    "Scheduled": p["scheduled"][5:],
                    "ETA": p["eta"][5:],
                    "Delay (min)": round(p["delay"]),
                    "Window": p["earliest"][5:] + " – " + p["latest"][5:],
                }
                for p in predictions
            ]
        )
        table(data)
        selected = st.selectbox(
            "Explain a forecast",
            range(len(predictions)),
            format_func=lambda k: predictions[k]["name"],
        )
        st.markdown("  \n".join(predictions[selected]["factors"]))
        st.caption(
            "Three strongest model contributions to delay change, in minutes. They do not prove a cause."
        )
    else:
        st.success(f"Arrived at {row['name']} at {row.actual:%d %b %H:%M}.")
    if pos:
        st.subheader("Passed stops")
        past = []
        for k in range(1, pos + 1):
            p = s.on_departure(stops[k - 1])[0]
            actual = trip.iloc[k].actual
            past.append(
                {
                    "Station": p["station"],
                    "Previous forecast": p["eta"][5:],
                    "Actual": actual.strftime("%m-%d %H:%M"),
                    "Absolute error (min)": int(
                        abs((actual - pd.Timestamp(p["eta"])).total_seconds()) / 60
                    ),
                }
            )
        table(pd.DataFrame(past[::-1]))
    if st.session_state.playing and pos < last:
        timer.sleep(2)
        st.session_state.pos += 1
        st.session_state.playing = pos + 1 < last
        st.rerun()


def performance():
    m = read_metrics()
    evaluation = m["evaluation"]
    st.caption(
        f"All {m['split_runs']['test']:,} complete test journeys, including those with order flags. "
        "Each departure–target pair counts equally."
    )
    a, b, c = st.columns(3)
    a.metric("Mean absolute error", f"{evaluation['scores']['LightGBM']['mae']:.2f} min")
    b.metric("Window coverage", f"{evaluation['coverage']:.2%}")
    c.metric("Test pairs", f"{m['test_pairs']:,}")
    df = pd.DataFrame(evaluation["scores"]).T.reset_index()
    for n in [5, 10, 15]:
        df[f"within_{n}"] = df[f"within_{n}"].map("{:.1%}".format)
    table(
        df.rename(
            columns={
                "index": "Forecast",
                "mae": "MAE (min)",
                "rmse": "RMSE (min)",
                "within_5": "Within 5 min",
                "within_10": "Within 10 min",
                "within_15": "Within 15 min",
            }
        )
    )
    st.caption(
        "Current delay + usual_change adds the historical change between the two stops, "
        "with a floor of zero. If history is missing, it carries the current delay forward."
    )
    horizons = pd.DataFrame(evaluation["groups"]["stops"]).T.loc[BANDS].reset_index()
    horizons.columns = ["Stops ahead" if name == "index" else name for name in horizons]
    horizons["MAE (min)"] = horizons.mae.astype(float)
    horizons["Coverage (%)"] = horizons.coverage.astype(float) * 100
    a, b = st.columns(2)
    with a:
        bars(horizons, "Stops ahead", "MAE (min)", "Error by distance")
    with b:
        fig = px.line(
            horizons, x="Stops ahead", y="Coverage (%)", markers=True, title="Window calibration"
        )
        fig.add_hline(
            y=100 * m["training"]["target_coverage"], line_dash="dot", annotation_text="Target"
        )
        fig.update_layout(height=310, margin=dict(t=55, l=12, b=6, r=12))
        st.plotly_chart(fig, use_container_width=True)
    imp = pd.DataFrame(
        [
            {"Factor": LABELS[k], "Mean |SHAP| (min)": v}
            for k, v in evaluation["importance"].items()
        ][:8]
    )
    bars(imp, "Factor", "Mean |SHAP| (min)", "Model contributions")
    st.caption(
        "Each departure–target pair has equal weight. Reconstructed outcomes use the published delay fields."
    )


def main():
    if page == pages[1]:
        performance()
        return
    s = engine()
    if page == pages[0]:
        replay(s)
    elif page == "Station map":
        coords = Path("data/processed/coordinates.parquet")
        if not coords.exists():
            st.info("Run python -m raileta.features.extra to download station coordinates.")
            return
        stats = pd.DataFrame(s.hotspots("station")).merge(pd.read_parquet(coords), on="station")
        group = st.radio("Map scope", ["One route", "All test stations"], horizontal=True)
        if group == "One route":
            options = s.catalog.set_index("train").service.to_dict()
            numbers = list(options)
            train = st.selectbox(
                "Service",
                numbers,
                index=numbers.index(12303) if 12303 in numbers else 0,
                format_func=lambda x: f"{x}  {options[x]}",
            )
            journey = s.journey(train)
            data = journey[["station", "name", "seq"]].merge(stats, on="station")
            st.caption(
                f"{len(data)} of {len(journey)} stops have coordinates. The line joins mapped stations in timetable order."
            )
        else:
            data = stats
        if data.empty:
            st.info("No coordinates available for this route.")
            return
        import plotly.graph_objects as go

        fig = go.Figure(
            go.Scatter(
                x=data.longitude,
                y=data.latitude,
                mode="markers" if group != "One route" else "lines+markers+text",
                text=data.station,
                textposition="top center",
                customdata=data[["mean", "size"]],
                marker=dict(
                    size=9 if group == "One route" else 5,
                    color=data["mean"],
                    colorscale="Tealrose",
                    colorbar=dict(title="Delay (min)"),
                ),
                line=dict(width=1.5, color="#78939c"),
                hovertemplate="%{text}<br>Mean %{customdata[0]:.1f} min<br>%{customdata[1]} observations<extra></extra>",
            )
        )
        fig.update_layout(
            height=530,
            margin=dict(t=12, b=12, l=10, r=5),
            xaxis_title="Longitude (°E)",
            yaxis_title="Latitude (°N)",
            yaxis=dict(scaleanchor="x", scaleratio=1.08),
        )
        st.plotly_chart(fig, use_container_width=True)
        st.caption(
            "Mean recorded delay across all eligible test trains at each station. Coordinates from [DataMeet Railways](https://github.com/datameet/railways). No online map tiles required."
        )
    elif page in pages[2:4]:
        when = moment(s)
        code = None
        if page == pages[3]:
            codes = sorted(s.codes)
            code = st.selectbox(
                "Arrival station", codes, index=codes.index("NDLS") if "NDLS" in codes else 0
            )
        with st.spinner("Forecasting arrivals from observed departures…"):
            rows = s.overview(when, code)
        if rows:
            st.caption(
                f"{len(rows):,} active services · Destination delay and change in minutes. A flag marks an ETA shift above 15 minutes at any listed service’s upcoming stop."
                if not code
                else "Upcoming arrivals from active services, sorted by ETA. Change is relative to the preceding departure."
            )
            table(
                pd.DataFrame(rows).rename(
                    columns={
                        "delay": "Delay (min)",
                        "change": "Change (min)",
                        "moved": "Shift >15 min",
                        "target": "To",
                        "eta": "ETA",
                    }
                )
            )
        else:
            st.info("No matching active services at this time. Try another time or station.")
    elif page == pages[4]:
        trip, stops, pos = choose(s)
        predictions = s.on_departure(stops[pos])
        p = st.selectbox(
            "Arriving at",
            predictions,
            format_func=lambda item: item["station"] + " · " + item["name"],
        )
        deadline = pd.Timestamp(p["scheduled"]) + pd.Timedelta(minutes=15)
        a, b = st.columns(2)
        day = a.date_input("Deadline date", deadline.date())
        clock = b.time_input("Arrival deadline", deadline.time(), step=60)
        result = s.chance(p, datetime.combine(day, clock))
        st.metric("Estimated chance of arriving by the deadline", f"{result['probability']:.1%}")
        st.write(
            f"Forecast arrival {p['eta']} · {result['calibration_rows']:,} calibration examples at this horizon"
        )
        st.caption(
            "Allow extra time for transfers. The estimate uses past errors and does not predict a connecting train's departure."
        )
    else:
        by = st.radio("Group by", ["station", "zone", "hour"], horizontal=True)
        data = pd.DataFrame(s.hotspots(by))
        if by == "station":
            minimum = st.number_input("Minimum observations", 1, value=20)
            data = data[data["size"] >= minimum]
        if data.empty:
            st.info("Lower the observation threshold to include more stations.")
            return
        data.columns = [by.title(), "Mean delay (min)", "Observations"]
        bars(
            data.head(15 if by == "station" else 24),
            by.title(),
            "Mean delay (min)",
            "Recorded delay across the test services",
        )
        table(data)


try:
    main()
except (FileNotFoundError, KeyError):
    st.error(
        "Missing replay files. Run audit, features, train and evaluate from the project directory."
    )
except ValueError as exc:
    st.warning(str(exc))
