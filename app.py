"""Run with python -m streamlit run app.py."""
import pandas as pd
import streamlit as st

from generate_data import COLUMNS, CSV, HOSPITALS, RULES, SOURCES, reference, rooms
from train import train


def money(value):
    return f"₹{value:,}"


def compare(model, treatment, age, days, room, illness):
    # Change only the hospital so the comparison stays fair.
    rows = [[treatment, h, room, age, days, illness] for h in HOSPITALS]
    cases = pd.DataFrame(rows, columns=COLUMNS[:-1])
    # Pool equal reference prices so sampling noise cannot break a tie.
    keys = [reference(treatment, h, room, days) for h in HOSPITALS]
    estimates = pd.Series(model.predict(cases))
    costs = estimates.groupby(keys).transform("mean").round().astype(int)
    return sorted(zip(costs.tolist(), HOSPITALS))


def chart(results):
    # A zero-based horizontal bar chart also works on small screens.
    low, high = results[0][0], results[-1][0]
    count = sum(cost == low for cost, _ in results)
    label = results[0][1] if count == 1 else f"{count} hospitals tied"
    html = f"""<div class="panel"><small>LOWEST SIMULATED ESTIMATE</small>
    <h2>{label} · {money(low)}</h2>
    Potential savings across simulations · {money(high - low)}</div>"""
    for cost, hospital in results:
        color = "#0b947c" if cost == low else "#647fd0"
        html += f"""<div class="line"><b>{hospital}</b>
        <b>{money(cost)}</b></div><div class="track">
        <div style="width:{100 * cost / high}%;background:{color};
        height:100%;border-radius:8px"></div></div>"""
    st.html(html)


def main():
    st.set_page_config(page_title="Pune | Treatment costs", layout="wide")
    st.html("""<style>
    .block-container{max-width:1110px;padding:3.6rem 5% 2rem}
    .panel{padding:18px 22px;background:#dcf6ee;color:#104f49;
           border-radius:16px;font-size:15px}
    .panel h2{color:#104f49;padding:5px 0;font-size:1.55rem}
    .line{display:flex;justify-content:space-between;margin:17px 0 6px;gap:12px}
    .track{background:#8795aa30;height:10px;border-radius:8px}
    small{font-weight:700;letter-spacing:1.6px}
    </style><small>PUNE DISTRICT &nbsp; / &nbsp; 06 HOSPITALS</small>""")
    st.title("Compare treatment costs")
    st.caption("Real Pune hospitals · Simulated prices and patients. "
               "Public estimates and assumptions fill gaps. These are not hospital "
               "quotes or recommendations. Confirm availability and charges directly.")
    left, right = st.columns([4, 5], gap="large")
    with left:
        st.subheader("Patient details")
        name = st.selectbox("Treatment", list(RULES))
        _, a, b, d, e = RULES[name]
        age = st.number_input(f"Age in years ({a}–{b})", a, b,
                              max(a, 30), key="age" + name)
        days = st.number_input(f"Nights admitted ({d}–{e})", d, e, d,
                               disabled=d == e, key="stay" + name)
        room = st.selectbox("Room type", rooms(days), disabled=days == 0)
        illness = st.radio("Existing illness", ["No", "Yes"], horizontal=True)
        allowed = True
        if "delivery" in name:
            allowed = st.checkbox("This scenario is for a pregnant patient",
                                  key="confirm" + name)
        st.caption("Limits describe our sample only. Zero nights means day care.")
    with right:
        st.subheader("Estimated bills")
        if not allowed:
            st.info("Confirm the pregnancy scenario to compare delivery costs.")
            return
        if age is None or days is None or not (a <= age <= b and d <= days <= e):
            st.warning("Enter age and stay within the displayed limits.")
            return
        stamp = CSV.stat().st_mtime_ns if CSV.exists() else 0
        model, winner, table = cached_model(stamp)
        chart(compare(model, name, age, days, room, illness))
        st.caption("Bars start at ₹0. The difference is simulated. "
                   "Matching reference costs share an estimate.")
    with st.expander("Price sources and assumptions"):
        st.write("The listed amounts are inputs to the simulation. Room, stay, "
                 "age and illness assumptions can change the predictions. "
                 "A proxy uses a broader reference when a hospital price is missing.")
        for row in SOURCES[SOURCES.treatment == name].itertuples():
            st.markdown(f"**{row.hospital}** · [{row.basis}]({row.source})")
            st.write(f"Published INR {row.published_inr}. {row.method}")
            if days:
                st.caption(row.room_basis)
                if row.room_source:
                    st.markdown(f"[Room charges]({row.room_source})")
    with st.expander("How the estimates work"):
        st.write(f"{winner} had the lower validation MAE. "
                 "Both models learned from simulated bills. "
                 "MAE and RMSE are in rupees. R² is unitless.")
        st.table(table.round(4))


@st.cache_resource(show_spinner="Learning from simulated bills…")
def cached_model(stamp):
    return train()


if __name__ == "__main__":
    main()
