import joblib
import pandas as pd
import streamlit as st

from predict_utils import compare_figure, predict_price, price_vs_hp_figure

st.set_page_config(page_title="Car Price Predictor", page_icon="🚗", layout="centered")


@st.cache_resource
def load():
    return joblib.load("car_price_model.pkl"), joblib.load("model_meta.pkl"), pd.read_csv("cleaned_cars.csv")


model, meta, data = load()
ERR = meta["test_median_pct_error"] / 100
ELECTRIC_LIKE = ("Electric", "Hybrid", "Plug-in Hybrid", "Hydrogen")


def car_inputs(key, defaults=None):
    """Draw the input widgets for one car and return its spec dict."""
    d = {"company": "Toyota", "fuel": "Petrol", "seats": 5, "horsepower": 200,
         "top_speed_kmh": 200, "accel_0_100_s": 7.5, "engine_cc": 2000, "battery_kwh": 75.0}
    d.update(defaults or {})
    c1, c2 = st.columns(2)
    with c1:
        company = st.selectbox("Company", meta["companies"], index=meta["companies"].index(d["company"]), key=f"{key}_company")
        fuel = st.selectbox("Fuel type", meta["fuels"], index=meta["fuels"].index(d["fuel"]), key=f"{key}_fuel")
        seats = st.number_input("Seats", 2, 9, d["seats"], key=f"{key}_seats")
        hp = st.number_input("Horsepower (hp)", 20, 2000, d["horsepower"], key=f"{key}_hp")
    with c2:
        speed = st.number_input("Top speed (km/h)", 60, 500, d["top_speed_kmh"], key=f"{key}_speed")
        accel = st.number_input("0-100 km/h (s)", 1.5, 40.0, d["accel_0_100_s"], step=0.1, key=f"{key}_accel")
        cc = st.number_input("Engine size (cc)", 300, 8000, d["engine_cc"], step=100, key=f"{key}_cc") if fuel != "Electric" else None
        kwh = st.number_input("Battery (kWh)", 1.0, 250.0, d["battery_kwh"], step=1.0, key=f"{key}_kwh") if fuel in ELECTRIC_LIKE else None
    return {"company": company, "fuel": fuel, "seats": seats, "horsepower": hp,
            "top_speed_kmh": speed, "accel_0_100_s": accel, "engine_cc": cc, "battery_kwh": kwh}


def spec_summary(s):
    parts = [f"{s['horsepower']} hp", f"{s['top_speed_kmh']} km/h", f"0-100 in {s['accel_0_100_s']} s", f"{s['seats']} seats"]
    if s["engine_cc"]:
        parts.append(f"{s['engine_cc']:,} cc")
    if s["battery_kwh"]:
        parts.append(f"{s['battery_kwh']:g} kWh")
    return " · ".join(parts)


st.title("🚗 Car Price Predictor")
st.caption("Estimate a car's price (USD) from its specs. Trained on the 2025 cars dataset.")

tab_predict, tab_compare = st.tabs(["Predict", "Compare two cars"])

# ---------- Predict ----------
with tab_predict:
    spec = car_inputs("single")
    price = predict_price(model, spec)
    st.metric("Estimated price", f"${price:,.0f}")
    st.caption(f"Typical error is about ±{ERR:.0%}, so the likely range is "
               f"${price*(1-ERR):,.0f} – ${price*(1+ERR):,.0f}.")

    st.subheader("Price vs horsepower")
    st.pyplot(price_vs_hp_figure(model, data, spec, price))
    st.caption("The blue line shows how the model's estimate changes if only the horsepower changes "
               "(everything else held fixed), shown up to 750 hp where the data is dense. Grey dots are real cars from the dataset.")

# ---------- Compare ----------
with tab_compare:
    st.markdown("**Car A**")
    spec_a = car_inputs("a", {"company": "Toyota", "fuel": "Petrol", "horsepower": 150, "top_speed_kmh": 200,
                              "accel_0_100_s": 8.5, "engine_cc": 1800})
    st.markdown("**Car B**")
    spec_b = car_inputs("b", {"company": "Tesla", "fuel": "Electric", "horsepower": 450, "top_speed_kmh": 250,
                              "accel_0_100_s": 3.8, "battery_kwh": 80.0})
    pa, pb = predict_price(model, spec_a), predict_price(model, spec_b)

    st.divider()
    m1, m2 = st.columns(2)
    m1.metric("Car A", f"${pa:,.0f}")
    m2.metric("Car B", f"${pb:,.0f}", delta=f"{pb - pa:+,.0f} vs A", delta_color="off")
    cheaper, dearer = ("A", "B") if pa < pb else ("B", "A")
    ratio = max(pa, pb) / min(pa, pb)
    if ratio < 1 + ERR:
        st.info("The two estimates are within the model's typical error, so treat them as about the same price.")
    else:
        st.write(f"Car {dearer} is estimated at **{ratio:.1f}×** the price of Car {cheaper}.")

    st.table(pd.DataFrame({
        "Car A": [spec_a["company"], spec_a["fuel"], spec_summary(spec_a), f"${pa:,.0f}"],
        "Car B": [spec_b["company"], spec_b["fuel"], spec_summary(spec_b), f"${pb:,.0f}"],
    }, index=["Company", "Fuel", "Specs", "Estimated price"]))
    st.pyplot(compare_figure(model, data, spec_a, pa, spec_b, pb))
