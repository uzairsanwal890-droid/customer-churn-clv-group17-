import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from lifelines import KaplanMeierFitter, CoxPHFitter
from lifelines.statistics import multivariate_logrank_test, proportional_hazard_test

st.set_page_config(page_title="Churn and CLV | Group 17", layout="wide")

st.markdown("""
<div style="background:#0f4c5c;color:#fff;padding:24px;border-radius:8px">
<h2 style="color:#fff;margin:0">Customer Churn and Customer Lifetime Value</h2>
<p style="margin:8px 0 0"><b>Group 17:</b> Muhammad Uzair, Muhammad Hamza Shahid, Muhammad Ismail</p>
<p style="margin:4px 0 0">MNS University of Agriculture, Multan. DS-509 Advanced Statistics. Instructor: Ma'am Sidra</p>
</div>""", unsafe_allow_html=True)

def person(x, y, colour):
    return (f'<circle cx="{x}" cy="{y}" r="16" fill="{colour}"/>'
            f'<rect x="{x-22}" y="{y+20}" width="44" height="46" rx="16" fill="{colour}"/>')


art = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 800 220">'
       '<rect width="800" height="220" rx="12" fill="#eef4f5"/>'
       + "".join(person(x, 80, "#0f4c5c") for x in (70, 140, 210, 280))
       + '<path d="M345 115 H455 M430 92 L458 115 L430 138" stroke="#d1495b" stroke-width="12" fill="none"/>'
       + "".join(person(x, 80, "#d1495b") for x in (530, 600))
       + '<circle cx="710" cy="112" r="46" fill="#f2c811"/>'
       '<text x="710" y="126" font-size="40" font-weight="bold" text-anchor="middle" fill="#13294b">Rs</text>'
       '<g font-size="22" font-family="sans-serif" text-anchor="middle" fill="#13294b">'
       '<text x="175" y="192">Customers stay</text><text x="565" y="192">Some leave</text>'
       '<text x="710" y="192">Value</text></g></svg>')
st.image(art)


@st.cache_data
def demo_data(n=2000):
    """Simulated data for testing the dashboard. Not real customers."""
    r = np.random.default_rng(42)
    contract = r.choice(["Month-to-month", "One year", "Two year"], n, p=[.55, .22, .23])
    internet = r.choice(["DSL", "Fiber optic", "No"], n, p=[.35, .45, .20])
    charges = np.where(internet == "Fiber optic", 85, np.where(internet == "DSL", 58, 21)) + r.normal(0, 9, n)
    base = pd.Series(contract).map({"Month-to-month": 35, "One year": 110, "Two year": 260}).to_numpy()
    t = r.exponential(base * np.exp(-0.01 * (charges - 65)))
    c = r.uniform(1, 72, n)
    return pd.DataFrame({
        "tenure": np.ceil(np.minimum(t, c)).astype(int),
        "Churn": np.where(t <= c, "Yes", "No"),
        "Contract": contract, "InternetService": internet,
        "MonthlyCharges": charges.round(2),
        "SeniorCitizen": r.binomial(1, .16, n)})


st.sidebar.header("Data and settings")
file = st.sidebar.file_uploader("Upload Telco churn CSV", type="csv")
margin = st.sidebar.slider("Profit margin (%)", 5, 80, 30) / 100
annual = st.sidebar.slider("Yearly discount rate (%)", 0, 30, 10) / 100

if file:
    raw = pd.read_csv(file)
else:
    url = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
    try:
        raw = st.cache_data(pd.read_csv)(url)
        st.success("Loaded the IBM Telco customer churn sample dataset.")
    except Exception:
        raw = demo_data()
        st.warning("Download failed. You are seeing SIMULATED demo data. Do not report these results.")

predictors = ["Contract", "InternetService", "MonthlyCharges", "SeniorCitizen"]
needed = ["tenure", "Churn"] + predictors
missing = [c for c in needed if c not in raw.columns]
if missing:
    st.error(f"These columns are missing from the CSV: {missing}")
    st.stop()

df = raw[needed].dropna()
df = df[df["tenure"] > 0].copy()
df["event"] = (df["Churn"] == "Yes").astype(int)

tabs = st.tabs(["Data", "Survival", "Cox model", "Lifetime value", "Limitations", "Check a customer"])

with tabs[0]:
    a, b, c = st.columns(3)
    a.metric("Customers", len(df))
    b.metric("Churned", f"{df.event.mean():.1%}")
    c.metric("Rows removed", len(raw) - len(df))
    st.caption("Rows with missing values or zero tenure are removed. Churn = 'Yes'; 'No' is censored.")
    st.dataframe(df.head(20))
    st.dataframe(df.describe())
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    ax[0].hist(df.tenure, bins=30)
    ax[0].set(title="Tenure (months)", ylabel="Customers")
    df.boxplot(column="MonthlyCharges", by="event", ax=ax[1])
    ax[1].set(title="Monthly charges by churn", xlabel="0 = stayed, 1 = churned")
    fig.suptitle("")
    st.pyplot(fig)

with tabs[1]:
    group = st.selectbox("Compare customers by", ["Contract", "InternetService", "SeniorCitizen"])
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for name, g in df.groupby(group):
        KaplanMeierFitter().fit(g.tenure, g.event, label=str(name)).plot_survival_function(ax=ax)
    ax.set(xlabel="Months", ylabel="Probability of staying", ylim=(0, 1))
    st.pyplot(fig)
    p = multivariate_logrank_test(df.tenure, df[group], df.event).p_value
    st.write(f"**Log-rank test p-value:** {p:.4g}")
    st.write("H0: all groups have the same survival curve. "
             + ("Reject H0 at 5%." if p < .05 else "Not enough evidence to reject H0 at 5%."))

with tabs[2]:
    X = pd.get_dummies(df[predictors], columns=["Contract", "InternetService"],
                       drop_first=True, dtype=float)
    data = X.join(df[["tenure", "event"]]).sample(frac=1, random_state=42)
    n = len(data)
    train, valid, test = data.iloc[:int(.6*n)], data.iloc[int(.6*n):int(.8*n)], data.iloc[int(.8*n):]
    try:
        small_cols = ["MonthlyCharges", "SeniorCitizen", "tenure", "event"]
        small = CoxPHFitter().fit(train[small_cols], "tenure", "event")
        full = CoxPHFitter().fit(train, "tenure", "event")
        st.subheader("Model comparison (validation set)")
        st.dataframe(pd.DataFrame({
            "Model": ["Charges + senior", "All predictors"],
            "Validation C-index": [m.score(valid, scoring_method="concordance_index") for m in (small, full)],
            "Partial AIC (train)": [small.AIC_partial_, full.AIC_partial_]}))
        st.write(f"**Test C-index (all predictors):** "
                 f"{full.score(test, scoring_method='concordance_index'):.3f}  (0.5 = random, 1 = perfect)")
        st.subheader("Hazard ratios")
        res = full.summary[["coef", "se(coef)", "exp(coef)", "exp(coef) lower 95%",
                            "exp(coef) upper 95%", "p"]]
        st.dataframe(res)
        st.caption("exp(coef) above 1 means higher churn risk; below 1 means lower risk.")
        fig, ax = plt.subplots(figsize=(8, 3.5))
        full.plot(ax=ax, hazard_ratios=True)
        st.pyplot(fig)
        st.subheader("Proportional hazards check")
        st.dataframe(proportional_hazard_test(full, train, time_transform="rank").summary)
        st.caption("p below 0.05 suggests the assumption is violated for that variable. Report it.")
    except Exception as e:
        st.error(f"The Cox model could not be fitted: {e}")

with tabs[3]:
    horizon = st.slider("Months to look ahead", 12, 72, 36)
    d = (1 + annual) ** (1/12) - 1
    months = np.arange(1, horizon + 1)

    def clv(g, mg, rate):
        s = KaplanMeierFitter().fit(g.tenure, g.event).survival_function_at_times(months).to_numpy()
        return float(np.sum(g.MonthlyCharges.mean() * mg * s / (1 + rate) ** months))

    table = pd.DataFrame([{"Contract": k, "Customers": len(g), "CLV": round(clv(g, margin, d), 2)}
                          for k, g in df.groupby("Contract")])
    st.dataframe(table)
    st.bar_chart(table.set_index("Contract")["CLV"])
    st.subheader("Sensitivity: overall CLV under different assumptions")
    st.dataframe(pd.DataFrame(
        {f"Discount {int(r*100)}%": [round(clv(df, m, (1+r)**(1/12)-1), 2) for m in (.2, .3, .4)]
         for r in (0, .1, .2)}, index=["Margin 20%", "Margin 30%", "Margin 40%"]))
    if horizon > df.tenure.max():
        st.info("The horizon is longer than the observed data, so later months are extrapolated.")

with tabs[4]:
    st.markdown("""
- These are associations, not proof that a factor causes churn.
- The data has no transaction dates, so CLV uses average monthly charges and an assumed margin.
- Results may not apply to other companies or countries.
- Customer data must stay anonymous, and offers based on it should be fair.
""")

with tabs[5]:
    contract = st.selectbox("Contract", sorted(df.Contract.unique()))
    net = st.selectbox("Internet service", sorted(df.InternetService.unique()))
    charge = st.number_input("Monthly charges (same currency as the data)", 0.0, value=70.0)
    senior = st.checkbox("Senior citizen")
    if st.button("Predict"):
        row = pd.DataFrame(0.0, index=[0], columns=X.columns)
        row["MonthlyCharges"] = charge
        row["SeniorCitizen"] = float(senior)
        for col in (f"Contract_{contract}", f"InternetService_{net}"):
            if col in row.columns:
                row[col] = 1.0
        try:
            s = full.predict_survival_function(row, times=months).iloc[:, 0].to_numpy()
            value = np.sum(charge * margin * s / (1 + d) ** months)
            a, b = st.columns(2)
            a.metric(f"Chance of staying {horizon} months", f"{s[-1]:.0%}")
            b.metric("Expected profit (CLV)", f"{value:,.0f}")
            st.line_chart(pd.DataFrame({"Chance of staying": s}, index=months))
            st.caption("An estimate, not a certainty. Change the months in the Lifetime value tab.")
        except NameError:
            st.error("The model was not fitted. See the Cox model tab.")
