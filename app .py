
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from lifelines import KaplanMeierFitter, CoxPHFitter
from lifelines.statistics import (
    multivariate_logrank_test,
    proportional_hazard_test
)

st.set_page_config(
    page_title="Customer Leaving and Value | Group 17",
    layout="wide"
)

# -----------------------------
# HEADER
# -----------------------------

for photo in ("photo.jpg", "photo.jpeg", "photo.png"):
    if os.path.exists(photo):
        st.image(photo, use_container_width=True)
        break

st.markdown("""
<div style="background:#0f4c5c;color:white;
padding:24px;border-radius:8px">
<h2 style="color:white;margin:0">
Customer Leaving and Customer Value
</h2>
<p style="margin:8px 0 0">
<b>Group 17:</b> Muhammad Uzair,
Muhammad Hamza Shahid, Muhammad Ismail
</p>
</div>
""", unsafe_allow_html=True)


# -----------------------------
# DEMO DATA
# -----------------------------

@st.cache_data
def demo_data(n=2000):
    r = np.random.default_rng(42)

    contract = r.choice(
        ["Month-to-month", "One year", "Two year"],
        n, p=[.55, .22, .23]
    )

    internet = r.choice(
        ["DSL", "Fiber optic", "No"],
        n, p=[.35, .45, .20]
    )

    charges = (
        np.where(
            internet == "Fiber optic", 85,
            np.where(internet == "DSL", 58, 21)
        ) + r.normal(0, 9, n)
    )

    base = pd.Series(contract).map({
        "Month-to-month": 35,
        "One year": 110,
        "Two year": 260
    }).to_numpy()

    t = r.exponential(
        base * np.exp(-0.01 * (charges - 65))
    )

    c = r.uniform(1, 72, n)

    return pd.DataFrame({
        "tenure": np.ceil(np.minimum(t, c)).astype(int),
        "Churn": np.where(t <= c, "Yes", "No"),
        "Contract": contract,
        "InternetService": internet,
        "MonthlyCharges": charges.round(2),
        "SeniorCitizen": r.binomial(1, .16, n)
    })


# -----------------------------
# DATA SETTINGS
# -----------------------------

st.sidebar.header("Data and Settings")

file = st.sidebar.file_uploader(
    "Upload Customer Data (CSV)",
    type="csv"
)

margin = st.sidebar.slider(
    "Profit Percentage (Margin)",
    5, 80, 30
) / 100

annual = st.sidebar.slider(
    "Yearly Discount Rate",
    0, 30, 10
) / 100

if file:
    raw = pd.read_csv(file)

else:
    url = (
        "https://raw.githubusercontent.com/"
        "IBM/telco-customer-churn-on-icp4d/"
        "master/data/Telco-Customer-Churn.csv"
    )

    try:
        raw = st.cache_data(pd.read_csv)(url)
        st.success("Customer data loaded successfully.")

    except Exception:
        raw = demo_data()
        st.warning(
            "Demo data is being used. "
            "These are simulated customers, not real results."
        )


# -----------------------------
# DATA PREPARATION
# -----------------------------

predictors = [
    "Contract",
    "InternetService",
    "MonthlyCharges",
    "SeniorCitizen"
]

needed = ["tenure", "Churn"] + predictors

missing = [c for c in needed if c not in raw.columns]

if missing:
    st.error(f"Missing columns in customer data: {missing}")
    st.stop()

df = raw[needed].dropna()
df = df[df["tenure"] > 0].copy()

# 1 = customer left, 0 = customer did not leave
df["event"] = (df["Churn"] == "Yes").astype(int)


# -----------------------------
# EASY DISPLAY NAMES
# -----------------------------

tabs = st.tabs([
    "Customer Overview",
    "Customer Staying",
    "Leaving Risk (Cox Model)",
    "Customer Value",
    "Important Notes",
    "Check a Customer"
])


# -----------------------------
# TAB 1: CUSTOMER OVERVIEW
# -----------------------------

with tabs[0]:

    a, b, c = st.columns(3)

    a.metric("Total Customers", f"{len(df):,}")

    b.metric(
        "Customers Who Left",
        f"{df.event.mean():.1%}"
    )

    c.metric(
        "Rows Removed",
        f"{len(raw) - len(df):,}"
    )

    st.caption(
        "Customer records with missing information "
        "or zero months have been removed."
    )

    st.subheader("Customer Information")

    display = df.copy()

    display["SeniorCitizen"] = (
        display["SeniorCitizen"].map({
            0: "No",
            1: "Yes"
        })
    )

    display["Customer Left"] = display["event"].map({
        0: "No",
        1: "Yes"
    })

    display = display.rename(columns={
        "tenure": "Customer Time (Months)",
        "MonthlyCharges": "Monthly Bill",
        "SeniorCitizen": "Older Customer",
        "Contract": "Contract Type",
        "InternetService": "Internet Type"
    })

    display = display.drop(columns=["Churn", "event"])

    st.dataframe(display.head(20), use_container_width=True)

    st.subheader("Average and Other Customer Details")

    summary = df[["tenure", "MonthlyCharges"]].describe().T

    summary = summary.rename(columns={
        "count": "Total Records",
        "mean": "Average",
        "std": "Data Variation",
        "min": "Lowest Value",
        "25%": "25% of Customers",
        "50%": "Middle Value",
        "75%": "75% of Customers",
        "max": "Highest Value"
    })

    summary = summary.rename(index={
        "tenure": "Customer Time (Months)",
        "MonthlyCharges": "Monthly Bill"
    })

    st.dataframe(summary, use_container_width=True)

    st.metric(
        "Older Customers",
        f"{df.SeniorCitizen.mean():.1%}"
    )

    st.metric(
        "Customers Who Left",
        f"{df.event.mean():.1%}"
    )

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))

    ax[0].hist(df.tenure, bins=30)
    ax[0].set(
        title="Time with Company",
        xlabel="Months",
        ylabel="Customers"
    )

    df.boxplot(
        column="MonthlyCharges",
        by="event",
        ax=ax[1]
    )

    ax[1].set(
        title="Monthly Bill Comparison",
        xlabel="0 = Stayed, 1 = Left"
    )

    fig.suptitle("")
    st.pyplot(fig)


# -----------------------------
# TAB 2: CUSTOMER STAYING
# -----------------------------

with tabs[1]:

    st.subheader("How Long Customers Stay")

    group = st.selectbox(
        "Compare Customers By",
        ["Contract", "InternetService", "SeniorCitizen"]
    )

    fig, ax = plt.subplots(figsize=(9, 4.5))

    for name, g in df.groupby(group):

        label = str(name)

        if group == "SeniorCitizen":
            label = "Older Customer" if name == 1 else "Other Customer"

        if group == "InternetService":
            label = {
                "Fiber optic": "Fiber Internet",
                "DSL": "Telephone Line Internet",
                "No": "No Internet Service"
            }.get(name, label)

        KaplanMeierFitter().fit(
            g.tenure,
            g.event,
            label=label
        ).plot_survival_function(ax=ax)

    ax.set(
        xlabel="Months with Company",
        ylabel="Chance of Staying",
        ylim=(0, 1)
    )

    st.pyplot(fig)

    p = multivariate_logrank_test(
        df.tenure,
        df[group],
        df.event
    ).p_value

    st.write(f"**Result Check (p-value):** {p:.4g}")

    st.caption(
        "This test compares how long different customer "
        "groups stay with the company."
    )

    if p < .05:
        st.info(
            "The groups show a statistically meaningful difference."
        )
    else:
        st.info(
            "There is not enough evidence of a difference "
            "between the groups."
        )


# -----------------------------
# TAB 3: COX MODEL
# -----------------------------

with tabs[2]:

    st.subheader("Compare Customer Leaving Models")

    X = pd.get_dummies(
        df[predictors],
        columns=["Contract", "InternetService"],
        drop_first=True,
        dtype=float
    )

    data = X.join(df[["tenure", "event"]]).sample(
        frac=1,
        random_state=42
    )

    n = len(data)

    train = data.iloc[:int(.6*n)]
    valid = data.iloc[int(.6*n):int(.8*n)]
    test = data.iloc[int(.8*n):]

    try:

        small_cols = [
            "MonthlyCharges",
            "SeniorCitizen",
            "tenure",
            "event"
        ]

        small = CoxPHFitter().fit(
            train[small_cols],
            "tenure",
            "event"
        )

        full = CoxPHFitter().fit(
            train,
            "tenure",
            "event"
        )

        st.subheader("Model Performance Comparison")

        comparison = pd.DataFrame({
            "Model Type": [
                "Basic Model",
                "Full Model"
            ],

            "How Well Model Ranks Customers": [
                m.score(
                    valid,
                    scoring_method="concordance_index"
                )
                for m in (small, full)
            ],

            "Model Fit Score (AIC)": [
                small.AIC_partial_,
                full.AIC_partial_
            ]
        })

        st.dataframe(
            comparison,
            use_container_width=True
        )

        test_score = full.score(
            test,
            scoring_method="concordance_index"
        )

        st.metric(
            "Test Performance (C-index)",
            f"{test_score:.3f}"
        )

        st.caption(
            "C-index: 0.5 means random ranking; "
            "1.0 means perfect ranking."
        )

        st.subheader("Customer Leaving Risk")

        res = full.summary[[
            "coef",
            "se(coef)",
            "exp(coef)",
            "exp(coef) lower 95%",
            "exp(coef) upper 95%",
            "p"
        ]].copy()

        res = res.rename(columns={
            "coef": "Effect on Risk",
            "se(coef)": "Estimate Uncertainty",
            "exp(coef)": "Risk Ratio (HR)",
            "exp(coef) lower 95%": "Lowest Risk Range",
            "exp(coef) upper 95%": "Highest Risk Range",
            "p": "Result Check (p-value)"
        })

        res.index = [
            name.replace(
                "InternetService_Fiber optic",
                "Fiber Internet"
            ).replace(
                "InternetService_No",
                "No Internet Service"
            ).replace(
                "Contract_One year",
                "One-Year Contract"
            ).replace(
                "Contract_Two year",
                "Two-Year Contract"
            ).replace(
                "MonthlyCharges",
                "Monthly Bill"
            ).replace(
                "SeniorCitizen",
                "Older Customer"
            )
            for name in res.index
        ]

        st.dataframe(
            res,
            use_container_width=True
        )

        st.caption(
            "Risk Ratio above 1 means higher leaving risk. "
            "Below 1 means lower leaving risk, compared "
            "with the reference group."
        )

        st.subheader("Risk Comparison Graph")

        plot_data = full.summary.copy()

        labels = [
            name.replace("InternetService_Fiber optic", "Fiber Internet")
            .replace("InternetService_No", "No Internet Service")
            .replace("Contract_One year", "One-Year Contract")
            .replace("Contract_Two year", "Two-Year Contract")
            .replace("MonthlyCharges", "Monthly Bill")
            .replace("SeniorCitizen", "Older Customer")
            for name in plot_data.index
        ]

        fig, ax = plt.subplots(figsize=(9, 4.5))

        hr = plot_data["exp(coef)"].to_numpy()
        low = plot_data["exp(coef) lower 95%"].to_numpy()
        high = plot_data["exp(coef) upper 95%"].to_numpy()

        y = np.arange(len(labels))

        ax.errorbar(
            hr, y,
            xerr=[
                np.maximum(hr - low, 0),
                np.maximum(high - hr, 0)
            ],
            fmt="s",
            capsize=4
        )

        ax.axvline(1, linestyle="--", color="gray")

        ax.set_yticks(y)
        ax.set_yticklabels(labels)
        ax.set_xlabel("Risk Ratio (95% Range)")
        ax.set_title("Customer Leaving Risk Comparison")

        st.pyplot(fig)

        st.caption(
            "Values above 1 show higher leaving risk. "
            "Values below 1 show lower leaving risk."
        )

        st.subheader("Model Assumption Check")

        ph = proportional_hazard_test(
            full,
            train,
            time_transform="rank"
        ).summary.copy()

        ph = ph.rename(columns={
            "p": "Result Check (p-value)",
            "test_statistic": "Test Result",
            "-log2(p)": "Evidence Strength"
        })

        ph.index = [
            name.replace("InternetService_Fiber optic", "Fiber Internet")
            .replace("InternetService_No", "No Internet Service")
            .replace("Contract_One year", "One-Year Contract")
            .replace("Contract_Two year", "Two-Year Contract")
            .replace("MonthlyCharges", "Monthly Bill")
            .replace("SeniorCitizen", "Older Customer")
            for name in ph.index
        ]

        st.dataframe(
            ph,
            use_container_width=True
        )

        st.caption(
            "A p-value below 0.05 suggests that the "
            "Cox model assumption may not hold for that factor."
        )

    except Exception as e:
        st.error(f"The customer risk model could not be fitted: {e}")


# -----------------------------
# TAB 4: CUSTOMER VALUE
# -----------------------------

with tabs[3]:

    st.subheader("Customer Total Value")

    horizon = st.slider(
        "Months to Look Ahead",
        12, 72, 36
    )

    d = (1 + annual) ** (1/12) - 1

    months = np.arange(1, horizon + 1)

    def clv(g, mg, rate):

        s = KaplanMeierFitter().fit(
            g.tenure,
            g.event
        ).survival_function_at_times(
            months
        ).to_numpy()

        return float(
            np.sum(
                g.MonthlyCharges.mean()
                * mg * s / (1 + rate) ** months
            )
        )

    table = pd.DataFrame([
        {
            "Contract Type": k,
            "Total Customers": len(g),
            "Customer Total Value": round(
                clv(g, margin, d), 2
            )
        }
        for k, g in df.groupby("Contract")
    ])

    st.dataframe(
        table,
        use_container_width=True
    )

    st.bar_chart(
        table.set_index("Contract Type")[
            "Customer Total Value"
        ]
    )

    st.subheader("How Assumptions Change Customer Value")

    sensitivity = pd.DataFrame(
        {
            f"Discount {int(r*100)}%": [
                round(
                    clv(df, m, (1+r)**(1/12)-1),
                    2
                )
                for m in (.2, .3, .4)
            ]
            for r in (0, .1, .2)
        },
        index=[
            "Profit Margin 20%",
            "Profit Margin 30%",
            "Profit Margin 40%"
        ]
    )

    st.dataframe(
        sensitivity,
        use_container_width=True
    )

    if horizon > df.tenure.max():
        st.info(
            "Some future months are beyond the observed "
            "customer data. Results for those months "
            "depend on model assumptions."
        )


# -----------------------------
# TAB 5: IMPORTANT NOTES
# -----------------------------

with tabs[4]:

    st.subheader("Important Things to Know")

    st.markdown("""
    - These results show relationships, not proof that
      something directly causes a customer to leave.

    - Customer value is estimated using average monthly
      bills and the profit percentage selected.

    - Results may be different for other companies
      and countries.

    - Customer information should remain private.

    - Offers should be fair to all customer groups.
    """)


# -----------------------------
# TAB 6: CHECK A CUSTOMER
# -----------------------------

with tabs[5]:

    st.subheader("Check One Customer")

    contract = st.selectbox(
        "Contract Type",
        sorted(df.Contract.unique())
    )

    net = st.selectbox(
        "Internet Type",
        sorted(df.InternetService.unique())
    )

    charge = st.number_input(
        "Monthly Bill",
        min_value=0.0,
        value=70.0
    )

    senior = st.checkbox("Is this an older customer?")

    if st.button("Check Customer"):

        row = pd.DataFrame(
            0.0,
            index=[0],
            columns=X.columns
        )

        row["MonthlyCharges"] = charge
        row["SeniorCitizen"] = float(senior)

        for col in (
            f"Contract_{contract}",
            f"InternetService_{net}"
        ):

            if col in row.columns:
                row[col] = 1.0

        try:

            s = full.predict_survival_function(
                row,
                times=months
            ).iloc[:, 0].to_numpy()

            value = np.sum(
                charge * margin * s / (1 + d) ** months
            )

            a, b = st.columns(2)

            a.metric(
                f"Chance of Staying for {horizon} Months",
                f"{s[-1]:.0%}"
            )

            b.metric(
                "Estimated Customer Value",
                f"{value:,.0f}"
            )

            st.subheader("Chance of Staying Over Time")

            st.line_chart(
                pd.DataFrame(
                    {"Chance of Staying": s},
                    index=months
                )
            )

            st.caption(
                "This is an estimate, not a guarantee. "
                "Results depend on the available customer data."
            )

        except NameError:

            st.error(
                "The model is not ready. "
                "Please check the Cox Model section."
            )
