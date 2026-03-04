import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn import metrics as mt

# ──────────────────────────────────────────────
# Page config
# ──────────────────────────────────────────────
st.set_page_config(
    page_title="Salary Predictor & Analysis",
    layout="wide",
    page_icon="💰",
)

sns.set_theme(style="whitegrid")

# ──────────────────────────────────────────────
# Load & clean data
# ──────────────────────────────────────────────
@st.cache_data
def load_data():
    df_raw = pd.read_csv("Salary_Data_New.csv")
    raw_count = len(df_raw)
    cleaning_log = []

    # Step 1 — Drop fully empty rows
    df = df_raw.dropna(how="all")
    dropped = raw_count - len(df)
    if dropped:
        cleaning_log.append(f"Fully empty rows removed: **{dropped}**")

    # Step 2 — Drop rows with missing critical values
    before = len(df)
    df = df.dropna(subset=["BasePay", "Gender", "Age"])
    dropped = before - len(df)
    if dropped:
        cleaning_log.append(f"Rows missing BasePay/Gender/Age: **{dropped}**")

    # Step 3 — Coerce numeric columns
    for col in ["Age", "PerfEval", "Seniority", "BasePay", "Bonus"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    before = len(df)
    df = df.dropna(subset=["BasePay"])
    dropped = before - len(df)
    if dropped:
        cleaning_log.append(f"Rows with non-numeric BasePay: **{dropped}**")

    # Add TotalPay column
    df["TotalPay"] = df["BasePay"] + df["Bonus"].fillna(0)

    final_count = len(df)
    total_removed = raw_count - final_count
    cleaning_log.insert(0, f"Original CSV rows: **{raw_count}**")
    cleaning_log.append(f"Total rows removed: **{total_removed}**")
    cleaning_log.append(f"Final clean rows: **{final_count}**")

    return df, cleaning_log

df, cleaning_log = load_data()

# Encoded copy for modelling
@st.cache_data
def encode_data(dataframe):
    df_enc = dataframe.copy()
    df_enc["Gender_enc"] = df_enc["Gender"].map({"Male": 1, "Female": 0})
    edu_map = {"High School": 0, "College": 1, "Masters": 2, "PhD": 3}
    df_enc["Education_enc"] = df_enc["Education"].map(edu_map).fillna(-1).astype(int)

    # Feature engineering: Age × Seniority interaction
    df_enc["Age_x_Seniority"] = df_enc["Age"] * df_enc["Seniority"]

    # One-hot encode Job Title and Department
    job_dummies = pd.get_dummies(df_enc["JobTitle"], prefix="Job")
    dept_dummies = pd.get_dummies(df_enc["Dept"], prefix="Dept")
    df_enc = pd.concat([df_enc, job_dummies, dept_dummies], axis=1)

    job_titles_sorted = sorted(dataframe["JobTitle"].dropna().unique())
    dept_sorted = sorted(dataframe["Dept"].dropna().unique())
    job_cols = [c for c in job_dummies.columns]   # e.g. Job_Manager, Job_Driver, ...
    dept_cols = [c for c in dept_dummies.columns]  # e.g. Dept_Sales, ...

    return df_enc, job_titles_sorted, dept_sorted, job_cols, dept_cols

df_enc, job_titles_sorted, dept_sorted, job_ohe_cols, dept_ohe_cols = encode_data(df)

# ──────────────────────────────────────────────
# Sidebar navigation
# ──────────────────────────────────────────────
st.sidebar.header("💰 Salary Predictor")
st.sidebar.markdown("---")
app_mode = st.sidebar.selectbox(
    "🔎 Select Page",
    ["Introduction", "Visualization", "Prediction"],
)

# ╔══════════════════════════════════════════════╗
# ║  PAGE 1 — INTRODUCTION                      ║
# ╚══════════════════════════════════════════════╝
if app_mode == "Introduction":
    st.title("💰 Employee Salary Predictor & Analysis")
    st.image("png/salary.jpg", use_container_width=True)
    st.markdown("---")

    # ── Business Case ──
    st.subheader("🎯 Business Case")
    st.markdown(
        """
        Salary transparency is one of the most pressing topics in today's workforce.  
        Understanding **what drives compensation** helps:
        - **Employees** negotiate fair pay  
        - **Employers** design equitable compensation structures  
        - **Society** identify and close the **gender pay gap**  

        This app uses a Glassdoor salary dataset to **explore, visualize, 
        and predict salaries** based on factors like gender, age, education, 
        job title, department, seniority, and performance evaluation.
        """
    )

    st.markdown("---")

    # ── Dataset overview ──
    st.subheader("📂 Dataset Overview")
    st.markdown(
        "**Source:** [Kaggle – Glassdoor Gender Pay Gap](https://www.kaggle.com/datasets/nilimajauhari/glassdoor-analyze-gender-pay-gap)"
    )

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Rows", df.shape[0])
    col2.metric("Columns", df.shape[1])
    col3.metric("Features", df.shape[1] - 1)
    col4.metric("Target", "BasePay")

    st.markdown("#### Column Descriptions")
    col_desc = {
        "JobTitle": "Job role (e.g. Software Engineer, Manager, Data Scientist)",
        "Gender": "Male or Female",
        "Age": "Employee age in years",
        "PerfEval": "Performance Evaluation score (1-5 scale)",
        "Education": "Highest education level (High School, College, Masters, PhD)",
        "Dept": "Department (Engineering, Sales, Management, Operations, Administration)",
        "Seniority": "Seniority level at the company (1-5)",
        "BasePay": "Annual base salary in USD",
        "Bonus": "Annual bonus in USD",
        "TotalPay": "BasePay + Bonus (computed column)",
    }
    desc_df = pd.DataFrame(col_desc.items(), columns=["Column", "Description"])
    st.table(desc_df)

    # ── Head / Tail ──
    st.markdown("#### Preview")
    num = st.number_input("Number of rows to display", 5, 20, value=5)
    head_tail = st.radio("View from", ("Head", "Tail"), horizontal=True)
    if head_tail == "Head":
        st.dataframe(df.head(num), use_container_width=True)
    else:
        st.dataframe(df.tail(num), use_container_width=True)

    st.text(f"Shape: {df.shape}")

    # ── Data Cleaning Log ──
    st.markdown("---")
    st.subheader("🧹 Data Cleaning Log")
    st.markdown("The following rows were removed during data preprocessing:")
    for entry in cleaning_log:
        st.markdown(f"- {entry}")

    # ── Statistics ──
    st.markdown("---")
    st.subheader("📊 Descriptive Statistics")
    st.dataframe(df.describe(), use_container_width=True)

    # ── Missing values ──
    st.markdown("---")
    st.subheader("🔍 Missing Values")
    st.markdown(
        "Missing data can **introduce bias** and lead to misleading results."
    )
    dfnull = df.isnull().sum() / len(df) * 100
    totalmiss = dfnull.sum().round(2)
    st.write("Percentage of total missing values:", totalmiss)
    st.write(dfnull)
    if totalmiss <= 30:
        st.success("✅ Data quality looks good — less than 30 % missing values.")
    else:
        st.warning("⚠️ Poor data quality — more than 30 % missing values.")

    # ── Completeness ──
    st.subheader("✅ Data Completeness")
    nonmissing = df.notnull().sum().round(2)
    completeness = round(sum(nonmissing) / (len(df) * len(df.columns)), 2)
    st.write("Completeness ratio:", completeness)
    if completeness >= 0.80:
        st.success("✅ Completeness ratio ≥ 0.80 — good to go!")
    else:
        st.warning("⚠️ Low completeness ratio (< 0.80).")

# ╔══════════════════════════════════════════════╗
# ║  PAGE 2 — VISUALIZATION                     ║
# ╚══════════════════════════════════════════════╝
elif app_mode == "Visualization":
    st.title("📊 Salary Data — Visualizations")
    st.markdown("---")

    tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8 = st.tabs(
        [
            "Gender Gap",
            "Education",
            "Department",
            "Job Title",
            "Performance",
            "Correlation",
            "Bonus Analysis",
            "Percentile",
        ]
    )

    # ── Tab 1: Gender Pay Gap ──
    with tab1:
        st.image("png/gender_gap.png", use_container_width=True)
        st.subheader("💰 Salary Distribution by Gender")

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        sns.boxplot(data=df, x="Gender", y="BasePay", palette="Set2", ax=axes[0])
        axes[0].set_title("Base Pay by Gender", fontsize=14)
        axes[0].set_ylabel("Base Pay (USD)")
        sns.boxplot(data=df, x="Gender", y="Bonus", palette="Set2", ax=axes[1])
        axes[1].set_title("Bonus by Gender", fontsize=14)
        axes[1].set_ylabel("Bonus (USD)")
        plt.tight_layout()
        st.pyplot(fig)

        st.markdown("#### Average Compensation by Gender")
        gender_stats = df.groupby("Gender")[["BasePay", "Bonus", "TotalPay"]].mean().round(0)
        col1, col2 = st.columns(2)
        for i, gender in enumerate(gender_stats.index):
            col = col1 if i == 0 else col2
            col.metric(f"{gender} — Base Pay", f"${gender_stats.loc[gender, 'BasePay']:,.0f}")
            col.metric(f"{gender} — Bonus", f"${gender_stats.loc[gender, 'Bonus']:,.0f}")
            col.metric(f"{gender} — Total Pay", f"${gender_stats.loc[gender, 'TotalPay']:,.0f}")

        if "Male" in gender_stats.index and "Female" in gender_stats.index:
            gap = gender_stats.loc["Male", "TotalPay"] - gender_stats.loc["Female", "TotalPay"]
            gap_pct = (gap / gender_stats.loc["Male", "TotalPay"]) * 100
            if gap > 0:
                st.info(f"📉 **Pay gap:** Males earn on average **${gap:,.0f}** more ({gap_pct:.1f}%) in total compensation.")
            else:
                st.info(f"📈 **Pay gap:** Females earn on average **${abs(gap):,.0f}** more ({abs(gap_pct):.1f}%) in total compensation.")

        # Gender gap by department
        st.markdown("#### Gender Pay Gap by Department")
        dept_gender = df.groupby(["Dept", "Gender"])["BasePay"].mean().unstack()
        fig, ax = plt.subplots(figsize=(10, 5))
        dept_gender.plot.bar(ax=ax, color=["#ff7f7f", "#7f7fff"])
        ax.set_title("Average Base Pay by Department & Gender", fontsize=14)
        ax.set_ylabel("Base Pay (USD)")
        ax.set_xlabel("")
        plt.xticks(rotation=45)
        plt.tight_layout()
        st.pyplot(fig)

        # Gender gap by Job Title (controlling for role)
        st.markdown("#### Gender Pay Gap by Job Title")
        st.markdown("_Controlling for job role — if the gap persists within the same title, it's not caused by job selection._")
        job_gender = df.groupby(["JobTitle", "Gender"])["BasePay"].mean().unstack()
        fig, ax = plt.subplots(figsize=(12, 5))
        job_gender.plot.bar(ax=ax, color=["#ff7f7f", "#7f7fff"])
        ax.set_title("Average Base Pay by Job Title & Gender", fontsize=14)
        ax.set_ylabel("Base Pay (USD)")
        ax.set_xlabel("")
        plt.xticks(rotation=45)
        plt.tight_layout()
        st.pyplot(fig)

        # Gender Population Percentage per Job Title
        st.markdown("#### Gender Population Percentage per Job Title")
        st.markdown("_Showing the male/female representation within each job title._")
        job_gender_counts = df.groupby(["JobTitle", "Gender"]).size().unstack(fill_value=0)
        job_gender_pct = job_gender_counts.div(job_gender_counts.sum(axis=1), axis=0) * 100
        fig, ax = plt.subplots(figsize=(12, 5))
        job_gender_pct.plot.barh(stacked=True, ax=ax, color=["#ff7f7f", "#7f7fff"])
        ax.set_title("Gender Population % per Job Title", fontsize=14)
        ax.set_xlabel("Percentage (%)")
        ax.set_ylabel("")
        ax.legend(title="Gender", loc="lower right")
        # Add percentage labels on bars
        for i, (idx, row) in enumerate(job_gender_pct.iterrows()):
            cumulative = 0
            for gender in job_gender_pct.columns:
                val = row[gender]
                if val > 0:
                    ax.text(cumulative + val / 2, i, f"{val:.1f}%", ha="center", va="center", fontsize=9, fontweight="bold")
                cumulative += val
        plt.tight_layout()
        st.pyplot(fig)

        # Gender gap by Seniority (controlling for experience level)
        st.markdown("#### Gender Pay Gap by Seniority Level")
        st.markdown("_Controlling for seniority — if the gap persists at every level, it's not caused by experience differences._")
        sen_gender = df.groupby(["Seniority", "Gender"])["BasePay"].mean().unstack()
        fig, ax = plt.subplots(figsize=(8, 5))
        sen_gender.plot.bar(ax=ax, color=["#ff7f7f", "#7f7fff"])
        ax.set_title("Average Base Pay by Seniority & Gender", fontsize=14)
        ax.set_ylabel("Base Pay (USD)")
        ax.set_xlabel("Seniority Level")
        plt.tight_layout()
        st.pyplot(fig)

        # Gender gap by Performance (controlling for performance)
        st.markdown("#### Gender Pay Gap by Performance Score")
        st.markdown("_Controlling for performance — if equally-rated employees are paid differently, the gap is not performance-driven._")
        perf_gender_gap = df.groupby(["PerfEval", "Gender"])["BasePay"].mean().unstack()
        fig, ax = plt.subplots(figsize=(8, 5))
        perf_gender_gap.plot.bar(ax=ax, color=["#ff7f7f", "#7f7fff"])
        ax.set_title("Average Base Pay by Performance & Gender", fontsize=14)
        ax.set_ylabel("Base Pay (USD)")
        ax.set_xlabel("Performance Score")
        plt.tight_layout()
        st.pyplot(fig)

        # Summary insight
        st.markdown("---")
        st.markdown("#### 🔎 Causation Check Summary")
        checks = []
        for control_var, label in [("JobTitle", "Job Title"), ("Seniority", "Seniority"), ("PerfEval", "Performance"), ("Dept", "Department")]:
            grouped = df.groupby([control_var, "Gender"])["BasePay"].mean().unstack()
            if "Male" in grouped.columns and "Female" in grouped.columns:
                gaps = grouped["Male"] - grouped["Female"]
                avg_gap = gaps.mean()
                pct_with_gap = (gaps > 0).sum() / len(gaps) * 100
                checks.append({"Controlled For": label, "Avg Gap (M-F)": f"${avg_gap:,.0f}", "% Groups Where Males Earn More": f"{pct_with_gap:.0f}%"})
        checks_df = pd.DataFrame(checks)
        st.table(checks_df)
        st.markdown("_If males consistently earn more **even when controlling** for job title, seniority, performance, and department, the gap is more likely **gender-driven** rather than a confounding variable._")

    # ── Tab 2: Education ──
    with tab2:
        st.subheader("🎓 Salary Distribution by Education Level")
        edu_order = ["High School", "College", "Masters", "PhD"]
        df_edu = df[df["Education"].isin(edu_order)]
        fig, ax = plt.subplots(figsize=(10, 5))
        sns.boxplot(data=df_edu, x="Education", y="BasePay", order=edu_order, palette="coolwarm", ax=ax)
        ax.set_title("Base Pay by Education Level", fontsize=16)
        ax.set_ylabel("Base Pay (USD)")
        st.pyplot(fig)

        st.markdown("#### Average Pay by Education Level")
        edu_avg = df_edu.groupby("Education")[["BasePay", "Bonus"]].mean().reindex(edu_order).round(0)
        cols = st.columns(len(edu_avg))
        for col, (edu, row) in zip(cols, edu_avg.iterrows()):
            col.metric(edu, f"${row['BasePay']:,.0f}")
            col.caption(f"Bonus: ${row['Bonus']:,.0f}")

        # Education vs Gender
        st.markdown("#### Education × Gender")
        fig, ax = plt.subplots(figsize=(10, 5))
        sns.barplot(data=df_edu, x="Education", y="BasePay", hue="Gender", order=edu_order, palette="Set2", ax=ax)
        ax.set_title("Base Pay by Education & Gender", fontsize=14)
        ax.set_ylabel("Base Pay (USD)")
        plt.tight_layout()
        st.pyplot(fig)

    # ── Tab 3: Department ──
    with tab3:
        st.subheader("🏢 Salary by Department")
        fig, ax = plt.subplots(figsize=(10, 5))
        dept_order = df.groupby("Dept")["BasePay"].mean().sort_values().index
        sns.boxplot(data=df, x="Dept", y="BasePay", order=dept_order, palette="viridis", ax=ax)
        ax.set_title("Base Pay Distribution by Department", fontsize=16)
        ax.set_ylabel("Base Pay (USD)")
        plt.xticks(rotation=45)
        plt.tight_layout()
        st.pyplot(fig)

        st.markdown("#### Department Breakdown")
        dept_stats = df.groupby("Dept").agg(
            Employees=("BasePay", "count"),
            AvgBasePay=("BasePay", "mean"),
            AvgBonus=("Bonus", "mean"),
            AvgSeniority=("Seniority", "mean"),
        ).round(0)
        st.dataframe(dept_stats, use_container_width=True)

    # ── Tab 4: Job Title ──
    with tab4:
        st.subheader("👔 Salary by Job Title")
        job_avg = df.groupby("JobTitle")[["BasePay", "Bonus", "TotalPay"]].mean().sort_values("TotalPay", ascending=True).round(0)
        fig, ax = plt.subplots(figsize=(10, 6))
        job_avg["TotalPay"].plot.barh(ax=ax, color=sns.color_palette("viridis", len(job_avg)))
        ax.set_xlabel("Average Total Pay (USD)")
        ax.set_title("Average Total Compensation by Job Title", fontsize=16)
        for i, (val, name) in enumerate(zip(job_avg["TotalPay"].values, job_avg.index)):
            ax.text(val + 500, i, f"${val:,.0f}", va="center", fontsize=9)
        st.pyplot(fig)

        # Job Title x Gender
        st.markdown("#### Job Title × Gender — Base Pay")
        fig, ax = plt.subplots(figsize=(12, 5))
        sns.barplot(data=df, x="JobTitle", y="BasePay", hue="Gender", palette="Set2", ax=ax)
        ax.set_title("Base Pay by Job Title & Gender", fontsize=14)
        ax.set_ylabel("Base Pay (USD)")
        plt.xticks(rotation=45)
        plt.tight_layout()
        st.pyplot(fig)

    # ── Tab 5: Performance ──
    with tab5:
        st.subheader("⭐ Performance Evaluation Impact")

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        sns.boxplot(data=df, x="PerfEval", y="BasePay", palette="YlOrRd", ax=axes[0])
        axes[0].set_title("Base Pay by Performance Score", fontsize=14)
        axes[0].set_ylabel("Base Pay (USD)")
        axes[0].set_xlabel("Performance Evaluation (1-5)")
        sns.boxplot(data=df, x="PerfEval", y="Bonus", palette="YlOrRd", ax=axes[1])
        axes[1].set_title("Bonus by Performance Score", fontsize=14)
        axes[1].set_ylabel("Bonus (USD)")
        axes[1].set_xlabel("Performance Evaluation (1-5)")
        plt.tight_layout()
        st.pyplot(fig)

        st.markdown("#### Performance × Gender — Base Pay")
        perf_gender = df.groupby(["PerfEval", "Gender"])["BasePay"].mean().unstack()
        fig, ax = plt.subplots(figsize=(8, 5))
        perf_gender.plot.bar(ax=ax, color=["#ff7f7f", "#7f7fff"])
        ax.set_title("Avg Base Pay by Performance & Gender", fontsize=14)
        ax.set_ylabel("Base Pay (USD)")
        ax.set_xlabel("Performance Score")
        plt.tight_layout()
        st.pyplot(fig)

        st.markdown("#### Performance × Gender — Avg Bonus")
        perf_gender_bonus = df.groupby(["PerfEval", "Gender"])["Bonus"].mean().unstack()
        fig, ax = plt.subplots(figsize=(8, 5))
        perf_gender_bonus.plot.bar(ax=ax, color=["#ff7f7f", "#7f7fff"])
        ax.set_title("Avg Bonus by Performance & Gender", fontsize=14)
        ax.set_ylabel("Bonus (USD)")
        ax.set_xlabel("Performance Score")
        plt.tight_layout()
        st.pyplot(fig)

        corr_perf = df["BasePay"].corr(df["PerfEval"])
        st.info(f"📊 **Correlation (BasePay ↔ PerfEval):** {corr_perf:.3f}")

    # ── Tab 6: Correlation ──
    with tab6:
        st.subheader("🔥 Correlation Heatmap")
        numeric_cols = df_enc[["Age", "Gender_enc", "Education_enc", "PerfEval", "Seniority", "BasePay", "Bonus", "TotalPay"]]
        fig, ax = plt.subplots(figsize=(10, 7))
        sns.heatmap(numeric_cols.corr(), annot=True, cmap="coolwarm", fmt=".2f", linewidths=0.5, ax=ax)
        ax.set_title("Feature Correlation Matrix", fontsize=16)
        st.pyplot(fig)

        # Scatter: Age vs BasePay
        st.markdown("#### Age vs Base Pay")
        fig, ax = plt.subplots(figsize=(10, 5))
        sns.regplot(data=df, x="Age", y="BasePay", scatter_kws={"alpha": 0.3, "s": 15}, line_kws={"color": "red"}, ax=ax)
        ax.set_title("Base Pay vs Age", fontsize=14)
        ax.set_ylabel("Base Pay (USD)")
        st.pyplot(fig)
        corr_age = df["BasePay"].corr(df["Age"])
        st.info(f"📊 **Correlation (BasePay ↔ Age):** {corr_age:.3f}")

        # Scatter: Seniority vs BasePay
        st.markdown("#### Seniority vs Base Pay")
        fig, ax = plt.subplots(figsize=(10, 5))
        sns.regplot(data=df, x="Seniority", y="BasePay", scatter_kws={"alpha": 0.3, "s": 15}, line_kws={"color": "red"}, ax=ax)
        ax.set_title("Base Pay vs Seniority", fontsize=14)
        ax.set_ylabel("Base Pay (USD)")
        st.pyplot(fig)
        corr_sen = df["BasePay"].corr(df["Seniority"])
        st.info(f"📊 **Correlation (BasePay ↔ Seniority):** {corr_sen:.3f}")

    # ── Tab 7: Bonus Analysis ──
    with tab7:
        st.subheader("🎁 Bonus Analysis")

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        sns.histplot(df["Bonus"], bins=30, kde=True, color="goldenrod", ax=axes[0])
        axes[0].set_title("Bonus Distribution", fontsize=14)
        axes[0].set_xlabel("Bonus (USD)")
        sns.scatterplot(data=df, x="BasePay", y="Bonus", hue="Gender", alpha=0.5, ax=axes[1])
        axes[1].set_title("Bonus vs Base Pay", fontsize=14)
        axes[1].set_xlabel("Base Pay (USD)")
        axes[1].set_ylabel("Bonus (USD)")
        plt.tight_layout()
        st.pyplot(fig)

        # Bonus by department
        st.markdown("#### Average Bonus by Department")
        fig, ax = plt.subplots(figsize=(10, 5))
        dept_bonus = df.groupby("Dept")["Bonus"].mean().sort_values()
        dept_bonus.plot.barh(ax=ax, color=sns.color_palette("viridis", len(dept_bonus)))
        ax.set_xlabel("Average Bonus (USD)")
        ax.set_title("Average Bonus by Department", fontsize=14)
        st.pyplot(fig)

        # Bonus by Job Title
        st.markdown("#### Average Bonus by Job Title")
        fig, ax = plt.subplots(figsize=(10, 5))
        job_bonus = df.groupby("JobTitle")["Bonus"].mean().sort_values()
        job_bonus.plot.barh(ax=ax, color=sns.color_palette("magma", len(job_bonus)))
        ax.set_xlabel("Average Bonus (USD)")
        ax.set_title("Average Bonus by Job Title", fontsize=14)
        st.pyplot(fig)

    # ── Tab 8: Percentile Distribution ──
    with tab8:
        st.subheader("📊 Salary Percentile Distribution")
        st.markdown("Use the slider to explore who earns in the **top or bottom X%** of base pay.")

        p_col1, p_col2 = st.columns([1, 3])
        direction = p_col1.radio("Select group", ["Top", "Bottom"], horizontal=True)
        pct = p_col2.slider(
            f"Show {direction.lower()} X % of earners",
            min_value=5, max_value=95, value=50, step=5,
        )

        if direction == "Top":
            threshold = df["BasePay"].quantile(1 - pct / 100)
            df_pct = df[df["BasePay"] >= threshold]
            label = f"Top {pct}%"
        else:
            threshold = df["BasePay"].quantile(pct / 100)
            df_pct = df[df["BasePay"] <= threshold]
            label = f"Bottom {pct}%"

        st.info(
            f"**{label}** — Base Pay {'≥' if direction == 'Top' else '≤'} "
            f"**${threshold:,.0f}** · **{len(df_pct):,}** employees"
        )

        # 4 pie charts
        ch1, ch2, ch3, ch4 = st.columns(4)

        with ch1:
            st.markdown(f"#### Gender")
            g_counts = df_pct["Gender"].value_counts()
            fig, ax = plt.subplots(figsize=(4, 4))
            ax.pie(g_counts, labels=g_counts.index, autopct="%1.1f%%", startangle=90, colors=sns.color_palette("Set2", len(g_counts)))
            ax.set_title("Gender Split")
            st.pyplot(fig)

        with ch2:
            st.markdown(f"#### Education")
            edu_order = ["High School", "College", "Masters", "PhD"]
            e_counts = df_pct["Education"].value_counts()
            e_counts = e_counts.reindex([e for e in edu_order if e in e_counts.index], fill_value=0)
            fig, ax = plt.subplots(figsize=(4, 4))
            ax.pie(e_counts, labels=e_counts.index, autopct="%1.1f%%", startangle=90, colors=sns.color_palette("coolwarm", len(e_counts)))
            ax.set_title("Education Split")
            st.pyplot(fig)

        with ch3:
            st.markdown(f"#### Department")
            d_counts = df_pct["Dept"].value_counts()
            fig, ax = plt.subplots(figsize=(4, 4))
            ax.pie(d_counts, labels=d_counts.index, autopct="%1.1f%%", startangle=90, colors=sns.color_palette("viridis", len(d_counts)))
            ax.set_title("Dept Split")
            st.pyplot(fig)

        with ch4:
            st.markdown(f"#### Age Group")
            bins = [0, 25, 35, 45, 55, 100]
            labels_age = ["≤25", "26-35", "36-45", "46-55", "55+"]
            df_pct_copy = df_pct.copy()
            df_pct_copy["Age Group"] = pd.cut(df_pct_copy["Age"], bins=bins, labels=labels_age)
            a_counts = df_pct_copy["Age Group"].value_counts().sort_index()
            a_counts = a_counts[a_counts > 0]
            fig, ax = plt.subplots(figsize=(4, 4))
            ax.pie(a_counts, labels=a_counts.index, autopct="%1.1f%%", startangle=90, colors=sns.color_palette("crest", len(a_counts)))
            ax.set_title("Age Distribution")
            st.pyplot(fig)

        # Metrics
        st.markdown("---")
        mc1, mc2, mc3, mc4 = st.columns(4)
        mc1.metric("Avg Age", f"{df_pct['Age'].mean():.1f} yrs")
        mc2.metric("Avg Seniority", f"{df_pct['Seniority'].mean():.1f}")
        mc3.metric("Avg Base Pay", f"${df_pct['BasePay'].mean():,.0f}")
        mc4.metric("Avg Bonus", f"${df_pct['Bonus'].mean():,.0f}")

        # Salary histogram
        st.markdown(f"#### Salary Distribution — {label}")
        fig, ax = plt.subplots(figsize=(10, 4))
        sns.histplot(df_pct["BasePay"], bins=30, kde=True, color="steelblue", ax=ax)
        ax.set_xlabel("Base Pay (USD)")
        ax.set_ylabel("Count")
        ax.set_title(f"Base Pay Histogram — {label}")
        st.pyplot(fig)

# ╔══════════════════════════════════════════════╗
# ║  PAGE 3 — PREDICTION                        ║
# ╚══════════════════════════════════════════════╝
elif app_mode == "Prediction":
    st.title("🔮 Salary Prediction — Linear Regression")
    st.image("png/money_up.png", use_container_width=True)
    st.markdown("---")

    # Prepare feature set — base features (user-selectable)
    base_feature_map = {
        "Age": "Age",
        "Gender (encoded)": "Gender_enc",
        "Education Level (encoded)": "Education_enc",
        "Performance Evaluation": "PerfEval",
        "Seniority": "Seniority",
        "Age × Seniority": "Age_x_Seniority",
        "Job Title (one-hot)": job_ohe_cols,
        "Department (one-hot)": dept_ohe_cols,
    }

    # Sidebar controls
    st.sidebar.markdown("---")
    st.sidebar.subheader("Model Settings")
    train_size = st.sidebar.slider("Training set size", 0.50, 0.90, 0.70, 0.05)
    selected_features = st.sidebar.multiselect(
        "Select features for the model",
        list(base_feature_map.keys()),
        default=list(base_feature_map.keys()),
    )

    predict_target = st.sidebar.radio("🎯 Target Variable", ["BasePay", "TotalPay"])

    if len(selected_features) == 0:
        st.warning("⚠️ Please select at least one feature from the sidebar.")
        st.stop()

    # Expand one-hot groups into individual column names
    feature_cols = []
    for f in selected_features:
        val = base_feature_map[f]
        if isinstance(val, list):
            feature_cols.extend(val)
        else:
            feature_cols.append(val)

    # Prepare X and y
    model_df = df_enc.dropna(subset=[predict_target])
    X = model_df[feature_cols]
    y = model_df[predict_target]

    # Show feature / target preview
    col1, col2 = st.columns(2)
    col1.subheader("Feature Columns (top 10)")
    col1.dataframe(X.head(10), use_container_width=True)
    col2.subheader(f"Target: {predict_target} (top 10)")
    col2.dataframe(y.head(10).to_frame(), use_container_width=True)

    # Train / test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=1 - train_size, random_state=42
    )

    # Fit model
    model = LinearRegression()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    # Results
    st.markdown("---")
    st.subheader("🎯 Model Results")

    r2 = mt.r2_score(y_test, predictions)
    mae = mt.mean_absolute_error(y_test, predictions)
    mse = mt.mean_squared_error(y_test, predictions)
    evs = mt.explained_variance_score(y_test, predictions)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("R² Score", f"{r2:.4f}")
    m2.metric("MAE", f"${mae:,.0f}")
    m3.metric("MSE", f"{mse:,.0f}")
    m4.metric("Explained Variance", f"{evs:.4f}")

    st.write(f"1. The model explains **{evs * 100:.2f} %** of the variance in {predict_target}.")
    st.write(f"2. Mean Absolute Error: **${mae:,.2f}**")
    st.write(f"3. Mean Squared Error: **{mse:,.2f}**")
    st.write(f"4. R² Score: **{r2:.4f}**")

    # Coefficients
    st.markdown("#### 📐 Model Coefficients")
    coef_df = pd.DataFrame(
        {"Feature": feature_cols, "Coefficient": model.coef_}
    ).sort_values("Coefficient", ascending=False)
    st.dataframe(coef_df, use_container_width=True)
    st.write(f"**Intercept:** {model.intercept_:,.2f}")

    # Actual vs Predicted
    st.markdown(f"#### 📈 Actual vs Predicted {predict_target}")
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(y_test, predictions, alpha=0.4, s=20, color="steelblue")
    ax.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "r--", lw=2, label="Perfect prediction")
    ax.set_xlabel(f"Actual {predict_target} (USD)")
    ax.set_ylabel(f"Predicted {predict_target} (USD)")
    ax.set_title(f"Actual vs Predicted {predict_target}")
    ax.legend()
    st.pyplot(fig)

    # Interactive prediction
    st.markdown("---")
    st.subheader("🧮 Predict Your Salary")
    st.markdown("Enter your details below and click **Predict** to get an estimated salary.")

    with st.form("prediction_form"):
        pc1, pc2, pc3 = st.columns(3)
        input_age = pc1.number_input("Age", 18, 65, 30)
        input_gender = pc1.selectbox("Gender", ["Male", "Female"])
        input_job = pc1.selectbox("Job Title", job_titles_sorted)
        input_edu = pc2.selectbox("Education Level", ["High School", "College", "Masters", "PhD"])
        input_perf = pc2.slider("Performance Evaluation", 1, 5, 4)
        input_dept = pc3.selectbox("Department", dept_sorted)
        input_sen = pc3.slider("Seniority", 1, 5, 3)
        submitted = st.form_submit_button("🔮 Predict Salary")

    if submitted:
        gender_val = 1 if input_gender == "Male" else 0
        edu_val = {"High School": 0, "College": 1, "Masters": 2, "PhD": 3}[input_edu]

        # Build full input dict with all possible features
        input_dict = {
            "Age": input_age,
            "Gender_enc": gender_val,
            "Education_enc": edu_val,
            "PerfEval": input_perf,
            "Seniority": input_sen,
            "Age_x_Seniority": input_age * input_sen,
        }
        # One-hot: set selected job/dept to 1, rest to 0
        for col in job_ohe_cols:
            input_dict[col] = 1 if col == f"Job_{input_job}" else 0
        for col in dept_ohe_cols:
            input_dict[col] = 1 if col == f"Dept_{input_dept}" else 0

        input_values = [[input_dict[c] for c in feature_cols]]
        input_df = pd.DataFrame(input_values, columns=feature_cols)

        predicted_salary = model.predict(input_df)[0]
        st.success(f"💰 Estimated {predict_target}: **${predicted_salary:,.0f}**")
        st.markdown(
            f"Based on: **{input_age}** y/o **{input_gender}** **{input_job}** in **{input_dept}** dept, "
            f"**{input_edu}** education, performance **{input_perf}/5**, seniority **{input_sen}/5**."
        )

# ──────────────────────────────────────────────
# Footer
# ──────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "👨‍💻 **Employee Salary Predictor** · Built with Streamlit & Scikit-Learn · "
    "[Dataset source](https://www.kaggle.com/datasets/nilimajauhari/glassdoor-analyze-gender-pay-gap)"
)
