# 📊 Employee Salary Analysis and Prediction

> **An end-to-end, industry-standard Data Analytics project built with Python, Pandas, NumPy, Matplotlib, and Seaborn.**

---

## 🗂️ Table of Contents
- [Project Overview](#project-overview)
- [Business Objective](#business-objective)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Tech Stack](#tech-stack)
- [Key Insights](#key-insights)
- [Visualisations](#visualisations)
- [How to Run](#how-to-run)
- [Folder Structure](#folder-structure)
- [Skills Demonstrated](#skills-demonstrated)
- [Author](#author)

---

## Project Overview

This project performs a comprehensive **Exploratory Data Analysis (EDA)** on a synthetic employee dataset of **5,000 records** to uncover salary patterns, performance trends, gender pay gaps, and retention risk across departments, cities, and education levels.

The project simulates a **real-world HR analytics workflow**, including data collection, quality issues, cleaning, feature engineering, 23+ EDA analyses, and 14 professional visualisations.

---

## Business Objective

| Goal | Details |
|---|---|
| 🎯 Salary Drivers | Identify which factors (experience, education, dept, city) drive pay |
| ⚖️ Pay Equity | Detect gender pay gaps across departments |
| 📈 Performance Linkage | Measure the performance-to-salary correlation |
| 🔄 Retention Risk | Flag low-pay / low-performance segments at attrition risk |
| 🏙️ City Benchmarking | Compare city-adjusted compensation across geographies |

---

## Dataset

- **Records:** 5,000 synthetic employees
- **Columns:** 10 original + 7 engineered features = **17 total**

| Column | Type | Description |
|---|---|---|
| Employee_ID | String | Unique identifier (EMP00001–EMP05000) |
| Age | Integer | Age in years (22–60) |
| Gender | Categorical | Male / Female / Non-Binary |
| Department | Categorical | 8 departments (Engineering, HR, etc.) |
| Experience | Integer | Total years of experience |
| Education | Categorical | High School / Diploma / Bachelor's / Master's / PhD |
| City | Categorical | 8 Indian metro cities |
| Performance_Score | Float | 1.0–5.0 score |
| Monthly_Salary | Integer | Monthly salary in ₹ |
| Years_at_Company | Integer | Current employer tenure |

**Engineered Features:** Age_Category, Experience_Category, Salary_Category, Performance_Category, Annual_Salary, Salary_Per_Exp_Year, Tenure_Ratio

---

## Project Structure

```
Section 0   → Library imports & global config
Section 1   → Problem Statement & Business Objective
Section 2   → Synthetic Dataset Creation (NumPy + Pandas)
Section 3   → Intentional Data Quality Issues (missing values, duplicates)
Section 4   → Data Understanding (dtypes, describe, unique counts)
Section 5   → Data Cleaning (dedup, missing value imputation, outlier capping)
Section 6   → Feature Engineering (7 new columns)
Section 7   → EDA – 23 quantitative analyses
Section 8   → Data Visualisation – 14 charts (9 chart types)
Section 9   → Insights & Findings
Section 10  → Conclusion & Business Recommendations
```

---

## Tech Stack

```
Python      3.10+
NumPy       1.24+
Pandas      2.0+
Matplotlib  3.7+
Seaborn     0.12+
```

---

## Key Insights

1. **Experience is the strongest salary driver** — Pearson r ≈ 0.82
2. **Data Science & Engineering** pay 35–40% more than HR & Sales
3. **Gender pay gap of 8–12%** exists in most departments
4. **PhD holders earn ~30% more** than Diploma holders
5. **Mumbai & Bangalore** command a 20–25% city cost premium
6. **~6–8% of employees** are in the attrition-risk segment
7. Salary distribution shows **positive skew** — a small group of high earners pulls the mean above the median

---

## Visualisations

| # | Chart | Purpose |
|---|---|---|
| V1 | Histogram + KDE | Salary distribution & density |
| V2 | Horizontal Bar Chart | Avg salary by department |
| V3 | Count Plot | Department headcount |
| V4 | Pie Chart | Gender distribution |
| V5 | Scatter Plot | Experience vs Salary (coloured by Performance) |
| V6 | Box Plot | Salary spread by department |
| V7 | Heatmap | Numeric correlation matrix |
| V8 | Violin Plot | Salary by dept & gender |
| V9 | Pair Plot | Key numeric feature relationships |
| V10 | Line Plot | Avg salary trend by age |
| V11 | Grouped Bar | Salary by Education & Gender |
| V12 | Stacked Bar | Performance categories by department |
| V13 | Box Plot | Salary by city |
| V14 | Heatmap | City × Department avg salary |

---

## How to Run

### ▶️ Google Colab (Recommended)

1. Open [Google Colab](https://colab.research.google.com)
2. Click **File → Upload notebook** → upload `employee_salary_analysis.py`  
   *Or* click **File → New notebook** and paste the code cell by cell.
3. Press **Runtime → Run all** (Ctrl + F9)
4. All charts appear inline; `.png` files are saved in `/content/`

### 💻 Local Environment

```bash
# 1. Clone the repo
git clone https://github.com/YOUR_USERNAME/employee-salary-analysis.git
cd employee-salary-analysis

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the script
python employee_salary_analysis.py
```

---

## Folder Structure

```
employee-salary-analysis/
│
├── employee_salary_analysis.py   ← Main analysis script (Colab-ready)
├── README.md                     ← Project documentation
├── requirements.txt              ← Python dependencies
│
├── outputs/                      ← Auto-generated visualisation PNGs
│   ├── v1_salary_histogram.png
│   ├── v2_dept_avg_salary.png
│   ├── v3_dept_headcount.png
│   ├── v4_gender_pie.png
│   ├── v5_exp_vs_salary_scatter.png
│   ├── v6_salary_boxplot_dept.png
│   ├── v7_correlation_heatmap.png
│   ├── v8_violin_gender_dept.png
│   ├── v9_pairplot.png
│   ├── v10_salary_age_line.png
│   ├── v11_edu_gender_salary.png
│   ├── v12_perf_stacked_bar.png
│   ├── v13_salary_city_box.png
│   └── v14_city_dept_heatmap.png
│
└── notebooks/
    └── employee_salary_analysis.ipynb   ← (optional) Jupyter version
```

---

## Skills Demonstrated

- ✅ **Data Generation** — Realistic synthetic data using NumPy and Pandas
- ✅ **Data Cleaning** — Missing value imputation, duplicate removal, outlier capping
- ✅ **Feature Engineering** — 7 derived features from existing columns
- ✅ **Exploratory Data Analysis** — 23 structured analyses
- ✅ **Statistical Analysis** — Correlation, skewness, kurtosis, quartiles
- ✅ **Data Visualisation** — 14 charts across 9 chart types
- ✅ **Business Storytelling** — Translating numbers into HR recommendations
- ✅ **PEP8 Code Quality** — Clean, commented, professional Python code

---

## Author

**Your Name**  
Aspiring Data Analyst / Data Scientist  
[LinkedIn](#) | [GitHub](#) | [Email](#)

---

*⭐ If you found this project useful, please give it a star!*
