# ============================================================
# Task 3 – Data Science Assignment
# ============================================================

import pandas as pd

# ============================================================
# PART 1: Create Your Own Dataset
# Theme: Online Course Enrollments
# ============================================================

data = {
    "Course":       ["Python Basics", "Data Science", "Web Dev", "Machine Learning", "SQL Fundamentals",
                     "Deep Learning", "Statistics", "Cloud Computing", "Cybersecurity", "Data Visualization",
                     "NLP", "Computer Vision", "DevOps", "Blockchain", "Mobile Dev"],
    "Students":     [320, 450, 280, 510, 390, 470, 260, 310, 340, 295,
                     410, 380, 270, 190, 350],
    "Rating":       [4.5, 4.8, 4.2, 4.9, 4.3, 4.7, 4.1, 4.4, 4.6, 4.3,
                     4.8, 4.6, 4.0, 3.9, 4.2],
    "Duration_hrs": [20, 35, 30, 50, 25, 60, 28, 40, 32, 22,
                     45, 48, 38, 30, 42],
    "Price_USD":    [49, 89, 69, 129, 59, 149, 55, 99, 79, 65,
                     119, 125, 95, 85, 75]
}

# Custom index: course IDs starting from 101
course_ids = list(range(101, 116))

courses_df = pd.DataFrame(data, index=course_ids)
courses_df.index.name = "CourseID"

print("=" * 55)
print("PART 1: Online Courses Dataset")
print("=" * 55)
print(courses_df)
print(f"\nShape: {courses_df.shape}  ->  {courses_df.shape[0]} rows, {courses_df.shape[1]} columns")


# ============================================================
# PART 2: Titanic Dataset Analysis
# Assumes: df = pd.read_csv("train.csv")
# ============================================================

df = pd.read_csv("train.csv")

print("\n" + "=" * 55)
print("PART 2: Titanic Dataset Analysis")
print("=" * 55)

# ------------------------------------------------------------
# STEP 1: Exploration
# ------------------------------------------------------------
print("\n--- Step 1: Exploration ---\n")

# Shows the first 5 rows - quick visual of the data structure
print(">> df.head()")
print(df.head())
# Reveals: column names, sample values, and data at a glance

print("\n>> df.info()")
df.info()
# Reveals: non-null counts per column, data types, memory usage
# Great for spotting which columns have missing data

print("\n>> df.describe()")
print(df.describe())
# Reveals: count, mean, std, min/max for all numeric columns
# Helps understand distributions and spot outliers (e.g., Fare)

# ------------------------------------------------------------
# STEP 2: Data Cleaning
# ------------------------------------------------------------
print("\n--- Step 2: Data Cleaning ---\n")

# Snapshot of missing values before any changes
print("Missing values BEFORE cleaning:")
print(df.isnull().sum())

# Fill missing 'Age' with median — median is better than mean when outliers exist
df["Age"] = df["Age"].fillna(df["Age"].median())

# Fill missing 'Embarked' with mode — most passengers boarded from 'S' (Southampton)
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

# Drop 'Cabin' — ~77% of values are missing, not salvageable
df = df.drop(columns=["Cabin"])

# Remove any duplicate rows
before_dedup = len(df)
df = df.drop_duplicates()
print(f"\nDuplicates removed: {before_dedup - len(df)}")

# Confirm all missing values are handled
print("\nMissing values AFTER cleaning:")
print(df.isnull().sum())

# ------------------------------------------------------------
# STEP 3: Data Analysis using groupby
# ------------------------------------------------------------
print("\n--- Step 3: Data Analysis ---\n")

# 3a. Survival rate by gender
# 'Survived' is 1 (survived) or 0 (did not) — mean gives the survival rate
survival_by_gender = df.groupby("Sex")["Survived"].mean().round(3)
print("Survival Rate by Gender:")
print(survival_by_gender)
# Insight: females had a much higher survival rate than males

# 3b. Survival rate by passenger class
survival_by_class = df.groupby("Pclass")["Survived"].mean().round(3)
print("\nSurvival Rate by Passenger Class:")
print(survival_by_class)
# Insight: 1st class passengers survived at a much higher rate

# 3c. Average age per passenger class
avg_age_by_class = df.groupby("Pclass")["Age"].mean().round(1)
print("\nAverage Age per Passenger Class:")
print(avg_age_by_class)
# Insight: 1st class passengers tended to be older on average

# 3d. Survival rate by age group
# Create age categories
def categorize_age(age):
    if age < 13:
        return "Child"
    elif age < 18:
        return "Teen"
    elif age < 60:
        return "Adult"
    else:
        return "Senior"

df["AgeGroup"] = df["Age"].apply(categorize_age)

survival_by_age_group = df.groupby("AgeGroup")["Survived"].mean().round(3)
print("\nSurvival Rate by Age Group:")
print(survival_by_age_group)
# Insight: Children had the highest survival rate — "women and children first" policy

# ------------------------------------------------------------
# STEP 4: Filtering
# ------------------------------------------------------------
print("\n--- Step 4: Filtering ---\n")

# 4a. Female passengers who survived
female_survivors = df[(df["Sex"] == "female") & (df["Survived"] == 1)]
print(f"Female survivors: {len(female_survivors)} passengers")
print(female_survivors[["Name", "Age", "Pclass", "Fare"]].head())

# 4b. Children who survived (Age < 18)
child_survivors = df[(df["Age"] < 18) & (df["Survived"] == 1)]
print(f"\nChild survivors (Age < 18): {len(child_survivors)} passengers")
print(child_survivors[["Name", "Age", "Pclass", "Sex"]].head())

# 4c. 1st class passengers — high survival probability
# Filter: Pclass == 1 and Survived == 1
first_class_survivors = df[(df["Pclass"] == 1) & (df["Survived"] == 1)]
print(f"\n1st Class survivors: {len(first_class_survivors)} passengers")
print(first_class_survivors[["Name", "Age", "Sex", "Fare"]].head())

# ------------------------------------------------------------
# STEP 5: Insights
# ------------------------------------------------------------
print("\n--- Step 5: Insights ---\n")

# Calculate key stats to back up the insights
female_rate = df[df["Sex"] == "female"]["Survived"].mean().round(3)
male_rate   = df[df["Sex"] == "male"]["Survived"].mean().round(3)
class1_rate = df[df["Pclass"] == 1]["Survived"].mean().round(3)
class3_rate = df[df["Pclass"] == 3]["Survived"].mean().round(3)
child_rate  = df[df["Age"] < 18]["Survived"].mean().round(3)
adult_rate  = df[(df["Age"] >= 18) & (df["Age"] < 60)]["Survived"].mean().round(3)

# Best combination: female + 1st class
best_combo = df[(df["Sex"] == "female") & (df["Pclass"] == 1)]["Survived"].mean().round(3)

print(f"1. Gender: Females survived at {female_rate*100:.1f}% vs males at {male_rate*100:.1f}%")
print(f"   -> Women were far more likely to survive.")

print(f"\n2. Class: 1st class survived at {class1_rate*100:.1f}% vs 3rd class at {class3_rate*100:.1f}%")
print(f"   -> Passenger class had a major impact. Wealthier passengers had better access to lifeboats.")

print(f"\n3. Age: Children (< 18) survived at {child_rate*100:.1f}% vs adults at {adult_rate*100:.1f}%")
print(f"   -> Children were somewhat prioritized, consistent with 'women and children first'.")

print(f"\n4. Best combination: 1st class female passengers survived at {best_combo*100:.1f}%")
print(f"   -> Being female AND in 1st class gave the highest survival probability.")
