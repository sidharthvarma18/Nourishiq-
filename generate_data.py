import pandas as pd
import numpy as np

np.random.seed(42)
N = 2000

# --- Demographics ---
age = np.random.choice(
    [*np.random.randint(15,20,int(N*0.15)),
     *np.random.randint(20,35,int(N*0.40)),
     *np.random.randint(35,55,int(N*0.30)),
     *np.random.randint(55,75,int(N*0.15))], N, replace=False
)
age_group = pd.cut(age, bins=[0,19,34,54,100],
                   labels=["Teen","Young Adult","Middle Aged","Senior"])

gender = np.random.choice(["Male","Female","Non-binary","Prefer not to say"],
                           N, p=[0.48,0.47,0.03,0.02])

city_tier = np.random.choice(["Tier 1","Tier 2","Tier 3"],
                              N, p=[0.40,0.35,0.25])

occupation = np.random.choice(
    ["Student","Salaried (Private)","Salaried (Government)",
     "Self-employed","Homemaker","Retired"],
    N, p=[0.22,0.35,0.10,0.18,0.10,0.05])

income_map = {"Student":1,"Homemaker":1,"Retired":2,
              "Salaried (Government)":3,"Self-employed":3,"Salaried (Private)":4}
income_base = np.array([income_map[o] for o in occupation])
income_band = np.array([
    np.random.choice(
        ["Below ₹15,000","₹15,000–30,000","₹30,000–60,000",
         "₹60,000–1,00,000","Above ₹1,00,000"],
        p=([0.5,0.3,0.15,0.04,0.01] if b==1 else
           [0.1,0.4,0.35,0.12,0.03] if b==2 else
           [0.05,0.2,0.45,0.25,0.05] if b==3 else
           [0.02,0.1,0.35,0.35,0.18])
    ) for b in income_base
])

height = np.round(np.random.normal(165, 10, N)).astype(int)
height = np.clip(height, 140, 200)
weight = np.round(np.random.normal(68, 14, N)).astype(int)
weight = np.clip(weight, 35, 140)
bmi = np.round(weight / (height/100)**2, 1)

# --- Health Profile ---
health_goal = np.random.choice(
    ["Lose weight","Gain muscle","Improve stamina",
     "Manage a health condition","General wellness","Improve diet quality"],
    N, p=[0.30,0.22,0.15,0.13,0.12,0.08])

activity_level = np.random.choice(
    ["Sedentary","Lightly active","Moderately active","Very active","Athlete"],
    N, p=[0.25,0.30,0.25,0.15,0.05])

diet_pref = np.random.choice(
    ["Vegetarian","Non-vegetarian","Vegan","Eggetarian","Jain","No preference"],
    N, p=[0.35,0.30,0.05,0.12,0.05,0.13])

allergies = np.random.choice(
    ["None","Lactose intolerant","Gluten intolerant",
     "Nut allergy","Seafood allergy","Multiple allergies"],
    N, p=[0.55,0.15,0.10,0.08,0.07,0.05])

health_conditions = np.random.choice(
    ["None","Diabetes","Hypertension","PCOD","Thyroid","Obesity","Other"],
    N, p=[0.50,0.15,0.12,0.08,0.07,0.05,0.03])

# --- Lifestyle ---
meals_per_day = np.random.choice([1,2,3,4,5], N, p=[0.05,0.15,0.45,0.25,0.10])
eats_out = np.random.choice(
    ["Never","1–2 times/week","3–4 times/week","Daily"],
    N, p=[0.15,0.45,0.28,0.12])
sleep_hours = np.random.choice([4,5,6,7,8,9,10], N,
                                p=[0.04,0.10,0.22,0.30,0.22,0.08,0.04])
water_intake = np.random.choice(
    ["Less than 1L","1–2L","2–3L","More than 3L"],
    N, p=[0.15,0.40,0.32,0.13])

# --- Tech & Trust ---
smartphone_use = np.random.choice(
    ["Less than 1 hr","1–3 hrs","3–5 hrs","More than 5 hrs"],
    N, p=[0.05,0.25,0.38,0.32])
used_health_app = np.random.choice(["Yes","No"], N, p=[0.45,0.55])
app_stopped_reason = np.where(
    used_health_app=="Yes",
    np.random.choice(
        ["Lost interest","Didn't trust it","Too complicated",
         "Found it useless","Still using"],
        N, p=[0.28,0.18,0.15,0.14,0.25]),
    "Never used")
data_comfort = np.random.choice(
    ["Very comfortable","Comfortable with limits",
     "Uncomfortable","Won't share"],
    N, p=[0.20,0.45,0.25,0.10])
health_influencer = np.random.choice(
    ["Doctor","Family","Social media","Friends","Self-research"],
    N, p=[0.28,0.22,0.20,0.15,0.15])
discovery_channel = np.random.choice(
    ["Instagram/YouTube","Doctor recommendation",
     "Friend/family","Google search","Influencer"],
    N, p=[0.30,0.20,0.22,0.18,0.10])

# --- Psychographics ---
health_motivation = np.random.choice(
    ["Fear of disease","Look better","Feel energetic",
     "Social pressure","Doctor's advice"],
    N, p=[0.22,0.28,0.25,0.10,0.15])
health_personality = np.random.choice(
    ["Research obsessively","Need someone to guide me",
     "Know what to do but lack discipline","Don't think about it much"],
    N, p=[0.18,0.30,0.35,0.17])
diet_break_response = np.random.choice(
    ["Give up entirely","Feel guilty but restart",
     "Shrug it off","Never happens"],
    N, p=[0.18,0.42,0.28,0.12])

# --- Services Interest (ARM) ---
services = ["BMI & Calorie Tracker","Age-Specific Diet Plans",
            "Hydration Reminders","Workout Routines","Progress Reports",
            "Travel Diet Mode","Recipe Suggestions","Form-Fixing AI"]
service_cols = {}
for s in services:
    prob = 0.65 if s in ["BMI & Calorie Tracker","Age-Specific Diet Plans",
                          "Hydration Reminders"] else 0.50
    service_cols[f"interest_{s.replace(' ','_').replace('&','n').replace('-','_')}"] = \
        np.random.choice(["Yes","No"], N, p=[prob, 1-prob])

meal_plans = ["Indian Regional","Low-carb","High-protein",
              "Diabetic-friendly","Intermittent Fasting","Ayurvedic"]
meal_cols = {}
for m in meal_plans:
    meal_cols[f"meal_{m.replace(' ','_').replace('-','_')}"] = \
        np.random.choice(["Yes","No"], N, p=[0.50, 0.50])

# --- Spending & Pricing ---
paid_before = np.random.choice(["Yes","No"], N, p=[0.38,0.62])
pricing_model = np.random.choice(
    ["One-time payment","Monthly subscription",
     "Pay-per-feature","Freemium","Family plan"],
    N, p=[0.15,0.35,0.10,0.30,0.10])
income_val = np.array([
    {"Below ₹15,000":10000,"₹15,000–30,000":22000,
     "₹30,000–60,000":45000,"₹60,000–1,00,000":80000,
     "Above ₹1,00,000":130000}[i] for i in income_band])

# Realistic budget with heavy noise
base_budget = (
    income_val * 0.012
    + (age - 25) * 4
    + np.where(paid_before=="Yes", 300, 0)
    + np.where(city_tier=="Tier 1", 200,
               np.where(city_tier=="Tier 2", 100, 0))
)
lifestyle_factor = np.random.uniform(0.7, 1.4, N)
noise = np.random.normal(0, 350, N)
shocks = np.random.choice([0, 800, -400], N, p=[0.75, 0.15, 0.10])
monthly_budget = np.round(np.clip(
    base_budget * lifestyle_factor + noise + shocks, 100, 5000), -1)

willingness_to_pay = np.random.choice(
    ["Below ₹100","₹100–300","₹300–500","₹500–1000","Above ₹1000"],
    N, p=[0.15,0.30,0.28,0.18,0.09])
past_health_spend = np.random.choice(
    ["₹0","₹1–500","₹500–2,000","₹2,000–5,000","₹5,000+"],
    N, p=[0.20,0.30,0.28,0.15,0.07])

# --- Family & Social ---
household_members = np.random.choice(["Yes, several","Yes, one","No","Not sure"],
                                      N, p=[0.22,0.28,0.35,0.15])
nps = np.random.choice([1,2,3,4,5], N, p=[0.05,0.10,0.25,0.35,0.25])

# --- Target: Sign-up Intent ---
# Convert to numpy properly
age_group_np = age_group.to_numpy()
health_goal_np = np.array(health_goal)
activity_np = np.array(activity_level)
data_comfort_np = np.array(data_comfort)
used_app_np = np.array(used_health_app)
paid_np = np.array(paid_before)

score = (
    np.isin(health_goal_np, ["Lose weight","Gain muscle"]).astype(int) * 2
    + np.isin(activity_np, ["Moderately active","Very active","Athlete"]).astype(int)
    + np.isin(data_comfort_np, ["Very comfortable","Comfortable with limits"]).astype(int)
    + (used_app_np == "Yes").astype(int)
    + (paid_np == "Yes").astype(int) * 2
    + (nps >= 4).astype(int)
    + np.random.randint(0, 3, N)
)

signup_intent = np.where(score >= 8, "Highly Likely",
                np.where(score >= 5, "Neutral", "Unlikely"))

# Add 3% noise
noise_mask = np.random.choice([True,False], N, p=[0.03,0.97])
signup_intent[noise_mask] = np.random.choice(
    ["Highly Likely","Neutral","Unlikely"], noise_mask.sum())

# --- Assemble DataFrame ---
df = pd.DataFrame({
    "age": age, "age_group": age_group_np, "gender": gender,
    "city_tier": city_tier, "occupation": occupation, "income_band": income_band,
    "height_cm": height, "weight_kg": weight, "bmi": bmi,
    "health_goal": health_goal_np, "activity_level": activity_np,
    "diet_preference": diet_pref, "allergies": allergies,
    "health_conditions": health_conditions, "meals_per_day": meals_per_day,
    "eats_out_frequency": eats_out, "sleep_hours": sleep_hours,
    "water_intake": water_intake, "smartphone_use_daily": smartphone_use,
    "used_health_app_before": used_app_np,
    "app_stopped_reason": app_stopped_reason,
    "data_sharing_comfort": data_comfort_np,
    "health_decision_influencer": health_influencer,
    "discovery_channel": discovery_channel,
    "health_motivation": health_motivation,
    "health_personality": health_personality,
    "diet_break_response": diet_break_response,
    **service_cols, **meal_cols,
    "paid_for_wellness_before": paid_np,
    "preferred_pricing_model": pricing_model,
    "monthly_budget_inr": monthly_budget,
    "willingness_to_pay": willingness_to_pay,
    "past_3month_health_spend": past_health_spend,
    "household_fitness_interest": household_members,
    "nps_score": nps,
    "signup_intent": signup_intent
})

# Introduce outliers
outlier_idx = np.random.choice(df.index, int(N*0.02), replace=False)
df.loc[outlier_idx[:10], "bmi"] = np.random.choice([10,50,55], 10)
df.loc[outlier_idx[10:20], "monthly_budget_inr"] = np.random.choice([5,8000,9000], 10)
df.loc[outlier_idx[20:], "age"] = np.random.choice([5,95,100], len(outlier_idx[20:]))

df.to_csv("survey_data.csv", index=False)
print(f"Dataset generated: {df.shape[0]} rows, {df.shape[1]} columns")
print(df["signup_intent"].value_counts())
