import pandas as pd
import matplotlib.pyplot as plt

# 1. Load the file
df = pd.read_csv("data/PJME_hourly.csv", parse_dates=["Datetime"])

# 2. Time order + date as index
df = df.sort_values("Datetime").set_index("Datetime")

# 3. Remove duplicate hours
df = df[~df.index.duplicated(keep="first")]

# 4. Add missing hours and fill them
df = df.asfreq("h")
print("Missing hours before filling:", df["PJME_MW"].isna().sum())
df["PJME_MW"] = df["PJME_MW"].interpolate()

# 5. Create time features
df["hour"] = df.index.hour
df["day_of_week"] = df.index.dayofweek
df["weekend"] = (df.index.dayofweek >= 5).astype(int)
df["month"] = df.index.month

# 6. Check
print(df.head())
print(df.shape)

# 7. Plots
fig, ax = plt.subplots(2, 1, figsize=(12, 7))
df["PJME_MW"].plot(ax=ax[0], title="All data (2002-2018)")
df["PJME_MW"]["2017-07-01":"2017-07-07"].plot(ax=ax[1], title="One week in July 2017")
plt.tight_layout()
plt.show()