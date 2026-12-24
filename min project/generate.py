import pandas as pd
import numpy as np
from datetime import date, timedelta
from pathlib import Path

# Project directory
BASE_DIR = Path(__file__).resolve().parent

# CSV output location
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = DATA_DIR / "workout_log.csv"

# Reproducible random data
rng = np.random.default_rng(42)

# Weekly workout schedule
workout_schedule = {
    0: [  # Monday
        ("Squat", 3, 8, 40, 0.5, "strength", 0),
        ("Bench Press", 3, 10, 25, 0.25, "strength", 0),
        ("Running", 1, 0, 0, 0, "cardio", 20),
    ],

    2: [  # Wednesday
        ("Deadlift", 3, 6, 50, 0.5, "strength", 0),
        ("Dumbbell Row", 3, 10, 12, 0.25, "strength", 0),
        ("Cycling", 1, 0, 0, 0, "cardio", 25),
    ],

    4: [  # Friday
        ("Overhead Press", 3, 8, 15, 0.25, "strength", 0),
        ("Push-up", 3, 12, 0, 0, "strength", 0),
        ("Rowing", 1, 0, 0, 0, "cardio", 15),
    ],

    5: [  # Saturday
        ("Goblet Squat", 3, 10, 12, 0.25, "strength", 0),
        ("Bicep Curl", 3, 12, 8, 0.25, "strength", 0),
        ("Brisk Walk", 1, 0, 0, 0, "cardio", 30),
    ],
}

# Generate approximately 12 weeks of workout history
today = date.today()
current_monday = today - timedelta(days=today.weekday())
start_monday = current_monday - timedelta(weeks=11)

records = []

for week in range(12):

    for weekday, exercises in workout_schedule.items():

        workout_date = start_monday + timedelta(
            weeks=week,
            days=weekday
        )

        # Do not generate future workout records
        if workout_date > today:
            continue

        for exercise, base_sets, base_reps, base_weight, gain, kind, base_duration in exercises:

            if kind == "strength":

                sets = base_sets

                reps = max(
                    1,
                    base_reps + int(rng.integers(-1, 2))
                )

                if base_weight > 0:
                    variation = float(rng.choice([-0.5, 0, 0.5]))

                    weight_kg = round(
                        base_weight + (week * gain) + variation,
                        1
                    )
                else:
                    # Bodyweight exercise
                    weight_kg = 0

                duration_min = 0

            else:

                # Cardio exercise
                sets = 1
                reps = 0
                weight_kg = 0

                duration_min = (
                    base_duration
                    + week // 3
                    + int(rng.integers(0, 3))
                )

            effort = int(rng.integers(5, 9))

            records.append({
                "date": workout_date.isoformat(),
                "exercise": exercise,
                "sets": sets,
                "reps": reps,
                "weight_kg": weight_kg,
                "duration_min": duration_min,
                "effort": effort
            })


# Create DataFrame
df = pd.DataFrame(records)

# Sort records by date
df = df.sort_values(
    by=["date", "exercise"]
).reset_index(drop=True)

# Save CSV file
df.to_csv(OUTPUT_FILE, index=False)

# Display results
print("\n======================================")
print(" FITNESS DATASET GENERATED SUCCESSFULLY")
print("======================================")

print(f"\nTotal workout records: {len(df)}")
print(f"Dataset location: {OUTPUT_FILE}")

print("\nDataset preview:")
print(df.head(10).to_string(index=False))

print("\nDataset columns:")
print(df.columns.tolist())

print("\nCSV file saved successfully!")