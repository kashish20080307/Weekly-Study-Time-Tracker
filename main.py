
import csv
import os
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


CSV_FILE = "study_log.csv"
CSV_HEADERS = ["date", "day", "subject", "duration_minutes", "notes"]


class StudySession:
    """Represents one study session."""

    def __init__(self, date, day, subject, duration_minutes, notes=""):
        self.date = date.strip()
        self.day = day.strip()
        self.subject = subject.strip()
        self.duration_minutes = int(duration_minutes)
        self.notes = notes.strip()

    def to_row(self):
        return [
            self.date,
            self.day,
            self.subject,
            self.duration_minutes,
            self.notes
        ]

    @classmethod
    def from_row(cls, row):
        date = row[0] if len(row) > 0 else ""
        day = row[1] if len(row) > 1 else ""
        subject = row[2] if len(row) > 2 else ""
        duration = int(row[3]) if len(row) > 3 and row[3].strip() else 0
        notes = row[4] if len(row) > 4 else ""

        return cls(date, day, subject, duration, notes)

    def __str__(self):
        note_part = f" | Notes: {self.notes}" if self.notes else ""

        return (
            f"[{self.date} - {self.day}] {self.subject}: "
            f"{self.duration_minutes} mins{note_part}"
        )


def ensure_csv_exists(filename=CSV_FILE):
    if not os.path.exists(filename):
        with open(filename, "w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(CSV_HEADERS)


def load_sessions(filename=CSV_FILE):
    ensure_csv_exists(filename)
    sessions = []

    try:
        with open(filename, "r", newline="", encoding="utf-8") as file:
            reader = csv.reader(file)
            rows = list(reader)

        if not rows:
            return sessions

        start_index = 1 if rows[0] == CSV_HEADERS else 0

        for row in rows[start_index:]:
            if not row or all(cell.strip() == "" for cell in row):
                continue

            try:
                sessions.append(StudySession.from_row(row))
            except (ValueError, IndexError):
                print(f"Skipping invalid row: {row}")

    except OSError as error:
        print(f"Error reading CSV: {error}")

    return sessions


def append_session_to_csv(session, filename=CSV_FILE):
    ensure_csv_exists(filename)

    try:
        with open(filename, "a", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(session.to_row())

        return True

    except OSError as error:
        print(f"Error saving CSV: {error}")
        return False


def add_study_session(sessions):
    print("\n--- Add Study Session ---")

    # Date validation
    while True:
        date = input("Enter date (YYYY-MM-DD): ").strip()

        try:
            datetime.strptime(date, "%Y-%m-%d")
            break
        except ValueError:
            print("Invalid date! Use YYYY-MM-DD format.")

    day = input("Enter day (e.g., Sunday): ").strip()
    subject = input("Enter subject (e.g., Python): ").strip()

    if not day or not subject:
        print("Day and subject cannot be empty.")
        return

    # Duration validation
    while True:
        duration_raw = input("Enter duration in minutes: ").strip()

        try:
            duration_minutes = int(duration_raw)

            if duration_minutes <= 0:
                print("Duration must be greater than 0.")
                continue

            break

        except ValueError:
            print("Please enter a valid whole number.")

    notes = input("Enter notes (optional): ").strip()

    session = StudySession(
        date, day, subject, duration_minutes, notes
    )

    if append_session_to_csv(session):
        sessions.append(session)
        print("Study session saved successfully!")


def view_saved_sessions(sessions):
    print("\n--- Saved Study Sessions ---")

    if not sessions:
        print("No study sessions found yet.")
        return

    for index, session in enumerate(sessions, start=1):
        print(f"{index}. {session}")


def show_study_summary(sessions):
    print("\n--- Study Summary ---")

    if not sessions:
        print("No study sessions recorded yet.")
        return

    total_minutes = sum(s.duration_minutes for s in sessions)

    hours = total_minutes // 60
    minutes = total_minutes % 60

    print("Total Sessions:", len(sessions))
    print(f"Total Study Time: {total_minutes} minutes ({hours}h {minutes}m)")


def display_menu():
    print("\n=== Weekly Study Time Tracker ===")
    print("1. Add Study Session")
    print("2. View Saved Sessions")
    print("3. Study Summary")
    print("4. Exit")


def numpy_analysis(sessions):
    print("\n===== NUMPY STUDY ANALYSIS =====")

    if not sessions:
        print("No study records available.")
        return

    study_times = np.array(
        [s.duration_minutes for s in sessions]
    )

    print("Total Study Time:", np.sum(study_times), "minutes")
    print("Average Study Time:", round(np.mean(study_times), 2), "minutes")
    print("Maximum Study Time:", np.max(study_times), "minutes")
    print("Minimum Study Time:", np.min(study_times), "minutes")


def pandas_analysis(sessions):
    print("\n===== PANDAS STUDY ANALYSIS =====")

    if not sessions:
        print("No study records available.")
        return

    data = []

    for session in sessions:
        data.append({
            "Date": session.date,
            "Day": session.day,
            "Subject": session.subject,
            "Duration": session.duration_minutes,
            "Notes": session.notes
        })

    df = pd.DataFrame(data)

    print("\nAll Study Records:")
    print(df.to_string(index=False))

    print("\nSubject-wise Study Time:")
    print(df.groupby("Subject")["Duration"].sum())

    print("\nDay-wise Study Time:")
    print(df.groupby("Day")["Duration"].sum())

    print("\nTotal Study Minutes:", df["Duration"].sum())
    print("Average Study Minutes:", round(df["Duration"].mean(), 2))


def matplotlib_analysis(sessions):
    print("\n===== MATPLOTLIB STUDY CHARTS =====")

    if not sessions:
        print("No study records available.")
        return

    df = pd.DataFrame([
        {
            "Subject": s.subject,
            "Day": s.day,
            "Duration": s.duration_minutes
        }
        for s in sessions
    ])

    subject_time = df.groupby("Subject")["Duration"].sum()

    plt.figure(figsize=(8, 5))
    subject_time.plot(kind="bar")
    plt.title("Subject-wise Study Time")
    plt.xlabel("Subjects")
    plt.ylabel("Study Time (Minutes)")
    plt.tight_layout()
    plt.savefig("subject_study_chart.png")
    plt.show()
    plt.close()

    day_time = df.groupby("Day")["Duration"].sum()

    plt.figure(figsize=(8, 5))
    day_time.plot(kind="bar")
    plt.title("Day-wise Study Time")
    plt.xlabel("Days")
    plt.ylabel("Study Time (Minutes)")
    plt.tight_layout()
    plt.savefig("daily_study_chart.png")
    plt.show()
    plt.close()

    print("Matplotlib charts generated successfully!")


def seaborn_analysis(sessions):
    print("\n===== SEABORN STUDY VISUALIZATION =====")

    if not sessions:
        print("No study records available.")
        return

    df = pd.DataFrame([
        {
            "Subject": s.subject,
            "Day": s.day,
            "Duration": s.duration_minutes
        }
        for s in sessions
    ])

    subject_data = (
        df.groupby("Subject", as_index=False)["Duration"].sum()
    )

    plt.figure(figsize=(9, 5))
    sns.barplot(data=subject_data, x="Subject", y="Duration")
    plt.title("Subject-wise Study Performance")
    plt.xlabel("Subjects")
    plt.ylabel("Study Minutes")
    plt.tight_layout()
    plt.savefig("seaborn_subject_chart.png")
    plt.show()
    plt.close()

    day_data = (
        df.groupby("Day", as_index=False)["Duration"].sum()
    )

    plt.figure(figsize=(9, 5))
    sns.barplot(data=day_data, x="Day", y="Duration")
    plt.title("Day-wise Study Performance")
    plt.xlabel("Days")
    plt.ylabel("Study Minutes")
    plt.tight_layout()
    plt.savefig("seaborn_daily_chart.png")
    plt.show()
    plt.close()

    print("Seaborn charts generated successfully!")


def main():
    sessions = load_sessions()

    while True:
        display_menu()

        choice = input("Choose an option (1-4): ").strip()

        if choice == "1":
            add_study_session(sessions)

        elif choice == "2":
            view_saved_sessions(sessions)

        elif choice == "3":
            show_study_summary(sessions)
            numpy_analysis(sessions)
            pandas_analysis(sessions)
            matplotlib_analysis(sessions)
            seaborn_analysis(sessions)

        elif choice == "4":
            print("Goodbye! Your study records are safely saved.")
            break

        else:
            print("Invalid choice. Please enter a number from 1 to 4.")


if __name__ == "__main__":
    main()

