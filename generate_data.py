import sqlite3
import random
import pandas as pd

# Connect to (or create) the SQL database
conn = sqlite3.connect('student_data.db')
cursor = conn.cursor()

# 1. Create a Table for our 'Big Data'
cursor.execute('''
CREATE TABLE IF NOT EXISTS study_stats (
    student_id INTEGER PRIMARY KEY,
    major TEXT,
    hours_studied REAL,
    attendance_rate REAL,
    avg_previous_score REAL,
    final_exam_score REAL
)''')

# 2. Generate 1,000 rows of synthetic student data
majors = ['CS', 'AI', 'Data Science', 'Software Eng']
data = []

for i in range(1000):
    major = random.choice(majors)
    hours = random.uniform(5, 40)  # Weekly hours
    attendance = random.uniform(60, 100)
    prev_score = random.uniform(40, 90)
    
    # Logic: Final score is influenced by hours + attendance + a bit of luck
    final_score = (hours * 0.8) + (attendance * 0.3) + (prev_score * 0.4) + random.uniform(-5, 5)
    final_score = min(100, max(0, final_score)) # Keep it between 0-100
    
    data.append((major, hours, attendance, prev_score, final_score))

# 3. Insert into SQL
cursor.executemany('''
    INSERT INTO study_stats (major, hours_studied, attendance_rate, avg_previous_score, final_exam_score)
    VALUES (?, ?, ?, ?, ?)''', data)

conn.commit()
print(f"✅ Successfully created 'student_data.db' with {i+1} records!")
conn.close()