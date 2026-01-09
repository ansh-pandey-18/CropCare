import sqlite3

def create_tables():
    conn = sqlite3.connect("cropcare.db")
    cur = conn.cursor()

    # USERS TABLE
    cur.execute("""
    CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT,
        email TEXT UNIQUE,
        password TEXT,
        phone TEXT,
        age INTEGER,
        region TEXT,
        farm_area REAL
    );
    """)

    # PREDICTIONS TABLE
    cur.execute("""
    CREATE TABLE IF NOT EXISTS predictions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER,
        image_path TEXT,
        disease TEXT,
        confidence REAL,
        severity REAL,
        mortality REAL,
        region TEXT,
        risk_score REAL,
        timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY(user_id) REFERENCES users(id)
    );
    """)

    # SEASONAL RISK TABLE
    cur.execute("""
    CREATE TABLE IF NOT EXISTS seasonal_risk (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        region TEXT,
        crop TEXT,
        start_month INTEGER,
        end_month INTEGER,
        disease TEXT,
        risk_level TEXT,
        risk_score INTEGER
    );
    """)

    conn.commit()
    conn.close()


def seed_seasonal_data():
    data = [
        # region, crop, start_month, end_month, disease, risk_level, risk_score
        ("Uttar Pradesh", "Tomato", 12, 2, "Late Blight", "High", 80),
        ("Uttar Pradesh", "Potato", 1, 3, "Early Blight", "Medium", 60),
        ("Punjab", "Wheat", 2, 4, "Rust", "High", 75),
        ("Bihar", "Rice", 7, 9, "Leaf Blast", "High", 85),
        ("Maharashtra", "Cotton", 7, 9, "Bollworm", "High", 90),
        ("Karnataka", "Onion", 3, 5, "Purple Blotch", "Medium", 55),
        ("Tamil Nadu", "Rice", 9, 12, "Blast", "High", 80)
    ]

    conn = sqlite3.connect("cropcare.db")
    cur = conn.cursor()

    cur.executemany("""
    INSERT INTO seasonal_risk (region, crop, start_month, end_month, disease, risk_level, risk_score)
    VALUES (?, ?, ?, ?, ?, ?, ?)
    """, data)

    conn.commit()
    conn.close()


if __name__ == "__main__":
    create_tables()
    seed_seasonal_data()
    print("Database created successfully with seasonal data!")
