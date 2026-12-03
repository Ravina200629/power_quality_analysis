CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT UNIQUE NOT NULL,
    password TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS prediction_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT NOT NULL,
    voltage_sag REAL,
    harmonics REAL,
    temperature REAL,
    reactive_power REAL,
    predicted_status TEXT,
    issue_type TEXT
);

INSERT OR IGNORE INTO users (username, password) VALUES ('admin', 'admin123');