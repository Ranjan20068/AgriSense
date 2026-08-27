"""AgriSense SQLite Database Layer: Relational Schema, Models, and Seed Data.

Provides a lightweight, zero-dependency SQL persistence engine for user accounts,
role profiles, multi-farm/field hierarchies, satellite observations, and case lifecycles.
"""

import hashlib
import os
import secrets
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "data" / "agrisense.db"


def get_db_connection():
    """Create a thread-safe connection to the SQLite database with Row factory."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def hash_password(password: str, salt: str = None):
    """Hash password using PBKDF2-HMAC-SHA256 with 200,000 iterations."""
    if not salt:
        salt = secrets.token_hex(16)
    key = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt.encode("utf-8"),
        200000,
    )
    return key.hex(), salt


def verify_password(password: str, salt: str, expected_hash: str) -> bool:
    """Verify password against stored salt and hash."""
    key = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt.encode("utf-8"),
        200000,
    )
    return secrets.compare_digest(key.hex(), expected_hash)


def init_db(force_reinit: bool = False):
    """Initialize database tables and seed baseline accounts."""
    if force_reinit and DB_PATH.exists():
        DB_PATH.unlink()

    conn = get_db_connection()
    cursor = conn.cursor()

    # 1. Users Table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS users (
        id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        email TEXT UNIQUE,
        phone TEXT UNIQUE NOT NULL,
        password_hash TEXT NOT NULL,
        salt TEXT NOT NULL,
        role TEXT NOT NULL CHECK(role IN ('farmer', 'extension_officer', 'agriculture_expert', 'admin')),
        status TEXT NOT NULL CHECK(status IN ('active', 'pending_verification', 'rejected')),
        created_at TEXT NOT NULL,
        last_login TEXT
    )
    """)

    # 2. User Sessions Table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS sessions (
        token TEXT PRIMARY KEY,
        user_id TEXT NOT NULL,
        created_at TEXT NOT NULL,
        expires_at TEXT NOT NULL,
        FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
    )
    """)

    # 3. Farmer Profiles Table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS farmer_profiles (
        id TEXT PRIMARY KEY,
        user_id TEXT UNIQUE NOT NULL,
        village TEXT,
        taluka TEXT NOT NULL,
        district TEXT NOT NULL,
        state TEXT NOT NULL DEFAULT 'Maharashtra',
        preferred_language TEXT NOT NULL DEFAULT 'English',
        FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
    )
    """)

    # 4. Extension Officer Profiles Table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS officer_profiles (
        id TEXT PRIMARY KEY,
        user_id TEXT UNIQUE NOT NULL,
        organization TEXT NOT NULL,
        designation TEXT NOT NULL,
        district TEXT NOT NULL,
        taluka TEXT NOT NULL,
        area_of_responsibility TEXT,
        verification_status TEXT NOT NULL DEFAULT 'pending' CHECK(verification_status IN ('pending', 'approved', 'rejected')),
        verified_by TEXT,
        verified_at TEXT,
        FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
    )
    """)

    # 5. Agricultural Expert Profiles Table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS expert_profiles (
        id TEXT PRIMARY KEY,
        user_id TEXT UNIQUE NOT NULL,
        organization TEXT NOT NULL,
        qualification TEXT NOT NULL,
        specialization TEXT NOT NULL,
        experience_years INTEGER NOT NULL DEFAULT 0,
        district_region TEXT NOT NULL,
        verification_status TEXT NOT NULL DEFAULT 'pending' CHECK(verification_status IN ('pending', 'approved', 'rejected')),
        verified_by TEXT,
        verified_at TEXT,
        FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
    )
    """)

    # 6. Farms Table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS farms (
        id TEXT PRIMARY KEY,
        farmer_id TEXT NOT NULL,
        farm_name TEXT NOT NULL,
        location_text TEXT,
        created_at TEXT NOT NULL,
        FOREIGN KEY (farmer_id) REFERENCES users (id) ON DELETE CASCADE
    )
    """)

    # 7. Fields Table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS fields (
        id TEXT PRIMARY KEY,
        farm_id TEXT NOT NULL,
        field_name TEXT NOT NULL,
        study_area_id TEXT NOT NULL DEFAULT 'nashik',
        latitude REAL NOT NULL,
        longitude REAL NOT NULL,
        area_value REAL NOT NULL DEFAULT 2.0,
        area_unit TEXT NOT NULL DEFAULT 'Acres',
        area_hectares REAL NOT NULL DEFAULT 0.81,
        boundary_geojson TEXT,
        soil_type TEXT NOT NULL DEFAULT 'Vertisol / Deep Black Soil',
        irrigation_type TEXT NOT NULL DEFAULT 'Drip Irrigation',
        FOREIGN KEY (farm_id) REFERENCES farms (id) ON DELETE CASCADE
    )
    """)

    # 8. Crops Table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS crops (
        id TEXT PRIMARY KEY,
        field_id TEXT NOT NULL,
        crop_name TEXT NOT NULL,
        crop_variety TEXT,
        sowing_date TEXT,
        growth_stage TEXT,
        FOREIGN KEY (field_id) REFERENCES fields (id) ON DELETE CASCADE
    )
    """)

    # 9. Satellite Observations Table (Directly associated with field_id)
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS satellite_observations (
        id TEXT PRIMARY KEY,
        field_id TEXT NOT NULL,
        product_id TEXT NOT NULL,
        observation_date TEXT NOT NULL,
        observation_datetime TEXT,
        cloud_cover REAL,
        mean_ndvi REAL NOT NULL,
        min_ndvi REAL,
        max_ndvi REAL,
        red_reflectance REAL NOT NULL,
        nir_reflectance REAL NOT NULL,
        red_edge_reflectance REAL,
        crop_health TEXT NOT NULL,
        health_detail TEXT,
        red_asset_href TEXT,
        green_asset_href TEXT,
        blue_asset_href TEXT,
        nir_asset_href TEXT,
        created_at TEXT NOT NULL,
        FOREIGN KEY (field_id) REFERENCES fields (id) ON DELETE CASCADE,
        UNIQUE(field_id, product_id)
    )
    """)

    # 10. Cases Table (Farmer -> Officer -> Expert Workflow)
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS cases (
        id TEXT PRIMARY KEY,
        case_number TEXT UNIQUE NOT NULL,
        farmer_id TEXT NOT NULL,
        field_id TEXT NOT NULL,
        assigned_officer_id TEXT,
        assigned_expert_id TEXT,
        hazard_type TEXT NOT NULL,
        title TEXT NOT NULL,
        description TEXT,
        image_path TEXT,
        ai_diagnosis TEXT,
        ai_confidence REAL,
        status TEXT NOT NULL DEFAULT 'OPEN' CHECK(status IN ('OPEN', 'ASSIGNED', 'UNDER_REVIEW', 'FIELD_INSPECTION', 'ESCALATED_TO_EXPERT', 'EXPERT_REVIEW', 'RESOLVED', 'MONITORING')),
        priority TEXT NOT NULL DEFAULT 'MEDIUM' CHECK(priority IN ('LOW', 'MEDIUM', 'HIGH', 'CRITICAL')),
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        FOREIGN KEY (farmer_id) REFERENCES users (id),
        FOREIGN KEY (field_id) REFERENCES fields (id),
        FOREIGN KEY (assigned_officer_id) REFERENCES users (id),
        FOREIGN KEY (assigned_expert_id) REFERENCES users (id)
    )
    """)

    # 11. Case Notes / Timeline
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS case_notes (
        id TEXT PRIMARY KEY,
        case_id TEXT NOT NULL,
        author_id TEXT NOT NULL,
        author_role TEXT NOT NULL,
        note_type TEXT NOT NULL,
        content TEXT NOT NULL,
        created_at TEXT NOT NULL,
        FOREIGN KEY (case_id) REFERENCES cases (id) ON DELETE CASCADE,
        FOREIGN KEY (author_id) REFERENCES users (id)
    )
    """)

    # 12. Field Inspection Reports
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS inspection_reports (
        id TEXT PRIMARY KEY,
        case_id TEXT NOT NULL,
        officer_id TEXT NOT NULL,
        field_id TEXT NOT NULL,
        observed_symptoms TEXT NOT NULL,
        incidence_pct REAL NOT NULL DEFAULT 0.0,
        officer_notes TEXT,
        created_at TEXT NOT NULL,
        FOREIGN KEY (case_id) REFERENCES cases (id) ON DELETE CASCADE,
        FOREIGN KEY (officer_id) REFERENCES users (id),
        FOREIGN KEY (field_id) REFERENCES fields (id)
    )
    """)

    # 13. Expert Advisories
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS expert_advisories (
        id TEXT PRIMARY KEY,
        case_id TEXT NOT NULL,
        expert_id TEXT NOT NULL,
        advisory_headline TEXT NOT NULL,
        treatment_plan TEXT NOT NULL,
        scientific_notes TEXT,
        created_at TEXT NOT NULL,
        FOREIGN KEY (case_id) REFERENCES cases (id) ON DELETE CASCADE,
        FOREIGN KEY (expert_id) REFERENCES users (id)
    )
    """)

    conn.commit()

    # Seed baseline demonstration accounts if table is empty
    cursor.execute("SELECT COUNT(*) FROM users")
    count = cursor.fetchone()[0]

    if count == 0:
        seed_default_accounts(conn)

    conn.close()
    print(f"Database initialized at {DB_PATH}")


def seed_default_accounts(conn):
    """Seed default verified accounts for Farmer, Extension Officer, Agri Expert, Admin, and pending users."""
    cursor = conn.cursor()
    now = datetime.now(timezone.utc).isoformat()

    # 1. Farmer: Ramesh Patil (Niphad, Nashik)
    f_hash, f_salt = hash_password("farmer123")
    cursor.execute("""
    INSERT INTO users (id, name, email, phone, password_hash, salt, role, status, created_at)
    VALUES ('usr-farmer-01', 'Ramesh Patil', 'farmer@agrisense.in', '9876543210', ?, ?, 'farmer', 'active', ?)
    """, (f_hash, f_salt, now))

    cursor.execute("""
    INSERT INTO farmer_profiles (id, user_id, village, taluka, district, state, preferred_language)
    VALUES ('prof-farmer-01', 'usr-farmer-01', 'Pimpalgaon Baswant', 'Niphad', 'Nashik', 'Maharashtra', 'Marathi')
    """)

    # Farmer's Farm & Field (Thompson Seedless Vineyard)
    cursor.execute("""
    INSERT INTO farms (id, farmer_id, farm_name, location_text, created_at)
    VALUES ('farm-01', 'usr-farmer-01', 'Patil Vineyard Estate', 'Pimpalgaon Baswant, Niphad, Nashik', ?)
    """, (now,))

    cursor.execute("""
    INSERT INTO fields (id, farm_id, field_name, study_area_id, latitude, longitude, area_value, area_unit, area_hectares, soil_type, irrigation_type)
    VALUES ('field-01', 'farm-01', 'North Vineyard Plot #1', 'nashik', 20.0760, 74.1080, 5.0, 'Acres', 2.02, 'Medium Vertisol Black Soil', 'Micro-Drip Irrigation')
    """)

    cursor.execute("""
    INSERT INTO crops (id, field_id, crop_name, crop_variety, sowing_date, growth_stage)
    VALUES ('crop-01', 'field-01', 'Grapes', 'Thompson Seedless', '2025-10-15', 'Berry Development Stage')
    """)

    # 2. Extension Officer: A. K. Joshi (Taluka Agri Officer, Nashik)
    o_hash, o_salt = hash_password("officer123")
    cursor.execute("""
    INSERT INTO users (id, name, email, phone, password_hash, salt, role, status, created_at)
    VALUES ('usr-officer-01', 'A. K. Joshi', 'officer@agrisense.in', '9876543220', ?, ?, 'extension_officer', 'active', ?)
    """, (o_hash, o_salt, now))

    cursor.execute("""
    INSERT INTO officer_profiles (id, user_id, organization, designation, district, taluka, area_of_responsibility, verification_status)
    VALUES ('prof-officer-01', 'usr-officer-01', 'Maharashtra State Dept. of Agriculture', 'Taluka Agriculture Officer (TAO)', 'Nashik', 'Niphad', 'Niphad & Dindori Grape Belt', 'approved')
    """)

    # 3. Agricultural Expert: Dr. S. R. Deshmukh (ICAR-NRCG Pune/Nashik)
    e_hash, e_salt = hash_password("expert123")
    cursor.execute("""
    INSERT INTO users (id, name, email, phone, password_hash, salt, role, status, created_at)
    VALUES ('usr-expert-01', 'Dr. S. R. Deshmukh', 'expert@agrisense.in', '9876543230', ?, ?, 'agriculture_expert', 'active', ?)
    """, (e_hash, e_salt, now))

    cursor.execute("""
    INSERT INTO expert_profiles (id, user_id, organization, qualification, specialization, experience_years, district_region, verification_status)
    VALUES ('prof-expert-01', 'usr-expert-01', 'ICAR-National Research Centre for Grapes (NRCG)', 'Ph.D. in Plant Pathology (IARI)', 'Plant Pathology & Fungal Epidemiology', 16, 'Nashik & Western Maharashtra', 'approved')
    """)

    # 4. System Administrator: Admin
    a_hash, a_salt = hash_password("admin123")
    cursor.execute("""
    INSERT INTO users (id, name, email, phone, password_hash, salt, role, status, created_at)
    VALUES ('usr-admin-01', 'System Administrator', 'admin@agrisense.in', '9876543200', ?, ?, 'admin', 'active', ?)
    """, (a_hash, a_salt, now))

    # 5. Pending Officer Application for Demonstration
    po_hash, po_salt = hash_password("officer123")
    cursor.execute("""
    INSERT INTO users (id, name, email, phone, password_hash, salt, role, status, created_at)
    VALUES ('usr-officer-pending', 'Sunil Pawar', 'pending.officer@agrisense.in', '9876543225', ?, ?, 'extension_officer', 'pending_verification', ?)
    """, (po_hash, po_salt, now))

    cursor.execute("""
    INSERT INTO officer_profiles (id, user_id, organization, designation, district, taluka, area_of_responsibility, verification_status)
    VALUES ('prof-officer-pending', 'usr-officer-pending', 'District Agriculture Department', 'Agriculture Supervisor', 'Solapur', 'Pandharpur', 'Pandharpur Pomegranate Belt', 'pending')
    """)

    # 6. Pending Expert Application for Demonstration
    pe_hash, pe_salt = hash_password("expert123")
    cursor.execute("""
    INSERT INTO users (id, name, email, phone, password_hash, salt, role, status, created_at)
    VALUES ('usr-expert-pending', 'Dr. Meera Kulkarni', 'pending.expert@agrisense.in', '9876543235', ?, ?, 'agriculture_expert', 'pending_verification', ?)
    """, (pe_hash, pe_salt, now))

    cursor.execute("""
    INSERT INTO expert_profiles (id, user_id, organization, qualification, specialization, experience_years, district_region, verification_status)
    VALUES ('prof-expert-pending', 'usr-expert-pending', 'Mahatma Phule Krishi Vidyapeeth (MPKV)', 'Ph.D. in Entomology', 'Entomology & Pest Bio-Control', 11, 'Solapur & Ahmednagar', 'pending')
    """)

    # Seed Initial Demo Case
    cursor.execute("""
    INSERT INTO cases (id, case_number, farmer_id, field_id, assigned_officer_id, assigned_expert_id, hazard_type, title, description, ai_diagnosis, ai_confidence, status, priority, created_at, updated_at)
    VALUES ('case-001', 'CASE-2026-081', 'usr-farmer-01', 'field-01', 'usr-officer-01', 'usr-expert-01', 'Foliar Disease', 'Grape Leaf Blight & Downy Mildew Threat', 'Suspected leaf spots detected on lower vineyard canopy following rain.', 'Grape Leaf Blight (Isariopsis Spot)', 0.92, 'FIELD_INSPECTION', 'HIGH', ?, ?)
    """, (now, now))

    cursor.execute("""
    INSERT INTO case_notes (id, case_id, author_id, author_role, note_type, content, created_at)
    VALUES ('note-001', 'case-001', 'usr-farmer-01', 'farmer', 'FARMER_REQUEST', 'Conducted Quick Crop Check leaf scan on North Plot. AI identified 92% leaf blight. Requesting officer inspection.', ?)
    """, (now,))

    cursor.execute("""
    INSERT INTO case_notes (id, case_id, author_id, author_role, note_type, content, created_at)
    VALUES ('note-002', 'case-001', 'usr-officer-01', 'extension_officer', 'OFFICER_INSPECTION', 'Assigned case to Taluka Officer A. K. Joshi. Scheduled ground inspection.', ?)
    """, (now,))

    conn.commit()
    print("Default demo accounts and initial case seeded successfully.")


if __name__ == "__main__":
    init_db(force_reinit=True)
