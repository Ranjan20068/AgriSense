"""AgriSense Authentication, RBAC, Farmer Onboarding, and Case Management Backend.

Enforces database-level role-based access control, PBKDF2 cryptography,
multi-step farmer onboarding, multi-farm/field hierarchies, and official verification queues.
"""

import secrets
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
try:
    from database import get_db_connection, hash_password, verify_password
except ImportError:
    from python_simulation.database import get_db_connection, hash_password, verify_password


# ==============================================================================
# Authentication & Session Handlers
# ==============================================================================

def authenticate_user(identifier: str, password: str) -> Dict[str, Any]:
    """Authenticate a user via email or phone, verifying password hash and active status."""
    identifier = identifier.strip().lower()
    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute("""
    SELECT * FROM users WHERE LOWER(email) = ? OR phone = ?
    """, (identifier, identifier))
    user_row = cursor.fetchone()

    if not user_row:
        conn.close()
        return {"success": False, "message": "Invalid email/phone or password."}

    user = dict(user_row)

    if not verify_password(password, user["salt"], user["password_hash"]):
        conn.close()
        return {"success": False, "message": "Invalid email/phone or password."}

    # Check status
    if user["status"] == "pending_verification":
        conn.close()
        return {
            "success": False,
            "status": "pending_verification",
            "role": user["role"],
            "name": user["name"],
            "message": (
                "Your account is currently PENDING VERIFICATION by the administrator. "
                "Official extension officer and agricultural expert credentials require approval before dashboard access."
            ),
        }

    if user["status"] == "rejected":
        conn.close()
        return {
            "success": False,
            "status": "rejected",
            "role": user["role"],
            "message": "Your registration request was not approved. Please contact system support.",
        }

    # Create session token
    token = secrets.token_hex(32)
    now = datetime.now(timezone.utc)
    expires = (now + timedelta(days=7)).isoformat()

    cursor.execute("""
    INSERT INTO sessions (token, user_id, created_at, expires_at)
    VALUES (?, ?, ?, ?)
    """, (token, user["id"], now.isoformat(), expires))

    cursor.execute("""
    UPDATE users SET last_login = ? WHERE id = ?
    """, (now.isoformat(), user["id"]))

    conn.commit()

    # Load profile details
    profile = get_user_profile(conn, user["id"], user["role"])
    conn.close()

    # Clean sensitive fields
    user.pop("password_hash", None)
    user.pop("salt", None)

    return {
        "success": True,
        "token": token,
        "user": user,
        "profile": profile,
    }


def get_user_by_session(session_token: str) -> Optional[Dict[str, Any]]:
    """Retrieve authenticated user and profile using session token."""
    if not session_token:
        return None

    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute("""
    SELECT s.token, s.expires_at, u.id, u.name, u.email, u.phone, u.role, u.status, u.created_at
    FROM sessions s
    JOIN users u ON s.user_id = u.id
    WHERE s.token = ?
    """, (session_token,))
    row = cursor.fetchone()

    if not row:
        conn.close()
        return None

    user = dict(row)
    now = datetime.now(timezone.utc).isoformat()
    if user["expires_at"] < now:
        cursor.execute("DELETE FROM sessions WHERE token = ?", (session_token,))
        conn.commit()
        conn.close()
        return None

    profile = get_user_profile(conn, user["id"], user["role"])
    conn.close()

    user["profile"] = profile
    return user


def destroy_session(session_token: str) -> bool:
    """Invalidate an active session token."""
    if not session_token:
        return False
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM sessions WHERE token = ?", (session_token,))
    conn.commit()
    conn.close()
    return True


def get_user_profile(conn, user_id: str, role: str) -> Dict[str, Any]:
    """Fetch specific role profile from SQLite."""
    cursor = conn.cursor()
    if role == "farmer":
        cursor.execute("SELECT * FROM farmer_profiles WHERE user_id = ?", (user_id,))
    elif role == "extension_officer":
        cursor.execute("SELECT * FROM officer_profiles WHERE user_id = ?", (user_id,))
    elif role == "agriculture_expert":
        cursor.execute("SELECT * FROM expert_profiles WHERE user_id = ?", (user_id,))
    else:
        return {"role": "admin", "title": "System Administrator"}

    row = cursor.fetchone()
    return dict(row) if row else {}


# ==============================================================================
# Registration & Farmer Onboarding
# ==============================================================================

def create_farmer_account(name: str, phone: str, email: Optional[str], password: str) -> Dict[str, Any]:
    """Create basic farmer user account without forcing immediate farm/field entry."""
    conn = get_db_connection()
    cursor = conn.cursor()

    phone = phone.strip()
    email = email.strip().lower() if email else None

    # Validate phone
    if len(phone) < 8 or not phone.isdigit():
        conn.close()
        return {"success": False, "message": "Please enter a valid 10-digit mobile number."}

    # Check duplicates
    cursor.execute("SELECT id FROM users WHERE phone = ?", (phone,))
    if cursor.fetchone():
        conn.close()
        return {"success": False, "message": f"An account with phone number {phone} already exists."}

    if email:
        cursor.execute("SELECT id FROM users WHERE LOWER(email) = ?", (email,))
        if cursor.fetchone():
            conn.close()
            return {"success": False, "message": f"An account with email {email} already exists."}

    p_hash, p_salt = hash_password(password)
    user_id = f"usr-farmer-{secrets.token_hex(4)}"
    now = datetime.now(timezone.utc).isoformat()

    cursor.execute("""
    INSERT INTO users (id, name, email, phone, password_hash, salt, role, status, created_at)
    VALUES (?, ?, ?, ?, ?, ?, 'farmer', 'active', ?)
    """, (user_id, name.strip(), email, phone, p_hash, p_salt, now))

    cursor.execute("""
    INSERT INTO farmer_profiles (id, user_id, village, taluka, district, state, preferred_language)
    VALUES (?, ?, '', '', 'Nashik', 'Maharashtra', 'English')
    """, (f"prof-{secrets.token_hex(4)}", user_id))

    conn.commit()
    conn.close()

    return authenticate_user(phone, password)


def update_farmer_profile(user_id: str, village: str, taluka: str, district: str, preferred_language: str = "English") -> bool:
    """Update farmer's geographic profile."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("""
    UPDATE farmer_profiles
    SET village = ?, taluka = ?, district = ?, preferred_language = ?
    WHERE user_id = ?
    """, (village.strip(), taluka.strip(), district.strip(), preferred_language, user_id))
    conn.commit()
    conn.close()
    return True


def complete_farmer_onboarding(
    user_id: str,
    profile_data: Dict[str, Any],
    farm_data: Dict[str, Any],
    field_data: Dict[str, Any],
    crop_data: Dict[str, Any],
) -> Dict[str, Any]:
    """Atomically commit profile, farm, field, and crop in a single transaction."""
    conn = get_db_connection()
    cursor = conn.cursor()

    try:
        now = datetime.now(timezone.utc).isoformat()

        # 1. Update Profile
        cursor.execute("""
        UPDATE farmer_profiles
        SET village = ?, taluka = ?, district = ?, preferred_language = ?
        WHERE user_id = ?
        """, (
            profile_data.get("village", "").strip(),
            profile_data.get("taluka", "").strip(),
            profile_data.get("district", "Nashik").strip(),
            profile_data.get("preferred_language", "English"),
            user_id,
        ))

        # 2. Add Farm
        farm_id = f"farm-{secrets.token_hex(4)}"
        farm_name = farm_data.get("farm_name", "My Farm").strip()
        location_text = f"{profile_data.get('village', '')}, {profile_data.get('taluka', '')}, {profile_data.get('district', '')}"

        cursor.execute("""
        INSERT INTO farms (id, farmer_id, farm_name, location_text, created_at)
        VALUES (?, ?, ?, ?, ?)
        """, (farm_id, user_id, farm_name, location_text, now))

        # 3. Add Field
        field_id = f"field-{secrets.token_hex(4)}"
        field_name = field_data.get("field_name", "Plot #1").strip()
        study_area_id = field_data.get("study_area_id", "nashik")
        lat = float(field_data.get("latitude", 20.0760))
        lon = float(field_data.get("longitude", 74.1080))
        area_val = float(field_data.get("area_value", 2.0))
        area_unit = field_data.get("area_unit", "Acres")
        boundary = field_data.get("boundary_geojson")

        # Validate Coordinates
        if not (-90.0 <= lat <= 90.0) or not (-180.0 <= lon <= 180.0):
            raise ValueError("Latitude must be between -90 and 90, Longitude between -180 and 180.")
        if area_val <= 0:
            raise ValueError("Field area must be a positive number.")

        # Standardize area to hectares
        area_ha = round(area_val * 0.404686, 3) if area_unit == "Acres" else round(area_val, 3)

        cursor.execute("""
        INSERT INTO fields (id, farm_id, field_name, study_area_id, latitude, longitude, area_value, area_unit, area_hectares, boundary_geojson)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (field_id, farm_id, field_name, study_area_id, lat, lon, area_val, area_unit, area_ha, boundary))

        # 4. Add Crop
        crop_id = f"crop-{secrets.token_hex(4)}"
        crop_name = crop_data.get("crop_name", "Grapes").strip()
        crop_var = crop_data.get("crop_variety", "Standard")
        sow_date = crop_data.get("sowing_date", now[:10])
        growth_stg = crop_data.get("growth_stage", "Vegetative Stage")

        cursor.execute("""
        INSERT INTO crops (id, field_id, crop_name, crop_variety, sowing_date, growth_stage)
        VALUES (?, ?, ?, ?, ?, ?)
        """, (crop_id, field_id, crop_name, crop_var, sow_date, growth_stg))

        conn.commit()
        conn.close()

        return {"success": True, "farm_id": farm_id, "field_id": field_id}

    except Exception as e:
        conn.rollback()
        conn.close()
        return {"success": False, "message": str(e)}


def register_farmer(
    name: str,
    phone: str,
    email: Optional[str],
    password: str,
    village: str,
    taluka: str,
    district: str,
    preferred_language: str = "English",
    farm_name: Optional[str] = None,
    field_name: Optional[str] = None,
    study_area_id: str = "nashik",
    latitude: float = 20.0760,
    longitude: float = 74.1080,
    area_value: float = 2.0,
    area_unit: str = "Acres",
    crop_name: str = "Grapes",
    crop_variety: Optional[str] = "Thompson Seedless",
    sowing_date: Optional[str] = None,
    growth_stage: Optional[str] = "Berry Development",
) -> Dict[str, Any]:
    """Register a new Farmer account with immediate setup."""
    acc_res = create_farmer_account(name, phone, email, password)
    if not acc_res["success"]:
        return acc_res

    user_id = acc_res["user"]["id"]

    if farm_name:
        prof_data = {"village": village, "taluka": taluka, "district": district, "preferred_language": preferred_language}
        farm_d = {"farm_name": farm_name}
        field_d = {"field_name": field_name or "Plot #1", "study_area_id": study_area_id, "latitude": latitude, "longitude": longitude, "area_value": area_value, "area_unit": area_unit}
        crop_d = {"crop_name": crop_name, "crop_variety": crop_variety, "sowing_date": sowing_date, "growth_stage": growth_stage}
        complete_farmer_onboarding(user_id, prof_data, farm_d, field_d, crop_d)

    return authenticate_user(phone, password)


def register_officer(
    name: str,
    official_email: str,
    phone: str,
    password: str,
    organization: str,
    designation: str,
    district: str,
    taluka: str,
    area_of_responsibility: str,
) -> Dict[str, Any]:
    """Register an Extension Officer account (Requires Admin Verification)."""
    conn = get_db_connection()
    cursor = conn.cursor()

    phone = phone.strip()
    email = official_email.strip().lower()

    cursor.execute("SELECT id FROM users WHERE phone = ? OR LOWER(email) = ?", (phone, email))
    if cursor.fetchone():
        conn.close()
        return {"success": False, "message": "An account with this phone number or email already exists."}

    p_hash, p_salt = hash_password(password)
    user_id = f"usr-officer-{secrets.token_hex(4)}"
    now = datetime.now(timezone.utc).isoformat()

    cursor.execute("""
    INSERT INTO users (id, name, email, phone, password_hash, salt, role, status, created_at)
    VALUES (?, ?, ?, ?, ?, ?, 'extension_officer', 'pending_verification', ?)
    """, (user_id, name.strip(), email, phone, p_hash, p_salt, now))

    cursor.execute("""
    INSERT INTO officer_profiles (id, user_id, organization, designation, district, taluka, area_of_responsibility, verification_status)
    VALUES (?, ?, ?, ?, ?, ?, ?, 'pending')
    """, (f"prof-officer-{secrets.token_hex(4)}", user_id, organization.strip(), designation.strip(), district.strip(), taluka.strip(), area_of_responsibility.strip()))

    conn.commit()
    conn.close()

    return {
        "success": True,
        "status": "pending_verification",
        "message": "Registration submitted successfully. Your extension officer credentials are pending administrative verification.",
    }


def register_expert(
    name: str,
    professional_email: str,
    phone: str,
    password: str,
    organization: str,
    qualification: str,
    specialization: str,
    experience_years: int,
    district_region: str,
) -> Dict[str, Any]:
    """Register an Agricultural Expert account (Requires Admin Verification)."""
    conn = get_db_connection()
    cursor = conn.cursor()

    phone = phone.strip()
    email = professional_email.strip().lower()

    cursor.execute("SELECT id FROM users WHERE phone = ? OR LOWER(email) = ?", (phone, email))
    if cursor.fetchone():
        conn.close()
        return {"success": False, "message": "An account with this phone number or email already exists."}

    p_hash, p_salt = hash_password(password)
    user_id = f"usr-expert-{secrets.token_hex(4)}"
    now = datetime.now(timezone.utc).isoformat()

    cursor.execute("""
    INSERT INTO users (id, name, email, phone, password_hash, salt, role, status, created_at)
    VALUES (?, ?, ?, ?, ?, ?, 'agriculture_expert', 'pending_verification', ?)
    """, (user_id, name.strip(), email, phone, p_hash, p_salt, now))

    cursor.execute("""
    INSERT INTO expert_profiles (id, user_id, organization, qualification, specialization, experience_years, district_region, verification_status)
    VALUES (?, ?, ?, ?, ?, ?, ?, 'pending')
    """, (f"prof-expert-{secrets.token_hex(4)}", user_id, organization.strip(), qualification.strip(), specialization.strip(), int(experience_years), district_region.strip()))

    conn.commit()
    conn.close()

    return {
        "success": True,
        "status": "pending_verification",
        "message": "Expert registration submitted successfully. Your scientific credentials are queued for verification.",
    }


# ==============================================================================
# Admin Verification & Management
# ==============================================================================

def get_pending_verifications() -> List[Dict[str, Any]]:
    """Fetch all pending officer and expert applications for admin review."""
    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute("""
    SELECT u.id, u.name, u.email, u.phone, u.role, u.status, u.created_at,
           coalesce(o.organization, e.organization) as organization,
           coalesce(o.designation, e.qualification) as designation_qualification,
           coalesce(o.district, e.district_region) as district_region,
           coalesce(o.area_of_responsibility, e.specialization) as area_specialization
    FROM users u
    LEFT JOIN officer_profiles o ON u.id = o.user_id
    LEFT JOIN expert_profiles e ON u.id = e.user_id
    WHERE u.status = 'pending_verification'
    ORDER BY u.created_at DESC
    """)
    rows = cursor.fetchall()
    conn.close()
    return [dict(r) for r in rows]


def approve_user(user_id: str, admin_id: str = "usr-admin-01") -> bool:
    """Approve a pending officer or expert application."""
    conn = get_db_connection()
    cursor = conn.cursor()
    now = datetime.now(timezone.utc).isoformat()

    cursor.execute("UPDATE users SET status = 'active' WHERE id = ?", (user_id,))
    cursor.execute("UPDATE officer_profiles SET verification_status = 'approved', verified_by = ?, verified_at = ? WHERE user_id = ?", (admin_id, now, user_id))
    cursor.execute("UPDATE expert_profiles SET verification_status = 'approved', verified_by = ?, verified_at = ? WHERE user_id = ?", (admin_id, now, user_id))

    conn.commit()
    conn.close()
    return True


def reject_user(user_id: str, admin_id: str = "usr-admin-01") -> bool:
    """Reject a pending officer or expert application."""
    conn = get_db_connection()
    cursor = conn.cursor()
    now = datetime.now(timezone.utc).isoformat()

    cursor.execute("UPDATE users SET status = 'rejected' WHERE id = ?", (user_id,))
    cursor.execute("UPDATE officer_profiles SET verification_status = 'rejected', verified_by = ?, verified_at = ? WHERE user_id = ?", (admin_id, now, user_id))
    cursor.execute("UPDATE expert_profiles SET verification_status = 'rejected', verified_by = ?, verified_at = ? WHERE user_id = ?", (admin_id, now, user_id))

    conn.commit()
    conn.close()
    return True


# ==============================================================================
# Farmer Farms & Fields Hierarchy
# ==============================================================================

def get_farmer_fields_summary(farmer_id: str) -> List[Dict[str, Any]]:
    """Retrieve all fields with active crop details for a farmer."""
    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute("""
    SELECT f.id as farm_id, f.farm_name, f.location_text,
           fld.id as field_id, fld.field_name, fld.study_area_id, fld.latitude, fld.longitude,
           fld.area_value, fld.area_unit, fld.area_hectares, fld.soil_type, fld.irrigation_type,
           c.id as crop_id, c.crop_name, c.crop_variety, c.sowing_date, c.growth_stage
    FROM farms f
    JOIN fields fld ON f.id = fld.farm_id
    LEFT JOIN crops c ON fld.id = c.field_id
    WHERE f.farmer_id = ?
    ORDER BY f.created_at ASC
    """, (farmer_id,))

    rows = cursor.fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_farmer_farms_and_fields(farmer_id: str) -> List[Dict[str, Any]]:
    """Alias for get_farmer_fields_summary."""
    return get_farmer_fields_summary(farmer_id)


def add_farmer_farm(farmer_id: str, farm_name: str, location_text: str) -> str:
    """Add a new farm to a farmer's account."""
    conn = get_db_connection()
    cursor = conn.cursor()
    farm_id = f"farm-{secrets.token_hex(4)}"
    now = datetime.now(timezone.utc).isoformat()
    cursor.execute("""
    INSERT INTO farms (id, farmer_id, farm_name, location_text, created_at)
    VALUES (?, ?, ?, ?, ?)
    """, (farm_id, farmer_id, farm_name.strip(), location_text.strip(), now))
    conn.commit()
    conn.close()
    return farm_id


def add_farmer_field(
    farm_id: str,
    field_name: str,
    study_area_id: str,
    latitude: float,
    longitude: float,
    area_value: float,
    area_unit: str,
    crop_name: str,
    crop_variety: str,
    growth_stage: str,
) -> str:
    """Add a field and crop to an existing farm."""
    conn = get_db_connection()
    cursor = conn.cursor()
    field_id = f"field-{secrets.token_hex(4)}"
    now = datetime.now(timezone.utc).isoformat()

    lat = float(latitude)
    lon = float(longitude)
    area_val = float(area_value)
    if not (-90.0 <= lat <= 90.0) or not (-180.0 <= lon <= 180.0):
        conn.close()
        raise ValueError("Invalid coordinates: Latitude [-90, 90], Longitude [-180, 180]")
    if area_val <= 0:
        conn.close()
        raise ValueError("Area must be greater than 0.")

    area_ha = round(area_val * 0.404686, 3) if area_unit == "Acres" else round(area_val, 3)

    cursor.execute("""
    INSERT INTO fields (id, farm_id, field_name, study_area_id, latitude, longitude, area_value, area_unit, area_hectares)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (field_id, farm_id, field_name.strip(), study_area_id, lat, lon, area_val, area_unit, area_ha))

    cursor.execute("""
    INSERT INTO crops (id, field_id, crop_name, crop_variety, sowing_date, growth_stage)
    VALUES (?, ?, ?, ?, ?, ?)
    """, (f"crop-{secrets.token_hex(4)}", field_id, crop_name.strip(), crop_variety, now[:10], growth_stage))

    conn.commit()
    conn.close()
    return field_id


# ==============================================================================
# Case Lifecycle Handlers (Farmer -> Officer -> Expert)
# ==============================================================================

def get_cases_for_user(user_id: str, role: str, district: Optional[str] = None) -> List[Dict[str, Any]]:
    """Retrieve cases scoped strictly by user role and geographic jurisdiction."""
    conn = get_db_connection()
    cursor = conn.cursor()

    base_query = """
    SELECT c.*, u.name as farmer_name, u.phone as farmer_phone,
           fld.field_name, fld.study_area_id, fld.latitude, fld.longitude,
           o.name as officer_name, e.name as expert_name
    FROM cases c
    JOIN users u ON c.farmer_id = u.id
    JOIN fields fld ON c.field_id = fld.id
    LEFT JOIN users o ON c.assigned_officer_id = o.id
    LEFT JOIN users e ON c.assigned_expert_id = e.id
    """

    if role == "farmer":
        cursor.execute(base_query + " WHERE c.farmer_id = ? ORDER BY c.created_at DESC", (user_id,))
    elif role == "extension_officer":
        if district:
            cursor.execute(base_query + " WHERE c.assigned_officer_id = ? OR fld.study_area_id LIKE ? ORDER BY c.created_at DESC", (user_id, f"%{district.lower()}%"))
        else:
            cursor.execute(base_query + " WHERE c.assigned_officer_id = ? ORDER BY c.created_at DESC", (user_id,))
    elif role == "agriculture_expert":
        cursor.execute(base_query + " WHERE c.assigned_expert_id = ? OR c.status IN ('ESCALATED_TO_EXPERT', 'EXPERT_REVIEW') ORDER BY c.created_at DESC", (user_id,))
    else:  # Admin
        cursor.execute(base_query + " ORDER BY c.created_at DESC")

    rows = cursor.fetchall()
    conn.close()
    return [dict(r) for r in rows]


def create_case_from_quick_crop_check(
    farmer_id: str,
    field_id: str,
    hazard_type: str,
    title: str,
    description: str,
    ai_diagnosis: str,
    ai_confidence: float,
    priority: str = "HIGH",
) -> str:
    """Create a new case from a farmer's Quick Crop Check diagnostic scan."""
    conn = get_db_connection()
    cursor = conn.cursor()

    case_id = f"case-{secrets.token_hex(4)}"
    case_num = f"CASE-2026-{secrets.randbelow(900) + 100}"
    now = datetime.now(timezone.utc).isoformat()

    # Find default officer for the field
    cursor.execute("SELECT id FROM users WHERE role = 'extension_officer' AND status = 'active' LIMIT 1")
    officer_row = cursor.fetchone()
    officer_id = officer_row[0] if officer_row else None

    # Find default expert
    cursor.execute("SELECT id FROM users WHERE role = 'agriculture_expert' AND status = 'active' LIMIT 1")
    expert_row = cursor.fetchone()
    expert_id = expert_row[0] if expert_row else None

    cursor.execute("""
    INSERT INTO cases (id, case_number, farmer_id, field_id, assigned_officer_id, assigned_expert_id,
                       hazard_type, title, description, ai_diagnosis, ai_confidence, status, priority, created_at, updated_at)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'OPEN', ?, ?, ?)
    """, (case_id, case_num, farmer_id, field_id, officer_id, expert_id, hazard_type, title, description, ai_diagnosis, ai_confidence, priority, now, now))

    cursor.execute("""
    INSERT INTO case_notes (id, case_id, author_id, author_role, note_type, content, created_at)
    VALUES (?, ?, ?, 'farmer', 'FARMER_REQUEST', ?, ?)
    """, (f"note-{secrets.token_hex(4)}", case_id, farmer_id, f"Quick Crop Check scan submitted: {ai_diagnosis} ({ai_confidence:.1%}). Farmer requested field review.", now))

    conn.commit()
    conn.close()
    return case_num


def add_inspection_report(case_id: str, officer_id: str, field_id: str, observed_symptoms: str, incidence_pct: float, officer_notes: str) -> bool:
    """Extension Officer logs ground inspection report."""
    conn = get_db_connection()
    cursor = conn.cursor()
    now = datetime.now(timezone.utc).isoformat()

    report_id = f"insp-{secrets.token_hex(4)}"
    cursor.execute("""
    INSERT INTO inspection_reports (id, case_id, officer_id, field_id, observed_symptoms, incidence_pct, officer_notes, created_at)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """, (report_id, case_id, officer_id, field_id, observed_symptoms, float(incidence_pct), officer_notes, now))

    cursor.execute("""
    UPDATE cases SET status = 'FIELD_INSPECTION', updated_at = ? WHERE id = ?
    """, (now, case_id))

    cursor.execute("""
    INSERT INTO case_notes (id, case_id, author_id, author_role, note_type, content, created_at)
    VALUES (?, ?, ?, 'extension_officer', 'OFFICER_INSPECTION', ?, ?)
    """, (f"note-{secrets.token_hex(4)}", case_id, officer_id, f"Ground Inspection logged: {observed_symptoms} (Incidence: {incidence_pct:.0f}%). Notes: {officer_notes}", now))

    conn.commit()
    conn.close()
    return True


def escalate_case_to_expert(case_id: str, officer_id: str, escalation_reason: str) -> bool:
    """Extension Officer escalates a complex case to Agricultural Experts."""
    conn = get_db_connection()
    cursor = conn.cursor()
    now = datetime.now(timezone.utc).isoformat()

    cursor.execute("""
    UPDATE cases SET status = 'ESCALATED_TO_EXPERT', updated_at = ? WHERE id = ?
    """, (now, case_id))

    cursor.execute("""
    INSERT INTO case_notes (id, case_id, author_id, author_role, note_type, content, created_at)
    VALUES (?, ?, ?, 'extension_officer', 'SYSTEM_ALERT', ?, ?)
    """, (f"note-{secrets.token_hex(4)}", case_id, officer_id, f"Escalated to Agricultural Expert Panel: {escalation_reason}", now))

    conn.commit()
    conn.close()
    return True


def submit_expert_advisory(case_id: str, expert_id: str, headline: str, treatment_plan: str, scientific_notes: str) -> bool:
    """Agricultural Expert publishes validated advisory."""
    conn = get_db_connection()
    cursor = conn.cursor()
    now = datetime.now(timezone.utc).isoformat()

    adv_id = f"adv-{secrets.token_hex(4)}"
    cursor.execute("""
    INSERT INTO expert_advisories (id, case_id, expert_id, advisory_headline, treatment_plan, scientific_notes, created_at)
    VALUES (?, ?, ?, ?, ?, ?, ?)
    """, (adv_id, case_id, expert_id, headline, treatment_plan, scientific_notes, now))

    cursor.execute("""
    UPDATE cases SET status = 'RESOLVED', updated_at = ? WHERE id = ?
    """, (now, case_id))

    cursor.execute("""
    INSERT INTO case_notes (id, case_id, author_id, author_role, note_type, content, created_at)
    VALUES (?, ?, ?, 'agriculture_expert', 'EXPERT_ADVISORY', ?, ?)
    """, (f"note-{secrets.token_hex(4)}", case_id, expert_id, f"Expert Advisory Issued: {headline}. Treatment: {treatment_plan}", now))

    conn.commit()
    conn.close()
    return True
