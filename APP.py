import streamlit as st
import sqlite3
import pandas as pd
import numpy as np
import altair as alt
import hashlib, os, json
from datetime import datetime, date, time, timedelta

# -------- optional forecasting (Prophet) ----------
HAVE_PROPHET = True
try:
    from prophet import Prophet
except Exception:
    HAVE_PROPHET = False

# --------------- DB HELPERS -----------------------
DB_PATH = "eq_app.db"

def get_conn():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL;")
    return conn

def init_db():
    conn = get_conn()
    conn.execute("""
    CREATE TABLE IF NOT EXISTS users(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        email TEXT UNIQUE,
        name TEXT,
        age INTEGER,
        gender TEXT,
        role TEXT,
        phone TEXT,
        pwd_hash TEXT,
        created_at TEXT
    );
    """)
    conn.execute("""
    CREATE TABLE IF NOT EXISTS assessment(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER,
        taken_at TEXT,
        self_awareness INTEGER,
        regulation INTEGER,
        empathy INTEGER,
        social INTEGER,
        total INTEGER,
        FOREIGN KEY(user_id) REFERENCES users(id)
    );
    """)
    conn.execute("""
    CREATE TABLE IF NOT EXISTS checkins(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER,
        dt TEXT,
        mood TEXT,            -- one of 😀🙂😐😟😢😠😴
        stress INTEGER,       -- 1-5
        sleep_hours REAL,
        tags TEXT,            -- JSON list
        note TEXT,
        FOREIGN KEY(user_id) REFERENCES users(id)
    );
    """)
    # Schedule events for personalized Weekly Assessment scenarios
    conn.execute("""
    CREATE TABLE IF NOT EXISTS schedule_events(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER,
        start TEXT,
        "end" TEXT,
        title TEXT,
        location TEXT,
        notes TEXT,
        source TEXT,
        FOREIGN KEY(user_id) REFERENCES users(id)
    );
    """)
    # Weekly Assessments (W1..W4)
    conn.execute("""
    CREATE TABLE IF NOT EXISTS weekly_assessments(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER,
        week_label TEXT,
        week_start TEXT,
        week_end TEXT,
        month INTEGER,
        year INTEGER,
        submitted_at TEXT,
        answers TEXT,
        score REAL,
        FOREIGN KEY(user_id) REFERENCES users(id)
    );
    """)
    conn.commit()
    conn.close()

def sha256(text: str) -> str:
    salt = os.environ.get("EQ_APP_SALT", "eq_demo_salt")
    return hashlib.sha256((salt + text).encode()).hexdigest()

def create_user(email, name, age, gender, role, phone, pwd):
    conn = get_conn()
    try:
        conn.execute("""INSERT INTO users(email,name,age,gender,role,phone,pwd_hash,created_at)
                        VALUES(?,?,?,?,?,?,?,?)""",
                     (email, name, age, gender, role, phone, sha256(pwd), datetime.utcnow().isoformat()))
        conn.commit()
        return True, "Registered successfully"
    except sqlite3.IntegrityError:
        return False, "This email is already registered."
    finally:
        conn.close()

def get_user(email, pwd=None):
    conn = get_conn()
    if pwd is None:
        row = conn.execute("SELECT * FROM users WHERE email=?", (email,)).fetchone()
    else:
        row = conn.execute("SELECT * FROM users WHERE email=? AND pwd_hash=?",
                           (email, sha256(pwd))).fetchone()
    conn.close()
    return row

def insert_assessment(user_id, sa, reg, emp, soc):
    total = sa + reg + emp + soc
    conn = get_conn()
    conn.execute("""INSERT INTO assessment(user_id,taken_at,self_awareness,regulation,empathy,social,total)
                    VALUES(?,?,?,?,?,?,?)""",
                 (user_id, datetime.utcnow().isoformat(), sa, reg, emp, soc, total))
    conn.commit()
    conn.close()

def latest_assessment(user_id):
    conn = get_conn()
    row = conn.execute("""SELECT taken_at,self_awareness,regulation,empathy,social,total
                          FROM assessment WHERE user_id=? ORDER BY taken_at DESC LIMIT 1""",
                       (user_id,)).fetchone()
    conn.close()
    return row

def insert_checkin(user_id, dt, mood, stress, sleep_hours, tags, note):
    conn = get_conn()
    conn.execute("""INSERT INTO checkins(user_id,dt,mood,stress,sleep_hours,tags,note)
                    VALUES(?,?,?,?,?,?,?)""",
                 (user_id, dt, mood, stress, sleep_hours, json.dumps(tags), note))
    conn.commit()
    conn.close()

def fetch_checkins_df(user_id):
    conn = get_conn()
    rows = conn.execute("SELECT dt,mood,stress,sleep_hours,tags,note FROM checkins WHERE user_id=? ORDER BY dt",
                        (user_id,)).fetchall()
    conn.close()
    if not rows:
        return pd.DataFrame(columns=["dt","mood","stress","sleep_hours","tags","note"])
    df = pd.DataFrame(rows, columns=["dt","mood","stress","sleep_hours","tags","note"])
    # Robust ISO8601 parsing (with or without microseconds)
    df["dt"] = pd.to_datetime(df["dt"], format="ISO8601", errors="coerce")
    df["tags"] = df["tags"].apply(lambda x: json.loads(x) if x else [])
    mood_map = {"😀":5,"🙂":4,"😐":3,"😟":2,"😢":1,"😠":1,"😴":2}
    df["mood_score"] = df["mood"].map(mood_map).fillna(3)
    return df

# ---- Schedule DB helpers ----
def add_schedule_event(user_id, start_dt, end_dt, title, location="", notes="", source="manual"):
    conn = get_conn()
    conn.execute("""INSERT INTO schedule_events(user_id,start,"end",title,location,notes,source)
                    VALUES(?,?,?,?,?,?,?)""",
                 (user_id, start_dt.isoformat(), end_dt.isoformat() if end_dt else None, title, location, notes, source))
    conn.commit()
    conn.close()

def list_schedule_events(user_id, start_range=None, end_range=None):
    conn = get_conn()
    if start_range and end_range:
        rows = conn.execute("""
            SELECT start,"end",title,location,notes,source FROM schedule_events
            WHERE user_id=? AND start>=? AND start<? ORDER BY start
        """, (user_id, start_range.isoformat(), end_range.isoformat())).fetchall()
    else:
        rows = conn.execute("""
            SELECT start,"end",title,location,notes,source FROM schedule_events
            WHERE user_id=? ORDER BY start
        """, (user_id,)).fetchall()
    conn.close()
    if not rows:
        return pd.DataFrame(columns=["start","end","title","location","notes","source"])
    df = pd.DataFrame(rows, columns=["start","end","title","location","notes","source"])
    # Robust ISO8601 parsing for schedule
    df["start"] = pd.to_datetime(df["start"], format="ISO8601", errors="coerce")
    df["end"] = pd.to_datetime(df["end"], format="ISO8601", errors="coerce")
    return df

# ---- Weekly Assessment DB helpers ----
def get_weekly_assessment(user_id, year, month, week_label):
    conn = get_conn()
    row = conn.execute("""
        SELECT id, week_label, week_start, week_end, submitted_at, answers, score
        FROM weekly_assessments
        WHERE user_id=? AND year=? AND month=? AND week_label=?
        ORDER BY submitted_at DESC LIMIT 1
    """, (user_id, year, month, week_label)).fetchone()
    conn.close()
    return row

def save_weekly_assessment(user_id, year, month, week_label, week_start, week_end, answers: dict, score: float):
    conn = get_conn()
    conn.execute("""
        INSERT INTO weekly_assessments(user_id,week_label,week_start,week_end,month,year,submitted_at,answers,score)
        VALUES(?,?,?,?,?,?,?,?,?)
    """, (user_id, week_label, week_start.isoformat(), week_end.isoformat(), month, year,
          datetime.utcnow().isoformat(), json.dumps(answers), float(score)))
    conn.commit()
    conn.close()

# --------------- UI UTIL --------------------------
st.set_page_config(page_title="EQ Coach", page_icon="🧠", layout="wide")
init_db()

def ensure_ss_defaults():
    if "page" not in st.session_state:
        st.session_state.page = "Login"
    if "user" not in st.session_state:
        st.session_state.user = None
    if "selected_mood" not in st.session_state:
        st.session_state.selected_mood = None
    if "course_progress" not in st.session_state:
        st.session_state.course_progress = {}
    if "wa_mode" not in st.session_state:
        st.session_state.wa_mode = "overview"
    if "wa_week_label" not in st.session_state:
        st.session_state.wa_week_label = None
    if "wa_week_range" not in st.session_state:
        st.session_state.wa_week_range = None

ensure_ss_defaults()

# ================== THEME + POLISH ==================
def _palette_for_mood(mood: str):
    if mood == "Happy":   # Pink-ish
        return dict(bg="#FFE4EC", text="#1f1f1f", primary="#ff4d94", accent="#ff85b3",
                    btn_text="#1f1f1f", sidebar_bg="#ffd3e1", card_bg="#fff6f9", grid="#1f1f1f33")
    if mood == "Sad":     # Grey
        return dict(bg="#ECECEC", text="#1b1b1b", primary="#6b7280", accent="#9ca3af",
                    btn_text="#ffffff", sidebar_bg="#e0e0e0", card_bg="#f4f4f5", grid="#00000022")
    if mood == "Neutral": # Teal
        return dict(bg="#E6F5F5", text="#073b3b", primary="#007f7f", accent="#33bcbc",
                    btn_text="#ffffff", sidebar_bg="#d4efef", card_bg="#f2fbfb", grid="#073b3b22")
    if mood == "Angry":   # Dark
        return dict(bg="#0e0e0e", text="#f5f5f5", primary="#ff4d4d", accent="#ff7878",
                    btn_text="#ffffff", sidebar_bg="#141414", card_bg="#141414", grid="#f5f5f522")
    return dict(bg="#ffffff", text="#111111", primary="#3b82f6", accent="#60a5fa",
                btn_text="#ffffff", sidebar_bg="#f6f7fb", card_bg="#ffffff", grid="#00000022")

def _enable_altair_theme(name: str, pal: dict):
    theme_dict = {
        "config": {
            "background": "transparent",
            "title": {"color": pal["text"], "fontSize": 14, "fontWeight": 600},
            "axis": {"labelColor": pal["text"], "titleColor": pal["text"], "gridColor": pal["grid"]},
            "legend": {"labelColor": pal["text"], "titleColor": pal["text"]},
            "range": {
                "category": [pal["primary"], pal["accent"], "#7c3aed", "#22c55e", "#f59e0b", "#ef4444"],
                "heatmap": ["#0c0c0c", pal["accent"], pal["primary"], "#fafafa"]
            }
        }
    }
    alt.themes.register(name, lambda: theme_dict)
    alt.themes.enable(name)

def apply_mood_theme_and_styles():
    mood = st.session_state.get("selected_mood")
    pal = _palette_for_mood(mood) if mood else _palette_for_mood("default")
    st.markdown(f"""
    <style>
    :root {{
        --bg: {pal['bg']};
        --text: {pal['text']};
        --primary: {pal['primary']};
        --accent: {pal['accent']};
        --btn-text: {pal['btn_text']};
        --sidebar-bg: {pal['sidebar_bg']};
        --card-bg: {pal['card_bg']};
        --muted: #8b8b8b;
        --shadow: 0 10px 30px rgba(0,0,0,0.08);
        --radius: 16px;
    }}
    .stApp {{ background-color: var(--bg) !important; color: var(--text) !important; }}
    [data-testid="stHeader"] {{ background: linear-gradient(90deg, var(--bg) 0%, var(--card-bg) 100%) !important; }}
    [data-testid="stSidebar"] {{ background-color: var(--sidebar-bg) !important; color: var(--text) !important; }}
    [data-testid="stSidebar"] * {{ color: var(--text) !important; }}
    h1, h2, h3, h4, h5, h6 {{ color: var(--text) !important; margin-bottom: 0.35rem; }}
    .page-subtitle {{ color: var(--muted); margin-top: 0; margin-bottom: 1rem; }}
    .card {{
        background: var(--card-bg); border-radius: var(--radius); padding: 18px;
        box-shadow: var(--shadow); border: 1px solid rgba(0,0,0,0.04); margin-bottom: 16px;
    }}
    .two-col {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }}
    .three-col {{ display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 16px; }}
    @media (max-width: 1100px) {{ .two-col, .three-col {{ grid-template-columns: 1fr; }} }}
    .stButton>button {{
        background: linear-gradient(180deg, var(--primary), var(--accent));
        color: var(--btn-text) !important; border: none !important; border-radius: 999px !important;
        padding: 0.5rem 1rem !important; box-shadow: 0 6px 16px rgba(0,0,0,0.12);
        transition: all .15s ease;
    }}
    .stButton>button:hover {{ transform: translateY(-1px) scale(1.01); filter: brightness(1.03); }}
    input, textarea, select, .stTextInput>div>div>input, .stDateInput input, .stNumberInput input {{
        background: var(--card-bg) !important; color: var(--text) !important;
        border-radius: 12px !important; border: 1px solid rgba(0,0,0,0.08) !important;
    }}
    .stTabs [data-baseweb="tab"] {{ background: var(--card-bg); border-radius: 999px; margin-right: 8px;
        border: 1px solid rgba(0,0,0,0.06); }}
    [data-testid="stDataFrame"] {{ background: var(--card-bg) !important; border-radius: var(--radius); box-shadow: var(--shadow); }}
    [data-testid="stMetric"] {{ background: var(--card-bg); border-radius: 16px; padding: 10px 14px;
        box-shadow: var(--shadow); border: 1px solid rgba(0,0,0,0.04); }}
    .stProgress > div > div > div > div {{
        background: linear-gradient(90deg, var(--primary), var(--accent)) !important; border-radius: 999px !important;
    }}
    .badge {{ display:inline-flex; align-items:center; gap:.4rem; padding:.2rem .6rem; border-radius:999px;
        font-size:.85rem; border:1px solid rgba(0,0,0,0.06); box-shadow: var(--shadow); }}
    .badge-ok {{ background:#e7f7ed; color:#0e7a3e; }}
    .badge-warn {{ background:#fff1f2; color:#b91c1c; }}
    .badge-neutral {{ background:#eef2ff; color:#3730a3; }}
    .appbar {{
        width: 100%; background: linear-gradient(90deg, var(--card-bg) 0%, var(--bg) 100%);
        border-radius: 20px; padding: 14px 18px; box-shadow: var(--shadow);
        border: 1px solid rgba(0,0,0,0.04); margin-bottom: 16px;
        display:flex; align-items:center; justify-content:space-between; gap:12px;
    }}
    .brand {{ display:flex; align-items:center; gap:.6rem; font-weight:700; font-size:1.05rem; }}
    .brand-mark {{ width:34px; height:34px; border-radius:10px; background: linear-gradient(180deg, var(--primary), var(--accent));
        display:flex; align-items:center; justify-content:center; color:white; }}
    .right-tools {{ display:flex; align-items:center; gap:.6rem; }}
    .avatar {{ width:32px; height:32px; border-radius:999px; background: var(--primary); color:#fff;
        display:flex; align-items:center; justify-content:center; font-weight:700; }}
    .app-footer {{ margin-top: 18px; padding: 8px 12px; border-radius: 14px; background: var(--card-bg);
        border: 1px solid rgba(0,0,0,0.05); color: var(--muted); font-size: .9rem; text-align:center; box-shadow: var(--shadow); }}
    </style>
    """, unsafe_allow_html=True)
    _enable_altair_theme(f"mood_polished_{(mood or 'default').lower()}", pal)

def badge(text, kind="neutral"):
    color_class = {"ok":"badge-ok", "warn":"badge-warn", "neutral":"badge-neutral"}.get(kind, "badge-neutral")
    st.markdown(f'<span class="badge {color_class}">{text}</span>', unsafe_allow_html=True)

def appbar():
    user = st.session_state.get("user")
    name = (user and user.get("name")) or "Guest"
    initials = "".join([p[0] for p in name.split()[:2]]).upper()
    mood = st.session_state.get("selected_mood") or "—"
    mood_emoji = {"Happy":"😀","Sad":"😢","Neutral":"😐","Angry":"😠"}.get(mood, "🙂")
    st.markdown(f"""
    <div class="appbar">
      <div class="brand">
        <div class="brand-mark">🧠</div>
        <div>EQ Coach <span class="page-subtitle">· smarter emotional fitness</span></div>
      </div>
      <div class="right-tools">
        <span class="badge badge-neutral">Mood: {mood_emoji} {mood}</span>
        <div class="avatar">{initials[:2]}</div>
      </div>
    </div>
    """, unsafe_allow_html=True)

def page_title(title:str, subtitle:str=""):
    st.markdown(f"<h2>{title}</h2>", unsafe_allow_html=True)
    if subtitle:
        st.markdown(f'<div class="page-subtitle">{subtitle}</div>', unsafe_allow_html=True)

apply_mood_theme_and_styles()

# ================== NAV ==================
def sidebar_nav():
    if st.session_state.user:
        st.sidebar.markdown("### 🧭 Navigation")
        return st.sidebar.radio("Navigate", [
            "Dashboard", "EQ Assessment", "Daily Check-in", "Insights",
            "Exercises", "Progress", "Library", "Weekly Assessment", "Settings / Logout"
        ], label_visibility="collapsed")
    else:
        return st.sidebar.radio("Navigate", ["Login / Register"])

# ================== MOOD POPUP VIEW ==================
def mood_popup_view():
    page_title("🌈 What is your mood today?", "Pick one and then tap Next to continue.")
    moods = {"Happy": ("#FFC0CB", "😀 Happy"), "Sad": ("#808080", "😢 Sad"),
             "Neutral": ("#008080", "😐 Neutral"), "Angry": ("#000000", "😠 Angry")}
    cols = st.columns(4)
    for i, (m, (_color, label)) in enumerate(moods.items()):
        with cols[i]:
            if st.button(label, key=f"btn_{m}"):
                st.session_state.selected_mood = m
                st.rerun()
    if st.session_state.selected_mood:
        badge(f"You chose: {st.session_state.selected_mood}", "ok")
    st.write("")
    if st.button("Next ➡️"):
        st.session_state.page = "Dashboard"
        st.rerun()

# ================== AUTH ==================
def login_register_view():
    page_title("Welcome to EQ Coach 🧠", "Login or create an account")
    tabs = st.tabs(["Login", "Register"])
    with tabs[0]:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.subheader("Login")
        email = st.text_input("Email", key="login_email")
        pwd = st.text_input("Password", type="password", key="login_pwd")
        if st.button("Login"):
            row = get_user(email, pwd)
            if row:
                st.success("Welcome back!")
                st.session_state.user = {
                    "id": row[0], "email": row[1], "name": row[2], "age": row[3],
                    "gender": row[4], "role": row[5], "phone": row[6]
                }
                st.session_state.page = "MoodPopup"
                st.rerun()
            else:
                st.error("Invalid credentials.")
        st.markdown('</div>', unsafe_allow_html=True)
    with tabs[1]:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.subheader("Register")
        c1, c2 = st.columns(2)
        with c1:
            name = st.text_input("Full Name")
            age = st.number_input("Age", min_value=10, max_value=100, step=1)
            gender = st.selectbox("Gender", ["Prefer not to say","Female","Male","Other"])
        with c2:
            role = st.selectbox("You are a…", ["Student","Professional","Other"])
            phone = st.text_input("Contact Number")
        email2 = st.text_input("Email")
        pwd2 = st.text_input("Create Password", type="password")
        pwd3 = st.text_input("Confirm Password", type="password")
        if st.button("Create Account"):
            if not email2 or not pwd2:
                st.warning("Email & password are required.")
            elif pwd2 != pwd3:
                st.error("Passwords do not match.")
            else:
                ok, msg = create_user(email2, name, age, gender, role, phone, pwd2)
                if ok:
                    st.success(msg + " Please login now.")
                else:
                    st.error(msg)
        st.markdown('</div>', unsafe_allow_html=True)

# -------------------- EQ Assessment --------------------
def eq_assessment_view():
    page_title("Baseline EQ Assessment", "Rate each item (1 = Strongly Disagree … 5 = Strongly Agree)")
    st.markdown('<div class="card">', unsafe_allow_html=True)
    def likert(q): return st.slider(q, 1, 5, 3)
    with st.form("eq_form"):
        st.markdown("##### Self-Awareness")
        sa = likert("I can accurately name what I'm feeling in the moment.") \
           + likert("I reflect on my emotions and where they come from.") \
           + likert("I notice how my body reacts to emotions (heart rate, tension).")
        st.markdown("##### Emotional Regulation")
        reg = likert("I can stay calm under pressure.") \
            + likert("I use strategies (breathing, breaks) to manage strong emotions.") \
            + likert("I recover quickly after setbacks.")
        st.markdown("##### Empathy")
        emp = likert("I can sense when others are upset, even if they don’t say it.") \
            + likert("I listen to understand, not just to reply.") \
            + likert("I consider other perspectives before reacting.")
        st.markdown("##### Social Skills")
        soc = likert("I communicate clearly, even in difficult conversations.") \
            + likert("I collaborate well in groups.") \
            + likert("I handle conflicts constructively.")
        submitted = st.form_submit_button("Save Assessment")
    st.markdown('</div>', unsafe_allow_html=True)
    if submitted:
        insert_assessment(st.session_state.user["id"], sa, reg, emp, soc)
        st.success("Assessment saved. Your personalized plan will adapt accordingly.")
    latest = latest_assessment(st.session_state.user["id"])
    if latest:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        _, sa_l, reg_l, emp_l, soc_l, total = latest
        df = pd.DataFrame({"Domain": ["Self-Awareness","Regulation","Empathy","Social"],
                           "Score": [sa_l, reg_l, emp_l, soc_l]})
        st.caption("Your latest profile")
        radar_chart(df, title="")
        st.markdown('</div>', unsafe_allow_html=True)

def radar_chart(df, title="Radar"):
    df2 = df.copy()
    df2 = pd.concat([df2, df2.iloc[[0]]])  # close loop
    df2["theta"] = np.linspace(0, 2*np.pi, len(df2))
    df2["x"] = np.cos(df2["theta"]) * df2["Score"]
    df2["y"] = np.sin(df2["theta"]) * df2["Score"]
    base = alt.Chart(df2).mark_line(point=True).encode(
        x=alt.X("x:Q", axis=None), y=alt.Y("y:Q", axis=None), tooltip=["Domain","Score"]
    ).properties(height=300)
    st.altair_chart(base, use_container_width=True)
    if title:
        st.caption(title)

# ================== DAILY PLAN ENGINE ==================
def _factor_scores(mood_emoji, stress, sleep_hours, tags):
    scores = []
    mood_weight = {"😀": 1.0, "🙂": 0.5, "😐": 0.0, "😟": -0.5, "😢": -1.0, "😠": -1.0, "😴": -0.25}
    scores.append(("Mood baseline", mood_weight.get(mood_emoji, 0.0)))
    if stress is not None:
        s = {1: 0.5, 2: 0.2, 3: 0.0, 4: -0.5, 5: -1.0}.get(int(stress), 0.0)
        scores.append(("Stress", s))
    if sleep_hours is not None:
        sh = float(sleep_hours)
        if sh >= 7.5: scores.append(("Sleep", 0.6))
        elif sh >= 6.5: scores.append(("Sleep", 0.3))
        elif sh >= 5: scores.append(("Sleep", -0.4))
        else: scores.append(("Sleep", -0.8))
    tags = set(tags or [])
    tag_impacts = {"exam": -0.5, "deadline": -0.5, "screen-time": -0.4, "commute": -0.2, "meeting": -0.2,
                   "social": 0.4, "workout": 0.5, "break": 0.2, "family": 0.1}
    tag_score = sum(tag_impacts.get(t, 0) for t in tags)
    if tag_score != 0:
        scores.append(("Context tags", max(min(tag_score, 1.0), -1.0)))
    return scores

def _weak_domain_from_assessment(latest):
    if not latest: return None
    _, sa, reg, emp, soc, _ = latest
    return min([("Self-Awareness", sa), ("Regulation", reg), ("Empathy", emp), ("Social", soc)],
               key=lambda x: x[1])[0]

def _tasks_for_today(mood_emoji, stress, sleep_hours, tags, weak_domain):
    tasks = []
    if mood_emoji in ("😠",):
        tasks += ["90-second **pause** + 2 rounds **box breathing (4-4-4-4)** before any reply.",
                  "Physical offload: **10 push-ups** or **3-min brisk walk**.",
                  "Write a **one-line reframe** (What else could be true?)."]
    elif mood_emoji in ("😢", "😟"):
        tasks += ["**3 good things** (gratitude) in 2 minutes.",
                  "**Sunlight + 10-min walk** today.",
                  "Message a friend: **“Quick check-in?”**"]
    elif mood_emoji in ("😐",):
        tasks += ["**2-min savoring**: note 3 neutral→positive moments.",
                  "**Micro-goal**: 1 tiny task you can finish in 10 minutes.",
                  "Start 1 conversation with a **curious question**."]
    else:
        tasks += ["**Pay it forward**: small kindness today.",
                  "**Capture a win**: one-line journal entry.",
                  "Protect sleep window tonight."]
    if stress is not None and int(stress) >= 4:
        tasks += ["**Pomodoro 45/5** × 3 with strict 5-min breaks.",
                  "**Caffeine cut-off** 8 hours before bed."]
    if sleep_hours is not None and float(sleep_hours) < 6.5:
        tasks += ["**Daylight exposure** 10–15 min before noon.",
                  "**No screens** 60 min before bed."]
    tags = set(tags or [])
    if "exam" in tags or "deadline" in tags:
        tasks += ["**Timebox** 2 focused blocks (25-5-25-5) on the highest-leverage task."]
    if "screen-time" in tags:
        tasks += ["**20-20-20** rule for screens: every 20 min, 20 sec look 20 ft away."]
    if "social" not in tags:
        tasks += ["**15-min call/text** with someone supportive."]
    if weak_domain == "Self-Awareness":
        tasks += ["Evening **trigger journal**: Event → Emotion → Thought → Action → Outcome."]
    elif weak_domain == "Regulation":
        tasks += ["When upset: **Name it → Breathe → Decide** (write 1 sentence each)."]
    elif weak_domain == "Empathy":
        tasks += ["Practice **reflective listening** once: “So you’re feeling… because…”"]
    elif weak_domain == "Social":
        tasks += ["Use **B.L.U.F.** in one message: Bottom Line Up Front."]
    seen = set(); compact = []
    for t in tasks:
        if t not in seen:
            compact.append(t); seen.add(t)
    return compact[:7]

def _render_impact_chart(scores):
    if not scores: return
    df = pd.DataFrame(scores, columns=["Factor", "Impact"])
    chart = alt.Chart(df).mark_bar().encode(
        x=alt.X("Impact:Q", scale=alt.Scale(domain=[-1, 1])),
        y=alt.Y("Factor:N", sort="-x"),
        tooltip=["Factor","Impact"]
    ).properties(height=220)
    st.altair_chart(chart, use_container_width=True)

# -------------------- Daily Check-in --------------------
def daily_checkin_view():
    page_title("Daily Check-in", "Log your day and get a personalized plan")
    st.markdown('<div class="card">', unsafe_allow_html=True)
    c1, c2, c3 = st.columns([2,1,1])
    with c1:
        dtt = st.date_input("Date", value=date.today())
        mood = st.select_slider("Mood", options=["😢","😠","😟","😐","🙂","😀","😴"], value="🙂")
    with c2:
        stress = st.slider("Stress (1 Low – 5 High)", 1, 5, 2)
    with c3:
        sleep = st.number_input("Sleep Hours", min_value=0.0, max_value=24.0, value=7.0, step=0.5)
    tags = st.multiselect("Tags (choose any)", ["exam","deadline","social","family","workout","commute","screen-time","meeting","break"])
    note = st.text_area("Anything you'd like to add?")
    new_saved = False
    if st.button("Save Check-in"):
        dt_iso = datetime(dtt.year, dtt.month, dtt.day).isoformat()
        insert_checkin(st.session_state.user["id"], dt_iso, mood, stress, sleep, tags, note)
        st.success("Saved!")
        new_saved = True
    st.markdown('</div>', unsafe_allow_html=True)

    df = fetch_checkins_df(st.session_state.user["id"])
    if not df.empty:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.subheader("Recent Entries")
        st.dataframe(df.sort_values("dt", ascending=False).head(10), use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("Today's Personalized EQ Plan")
    latest = latest_assessment(st.session_state.user["id"])
    weak_domain = _weak_domain_from_assessment(latest)
    if new_saved:
        ref_mood, ref_stress, ref_sleep, ref_tags = mood, stress, sleep, tags
    else:
        if df.empty:
            st.info("Add a check-in to get a personalized plan.")
            st.markdown('</div>', unsafe_allow_html=True)
            return
        last = df.iloc[-1]
        ref_mood, ref_stress = last["mood"], int(last["stress"]) if pd.notna(last["stress"]) else None
        ref_sleep = float(last["sleep_hours"]) if pd.notna(last["sleep_hours"]) else None
        ref_tags = list(last["tags"])
    scores = _factor_scores(ref_mood, ref_stress, ref_sleep, ref_tags)
    _render_impact_chart(scores)
    if scores:
        drivers = sorted(scores, key=lambda x: abs(x[1]), reverse=True)[:3]
        for name, val in drivers:
            st.write(f"• **{name}** is influencing your EQ today ({'+' if val>=0 else ''}{val:.2f}).")
    tasks = _tasks_for_today(ref_mood, ref_stress, ref_sleep, ref_tags, weak_domain)
    st.markdown("**Do these 3 quick things now:**")
    for i, t in enumerate(tasks[:3], 1):
        st.checkbox(f"{i}. {t}", key=f"now_task_{i}")
    st.markdown("**Mid-day booster:**")
    for i, t in enumerate(tasks[3:5], 1):
        st.checkbox(f"{i}. {t}", key=f"mid_task_{i}")
    st.markdown("**Evening wind-down:**")
    for i, t in enumerate(tasks[5:], 1):
        st.checkbox(f"{i}. {t}", key=f"eve_task_{i}")
    st.caption("These tasks are tailored from today’s mood, stress, sleep, and context tags.")
    st.markdown('</div>', unsafe_allow_html=True)

# -------------------- Insights --------------------
def insights_view():
    page_title("Insights", "See trends and what’s driving your EQ")
    df = fetch_checkins_df(st.session_state.user["id"])
    latest = latest_assessment(st.session_state.user["id"])
    if df.empty:
        st.info("Add some daily check-ins to unlock insights.")
        return

    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("Mood & Stress Trend (Last 30 days)")
    d30 = df[df["dt"] >= (pd.Timestamp.today() - pd.Timedelta(days=30))]
    if not d30.empty:
        trend = d30[["dt","mood_score","stress"]].melt("dt", var_name="metric", value_name="value")
        line = alt.Chart(trend).mark_line(point=True).encode(
            x="dt:T", y="value:Q", color="metric:N", tooltip=["dt","metric","value"]
        ).properties(height=320)
        st.altair_chart(line, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("Sleep vs Mood")
    if df["sleep_hours"].notna().sum() >= 5:
        scatter = alt.Chart(df).mark_circle(size=90).encode(
            x=alt.X("sleep_hours:Q", title="Sleep (hours)"),
            y=alt.Y("mood_score:Q", title="Mood Score"),
            tooltip=["dt","sleep_hours","mood","stress"]
        ).properties(height=320)
        st.altair_chart(scatter, use_container_width=True)
        corr = np.corrcoef(df["sleep_hours"].fillna(0), df["mood_score"].fillna(0))[0,1]
        st.caption(f"Correlation (sleep ↔ mood): **{corr:.2f}**")
    else:
        st.info("Add at least 5 entries with sleep hours to see this chart.")
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("Which tags affect your mood?")
    tag_rows = []
    for _, r in df.iterrows():
        for t in r["tags"]:
            tag_rows.append({"tag": t, "mood_score": r["mood_score"]})
    tag_df = pd.DataFrame(tag_rows)
    if not tag_df.empty:
        agg = tag_df.groupby("tag", as_index=False)["mood_score"].mean().sort_values("mood_score")
        bar = alt.Chart(agg).mark_bar().encode(
            x="mood_score:Q", y=alt.Y("tag:N", sort="-x"), tooltip=["tag","mood_score"]
        ).properties(height=320)
        st.altair_chart(bar, use_container_width=True)
        st.caption("Lower bars = tags associated with lower mood.")
    else:
        st.info("Start adding tags (exam, workout, social, etc.) in your daily check-ins.")
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("Mood Forecast (next 7 days)")
    df = fetch_checkins_df(st.session_state.user["id"])
    if HAVE_PROPHET and len(df) >= 7:
        tmp = df[["dt","mood_score"]].rename(columns={"dt":"ds","mood_score":"y"})
        model = Prophet(daily_seasonality=True, weekly_seasonality=True)
        model.fit(tmp)
        future = model.make_future_dataframe(periods=7)
        pred = model.predict(future)[["ds","yhat"]].tail(14)
        pred["type"] = ["history"]*(len(pred)-7) + ["forecast"]*7
        ch = alt.Chart(pred).mark_line(point=True).encode(
            x="ds:T", y=alt.Y("yhat:Q", title="Mood (predicted)"), color="type:N"
        ).properties(height=320)
        st.altair_chart(ch, use_container_width=True)
        st.caption("Prophet models seasonality (e.g., weekends/exams).")
    else:
        st.info("Add ≥7 check-ins and (optionally) install `prophet` to enable forecast.")
    st.markdown('</div>', unsafe_allow_html=True)

# -------------------- TAILORED EXERCISES (kept from your upgraded page) --------------------
def _recent_signals(user_id):
    df = fetch_checkins_df(user_id)
    if df.empty:
        return {"has_data": False}
    last = df.iloc[-1]
    last7 = df[df["dt"] >= (pd.Timestamp.today() - pd.Timedelta(days=7))]
    avg_stress = float(last7["stress"].mean()) if last7["stress"].notna().any() else None
    avg_sleep = float(last7["sleep_hours"].mean()) if last7["sleep_hours"].notna().any() else None
    tag_pool = []
    for ts in last7["tags"]:
        tag_pool.extend(ts)
    common_tags = list(pd.Series(tag_pool).value_counts().head(3).index) if len(tag_pool)>0 else []
    return {
        "has_data": True,
        "last_mood": last["mood"],
        "avg_stress": avg_stress,
        "avg_sleep": avg_sleep,
        "common_tags": common_tags,
        "last_tags": list(last["tags"]),
    }

def _coach_picks(rec, weak):
    picks = []
    mood = rec.get("last_mood")
    stress = rec.get("avg_stress") or 3
    sleep = rec.get("avg_sleep") or 7.0
    tags = set(rec.get("common_tags", [])) | set(rec.get("last_tags", []))

    if mood in ("😠",) or "deadline" in tags:
        picks.append(("Regulation • 5 min", [
            "Physiological sigh ×5 cycles (inhale, top-up sniff, **long** exhale).",
            "90-sec pause before replies; write 1 neutral reframe.",
            "Move for 2–3 min (stairs or brisk walk)."
        ]))
    if mood in ("😢","😟") or sleep < 6.5:
        picks.append(("Self-Compassion + Activation • 7 min", [
            "Name feelings: *sad / heavy / tired* (say it softly).",
            "3 Good Things (bullets).",
            "Daylight + short walk plan for today."
        ]))
    if stress >= 4:
        picks.append(("Downshift • 4 min", [
            "Box breathing 4-4-4-4 for 2 min.",
            "Drop shoulders, soften jaw; count 10 slow exhales."
        ]))
    if "exam" in tags or "meeting" in tags:
        picks.append(("Focus Prep • 6 min", [
            "BLUF prep: write the **Bottom Line** for the session.",
            "Timebox: 25/5 block scheduled in your calendar."
        ]))
    if weak == "Empathy":
        picks.append(("Empathy Drill • 6 min", [
            "Pick 1 convo today → reflect back: “So you’re feeling __ because __.”",
            "Ask 1 **curious question** before giving advice."
        ]))
    if weak == "Self-Awareness":
        picks.append(("Awareness Loop • 6 min", [
            "Body scan (jaw/shoulders/breath) 90 sec.",
            "Trigger ABC: **A**ctivator → **B**elief → **C**onsequence (1 example)."
        ]))
    if weak == "Social":
        picks.append(("Social Skill • 5 min", [
            "Write 1 message using **BLUF** (Bottom Line Up Front).",
            "Use the 2-sentence **I-message**: “When __, I feel __. I need __.”"
        ]))
    if weak == "Regulation":
        picks.append(("Regulation Stack • 8 min", [
            "4-7-8 breathing ×4.",
            "Reappraisal: write 1 **kinder alternate thought**."
        ]))
    if not picks:
        picks.append(("Mood Lift • 5 min", [
            "Savor 1 small win from today.",
            "Send a 1-line thank-you note."
        ]))
    return picks[:4]

def _render_protocol(title, steps, key_prefix):
    st.markdown(f"**{title}**")
    for i, s in enumerate(steps, 1):
        st.checkbox(f"{i}. {s}", key=f"{key_prefix}_{i}")
    st.divider()

def exercises_view():
    page_title("Tailored Exercises", "Smarter, more detailed drills — fully personalized")
    user_id = st.session_state.user["id"]
    latest = latest_assessment(user_id)
    if not latest:
        st.info("Take the baseline EQ assessment to unlock detailed tailoring.")
        return

    weak = _weak_domain_from_assessment(latest)
    rec = _recent_signals(user_id)

    tabs = st.tabs(["Coach Picks (Today)", "By Domain", "Build a Session", "SOS (60–180s)"])
    with tabs[0]:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.subheader("Coach Picks for You")
        if not rec.get("has_data"):
            st.info("Add a Daily Check-in so I can tailor picks from mood, stress, sleep, and tags.")
        else:
            chips = []
            chips.append(f"Mood: {rec['last_mood']}")
            if rec.get("avg_stress") is not None: chips.append(f"Avg Stress (7d): {rec['avg_stress']:.1f}")
            if rec.get("avg_sleep") is not None: chips.append(f"Avg Sleep (7d): {rec['avg_sleep']:.1f}h")
            if rec.get("common_tags"): chips.append("Tags: " + ", ".join(rec["common_tags"]))
            st.caption(" • ".join(chips))
            picks = _coach_picks(rec, weak)
            for idx, (title, steps) in enumerate(picks, 1):
                _render_protocol(title, steps, f"cp_{idx}")
        st.caption("Tip: check the boxes as you complete each micro-step.")
        st.markdown('</div>', unsafe_allow_html=True)

    with tabs[1]:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.subheader("Deep Protocols by Domain")
        domain = st.selectbox("Choose focus", ["Self-Awareness","Regulation","Empathy","Social"], index=["Self-Awareness","Regulation","Empathy","Social"].index(weak) if weak else 0)
        st.write(f"Recommended focus (from your assessment): **{weak}**" if weak else "")
        if domain == "Self-Awareness":
            _render_protocol("Emotion Labeling Ladder • 6–8 min", [
                "Write the raw feeling in 1 word (e.g., *tense*).",
                "Upgrade to a precise label (e.g., *irritated*, *anxious*, *overloaded*).",
                "Locate in body (jaw, chest, gut) & intensity (1–10).",
                "Write what this feeling is trying to do for you (protect/warn/energize)."
            ], "aw_label")
            _render_protocol("Trigger ABC Journal • 8–10 min", [
                "A — Activator: What happened?",
                "B — Belief: What quick story did I tell myself?",
                "C — Consequence: Emotion & behavior that followed.",
                "D — Dispute: What else could be true?",
                "E — Experiment: Tiny next step I’ll try."
            ], "aw_abc")
            _render_protocol("Body Scan (Micro) • 3 min", [
                "Close eyes; breathe naturally.",
                "Scan forehead→jaw→shoulders→chest→belly; release tension.",
                "Finish with 3 longer exhales than inhales."
            ], "aw_body")
        elif domain == "Regulation":
            _render_protocol("Box Breathing 4-4-4-4 • 2–4 min", [
                "Inhale 4, hold 4, exhale 4, hold 4 (repeat 8 cycles).",
                "Keep shoulders low; smooth transitions.",
                "Optional: count silently, visualizing a square."
            ], "reg_box")
            _render_protocol("4-7-8 Downshift • 2–3 min", [
                "Inhale 4, hold 7, exhale 8 (repeat 4 cycles).",
                "Let the exhale be silent and slow.",
                "Use before bed or tough conversations."
            ], "reg_478")
            _render_protocol("PMR (Progressive Muscle Relaxation) • 5–7 min", [
                "Tense feet 5 sec → release; move upward (calves, thighs…).",
                "Notice contrast between tension and relaxation.",
                "Finish with 2 long exhales."
            ], "reg_pmr")
        elif domain == "Empathy":
            _render_protocol("Reflective Listening Script • 5–6 min", [
                "Ask: “Can I reflect what I heard?”",
                "Template: “So you’re feeling __ because __, and you’d like __.”",
                "End: “Did I get that right?”"
            ], "emp_reflect")
            _render_protocol("Perspective Swap 2×2 • 6–8 min", [
                "Box 1: My story.",
                "Box 2: Their possible story.",
                "Box 3: Overlap (shared needs/values).",
                "Box 4: Request I can make without blame."
            ], "emp_2x2")
            _render_protocol("Kind Curiosity Reps • 4 min", [
                "Ask one ‘what’ or ‘how’ question before any suggestion.",
                "Avoid mind-reading; validate emotion first."
            ], "emp_curiosity")
        else:  # Social
            _render_protocol("BLUF Builder • 5 min", [
                "Write your bottom line in 1 sentence.",
                "Add 2 bullets: context + ask.",
                "Send/ say it; then invite questions."
            ], "soc_bluf")
            _render_protocol("I-Message (2 sentences) • 3–4 min", [
                "“When __ (specific), I feel __ (emotion).",
                "I need __ / I’d appreciate __.”"
            ], "soc_imsg")
            _render_protocol("SBI Feedback • 6–8 min", [
                "Situation: where/when.",
                "Behavior: what you observed (no labels).",
                "Impact: how it affected outcomes/people.",
                "Ask their view; co-create next step."
            ], "soc_sbi")
        st.caption("Choose one protocol and tick steps as you go.")
        st.markdown('</div>', unsafe_allow_html=True)

    with tabs[2]:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.subheader("Build a Custom Session")
        minutes = st.radio("Time available", [5,10,15], horizontal=True)
        context = st.selectbox("Context", ["At desk","In public","Before sleep","Pre-meeting","Post-conflict"])
        energy = st.select_slider("Energy level", options=["Low","Medium","High"], value="Medium")
        goal = st.selectbox("Goal", ["Calm down","Lift mood","Focus","Connect better","Sleep wind-down"])

        def session_recipe():
            steps = []
            if goal == "Calm down":
                steps += ["Physiological sigh ×8–10 cycles", "2-min box breathing", "Write 1 reframe line"]
            elif goal == "Lift mood":
                steps += ["3 Good Things", "2-min walk or stretch", "Text a friend: quick check-in"]
            elif goal == "Focus":
                steps += ["BLUF one-liner for the task", "Timebox 25/5 block", "Disable notifications 15 min"]
            elif goal == "Connect better":
                steps += ["Pick 1 person → reflective listening once", "Write a kind question to ask", "Plan a 10-min walk-and-talk"]
            else:
                steps += ["4-7-8 ×4 cycles", "Dim lights / screens off", "Gratitude sentence to end the day"]
            if energy == "Low": steps = ["2 long exhales", "Shoulder drop & jaw release"] + steps
            if context == "Before sleep": steps = ["4-7-8 ×4 cycles", "No screens after this"] + [s for s in steps if "4-7-8" not in s]
            return steps[:5] if minutes==5 else steps[:7] if minutes==10 else steps[:9]

        steps = session_recipe()
        st.write(f"**Your {minutes}-minute plan** ({goal}, {context}, energy {energy})")
        for i, s in enumerate(steps, 1):
            st.checkbox(f"{i}. {s}", key=f"build_{i}")
        if st.button("Add to my schedule for today"):
            start = datetime.now()
            end = start + timedelta(minutes=minutes)
            add_schedule_event(user_id, start, end, f"EQ Session: {goal}", notes=f"{context} • energy {energy}", source="plan")
            st.success("Added to your in-app schedule (Weekly Assessment → Schedule).")
        st.caption("You can run this now or add it as a calendar block.")
        st.markdown('</div>', unsafe_allow_html=True)

    with tabs[3]:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.subheader("SOS: Calm in 60–180 seconds")
        col1, col2 = st.columns(2)
        with col1:
            _render_protocol("Physiological Sigh • 60–90s", [
                "Inhale through nose, top-up sniff, long mouth exhale.",
                "Repeat 5–10 times focusing on the **long exhale**."
            ], "sos_sigh")
            _render_protocol("Micro-Reframe • 60s", [
                "Write: *What story am I telling?*",
                "Write 1 kinder plausible alternative.",
                "Decide next tiny step (≤2 min)."
            ], "sos_reframe")
        with col2:
            _render_protocol("4-7-8 • ~2 min", [
                "Inhale 4, hold 7, exhale 8 (×4).",
                "Unclench jaw; exhale quietly."
            ], "sos_478")
            _render_protocol("PMR Micro • ~2 min", [
                "Tense fists 5 sec → release; repeat shoulders & face.",
                "2 slow exhales; lengthen out-breath."
            ], "sos_pmr")
        st.caption("Note: If you have respiratory or cardiovascular issues, use gentle pacing and stop if uncomfortable.")
        st.markdown('</div>', unsafe_allow_html=True)

# -------------------- Progress --------------------
def progress_view():
    page_title("Progress Dashboard", "Your EQ at a glance")
    df = fetch_checkins_df(st.session_state.user["id"])
    latest = latest_assessment(st.session_state.user["id"])
    st.markdown('<div class="card">', unsafe_allow_html=True)
    if latest:
        _, sa, reg, emp, soc, total = latest
        cols = st.columns(5)
        cols[0].metric("EQ Total", total)
        cols[1].metric("Self-Awareness", sa)
        cols[2].metric("Regulation", reg)
        cols[3].metric("Empathy", emp)
        cols[4].metric("Social", soc)
    else:
        st.info("Take the baseline EQ assessment to populate these metrics.")
    st.markdown('</div>', unsafe_allow_html=True)

    if df.empty:
        st.info("Track daily moods to see progress.")
        return

    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("Mood Trend")
    line = alt.Chart(df).mark_line(point=True).encode(
        x="dt:T", y=alt.Y("mood_score:Q", title="Mood Score"),
        tooltip=["dt","mood","stress","sleep_hours"]
    ).properties(height=320)
    st.altair_chart(line, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("Weekly Summary")
    df["week"] = df["dt"].dt.to_period("W").apply(lambda r: r.start_time)
    wk = df.groupby("week", as_index=False).agg(
        mood_avg=("mood_score","mean"),
        stress_avg=("stress","mean"),
        sleep_avg=("sleep_hours","mean"),
        entries=("mood","count")
    )
    st.dataframe(wk, use_container_width=True)
    days = df["dt"].dt.date.unique()
    days_set = set(days)
    streak = 0
    cur = date.today()
    while cur in days_set:
        streak += 1
        cur = cur - timedelta(days=1)
    st.metric("Current Check-in Streak (days)", streak)
    st.markdown('</div>', unsafe_allow_html=True)

# -------------------- Library --------------------
COURSES = [
    {
        "id": "c1",
        "title": "EQ Foundations: Understand & Measure Emotions",
        "level": "Beginner",
        "duration": "2h 30m",
        "tagline": "Build a solid base: self-awareness, basic regulation, and EQ models.",
        "lessons": [
            "What is EQ? Ability vs Trait models",
            "Spotting emotions in the body (interoception basics)",
            "Name-it-to-tame-it: the labeling effect",
            "Triggers & patterns: personal audit",
            "Quick tools: breathing, breaks, reframes"
        ],
        "initial_completed": 2
    },
    {
        "id": "c2",
        "title": "Regulation Bootcamp: From Stress to Steady",
        "level": "Intermediate",
        "duration": "3h 10m",
        "tagline": "Practical drills to calm, refocus, and bounce back fast.",
        "lessons": [
            "Stress curve & performance (Yerkes–Dodson)",
            "Breathing stacks (4-4-4-4, 4-7-8) and when to use them",
            "Cognitive reappraisal vs suppression",
            "Micro-recovery: movement, light, hydration",
            "When emotions surge: 90-sec rule & urge surfing",
            "Night routines for better sleep"
        ],
        "initial_completed": 1
    },
    {
        "id": "c3",
        "title": "Empathy & Communication Lab",
        "level": "Intermediate",
        "duration": "2h 00m",
        "tagline": "Listen to understand, speak to connect, resolve without heat.",
        "lessons": [
            "Active & reflective listening",
            "Perspective taking without mind-reading",
            "Nonviolent communication: facts→feelings→needs→request",
            "Difficult chats: scripts & roleplays",
            "Repair after conflict"
        ],
        "initial_completed": 0
    }
]

def _init_course_progress():
    for c in COURSES:
        st.session_state.course_progress.setdefault(c["id"], c["initial_completed"])

def _course_card(course):
    cid = course["id"]; total = len(course["lessons"])
    done = int(st.session_state.course_progress.get(cid, 0))
    pct = int(100 * done / total)
    st.markdown('<div class="card">', unsafe_allow_html=True)
    top1, top2 = st.columns([3,1])
    with top1:
        st.subheader(course["title"])
        st.caption(f"{course['tagline']}")
        st.write(f"**Level:** {course['level']}  •  **Duration:** {course['duration']}")
    with top2:
        st.metric("Progress", f"{pct}%", f"{done}/{total}")
    st.progress(pct / 100.0)
    c1, c2 = st.columns([1,3])
    with c1:
        if st.button("Continue ▶️", key=f"cont_{cid}"):
            if done < total:
                st.session_state.course_progress[cid] = done + 1
            st.rerun()
    with c2:
        with st.expander("Syllabus"):
            for i, lesson in enumerate(course["lessons"], 1):
                status = "✅ Completed" if i <= done else "🔒 Locked" if i > done + 1 else "🟡 Ready"
                st.write(f"{i}. {lesson} — {status}")
    st.markdown('</div>', unsafe_allow_html=True)

def _library_articles():
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("Articles (Quick Summaries)")
    articles = [
        {"title": "Why Emotional Intelligence Predicts Performance",
         "summary": ["EQ helps you read situations & people: better decisions under uncertainty.",
                     "Self-regulation reduces impulsive mistakes; empathy improves collaboration.",
                     "Best results when EQ complements—not replaces—technical skill (IQ)."],
         "takeaway": "Hiring for EQ alongside skill boosts team outcomes and reduces friction."},
        {"title": "Emotional Agility: Unhook from Sticky Thoughts",
         "summary": ["Treat thoughts/feelings as data, not directives.",
                     "Name emotions accurately; values guide actions, not moods.",
                     "Tiny moves (1% shifts) compound into big behavior change."],
         "takeaway": "Create space between stimulus and response to choose wiser actions."},
        {"title": "Mindfulness Tools That Actually Reduce Stress",
         "summary": ["Breath pacing & body scans down-regulate stress quickly.",
                     "Short, consistent practice beats long, irregular sessions.",
                     "Adding light movement amplifies the calming effect."],
         "takeaway": "2–5 minutes daily can measurably improve emotional regulation."}
    ]
    for a in articles:
        st.markdown(f"### {a['title']}")
        for b in a["summary"]:
            st.write("• " + b)
        st.caption(f"**Key takeaway:** {a['takeaway']}")
        st.divider()
    st.markdown('</div>', unsafe_allow_html=True)

def _mood_suggestions():
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("Mood-based Suggestions")
    mood = st.session_state.get("selected_mood")
    if not mood:
        st.info("Pick your mood after login to unlock personalized suggestions.")
        st.markdown('</div>', unsafe_allow_html=True); return
    recs = {
        "Happy": {"Reads": ["The Science of Savoring Small Wins", "Gratitude & Pro-social Ripple Effects"],
                  "Exercises": ["Do a 2-minute savoring journal.", "Send a thank-you note to one person."]},
        "Neutral": {"Reads": ["Novelty & Curiosity: Nudging Positive Affect", "Micro-goals for Momentum"],
                    "Exercises": ["Schedule a 10-minute micro-goal.", "Try one new question in a chat today."]},
        "Sad": {"Reads": ["Self-Compassion Over Self-Criticism", "Behavioral Activation: Move First, Mood Follows"],
                "Exercises": ["3 Good Things (tonight).", "10-minute walk in daylight."]},
        "Angry": {"Reads": ["Cognitive Reappraisal vs Suppression", "Cooling the System: Breath & Delay"],
                  "Exercises": ["2 rounds box-breathing (4-4-4-4).", "Write a 1-line reframe before replying."]},
    }
    pack = recs.get(mood, {"Reads": [], "Exercises": []})
    if pack["Reads"]:
        st.markdown("**Recommended reads**")
        for r in pack["Reads"]: st.write("• " + r)
    if pack["Exercises"]:
        st.markdown("**Try these now**")
        for e in pack["Exercises"]: st.write("• " + e)
    st.caption("Designed from your selected mood to boost EQ today.")
    st.markdown('</div>', unsafe_allow_html=True)

def _seminars_table():
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("Upcoming Seminars")
    data = [
        {"Date": "2025-09-14 18:00 IST", "Seminar": "EQ at Work: Feedback without Friction", "Host": "EQ Coach Live", "Mode": "Online", "Register": "https://example.com/eq1"},
        {"Date": "2025-09-21 11:00 IST", "Seminar": "Mindfulness for Busy Brains", "Host": "MindLabs", "Mode": "Hybrid", "Register": "https://example.com/eq2"},
        {"Date": "2025-10-05 16:00 IST", "Seminar": "Empathy & Difficult Conversations", "Host": "ConnectHub", "Mode": "Online", "Register": "https://example.com/eq3"},
        {"Date": "2025-10-19 10:00 IST", "Seminar": "Student Edition: Exams without Anxiety", "Host": "CampusWell", "Mode": "On-Campus", "Register": "https://example.com/eq4"},
    ]
    df = pd.DataFrame(data)
    st.dataframe(df, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

def library_view():
    page_title("Library 📚", "Courses, articles, and resources to deepen your EQ")
    _init_course_progress()
    tabs = st.tabs(["Courses", "Articles", "Mood-based Suggestions", "Upcoming Seminars"])
    with tabs[0]:
        for course in COURSES: _course_card(course)
    with tabs[1]:
        _library_articles()
    with tabs[2]:
        _mood_suggestions()
    with tabs[3]:
        _seminars_table()

# -------------------- Weekly Assessment --------------------
def month_four_weeks(ref_date: date):
    first = date(ref_date.year, ref_date.month, 1)
    next_first = date(first.year + (first.month==12), 1 if first.month==12 else first.month+1, 1)
    last = next_first - timedelta(days=1)
    w1 = (first, min(first + timedelta(days=6), last))
    w2s = first + timedelta(days=7); w2e = min(w2s + timedelta(days=6), last)
    w3s = first + timedelta(days=14); w3e = min(w3s + timedelta(days=6), last)
    w4s = first + timedelta(days=21); w4e = last
    return [("W1", w1[0], w1[1]), ("W2", w2s, w2e), ("W3", w3s, w3e), ("W4", w4s, w4e)]

def weekly_assessment_overview(user_id):
    today = date.today()
    year, month = today.year, today.month
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader(f"Current Month Weekly Assessments · {today.strftime('%B %Y')}")
    weeks = month_four_weeks(today)
    cols = st.columns(4)
    for col, (label, ws, we) in zip(cols, weeks):
        with col:
            record = get_weekly_assessment(user_id, year, month, label)
            date_str = f"{ws.strftime('%d %b')} – {we.strftime('%d %b')}"
            if record:
                badge("Completed", "ok"); st.write(f"**{label}** · {date_str}")
                if st.button(f"View {label}", key=f"view_{label}"):
                    st.session_state.wa_mode = "form"; st.session_state.wa_week_label = label
                    st.session_state.wa_week_range = (ws, we); st.rerun()
            else:
                badge("Needs completion", "warn"); st.write(f"**{label}** · {date_str}")
                if st.button(f"Complete now ▶️", key=f"do_{label}"):
                    st.session_state.wa_mode = "form"; st.session_state.wa_week_label = label
                    st.session_state.wa_week_range = (ws, we); st.rerun()
    st.markdown('</div>', unsafe_allow_html=True)
    st.caption("Tip: Add your calendar to get scenario-based questions.")

def parse_ics_bytes(content: bytes):
    try:
        text = content.decode("utf-8", errors="ignore")
    except Exception:
        return []
    events, cur, in_event = [], {}, False
    for raw in text.splitlines():
        line = raw.strip()
        if line == "BEGIN:VEVENT": cur = {}; in_event = True
        elif line == "END:VEVENT":
            if cur.get("DTSTART") and cur.get("SUMMARY"): events.append(cur)
            cur = {}; in_event = False
        elif in_event and ":" in line:
            key, val = line.split(":", 1)
            key = key.split(";")[0]; cur[key] = val
    parsed = []
    for ev in events:
        def parse_dt(v):
            v = v.replace("Z","")
            for f in ["%Y%m%dT%H%M%S", "%Y%m%dT%H%M", "%Y%m%d"]:
                try: return datetime.strptime(v, f)
                except Exception: continue
            return None
        s = parse_dt(ev.get("DTSTART",""))
        e = parse_dt(ev.get("DTEND","")) if ev.get("DTEND") else (s + timedelta(hours=1) if s else None)
        summary = ev.get("SUMMARY","(No title)"); loc = ev.get("LOCATION","")
        if s: parsed.append((s, e, summary, loc))
    return parsed

def schedule_tab(user_id):
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("Schedule: Connect Calendar or Add Events")
    up = st.file_uploader("Upload a calendar .ics file (Google/Outlook export)", type=["ics"])
    if up is not None:
        imported = parse_ics_bytes(up.read())
        if imported:
            for (s,e,title,loc) in imported[:300]:
                add_schedule_event(user_id, s, e, title, loc, notes="", source="ics")
            st.success(f"Imported {len(imported)} events from .ics")
        else:
            st.warning("No events found in the uploaded file.")
    with st.expander("Add event manually"):
        col1,col2 = st.columns(2)
        with col1:
            title = st.text_input("Title")
            d = st.date_input("Date", value=date.today(), key="sch_date")
            start_t = st.time_input("Start time", value=time(9,0))
            end_t = st.time_input("End time", value=time(10,0))
        with col2:
            location = st.text_input("Location (optional)")
            notes = st.text_area("Notes (optional)")
        if st.button("Add event"):
            if title:
                sdt = datetime.combine(d, start_t); edt = datetime.combine(d, end_t)
                add_schedule_event(user_id, sdt, edt, title, location, notes, source="manual")
                st.success("Event added."); st.rerun()
            else:
                st.warning("Please enter a title.")
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("#### This Month's Events")
    first = date.today().replace(day=1)
    next_first = date(first.year + (first.month==12), 1 if first.month==12 else first.month+1, 1)
    evdf = list_schedule_events(user_id, datetime.combine(first,time.min), datetime.combine(next_first,time.min))
    if evdf.empty:
        st.info("No events this month yet. Upload .ics or add events to personalize assessments.")
    else:
        show = evdf.copy()
        # already parsed to datetime above; safe to format, guard NaT
        show["start"] = show["start"].apply(lambda d: d.strftime("%Y-%m-%d %H:%M") if pd.notna(d) else "")
        show["end"] = show["end"].apply(lambda d: d.strftime("%Y-%m-%d %H:%M") if pd.notna(d) else "")
        st.dataframe(show, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

def weekly_assessment_form(user_id, label, week_start: date, week_end: date):
    page_title(f"Weekly Assessment {label}", f"{week_start.strftime('%d %b')} – {week_end.strftime('%d %b')}")
    ws_dt = datetime.combine(week_start, time.min)
    we_dt = datetime.combine(week_end + timedelta(days=1), time.min)
    ev = list_schedule_events(user_id, ws_dt, we_dt)

    st.markdown('<div class="card">', unsafe_allow_html=True)
    def likert(label): return st.slider(label, 1, 5, 3)

    with st.form("weekly_assessment_form"):
        st.markdown("##### 1) Overall mood (emoji)")
        q_emoji = st.select_slider("Your overall mood this week:",
                                   options=["😢","😠","😟","😐","🙂","😀"], value="😐")

        st.markdown("##### 2) Core domains (Likert 1–5)")
        sa1 = likert("Self-Awareness: I noticed and named my emotions in real time.")
        sa2 = likert("Self-Awareness: I recognized triggers and patterns this week.")
        reg1 = likert("Regulation: I used healthy strategies to calm myself when stressed.")
        reg2 = likert("Regulation: I recovered quickly after emotional upsets.")
        emp1 = likert("Empathy: I tried to understand others’ feelings before reacting.")
        emp2 = likert("Empathy: I listened to understand, not just to reply.")
        soc1 = likert("Social: I communicated clearly in difficult moments.")
        soc2 = likert("Social: I handled disagreements constructively.")

        st.markdown("##### 3) Scenario-based (from your schedule)")
        if not ev.empty:
            use_events = ev.head(3).to_dict("records")
            scenario_vals = []
            for e in use_events:
                # robust format for display
                when_dt = pd.to_datetime(e["start"], format="ISO8601", errors="coerce")
                when = when_dt.strftime("%a %d %b %H:%M") if pd.notna(when_dt) else str(e["start"])[:16]
                title = e["title"]
                scenario_vals.append(likert(f"During **{title}** ({when}), I felt heard and expressed myself (1–5)."))
        else:
            st.info("No events found this week — asking social/awareness fallback scenarios.")
            scenario_vals = [
                likert("In a group chat/class, I contributed confidently (1–5)."),
                likert("I paused before replying to a frustrating message (1–5)."),
                likert("I checked in on a friend/peer who seemed off (1–5).")
            ]

        st.markdown("##### 4) Lifestyle & reflection")
        hobbies_hours = st.number_input("Approx. hours spent on hobbies/fun this week", min_value=0.0, max_value=100.0, value=2.0, step=0.5)
        yesno = st.radio("I maintained a consistent sleep window (±1 hr) at least 4 nights this week?", ["Yes","No"], horizontal=True)
        reflection = st.text_area("Brief reflection: a triggering incident this week and how you handled it.")

        submitted = st.form_submit_button("Submit weekly assessment ✅")
    st.markdown('</div>', unsafe_allow_html=True)

    if submitted:
        emoji_map = {"😀":5, "🙂":4, "😐":3, "😟":2, "😢":1, "😠":1}
        likerts = [sa1, sa2, reg1, reg2, emp1, emp2, soc1, soc2] + scenario_vals
        raw_score = (sum(likerts) + emoji_map.get(q_emoji,3)) / (5*len(likerts) + 5)
        score100 = round(raw_score * 100, 1)
        answers = {
            "emoji": q_emoji,
            "likert": {"sa1": sa1, "sa2": sa2, "reg1": reg1, "reg2": reg2, "emp1": emp1, "emp2": emp2, "soc1": soc1, "soc2": soc2},
            "scenarios": scenario_vals, "hobbies_hours": hobbies_hours,
            "sleep_consistency": yesno, "reflection": reflection
        }
        save_weekly_assessment(user_id, week_start.year, week_start.month, label, week_start, week_end, answers, score100)
        st.success(f"Submitted! Weekly score: **{score100}/100**")
        st.session_state.wa_mode = "overview"; st.rerun()

def weekly_assessment_view():
    page_title("Weekly Assessment 🗓️", "Complete W1–W4 each month")
    tabs = st.tabs(["Overview", "Take Assessment", "Schedule"])
    with tabs[0]:
        weekly_assessment_overview(st.session_state.user["id"])
    with tabs[1]:
        if st.session_state.wa_mode == "form" and st.session_state.wa_week_label and st.session_state.wa_week_range:
            label = st.session_state.wa_week_label; ws, we = st.session_state.wa_week_range
            weekly_assessment_form(st.session_state.user["id"], label, ws, we)
        else:
            st.info("Choose a week from the Overview to start or continue the assessment.")
    with tabs[2]:
        schedule_tab(st.session_state.user["id"])

# -------------------- ENHANCED DASHBOARD (heatmap & drivers removed) --------------------
def _week_completion_ratio(user_id, month, year):
    done = 0
    for w, ws, we in month_four_weeks(date(year, month, 1)):
        if get_weekly_assessment(user_id, year, month, w): done += 1
    return done, 4

def _donut_mood(df):
    counts = df["mood"].value_counts().reset_index()
    counts.columns = ["mood", "count"]
    if counts.empty: return None
    chart = alt.Chart(counts).mark_arc(innerRadius=60).encode(
        theta=alt.Theta(field="count", type="quantitative"),
        color=alt.Color("mood:N", legend=None),
        tooltip=["mood","count"]
    ).properties(height=240)
    return chart

def _sparkline(df):
    d14 = df[df["dt"] >= (pd.Timestamp.today() - pd.Timedelta(days=14))]
    if d14.empty: return None
    s = d14[["dt","mood_score"]].sort_values("dt")
    chart = alt.Chart(s).mark_line(point=True).encode(
        x="dt:T", y=alt.Y("mood_score:Q", title=""), tooltip=["dt","mood_score"]
    ).properties(height=140)
    return chart

def dashboard_view():
    page_title("Welcome to EQ Coach 🧠", "Your emotional fitness command center")
    user_id = st.session_state.user["id"]
    df = fetch_checkins_df(user_id)
    latest = latest_assessment(user_id)

    # ===== KPI BAR =====
    st.markdown('<div class="card">', unsafe_allow_html=True)
    cols = st.columns(6)
    if latest:
        _, sa, reg, emp, soc, total = latest
        cols[0].metric("EQ Total", total)
    else:
        cols[0].metric("EQ Total", "—")
    if not df.empty:
        d30 = df[df["dt"] >= (pd.Timestamp.today() - pd.Timedelta(days=30))]
        cols[1].metric("30-day Mood Avg", f"{d30['mood_score'].mean():.1f}" if not d30.empty else "—")
        cols[2].metric("30-day Stress", f"{d30['stress'].mean():.1f}" if not d30.empty else "—")
        cols[3].metric("30-day Sleep (h)", f"{d30['sleep_hours'].mean():.1f}" if not d30.empty else "—")
    else:
        cols[1].metric("30-day Mood Avg", "—"); cols[2].metric("30-day Stress", "—"); cols[3].metric("30-day Sleep (h)", "—")

    # Streak
    if not df.empty:
        days_set = set(df["dt"].dt.date.unique()); streak = 0; cur = date.today()
        while cur in days_set: streak += 1; cur = cur - timedelta(days=1)
        cols[4].metric("Check-in Streak", streak)
    else:
        cols[4].metric("Check-in Streak", 0)

    # Weekly assessment completion
    today = date.today(); done, total_w = _week_completion_ratio(user_id, today.month, today.year)
    cols[5].metric("Weekly Assessments", f"{done}/{total_w}")
    st.markdown('</div>', unsafe_allow_html=True)

    # ===== ROW: Distribution + Sparkline + Quick Check-in =====
    st.markdown('<div class="three-col">', unsafe_allow_html=True)

    # (1) Mood distribution donut
    with st.container():
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.subheader("Mood distribution")
        if df.empty:
            st.info("No data yet — make your first check-in!")
        else:
            chart = _donut_mood(df)
            if chart: st.altair_chart(chart, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    # (2) 14-day sparkline
    with st.container():
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.subheader("Last 14 days")
        if df.empty:
            st.info("Log a few days to see the trend.")
        else:
            spark = _sparkline(df)
            if spark: st.altair_chart(spark, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    # (3) Quick Check-in (mini)
    with st.container():
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.subheader("Quick Check-in")
        qmood = st.select_slider("Mood", options=["😢","😠","😟","😐","🙂","😀","😴"], value="🙂", key="quick_mood")
        qstress = st.slider("Stress", 1, 5, 2, key="quick_stress")
        if st.button("Save now", key="quick_save"):
            insert_checkin(user_id, datetime.today().replace(hour=0, minute=0, second=0, microsecond=0).isoformat(),
                           qmood, qstress, None, [], "")
            st.success("Quick check-in saved."); st.rerun()
        st.caption("For full options (sleep, tags, notes), use **Daily Check-in**.")
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)

    # ===== Today's plan =====
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("Today's plan")
    if df.empty:
        st.info("Make a check-in to get a personalized plan.")
    else:
        last = df.iloc[-1]
        latest_ass = latest_assessment(user_id)
        weak = _weak_domain_from_assessment(latest_ass)
        tasks = _tasks_for_today(last["mood"],
                                 int(last["stress"]) if pd.notna(last["stress"]) else None,
                                 float(last["sleep_hours"]) if pd.notna(last["sleep_hours"]) else None,
                                 list(last["tags"]), weak)
        st.markdown("**Do these now:**")
        for t in tasks[:3]: st.write("• " + t)
        st.markdown("**Mid-day:**")
        for t in tasks[3:5]: st.write("• " + t)
        st.markdown("**Evening:**")
        for t in tasks[5:]: st.write("• " + t)
    st.markdown('</div>', unsafe_allow_html=True)

    # ===== ROW: Weekly assessment snapshot + Upcoming events =====
    st.markdown('<div class="two-col">', unsafe_allow_html=True)

    with st.container():
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.subheader("Weekly assessment snapshot")
        done, total_w = _week_completion_ratio(user_id, today.month, today.year)
        st.progress(done/total_w if total_w else 0.0)
        c = st.columns(4)
        for i, (lab, ws, we) in enumerate(month_four_weeks(today)):
            completed = get_weekly_assessment(user_id, today.year, today.month, lab) is not None
            with c[i]:
                badge(f"{lab} ✅" if completed else f"{lab} 🔴", "ok" if completed else "warn")
                st.caption(f"{ws.strftime('%d %b')} – {we.strftime('%d %b')}")
        if st.button("Go to Weekly Assessment"):
            st.experimental_set_query_params(page="weekly")
            st.session_state.wa_mode = "overview"
            st.rerun()
        st.markdown('</div>', unsafe_allow_html=True)

    with st.container():
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.subheader("Upcoming 7-day schedule")
        ev = list_schedule_events(user_id, datetime.now(), datetime.now()+timedelta(days=7))
        if ev.empty:
            st.info("No upcoming events. Add your calendar in Weekly Assessment → Schedule.")
        else:
            show = ev.head(5).copy()
            # guard against NaT formatting
            show["start"] = show["start"].apply(lambda d: d.strftime("%a %d %b %H:%M") if pd.notna(d) else "")
            st.table(show[["start","title","location"]])
        if st.button("Manage schedule"):
            st.session_state.wa_mode = "schedule"; st.rerun()
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)

# -------------------- Settings --------------------
def settings_view():
    page_title("Settings", "Manage your session")
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.write("• Data is stored locally in `eq_app.db` (SQLite).")
    if st.button("Logout"):
        st.session_state.user = None
        st.success("Logged out."); st.rerun()
    st.markdown('</div>', unsafe_allow_html=True)

# --------------- ROUTER ---------------------------
def sidebar_router():
    appbar()
    choice = sidebar_nav()
    if choice == "Login / Register" and not st.session_state.user:
        login_register_view()
    else:
        if not st.session_state.user:
            st.warning("Please login first."); login_register_view()
        else:
            if st.session_state.page == "MoodPopup":
                mood_popup_view()
            else:
                if choice == "Dashboard":
                    dashboard_view()
                elif choice == "EQ Assessment":
                    eq_assessment_view()
                elif choice == "Daily Check-in":
                    daily_checkin_view()
                elif choice == "Insights":
                    insights_view()
                elif choice == "Exercises":
                    exercises_view()
                elif choice == "Progress":
                    progress_view()
                elif choice == "Library":
                    library_view()
                elif choice == "Weekly Assessment":
                    weekly_assessment_view()
                elif choice == "Settings / Logout":
                    settings_view()
    st.markdown('<div class="app-footer">© EQ Coach — polished, insightful, and demo-ready ✨</div>', unsafe_allow_html=True)

sidebar_router()
