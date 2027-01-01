import os
import sys
import warnings
import traceback
import json
import random
import time
import uuid
import hashlib
from datetime import datetime

import pandas as pd
import streamlit as st

# MUST BE THE FIRST STREAMLIT COMMAND
st.set_page_config(
    page_title="RAG ASSISTANCE",
    #page_icon="https://lucide.dev/favicon.ico",
    layout="wide",
    initial_sidebar_state="expanded",
)

warnings.filterwarnings(
    "ignore",
    message="authlib.jose module is deprecated.*",
)

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(current_dir))

if project_root not in sys.path:
    sys.path.append(project_root)

# Import local modules with robust error handling
try:
    from rag_project.pipeline import RAGPipeline
    from rag_project.rag_config import config
    from rag_project.auth.authentication import AuthManager
    from rag_project.utils.logger_db import LoggerDB
    from rag_project.utils.chat_history import ChatHistoryManager
    from rag_project.utils.notifications import NotificationManager
    from rag_project.utils.logger import logger
    from rag_project.voice.stt import STTManager
    from rag_project.voice.tts import TTSManager
    from rag_project.ui.icons import get_icon_svg, render_icon, icon_header
except ImportError as e:
    st.error(f"### Dependency Error\nFailed to import local modules: `{e}`")
    st.info("Ensure you are running the app from the project root and all dependencies are installed.")
    st.stop()

# Initialize managers

@st.cache_resource
def get_auth_manager():
    return AuthManager()

@st.cache_resource
def get_logger_db():
    return LoggerDB()

@st.cache_resource
def get_notification_manager():
    return NotificationManager()

@st.cache_resource
def get_chat_history_manager():
    return ChatHistoryManager(os.path.join(config.PERSIST_DIR, "chat_history.db"))

@st.cache_resource
def get_stt_manager():
    try:
        return STTManager()
    except Exception:
        logger.exception("Speech-to-text manager initialization failed")
        return None

@st.cache_resource
def get_tts_manager():
    try:
        return TTSManager()
    except Exception:
        logger.exception("Text-to-speech manager initialization failed")
        return None

auth_manager = get_auth_manager()
logger_db = get_logger_db()
notification_manager = get_notification_manager()
chat_history_manager = get_chat_history_manager()
stt_manager = get_stt_manager()
tts_manager = get_tts_manager()

RETRIEVAL_MODES = ["tfidf", "transformer", "hybrid", "auto"]
DEFAULT_RETRIEVAL_MODE = config.RETRIEVAL_MODE

# Modern Indigo & Slate CSS
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
    
    :root {
        --bg: #0F172A;
        --surface: #1E293B;
        --surface-light: #334155;
        --sidebar: #0B1120;
        --sidebar-text: #F8FAFC;
        --brand: #6366F1;
        --brand-hover: #4F46E5;
        --ink: #F8FAFC;
        --muted: #94A3B8;
        --line: #1E293B;
        --glass-bg: rgba(15, 23, 42, 0.8);
        --glass-border: rgba(255, 255, 255, 0.05);
        --shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.3), 0 2px 4px -1px rgba(0, 0, 0, 0.2);
        --shadow-lg: 0 20px 25px -5px rgba(0, 0, 0, 0.4), 0 10px 10px -5px rgba(0, 0, 0, 0.3);
    }
    
    .stApp { 
        background-color: var(--bg);
        background-image: 
            radial-gradient(at 0% 0%, rgba(99, 102, 241, 0.08) 0px, transparent 50%), 
            radial-gradient(at 100% 100%, rgba(99, 102, 241, 0.08) 0px, transparent 50%);
        color: var(--ink); 
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; 
    }
    
    [data-testid="stSidebar"] {
        background-color: var(--sidebar);
        border-right: 1px solid var(--glass-border);
    }

    /* Message Styling */
    .stChatMessage {
        background-color: transparent !important;
        padding: 1.5rem 0 !important;
        border-bottom: 1px solid var(--glass-border) !important;
        position: relative;
    }

    .stChatMessage:hover .msg-actions {
        opacity: 1;
    }

    .msg-actions {
        position: absolute;
        top: 1.5rem;
        right: 0;
        opacity: 0;
        transition: opacity 0.2s;
        display: flex;
        gap: 8px;
        background: var(--surface);
        padding: 6px 10px;
        border-radius: 10px;
        border: 1px solid var(--glass-border);
        z-index: 100;
        box-shadow: var(--shadow);
    }

    .action-btn {
        cursor: pointer;
        font-size: 14px;
        color: var(--muted);
        padding: 6px;
        border-radius: 6px;
        display: flex;
        align-items: center;
        justify-content: center;
        transition: all 0.2s;
    }

    .action-btn:hover {
        color: var(--ink);
        background: var(--surface-light);
    }

    .main-header {
        background: var(--glass-bg);
        backdrop-filter: blur(20px);
        -webkit-backdrop-filter: blur(20px);
        border: 1px solid var(--glass-border);
        border-radius: 24px;
        padding: 32px 40px;
        margin-bottom: 40px;
        box-shadow: var(--shadow-lg);
        display: flex;
        align-items: center;
        gap: 24px;
    }

    .header-icon-container {
        background: rgba(99, 102, 241, 0.15);
        border: 1px solid rgba(99, 102, 241, 0.2);
        padding: 16px;
        border-radius: 18px;
        display: flex;
        align-items: center;
        justify-content: center;
        color: var(--brand);
    }
    
    .hero-section {
        text-align: center;
        padding: 80px 20px;
    }
    
    .hero-title {
        font-size: 64px;
        font-weight: 800;
        background: linear-gradient(135deg, #FFFFFF 0%, #94A3B8 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 24px;
        letter-spacing: -0.04em;
    }

    .selection-card-new {
        background: var(--surface);
        border: 1px solid var(--glass-border);
        border-radius: 24px;
        padding: 48px;
        transition: all 0.4s cubic-bezier(0.4, 0, 0.2, 1);
        height: 100%;
        cursor: pointer;
        display: flex;
        flex-direction: column;
        align-items: center;
        text-align: center;
    }
    
    .selection-card-new:hover {
        border-color: var(--brand);
        transform: translateY(-12px);
        box-shadow: 0 30px 60px -12px rgba(99, 102, 241, 0.25);
    }

    .card-icon {
        font-size: 56px;
        margin-bottom: 32px;
        background: linear-gradient(135deg, rgba(99, 102, 241, 0.2) 0%, rgba(99, 102, 241, 0.05) 100%);
        width: 100px;
        height: 100px;
        display: flex;
        align-items: center;
        justify-content: center;
        border-radius: 24px;
        border: 1px solid rgba(99, 102, 241, 0.1);
    }

    .stButton > button {
        border-radius: 10px;
        font-weight: 500;
        padding: 10px 20px;
        transition: all 0.2s;
        border: 1px solid var(--glass-border);
        letter-spacing: 0.01em;
    }
    
    .stButton > button[kind="primary"] {
        background-color: var(--brand);
        border: none;
        color: white;
    }
    
    .stButton > button[kind="primary"]:hover {
        background-color: var(--brand-hover);
        box-shadow: 0 0 20px rgba(99, 102, 241, 0.3);
        transform: translateY(-1px);
    }

    /* Code Block Styling */
    code {
        background: #1E293B !important;
        color: #E2E8F0 !important;
        border-radius: 6px !important;
        padding: 2px 6px !important;
    }

    pre {
        background: #0B1120 !important;
        border: 1px solid var(--glass-border) !important;
        border-radius: 12px !important;
        padding: 1.5rem !important;
    }

    /* Voice UI Styling */
    .mic-container {
        display: flex;
        align-items: center;
        justify-content: center;
        margin-top: 10px;
        gap: 15px;
    }

    .mic-button {
        background: var(--brand);
        color: white;
        border: none;
        width: 50px;
        height: 50px;
        border-radius: 50%;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 24px;
        cursor: pointer;
        transition: all 0.3s cubic-bezier(0.175, 0.885, 0.32, 1.275);
        box-shadow: 0 4px 15px rgba(99, 102, 241, 0.4);
    }

    .mic-button:hover {
        transform: scale(1.1);
        background: var(--brand-hover);
    }

    .mic-button.active {
        background: #EF4444;
        animation: pulse-red 1.5s infinite;
        box-shadow: 0 4px 15px rgba(239, 68, 68, 0.4);
    }

    @keyframes pulse-red {
        0% { transform: scale(1); box-shadow: 0 0 0 0 rgba(239, 68, 68, 0.7); }
        70% { transform: scale(1.05); box-shadow: 0 0 0 10px rgba(239, 68, 68, 0); }
        100% { transform: scale(1); box-shadow: 0 0 0 0 rgba(239, 68, 68, 0); }
    }
    
    /* Sidebar Overrides */
    .sidebar-nav-item {
        margin-bottom: 4px;
    }
    
    .status-pill {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 2px 8px;
        border-radius: 12px;
        font-size: 12px;
        font-weight: 600;
        text-transform: uppercase;
    }
    
    .status-pill.online { background: rgba(34, 197, 94, 0.1); color: #4ADE80; }
    .status-pill.offline { background: rgba(239, 68, 68, 0.1); color: #F87171; }
    .status-pill.warning { background: rgba(234, 179, 8, 0.1); color: #FACC15; }

    .recording-wave {
        display: flex;
        align-items: center;
        gap: 3px;
        height: 20px;
    }

    .wave-bar {
        width: 3px;
        background: var(--brand);
        border-radius: 3px;
        animation: wave-anim 1s ease-in-out infinite;
    }

    @keyframes wave-anim {
        0%, 100% { height: 5px; }
        50% { height: 15px; }
    }

    .wave-bar:nth-child(2) { animation-delay: 0.1s; }
    .wave-bar:nth-child(3) { animation-delay: 0.2s; }
    .wave-bar:nth-child(4) { animation-delay: 0.3s; }
    .wave-bar:nth-child(5) { animation-delay: 0.4s; }

    /* Chat-only refinements: compact, distraction-free conversation workspace. */
    .chat-workspace-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 16px;
        max-width: 980px;
        margin: 0 auto 20px;
        padding: 12px 2px;
        border-bottom: 1px solid var(--glass-border);
    }

    .chat-workspace-title {
        display: flex;
        align-items: center;
        gap: 10px;
        color: var(--ink);
        font-size: 18px;
        font-weight: 700;
        letter-spacing: -0.01em;
    }

    .chat-workspace-subtitle {
        color: var(--muted);
        font-size: 13px;
        margin-top: 2px;
    }

    [data-testid="stChatMessage"] {
        max-width: 980px;
        margin: 0 auto;
        padding: 24px 0 !important;
        border-bottom: 1px solid var(--glass-border) !important;
    }

    [data-testid="stChatInput"] {
        max-width: 980px;
        margin: 0 auto;
    }

    [data-testid="stChatInput"] textarea {
        min-height: 52px !important;
        background: #1E293B !important;
        border-radius: 16px !important;
    }

    [data-testid="stChatInput"] > div {
        border-radius: 16px !important;
        border-color: rgba(148, 163, 184, 0.24) !important;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.18);
    }

    .composer-hint {
        max-width: 980px;
        margin: 8px auto 0;
        color: var(--muted);
        text-align: center;
        font-size: 12px;
    }

    /* Inline message editor, scoped to the chat edit workflow. */
    .st-key-message_editor {
        max-width: 560px;
        margin: 12px auto 18px;
        padding: 8px !important;
        border: 0 !important;
        border-radius: 16px !important;
        background: linear-gradient(145deg, rgba(30, 41, 59, 0.88), rgba(15, 23, 42, 0.92));
        box-shadow: none;
    }

    .st-key-message_editor textarea {
        min-height: 76px !important;
        padding: 12px 13px !important;
        border: 1px solid rgba(148, 163, 184, 0.22) !important;
        border-radius: 11px !important;
        background: rgba(15, 23, 42, 0.80) !important;
        box-shadow: none;
    }

    .st-key-message_editor textarea:focus {
        border-color: var(--brand) !important;
        box-shadow: 0 0 0 1px var(--brand) !important;
    }

    .st-key-message_editor .stButton > button {
        min-height: 32px;
        padding: 4px 12px;
        border-radius: 8px;
        background: rgba(15, 23, 42, 0.42);
        border-color: rgba(148, 163, 184, 0.20);
        font-size: 13px;
    }

    .st-key-message_editor .stButton > button[kind="primary"] {
        background: var(--brand) !important;
        border-color: var(--brand) !important;
        color: #FFFFFF !important;
    }

    .st-key-message_editor .stButton > button:hover {
        border-color: rgba(148, 163, 184, 0.42);
        background: var(--surface-light);
    }

    .st-key-message_editor .stButton > button[kind="primary"]:hover {
        background: var(--brand-hover) !important;
        border-color: var(--brand-hover) !important;
    }

    .st-key-message_editor [data-testid="stHorizontalBlock"] {
        align-items: center;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

def init_state():
    defaults = {
        "messages": [],
        "pipeline_mode": DEFAULT_RETRIEVAL_MODE,
        "authenticated_user": None,
        "login_error": "",
        "auth_view": "login",
        "active_nav": "Dashboard",
        "active_chat_id": None,
        "temp_files": [],
        "gen_config": {
            "temperature": 0.2,
            "max_tokens": 640,
            "top_k": 20
        },
        "insight_type": "Random",
        "show_debug": False,
        "editing_msg_idx": None,
        "stop_generation": False,
        "pending_prompt": None,
        "voice_active": False,
        "voice_transcript": "",
        "audio_data": None,
        "last_audio_hash": None,
        "session_retriever": None
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

def active_retrieval_mode():
    mode = st.session_state.get("pipeline_mode", DEFAULT_RETRIEVAL_MODE)
    if mode not in RETRIEVAL_MODES:
        mode = DEFAULT_RETRIEVAL_MODE
        st.session_state.pipeline_mode = mode
    return mode

def current_user():
    return st.session_state.get("authenticated_user")

def logout():
    st.session_state.authenticated_user = None
    st.session_state.messages = []
    st.session_state.active_nav = "Dashboard"
    st.session_state.active_chat_id = None
    st.cache_resource.clear()
    import gc
    gc.collect()
    st.rerun()

def render_login():
    if st.session_state.auth_view == "register":
        render_register()
        return

    # Hero / Branding
    st.markdown(
        """
        <div class="hero-section">
            <h1 class="hero-title">RAG ASSISTANCE</h1>
            <p style="color: var(--muted); font-size: 20px; max-width: 600px; margin: 0 auto;">
                Intelligent AI assistant for searching and 
                chatting with your documents.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2, col3 = st.columns([1, 1.5, 1])
    with col2:
        st.markdown('<div class="main-header" style="flex-direction: column; align-items: stretch; padding: 40px;">', unsafe_allow_html=True)
        st.subheader("Login ")
        if not auth_manager.has_admin():
            st.warning("No admin account configured. Set `ADMIN_USERNAME` and `ADMIN_PASSWORD` in `.env`, then click Reload Configuration.")
            if st.button("Reload Configuration", key="reload_auth_cfg"):
                config.load_api_env(override=True)
                st.cache_resource.clear()
                st.rerun()
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        if st.button("Authenticate", use_container_width=True, type="primary"):
            result = auth_manager.authenticate(username, password)
            if result and "error" in result:
                st.error(result["error"])
            elif result:
                st.session_state.authenticated_user = result
                st.session_state.active_nav = "Dashboard"
                st.rerun()
            else:
                st.error("Invalid credentials provided.")
        
        st.markdown('<div style="text-align: center; margin-top: 16px;">', unsafe_allow_html=True)
        if st.button("Request New Access", use_container_width=True):
            st.session_state.auth_view = "register"
            st.rerun()
        st.markdown('</div>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

def render_register():
    st.markdown('<div class="hero-section"><h1 class="hero-title">Access Request</h1></div>', unsafe_allow_html=True)
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.markdown('<div class="main-header" style="flex-direction: column; align-items: stretch; padding: 40px;">', unsafe_allow_html=True)
        st.subheader("Register Intelligence Credentials")
        
        with st.form("reg_form", border=False):
            col1, col2 = st.columns(2)
            with col1:
                new_username = st.text_input("Username*")
                new_password = st.text_input("Password*", type="password")
            with col2:
                full_name = st.text_input("Full Name*")
                email = st.text_input("Email*")
            
            department = st.text_input("Department")
            reason = st.text_area("Business Justification", placeholder="Why do you need access to this research tool?")
            
            submitted = st.form_submit_button("Submit Request", use_container_width=True, type="primary")
            if submitted:
                if not all([new_username, new_password, full_name, email]):
                    st.error("Mandatory fields are missing.")
                else:
                    success, msg = auth_manager.register_user(new_username, new_password, full_name, email, department, reason)
                    if success:
                        st.success(msg)
                        # Add System Notification
                        notification_manager.add_notification(
                            "REGISTRATION",
                            "New Access Request",
                            f"User {new_username} ({full_name}) has requested research access.",
                            {"username": new_username, "dept": department}
                        )
                        st.info("System administrator will notify you upon approval.")
                    else:
                        st.error(msg)
        
        st.markdown('<div style="text-align: center; margin-top: 16px;">', unsafe_allow_html=True)
        if st.button("Return to Login", use_container_width=True):
            st.session_state.auth_view = "login"
            st.rerun()
        st.markdown('</div>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

@st.cache_resource
def get_pipeline(mode):
    pipeline = RAGPipeline()
    init_mode = mode if mode != "auto" else "hybrid"
    pipeline.initialize(mode=init_mode)
    return pipeline

def render_header(title, subtitle, icon_name="shield"):
    st.markdown(
        f"""
        <div class="main-header">
            <div class="header-icon-container">
                {get_icon_svg(icon_name, size=32)}
            </div>
            <div>
                <h1 style="font-size: 32px; font-weight: 800; color: var(--ink); margin: 0; letter-spacing: -0.02em;">{title}</h1>
                <p style="color: var(--muted); font-size: 16px; margin: 4px 0 0 0;">{subtitle}</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

def render_sidebar(pipeline):
    user = current_user()
    with st.sidebar:
        st.markdown(
            f'''
            <div style="display: flex; align-items: center; gap: 12px; margin-bottom: 24px;">
                <div style="background: var(--brand); width: 40px; height: 40px; border-radius: 12px; display: flex; align-items: center; justify-content: center; font-weight: 800; color: white;">
                    {user['name'][0].upper() if user and user.get('name') else 'U'}
                </div>
                <div>
                    <div style="font-weight: 700; color: white; font-size: 16px;">{user['name'] if user else 'Unknown User'}</div>
                    <div style="color: var(--muted); font-size: 12px; text-transform: uppercase; letter-spacing: 0.05em;">{user['role'] if user else 'USER'}</div>
                </div>
            </div>
            ''',
            unsafe_allow_html=True
        )

        # Main Navigation
        nav_items = [
            ("Dashboard", "dashboard", "Dashboard"),
            ("Chat Assistant", "chat", "Chat"),
        ]
        
        if user and user['role'] == 'ADMIN':
            nav_items.extend([
                ("Knowledge Base", "database", "Knowledge Base"),
                ("Admin Panel", "shield", "Admin Panel"),
            ])
        
        nav_items.append(("View Library", "library", "Library"))

        for label, icon, nav_key in nav_items:
            if st.button(label, key=f"nav_{nav_key}", use_container_width=True):
                st.session_state.active_nav = nav_key
                st.rerun()

        st.divider()
        if st.button("Secure Logout", key="logout_btn", use_container_width=True):
            logout()

def render_dashboard(pipeline):
    user = current_user()
    render_sidebar(pipeline)

    st.markdown('<div class="hero-section">', unsafe_allow_html=True)
    st.markdown(f'<div class="hero-title">Welcome back, {user["name"].split()[0] if user and user.get("name") else "User"}</div>', unsafe_allow_html=True)
    st.markdown('<div style="font-size: 18px; color: var(--muted); margin-bottom: 40px; letter-spacing: 0.01em;">Select your specialized environment to begin research</div>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

    # Health Alert when no API key is configured
    llm_online = pipeline.llm_manager and pipeline.llm_manager.clients
    if not llm_online:
        with st.expander("System Configuration Required", expanded=True):
            st.warning("No API key is configured. Using Heuristic Answer fallback.")
            
            t1, t2 = st.tabs(["API Key Configuration", "Voice (API)"])
            
            with t1:
                st.markdown(f"""
                **To enable AI answers, embeddings, reranking, vision, and translation with any API key:**
                1. Create or edit `.env` in your project root: `{project_root}`
                2. Add `API_KEY=your_api_key_here` (auto-detects OpenAI, Gemini, Groq, Anthropic, OpenRouter, HuggingFace, etc., or set `API_PROVIDER` / `API_BASE_URL`), or use a provider key such as `OPENAI_API_KEY`, `GEMINI_API_KEY`, `GROQ_API_KEY`, `ANTHROPIC_API_KEY`, `OPENROUTER_API_KEY`, `MISTRAL_API_KEY`, `DEEPSEEK_API_KEY`, `TOGETHER_API_KEY`, or `HF_TOKEN`.
                3. Click **Re-check API Configuration** below.
                """)
                
            with t2:
                st.markdown("""
                **Voice Services:**
                - **STT (Speech-to-Text):** Uses the configured STT-capable API (OpenAI, Groq, Gemini, or custom OpenAI-compatible endpoint).
                - **TTS (Text-to-Speech):** Uses a TTS-capable API when configured, with Browser Web Speech fallback.
                """)
            
            if st.button("Re-check API Configuration"):
                config.load_api_env(override=True)
                st.cache_resource.clear()
                st.rerun()

    col1, col2 = st.columns(2)

    with col1:
        st.markdown(
            f"""
            <div class="selection-card-new">
                <div class="card-icon">{get_icon_svg("chat", size=48, color="var(--brand)")}</div>
                <div class="selection-title" style="font-size: 24px; font-weight: 700; color: white; margin-top: 12px;">AI Chat Assistant</div>
                <div class="selection-desc" style="margin-top: 12px; font-size: 15px; color: var(--muted); line-height: 1.5;">Advanced interface for multi-document synthesis and intelligence extraction.</div>
            </div>
            """,
            unsafe_allow_html=True
        )
        if st.button("Initialize Chat", key="start_chat_btn", use_container_width=True, type="primary"):
            st.session_state.active_nav = "Chat"
            st.rerun()

    with col2:
        if user and user['role'] == 'ADMIN':
            st.markdown(
                f"""
                <div class="selection-card-new">
                    <div class="card-icon">{get_icon_svg("database", size=48, color="var(--brand)")}</div>
                    <div class="selection-title" style="font-size: 24px; font-weight: 700; color: white; margin-top: 12px;">Knowledge Base</div>
                    <div class="selection-desc" style="margin-top: 12px; font-size: 15px; color: var(--muted); line-height: 1.5;">Central repository management. Control indexing pipelines and system-wide settings.</div>
                </div>
                """,
                unsafe_allow_html=True
            )
            if st.button("Manage Intelligence", key="start_kb_btn", use_container_width=True, type="primary"):
                st.session_state.active_nav = "Knowledge Base"
                st.rerun()
        else:
            st.markdown(
                f"""
                <div class="selection-card-new">
                    <div class="card-icon">{get_icon_svg("library", size=48, color="var(--brand)")}</div>
                    <div class="selection-title" style="font-size: 24px; font-weight: 700; color: white; margin-top: 12px;">Research Library</div>
                    <div class="selection-desc" style="margin-top: 12px; font-size: 15px; color: var(--muted); line-height: 1.5;">Browse and search through the authorized document repository available for your research.</div>
                </div>
                """,
                unsafe_allow_html=True
            )
            if st.button("Explore Library", key="explore_lib_btn", use_container_width=True, type="primary"):
                st.session_state.active_nav = "Library"
                st.rerun()

    # Professional Insight Card
    def load_json(path):
        try:
            with open(path, 'r') as f:
                return json.load(f)
        except Exception:
            return []

    insight_type = st.session_state.get("insight_type", "Random")
    if "cached_insight" not in st.session_state or st.session_state.cached_insight is None or st.session_state.get("last_insight_type") != insight_type:
        options = ["Quote", "Educational Fact", "Did you know?"]
        current_type = random.choice(options) if insight_type == "Random" else insight_type

        content_html = ""
        if current_type == "Quote":
            quotes = load_json(config.QUOTES_PATH)
            if quotes:
                q = random.choice(quotes)
                content_html = f'<div style="font-size: 20px; font-style: italic; color: var(--ink); margin-bottom: 16px; line-height: 1.4;">"{q["text"]}"</div><div style="font-size: 13px; font-weight: 700; color: var(--brand); letter-spacing: 0.1em; text-transform: uppercase;">— {q["author"]}</div>'
        elif current_type == "Educational Fact":
            facts = load_json(config.FACTS_PATH)
            if facts:
                f = random.choice(facts)
                content_html = f'<div style="font-size: 18px; color: var(--ink); margin-bottom: 16px; line-height: 1.4;">{f["text"]}</div><div style="font-size: 13px; font-weight: 700; color: var(--brand); letter-spacing: 0.1em; text-transform: uppercase;">Scientific Observation</div>'
        elif current_type == "Did you know?":
            fun_facts = load_json(config.FUN_FACTS_PATH)
            if fun_facts:
                ff = random.choice(fun_facts)
                content_html = f'<div style="font-size: 18px; color: var(--ink); margin-bottom: 16px; line-height: 1.4;">{ff["text"]}</div><div style="font-size: 13px; font-weight: 700; color: var(--brand); letter-spacing: 0.1em; text-transform: uppercase;">Knowledge Brief</div>'

        st.session_state.cached_insight = content_html
        st.session_state.last_insight_type = insight_type

    if st.session_state.cached_insight:
        st.markdown(f'<div class="insight-card glass-card" style="margin-top: 40px; padding: 32px; border-radius: 20px; background: var(--surface); border: 1px solid var(--glass-border);">{st.session_state.cached_insight}</div>', unsafe_allow_html=True)

MAX_FILE_SIZE_BYTES = 50 * 1024 * 1024  # 50 MB

def validate_magic_bytes_stream(file_bytes, filename: str) -> bool:
    ext = os.path.splitext(filename)[1].lower()
    header = bytes(file_bytes[:16])
    if ext == '.pdf':
        return header.startswith(b'%PDF')
    elif ext in ['.docx', '.xlsx']:
        return header.startswith(b'PK\x03\x04')
    elif ext == '.png':
        return header.startswith(b'\x89PNG')
    elif ext in ['.jpg', '.jpeg']:
        return header.startswith(b'\xff\xd8\xff')
    elif ext == '.bmp':
        return header.startswith(b'BM')
    elif ext == '.webp':
        return header.startswith(b'RIFF') and len(header) >= 12 and header[8:12] == b'WEBP'
    elif ext in ['.txt', '.md', '.csv']:
        return b'\x00' not in header
    return True

def handle_permanent_upload(pipeline, uploaded_files):
    user = current_user()
    valid_count = 0
    for uploaded_file in uploaded_files:
        buf = uploaded_file.getbuffer()
        if len(buf) > MAX_FILE_SIZE_BYTES:
            st.error(f"File '{uploaded_file.name}' exceeds the maximum allowed size limit of 50MB.")
            continue
        if not validate_magic_bytes_stream(buf, uploaded_file.name):
            st.error(f"File '{uploaded_file.name}' failed magic bytes format validation.")
            continue

        original_filename = uploaded_file.name
        unique_filename = f"{uuid.uuid4().hex}_{original_filename}"
        
        temp_dir = os.path.join(config.PERSIST_DIR, "pending_review")
        os.makedirs(temp_dir, exist_ok=True)
        temp_path = os.path.join(temp_dir, unique_filename)
        
        with open(temp_path, "wb") as f:
            f.write(buf)
        
        metadata = {
            "user": user['username'] if user else 'unknown',
            "name": user['name'] if user else 'Unknown',
            "timestamp": datetime.now().isoformat(),
            "original_filename": original_filename,
            "description": f"User upload for research session"
        }
        pipeline.submit_source(temp_path, metadata)
        valid_count += 1
    
    if valid_count > 0:
        st.success(f"### Submission Received\n{valid_count} document(s) have been submitted for administrator review.")

def handle_temp_upload(pipeline, uploaded_files):
    valid_count = 0
    temp_docs = []
    
    temp_dir = os.path.join(config.PERSIST_DIR, "session_temp")
    os.makedirs(temp_dir, exist_ok=True)
    
    if "temp_files" not in st.session_state:
        st.session_state.temp_files = []
        
    for uploaded_file in uploaded_files:
        buf = uploaded_file.getbuffer()
        if len(buf) > MAX_FILE_SIZE_BYTES:
            st.error(f"File '{uploaded_file.name}' exceeds the maximum allowed size limit of 50MB.")
            continue
        if not validate_magic_bytes_stream(buf, uploaded_file.name):
            st.error(f"File '{uploaded_file.name}' failed magic bytes format validation.")
            continue
            
        original_filename = uploaded_file.name
        unique_filename = f"{uuid.uuid4().hex}_{original_filename}"
        temp_path = os.path.join(temp_dir, unique_filename)
        
        with open(temp_path, "wb") as f:
            f.write(buf)
            
        st.session_state.temp_files.append({
            "name": original_filename,
            "path": temp_path
        })
            
        docs = pipeline.loader.load(temp_path)
        temp_docs.extend(docs)
        
        valid_count += 1
        
    if temp_docs:
        if "session_docs" not in st.session_state:
            st.session_state.session_docs = []
        st.session_state.session_docs.extend(temp_docs)
        session_retriever = pipeline.create_session_retriever(st.session_state.session_docs)
        st.session_state.session_retriever = session_retriever
        st.success(f"### Temporary Upload Successful\n{valid_count} document(s) have been added to your current chat session.")

def render_chat(pipeline):
    user = current_user()
    if not st.session_state.active_chat_id:
        st.session_state.active_chat_id = str(uuid.uuid4())
        st.session_state.messages = []

    render_sidebar(pipeline)

    hcol1, hcol2 = st.columns([0.78, 0.22], vertical_alignment="center")
    with hcol1:
        st.markdown(
            f'''<div class="chat-workspace-header">
                <div>
                    <div class="chat-workspace-title">{get_icon_svg("chat", size=21, color="var(--brand)")} AI Research Intelligence</div>
                    <div class="chat-workspace-subtitle">Ask questions, attach research material, or dictate a request.</div>
                </div>
            </div>''',
            unsafe_allow_html=True,
        )
    with hcol2:
        if st.session_state.messages:
            export_data = json.dumps(st.session_state.messages, indent=2)
            st.download_button("Export", export_data, file_name=f"intel_export_{st.session_state.active_chat_id[:8]}.json", use_container_width=True)

    # Display message history
    for idx, msg in enumerate(st.session_state.messages):
        role = msg["role"]
        
        with st.chat_message(role):
            # Message Wrapper for Actions
            st.markdown(f'<div class="chat-msg-wrapper">', unsafe_allow_html=True)
            
            # Action Menu
            if role == "assistant":
                mcol1, mcol2, mcol3, mcol4 = st.columns([0.7, 0.1, 0.1, 0.1])
                with mcol2:
                    if st.button("Copy", key=f"copy_{idx}", help="Copy to Clipboard"):
                        escaped_text = json.dumps(msg["content"])
                        st.components.v1.html(
                            f"""
                            <script>
                            navigator.clipboard.writeText({escaped_text}).then(() => {{
                                console.log('Copied');
                            }}).catch(err => {{
                                console.error('Copy failed:', err);
                            }});
                            </script>
                            """,
                            height=0,
                            width=0,
                        )
                        st.toast("Copied to clipboard!")
                with mcol3:
                    if st.button("Speak", key=f"speak_{idx}", help="Speak Response"):
                        if tts_manager:
                            tts_manager.text_to_speech(msg["content"])
                with mcol4:
                    if st.button("Regen", key=f"regen_{idx}", help="Regenerate Response"):
                        if idx > 0 and st.session_state.messages[idx-1]["role"] == "user":
                            prompt_to_regen = st.session_state.messages[idx-1]["content"]
                            st.session_state.messages = st.session_state.messages[:idx]
                            st.session_state.pending_prompt = prompt_to_regen
                            st.rerun()
            elif role == "user":
                uc1, uc2 = st.columns([0.9, 0.1])
                with uc2:
                    if st.button("Edit", key=f"edit_{idx}", help="Edit Prompt"):
                        # Use pending_voice_text as a general input buffer for editing
                        st.session_state.pending_voice_text = msg["content"]
                        st.session_state.messages = st.session_state.messages[:idx]
                        st.rerun()

            st.markdown(msg["content"])
            
            if msg.get("sources"):
                with st.expander(f"Intelligence Trace ({len(msg['sources'])} sources)", expanded=False):
                    ri = msg.get("retrieval_info", {})
                    col_a, col_b, col_c = st.columns(3)
                    col_a.caption(f"**Method:** {ri.get('mode', 'N/A').upper()}")
                    col_b.caption(f"**Intent:** {ri.get('intent', 'QA').upper()}")
                    col_c.caption(f"**Latency:** {msg.get('latency', '0.0')}s")
                    st.divider()
                    for s in msg["sources"]:
                        src_path = s.get('source', 'Unknown')
                        name = src_path.split(os.sep)[-1]
                        st.markdown(f'<div style="display: flex; align-items: center; gap: 8px; font-weight: 600; color: white;">{get_icon_svg("file", size=14)} {name}</div>', unsafe_allow_html=True)
                        ext = os.path.splitext(name)[1].lower()
                        if ext in ['.png', '.jpg', '.jpeg', '.bmp', '.webp'] and os.path.exists(src_path):
                            st.image(src_path, caption=name, use_column_width=True)
                        text_display = s.get('text', '')[:300] + "..."
                        st.write(text_display)
                        st.divider()
            
            st.markdown('</div>', unsafe_allow_html=True)



    # Native composer: attachments and voice recording are built into the message bar.
    uc1, uc2 = st.columns([0.8, 0.2], vertical_alignment="center")
    with uc1:
        if st.session_state.get("temp_files"):
            st.markdown("**Attached Session Documents:**")
            for f in st.session_state.temp_files:
                st.markdown(f"📄 `{f['name']}`")
            if st.button("Request Permanent Indexing"):
                for f in st.session_state.temp_files:
                    metadata = {
                        "user": user['username'] if user else 'unknown',
                        "name": user['name'] if user else 'Unknown',
                        "timestamp": datetime.now().isoformat(),
                        "original_filename": f['name'],
                        "description": "User upload for research session (requested permanent)"
                    }
                    pipeline.submit_source(f['path'], metadata)
                st.success("Documents submitted for administrator review.")
    with uc2:
        if st.session_state.get("session_docs"):
            if st.button("Clear Temp Docs", use_container_width=True):
                if "temp_files" in st.session_state:
                    for f in st.session_state.temp_files:
                        try:
                            if os.path.exists(f["path"]):
                                os.remove(f["path"])
                        except Exception as e:
                            logger.warning(f"Failed to delete temp file {f['path']}: {e}")
                st.session_state.session_docs = []
                st.session_state.session_retriever = None
                st.session_state.temp_files = []
                st.rerun()
    if st.session_state.get("pending_voice_text"):
        st.session_state.chat_input = st.session_state.pending_voice_text
        st.session_state.pending_voice_text = ""

    prompt_payload = st.chat_input(
        "Message AI Research Intelligence...",
        key="chat_input",
        accept_file="multiple",
        file_type=["pdf", "docx", "txt", "csv", "md", "png", "jpg", "jpeg", "bmp", "webp", "tiff"],
        accept_audio=config.VOICE_ENABLED,
    )
    prompt = prompt_payload.text if prompt_payload else None
    attached_files = prompt_payload.files if prompt_payload else []
    recorded_audio = prompt_payload.audio if prompt_payload else None

    if st.session_state.get("pending_prompt"):
        prompt = st.session_state.pending_prompt
        st.session_state.pending_prompt = None

    if attached_files:
        handle_temp_upload(pipeline, attached_files)

    if recorded_audio and not prompt:
        if stt_manager and stt_manager.is_available:
            with st.spinner("Transcribing your recording..."):
                transcribed_text = stt_manager.transcribe(recorded_audio.getvalue())
            if transcribed_text and transcribed_text.startswith("STT Error:"):
                st.error(transcribed_text)
            elif transcribed_text:
                st.session_state.pending_voice_text = transcribed_text
                st.rerun()
        else:
            st.warning("Voice transcription is not available. Please type your message instead.")

    if prompt:
        st.chat_message("user").markdown(prompt)
        if user and not chat_history_manager.get_messages(st.session_state.active_chat_id):
            title = prompt[:30] + "..." if len(prompt) > 30 else prompt
            chat_history_manager.create_conversation(st.session_state.active_chat_id, user['username'], title)
        
        st.session_state.messages.append({"role": "user", "content": prompt, "timestamp": datetime.now().strftime("%H:%M")})
        chat_history_manager.add_message(st.session_state.active_chat_id, "user", prompt)

        with st.chat_message("assistant"):
            response_placeholder = st.empty()
            full_response = ""
            sources = []
            ri = {}
            start_time = time.time()
            import threading
            stop_event = threading.Event()
            
            try:
                generation_config = st.session_state.gen_config.copy()
                retrieval_top_k = generation_config.pop("top_k", config.TOP_K)
                history = st.session_state.messages[:-1]
                for chunk in pipeline.stream_query(
                    prompt,
                    top_k=retrieval_top_k,
                    history=history,
                    generation_config=generation_config,
                    stop_event=stop_event,
                    session_retriever=st.session_state.get("session_retriever")
                ):
                    if st.session_state.get("stop_generation"):
                        stop_event.set()
                        full_response += "\n\n[Generation Interrupted by User]"
                        break
                    if isinstance(chunk, dict) and "sources" in chunk:
                        sources = chunk.get("sources", [])
                        ri = chunk.get("retrieval_info", {})
                    elif isinstance(chunk, str):
                        if "Intelligence engine offline" in chunk and full_response == "":
                            full_response = pipeline._heuristic_answer(prompt, sources)
                            break
                        full_response += chunk
                        response_placeholder.markdown(full_response + "▌")
                
                st.session_state.stop_generation = False
                response_placeholder.markdown(full_response if full_response else "No answer could be generated.")
                latency = round(time.time() - start_time, 2)
                
                if full_response:
                    msg_data = {
                        "role": "assistant",
                        "content": full_response,
                        "timestamp": datetime.now().strftime("%H:%M"),
                        "sources": sources,
                        "retrieval_info": ri,
                        "latency": latency,
                        "llm_model": pipeline.get_active_model_label()
                    }
                    st.session_state.messages.append(msg_data)
                    chat_history_manager.add_message(st.session_state.active_chat_id, "assistant", full_response, sources, ri)
                    if user:
                        logger_db.log_query(user['username'], prompt, full_response, sources, latency, pipeline.get_active_model_label())
            except Exception as e:
                st.error(f"Critical Generation Error: {e}")
        
        st.rerun()

def render_admin_panel(pipeline):
    render_sidebar(pipeline)
    render_header("Security Operations Center", "Review system notifications, manage access, and audit logs.", icon_name="shield")
    
    t1, t2, t3, t4 = st.tabs(["Access Requests", "System Notifications", "Audit Logs", "User Audit"])
    
    with t1:
        st.subheader("Pending Approvals")
        pending = auth_manager.get_pending_users()
        if not pending:
            st.info("No pending user requests.")
        else:
            for p in pending:
                with st.expander(f"{p['name']} (@{p['username']})"):
                    st.write(f"Email: {p['email']} | Dept: {p['department']}")
                    st.write(f"Reason: {p['reason']}")
                    col1, col2 = st.columns(2)
                    if col1.button("Grant Access", key=f"app_{p['id']}", type="primary", use_container_width=True):
                        auth_manager.update_user_status(p['id'], 'APPROVED')
                        notification_manager.add_notification(
                            "SECURITY",
                            "Access Granted",
                            f"Access request for {p['username']} was APPROVED by administrator.",
                            {"user_id": p['id'], "action": "approve"}
                        )
                        st.rerun()
                    if col2.button("Deny Access", key=f"rej_{p['id']}", use_container_width=True):
                        auth_manager.update_user_status(p['id'], 'REJECTED')
                        notification_manager.add_notification(
                            "SECURITY",
                            "Access Denied",
                            f"Access request for {p['username']} was REJECTED by administrator.",
                            {"user_id": p['id'], "action": "reject"}
                        )
                        st.rerun()
    
    with t2:
        st.subheader("Recent Security Events")
        notifications = notification_manager.get_notifications(limit=50)
        if not notifications:
            st.info("No notifications found.")
        else:
            for n in notifications:
                col1, col2 = st.columns([0.8, 0.2])
                with col1:
                    icon_type = "admin" if n['type'] == 'LOGIN' else "edit"
                    st.markdown(
                        f'''
                        <div style="display: flex; align-items: flex-start; gap: 12px;">
                            <div style="margin-top: 4px;">{get_icon_svg(icon_type, size=18, color="var(--brand)")}</div>
                            <div>
                                <div style="font-weight: 600; color: white;">{n['title']}</div>
                                <div style="font-size: 13px; color: var(--muted);">{n['timestamp']} - {n['message']}</div>
                            </div>
                        </div>
                        ''',
                        unsafe_allow_html=True
                    )
                with col2:
                    if n['is_read'] == 0:
                        if st.button("Acknowledge", key=f"read_{n['id']}", use_container_width=True):
                            notification_manager.mark_as_read(n['id'])
                            st.rerun()
                    else:
                        st.caption("Acknowledged")
                st.divider()
    
    with t3:
        st.subheader("Query Audit")
        logs = logger_db.get_recent_logs(limit=100)
        if logs:
            st.dataframe(pd.DataFrame(logs), use_container_width=True)
        else:
            st.info("No logs found.")

    with t4:
        st.subheader("User Directory & Audit")
        all_users = auth_manager.get_all_users()
        if all_users:
            audit_data = []
            for u in all_users:
                audit_data.append({
                    "Username": u['username'],
                    "Name": u['name'],
                    "Email": u['email'],
                    "Department": u['department'],
                    "Role": u['role'],
                    "Status": u['status'],
                    "Created At": u['created_at'],
                    "Last Login": u['last_login'] if u['last_login'] else "Never"
                })
            
            df_audit = pd.DataFrame(audit_data)
            st.dataframe(df_audit, use_container_width=True, hide_index=True)
            
            # 1. Persistent Excel Master (Automatically updated via USER_DIRECTORY_PATH)
            excel_path = getattr(config, "USER_DIRECTORY_PATH", os.path.join(config.PROJECT_ROOT, "user_directory.xlsx"))
            if os.path.exists(excel_path):
                with open(excel_path, "rb") as f:
                    st.download_button(
                        label="📥 Download Master User Directory (Excel)",
                        data=f,
                        file_name="user_directory_master.xlsx",
                        mime='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
                        use_container_width=True,
                        help=f"This file is automatically synchronized in the project root: {excel_path}"
                    )
            
            # 2. On-the-fly CSV Export
            csv = df_audit.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📊 Export Current View to CSV (Excel Compatible)",
                data=csv,
                file_name=f"user_export_{datetime.now().strftime('%Y%m%d')}.csv",
                mime='text/csv',
                use_container_width=True
            )
        else:
            st.info("No users found.")

def render_sources_v3(pipeline):
    user = current_user()
    render_sidebar(pipeline)
    render_header("Knowledge Base", "Manage intelligence sources and indexing pipelines.", icon_name="database")
    
    if user and user['role'] == 'ADMIN':
        tab1, tab2, tab3, tab4 = st.tabs(["Review Queue", "Intelligence Management", "Index Config", "Status"])
        
        with tab1:
            st.subheader("Document Review Queue")
            pending = pipeline.source_registry.get_pending_sources()
            if not pending:
                st.info("No documents awaiting review.")
            else:
                for src, meta in pending.items():
                    filename = src.split(os.sep)[-1]
                    with st.expander(f"📄 {filename}"):
                        user_name = meta.get('name')
                        user_id = meta.get('user')
                        if user_name and user_id and user_name != 'Unknown' and user_id != 'unknown':
                            uploader_info = f"{user_name} ({user_id})"
                        elif user_id and user_id != 'unknown':
                            uploader_info = f"{user_id}"
                        else:
                            uploader_info = "Unknown/Legacy"

                        st.markdown(
                            f'''
                            <div style="margin-bottom: 12px;">
                                <div style="font-size: 14px; color: var(--muted);"><strong>Path:</strong> {src}</div>
                                <div style="font-size: 14px; color: var(--muted);"><strong>Uploaded by:</strong> {uploader_info}</div>
                                <div style="font-size: 14px; color: var(--muted);"><strong>Description:</strong> {meta.get('description', 'N/A')}</div>
                            </div>
                            ''',
                            unsafe_allow_html=True
                        )
                        c1, c2, c3, c4 = st.columns(4)
                        if c1.button("Approve & Index", key=f"app_src_{src}", type="primary", use_container_width=True):
                            pipeline.approve_source(src)
                            st.rerun()
                        if c2.button("Reject", key=f"rej_src_{src}", use_container_width=True):
                            pipeline.reject_source(src, reason="Administrative rejection")
                            st.rerun()
                        
                        if os.path.exists(src):
                            with open(src, "rb") as f:
                                c3.download_button("Download", f, file_name=filename, key=f"dl_pending_{src}", use_container_width=True)
                            
                            if c4.button("View Preview", key=f"view_btn_{src}", use_container_width=True):
                                st.session_state[f"preview_{src}"] = not st.session_state.get(f"preview_{src}", False)

                        if st.session_state.get(f"preview_{src}"):
                            st.markdown("---")
                            st.subheader("Document Preview")
                            ext = os.path.splitext(src)[1].lower()
                            try:
                                if ext in ['.png', '.jpg', '.jpeg', '.bmp', '.webp']:
                                    st.image(src, use_column_width=True)
                                elif ext in ['.txt', '.md', '.csv']:
                                    with open(src, 'r', encoding='utf-8', errors='ignore') as f:
                                        st.text_area("Content Preview", f.read(5000), height=300)
                                else:
                                    st.info("Direct preview not available for this file type. Please download to view.")
                            except Exception as e:
                                st.error(f"Error loading preview: {e}")
        
        with tab2:
            st.subheader("Authorized Sources")
            sources = pipeline.source_registry.get_sources()
            if not sources:
                st.info("No authorized sources registered. Add a local path below to begin indexing.")
            else:
                for s in sources:
                    filename = s.split(os.sep)[-1]
                    c1, c2, c3, c4 = st.columns([0.4, 0.2, 0.2, 0.2])
                    with c1:
                        st.markdown(f'<div style="display: flex; align-items: center; gap: 8px; font-weight: 500;">{get_icon_svg("folder", size=18)} {s}</div>', unsafe_allow_html=True)
                    
                    if c2.button("Revoke Access", key=f"rem_src_{s}", use_container_width=True):
                        pipeline.source_registry.remove_source(s)
                        st.rerun()
                    
                    if os.path.exists(s) and os.path.isfile(s):
                        with open(s, "rb") as f:
                            c3.download_button("Download", f, file_name=filename, key=f"dl_auth_{s}", use_container_width=True)
                        
                        if c4.button("View", key=f"view_auth_btn_{s}", use_container_width=True):
                            st.session_state[f"preview_{s}"] = not st.session_state.get(f"preview_{s}", False)
                    
                    if st.session_state.get(f"preview_{s}"):
                        with st.expander("Intelligence Content Preview", expanded=True):
                            ext = os.path.splitext(s)[1].lower()
                            try:
                                if ext in ['.png', '.jpg', '.jpeg', '.bmp', '.webp']:
                                    st.image(s, use_column_width=True)
                                elif ext in ['.txt', '.md', '.csv']:
                                    with open(s, 'r', encoding='utf-8', errors='ignore') as f:
                                        st.text_area("Content", f.read(5000), height=300)
                                else:
                                    st.info("Direct preview not available for this file type.")
                            except Exception as e:
                                st.error(f"Error: {e}")
            
            st.divider()
            st.subheader("Direct Administrative Indexing")
            source_input = st.text_input("Local folder path or file path", placeholder="e.g., /data/intelligence")
            if st.button("Index Directly", use_container_width=True, type="primary"):
                if source_input:
                    with st.status("Indexing...") as status:
                        pipeline.source_registry.add_source(source_input)
                        pipeline.initialize(force_reload=False)
                        status.update(label="Index Updated!", state="complete")
                        st.rerun()
        
        with tab3:
            st.subheader("Chunking Strategy")
            st.info(f"Strategy: {getattr(config, 'CHUNK_STRATEGY', 'Fixed-size')}")
            st.info(f"Chunk Size: {config.CHUNK_SIZE} tokens | Chunk Overlap: {config.CHUNK_OVERLAP} tokens")
            st.divider()
            st.subheader("Retrieval Defaults")
            st.info(f"Default Mode: {config.RETRIEVAL_MODE.upper()}")
            st.info(f"Reranking: {'Enabled' if config.RERANK_ENABLED else 'Disabled'}")
        
        with tab4:
            st.subheader("System Components")
            st.success(f"Embedding Model: {pipeline.get_active_embedding_model_name()} (API)")
            st.success(f"Vector Database: FAISS")
            st.divider()
            st.subheader("Indexing Metrics")
            docs_count = len(set(d.get("source", "") for d in pipeline.documents))
            m1, m2, m3 = st.columns(3)
            m1.metric("Documents", docs_count)
            m2.metric("Total Chunks", len(pipeline.chunks))
            m3.metric("Status", "Online")
            if st.button("Refresh Global Index", use_container_width=True):
                pipeline.initialize(force_reload=True)
                st.rerun()

def render_library_v3(pipeline):
    render_sidebar(pipeline)
    render_header("Knowledge Library", "Browse and search through all indexed documents.", icon_name="library")
    
    if not pipeline.documents:
        st.info("No documents indexed yet. Visit the Knowledge Base to register sources.")
        return
    
    docs_data = []
    seen_sources = set()
    for d in pipeline.documents:
        src = d.get("source", "Unknown")
        if src not in seen_sources:
            try:
                size_mb = os.path.getsize(src) / (1024 * 1024) if os.path.exists(src) else 0
                mod_time = datetime.fromtimestamp(os.path.getmtime(src)).strftime('%Y-%m-%d') if os.path.exists(src) else "N/A"
            except Exception:
                size_mb = 0
                mod_time = "N/A"
            
            docs_data.append({
                "Document": src.split(os.sep)[-1],
                "Type": src.split(".")[-1].upper() if "." in src else "TEXT",
                "Size (MB)": round(size_mb, 2),
                "Last Updated": mod_time,
                "Path": src
            })
            seen_sources.add(src)
    
    df = pd.DataFrame(docs_data)
    search_term = st.text_input("Search Library", placeholder="Filter by name...")
    if search_term:
        df = df[df['Document'].str.contains(search_term, case=False)]
    
    st.dataframe(df, use_container_width=True, hide_index=True)

# Main Flow Logic
init_state()

if not current_user():
    render_login()
    st.stop()

user = current_user()

with st.spinner("Initializing Intelligence Engine..."):
    try:
        pipeline = get_pipeline(active_retrieval_mode())
    except Exception as e:
        st.error(f"Intelligence Engine Initialization Failed: {e}")
        st.code(traceback.format_exc())
        st.stop()

nav = st.session_state.active_nav

if nav == "Dashboard": render_dashboard(pipeline)
elif nav == "Chat": render_chat(pipeline)
elif nav == "Knowledge Base":
    if user['role'] == 'ADMIN': render_sources_v3(pipeline)
    else: st.error("Access Denied."); st.session_state.active_nav = "Dashboard"; st.rerun()
elif nav == "Library": render_library_v3(pipeline)
elif nav == "Admin Panel":
    if user['role'] == 'ADMIN': render_admin_panel(pipeline)
    else: st.error("Access Denied."); st.session_state.active_nav = "Dashboard"; st.rerun()
else: render_dashboard(pipeline)
