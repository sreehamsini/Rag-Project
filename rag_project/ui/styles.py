
import streamlit as st

def get_enterprise_css():
    return """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');
    
    :root {
        --bg-main: #0B0E14;
        --bg-sidebar: #0F1219;
        --bg-card: #161B22;
        --bg-card-hover: #1C2128;
        --border-color: rgba(255, 255, 255, 0.08);
        --text-primary: #F0F6FC;
        --text-secondary: #8B949E;
        --brand-color: #2F81F7;
        --brand-hover: #58A6FF;
        --success-color: #238636;
        --danger-color: #DA3633;
        --warning-color: #D29922;
        --glass-bg: rgba(22, 27, 34, 0.7);
        --font-sans: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif;
        --font-mono: 'JetBrains Mono', 'SFMono-Regular', Consolas, 'Liberation Mono', Menlo, monospace;
    }
    
    .stApp {
        background-color: var(--bg-main);
        color: var(--text-primary);
        font-family: var(--font-sans);
    }
    
    /* Sidebar Styling */
    [data-testid="stSidebar"] {
        background-color: var(--bg-sidebar);
        border-right: 1px solid var(--border-color);
        padding-top: 2rem;
    }
    
    [data-testid="stSidebarNav"] {
        background-color: transparent;
    }
    
    /* Typography */
    h1, h2, h3, h4, h5, h6 {
        color: var(--text-primary);
        font-weight: 700;
        letter-spacing: -0.02em;
    }
    
    p, span, label {
        color: var(--text-secondary);
    }
    
    /* Buttons */
    .stButton > button {
        border-radius: 6px;
        font-weight: 500;
        padding: 0.5rem 1rem;
        transition: all 0.2s cubic-bezier(0.4, 0, 0.2, 1);
        border: 1px solid var(--border-color);
        background-color: var(--bg-card);
        color: var(--text-primary);
        width: 100%;
    }
    
    .stButton > button:hover {
        border-color: var(--text-secondary);
        background-color: var(--bg-card-hover);
    }
    
    .stButton > button[kind="primary"] {
        background-color: var(--brand-color);
        border: none;
        color: #FFFFFF;
    }
    
    .stButton > button[kind="primary"]:hover {
        background-color: var(--brand-hover);
        box-shadow: 0 0 15px rgba(47, 129, 247, 0.3);
    }
    
    /* Inputs */
    .stTextInput > div > div > input,
    .stTextArea > div > div > textarea {
        background-color: var(--bg-main) !important;
        color: var(--text-primary) !important;
        border: 1px solid var(--border-color) !important;
        border-radius: 6px !important;
    }
    
    .stTextInput > div > div > input:focus,
    .stTextArea > div > div > textarea:focus {
        border-color: var(--brand-color) !important;
        box-shadow: 0 0 0 2px rgba(47, 129, 247, 0.2) !important;
    }
    
    /* Cards */
    .enterprise-card {
        background-color: var(--bg-card);
        border: 1px solid var(--border-color);
        border-radius: 12px;
        padding: 1.5rem;
        margin-bottom: 1rem;
        transition: transform 0.2s, border-color 0.2s;
    }
    
    .enterprise-card:hover {
        border-color: var(--brand-color);
        background-color: var(--bg-card-hover);
    }
    
    /* Chat Interface */
    .chat-bubble {
        padding: 1rem 1.25rem;
        border-radius: 12px;
        margin-bottom: 1rem;
        line-height: 1.6;
        max-width: 85%;
    }
    
    .chat-bubble.user {
        background-color: var(--brand-color);
        color: white;
        align-self: flex-end;
        margin-left: auto;
    }
    
    .chat-bubble.assistant {
        background-color: var(--bg-card);
        border: 1px solid var(--border-color);
        color: var(--text-primary);
    }
    
    /* Code Blocks */
    code {
        font-family: var(--font-mono) !important;
        background-color: rgba(255, 255, 255, 0.05) !important;
        padding: 0.2rem 0.4rem !important;
        border-radius: 4px !important;
        color: #E2E8F0 !important;
    }
    
    pre {
        background-color: #0D1117 !important;
        border: 1px solid var(--border-color) !important;
        border-radius: 8px !important;
        padding: 1rem !important;
    }
    
    /* Status Indicators */
    .status-badge {
        display: inline-flex;
        align-items: center;
        padding: 0.25rem 0.75rem;
        border-radius: 9999px;
        font-size: 0.75rem;
        font-weight: 600;
        text-transform: uppercase;
    }
    
    .status-badge.online { background-color: rgba(35, 134, 54, 0.15); color: #3FB950; border: 1px solid rgba(63, 185, 80, 0.3); }
    .status-badge.offline { background-color: rgba(218, 54, 51, 0.15); color: #F85149; border: 1px solid rgba(248, 81, 73, 0.3); }
    .status-badge.pending { background-color: rgba(210, 153, 34, 0.15); color: #D29922; border: 1px solid rgba(210, 153, 34, 0.3); }
    
    /* Layout Helpers */
    .main-header {
        padding: 2rem 0;
        border-bottom: 1px solid var(--border-color);
        margin-bottom: 2rem;
    }
    
    .section-title {
        font-size: 1.5rem;
        margin-bottom: 1.5rem;
        display: flex;
        align-items: center;
        gap: 0.75rem;
    }
    
    /* Custom Scrollbar */
    ::-webkit-scrollbar {
        width: 8px;
        height: 8px;
    }
    ::-webkit-scrollbar-track {
        background: var(--bg-main);
    }
    ::-webkit-scrollbar-thumb {
        background: var(--border-color);
        border-radius: 10px;
    }
    ::-webkit-scrollbar-thumb:hover {
        background: var(--text-secondary);
    }
    
    /* Streamlit Overrides */
    [data-testid="stHeader"] {
        background-color: transparent;
    }
    
    .stTabs [data-baseweb="tab-list"] {
        gap: 2rem;
        background-color: transparent;
        border-bottom: 1px solid var(--border-color);
    }
    
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        background-color: transparent !important;
        border: none !important;
        color: var(--text-secondary);
    }
    
    .stTabs [data-baseweb="tab"]:hover {
        color: var(--text-primary);
    }
    
    .stTabs [aria-selected="true"] {
        color: var(--brand-color) !important;
        border-bottom: 2px solid var(--brand-color) !important;
    }

    /* Hide Streamlit Branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    
    </style>
    """

def apply_custom_styles():
    st.markdown(get_enterprise_css(), unsafe_allow_html=True)

def render_enterprise_header(title, subtitle=None, icon=None):
    from rag_project.ui.icons import get_icon_svg
    icon_html = f'<div style="background: rgba(47, 129, 247, 0.1); padding: 10px; border-radius: 8px;">{get_icon_svg(icon, size=24, color="var(--brand-color)")}</div>' if icon else ""
    st.markdown(
        f"""
        <div class="main-header" style="display: flex; align-items: center; gap: 1.5rem;">
            {icon_html}
            <div>
                <h1 style="margin: 0; font-size: 1.85rem;">{title}</h1>
                {f'<p style="margin: 0.25rem 0 0 0; font-size: 0.95rem;">{subtitle}</p>' if subtitle else ""}
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

def render_card(title, description, icon=None, key=None):
    from rag_project.ui.icons import get_icon_svg
    icon_html = f'<div style="margin-bottom: 1rem;">{get_icon_svg(icon, size=32, color="var(--brand-color)")}</div>' if icon else ""
    st.markdown(
        f"""
        <div class="enterprise-card">
            {icon_html}
            <h3 style="margin: 0 0 0.5rem 0; font-size: 1.25rem;">{title}</h3>
            <p style="margin: 0; font-size: 0.9rem; line-height: 1.5;">{description}</p>
        </div>
        """,
        unsafe_allow_html=True
    )

def render_status(label, type="online"):
    st.markdown(f'<span class="status-badge {type}">{label}</span>', unsafe_allow_html=True)
