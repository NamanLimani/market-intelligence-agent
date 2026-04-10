import os
import streamlit as st
import requests
import uuid

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="Market Intelligence Agent", page_icon="📈", layout="wide")

# --- SESSION STATE ---
if "access_token" not in st.session_state:
    st.session_state.access_token = None
if "messages" not in st.session_state:
    st.session_state.messages = []
if "session_id" not in st.session_state:
    # Generate a unique ID for a brand new thread
    st.session_state.session_id = str(uuid.uuid4())

def load_chat_history(session_id):
    """Helper function to load a specific thread's history."""
    headers = {"Authorization": f"Bearer {st.session_state.access_token}"}
    res = requests.get(f"{API_URL}/history/{session_id}", headers=headers)
    if res.status_code == 200:
        st.session_state.messages = res.json()["history"]
        st.session_state.session_id = session_id
    st.rerun()

# --- SIDEBAR (CHATGPT STYLE) ---
with st.sidebar:
    if st.session_state.access_token is None:
        st.title("🔐 Secure Access")
        
        # Create two neat tabs for Login and Register
        tab1, tab2 = st.tabs(["Login", "Register"])
        
        with tab1:
            username = st.text_input("Username", key="login_user")
            password = st.text_input("Password", type="password", key="login_pass")
            
            if st.button("Login", use_container_width=True):
                # FastAPI OAuth2 expects 'data' (Form Data) for login
                response = requests.post(f"{API_URL}/token", data={"username": username, "password": password})
                if response.status_code == 200:
                    st.session_state.access_token = response.json()["access_token"]
                    st.success("Logged In!")
                    st.rerun() 
                else:
                    st.error("Invalid credentials.")
                    
        with tab2:
            reg_username = st.text_input("New Username", key="reg_user")
            reg_password = st.text_input("New Password", type="password", key="reg_pass")
            
            if st.button("Create Account", use_container_width=True):
                # FastAPI Pydantic models expect 'json' for registration
                payload = {"username": reg_username, "password": reg_password}
                response = requests.post(f"{API_URL}/register", json=payload)
                
                if response.status_code == 200:
                    st.success("Account created! You can now log in via the Login tab.")
                elif response.status_code == 400:
                    st.error("Username already exists. Please choose another.")
                else:
                    st.error("Registration failed. Is the server running?")
    else:
        st.title("Chat Threads")
        
        # 1. NEW CHAT BUTTON
        if st.button("➕ New Chat", use_container_width=True):
            st.session_state.session_id = str(uuid.uuid4())
            st.session_state.messages = []
            st.rerun()
            
        st.divider()
        

        # 2. LIST PAST THREADS
        st.subheader("History")
        headers = {"Authorization": f"Bearer {st.session_state.access_token}"}
        sessions_res = requests.get(f"{API_URL}/sessions", headers=headers)
        
        if sessions_res.status_code == 200:
            past_sessions = sessions_res.json()["sessions"]
            for idx, s_id in enumerate(past_sessions):
                
                # --- NEW: SIDE-BY-SIDE BUTTONS ---
                col1, col2 = st.columns([4, 1]) # Make the chat button wide, and the trash button narrow
                
                with col1:
                    if st.button(f"Chat Thread {idx + 1}", key=f"load_{s_id}", use_container_width=True):
                        load_chat_history(s_id)
                        
                with col2:
                    if st.button("🗑️", key=f"del_{s_id}"):
                        del_res = requests.delete(f"{API_URL}/history/{s_id}", headers=headers)
                        if del_res.status_code == 200:
                            # If they deleted the chat they are currently looking at, clear the screen
                            if st.session_state.session_id == s_id:
                                st.session_state.session_id = str(uuid.uuid4())
                                st.session_state.messages = []
                            st.rerun() # Refresh the UI to remove the deleted button
            

        st.divider()
        if st.button("Logout", type="primary", use_container_width=True):
            st.session_state.access_token = None
            st.session_state.messages = []
            # We must also clear the session_id so the next user doesn't inherit the ghost of the thread
            st.session_state.session_id = str(uuid.uuid4()) 
            st.rerun()

# --- MAIN CHAT INTERFACE ---
if st.session_state.access_token is None:
    st.markdown("<h1 style='text-align: center; margin-top: 20%;'>📈 Autonomous Market Agent</h1>", unsafe_allow_html=True)
    st.markdown("<p style='text-align: center; color: gray;'>Please log in via the sidebar to begin.</p>", unsafe_allow_html=True)

else:
    st.header(f"Active Session")
    
    # Draw history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Chat Input
    if prompt := st.chat_input("Ask about EVs, AI stocks, or follow up..."):
        st.chat_message("user").markdown(prompt)
        st.session_state.messages.append({"role": "user", "content": prompt})

        headers = {"Authorization": f"Bearer {st.session_state.access_token}"}
        # Notice we are now sending the session_id to the backend!
        payload = {"query": prompt, "session_id": st.session_state.session_id}

        with st.spinner("Agent analyzing..."):
            res = requests.post(f"{API_URL}/chat", json=payload, headers=headers)
            
            if res.status_code == 200:
                data = res.json()
                answer = data["answer"]
                sources = data.get("context_used", [])

                full_response = answer
                if sources:
                    full_response += "\n\n**Sources:**\n"
                    for s in set(sources):
                        full_response += f"- *{s}*\n"

                with st.chat_message("assistant"):
                    st.markdown(full_response)
                
                st.session_state.messages.append({"role": "assistant", "content": full_response})
            else:
                st.error("Session expired or backend error.")