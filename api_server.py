import os
from dotenv import load_dotenv 
import json 
import faiss
import numpy as np 
import torch
from datetime import datetime, timedelta
from fastapi import FastAPI, HTTPException, Depends, status
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from pydantic import BaseModel
from pymongo import MongoClient
from passlib.context import CryptContext
from jose import JWTError, jwt
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

load_dotenv()

SECRET_KEY = os.getenv("JWT_SECRET_KEY")
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 60

pwd_context = CryptContext(schemes=['bcrypt'], deprecated='auto')
oauth2_scheme = OAuth2PasswordBearer(tokenUrl='token')

MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017/")
client = MongoClient(MONGO_URI)
db = client['market_db']
users_col = db['users']
sessions_col = db['sessions']

# --- UPGRADED SCHEMAS (Added session_id) ---
class UserCreate(BaseModel):
    username: str
    password: str

class ChatRequest(BaseModel):
    query: str
    session_id: str # Now we track specific chat threads

class ChatResponse(BaseModel):
    answer: str
    context_used: list

app = FastAPI(title='Market Intelligence Agent API', version='3.0')
rag_system = {}

# --- AUTHENTICATION LOGIC ---
def verify_password(plain_password, hash_password):
    return pwd_context.verify(plain_password, hash_password)

def get_password_hash(password):
    return pwd_context.hash(password)

def create_access_token(data: dict):
    to_encode = data.copy()
    expire = datetime.utcnow() + timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    to_encode.update({'exp': expire})
    return jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)

def get_current_user(token: str = Depends(oauth2_scheme)):
    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Could not validate credentials",
        headers={"WWW-Authenticate": "Bearer"},
    )
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        username: str = payload.get("sub")
        if username is None:
            raise credentials_exception
    except JWTError:
        raise credentials_exception
    return username

@app.post("/register")
def register_user(user: UserCreate):
    if users_col.find_one({"username": user.username}):
        raise HTTPException(status_code=400, detail="Username already registered")
    hashed_password = get_password_hash(user.password)
    users_col.insert_one({"username": user.username, "password": hashed_password})
    return {"message": "User successfully created!"}

@app.post("/token")
def login_for_access_token(form_data: OAuth2PasswordRequestForm = Depends()):
    user = users_col.find_one({"username": form_data.username})
    if not user or not verify_password(form_data.password, user["password"]):
        raise HTTPException(status_code=400, detail="Incorrect username or password")
    access_token = create_access_token(data={"sub": user["username"]})
    return {"access_token": access_token, "token_type": "bearer"}

# --- NEW: THREAD MANAGEMENT ENDPOINTS ---
@app.get("/sessions")
def get_user_sessions(current_user: str = Depends(get_current_user)):
    """Fetches a list of all distinct chat thread IDs for the user."""
    # Returns a list of unique session_ids for this user
    distinct_sessions = sessions_col.distinct("session_id", {"username": current_user})
    return {"sessions": distinct_sessions}

@app.get("/history/{session_id}")
def get_chat_history(session_id: str, current_user: str = Depends(get_current_user)):
    """Fetches the history for one specific chat thread."""
    past_chats = list(sessions_col.find({"username": current_user, "session_id": session_id}).sort("timestamp", 1))
    formatted_history = []
    for chat in past_chats:
        formatted_history.append({"role": "user", "content": chat["query"]})
        formatted_history.append({"role": "assistant", "content": chat["response"]})
    return {"history": formatted_history}

@app.delete("/history/{session_id}")
def delete_chat_history(session_id: str, current_user: str = Depends(get_current_user)):
    """Deletes a specific chat thread for the current user."""
    # We securely delete only the messages that match BOTH the session_id AND the current user's JWT
    result = sessions_col.delete_many({"username": current_user, "session_id": session_id})
    
    if result.deleted_count == 0:
        raise HTTPException(status_code=404, detail="Chat thread not found or already deleted.")
        
    return {"message": "Chat thread deleted successfully."}

# --- AI & RAG LOGIC ---
@app.on_event("startup")
def load_models_on_startup():
    print("--- Server Starting. Waking up RAG Architecture ---")
    rag_system['index'] = faiss.read_index("rag_storage/market_news.index")
    with open("rag_storage/news_metadata.json", "r") as f:
        rag_system['articles'] = json.load(f)
    rag_system['embedder'] = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
    model_id = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    rag_system['device'] = device
    rag_system['tokenizer'] = AutoTokenizer.from_pretrained(model_id)
    base_model = AutoModelForCausalLM.from_pretrained(model_id, device_map=device)
    rag_system['model'] = PeftModel.from_pretrained(base_model, "./financial_agent_model/final_adapters")
    print("--- Sever Ready: All models loaded into memory. ---")

@app.post("/chat", response_model=ChatResponse)
def chat_endpoint(request: ChatRequest, current_user: str = Depends(get_current_user)):
    try:
        # Fetch memory specific to THIS thread
        past_chats = list(sessions_col.find({'username': current_user, 'session_id': request.session_id}).sort("timestamp", -1).limit(3))
        past_chats.reverse()

        memory_string = ""
        for chat in past_chats:
            memory_string += f"User: {chat['query']}\nAgent: {chat['response']}\n"

        question_vector = rag_system['embedder'].encode([request.query])
        question_vector = np.array(question_vector).astype("float32")
        distance, indices = rag_system['index'].search(question_vector, 2)

        retrieved_context = ""
        context_sources = []
        
        # FAISS Context Filter
        if distance[0][0] <= 1.5:
            for i in indices[0]:
                if i != -1:
                    articles = rag_system['articles'][i]
                    retrieved_context += f"- {articles['title']} : {articles['content']}\n"
                    context_sources.append(articles['title'])
        else:
            retrieved_context = "No direct news articles found. Rely heavily on the Past Conversation to answer."
        
        # --- FIX: TINYLLAMA NATIVE CHATML TAGS ---
        # This prevents looping and forces the AI to understand pronouns
        # --- FIX: AGGRESSIVE NEGATIVE PROMPTING ---
        augmented_prompt = f"""<|system|>
You are a direct, robotic financial API. Output ONLY the factual answer using the Context. No intros. No filler.</s>
<|user|>
CONTEXT:
{retrieved_context}

PAST CONVERSATION:
{memory_string}

CURRENT QUESTION: {request.query}</s>
<|assistant|>
"""
        inputs = rag_system['tokenizer'](augmented_prompt, return_tensors='pt').to(rag_system['device'])

        outputs = rag_system['model'].generate(
            **inputs,
            max_new_tokens=150,
            temperature=0.1,
            repetition_penalty=1.15,
            do_sample=True,
            pad_token_id=rag_system['tokenizer'].eos_token_id
        )

        response = rag_system['tokenizer'].decode(outputs[0], skip_special_tokens=True)
        # We split on <|assistant|> now because of the new prompt format
        final_answer = response.split("<|assistant|>")[-1].strip()

        # Save to DB with the thread ID
        sessions_col.insert_one({
            "username": current_user,
            "session_id": request.session_id,
            "query": request.query,
            "response": final_answer,
            "timestamp": datetime.utcnow()
        })

        return ChatResponse(answer=final_answer, context_used=context_sources)

    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))