COGNITO_REGION = os.getenv("COGNITO_REGION")
COGNITO_USER_POOL_ID = os.getenv("COGNITO_USER_POOL_ID")
COGNITO_APP_CLIENT_ID = os.getenv("COGNITO_APP_CLIENT_ID")
COGNITO_ISSUER = f"https://cognito-idp.{COGNITO_REGION}.amazonaws.com/{COGNITO_USER_POOL_ID}"

import gradio as gr
import uvicorn
from fastapi import FastAPI, Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from jose import JWTError, jwt
import requests
from langchain_community.llms.huggingface_pipeline import HuggingFacePipeline
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from dotenv import load_dotenv
import os



# --- 1. Load environment variables ---
load_dotenv()

MODEL_PATH = os.getenv("MODEL_PATH")
HF_TOKEN = os.getenv("HF_TOKEN")

# 1. load LLM from huggingface or local path
print("Loading Hugging Face model from repository or local path...")
try:
    model_path = MODEL_PATH if MODEL_PATH else "gpt2"
    hf_token = HF_TOKEN if HF_TOKEN else None

    # If model_path is a local directory, don't use token
    if os.path.exists(model_path):
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        model = AutoModelForCausalLM.from_pretrained(model_path, device_map="auto")
    else:
        # Load from Hugging Face Hub with authentication
        tokenizer = AutoTokenizer.from_pretrained(model_path, use_auth_token=hf_token)
        model = AutoModelForCausalLM.from_pretrained(model_path, device_map="auto", use_auth_token=hf_token)

    pipe = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=512,
        temperature=0.7,
        top_p=0.95,
        repetition_penalty=1.15
    )
    llm = HuggingFacePipeline(pipeline=pipe)
    print("Model loaded successfully!")
except Exception as e:
    print(f"Error loading model: {e}")
    print("Could not load the Hugging Face model. The application will exit.")
    exit()


# --- 3. Gradio Chat Interface ---
# This function defines the chat logic that will be exposed by the UI.
def create_chat_interface():
    def chat_function(message, history):
        # The `llm.invoke` method from LangChain sends the prompt to the model
        try:
            response = llm.invoke(message)
            # The response might be the full prompt + answer, so we extract just the new part.
            # This logic might need adjustment based on your specific model's output format.
            if isinstance(response, str) and response.startswith(message):
                 # Simple extraction: remove the input message from the start of the response.
                 answer = response[len(message):].strip()
                 return answer if answer else "I received your message but have no additional response."
            return response

        except Exception as e:
            print(f"Error during model inference: {e}")
            return "Sorry, I encountered an error while processing your request."

    # Create the Gradio ChatInterface
    chat_ui = gr.ChatInterface(
        fn=chat_function,
        title="SOC Security Chatbot (Local LLM)",
        description="Ask me anything about security operations. Your data remains on this machine.",
        theme="soft",
        examples=[
            ["What are the indicators of a potential phishing attack?"],
            ["Summarize the MITRE ATT&CK framework for initial access."],
            ["Create a checklist for responding to a malware incident."]
        ]
    ).queue() # Use queue() for better handling of concurrent users/requests
    return chat_ui


# --- 4. FastAPI Web Server & Authentication ---
app = FastAPI()

# Helper to get the Cognito public keys for JWT validation
def get_cognito_public_keys():
    jwks_url = f"{COGNITO_ISSUER}/.well-known/jwks.json"
    response = requests.get(jwks_url)
    response.raise_for_status()
    return response.json()["keys"]

cognito_public_keys = get_cognito_public_keys()
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="token") # This is a dummy URL

# Dependency to verify the Cognito JWT
async def get_current_user(token: str = Depends(oauth2_scheme)):
    try:
        # Find the correct key to decode the token
        unverified_header = jwt.get_unverified_header(token)
        rsa_key = {}
        for key in cognito_public_keys:
            if key["kid"] == unverified_header["kid"]:
                rsa_key = {
                    "kty": key["kty"],
                    "kid": key["kid"],
                    "use": key["use"],
                    "n": key["n"],
                    "e": key["e"]
                }
        
        if rsa_key:
            # Decode and validate the token
            payload = jwt.decode(
                token,
                rsa_key,
                algorithms=["RS256"],
                audience=COGNITO_APP_CLIENT_ID,
                issuer=COGNITO_ISSUER
            )
            # You can extract user info from the payload if needed
            username = payload.get("cognito:username")
            return {"username": username}
        
    except JWTError as e:
        print(f"JWT Error: {e}")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Could not validate credentials",
            headers={"WWW-Authenticate": "Bearer"},
        )
    except Exception as e:
        print(f"General Auth Error: {e}")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="An error occurred during authentication",
            headers={"WWW-Authenticate": "Bearer"},
        )

# --- 5. Mount the Gradio App into FastAPI ---
# We create the Gradio UI and mount it on a specific path.
# This path will be protected by our authentication dependency.
gradio_app = create_chat_interface()

# The key step: Gradio provides a helper to mount itself inside FastAPI.
# We add `Depends(get_current_user)` to the route to protect it.
# Now, no one can access '/chatbot' without a valid token.
app = gr.mount_gradio_app(app, gradio_app, path="/chatbot", dependencies=[Depends(get_current_user)])


# Add a public root endpoint for health checks or landing page
@app.get("/")
def read_root():
    return {"Status": "OK", "Description": "Secure Chatbot Server is running. Access the chatbot at /chatbot after authenticating."}

# This part allows running the script directly with `python main.py`
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=7860)
