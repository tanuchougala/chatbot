import requests

BASE_URL = "http://127.0.0.1:8000"

# 1. Test health
print("HEALTH CHECK")
print(requests.get(f"{BASE_URL}/health").json())

# 2. Create session
print("\nCREATE SESSION")
session = requests.post(f"{BASE_URL}/session").json()
print(session)

session_id = session["session_id"]

# 3. Test chatbot
print("\nCHAT TEST")
response = requests.post(
    f"{BASE_URL}/chat",
    json={
        "question": "What are the symptoms of rice blast disease?",
        "session_id": session_id
    }
)

print(response.status_code)
print(response.json())

# 4. Test conversation memory
print("\nMEMORY TEST")
response = requests.post(
    f"{BASE_URL}/chat",
    json={
        "question": "How can I prevent it?",
        "session_id": session_id
    }
)

print(response.status_code)
print(response.json())

# 5. Clear session
print("\nCLEAR SESSION")
response = requests.post(
    f"{BASE_URL}/chat/clear",
    json={"session_id": session_id}
)

print(response.status_code)
print(response.json())