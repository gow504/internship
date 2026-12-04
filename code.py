
import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

# Load environment variables
load_dotenv()

# Get API key from .env
api_key = os.getenv("GOOGLE_API_KEY")


model = "gemini-3.5-flash-lite"
temperature = 0.1

llm = ChatGoogleGenerativeAI(
    model=model,
    google_api_key=api_key,
    temperature=temperature,
    max_retries=2
)


prompt = """

Task:

you are a professional Business Sentiment Analyst, Cultural Researcher and Agricultural Market Analyst.
"Cultural, business, harvesting sentiment for upcoming Sankranthi festival in South Indian states. (Andhra Pradesh, Telangana, Tamilnadu, Kerala, Karnataka)"

sub tasks:
a. Identify business regions across south Indian states
b. identify websites which provide business sentiment for the identied regions
c. consolidate the response from the above tasks
d. formulate the response json format

"""

response = llm.invoke(prompt)

print("\n===== GEMINI RESPONSE =====\n")

if isinstance(response.content, list):
    for item in response.content:
        if item.get("type") == "text":
            print(item["text"])
else:
    print(response.content)
print("Answer           :", response.content)
print("Token usage      :", response.usage_metadata)