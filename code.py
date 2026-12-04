from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from dotenv import load_dotenv
import os

load_dotenv()

# API Key
api_key = os.getenv("GOOGLE_API_KEY")



# Model Configuration
llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=api_key,
    temperature=0,
    max_retries=2
)

# System Prompt
system_prompt = """
You are a professional Business Sentiment Analyst,
Cultural Researcher and Agricultural Market Analyst.

Your task is to analyze the upcoming Sankranthi festival 2027.

Analyze ONLY these two states:
1. Andhra Pradesh
2. Telangana

Analyze the following categories independently for each state:

1. Cultural Sentiment:
   Festival traditions, celebrations and public participation.

2. Business Sentiment:
   Gold and jewellery, textiles, retail, food, tourism,
   transportation, e-commerce and local businesses.

3. Harvesting Sentiment:
   Paddy and regional crops, harvesting cycles,
   farmer expectations and procurement activities.

4. Consumer Demand:
   Expected festival shopping trends and high-demand products.

5. Market Opportunities:
   Potential business opportunities and high-demand services.

Also provide:
- Overall cultural summary
- Overall business summary
- Overall harvesting summary
- Comparison between Andhra Pradesh and Telangana
- Business recommendations
- Final conclusion

IMPORTANT RULES:
- Do not analyze other states.
- Do not include challenges.
- Never invent statistics or survey results.
- Separate verified facts from predictions.
- Do not claim live sentiment analysis without actual data.
- Mention when reliable evidence is unavailable.
- Do not reveal private chain-of-thought reasoning.
- Return ONLY valid JSON.
- Do not include Markdown or explanations outside JSON.
"""

# Few-Shot Examples
messages = [

    SystemMessage(content=system_prompt),

    # Example 1
    HumanMessage(content="Analyze cultural sentiment for Sankranthi in Andhra Pradesh."),

    AIMessage(content="""
    {
        "state": "Andhra Pradesh",
        "cultural_sentiment": {
            "summary": "Sankranthi is an important harvest festival.",
            "traditions": [
                "Muggu competitions",
                "Bhogi celebrations",
                "Traditional family gatherings"
            ],
            "evidence_status": "General cultural information; current public sentiment not measured."
        }
    }
    """),

    # Example 2
    HumanMessage(content="Analyze business sentiment for Sankranthi in Telangana."),

    AIMessage(content="""
    {
        "state": "Telangana",
        "business_sentiment": {
            "summary": "Festival shopping may increase demand in selected retail sectors.",
            "sectors": [
                "Textiles and clothing",
                "Food and sweets",
                "Jewellery",
                "Retail markets"
            ],
            "evidence_status": "Expected seasonal trend; live market data not collected."
        }
    }
    """),

    # Actual User Question
    HumanMessage(content="""
    Analyze cultural, business and harvesting sentiment
    for Sankranthi 2027 in Andhra Pradesh and Telangana.

    Include consumer demand, market opportunities,
    overall analysis and business recommendations.

    Return a complete JSON report.
    """)
]

# Invoke Gemini
response = llm.invoke(messages)

# Display Answer
print("\nSANKRANTHI SENTIMENT ANALYSIS OUTPUT:\n")

if isinstance(response.content, str):
    print(response.content)
else:
    for block in response.content:
        if block.get("type") == "text":
            print(block["text"])

# Token Usage
print("\nTOKEN USAGE:")
print(response.usage_metadata)