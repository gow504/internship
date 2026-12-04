from langchain_google_genai import ChatGoogleGenerativeAI
model = "gemini-3.5-flash-lite"
api_key ="AQ.Ab8RN6IKLTaWFWWFv-UXAusrv7x3ARPr2UzLHE1JMqNWnL6egg"

temperature = 0.1

llm= ChatGoogleGenerativeAI(
        model=model,
        google_api_key=api_key,
        temperature=0.8,
        max_retries=2,  # helps with occasional free-tier rate limits
    )

response = llm.invoke('''iia you are business sentiment analyzer expert
you identify the business sentiment during sankranti festival in andhra pradesh and telangana states in india
1.identify the business regions
2.identify the websities
3.consolidate the data
give the best prompt for this i am practicing the chain of thought prompt

rules : 
1.give in strucutre way 
2.if incase any headings are there give in bullet points and bold''')

print("Type of response :", type(response).__name__)  # AIMessage
print("Answer           :", response.content)
print("Token usage      :", response.usage_metadata)



# from langchain_google_genai import ChatGoogleGenerativeAI
# from langchain_core.messages import SystemMessage, HumanMessage

# from dotenv import load_dotenv

# load_dotenv()

# # Get API key
# api_key = "AQ.Ab8RN6IRkTs-rSwoISTT-Rz37fCKEkpZDM0CJnhXeDsQPP_SMA"

# # Model configuration
# model = "gemini-3.5-flash-lite"

# llm = ChatGoogleGenerativeAI(
#     model=model,
#     google_api_key=api_key,
#     max_retries=2,
#     temperature=0.1
# )

# # System prompt
# system_prompt = """
# You are a programming tutor.

# Always generate answers using this exact structure:


# 3. C++ Program:
# 4. Java Program:


# Rules:
# - Use simple English.
# - Provide complete executable code.

# """

# # User prompt
# user_prompt = """
# Write a program to check whether a number is even or odd
# in C and Java.
# """

# # Invoke LLM
# response = llm.invoke([
#     SystemMessage(content=system_prompt),
#     HumanMessage(content=user_prompt)
# ])

# # Display response
# print("\nANSWER:\n")

# if isinstance(response.content, str):
#     print(response.content)
# else:
#     for block in response.content:
#         if block.get("type") == "text":
#             print(block["text"])


# print("Type of response :", type(response).__name__)  # AIMessage
# print("Answer           :", response.content)
# print("Token usage      :", response.usage_metadata)


