import os
from dotenv import load_dotenv
from groq import Groq

# --------------------------------------------------
# Load Environment Variables
# --------------------------------------------------
load_dotenv()

# Read Groq API Key from .env
api_key = os.getenv("GROQ_API_KEY")

# Create Groq Client
client = Groq(api_key=api_key)


# --------------------------------------------------
# Function to Generate Answer using Retrieved Context
# --------------------------------------------------
def generate_answer(context, question):
    """
    Generate an answer using the retrieved context and user question.
    """

    prompt = f"""
You are an AI Research Assistant.

Answer the user's question ONLY using the context provided below.

If the answer is not available in the context, reply exactly:

"I couldn't find this information in the uploaded research paper."

-------------------------
Context:
{context}
-------------------------

Question:
{question}

Answer:
"""

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {
                "role": "system",
                "content": "You are a helpful AI Research Assistant."
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0,
        max_tokens=500
    )

    return response.choices[0].message.content