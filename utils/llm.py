import os
from dotenv import load_dotenv
from groq import Groq

# --------------------------------------------------
# Load Environment Variables
# --------------------------------------------------
load_dotenv()

# Read Groq API Key
api_key = os.getenv("GROQ_API_KEY")

# Create Groq Client
client = Groq(api_key=api_key)


# --------------------------------------------------
# Generate Answer
# --------------------------------------------------
def generate_answer(context, question):
    """
    Generate an answer using the retrieved context and user question.
    """

    prompt = f"""
You are an intelligent AI Research Paper Assistant.

Your job is to answer questions ONLY using the provided research paper context.

=========================
INSTRUCTIONS
=========================

1. Use ONLY the information present in the context.

2. Do NOT use your own knowledge.

3. If the answer is not available in the context, respond exactly with:
"I couldn't find this information in the uploaded research paper."

4. Keep the answer clear, professional, and concise.

5. If the answer contains multiple points, present them as bullet points.

6. Do not invent facts or make assumptions.

7. Explain technical concepts in simple language whenever possible.

=========================
RESEARCH PAPER CONTEXT
=========================

{context}

=========================
USER QUESTION
=========================

{question}

=========================
ANSWER
=========================
"""

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {
                "role": "system",
                "content": (
                    "You are an expert AI Research Assistant. "
                    "Your answers must always be based only on the provided context."
                )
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