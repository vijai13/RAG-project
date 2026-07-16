import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

def generate_answer(query,retrived_chunks):
    context = "\n\n".join(retrived_chunks)
    prompt = f"""Answer the question based ONLY on the context below. If the context doesn't contain the answer, say so.

Context:
{context}

Question: {query}
Answer:"""
    response=client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role":"user","content":prompt}]
    )
    return response.choices[0].message.content


