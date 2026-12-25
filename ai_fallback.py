
def generate_fallback_answer(
    groq_client,
    question,
    retrieved_context=None,
    model="llama-3.3-70b-versatile"
):
    """
    Generate an answer using Groq.
    Use PDF context when available.
    Otherwise use general knowledge.
    """

    if retrieved_context:
        prompt = f"""
Answer the question using the PDF context below.

PDF CONTEXT:
{retrieved_context}

QUESTION:
{question}

If the answer is not available in the PDF,
clearly say that it is not found in the PDF.
"""
        source = "PDF / RAG"
    else:
        prompt = f"""
Answer this question using your general knowledge.

QUESTION:
{question}

Clearly mention that this answer is based
on general AI knowledge, not an uploaded PDF.
"""
        source = "Groq AI General Knowledge"

    response = groq_client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.3
    )

    answer = response.choices[0].message.content

    return answer, source
