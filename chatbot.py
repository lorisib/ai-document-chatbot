import os
import re
import csv
import argparse
from pathlib import Path

from dotenv import load_dotenv
import pdfplumber
import google.generativeai as genai


####################################################
# ENVIRONMENT + GEMINI SETUP
####################################################

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise ValueError(
        "GEMINI_API_KEY is missing. Add it to your .env file."
    )


genai.configure(
    api_key=API_KEY
)


model = genai.GenerativeModel(
    model_name="gemini-3.1-flash-lite",
    generation_config={
        "temperature": 0
    }
)



####################################################
# STOPWORDS
####################################################

STOPWORDS = {
    "the","a","an","of","to","and","or",
    "is","are","was","were","be","been",
    "in","on","at","for","with","by",
    "as","that","this","it","from",
    "if","into","their","there","about",
    "what","which","who","when","where",
    "why","how","does","do","did",
    "can","could","would","should",
    "i","you","your","my","we",
    "they","he","she","them","our"
}



####################################################
# DOCUMENT LOADING
####################################################

def load_document(path):

    suffix = Path(path).suffix.lower()


    if suffix == ".txt":

        with open(
            path,
            "r",
            encoding="utf-8"
        ) as file:

            return file.read()



    elif suffix == ".pdf":

        text = []


        with pdfplumber.open(path) as pdf:

            for page in pdf.pages:

                page_text = page.extract_text()

                if page_text:

                    text.append(
                        page_text
                    )


        return "\n\n".join(text)



    else:

        raise ValueError(
            "Only PDF and TXT files are supported."
        )



####################################################
# CHUNKING
####################################################

def chunk_text(text, target_words=500):


    paragraphs = text.split("\n\n")


    chunks = []

    current = []

    current_words = 0



    for paragraph in paragraphs:


        words = paragraph.split()



        if (
            current_words + len(words) > target_words
            and current
        ):


            chunks.append(
                {
                    "id": len(chunks),
                    "text": "\n\n".join(current)
                }
            )


            current = [paragraph]

            current_words = len(words)



        else:

            current.append(paragraph)

            current_words += len(words)



    if current:

        chunks.append(
            {
                "id": len(chunks),
                "text": "\n\n".join(current)
            }
        )



    return chunks




####################################################
# TOKENIZATION
####################################################

def tokenize(text):


    words = re.findall(
        r"[a-zA-Z0-9]+",
        text.lower()
    )


    return [
        word
        for word in words
        if word not in STOPWORDS
    ]



####################################################
# RETRIEVAL
####################################################

def retrieve(question, chunks, top_k=3):

    question_words = set(
        tokenize(question)
    )

    scores = []


    for chunk in chunks:

        chunk_words = set(
            tokenize(chunk["text"])
        )


        score = 0


        for q_word in question_words:

            for c_word in chunk_words:

                # exact match
                if q_word == c_word:
                    score += 2


                # partial match
                elif (
                    q_word in c_word
                    or c_word in q_word
                ):
                    score += 1



        scores.append(
            (
                score,
                chunk
            )
        )


    scores.sort(
        key=lambda x:x[0],
        reverse=True
    )


    print("\nDEBUG RETRIEVAL")
    for score, chunk in scores[:5]:
        print(
            "Chunk:",
            chunk["id"],
            "Score:",
            score
        )


    return [
        item[1]
        for item in scores[:top_k]
    ]


    question_words = set(
        tokenize(question)
    )


    scores = []



    for chunk in chunks:


        chunk_words = set(
            tokenize(chunk["text"])
        )


        score = len(
            question_words &
            chunk_words
        )


        scores.append(
            (
                score,
                chunk
            )
        )



    scores.sort(
        key=lambda x: x[0],
        reverse=True
    )



    return [
        item[1]
        for item in scores[:top_k]
    ]




####################################################
# DOCUMENT QUESTION ANSWERING
####################################################

def ask_llm(question, context):


    prompt = f"""

You are a document question answering assistant.

You MUST answer ONLY from the provided context.

First classify coverage:

Coverage: Yes / Partial / No


Rules:

Yes:
The context fully answers the question.

Partial:
The context contains some useful information.

No:
The answer cannot be found in the context.


Your output format:

Coverage: <Yes/Partial/No>

Answer:
<answer>


If Coverage is No, write exactly:

I don't know — not found in the document.


QUESTION:

{question}


CONTEXT:

{context}

"""


    try:

        response = model.generate_content(
            prompt
        )

        return response.text


    except Exception as error:

        return f"Gemini API error: {error}"




####################################################
# EXAM QUESTION GENERATOR
####################################################

def generate_questions(context, number=10):


    prompt = f"""

You are an exam question generator.

Generate {number} possible exam questions ONLY from the document.

Rules:

- Do not use outside knowledge.
- Every question must be answerable from the document.
- Focus on important concepts.
- Include different difficulty levels:
    Easy
    Medium
    Hard


Return ONLY the questions.

Do not provide answers.


DOCUMENT:

{context}

"""


    response = model.generate_content(
        prompt
    )


    return response.text




####################################################
# LOGGING
####################################################

def log_result(question, chunks, response):


    exists = os.path.exists(
        "log.csv"
    )


    with open(
        "log.csv",
        "a",
        newline="",
        encoding="utf-8"
    ) as file:


        writer = csv.writer(file)



        if not exists:

            writer.writerow(
                [
                    "Question",
                    "Chunk IDs",
                    "Coverage",
                    "Answer"
                ]
            )



        coverage = "Unknown"


        for line in response.splitlines():

            if line.lower().startswith(
                "coverage"
            ):

                coverage = (
                    line.split(":")[-1]
                    .strip()
                )



        writer.writerow(
            [
                question,
                ",".join(
                    str(c["id"])
                    for c in chunks
                ),
                coverage,
                response
            ]
        )




####################################################
# MAIN PROGRAM
####################################################

def main():

    parser = argparse.ArgumentParser(
        description="AI Document Assistant"
    )


    parser.add_argument(
        "document",
        help="PDF or TXT file path"
    )


    args = parser.parse_args()



    print("\nLoading document...")


    text = load_document(
        args.document
    )


    print("Creating chunks...")


    chunks = chunk_text(
        text
    )


    print(
        f"Created {len(chunks)} chunks."
    )



    while True:


        print(
            """
=========================
1. Ask a question
2. Generate exam questions
3. Exit
=========================
"""
        )


        choice = input(
            "Choose: "
        )



        if choice == "1":


            question = input(
                "\nQuestion: "
            )


            selected = retrieve(
                question,
                chunks
            )


            context = "\n\n----------------\n\n".join(
                c["text"]
                for c in selected
            )


            answer = ask_llm(
                question,
                context
            )


            print(
                "\n"
                + answer
                + "\n"
            )


            log_result(
                question,
                selected,
                answer
            )




        elif choice == "2":


            print(
                "\nGenerating questions...\n"
            )


            context = "\n\n".join(
                c["text"]
                for c in chunks[:10]
            )


            questions = generate_questions(
                context,
                10
            )


            print(
                questions
            )




        elif choice == "3":

            break



        else:

            print(
                "Invalid option."
            )



    print(
        """
Limitations:
- Keyword retrieval misses synonyms.
- No embeddings are used.
- Large documents need better retrieval.
- PDF extraction quality affects results.
- Only selected chunks are sent to Gemini.
- Vector databases would improve scaling.
"""
    )



if __name__ == "__main__":

    main()