import streamlit as st
import pandas as pd
import requests
import re

from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


st.set_page_config(
    page_title="Restaurant AI Assistant",
    page_icon="🍽️",
    layout="centered"
)

st.title("🍽️ Restaurant Menu AI Assistant")

st.write(
    "Welcome! Ask me about our meals, drinks and prices."
)
#load the restaraunt menu
@st.cache_data
def load_menu():
    file_path = Path(__file__).parent / "restaurant_menu.csv"
    df = pd.read_csv(file_path)
    df["price"] = pd.to_numeric(df["price"])
    return df
df = load_menu()
#prepare the menu  for text search
df["search_text"] = (
    df["name"] + " " +
    df["category"] + " " +
    df["description"]
)
vectorizer = TfidfVectorizer()
menu_vectors = vectorizer.fit_transform(
    df["search_text"]
)
#create retrival function
def retrieve_menu(question):
    q = question.lower()
    results = df.copy()
    used_filter = False
    # 1. Check for a price range
    range_match = re.search(
        r"between\s+(?:ksh\s*)?(\d+)\s+and\s+(?:ksh\s*)?(\d+)",
        q
    )
    if range_match:
        minimum = int(range_match.group(1))
        maximum = int(range_match.group(2))

        results = results[
            (results["price"] >= minimum) &
            (results["price"] <= maximum)
        ]
        used_filter = True

    else:
        # 2. Check for a budget
        budget_match = re.search(
            r"(?:less than|below|under|up to|at most)\s*(?:ksh\s*)?(\d+)",
            q
        )
        if budget_match:
            budget = int(budget_match.group(1))
            if any(x in q for x in ["up to", "at most"]):
                results = results[results["price"] <= budget]
            else:
                results = results[results["price"] < budget]

            used_filter = True

    # 3. Filter by category
    if "vegetarian" in q:
        results = results[
            results["category"].str.lower() == "vegetarian"
        ]
        used_filter = True

    elif any(x in q for x in ["drinks", "drink", "juice", "soda"]):
        results = results[
            results["category"].str.lower() == "drinks"
        ]
        used_filter = True

    # 4. Cheapest or most expensive
    if "cheapest" in q or "lowest price" in q:
        return results.nsmallest(1, "price")

    if "most expensive" in q or "highest price" in q:
        return results.nlargest(1, "price")

    # Return results from structured filters
    if used_filter:
        return results

    # 5. Display the whole menu
    if any(x in q for x in [
        "show me the menu",
        "what meals do you have",
        "what do you sell",
        "what is on the menu"
    ]):
        return df

    # 6. Check for an exact menu item
    for name in df["name"]:

        if name.lower() in q:
            return df[df["name"] == name]

    # 7. Use TF-IDF for other questions
    question_vector = vectorizer.transform([question])

    similarities = cosine_similarity(
        question_vector,
        menu_vectors
    )[0]

    matching_indexes = [
        i for i, score in enumerate(similarities)
        if score >= 0.15
    ]

    if not matching_indexes:
        return pd.DataFrame()

    matching_indexes.sort(
        key=lambda i: similarities[i],
        reverse=True
    )

    return df.iloc[matching_indexes]
    #connect to gemini
    @st.cache_resource
def get_gemini_client():

    return genai.Client(
        api_key=st.secrets["GEMINI_API_KEY"]
    )


client = get_gemini_client()
#create an AI Responce function
def restaurant_assistant(question):

    # Retrieve menu records
    results = retrieve_menu(question)

    if results.empty:
        return (
            "Sorry, I could not find relevant information "
            "in our restaurant menu."
        )

    # Convert retrieved records into text
    menu_context = results[
        ["name", "category", "price", "description"]
    ].to_string(index=False)

    # Prepare the prompt
    prompt = f"""
    You are a friendly restaurant menu assistant.

    Answer using ONLY the restaurant information below.

    Rules:
    - Never invent meals or prices.
    - Do not recommend meals outside the supplied information.
    - Do not invent ingredients.
    - If information is missing, say so.
    - Be friendly and conversational.

    RESTAURANT MENU:
    {menu_context}

    CUSTOMER QUESTION:
    {question}

    Give a helpful answer.
    """

    # Send the prompt to Gemini
    response = client.models.generate_content(
        model="gemini-3.8-flash",
        contents=prompt
    )

    return response.text