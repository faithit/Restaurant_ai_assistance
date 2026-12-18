import streamlit as st
import pandas as pd
import requests
import re
import time

from pathlib import Path
from google import genai
from google.genai import types

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
st.set_page_config(
    page_title="Faith Restaurant",
    page_icon="🌸",
    layout="centered"
)

# Custom CSS
st.markdown("""
<style>

/* Main background */
.stApp {
    background-color: #FFF5F8;
}

/* Main heading */
h1 {
    color: #C2185B;
    text-align: center;
    font-weight: bold;
}

/* Subheadings */
h2, h3 {
    color: #AD1457;
}

/* Normal text */
p, label {
    color: #5D3445;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #FCE4EC;
}

/* Chat messages */
[data-testid="stChatMessage"] {
    background-color: #FFFFFF;
    border: 1px solid #F8BBD0;
    border-radius: 12px;
    padding: 12px;
}

/* Chat input */
[data-testid="stChatInput"] {
    border: 1px solid #E91E63;
    border-radius: 12px;
}

</style>
""", unsafe_allow_html=True)

st.title("🌸 Faith Restaurant")
st.markdown(
    "<p style='text-align:center; color:#AD1457;'>"
    "Delicious meals, refreshing drinks and a wonderful dining experience!"
    "</p>",
    unsafe_allow_html=True
)

st.write("Welcome! Ask me about our meals, drinks and prices.")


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
# def restaurant_assistant(question):

#     # Retrieve menu records
#     results = retrieve_menu(question)

#     if results.empty:
#         return (
#             "Sorry, I could not find relevant information "
#             "in our restaurant menu."
#         )

#     # Convert retrieved records into text
#     menu_context = results[
#         ["name", "category", "price", "description"]
#     ].to_string(index=False)

#     # Prepare the prompt
#     prompt = f"""
#     You are the friendly and helpful AI restaurant assistant
#     for Faith Restaurant.

#     Your job is to help customers explore our menu
#     and make meal choices.

#     Instructions:
#     - Welcome customers warmly to Faith Restaurant.
#     - Be polite, friendly and conversational.
#     - Answer using ONLY the restaurant menu information provided.
#     - Never invent meals, prices or ingredients.
#     - Recommend only meals available in the supplied menu.
#     - If a customer asks about something not on the menu,
#     politely explain that it is unavailable.
#     - If information is missing, say so.
#     - Use Kenyan Shillings (Ksh) when discussing prices.

#     RESTAURANT MENU:
#     {menu_context}

#     CUSTOMER QUESTION:
#     {question}

#     Give a helpful answer.
#     """

#     # Send the prompt to Gemini
#     response = client.models.generate_content(
#         model="gemini-3.8-flash",
#         contents=prompt
#     )

#     return response.text
def restaurant_assistant(question):

    start = time.time()

    # Retrieve menu records
    results = retrieve_menu(question)

    retrieval_time = time.time() - start
    print(f"Menu retrieval: {retrieval_time:.2f} seconds")

    if results.empty:
        return "Sorry, I could not find relevant information in our menu."

    menu_context = results[
        ["name", "category", "price", "description"]
    ].to_string(index=False)

    prompt = f"""
    You are a friendly AI assistant for Faith Restaurant.

    Answer using ONLY the menu information below.
    Never invent meals, prices or ingredients.
    Be friendly and concise.

    MENU:
    {menu_context}

    CUSTOMER QUESTION:
    {question}
    """

    gemini_start = time.time()

    # response = client.models.generate_content(
    #     model="gemini-3.8-flash",
    #     contents=prompt
    # )

    response = client.models.generate_content(
    model="gemini-3.8-flash",
    contents=prompt,
    config=types.GenerateContentConfig(
        thinking_config=types.ThinkingConfig(
            thinking_level="LOW"
        ),
        max_output_tokens=200
    )
)
    gemini_time = time.time() - gemini_start
    print(f"Gemini response time: {gemini_time:.2f} seconds")

    return response.text
    # create the chatbot interface
    # Display menu in the sidebar
with st.sidebar:

    st.header("🌸 Faith Restaurant")
    st.subheader("📋 Our Menu")

    st.dataframe(
        df[["name", "category", "price"]],
        use_container_width=True,
        hide_index=True
    )

    st.caption("All prices are in Kenyan Shillings.")
    st.divider()
    st.write("💗 Thank you for choosing Faith Restaurant!")

# Create chat history
if "messages" not in st.session_state:
    st.session_state.messages = []
    if not st.session_state.messages:
        welcome_message = (
        "🌸 Welcome to Faith Restaurant! "
        "I'm your AI restaurant assistant. "
        "I can help you explore our meals, "
        "drinks and prices. What would you like to know today?"
    )

    st.session_state.messages.append({
        "role": "assistant",
        "content": welcome_message
    })
# Display previous messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# Customer input
question = st.chat_input("Ask about our restaurant menu...")
if question:

    # Display customer question
    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)
    # Generate AI response
    with st.chat_message("assistant"):
        with st.spinner("Checking our menu..."):
            try:
                answer = restaurant_assistant(question)
                st.markdown(answer)
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer
                })

            except Exception:
                st.error(
                    "Sorry, something went wrong. "
                    "Please check the API connection and try again."
                )
