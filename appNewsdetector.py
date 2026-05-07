import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import PassiveAggressiveClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
import re
import string

# ── Generate Training Data ────────────────────────────────────
@st.cache_data
def generate_training_data():
    real_news = [
        "The government announced new economic policies to boost GDP growth this quarter",
        "Scientists discover new treatment for diabetes after years of research",
        "Stock markets rise as inflation data comes in lower than expected",
        "NASA successfully launches new satellite for climate monitoring",
        "World leaders meet at UN summit to discuss climate change solutions",
        "New study shows regular exercise reduces risk of heart disease by 30 percent",
        "Central bank raises interest rates to control rising inflation",
        "Tech giant reports record quarterly earnings beating analyst expectations",
        "International trade agreement signed between multiple countries",
        "Researchers develop new vaccine showing promising results in trials",
        "Government allocates budget for infrastructure development projects",
        "Olympic committee announces host city for upcoming games",
        "Scientists confirm discovery of new exoplanet in habitable zone",
        "Supreme court rules on landmark privacy case affecting millions",
        "New education policy aims to improve learning outcomes nationwide",
        "Healthcare workers receive training on new medical procedures",
        "Environmental agency reports improvement in air quality standards",
        "Economic survey shows unemployment rate drops to record low",
        "International space station receives new crew of astronauts",
        "Parliament passes new legislation on data protection and privacy",
        "Reserve bank announces monetary policy changes for next quarter",
        "Sports federation updates rules for upcoming championship",
        "New research links poor sleep to increased health risks",
        "City council approves major urban development project",
        "Election commission announces voter registration deadline",
        "Ministry of health issues guidelines for disease prevention",
        "Technology companies invest in renewable energy initiatives",
        "Court orders company to pay compensation to affected customers",
        "New bridge construction project to ease traffic congestion",
        "University researchers publish findings on climate adaptation",
        "Trade deficit narrows as exports increase significantly",
        "Government launches digital literacy program for rural areas",
        "Hospital introduces new robotic surgery technology",
        "Central election committee certifies results of recent election",
        "Scientists map complete genome of rare species for conservation",
        "New airport terminal opens to handle increased passenger traffic",
        "Financial regulator issues warning about investment scams",
        "International film festival announces award nominations",
        "Public transport system upgrades announced for major cities",
        "Research institute publishes annual report on global health",
    ]

    fake_news = [
        "SHOCKING: Celebrity secretly controls world government from underground bunker",
        "URGENT: Drinking bleach cures all diseases doctors dont want you to know",
        "BREAKING: Aliens have landed and government is hiding the truth from everyone",
        "Scientists ADMIT moon landing was completely faked in Hollywood studio",
        "This one weird trick makes you lose 30 pounds in just 3 days guaranteed",
        "EXPOSED: All vaccines contain microchips to track your location always",
        "Miracle cure discovered that big pharma does not want public to know about",
        "SHOCKING TRUTH: 5G towers are spreading the virus to control population",
        "Government spraying chemicals from planes to control peoples minds secretly",
        "Ancient documents PROVE that earth is actually flat scientists are lying",
        "AMAZING: Man grows back lost limb using simple household ingredients",
        "BOMBSHELL: Famous politician caught eating at satanic ritual ceremony",
        "Scientists HIDE evidence that dinosaurs are still alive in secret jungle",
        "EXPOSED: Your tap water contains mind control substances added secretly",
        "MIRACLE: Cancer cured completely by eating this one specific fruit daily",
        "URGENT WARNING: New phone update secretly records all your conversations",
        "Illuminati CONFIRMS plan to reduce world population by 90 percent soon",
        "SHOCKING: Famous actor has been dead for years replaced by robot clone",
        "Scientists ADMIT that gravity does not actually exist it is all fake",
        "BREAKING: Secret cure for aging discovered but hidden by pharmaceutical companies",
        "EXPOSED: School textbooks contain hidden propaganda to brainwash children",
        "MIRACLE CURE: Simple spice in your kitchen destroys all types of cancer",
        "Government ADMITS to creating earthquakes using secret weather machine",
        "SHOCKING REVELATION: Famous brands secretly owned by single world family",
        "Scientists HIDE discovery that humans can photosynthesize like plants do",
        "BOMBSHELL: Election results manipulated by artificial intelligence system",
        "URGENT: New law will allow government to enter homes without permission",
        "EXPOSED: Social media companies reading your private thoughts via phone",
        "MIRACLE: Blind man regains complete sight after eating special herb daily",
        "SHOCKING: World leaders secretly replaced by lookalike actors years ago",
        "Scientists ADMIT evolution is completely false and textbooks are lying",
        "BREAKING: Popular drink contains ingredient that makes people addicted",
        "EXPOSED: Banks planning to steal all savings accounts within coming weeks",
        "MIRACLE TREATMENT: Common household item reverses all signs of aging fast",
        "URGENT WARNING: New technology can read your dreams while you are sleeping",
        "Government SECRETLY testing mind control drugs in public water supply now",
        "SHOCKING: Famous company admits products cause diseases but hides truth",
        "Scientists CONFIRM that the earth is only 6000 years old after new study",
        "EXPOSED: Hospital secretly experimenting on patients without consent daily",
        "BOMBSHELL REVELATION: Moon is actually artificial satellite built by aliens",
    ]

    texts = real_news + fake_news
    labels = [0] * len(real_news) + [1] * len(fake_news)  # 0=Real, 1=Fake

    # Augment data
    augmented_texts = []
    augmented_labels = []
    for text, label in zip(texts, labels):
        augmented_texts.append(text)
        augmented_labels.append(label)
        augmented_texts.append(text.lower())
        augmented_labels.append(label)
        augmented_texts.append(text.upper())
        augmented_labels.append(label)

    return augmented_texts, augmented_labels

# ── Train Model ───────────────────────────────────────────────
@st.cache_data
def train_model():
    texts, labels = generate_training_data()

    vectorizer = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2),
        stop_words='english'
    )
    X = vectorizer.fit_transform(texts)
    y = np.array(labels)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = PassiveAggressiveClassifier(max_iter=50)
    model.fit(X_train, y_train)

    acc = accuracy_score(y_test, model.predict(X_test))
    return model, vectorizer, acc

# ── Text Analysis ─────────────────────────────────────────────
def analyze_text(text):
    fake_keywords = [
        'SHOCKING', 'EXPOSED', 'BREAKING', 'URGENT', 'MIRACLE',
        'BOMBSHELL', 'ADMIT', 'HIDE', 'SECRET', 'TRUTH',
        'doctors dont want', 'they dont want', 'wake up',
        'share before deleted', '!!!'
    ]
    found_keywords = [kw for kw in fake_keywords if kw.lower() in text.lower()]
    return found_keywords

# ── App ───────────────────────────────────────────────────────
st.set_page_config(page_title="Fake News Detector", page_icon="📰", layout="wide")
st.title("📰 Fake News Detector")
st.write("Paste any news headline or article to check if it's Real or Fake!")
st.caption("Day 8 of 30-Day AI/ML Challenge by Udit Narayan Mohanty")
st.divider()

model, vectorizer, acc = train_model()

# Stats
col1, col2, col3 = st.columns(3)
with col1:
    st.metric("🎯 Model Accuracy", f"{round(acc*100, 2)}%")
with col2:
    st.metric("🤖 Algorithm", "Passive Aggressive")
with col3:
    st.metric("📊 Vectorizer", "TF-IDF Bigrams")

st.divider()

# Tabs
tab1, tab2 = st.tabs(["📰 Check News", "📋 Bulk Check"])

with tab1:
    st.subheader("📰 Check Single News")
    news_text = st.text_area(
        "Paste news headline or article:",
        height=150,
        placeholder="e.g. Scientists discover new treatment for cancer after 10 years of research..."
    )

    if st.button("🔍 Check News", use_container_width=True):
        if news_text.strip() == "":
            st.warning("Please enter some news text!")
        else:
            vec_input = vectorizer.transform([news_text])
            prediction = model.predict(vec_input)[0]
            decision = model.decision_function(vec_input)[0]
            confidence = min(abs(decision) * 20, 99)

            st.divider()

            if prediction == 1:
                st.error(f"## 🚨 FAKE NEWS DETECTED!")
                st.error(f"Confidence: **{round(confidence, 1)}%** likely fake")
            else:
                st.success(f"## ✅ REAL NEWS")
                st.success(f"Confidence: **{round(confidence, 1)}%** likely real")

            # Suspicious keywords
            keywords = analyze_text(news_text)
            if keywords:
                st.warning(f"⚠️ Suspicious keywords found: **{', '.join(keywords)}**")

            # Gauge
            score = decision
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=score,
                title={'text': "Fake ← Score → Real"},
                gauge={
                    'axis': {'range': [-3, 3]},
                    'bar': {'color': "#00F7FF"},
                    'steps': [
                        {'range': [-3, 0], 'color': "#FF4B4B"},
                        {'range': [0, 3], 'color': "#00CC88"},
                    ],
                }
            ))
            fig.update_layout(height=280, template='plotly_dark')
            st.plotly_chart(fig, use_container_width=True)

            # Text stats
            words = news_text.split()
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("📝 Word Count", len(words))
            with col2:
                caps = sum(1 for w in words if w.isupper())
                st.metric("🔠 ALL CAPS Words", caps)
            with col3:
                exclaim = news_text.count('!')
                st.metric("❗ Exclamation Marks", exclaim)

with tab2:
    st.subheader("📋 Check Multiple News at Once")
    bulk_text = st.text_area(
        "Enter one news per line:",
        height=200,
        placeholder="Scientists discover new vaccine\nSHOCKING: Aliens land on earth!\nGovernment announces new budget"
    )

    if st.button("🔍 Check All News", use_container_width=True):
        if bulk_text.strip() == "":
            st.warning("Please enter some news!")
        else:
            lines = [l.strip() for l in bulk_text.split('\n') if l.strip()]
            results = []

            for line in lines:
                vec = vectorizer.transform([line])
                pred = model.predict(vec)[0]
                decision = model.decision_function(vec)[0]
                conf = min(abs(decision) * 20, 99)
                label = "🚨 Fake" if pred == 1 else "✅ Real"
                results.append({
                    'News': line[:70] + '...' if len(line) > 70 else line,
                    'Result': label,
                    'Confidence': f"{round(conf, 1)}%"
                })

            results_df = pd.DataFrame(results)

            real_count = sum(1 for r in results if 'Real' in r['Result'])
            fake_count = sum(1 for r in results if 'Fake' in r['Result'])

            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("📊 Total", len(lines))
            with col2:
                st.metric("✅ Real", real_count)
            with col3:
                st.metric("🚨 Fake", fake_count)

            fig = px.pie(
                values=[real_count, fake_count],
                names=['Real News', 'Fake News'],
                color_discrete_map={'Real News': '#00CC88', 'Fake News': '#FF4B4B'},
                template='plotly_dark',
                hole=0.4
            )
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(results_df, use_container_width=True)

st.divider()
st.caption("Built with Python + Streamlit + Scikit-learn | Udit Narayan Mohanty")