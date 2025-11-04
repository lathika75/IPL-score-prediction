import streamlit as st
import pandas as pd
import joblib

model = joblib.load("ipl_score_model.pkl")

venues = ["M Chinnaswamy Stadium","Eden Gardens","Wankhede Stadium"]
teams = ["Chennai Super Kings","Royal Challengers Bangalore","Mumbai Indians","Kolkata Knight Riders"]

st.title("🏏 IPL Score Predictor")

venue = st.selectbox("Select Venue", venues)
batting = st.selectbox("Batting Team", teams)
bowling = st.selectbox("Bowling Team", teams)
overs_str = st.text_input("Overs (e.g. 5.0)", "5.0")
runs_so_far = st.number_input("Runs so far", min_value=0, value=25)
wickets = st.number_input("Wickets fallen", min_value=0, max_value=10, value=2)

def overs_to_balls(overs_str):
    if '.' in overs_str:
        o, b = overs_str.split('.')
        return int(o) * 6 + int(b)
    return int(overs_str) * 6

balls_so_far = overs_to_balls(overs_str)
balls_left = max(0, 120 - balls_so_far)
rr = (runs_so_far / (balls_so_far/6)) if balls_so_far > 0 else 0

input_df = pd.DataFrame([{
    'venue': venue,
    'batting_team': batting,
    'bowling_team': bowling,
    'runs_so_far': runs_so_far,
    'wickets': wickets,
    'balls_left': balls_left,
    'rr': rr
}])

if st.button("Predict"):
    pred = model.predict(input_df)[0]
    st.metric("Predicted final score", int(round(pred)))
