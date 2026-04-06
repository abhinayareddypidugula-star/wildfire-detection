import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import math
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, roc_auc_score
st.set_page_config(page_title="Wildfire Risk Predictor", page_icon="🔥", layout="wide")
if "fire_history" not in st.session_state:
    st.session_state.fire_history = []
st.title("🔥 Wildfire Spread Risk Predictor")
st.markdown("Predict wildfire risk as **Low / Moderate / High** from environmental features.")
# ─── DATASET ───
data = {
    "ZoneID":           [f"Z{str(i).zfill(3)}" for i in range(1, 51)],
    "Region":           (["Forest","Grassland","Shrubland","Mixed","Woodland"] * 10),
    "Month":            (["Jan","Mar","May","Jul","Sep","Nov","Jan","Mar","May","Jul"] * 5),
    "Temperature_C":    [22,28,38,42,None,30,18,35,45,None,
                          24,30,40,44,None,32,20,37,47,25,
                          22,28,38,42,None,30,18,35,45,None,
                          24,30,40,44,None,32,20,37,47,25,
                          22,28,38,42,None,30,18,35,45,None],
    "WindSpeed_kmh":    [10,20,35,45,None,15,8,40,50,None,
                          12,22,37,47,None,17,10,42,52,20,
                          10,20,35,45,None,15,8,40,50,None,
                          12,22,37,47,None,17,10,42,52,20,
                          10,20,35,45,None,15,8,40,50,None],
    "Humidity_pct":     [60,45,25,15,None,55,70,20,10,None,
                          58,43,23,13,None,53,68,18,8,50,
                          60,45,25,15,None,55,70,20,10,None,
                          58,43,23,13,None,53,68,18,8,50,
                          60,45,25,15,None,55,70,20,10,None],
    "VegetationIndex":  [0.6,0.7,0.8,0.9,None,0.5,0.4,0.85,0.95,None,
                          0.61,0.71,0.81,0.91,None,0.51,0.41,0.86,0.96,0.55,
                          0.6,0.7,0.8,0.9,None,0.5,0.4,0.85,0.95,None,
                          0.61,0.71,0.81,0.91,None,0.51,0.41,0.86,0.96,0.55,
                          0.6,0.7,0.8,0.9,None,0.5,0.4,0.85,0.95,None],
    "DroughtIndex":     [1,3,6,8,None,2,1,7,9,None,
                          1,3,6,8,None,2,1,7,9,2,
                          1,3,6,8,None,2,1,7,9,None,
                          1,3,6,8,None,2,1,7,9,2,
                          1,3,6,8,None,2,1,7,9,None],
    "UrbanDistanceKm":  [25,15,5,2,None,30,40,3,1,None,
                          26,16,6,3,None,31,41,4,2,20,
                          25,15,5,2,None,30,40,3,1,None,
                          26,16,6,3,None,31,41,4,2,20,
                          25,15,5,2,None,30,40,3,1,None],
    "PrevFireIncidents": [0,1,3,5,2,0,0,4,6,1,
                           0,1,3,5,2,0,0,4,6,1,
                           0,1,3,5,2,0,0,4,6,1,
                           0,1,3,5,2,0,0,4,6,1,
                           0,1,3,5,2,0,0,4,6,1],
    "Elevation_m":      [200,500,800,100,None,350,1000,150,50,None,
                          210,510,810,110,None,360,1010,160,60,400,
                          200,500,800,100,None,350,1000,150,50,None,
                          210,510,810,110,None,360,1010,160,60,400,
                          200,500,800,100,None,350,1000,150,50,None],
    "FireRisk":         [0,1,1,2,1,0,0,2,2,1,
                          0,1,1,2,1,0,0,2,2,0,
                          0,1,1,2,1,0,0,2,2,1,
                          0,1,1,2,1,0,0,2,2,0,
                          0,1,1,2,1,0,0,2,2,1]
}
df_raw = pd.DataFrame(data)
st.subheader("📋 Wildfire Zone Dataset")
st.dataframe(df_raw)
col1, col2, col3 = st.columns(3)
col1.metric("Total Zones",      len(df_raw))
col2.metric("High Risk Zones",  (df_raw["FireRisk"]==2).sum())
col3.metric("Low Risk Zones",   (df_raw["FireRisk"]==0).sum())
# ─── PREPROCESSING ───
st.subheader("🔧 Data Preprocessing")
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "1️⃣ Null Check","2️⃣ Fill Nulls","3️⃣ Dedup & Drop",
    "4️⃣ Encoding","5️⃣ Drought Validation","6️⃣ Final Data"
])
with tab1:
    null_info = df_raw.isnull().sum().reset_index()
    null_info.columns = ["Column","Nulls"]
    null_info["% Missing"] = (null_info["Nulls"] / len(df_raw) * 100).round(1)
    st.dataframe(null_info)
    fig_null, ax_null = plt.subplots()
    cols_nn = null_info[null_info["Nulls"] > 0]
    ax_null.bar(cols_nn["Column"], cols_nn["% Missing"], color="#e74c3c")
    ax_null.set_title("Missing Values per Column")
    ax_null.set_xticklabels(cols_nn["Column"], rotation=30, ha="right")
    st.pyplot(fig_null)
with tab2:
    df = df_raw.copy()
    for col in ["Temperature_C","WindSpeed_kmh","Humidity_pct","VegetationIndex",
                "DroughtIndex","UrbanDistanceKm","Elevation_m"]:
        df[col] = df[col].fillna(df[col].median())
    st.success("✅ Nulls filled with median!")
    st.dataframe(df.isnull().sum().rename("Remaining"))
with tab3:
    df = df.drop_duplicates().drop(["ZoneID"], axis=1)
    st.success(f"Shape: **{df.shape}**")
with tab4:
    region_map = {"Forest":0,"Grassland":1,"Shrubland":2,"Mixed":3,"Woodland":4}
    month_map  = {"Jan":1,"Mar":3,"May":5,"Jul":7,"Sep":9,"Nov":11}
    df["Region"] = df["Region"].map(region_map)
    df["Month"]  = df["Month"].map(month_map)
    st.write("Region & Month label encoded")
    st.dataframe(df.head(8))
with tab5:
    valid_drought = ((df["DroughtIndex"] >= 0) & (df["DroughtIndex"] <= 10)).all()
    valid_vi      = ((df["VegetationIndex"] >= 0) & (df["VegetationIndex"] <= 1)).all()
    st.write(f"{'✅' if valid_drought else '❌'} Drought Index in range (0–10)")
    st.write(f"{'✅' if valid_vi else '❌'} Vegetation Index in range (0–1)")
    fig_d, ax_d = plt.subplots()
    ax_d.hist(df["DroughtIndex"], bins=8, color="#e67e22", edgecolor="white")
    ax_d.axvline(x=4, color="orange", linestyle="--", label="Moderate drought (4)")
    ax_d.axvline(x=7, color="red",    linestyle="--", label="Severe drought (7)")
    ax_d.legend()
    ax_d.set_title("Drought Index Distribution")
    st.pyplot(fig_d)
with tab6:
    st.dataframe(df)
    st.info(f"Final shape: **{df.shape}**")
# ─── FEATURE ENGINEERING ───
st.subheader("⚙️ Feature Engineering")
df["FireWeatherIndex"] = (df["Temperature_C"] * df["WindSpeed_kmh"]) / (df["Humidity_pct"] + 1)
df["FuelLoad"]         = df["VegetationIndex"] * df["DroughtIndex"]
df["ProximityRisk"]    = 1 / (df["UrbanDistanceKm"] + 0.1)
df["SpreadPotential"]  = df["WindSpeed_kmh"] * df["VegetationIndex"] * df["DroughtIndex"]
col1, col2, col3, col4 = st.columns(4)
col1.metric("Avg Temperature",   f"{df['Temperature_C'].mean():.1f} °C")
col2.metric("Avg Fire Weather Index", f"{df['FireWeatherIndex'].mean():.1f}")
col3.metric("Avg Fuel Load",     f"{df['FuelLoad'].mean():.2f}")
col4.metric("Extreme FWI (>30)", f"{(df['FireWeatherIndex'] > 30).sum()} zones")
# ─── VISUALIZATION ───
st.subheader("📊 Visualizations")
col1, col2 = st.columns(2)
with col1:
    fig1, ax1 = plt.subplots()
    for val, color, label in [(0,"#2ecc71","Low Risk"),(1,"#f39c12","Moderate Risk"),(2,"#e74c3c","High Risk")]:
        s = df[df["FireRisk"] == val]
        ax1.scatter(s["Temperature_C"], s["WindSpeed_kmh"], color=color, label=label, alpha=0.8)
    ax1.set_xlabel("Temperature (°C)")
    ax1.set_ylabel("Wind Speed (km/h)")
    ax1.set_title("Temperature vs Wind — Fire Risk")
    ax1.legend()
    st.pyplot(fig1)
with col2:
    fig2, ax2 = plt.subplots()
    for val, color, label in [(0,"#2ecc71","Low Risk"),(1,"#f39c12","Moderate Risk"),(2,"#e74c3c","High Risk")]:
        s = df[df["FireRisk"] == val]
        ax2.scatter(s["Humidity_pct"], s["VegetationIndex"], color=color, label=label, alpha=0.8)
    ax2.set_xlabel("Humidity (%)")
    ax2.set_ylabel("Vegetation Index")
    ax2.set_title("Humidity vs Vegetation — Fire Risk")
    ax2.legend()
    st.pyplot(fig2)
col1, col2 = st.columns(2)
with col1:
    region_risk = df.groupby("Region")["FireRisk"].mean()
    fig3, ax3 = plt.subplots()
    ax3.bar(["Forest","Grassland","Shrubland","Mixed","Woodland"], region_risk.values,
            color=["#27ae60","#f39c12","#e74c3c","#9b59b6","#2ecc71"])
    ax3.set_title("Average Fire Risk by Region Type")
    ax3.set_ylabel("Risk Score (0-2)")
    st.pyplot(fig3)
with col2:
    risk_counts = df["FireRisk"].value_counts().sort_index()
    fig4, ax4 = plt.subplots()
    ax4.pie(risk_counts.values, labels=["Low","Moderate","High"],
            colors=["#2ecc71","#f39c12","#e74c3c"], autopct="%1.1f%%")
    ax4.set_title("Fire Risk Level Distribution")
    st.pyplot(fig4)
# Heatmap-style: Temperature vs Humidity
st.subheader("🗺️ Fire Weather Heatmap (Temperature × Wind)")
fig_hm, ax_hm = plt.subplots()
sc = ax_hm.scatter(df["Temperature_C"], df["WindSpeed_kmh"],
                    c=df["FireWeatherIndex"], cmap="YlOrRd", s=100, alpha=0.9)
plt.colorbar(sc, ax=ax_hm, label="Fire Weather Index")
ax_hm.set_xlabel("Temperature (°C)")
ax_hm.set_ylabel("Wind Speed (km/h)")
ax_hm.set_title("Fire Weather Index Heatmap")
st.pyplot(fig_hm)
st.subheader("🔗 Correlation Matrix")
st.dataframe(df.corr(numeric_only=True))
# ─── OUTLIER ───
st.subheader("📦 Outlier Detection")
fig5, ax5 = plt.subplots()
ax5.boxplot([df["Temperature_C"], df["WindSpeed_kmh"], df["DroughtIndex"]*5],
            labels=["Temp (°C)", "Wind (km/h)", "Drought×5"])
ax5.set_title("Outlier Check")
st.pyplot(fig5)
# ─── MODEL ───
st.subheader("🤖 Gaussian Naive Bayes Classifier")
X = df.drop("FireRisk", axis=1)
y = df["FireRisk"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = GaussianNB()
model.fit(X_train, y_train)
st.success("✅ Naive Bayes Model Trained!")
# ─── EVALUATION ───
st.subheader("📈 Evaluation")
y_pred = model.predict(X_test)
acc    = accuracy_score(y_test, y_pred)
cm     = confusion_matrix(y_test, y_pred)
col1, col2 = st.columns(2)
col1.metric("Accuracy",    f"{acc*100:.1f}%")
col2.metric("Test Samples", len(y_test))
fig6, ax6 = plt.subplots()
ax6.imshow(cm, cmap="YlOrRd")
labels = ["Low","Moderate","High"]
ax6.set_xticks([0,1,2]); ax6.set_yticks([0,1,2])
ax6.set_xticklabels(labels); ax6.set_yticklabels(labels)
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        ax6.text(j, i, cm[i,j], ha="center", va="center", fontsize=14)
ax6.set_title("Confusion Matrix")
ax6.set_xlabel("Predicted"); ax6.set_ylabel("Actual")
st.pyplot(fig6)
st.text(classification_report(y_test, y_pred, target_names=["Low","Moderate","High"]))
# ─── PREDICTION ───
st.subheader("🎯 Predict Wildfire Risk")
col1, col2, col3 = st.columns(3)
with col1:
    region   = st.selectbox("Region Type", ["Forest(0)","Grassland(1)","Shrubland(2)","Mixed(3)","Woodland(4)"])
    month    = st.slider("Month", 1, 12, 7)
    temp     = st.slider("Temperature (°C)", 10, 55, 35)
with col2:
    wind     = st.slider("Wind Speed (km/h)", 0, 80, 30)
    humidity = st.slider("Humidity (%)", 5, 100, 25)
    veg_idx  = st.slider("Vegetation Index (0-1)", 0.0, 1.0, 0.7)
with col3:
    drought  = st.slider("Drought Index (0-10)", 0, 10, 6)
    urban_dist = st.slider("Urban Distance (km)", 0.5, 100.0, 10.0)
    prev_fires = st.slider("Previous Fire Incidents (this zone)", 0, 10, 2)
    elevation  = st.slider("Elevation (m)", 0, 2000, 300)
if st.button("🔥 Predict Fire Risk"):
    r_val   = int(region.split("(")[1].replace(")",""))
    fwi     = (temp * wind) / (humidity + 1)
    fuel    = veg_idx * drought
    prox    = 1 / (urban_dist + 0.1)
    spread  = wind * veg_idx * drought
    input_df = pd.DataFrame([[r_val, month, temp, wind, humidity, veg_idx,
                               drought, urban_dist, prev_fires, elevation,
                               fwi, fuel, prox, spread]],
                            columns=X.columns)
    pred = model.predict(input_df)[0]
    prob = model.predict_proba(input_df)[0]
    risk_labels = ["🟢 LOW RISK", "🟡 MODERATE RISK", "🔴 HIGH RISK"]
    risk_colors = [st.success, st.warning, st.error]
    risk_colors[pred](f"**Wildfire Risk: {risk_labels[pred]}** — Confidence: {prob[pred]*100:.1f}%")
    st.info(f"📊 Fire Weather Index: **{fwi:.1f}** | Fuel Load: **{fuel:.2f}** | Spread Potential: **{spread:.1f}**")
    if pred == 2:
        st.warning("🚨 IMMEDIATE ACTION: Alert fire departments, evacuate nearby areas, deploy aerial monitoring.")
    elif pred == 1:
        st.warning("⚠️ PRECAUTIONARY: Increase patrol frequency, restrict open burning, alert local stations.")
    # Risk probability bar chart
    fig_prob, ax_prob = plt.subplots()
    ax_prob.bar(["Low","Moderate","High"], prob * 100, color=["#2ecc71","#f39c12","#e74c3c"])
    ax_prob.set_ylabel("Probability (%)")
    ax_prob.set_title("Risk Level Probabilities")
    ax_prob.set_ylim(0, 100)
    for i, v in enumerate(prob * 100):
        ax_prob.text(i, v + 1, f"{v:.1f}%", ha="center", fontsize=12)
    st.pyplot(fig_prob)
    st.session_state.fire_history.append({
        "Region": region.split("(")[0], "Month": month, "Temp": f"{temp}°C",
        "Wind": f"{wind} km/h", "Humidity": f"{humidity}%", "Drought Index": drought,
        "FWI": f"{fwi:.1f}", "Result": risk_labels[pred], "Confidence": f"{prob[pred]*100:.1f}%"
    })
if st.session_state.fire_history:
    st.subheader("🕓 Prediction History")
    st.dataframe(pd.DataFrame(st.session_state.fire_history))