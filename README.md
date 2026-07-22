<div align="center">

# 🚁 Smart Drone Framework for Disaster Detection

**An AI-powered drone system for real-time disaster detection, human rescue, and emergency alerting.**

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![YOLOv26](https://img.shields.io/badge/YOLOv26-00FFFF?style=flat-square&logo=yolo&logoColor=black)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=flat-square&logo=opencv&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-000000?style=flat-square&logo=flask&logoColor=white)
![Status](https://img.shields.io/badge/Status-In%20Development-yellow?style=flat-square)

</div>

---

## 📖 Overview

The **Smart Drone Framework for Disaster Detection** is an AI-based drone system built to assist in disaster response scenarios. It combines real-time computer vision, GPS tracking, and a live monitoring dashboard to help rescue teams locate survivors faster and respond to emergencies with better situational awareness.

This project was built to explore how affordable drone hardware combined with modern object detection models can support first responders in high-risk, hard-to-access disaster zones.

## ✨ Key Features

- 🧍 **Human Detection** — Real-time detection of people in disaster-affected areas using YOLOv26.
- 📍 **GPS Tracking** — Live location tracking of the drone and detected survivors for accurate rescue coordination.
- 📊 **Streamlit Dashboard** — A live monitoring interface visualizing drone feed, detections, and location data as they happen.
- 🚨 **Real-Time Emergency Alerts** — Automated alerting when survivors or hazards are detected, reducing response time.
- 🔌 **Modular Backend** — Flask-based backend designed to integrate additional sensors, models, or alert channels.

## 🏗️ Tech Stack

| Layer | Technology |
|---|---|
| Language | Python |
| Object Detection | YOLOv26 |
| Computer Vision | OpenCV |
| Dashboard / Monitoring | Streamlit |
| Backend | Flask |
| Hardware | Drone camera feed + GPS module |

## 🗂️ Project Structure

```
smart-drone-disaster-detection/
├── detection/
│   ├── model.py            # YOLOv26 model loading & inference
│   └── utils.py            # Pre/post-processing helpers
├── gps/
│   └── tracker.py          # GPS data parsing & live location updates
├── dashboard/
│   └── app.py              # Streamlit dashboard entry point
├── server/
│   └── app.py              # Flask backend for video feed & alerts
├── static/                 # Sample images / demo assets
├── requirements.txt
└── README.md
```

> Adjust this structure to match your actual repo layout.

## ⚙️ Installation

```bash
# Clone the repository
git clone https://github.com/MSGnanaPrakash/smart-drone-disaster-detection.git
cd smart-drone-disaster-detection

# Create and activate a virtual environment
python -m venv venv
source venv/bin/activate      # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## ▶️ Usage

**1. Start the Flask backend** (handles drone feed & alert logic):
```bash
python server/app.py
```

**2. Launch the Streamlit dashboard:**
```bash
streamlit run dashboard/app.py
```

**3. Open the dashboard** in your browser (Streamlit will print the local URL, typically `http://localhost:8501`) to view live detections, GPS coordinates, and alerts.

## 🖥️ Dashboard Preview

> Add a screenshot or GIF of your Streamlit dashboard here once available:
```markdown
![Dashboard Preview](static/dashboard-preview.png)
```

## 🔭 Roadmap

- [ ] Integrate thermal imaging for low-visibility detection
- [ ] Add SMS/WhatsApp alert integration for field teams
- [ ] Support multi-drone swarm coordination
- [ ] Deploy detection model on-edge (Jetson Nano / Raspberry Pi) for offline operation

## 🤝 Contributing

Contributions, issues, and feature requests are welcome. Feel free to open a pull request or raise an issue.

## 📄 License

This project is open source. Add your preferred license (e.g. MIT) here.

## 📬 Contact

**Gnanaprakash MS**
📧 msgnana2310564@ssn.edu.in
🔗 [GitHub](https://github.com/MSGnanaPrakash)
