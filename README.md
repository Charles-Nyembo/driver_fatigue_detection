# Driver Fatigue Detection

## 🚗 Présentation

**Driver Fatigue Detection** est un système intelligent de surveillance du conducteur conçu pour détecter les signes de fatigue et de somnolence en temps réel à l'aide de l'Intelligence Artificielle et de la vision par ordinateur.

L'objectif principal du projet est de contribuer à la réduction des accidents de la route causés par l'endormissement ou la baisse de vigilance des conducteurs. Le système analyse en continu les caractéristiques du visage à travers une caméra et génère des alertes lorsque des signes de fatigue sont détectés.

---

## 🎯 Fonctionnalités

- Détection du visage en temps réel
- Suivi des yeux et du clignement
- Analyse du niveau d'ouverture des yeux
- Détection de somnolence et de fatigue
- Alerte sonore en cas de fatigue détectée
- Surveillance continue via webcam
- Affichage des informations en temps réel

---

## 🛠 Technologies utilisées

### Langages
- Python 3.x

### Bibliothèques principales
- OpenCV
- NumPy
- dlib
- SciPy
- imutils
- playsound

### Concepts d'IA et Vision par Ordinateur
- Computer Vision
- Facial Landmark Detection
- Eye Aspect Ratio (EAR)
- Traitement d'images en temps réel
- Détection comportementale

---

## 📂 Structure du projet

```text {preview="false"}
driver_fatigue_detection/
│
├── dataset/
├── models/
├── src/
│   ├── detector.py
│   ├── fatigue_monitor.py
│   ├── utils.py
│   └── alarm.py
│
├── assets/
│   ├── images/
│   └── sounds/
│
├── requirements.txt
├── LICENSE
└── README.md
```

---

## ⚙️ Installation

### 1. Cloner le dépôt

```bash {preview="false"}
git clone https://github.com/Chales-Nyembo/driver_fatigue_detection.git
cd driver_fatigue_detection
```

### 2. Créer un environnement virtuel

```bash {preview="false"}
python -m venv venv
```

### 3. Activer l'environnement

#### Windows

```bash {preview="false"}
venv\Scripts\activate
```

#### Linux / macOS

```bash {preview="false"}
source venv/bin/activate
```

### 4. Installer les dépendances

```bash {preview="false"}
pip install -r requirements.txt
```

---

## ▶️ Exécution

Lancer l'application :

```bash {preview="false"}
python src/fatigue_monitor.py
```

Le programme ouvrira automatiquement la webcam et commencera à analyser l'état du conducteur en temps réel.

---

## 🧠 Principe de fonctionnement

Le système :

1. Capture les images provenant de la webcam.
2. Détecte le visage du conducteur.
3. Localise les points caractéristiques des yeux.
4. Calcule l'**Eye Aspect Ratio (EAR)**.
5. Mesure la durée de fermeture des yeux.
6. Déclenche une alarme lorsqu'un seuil critique est atteint.

---

## 🚨 Cas d'utilisation

- Prévention des accidents routiers
- Véhicules de transport public
- Entreprises de logistique
- Systèmes d'assistance à la conduite
- Recherche académique en IA et Vision par Ordinateur

---

## 📊 Perspectives d'amélioration

- Détection des bâillements
- Analyse de la position de la tête
- Reconnaissance des distractions
- Intégration avec Raspberry Pi
- Application mobile de surveillance
- Tableau de bord analytique

---

## 🤝 Contribution

Les contributions sont les bienvenues.

Pour contribuer :

1. Forker le projet
2. Créer une branche de fonctionnalité
3. Effectuer les modifications
4. Soumettre une Pull Request

---

## 👨‍💻 Auteur

**Charles Nyembo**

AI Engineer, développeur logiciel, passionné d'Intelligence Artificielle et des sciences cognitives.

---

## 🌍 Vision

Créer des solutions intelligentes utilisant l'Intelligence Artificielle pour améliorer la sécurité routière et contribuer au développement technologique en Afrique.
