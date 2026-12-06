# Driver Fatigue Detection

## 🚗 Présentation

**Driver Fatigue Detection** est un système de détection de fatigue du conducteur développé en Python à l'aide de techniques de vision par ordinateur et d'intelligence artificielle.

Le projet vise à surveiller en temps réel l'état de vigilance d'un conducteur à partir d'un flux vidéo provenant d'une webcam ou d'une caméra embarquée. Grâce à l'analyse des yeux, du visage et de certains indicateurs comportementaux, le système peut détecter les signes de fatigue et générer des alertes préventives.

> ⚠️ Ce projet est actuellement en phase de démonstration et de développement. Certaines fonctionnalités sont encore en cours d'amélioration.

---

## 🎯 Objectifs

- Réduire les risques d'accidents liés à la somnolence.
- Développer une solution de surveillance intelligente à faible coût.
- Expérimenter les technologies de Computer Vision appliquées à la sécurité routière.
- Servir de projet pédagogique en Intelligence Artificielle et traitement d'images.

---

## ✨ Fonctionnalités actuelles

- Détection du visage en temps réel.
- Analyse visuelle du conducteur.
- Surveillance continue via webcam.
- Interface graphique superposée au flux caméra.
- Affichage des points de repère faciaux.
- Génération de journaux d'exécution (logs).
- Architecture modulaire facilitant les évolutions futures.

---

## 🛠️ Technologies utilisées

### Langage

- Python

### Bibliothèques principales

- OpenCV
- NumPy
- dlib
- SciPy

### Domaines couverts

- Computer Vision
- Facial Landmark Detection
- Traitement vidéo temps réel
- Détection de fatigue
- Intelligence Artificielle appliquée

---

## 📂 Structure du projet

```text {preview="false"}
driver_fatigue_detection/
│
├── core/
├── utils/
├── visualization/
├── tests/
├── fatigue_env/
│
├── main.py
├── requirements.txt
├── LICENSE
│
├── fatigue_detection_*.log
└── README.md
```

### Description des modules

- **core/** : logique principale de détection.
- **utils/** : fonctions utilitaires et outils de support.
- **visualization/** : gestion de l'interface graphique et affichage des informations.
- **tests/** : scripts de test et validation.
- **main.py** : point d'entrée principal du projet.

---

## ⚙️ Installation

### Cloner le projet

```bash {preview="false"}
git clone https://github.com/Charles-Nyembo/driver_fatigue_detection.git
cd driver_fatigue_detection
```

### Installer les dépendances

```bash {preview="false"}
pip install -r requirements.txt
```

---

## ▶️ Lancement

```bash {preview="false"}
python main.py
```

Le programme démarre la caméra et initie les composants de surveillance du conducteur.

---

## 📈 État du projet

Le projet est actuellement présenté comme une démonstration fonctionnelle en cours de finalisation.

Les travaux futurs peuvent inclure :

- Détection de bâillements.
- Analyse de la pose de la tête.
- Détection de distractions.
- Alertes vocales avancées.
- Intégration sur Raspberry Pi.
- Déploiement embarqué.
- Tableau de bord statistique.

---

## 📝 Journalisation

Le système génère automatiquement des fichiers de logs permettant :

- le suivi de l'exécution ;
- l'analyse des événements détectés ;
- le débogage du système ;
- le contrôle des performances.

---

## 🤝 Contribution

Les contributions sont les bienvenues.

1. Fork du dépôt
2. Création d'une branche
3. Développement des modifications
4. Soumission d'une Pull Request

---

## 👨‍💻 Auteur

**Charles Nyembo**

Ingénieur en Intelligence Artificielle, développeur logiciel et entrepreneur technologique.

---

## 🌍 Vision

Mettre l'Intelligence Artificielle au service de la sécurité routière en développant des solutions accessibles, performantes et adaptées aux contextes africains.
