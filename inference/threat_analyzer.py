from dataclasses import dataclass
from typing import List, Optional


# ==========================================================
# Enemy Information
# ==========================================================

@dataclass
class EnemyInfo:
    enemy_id: int
    confidence: float
    bbox: list

    width: float
    height: float
    area: float

    distance: str

    distance_score: float
    confidence_score: float

    priority_score: float


# ==========================================================
# Threat Analyzer
# ==========================================================

class ThreatAnalyzer:

    def __init__(self):

        # Bounding-box area thresholds
        self.distance_thresholds = {
            "very_near": 30000,
            "near": 15000,
            "medium": 7000
        }

        # Distance score mapping
        self.distance_scores = {
            "Very Near": 100,
            "Near": 80,
            "Medium": 60,
            "Far": 30
        }

    # ======================================================
    # Distance Estimation
    # ======================================================

    def estimate_distance(self, area):

        if area >= self.distance_thresholds["very_near"]:
            return "Very Near"

        elif area >= self.distance_thresholds["near"]:
            return "Near"

        elif area >= self.distance_thresholds["medium"]:
            return "Medium"

        return "Far"

    # ======================================================
    # Distance Score
    # ======================================================

    def get_distance_score(self, distance):

        return self.distance_scores.get(distance, 0)

    # ======================================================
    # Confidence Score
    # ======================================================

    def get_confidence_score(self, confidence):

        return round(confidence * 100, 2)

    # ======================================================
    # Priority Score
    # ======================================================

    def calculate_priority_score(
        self,
        distance_score,
        confidence_score
    ):

        score = (
            distance_score * 0.70
            +
            confidence_score * 0.30
        )

        return round(score, 2)

    # ======================================================
    # Analyze Every Enemy
    # ======================================================

    def analyze_enemies(self, detections):

        enemies = []

        enemy_id = 1

        for det in detections:

            if det.class_name.lower() != "enemy":
                continue

            x1, y1, x2, y2 = det.bbox

            width = x2 - x1
            height = y2 - y1

            area = width * height

            distance = self.estimate_distance(area)

            distance_score = self.get_distance_score(distance)

            confidence_score = self.get_confidence_score(
                det.confidence
            )

            priority_score = self.calculate_priority_score(
                distance_score,
                confidence_score
            )

            enemies.append(

                EnemyInfo(
                    enemy_id=enemy_id,
                    confidence=det.confidence,
                    bbox=det.bbox,

                    width=round(width, 2),
                    height=round(height, 2),
                    area=round(area, 2),

                    distance=distance,

                    distance_score=distance_score,
                    confidence_score=confidence_score,

                    priority_score=priority_score
                )

            )

            enemy_id += 1

        return enemies

    # ======================================================
    # Priority Target
    # ======================================================

    def get_priority_target(
        self,
        enemies: List[EnemyInfo]
    ) -> Optional[EnemyInfo]:

        if not enemies:
            return None

        return max(
            enemies,
            key=lambda enemy: enemy.priority_score
        )

    # ======================================================
    # Enemy Count Score
    # ======================================================

    def get_enemy_count_score(self, count):

        if count >= 4:
            return 100

        elif count == 3:
            return 75

        elif count == 2:
            return 50

        elif count == 1:
            return 25

        return 0

    # ======================================================
    # Teammate Bonus
    # ======================================================

    def get_teammate_bonus(self, teammates):

        if teammates >= 3:
            return 30

        elif teammates == 2:
            return 20

        elif teammates == 1:
            return 10

        return 0

    # ======================================================
    # Threat Score
    # ======================================================

    def calculate_threat_score(
        self,
        summary,
        priority_enemy
    ):

        if priority_enemy is None:
            return 0

        distance_score = priority_enemy.distance_score

        confidence_score = priority_enemy.confidence_score

        enemy_score = self.get_enemy_count_score(
            summary["enemy_count"]
        )

        teammate_bonus = self.get_teammate_bonus(
            summary["teammate_count"]
        )

        threat = (

            distance_score * 0.50

            +

            confidence_score * 0.30

            +

            enemy_score * 0.20

            -

            teammate_bonus

        )

        threat = max(0, min(100, threat))

        return round(threat, 2)

    # ======================================================
    # Threat Level
    # ======================================================

    def get_threat_level(self, score):

        if score <= 25:
            return "LOW"

        elif score <= 50:
            return "MEDIUM"

        elif score <= 75:
            return "HIGH"

        return "CRITICAL"

    # ======================================================
    # Tactical Recommendations
    # ======================================================

    def recommend_actions(self, level):

        actions = {

            "LOW": [

                "Continue Looting",

                "Scan Surroundings"

            ],

            "MEDIUM": [

                "Stay Alert",

                "Prepare Weapon",

                "Look for Cover"

            ],

            "HIGH": [

                "Take Cover",

                "Aim at Priority Target",

                "Avoid Open Areas"

            ],

            "CRITICAL": [

                "Retreat Immediately",

                "Heal if Needed",

                "Wait for Teammates",

                "Avoid Direct Fight"

            ]

        }

        return actions[level]

    # ======================================================
    # Main Analysis
    # ======================================================

    def analyze(self, summary):

        enemies = self.analyze_enemies(
            summary["detections"]
        )

        priority_enemy = self.get_priority_target(
            enemies
        )

        threat_score = self.calculate_threat_score(
            summary,
            priority_enemy
        )

        threat_level = self.get_threat_level(
            threat_score
        )

        report = {

            "enemy_count":
                summary["enemy_count"],

            "teammate_count":
                summary["teammate_count"],

            "enemies":
                enemies,

            "priority_target":
                f"Enemy #{priority_enemy.enemy_id}"
                if priority_enemy else None,

            "priority_enemy":
                priority_enemy,

            "estimated_distance":
                priority_enemy.distance
                if priority_enemy else "No Enemy",

            "priority_score":
                priority_enemy.priority_score
                if priority_enemy else 0,

            "threat_score":
                threat_score,

            "threat_level":
                threat_level,

            "recommended_actions":
                self.recommend_actions(
                    threat_level
                )

        }

        return report