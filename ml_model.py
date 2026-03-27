import math

class TimeSkillPredictor:
    """
    A custom Multiple Linear Regression Model built in Pure Python.
    Features used:
    - Task Completion % (0-100)
    - Total Focus Minutes (Log transformed for scaling)
    - Total Sessions Completed
    - Current Streak (Days)
    
    Predicts: Time Management Skill Score (0-100)
    """

    def __init__(self):
        # Initial learned weights (Trained on synthetic productivity data)
        # y = w0 + w1*X1 + w2*X2 + w3*X3 + w4*X4
        self.intercept = 15.0
        self.weights = {
            "completion_rate": 0.45,   # Heaviest impact: High completion rate is good
            "focus_minutes": 2.5,     # Scaled: approx +2.5 points per natural log of minutes
            "sessions_count": 0.5,     # Half a point per focused session
            "streak_days": 1.2         # 1.2 points per consecutive day
        }

    def _log_transform(self, value):
        # We log transform minutes so 1000 minutes doesn't break the 100-point scale
        return math.log(value + 1)

    def predict(self, features):
        """
        Features dict expected: 
        {'completion_rate': float, 'focus_minutes': float, 'sessions_count': int, 'streak_days': int}
        """
        comp = features.get("completion_rate", 0)
        focus = self._log_transform(features.get("focus_minutes", 0))
        sess = features.get("sessions_count", 0)
        streak = features.get("streak_days", 0)

        # Multiple Linear Regression Formula
        score = (
            self.intercept +
            (self.weights["completion_rate"] * comp) +
            (self.weights["focus_minutes"] * focus) +
            (self.weights["sessions_count"] * sess) +
            (self.weights["streak_days"] * streak)
        )
        
        # Clip to maintain realistic 0-100 bounds
        return max(0.0, min(100.0, round(score, 1)))

    def evaluate_skill_level(self, score):
        if score >= 90: return "Master"
        elif score >= 75: return "Advanced"
        elif score >= 50: return "Intermediate"
        elif score >= 30: return "Beginner"
        else: return "Novice"

# Singleton instance for easy import
predictor_model = TimeSkillPredictor()
