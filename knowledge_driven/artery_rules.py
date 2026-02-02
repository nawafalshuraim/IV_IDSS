
class RuleBasedVeinClassifier:
    """
    Knowledge-based decision engine for IV site safety.
    Expert knowledge derived from:
    - Infusion Nurses Society (INS) Standards of Practice
    - Gray's Anatomy (vascular anatomy)
    """

    def __init__(self):
        # Thresholds derived from clinical + anatomical knowledge
        self.STRAIGHTNESS_THRESHOLD = 0.95
        self.CENTRAL_X_MIN = 0.35
        self.CENTRAL_X_MAX = 0.55
        self.PROXIMAL_Y_THRESHOLD = 0.70

    def artery_risk_score(self, vein_features):
        """
        Computes artery risk score based on expert rules.
        Input: dictionary of vein features
        Output: integer risk score
        """
        
        

        risk = 0

        # Rule 1: High straightness (artery-like morphology)
        # Gray’s Anatomy: arteries are straighter and less tortuous
        if vein_features["straightness"] > self.STRAIGHTNESS_THRESHOLD:
            risk += 1

        # Rule 2: Central wrist region (radial artery zone)
        # INS Standards: avoid central wrist axis
        if self.CENTRAL_X_MIN < vein_features["x_pos"] < self.CENTRAL_X_MAX:
            risk += 1

        # Rule 3: Proximal wrist area
        # INS Standards: higher arterial risk proximally
        if vein_features["y_pos"] > self.PROXIMAL_Y_THRESHOLD:
            risk += 1

        return risk

    def classify(self, vein_features):
        """
        Converts risk score into clinical decision.
        """

        risk = self.artery_risk_score(vein_features)

        if risk >= 3:
            return "AVOID"
        elif risk >= 2:
            return "CAUTION"
        else:
            return "SAFE"
