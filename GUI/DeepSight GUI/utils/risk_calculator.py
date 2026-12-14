def calculate_risk(distance_status, eyelevel_status, blink_status, screen_time_seconds):
    risk_score = 0
    suggestions = []

    # Distance risk
    if distance_status == "Too Close":
        risk_score += 30
        suggestions.append("Move slightly farther from the screen.")
    elif distance_status == "Too Far":
        risk_score += 10
        suggestions.append("Move slightly closer to the screen.")

    # Eye level risk
    if eyelevel_status in ["Too High", "Too Low"]:
        risk_score += 25
        suggestions.append("Adjust your screen height to align with eye level.")

    # Blink risk
    if blink_status == "Low":
        risk_score += 30
        suggestions.append("Blink more often to reduce eye dryness.")
    elif blink_status == "Need Rest":
        risk_score += 40
        suggestions.append("Take a short eye break immediately.")

    # Screen time risk
    if screen_time_seconds >= 20 * 60:
        risk_score += 25
        suggestions.append("20 minutes reached. Follow the 20-20-20 rule.")

    # Cap at 100
    risk_score = min(risk_score, 100)

    if risk_score < 30:
        risk_level = "Low"
    elif risk_score < 60:
        risk_level = "Medium"
    else:
        risk_level = "High"

    if not suggestions:
        suggestions.append("Current posture and screen usage look comfortable.")

    return {
        "risk_score": risk_score,
        "risk_level": risk_level,
        "suggestion": " ".join(suggestions)
    }