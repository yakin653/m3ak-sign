import cv2
import mediapipe as mp
import numpy as np
import pickle

with open("model.pkl", "rb") as f:
    model = pickle.load(f)

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)

cap = cv2.VideoCapture(0)
print("Fais un signe devant la caméra ! Appuie Q pour quitter.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(frame_rgb)

    signe_detecte = "Aucun signe"
    confidence = 0.0

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            coords = []
            for lm in hand_landmarks.landmark:
                coords.extend([lm.x, lm.y, lm.z])

            coords = np.array(coords).reshape(1, -1)
            prediction = model.predict(coords)[0]
            proba = model.predict_proba(coords).max()

            signe_detecte = prediction
            confidence = proba * 100

    couleur = (0, 255, 0) if confidence > 70 else (0, 165, 255)
    cv2.putText(frame, f"Signe: {signe_detecte}", (10, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, couleur, 2)
    cv2.putText(frame, f"Confiance: {confidence:.1f}%", (10, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, couleur, 2)

    cv2.imshow("M3AK Sign - Reconnaissance", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()