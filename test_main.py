import cv2
import mediapipe as mp

# Correction : La nouvelle façon d'importer MediaPipe
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

# Initialisation
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

cap = cv2.VideoCapture(0)

print("✅ M3AK Sign - Test de détection des mains")
print("Appuie sur Q pour quitter")
print("Bouge tes mains devant la caméra...")

while True:
    ret, frame = cap.read()
    if not ret:
        print("❌ Erreur: Impossible de lire la caméra")
        break

    # Convertir en RGB pour MediaPipe
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(frame_rgb)

    # Dessiner les landmarks si des mains sont détectées
    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            # Dessiner les points et connexions
            mp_draw.draw_landmarks(
                frame, 
                hand_landmarks, 
                mp_hands.HAND_CONNECTIONS,
                mp_draw.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
                mp_draw.DrawingSpec(color=(255, 0, 0), thickness=2)
            )
            
            # Afficher les coordonnées d'un point clé (le poignet)
            wrist = hand_landmarks.landmark[0]
            h, w, c = frame.shape
            cx, cy = int(wrist.x * w), int(wrist.y * h)
            cv2.circle(frame, (cx, cy), 10, (255, 0, 255), cv2.FILLED)
            
            # Compter le nombre de doigts levés (basique)
            finger_tips = [4, 8, 12, 16, 20]  # Index des bouts de doigts
            finger_raised = 0
            for tip in finger_tips:
                if hand_landmarks.landmark[tip].y < hand_landmarks.landmark[tip - 2].y:
                    finger_raised += 1
            
            # Afficher les infos
            cv2.putText(frame, f"Doigts: {finger_raised}", (10, 50),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    # Afficher le statut
    cv2.putText(frame, "M3AK Sign - Detection Mains", (10, 30),
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    cv2.imshow("M3AK Sign - Detection Mains", frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("👋 Programme terminé")