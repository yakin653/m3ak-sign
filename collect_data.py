import cv2
import mediapipe as mp
import csv
import os
import time

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)

SIGNES = ["bonjour", "merci", "aide", "oui", "non", "eau", "manger", "maison", "ami", "danger"]
NB_ECHANTILLONS = 30
os.makedirs("data", exist_ok=True)

cap = cv2.VideoCapture(0)

for signe in SIGNES:
    print(f"\n=== Prépare-toi à signer : {signe.upper()} ===")
    print("Tu as 3 secondes...")
    time.sleep(3)

    echantillons = []
    print(f"Enregistrement de {NB_ECHANTILLONS} répétitions...")

    while len(echantillons) < NB_ECHANTILLONS:
        ret, frame = cap.read()
        if not ret:
            break

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(frame_rgb)

        if result.multi_hand_landmarks:
            for hand_landmarks in result.multi_hand_landmarks:
                coords = []
                for lm in hand_landmarks.landmark:
                    coords.extend([lm.x, lm.y, lm.z])
                coords.append(signe)
                echantillons.append(coords)
                print(f"  {len(echantillons)}/{NB_ECHANTILLONS}", end="\r")

        cv2.imshow("Collecte - " + signe, frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    fichier = f"data/{signe}.csv"
    with open(fichier, "w", newline="") as f:
        writer = csv.writer(f)
        cols = [f"{axe}{i}" for i in range(21) for axe in ["x","y","z"]] + ["label"]
        writer.writerow(cols)
        writer.writerows(echantillons)

    print(f"Sauvegarde : {fichier}")

cap.release()
cv2.destroyAllWindows()
print("\nDataset complet !")