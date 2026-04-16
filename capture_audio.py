import sounddevice as sd
import numpy as np
import whisper
import threading
import queue
import time

model_whisper = whisper.load_model("base")
audio_queue = queue.Queue()

def ecouter_pc():
    """Capture tout ce que le PC joue (YouTube, vidéos, etc.)"""
    
    # Afficher les périphériques disponibles
    print("Périphériques audio disponibles:")
    print(sd.query_devices())
    
    # Trouver le périphérique de lecture par défaut (ce que le PC joue)
    default_output_device = sd.default.device[1]  # [0] = input, [1] = output
    device_info = sd.query_devices(default_output_device)
    print(f"\nCapture audio depuis : {device_info['name']}")
    print("Lance une vidéo YouTube et parle...")
    
    # Paramètres d'enregistrement
    samplerate = 16000
    duree_capture = 5  # secondes
    
    # Note: sounddevice ne supporte pas nativement loopback sur Windows
    # Nous devons utiliser le périphérique "stéréo mix" ou une alternative
    
    try:
        while True:
            # Capture l'audio du périphérique par défaut
            # Sur Windows, vous devez activer "Stereo Mix" dans les paramètres son
            audio = sd.rec(int(duree_capture * samplerate), 
                          samplerate=samplerate, 
                          channels=1,  # Mono directement
                          device=default_output_device,
                          dtype='float32')
            sd.wait()  # Attend la fin de l'enregistrement
            
            audio_queue.put(audio.flatten())
            
    except Exception as e:
        print(f"Erreur de capture: {e}")
        print("\nSolution: Activez 'Stereo Mix' dans les paramètres son Windows")
        print("1. Panneau de configuration > Son")
        print("2. Onglet 'Enregistrement'")
        print("3. Clic droit > Afficher les périphériques désactivés")
        print("4. Activez 'Stereo Mix' et définissez-le comme périphérique par défaut")

def ecouter_pc_alternative():
    """Alternative: Capture depuis le microphone pour tester"""
    print("Capture depuis le microphone (test)")
    samplerate = 16000
    duree_capture = 5
    
    while True:
        print("\nEnregistrement en cours...")
        audio = sd.rec(int(duree_capture * samplerate), 
                      samplerate=samplerate, 
                      channels=1,
                      dtype='float32')
        sd.wait()
        audio_queue.put(audio.flatten())
        print("Enregistrement terminé, transcription en cours...")

def transcrire():
    """Transcrit l'audio en texte avec Whisper"""
    while True:
        if not audio_queue.empty():
            audio = audio_queue.get()
            
            # Whisper attend du float32 (déjà en float32)
            result = model_whisper.transcribe(
                audio, 
                language="fr",  # Change en "en" si vidéo anglaise
                fp16=False
            )
            
            texte = result["text"].strip()
            if texte:
                print(f"\n📝 Texte détecté : {texte}")
                print("-" * 50)
        
        time.sleep(0.1)

# Solution pour Windows avec loopback (Stereo Mix)
def ecouter_pc_loopback():
    """Capture avec loopback sur Windows (nécessite Stereo Mix activé)"""
    
    # Chercher le périphérique Stereo Mix
    devices = sd.query_devices()
    stereo_mix_device = None
    
    for i, device in enumerate(devices):
        if "stereo mix" in device['name'].lower() or "what u hear" in device['name'].lower():
            stereo_mix_device = i
            print(f"✅ Périphérique trouvé: {device['name']}")
            break
    
    if stereo_mix_device is None:
        print("❌ Stereo Mix non trouvé. Activez-le dans les paramètres son Windows.")
        print("\nActivation de Stereo Mix:")
        print("1. Panneau de configuration → Son")
        print("2. Onglet 'Enregistrement'")
        print("3. Clic droit → Afficher les périphériques désactivés")
        print("4. Clic droit sur 'Stereo Mix' → Activer")
        print("5. Clic droit → Définir comme périphérique par défaut")
        return False
    
    samplerate = 16000
    duree_capture = 5
    
    print(f"\n🎧 Capture audio depuis: {devices[stereo_mix_device]['name']}")
    print("▶️ Lance une vidéo YouTube...")
    
    while True:
        audio = sd.rec(int(duree_capture * samplerate),
                      samplerate=samplerate,
                      channels=1,
                      device=stereo_mix_device,
                      dtype='float32')
        sd.wait()
        audio_queue.put(audio.flatten())
    
    return True

# Choisir la méthode
print("=== Système de Capture Audio PC ===")
print("1. Mode Microphone (test)")
print("2. Mode Loopback (capturer ce que le PC joue)")
choix = input("Votre choix (1 ou 2): ")

if choix == "2":
    print("\nTentative d'activation du mode loopback...")
    if not ecouter_pc_loopback():
        print("\nUtilisation du mode microphone à la place...")
        t1 = threading.Thread(target=ecouter_pc_alternative, daemon=True)
    else:
        t1 = threading.Thread(target=ecouter_pc_loopback, daemon=True)
else:
    t1 = threading.Thread(target=ecouter_pc_alternative, daemon=True)

t2 = threading.Thread(target=transcrire, daemon=True)

t1.start()
t2.start()

print("\n🎙️ Système actif. Ctrl+C pour arrêter.")
print("-" * 50)

try:
    while True:
        time.sleep(1)
except KeyboardInterrupt:
    print("\n⏹️ Arrêt du système.")