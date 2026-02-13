import cv2
import numpy as np

# --- CONFIGURATION ET STYLE ---
# Couleurs pour l'interface (Format BGR pour OpenCV)
UI_ACCENT_COLOR = (255, 191, 0)  # Un bleu clair moderne pour le viseur
TEXT_COLOR = (255, 255, 255)
BG_PANEL_COLOR = (30, 30, 30)

def get_color_name(h, s, v):
    """
    Fonction utilitaire pour traduire les valeurs HSV en nom de couleur.
    Retourne le nom et la couleur BGR associée pour l'affichage.
    """
    if v < 50:
        return "Noir", (50, 50, 50)
    elif s < 40 and v > 180:
        return "Blanc", (220, 220, 220)
    elif h < 10 or h > 165:
        return "Rouge", (0, 0, 255)
    elif 10 <= h < 22:
        return "Orange", (0, 165, 255)
    elif 22 <= h < 35:
        return "Jaune", (0, 255, 255)
    elif 35 <= h < 85:
        return "Vert", (0, 255, 0)
    elif 85 <= h < 130:
        return "Bleu", (255, 100, 0)
    elif 130 <= h < 165:
        return "Violet", (255, 0, 127)
    else:
        return "Inconnu", (150, 150, 150)

def draw_ui_overlay(img, color_name, color_bgr, hsv_values):
    """
    Partie de la Tâche 4 : Dessine les éléments graphiques du viseur
    et du panneau d'information sur l'image.
    """
    h, w, _ = img.shape
    
    # 1. Dessiner le cadre de ciblage au centre (Viseur)
    cx, cy = w // 2, h // 2
    size = 40
    thickness = 2
    # Dessin des 4 coins du viseur pour un look moderne
    cv2.line(img, (cx-size, cy-size), (cx-size+15, cy-size), UI_ACCENT_COLOR, thickness)
    cv2.line(img, (cx-size, cy-size), (cx-size, cy-size+15), UI_ACCENT_COLOR, thickness)
    cv2.line(img, (cx+size, cy-size), (cx+size-15, cy-size), UI_ACCENT_COLOR, thickness)
    cv2.line(img, (cx+size, cy-size), (cx+size, cy-size+15), UI_ACCENT_COLOR, thickness)
    cv2.line(img, (cx-size, cy+size), (cx-size+15, cy+size), UI_ACCENT_COLOR, thickness)
    cv2.line(img, (cx-size, cy+size), (cx-size, cy+size-15), UI_ACCENT_COLOR, thickness)
    cv2.line(img, (cx+size, cy+size), (cx+size-15, cy+size), UI_ACCENT_COLOR, thickness)
    cv2.line(img, (cx+size, cy+size), (cx+size, cy+size-15), UI_ACCENT_COLOR, thickness)

    # 2. Panneau d'information latéral (Fond noir semi-transparent)
    overlay = img.copy()
    cv2.rectangle(overlay, (20, 20), (280, 160), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, img, 0.4, 0, img)
    
    # 3. Affichage des textes (Titre, Couleur détectée et valeurs HSV)
    cv2.putText(img, "ANALYSE EN DIRECT", (35, 50), cv2.FONT_HERSHEY_DUPLEX, 0.6, UI_ACCENT_COLOR, 1)
    cv2.putText(img, f"COULEUR : {color_name}", (35, 90), cv2.FONT_HERSHEY_DUPLEX, 0.8, color_bgr, 2)
    cv2.putText(img, f"H:{hsv_values[0]} S:{hsv_values[1]} V:{hsv_values[2]}", (35, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

    # 4. Barre de guidage en bas de l'écran
    cv2.rectangle(img, (0, h-40), (w, h), (20, 20, 20), -1)
    cv2.putText(img, "Placez l'objet dans le viseur central | Appuyez sur 'Q' pour quitter", (w//2 - 240, h-15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)

# ==========================================================
# PROGRAMME PRINCIPAL - EXÉCUTION DES TÂCHES
# ==========================================================

# --- TÂCHE 1 : OUVRIR LA CAMÉRA DU PC ---
cap = cv2.VideoCapture(0) # Accès à la webcam par défaut

# Configuration de la résolution pour une meilleure qualité
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

print("Système prêt. Analyse des couleurs en cours...")

while True:
    # Lecture du flux vidéo
    ret, frame = cap.read()
    if not ret:
        break
    
    # Inversion de l'image pour l'effet miroir (plus ergonomique)
    frame = cv2.flip(frame, 1)
    
    # --- TÂCHE 2 : CONVERSION BGR VERS HSV ET CRÉATION DU MASQUE ---
    # Conversion de l'image de la caméra en format HSV
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    height, width, _ = frame.shape
    cx, cy = width // 2, height // 2 # Coordonnées du centre de l'image
    
    # Analyse du pixel situé exactement au centre du viseur
    pixel_center = hsv[cy, cx]
    h_val, s_val, v_val = int(pixel_center[0]), int(pixel_center[1]), int(pixel_center[2])
    
    # Définition des seuils pour isoler cette couleur dans toute l'image
    lower = np.array([max(h_val-10,0), max(s_val-50,0), max(v_val-50,0)])
    upper = np.array([min(h_val+10,179), min(s_val+50,255), min(v_val+50,255)])
    
    # Création du masque (image binaire : blanc = couleur cible, noir = reste)
    mask = cv2.inRange(hsv, lower, upper)
    
    # Amélioration du masque : on retire les petits bruits pour stabiliser la détection
    kernel = np.ones((5,5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    
    # --- TÂCHE 3 : DÉTECTION DE L'OBJET ET ENCADREMENT ---
    # Recherche des formes blanches (objets de la couleur choisie)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Analyse de la couleur pour le style de l'encadrement
    nom_c, couleur_bgr_c = get_color_name(h_val, s_val, v_val)
    
    if contours:
        # On sélectionne la forme la plus grande (l'objet principal)
        cnt = max(contours, key=cv2.contourArea)
        
        # On n'encadre que si l'objet est assez grand (seuil de 800 pixels)
        if cv2.contourArea(cnt) > 800:
            # Calcul des coordonnées de la boîte englobante
            x, y, w, h_rect = cv2.boundingRect(cnt)
            
            # Dessin du rectangle dynamique autour de l'objet
            cv2.rectangle(frame, (x, y), (x+w, y+h_rect), couleur_bgr_c, 3)
            
            # Ajout d'une étiquette avec le nom de la couleur au-dessus du rectangle
            cv2.rectangle(frame, (x, y-30), (x+120, y), couleur_bgr_c, -1)
            cv2.putText(frame, nom_c, (x+5, y-8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

    # --- TÂCHE 4 : CRÉATION DE L'INTERFACE UTILISATEUR ---
    # Appel de la fonction de dessin de l'interface (Viseur + HUD)
    draw_ui_overlay(frame, nom_c, couleur_bgr_c, (h_val, s_val, v_val))
    
    # Affichage de la fenêtre principale
    cv2.imshow("Projet 7 - IA Vision Couleurs", frame)
    
    # Gestion de la sortie du programme (Touche 'q')
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Libération des ressources
cap.release()
cv2.destroyAllWindows()