import cv2
import mediapipe as mp
import numpy as np
import os
import math

# Импорты из нового API Tasks
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# Проверка наличия модели
model_path = 'hand_landmarker.task'
if not os.path.exists(model_path):
    print(f"ОШИБКА: Файл модели '{model_path}' не найден.")
    print("Скачайте его по ссылке:")
    print(
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task")
    print("и переместите в папку с кодом.")
    exit()


# Определение жеста руки: «OPEN» или «FIST»
def detect_gesture(hand_landmarks, w, h):
    # Список пар (основание, кончик) для четырёх пальцев (без большого)
    finger_pairs = [(5, 8), (9, 12), (13, 16), (17, 20)]

    # Вычисление базового расстояния для нормализации: от запястья (0) до основания среднего (9)
    wrist = hand_landmarks[0]
    base_middle = hand_landmarks[9]
    norm_dist = math.hypot((wrist.x - base_middle.x) * w,
                           (wrist.y - base_middle.y) * h)

    if norm_dist < 1e-5:
        return "UNKNOWN"

    open_fingers = 0
    for tip_idx, base_idx in finger_pairs:
        tip = hand_landmarks[tip_idx]
        base = hand_landmarks[base_idx]
        dist = math.hypot((tip.x - base.x) * w, (tip.y - base.y) * h)
        if dist > norm_dist * 0.6:
            open_fingers += 1

    return "OPEN" if open_fingers >= 3 else "FIST"


# Создание модели HandLandmarker
base_options = python.BaseOptions(model_asset_path=model_path)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5
)
detector = vision.HandLandmarker.create_from_options(options)

# Захват видео с веб-камеры
cap = cv2.VideoCapture(0)

# Дополнительная переменная для масштабирования куба
scale = 1.0

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    # Отражение по горизонтали для удобства
    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    result = detector.detect(mp_image)

    hand_center = None
    gesture = "UNKNOWN"

    if result.hand_landmarks:
        hand_landmarks = result.hand_landmarks[0]

        # Запястье (точка 0)
        wrist = hand_landmarks[0]
        cx, cy = int(wrist.x * w), int(wrist.y * h)
        hand_center = (cx, cy)

        # Определение жеста
        gesture = detect_gesture(hand_landmarks, w, h)

        # ДОПОЛНЕННОЕ ДЕЙСТВИЕ: масштабирование куба
        if gesture == "OPEN":
            scale = 1.5  # открытая ладонь → куб больше
        elif gesture == "FIST":
            scale = 0.8  # кулак → куб меньше
        else:
            scale = 1.0

        # Рисование скелета (ключевых точек и связей) поверх изображения
        for idx, landmark in enumerate(hand_landmarks):
            x_px = int(landmark.x * w)
            y_px = int(landmark.y * h)
            cv2.circle(frame, (x_px, y_px), 4, (0, 255, 0), -1)  # зелёные точки

        # Рисование соединений (пальцы)
        connections = [
            (0, 1), (1, 2), (2, 3), (3, 4),  # большой палец
            (0, 5), (5, 6), (6, 7), (7, 8),  # указательный
            (0, 9), (9, 10), (10, 11), (11, 12),  # средний
            (0, 13), (13, 14), (14, 15), (15, 16),  # безымянный
            (0, 17), (17, 18), (18, 19), (19, 20),  # мизинец
            (5, 9), (9, 13), (13, 17)  # соединения между пальцами
        ]
        for a, b in connections:
            if a < len(hand_landmarks) and b < len(hand_landmarks):
                pt1 = (int(hand_landmarks[a].x * w), int(hand_landmarks[a].y * h))
                pt2 = (int(hand_landmarks[b].x * w), int(hand_landmarks[b].y * h))
                cv2.line(frame, pt1, pt2, (255, 0, 0), 2)  # красные линии

    # Рисование куба (привязан к центру ладони)
    if hand_center:
        size = int(60 * scale)  # масштабирование куба
        x, y = hand_center
        offset = 20

        # Цвет куба в зависимости от жеста
        if gesture == "OPEN":
            color = (0, 255, 0)  # зелёный
        elif gesture == "FIST":
            color = (0, 0, 255)  # красный
        else:
            color = (255, 255, 0)  # жёлтый

        # Передняя грань7
        pts_front = np.array([
            [x - size, y - size],
            [x + size, y - size],
            [x + size, y + size],
            [x - size, y + size]
        ], np.int32)

        # Задняя грань
        pts_back = np.array([
            [x - size + offset, y - size + offset],
            [x + size + offset, y - size + offset],
            [x + size + offset, y + size + offset],
            [x - size + offset, y + size + offset]
        ], np.int32)

        cv2.polylines(frame, [pts_front], isClosed=True, color=color, thickness=2)
        cv2.polylines(frame, [pts_back], isClosed=True, color=color, thickness=2)
        for i in range(4):
            cv2.line(frame, tuple(pts_front[i]), tuple(pts_back[i]), color, 2)

    # Отображение текста с жестом
    cv2.putText(frame, f"Gesture: {gesture}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(frame, f"Scale: {scale:.2f}", (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    cv2.imshow('AR Hand Cube with Gesture', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()