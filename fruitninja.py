import cv2
import mediapipe as mp
import pyautogui
import time

# Screen size
SCREEN_W, SCREEN_H = pyautogui.size()

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

class FruitNinjaHandController:
    def __init__(self):
        self.hands = mp_hands.Hands(
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7,
            max_num_hands=1
        )
        self.prev_x, self.prev_y = None, None
        self.mouse_down = False
        self.smoothening = 5  # lower = faster

    def process(self, frame):
        h, w, _ = frame.shape
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb)

        if results.multi_hand_landmarks:
            hand_landmarks = results.multi_hand_landmarks[0]
            index_tip = hand_landmarks.landmark[8]

            # Convert camera coords → screen coords
            x = int(index_tip.x * SCREEN_W)
            y = int(index_tip.y * SCREEN_H)

            # Smooth movement
            if self.prev_x is None:
                self.prev_x, self.prev_y = x, y

            cur_x = self.prev_x + (x - self.prev_x) // self.smoothening
            cur_y = self.prev_y + (y - self.prev_y) // self.smoothening

            pyautogui.moveTo(cur_x, cur_y)

            # Hold mouse button for slicing
            if not self.mouse_down:
                pyautogui.mouseDown()
                self.mouse_down = True

            self.prev_x, self.prev_y = cur_x, cur_y

            return hand_landmarks

        else:
            # Release mouse when hand disappears
            if self.mouse_down:
                pyautogui.mouseUp()
                self.mouse_down = False

            self.prev_x, self.prev_y = None, None
            return None


def main():
    cap = cv2.VideoCapture(0)
    controller = FruitNinjaHandController()

    cv2.namedWindow("Fruit Ninja Hand Control", cv2.WINDOW_NORMAL)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)  # mirror view
        landmarks = controller.process(frame)

        if landmarks:
            mp_drawing.draw_landmarks(
                frame,
                landmarks,
                mp_hands.HAND_CONNECTIONS,
                mp_drawing.DrawingSpec(color=(0, 0, 255), thickness=2),
                mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2)
            )
            cv2.putText(frame, "SLICING 🍉", (10, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        else:
            cv2.putText(frame, "SHOW HAND", (10, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        cv2.imshow("Fruit Ninja Hand Control", frame)

        if cv2.waitKey(1) & 0xFF == 27:  # ESC
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
