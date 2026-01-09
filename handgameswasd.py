
import cv2
import mediapipe as mp
import pyautogui
import time

# Initialize Mediapipe modules
mp_drawing = mp.solutions.drawing_utils
mp_hands = mp.solutions.hands


class IndexFingerSwipeTracker:
    def __init__(self):
        self.hands = mp_hands.Hands(min_detection_confidence=0.7, max_num_hands=1)
        self.last_pos = None  # (x, y)
        self.swipe_threshold_x = 0.05  # horizontal swipe sensitivity
        self.swipe_threshold_y = 0.05  # vertical swipe sensitivity
        self.cooldown = 0.5  # seconds between gestures
        self.last_trigger = time.time()

    def detect_gesture(self, frame):
        """Detects swipe gesture based on index finger movement."""
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(frame_rgb)
        gesture = None
        hand_landmarks = None

        if results.multi_hand_landmarks:
            hand_landmarks = results.multi_hand_landmarks[0]
            index_tip = hand_landmarks.landmark[8]  # Index fingertip
            current_pos = (index_tip.x, index_tip.y)

            if self.last_pos:
                dx = current_pos[0] - self.last_pos[0]
                dy = current_pos[1] - self.last_pos[1]

                # Inverted horizontal swipe (optional)
                if abs(dx) > self.swipe_threshold_x and abs(dx) > abs(dy):
                    gesture = "left" if dx > 0 else "right"  # Inverted logic

                elif abs(dy) > self.swipe_threshold_y and abs(dy) > abs(dx):
                    gesture = "down" if dy > 0 else "up"

            self.last_pos = current_pos
        else:
            self.last_pos = None  # reset if no hand detected

        return gesture, hand_landmarks


def trigger_key(gesture, tracker):
    """Triggers corresponding key press with cooldown."""
    now = time.time()
    if gesture and (now - tracker.last_trigger > tracker.cooldown):

        # Send BOTH Arrow key and WASD key equivalents
        if gesture == "left":
            pyautogui.press("left")
            pyautogui.press("a")
        elif gesture == "right":
            pyautogui.press("right")
            pyautogui.press("d")
        elif gesture == "up":
            pyautogui.press("up")
            pyautogui.press("w")
        elif gesture == "down":
            pyautogui.press("down")
            pyautogui.press("s")

        tracker.last_trigger = now


def main():
    cap = cv2.VideoCapture(0)
    tracker = IndexFingerSwipeTracker()

    print("\n🎮 Gesture Control Active!")
    print("Swipe your index finger to control games:")
    print("  👉 Right Swipe  = LEFT / A")
    print("  👈 Left Swipe   = RIGHT / D")
    print("  👆 Up Swipe     = UP / W")
    print("  👇 Down Swipe   = DOWN / S")
    print("Press ESC to exit.\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gesture, landmarks = tracker.detect_gesture(frame)

        # Draw landmarks
        if landmarks:
            mp_drawing.draw_landmarks(
                frame, landmarks, mp_hands.HAND_CONNECTIONS,
                mp_drawing.DrawingSpec(color=(0, 0, 255), thickness=2, circle_radius=4),
                mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2)
            )

        # Display gesture on frame
        if gesture:
            cv2.putText(frame, f"Gesture: {gesture.upper()}", (10, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
            trigger_key(gesture, tracker)

        cv2.imshow("Hand Gesture Game Controller (WASD + Arrows)", frame)
        if cv2.waitKey(1) & 0xFF == 27:  # ESC key to quit
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
