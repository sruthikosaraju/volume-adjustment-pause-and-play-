#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import cv2
import math
import numpy as np
import mediapipe as mp
from typing import Tuple, List, Optional

# ---------- AUDIO ----------
from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume
from comtypes import CLSCTX_ALL
from ctypes import POINTER, cast

# ---------- BRIGHTNESS ----------
import screen_brightness_control as sbc

# ---------- PAUSE ----------
from pynput.keyboard import Controller as KeyboardController, Key


# ---------- HELPERS ----------
def _landmarks_to_np(landmarks, w: int, h: int) -> np.ndarray:
    return np.array([(int(l.x * w), int(l.y * h)) for l in landmarks], dtype=np.int32)


def is_fist(lm):
    tips = [8, 12, 16, 20]
    mcps = [5, 9, 13, 17]
    return all(lm[t][1] > lm[m][1] for t, m in zip(tips, mcps))


def is_open_hand(lm):
    tips = [8, 12, 16, 20]
    mcps = [5, 9, 13, 17]
    return all(lm[t][1] < lm[m][1] for t, m in zip(tips, mcps))


def is_index_extended(lm):
    return lm[8][1] < lm[5][1]


# ---------- CONTROLLERS ----------
class VolumeController:
    def __init__(self):
        self.name = "VOLUME"
        self.color = (0, 255, 100)

        try:
            devices = AudioUtilities.GetSpeakers()
            interface = devices.Activate(
                IAudioEndpointVolume._iid_, CLSCTX_ALL, None
            )
            self._vol = cast(interface, POINTER(IAudioEndpointVolume))
            self._vol.SetMute(False, None)
        except:
            print("⚠️ Volume control not supported")
            self._vol = None

    def get(self):
        if self._vol:
            return self._vol.GetMasterVolumeLevelScalar() * 100
        return 0

    def set(self, val):
        if self._vol:
            val = max(0, min(100, val))
            self._vol.SetMasterVolumeLevelScalar(val / 100, None)


class BrightnessController:
    def __init__(self):
        self.name = "BRIGHTNESS"
        self.color = (255, 200, 0)

    def get(self):
        return sbc.get_brightness()[0]

    def set(self, val):
        sbc.set_brightness(int(val))


class PauseController:
    def __init__(self):
        self.keyboard = KeyboardController()
        self.is_paused = False

    def pause(self):
        if not self.is_paused:
            self.keyboard.press(Key.media_play_pause)
            self.keyboard.release(Key.media_play_pause)
            self.is_paused = True

    def unpause(self):
        if self.is_paused:
            self.keyboard.press(Key.media_play_pause)
            self.keyboard.release(Key.media_play_pause)
            self.is_paused = False


# ---------- HAND TRACKER ----------
class HandTracker:
    def __init__(self):
        self.hands = mp.solutions.hands.Hands(max_num_hands=1)
        self.draw = mp.solutions.drawing_utils

    def process(self, rgb):
        res = self.hands.process(rgb)
        if not res.multi_hand_landmarks:
            return None
        return res.multi_hand_landmarks[0]

    def draw_hand(self, frame, hand):
        self.draw.draw_landmarks(frame, hand, mp.solutions.hands.HAND_CONNECTIONS)


# ---------- MAIN ----------
class MasterController:
    def __init__(self):
        self.volume = VolumeController()
        self.brightness = BrightnessController()
        self.pause_ctrl = PauseController()

        self.items = [self.volume, self.brightness]
        self.active_idx = 0

        self.cap = cv2.VideoCapture(0)
        self.tracker = HandTracker()

        self._smooth_val = 50

        self._cnt_fist = 0
        self._cnt_open = 0

        self.font = cv2.FONT_HERSHEY_SIMPLEX

    @property
    def active(self):
        return self.items[self.active_idx]

    def run(self):
        while True:
            ret, frame = self.cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            hand = self.tracker.process(rgb)

            if hand:
                self.tracker.draw_hand(frame, hand)
                lm = _landmarks_to_np(hand.landmark, w, h)

                if is_fist(lm):
                    self._cnt_fist += 1
                    if self._cnt_fist == 10:
                        self.pause_ctrl.pause()

                elif is_open_hand(lm):
                    self._cnt_open += 1
                    if self._cnt_open == 10:
                        self.pause_ctrl.unpause()

                else:
                    self._cnt_fist = 0
                    self._cnt_open = 0

                    if self.active_idx == 0:  # volume
                        thumb = lm[4]
                        index = lm[8]

                        if is_index_extended(lm):
                            dist = math.hypot(
                                thumb[0] - index[0],
                                thumb[1] - index[1]
                            )

                            val = np.interp(dist, [20, 150], [0, 100])
                            cv2.line(frame, tuple(thumb), tuple(index), (0, 255, 0), 3)
                        else:
                            val = self._smooth_val

                    else:  # brightness
                        y = lm[9][1]
                        val = np.interp(y, [h * 0.75, h * 0.25], [0, 100])

                    # 🔥 smoothing
                    self._smooth_val = 0.6 * self._smooth_val + 0.4 * val

                    # 🔥 FIX: ALWAYS SET VALUE (NO DEAD ZONE)
                    self.active.set(self._smooth_val)

            # ---------- UI ----------
            cv2.putText(frame, f"MODE: {self.active.name}", (40, 50),
                        self.font, 1, self.active.color, 2)

            cv2.putText(frame, f"{int(self.active.get())}%", (40, 100),
                        self.font, 2, (255, 255, 255), 3)

            cv2.imshow("Hand Controller", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('1'):
                self.active_idx = 0
            elif key == ord('2'):
                self.active_idx = 1

        self.cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    MasterController().run()