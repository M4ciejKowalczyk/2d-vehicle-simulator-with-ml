import time

import pygame

class HumanInput:
    def __init__(self, deadzone=0.1):
        self.deadzone = deadzone
        self.joystick = None

        pygame.joystick.init()
        if pygame.joystick.get_count() > 0:
            self.joystick = pygame.joystick.Joystick(0)
            pygame.joystick.init()
            print(f"Wykryto kontroler: {self.joystick.get_name()}")
        else:
            print("Brak kontrolera. Używam tylko klawiatury.")


    def apply_deadzone(self, value):
        if abs(value) < self.deadzone:
            return 0

        sign = 1 if value > 0 else -1
        linear_steer = (abs(value) - self.deadzone) / (1.0 - self.deadzone)

        # Wartość 0.5 (połowa skrętu) zmieni się na 0.125 (bardzo lekki skręt)
        # Wartość 1.0 pozostanie 1.0 (maksymalny skręt)
        curved_steer = linear_steer ** 2

        # Przywrócenie znaku (lewo/prawo)
        return sign * curved_steer


    # Klawiatura daje tylko wartości 0 / pełny skręt, co przy dużej prędkości od razu wywołuje poślizg.
    # Dla klawiatury (nie dla kontrolera) skręt narasta więc stopniowo, a jego zakres maleje z prędkością.
    KEY_STEER_RATE = 2.5      # o ile [1/s] może narastać sygnał skrętu przy wciśniętym klawiszu
    KEY_RETURN_RATE = 4.0     # szybkość powrotu do zera po puszczeniu klawisza [1/s]
    KEY_SPEED_REF = 15.0      # [m/s]; zakres skrętu z klawiatury = 1 / (1 + (v / KEY_SPEED_REF)^2)

    def get_inputs(self, speed: float | None = None):
        """
        Zwraca (skręt, gaz, hamulec): skręt w [-1, 1], gaz i hamulec w [0, 1].
        Klawiatura: W/strzałka w górę = gaz, S/strzałka w dół = hamulec, A/D lub strzałki = skręt
        (narastający stopniowo, ograniczany przy dużej prędkości - parametr speed [m/s]).
        Kontroler: oś 0 = skręt, oś 3 dodatnia = gaz / ujemna = hamulec, przyciski 0 i 2 = hamulec.
        """
        now = time.perf_counter()
        dt = min(0.1, now - getattr(self, "_last_time", now))
        self._last_time = now

        steering = 0.0
        throttle = 0.0
        brake = 0.0

        if self.joystick:
            steering = self.apply_deadzone(self.joystick.get_axis(0))
            accel = -self.apply_deadzone(self.joystick.get_axis(3))
            throttle = max(0.0, accel)
            brake = max(0.0, -accel)
            if self.joystick.get_button(0) or self.joystick.get_button(2):
                brake = 1.0

        keys = pygame.key.get_pressed()
        if keys[pygame.K_w] or keys[pygame.K_UP]:
            throttle = 1.0
        if keys[pygame.K_s] or keys[pygame.K_DOWN]:
            brake = 1.0

        key_dir = 0.0
        if keys[pygame.K_a] or keys[pygame.K_LEFT]:
            key_dir = -1.0
        elif keys[pygame.K_d] or keys[pygame.K_RIGHT]:
            key_dir = 1.0

        limit = 1.0
        if speed is not None:
            limit = 1.0 / (1.0 + (max(speed, 0.0) / self.KEY_SPEED_REF) ** 2)
        key_steer = getattr(self, "_key_steer", 0.0)
        if key_dir != 0.0:
            key_steer += key_dir * self.KEY_STEER_RATE * dt
        else:
            step = self.KEY_RETURN_RATE * dt
            key_steer = 0.0 if abs(key_steer) <= step else key_steer - step * (1 if key_steer > 0 else -1)
        key_steer = max(-limit, min(limit, key_steer))
        self._key_steer = key_steer

        if key_dir != 0.0 or not self.joystick:
            steering = key_steer

        return steering, throttle, brake
