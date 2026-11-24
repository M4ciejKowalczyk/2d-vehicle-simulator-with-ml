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


    def get_inputs(self):
        """
        Zwraca (skręt, gaz, hamulec): skręt w [-1, 1], gaz i hamulec w [0, 1].
        Klawiatura: W/strzałka w górę = gaz, S/strzałka w dół = hamulec, A/D lub strzałki = skręt.
        Kontroler: oś 0 = skręt, oś 3 dodatnia = gaz / ujemna = hamulec, przyciski 0 i 2 = hamulec.
        """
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

        if keys[pygame.K_a] or keys[pygame.K_LEFT]:
            steering = -1.0
        elif keys[pygame.K_d] or keys[pygame.K_RIGHT]:
            steering = 1.0

        return steering, throttle, brake
