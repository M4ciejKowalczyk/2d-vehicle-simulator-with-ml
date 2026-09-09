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

        # 2. Nałożenie krzywej (np. potęgowanie do sześcianu)
        # Wartość 0.5 (połowa skrętu) zmieni się na 0.125 (bardzo lekki skręt)
        # Wartość 1.0 pozostanie 1.0 (maksymalny skręt)
        curved_steer = linear_steer ** 2

        # 3. Przywrócenie znaku (lewo/prawo)
        return sign * curved_steer


    def get_inputs(self):
        throttle = 0.0
        steering = 0.0

        if self.joystick:
            steer_axis = self.joystick.get_axis(0)
            steering = self.apply_deadzone(steer_axis)

            accel_axis = self.joystick.get_axis(4)
            throttle = -accel_axis

            if self.joystick.get_button(0) or self.joystick.get_button(2):  # 'B'/'X' lub 'Kółko'/'Kwadrat'
                throttle = -1.0

        keys = pygame.key.get_pressed()
        if keys[pygame.K_w] or keys[pygame.K_UP]:
            throttle = 1.0
        elif keys[pygame.K_s] or keys[pygame.K_DOWN]:
            throttle = -1.0

        if keys[pygame.K_a] or keys[pygame.K_LEFT]:
            steering = -1.0
        elif keys[pygame.K_d] or keys[pygame.K_RIGHT]:
            steering = 1.0

        return throttle, steering