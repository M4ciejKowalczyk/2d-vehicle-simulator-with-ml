import numpy as np
import pygame
import math

class PygameViewer:
    def __init__(self, width=1200, height=900, pixels_per_meter=10):
        pygame.init()
        self.width = width
        self.height = height
        self.screen = pygame.display.set_mode((self.width, self.height))
        pygame.display.set_caption("Pygame Viewer")
        self.clock = pygame.time.Clock()
        self.ppm = pixels_per_meter #skala
        self.font = pygame.font.SysFont("Arial", 20)
        self.telemetry_font = pygame.font.SysFont(None, 24)

    def generate_track_surface(self, track):
        # Pobieramy wymiary mapy
        height, width = track.surface_map.shape

        # Tworzymy pustą mapę RGB
        color_map = np.zeros((height, width, 3), dtype=np.uint8)

        # Pętla po konfiguracji nawierzchni (Asfalt, Trawa, Lód, itp.)
        color_map = np.zeros((height, width, 3), dtype=np.float32)
        for surface_id, physics in track.surface_config.items():
            color_map[track.surface_map == surface_id] = physics.color_rgb

        if np.any(track.grad_x) or np.any(track.grad_y):
            # Używamy surowych gradientów i przeskalowujemy je dla lepszego efektu wizualnego
            elevation_scale = 5.0
            dx = track.grad_x * elevation_scale
            dy = track.grad_y * elevation_scale

            # Wektory normalne (zwrócone w górę prostopadle do zbocza)
            magnitude = np.sqrt(dx ** 2 + dy ** 2 + 1.0)
            Nx = -dx / magnitude
            Ny = -dy / magnitude
            Nz = 1.0 / magnitude

            # Wirtualne Słońce [X, Y, Z]
            light_vector = np.array([-1.0, -1.0, 1.5])
            light_vector = light_vector / np.linalg.norm(light_vector)

            # Iloczyn skalarny (jak bardzo słońce pada na zbocze)
            illumination = Nx * light_vector[0] + Ny * light_vector[1] + Nz * light_vector[2]

            # Ograniczamy oświetlenie (0.4 to głęboki cień, 1.2 to jasne słońce)
            illumination = np.clip(illumination, 0.4, 1.2)

            # Mnożymy kolory przez światło
            color_map = color_map * illumination[..., np.newaxis]

            # Konwersja i formatowanie dla Pygame
        color_map = np.clip(color_map, 0, 255).astype(np.uint8)
        pygame_color_map = np.transpose(color_map, (1, 0, 2))

        return pygame.surfarray.make_surface(pygame_color_map)

    def render(self, car_x, car_y, car_heading, car_length, car_width, track_surface, steering_angle = 0.0, offtrack=False, telemetry=None):
        self.screen.blit(track_surface, (0,0))

        # Pozycja auta w pikselach
        world_px_x = int(car_x * self.ppm)
        world_px_y = int(car_y * self.ppm)

        # Wymiary auta w pikselach
        car_length_px = car_length * self.ppm
        car_width_px = car_width * self.ppm

        # Środek ekranu
        screen_car_x = self.width // 2
        screen_car_y = self.height // 2

        # Przesunięcie kamery
        offset_x = (self.width // 2) - world_px_x
        offset_y = (self.height // 2) - world_px_y

        # Rysowanie tła
        self.screen.fill((200, 200, 200))
        # Rysowanie toru
        self.screen.blit(track_surface, (offset_x, offset_y))

        # Tworzymy kwadratowe, przezroczyste płótno (nieco większe niż auto, by koła nie ucięły się przy obrocie)
        surface_size = max(car_length_px, car_width_px) + int(2.0 * self.ppm)
        car_surface = pygame.Surface((surface_size, surface_size), pygame.SRCALPHA)
        center = surface_size // 2

        # Karoseria
        body_rect = pygame.Rect(0, 0, car_length_px, car_width_px)
        body_rect.center = (center, center)
        body_color = (80, 80, 80) if offtrack else (200, 50, 50)
        pygame.draw.rect(car_surface, body_color, body_rect, border_radius=4)  # border_radius dodaje lekko zaokrąglone rogi

        # Parametry Kół
        wheel_len = int(0.7 * self.ppm)
        wheel_wid = int(0.25 * self.ppm)
        wheel_color = (15, 15, 15)  # Ciemnoszary/Czarny

        # Odległość osi od środka auta
        axle_offset_x = car_length_px * 0.35
        axle_offset_y = car_width_px * 0.5  # Koła na skraju szerokości karoserii

        # Tylne koła (Sztywne, nie skręcają)
        # Tył w Pygame to lewa strona (X maleje w lewo, przód jest po prawej)
        rw_rect_top = pygame.Rect(0, 0, wheel_len, wheel_wid)
        rw_rect_top.center = (center - axle_offset_x, center - axle_offset_y)
        pygame.draw.rect(car_surface, wheel_color, rw_rect_top, border_radius=2)

        rw_rect_bot = pygame.Rect(0, 0, wheel_len, wheel_wid)
        rw_rect_bot.center = (center - axle_offset_x, center + axle_offset_y)
        pygame.draw.rect(car_surface, wheel_color, rw_rect_bot, border_radius=2)

        # Przednie koła (Skrętne)
        # Tworzymy osobny mały obrazek dla przedniego koła
        front_wheel_surf = pygame.Surface((wheel_len, wheel_wid), pygame.SRCALPHA)
        pygame.draw.rect(front_wheel_surf, wheel_color, (0, 0, wheel_len, wheel_wid), border_radius=2)

        # Obracamy przednie koło o kąt skrętu kierownicy (pamiętamy o odwróceniu kąta dla Pygame)
        rotated_fw = pygame.transform.rotate(front_wheel_surf, math.degrees(-steering_angle))

        # Przód to prawa strona (X rośnie w prawo)
        # Lewe przednie
        fw_rect_top = rotated_fw.get_rect(center=(center + axle_offset_x, center - axle_offset_y))
        car_surface.blit(rotated_fw, fw_rect_top.topleft)

        # Prawe przednie
        fw_rect_bot = rotated_fw.get_rect(center=(center + axle_offset_x, center + axle_offset_y))
        car_surface.blit(rotated_fw, fw_rect_bot.topleft)

        # Globalny obrót całego pojazdu
        rotated_car = pygame.transform.rotate(car_surface, math.degrees(-car_heading))
        rect = rotated_car.get_rect(center=(screen_car_x, screen_car_y))
        self.screen.blit(rotated_car, rect.topleft)

        if offtrack:
            text = self.font.render("Offtrack", 1, (255,0,0))
            self.screen.blit(text, (self.width // 2 - 50, self.height // 2))

        # Wyświetlanie parametrów ruchu
        if telemetry:
            # Tworzymy półprzezroczyste tło pod tekst, żeby był czytelny na każdej mapie
            hud_surface = pygame.Surface((250, 180))
            hud_surface.set_alpha(180)  # Przezroczystość (0-255)
            hud_surface.fill((0, 0, 0))  # Czarne tło
            self.screen.blit(hud_surface, (10, 10))  # Rysujemy w lewym górnym rogu

            y_offset = 15
            for key, value in telemetry.items():
                text_str = f"{key:<15}: {value}"
                text_surface = self.telemetry_font.render(text_str, True, (0, 255, 0))
                self.screen.blit(text_surface, (20, y_offset))
                y_offset += 22

        #pygame.display.flip()

    def draw_input_telemetry(self, throttle, steering):
        """
        Rysuje paski (HUD) oraz dokładne wartości liczbowe wejść z kontrolera/klawiatury.
        """
        # --- Ustawienia wyglądu ---
        bar_width = 150
        bar_height = 20
        x_base = 20  # Odległość od lewej krawędzi okna
        y_base = self.height - 80  # Odległość od dolnej krawędzi okna

        # Kolory
        bg_color = (50, 50, 50)  # Ciemnoszary tło paska
        center_color = (255, 255, 255)  # Biała linia środkowa
        steer_color = (0, 150, 255)  # Niebieski dla kierownicy
        gas_color = (50, 255, 50)  # Zielony dla gazu
        brake_color = (255, 50, 50)  # Czerwony dla hamulca/wstecznego

        # --- PASEK KIEROWNICY (STEERING) ---
        pygame.draw.rect(self.screen, bg_color, (x_base, y_base, bar_width, bar_height))
        # Rysowanie wypełnienia (skręt)
        steer_x_center = x_base + bar_width // 2
        steer_fill_width = int(abs(steering) * (bar_width // 2))

        if steering < 0:  # Skręt w lewo
            pygame.draw.rect(self.screen, steer_color,
                             (steer_x_center - steer_fill_width, y_base, steer_fill_width, bar_height))
        elif steering > 0:  # Skręt w prawo
            pygame.draw.rect(self.screen, steer_color, (steer_x_center, y_base, steer_fill_width, bar_height))

        # Linia środkowa
        pygame.draw.line(self.screen, center_color, (steer_x_center, y_base), (steer_x_center, y_base + bar_height), 2)

        # PODPIS I WARTOŚĆ LICZBOWA (ZMIANA TUTAJ)
        if hasattr(self, 'font'):
            # Formatowanie :+.2f dodaje zawsze + lub - oraz 2 miejsca po przecinku (np. +0.50, -1.00)
            steer_str = f"STEER: {steering:+.2f}"
            steer_text = self.font.render(steer_str, True, (255, 0, 0))
            self.screen.blit(steer_text, (x_base + bar_width + 15, y_base))

        # --- PASEK GAZU / HAMULCA (THROTTLE) ---
        y_throttle = y_base + 35
        pygame.draw.rect(self.screen, bg_color, (x_base, y_throttle, bar_width, bar_height))

        # Rysowanie wypełnienia (przyspieszenie)
        throttle_x_center = x_base + bar_width // 2
        throttle_fill_width = int(abs(throttle) * (bar_width // 2))

        if throttle < 0:  # Hamulec / Wsteczny (rysujemy w lewo od środka)
            pygame.draw.rect(self.screen, brake_color,
                             (throttle_x_center - throttle_fill_width, y_throttle, throttle_fill_width, bar_height))
        elif throttle > 0:  # Gaz (rysujemy w prawo od środka)
            pygame.draw.rect(self.screen, gas_color, (throttle_x_center, y_throttle, throttle_fill_width, bar_height))

        # Linia środkowa
        pygame.draw.line(self.screen, center_color, (throttle_x_center, y_throttle),
                         (throttle_x_center, y_throttle + bar_height), 2)

        if hasattr(self, 'font'):
            throttle_str = f"MOTOR: {throttle:+.2f}"
            throttle_text = self.font.render(throttle_str, True, (255, 0, 0))
            self.screen.blit(throttle_text, (x_base + bar_width + 15, y_throttle))



    def close(self):
        pygame.quit()