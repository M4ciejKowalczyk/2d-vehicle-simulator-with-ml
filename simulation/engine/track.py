from dataclasses import dataclass
import numpy as np
from PIL import Image
import os

@dataclass
class SurfacePhysics:
    name: str
    mu: float        # Współczynnik tarcia (przyczepność)
    C_rr: float      # Współczynnik oporu toczenia
    color_rgb: tuple # Kolor na mapie (R, G, B)

# Współczynniki tarcia opona-nawierzchnia (wartości szczytowe, rząd wielkości jak w literaturze,
# np. Pacejka 2012, Rajamani 2012): suchy asfalt ~1.0, mokry ~0.5-0.7, żwir ~0.5-0.6, trawa ~0.4, lód ~0.1.
SURFACE_CONFIG = {
    0: SurfacePhysics(name="Asphalt", mu=1.00, C_rr=0.015, color_rgb=(100, 100, 100)),  # Szary
    1: SurfacePhysics(name="Grass",   mu=0.45, C_rr=0.100, color_rgb=(34, 139, 34)),    # Zielony
    2: SurfacePhysics(name="Ice",     mu=0.10, C_rr=0.010, color_rgb=(200, 240, 255)),  # Jasnoniebieski
    3: SurfacePhysics(name="Wet",     mu=0.60, C_rr=0.015, color_rgb=(70, 90, 120)),    # Granatowoszary (mokry asfalt)
    4: SurfacePhysics(name="Gravel",  mu=0.55, C_rr=0.040, color_rgb=(170, 140, 100)),  # Beżowy (żwir)
}

# Stała normalizacji przyczepności w obserwacji agenta (suchy asfalt = 1.0).
# Celowo stała, a nie max(SURFACE_CONFIG): przy teście z obniżonym tarciem (mu_scale < 1)
# agent ma "widzieć" niższą przyczepność, a nie przeskalowaną z powrotem do 1.
MU_NORM = 1.0

DEFAULT_SURFACE_ID = 0

@dataclass
class TerrainState:
    """Reprezentuje fizyczny stan podłoża w konkretnym punkcie mapy."""
    mu: float        # Przyczepność
    C_rr: float      # Opór toczenia
    grad_x: float    # Nachylenie wschód-zachód (m/m)
    grad_y: float    # Nachylenie północ-południe (m/m)


class Track:
    def __init__(self, image_path, heightmap_img_path=None, ppm=10, max_height=15.0):
        self.ppm = ppm
        self.surface_config = SURFACE_CONFIG

        # Wczytanie obrazu RGB
        # Ważne: używamy formatu bezstratnego jak PNG. JPEG może lekko zmieniać kolory (artefakty).
        img = Image.open(image_path).convert('RGB')
        img_array = np.array(img)

        self.height = img_array.shape[0]
        self.width = img_array.shape[1]

        # Utworzenie mapy ID nawierzchni (wypełniona domyślnym ID)
        self.surface_map = np.full((self.height, self.width), DEFAULT_SURFACE_ID, dtype=np.uint8)

        for surface_id, physics in self.surface_config.items():
            # Szukamy pikseli, gdzie R, G i B zgadzają się z konfiguracją
            mask = np.all(img_array == physics.color_rgb, axis=-1)
            self.surface_map[mask] = surface_id

        if heightmap_img_path:
            # Mapa wysokości w skali szarości: 16-bitowa (dokładniejsze nachylenia) albo 8-bitowa ('L'),
            # skalowana do 0-1
            img = Image.open(heightmap_img_path)
            if img.mode in ("I;16", "I;16B", "I"):
                raw_height = np.array(img, dtype=np.float32) / 65535.0
            else:
                raw_height = np.array(img.convert('L'), dtype=np.float32) / 255.0
            self.height_map = raw_height * max_height

            # np.gradient oblicza pochodne dla każdego piksela.
            # Dzielimy przez (1/ppm), aby uzyskać rzeczywisty spadek w metrach na metr.
            self.grad_y, self.grad_x = np.gradient(self.height_map, 1 / self.ppm, 1 / self.ppm)
        else:
            self.height_map = np.zeros((self.height, self.width))
            self.grad_x = np.zeros((self.height, self.width))
            self.grad_y = np.zeros((self.height, self.width))

    def get_terrain_physics(self, x, y) -> TerrainState:
        px = int(x * self.ppm)
        py = int(y * self.ppm)

        px = np.clip(px, 0, self.width - 1)
        py = np.clip(py, 0, self.height - 1)

        # Odczyt materiału
        surface_id = self.surface_map[py, px]
        physics = self.surface_config[surface_id]

        # Odczyt gradientów (nachylenia)
        g_x = self.grad_x[py, px]
        g_y = self.grad_y[py, px]

        return TerrainState(mu=physics.mu, C_rr=physics.C_rr, grad_x=g_x, grad_y=g_y)

    def get_surface_id(self, x: float, y: float) -> int:
        """Zwraca ID nawierzchni w punkcie (x, y) w metrach."""
        px = int(x * self.ppm)
        py = int(y * self.ppm)
        if px < 0 or px >= self.width or py < 0 or py >= self.height:
            return 1  # Poza mapą traktujemy jak trawę (offtrack)
        return int(self.surface_map[py, px])

    def is_offtrack(self, corners, offtrack_surface_ids=(1,), min_wheels_off=2) -> bool:
        """
        Sprawdza, czy pojazd wypadł z trasy na podstawie współrzędnych narożników.
        :param corners: Lista 4 krotek (x, y) z car.get_corners()
        :param offtrack_surface_ids: Krotka ID nawierzchni uznawanych za poza torem (domyślnie 1 = Grass)
        :param min_wheels_off: Ile narożników musi wyjechać poza tor, by uznać offtrack (np. 2 lub 4)
        """
        wheels_off = 0
        for cx, cy in corners:
            if self.get_surface_id(cx, cy) in offtrack_surface_ids:
                wheels_off += 1
                if wheels_off >= min_wheels_off:
                    return True
        return False
