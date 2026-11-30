"""
Model dynamiki pojazdu: dynamiczny model rowerowy (single-track) z nieliniowym modelem opon Pacejki.

Najważniejsze założenia:
  * dwa "koła" (oś przednia i tylna), stan: v_x, v_y (układ pojazdu), yaw_rate, pozycja i kurs,
  * siła boczna osi z formuły Pacejki (Magic Formula):
        F_y = -D * sin(C * atan(B*alpha - E*(B*alpha - atan(B*alpha))))
    gdzie wartość szczytowa D zależy od lokalnego współczynnika tarcia i nacisku osi,
  * łączenie sił wzdłużnych i bocznych przez koło tarcia: wektor (F_x, F_y) żądany przez napęd/hamulec
    i oponę (Pacejka z D = mu * F_z) jest skalowany tak, aby |F| <= mu * F_z
    - przyspieszanie, hamowanie i skręcanie "dzielą" tę samą przyczepność; przy buksowaniu lub blokadzie
      koła oś traci część (ale nie całość) siły bocznej,
  * napęd na tylną oś (domyślnie) z ograniczeniem siły i mocy silnika,
  * hamulce z rozdziałem siły przód/tył,
  * opcjonalne systemy wspomagania (domyślnie włączone, jak w typowym współczesnym aucie):
    ABS - siła hamowania osi ograniczana do ~mu * F_z (brak blokady kół),
    ASR - siła napędowa ograniczana do ~mu * F_z (brak buksowania kół),
  * dynamiczny transfer obciążenia między osiami przy przyspieszaniu i hamowaniu,
  * ograniczona prędkość zmiany kąta skrętu kół (układ kierowniczy nie skręca kół skokowo),
  * opór aerodynamiczny, opór toczenia (zależny od nawierzchni) i składowa grawitacji na zboczach,
  * przy bardzo małej prędkości model kinematyczny (wzory dynamiczne są tam źle uwarunkowane),
  * całkowanie półjawną metodą Eulera z podkrokami (domyślnie <= 5 ms), bo sztywność opon
    przy małych prędkościach powoduje niestabilność jawnego Eulera dla kroku 20 ms.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

GRAVITY = 9.81


def magic_formula(alpha: float, B: float, C: float, E: float) -> float:
    """Znormalizowana charakterystyka Pacejki (wartość szczytowa = 1). alpha w radianach."""
    x = B * alpha
    return math.sin(C * math.atan(x - E * (x - math.atan(x))))


def peak_slip_angle(B: float, C: float, E: float) -> float:
    """Kąt znoszenia [rad], przy którym charakterystyka osiąga maksimum (wyznaczany numerycznie)."""
    best_a, best_f = 0.0, -1.0
    for i in range(1, 1500):
        a = math.radians(i * 0.04)
        f = magic_formula(a, B, C, E)
        if f > best_f:
            best_a, best_f = a, f
    return best_a


@dataclass
class VehicleParams:
    """Parametry pojazdu. Wartości domyślne odpowiadają typowemu samochodowi osobowemu (~1500 kg)."""
    # Masa i geometria
    m: float = 1500.0              # masa [kg]
    I_z: float = 3000.0            # moment bezwładności względem osi pionowej [kg*m^2]
    l_f: float = 1.2               # środek ciężkości -> oś przednia [m]
    l_r: float = 1.6               # środek ciężkości -> oś tylna [m]
    h_cg: float = 0.55             # wysokość środka ciężkości (transfer obciążenia) [m]; 0 = brak transferu
    length: float = 4.0            # wymiary nadwozia (kolizje i rysowanie) [m]
    width: float = 2.0
    max_steer_deg: float = 35.0    # maksymalny kąt skrętu kół [deg]
    max_steer_rate_deg: float = 120.0  # maks. prędkość zmiany kąta skrętu kół [deg/s] (0 = bez ograniczenia)

    # Napęd
    drive: str = "rwd"             # "rwd" (tył), "fwd" (przód), "awd" (50/50)
    max_engine_force: float = 10000.0  # maks. siła napędowa przy małej prędkości [N]
    max_power: float = 120000.0        # moc na kołach [W] (ogranicza siłę przy większej prędkości)

    # Hamulce
    max_brake_force: float = 18000.0   # łączna maks. siła hamowania [N] (ograniczana dodatkowo przez mu*F_z)
    brake_bias_front: float = 0.65     # udział osi przedniej w sile hamowania

    # Systemy wspomagania kierowcy
    abs_enabled: bool = True       # ABS: hamulec osi <= assist_limit * mu * F_z
    tcs_enabled: bool = True       # ASR/TCS: napęd osi <= assist_limit * mu * F_z
    assist_limit: float = 0.95

    # Opory ruchu
    C_d: float = 0.30
    frontal_area: float = 2.2      # [m^2]
    air_density: float = 1.225     # [kg/m^3]

    # Opony - współczynniki Magic Formula (D wynika z mu * F_z, więc nie jest parametrem)
    # B=10, C=1.9, E=0.97 to typowy zestaw dla suchej nawierzchni; tylna oś nieco sztywniejsza
    # (B_r > B_f), co daje lekką podsterowność i stabilność przy dużych prędkościach.
    B_f: float = 10.0
    B_r: float = 12.0
    C_tire: float = 1.9
    E_tire: float = 0.97

    # Opcjonalne sztuczne tłumienie obrotu [N*m*s/rad] (0 = czysta fizyka opon)
    yaw_damping: float = 0.0

    # Numeryka
    max_substep: float = 0.005     # maks. krok całkowania [s]
    v_kinematic: float = 2.0       # poniżej tej prędkości [m/s] model kinematyczny
    load_transfer_tau: float = 0.1 # stała czasowa transferu obciążenia (zawieszenie) [s]


class DynamicCar:
    def __init__(self, x=15.0, y=30.0, heading=1.57, params: VehicleParams | None = None):
        self.p = params if params is not None else VehicleParams()
        p = self.p

        # Pozycja globalna
        self.x = float(x)
        self.y = float(y)
        self.heading = float(heading)

        # Stan lokalny
        self.v_x = 0.0       # prędkość wzdłużna [m/s]
        self.v_y = 0.0       # prędkość boczna [m/s]
        self.yaw_rate = 0.0  # prędkość obrotowa [rad/s]
        self._ax_filtered = 0.0  # przyspieszenie wzdłużne do transferu obciążenia

        # Wymiary (rysowanie i kolizje) - atrybuty używane przez CarEnv/PygameViewer
        self.length = p.length
        self.width = p.width
        self.crashed = False

        self.max_steer = math.radians(p.max_steer_deg)
        self.max_steer_rate = math.radians(p.max_steer_rate_deg)
        self.wheelbase = p.l_f + p.l_r
        self.alpha_peak_f = peak_slip_angle(p.B_f, p.C_tire, p.E_tire)
        self.alpha_peak_r = peak_slip_angle(p.B_r, p.C_tire, p.E_tire)

        # Telemetria (podgląd na żywo, analiza zachowania agentów)
        self.current_steering = 0.0   # kąt skrętu kół [rad]
        self.alpha_f = 0.0            # kąty znoszenia [rad]
        self.alpha_r = 0.0
        self.F_xf = self.F_xr = 0.0   # siły wzdłużne osi [N]
        self.F_yf = self.F_yr = 0.0   # siły boczne osi [N]
        self.F_zf = self.F_zr = 0.0   # naciski osi [N]
        self.grip_usage_f = 0.0       # |F| / (mu * F_z) - wykorzystanie przyczepności osi [0..1]
        self.grip_usage_r = 0.0
        self.sliding = False          # True, gdy któraś oś jest za szczytem charakterystyki (poślizg)
        self.mu = 0.0                 # tarcie pod pojazdem w ostatnim kroku

    # ------------------------------------------------------------------
    def step(self, steering: float, throttle: float, brake: float, track_object, dt: float = 0.02):
        """
        Krok symulacji.
        :param steering: zadany skręt [-1, 1] (ujemny = lewo, dodatni = prawo); rzeczywisty kąt kół dąży
                         do zadanego z prędkością max_steer_rate_deg
        :param throttle: gaz [0, 1]
        :param brake:    hamulec [0, 1]
        :param track_object: obiekt Track (tarcie, opór toczenia, nachylenie w punkcie pojazdu)
        :param dt: krok czasowy [s]; dzielony na podkroki <= max_substep
        """
        if self.crashed:
            return
        steering = min(max(float(steering), -1.0), 1.0)
        throttle = min(max(float(throttle), 0.0), 1.0)
        brake = min(max(float(brake), 0.0), 1.0)

        terrain = track_object.get_terrain_physics(self.x, self.y)
        self.mu = float(terrain.mu)

        # Podkrok: nie dłuższy niż max_substep, a przy bardzo sztywnych oponach (duże mu, mała prędkość)
        # krótszy, tak by jawny Euler dla dynamiki bocznej pozostał stabilny i bez oscylacji (h*lambda >= -1)
        p = self.p
        stiff = (p.B_f * p.C_tire * self.mu * GRAVITY * p.m * p.l_r / self.wheelbase
                 + p.B_r * p.C_tire * self.mu * GRAVITY * p.m * p.l_f / self.wheelbase)
        v_ref = max(math.hypot(self.v_x, self.v_y), p.v_kinematic)
        h_max = p.max_substep
        if stiff > 0.0:
            h_max = min(h_max, p.m * v_ref / stiff,
                        p.I_z * v_ref / (p.l_f ** 2 * stiff * p.l_r / self.wheelbase
                                         + p.l_r ** 2 * stiff * p.l_f / self.wheelbase))
        n_sub = max(1, int(math.ceil(dt / h_max - 1e-9)))
        h = dt / n_sub
        for _ in range(n_sub):
            self._substep(steering, throttle, brake, terrain, h)

    # ------------------------------------------------------------------
    def _substep(self, steering, throttle, brake, terrain, h):
        p = self.p
        m = p.m
        weight = m * GRAVITY
        L = self.wheelbase
        mu = float(terrain.mu)
        c_h, s_h = math.cos(self.heading), math.sin(self.heading)

        # Układ kierowniczy: kąt kół dąży do zadanego z ograniczoną prędkością
        delta_cmd = steering * self.max_steer
        if self.max_steer_rate > 0.0:
            max_change = self.max_steer_rate * h
            delta = self.current_steering + min(max(delta_cmd - self.current_steering, -max_change), max_change)
        else:
            delta = delta_cmd
        self.current_steering = delta
        vx, vy, r = self.v_x, self.v_y, self.yaw_rate
        speed = math.hypot(vx, vy)

        # --- Grawitacja na zboczu (gradient wysokości w układzie globalnym -> układ pojazdu) ---
        Fg_X = -weight * float(terrain.grad_x)
        Fg_Y = -weight * float(terrain.grad_y)
        Fg_long = Fg_X * c_h + Fg_Y * s_h
        Fg_lat = -Fg_X * s_h + Fg_Y * c_h

        # --- Naciski osi z transferem obciążenia (przyspieszanie dociąża tył, hamowanie przód) ---
        transfer = m * self._ax_filtered * p.h_cg / L
        F_zf = max(weight * p.l_r / L - transfer, 0.05 * weight)
        F_zr = max(weight * p.l_f / L + transfer, 0.05 * weight)
        Fmax_f = mu * F_zf
        Fmax_r = mu * F_zr

        # --- Opory ruchu ---
        F_drag = 0.5 * p.C_d * p.frontal_area * p.air_density * vx * abs(vx)
        F_roll = float(terrain.C_rr) * weight * (1.0 if vx > 0.01 else (-1.0 if vx < -0.01 else 0.0))

        # --- Postój: bez gazu przy minimalnej prędkości pojazd stoi, o ile zbocze go nie zepchnie ---
        if throttle < 0.01 and speed < 0.2:
            static_limit = float(terrain.C_rr) * weight + brake * min(p.max_brake_force, mu * weight)
            if abs(Fg_long) <= static_limit + 1e-6 and abs(Fg_lat) <= mu * weight:
                self.v_x = self.v_y = self.yaw_rate = 0.0
                self._set_telemetry(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, F_zf, F_zr, Fmax_f, Fmax_r, False)
                return

        # --- Napęd (ograniczenie siły i mocy) ---
        F_engine = throttle * min(p.max_engine_force, p.max_power / max(abs(vx), 1.0))
        if p.drive == "fwd":
            drive_f, drive_r = F_engine, 0.0
        elif p.drive == "awd":
            drive_f, drive_r = 0.5 * F_engine, 0.5 * F_engine
        else:
            drive_f, drive_r = 0.0, F_engine

        # --- Hamulce (siła przeciwna do kierunku ruchu) ---
        F_brake = brake * p.max_brake_force
        brake_f = F_brake * p.brake_bias_front
        brake_r = F_brake * (1.0 - p.brake_bias_front)

        # --- Systemy wspomagania: ograniczenie żądanej siły do przyczepności osi ---
        if p.abs_enabled:
            brake_f = min(brake_f, p.assist_limit * Fmax_f)
            brake_r = min(brake_r, p.assist_limit * Fmax_r)
        if p.tcs_enabled:
            drive_f = min(drive_f, p.assist_limit * Fmax_f)
            drive_r = min(drive_r, p.assist_limit * Fmax_r)

        move_dir = 1.0 if vx > 0.05 else (-1.0 if vx < -0.05 else 0.0)
        Fx_f_req = drive_f - move_dir * brake_f
        Fx_r_req = drive_r - move_dir * brake_r

        # Żądanie siły wzdłużnej większe niż mu * F_z = buksowanie kół napędowych albo blokada przy hamowaniu
        long_slip = abs(Fx_f_req) > Fmax_f or abs(Fx_r_req) > Fmax_r

        if speed < p.v_kinematic:
            # ================= MODEL KINEMATYCZNY (mała prędkość) =================
            Fx_f = min(max(Fx_f_req, -Fmax_f), Fmax_f)
            Fx_r = min(max(Fx_r_req, -Fmax_r), Fmax_r)
            F_x = Fx_f * math.cos(delta) + Fx_r - F_drag - F_roll + Fg_long
            ax = F_x / m
            vx_new = vx + ax * h
            # Hamulec nie może rozpędzić pojazdu w przeciwną stronę
            if brake > 0.0 and vx != 0.0 and vx_new * vx < 0.0:
                vx_new = 0.0
            if move_dir == 0.0 and brake > 0.0 and F_engine <= F_brake:
                vx_new = 0.0
            self.v_x = vx_new
            self.v_y = 0.0
            self.yaw_rate = self.v_x * math.tan(delta) / L
            self.alpha_f = self.alpha_r = 0.0
            self._update_ax(ax, h)
            self._set_telemetry(Fx_f, Fx_r, 0.0, 0.0, 0.0, 0.0, F_zf, F_zr, Fmax_f, Fmax_r, long_slip)
        else:
            # ================= MODEL DYNAMICZNY =================
            # Prędkość osi przedniej w układzie koła (uwzględnia skręt) i osi tylnej
            v_lat_f = vy + p.l_f * r
            v_lat_r = vy - p.l_r * r
            cd, sd = math.cos(delta), math.sin(delta)
            v_par_f = vx * cd + v_lat_f * sd
            v_perp_f = -vx * sd + v_lat_f * cd
            alpha_f = math.atan2(v_perp_f, max(abs(v_par_f), 0.5))
            alpha_r = math.atan2(v_lat_r, max(abs(vx), 0.5))

            # Siła boczna z formuły Pacejki (wartość szczytowa D = mu * F_z) i koło tarcia:
            # wektor (F_x, F_y) skalowany do |F| <= mu * F_z
            Fx_f, F_yf = self._friction_circle(Fx_f_req, -Fmax_f * magic_formula(alpha_f, p.B_f, p.C_tire, p.E_tire),
                                               Fmax_f)
            Fx_r, F_yr = self._friction_circle(Fx_r_req, -Fmax_r * magic_formula(alpha_r, p.B_r, p.C_tire, p.E_tire),
                                               Fmax_r)

            # Siły i moment w układzie pojazdu (siły osi przedniej obrócone o kąt skrętu)
            F_x = Fx_f * cd - F_yf * sd + Fx_r - F_drag - F_roll + Fg_long
            F_y = Fx_f * sd + F_yf * cd + F_yr + Fg_lat
            M_z = p.l_f * (Fx_f * sd + F_yf * cd) - p.l_r * F_yr - p.yaw_damping * r

            ax = F_x / m
            self.v_x = vx + (ax + vy * r) * h
            self.v_y = vy + (F_y / m - vx * r) * h
            self.yaw_rate = r + (M_z / p.I_z) * h

            self.alpha_f, self.alpha_r = alpha_f, alpha_r
            sliding = (long_slip or abs(alpha_f) > self.alpha_peak_f or abs(alpha_r) > self.alpha_peak_r)
            self._update_ax(ax, h)
            self._set_telemetry(Fx_f, Fx_r, F_yf, F_yr, alpha_f, alpha_r, F_zf, F_zr, Fmax_f, Fmax_r, sliding)

        # --- Aktualizacja pozycji (układ pojazdu -> układ globalny) ---
        self.x += (self.v_x * c_h - self.v_y * s_h) * h
        self.y += (self.v_x * s_h + self.v_y * c_h) * h
        self.heading += self.yaw_rate * h

    # ------------------------------------------------------------------
    @staticmethod
    def _friction_circle(Fx, Fy, F_max):
        """Skaluje wektor siły opony do koła tarcia o promieniu F_max (kierunek zachowany)."""
        mag = math.hypot(Fx, Fy)
        if mag > F_max > 0.0:
            k = F_max / mag
            return Fx * k, Fy * k
        return Fx, Fy

    def _update_ax(self, ax, h):
        """Filtr dolnoprzepustowy przyspieszenia wzdłużnego (opóźnienie przenoszenia masy przez zawieszenie)."""
        k = min(1.0, h / max(self.p.load_transfer_tau, 1e-6))
        self._ax_filtered += (ax - self._ax_filtered) * k

    def _set_telemetry(self, Fx_f, Fx_r, F_yf, F_yr, alpha_f, alpha_r, F_zf, F_zr, Fmax_f, Fmax_r, sliding):
        self.F_xf, self.F_xr, self.F_yf, self.F_yr = Fx_f, Fx_r, F_yf, F_yr
        self.F_zf, self.F_zr = F_zf, F_zr
        self.grip_usage_f = math.hypot(Fx_f, F_yf) / max(Fmax_f, 1e-6)
        self.grip_usage_r = math.hypot(Fx_r, F_yr) / max(Fmax_r, 1e-6)
        self.sliding = bool(sliding)

    @property
    def grip_usage(self) -> float:
        """Większe z wykorzystań przyczepności osi (1.0 = jazda na granicy przyczepności)."""
        return max(self.grip_usage_f, self.grip_usage_r)

    def get_corners(self):
        """Zwraca współrzędne narożników pojazdu"""
        L = self.length / 2
        W = self.width / 2
        dx = [L, L, -L, -L]
        dy = [W, -W, -W, W]
        corners = []
        c = math.cos(self.heading)
        s = math.sin(self.heading)
        for i in range(4):
            cx = self.x + (dx[i] * c - dy[i] * s)
            cy = self.y + (dx[i] * s + dy[i] * c)
            corners.append((cx, cy))
        return corners
