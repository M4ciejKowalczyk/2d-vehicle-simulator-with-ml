import numpy as np

#Prosty model kinematyczny
class Car:
    def __init__(self, x=15.0, y=30.0, heading=np.radians(90), wheelbase=2.5):
        self.x = x
        self.y = y
        self.heading = heading
        self.v = 0.0 #velocity

        self.wheelbase = wheelbase
        self.max_steering = np.radians(20)
        self.max_v = 20.0
        self.max_acceleration = 5.0

        self.length = 4.0
        self.width = 2.0
        self.offtrack = False

    def step(self, throttle, steering, dt=0.02):
        """
        Aktualizuje stan pojazdu.
        :param throttle: Wartość z przedziału [-1.0, 1.0] (hamowanie/cofanie vs przyspieszanie)
        :param steering: Wartość z przedziału [-1.0, 1.0] (prawo vs lewo)
        :param dt: Delta time (krok czasowy w sekundach)
        """
        # Przeskalowania wejść na fizyczne wartości
        acceleration = throttle * self.max_acceleration
        steer_angle = steering * self.max_steering

        # Aktualizacja obiektu
        self.x += self.v * np.cos(self.heading) * dt
        self.y += self.v * np.sin(self.heading) * dt
        self.heading += (self.v / self.wheelbase) * np.tan(steer_angle) * dt
        self.v += acceleration * dt

        #Limit prędkości
        self.v = np.minimum(self.max_v, np.maximum(self.v, -self.max_v/2))

    def get_corners(self):
        """Zwaraca listę wspórzędnych (x, y) rogów samochodu"""
        L = self.length / 2
        W = self.width / 2

        dx = [L, L, -L, -L]
        dy = [W, -W, -W, W]

        corners = []
        s = np.sin(self.heading)
        c = np.cos(self.heading)

        for i in range(4):
            cx = self.x + (dx[i] * c - dy[i] * s)
            cy = self.y + (dy[i] * s + dy[i] * c)
            corners.append([cx, cy])

        return corners


class DynamicCar:
    def __init__(self, x=15.0, y=30.0, heading=1.57):
        # Pozycja globalna
        self.x = x
        self.y = y
        self.heading = heading

        # Stan lokalny
        self.v_x = 0.0  # Prędkość wzdłużna (do przodu)
        self.v_y = 0.0  # Prędkość boczna (poślizg)
        self.yaw_rate = 0.0  # Prędkość obrotowa (rad/s)

        # Wymiary (do rysowania i kolizji)
        self.length = 4.0
        self.width = 2.0
        self.crashed = False

        # Parametry dynamiczne
        self.m = 1500.0  # Masa pojazdu (kg)
        self.I_z = 3000.0  # Moment bezwładności wokół osi Z (kg*m^2)
        self.l_f = 1.2  # Odległość od środka ciężkości do przedniej osi (m)
        self.l_r = 1.6  # Odległość od środka ciężkości do tylnej osi (m)

        # Sztywność opon na znoszenie (Cornering Stiffness).
        # Im wyższa wartość, tym opona ma lepszą przyczepność (formuła liniowa).
        self.C_af = 60000.0  # Przód
        self.C_ar = 45000.0  # Tył

        # Współczynniki tarcia
        self.mu_f = 15.0  # Tarcie opon przednich
        self.mu_r = 15.0  # Tarcie opon tylnych

        # Limit sterowania
        self.max_steer = np.radians(35)

        # --- PARAMETRY NAPĘDU I OPORÓW  ---
        self.max_engine_force = 10000.0  # Maksymalna siła napędowa (N)
        self.max_braking_force = 20000.0  # Maksymalna siła hamowania (N)

        # Aerodynamika i toczenie
        self.frontal_area = 2.2  # Powierzchnia czołowa (m^2)
        self.C_d = 0.3  # Współczynnik oporu powietrza
        self.air_density = 1.225  # Gęstość powietrza na poziomie morza (kg/m^3)
        self.C_rr = 0.015  # Współczynnik oporu toczenia (asfalt)
        self.gravity = 9.81  # Przyspieszenie ziemskie (m/s^2)

        #Zapis parametrów ruchu do podglądu na żywo
        self.current_steering = 0.0
        self.alpha_f = 0.0
        self.alpha_r = 0.0

    def step(self, throttle, steering, track_object, dt=0.05):
        if self.crashed:
            return

        terrain = track_object.get_terrain_physics(self.x, self.y)

        self.mu_f = terrain.mu
        self.mu_r = terrain.mu
        self.C_rr = terrain.C_rr

        # OBLICZANIE SIŁY GRAWITACJI OD NACHYLENIA (wzdłuż osi globalnych X, Y)
        # Gradient wyznacza, jak stromo jest w danej osi.
        F_gravity_X = -self.m * self.gravity * terrain.grad_x
        F_gravity_Y = -self.m * self.gravity * terrain.grad_y

        # Transformacja wektora grawitacji na układ LOKALNY samochodu
        F_gravity_longitudinal = F_gravity_X * np.cos(self.heading) + F_gravity_Y * np.sin(self.heading)
        F_gravity_lateral = -F_gravity_X * np.sin(self.heading) + F_gravity_Y * np.cos(self.heading)

        # OBLICZANIE OPORÓW RUCHU
        # Opór powietrza (zawsze działa w stronę przeciwną do ruchu)
        F_drag = 0.5 * self.C_d * self.frontal_area * self.air_density * (self.v_x ** 2)
        F_drag *= np.sign(self.v_x)  # Zapewnia właściwy zwrot wektora siły

        # Opór toczenia (zawsze działa w stronę przeciwną do ruchu)
        F_roll = self.C_rr * self.m * self.gravity
        F_roll *= np.sign(self.v_x)

        # LOGIKA SILNIKA I HAMULCÓW
        F_longitudinal = 0.0

        if throttle > 0:
            # Gaz - napędzamy auto
            F_longitudinal = throttle * self.max_engine_force
        elif throttle < 0:
            # Wciśnięto "hamulec/wsteczny"
            if self.v_x > 0.5:
                # Samochód porusza się do przodu - hamujemy
                F_longitudinal = throttle * self.max_braking_force
            elif self.v_x < -0.5:
                # Jazda na wstecznym
                F_longitudinal = throttle * (self.max_engine_force / 2)
            else:
                # Ruszamy do tyłu
                F_longitudinal = throttle * (self.max_engine_force / 2)

        # SUMOWANIE SIŁ WZDŁUŻNYCH
        F_x = F_longitudinal - F_drag - F_roll + F_gravity_longitudinal

        # Opory nie mogą "pchać" stojącego auta do tyłu
        if throttle == 0 and abs(self.v_x) < 0.2:
            F_x = 0
            self.v_x = 0

        # Obliczenie przyspieszenia z Drugiej Zasady Dynamiki Newtona (a = F/m)
        acceleration = F_x / self.m

        # Limit skrętu kierownicy
        delta = steering * self.max_steer
        self.current_steering = delta

        # Całkowita prędkość pojazdu (wektorowa z pitagorasa)
        total_speed = np.hypot(self.v_x, self.v_y)

        # W pewnych sytuacjech przełączamy na model kinematyczny
        # Kiedy startujemy z miejsca lub jedziemy bardzo wolno
        # Unikamy problemów z 0 w niektórych wzorach
        is_slow = total_speed < 2.0 and abs(throttle) <= 0.1

        # Kiedy celowo cofamy (v_x ujemne),
        # ale tylko wtedy, gdy NIE jesteśmy w poślizgu (v_y bliskie zera)
        is_reversing_safely = self.v_x < -0.1 and abs(self.v_y) < 2.0

        if is_slow or is_reversing_safely:
            # Używamy modelu kinematycznego
            self.v_x += acceleration * dt
            self.v_y = 0.0  # W tym modelu nie ma poślizgu

            if abs(self.v_x) > 0.01:
                self.yaw_rate = (self.v_x / (self.l_f + self.l_r)) * np.tan(delta)
            else:
                self.yaw_rate = 0.0

        else:
            # MODEL DYNAMICZNY (dla v_x >= 2.0 m/s)
            # Obliczanie kątów znoszenia opon (Slip Angles: alfa_f, alfa_r)
            # Zabezpieczenie przed dzieleniem przez zero
            vx_safe = self.v_x if abs(self.v_x) > 0.1 else 0.1 * np.sign(self.v_x)

            alpha_f = np.arctan2((self.v_y + self.l_f * self.yaw_rate), vx_safe) - delta
            alpha_r = np.arctan2((self.v_y - self.l_r * self.yaw_rate), vx_safe)

            self.alpha_f = alpha_f
            self.alpha_r = alpha_r

            # Liniowy model opony: Siła boczna jest proporcjonalna do kąta znoszenia
            raw_F_yf = -self.C_af * alpha_f
            raw_F_yr = -self.C_ar * alpha_r

            # OBLICZANIE LIMITÓW PRZYCZEPNOŚCI
            # Obciążenie pionowe na osie (F_z = m * g). Używamy proporcji rozstawu osi.
            total_weight = self.m * self.gravity
            F_z_f = total_weight * (self.l_r / (self.l_f + self.l_r))  # Nacisk na przód
            F_z_r = total_weight * (self.l_f / (self.l_f + self.l_r))  # Nacisk na tył

            # Maksymalna siła boczna zależy od nacisku i współczynnika tarcia (F_max = mu * F_z)
            max_F_yf = self.mu_f * F_z_f
            max_F_yr = self.mu_r * F_z_r

            # Nałożenie limitów na siłę znoszenia opon aby łatwiej zaobserwować poślizg
            F_yf = np.clip(raw_F_yf, -max_F_yf, max_F_yf)
            F_yr = np.clip(raw_F_yr, -max_F_yr, max_F_yr)

            # Równania ruchu (Dynamics)

            # Przyspieszenie kątowe (Moment obrotowy dzielony przez moment bezwładności)
            # Przyspieszenia z uwzględnieniem sił odśrodkowych
            a_x = acceleration + self.v_y * self.yaw_rate
            a_y = (F_yf * np.cos(delta) + F_yr + F_gravity_lateral) / self.m - self.v_x * self.yaw_rate

            # Naturalne tłumienie ruchu obrotowego (Yaw Damping)
            # Ma na celu ograniczenie gwałtownych ruchów po odzyskaniu przyczepności
            yaw_damping_coefficient = 1500.0
            yaw_damping_torque = -yaw_damping_coefficient * self.yaw_rate

            # Przyspieszenie kątowe powiększone o moment tłumiący
            yaw_acceleration = (self.l_f * F_yf * np.cos(delta) - self.l_r * F_yr + yaw_damping_torque) / self.I_z

            # Całkowanie (Euler) - aktualizacja prędkości
            self.v_x += a_x * dt
            self.v_y += a_y * dt
            self.yaw_rate += yaw_acceleration * dt

        # Aktualizacja pozycji globalnej
        # Transformacja z układu lokalnego auta (v_x, v_y) na globalny (X, Y)
        self.x += (self.v_x * np.cos(self.heading) - self.v_y * np.sin(self.heading)) * dt
        self.y += (self.v_x * np.sin(self.heading) + self.v_y * np.cos(self.heading)) * dt
        self.heading += self.yaw_rate * dt

    def get_corners(self):
        """Zwraca współrzędne narożników pojazdu"""
        L = self.length / 2
        W = self.width / 2
        dx = [L, L, -L, -L]
        dy = [W, -W, -W, W]
        corners = []
        c = np.cos(self.heading)
        s = np.sin(self.heading)
        for i in range(4):
            cx = self.x + (dx[i] * c - dy[i] * s)
            cy = self.y + (dx[i] * s + dy[i] * c)
            corners.append((cx, cy))
        return corners



