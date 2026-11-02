import pygame
import math
from engine.car_physics import Car, DynamicCar
from engine.sensors import Sensor
from engine.track import Track
from render.pygame_viewer import PygameViewer
from inputs.human_inputs import HumanInput
from simulation.engine.sensors import Sensor


def main():
    track = Track(
        image_path="./assets/track_02.png",
        ppm = 10
    )
    # track = Track(
    #     image_path="./assets/test_track_g.png",
    #     heightmap_img_path="./assets/test_heightmap_g.png",
    #     ppm=10,
    #     max_height=50.0
    # )
    car = DynamicCar(x=40.0, y=60.0)
    sensor = Sensor()
    viewer = PygameViewer(pixels_per_meter=10)

    track_surface = viewer.generate_track_surface(track)

    input_handler = HumanInput(deadzone=0.1)

    running = True
    show_sensors = True
    dt = 0.01 # 100 FPS

    while running:

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_l:
                    show_sensors = not show_sensors

        throttle, steering = input_handler.get_inputs()

        car.step(throttle, steering, track, dt=dt)

        # Detekcja wyjazdu poza tor (minimum 2 koła na trawie)
        corners = car.get_corners()
        offtrack = track.is_offtrack(corners, offtrack_surface_ids=(1,), min_wheels_off=2)

        sensor_reading = sensor.scan(car.x, car.y, car.heading, track)
        obs_vector = sensor_reading.to_observation_vector()

        # Zbieranie danych o stanie ruchu
        speed_kph = math.sqrt(car.v_x ** 2 + car.v_y ** 2) * 3.6

        telemetry_data = {
            "Speed (km/h)": f"{speed_kph:>6.1f}",
            "V_x (m/s)": f"{car.v_x:>6.2f}",
            "V_y (m/s)": f"{car.v_y:>6.2f}",
            "Yaw Rate": f"{car.yaw_rate:>6.2f}",
            "Steer (deg)": f"{math.degrees(car.current_steering):>6.1f}",
            "Slip F (deg)": f"{math.degrees(car.alpha_f):>6.1f}",
            "Slip R (deg)": f"{math.degrees(car.alpha_r):>6.1f}",
            "Front Lidar": f"{sensor_reading.lidar_distances[5]:>6.2f}",
            "Obs Dim": f"{len(obs_vector):>6d}"
        }

        viewer.render(car.x, car.y, car.heading,
                      car.length, car.width,
                      track_surface, car.current_steering,
                      offtrack=offtrack,
                      telemetry=telemetry_data)

        viewer.draw_input_telemetry(throttle, steering)

        if show_sensors:
            viewer.draw_sensors(car.x, car.y, sensor_reading)

        pygame.display.flip()
        viewer.clock.tick(int(1/dt))

    viewer.close()

if __name__ == "__main__":
    main()