import pygame
import math
from engine.car_physics import Car, DynamicCar
from engine.track import Track
from render.pygame_viewer import PygameViewer
from inputs.human_inputs import HumanInput

def main():
    track = Track(
        image_path="./assets/test_track_ice.png",
        ppm = 10
    )
    track = Track(
        image_path="./assets/test_track_g.png",
        heightmap_img_path="./assets/test_heightmap_g.png",
        ppm=10,
        max_height=50.0
    )
    car = DynamicCar(x=15.0, y=30.0)
    viewer = PygameViewer(pixels_per_meter=10)

    track_surface = viewer.generate_track_surface(track)

    input_handler = HumanInput(deadzone=0.1)

    running = True
    dt = 0.01 # 100 FPS

    while running:

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

        throttle, steering = input_handler.get_inputs()

        car.step(throttle, steering, track, dt=dt)

        # corners = car.get_corners()
        # if track.is_collision(corners):
        #     car.offtrack = True
        # else:
        #     car.offtrack = False


        # Zbieranie danych o stanie ruchu
        speed_kph = math.sqrt(car.v_x ** 2 + car.v_y ** 2) * 3.6

        telemetry_data = {
            "Speed (km/h)": f"{speed_kph:>6.1f}",
            "V_x (m/s)": f"{car.v_x:>6.2f}",
            "V_y (m/s)": f"{car.v_y:>6.2f}",
            "Yaw Rate": f"{car.yaw_rate:>6.2f}",
            "Steer (deg)": f"{math.degrees(car.current_steering):>6.1f}",
            "Slip F (deg)": f"{math.degrees(car.alpha_f):>6.1f}",
            "Slip R (deg)": f"{math.degrees(car.alpha_r):>6.1f}"
        }

        viewer.render(car.x, car.y, car.heading,
                      car.length, car.width,
                      track_surface, car.current_steering,
                      #car.offtrack,
                      telemetry=telemetry_data)

        viewer.draw_input_telemetry(throttle, steering)

        pygame.display.flip()
        viewer.clock.tick(int(1/dt))

    viewer.close()

if __name__ == "__main__":
    main()