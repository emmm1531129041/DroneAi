"""Fly a short sequence of world-space waypoints in Cosys-AirSim."""

from functools import partial

from drone_ai.mission import run_mission
from drone_ai.waypoint import Waypoint

WAYPOINTS: tuple[Waypoint, ...] = ((2.0, 0.0), (4.0, 1.0), (6.0, 1.0))


def main():
    import cosysairsim as airsim

    from drone_ai.flight_control import FlightController
    from drone_ai.monitor import close_monitor, show_monitor
    from drone_ai.perception import perceive

    client = airsim.MultirotorClient()
    flight = FlightController(client)
    flight.prepare(require_test_obstacle=False)

    try:
        print(f"多航点飞行任务开始，共 {len(WAYPOINTS)} 个航点")
        flight.takeoff()
        result = run_mission(flight, partial(perceive, client), show_monitor, WAYPOINTS)
        print(f"已到达 {result.waypoint_index}/{len(WAYPOINTS)} 个航点")
    finally:
        flight.land_and_release()
        print("多航点飞行任务结束，按任意键关闭监控窗口")
        close_monitor()


if __name__ == "__main__":
    main()
