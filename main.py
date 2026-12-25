"""Run the active-scan experiment in Cosys-AirSim."""

from functools import partial

from drone_ai.mission import run_mission


def main():
    import cosysairsim as airsim

    from drone_ai.flight_control import FlightController
    from drone_ai.monitor import close_monitor, show_monitor
    from drone_ai.perception import perceive

    client = airsim.MultirotorClient()
    flight = FlightController(client)
    flight.prepare()

    try:
        print("自主飞行任务开始")
        flight.takeoff()
        run_mission(flight, partial(perceive, client), show_monitor)
    finally:
        flight.land_and_release()
        print("自主飞行任务结束，按任意键关闭监控窗口")
        close_monitor()


if __name__ == "__main__":
    main()
