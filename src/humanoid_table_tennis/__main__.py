"""项目统一命令行入口（``table-tennis`` / ``python -m humanoid_table_tennis``）。"""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from humanoid_table_tennis.assets import main as fetch_assets_main
from humanoid_table_tennis.calibration import main as calibrate_main
from humanoid_table_tennis.simulation.viewer import main as play_main


def main(argv: Sequence[str] | None = None) -> int:
    """分发顶层子命令：``play``、``fetch-assets``、``calibrate``。"""
    parser = argparse.ArgumentParser(
        prog="table-tennis",
        description="人形机器人乒乓球 MuJoCo 仿真命令行入口。",
    )
    parser.add_argument(
        "command",
        choices=("play", "fetch-assets", "calibrate"),
        help="play: 启动交互查看器；fetch-assets: 下载/校验 G1 资产；calibrate: 运行物理校准",
    )
    parser.add_argument("rest", nargs=argparse.REMAINDER, help="透传给子命令的参数")
    args = parser.parse_args(argv)

    if args.command == "play":
        if args.rest:
            parser.error(f"play 不接受额外参数：{' '.join(args.rest)}")
        return play_main()
    if args.command == "fetch-assets":
        return fetch_assets_main(args.rest)
    return calibrate_main(args.rest)


if __name__ == "__main__":
    raise SystemExit(main())
