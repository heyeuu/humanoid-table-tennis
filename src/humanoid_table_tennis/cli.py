"""项目统一命令行入口（``table-tennis`` / ``python -m humanoid_table_tennis``）。"""

from __future__ import annotations

import argparse
import statistics
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

from humanoid_table_tennis import assets, calibration, reporting, viewer
from humanoid_table_tennis.config import SimulationConfig
from humanoid_table_tennis.paths import G1_ASSETS_DIR, OUTPUTS_DIR

CommandHandler = Callable[[argparse.Namespace], int]


def _run_play(args: argparse.Namespace) -> int:
    del args
    return viewer.run_viewer()


def _run_fetch_assets(args: argparse.Namespace) -> int:
    if args.check:
        invalid = assets.verify_assets()
        if invalid:
            print(f"G1 资产缺失或损坏：{', '.join(invalid)}", file=sys.stderr)
            return 1
        print("G1 资产校验通过")
        return 0

    try:
        assets.ensure_g1_assets(force=args.force)
    except (OSError, ValueError, RuntimeError) as error:
        print(f"准备 G1 资产失败：{error}", file=sys.stderr)
        return 1
    print(f"G1 资产已就绪：{G1_ASSETS_DIR}")
    return 0


def _run_calibrate_table(args: argparse.Namespace) -> int:
    base = SimulationConfig()
    rows = calibration.sweep_table_damping(
        None,
        base,
        args.damping,
        args.friction,
        position=(args.position[0], args.position[1]),
    )
    target = float(rows[0]["target_rebound_height"])
    print(f"ITTF 30 cm 落球目标回弹高度：{target:.4f} m（摩擦={args.friction:.3f}）")
    for row in rows:
        print(
            f"damping={row['damping']:6.1f}: rebound={row['mean_rebound']:.4f} +/- "
            f"{row['std_rebound']:.4f} m, min={row['min_rebound']:.4f}, "
            f"max={row['max_rebound']:.4f}, penetration={row['max_penetration'] * 1000:.2f} mm"
        )
    path = reporting.write_json_report(
        "calibration_table",
        {
            "target_rebound_height": target,
            "position": list(args.position),
            "phase_offsets": list(calibration.TABLE_DEFAULT_PHASE_OFFSETS),
            "git": reporting.git_info(),
            "default_config": base.model_dump(mode="json"),
            "results": rows,
        },
        args.output_dir,
    )
    print(f"报告路径：{path}")
    return 0


def _run_calibrate_racket(args: argparse.Namespace) -> int:
    base = SimulationConfig()
    rows = calibration.sweep_racket_damping(base, args.damping, args.speed)
    for row in rows:
        print(
            f"damping={row['damping']:6.1f}, speed={row['speed']:4.1f} m/s: "
            f"e={row['mean_cor']:.3f} +/- {row['std_cor']:.3f}, "
            f"target={row['target_cor']:.3f}, penetration={row['max_penetration'] * 1000:.2f} mm"
        )
    path = reporting.write_json_report(
        "calibration_racket",
        {
            "start_distance": calibration.RACKET_DEFAULT_START_DISTANCE,
            "phase_offsets": list(calibration.RACKET_DEFAULT_PHASE_OFFSETS),
            "git": reporting.git_info(),
            "default_config": base.model_dump(mode="json"),
            "results": rows,
        },
        args.output_dir,
    )
    print(f"报告路径：{path}")
    return 0


def _run_calibrate_ball(args: argparse.Namespace) -> int:
    config = SimulationConfig()
    results = calibration.sweep_ball_drag(config, args.speed)
    coefficients = [result.drag_coefficient for result in results]
    mean = statistics.fmean(coefficients)
    print(f"平均 C_D={mean:.4f}（文献参考约 {calibration.LITERATURE_DRAG_COEFFICIENT:.2f}）")
    for result in results:
        print(f"speed={result.speed:4.1f} m/s: C_D={result.drag_coefficient:.4f}")
    path = reporting.write_json_report(
        "validation_ball",
        {
            "literature_drag_coefficient": calibration.LITERATURE_DRAG_COEFFICIENT,
            "mean_drag_coefficient": mean,
            "std_drag_coefficient": statistics.pstdev(coefficients),
            "git": reporting.git_info(),
            "config": config.model_dump(mode="json"),
            "results": [
                {"speed": result.speed, "drag_coefficient": result.drag_coefficient}
                for result in results
            ],
        },
        args.output_dir,
    )
    print(f"报告路径：{path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """构建顶层及全部子命令的参数解析器。"""
    parser = argparse.ArgumentParser(
        prog="table-tennis",
        description="人形机器人乒乓球 MuJoCo 仿真命令行入口。",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    play_parser = subparsers.add_parser("play", help="启动交互式场景查看器")
    play_parser.set_defaults(handler=_run_play)

    assets_parser = subparsers.add_parser("fetch-assets", help="下载或校验 Unitree G1 网格资产")
    assets_parser.add_argument("--check", action="store_true", help="仅校验资产完整性，不执行下载")
    assets_parser.add_argument("--force", action="store_true", help="强制重新下载清单内全部资产")
    assets_parser.set_defaults(handler=_run_fetch_assets)

    calibrate_parser = subparsers.add_parser(
        "calibrate", help="运行球台回弹、固定球拍恢复系数或球体空气阻力校准"
    )
    calibrate_subparsers = calibrate_parser.add_subparsers(dest="target", required=True)

    table_parser = calibrate_subparsers.add_parser("table", help="球台 30 cm 落球回弹校准")
    table_parser.add_argument(
        "--damping", type=float, nargs="+", default=list(calibration.TABLE_DEFAULT_DAMPINGS)
    )
    table_parser.add_argument("--friction", type=float, default=calibration.TABLE_DEFAULT_FRICTION)
    table_parser.add_argument(
        "--position",
        type=float,
        nargs=2,
        default=list(calibration.TABLE_DEFAULT_POSITION),
        metavar=("X", "Y"),
    )
    table_parser.add_argument("--output-dir", type=Path, default=OUTPUTS_DIR)
    table_parser.set_defaults(handler=_run_calibrate_table)

    racket_parser = calibrate_subparsers.add_parser("racket", help="固定球拍法向恢复系数校准")
    racket_parser.add_argument(
        "--damping", type=float, nargs="+", default=list(calibration.RACKET_DEFAULT_DAMPINGS)
    )
    racket_parser.add_argument(
        "--speed", type=float, nargs="+", default=list(calibration.RACKET_DEFAULT_SPEEDS)
    )
    racket_parser.add_argument("--output-dir", type=Path, default=OUTPUTS_DIR)
    racket_parser.set_defaults(handler=_run_calibrate_racket)

    ball_parser = calibrate_subparsers.add_parser("ball", help="球体空气阻力系数验证")
    ball_parser.add_argument(
        "--speed", type=float, nargs="+", default=list(calibration.BALL_DEFAULT_SPEEDS)
    )
    ball_parser.add_argument("--output-dir", type=Path, default=OUTPUTS_DIR)
    ball_parser.set_defaults(handler=_run_calibrate_ball)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """分发顶层子命令：``play``、``fetch-assets``、``calibrate``。"""
    args = build_parser().parse_args(argv)
    handler: CommandHandler = args.handler
    try:
        return handler(args)
    except ValueError as error:
        print(f"参数错误：{error}", file=sys.stderr)
        return 1
