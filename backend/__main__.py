import os
from argparse import ArgumentParser

import uvicorn

from .tasks import SCHEDULE_ENV, SCHEDULES


def main() -> None:
    parser = ArgumentParser(description="运行 Age Portrait 网页和推理 API。")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", default=8000, type=int)
    parser.add_argument("--schedule", choices=SCHEDULES, help="推理和打包的处理方式")
    args = parser.parse_args()
    if args.schedule is not None:
        os.environ[SCHEDULE_ENV] = args.schedule
    uvicorn.run("backend.app:app", host=args.host, port=args.port, workers=1, access_log=False)


if __name__ == "__main__":
    main()
