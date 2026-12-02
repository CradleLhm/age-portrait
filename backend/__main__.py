from argparse import ArgumentParser

import uvicorn


def main() -> None:
    parser = ArgumentParser(description="运行 Age Portrait 网页和推理 API。")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", default=8000, type=int)
    args = parser.parse_args()
    uvicorn.run("backend.app:app", host=args.host, port=args.port, workers=1, access_log=False)


if __name__ == "__main__":
    main()
